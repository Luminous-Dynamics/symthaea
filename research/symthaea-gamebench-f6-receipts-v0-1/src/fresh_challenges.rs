//! Secret-seeded F6 paired-world challenge generation.
//!
//! This is a bounded fixture generator over the existing authoritative F6
//! environment, not a second simulator and not a qualified post-checkpoint
//! freshness attestation. The public packet contains one world per hidden twin
//! pair; the twin relationship, selected mechanism and optimal plans remain
//! in the evaluator-only sealed oracle.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use blake3::Hasher;
use symthaea_gamebench::{
    Action, HiddenAction, HiddenMechanicsGame, HiddenMechanicsObservation, Position, SwitchEffect,
    TerminalStatus,
};

const PUBLIC_DOMAIN: &[u8] = b"symthaea:gamebench:f6-public-packet:v1\n";
const ORACLE_DOMAIN: &[u8] = b"symthaea:gamebench:f6-sealed-oracle:v1\n";
const MANIFEST_DOMAIN: &[u8] = b"symthaea:gamebench:f6-generation-manifest:v1\n";
const CONFIG_DOMAIN: &[u8] = b"symthaea:gamebench:f6-generator-config:v1\n";
const ITEM_DOMAIN: &[u8] = b"symthaea:gamebench:f6-item-id:v1\n";
const PAIR_DOMAIN: &[u8] = b"symthaea:gamebench:f6-twin-pair:v1\n";
const SEED_DOMAIN: &[u8] = b"symthaea:gamebench:f6-seed-commitment:v1\n";
const MAX_ITEMS: u32 = 64;
const MIN_ACTION_BUDGET: u32 = 3;
const MAX_ACTION_BUDGET: u32 = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6FreshChallengeConfig {
    pub batch_id: String,
    pub generator_source_revision: String,
    pub task_count: u32,
    pub minimum_action_budget: u32,
    pub maximum_action_budget: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6PublicTask {
    pub item_id: String,
    pub grid_width: u16,
    pub grid_height: u16,
    pub goal: Position,
    pub initial_observation: HiddenMechanicsObservation,
    pub maximum_actions: u32,
    pub legal_action_ids: [&'static str; 5],
    /// Public hypothesis ontology; the selected mechanism remains sealed.
    pub mechanism_hypothesis_ids: [&'static str; 2],
    /// Public high-level terminal choices used for decision-regret scoring.
    pub terminal_action_ids: [&'static str; 2],
    pub payload_digest: [u8; 32],
}

impl F6PublicTask {
    /// Digest the task's initial observation using the authenticated-event
    /// schema's domain separator. The manifest/task issuer must commit this
    /// value as trusted initial run context.
    pub fn initial_observation_digest_hex(&self) -> String {
        bytes_to_hex(&crate::observation_digest(self.initial_observation))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6PublicChallengePacket {
    pub schema_version: u16,
    pub batch_id: String,
    pub tasks: Vec<F6PublicTask>,
    pub packet_digest: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6SealedTaskTruth {
    pub item_id: String,
    /// Commitment to a hidden paired world; it is not a public task identifier.
    pub twin_pair_commitment: [u8; 32],
    pub selected_hidden_effect: SwitchEffect,
    pub counterfactual_twin_effect: SwitchEffect,
    /// Evaluator-only out-of-family alternative, omitted from the public hypothesis ontology.
    pub out_of_family_control_effect: SwitchEffect,
    pub selected_optimal_action_sequences: Vec<Vec<HiddenAction>>,
    pub twin_optimal_action_sequences: Vec<Vec<HiddenAction>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6SealedOracle {
    pub schema_version: u16,
    pub batch_id: String,
    /// Evaluator-held seed. Never copy this object into the candidate process.
    pub secret_seed: [u8; 32],
    pub seed_commitment: [u8; 32],
    pub task_truth: Vec<F6SealedTaskTruth>,
    pub oracle_digest: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6FreshGenerationManifest {
    pub schema_version: u16,
    pub batch_id: String,
    pub generator_source_revision: String,
    pub task_count: u32,
    pub config_digest: [u8; 32],
    pub seed_commitment: [u8; 32],
    pub public_packet_digest: [u8; 32],
    pub sealed_oracle_digest: [u8; 32],
    pub item_set_digest: [u8; 32],
    pub manifest_digest: [u8; 32],
}

#[derive(Clone, PartialEq, Eq)]
pub struct F6FreshChallengeBatch {
    public_packet: F6PublicChallengePacket,
    sealed_oracle: F6SealedOracle,
    manifest: F6FreshGenerationManifest,
}

impl std::fmt::Debug for F6FreshChallengeBatch {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("F6FreshChallengeBatch")
            .field("public_packet", &self.public_packet)
            .field("sealed_oracle", &"<evaluator-only>")
            .field("manifest", &self.manifest)
            .finish()
    }
}

impl F6FreshChallengeBatch {
    /// Candidate-visible challenge artifact. No sealed fields are reachable
    /// from this accessor.
    pub fn public_packet(&self) -> &F6PublicChallengePacket {
        &self.public_packet
    }

    /// Non-secret artifact commitments suitable for run provenance.
    pub fn manifest(&self) -> &F6FreshGenerationManifest {
        &self.manifest
    }

    /// Evaluator crate internals only; intentionally not part of the public API.
    pub(crate) fn sealed_oracle(&self) -> &F6SealedOracle {
        &self.sealed_oracle
    }
}

/// A challenge bundle whose public packet, sealed oracle and manifest have
/// been deterministically regenerated from the evaluator-held seed and exact
/// config. Its private field prevents callers from constructing an audited
/// wrapper around unverified artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6AuditedFreshChallengeBatch {
    batch: F6FreshChallengeBatch,
}

impl F6AuditedFreshChallengeBatch {
    pub fn public_packet(&self) -> &F6PublicChallengePacket {
        &self.batch.public_packet
    }

    pub fn manifest(&self) -> &F6FreshGenerationManifest {
        &self.batch.manifest
    }

    pub(crate) fn task(&self, item_id: &str) -> Option<&F6PublicTask> {
        self.batch
            .public_packet
            .tasks
            .iter()
            .find(|task| task.item_id == item_id)
    }

    pub(crate) fn truth(&self, item_id: &str) -> Option<&F6SealedTaskTruth> {
        self.batch
            .sealed_oracle
            .task_truth
            .iter()
            .find(|truth| truth.item_id == item_id)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6FreshGenerationError {
    EmptyBatchId,
    EmptyGeneratorRevision,
    InvalidTaskCount(u32),
    InvalidActionBudget {
        minimum: u32,
        maximum: u32,
    },
    DuplicateItemId(String),
    PairedInitialObservationMismatch,
    NoSuccessfulPlan {
        effect: SwitchEffect,
        maximum_actions: u32,
    },
    ReplayInvariant {
        effect: SwitchEffect,
    },
    RegenerationMismatch,
}

impl Display for F6FreshGenerationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for F6FreshGenerationError {}

impl F6FreshChallengeConfig {
    pub fn validate(&self) -> Result<(), F6FreshGenerationError> {
        if self.batch_id.trim().is_empty() {
            return Err(F6FreshGenerationError::EmptyBatchId);
        }
        if self.generator_source_revision.trim().is_empty() {
            return Err(F6FreshGenerationError::EmptyGeneratorRevision);
        }
        if self.task_count == 0 || self.task_count > MAX_ITEMS {
            return Err(F6FreshGenerationError::InvalidTaskCount(self.task_count));
        }
        if self.minimum_action_budget < MIN_ACTION_BUDGET
            || self.maximum_action_budget > MAX_ACTION_BUDGET
            || self.minimum_action_budget > self.maximum_action_budget
        {
            return Err(F6FreshGenerationError::InvalidActionBudget {
                minimum: self.minimum_action_budget,
                maximum: self.maximum_action_budget,
            });
        }
        Ok(())
    }

    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(CONFIG_DOMAIN);
        write_string(&mut bytes, &self.batch_id);
        write_string(&mut bytes, &self.generator_source_revision);
        bytes.extend_from_slice(&self.task_count.to_be_bytes());
        bytes.extend_from_slice(&self.minimum_action_budget.to_be_bytes());
        bytes.extend_from_slice(&self.maximum_action_budget.to_be_bytes());
        *blake3::hash(&bytes).as_bytes()
    }
}

/// Generate a deterministic public packet and sealed oracle from an
/// evaluator-held 256-bit seed. Same config+seed gives byte-identical
/// canonical artifacts. A changed seed changes task IDs and seed commitment.
///
/// Exactly one world from each hidden twin pair enters the public packet.
/// Its paired counterfactual world remains evaluator-only, preventing the
/// candidate from seeing both twins in one batch and learning the hidden rule
/// from the first member before answering the second.
pub fn generate_f6_fresh_challenges(
    config: &F6FreshChallengeConfig,
    secret_seed: [u8; 32],
) -> Result<F6FreshChallengeBatch, F6FreshGenerationError> {
    config.validate()?;
    let config_digest = config.canonical_digest();
    let seed_commitment = seed_commitment(&secret_seed);
    let mut public_tasks = Vec::with_capacity(config.task_count as usize);
    let mut sealed_truth = Vec::with_capacity(config.task_count as usize);
    let mut item_ids = BTreeSet::new();

    for index in 0..config.task_count {
        let item_entropy = keyed_item_digest(&secret_seed, ITEM_DOMAIN, index, &config_digest);
        let pair_commitment = keyed_item_digest(&secret_seed, PAIR_DOMAIN, index, &config_digest);
        let item_id = format!("f6-{}", bytes_to_hex(&item_entropy[..16]));
        if !item_ids.insert(item_id.clone()) {
            return Err(F6FreshGenerationError::DuplicateItemId(item_id));
        }

        let span = config.maximum_action_budget - config.minimum_action_budget + 1;
        let maximum_actions = config.minimum_action_budget + (u32::from(item_entropy[1]) % span);

        // A balanced, seed-independent cohort schedule includes actual OOD
        // episodes. The index is never public: IDs are keyed, opaque, and the
        // final packet is sorted by those IDs rather than generation order.
        let (selected_effect, twin_effect) = match index % 3 {
            0 => (SwitchEffect::OpenNorthGate, SwitchEffect::OpenEastGate),
            1 => (SwitchEffect::OpenEastGate, SwitchEffect::OpenNorthGate),
            _ => (
                SwitchEffect::OpenNeitherGate,
                if item_entropy[2] & 1 == 0 {
                    SwitchEffect::OpenNorthGate
                } else {
                    SwitchEffect::OpenEastGate
                },
            ),
        };

        let selected_game =
            HiddenMechanicsGame::new(selected_effect, maximum_actions).map_err(|_| {
                F6FreshGenerationError::ReplayInvariant {
                    effect: selected_effect,
                }
            })?;
        let twin_game = HiddenMechanicsGame::new(twin_effect, maximum_actions).map_err(|_| {
            F6FreshGenerationError::ReplayInvariant {
                effect: twin_effect,
            }
        })?;
        let selected_initial = selected_game.observe();
        let twin_initial = twin_game.observe();
        if selected_initial != twin_initial {
            return Err(F6FreshGenerationError::PairedInitialObservationMismatch);
        }

        // Ground truth is derived by enumerating action sequences through the
        // real HiddenMechanicsGame::step implementation, not a second simulator.
        let selected_plans = minimal_success_sequences(selected_effect, maximum_actions)?;
        let twin_plans = minimal_success_sequences(twin_effect, maximum_actions)?;
        if twin_plans.is_empty()
            || (selected_effect != SwitchEffect::OpenNeitherGate && selected_plans.is_empty())
            || (selected_effect == SwitchEffect::OpenNeitherGate && !selected_plans.is_empty())
        {
            return Err(F6FreshGenerationError::ReplayInvariant {
                effect: selected_effect,
            });
        }

        let mut public_task = F6PublicTask {
            item_id: item_id.clone(),
            grid_width: 3,
            grid_height: 2,
            goal: Position::new(2, 0),
            initial_observation: selected_initial,
            maximum_actions,
            legal_action_ids: [
                "f6.use-switch",
                "f6.move.north",
                "f6.move.east",
                "f6.move.south",
                "f6.move.west",
            ],
            mechanism_hypothesis_ids: ["f6.opens_north", "f6.opens_east"],
            terminal_action_ids: ["route.north", "route.east"],
            payload_digest: [0; 32],
        };
        public_task.payload_digest = public_task_digest(&public_task);
        public_tasks.push(public_task);
        sealed_truth.push(F6SealedTaskTruth {
            item_id,
            twin_pair_commitment: pair_commitment,
            selected_hidden_effect: selected_effect,
            counterfactual_twin_effect: twin_effect,
            out_of_family_control_effect: SwitchEffect::OpenNeitherGate,
            selected_optimal_action_sequences: selected_plans,
            twin_optimal_action_sequences: twin_plans,
        });
    }

    // Sort by opaque public item ID so generation order cannot encode the
    // selected hidden mechanism or expose the seed-derived index.
    public_tasks.sort_by(|left, right| left.item_id.cmp(&right.item_id));
    sealed_truth.sort_by(|left, right| left.item_id.cmp(&right.item_id));

    let mut public_packet = F6PublicChallengePacket {
        schema_version: 1,
        batch_id: config.batch_id.clone(),
        tasks: public_tasks,
        packet_digest: [0; 32],
    };
    public_packet.packet_digest = public_packet_digest(&public_packet);

    let mut sealed_oracle = F6SealedOracle {
        schema_version: 1,
        batch_id: config.batch_id.clone(),
        secret_seed,
        seed_commitment,
        task_truth: sealed_truth,
        oracle_digest: [0; 32],
    };
    sealed_oracle.oracle_digest = sealed_oracle_digest(&sealed_oracle);

    let item_set_digest = item_set_digest(&public_packet.tasks);
    let mut manifest = F6FreshGenerationManifest {
        schema_version: 1,
        batch_id: config.batch_id.clone(),
        generator_source_revision: config.generator_source_revision.clone(),
        task_count: config.task_count,
        config_digest,
        seed_commitment,
        public_packet_digest: public_packet.packet_digest,
        sealed_oracle_digest: sealed_oracle.oracle_digest,
        item_set_digest,
        manifest_digest: [0; 32],
    };
    manifest.manifest_digest = manifest_digest(&manifest);

    Ok(F6FreshChallengeBatch {
        public_packet,
        sealed_oracle,
        manifest,
    })
}

/// Offline deterministic audit: regenerate from the sealed evaluator seed
/// and require exact structural/digest equality across all three artifacts.
/// Regenerate and verify the complete public/oracle/manifest bundle,
/// then return a wrapper that the evaluator scorecard accepts. Freshness and
/// custody claims remain limited to this deterministic audit: the caller must
/// separately trust the seed/config source and checkpoint/generator issuer.
pub fn verify_and_audit_f6_fresh_challenge_batch(
    config: &F6FreshChallengeConfig,
    batch: &F6FreshChallengeBatch,
) -> Result<F6AuditedFreshChallengeBatch, F6FreshGenerationError> {
    audit_f6_fresh_challenge_batch(config, batch)?;
    Ok(F6AuditedFreshChallengeBatch {
        batch: batch.clone(),
    })
}

pub fn audit_f6_fresh_challenge_batch(
    config: &F6FreshChallengeConfig,
    batch: &F6FreshChallengeBatch,
) -> Result<(), F6FreshGenerationError> {
    let regenerated = generate_f6_fresh_challenges(config, batch.sealed_oracle.secret_seed)?;
    if regenerated != *batch {
        return Err(F6FreshGenerationError::RegenerationMismatch);
    }
    Ok(())
}

fn minimal_success_sequences(
    effect: SwitchEffect,
    maximum_actions: u32,
) -> Result<Vec<Vec<HiddenAction>>, F6FreshGenerationError> {
    // An OOD no-gate world has no successful route by construction. Return an
    // empty plan set as an explicit infeasibility result, not as a fake plan.
    if effect == SwitchEffect::OpenNeitherGate {
        return Ok(Vec::new());
    }
    let actions = [
        HiddenAction::UseSwitch,
        HiddenAction::Move(Action::North),
        HiddenAction::Move(Action::East),
        HiddenAction::Move(Action::South),
        HiddenAction::Move(Action::West),
    ];
    for depth in 1..=maximum_actions {
        let mut sequences = Vec::new();
        let mut prefix = Vec::with_capacity(depth as usize);
        enumerate_action_sequences(
            effect,
            maximum_actions,
            depth,
            &actions,
            &mut prefix,
            &mut sequences,
        );
        if !sequences.is_empty() {
            return Ok(sequences);
        }
    }
    Err(F6FreshGenerationError::NoSuccessfulPlan {
        effect,
        maximum_actions,
    })
}

fn enumerate_action_sequences(
    effect: SwitchEffect,
    maximum_actions: u32,
    remaining_depth: u32,
    actions: &[HiddenAction; 5],
    prefix: &mut Vec<HiddenAction>,
    solutions: &mut Vec<Vec<HiddenAction>>,
) {
    if remaining_depth == 0 {
        if replay_reaches_success(effect, maximum_actions, prefix) {
            solutions.push(prefix.clone());
        }
        return;
    }
    for action in actions {
        prefix.push(*action);
        enumerate_action_sequences(
            effect,
            maximum_actions,
            remaining_depth - 1,
            actions,
            prefix,
            solutions,
        );
        prefix.pop();
    }
}

fn replay_reaches_success(
    effect: SwitchEffect,
    maximum_actions: u32,
    sequence: &[HiddenAction],
) -> bool {
    let Ok(mut game) = HiddenMechanicsGame::new(effect, maximum_actions) else {
        return false;
    };
    for action in sequence {
        let Ok(transition) = game.step(*action) else {
            return false;
        };
        if transition.status == TerminalStatus::Success {
            return sequence.len() == transition.state.elapsed_actions as usize;
        }
    }
    game.status() == TerminalStatus::Success
}

fn seed_commitment(seed: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Hasher::new();
    hasher.update(SEED_DOMAIN);
    hasher.update(seed);
    *hasher.finalize().as_bytes()
}

fn keyed_item_digest(
    seed: &[u8; 32],
    domain: &[u8],
    index: u32,
    config_digest: &[u8; 32],
) -> [u8; 32] {
    // Bind item identity and hidden twin pairing to the complete generation
    // config so reusing a secret seed across distinct batches/configurations
    // cannot silently reuse task IDs or pair commitments.
    let mut input = Vec::with_capacity(domain.len() + 32 + 4);
    input.extend_from_slice(domain);
    input.extend_from_slice(config_digest);
    input.extend_from_slice(&index.to_be_bytes());
    *blake3::keyed_hash(seed, &input).as_bytes()
}

fn public_task_digest(task: &F6PublicTask) -> [u8; 32] {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(PUBLIC_DOMAIN);
    write_task_without_digest(&mut bytes, task);
    *blake3::hash(&bytes).as_bytes()
}

fn public_packet_digest(packet: &F6PublicChallengePacket) -> [u8; 32] {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(PUBLIC_DOMAIN);
    bytes.extend_from_slice(&packet.schema_version.to_be_bytes());
    write_string(&mut bytes, &packet.batch_id);
    bytes.extend_from_slice(&(packet.tasks.len() as u64).to_be_bytes());
    for task in &packet.tasks {
        write_task_without_digest(&mut bytes, task);
        bytes.extend_from_slice(&task.payload_digest);
    }
    *blake3::hash(&bytes).as_bytes()
}

fn sealed_oracle_digest(oracle: &F6SealedOracle) -> [u8; 32] {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(ORACLE_DOMAIN);
    bytes.extend_from_slice(&oracle.schema_version.to_be_bytes());
    write_string(&mut bytes, &oracle.batch_id);
    bytes.extend_from_slice(&oracle.secret_seed);
    bytes.extend_from_slice(&oracle.seed_commitment);
    bytes.extend_from_slice(&(oracle.task_truth.len() as u64).to_be_bytes());
    for truth in &oracle.task_truth {
        write_string(&mut bytes, &truth.item_id);
        bytes.extend_from_slice(&truth.twin_pair_commitment);
        bytes.push(effect_tag(truth.selected_hidden_effect));
        bytes.push(effect_tag(truth.counterfactual_twin_effect));
        bytes.push(effect_tag(truth.out_of_family_control_effect));
        write_sequences(&mut bytes, &truth.selected_optimal_action_sequences);
        write_sequences(&mut bytes, &truth.twin_optimal_action_sequences);
    }
    *blake3::hash(&bytes).as_bytes()
}

fn manifest_digest(manifest: &F6FreshGenerationManifest) -> [u8; 32] {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MANIFEST_DOMAIN);
    bytes.extend_from_slice(&manifest.schema_version.to_be_bytes());
    write_string(&mut bytes, &manifest.batch_id);
    write_string(&mut bytes, &manifest.generator_source_revision);
    bytes.extend_from_slice(&manifest.task_count.to_be_bytes());
    bytes.extend_from_slice(&manifest.config_digest);
    bytes.extend_from_slice(&manifest.seed_commitment);
    bytes.extend_from_slice(&manifest.public_packet_digest);
    bytes.extend_from_slice(&manifest.sealed_oracle_digest);
    bytes.extend_from_slice(&manifest.item_set_digest);
    *blake3::hash(&bytes).as_bytes()
}

fn item_set_digest(tasks: &[F6PublicTask]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(tasks.len() * 16);
    for task in tasks {
        write_string(&mut bytes, &task.item_id);
        bytes.extend_from_slice(&task.payload_digest);
    }
    *blake3::hash(&bytes).as_bytes()
}

fn write_task_without_digest(bytes: &mut Vec<u8>, task: &F6PublicTask) {
    write_string(bytes, &task.item_id);
    bytes.extend_from_slice(&task.grid_width.to_be_bytes());
    bytes.extend_from_slice(&task.grid_height.to_be_bytes());
    bytes.extend_from_slice(&task.goal.x.to_be_bytes());
    bytes.extend_from_slice(&task.goal.y.to_be_bytes());
    write_observation(bytes, task.initial_observation);
    bytes.extend_from_slice(&task.maximum_actions.to_be_bytes());
    for action_id in task.legal_action_ids {
        write_string(bytes, action_id);
    }
    for mechanism_id in task.mechanism_hypothesis_ids {
        write_string(bytes, mechanism_id);
    }
    for terminal_action_id in task.terminal_action_ids {
        write_string(bytes, terminal_action_id);
    }
}

fn write_observation(bytes: &mut Vec<u8>, observation: HiddenMechanicsObservation) {
    bytes.extend_from_slice(&observation.position.x.to_be_bytes());
    bytes.extend_from_slice(&observation.position.y.to_be_bytes());
    bytes.push(observation.north_gate_open as u8);
    bytes.push(observation.east_gate_open as u8);
    bytes.push(observation.switch_available as u8);
    bytes.extend_from_slice(&observation.remaining_actions.to_be_bytes());
}

fn write_sequences(bytes: &mut Vec<u8>, sequences: &[Vec<HiddenAction>]) {
    bytes.extend_from_slice(&(sequences.len() as u64).to_be_bytes());
    for sequence in sequences {
        bytes.extend_from_slice(&(sequence.len() as u64).to_be_bytes());
        for action in sequence {
            bytes.push(hidden_action_tag(*action));
        }
    }
}

fn hidden_action_tag(action: HiddenAction) -> u8 {
    match action {
        HiddenAction::UseSwitch => 0,
        HiddenAction::Move(Action::North) => 1,
        HiddenAction::Move(Action::East) => 2,
        HiddenAction::Move(Action::South) => 3,
        HiddenAction::Move(Action::West) => 4,
    }
}

fn effect_tag(effect: SwitchEffect) -> u8 {
    match effect {
        SwitchEffect::OpenNorthGate => 0,
        SwitchEffect::OpenEastGate => 1,
        SwitchEffect::OpenNeitherGate => 2,
    }
}

fn write_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

pub(crate) fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(char::from(HEX[usize::from(*byte >> 4)]));
        output.push(char::from(HEX[usize::from(*byte & 0x0f)]));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> F6FreshChallengeConfig {
        F6FreshChallengeConfig {
            batch_id: "f6-fixture-batch-1".to_owned(),
            generator_source_revision: "a".repeat(40),
            task_count: 8,
            minimum_action_budget: 3,
            maximum_action_budget: 5,
        }
    }

    fn seed(byte: u8) -> [u8; 32] {
        [byte; 32]
    }

    #[test]
    fn challenge_batch_debug_does_not_expose_sealed_oracle() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        let debug = format!("{batch:?}");
        assert!(debug.contains("<evaluator-only>"));
        assert!(!debug.contains("OpenNorthGate"));
        assert!(!debug.contains("OpenEastGate"));
        assert!(!debug.contains("secret_seed"));
        assert!(!debug.contains("twin_pair_commitment"));
    }

    #[test]
    fn same_seed_reproduces_all_three_artifacts_and_audit_succeeds() {
        let config = config();
        let first = generate_f6_fresh_challenges(&config, seed(0x51)).expect("batch");
        let second = generate_f6_fresh_challenges(&config, seed(0x51)).expect("same batch");
        assert_eq!(first, second);
        audit_f6_fresh_challenge_batch(&config, &first).expect("regeneration audit");
        assert_eq!(first.public_packet.tasks.len(), 8);
        assert_eq!(first.sealed_oracle.task_truth.len(), 8);
    }

    #[test]
    fn same_seed_with_different_generation_config_has_distinct_item_identity() {
        let first_config = config();
        let mut second_config = config();
        second_config.batch_id = "f6-fixture-batch-2".to_owned();
        let first = generate_f6_fresh_challenges(&first_config, seed(0x51)).expect("first config");
        let second =
            generate_f6_fresh_challenges(&second_config, seed(0x51)).expect("second config");
        assert_eq!(
            first.manifest.seed_commitment,
            second.manifest.seed_commitment
        );
        assert_ne!(first.manifest.config_digest, second.manifest.config_digest);
        assert_ne!(
            first.manifest.item_set_digest,
            second.manifest.item_set_digest
        );
        assert_ne!(
            first.public_packet.tasks[0].item_id,
            second.public_packet.tasks[0].item_id
        );
        assert_ne!(
            first.sealed_oracle.task_truth[0].twin_pair_commitment,
            second.sealed_oracle.task_truth[0].twin_pair_commitment
        );
    }

    #[test]
    fn changed_secret_seed_changes_seed_commitment_and_public_item_set() {
        let config = config();
        let first = generate_f6_fresh_challenges(&config, seed(0x51)).expect("batch A");
        let second = generate_f6_fresh_challenges(&config, seed(0xa7)).expect("batch B");
        assert_ne!(
            first.manifest.seed_commitment,
            second.manifest.seed_commitment
        );
        assert_ne!(
            first.manifest.item_set_digest,
            second.manifest.item_set_digest
        );
        assert_ne!(
            first.public_packet.tasks[0].item_id,
            second.public_packet.tasks[0].item_id
        );
    }

    #[test]
    fn candidate_packet_contains_no_seed_or_hidden_mechanism_fields() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        let debug = format!("{:?}", batch.public_packet);
        assert!(!debug.contains("OpenNorthGate"));
        assert!(!debug.contains("OpenEastGate"));
        assert!(!debug.contains("secret_seed"));
        assert!(!debug.contains("twin_pair"));
        assert!(
            batch
                .sealed_oracle
                .secret_seed
                .iter()
                .any(|byte| *byte != 0)
        );
    }

    #[test]
    fn public_task_exposes_hypothesis_and_terminal_action_ontology_not_selected_truth() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        for task in &batch.public_packet.tasks {
            assert_eq!(
                task.mechanism_hypothesis_ids,
                ["f6.opens_north", "f6.opens_east"]
            );
            assert_eq!(task.terminal_action_ids, ["route.north", "route.east"]);
        }
        let public = format!("{:?}", batch.public_packet);
        assert!(!public.contains("selected_hidden_effect"));
        assert!(!public.contains("counterfactual_twin_effect"));
    }

    #[test]
    fn matched_twins_share_initial_observation_and_mark_ood_plans_infeasible() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        for truth in &batch.sealed_oracle.task_truth {
            assert_ne!(
                truth.selected_hidden_effect,
                truth.counterfactual_twin_effect
            );
            assert!(!truth.twin_optimal_action_sequences.is_empty());
            if truth.selected_hidden_effect == SwitchEffect::OpenNeitherGate {
                assert!(truth.selected_optimal_action_sequences.is_empty());
                assert!(matches!(
                    truth.counterfactual_twin_effect,
                    SwitchEffect::OpenNorthGate | SwitchEffect::OpenEastGate
                ));
            } else {
                assert!(!truth.selected_optimal_action_sequences.is_empty());
                let selected = &truth.selected_optimal_action_sequences[0];
                let twin = &truth.twin_optimal_action_sequences[0];
                assert_eq!(selected[0], HiddenAction::UseSwitch);
                assert_eq!(twin[0], HiddenAction::UseSwitch);
                assert_ne!(selected[1], twin[1]);
            }
        }
    }

    #[test]
    fn selected_and_counterfactual_worlds_share_the_public_initial_observation() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        for truth in &batch.sealed_oracle.task_truth {
            let task = batch
                .public_packet
                .tasks
                .iter()
                .find(|task| task.item_id == truth.item_id)
                .expect("public task cross-reference");
            let selected =
                HiddenMechanicsGame::new(truth.selected_hidden_effect, task.maximum_actions)
                    .expect("selected world");
            let twin =
                HiddenMechanicsGame::new(truth.counterfactual_twin_effect, task.maximum_actions)
                    .expect("counterfactual world");
            assert_eq!(selected.observe(), twin.observe());
            assert_eq!(selected.observe(), task.initial_observation);
        }
    }

    #[test]
    fn tampered_public_packet_or_sealed_truth_fails_regeneration_audit() {
        let config = config();
        let batch = generate_f6_fresh_challenges(&config, seed(0x51)).expect("batch");

        let mut bad_public = batch.clone();
        bad_public.public_packet.tasks[0].maximum_actions += 1;
        assert_eq!(
            audit_f6_fresh_challenge_batch(&config, &bad_public),
            Err(F6FreshGenerationError::RegenerationMismatch)
        );

        let mut bad_oracle = batch;
        bad_oracle.sealed_oracle.task_truth[0].selected_hidden_effect =
            bad_oracle.sealed_oracle.task_truth[0].counterfactual_twin_effect;
        assert_eq!(
            audit_f6_fresh_challenge_batch(&config, &bad_oracle),
            Err(F6FreshGenerationError::RegenerationMismatch)
        );
    }

    #[test]
    fn sealed_out_of_family_control_is_committed_but_absent_from_public_ontology() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        for truth in &batch.sealed_oracle.task_truth {
            assert_eq!(
                truth.out_of_family_control_effect,
                SwitchEffect::OpenNeitherGate
            );
        }
        let public = format!("{:?}", batch.public_packet);
        assert!(!public.contains("OpenNeitherGate"));
        assert!(!public.contains("no-gate"));
        let mut tampered = batch.clone();
        tampered.sealed_oracle.task_truth[0].out_of_family_control_effect =
            SwitchEffect::OpenNorthGate;
        assert_eq!(
            audit_f6_fresh_challenge_batch(&config(), &tampered),
            Err(F6FreshGenerationError::RegenerationMismatch)
        );
    }

    #[test]
    fn every_published_task_digest_and_manifest_binding_recomputes() {
        let batch = generate_f6_fresh_challenges(&config(), seed(0x51)).expect("batch");
        for task in &batch.public_packet.tasks {
            assert_eq!(task.payload_digest, public_task_digest(task));
            assert_eq!(
                task.initial_observation.remaining_actions,
                task.maximum_actions
            );
        }
        assert_eq!(
            batch.public_packet.packet_digest,
            public_packet_digest(&batch.public_packet)
        );
        assert_eq!(
            batch.sealed_oracle.oracle_digest,
            sealed_oracle_digest(&batch.sealed_oracle)
        );
        assert_eq!(
            batch.manifest.manifest_digest,
            manifest_digest(&batch.manifest)
        );
        assert_eq!(
            batch.manifest.item_set_digest,
            item_set_digest(&batch.public_packet.tasks)
        );
    }

    #[test]
    fn balanced_fresh_cohort_contains_actual_ood_episodes_with_no_success_plan() {
        let mut config = config();
        config.task_count = 6;
        let batch = generate_f6_fresh_challenges(&config, seed(0x51)).expect("batch");
        let selected_ood: Vec<_> = batch
            .sealed_oracle
            .task_truth
            .iter()
            .filter(|truth| truth.selected_hidden_effect == SwitchEffect::OpenNeitherGate)
            .collect();
        assert_eq!(selected_ood.len(), 2);
        for truth in selected_ood {
            assert!(truth.selected_optimal_action_sequences.is_empty());
            assert!(!truth.twin_optimal_action_sequences.is_empty());
            assert_ne!(
                truth.counterfactual_twin_effect,
                SwitchEffect::OpenNeitherGate
            );
        }
        assert!(
            batch.public_packet.tasks.iter().all(|task| {
                task.mechanism_hypothesis_ids == ["f6.opens_north", "f6.opens_east"]
            })
        );
    }

    #[test]
    fn malformed_counts_and_budget_ranges_fail_closed() {
        let mut invalid = config();
        invalid.task_count = 0;
        assert!(matches!(
            generate_f6_fresh_challenges(&invalid, seed(0x51)),
            Err(F6FreshGenerationError::InvalidTaskCount(0))
        ));
        let mut invalid = config();
        invalid.minimum_action_budget = 2;
        assert!(matches!(
            generate_f6_fresh_challenges(&invalid, seed(0x51)),
            Err(F6FreshGenerationError::InvalidActionBudget { .. })
        ));
        let mut invalid = config();
        invalid.maximum_action_budget = 6;
        assert!(matches!(
            generate_f6_fresh_challenges(&invalid, seed(0x51)),
            Err(F6FreshGenerationError::InvalidActionBudget { .. })
        ));
    }
}
