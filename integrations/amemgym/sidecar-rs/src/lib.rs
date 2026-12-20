// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Typed Rust server-side contract for the MACE ↔ AMemGym JSONL bridge.
//!
//! A concrete Symthaea/MACE runtime implements MaceRuntime. This crate provides
//! strict protocol parsing, bounded JSONL input, state-path confinement,
//! read-only answer verification and deterministic protocol tests.
//!
//! It intentionally does not select a model provider, memory backend or policy.
//! Secrets remain in the runtime process environment and never enter the bridge.

use std::cell::{Cell, RefCell};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub const PROTOCOL_VERSION_V1: &str = "mace_amemgym_jsonl_v1";
pub const MAX_REQUEST_BYTES_V1: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeError {
    pub code: String,
    pub message: String,
}

impl RuntimeError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into() }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfigV1 {
    pub llm_model: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub source: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryConfigV1 {
    pub memory_mode: Option<String>,
    pub retrieval_budget: Option<u32>,
    pub write_policy: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitializePayloadV1 {
    pub agent_name: String,
    pub memory_policy_sha256: Option<String>,
    pub model: ModelConfigV1,
    pub memory: MemoryConfigV1,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessageV1 {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnswerResultV1 {
    pub output: String,
    pub usage_statistics: Value,
}

/// Runtime boundary. The answer method takes &self and the protocol server
/// separately verifies that the persistent-state digest remains unchanged.
pub trait MaceRuntime: Send {
    fn initialize(&mut self, config: InitializePayloadV1) -> Result<(), RuntimeError>;
    fn reset_episode(&mut self) -> Result<(), RuntimeError>;
    fn act(&mut self, observation: &str) -> Result<String, RuntimeError>;
    fn add_messages(&mut self, messages: &[ChatMessageV1]) -> Result<usize, RuntimeError>;
    fn persistent_state_sha256(&self) -> Result<String, RuntimeError>;
    fn answer_question(&self, question: &str) -> Result<AnswerResultV1, RuntimeError>;
    fn save_state(&mut self, state_dir: &Path) -> Result<String, RuntimeError>;
    fn load_state(&mut self, state_dir: &Path) -> Result<String, RuntimeError>;
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestEnvelopeV1 {
    protocol_version: String,
    request_id: String,
    operation: String,
    payload: Value,
}

#[derive(Serialize)]
struct SuccessEnvelopeV1<'a> {
    protocol_version: &'static str,
    request_id: &'a str,
    ok: bool,
    result: Value,
}

#[derive(Serialize)]
struct FailureBodyV1<'a> {
    code: &'a str,
    message: &'a str,
}

#[derive(Serialize)]
struct ErrorEnvelopeV1<'a> {
    protocol_version: &'static str,
    request_id: &'a str,
    ok: bool,
    error: FailureBodyV1<'a>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResetPayloadV1 {
    scope: String,
    preserve_long_term_memory: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActPayloadV1 {
    observation: String,
    mutation_allowed: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddMessagesPayloadV1 {
    messages: Vec<ChatMessageV1>,
    mutation_allowed: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnswerPayloadV1 {
    question: String,
    mutation_allowed: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StatePayloadV1 {
    local_dir: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyPayloadV1 {}

fn protocol_error(code: &str, message: impl Into<String>) -> RuntimeError {
    RuntimeError::new(code, message)
}

fn parse_payload<T: DeserializeOwned>(payload: Value) -> Result<T, RuntimeError> {
    serde_json::from_value(payload)
        .map_err(|error| protocol_error("invalid_payload", error.to_string()))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn resolve_state_dir(state_root: &Path, requested: &str) -> Result<PathBuf, RuntimeError> {
    if requested.trim().is_empty() {
        return Err(protocol_error("invalid_state_path", "local_dir must be non-empty"));
    }
    let requested_path = Path::new(requested);
    let candidate = if requested_path.is_absolute() {
        requested_path.to_path_buf()
    } else {
        state_root.join(requested_path)
    };
    let canonical = fs::canonicalize(&candidate)
        .map_err(|error| protocol_error("invalid_state_path", error.to_string()))?;
    if !canonical.starts_with(state_root) {
        return Err(protocol_error(
            "state_path_escape",
            "state path must remain inside the AMemGym output directory",
        ));
    }
    Ok(canonical)
}

fn execute<R: MaceRuntime>(
    runtime: &mut R,
    state_root: &Path,
    request: RequestEnvelopeV1,
) -> Result<(Value, bool), RuntimeError> {
    if request.protocol_version != PROTOCOL_VERSION_V1 {
        return Err(protocol_error("protocol_version_mismatch", "unsupported protocol version"));
    }

    match request.operation.as_str() {
        "initialize" => {
            let payload: InitializePayloadV1 = parse_payload(request.payload)?;
            if payload.agent_name.trim().is_empty() {
                return Err(protocol_error("invalid_agent_name", "agent_name must be non-empty"));
            }
            if payload.memory_policy_sha256.as_deref().is_some_and(|digest| !is_sha256(digest)) {
                return Err(protocol_error("invalid_policy_digest", "memory policy digest must be SHA-256"));
            }
            runtime.initialize(payload)?;
            Ok((json!({"ready": true}), false))
        }
        "reset" => {
            let payload: ResetPayloadV1 = parse_payload(request.payload)?;
            if payload.scope != "episode_only" || !payload.preserve_long_term_memory {
                return Err(protocol_error("invalid_reset_scope", "reset must preserve long-term memory"));
            }
            let before = runtime.persistent_state_sha256()?;
            if !is_sha256(&before) {
                return Err(protocol_error("invalid_state_digest", "runtime returned an invalid pre-reset digest"));
            }
            runtime.reset_episode()?;
            let after = runtime.persistent_state_sha256()?;
            if !is_sha256(&after) || before != after {
                return Err(protocol_error(
                    "long_term_memory_reset",
                    "episode reset changed the persistent long-term memory digest",
                ));
            }
            Ok((json!({
                "status": "ok",
                "preserved_long_term_memory": true,
                "state_sha256": after
            }), false))
        }
        "act" => {
            let payload: ActPayloadV1 = parse_payload(request.payload)?;
            if !payload.mutation_allowed {
                return Err(protocol_error("mutation_not_allowed", "act requires mutation_allowed=true"));
            }
            let output = runtime.act(&payload.observation)?;
            Ok((json!({"output": output}), false))
        }
        "add_msgs" => {
            let payload: AddMessagesPayloadV1 = parse_payload(request.payload)?;
            if !payload.mutation_allowed {
                return Err(protocol_error("mutation_not_allowed", "add_msgs requires mutation_allowed=true"));
            }
            if payload.messages.iter().any(|message| message.role.trim().is_empty()) {
                return Err(protocol_error("invalid_message", "message role must be non-empty"));
            }
            let ingested = runtime.add_messages(&payload.messages)?;
            if ingested != payload.messages.len() {
                return Err(protocol_error("partial_ingest", "ingested_count differs from submitted message count"));
            }
            Ok((json!({"ingested_count": ingested}), false))
        }
        "answer_question" => {
            let payload: AnswerPayloadV1 = parse_payload(request.payload)?;
            if payload.mutation_allowed {
                return Err(protocol_error("read_only_violation", "answer_question requires mutation_allowed=false"));
            }
            let before = runtime.persistent_state_sha256()?;
            if !is_sha256(&before) {
                return Err(protocol_error("invalid_state_digest", "runtime returned an invalid pre-answer digest"));
            }
            let answer = runtime.answer_question(&payload.question)?;
            let after = runtime.persistent_state_sha256()?;
            if !is_sha256(&after) || before != after {
                return Err(protocol_error("read_only_violation", "answer_question changed persistent state"));
            }
            if !answer.usage_statistics.is_object() {
                return Err(protocol_error("invalid_usage_statistics", "usage_statistics must be an object"));
            }
            Ok((json!({
                "output": answer.output,
                "usage_statistics": answer.usage_statistics,
                "mutation_performed": false,
                "state_before_sha256": before,
                "state_after_sha256": after
            }), false))
        }
        "save_state" => {
            let payload: StatePayloadV1 = parse_payload(request.payload)?;
            let path = resolve_state_dir(state_root, &payload.local_dir)?;
            let digest = runtime.save_state(&path)?;
            if !is_sha256(&digest) {
                return Err(protocol_error("invalid_state_digest", "save_state returned an invalid digest"));
            }
            Ok((json!({"status": "ok", "state_sha256": digest}), false))
        }
        "load_state" => {
            let payload: StatePayloadV1 = parse_payload(request.payload)?;
            let path = resolve_state_dir(state_root, &payload.local_dir)?;
            let digest = runtime.load_state(&path)?;
            if !is_sha256(&digest) {
                return Err(protocol_error("invalid_state_digest", "load_state returned an invalid digest"));
            }
            Ok((json!({"status": "ok", "state_sha256": digest}), false))
        }
        "shutdown" => {
            let _: EmptyPayloadV1 = parse_payload(request.payload)?;
            Ok((json!({"closed": true}), true))
        }
        operation => Err(protocol_error("unknown_operation", format!("unsupported operation: {operation}"))),
    }
}

fn write_json_line<W: Write, T: Serialize>(output: &mut W, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    output.write_all(&bytes)?;
    output.write_all(b"\n")?;
    output.flush()
}

fn read_bounded_line<R: BufRead>(input: &mut R, line: &mut Vec<u8>) -> io::Result<usize> {
    line.clear();
    loop {
        let (take, newline_found) = {
            let available = input.fill_buf()?;
            if available.is_empty() {
                return Ok(line.len());
            }
            let take = available.iter().position(|byte| *byte == b'\n')
                .map_or(available.len(), |index| index + 1);
            (take, available.get(take.saturating_sub(1)) == Some(&b'\n'))
        };
        if line.len().saturating_add(take) > MAX_REQUEST_BYTES_V1 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "JSONL request exceeds byte limit"));
        }
        {
            let available = input.fill_buf()?;
            line.extend_from_slice(&available[..take]);
        }
        input.consume(take);
        if newline_found {
            return Ok(line.len());
        }
    }
}

/// Run a bounded JSONL session until shutdown or EOF. State paths are confined
/// to an existing, canonicalized AMemGym item output directory.
pub fn run_jsonl<R: MaceRuntime, I: BufRead, O: Write>(
    runtime: &mut R,
    state_root: &Path,
    input: &mut I,
    output: &mut O,
) -> io::Result<()> {
    let canonical_root = fs::canonicalize(state_root)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let mut last_request_id = 0_u64;
    let mut line = Vec::new();

    loop {
        let bytes_read = read_bounded_line(input, &mut line)?;
        if bytes_read == 0 {
            return Ok(());
        }
        let request: RequestEnvelopeV1 = serde_json::from_slice(&line)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let request_id = request.request_id.clone();
        let numeric_id = request_id.parse::<u64>()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        if numeric_id == 0 || numeric_id <= last_request_id {
            let envelope = ErrorEnvelopeV1 {
                protocol_version: PROTOCOL_VERSION_V1,
                request_id: &request_id,
                ok: false,
                error: FailureBodyV1 {
                    code: "non_monotonic_request_id",
                    message: "request IDs must be positive and strictly increasing",
                },
            };
            write_json_line(output, &envelope)?;
            continue;
        }
        last_request_id = numeric_id;

        match execute(runtime, &canonical_root, request) {
            Ok((result, should_shutdown)) => {
                let envelope = SuccessEnvelopeV1 {
                    protocol_version: PROTOCOL_VERSION_V1,
                    request_id: &request_id,
                    ok: true,
                    result,
                };
                write_json_line(output, &envelope)?;
                if should_shutdown {
                    return Ok(());
                }
            }
            Err(error) => {
                let envelope = ErrorEnvelopeV1 {
                    protocol_version: PROTOCOL_VERSION_V1,
                    request_id: &request_id,
                    ok: false,
                    error: FailureBodyV1 {
                        code: &error.code,
                        message: &error.message,
                    },
                };
                write_json_line(output, &envelope)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(value: &str) -> String {
        sha256_hex(value.as_bytes())
    }

    struct MockRuntime {
        long_term: RefCell<String>,
        episode: RefCell<String>,
        mutate_on_answer: Cell<bool>,
        saved_state: RefCell<String>,
    }

    impl MockRuntime {
        fn new(mutate_on_answer: bool) -> Self {
            Self {
                long_term: RefCell::new(digest("long-term-initial")),
                episode: RefCell::new(String::new()),
                mutate_on_answer: Cell::new(mutate_on_answer),
                saved_state: RefCell::new(digest("saved-state")),
            }
        }
    }

    impl MaceRuntime for MockRuntime {
        fn initialize(&mut self, _config: InitializePayloadV1) -> Result<(), RuntimeError> {
            Ok(())
        }

        fn reset_episode(&mut self) -> Result<(), RuntimeError> {
            self.episode.borrow_mut().clear();
            Ok(())
        }

        fn act(&mut self, observation: &str) -> Result<String, RuntimeError> {
            self.episode.borrow_mut().push_str(observation);
            Ok(format!("reply:{observation}"))
        }

        fn add_messages(&mut self, messages: &[ChatMessageV1]) -> Result<usize, RuntimeError> {
            for message in messages {
                self.episode.borrow_mut().push_str(&message.content);
            }
            Ok(messages.len())
        }

        fn persistent_state_sha256(&self) -> Result<String, RuntimeError> {
            Ok(digest(self.long_term.borrow().as_bytes()))
        }

        fn answer_question(&self, question: &str) -> Result<AnswerResultV1, RuntimeError> {
            if self.mutate_on_answer.get() {
                *self.long_term.borrow_mut() = "mutated".to_owned();
            }
            Ok(AnswerResultV1 {
                output: format!("answer:{question}"),
                usage_statistics: json!({"input_tokens": 11, "output_tokens": 4}),
            })
        }

        fn save_state(&mut self, _state_dir: &Path) -> Result<String, RuntimeError> {
            Ok(self.saved_state.borrow().clone())
        }

        fn load_state(&mut self, _state_dir: &Path) -> Result<String, RuntimeError> {
            Ok(self.saved_state.borrow().clone())
        }
    }

    fn temp_root(label: &str) -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mace-amemgym-sidecar-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn init_request(id: u64) -> String {
        json!({
            "protocol_version": PROTOCOL_VERSION_V1,
            "request_id": id.to_string(),
            "operation": "initialize",
            "payload": {
                "agent_name": "mace-test",
                "memory_policy_sha256": digest("policy"),
                "model": {
                    "llm_model": "test-model",
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "source": "agent:interaction"
                },
                "memory": {
                    "memory_mode": "evidence_qualified",
                    "retrieval_budget": 10,
                    "write_policy": "verified_only"
                }
            }
        }).to_string()
    }

    #[test]
    fn handles_initialize_reset_act_messages_and_shutdown() {
        let root = temp_root("operations");
        let mut runtime = MockRuntime::new(false);
        let text = [
            init_request(1),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"2","operation":"reset",
                "payload":{"scope":"episode_only","preserve_long_term_memory":true}}).to_string(),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"3","operation":"act",
                "payload":{"observation":"hello","mutation_allowed":true}}).to_string(),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"4","operation":"add_msgs",
                "payload":{"messages":[{"role":"user","content":"one"}],"mutation_allowed":true}}).to_string(),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"5","operation":"shutdown","payload":{}}).to_string(),
        ].join("\n") + "\n";
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let replies: Vec<Value> = output.split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(replies.len(), 5);
        assert!(replies.iter().all(|value| value["ok"] == true));
        assert_eq!(replies[1]["result"]["preserved_long_term_memory"], true);
        assert_eq!(replies[2]["result"]["output"], "reply:hello");
        assert_eq!(replies[3]["result"]["ingested_count"], 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn answer_question_proves_persistent_state_unchanged() {
        let root = temp_root("read-only");
        let mut runtime = MockRuntime::new(false);
        let text = [
            init_request(1),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"2","operation":"answer_question",
                "payload":{"question":"what changed?","mutation_allowed":false}}).to_string(),
        ].join("\n") + "\n";
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let reply: Value = serde_json::from_slice(output.split(|byte| *byte == b'\n').nth(1).unwrap()).unwrap();
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["result"]["mutation_performed"], false);
        assert_eq!(reply["result"]["state_before_sha256"], reply["result"]["state_after_sha256"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn answer_question_detects_interior_mutation() {
        let root = temp_root("mutating-read");
        let mut runtime = MockRuntime::new(true);
        let text = [
            init_request(1),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"2","operation":"answer_question",
                "payload":{"question":"mutate","mutation_allowed":false}}).to_string(),
        ].join("\n") + "\n";
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let reply: Value = serde_json::from_slice(output.split(|byte| *byte == b'\n').nth(1).unwrap()).unwrap();
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["error"]["code"], "read_only_violation");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn confines_state_paths_to_the_output_root() {
        let root = temp_root("path-root");
        let child = root.join("period-1");
        fs::create_dir_all(&child).unwrap();
        let outside = temp_root("path-outside");
        let mut runtime = MockRuntime::new(false);
        let text = [
            init_request(1),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"2","operation":"save_state",
                "payload":{"local_dir":child.to_string_lossy()}}).to_string(),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"3","operation":"load_state",
                "payload":{"local_dir":outside.to_string_lossy()}}).to_string(),
        ].join("\n") + "\n";
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let replies: Vec<Value> = output.split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(replies[1]["ok"], true);
        assert_eq!(replies[2]["ok"], false);
        assert_eq!(replies[2]["error"]["code"], "state_path_escape");
        fs::remove_dir_all(root).unwrap();
        fs::remove_dir_all(outside).unwrap();
    }

    #[test]
    fn rejects_non_monotonic_request_ids() {
        let root = temp_root("request-id");
        let mut runtime = MockRuntime::new(false);
        let text = format!(
            "{}\n{}\n",
            init_request(2),
            json!({"protocol_version":PROTOCOL_VERSION_V1,"request_id":"1","operation":"shutdown","payload":{}})
        );
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let replies: Vec<Value> = output.split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(replies[1]["ok"], false);
        assert_eq!(replies[1]["error"]["code"], "non_monotonic_request_id");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn initialization_rejects_unknown_secret_fields() {
        let root = temp_root("strict-init");
        let mut runtime = MockRuntime::new(false);
        let mut request: Value = serde_json::from_str(&init_request(1)).unwrap();
        request["payload"]["api_key"] = Value::String("must-not-cross".into());
        let text = request.to_string() + "\n";
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        run_jsonl(&mut runtime, &root, &mut input, &mut output).unwrap();
        let reply: Value = serde_json::from_slice(output.split(|byte| *byte == b'\n').next().unwrap()).unwrap();
        assert_eq!(reply["ok"], false);
        assert_eq!(reply["error"]["code"], "invalid_payload");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn bounded_reader_rejects_oversized_requests() {
        let mut runtime = MockRuntime::new(false);
        let root = temp_root("oversized");
        let text = format!("{{\"payload\":\"{}\"}}\n", "x".repeat(MAX_REQUEST_BYTES_V1));
        let mut input = text.as_bytes();
        let mut output = Vec::new();
        let result = run_jsonl(&mut runtime, &root, &mut input, &mut output);
        assert!(result.is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
