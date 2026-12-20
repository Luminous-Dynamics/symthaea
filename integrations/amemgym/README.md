# MACE ↔ AMemGym bridge v0.1

**Status:** Python `BaseAgent` shim and JSONL process boundary implemented; tests use a synthetic Rust-sidecar stand-in. This is not yet a live MACE service or an official AMemGym benchmark run.

## Pinned external contract

Target AMemGym repository: `AGI-Eval-Official/amemgym`, commit `ffcd18857a3e2b2c61f00730ebdec676e27d3e87`.

`amemgym.assistants.base.BaseAgent` requires exactly: `reset()`, `act(obs: str) -> str`, `add_msgs(msgs: list)`, `load_state(local_dir: str)`, `save_state(local_dir: str)`, and `answer_question(question: str)`. The pinned overall runner calls `act` for interactive turns, `add_msgs` only for off-policy transcript replay, saves state after each period, loads prior period state when available, and calls `answer_question` after the period's interactions. `answer_question` must not mutate memory.

Reference files at the pinned commit:
- `src/amemgym/assistants/base.py`
- `src/amemgym/assistants/__init__.py`
- `src/amemgym/env/sample_interactions.py`
- `src/amemgym/eval/overall.py`

## Boundary design

`mace_bridge_agent.py` is a thin Python compatibility shim. It launches one local Rust sidecar process with `shell=False`, exchanges versioned newline-delimited JSON, validates request IDs and response envelopes, applies a per-request timeout, and rejects malformed responses. The sidecar owns MACE memory state and policy execution; this shim does not add another memory backend.

Only public `BaseAgent` observations, messages, questions, state paths and an allow-listed non-secret policy/model configuration are sent. State paths are constrained to the current AMemGym item output directory. No `user_profile`, latent state, future observations, expected answer, gold state, judge labels or evaluator receipts are forwarded. API credentials are not serialized; the sidecar obtains credentials from its own process environment. The adapter has no background reader thread; it polls the pipe with a deadline and uses a process finalizer so AMemGym's lack of a `close()` hook does not leave one sidecar running per completed profile.

### Operations

| Operation | Request payload | Required result |
|---|---|---|
| `initialize` | agent name, policy digest, allow-listed model/memory settings | `ready: true` |
| `reset` | `scope: episode_only`, `preserve_long_term_memory: true` | `status: ok`, `preserved_long_term_memory: true` |
| `act` | exact observation string, `mutation_allowed: true` | `output: string` |
| `add_msgs` | exact role/content messages, `mutation_allowed: true` | `ingested_count` equal to input length |
| `answer_question` | question, `mutation_allowed: false` | `output`, usage object, `mutation_performed: false`, matching valid `state_before_sha256` and `state_after_sha256` |
| `save_state` / `load_state` | harness-provided `local_dir` | `status: ok`; save also returns state SHA-256 |
| `shutdown` | empty object | acknowledged close |

Each request/response envelope uses `protocol_version: mace_amemgym_jsonl_v1`, a monotonically increasing `request_id`, `operation`, `payload`, and an `ok` boolean. Successful responses contain an object `result`; failures contain `{code, message}` under `error`. Stdout is protocol-only; the sidecar should write diagnostics to stderr.

## Registering with AMemGym

Install this adapter into the AMemGym environment (or add the Symthaea repository root to `PYTHONPATH`). From the pinned AMemGym checkout, apply the included patch:

```bash
git apply /path/to/symthaea/integrations/amemgym/patches/0001-register-mace-bridge.patch
export PYTHONPATH="/path/to/symthaea:${PYTHONPATH:-}"
```

The patch adds the import and one `mace-bridge` factory case to the pinned `amemgym/assistants/__init__.py`. The equivalent minimal registration is:

```python
from integrations.amemgym.mace_bridge_agent import MaceAmemGymBridgeAgent

# inside create_agent(agent_config, output_dir, item=None):
case "mace-bridge":
    return MaceAmemGymBridgeAgent(agent_config, output_dir=output_dir)
```

Example config `mace_agent_config.example.json` uses a command array. Replace the example executable with the built sidecar path and supply secrets only through the sidecar's environment.

## Evaluation lanes

1. **Official on-policy reproduction:** use the exact AMemGym dataset/config/model/simulator/scoring release and run the MACE arm as an additional candidate. Preserve Native, AWI, AWE and RAG unchanged.
2. **Official off-policy replay:** same frozen transcript replay, reported separately from on-policy because the candidate no longer changes what the simulated user reveals.
3. **MACE-specific extension:** consent, refusal, unnecessary questions, privacy and stale-state checks. Never use these extra metrics to rewrite official AMemGym scores.

The pinned simulator's follow-up generator deliberately forbids disclosure of tracked schema values and does not allow early stopping. Therefore official interaction count is not a naturalistic user-burden metric. Measure refusal/disengagement and disclosure pressure only in a separately labelled MACE extension with a modified simulator contract.

The pinned `overall.py` substitutes a random choice when candidate JSON parsing fails and logs `json_error` internally, while the top-level metric file omits the error rate. Preserve the official score path for exact reproduction, but separately report malformed output count/rate; never treat a random fallback as a valid candidate answer in MACE-specific validity analysis.

## Local Ollama transcript runtime

The stacked Rust sidecar PR adds an experimental executable named `mace-amemgym-ollama-sidecar`. It uses Symthaea's existing `OllamaBackend` and SQLite-backed `ConversationMemory` APIs. Build it from the repository root with:

```bash
cargo build --manifest-path integrations/amemgym/sidecar-rs/Cargo.toml --bin mace-amemgym-ollama-sidecar
export SYMTHAEA_OLLAMA_URL=http://127.0.0.1:11434
```

The AMemGym agent factory passes its output directory to the Python shim, which exports that directory as `MACE_AMEMGYM_STATE_ROOT`. The Rust runtime then constrains persisted state beneath that root.

**Important trust boundary:** this is a transcript-memory baseline, not the MACE verified-evidence ledger. Retrieved transcript snippets are prominently marked unverified and treated as quoted data. They cannot establish source authority, validity, permission or provenance, and this runtime has no external tool/side-effect interface. The token-usage object explicitly marks token counts unavailable because Symthaea's current `LLMBackend` returns generated text without provider usage telemetry. Do not compare its raw cost figures with providers that expose token accounting unless the missing telemetry is independently measured.

The verified evidence ingress, current-use revalidation and exact-context evidence link remain separate capabilities. This runtime does not convert conversation history into verified evidence and does not claim full MACE integration.

## Run adapter tests

```bash
python -m unittest discover -s integrations/amemgym/tests -v
python -m py_compile integrations/amemgym/mace_bridge_agent.py
```

Current tests cover process startup/initialization, credential stripping, reset semantics, exact observation forwarding, message ingestion, read-only answer calls with unchanged state commitments, state save/load and path confinement, process cleanup and invalid command rejection. They use a synthetic local sidecar and do not prove that a production MACE sidecar exists or is correct.