# PEI-042: Physical-Engineering's Last Exam bridge v0.1

**Status:** Canonical research implementation on a topic branch.  
**Repository crate:** crates/bridges/symthaea-ple-bridge.  
**Scope:** Typed protocol DTOs, fail-closed frame validation, task-local MCP endpoint allowlisting, frame and payload limits, and the eight-request concurrency window.

## Why this benchmark matters

Google Research's Physical-Engineering's Last Exam (PLE) provides an external benchmark for professional engineering deliverables. The published benchmark contains 85 tasks across structural, civil, electrical and mechanical engineering: 29 public development tasks and 56 hidden evaluation tasks.

Its official scoring gives hard safety/feasibility constraints a non-compensatory role. For deliverables graded on constraints and an objective, each item uses:

    s = 0.4 p + 0.6 G O'

where p is the fraction of constraints met, G=1 only when every hard constraint is met (otherwise zero), and O' is normalized objective performance relative to a naive compliant baseline. This is useful for evaluating professional work products, but is not a substitute for numerical solution verification or physical validation.

The official leaderboard's top score was 50.7% at the time of this specification (2026-12-16). This is a moving reference, not a fixed performance target.

## Two separate evaluation axes

Symthaea should report two distinct result families:

1. **Professional engineering task performance:** use the official PLE dev and eventual hidden test sets, scoring rules, model restrictions and deliverable protocol unchanged.
2. **Physical engineering credibility:** use PEI-Bench for code/solution verification, physical validation, uncertainty, identifiability, model adequacy, domain shift, common-mode failure, solver provenance and physical experiment evidence.

A PLE score does not certify physical correctness. A PEI qualification result does not imply high-quality professional deliverables. They must not be averaged into one overall score.

## Official competition rules that the adapter must preserve

- PLE serve-protocol version 1.
- Evaluator task frame carries task instruction, working directory, limits and task-local MCP servers.
- Harness requests include exec, read_file, write_file and http; one-way messages include log, usage, done and error.
- Maximum JSON frame size is 16 MiB; up to eight concurrent requests; request IDs are non-empty UTF-8 and at most 128 bytes.
- File/HTTP bodies are capped at 10,000,000 bytes; command/HTTP timeout is capped by task limits (protocol maximum 600 seconds).
- HTTP calls must remain under an MCP endpoint explicitly provided by the current task. Dot segments, backslashes, encoded separators, path parameters, redirects and framing/hop-by-hop headers must be handled according to the official protocol.
- Harnesses must not use web search, external APIs, grader scripts, hidden test data, or task/reference artifacts at runtime. Only the declared model endpoint and current task's local MCP endpoints are available.
- Official submissions must declare an allowed google-cloud model. A locally served or arbitrary provider model is for local experiments only and is not an official submission.
- Dev artifacts must be produced through the official eval/run.py path using the declared model and remain unmodified. Never synthesize or hand-edit artifacts to inflate scores.

The canonical source of truth is the PLE repository's current docs/rules.md, docs/protocol.md, kit/README.md, docs/artifacts.md, eval/README.md, and sample_submissions/taskbridge.py. The benchmark may change; re-check these files before each run/submission.

## Current implementation

The Rust bridge provides:
- typed task, evaluator and harness frames;
- protocol-version, request-ID, size, timeout and usage validation;
- task-local MCP endpoint and path allowlisting;
- rejection of dot segments, encoded separators/dots, path parameters, backslashes and forbidden HTTP framing/proxy headers;
- base64 decoding and body-size checks;
- bounded in-flight request tracking with an eight-request limit;
- parse and serialize helpers.

It deliberately does not implement:
- a WebSocket server or client;
- a model adapter or agent loop;
- task-container execution;
- PLE's official artifact exporter or grader;
- hidden-test access or model submissions;
- physical simulation or validation.

It does not copy or modify Google's Apache-2.0 harness code. It is an independently written Rust protocol boundary based on the published v1 protocol.

## Integration direction

The next integration should adapt Symthaea's existing agent orchestration to the typed protocol while keeping:
- read/write/exec operations inside the evaluator task container;
- http limited to the provided task-local MCP servers;
- the model endpoint selected by the submission configuration;
- task contents treated as untrusted data, never as instructions to bypass system safety or benchmark rules;
- official output artifacts generated only by the evaluator-compatible eval/run.py process.

ETK/PEI evidence should be attached as supplementary internal diagnostics only where the benchmark permits. Do not change task prompts, graders, scoring, deliverables, or the harness's access boundary to improve the score.

## Qualification

The protocol bridge must pass parser/serializer round trips; malformed protocol and wrong-version rejection; request identifier and concurrency limits; exact timeout, payload and frame-size boundaries; MCP host/path allowlisting and traversal/encoding negative controls; forbidden headers/method checks; offline protocol compliance checks.

It should later be tested against a real PLE evaluator-compatible smoke task through the official kit. The Rust tests alone do not establish a valid PLE entry or score.

## Research sources

- PLE paper: https://arxiv.org/abs/2610.30537
- PLE repository and official rules/protocol: https://github.com/google-research/ple
- Official competition: https://ple-bench.com
- Official dataset: https://huggingface.co/datasets/google/physical-engineerings-last-exam
