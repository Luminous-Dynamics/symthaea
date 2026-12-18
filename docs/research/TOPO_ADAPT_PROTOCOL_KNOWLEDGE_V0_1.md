# TOPO-ADAPT protocol knowledge and acknowledgement semantics — v0.1

**Status:** research reference / known-answer benchmark, not production code.

## 1. Research shift

The previous multi-step fixture treated a delivered message as a new item in a receiver's local history. This slice makes the epistemic consequence of each event explicit. The objects under test are no longer just message counts or delivery flags; they are the local histories each agent can distinguish, the propositions that follow from those histories, and the knowledge depth available to the participants.

The critical distinction is:

SEND != DELIVER != ACK_SENT != ACK_DELIVERED != APPLICATION_COMMIT

A sender observes its own send. A receiver observes a delivery. Neither agent gets to use evaluator-only trace IDs, unreceived messages, or hidden channel outcomes in its local information state. Logical event times order the trace for the checker; they are not exposed as synchronized clocks to either agent in this v0.1 model.

## 2. Formal finite model

A model is a finite set of traces W. Each trace is an ordered sequence of send(message) and deliver(message) events. Every message declares a sender, recipient, semantic purpose, resource debit, and optional prior-delivery precondition.

For agent i, view_i(w) is the ordered sequence of:
- send(m) when i is the declared sender of m;
- deliver(m) when i is the declared recipient of m.

The logical time field validates order but is omitted from the local view. Trace IDs are evaluator-only and omitted.

Indistinguishability is equality of local views:

w ~_i w' iff view_i(w) = view_i(w').

Knowledge is evaluated over the complete admitted trace set:

K_i(phi) holds at w iff phi holds at every w' such that w ~_i w'.

For group {A,B}, common knowledge C_AB(phi) holds iff phi holds at every world in the connected component of w under the union of ~_A and ~_B. This finite-model computation is exact for the manifest's declared worlds; omitted traces can invalidate its conclusions.

## 3. Frozen protocol and counterexample chain

Four messages form a PREPARE / ACK / COMMIT / FINAL_ACK exchange:

1. A sends PREPARE; B may receive it.
2. B may send ACK only after receiving PREPARE; A may receive ACK.
3. A may send COMMIT only after receiving ACK; B may receive COMMIT.
4. B may send FINAL_ACK only after receiving COMMIT; A may receive FINAL_ACK.

The fixture contains three traces:

| Trace | PREPARE | ACK | COMMIT | FINAL_ACK |
|---|---|---|---|---|
| full_delivery | delivered | delivered | delivered | delivered |
| final_ack_lost | delivered | delivered | delivered | sent, not delivered |
| commit_lost | delivered | delivered | sent, not delivered | not sent |

The key local-view relations are:
- B cannot distinguish full_delivery from final_ack_lost: B received COMMIT and sent FINAL_ACK in both.
- A cannot distinguish final_ack_lost from commit_lost: A received ACK, sent COMMIT, and received no FINAL_ACK in both.

This gives a precise finite chain. In full_delivery, A knows that B received COMMIT. But B cannot know that A knows it, because B's view is identical in final_ack_lost, where A does not know. The common-knowledge component reaches commit_lost, where B did not receive COMMIT. Thus the fixture's B_received_commit proposition is not common knowledge even in the full-delivery trace.

This is a small executable witness of the classic coordinated-attack/common-knowledge distinction, not a new theorem. Halpern and Moses formalized how communication transforms distributed knowledge and why uncertain delivery prevents common knowledge in practical systems (JACM 1990, DOI 10.1145/79147.79161). The present artifact adds a local, replayable fixture integrated with this repository's message/resource accounting.

## 4. Resource semantics

A message debit is charged at SEND, whether or not the message is delivered. The fixture uses one unit per message, a total budget of 12 and a protected terminal reserve of 5. Therefore:

| Trace | Sent | Delivered | Debit | Remaining | Reserve |
|---|---:|---:|---:|---:|---|
| full_delivery | 4 | 4 | 4 | 8 | preserved |
| final_ack_lost | 4 | 3 | 4 | 8 | preserved |
| commit_lost | 3 | 2 | 3 | 9 | preserved |

This is intentionally a small deterministic accounting check, not a model of RF energy, network billing, or water-utility economics.

## 5. Research and industry comparison

### Academic state of the art

- **Halpern & Moses (1990):** the foundational epistemic account of knowledge/common knowledge in distributed systems and coordinated attack. This benchmark operationalizes a tiny concrete instance; it does not improve the theorem.
- **Soudijani & Dimitrova (IJCAI 2025):** synthesize joint action and communication policies subject to communication restrictions, optimizing reach-avoid probability. This is a direct policy-synthesis comparator. Do not claim joint action/communication synthesis is novel.
- **Andriushchenko et al. (2026):** combine belief-based and inductive finite-state-controller synthesis for expected-reward POMDPs. This is a compact-controller / anytime synthesis comparator, but not the same multi-agent epistemic objective.
- **Syntropy (2026):** combines multiparty-session-type specifications with LLM-guided protocol refinement and reports high refinement validity. This is a protocol-conformance comparator, not a guarantee about real message delivery or cross-agent knowledge.

### Industry baseline: MQTT v5

MQTT v5 provides concrete transport-level QoS contracts:
- QoS 0: at-most-once, no response and no retry.
- QoS 1: at-least-once with PUBACK; the receiver may send PUBACK once it has accepted ownership and need not have completed onward application delivery.
- QoS 2: an exactly-once message-delivery handshake with additional protocol overhead.

These are valuable delivery baselines, but they do not by themselves establish that a downstream business action committed, that a controller's safety precondition held, or that the other agent knows the action occurred. That semantic contract belongs at the application layer. TOPO-ADAPT should therefore benchmark protocol variants on both transport outcomes and application-level propositions, rather than treating transport QoS as a global safety certificate.

References:
- Halpern & Moses, Knowledge and Common Knowledge in a Distributed Environment, JACM 37(3), 1990. https://doi.org/10.1145/79147.79161
- Soudijani & Dimitrova, Synthesis of Communication Policies for Multi-Agent Systems Robust to Communication Restrictions, IJCAI 2025. https://www.ijcai.org/proceedings/2025/30
- Andriushchenko et al., Search and explore: symbiotic policy synthesis in POMDPs, 2026. https://doi.org/10.1007/s10703-025-00488-z
- Li, Hou & Yoshida, Specification-Guided Synthesis of Deadlock-Free Communication Protocol Refinements with Large Language Models, arXiv:2607.27964, 2026. https://arxiv.org/abs/2607.27964
- OASIS, MQTT Version 5.0, https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html

## 6. Benchmark targets

The first target is correctness, not throughput:

| Measure | v0.1 evidence | Research target for expanded suite |
|---|---|---|
| Knowledge soundness | Exact labels on 3 traces | 0 false-positive K_i / common-knowledge labels across mutation-generated traces |
| Trace integrity | Causal send/deliver and endpoint checks | 100% rejection of malformed, replayed, stale, duplicated and out-of-order events |
| Robust safety | Finite declared trace set | 0 unsafe commits over every admitted loss/delay/reorder/duplicate trace |
| Resource accounting | Debit-on-send, reserve | Exact worst-case byte, energy, retry, queue and reserve receipts |
| Synthesis | Not implemented here | Smallest verified local controller, plus an explicit UNKNOWN on caps |
| Scalability | Three traces, two agents | Publish exact state/trace/quotient growth curves; do not hide exponential blow-up |
| Runtime | Not benchmarked | Report median/p95 and memory separately for validation, partitioning, formula evaluation and synthesis |

Useful performance comparators include fire-and-forget, single ACK, two-phase commit-style exchange, bounded retry with deduplication, MQTT QoS 0/1/2-style transport, and a session-type-checked protocol. All must be run on identical frozen traces and application semantics.

## 7. How to outperform SOTA responsibly

A credible research path is to combine four layers without conflating their guarantees:

1. **Protocol type/conformance:** validate that messages appear in legal order and cannot deadlock under the declared session model.
2. **Epistemic verification:** compute which facts each local history actually entails; explicitly measure mutual-knowledge depth and common-knowledge failure.
3. **Robust viability:** require every admitted trace to preserve service constraints, resource reserves and a safe fallback, irrespective of whether the controller can infer the hidden channel state.
4. **Counterexample-guided synthesis:** generate compact local controllers, verify them independently, and refine only distinctions actually present in agent-local views. Preserve UNKNOWN when the search cap is exhausted.

This is stronger than optimizing packet success or expected reward alone, but only if each layer is evaluated against its own matched baseline. A practical headline result would be: same or better service completion than a chosen industrial baseline, zero false knowledge / unsafe commits over the published adversarial trace suite, fewer bytes/retries or lower worst-case resource use, and independently replayable counterexamples. No such comparative performance result exists yet.

## 8. Scope and limitations

- Two agents, fixed message catalog, finite set of explicit traces.
- No probability model, arbitrary asynchronous schedule generator, cryptographic authenticity, clock synchronization, or production network stack.
- No theorem proving over arbitrary protocol executions.
- No claim that finite common knowledge is universally impossible under all assumptions; the exhibited result is for this admitted finite model and loss uncertainty.
- No production controller, water system, physical actuation, safety certification or industrial performance claim.

## 9. Reproduction

Run the verifier and unit tests with Python 3:

    python3 tools/topo-adapt-benchmark/reference/verify_protocol_knowledge_fixture.py
    python3 -m unittest discover -s tools/topo-adapt-benchmark/reference -p 'test_protocol_knowledge_fixture.py' -v
