# Symthaea Research: Privacy-First Media Discovery and Recommendation

**Status:** Research proposal / no runtime behavior changed  
**Date:** 2026-12-20  
**Related programme:** Luminous Media universal discovery and household media orchestration.

## 1. Research question

Can Symthaea improve media discovery by understanding a viewer's stated intent and stable preferences without optimizing for compulsive engagement, exposing private viewing history, or inventing availability?

The objective is not to maximize watch time. It is to help a person find something they will be glad they watched, within explicit constraints such as household suitability, budget, runtime, language, accessibility, subscription availability and mood.

A recommender must be useful even when Symthaea is unavailable. The first system is deterministic and explainable; cognition is an optional proposal layer.

## 2. Proposed pipeline

~~~text
User request + explicit household constraints
                    |
                    v
        Typed intent extraction
                    |
                    v
     Deterministic candidate retrieval
                    |
                    v
  Availability / entitlement hard filters
                    |
                    v
 Multi-objective ranking + diversity controls
                    |
                    v
  Explanation + source / confidence receipt
                    |
                    v
             User selection
~~~

Symthaea may assist with intent parsing and candidate explanation. It must not:
- assert that a title is available without an availability observation;
- infer a subscription entitlement from an unverified account assumption;
- modify a household profile without permission;
- purchase, rent, subscribe, or launch a provider action without user confirmation;
- treat predicted satisfaction as a measurement of the user's actual experience.

## 3. Research hypotheses

| ID | Hypothesis | Falsification |
|---|---|---|
| H1 | Structured intent extraction improves constraint satisfaction vs keyword-only search | No improvement on held-out intent set |
| H2 | Explainable multi-objective ranking improves judged relevance without increasing repetition | Preference quality unchanged or diversity falls materially |
| H3 | A local preference profile can outperform a popularity baseline for returning users | No significant held-out improvement |
| H4 | Explicit uncertainty reduces wrong-provider launches and trust failures | No measurable reduction in false availability/action claims |
| H5 | User-controlled profile export/import preserves recommendation quality | Material loss of quality or profile semantics |

## 4. Baselines before novel models

Every experiment compares against:
1. lexical search (BM25 / SQLite FTS or Tantivy baseline);
2. popularity / trending ranking;
3. provider editorial or supplied ranking where legally available;
4. simple user preference filters;
5. transparent weighted ranking without Symthaea;
6. Symthaea-assisted query interpretation/ranking.

No model should be called better than state of the art until it beats named baselines on the same corpus, split, user constraints and evaluation protocol.

## 5. Candidate ranking model

Use hard filters before preferences:
- wrong market or unavailable offer excluded only when evidence is current and sufficiently strong;
- parental/household constraints are hard constraints where explicitly set;
- excluded providers, languages, runtime bands and accessibility requirements are enforced before ranking;
- unknown data remains unknown and is not silently treated as a match.

A first deterministic score can combine normalized factors:

~~~text
score =
  w1 * stated_preference_match
+ w2 * theme_or_creator_match
+ w3 * novelty
+ w4 * household_fit
+ w5 * offer_value
+ w6 * metadata_confidence
- w7 * recent_repetition
- w8 * user_declared_dislike
~~~

Weights are user-visible, bounded and tunable. Availability, entitlement and explicit safety constraints are not soft score terms: they are eligibility gates.

Do not optimize for total watch time, session length, autoplay continuation or ad click-through.

## 6. Symthaea-specific research directions

### A. Typed intent parsing

Map natural-language requests to explicit typed fields:
- mood / tone;
- genre / theme;
- runtime interval;
- language and subtitle preference;
- title/creator/actor references;
- decade or release interval;
- household suitability;
- available provider constraints;
- price ceiling / rental tolerance;
- exclusions.

Emit confidence and unresolved ambiguity. A user should be able to inspect and correct the parsed request.

### B. Local preference memory

Begin with explicit preference vectors and interaction facts:
- liked/disliked;
- watched / not watched;
- saved / removed;
- user-specified creator or theme;
- confidence and provenance.

Experiment with HDC representations only after a simple interpretable feature baseline is established. If an HDC representation is used, measure retrieval quality, profile size, update stability, deletion semantics and privacy leakage against the baseline. Do not use Phi or consciousness-related indicators as a recommendation-quality proxy.

### C. Explainable recommendations

Every result should produce a compact explanation:
- why it matches the current query;
- which explicit preferences contributed;
- which constraints were checked;
- which data is stale or missing;
- which provider offer supports the availability statement;
- which model and dataset version generated the rank.

The explanation is part of the product contract, not post-hoc prose.

### D. Household negotiation

Treat household recommendations as a multi-stakeholder problem. Use explicit constraints and an inspectable compromise:
- preserve each member's private history;
- share only preferences intentionally marked as household-visible;
- identify the reason for a compromise;
- avoid collapsing children's and adults' profiles into one implicit preference vector;
- allow group discovery without exposing private watch history.

### E. Conversational assistant boundary

Natural-language controls may search, filter, explain and prepare a launch intent. Any irreversible or paid action requires an explicit confirmation screen. The assistant is never an authority source for a provider's account state.

## 7. Benchmark protocol

Create a versioned dataset of synthetic and consented preference queries. Keep synthetic, internal and real-user evaluations separate.

| Metric | Target for first research gate |
|---|---:|
| Intent field exact match | ≥ 95% on constrained synthetic suite |
| Hard-constraint violation | 0 on adversarial suite |
| Search Recall@20 | ≥ 95% on curated known-title queries |
| NDCG@10 | ≥ 10% relative improvement over best simple baseline before claiming model value |
| Preference pairwise win rate | ≥ 60% with confidence interval excluding 50% |
| Explanation factuality | 100% of cited facts resolve to source/observation IDs |
| Diversity | No worse than baseline on catalog coverage and intra-list diversity |
| Profile deletion | 100% removal from local active profile and derived cache under test |
| Cross-profile isolation | Zero leakage in negative-control suite |
| Model fallback | Deterministic baseline works when Symthaea is offline |

Targets are proposed gates. A small or synthetic corpus does not establish production superiority. Report sample count, confidence intervals, split construction, demographic/market limitations, and per-user variance.

### Anti-leakage requirements

- Split by household/user, not random interaction row.
- Keep all interactions for one person in one split.
- Prevent future catalog availability from entering historical evaluation.
- Freeze provider snapshot dates and ranking configurations.
- Do not tune thresholds on the final test partition.
- Include negative examples: same-title remakes, wrong seasons, wrong language, stale offers, and unavailable markets.
- Preserve a simple popularity and lexical baseline in every report.

## 8. Privacy and governance boundary

Viewing history can reveal intimate preferences and household patterns. Treat it as private by default.

- Keep raw history local by default.
- Do not export raw episodic memory, internal cognitive state, or identity secrets to external inference providers.
- Use an explicitly minimized remote-safe derived request if remote processing is ever permitted.
- Do not train a global profile from household behavior without explicit opt-in.
- Support inspection, correction, export and deletion.
- Make shared household data a separate consented projection, never a by-product of account membership.
- Treat recommendations as advisory, not as a statement of truth or authority.

## 9. Related work and standards

- Google TV provider integration, media actions, Watch Next and media sessions: https://developer.android.com/training/tv/get-started/google-tv
- Android TV search and discovery: https://developer.android.com/training/tv/discovery
- Apple TV universal search, feeds, entitlement, playback reporting and deep links: https://developer.apple.com/videos/play/tech-talks/509/
- W3C Media Session API: https://www.w3.org/TR/mediasession/
- DVB-I service discovery: https://dvb.org/solutions/service-discovery-metadata/
- EIDR audiovisual identifiers: https://www.eidr.org/
- TMDB API licensing and commercial policy: https://developer.themoviedb.org/docs/faq

These systems provide useful integration precedents. They do not provide universal access to every provider's private catalog or playback state.

## 10. Implementation order

1. Land a provider-neutral query/response contract in the Luminous Media core.
2. Build deterministic search and weighted ranking baselines outside the cognition loop.
3. Add a held-out evaluation harness and anti-leakage tests.
4. Add Symthaea intent parsing behind an optional interface.
5. Compare against baselines; retain the deterministic path if the model does not improve results.
6. Add local profile learning only after deletion, isolation and export semantics are tested.

**Non-claim:** this proposal does not assert that Symthaea is conscious, that HDC is superior to conventional retrieval, or that an unmeasured recommender is state of the art.

## 11. Executable baseline now present in Luminous Media

The coordinating Rust prototype now has two independent conventional baselines: a deterministic lexical matcher and a field-aware BM25 ranker with frozen caller-supplied corpus inputs. It also has evidence-aware exact external identifier resolution.

Symthaea experiments should compare against both baselines on the same frozen catalog snapshot and held-out query set. Do not tune BM25 parameters or Symthaea ranking weights on the final test split. Preserve query tokenization, index version, source snapshot and code commit in every evaluation receipt.

The HDC representation experiment should be downstream of the conventional baselines: compare retrieval quality, memory, latency, update stability, deletion semantics and privacy leakage. An HDC vector by itself is not evidence of better search or user satisfaction.