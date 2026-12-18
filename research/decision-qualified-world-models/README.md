# Decision-Qualified World Models (DQWM)

**Status:** research programme / protocol proposal; no production integration or SOTA claim.

## Thesis

A world model should be evaluated as a decision-support instrument, not only as a predictor. A useful system must:

1. represent uncertainty over plausible mechanisms, not only point predictions;
2. identify what observations cannot distinguish;
3. choose interventions for their expected decision value;
4. preserve supported dependence between latent parameters;
5. abstain when model uncertainty makes an action insufficiently supported;
6. detect prediction–observation mismatch and repair only through reversible, independently qualified changes;
7. demonstrate closed-loop value at matched interaction, compute and information budgets.

The proposed unit of qualification is not a model checkpoint alone. It is a tuple:

`(model, evidence, task family, policy/controller, operating envelope, evaluator, resource budget)`.

A qualification claim applies only to that tuple and its declared envelope. It does not automatically transfer to a new controller, task family, sensor, simulator revision or environment distribution.

## Existing WMI-15A result carried forward

A prior synthetic WMI-15A pilot was reported as 30 replicates and 2,160 rollouts, with 11/11 local tests. The reported pattern was:
- world-model gain was concentrated under high stochasticity (+1.365 reward in the reported condition);
- the learned world model was approximately tied with fitted-Q iteration (FQI);
- adaptation harmed performance in the tested setting;
- corrupted models created a substantial exploitation gap.

These results motivate the next tests; they do not establish external benchmark performance. The raw experiment package, exact commit, seeds, and result digests must be attached before these values are treated as independently reproduced evidence.

## Research modules

| Module | Question | Status |
|---|---|---|
| WMI-12 | Can observationally equivalent models imply different decisions? | Prior synthetic result |
| WMI-13 | When is calibration worth its cost? | Prior exact synthetic result |
| WMI-14 | What is lost by rectangularizing supported dependence? | Prior exact synthetic result |
| WMI-15A | Does a world model add closed-loop value under controlled stochasticity? | Prior synthetic pilot; provenance recheck required |
| WMI-15B | Does factorized structure transfer to unseen compositions? | Protocol + split-integrity fixture |
| WMI-15C | Does belief-state qualification help under partial observability? | Protocol below |
| WMI-15D | Can a model repair itself without unsafe self-promotion? | Protocol below |
| WMI-16 | How should calibration and independent audit budgets be allocated? | Protocol specified |
| WMI-17 | Can paired interventions distinguish association, belief and causal-effect competence? | Protocol below |

## WMI-15B split fixture

The deterministic fixture in `scripts/wmi15b_factorial_split.py` generates 16 four-factor compositions. Eight are assigned to training and eight to test by parity. Every individual factor value and every pairwise combination occurs in training, while every test four-way composition is unseen.

Run:

```bash
python3 research/decision-qualified-world-models/scripts/wmi15b_factorial_split.py --out research/decision-qualified-world-models/results/wmi15b_factorial_split.json
python3 -m unittest discover -s research/decision-qualified-world-models/tests -v
```

The local authoring run passed 4/4 tests. This validates split construction only; no world model was trained or evaluated.

## Core design principles

### 1. Decision sufficiency, not universal model truth

For model family `M`, context `c`, and action `a`, report worst-case regret:

`R_M(a,c) = sup_{m in M} [max_{a'} Q_m(c,a') - Q_m(c,a)]`.

A model family can support a decision at tolerance `epsilon` only if the selected action's regret is within the pre-registered tolerance and all hard constraints pass. A narrow family is not automatically better: its coverage must be tested against held-out and out-of-family truths.

### 2. Separate uncertainty types

Report aleatoric transition noise, epistemic parameter/model uncertainty, observation ambiguity, reward/utility uncertainty, and distribution shift separately. Do not collapse them into one confidence scalar.

### 3. The action-contrast principle

A model can reproduce surface observations while failing to distinguish actions that lead to different outcomes. Measure action-conditional transition discrimination and downstream regret, not only next-observation similarity.

### 4. Reversible repair

A candidate patch is never promoted merely because it explains the mismatch that generated it. It must pass held-out counterexamples, independent audit, scope checks, and rollback tests. The previous qualified model remains available.

### 5. Attribution

Use component ablations and fixed-policy / fixed-controller comparisons to separate world-model contribution from planner, reward model, policy, action decoder and environment effects.

## Benchmark ladder

1. Exact finite fixtures: identifiability, joint-vs-rectangular sets, regret, intervention value.
2. Synthetic controlled POMDPs: stochasticity, partial observation, hidden confounding, model misspecification.
3. Compositional tasks: held-out combinations of known factors and genuinely novel factors.
4. Structured multi-agent interventions: paired control, placebo and intervention rollouts.
5. Established external environments: AgentGym/BALROG, ALFWorld, ScienceWorld, continuous control, and robotics benchmarks where interfaces and licenses permit.
6. Physical or operational evaluation only after simulator-to-real protocols, safety reviews and independent measurement are in place.

## Advancement gates (aspirational, not achieved)

- At least 10% lower decision regret or intervention cost than the strongest applicable baseline at matched utility and resource budgets, with paired confidence intervals excluding zero.
- Joint predictive coverage and calibration reported by task family, horizon and shift type; never hide out-of-family failures in aggregate averages.
- False-safe / false-promotion rates reported with exact or anytime-valid upper confidence bounds.
- At least three materially different environment families before making cross-domain generalization claims.
- Full resource accounting: environment interactions, model calls, planning compute, tokens, wall time, memory and energy when measurable.
- Two independent reproductions before a major superiority claim.

## Reproduction boundary

Prior WMI-12/13/14 results were synthetic research references. WMI-15A is a prior reported pilot whose raw artifacts and exact head must be reattached for independent verification. This folder contains protocols and a split-integrity fixture; it does not claim the future model experiments have been run.

## Related work

See [CURRENT_BASELINES_2026.md](CURRENT_BASELINES_2026.md) and the module protocols. Particularly relevant:
- task-sufficient world models with agentic exploration and structured modeling;
- WorldEvolver's episodic/semantic memory and selective foresight;
- CivWorldBench's paired interventions, hidden-state inference and intervention prediction;
- PatchWorld's executable symbolic belief models and counterexample-guided repair;
- the 2026 world-model benchmark survey's emphasis on closed-loop and downstream-utility evaluation.

## Integration boundary

This research programme is isolated under `research/`. It does not alter production cognitive-loop behavior, authorize actions, or make claims about consciousness. Symthaea may propose and evaluate hypotheses; operational authority and execution remain separately governed.
