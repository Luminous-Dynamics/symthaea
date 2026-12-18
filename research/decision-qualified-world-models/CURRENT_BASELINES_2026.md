# Current baselines and competitive positioning — 18 December 2026

This is a research map, not a leaderboard. Scores from incompatible tasks, interfaces, model budgets or data splits must not be compared as if they were a common ranking.

## Relevant recent work

### Task-sufficient world models

Feng et al., *Learning Task-Sufficient World Models by Synergizing Agentic Exploration and Structured Modeling* (arXiv:2607.04409, July 2026), argues for compact task-relevant latent representations learned through a closed loop between agentic probing and structured modeling. It reports generalization across skills, object-skill compositions and unseen tasks. DQWM should compare against this principle directly: minimal sufficient state is a better target than maximal reconstruction, but sufficiency must be measured against held-out decisions and interventions.

### Self-evolving world models

Zhang et al., *Self-Evolving World Models for LLM Agent Planning* (arXiv:2606.30639, June 2026), introduces WorldEvolver with episodic memory, mismatch-derived semantic rules and selective foresight while freezing model parameters. It explicitly notes that unreliable foresight can be ignored, misused or degrade decisions. DQWM should not claim novelty for memory-based mismatch adaptation or selective prediction. Its testable addition is independently qualified, scope-bounded, reversible repair with decision-regret and false-promotion accounting.

### Intervention and hidden-state evaluation

*CivWorldBench* (arXiv:2610.16450, October 2026) evaluates association forecasting, hidden-state belief inference and intervention prediction on the same structured multi-agent worlds, with recorded latent states and paired intervention/control/placebo rollouts. Its authors report that strong association forecasts do not reliably imply strong belief inference or intervention prediction, and that effect magnitudes can remain poorly calibrated. This is directly relevant to WMI-17. The public paper describes 475 worlds and 1,900 decision points; the data release was described as in preparation in the paper snapshot.

### Executable symbolic world models

*PatchWorld: Gradient-Free Optimization of Executable World Models* (arXiv:2605.30880, May 2026) induces inspectable belief-state programs from offline trajectories and repairs them through counterexamples. Its reported performance varies by version and evaluation snapshot; compare only against its official code and exact protocol. DQWM should not claim executable programs or CEGIS repair as new. The proposed distinction is explicit decision-sufficiency qualification and independent audit of repaired models.

### Benchmark landscape

The 2026 *Survey of World Model Benchmarks* final snapshot reports 130 benchmarks, 17 with closed-loop interaction and 16 with downstream-outcome metrics. Its target-specific analysis reports 74 control-fidelity/interactive-dynamics benchmarks, of which 6 include closed-loop interaction and 4 include downstream outcome metrics. The counts use different denominators and should not be conflated. This supports a clear gap: many predictive claims are not tested in feedback-driven use.

### General sequential decision-making

Agentick (NeurIPS 2026) proposes 37 procedurally generated tasks across six capability categories, four difficulty levels and five observation modalities, with a Gymnasium-compatible interface. It is a useful broad agent baseline, but DQWM must add model-specific attribution: what did the model know, what did it predict, what action did that change, and what outcome improvement followed?

### Model-based RL baseline

DreamerV3 remains an important cross-domain model-based RL reference, reporting evaluation across eight domains and more than 150 tasks with fixed hyperparameters. It is a broad baseline for generality and sample efficiency, not a direct match for language-agent world-model benchmarks.

## Required comparison families

| Family | Required baseline | What it controls |
|---|---|---|
| Model-free | PPO / SAC / fitted-Q iteration / recurrent policy as appropriate | Whether modeling adds value at all |
| Model-based RL | DreamerV3 or task-appropriate current successor | Learned latent dynamics and planning |
| Explicit planning | POMCP/POMCPOW or exact solver on small cases | Search and belief update quality |
| Symbolic executable | PatchWorld official implementation where interface-compatible | Inspectable belief programs and CEGIS |
| Memory adaptation | WorldEvolver-style episodic + semantic memory + selective foresight | Test-time mismatch adaptation |
| Task-sufficient model | Structured active probing / task-sufficient latent model | Minimal control-relevant state |
| Robust control | Robust POMDP / distributionally robust or risk-sensitive planner | Model uncertainty and tail-risk control |
| Oracle | True simulator state/dynamics, used only as an upper bound | Headroom and attribution |

## Fair-comparison rules

- Match environment version, train/test split, task instances, action interface, observation history and evaluation seeds.
- Match or explicitly report environment interactions, labels, model calls, planner compute, tokens, wall-clock time and hardware.
- Give all methods the same training data and access to the same intervention outcomes.
- Separate zero-shot transfer, few-shot adaptation and online adaptation.
- Do not compare a learned model with privileged state access against a baseline without it.
- Report paired per-seed differences, confidence intervals, effect sizes and full failure distributions.
- Include planner-only, policy-only, no-model, oracle-model and corrupted-model controls.
- Report prediction fidelity and decision utility separately.
- Never promote queued, skipped or incomplete CI as a pass.

## What would count as a real advance?

A defensible result would show that decision-qualified, actively identified, selectively used and reversibly repaired models improve downstream utility over the strongest compatible baselines at matched budgets, while reducing false-safe actions and preserving calibrated coverage under distribution shift. Better prediction scores alone are insufficient.
