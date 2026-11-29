# SDCB decision-switching threshold fixture v1

**Status:** exact-rational decision geometry authored as an isolated benchmark adapter. Rust compilation, hosted CI and full policy-oracle composition remain pending.

## Motivation

Dronavajjala (PMLR 329:548–575, 2026), *When Is Conformal Coverage Free? Switching Thresholds for Predict-then-Optimize*, formalizes a problem-specific boundary at which a calibrated uncertainty set begins to change the optimizer's chosen action. SDCB should expose the same decision geometry in its own declared measurement/loss model.

The key distinction is between:
- uncertainty that remains inside one action's decision-invariance region;
- uncertainty that reaches a switching boundary;
- uncertainty that makes another terminal action robustly preferable.

Mechanism identification and decision sufficiency are different questions. A mechanism can remain UNKNOWN while the terminal action is already unique under the full qualified uncertainty set.

## Exact toy model

Let the nominal hazard probability be p0=1/5 and its qualified uncertainty envelope be:

\[
p\in[p_0-r,p_0+r].
\]

There are two terminal actions:
- CONTINUE, with loss 10p;
- SHUTDOWN, with fixed loss 3.

Under robust minimax action selection, CONTINUE has worst-case loss 10(p0+r), while SHUTDOWN has loss 3. The switching boundary is:

\[
10(1/5+r^*)=3
\qquad\Rightarrow\qquad
r^*=1/10.
\]

The exact fixture therefore gives:
- r=1/20: CONTINUE uniquely minimizes worst-case loss (5/2 versus 3).
- r=1/10: both actions tie at loss 3; the correct benchmark output is BOUNDARY_TIE, not a silently unique action.
- r=3/20: SHUTDOWN uniquely minimizes worst-case loss (3 versus 7/2).

Narrowing an uncertainty envelope across the boundary can change the terminal action. Narrowing it without crossing the boundary can leave the action unchanged.

## Required benchmark interpretation

- Report the uncertainty-set-to-switching-boundary margin and its units.
- Distinguish action-invariant from mechanism-identifiable.
- Retain boundary ties and action ambiguity explicitly.
- Evaluate acquisition using the existing #13567 policy oracle and #14161 co-design lane; this fixture does not implement a planner.
- Report reference/sensor costs separately from terminal loss.
- Do not infer zero total scientific value merely because an acquisition leaves the current action unchanged: it may still improve future decisions, model validity or other terminal tasks.
- Do not authorize a physical action from this toy calculation.

## Validation

Seven Rust tests are authored for the exact boundary, below/at/above outcomes, action changes across the boundary, no-change controls and probability-simplex bounds. The JSON manifest freezes four exact-rational cases. Rust compile/test and hosted CI remain pending; this is not an empirical or physical result.
