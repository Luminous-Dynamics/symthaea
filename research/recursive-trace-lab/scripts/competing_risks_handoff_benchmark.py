#!/usr/bin/env python3
"""RTL multi-destination competing-risks / phase-type handoff screening benchmark.

Uses only the Python standard library. All methods are evaluated on the same
held-out composed route distribution. Training attempts are independently
right-censored by random administrative budgets. The phase-type learner sees
state trajectories; survival baselines see only event/time/censor records.
That telemetry difference is explicit and is not an information-matched claim.
"""
from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
from statistics import mean, stdev

STAGE1 = {
    "S": {"H0": .60, "H1": .30, "U": .10},
    "H0": {"H0": .20, "H1": .30, "A": .30, "B": .10, "U": .10},
    "H1": {"H1": .20, "H2": .30, "A": .10, "B": .30, "C": .10, "U": .10},
    "H2": {"H1": .15, "H2": .25, "H3": .20, "B": .20, "C": .10, "U": .10},
    "H3": {"H2": .15, "H3": .20, "A": .05, "C": .40, "U": .20},
    "A": {"A": 1.0}, "B": {"B": 1.0}, "C": {"C": 1.0}, "U": {"U": 1.0},
}
STAGE2 = {
    "A": {"G0": .75, "G1": .15, "U2": .10},
    "B": {"G1": .60, "G2": .30, "U2": .10},
    "C": {"G2": .30, "G3": .60, "U2": .10},
    "G0": {"G0": .15, "G1": .35, "X": .30, "Y": .10, "U2": .10},
    "G1": {"G1": .15, "G2": .30, "X": .10, "Y": .25, "Z": .10, "U2": .10},
    "G2": {"G1": .10, "G2": .20, "G3": .25, "Y": .15, "Z": .20, "U2": .10},
    "G3": {"G2": .15, "G3": .20, "X": .05, "Z": .40, "U2": .20},
    "X": {"X": 1.0}, "Y": {"Y": 1.0}, "Z": {"Z": 1.0}, "U2": {"U2": 1.0},
}
TARGETS1, TARGETS2 = ("A", "B", "C"), ("X", "Y", "Z")
TRAP1, TRAP2 = "U", "U2"
H_EVAL = 16
BUDGETS = (2, 3, 4, 6, 8, 12, 16)
METHODS = ("independent_marginals_projected", "competing_risks",
           "learned_phase_type", "oracle_phase_type", "flat_route_competing_risks")


def normalize_rows(rows):
    for state, row in rows.items():
        if abs(sum(row.values()) - 1.0) > 1e-12:
            raise ValueError(f"non-stochastic row {state}: {row}")
    return rows


def simulate_attempt(rows, start, targets, trap, budget, rng, keep_path=True):
    state, path = start, [start]
    for t in range(1, budget + 1):
        outcomes = list(rows[state].items())
        nxt = rng.choices([x[0] for x in outcomes],
                          weights=[x[1] for x in outcomes], k=1)[0]
        path.append(nxt)
        if nxt in targets:
            return {"start": start, "event": nxt, "event_time": t,
                    "budget": budget, "censored": False,
                    "path": path if keep_path else None}
        if nxt == trap:
            return {"start": start, "event": "NEVER", "event_time": t,
                    "budget": budget, "censored": False,
                    "path": path if keep_path else None}
        state = nxt
    return {"start": start, "event": None, "event_time": None,
            "budget": budget, "censored": True,
            "path": path if keep_path else None}


def collect_stage_data(rows, starts, targets, trap, attempts_per_start, seed):
    rng = random.Random(seed)
    records = []
    for start in starts:
        for _ in range(attempts_per_start):
            budget = rng.choice(BUDGETS)
            records.append(simulate_attempt(rows, start, targets, trap, budget, rng))
    return records


def fit_competing_risks(records, start, targets, horizon, alpha=0.5):
    """Discrete cause-specific multinomial hazards with independent right censoring."""
    subset = [r for r in records if r["start"] == start]
    survival, never_mass = 1.0, 0.0
    pmf = {target: [0.0] * (horizon + 1) for target in targets}
    hazards = []
    for t in range(1, horizon + 1):
        risk = [r for r in subset if r["budget"] >= t and
                (r["event_time"] is None or r["event_time"] >= t)]
        if not risk:
            hazards.append({"time": t, "risk": 0, "hazards": {}, "no_event": 1.0})
            continue
        events = {target: sum(r["event"] == target and r["event_time"] == t
                              for r in risk) for target in targets}
        never_events = sum(r["event"] == "NEVER" and r["event_time"] == t
                           for r in risk)
        causes = {**events, "NEVER": never_events}
        no_event = len(risk) - sum(causes.values())
        denom = len(risk) + alpha * (len(causes) + 1)
        h = {cause: (causes[cause] + alpha) / denom for cause in causes}
        h_none = (no_event + alpha) / denom
        hazards.append({"time": t, "risk": len(risk), "hazards": h,
                        "no_event": h_none})
        for target in targets:
            pmf[target][t] = survival * h[target]
        never_mass += survival * h["NEVER"]
        survival *= h_none
    return {"pmf": pmf, "no_hit": never_mass + survival, "hazards": hazards}


def fit_independent_marginals(records, start, targets, horizon, alpha=0.5):
    """One-vs-rest KM-style estimates; competing destinations are censored separately."""
    subset = [r for r in records if r["start"] == start]
    pmf = {target: [0.0] * (horizon + 1) for target in targets}
    for target in targets:
        survival = 1.0
        for t in range(1, horizon + 1):
            risk = [r for r in subset if r["budget"] >= t and
                    (r["event_time"] is None or r["event_time"] >= t)]
            if not risk:
                break
            events = sum(r["event"] == target and r["event_time"] == t for r in risk)
            hazard = (events + alpha) / (len(risk) + 2 * alpha)
            pmf[target][t] = survival * hazard
            survival *= (1.0 - hazard)
    raw_total = sum(sum(values) for values in pmf.values())
    # A deliberately declared post-hoc simplex projection, not a valid competing-
    # risks estimator. Raw mass violation is retained as a diagnostic.
    scale = min(1.0, 1.0 / raw_total) if raw_total > 0 else 1.0
    projected = {target: [value * scale for value in pmf[target]]
                  for target in targets}
    return {"pmf": projected,
            "no_hit": max(0.0, 1.0 - raw_total) if raw_total <= 1 else 0.0,
            "raw_total": raw_total,
            "mass_violation": max(0.0, raw_total - 1.0)}


def fit_transition_model(rows, records, alpha=0.25):
    """Fit transition rows from censored paths, assuming known allowed-successor support.

    Terminal target/trap rows are structurally absorbing. For transient rows,
    Dirichlet smoothing is restricted to the declared successor graph. This
    known-topology assumption is privileged and must be ablated later.
    """
    counts = {s: {n: 0 for n in row} for s, row in rows.items()}
    for record in records:
        path = record["path"] or []
        for a, b in zip(path, path[1:]):
            counts[a][b] += 1
    estimated = {}
    for state, allowed in rows.items():
        if len(allowed) == 1:
            estimated[state] = dict(allowed)
            continue
        total = sum(counts[state].values())
        denom = total + alpha * len(allowed)
        estimated[state] = {n: (counts[state][n] + alpha) / denom
                            for n in allowed}
    return normalize_rows(estimated), counts


def phase_type_finite_law(rows, start, targets, trap, horizon):
    """Evaluate finite destination/time incidence; no-hit is late + never by H."""
    current = {start: 1.0}
    pmf = {target: [0.0] * (horizon + 1) for target in targets}
    for t in range(1, horizon + 1):
        nxt_mass = {}
        for state, mass in current.items():
            for nxt, probability in rows[state].items():
                p = mass * probability
                if nxt in targets:
                    pmf[nxt][t] += p
                elif nxt != trap:
                    nxt_mass[nxt] = nxt_mass.get(nxt, 0.0) + p
        current = nxt_mass
    total = sum(sum(v) for v in pmf.values())
    return {"pmf": pmf, "no_hit": max(0.0, 1.0 - total)}


def compose_laws(first, second_by_destination, final_targets, horizon):
    """Compose destination/time laws with additive raw transition durations."""
    pmf = {target: [0.0] * (horizon + 1) for target in final_targets}
    for middle in second_by_destination:
        for t1 in range(1, horizon + 1):
            p1 = first["pmf"][middle][t1]
            if p1 == 0:
                continue
            remaining = horizon - t1
            second = second_by_destination[middle]
            for final in final_targets:
                for t2 in range(1, remaining + 1):
                    pmf[final][t1 + t2] += p1 * second["pmf"][final][t2]
    total = sum(sum(v) for v in pmf.values())
    return {"pmf": pmf, "no_hit": max(0.0, 1.0 - total)}


def flatten_law(law, targets, horizon):
    return ([law["pmf"][target][t] for target in targets
             for t in range(1, horizon + 1)] + [law["no_hit"]])


def simulate_composed_route(rows1, rows2, horizon, rng):
    first = simulate_attempt(rows1, "S", TARGETS1, TRAP1, horizon, rng,
                             keep_path=False)
    if first["event"] == "NEVER":
        return ("NEVER", first["event_time"])
    if first["event"] is None:
        return (None, horizon)  # right-censored, not known failure
    elapsed = first["event_time"]
    second = simulate_attempt(rows2, first["event"], TARGETS2, TRAP2,
                              horizon - elapsed, rng, keep_path=False)
    if second["event"] == "NEVER":
        return ("NEVER", elapsed + second["event_time"])
    if second["event"] is None:
        return (None, horizon)
    return (second["event"], elapsed + second["event_time"])


def fit_flat_route(records, targets, horizon, alpha=0.5):
    """Direct route-level discrete competing-risk survival estimator."""
    pmf = {target: [0.0] * (horizon + 1) for target in targets}
    survival, never_mass = 1.0, 0.0
    for t in range(1, horizon + 1):
        risk = [r for r in records if r["budget"] >= t and
                (r["event_time"] is None or r["event_time"] >= t)]
        if not risk:
            continue
        events = {target: sum(r["event"] == target and r["event_time"] == t
                              for r in risk) for target in targets}
        never_events = sum(r["event"] == "NEVER" and r["event_time"] == t
                           for r in risk)
        causes = {**events, "NEVER": never_events}
        no_event = len(risk) - sum(causes.values())
        denom = len(risk) + alpha * (len(causes) + 1)
        for target in targets:
            pmf[target][t] = survival * (events[target] + alpha) / denom
        never_mass += survival * (never_events + alpha) / denom
        survival *= (no_event + alpha) / denom
    return {"pmf": pmf, "no_hit": never_mass + survival}


def evaluate(prediction, true_law, test_outcomes, targets, horizon):
    p = flatten_law(prediction, targets, horizon)
    truth = flatten_law(true_law, targets, horizon)
    eps = 1e-12
    kl = sum(q * math.log(q / max(pv, eps)) for q, pv in zip(truth, p) if q > 0)
    brier_expected = sum((pv - q) ** 2 for pv, q in zip(p, truth))
    outcome_map = {(target, t): i * horizon + (t - 1)
                   for i, target in enumerate(targets)
                   for t in range(1, horizon + 1)}
    no_hit_index = len(targets) * horizon
    indices = [outcome_map[(dest, time)]
               if dest in targets and time <= horizon else no_hit_index
               for dest, time in test_outcomes]
    sample_nll = mean([-math.log(max(p[ix], eps)) for ix in indices])
    sample_brier = mean([
        sum((pv - (1.0 if i == ix else 0.0)) ** 2 for i, pv in enumerate(p))
        for ix in indices
    ])
    true_deadline = 1.0 - true_law["no_hit"]
    predicted_deadline = 1.0 - prediction["no_hit"]
    sample_deadline_brier = mean([
        ((1.0 if ix != no_hit_index else 0.0) - predicted_deadline) ** 2
        for ix in indices
    ])

    # Time-dependent competing-risk Brier: destination cumulative incidences
    # plus the mutually exclusive "no target by t" category at every budget.
    integrated_brier_terms, cif_abs_errors = [], []
    for t in range(1, horizon + 1):
        pred_cif = [sum(prediction["pmf"][target][1:t+1]) for target in targets]
        true_cif = [sum(true_law["pmf"][target][1:t+1]) for target in targets]
        pred_cif.append(1.0 - sum(pred_cif))
        true_cif.append(1.0 - sum(true_cif))
        integrated_brier_terms.append(sum((a-b)**2 for a,b in zip(pred_cif,true_cif)))
        cif_abs_errors.extend(abs(a-b) for a,b in zip(pred_cif[:-1],true_cif[:-1]))
    integrated_brier = mean(integrated_brier_terms)
    mean_cif_abs_error = mean(cif_abs_errors)
    max_cif_abs_error = max(cif_abs_errors)

    return {
        "oracle_kl": kl,
        "expected_multiclass_brier": brier_expected,
        "integrated_brier_cif": integrated_brier,
        "mean_cif_abs_error": mean_cif_abs_error,
        "max_cif_abs_error": max_cif_abs_error,
        "sample_nll": sample_nll,
        "sample_multiclass_brier": sample_brier,
        "deadline_probability": predicted_deadline,
        "true_deadline_probability": true_deadline,
        "sample_deadline_brier": sample_deadline_brier,
        "mass_sum": sum(p),
        "mass_violation": max(0.0, sum(p) - 1.0),
    }


def run(seed=20261218, attempts=1200, test_episodes=5000, horizon=H_EVAL):
    rec1 = collect_stage_data(STAGE1, ["S"], TARGETS1, TRAP1, attempts, seed + 11)
    rec2 = collect_stage_data(STAGE2, list(TARGETS1), TARGETS2, TRAP2,
                              attempts, seed + 29)
    est1, counts1 = fit_transition_model(STAGE1, rec1)
    est2, counts2 = fit_transition_model(STAGE2, rec2)

    cr1 = fit_competing_risks(rec1, "S", TARGETS1, horizon)
    ind1 = fit_independent_marginals(rec1, "S", TARGETS1, horizon)
    cr2 = {d: fit_competing_risks(rec2, d, TARGETS2, horizon) for d in TARGETS1}
    ind2 = {d: fit_independent_marginals(rec2, d, TARGETS2, horizon)
            for d in TARGETS1}
    phase1 = phase_type_finite_law(est1, "S", TARGETS1, TRAP1, horizon)
    phase2 = {d: phase_type_finite_law(est2, d, TARGETS2, TRAP2, horizon)
              for d in TARGETS1}
    oracle1 = phase_type_finite_law(STAGE1, "S", TARGETS1, TRAP1, horizon)
    oracle2 = {d: phase_type_finite_law(STAGE2, d, TARGETS2, TRAP2, horizon)
               for d in TARGETS1}

    cr_comp = compose_laws(cr1, cr2, TARGETS2, horizon)
    ind_comp = compose_laws(ind1, ind2, TARGETS2, horizon)
    phase_comp = compose_laws(phase1, phase2, TARGETS2, horizon)
    oracle_comp = compose_laws(oracle1, oracle2, TARGETS2, horizon)

    for name, law in (("independent_projected", ind_comp),
                      ("competing_risks", cr_comp),
                      ("learned_phase_type", phase_comp),
                      ("oracle_phase_type", oracle_comp)):
        mass = sum(sum(values) for values in law["pmf"].values()) + law["no_hit"]
        if not math.isfinite(mass) or abs(mass - 1.0) > 1e-9:
            raise AssertionError(f"{name} composed law is not normalized: {mass}")

    rng_train = random.Random(seed + 47)
    flat_records = []
    for _ in range(attempts * (1 + len(TARGETS1))):
        budget = rng_train.choice(BUDGETS)
        dest, elapsed = simulate_composed_route(STAGE1, STAGE2, budget, rng_train)
        flat_records.append({"event": dest,
                             "event_time": elapsed if dest is not None else None,
                             "budget": budget})
    flat_comp = fit_flat_route(flat_records, TARGETS2, horizon)
    flat_mass = sum(sum(values) for values in flat_comp["pmf"].values()) + flat_comp["no_hit"]
    if not math.isfinite(flat_mass) or abs(flat_mass - 1.0) > 1e-9:
        raise AssertionError(f"flat route competing-risk law is not normalized: {flat_mass}")

    rng_test = random.Random(seed + 101)
    test = [simulate_composed_route(STAGE1, STAGE2, horizon, rng_test)
            for _ in range(test_episodes)]
    predictions = {
        "independent_marginals_projected": ind_comp,
        "competing_risks": cr_comp,
        "learned_phase_type": phase_comp,
        "oracle_phase_type": oracle_comp,
        "flat_route_competing_risks": flat_comp,
    }
    metrics = {name: evaluate(law, oracle_comp, test, TARGETS2, horizon)
               for name, law in predictions.items()}
    return {
        "seed": seed,
        "training_attempts_per_stage_source": attempts,
        "stage1_training_attempts": len(rec1),
        "stage2_training_attempts": len(rec2),
        "flat_route_training_attempts": len(flat_records),
        "stagewise_training_observed_transitions": sum(
            len(r["path"]) - 1 for r in rec1 + rec2 if r["path"]),
        "flat_route_training_observed_transitions": sum(
            (r["event_time"] if r["event_time"] is not None else r["budget"])
            for r in flat_records),
        "test_episodes": test_episodes,
        "horizon": horizon,
        "censoring_fraction_stage1": mean([r["censored"] for r in rec1]),
        "censoring_fraction_stage2": mean([r["censored"] for r in rec2]),
        "independent_stage1_raw_total_mass": ind1["raw_total"],
        "independent_stage1_mass_violation": ind1["mass_violation"],
        "independent_stage2_raw_total_mass_by_source": {
            source: model["raw_total"] for source, model in ind2.items()
        },
        "independent_stage2_mass_violation_by_source": {
            source: model["mass_violation"] for source, model in ind2.items()
        },
        "transition_counts_stage1": {s: sum(v.values()) for s, v in counts1.items()},
        "transition_counts_stage2": {s: sum(v.values()) for s, v in counts2.items()},
        "oracle_final_law": {"pmf": oracle_comp["pmf"], "no_hit": oracle_comp["no_hit"]},
        "metrics": metrics,
        "telemetry_note": (
            "Survival baselines use event/time/censor records; phase-type learner "
            "also uses observed state paths and known successor support. Flat route "
            "baseline uses direct end-to-end attempts. These are distinct information "
            "regimes, not matched superiority comparisons."
        ),
    }


def aggregate(results):
    fields = ("oracle_kl", "expected_multiclass_brier", "integrated_brier_cif",
              "mean_cif_abs_error", "max_cif_abs_error", "sample_nll",
              "sample_multiclass_brier", "deadline_probability",
              "sample_deadline_brier", "mass_violation")
    summary = {"replicates": len(results), "methods": {}}
    for method in METHODS:
        summary["methods"][method] = {}
        for field in fields:
            values = [r["metrics"][method][field] for r in results]
            sd = stdev(values) if len(values) > 1 else 0.0
            se = sd / math.sqrt(len(values)) if values else 0.0
            summary["methods"][method][field] = {
                "mean": mean(values), "sd": sd,
                "ci95": [mean(values) - 1.96 * se, mean(values) + 1.96 * se],
            }
    summary["independent_stage1_raw_total_mass_mean"] = mean(
        r["independent_stage1_raw_total_mass"] for r in results)
    summary["independent_stage1_mass_violation_mean"] = mean(
        r["independent_stage1_mass_violation"] for r in results)
    summary["independent_stage2_raw_total_mass_mean"] = mean(
        mean(r["independent_stage2_raw_total_mass_by_source"].values()) for r in results)
    summary["independent_stage2_mass_violation_mean"] = mean(
        mean(r["independent_stage2_mass_violation_by_source"].values()) for r in results)
    summary["mean_censoring_fraction_stage1"] = mean(
        r["censoring_fraction_stage1"] for r in results)
    summary["mean_censoring_fraction_stage2"] = mean(
        r["censoring_fraction_stage2"] for r in results)
    summary["mean_stagewise_observed_transitions"] = mean(
        r["stagewise_training_observed_transitions"] for r in results)
    summary["mean_flat_route_observed_transitions"] = mean(
        r["flat_route_training_observed_transitions"] for r in results)
    summary["paired_differences_phase_type_minus_baseline"] = {}
    for baseline in ("competing_risks", "flat_route_competing_risks"):
        summary["paired_differences_phase_type_minus_baseline"][baseline] = {}
        for field in ("oracle_kl", "expected_multiclass_brier", "integrated_brier_cif",
                      "mean_cif_abs_error", "max_cif_abs_error", "sample_nll",
                      "sample_multiclass_brier", "sample_deadline_brier"):
            diffs = [r["metrics"]["learned_phase_type"][field]
                     - r["metrics"][baseline][field] for r in results]
            sd = stdev(diffs) if len(diffs) > 1 else 0.0
            se = sd / math.sqrt(len(diffs)) if diffs else 0.0
            summary["paired_differences_phase_type_minus_baseline"][baseline][field] = {
                "mean": mean(diffs), "sd": sd,
                "ci95": [mean(diffs) - 1.96 * se, mean(diffs) + 1.96 * se],
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=20261218)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--attempts", type=int, default=800)
    parser.add_argument("--test-episodes", type=int, default=3000)
    parser.add_argument("--horizon", type=int, default=H_EVAL)
    parser.add_argument("--out", type=Path, default=Path("competing-risks-handoff-results.json"))
    args = parser.parse_args()
    if args.seeds < 1 or args.attempts < 1 or args.test_episodes < 1 or args.horizon < 2:
        parser.error("seeds/attempts/test-episodes must be positive and horizon >=2")
    results = [run(args.seed_start + i, args.attempts, args.test_episodes, args.horizon)
               for i in range(args.seeds)]
    output = {
        "seed_start": args.seed_start, "seeds": args.seeds,
        "attempts_per_source": args.attempts,
        "test_episodes_per_seed": args.test_episodes,
        "horizon": args.horizon,
        "summary": aggregate(results),
        "replicates": results,
    }
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
