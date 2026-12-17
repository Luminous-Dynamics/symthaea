"""Audit public PerturbArena tables for no-op metric traps; does not rerun models."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


def summarize_csv(path: str | Path, *, task: str) -> dict:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}")
    required = {"model", "delta_agreement_acc", "Pearson_Correlation_delta"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} is missing required PerturbArena columns")
    models: dict[str, list[dict[str, float]]] = {}
    for row in rows:
        model = row["model"]
        try:
            values = {
                metric: float(row[metric])
                for metric in ("delta_agreement_acc", "Pearson_Correlation_delta", "R_squared")
                if row.get(metric, "") not in (None, "")
            }
        except ValueError as exc:
            raise ValueError(f"Non-numeric metric in {path}: {row}") from exc
        models.setdefault(model, []).append(values)
    summary = {}
    for model, values in sorted(models.items()):
        keys = sorted(set.intersection(*(set(v) for v in values)))
        means = {key: sum(v[key] for v in values) / len(values) for key in keys}
        summary[model] = {"n_conditions": len(values), "mean": means}
    if "NoPerturb" not in summary:
        raise ValueError(f"NoPerturb baseline missing from {path}")
    return {"task": task, "file": path.name, "n_rows": len(rows),
            "no_perturbation": summary["NoPerturb"], "all_models": summary}


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task1", type=Path, required=True)
    parser.add_argument("--task2", type=Path, required=True)
    parser.add_argument("--task3", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = {
        "source": "LuyiTian/PerturbArena data/Metrics_table/*_Allgenes_common_data.csv",
        "aggregation": "arithmetic mean over rows/conditions for each model; no cell-level reanalysis",
        "tasks": [
            summarize_csv(args.task1, task="unseen_perturbation"),
            summarize_csv(args.task2, task="combinatorial_perturbation"),
            summarize_csv(args.task3, task="cell_type_transfer"),
        ],
        "interpretation": (
            "The historical binary sign agreement maps delta == 0 to non-positive because it uses delta > 0. "
            "A no-perturbation predictor therefore receives credit on all true non-positive genes. "
            "These row means expose prevalence sensitivity; they do not invalidate the benchmark's other metrics."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "no_op_direction_accuracy": {
            item["task"]: item["no_perturbation"]["mean"]["delta_agreement_acc"]
            for item in result["tasks"]
        },
        "no_op_delta_pearson": {
            item["task"]: item["no_perturbation"]["mean"]["Pearson_Correlation_delta"]
            for item in result["tasks"]
        },
    }, indent=2))


if __name__ == "__main__":
    main()
