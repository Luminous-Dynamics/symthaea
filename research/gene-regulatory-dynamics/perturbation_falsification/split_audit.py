"""Leakage and task-contract checks for perturbation-response benchmarks."""
from __future__ import annotations
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitRow:
    sample_id: str
    split: str
    perturbation_id: str
    target_genes: tuple[str, ...]
    cell_type: str
    dataset_id: str
    donor_id: str | None = None
    batch_id: str | None = None


def audit_split(
    rows: Iterable[SplitRow],
    *,
    task: str,
    hold_out_donors: bool = False,
    hold_out_batches: bool = False,
) -> dict:
    """Audit sample uniqueness and task-specific train/test separation."""
    if task not in {"unseen_perturbation", "combinatorial_generalization", "cell_type_transfer"}:
        raise ValueError(f"unsupported task: {task}")
    data = list(rows)
    if not data:
        raise ValueError("split rows must not be empty")
    errors: list[str] = []
    seen_ids: dict[str, str] = {}
    for row in data:
        if row.split not in {"train", "test"}:
            errors.append(f"invalid split {row.split!r} for sample {row.sample_id!r}")
        if not row.sample_id or not row.dataset_id or not row.perturbation_id or not row.cell_type:
            errors.append(f"missing required identifier on row {row!r}")
        if row.sample_id in seen_ids:
            errors.append(f"duplicate sample_id {row.sample_id!r} in {seen_ids[row.sample_id]!r} and {row.split!r}")
        else:
            seen_ids[row.sample_id] = row.split
        if len(set(row.target_genes)) != len(row.target_genes):
            errors.append(f"duplicate target gene in perturbation {row.perturbation_id!r}")
        if not row.target_genes:
            errors.append(f"empty target gene set for perturbation {row.perturbation_id!r}")

    train = [row for row in data if row.split == "train"]
    test = [row for row in data if row.split == "test"]
    if not train or not test:
        errors.append("both train and test rows are required")

    def intersections(field: str) -> list[str]:
        train_values = {getattr(row, field) for row in train if getattr(row, field) is not None}
        test_values = {getattr(row, field) for row in test if getattr(row, field) is not None}
        return sorted(train_values & test_values)

    if task == "unseen_perturbation":
        shared = intersections("perturbation_id")
        if shared:
            errors.append(f"unseen perturbation leakage: {len(shared)} perturbation IDs overlap")
    elif task == "combinatorial_generalization":
        train_pairs = {tuple(sorted(row.target_genes)) for row in train if len(row.target_genes) > 1}
        test_pairs = {tuple(sorted(row.target_genes)) for row in test if len(row.target_genes) > 1}
        shared = sorted(train_pairs & test_pairs)
        if shared:
            errors.append(f"combinatorial pair leakage: {len(shared)} target combinations overlap")
        train_singletons = {row.target_genes[0] for row in train if len(row.target_genes) == 1}
        missing_components = sorted({gene for combo in test_pairs for gene in combo} - train_singletons)
        if missing_components:
            errors.append(f"test combination has components never seen as train singletons: {missing_components}")
    elif task == "cell_type_transfer":
        shared = intersections("cell_type")
        if shared:
            errors.append(f"cell-type transfer leakage: {len(shared)} cell types overlap")

    if hold_out_donors:
        if any(row.donor_id is None for row in data):
            errors.append("donor holdout requested but donor_id is missing on one or more rows")
        shared = intersections("donor_id")
        if shared:
            errors.append(f"donor holdout leakage: {len(shared)} donor IDs overlap")
    if hold_out_batches:
        if any(row.batch_id is None for row in data):
            errors.append("batch holdout requested but batch_id is missing on one or more rows")
        shared = intersections("batch_id")
        if shared:
            errors.append(f"batch holdout leakage: {len(shared)} batch IDs overlap")

    return {
        "passed": not errors,
        "task": task,
        "n_rows": len(data),
        "n_train": len(train),
        "n_test": len(test),
        "n_unique_samples": len(seen_ids),
        "errors": errors,
        "hold_out_donors": hold_out_donors,
        "hold_out_batches": hold_out_batches,
    }


def audit_control_split(
    control_for_truth_ids: Iterable[str],
    control_for_prediction_ids: Iterable[str],
    *,
    truth_replicate_ids: Iterable[str] | None = None,
    prediction_replicate_ids: Iterable[str] | None = None,
    require_replicate_disjointness: bool = False,
) -> dict:
    """Check non-overlap of observed/predicted control references and replicates."""
    truth_ids = list(control_for_truth_ids)
    pred_ids = list(control_for_prediction_ids)
    errors: list[str] = []
    if not truth_ids or not pred_ids:
        errors.append("both control partitions must contain at least one ID")
    if len(set(truth_ids)) != len(truth_ids):
        errors.append("duplicate IDs within control_for_truth partition")
    if len(set(pred_ids)) != len(pred_ids):
        errors.append("duplicate IDs within control_for_prediction partition")
    overlap = sorted(set(truth_ids) & set(pred_ids))
    if overlap:
        errors.append(f"control cell/sample leakage: {len(overlap)} IDs occur in both partitions")

    truth_reps = list(truth_replicate_ids) if truth_replicate_ids is not None else None
    pred_reps = list(prediction_replicate_ids) if prediction_replicate_ids is not None else None
    if require_replicate_disjointness and (truth_reps is None or pred_reps is None):
        errors.append("replicate disjointness requested but replicate IDs were not supplied")
    if truth_reps is not None and pred_reps is not None:
        rep_overlap = sorted(set(truth_reps) & set(pred_reps))
        if require_replicate_disjointness and rep_overlap:
            errors.append(f"biological replicate leakage: {len(rep_overlap)} replicate IDs overlap")
    else:
        rep_overlap = []

    return {
        "passed": not errors,
        "n_control_for_truth": len(truth_ids),
        "n_control_for_prediction": len(pred_ids),
        "n_overlapping_control_ids": len(overlap),
        "n_overlapping_replicate_ids": len(rep_overlap),
        "require_replicate_disjointness": require_replicate_disjointness,
        "errors": errors,
    }
