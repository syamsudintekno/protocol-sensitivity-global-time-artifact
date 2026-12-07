"""Versioned synthetic validation receipts and final configuration handoff."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from src.baseline_data import array_hash, digest

from evaluation_inference import PROTOCOLS, pooled_near_tie_margin
from evaluation_ranking import paired_metric_gaps
from run_development_candidate_screen import _sha256, _write_json
from validation_selection import evaluate_validation_grid


SCHEMA = "protocol-sensitivity-selection-v1"


def run_synthetic_validation_selection(
    load_fixture, output_directory, *, trial_grid, seeds, unit, tie_order, near_tie_multiplier,
    scheduled_cell=None, fit_receipts=None, failed_fits=None,
):
    """Record a synthetic grid before loading its cases and per-fit factors."""
    if len(trial_grid) != 3 or any(not trials for trials in trial_grid.values()):
        raise ValueError("Require three model grids with at least one ordered trial each")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Require at least two distinct validation seeds")
    if not isfinite(near_tie_multiplier) or near_tie_multiplier < 0:
        raise ValueError("Require an explicit finite nonnegative tuning near-tie multiplier")
    if any({"model", "seed", "protocol", "trial"} & parameters.keys()
           for trials in trial_grid.values() for parameters in trials.values()):
        raise ValueError("Trial parameters cannot override model, seed or protocol")
    plan = dict(
        grid=deepcopy(trial_grid),
        ordered_trials={model: list(trials) for model, trials in trial_grid.items()},
        validation_seeds=list(seeds), unit=unit, tie_order=dict(tie_order),
        near_tie_multiplier=near_tie_multiplier,
        scheduled_cell=deepcopy(scheduled_cell),
    )
    plan_fingerprint = digest(plan)
    output_directory.mkdir(exist_ok=False)
    ledger = output_directory / "access-ledger.json"
    source = Path(__file__).resolve().parent
    code_files = ("validation_receipt.py", "validation_selection.py", "evaluation_ranking.py")
    if scheduled_cell is not None:
        code_files += (
            "synthetic_validation_run.py", "development_diagnostics.py", "checkpointed_fit.py",
            "training_schedule.py", "../../src/baseline_data.py", "../../src/model_adapter.py",
        )
    _write_json(ledger, {
        "scope": "synthetic-only", "purpose": "validation-selection",
        "plan_sha256": plan_fingerprint, "plan": plan,
        "code_sha256": {name: _sha256(source / name) for name in code_files},
    })
    cases, fit_outputs = load_fixture()
    selection = evaluate_validation_grid(
        cases, fit_outputs, ordered_trials=plan["ordered_trials"],
        seeds=plan["validation_seeds"], tie_order=plan["tie_order"],
        near_tie_multiplier=plan["near_tie_multiplier"],
    )
    destination = output_directory / "selection-receipt.json"
    _write_json(destination, {
        "scope": "synthetic-only", "access_ledger_sha256": _sha256(ledger),
        **selection_payload(plan, selection, fit_outputs, fit_receipts, failed_fits),
    })
    return destination


def selection_payload(plan, selection, fit_outputs, fit_receipts=None, failed_fits=None):
    """Build the aggregate selection and near-tie evidence shared by both runners."""
    selected_metrics = {
        (protocol, model, seed): selection.metrics_by_fit[model, result.shared.selected, protocol, seed]
        for model, result in selection.by_model.items()
        for protocol in PROTOCOLS for seed in plan["validation_seeds"]
    }
    numerical_margins = [
        dict(
            left=left, right=right, metric=metric, multiplier=1,
            margin=pooled_near_tie_margin(gaps["calendar"], gaps["role_bounded"]),
            validation_seed_gaps=gaps,
        )
        for (left, right, metric), gaps in paired_metric_gaps(
            selected_metrics, list(selection.by_model), plan["validation_seeds"],
        )
    ]
    return {
        "schema": SCHEMA, "plan_sha256": digest(plan), "plan": plan,
        "evaluable_counts": selection.evaluable_counts,
        "failed_fits": list((failed_fits or {}).values()),
        "rank_margins": numerical_margins,
        "fit_scores": [
            {"model": model, "trial": trial, "protocol": protocol, "seed": seed, "ndcg_at_10": score,
             "macro_metrics": asdict(selection.metrics_by_fit[model, trial, protocol, seed]),
             "scheduled_fit_receipt_sha256": (fit_receipts or {}).get((model, trial, protocol, seed)),
             "factor_user_ids_sha256": digest(list(fit_outputs[model, trial, protocol, seed].users)),
             "factor_item_ids_sha256": digest(list(fit_outputs[model, trial, protocol, seed].items)),
             "user_factors_sha256": array_hash(fit_outputs[model, trial, protocol, seed].user_factors),
             "item_factors_sha256": array_hash(fit_outputs[model, trial, protocol, seed].item_factors)}
            for (model, trial, protocol, seed), score in sorted(selection.scores.items())
        ],
        "selection": {model: asdict(result) for model, result in selection.by_model.items()},
    }


def read_final_configurations(receipt_path, *, expected_sha256, unit, policy, final_seeds):
    configurations, _ = read_final_selection(
        receipt_path, expected_sha256=expected_sha256, unit=unit, policy=policy, final_seeds=final_seeds,
    )
    return configurations


def read_final_selection(
    receipt_path, *, expected_sha256, unit, policy, final_seeds, expected_scope="synthetic-only",
):
    """Resolve model configurations from a pinned, explicitly scoped receipt."""
    if policy not in {"shared", "per_protocol"}:
        raise ValueError("Choose the shared or per_protocol configuration policy")
    payload = receipt_path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Validation selection receipt checksum mismatch")
    receipt = json.loads(payload)
    if receipt.get("schema") != SCHEMA or receipt.get("scope") != expected_scope:
        raise PermissionError("Require a supported selection receipt for the requested scope")
    plan = receipt["plan"]
    if digest(plan) != receipt["plan_sha256"] or plan["unit"] != unit:
        raise ValueError("Selection plan or evaluation unit mismatch")
    if set(final_seeds) & set(plan["validation_seeds"]):
        raise ValueError("Final seeds must be distinct from validation seeds")
    configurations = {
        protocol: {
            model: plan["grid"][model][(
                result["shared"] if policy == "shared" else result["by_protocol"][protocol]
            )["selected"]]
            for model, result in receipt["selection"].items()
        }
        for protocol in PROTOCOLS
    }
    return configurations, receipt.get("rank_margins")
