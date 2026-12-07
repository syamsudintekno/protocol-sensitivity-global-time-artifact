"""Execute one separately authorized FoundationalASSIST role from a local terminal."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from subprocess import check_output
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow
import torch

from src.baseline_data import array_hash, digest
from src.model_adapter import ModelAdapter

from evaluation_checks import CandidateBins
from evaluation_ranking import (
    FactorOutput, JointBootstrapSettings, evaluate_factor_primary_cell, summarize_rank_changes,
)
from release_access import validate_pre_access
from release_run_plan import prepare_role_work
from run_development_candidate_screen import _sha256, _write_json
from training_schedule import initialization_seed, run_scheduled_updates
from validation_receipt import selection_payload
from validation_selection import evaluate_validation_grid


PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent.parent
WORKSTREAM = PAPER.name
MODEL_NAMES = {"bpr_mf", "lightgcn", "lightgcnpp"}
CODE_FILES = (
    *(f"papers/{WORKSTREAM}/{name}" for name in (
        "release_executor.py", "release_run_plan.py", "release_access.py", "release_inputs.py",
        "run_development_candidate_screen.py", "development_diagnostics.py",
        "synthetic_evaluation_run.py", "evaluation_ranking.py", "evaluation_checks.py",
        "evaluation_inference.py", "validation_selection.py", "validation_receipt.py",
        "training_schedule.py",
    )),
    "src/baseline_data.py", "src/data.py", "src/model_adapter.py",
    "src/models/bpr_mf.py", "src/models/lightgcn.py", "src/models/lightgcnpp.py",
)


def _read_json(path):
    return json.loads(path.read_bytes())


def _positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _check_parameters(model, parameters):
    if model not in MODEL_NAMES:
        raise ValueError(f"Unsupported model in the configured release runner: {model}")
    keys = {"embedding_dim", "learning_rate", "l2"}
    if model != "bpr_mf":
        keys.add("layers")
    if model == "lightgcnpp":
        keys.update(("alpha", "beta", "gamma"))
    if set(parameters) != keys:
        raise ValueError(f"Unexpected or missing hyperparameters for {model}")
    if not _positive_number(parameters["learning_rate"]) or not _positive_number(parameters["l2"]):
        raise ValueError(f"Learning rate and L2 must be positive for {model}")
    for key in keys & {"embedding_dim", "layers"}:
        if type(parameters[key]) is not int or parameters[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if model == "lightgcnpp" and (
        any(type(parameters[key]) not in (int, float) or not isfinite(parameters[key])
            for key in ("alpha", "beta", "gamma")) or not 0 <= parameters["gamma"] <= 1
    ):
        raise ValueError("Invalid LightGCN++ graph parameters")


def _check_run_settings(configuration, role):
    schedule = configuration.get("fit_schedule")
    keys = {"updates", "batch_size", "loss_block_size", "loss_denominator_floor", "loss_threshold"}
    if not isinstance(schedule, dict) or set(schedule) != keys:
        raise ValueError("Require the approved update schedule and loss rule")
    for name in ("updates", "batch_size", "loss_block_size"):
        if type(schedule[name]) is not int or schedule[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if schedule["updates"] < 2 * schedule["loss_block_size"]:
        raise ValueError("The update budget must contain both terminal loss blocks")
    if not _positive_number(schedule["loss_denominator_floor"]) or not _positive_number(schedule["loss_threshold"]):
        raise ValueError("Require a positive loss floor and change threshold")
    if type(configuration.get("cpu_threads")) is not int or configuration["cpu_threads"] < 1:
        raise ValueError("Require a positive CPU thread count")
    if configuration.get("infrastructure_retries") not in (0, 1):
        raise ValueError("Require an explicit retry allowance of zero or one")
    if configuration.get("ranking_tie_break") != "lexical_unit_id":
        raise ValueError("Require the approved stable unit ID tie rule")
    if configuration.get("output_visibility") != "private-internal":
        raise ValueError("Release receipts are restricted to private internal output")
    if role == "final":
        reporting = configuration["reporting"]
        CandidateBins(tuple(reporting["candidate_bin_upper_bounds"]),
                      reporting["random_replicates"], reporting["random_seed"])
        if type(reporting["joint_replicates"]) is not int or reporting["joint_replicates"] < 2:
            raise ValueError("Require at least two joint learner bootstrap replicates")
        for name in ("random_seed", "joint_seed"):
            if type(reporting[name]) is not int or reporting[name] < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


def preflight(plan, approval, freeze_receipt, run_configuration, validation_selection=None):
    """Check approved metadata, configuration and executable revision before source access."""
    checked = validate_pre_access(
        plan=plan, approval=approval, freeze_receipt=freeze_receipt,
        validation_selection=validation_selection,
    )
    freeze = _read_json(freeze_receipt)
    role = plan["role"]
    if freeze.get("status") != "frozen" or freeze.get("workstream") != WORKSTREAM:
        raise PermissionError("A frozen protocol receipt for this workstream is required")
    if not freeze.get("freeze_approval_reference"):
        raise PermissionError("Require the recorded protocol freeze approval")
    if freeze.get("release") != plan["release"] or freeze.get("source_sha256") != plan["source_sha256"]:
        raise ValueError("Requested release differs from the protocol freeze")
    runtime = {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__, "torch": str(torch.__version__),
    }
    if freeze.get("runtime") != runtime:
        raise ValueError("Runtime versions differ from the protocol freeze")
    raw_config = run_configuration.read_bytes()
    config_hash = sha256(raw_config).hexdigest()
    if config_hash != plan["run_configuration_sha256"] or config_hash != freeze["configuration_sha256"][role]:
        raise ValueError("Run configuration does not match the approved plan and freeze receipt")
    configuration = json.loads(raw_config)
    _check_run_settings(configuration, role)

    revision = check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if revision != freeze.get("source_revision"):
        raise ValueError("Checkout is at a different revision than the freeze receipt")
    changed = check_output(["git", "status", "--porcelain", "--", *CODE_FILES], cwd=REPO)
    if changed or set(freeze["code_sha256"]) != set(CODE_FILES) or any(
        _sha256(REPO / filename) != expected for filename, expected in freeze["code_sha256"].items()
    ):
        raise ValueError("Executable files differ from the frozen code manifest")
    if role == "validation":
        if set(configuration["trial_grid"]) != MODEL_NAMES:
            raise ValueError("Require the three frozen model families")
        for model, trials in configuration["trial_grid"].items():
            for parameters in trials.values():
                _check_parameters(model, parameters)
    return checked, configuration


def _execute_fits(work, output, configuration, adapter_factory):
    completed, failed, receipts = {}, {}, {}
    output.mkdir(exist_ok=False)
    ledger_hash = _sha256(work.inputs.access_ledger)
    retry_budget = configuration["infrastructure_retries"]
    for job_id, job in work.jobs.items():
        context = work.graphs[job.graph_sha256]
        parameters = {
            **job.parameters, "model": job.model, "seed": job.seed,
            "initialization_seed": initialization_seed(job.seed), "cpu_threads": configuration["cpu_threads"],
        }
        for attempt in range(1, retry_budget + 2):
            directory = output / f"{job_id}-attempt-{attempt}"
            directory.mkdir(exist_ok=False)
            fit_plan = directory / "fit-plan.json"
            _write_json(fit_plan, {
                "job_id": job_id, "attempt": attempt, "access_ledger_sha256": ledger_hash,
                "graph_sha256": job.graph_sha256, "configuration": parameters,
                "uses": [asdict(use) for use in job.uses],
            })
            started = perf_counter()
            progress = 0

            def record_update(update, _loss):
                nonlocal progress
                progress = update

            try:
                adapter = adapter_factory(context, parameters)
                summary = run_scheduled_updates(
                    context, adapter.fit_batch, seed=job.seed, record_update=record_update,
                    **configuration["fit_schedule"],
                )
                users, items = adapter.inference_factors()
                checkpoint = directory / "checkpoint.pt"
                adapter.save_checkpoint(checkpoint)
            except (FloatingPointError, TimeoutError, ConnectionError) as error:
                retry = isinstance(error, (TimeoutError, ConnectionError)) and attempt <= retry_budget
                failure = dict(job_id=job_id, attempt=attempt, status="retrying" if retry else "failed",
                               reason=type(error).__name__, completed_updates=progress,
                               elapsed_seconds=perf_counter() - started)
                _write_json(directory / "fit-failed.json", failure)
                if retry:
                    continue
                failed[job_id] = failure
                break

            path = directory / "fit-receipt.json"
            _write_json(path, {
                "job_id": job_id, "status": "complete", "attempt": attempt,
                "fit_plan_sha256": _sha256(fit_plan), "checkpoint_sha256": _sha256(checkpoint),
                "user_factors_sha256": array_hash(users), "item_factors_sha256": array_hash(items),
                "training": asdict(summary), "epoch_equivalent": summary.schedule.epoch_equivalent,
                "elapsed_seconds": perf_counter() - started,
            })
            completed[job_id] = FactorOutput(context.users, context.items, users, items)
            receipts[job_id] = _sha256(path)
            break
        print(f"{len(completed) + len(failed)}/{len(work.jobs)} unique fits processed", flush=True)
    return completed, failed, receipts


def _tie_order(work):
    unit_ids = {item for graph in work.graphs.values() for item in graph.items}
    return {item: index for index, item in enumerate(sorted(unit_ids))}


def _validation(work, output, access, configuration, completed, failed, receipts, tie_order):
    seeds = configuration["validation_seeds"]
    grid = configuration["trial_grid"]
    ordered = {model: list(trials) for model, trials in grid.items()}
    by_trial, fit_receipts = {}, {}
    for job_id, factors in completed.items():
        job = work.jobs[job_id]
        for use in job.uses:
            key = job.model, use.trial, use.protocol, job.seed
            by_trial[key] = factors
            fit_receipts[key] = receipts[job_id]
    plan = {
        "unit": configuration["unit"], "grid": grid, "ordered_trials": ordered,
        "validation_seeds": seeds, "near_tie_multiplier": configuration["near_tie_multiplier"],
    }
    selection = evaluate_validation_grid(
        work.cases[31], by_trial, ordered_trials=ordered, seeds=seeds,
        tie_order=tie_order, near_tie_multiplier=configuration["near_tie_multiplier"],
    )
    path = output / "selection-receipt.json"
    _write_json(path, {
        "scope": "foundationalassist-validation-selection",
        "release": access["plan"]["release"], "source_sha256": access["plan"]["source_sha256"],
        "protocol_freeze_sha256": access["protocol_freeze_sha256"],
        "access_ledger_sha256": _sha256(work.inputs.access_ledger),
        "fit_work_plan_sha256": _sha256(output / "fit-work-plan.json"),
        **selection_payload(plan, selection, by_trial, fit_receipts, failed),
    })
    return path


def _summarize_cell(summary):
    return {
        "evaluable": summary.evaluable_counts, "overlap": summary.overlap,
        "matched_cases": summary.matched_case_count, "candidate_baselines": summary.candidate_baselines,
        "macro_by_fit": [
            {"protocol": key[0], "model": key[1], "seed": key[2], "metrics": asdict(metrics),
             "by_subset": {name: asdict(row) for name, row in summary.subset_macro_by_fit[key].items()},
             "by_candidate_bin": {index: asdict(row) for index, row in summary.binned_macro_by_fit.get(key, {}).items()}}
            for key, metrics in summary.macro_by_fit.items()
        ],
        "confirmatory": [
            {"protocol": arm, "left": left, "right": right, **asdict(result)}
            for (arm, left, right), result in summary.confirmatory.items()
        ],
        "exploratory_joint_intervals": [
            {"left": left, "right": right, "metric": metric, **asdict(interval)}
            for (left, right, metric), interval in summary.cross_protocol_intervals.items()
        ],
    }


def _final(work, output, access, configuration, completed, failed, receipts, tie_order):
    margins = {(row["left"], row["right"], row["metric"]): row["margin"] for row in work.rank_margins}
    models = list(dict.fromkeys(pair[0] for pair in margins))
    models += [model for model in dict.fromkeys(pair[1] for pair in margins) if model not in models]
    reporting = configuration["reporting"]
    bins = CandidateBins(
        tuple(reporting["candidate_bin_upper_bounds"]), reporting["random_replicates"], reporting["random_seed"],
    )
    seeds = configuration["final_seeds"]
    comparisons = []
    for horizon, cases in work.cases.items():
        for policy in ("shared", "per_protocol"):
            fits = {
                (use.protocol, job.model, job.seed): completed[job_id]
                for job_id, job in work.jobs.items() if job_id in completed
                for use in job.uses if use.horizon == horizon and use.policy == policy
            }
            joint = JointBootstrapSettings(
                sorted(work.reference_learners[horizon]), reporting["joint_replicates"], reporting["joint_seed"],
            ) if policy == "shared" else None
            summary = evaluate_factor_primary_cell(
                cases, fits, models=models, seeds=seeds, tie_order=tie_order,
                candidate_bins=bins, joint_bootstrap=joint, confirmatory=policy == "shared" and horizon == 31,
            )
            result = _summarize_cell(summary)
            if policy == "shared":
                result["rank_changes"] = summarize_rank_changes(summary.macro_by_fit, models, seeds, margins)
            comparisons.append({"horizon_days": horizon, "policy": policy, "metrics": result})
    path = output / "evaluation-receipt.json"
    _write_json(path, {
        "scope": "foundationalassist-final", "visibility": "private-internal",
        "access_ledger_sha256": _sha256(work.inputs.access_ledger),
        "validation_selection_sha256": access["validation_selection_sha256"],
        "fit_receipts_sha256": receipts, "failed_fits": failed,
        "source_timestamp_parse_failures": work.inputs.source_missing_or_unparseable_times,
        "diagnostics_by_horizon": work.diagnostics, "comparisons": comparisons,
    })
    return path


def execute_role(
    data_directory, output_directory, *, plan, approval, run_configuration, freeze_receipt,
    validation_selection=None, adapter_factory=ModelAdapter,
):
    if output_directory.resolve().is_relative_to(REPO.resolve()):
        raise ValueError("Keep restricted run receipts and checkpoints outside the Git checkout")
    access, config = preflight(plan, approval, freeze_receipt, run_configuration, validation_selection)
    work = prepare_role_work(
        data_directory, output_directory, plan=plan, approval=approval, run_configuration=run_configuration,
        freeze_receipt=freeze_receipt, validation_selection=validation_selection, check_parameters=_check_parameters,
    )
    completed, failed, receipts = _execute_fits(work, output_directory / "fits", config, adapter_factory)
    finish = _validation if plan["role"] == "validation" else _final
    return finish(work, output_directory, access, config, completed, failed, receipts, _tie_order(work))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "approval", "run-configuration", "freeze-receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--validation-selection", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true", help="Execute the role after metadata checks")
    args = parser.parse_args()
    plan, approval = _read_json(args.plan), _read_json(args.approval)
    if not args.run:
        preflight(plan, approval, args.freeze_receipt, args.run_configuration, args.validation_selection)
        print("Approval, configuration and executable revision verified. No source CSV was opened.")
        return
    if args.source is None or args.output is None:
        parser.error("--run requires --source and --output")
    result = execute_role(
        args.source, args.output, plan=plan, approval=approval, run_configuration=args.run_configuration,
        freeze_receipt=args.freeze_receipt, validation_selection=args.validation_selection,
    )
    print(result)


if __name__ == "__main__":
    main()
