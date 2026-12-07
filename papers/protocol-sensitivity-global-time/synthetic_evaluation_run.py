"""Wire prefix graphs, fit receipts, and ranking for synthetic-only checks."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from time import perf_counter

from src.baseline_data import array_hash, digest, train_from_tables

from development_diagnostics import materialize_cell_inputs
from evaluation_ranking import (
    FactorOutput, JointBootstrapSettings, evaluate_factor_primary_cell, summarize_rank_changes,
)
from run_development_candidate_screen import _sha256, _write_json
from validation_receipt import read_final_selection


@dataclass(frozen=True)
class FitArtifact:
    graph_fingerprint: str
    configuration_fingerprint: str
    factors: FactorOutput
    fit_receipt_sha256: str | None = None


def prefix_train_context(edges):
    if not edges:
        raise ValueError("The training graph has no edges")
    users, units = zip(*sorted(edges), strict=True)
    return train_from_tables(
        {"user_id": users, "skill_id": units},
        {"skill_id": sorted(set(units))},
        min_unseen=0,
    )


def run_synthetic_evaluation(
    load_fixture, provide_factors, output_directory, *,
    start, end, unit, min_seen, min_candidates, seeds, tie_order, configurations=None,
    replicates=19_999, fit_schedule=None, selection_receipt=None,
    selection_sha256=None, selection_policy="shared", candidate_bins=None, exploratory_bootstrap=None,
):
    """Run in-memory evaluation with a synthetic fixture and synthetic fit provider."""
    if selection_policy not in {"shared", "per_protocol"}:
        raise ValueError("Choose the shared or per_protocol configuration policy")
    rank_margins = None
    if selection_receipt is not None:
        if configurations is not None:
            raise ValueError("Use either explicit configurations or a pinned selection receipt")
        configurations_by_protocol, rank_margins = read_final_selection(
            selection_receipt, expected_sha256=selection_sha256, unit=unit,
            policy=selection_policy, final_seeds=seeds,
        )
    elif configurations is not None and selection_sha256 is None:
        configurations_by_protocol = {arm: configurations for arm in ("calendar", "role_bounded")}
    else:
        raise ValueError("Provide explicit configurations or a pinned selection receipt")
    plan = {
        "start_utc": start,
        "exclusive_end_utc": end,
        "unit": unit,
        "min_seen": min_seen,
        "min_candidates": min_candidates,
        "configurations_by_protocol": deepcopy(configurations_by_protocol),
        "selection_receipt_sha256": selection_sha256,
        "selection_policy": selection_policy if selection_receipt is not None else None,
        "seeds": list(seeds),
        "tie_order": dict(tie_order),
        "replicates": replicates,
        "fit_schedule": deepcopy(fit_schedule),
        "candidate_bins": asdict(candidate_bins) if candidate_bins is not None else None,
        "exploratory_bootstrap": deepcopy(exploratory_bootstrap),
    }
    models = list(plan["configurations_by_protocol"]["calendar"])
    if len(models) != 3 or set(models) != set(plan["configurations_by_protocol"]["role_bounded"]):
        raise ValueError("Require the same three models in both protocols")
    if len(plan["seeds"]) < 4 or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Require at least four distinct scheduled seeds")
    plan_fingerprint = digest(plan)
    module_directory = Path(__file__).resolve().parent
    repository = module_directory.parent.parent
    revision = check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    dirty = bool(check_output(["git", "status", "--porcelain"], cwd=repository, text=True))
    output_directory.mkdir(exist_ok=False)
    code_files = (
        "synthetic_evaluation_run.py", "development_diagnostics.py",
        "evaluation_checks.py", "evaluation_ranking.py", "evaluation_inference.py",
        "run_development_candidate_screen.py", "../../src/baseline_data.py",
    )
    if selection_receipt is not None:
        code_files += ("validation_receipt.py",)
    if fit_schedule is not None:
        code_files += (
            "checkpointed_fit.py", "training_schedule.py", "training_resume.py",
            "../../src/model_adapter.py", "../../src/models/bpr_mf.py",
            "../../src/models/lightgcn.py", "../../src/models/lightgcnpp.py",
        )
    ledger = output_directory / "access-ledger.json"
    _write_json(ledger, {
        "scope": "synthetic-only",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "dirty_worktree": dirty,
        "configuration_sha256": plan_fingerprint,
        "plan": plan,
        "code_sha256": {name: _sha256(module_directory / name) for name in code_files},
    })

    rows = load_fixture()
    fixture_fingerprint = sha256(rows.to_json(orient="split", date_format="iso").encode()).hexdigest()
    reference_ids = set() if exploratory_bootstrap is not None else None
    cases, edges = materialize_cell_inputs(
        rows, plan["start_utc"], plan["exclusive_end_utc"], unit=unit,
        min_seen=min_seen, min_candidates=min_candidates, reference_ids=reference_ids,
    )
    outputs = {}
    for arm, arm_edges in edges.items():
        context = prefix_train_context(arm_edges)
        for model, parameters in plan["configurations_by_protocol"][arm].items():
            for seed in plan["seeds"]:
                configuration = {**parameters, "model": model, "seed": seed, "protocol": arm}
                configuration_fingerprint = digest(configuration)
                started = perf_counter()
                artifact = provide_factors(context, deepcopy(configuration))
                elapsed = perf_counter() - started
                if (
                    artifact.graph_fingerprint != context.fingerprint
                    or artifact.configuration_fingerprint != configuration_fingerprint
                    or tuple(artifact.factors.users) != context.users
                    or tuple(artifact.factors.items) != context.items
                ):
                    raise ValueError("Synthetic factor provenance does not match the scheduled fit")
                outputs[arm, model, seed] = artifact.factors
                _write_json(output_directory / f"fit-{len(outputs):03d}.json", {
                    "scope": "synthetic-only", "protocol": arm, "model": model, "seed": seed,
                    "access_ledger_sha256": _sha256(ledger),
                    "fixture_sha256": fixture_fingerprint,
                    "graph_sha256": context.fingerprint,
                    "configuration_sha256": configuration_fingerprint,
                    "configuration": configuration,
                    "user_factors_sha256": array_hash(artifact.factors.user_factors),
                    "item_factors_sha256": array_hash(artifact.factors.item_factors),
                    "provider_seconds": elapsed,
                    "scheduled_fit_receipt_sha256": artifact.fit_receipt_sha256,
                    "graph_edges": len(context.edge_users),
                })
    result = evaluate_factor_primary_cell(
        cases, outputs, models=models, seeds=plan["seeds"],
        tie_order=plan["tie_order"], replicates=replicates, candidate_bins=candidate_bins,
        confirmatory=selection_policy == "shared",
        joint_bootstrap=JointBootstrapSettings(reference_learners=sorted(reference_ids), **exploratory_bootstrap)
        if reference_ids is not None else None,
    )
    rank_changes = None
    if rank_margins is not None and selection_policy == "shared":
        margins = {(row["left"], row["right"], row["metric"]): row["margin"] for row in rank_margins}
        rank_changes = summarize_rank_changes(result.macro_by_fit, models, plan["seeds"], margins)
    _write_json(output_directory / "evaluation-receipt.json", {
        "scope": "synthetic-only",
        "access_ledger_sha256": _sha256(ledger),
        "fixture_sha256": fixture_fingerprint,
        "completed_fits": len(outputs),
        "evaluable_counts": result.evaluable_counts,
        "matched_case_count": result.matched_case_count,
        "confirmatory_contrasts": len(result.confirmatory),
        "confirmatory_results": [
            dict(protocol=arm, left=left, right=right, **asdict(contrast))
            for (arm, left, right), contrast in result.confirmatory.items()
        ],
        "rank_changes": rank_changes,
        "exploratory_cross_protocol_intervals": [
            dict(left=left, right=right, metric=metric, **asdict(interval))
            for (left, right, metric), interval in result.cross_protocol_intervals.items()
        ],
        "overlap": result.overlap,
        "candidate_baselines": result.candidate_baselines,
        "macro_by_fit": [
            dict(protocol=arm, model=model, seed=seed, metrics=asdict(metrics),
                 by_subset={name: asdict(values) for name, values in result.subset_macro_by_fit[key].items()},
                 by_candidate_bin={index: asdict(values)
                                   for index, values in result.binned_macro_by_fit.get(key, {}).items()})
            for key, metrics in result.macro_by_fit.items() for arm, model, seed in (key,)
        ],
    })
    return result
