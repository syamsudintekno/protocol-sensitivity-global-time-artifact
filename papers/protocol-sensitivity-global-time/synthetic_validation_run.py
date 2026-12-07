"""Exercise graph materialization, scheduled fits and validation selection on fixtures."""

from checkpointed_fit import run_checkpointed_fit
from development_diagnostics import materialize_cell_inputs
from run_development_candidate_screen import _write_json
from synthetic_evaluation_run import prefix_train_context
from validation_receipt import run_synthetic_validation_selection


def run_synthetic_validation_grid(
    load_rows, adapter_factory, output_directory, *,
    start, end, unit, min_seen, min_candidates, trial_grid, seeds, tie_order,
    near_tie_multiplier, fit_schedule,
):
    """Run each scheduled validation fit once and write a checksum-ready selection."""
    scheduled_cell = dict(
        start_utc=start, exclusive_end_utc=end, min_seen=min_seen,
        min_candidates=min_candidates, fit_schedule=fit_schedule,
    )
    fit_receipts = {}
    failed_fits = {}

    def load_cases_and_factors():
        cases, edges = materialize_cell_inputs(
            load_rows(), start, end, unit=unit, min_seen=min_seen, min_candidates=min_candidates,
        )
        if any(not any(case.labels for case in arm_cases.values()) for arm_cases in cases.values()):
            raise ValueError("Both primary validation cohorts must have evaluable learners")
        contexts = {arm: prefix_train_context(arm_edges) for arm, arm_edges in edges.items()}
        outputs = {}
        ledger = output_directory / "access-ledger.json"
        ordinal = 0
        for model, trials in trial_grid.items():
            for trial, parameters in trials.items():
                for protocol, context in contexts.items():
                    for seed in seeds:
                        ordinal += 1
                        key = model, trial, protocol, seed
                        configuration = {
                            **parameters, "model": model, "trial": trial,
                            "protocol": protocol, "seed": seed,
                        }
                        attempt = output_directory / f"trial-fit-{ordinal:03d}"
                        try:
                            fit = run_checkpointed_fit(
                                context, configuration, attempt, access_ledger=ledger,
                                adapter_factory=adapter_factory,
                            )
                        except FloatingPointError:
                            failure = {"model": model, "trial": trial, "protocol": protocol,
                                       "seed": seed, "reason": "nonfinite training loss or factors"}
                            _write_json(attempt / "fit-failed.json", failure)
                            failed_fits[key] = failure
                            continue
                        outputs[key] = fit.factors
                        fit_receipts[key] = fit.fit_receipt_sha256
        return cases, outputs

    return run_synthetic_validation_selection(
        load_cases_and_factors, output_directory, trial_grid=trial_grid, seeds=seeds, unit=unit,
        tie_order=tie_order, near_tie_multiplier=near_tie_multiplier, scheduled_cell=scheduled_cell,
        fit_receipts=fit_receipts, failed_fits=failed_fits,
    )
