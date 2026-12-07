"""Build role-scoped fit schedules from bounded, approved release inputs."""

from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import isfinite

from src.baseline_data import TrainContext, digest

from development_diagnostics import UNITS, materialize_cell_inputs
from evaluation_ranking import METRIC_FIELDS
from release_inputs import PreparedRelease, prepare_release_inputs
from run_development_candidate_screen import _sha256, _write_json
from synthetic_evaluation_run import prefix_train_context
from validation_receipt import read_final_selection


@dataclass(frozen=True)
class FitUse:
    horizon: int
    protocol: str
    policy: str
    trial: str | None = None


@dataclass
class FitJob:
    graph_sha256: str
    model: str
    seed: int
    parameters: dict
    uses: list[FitUse] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedRole:
    inputs: PreparedRelease
    cases: dict
    graphs: dict[str, TrainContext]
    jobs: dict[str, FitJob]
    rank_margins: list | None
    reference_learners: dict[int, set[str]]
    diagnostics: dict[int, dict]


def prepare_role_work(
    data_directory, output_directory, *, plan, approval, run_configuration, freeze_receipt,
    validation_selection=None, check_parameters=None,
):
    """Prepare exact graph/configuration/seed jobs after the role-specific input checks."""
    role = plan.get("role")
    policies = {}
    rank_margins = None

    def check_configuration(configuration):
        nonlocal rank_margins
        horizons = plan.get("horizons_days")
        if role not in {"validation", "final"} or not isinstance(horizons, list) or 31 not in horizons:
            raise ValueError("A fit plan requires a scheduled role and its 31-day window")
        if configuration.get("unit") not in UNITS:
            raise ValueError("Require an approved recommendation unit")
        if any(type(configuration.get(name)) is not int or configuration[name] < 1 for name in ("m", "q")):
            raise ValueError("Require approved positive m and q")
        seed_field = "validation_seeds" if role == "validation" else "final_seeds"
        seeds = configuration.get(seed_field)
        minimum = 2 if role == "validation" else 4
        if (
            not isinstance(seeds, list) or len(seeds) < minimum
            or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds)
        ):
            raise ValueError(f"Require at least {minimum} distinct {role} seeds")
        if role == "validation":
            grid = configuration.get("trial_grid")
            if not isinstance(grid, dict) or len(grid) != 3:
                raise ValueError("Require three ordered model grids")
            if any(not isinstance(trials, dict) or not trials for trials in grid.values()):
                raise ValueError("Every model grid needs at least one trial")
            spaces = {len(trials) for trials in grid.values()}
            if len(spaces) != 1:
                raise ValueError("Require the same number of scheduled trials for each model")
            multiplier = configuration.get("near_tie_multiplier")
            if not isinstance(multiplier, (int, float)) or not isfinite(multiplier) or multiplier < 0:
                raise ValueError("Require an approved tuning near-tie multiplier")
        else:
            if validation_selection is None:
                raise PermissionError("Final fit planning requires a validation selection receipt")
            for policy in ("shared", "per_protocol"):
                selected, margins = read_final_selection(
                    validation_selection, expected_sha256=plan.get("validation_selection_sha256"),
                    unit=configuration["unit"], policy=policy, final_seeds=seeds,
                    expected_scope="foundationalassist-validation-selection",
                )
                policies[policy] = selected
                models = list(selected["calendar"])
                if len(models) != 3 or set(models) != set(selected["role_bounded"]):
                    raise ValueError("Require the same three selected models in both protocols")
                if policy == "shared":
                    expected = {(left, right, metric) for left, right in combinations(models, 2)
                                for metric in METRIC_FIELDS}
                    if not isinstance(margins, list) or len(margins) != len(expected):
                        raise ValueError("Require the full validation-derived near-tie margin table")
                    found = {(row["left"], row["right"], row["metric"]) for row in margins}
                    if found != expected or any(
                        value is not None and (not isfinite(value) or value < 0)
                        for value in (row["margin"] for row in margins)
                    ):
                        raise ValueError("Invalid validation-derived near-tie margin table")
                    rank_margins = margins
        parameter_sets = (
            (parameters for trials in grid.values() for parameters in trials.values())
            if role == "validation" else
            (parameters for arms in policies.values() for models in arms.values() for parameters in models.values())
        )
        for parameters in parameter_sets:
            if not isinstance(parameters, dict) or {"model", "seed", "initialization_seed", "trial", "protocol"} & parameters.keys():
                raise ValueError("Trial parameters must be mappings without reserved fit identity keys")
        if check_parameters is not None:
            model_parameters = (
                [(model, params) for model, trials in grid.items() for params in trials.values()]
                if role == "validation" else
                [(model, params) for arms in policies.values() for models in arms.values()
                 for model, params in models.items()]
            )
            for model, parameters in model_parameters:
                check_parameters(model, parameters)

    prepared = prepare_release_inputs(
        data_directory, output_directory, plan=plan, approval=approval,
        run_configuration=run_configuration, freeze_receipt=freeze_receipt,
        validation_selection=validation_selection, check_configuration=check_configuration,
    )
    configuration = prepared.run_configuration
    cases, graphs, jobs, reference_learners, diagnostics = {}, {}, {}, {}, {}
    seed_field = "validation_seeds" if role == "validation" else "final_seeds"
    for horizon, cell in prepared.cells.items():
        if role == "validation" and horizon != 31:
            continue
        reference_learners[horizon] = set()
        diagnostics[horizon] = {}
        cases[horizon], edges = materialize_cell_inputs(
            cell.rows, cell.start_utc, cell.exclusive_end_utc, unit=configuration["unit"],
            min_seen=configuration["m"], min_candidates=configuration["q"],
            reference_ids=reference_learners[horizon], diagnostics=diagnostics[horizon],
        )
        for protocol, arm_edges in edges.items():
            if not any(case.labels for case in cases[horizon][protocol].values()):
                if role == "validation":
                    raise ValueError("Primary validation has an empty evaluable protocol cohort")
                continue
            context = prefix_train_context(arm_edges)
            graph_hash = context.fingerprint
            graphs.setdefault(graph_hash, context)
            requested = (
                [(model, trial, "validation", parameters)
                 for model, trials in configuration["trial_grid"].items() for trial, parameters in trials.items()]
                if role == "validation" else
                [(model, None, policy, parameters)
                 for policy, arms in policies.items() for model, parameters in arms[protocol].items()]
            )
            for model, trial, policy, parameters in requested:
                for seed in configuration[seed_field]:
                    identity = dict(graph_sha256=graph_hash, model=model, seed=seed, parameters=parameters)
                    fit_id = digest(identity)
                    if fit_id not in jobs:
                        jobs[fit_id] = FitJob(**identity)
                    jobs[fit_id].uses.append(FitUse(horizon, protocol, policy, trial))
    _write_json(output_directory / "fit-work-plan.json", {
        "status": "planned", "role": role, "access_ledger_sha256": _sha256(prepared.access_ledger),
        "fits": [{"fit_id": fit_id, **asdict(job)} for fit_id, job in jobs.items()],
    })
    return PreparedRole(prepared, cases, graphs, jobs, rank_margins, reference_learners, diagnostics)
