"""Select shared and arm-specific configurations from one in-memory validation grid."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean, stdev

from evaluation_checks import ScoringCase
from evaluation_inference import PROTOCOLS
from evaluation_ranking import FactorOutput, RankingMetrics, average_metrics, score_case, scores_from_factors


@dataclass(frozen=True)
class PairedGap:
    mean: float
    sample_sd: float


@dataclass(frozen=True)
class ObjectiveSelection:
    selected: str
    highest_mean: str
    runner_up: str | None
    highest_vs_runner_up: PairedGap | None
    near_ties: tuple[str, ...]
    means: dict[str, float]
    selected_vs_alternatives: dict[str, PairedGap]


@dataclass(frozen=True)
class ModelSelection:
    excluded_trials: tuple[str, ...]
    shared: ObjectiveSelection
    by_protocol: dict[str, ObjectiveSelection]


@dataclass(frozen=True)
class ValidationGridResult:
    evaluable_counts: dict[str, int]
    scores: dict[tuple[str, str, str, int], float]
    by_model: dict[str, ModelSelection]
    metrics_by_fit: dict[tuple[str, str, str, int], RankingMetrics]


def _paired_gap(left, right):
    differences = [a - b for a, b in zip(left, right, strict=True)]
    return PairedGap(mean(differences), stdev(differences))


def _select(seeded_scores, multiplier):
    means = {trial: mean(values) for trial, values in seeded_scores.items()}
    order_by_mean = sorted(means, key=means.__getitem__, reverse=True)
    best = order_by_mean[0]
    runner_up = order_by_mean[1] if len(order_by_mean) > 1 else None
    gaps = {trial: _paired_gap(seeded_scores[best], values) for trial, values in seeded_scores.items()}
    near_ties = tuple(trial for trial, gap in gaps.items() if gap.mean <= multiplier * gap.sample_sd)
    selected = near_ties[0]
    return ObjectiveSelection(
        selected, best, runner_up, gaps[runner_up] if runner_up is not None else None, near_ties, means,
        {trial: _paired_gap(seeded_scores[selected], values)
         for trial, values in seeded_scores.items() if trial != selected},
    )


def select_model_grid(
    ordered_trials: Sequence[str],
    scores: Mapping[tuple[str, str, int], float],
    *,
    seeds: Sequence[int],
    near_tie_multiplier: float,
) -> ModelSelection:
    """Choose configurations from trials scored at every seed in both arms."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Require at least two distinct validation seeds")
    if not ordered_trials or len(set(ordered_trials)) != len(ordered_trials):
        raise ValueError("Require a nonempty ordered list of distinct trials")
    if not isfinite(near_tie_multiplier) or near_tie_multiplier < 0:
        raise ValueError("Require an explicit finite nonnegative tuning near-tie multiplier")
    scheduled = {
        (trial, protocol, seed) for trial in ordered_trials for protocol in PROTOCOLS for seed in seeds
    }
    if set(scores) - scheduled:
        raise ValueError("Validation scores include an unscheduled trial, protocol, or seed")
    if any(not isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Validation NDCG@10 scores must be finite and between 0 and 1")

    eligible, excluded = [], []
    for trial in ordered_trials:
        if all((trial, protocol, seed) in scores for protocol in PROTOCOLS for seed in seeds):
            eligible.append(trial)
        else:
            excluded.append(trial)
    if not eligible:
        raise ValueError("No configuration has every scheduled score in both protocols")

    by_protocol = {
        protocol: {trial: [scores[trial, protocol, seed] for seed in seeds] for trial in eligible}
        for protocol in PROTOCOLS
    }
    shared_scores = {
        trial: [mean(scores[trial, protocol, seed] for protocol in PROTOCOLS) for seed in seeds]
        for trial in eligible
    }
    return ModelSelection(
        tuple(excluded),
        _select(shared_scores, near_tie_multiplier),
        {protocol: _select(values, near_tie_multiplier) for protocol, values in by_protocol.items()},
    )


def evaluate_validation_grid(
    cases: Mapping[str, Mapping[str, ScoringCase]],
    fit_outputs: Mapping[tuple[str, str, str, int], FactorOutput],
    *,
    ordered_trials: Mapping[str, Sequence[str]],
    seeds: Sequence[int],
    tie_order: Mapping[str, int],
    near_tie_multiplier: float,
) -> ValidationGridResult:
    """Score validation factors on fixed arm cohorts and select without final inference."""
    if set(cases) != set(PROTOCOLS) or not ordered_trials:
        raise ValueError("Require both protocol cohorts and an ordered model grid")
    evaluable = {
        protocol: {learner: case for learner, case in rows.items() if case.labels}
        for protocol, rows in cases.items()
    }
    if not all(evaluable.values()):
        raise ValueError("Both primary validation cohorts must have evaluable learners")
    metrics_by_fit = {}
    for (model, trial, protocol, seed), output in fit_outputs.items():
        if model not in ordered_trials or trial not in ordered_trials[model] or protocol not in PROTOCOLS or seed not in seeds:
            raise ValueError("Validation factors include an unscheduled fit")
        relevant = evaluable[protocol]
        predictions = scores_from_factors(relevant, output)
        metrics_by_fit[model, trial, protocol, seed] = average_metrics([
            score_case(case, predictions[learner], tie_order=tie_order)
            for learner, case in sorted(relevant.items())
        ])
    scores = {key: metrics.ndcg_at_10 for key, metrics in metrics_by_fit.items()}
    return ValidationGridResult(
        {protocol: len(rows) for protocol, rows in evaluable.items()}, scores,
        {
            model: select_model_grid(
                trials, {(trial, arm, seed): value for (family, trial, arm, seed), value in scores.items()
                         if family == model},
                seeds=seeds, near_tie_multiplier=near_tie_multiplier,
            )
            for model, trials in ordered_trials.items()
        },
        metrics_by_fit,
    )
