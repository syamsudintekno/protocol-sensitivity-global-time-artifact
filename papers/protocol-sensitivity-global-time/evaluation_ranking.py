"""In-memory full ranking for materialized scoring cases and model scores."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, log2
from statistics import mean, stdev

import numpy as np

from evaluation_checks import (
    CandidateBins, ScoringCase, identical_evaluation_learners, summarize_candidate_baselines, summarize_overlap,
)
from evaluation_inference import (
    PROTOCOLS, ContrastResult, ExploratoryGapInterval, classify_rank_change,
    confirmatory_family, joint_learner_gap_interval,
)

METRIC_FIELDS = ("recall_at_10", "ndcg_at_10", "mrr_at_10")


@dataclass(frozen=True)
class RankingMetrics:
    recall_at_10: float
    ndcg_at_10: float
    mrr_at_10: float


def average_metrics(per_learner: Sequence[RankingMetrics]) -> RankingMetrics:
    return RankingMetrics(
        mean(row.recall_at_10 for row in per_learner),
        mean(row.ndcg_at_10 for row in per_learner),
        mean(row.mrr_at_10 for row in per_learner),
    )


def paired_metric_gaps(macro_by_fit, models, seeds):
    """Keep paired seed differences by model pair, metric, and protocol."""
    for left, right in combinations(models, 2):
        for metric in METRIC_FIELDS:
            by_protocol = {
                arm: [
                    getattr(macro_by_fit[arm, left, seed], metric)
                    - getattr(macro_by_fit[arm, right, seed], metric)
                    for seed in seeds
                    if (arm, left, seed) in macro_by_fit and (arm, right, seed) in macro_by_fit
                ]
                for arm in PROTOCOLS
            }
            yield (left, right, metric), by_protocol


def summarize_rank_changes(macro_by_fit, models, seeds, margins):
    summaries = []
    for (left, right, metric), differences in paired_metric_gaps(macro_by_fit, models, seeds):
        margin = margins[left, right, metric]
        gaps = {arm: mean(values) if len(values) == len(seeds) else None
                for arm, values in differences.items()}
        classification = None
        if all(gap is not None for gap in gaps.values()):
            classification = classify_rank_change(gaps["calendar"], gaps["role_bounded"], margin)
        summaries.append(dict(
            left=left, right=right, metric=metric, margin=margin,
            gaps_by_protocol=gaps,
            seed_sd_by_protocol={
                arm: stdev(values) if len(values) == len(seeds) and len(values) >= 2 else None
                for arm, values in differences.items()
            },
            classification=classification,
        ))
    return summaries


@dataclass(frozen=True)
class FactorOutput:
    """Factors and the matching row IDs from one trainer fit."""

    users: Sequence[str]
    items: Sequence[str]
    user_factors: np.ndarray
    item_factors: np.ndarray


@dataclass(frozen=True)
class JointBootstrapSettings:
    reference_learners: Sequence[str]
    replicates: int
    seed: int


@dataclass(frozen=True)
class EvaluationSummary:
    evaluable_counts: dict[str, int]
    matched_case_count: int
    macro_by_fit: dict[tuple[str, str, int], RankingMetrics]
    confirmatory: dict[tuple[str, str, str], ContrastResult]
    overlap: dict
    subset_macro_by_fit: dict[tuple[str, str, int], dict[str, RankingMetrics]]
    binned_macro_by_fit: dict[tuple[str, str, int], dict[int, RankingMetrics]]
    candidate_baselines: dict | None
    cross_protocol_intervals: dict[tuple[str, str, str], ExploratoryGapInterval]


def score_case(
    case: ScoringCase, scores: Mapping[str, float], *, tie_order: Mapping[str, int]
) -> RankingMetrics:
    """Score one evaluable case with an explicit, unique tie precedence."""
    if not case.labels or not case.labels <= case.candidates:
        raise ValueError("Require a nonempty rankable target set contained in the candidates")
    try:
        score_by_item = {item: float(scores[item]) for item in case.candidates}
        precedence = {item: tie_order[item] for item in case.candidates}
    except KeyError as error:
        raise ValueError(f"Missing score or tie key for candidate {error.args[0]}") from error
    if len(set(precedence.values())) != len(case.candidates):
        raise ValueError("Require a unique tie key for every candidate in the case")
    if any(not isfinite(score) for score in score_by_item.values()):
        raise ValueError("Require a finite score for every candidate")
    order = sorted(case.candidates, key=lambda item: (-score_by_item[item], precedence[item]))
    hits = [rank for rank, item in enumerate(order[:10], 1) if item in case.labels]
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(10, len(case.labels)) + 1))
    return RankingMetrics(
        recall_at_10=len(hits) / len(case.labels),
        ndcg_at_10=sum(1 / log2(rank + 1) for rank in hits) / ideal,
        mrr_at_10=1 / hits[0] if hits else 0.0,
    )


def scores_from_factors(
    cases: Mapping[str, ScoringCase], factors: FactorOutput
) -> dict[str, dict[str, float]]:
    """Dot-product scores for every focal candidate, using the fit's own ID axes."""
    user_rows = {user: index for index, user in enumerate(factors.users)}
    item_rows = {item: index for index, item in enumerate(factors.items)}
    if len(user_rows) != len(factors.users) or len(item_rows) != len(factors.items):
        raise ValueError("Require unique factor row IDs")
    user_factors = np.asarray(factors.user_factors)
    item_factors = np.asarray(factors.item_factors)
    if (
        user_factors.ndim != 2 or item_factors.ndim != 2
        or user_factors.shape[0] != len(user_rows)
        or item_factors.shape[0] != len(item_rows)
        or user_factors.shape[1] != item_factors.shape[1]
        or user_factors.shape[1] == 0
    ):
        raise ValueError("Factor dimensions do not match the fit's ID axes")

    scores = {}
    for learner, case in cases.items():
        if not case.labels:
            continue
        if learner not in user_rows:
            raise ValueError("Evaluable learner has no factor row")
        candidates = sorted(case.candidates)
        try:
            rows = [item_rows[item] for item in candidates]
        except KeyError as error:
            raise ValueError("Focal candidate has no factor row") from error
        with np.errstate(over="ignore", invalid="ignore"):
            values = item_factors[rows] @ user_factors[user_rows[learner]]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite score for a focal candidate")
        scores[learner] = dict(zip(candidates, values.tolist(), strict=True))
    return scores


def evaluate_factor_primary_cell(
    cases: Mapping[str, Mapping[str, ScoringCase]],
    factor_outputs: Mapping[tuple[str, str, int], FactorOutput],
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    tie_order: Mapping[str, int],
    replicates: int = 19_999,
    candidate_bins: CandidateBins | None = None,
    joint_bootstrap: JointBootstrapSettings | None = None,
    confirmatory: bool = True,
) -> EvaluationSummary:
    """Score one fit at a time from trainer factors; retain only metric summaries."""
    scored_fits = (
        (key, scores_from_factors(cases.get(key[0], {}), factors))
        for key, factors in factor_outputs.items()
    )
    return _evaluate_primary_cell(
        cases, scored_fits, models=models, seeds=seeds, tie_order=tie_order,
        replicates=replicates, candidate_bins=candidate_bins, confirmatory=confirmatory,
        joint_bootstrap=joint_bootstrap,
    )


def evaluate_primary_cell(
    cases: Mapping[str, Mapping[str, ScoringCase]],
    fit_scores: Mapping[tuple[str, str, int], Mapping[str, Mapping[str, float]]],
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    tie_order: Mapping[str, int],
    replicates: int = 19_999,
    candidate_bins: CandidateBins | None = None,
    joint_bootstrap: JointBootstrapSettings | None = None,
    confirmatory: bool = True,
) -> EvaluationSummary:
    """Bridge materialized primary-horizon cases to ranking and the six-test family."""
    return _evaluate_primary_cell(
        cases, fit_scores.items(), models=models, seeds=seeds, tie_order=tie_order,
        replicates=replicates, candidate_bins=candidate_bins, confirmatory=confirmatory,
        joint_bootstrap=joint_bootstrap,
    )


def _evaluate_primary_cell(
    cases: Mapping[str, Mapping[str, ScoringCase]],
    scored_fits: Iterable[tuple[tuple[str, str, int], Mapping[str, Mapping[str, float]]]],
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    tie_order: Mapping[str, int],
    replicates: int,
    candidate_bins: CandidateBins | None,
    joint_bootstrap: JointBootstrapSettings | None,
    confirmatory: bool,
) -> EvaluationSummary:
    if set(cases) != set(PROTOCOLS):
        raise ValueError("Require scoring cases for both protocols")
    evaluable = {
        protocol: {
            learner: case for learner, case in sorted(cases[protocol].items()) if case.labels
        }
        for protocol in PROTOCOLS
    }
    calendar, relative = (evaluable[arm] for arm in PROTOCOLS)
    matched = identical_evaluation_learners(calendar, relative)
    shared = calendar.keys() & relative.keys()
    by_protocol = {protocol: {} for protocol in PROTOCOLS}
    macro_by_fit, subset_macro_by_fit, binned_macro_by_fit = {}, {}, {}
    joint_scores = {}
    for (protocol, model, seed), scores_by_learner in scored_fits:
        if protocol not in PROTOCOLS or model not in models or seed not in seeds:
            raise ValueError(f"Unexpected fit: {(protocol, model, seed)}")
        model_scores = by_protocol[protocol].setdefault(model, {})
        per_learner = {}
        for learner, case in evaluable[protocol].items():
            if learner not in scores_by_learner:
                raise ValueError(f"Missing scores for an evaluable learner in {(protocol, model, seed)}")
            metrics = score_case(case, scores_by_learner[learner], tie_order=tie_order)
            per_learner[learner] = metrics
            model_scores.setdefault(learner, {})[seed] = metrics.ndcg_at_10
        if joint_bootstrap is not None:
            joint_scores[protocol, model, seed] = per_learner
        if per_learner:
            fit = protocol, model, seed
            macro_by_fit[fit] = average_metrics(list(per_learner.values()))
            subset_macro_by_fit[fit] = {
                name: average_metrics([per_learner[learner] for learner in sorted(learners)])
                for name, learners in (("shared_evaluable", shared), ("identical_cases", matched))
                if learners
            }
            if candidate_bins is not None:
                bins = {}
                for learner, row in per_learner.items():
                    index = candidate_bins.index(len(evaluable[protocol][learner].candidates))
                    bins.setdefault(index, []).append(row)
                binned_macro_by_fit[fit] = {index: average_metrics(rows) for index, rows in bins.items()}

    return EvaluationSummary(
        evaluable_counts={protocol: len(rows) for protocol, rows in evaluable.items()},
        matched_case_count=len(matched),
        macro_by_fit=macro_by_fit,
        confirmatory=confirmatory_family(
            by_protocol, learners={protocol: list(rows) for protocol, rows in evaluable.items()},
            models=models, seeds=seeds, replicates=replicates,
        ) if confirmatory else {},
        overlap=summarize_overlap(calendar, relative),
        subset_macro_by_fit=subset_macro_by_fit,
        binned_macro_by_fit=binned_macro_by_fit,
        cross_protocol_intervals=_joint_intervals(evaluable, joint_scores, models, seeds, joint_bootstrap)
        if joint_bootstrap is not None else {},
        candidate_baselines=summarize_candidate_baselines(evaluable, candidate_bins)
        if candidate_bins is not None else None,
    )


def _joint_intervals(evaluable, joint_scores, models, seeds, settings):
    intervals = {}
    for left, right in combinations(models, 2):
        if any((arm, model, seed) not in joint_scores for arm in PROTOCOLS
               for model in (left, right) for seed in seeds):
            continue
        for metric in METRIC_FIELDS:
            learner_gaps = {
                arm: {
                    learner: mean(
                        getattr(joint_scores[arm, left, seed][learner], metric)
                        - getattr(joint_scores[arm, right, seed][learner], metric)
                        for seed in seeds
                    )
                    for learner in evaluable[arm]
                }
                for arm in PROTOCOLS
            }
            intervals[left, right, metric] = joint_learner_gap_interval(
                settings.reference_learners, learner_gaps["calendar"], learner_gaps["role_bounded"],
                replicates=settings.replicates, seed=settings.seed,
            )
    return intervals
