"""Reference inference for the approved two-protocol confirmatory family."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import isfinite, sqrt
from statistics import variance

import numpy as np


PROTOCOLS = ("calendar", "role_bounded")


@dataclass(frozen=True)
class ContrastResult:
    estimate: float | None
    interval_95: tuple[float, float] | None
    raw_p: float | None
    holm_p: float | None
    reason: str | None


@dataclass(frozen=True)
class ExploratoryGapInterval:
    estimate: float | None
    interval_95: tuple[float, float] | None
    reference_count: int
    defined_draws: int
    empty_arm_draws: int


def joint_learner_gap_interval(
    reference_learners: Sequence[str],
    calendar_gaps: Mapping[str, float],
    relative_gaps: Mapping[str, float],
    *,
    replicates: int,
    seed: int,
) -> ExploratoryGapInterval:
    """Resample common reference IDs and subtract native arm means in each draw."""
    if type(replicates) is not int or replicates < 2:
        raise ValueError("Require at least two exploratory bootstrap replicates")
    if len(set(reference_learners)) != len(reference_learners):
        raise ValueError("Reference learner IDs must be unique")
    reference = sorted(reference_learners)
    if (calendar_gaps.keys() | relative_gaps.keys()) - set(reference):
        raise ValueError("All evaluable learners must belong to the common reference population")
    by_protocol = (calendar_gaps, relative_gaps)
    if any(not isfinite(gap) for gaps in by_protocol for gap in gaps.values()):
        raise ValueError("Require finite seed-averaged learner gaps")
    if not calendar_gaps or not relative_gaps:
        return ExploratoryGapInterval(None, None, len(reference), 0, 0)

    evaluable = np.array([[learner in gaps for gaps in by_protocol] for learner in reference])
    values = np.array([[gaps.get(learner, 0.0) for gaps in by_protocol] for learner in reference])
    observed = values.sum(axis=0) / evaluable.sum(axis=0)
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, replicates, 32):
        count = min(32, replicates - start)
        indices = rng.integers(len(reference), size=(count, len(reference)))
        denominators = evaluable[indices].sum(axis=1)
        defined = (denominators > 0).all(axis=1)
        means = values[indices].sum(axis=1)[defined] / denominators[defined]
        differences.extend((means[:, 1] - means[:, 0]).tolist())
    interval = tuple(map(float, np.quantile(differences, [0.025, 0.975]))) if len(differences) >= 2 else None
    return ExploratoryGapInterval(
        float(observed[1] - observed[0]), interval, len(reference),
        len(differences), replicates - len(differences),
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in the input order."""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Require p-values between zero and one")
    count = len(p_values)
    adjusted = [1.0] * count
    running_maximum = 0.0
    for position, index in enumerate(sorted(range(count), key=p_values.__getitem__)):
        running_maximum = max(running_maximum, (count - position) * p_values[index])
        adjusted[index] = min(1.0, running_maximum)
    return adjusted


def confirmatory_family(
    scores: Mapping[str, Mapping[str, Mapping[str, Mapping[int, float]]]],
    *,
    learners: Mapping[str, Sequence[str]],
    models: Sequence[str],
    seeds: Sequence[int],
    replicates: int = 19_999,
    root_seed: int = 73131,
) -> dict[tuple[str, str, str], ContrastResult]:
    """Test three model pairs per arm using scores indexed by arm, model, learner and seed."""
    if len(models) != 3 or len(set(models)) != 3:
        raise ValueError("Require three different models")
    if len(seeds) < 4 or len(set(seeds)) != len(seeds):
        raise ValueError("Require at least four distinct seeds")
    if replicates < 2 or set(learners) != set(PROTOCOLS):
        raise ValueError("Require both evaluable cohorts and at least two bootstrap replicates")

    pairs = list(combinations(models, 2))
    keys = []
    records = []
    adjustment_inputs = []
    streams = np.random.SeedSequence(root_seed).spawn(len(PROTOCOLS))
    for protocol, stream in zip(PROTOCOLS, streams, strict=True):
        ordered_learners = sorted(learners[protocol])
        if len(set(ordered_learners)) != len(ordered_learners):
            raise ValueError(f"Duplicate evaluable learner in {protocol}")
        per_model = {}
        unavailable = {}
        for model in models:
            try:
                model_scores = scores[protocol][model]
                values = np.array(
                    [[model_scores[learner][seed] for seed in seeds] for learner in ordered_learners],
                    dtype=float,
                )
            except (KeyError, TypeError, ValueError):
                unavailable[model] = "incomplete learner or seed scores"
                continue
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                unavailable[model] = "invalid NDCG score"
                continue
            per_model[model] = values

        eligible = [pair for pair in pairs if all(model in per_model for model in pair)]
        by_pair = {}
        if eligible and len(ordered_learners) >= 2:
            differences = np.column_stack([
                (per_model[left] - per_model[right]).mean(axis=1)
                for left, right in eligible
            ])
            observed = differences.mean(axis=0)
            centered = differences - observed
            boot_centered = np.empty((replicates, len(eligible)))
            rng = np.random.default_rng(stream)
            for start in range(0, replicates, 32):
                stop = min(start + 32, replicates)
                draw = rng.integers(
                    len(ordered_learners), size=(stop - start, len(ordered_learners))
                )
                boot_centered[start:stop] = centered[draw].mean(axis=1)
            # Centering and summation can move an exact boundary match by roundoff.
            tolerance = 16 * np.finfo(float).eps * np.max(abs(differences), axis=0)
            tail_counts = (abs(boot_centered) + tolerance >= abs(observed)).sum(axis=0)
            p_values = (1 + tail_counts) / (replicates + 1)
            intervals = np.quantile(boot_centered + observed, [0.025, 0.975], axis=0)
            for index, pair in enumerate(eligible):
                by_pair[pair] = (
                    float(observed[index]),
                    (float(intervals[0, index]), float(intervals[1, index])),
                    float(p_values[index]),
                    None,
                )

        for left, right in pairs:
            record = by_pair.get((left, right))
            if record is None:
                reason = "fewer than two evaluable learners"
                if len(ordered_learners) >= 2:
                    reason = "; ".join(
                        f"{model}: {unavailable[model]}"
                        for model in (left, right) if model in unavailable
                    )
                record = (None, None, None, reason)
            keys.append((protocol, left, right))
            records.append(record)
            adjustment_inputs.append(1.0 if record[2] is None else record[2])

    return {
        key: ContrastResult(estimate, interval, p_value, adjusted if p_value is not None else None, reason)
        for key, (estimate, interval, p_value, reason), adjusted in zip(
            keys, records, holm_adjust(adjustment_inputs), strict=True
        )
    }


def pooled_near_tie_margin(
    calendar_differences: Sequence[float], relative_differences: Sequence[float]
) -> float | None:
    """Use one pooled within-arm SD on paired validation differences."""
    calendar_df = len(calendar_differences) - 1
    relative_df = len(relative_differences) - 1
    if min(calendar_df, relative_df) < 1:
        return None
    if any(not isfinite(value) for values in (calendar_differences, relative_differences) for value in values):
        raise ValueError("Validation differences must be finite")
    pooled_variance = (
        calendar_df * variance(calendar_differences)
        + relative_df * variance(relative_differences)
    ) / (calendar_df + relative_df)
    return sqrt(pooled_variance)


def classify_rank_change(calendar_gap: float, relative_gap: float, margin: float | None) -> str | None:
    if margin is None:
        return None
    if min(abs(calendar_gap), abs(relative_gap)) <= margin:
        return "near_tie"
    if (calendar_gap > 0) != (relative_gap > 0):
        return "reversal"
    return "same_order"
