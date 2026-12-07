"""Reference calculations for synthetic checks of the evaluation design."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from bisect import bisect_left
from math import isfinite
from statistics import mean

import numpy as np


def terminal_loss_flag(
    losses: Mapping[int, float],
    *,
    terminal_update: int,
    block_size: int,
    denominator_floor: float,
    threshold: float,
) -> bool:
    """Flag incomplete or unstable terminal blocks without looking at targets."""
    if block_size < 1 or terminal_update < 2 * block_size:
        raise ValueError("Require two complete terminal blocks")
    if not isfinite(denominator_floor) or denominator_floor <= 0:
        raise ValueError("Require a finite positive denominator floor")
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("Require a finite nonnegative threshold")

    first_update = terminal_update - 2 * block_size + 1
    terminal_losses = [
        losses.get(update, float("nan"))
        for update in range(first_update, terminal_update + 1)
    ]
    if any(not isfinite(loss) for loss in terminal_losses):
        return True
    earlier = mean(terminal_losses[:block_size])
    later = mean(terminal_losses[block_size:])
    return abs(later - earlier) / max(earlier, denominator_floor) > threshold


def random_ranking_baseline(
    label_counts: Sequence[tuple[int, int]], *, replicates: int, seed: int
) -> dict[str, float] | None:
    """Estimate the uniform-ranking baseline for one evaluable learner bin."""
    if replicates < 2:
        raise ValueError("Require at least two replicates for the Monte Carlo SE")
    if not label_counts:
        return None
    rng = np.random.default_rng(seed)
    ndcg = np.zeros(replicates)
    reciprocal_rank = np.zeros(replicates)
    for candidates, labels in label_counts:
        if not 1 <= labels <= candidates:
            raise ValueError("Require a nonempty label set contained in the candidates")
        k = min(10, candidates)
        ranks = np.arange(1, k + 1)
        discounts = 1 / np.log2(ranks + 1)
        ideal = discounts[:labels].sum()
        # Sampling hit indicators by remaining label counts has the same
        # distribution as drawing ordered candidate IDs without replacement.
        remaining_labels = np.full(replicates, labels, dtype=int)
        found = np.zeros(replicates, dtype=bool)
        for rank, discount in zip(ranks, discounts, strict=True):
            hits = rng.integers(candidates - rank + 1, size=replicates) < remaining_labels
            ndcg += hits * (discount / ideal)
            reciprocal_rank += (hits & ~found) / rank
            remaining_labels -= hits
            found |= hits

    report = {}
    for name, values in (("ndcg_at_10", ndcg), ("mrr_at_10", reciprocal_rank)):
        averages = values / len(label_counts)
        report[name] = float(averages.mean())
        report[f"{name}_mc_se"] = float(averages.std(ddof=1) / np.sqrt(replicates))
    return report


@dataclass(frozen=True)
class ScoringCase:
    event_key: int
    candidates: frozenset[str]
    labels: frozenset[str]
    raw_labels: frozenset[str] | None = field(default=None, compare=False)


def identical_evaluation_learners(
    calendar: Mapping[str, ScoringCase], relative: Mapping[str, ScoringCase]
) -> set[str]:
    """Match evaluable cases by learner, source event, candidate and label IDs."""
    return {
        learner
        for learner in calendar.keys() & relative.keys()
        if calendar[learner].labels and calendar[learner] == relative[learner]
    }


@dataclass(frozen=True)
class CandidateBins:
    upper_bounds: tuple[int, ...]
    replicates: int
    seed: int

    def __post_init__(self):
        if any(type(bound) is not int or bound < 1 for bound in self.upper_bounds):
            raise ValueError("Candidate bin bounds must be positive integers")
        if tuple(sorted(set(self.upper_bounds))) != self.upper_bounds:
            raise ValueError("Candidate bin bounds must be strictly increasing")
        if type(self.replicates) is not int or self.replicates < 2:
            raise ValueError("Require at least two random-ranking replicates")

    def index(self, candidate_count):
        return bisect_left(self.upper_bounds, candidate_count)


def summarize_overlap(calendar, relative):
    """Summarize agreement among the shared evaluable learners."""
    shared = sorted(calendar.keys() & relative.keys())
    pairs = [(calendar[learner], relative[learner]) for learner in shared]
    n = len(pairs)
    raw_available = all(left.raw_labels is not None and right.raw_labels is not None for left, right in pairs)
    return {
        "shared_evaluable": n,
        "calendar_only": len(calendar) - n,
        "role_bounded_only": len(relative) - n,
        "calendar_shared_share": n / len(calendar) if calendar else None,
        "role_bounded_shared_share": n / len(relative) if relative else None,
        "same_target_event_share": mean(a.event_key == b.event_key for a, b in pairs) if n else None,
        "same_raw_labels_share": mean(a.raw_labels == b.raw_labels for a, b in pairs) if n and raw_available else None,
        "same_rankable_labels_share": mean(a.labels == b.labels for a, b in pairs) if n else None,
        "rankable_label_jaccard": mean(len(a.labels & b.labels) / len(a.labels | b.labels)
                                      for a, b in pairs) if n else None,
    }


def summarize_candidate_baselines(evaluable, bins):
    """Use common bin boundaries and the same evaluable learners as model scoring."""
    summaries = {}
    streams = np.random.SeedSequence(bins.seed).spawn(len(evaluable))
    for (protocol, cases), stream in zip(evaluable.items(), streams, strict=True):
        groups = [[] for _ in range(len(bins.upper_bounds) + 1)]
        for case in cases.values():
            groups[bins.index(len(case.candidates))].append((len(case.candidates), len(case.labels)))
        summaries[protocol] = []
        for index, (counts, seed) in enumerate(zip(groups, stream.spawn(len(groups)), strict=True)):
            baseline = random_ranking_baseline(counts, replicates=bins.replicates, seed=seed)
            if baseline is not None:
                baseline["recall_at_10"] = mean(min(10, size) / size for size, _ in counts)
            summaries[protocol].append(dict(
                index=index,
                lower_inclusive=1 if index == 0 else bins.upper_bounds[index - 1] + 1,
                upper_inclusive=bins.upper_bounds[index] if index < len(bins.upper_bounds) else None,
                evaluable=len(counts), random_baseline=baseline,
            ))
    return summaries
