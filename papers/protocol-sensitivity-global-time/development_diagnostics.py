"""In-memory aggregate diagnostics for the draft role-bounded comparison."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, groupby, takewhile
from math import ceil
from statistics import median, quantiles

import pandas as pd

from evaluation_checks import ScoringCase


UNITS = ("skill_id", "node_code")


@dataclass(frozen=True)
class Event:
    key: int
    time: pd.Timestamp
    units: frozenset[str]


@dataclass(frozen=True)
class Anchor:
    event: Event
    seen: frozenset[str]


def candidate_floor(random_recall_cap):
    """Return the minimum candidate count for a top-10 random Recall limit."""
    cap = Fraction(str(random_recall_cap))
    if not 0 < cap < 1:
        raise ValueError("Random Recall cap must be strictly between zero and one")
    return ceil(10 / cap)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _distribution(values):
    if not values:
        return None
    deciles = quantiles(values, n=10, method="inclusive")
    return dict(minimum=min(values), p10=deciles[0], median=deciles[4], p90=deciles[8], maximum=max(values))


def _screen_quantiles(values, disclosure_floor):
    n = len(values)
    if n < disclosure_floor:
        return None
    summary = dict(n=n, median=None, p10=None, p90=None)
    if n >= 10:
        summary["median"] = median(values)
    if n >= 50:
        deciles = quantiles(values, n=10, method="inclusive")
        summary.update(p10=deciles[0], p90=deciles[-1])
    return summary


def _anchor(history, start):
    seen = set()
    selected = None
    for time, simultaneous in groupby(history, key=lambda event: event.time):
        events = list(simultaneous)
        if time >= start:
            # History is sorted by time and source key. All ties share the same prefix.
            target = next((event for event in events if event.units - seen), None)
            if target is not None:
                selected = Anchor(target, frozenset(seen))
        for event in events:
            seen.update(event.units)
    return selected


def _arm(histories, start, min_seen, min_candidates, *, relative, anchored_only=False, candidate_only=False,
         min_reporting_learners=1, scoring_cases=None, training_edges=None):
    anchors = {learner: _anchor(history, start) for learner, history in histories.items()} if relative else {}
    contributors = {} if anchored_only else dict.fromkeys(histories, start)
    contributors.update({learner: anchor.event.time for learner, anchor in anchors.items() if anchor})
    graph_times = []
    unit_first_seen = {}
    graph_edges = 0
    for learner, cutoff in contributors.items():
        distinct_units = set()
        for event in histories[learner]:
            if event.time >= cutoff:
                break
            graph_times.append(event.time)
            distinct_units.update(event.units)
            for unit in event.units:
                unit_first_seen[unit] = min(unit_first_seen.get(unit, event.time), event.time)
        graph_edges += len(distinct_units)
        if training_edges is not None:
            training_edges.extend((learner, unit) for unit in sorted(distinct_units))
    graph_times.sort()

    cohort = set()
    evaluable = set()
    failures = dict(seen_only=0, candidates_only=0, both=0)
    counts = Counter()
    candidate_counts, cohort_candidates, catalog_counts = [], [], []
    late_events, late_shares = [], []
    for learner, history in histories.items():
        anchor = anchors.get(learner)
        if relative and anchor is None:
            counts["without_anchor"] += 1
            continue
        if relative:
            cutoff, seen, target = anchor.event.time, anchor.seen, anchor.event
            if not candidate_only:
                late = len(graph_times) - bisect_left(graph_times, cutoff)
                late_events.append(late)
                late_shares.append(late / len(graph_times))
        else:
            cutoff = start
            seen = {unit for event in history if event.time < start for unit in event.units}
            target = None

        catalog = {unit for unit, first in unit_first_seen.items() if first < cutoff}
        candidates = catalog - seen
        candidate_counts.append(len(candidates))
        catalog_counts.append(len(catalog))
        if candidate_only:
            continue
        fails_seen, fails_candidates = len(seen) < min_seen, len(candidates) < min_candidates
        if fails_seen or fails_candidates:
            reason = "both" if fails_seen and fails_candidates else "seen_only" if fails_seen else "candidates_only"
            failures[reason] += 1
            continue
        cohort.add(learner)
        cohort_candidates.append(len(candidates))
        if not relative:
            target = next((event for event in history if event.time >= start and event.units - seen), None)
        if target is None:
            continue

        novel = target.units - seen
        cold, labels = novel - catalog, novel & candidates
        if scoring_cases is not None:
            scoring_cases[learner] = ScoringCase(
                target.key, frozenset(candidates), frozenset(labels), raw_labels=frozenset(novel),
            )
        counts["targets"] += 1
        counts["target_unit_occurrences"] += len(novel)
        counts["cold_target_unit_occurrences"] += len(cold)
        if cold:
            counts["any_cold"] += 1
        if labels:
            evaluable.add(learner)
        else:
            counts["all_cold"] += 1

    if candidate_only:
        sizes = _screen_quantiles(candidate_counts, min_reporting_learners)
        return dict(pre_threshold_candidate_sizes=sizes), cohort, evaluable

    n_r, n_c, n_e, n_t = len(histories), len(cohort), len(evaluable), counts["targets"]
    summary = dict(
        reference=n_r, without_anchor=counts["without_anchor"],
        ineligible_at_cutoff=sum(failures.values()), threshold_failures=failures,
        cohort=n_c, targets=n_t, no_target=n_c - n_t,
        any_cold=counts["any_cold"], all_cold=counts["all_cold"],
        mixed=counts["any_cold"] - counts["all_cold"], evaluable=n_e,
        target_unit_occurrences=counts["target_unit_occurrences"],
        cold_target_unit_occurrences=counts["cold_target_unit_occurrences"],
        cohort_retention=_rate(n_c, n_r), target_coverage=_rate(n_t, n_c),
        evaluable_coverage=_rate(n_e, n_c), reference_evaluable_coverage=_rate(n_e, n_r),
        any_cold_rate=_rate(counts["any_cold"], n_t), all_cold_rate=_rate(counts["all_cold"], n_t),
        graph_learners=len(contributors), graph_events=len(graph_times), graph_edges=graph_edges,
        graph_units=len(unit_first_seen), focal_catalog_sizes=_distribution(catalog_counts),
        pre_threshold_candidate_sizes=_distribution(candidate_counts),
        cohort_candidate_sizes=_distribution(cohort_candidates),
        pooled_events_at_or_after_cutoff=_distribution(late_events),
        pooled_share_at_or_after_cutoff=_distribution(late_shares),
    )
    return summary, cohort, evaluable


def _overlap(left, right):
    shared = len(left & right)
    return dict(shared=shared, union=len(left | right), left_share=_rate(shared, len(left)),
                right_share=_rate(shared, len(right)))


def _anchor_changes(histories, start, shorter_end):
    counts = dict(gained=0, lost=0, shared=0, timestamp_changed=0, event_changed=0)
    for history in histories.values():
        earlier = _anchor(takewhile(lambda event: event.time < shorter_end, history), start)
        later = _anchor(history, start)
        if earlier and later:
            counts["shared"] += 1
            counts["timestamp_changed"] += earlier.event.time != later.event.time
            counts["event_changed"] += earlier.event.key != later.event.key
        elif later:
            counts["gained"] += 1
        elif earlier:
            counts["lost"] += 1
    return counts


def materialize_scoring_cases(rows, start, end, *, unit, min_seen, min_candidates):
    """Materialize one unit's scoring cases in memory from caller-supplied mapped rows."""
    cases, _ = materialize_cell_inputs(
        rows, start, end, unit=unit, min_seen=min_seen, min_candidates=min_candidates,
        include_training_graph=False,
    )
    return cases


def materialize_cell_inputs(
    rows, start, end, *, unit, min_seen, min_candidates, include_training_graph=True,
    reference_ids=None, diagnostics=None,
):
    """Build scoring cases and distinct prefix graph edges in the same pass."""
    if unit not in UNITS:
        raise ValueError(f"Unsupported recommendation unit: {unit}")
    cases = {"calendar": {}, "role_bounded": {}}
    edges = {arm: [] for arm in cases} if include_training_graph else {}
    report = diagnose_cell(
        rows, start, end, min_seen=min_seen, min_candidates=min_candidates,
        _scoring_cases={f"{unit}:{arm}": value for arm, value in cases.items()},
        _training_edges={f"{unit}:{arm}": value for arm, value in edges.items()},
        _reference_ids={unit: reference_ids} if reference_ids is not None else None,
    )
    if diagnostics is not None:
        diagnostics.update({arm: report["cells"][f"{unit}:{arm}"] for arm in cases})
    return cases, edges


def diagnose_cell(rows, start, end, *, min_seen=1, min_candidates=None, include_anchored_only=False,
                  candidate_only=False, shorter_end=None, min_reporting_learners=1,
                  _scoring_cases=None, _training_edges=None, _reference_ids=None):
    """Return aggregate results for one window, with no file or model access.

    Rows contain source_key (stable integer), learner, end_time, and collections
    of distinct or repeated mapped IDs in skill_id and node_code. Empty mappings
    are represented by empty collections. Datetime inputs use UTC boundaries.
    With candidate_only=True, return only pre-threshold candidate distributions.
    The retrospective arm still derives anchors, without reporting target outcomes.
    With shorter_end, report how retrospective anchors change as the end extends.
    """
    start, end = pd.to_datetime([start, end], utc=True)
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError("Require a nonempty window")
    if candidate_only and (_scoring_cases or _training_edges or _reference_ids):
        raise ValueError("Candidate-only diagnostics cannot emit per-learner cases or edges")
    if not candidate_only and (min_seen < 1 or min_candidates is None or min_candidates < 1):
        raise ValueError("Require positive eligibility thresholds for target diagnostics")
    if min_reporting_learners < 1:
        raise ValueError("Require a positive reporting floor")
    if shorter_end is not None:
        shorter_end = pd.to_datetime(shorter_end, utc=True)
        if candidate_only or pd.isna(shorter_end) or not start < shorter_end < end:
            raise ValueError("Require start < shorter_end < end for anchor sensitivity diagnostics")

    times = pd.to_datetime(rows["end_time"], format="mixed", utc=True, errors="coerce")
    bounded = rows.loc[times < end, ["source_key", "learner", *UNITS]].assign(time=times)
    has_learner = bounded["learner"].notna()
    histories = {unit: defaultdict(list) for unit in UNITS}
    jointly_mapped = 0
    mapped_counts, multi_counts = Counter(), Counter()
    valid_learners = bounded.loc[has_learner].sort_values(["time", "source_key"])
    if not valid_learners["source_key"].is_unique or valid_learners["source_key"].isna().any():
        raise ValueError("Valid source events must have unique source keys")

    for key, learner, skills, nodes, time in valid_learners.itertuples(index=False, name=None):
        maps = dict(zip(UNITS, (frozenset(skills), frozenset(nodes)), strict=True))
        mapped_counts.update(unit for unit, mapping in maps.items() if mapping)
        if not all(maps.values()):
            continue
        jointly_mapped += 1
        for unit, mapping in maps.items():
            multi_counts[unit] += len(mapping) > 1
            histories[unit][learner].append(Event(key, time, mapping))

    summaries, memberships, anchor_changes = {}, {}, {}
    for unit, unit_histories in histories.items():
        reference = {learner: events for learner, events in unit_histories.items() if events[0].time < start}
        if _reference_ids is not None and unit in _reference_ids:
            _reference_ids[unit].update(reference)
        if shorter_end is not None:
            anchor_changes[unit] = _anchor_changes(reference, start, shorter_end)
        for arm in ("calendar", "role_bounded", "anchored_only"):
            if arm == "anchored_only" and not include_anchored_only:
                continue
            cell = f"{unit}:{arm}"
            summary, cohort, evaluable = _arm(reference, start, min_seen, min_candidates,
                                              relative=arm != "calendar", anchored_only=arm == "anchored_only",
                                              candidate_only=candidate_only,
                                              min_reporting_learners=min_reporting_learners,
                                              scoring_cases=(_scoring_cases or {}).get(cell),
                                              training_edges=(_training_edges or {}).get(cell))
            summaries[cell] = summary
            memberships[cell] = (cohort, evaluable)

    if candidate_only:
        return dict(window=dict(start=start.isoformat(), end=end.isoformat()), cells=summaries)

    report = dict(
        source_qa={"missing_or_unparseable_timestamps": int(times.isna().sum())},
        window=dict(start=start.isoformat(), end=end.isoformat(), min_seen=min_seen, min_candidates=min_candidates),
        source_events_before_end=len(bounded), missing_learner_before_end=int((~has_learner).sum()),
        jointly_mapped_events=jointly_mapped, jointly_mapped_share=_rate(jointly_mapped, len(valid_learners)),
        excluded_by_joint_mapping=len(valid_learners) - jointly_mapped,
        per_unit_mapping_share={unit: _rate(mapped_counts[unit], len(valid_learners)) for unit in UNITS},
        multiunit_share={unit: _rate(multi_counts[unit], jointly_mapped) for unit in UNITS},
        cells=summaries,
        overlaps={f"{left} vs {right}": dict(cohort=_overlap(memberships[left][0], memberships[right][0]),
                                             evaluable=_overlap(memberships[left][1], memberships[right][1]))
                  for left, right in combinations(memberships, 2)},
    )
    if shorter_end is not None:
        report["anchor_sensitivity"] = dict(shorter_end=shorter_end.isoformat(), units=anchor_changes)
    return report
