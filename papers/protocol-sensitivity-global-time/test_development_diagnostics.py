import unittest

import pandas as pd

from development_diagnostics import _screen_quantiles, candidate_floor, diagnose_cell


START, END = "2020-01-02", "2020-01-05"


def make_rows(events):
    return pd.DataFrame(
        [(key, learner, time, tuple(units), tuple(units)) for key, learner, time, units in events],
        columns=["source_key", "learner", "end_time", "skill_id", "node_code"],
    )


def diagnose(rows, min_seen=1, min_candidates=1):
    return diagnose_cell(rows, START, END, min_seen=min_seen, min_candidates=min_candidates,
                         include_anchored_only=True)


class DevelopmentDiagnosticsTests(unittest.TestCase):
    def test_strict_tie_and_graph_contributors(self):
        report = diagnose(make_rows([
            (0, "learner", "2020-01-01", "A"),
            (1, "no-anchor", "2020-01-01", "W"),
            (8, "learner", "2020-01-02", "XW"),
            (3, "learner", "2020-01-01T19:00:00-05:00", "X"),
            (5, "learner", "2020-01-03", "W"),
        ]))
        calendar = report["cells"]["skill_id:calendar"]
        relative = report["cells"]["skill_id:role_bounded"]
        sensitivity = report["cells"]["skill_id:anchored_only"]
        self.assertEqual((calendar["targets"], calendar["all_cold"], calendar["evaluable"]), (1, 1, 0))
        self.assertEqual((relative["targets"], relative["all_cold"], relative["evaluable"]), (1, 1, 0))
        self.assertEqual((relative["reference"], relative["without_anchor"], relative["graph_events"]), (2, 1, 2))
        self.assertEqual((relative["graph_learners"], sensitivity["graph_learners"]), (2, 1))
        self.assertEqual(sensitivity["cohort"], 0)

    def test_mixed_target_and_cross_learner_exposure(self):
        report = diagnose(make_rows([
            (0, "early", "2020-01-01", "A"), (1, "early", "2020-01-02", "WX"),
            (2, "late", "2020-01-01", "W"), (3, "late", "2020-01-02", "V"),
            (4, "late", "2020-01-03", "Z"),
            (5, "support", "2020-01-01", "Z"),
        ]))
        relative = report["cells"]["node_code:role_bounded"]
        self.assertEqual((relative["targets"], relative["any_cold"], relative["mixed"], relative["evaluable"]),
                         (2, 1, 1, 2))
        self.assertEqual(relative["cold_target_unit_occurrences"], 1)
        self.assertEqual(relative["pooled_events_at_or_after_cutoff"]["maximum"], 1)
        self.assertAlmostEqual(relative["pooled_share_at_or_after_cutoff"]["maximum"], 0.25)
        self.assertEqual(relative["reference_evaluable_coverage"], 2 / 3)

    def test_eligibility_failures_are_counted_once(self):
        report = diagnose(make_rows([
            (0, "seen-only", "2020-01-01", "E"),
            (1, "candidates-only", "2020-01-01", "ABCD"),
            (2, "both", "2020-01-01", "ABC"),
        ]), min_seen=4, min_candidates=4)
        calendar = report["cells"]["skill_id:calendar"]
        self.assertEqual(calendar["threshold_failures"], dict(seen_only=1, candidates_only=1, both=1))
        self.assertEqual((calendar["ineligible_at_cutoff"], calendar["cohort"], calendar["graph_learners"]), (3, 0, 3))
        self.assertIsNone(calendar["target_coverage"])

    def test_suffix_invariance_and_invalid_time(self):
        events = [(0, "learner", "2020-01-01", "A"), (1, "learner", "2020-01-02", "B")]
        baseline = diagnose(make_rows(events))
        suffix = diagnose(make_rows(events + [(2, "learner", END, "NEW")]))
        replacement = diagnose(make_rows(events + [(2, "other", "2020-01-06", "ZZ")]))
        self.assertEqual(baseline, suffix)
        self.assertEqual(baseline, replacement)
        invalid = diagnose(make_rows(events + [(3, "learner", "unreadable", "G")]))
        self.assertEqual(invalid.pop("source_qa"), dict(missing_or_unparseable_timestamps=1))
        baseline.pop("source_qa")
        self.assertEqual(baseline, invalid)

    def test_joint_mapping_and_unit_overlap(self):
        rows = make_rows([(0, "learner", "2020-01-01", "AAB"), (1, "learner", "2020-01-02", "Z"),
                          (2, "support", "2020-01-01", "Z"), (3, "excluded", "2020-01-01", "C")])
        rows.at[0, "node_code"] = ("A",)
        rows.at[1, "node_code"] = ()
        self.assertEqual(diagnose(rows)["jointly_mapped_events"], 3)
        self.assertEqual(diagnose(rows)["multiunit_share"], dict(skill_id=1 / 3, node_code=0))
        rows.at[1, "node_code"] = ("A",)
        report = diagnose(rows)
        comparison = "skill_id:calendar vs node_code:calendar"
        self.assertEqual(report["overlaps"][comparison]["evaluable"],
                         dict(shared=0, union=1, left_share=0, right_share=None))

    def test_candidate_floor(self):
        self.assertEqual(candidate_floor("0.28"), 36)
        self.assertEqual(candidate_floor(0.2), 50)
        with self.assertRaises(ValueError):
            candidate_floor(1)

    def test_candidate_screen_outputs_only_pre_threshold_quantiles(self):
        rows = make_rows([(0, "learner", "2020-01-01", "A"), (1, "learner", "2020-01-02", "C"),
                          (2, "support", "2020-01-01", "B")])
        screen = diagnose_cell(rows, START, END, candidate_only=True)
        self.assertEqual(set(screen), {"window", "cells"})
        for arm, summary in screen["cells"].items():
            n = 2 if arm.endswith(":calendar") else 1
            self.assertEqual(summary, {"pre_threshold_candidate_sizes": dict(n=n, median=None, p10=None, p90=None)})
        with self.assertRaises(ValueError):
            diagnose_cell(rows, START, END)

    def test_anchor_changes_at_fixed_start(self):
        rows = make_rows([(0, "moving", "2020-01-01", "A"), (1, "moving", "2020-01-02", "B"),
                          (2, "moving", "2020-01-03", "C"), (3, "new", "2020-01-01", "B"),
                          (4, "new", "2020-01-03", "A"), (5, "outside", "2020-01-02", "D")])
        report = diagnose_cell(rows, START, END, min_candidates=1, shorter_end="2020-01-03")
        counts = dict(gained=1, lost=0, shared=1, timestamp_changed=1, event_changed=1)
        self.assertEqual(report["anchor_sensitivity"]["units"], dict(skill_id=counts, node_code=counts))

    def test_quantile_reporting_boundaries(self):
        for n in (9, 10, 30, 49, 50):
            with self.subTest(n=n):
                summary = _screen_quantiles(list(range(n)), 1)
                self.assertEqual(summary, dict(n=n, median=(n - 1) / 2 if n >= 10 else None,
                                               p10=4.9 if n == 50 else None, p90=44.1 if n == 50 else None))
        self.assertIsNone(_screen_quantiles(list(range(50)), 51))
        self.assertEqual(_screen_quantiles([4] * 51, 51), dict(n=51, median=4, p10=4, p90=4))


if __name__ == "__main__":
    unittest.main()
