import math
import unittest

import numpy as np
import pandas as pd

from development_diagnostics import diagnose_cell, materialize_cell_inputs, materialize_scoring_cases

from evaluation_checks import ScoringCase
from evaluation_ranking import (
    FactorOutput,
    evaluate_factor_primary_cell,
    evaluate_primary_cell,
    score_case,
    scores_from_factors,
)


class EvaluationRankingTests(unittest.TestCase):
    def test_factor_output_respects_model_row_axes_and_focal_catalog(self):
        case = ScoringCase(1, frozenset(("a", "b")), frozenset(("a",)))
        cases = {"u1": case, "u2": case}
        output = FactorOutput(
            users=("u2", "u1"),
            items=("b", "pooled-only", "a"),
            user_factors=np.array([[0., 1.], [1., 0.]]),
            item_factors=np.array([[1., 4.], [900., 900.], [2., 3.]]),
        )
        expected = {"u1": {"a": 2., "b": 1.}, "u2": {"a": 3., "b": 4.}}
        self.assertEqual(scores_from_factors(cases, output), expected)
        models, seeds = ("mf", "gcn", "plus"), (1, 2, 3, 4)
        by_arm = {"calendar": cases, "role_bounded": cases}
        fits = [(arm, model, seed) for arm in by_arm for model in models for seed in seeds]
        options = dict(models=models, seeds=seeds, tie_order={"a": 0, "b": 1}, replicates=63)
        self.assertEqual(
            evaluate_factor_primary_cell(by_arm, dict.fromkeys(fits, output), **options),
            evaluate_primary_cell(by_arm, dict.fromkeys(fits, expected), **options),
        )

    def test_missing_rows_duplicate_axes_and_nonfinite_factor_scores_fail(self):
        case = ScoringCase(1, frozenset(("a", "b")), frozenset(("a",)))
        for cases, items, item_factors, message in (
            ({"missing": case}, ("a", "b"), [[1.], [2.]], "learner has no factor row"),
            ({"u": case}, ("a", "c"), [[1.], [2.]], "candidate has no factor row"),
            ({"u": case}, ("a", "a"), [[1.], [2.]], "unique factor row IDs"),
            ({"u": case}, ("a", "b"), [[1.]], "Factor dimensions"),
            ({"u": case}, ("a", "b"), [[math.inf], [2.]], "Nonfinite score"),
        ):
            with self.subTest(message=message):
                output = FactorOutput(("u",), items, np.array([[1.]]), np.array(item_factors))
                with self.assertRaisesRegex(ValueError, message):
                    scores_from_factors(cases, output)

    def test_full_ranking_uses_explicit_ties_and_the_full_relevant_set(self):
        items = [f"u{index:02d}" for index in range(11)]
        case = ScoringCase(2, frozenset(items), frozenset((items[1], items[10])))
        precedence = {item: index for index, item in enumerate(items)}
        scores = dict.fromkeys(reversed(items), 0.5)
        scores["outside-catalog"] = 1000.0
        result = score_case(case, scores, tie_order=precedence)
        self.assertEqual((result.recall_at_10, result.mrr_at_10), (0.5, 0.5))
        self.assertAlmostEqual(result.ndcg_at_10, 1 / (1 + math.log2(3)))
        del scores[items[10]]
        with self.assertRaisesRegex(ValueError, "Missing score"):
            score_case(case, scores, tie_order=precedence)

    def test_materialized_events_feed_full_ranking_without_changing_cohort(self):
        rows = pd.DataFrame(
            [
                (0, "focal", "2021-02-01", ("a",), ("a",)),
                (1, "support", "2021-02-01", ("b", "c"), ("b", "c")),
                (2, "focal", "2021-03-08", ("b", "cold"), ("b", "cold")),
                (3, "focal", "2021-03-09", ("c",), ("c",)),
                (4, "focal", "2021-03-10", ("outside",), ("outside",)),
                (5, "another", "2021-02-01", ("a",), ("a",)),
                (6, "another", "2021-03-08", ("b",), ("b",)),
                (7, "all-cold", "2021-02-01", ("a",), ("a",)),
                (8, "all-cold", "2021-03-08", ("new",), ("new",)),
            ],
            columns=["source_key", "learner", "end_time", "skill_id", "node_code"],
        )
        window = ("2021-03-08", "2021-03-10")
        thresholds = dict(min_seen=1, min_candidates=1)
        report = diagnose_cell(rows, *window, **thresholds)
        cases = materialize_scoring_cases(rows, *window, unit="node_code", **thresholds)
        self.assertEqual(cases, materialize_scoring_cases(
            rows.loc[rows["source_key"] != 4], *window, unit="node_code", **thresholds,
        ))
        self.assertEqual(cases["calendar"]["focal"], ScoringCase(
            2, frozenset(("b", "c")), frozenset(("b",)),
        ))
        self.assertEqual(cases["role_bounded"]["focal"], ScoringCase(
            3, frozenset(("c",)), frozenset(("c",)),
        ))
        self.assertFalse(cases["calendar"]["all-cold"].labels)
        self.assertNotIn("support", cases["calendar"])

        models = ("mf", "gcn", "plus")
        seeds = (1, 2, 3, 4)
        fits = {
            (arm, model, seed): {
                learner: {item: 1.0 for item in case.candidates}
                for learner, case in learners.items() if case.labels
            }
            for arm, learners in cases.items() for model in models for seed in seeds
        }
        result = evaluate_primary_cell(
            cases, fits, models=models, seeds=seeds,
            tie_order={"b": 0, "c": 1, "cold": 2}, replicates=63,
        )
        for arm in cases:
            self.assertEqual(
                result.evaluable_counts[arm], report["cells"][f"node_code:{arm}"]["evaluable"]
            )
        self.assertEqual(result.matched_case_count, 1)
        self.assertEqual(result.macro_by_fit["calendar", "mf", 1].ndcg_at_10, 1.0)
        self.assertEqual(len(result.confirmatory), 6)

    def test_m_and_q_change_eligibility_without_changing_prefix_edges(self):
        rows = pd.DataFrame(
            [
                (0, "focal", "2021-02-01", ("a",), ("a",)),
                (1, "support", "2021-02-01", ("b", "c"), ("b", "c")),
                (2, "focal", "2021-03-08", ("b",), ("b",)),
                (3, "focal", "2021-03-09", ("c",), ("c",)),
            ],
            columns=["source_key", "learner", "end_time", "skill_id", "node_code"],
        )
        window = ("2021-03-08", "2021-03-10")
        base, edges = materialize_cell_inputs(rows, *window, unit="node_code", min_seen=1, min_candidates=1)
        higher_m, edges_m = materialize_cell_inputs(rows, *window, unit="node_code", min_seen=2, min_candidates=1)
        higher_q, edges_q = materialize_cell_inputs(rows, *window, unit="node_code", min_seen=1, min_candidates=2)
        self.assertEqual(edges_m, edges)
        self.assertEqual(edges_q, edges)
        self.assertIn("focal", base["calendar"])
        self.assertNotIn("focal", higher_m["calendar"])
        self.assertIn("focal", base["role_bounded"])
        self.assertNotIn("focal", higher_q["role_bounded"])

    def test_both_protocols_keep_fixed_denominators_through_holm(self):
        models = ("mf", "gcn", "plus")
        seeds = (1, 2, 3, 4)
        items = frozenset(("a", "b"))
        case = ScoringCase(1, items, frozenset(("a",)))
        other_event = ScoringCase(2, items, case.labels)
        cold_case = ScoringCase(3, items, frozenset())
        cases = {
            "calendar": {"shared": case, "changed-event": case, "cold": cold_case},
            "role_bounded": {"shared": case, "changed-event": other_event, "relative-only": case},
        }
        fit_scores = {}
        for protocol in cases:
            for model in models:
                for seed in seeds:
                    if protocol == "role_bounded" and model == "plus" and seed == 4:
                        continue
                    a_score = float(model == "mf")
                    fit_scores[protocol, model, seed] = {
                        learner: {"a": a_score, "b": 0.5}
                        for learner, row in cases[protocol].items() if row.labels
                    }
        options = dict(models=models, seeds=seeds, tie_order={"a": 0, "b": 1}, replicates=399)
        result = evaluate_primary_cell(cases, fit_scores, **options)
        self.assertEqual(result.evaluable_counts, {"calendar": 2, "role_bounded": 3})
        self.assertEqual(result.matched_case_count, 1)
        self.assertEqual(result.macro_by_fit["calendar", "mf", 1].ndcg_at_10, 1.0)
        self.assertEqual(len(result.confirmatory), 6)
        contrast = result.confirmatory["calendar", "mf", "gcn"]
        self.assertAlmostEqual(contrast.estimate, 1 - 1 / math.log2(3))
        self.assertAlmostEqual(contrast.holm_p, 6 / 400)
        self.assertIsNone(result.confirmatory["role_bounded", "mf", "plus"].raw_p)
        del fit_scores["calendar", "mf", 1]["shared"]
        with self.assertRaisesRegex(ValueError, "Missing scores for an evaluable learner"):
            evaluate_primary_cell(cases, fit_scores, **options)


if __name__ == "__main__":
    unittest.main()
