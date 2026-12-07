import math
import unittest

import numpy as np

from evaluation_inference import (
    classify_rank_change,
    confirmatory_family,
    holm_adjust,
    joint_learner_gap_interval,
    pooled_near_tie_margin,
)


class EvaluationInferenceTests(unittest.TestCase):
    def test_holm_step_down_keeps_original_order(self):
        result = holm_adjust([0.2, 0.01, 0.03, 1.0, 0.011, 0.40])
        for actual, expected in zip(result, [0.6, 0.06, 0.12, 1.0, 0.06, 0.8], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_family_seed_average_missing_model_and_deterministic_order(self):
        seeds = (1, 2, 3, 4)
        models = ("mf", "gcn", "plus")
        cohort = ["b", "a", "c"]
        arm = {
            model: {learner: dict(zip(seeds, values, strict=True)) for learner in cohort}
            for model, values in (
                ("mf", (0.0, 0.25, 0.5, 0.75)),
                ("gcn", (0.0, 0.25, 0.25, 0.5)),
                ("plus", (0.0, 0.25, 0.25, 0.5)),
            )
        }
        scores = {"calendar": arm, "role_bounded": {key: arm[key] for key in models[:2]}}
        learners = {"calendar": cohort, "role_bounded": cohort}
        report = confirmatory_family(scores, learners=learners, models=models, seeds=seeds, replicates=399)
        self.assertEqual(report, confirmatory_family(
            scores, learners={key: list(reversed(ids)) for key, ids in learners.items()},
            models=models, seeds=seeds, replicates=399,
        ))
        self.assertEqual(len(report), 6)
        contrast = report["calendar", "mf", "gcn"]
        self.assertEqual(contrast.estimate, 0.125)
        self.assertEqual(contrast.interval_95, (0.125, 0.125))
        self.assertAlmostEqual(contrast.raw_p, 1 / 400)
        self.assertAlmostEqual(contrast.holm_p, 6 / 400)
        self.assertEqual(report["calendar", "gcn", "plus"].raw_p, 1.0)
        missing = report["role_bounded", "mf", "plus"]
        self.assertIsNone(missing.holm_p)
        self.assertIsNone(missing.raw_p)
        self.assertIn("plus", missing.reason)

    def test_nonconstant_paired_differences_match_direct_resampling(self):
        seeds = (1, 2, 3, 4)
        models = ("mf", "gcn", "plus")
        cohort = ["c", "a", "b"]
        arm = {
            "mf": {learner: dict.fromkeys(seeds, value)
                   for learner, value in zip(cohort, (0.75, 0.0, 0.5), strict=True)},
            "gcn": {learner: dict.fromkeys(seeds, 0.25) for learner in cohort},
            "plus": {learner: dict.fromkeys(seeds, 0.5) for learner in cohort},
        }
        report = confirmatory_family(
            {"calendar": arm, "role_bounded": arm},
            learners={"calendar": cohort, "role_bounded": ["a"]},
            models=models, seeds=seeds, replicates=63, root_seed=712,
        )
        # Count boundary ties exactly by working in integer quarters before division.
        quarters = np.array([-1, 1, 2])
        draw = np.random.default_rng(np.random.SeedSequence(712).spawn(2)[0])
        resampled_totals = quarters[draw.integers(3, size=(63, 3))].sum(axis=1)
        observed_total = quarters.sum()
        means = resampled_totals / 12
        estimate = observed_total / 12
        expected_p = (1 + (abs(resampled_totals - observed_total) >= abs(observed_total)).sum()) / 64
        contrast = report["calendar", "mf", "gcn"]
        self.assertAlmostEqual(contrast.estimate, estimate)
        self.assertAlmostEqual(contrast.raw_p, expected_p)
        np.testing.assert_allclose(contrast.interval_95, np.quantile(means, [0.025, 0.975]))
        self.assertEqual(report["role_bounded", "mf", "gcn"].reason, "fewer than two evaluable learners")

    def test_joint_bootstrap_uses_native_denominators_and_common_draws(self):
        reference = ["relative", "neither", "both", "calendar"]
        calendar = {"both": 0.0, "calendar": 0.5}
        relative = {"both": 0.25, "relative": 1.0}
        interval = joint_learner_gap_interval(reference, calendar, relative, replicates=95, seed=77)
        sorted_reference = sorted(reference)
        rng = np.random.default_rng(77)
        direct = []
        for indices in rng.integers(4, size=(95, 4)):
            learners = [sorted_reference[index] for index in indices]
            left = [calendar[learner] for learner in learners if learner in calendar]
            right = [relative[learner] for learner in learners if learner in relative]
            if left and right:
                direct.append(sum(right) / len(right) - sum(left) / len(left))
        self.assertAlmostEqual(interval.estimate, 0.375)
        self.assertEqual(interval.reference_count, 4)
        self.assertEqual(interval.defined_draws, len(direct))
        self.assertEqual(interval.empty_arm_draws, 95 - len(direct))
        np.testing.assert_allclose(interval.interval_95, np.quantile(direct, [0.025, 0.975]))

    def test_joint_bootstrap_cancels_shared_scores_and_flags_empty_observed_arm(self):
        gaps = {"a": -0.5, "b": 0.5}
        same = joint_learner_gap_interval(["a", "b"], gaps, gaps, replicates=33, seed=4)
        self.assertEqual((same.estimate, same.interval_95), (0.0, (0.0, 0.0)))
        empty = joint_learner_gap_interval(["a", "b"], gaps, {}, replicates=33, seed=4)
        self.assertIsNone(empty.interval_95)
        self.assertEqual(empty.defined_draws, 0)

    def test_margin_removes_between_protocol_shift_and_retains_near_ties(self):
        self.assertAlmostEqual(pooled_near_tie_margin([0.0, 0.2], [0.5, 0.7]), math.sqrt(0.02))
        self.assertEqual(pooled_near_tie_margin([0.2, 0.2], [0.5, 0.5]), 0.0)
        self.assertIsNone(pooled_near_tie_margin([0.0], [0.0, 0.2]))
        self.assertEqual(classify_rank_change(0.1, -0.3, 0.1), "near_tie")
        self.assertEqual(classify_rank_change(0.2, -0.3, 0.1), "reversal")
        self.assertEqual(classify_rank_change(-0.2, -0.3, 0.1), "same_order")
        self.assertIsNone(classify_rank_change(0.2, -0.3, None))


if __name__ == "__main__":
    unittest.main()
