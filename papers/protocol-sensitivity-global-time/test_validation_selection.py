import unittest

import numpy as np

from evaluation_checks import ScoringCase
from evaluation_ranking import FactorOutput
from validation_selection import evaluate_validation_grid, select_model_grid


ARMS = ("calendar", "role_bounded")
SEEDS = (1, 2)


class ValidationSelectionTests(unittest.TestCase):
    def test_shared_and_per_arm_choices_reuse_complete_grid(self):
        # A fourth trial would win if missing validation fits were silently ignored.
        values = {"first": (0.75, 0.5), "second": (0.5, 1.0), "shared": (0.875, 0.875)}
        scores = {
            (trial, arm, seed): values[trial][index]
            for trial in values for index, arm in enumerate(ARMS) for seed in SEEDS
        }
        scores["incomplete", "calendar", 1] = 1.0
        result = select_model_grid(
            ("incomplete", "first", "second", "shared"), scores, seeds=SEEDS, near_tie_multiplier=0,
        )
        self.assertEqual(result.excluded_trials, ("incomplete",))
        self.assertEqual(result.shared.selected, "shared")
        self.assertEqual(result.by_protocol["calendar"].selected, "shared")
        self.assertEqual(result.by_protocol["role_bounded"].selected, "second")
        self.assertEqual(result.shared.highest_vs_runner_up.mean, 0.125)

    def test_near_tie_and_exact_tie_follow_scheduled_order(self):
        values = {"first": (0.5, 0.875), "highest": (0.875, 0.625), "identical": (0.875, 0.625)}
        scores = {
            (trial, arm, seed): values[trial][index]
            for trial in values for arm in ARMS for index, seed in enumerate(SEEDS)
        }
        result = select_model_grid(tuple(values), scores, seeds=SEEDS, near_tie_multiplier=1)
        strict = select_model_grid(tuple(values), scores, seeds=SEEDS, near_tie_multiplier=0)
        self.assertEqual(result.shared.highest_mean, "highest")
        self.assertEqual(result.shared.selected, "first")
        self.assertEqual(result.shared.near_ties, tuple(values))
        self.assertEqual(strict.shared.selected, "highest")
        self.assertEqual(strict.shared.highest_vs_runner_up.sample_sd, 0.0)
        self.assertEqual(result.shared.selected_vs_alternatives["highest"].mean, -0.0625)

    def test_factor_grid_uses_fixed_denominators_and_fails_on_empty_arm(self):
        candidates = frozenset(("a", "b"))
        case = ScoringCase(1, candidates, frozenset(("a",)))
        cold = ScoringCase(2, candidates, frozenset())
        cases = {"calendar": {"u": case, "cold": cold}, "role_bounded": {"u": case, "v": case}}
        order = {"b": 0, "a": 1}
        factors = FactorOutput(("v", "u"), ("b", "a"), np.ones((2, 1)), np.array([[0.], [1.]]))
        fit_outputs = {("bpr", "trial", arm, seed): factors for arm in ARMS for seed in SEEDS}
        kwargs = dict(ordered_trials={"bpr": ("trial",)}, seeds=SEEDS, tie_order=order, near_tie_multiplier=1)
        result = evaluate_validation_grid(cases, fit_outputs, **kwargs)
        self.assertEqual(result.evaluable_counts, {"calendar": 1, "role_bounded": 2})
        self.assertEqual(set(result.scores.values()), {1.0})
        self.assertEqual(result.by_model["bpr"].shared.selected, "trial")
        with self.assertRaisesRegex(ValueError, "evaluable learners"):
            evaluate_validation_grid({**cases, "role_bounded": {"u": cold}}, fit_outputs, **kwargs)
        fit_outputs.pop(("bpr", "trial", "calendar", 1))
        with self.assertRaisesRegex(ValueError, "every scheduled score"):
            evaluate_validation_grid(cases, fit_outputs, **kwargs)
