import itertools
import math
import unittest

from evaluation_checks import (
    ScoringCase,
    identical_evaluation_learners,
    random_ranking_baseline,
    terminal_loss_flag,
)


class EvaluationChecksTests(unittest.TestCase):
    def test_terminal_loss_uses_consecutive_updates_and_flags_bad_blocks(self):
        options = dict(terminal_update=6, block_size=2, denominator_floor=1e-8, threshold=0.1)
        stable = {1: 8.0, 3: 0.5, 4: 0.5, 5: 0.5, 6: 0.5}
        self.assertFalse(terminal_loss_flag(stable, **options))
        with_floor = {3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0}
        self.assertFalse(terminal_loss_flag(with_floor, **options))
        for last_loss in (0.2, 0.8, math.inf, math.nan):
            with self.subTest(last_loss=last_loss):
                self.assertTrue(terminal_loss_flag({**stable, 6: last_loss}, **options))
        self.assertTrue(terminal_loss_flag({1: 8.0, 2: 0.5, 3: 0.5, 5: 0.5, 6: 0.5}, **options))

    def test_uniform_ranking_against_exhaustive_two_label_example(self):
        rankings = list(itertools.permutations(range(4)))
        ndcg, reciprocal_rank = [], []
        ideal = 1 + 1 / math.log2(3)
        for ranking in rankings:
            hits = [rank for rank, item in enumerate(ranking, 1) if item < 2]
            ndcg.append(sum(1 / math.log2(rank + 1) for rank in hits) / ideal)
            reciprocal_rank.append(1 / hits[0])
        options = dict(replicates=6000, seed=131)
        # The other learner has all labels relevant and both metrics equal one.
        result = random_ranking_baseline([(4, 2), (2, 2)], **options)
        self.assertEqual(result, random_ranking_baseline([(4, 2), (2, 2)], **options))
        for metric, exact in (("ndcg_at_10", ndcg), ("mrr_at_10", reciprocal_rank)):
            with self.subTest(metric=metric):
                expected = (sum(exact) / len(exact) + 1) / 2
                self.assertGreater(result[f"{metric}_mc_se"], 0)
                self.assertAlmostEqual(result[metric], expected, delta=0.01)
        self.assertIsNone(random_ranking_baseline([], **options))

    def test_subset_excludes_different_events_candidates_labels_and_empty_cases(self):
        case = ScoringCase(7, frozenset(("a", "b")), frozenset(("a",)))
        empty = ScoringCase(7, case.candidates, frozenset())
        calendar = dict.fromkeys(("match", "event", "candidates", "labels", "calendar_only"), case)
        calendar["empty"] = empty
        relative = {
            "match": ScoringCase(7, frozenset(("b", "a")), case.labels),
            "event": ScoringCase(8, case.candidates, case.labels),
            "candidates": ScoringCase(7, frozenset(("a", "c")), case.labels),
            "labels": ScoringCase(7, case.candidates, frozenset(("b",))),
            "empty": empty,
            "relative_only": case,
        }
        self.assertEqual(identical_evaluation_learners(calendar, relative), {"match"})
        relative.pop("match")
        self.assertEqual(identical_evaluation_learners(calendar, relative), set())


if __name__ == "__main__":
    unittest.main()
