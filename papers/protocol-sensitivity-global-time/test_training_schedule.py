import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.baseline_data import train_from_tables
from src.model_adapter import ModelAdapter
from training_schedule import run_scheduled_updates, schedule_triplets


def graph(edges):
    users, items = zip(*edges, strict=True)
    return train_from_tables(
        {"user_id": users, "skill_id": items},
        {"skill_id": ["a", "b", "c", "d"]},
        min_unseen=0,
    )


def triplets(batches):
    return [
        (int(user), int(positive), int(negative))
        for batch in batches
        for user, positive, negative in zip(batch.users, batch.positives, batch.negatives, strict=True)
    ]


class TrainingScheduleTests(unittest.TestCase):
    def test_graphs_share_fixed_budget_and_keep_saturated_training_edges(self):
        saturated = [("s", item) for item in ("a", "b", "c", "d")]
        smaller = graph(saturated + [("u", "a")])
        larger = graph(saturated + [("u", "a"), ("u", "b"), ("v", "d")])
        for context, eligible in ((smaller, 1), (larger, 3)):
            with self.subTest(eligible_edges=eligible):
                schedule, stream = schedule_triplets(context, seed=27, updates=4, batch_size=5)
                batches = list(stream)
                pairs = triplets(batches)
                self.assertEqual([len(batch.users) for batch in batches], [5] * 4)
                self.assertEqual(schedule.triplet_presentations, 20)
                self.assertEqual(schedule.eligible_edges, eligible)
                self.assertEqual(schedule.skipped_edges, 4)
                self.assertEqual(schedule.epoch_equivalent, 20 / eligible)
                self.assertEqual(context.seen[context.users.index("s")].sum(), 4)
                for user, positive, negative in pairs:
                    self.assertTrue(context.seen[user, positive])
                    self.assertFalse(context.seen[user, negative])
                expected = {(int(user), int(item)) for user, item in zip(
                    context.edge_users, context.edge_items, strict=True
                ) if context.users[user] != "s"}
                positive_pairs = [(user, item) for user, item, _ in pairs]
                for start in range(0, len(pairs) - eligible + 1, eligible):
                    self.assertEqual(set(positive_pairs[start:start + eligible]), expected)

    def test_same_seed_and_graph_reproduce_triplets_across_edge_input_order(self):
        edges = [("u", "a"), ("u", "c"), ("v", "b"), ("w", "c"), ("v", "d")]
        left = graph(edges)
        right = graph(list(reversed(edges)))
        opt = dict(seed=73, updates=9, batch_size=7)
        self.assertEqual(
            triplets(schedule_triplets(left, **opt)[1]),
            triplets(schedule_triplets(right, **opt)[1]),
        )
        self.assertNotEqual(
            triplets(schedule_triplets(left, **opt)[1]),
            triplets(schedule_triplets(left, **{**opt, "seed": 74})[1]),
        )

    def test_rank_mapping_samples_all_and_only_the_unseen_complement(self):
        context = graph([("u", "a"), ("u", "c")])
        _, stream = schedule_triplets(context, seed=97, updates=20, batch_size=100)
        negatives = np.array([negative for _, _, negative in triplets(stream)])
        self.assertEqual(set(negatives), {1, 3})
        self.assertAlmostEqual(float((negatives == 1).mean()), 0.5, delta=0.04)

    def test_proposed_fit_budget_is_exact_without_optimizer_updates(self):
        context = graph([("u", "a"), ("v", "b"), ("u", "c"), ("v", "d")])
        _, stream = schedule_triplets(context, seed=307, updates=500, batch_size=4096)
        sizes = [len(batch.users) for batch in stream]
        self.assertEqual(sizes, [4096] * 500)
        self.assertEqual(sum(sizes), 2_048_000)

    def test_fixed_update_loop_records_terminal_flag_without_extra_batches(self):
        context = graph([("u", "a"), ("v", "b")])
        updater = Mock(side_effect=[1., 1., 0.6, 0.6])
        options = dict(seed=1, updates=4, batch_size=3, loss_block_size=2,
                       loss_denominator_floor=1e-8, loss_threshold=0.1)
        receipt = run_scheduled_updates(context, updater, **options)
        self.assertEqual((receipt.realized_updates, receipt.realized_triplets), (4, 12))
        self.assertEqual(receipt.terminal_losses, (1., 1., 0.6, 0.6))
        self.assertTrue(receipt.terminal_loss_flagged)
        self.assertEqual(updater.call_count, 4)

        failing = Mock(side_effect=[1., float("nan")])
        with self.assertRaisesRegex(FloatingPointError, "scheduled update 2"):
            run_scheduled_updates(context, failing, **options)
        self.assertEqual(failing.call_count, 2)

    def test_adapter_dispatches_supplied_batch_to_existing_model_updates(self):
        users, positives, negatives = np.array([0, 0]), np.array([1, 2]), np.array([3, 3])
        adapter = ModelAdapter.__new__(ModelAdapter)
        adapter.config = {"learning_rate": 0.005, "l2": 0.0001}
        adapter.model = Mock()
        adapter.family = "bpr_mf"
        adapter._factors = object()
        with patch("src.model_adapter.train_batch", return_value=1.5) as batch_update:
            self.assertEqual(adapter.fit_batch(users, positives, negatives), 0.75)
            batch_update.assert_called_once_with(
                adapter.model, users, positives, negatives, learning_rate=0.005, l2=0.0001,
            )
        self.assertIsNone(adapter._factors)
        for family in ("lightgcn", "lightgcnpp"):
            adapter.family = family
            with patch.object(adapter, "_fit_graph_batch", return_value=(0.25, 1.0, 2, 0.0)) as update:
                self.assertEqual(adapter.fit_batch(users, positives, negatives), 0.25)
                update.assert_called_once_with(users, positives, negatives)

    def test_empty_triplet_pool_and_invalid_budget_stop_before_yield(self):
        context = graph([("s", item) for item in ("a", "b", "c", "d")])
        with self.assertRaisesRegex(ValueError, "No positive edge"):
            schedule_triplets(context, seed=1, updates=4, batch_size=5)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            schedule_triplets(context, seed=1, updates=0, batch_size=5)
