from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checkpointed_fit import run_checkpointed_fit
from src.baseline_data import digest
from synthetic_evaluation_run import prefix_train_context


class FixtureUpdater:
    """Stateful adapter double. It records batches and never fits a model."""

    def __init__(self, graph, configuration, *, interrupt_after=None):
        self.graph = graph
        self.configuration = configuration
        self.interrupt_after = interrupt_after
        self.batches = []

    def fit_batch(self, users, positives, negatives):
        if len(self.batches) == self.interrupt_after:
            raise OSError("injected interruption")
        self.batches.append([users.tolist(), positives.tolist(), negatives.tolist()])
        return float(1 / len(self.batches))

    def training_state(self):
        return {"batches": self.batches}

    def restore_training_state(self, state):
        self.batches = state["batches"]

    def inference_factors(self):
        total = sum(sum(batch[2]) for batch in self.batches)
        return np.full((len(self.graph.users), 1), total, dtype=float), np.ones((len(self.graph.items), 1))

    def save_checkpoint(self, path):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(self.batches, stream)


class TrainingResumeTests(unittest.TestCase):
    def test_interrupted_resume_matches_uninterrupted_and_checks_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = root / "access-ledger.json"
            settings = dict(updates=6, batch_size=3, loss_block_size=2,
                            loss_denominator_floor=1e-8, loss_threshold=0.1)
            plan = dict(configurations_by_protocol={"calendar": {"bpr_mf": {}}},
                        seeds=[7, 11], fit_schedule=settings)
            ledger.write_text(json.dumps({
                "scope": "synthetic-only", "plan": plan, "configuration_sha256": digest(plan),
            }), encoding="utf-8")
            graph = prefix_train_context([("u", "a"), ("u", "c"), ("v", "b")])
            configuration = dict(model="bpr_mf", seed=7, protocol="calendar")
            interrupted = root / "interrupted"
            with self.assertRaisesRegex(OSError, "injected interruption"):
                run_checkpointed_fit(
                    graph, configuration, interrupted, access_ledger=ledger, save_at_update=3,
                    adapter_factory=lambda context, config: FixtureUpdater(context, config, interrupt_after=3),
                )
            resume = interrupted / "training-resume.pt"
            self.assertTrue(resume.exists())
            self.assertFalse((interrupted / "fit-complete.json").exists())
            checksum = sha256(resume.read_bytes()).hexdigest()
            resumed = root / "resumed"
            continued = run_checkpointed_fit(
                graph, configuration, resumed, access_ledger=ledger, adapter_factory=FixtureUpdater,
                resume_checkpoint=resume, resume_checkpoint_sha256=checksum,
            )
            full = root / "full"
            uninterrupted = run_checkpointed_fit(
                graph, configuration, full, access_ledger=ledger, adapter_factory=FixtureUpdater,
            )
            self.assertEqual((resumed / "checkpoint.pt").read_bytes(), (full / "checkpoint.pt").read_bytes())
            np.testing.assert_array_equal(continued.factors.user_factors, uninterrupted.factors.user_factors)
            result = json.loads((resumed / "fit-complete.json").read_bytes())
            expected = json.loads((full / "fit-complete.json").read_bytes())
            self.assertEqual(result["training"], expected["training"])
            self.assertEqual((result["restored_updates"], result["executed_updates"]), (3, 3))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                run_checkpointed_fit(
                    graph, {**configuration, "seed": 11}, root / "wrong-seed",
                    access_ledger=ledger, adapter_factory=FixtureUpdater,
                    resume_checkpoint=resume, resume_checkpoint_sha256=checksum,
                )
            different_graph = prefix_train_context([("u", "a"), ("v", "b"), ("v", "c")])
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                run_checkpointed_fit(
                    different_graph, configuration, root / "wrong-graph",
                    access_ledger=ledger, adapter_factory=FixtureUpdater,
                    resume_checkpoint=resume, resume_checkpoint_sha256=checksum,
                )
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                run_checkpointed_fit(
                    graph, configuration, root / "wrong-digest", access_ledger=ledger,
                    adapter_factory=FixtureUpdater, resume_checkpoint=resume,
                    resume_checkpoint_sha256="0" * 64,
                )
