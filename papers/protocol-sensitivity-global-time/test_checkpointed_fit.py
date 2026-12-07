import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checkpointed_fit import run_checkpointed_fit
from synthetic_evaluation_run import run_synthetic_evaluation
from test_synthetic_evaluation_run import fixture, options


class FixtureAdapter:
    def __init__(self, context, configuration):
        self.context = context
        self.configuration = configuration
        self.batch_sizes = []

    def fit_batch(self, users, positives, negatives):
        self.batch_sizes.append(len(users))
        return 0.5

    def inference_factors(self):
        return np.ones((len(self.context.users), 1)), np.ones((len(self.context.items), 1))

    def save_checkpoint(self, path):
        with path.open("xb") as stream:
            stream.write(b"fixture checkpoint")


SETTINGS = dict(updates=4, batch_size=3, loss_block_size=2,
                loss_denominator_floor=1e-8, loss_threshold=0.1)


class CheckpointedFitTests(unittest.TestCase):
    def test_checkpoint_receipts_feed_the_synthetic_evaluation(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "evaluation"
            ledger = destination / "access-ledger.json"
            adapters = []

            def make_adapter(context, configuration):
                self.assertTrue((destination / f"attempt-{len(adapters)}" / "fit-plan.json").is_file())
                adapter = FixtureAdapter(context, configuration)
                adapters.append(adapter)
                return adapter

            def provide_factors(context, configuration):
                return run_checkpointed_fit(
                    context, configuration, destination / f"attempt-{len(adapters)}",
                    access_ledger=ledger, adapter_factory=make_adapter,
                )

            result = run_synthetic_evaluation(
                fixture, provide_factors, destination, fit_schedule=SETTINGS, **options()
            )
            self.assertEqual(len(result.confirmatory), 6)
            self.assertEqual(len(adapters), 24)
            self.assertTrue(all(adapter.batch_sizes == [3] * 4 for adapter in adapters))
            self.assertEqual(adapters[0].configuration["seed"], 1)
            self.assertNotEqual(adapters[0].configuration["initialization_seed"], 1)
            attempt = destination / "attempt-0"
            completed = attempt / "fit-complete.json"
            fit_receipt = json.loads(completed.read_bytes())
            self.assertEqual(fit_receipt["training"]["realized_triplets"], 12)
            self.assertFalse(fit_receipt["training"]["terminal_loss_flagged"])
            self.assertEqual(
                fit_receipt["checkpoint_sha256"], hashlib.sha256(b"fixture checkpoint").hexdigest()
            )
            parent = json.loads((destination / "fit-001.json").read_bytes())
            self.assertEqual(parent["scheduled_fit_receipt_sha256"], hashlib.sha256(completed.read_bytes()).hexdigest())

    def test_nonfinite_loss_never_creates_checkpoint_or_completion(self):
        class FailingAdapter(FixtureAdapter):
            def fit_batch(self, users, positives, negatives):
                return float("nan")

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "evaluation"
            attempt = destination / "failed"

            def provide_factors(context, configuration):
                return run_checkpointed_fit(
                    context, configuration, attempt,
                    access_ledger=destination / "access-ledger.json", adapter_factory=FailingAdapter,
                )

            with self.assertRaisesRegex(FloatingPointError, "update 1"):
                run_synthetic_evaluation(
                    fixture, provide_factors, destination, fit_schedule=SETTINGS, **options()
                )
            self.assertTrue((attempt / "fit-plan.json").is_file())
            self.assertFalse((attempt / "checkpoint.pt").exists())
            self.assertFalse((attempt / "fit-complete.json").exists())
            self.assertFalse((destination / "evaluation-receipt.json").exists())

    def test_non_synthetic_scope_fails_before_creating_an_attempt(self):
        with TemporaryDirectory() as directory:
            ledger = Path(directory) / "access-ledger.json"
            ledger.write_text('{"scope":"validation"}', encoding="utf-8")
            attempt = Path(directory) / "attempt"
            with self.assertRaisesRegex(PermissionError, "synthetic-only"):
                run_checkpointed_fit(None, {}, attempt, access_ledger=ledger, adapter_factory=FixtureAdapter)
            self.assertFalse(attempt.exists())
