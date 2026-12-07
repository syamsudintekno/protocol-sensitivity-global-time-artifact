from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from synthetic_evaluation_run import run_synthetic_evaluation
from synthetic_validation_run import run_synthetic_validation_grid
from test_checkpointed_fit import FixtureAdapter, SETTINGS
from test_synthetic_evaluation_run import dummy_fit, fixture, options


class SyntheticValidationRunTests(unittest.TestCase):
    def test_validation_checkpoints_link_to_selection_and_final(self):
        class AdapterWithOneFailedFit(FixtureAdapter):
            def fit_batch(self, users, positives, negatives):
                if (self.configuration["model"], self.configuration["trial"],
                    self.configuration["protocol"], self.configuration["seed"]) == (
                    "bpr_mf", "first", "calendar", 101,
                ):
                    return float("nan")
                return super().fit_batch(users, positives, negatives)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            validation = root / "validation"

            def load_rows():
                recorded = json.loads((validation / "access-ledger.json").read_bytes())
                self.assertEqual(recorded["plan"]["scheduled_cell"]["fit_schedule"], SETTINGS)
                return fixture()

            receipt_path = run_synthetic_validation_grid(
                load_rows, AdapterWithOneFailedFit, validation,
                start="2021-03-08", end="2021-03-10", unit="node_code",
                min_seen=1, min_candidates=1, seeds=(101, 211), near_tie_multiplier=0,
                tie_order={"a": 0, "b": 1, "c": 2}, fit_schedule=SETTINGS,
                trial_grid={
                    model: {"first": {"learning_rate": 0.001}, "second": {"learning_rate": 0.005}}
                    for model in ("bpr_mf", "lightgcn", "lightgcnpp")
                },
            )
            receipt = json.loads(receipt_path.read_bytes())
            self.assertEqual(len(list(validation.glob("trial-fit-*"))), 24)
            done = list(validation.glob("trial-fit-*/fit-complete.json"))
            self.assertEqual(len(done), 23)
            self.assertEqual(len(receipt["failed_fits"]), 1)
            self.assertTrue((validation / "trial-fit-001" / "fit-failed.json").exists())
            self.assertFalse((validation / "trial-fit-001" / "checkpoint.pt").exists())
            self.assertEqual(receipt["selection"]["bpr_mf"]["excluded_trials"], ["first"])
            self.assertEqual(receipt["selection"]["bpr_mf"]["shared"]["selected"], "second")
            self.assertEqual(
                {fit["scheduled_fit_receipt_sha256"] for fit in receipt["fit_scores"]},
                {sha256(path.read_bytes()).hexdigest() for path in done},
            )
            evaluated = []

            def final_provider(context, configuration):
                evaluated.append(configuration)
                return dummy_fit(context, configuration)

            final_options = options()
            del final_options["configurations"]
            result = run_synthetic_evaluation(
                fixture, final_provider, root / "final", selection_receipt=receipt_path,
                selection_sha256=sha256(receipt_path.read_bytes()).hexdigest(), **final_options,
            )
            self.assertEqual(len(result.confirmatory), 6)
            self.assertEqual(len(evaluated), 24)
            self.assertTrue(all(
                configuration["learning_rate"] == 0.005
                for configuration in evaluated if configuration["model"] == "bpr_mf"
            ))
