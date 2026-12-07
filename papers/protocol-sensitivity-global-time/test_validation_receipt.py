from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from evaluation_checks import ScoringCase
from evaluation_ranking import FactorOutput
from synthetic_evaluation_run import run_synthetic_evaluation
from test_synthetic_evaluation_run import dummy_fit, fixture, options
from validation_receipt import run_synthetic_validation_selection


class ValidationReceiptTests(unittest.TestCase):
    def write_receipt(self, output, *, unit="node_code"):
        options_grid = {
            model: {"z-first": {"learning_rate": 0.001}, "a-second": {"learning_rate": 0.005}}
            for model in ("bpr_mf", "lightgcn", "lightgcnpp")
        }

        def load_cases_and_factors():
            ledger = json.loads((output / "access-ledger.json").read_bytes())
            self.assertEqual(ledger["purpose"], "validation-selection")
            case = ScoringCase(1, frozenset(("a", "b")), frozenset(("a",)))
            cases = {arm: {"u": case, "v": case} for arm in ("calendar", "role_bounded")}
            first_wins = FactorOutput(("v", "u"), ("a", "b"), np.ones((2, 1)), np.array([[1.], [0.]]))
            second_wins = FactorOutput(("v", "u"), ("a", "b"), np.ones((2, 1)), np.array([[0.], [1.]]))
            factors = {
                (model, trial, arm, seed):
                    first_wins if (arm == "calendar") == (trial == "z-first") else second_wins
                for model, trials in options_grid.items() for trial in trials
                for arm in cases for seed in (101, 211)
            }
            return cases, factors

        arguments = dict(trial_grid=options_grid, seeds=(101, 211), unit=unit,
                         tie_order={"a": 0, "b": 1}, near_tie_multiplier=0)
        path = run_synthetic_validation_selection(load_cases_and_factors, output, **arguments)
        with self.assertRaises(FileExistsError):
            run_synthetic_validation_selection(load_cases_and_factors, output, **arguments)
        return path

    def test_final_runner_uses_pinned_configuration_once_per_fit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_receipt(root / "validation")
            checksum = sha256(path.read_bytes()).hexdigest()
            receipt = json.loads(path.read_bytes())
            self.assertEqual(receipt["schema"], "protocol-sensitivity-selection-v1")
            self.assertEqual(len(receipt["fit_scores"]), 24)
            self.assertEqual(receipt["selection"]["bpr_mf"]["shared"]["selected"], "z-first")
            final_options = options()
            del final_options["configurations"]
            for policy in ("shared", "per_protocol"):
                arm_rates = {}

                def provide_factors(context, configuration):
                    arm_rates.setdefault(configuration["protocol"], set()).add(configuration["learning_rate"])
                    return dummy_fit(context, configuration)

                result = run_synthetic_evaluation(
                    fixture, provide_factors, root / policy, selection_receipt=path,
                    selection_sha256=checksum, selection_policy=policy, **final_options,
                )
                self.assertEqual(len(result.confirmatory), 6 if policy == "shared" else 0)
                self.assertEqual(arm_rates["calendar"], {0.001})
                self.assertEqual(arm_rates["role_bounded"], {0.001 if policy == "shared" else 0.005})
                ledger = json.loads((root / policy / "access-ledger.json").read_bytes())
                self.assertEqual(ledger["plan"]["selection_receipt_sha256"], checksum)
                self.assertEqual(ledger["plan"]["selection_policy"], policy)

    def test_final_rank_changes_use_margin_from_the_validation_receipt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_receipt(root / "validation")
            receipt = json.loads(path.read_bytes())
            margins = receipt["rank_margins"]
            self.assertEqual(len(margins), 9)
            self.assertTrue(all(row["margin"] == 0 for row in margins))

            def final_provider(context, configuration):
                artifact = dummy_fit(context, configuration)
                favors_b = ((configuration["protocol"] == "calendar")
                            == (configuration["model"] == "bpr_mf"))
                item_factors = np.array([
                    [float((item == "b") == favors_b)] for item in context.items
                ])
                return replace(artifact, factors=replace(artifact.factors, item_factors=item_factors))

            final_options = options()
            del final_options["configurations"]
            destination = root / "final"
            run_synthetic_evaluation(
                fixture, final_provider, destination, selection_receipt=path,
                selection_sha256=sha256(path.read_bytes()).hexdigest(), **final_options,
            )
            final = json.loads((destination / "evaluation-receipt.json").read_bytes())
            comparisons = {
                row["metric"]: row for row in final["rank_changes"]
                if row["left"] == "bpr_mf" and row["right"] == "lightgcn"
            }
            self.assertEqual(comparisons["recall_at_10"]["classification"], "near_tie")
            ndcg = comparisons["ndcg_at_10"]
            self.assertEqual(ndcg["classification"], "reversal")
            self.assertEqual(ndcg["margin"], 0.0)
            self.assertGreater(ndcg["gaps_by_protocol"]["calendar"], 0)
            self.assertLess(ndcg["gaps_by_protocol"]["role_bounded"], 0)
            self.assertEqual(ndcg["seed_sd_by_protocol"], {"calendar": 0.0, "role_bounded": 0.0})

    def test_wrong_unit_overlapping_seed_or_tampering_fails_before_loading(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_receipt(root / "validation")
            checksum = sha256(path.read_bytes()).hexdigest()
            final_options = options()
            del final_options["configurations"]
            loader = Mock()
            updater = Mock()
            for label, overrides, error in (
                ("unit", {"unit": "skill_id"}, "unit mismatch"),
                ("seed", {"seeds": (101, 2, 3, 4)}, "distinct from validation"),
                ("checksum", {"selection_sha256": "0" * 64}, "checksum mismatch"),
                ("tampered", {}, "checksum mismatch"),
            ):
                if label == "tampered":
                    path.write_bytes(path.read_bytes() + b" ")
                opted = {**final_options, "selection_sha256": checksum, **overrides}
                with self.assertRaisesRegex(ValueError, error):
                    run_synthetic_evaluation(loader, updater, root / label, selection_receipt=path, **opted)
                self.assertFalse((root / label).exists())
            loader.assert_not_called()
            updater.assert_not_called()
