import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.baseline_data import digest, train_from_tables

from evaluation_checks import CandidateBins
from evaluation_ranking import FactorOutput
from synthetic_evaluation_run import FitArtifact, run_synthetic_evaluation


def fixture():
    return pd.DataFrame(
        [
            (0, "focal", "2021-02-01", ("a",), ("a",)),
            (1, "support", "2021-02-01", ("b", "c"), ("b", "c")),
            (2, "focal", "2021-03-08", ("b",), ("b",)),
            (3, "focal", "2021-03-09", ("c",), ("c",)),
            (4, "focal", "2021-03-10", ("outside",), ("outside",)),
            (5, "other", "2021-02-01", ("a",), ("a",)),
            (6, "other", "2021-03-08", ("b",), ("b",)),
        ],
        columns=["source_key", "learner", "end_time", "skill_id", "node_code"],
    )


def dummy_fit(context, configuration):
    factors = FactorOutput(
        context.users, context.items, np.ones((len(context.users), 1)),
        np.ones((len(context.items), 1)),
    )
    return FitArtifact(context.fingerprint, digest(configuration), factors)


def options():
    return dict(
        start="2021-03-08", end="2021-03-10", unit="node_code", min_seen=1, min_candidates=1,
        configurations={"bpr_mf": {}, "lightgcn": {}, "lightgcnpp": {}},
        seeds=(1, 2, 3, 4), tie_order={"a": 0, "b": 1, "c": 2}, replicates=31,
    )


class SyntheticEvaluationRunTests(unittest.TestCase):
    def test_prefix_graphs_and_pre_access_ledger_feed_ranking(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "synthetic"
            contexts = {}

            def load_fixture():
                ledger = json.loads((destination / "access-ledger.json").read_text())
                self.assertEqual(ledger["scope"], "synthetic-only")
                return fixture()

            def provide_factors(context, configuration):
                contexts[context.fingerprint] = {
                    (context.users[u], context.items[i])
                    for u, i in zip(context.edge_users, context.edge_items, strict=True)
                }
                return dummy_fit(context, configuration)

            result = run_synthetic_evaluation(load_fixture, provide_factors, destination, **options())
            self.assertEqual(result.evaluable_counts, {"calendar": 2, "role_bounded": 2})
            self.assertEqual(result.matched_case_count, 1)
            self.assertEqual(len(result.confirmatory), 6)
            self.assertEqual(len(contexts), 2)
            calendar = {("focal", "a"), ("other", "a"), ("support", "b"), ("support", "c")}
            self.assertIn(calendar, contexts.values())
            self.assertIn(calendar | {("focal", "b")}, contexts.values())
            receipts = list(destination.glob("fit-*.json"))
            self.assertEqual(len(receipts), 24)
            receipt = json.loads(receipts[0].read_text())
            self.assertIn(receipt["graph_sha256"], contexts)
            self.assertEqual(receipt["configuration_sha256"], digest(receipt["configuration"]))
            self.assertNotIn("focal", receipts[0].read_text())
            self.assertTrue((destination / "evaluation-receipt.json").exists())
            with self.assertRaises(FileExistsError):
                run_synthetic_evaluation(load_fixture, provide_factors, destination, **options())

    def test_receipt_uses_same_learners_for_baselines_and_overlap_subsets(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "report"
            run_synthetic_evaluation(
                fixture, dummy_fit, destination, candidate_bins=CandidateBins((1, 2), 80, 583),
                exploratory_bootstrap={"replicates": 49, "seed": 223},
                **options(),
            )
            report = json.loads((destination / "evaluation-receipt.json").read_bytes())
            self.assertEqual(report["overlap"]["shared_evaluable"], 2)
            self.assertEqual(report["overlap"]["same_target_event_share"], 0.5)
            self.assertEqual(report["overlap"]["same_raw_labels_share"], 0.5)
            self.assertEqual(report["overlap"]["rankable_label_jaccard"], 0.5)
            self.assertEqual(report["matched_case_count"], 1)
            exploratory = report["exploratory_cross_protocol_intervals"]
            self.assertEqual(len(exploratory), 9)
            self.assertTrue(all(row["reference_count"] == 3 for row in exploratory))
            self.assertTrue(all(row["interval_95"] == [0.0, 0.0] for row in exploratory))
            self.assertTrue(all("raw_p" not in row for row in exploratory))
            self.assertEqual(report["confirmatory_contrasts"], 6)
            calendar, relative = (report["candidate_baselines"][arm] for arm in (
                "calendar", "role_bounded",
            ))
            self.assertEqual([row["evaluable"] for row in calendar], [0, 2, 0])
            self.assertEqual([row["evaluable"] for row in relative], [1, 1, 0])
            self.assertIsNone(calendar[0]["random_baseline"])
            self.assertEqual(calendar[1]["random_baseline"]["recall_at_10"], 1.0)
            self.assertEqual(relative[0]["random_baseline"]["ndcg_at_10"], 1.0)
            self.assertEqual(relative[0]["random_baseline"]["mrr_at_10"], 1.0)
            for fit in report["macro_by_fit"]:
                self.assertEqual(set(fit["by_subset"]), {"shared_evaluable", "identical_cases"})
                self.assertEqual(set(fit["by_candidate_bin"]), {"1"} if fit["protocol"] == "calendar" else {"0", "1"})

    def test_wrong_graph_fails_closed_and_legacy_floor_stays_in_place(self):
        with self.assertRaisesRegex(ValueError, "at least ten"):
            train_from_tables({"user_id": ["u"], "skill_id": ["a"]}, {"skill_id": ["a"]})

        def wrong_graph(context, configuration):
            fit = dummy_fit(context, configuration)
            return FitArtifact("wrong", fit.configuration_fingerprint, fit.factors)

        with TemporaryDirectory() as directory:
            destination = Path(directory) / "synthetic"
            with self.assertRaisesRegex(ValueError, "provenance"):
                run_synthetic_evaluation(fixture, wrong_graph, destination, **options())
            self.assertTrue((destination / "access-ledger.json").exists())
            self.assertFalse((destination / "evaluation-receipt.json").exists())
