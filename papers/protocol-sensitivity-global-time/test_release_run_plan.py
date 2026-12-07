from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.baseline_data import digest

from evaluation_ranking import METRIC_FIELDS
from release_run_plan import prepare_role_work
from validation_receipt import SCHEMA


class ReleaseRunPlanTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "fixture"
        self.source.mkdir()
        (self.source / "Interactions.csv").write_text(
            "user_id,problem_id,end_time\n"
            "focal,01,2021-01-20\nother,01,2021-01-20\n"
            "support,02,2021-01-20\nsupport,03,2021-01-20\nsupport,04,2021-01-20\n"
            "focal,02,2021-02-01\nother,02,2021-02-01\n"
            "focal,03,2021-03-08\nother,03,2021-03-08\nfocal,04,2021-03-20\n",
            encoding="utf-8",
        )
        (self.source / "Skills.csv").write_text(
            "problem_id,skill_id,node_code\n01,A,a\n02,B,b\n03,C,c\n04,D,d\n",
            encoding="utf-8",
        )
        self.freeze = self.root / "fixture-freeze.json"
        self.freeze.write_text('{"status":"fixture"}', encoding="utf-8")
        self.grid = {model: {"first": {"learning_rate": 0.01}, "second": {"learning_rate": 0.02}}
                     for model in ("bpr_mf", "lightgcn", "lightgcnpp")}
        self.metadata = {
            "release": "fixture-release",
            "source_sha256": {name: sha256((self.source / name).read_bytes()).hexdigest()
                              for name in ("Interactions.csv", "Skills.csv")},
            "protocol_freeze_sha256": sha256(self.freeze.read_bytes()).hexdigest(),
        }

    def prepare(self, role, configuration, selection=None):
        config = self.root / f"{role}-configuration.json"
        config.write_text(json.dumps({"unit": "node_code", "m": 1, "q": 1, **configuration}), encoding="utf-8")
        plan = {
            **self.metadata, "role": role, "start_utc": "2021-02-01" if role == "validation" else "2021-03-08",
            "horizons_days": [7, 31], "run_configuration_sha256": sha256(config.read_bytes()).hexdigest(),
        }
        if selection is not None:
            plan["validation_selection_sha256"] = sha256(selection.read_bytes()).hexdigest()
        approval = {
            "scope": f"foundationalassist-{role}", "approved_plan_sha256": digest(plan),
            "authorization_reference": "fixture only",
        }
        return prepare_role_work(
            self.source, self.root / role, plan=plan, approval=approval, run_configuration=config,
            freeze_receipt=self.freeze, validation_selection=selection,
        )

    def selection_receipt(self):
        selection_plan = {"grid": self.grid, "unit": "node_code", "validation_seeds": [101, 211]}
        values = {
            model: {"shared": {"selected": "first"}, "by_protocol": {
                "calendar": {"selected": "first"},
                "role_bounded": {"selected": "second" if model == "lightgcn" else "first"},
            }} for model in self.grid
        }
        path = self.root / "fixture-selection.json"
        path.write_text(json.dumps({
            **self.metadata, "schema": SCHEMA, "scope": "foundationalassist-validation-selection",
            "plan": selection_plan, "plan_sha256": digest(selection_plan), "selection": values,
            "rank_margins": [dict(left=left, right=right, metric=metric, margin=0.0)
                             for left, right in combinations(self.grid, 2) for metric in METRIC_FIELDS],
        }), encoding="utf-8")
        return path

    def test_validation_only_schedules_the_primary_horizon(self):
        result = self.prepare("validation", {
            "trial_grid": self.grid, "validation_seeds": [101, 211], "near_tie_multiplier": 0,
        })
        self.assertEqual(set(result.inputs.cells), {7, 31})
        self.assertEqual(set(result.cases), {31})
        uses = [use for job in result.jobs.values() for use in job.uses]
        self.assertEqual(len(uses), 24)
        self.assertTrue(all(use.horizon == 31 and use.policy == "validation" for use in uses))
        self.assertEqual(len(result.jobs), 12)

    def test_final_reuses_identical_fits_but_keeps_horizon_and_policy_aliases(self):
        result = self.prepare("final", {"final_seeds": [1, 2, 3, 4]}, self.selection_receipt())
        self.assertEqual(set(result.cases), {7, 31})
        self.assertEqual(len(result.rank_margins), 9)
        uses = [use for job in result.jobs.values() for use in job.uses]
        self.assertEqual(len(uses), 96)
        self.assertLess(len(result.jobs), len(uses))
        calendar_shared = {
            use.horizon for job in result.jobs.values() if job.model == "lightgcn" and job.seed == 1
            for use in job.uses if use.protocol == "calendar" and use.policy == "shared"
        }
        self.assertEqual(calendar_shared, {7, 31})
        for job in result.jobs.values():
            if any(use.protocol == "role_bounded" and use.policy == "per_protocol" for use in job.uses):
                self.assertEqual(job.parameters["learning_rate"], 0.02 if job.model == "lightgcn" else 0.01)
        receipt = json.loads((self.root / "final" / "fit-work-plan.json").read_bytes())
        self.assertEqual(len(receipt["fits"]), len(result.jobs))
        self.assertNotIn("focal", (self.root / "final" / "fit-work-plan.json").read_text())

    def test_missing_tuning_multiplier_stops_before_source_read(self):
        with patch("release_inputs._read_csv") as reader:
            with self.assertRaisesRegex(ValueError, "near-tie multiplier"):
                self.prepare("validation", {"trial_grid": self.grid, "validation_seeds": [101, 211]})
            reader.assert_not_called()
        self.assertFalse((self.root / "validation").exists())
