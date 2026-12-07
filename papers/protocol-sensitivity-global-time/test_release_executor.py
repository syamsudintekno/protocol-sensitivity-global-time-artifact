import json
from hashlib import sha256
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow
import torch

from src.baseline_data import digest

from release_executor import CODE_FILES, REPO, WORKSTREAM, execute_role, preflight


class FixtureAdapter:
    def __init__(self, context, configuration):
        self.context = context
        self.configuration = configuration

    def fit_batch(self, users, positives, negatives):
        return 0.5

    def inference_factors(self):
        return np.ones((len(self.context.users), 1)), np.ones((len(self.context.items), 1))

    def save_checkpoint(self, path):
        with path.open("xb") as handle:
            handle.write(b"fixture checkpoint")


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


class ReleaseExecutorTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.source.mkdir()
        line_end = chr(10)
        sources = {
            "Interactions.csv": [
                "user_id,problem_id,end_time", "focal,01,2021-01-20", "other,01,2021-01-20",
                "support,02,2021-01-20", "support,03,2021-01-20", "support,04,2021-01-20",
                "focal,02,2021-02-01", "other,02,2021-02-01",
                "focal,03,2021-03-08", "other,03,2021-03-08", "focal,04,2021-03-20",
            ],
            "Skills.csv": ["problem_id,skill_id,node_code", "01,A,a", "02,B,b", "03,C,c", "04,D,d"],
        }
        for name, lines in sources.items():
            (self.source / name).write_text(line_end.join(lines) + line_end, encoding="utf-8")
        self.metadata = {
            "release": "fixture", "source_sha256": {name: file_sha(self.source / name) for name in sources},
        }
        common = dict(
            unit="node_code", m=1, q=1, cpu_threads=1, ranking_tie_break="lexical_unit_id",
            infrastructure_retries=1, output_visibility="private-internal",
            fit_schedule=dict(updates=2, batch_size=3, loss_block_size=1,
                              loss_denominator_floor=1e-8, loss_threshold=0.05),
        )
        params = dict(embedding_dim=2, l2=0.0001, learning_rate=0.001)
        validation = {
            **common, "validation_seeds": [101, 211], "near_tie_multiplier": 1.0,
            "trial_grid": {
                "bpr_mf": {"01": params},
                "lightgcn": {"01": {**params, "layers": 1}},
                "lightgcnpp": {"01": {**params, "layers": 2, "alpha": 0.6, "beta": -0.1, "gamma": 0.0}},
            },
        }
        final = {
            **common, "final_seeds": [307, 401, 503, 601],
            "reporting": dict(candidate_bin_upper_bounds=[2], random_replicates=31,
                              random_seed=59, joint_replicates=31, joint_seed=67),
        }
        self.configs = {}
        for role, value in (("validation", validation), ("final", final)):
            path = self.root / f"{role}-config.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            self.configs[role] = path
        self.freeze = self.root / "freeze.json"
        self.freeze_data = {
            **self.metadata, "status": "frozen", "workstream": WORKSTREAM,
            "freeze_approval_reference": "synthetic test only", "source_revision": "fixture-revision",
            "code_sha256": {filename: file_sha(REPO / filename) for filename in CODE_FILES},
            "configuration_sha256": {role: file_sha(path) for role, path in self.configs.items()},
            "runtime": dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                            pyarrow=pyarrow.__version__, torch=str(torch.__version__)),
        }
        self.freeze.write_text(json.dumps(self.freeze_data), encoding="utf-8")

    def role_details(self, role, selection=None):
        plan = {
            **self.metadata, "role": role, "start_utc": "2021-02-01" if role == "validation" else "2021-03-08",
            "horizons_days": [31] if role == "validation" else [7, 31],
            "protocol_freeze_sha256": file_sha(self.freeze),
            "run_configuration_sha256": file_sha(self.configs[role]),
        }
        if selection is not None:
            plan["validation_selection_sha256"] = file_sha(selection)
        approval = dict(scope=f"foundationalassist-{role}", approved_plan_sha256=digest(plan),
                        authorization_reference="synthetic access fixture only")
        return plan, approval

    def run_role(self, role, selection=None, adapter_factory=FixtureAdapter):
        plan, approval = self.role_details(role, selection)
        with patch("release_executor.check_output", side_effect=["fixture-revision", b""]):
            return execute_role(
                self.source, self.root / role, plan=plan, approval=approval,
                run_configuration=self.configs[role], freeze_receipt=self.freeze,
                validation_selection=selection, adapter_factory=adapter_factory,
            )

    def test_validation_receipt_unlocks_only_simulated_approved_final_and_retries(self):
        applied = []

        def adapter_factory(graph, configuration):
            applied.append(configuration)
            if len(applied) == 1:
                raise TimeoutError("fixture transient error")
            return FixtureAdapter(graph, configuration)

        selection = self.run_role("validation", adapter_factory=adapter_factory)
        recorded = json.loads(selection.read_bytes())
        self.assertEqual(recorded["scope"], "foundationalassist-validation-selection")
        self.assertEqual(len(recorded["fit_scores"]), 12)
        self.assertEqual(len(recorded["rank_margins"]), 9)
        self.assertEqual(len(applied), 7)
        self.assertEqual(applied[0], applied[1])
        matches = list((self.root / "validation" / "fits").glob("*/fit-failed.json"))
        self.assertEqual(len(matches), 1)
        self.assertEqual(json.loads(matches[0].read_bytes())["status"], "retrying")

        plan, approval = self.role_details("final", selection)
        approval["scope"] = "foundationalassist-validation"
        with patch("release_inputs._read_csv") as reader:
            with self.assertRaisesRegex(PermissionError, "separate approval"):
                preflight(plan, approval, self.freeze, self.configs["final"], selection)
            reader.assert_not_called()

        report = json.loads(self.run_role("final", selection).read_bytes())
        self.assertEqual(report["validation_selection_sha256"], file_sha(selection))
        cells = {(cell["horizon_days"], cell["policy"]): cell["metrics"] for cell in report["comparisons"]}
        self.assertEqual(len(cells[31, "shared"]["confirmatory"]), 6)
        self.assertEqual(len(cells[31, "shared"]["exploratory_joint_intervals"]), 9)
        for role in ((31, "per_protocol"), (7, "shared"), (7, "per_protocol")):
            self.assertEqual(cells[role]["confirmatory"], [])

    def test_draft_freeze_and_dirty_executable_fail_before_reading_sources(self):
        self.freeze_data["status"] = "ready to freeze"
        self.freeze.write_text(json.dumps(self.freeze_data), encoding="utf-8")
        plan, approval = self.role_details("validation")
        with patch("release_inputs._read_csv") as reader:
            with self.assertRaisesRegex(PermissionError, "frozen protocol"):
                preflight(plan, approval, self.freeze, self.configs["validation"])
            self.freeze_data["status"] = "frozen"
            self.freeze.write_text(json.dumps(self.freeze_data), encoding="utf-8")
            plan, approval = self.role_details("validation")
            with patch("release_executor.check_output", side_effect=["fixture-revision", b" M file"]):
                with self.assertRaisesRegex(ValueError, "Executable files differ"):
                    preflight(plan, approval, self.freeze, self.configs["validation"])
            reader.assert_not_called()
