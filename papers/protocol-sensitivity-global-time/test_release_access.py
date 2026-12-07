from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.baseline_data import digest

from release_access import record_pre_access


class ReleaseAccessTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.freeze = self.root / "fixture-freeze.json"
        self.freeze.write_text('{"status":"fixture-only"}', encoding="utf-8")
        self.plan = {
            "role": "validation",
            "start_utc": "2021-02-01",
            "horizons_days": [7, 31],
            "release": "fixture-release",
            "source_sha256": {"Interactions.csv": "a" * 64, "Skills.csv": "b" * 64},
            "run_configuration_sha256": "c" * 64,
            "protocol_freeze_sha256": sha256(self.freeze.read_bytes()).hexdigest(),
        }

    def approval(self, plan, scope=None):
        return {
            "scope": scope or f"foundationalassist-{plan['role']}",
            "approved_plan_sha256": digest(plan),
            "authorization_reference": "synthetic gate fixture",
        }

    def record(self, name, plan, approval=None, selection=None):
        return record_pre_access(
            self.root / name, plan=plan, approval=approval or self.approval(plan),
            freeze_receipt=self.freeze, validation_selection=selection,
        )

    def test_validation_records_exclusive_ends_and_never_opens_source_files(self):
        destination = self.record("validation", self.plan)
        recorded = json.loads(destination.read_bytes())
        self.assertEqual(recorded["scope"], "foundationalassist-validation")
        self.assertEqual([row["exclusive_end_utc"] for row in recorded["windows"]],
                         ["2021-02-08", "2021-03-04"])
        self.assertEqual(recorded["approved_plan_sha256"], digest(self.plan))
        self.assertIsNone(recorded["validation_selection_sha256"])
        with self.assertRaises(FileExistsError):
            self.record("validation", self.plan)

    def test_rejects_cross_role_out_of_window_and_modified_plan(self):
        final = {**self.plan, "role": "final", "start_utc": "2021-03-08"}
        with self.assertRaisesRegex(PermissionError, "separate approval"):
            self.record("cross-role", final, self.approval(final, "foundationalassist-validation"))
        with self.assertRaisesRegex(ValueError, "outside"):
            self.record("dates", {**self.plan, "start_utc": "2021-03-08"})
        with self.assertRaisesRegex(ValueError, "horizons"):
            self.record("horizon", {**self.plan, "horizons_days": [90]})
        with self.assertRaisesRegex(PermissionError, "differs"):
            self.record("tampered", {**self.plan, "release": "altered"}, self.approval(self.plan))
        self.assertFalse((self.root / "cross-role").exists())
        self.assertFalse((self.root / "tampered").exists())

    def test_final_requires_a_pinned_same_release_and_protocol_selection(self):
        final = {**self.plan, "role": "final", "start_utc": "2021-03-08"}
        with self.assertRaisesRegex(PermissionError, "validation selection"):
            self.record("missing-selection", final)
        selection = self.root / "selection.json"
        selection_record = {
            "scope": "foundationalassist-validation-selection", "release": final["release"],
            "source_sha256": final["source_sha256"], "protocol_freeze_sha256": final["protocol_freeze_sha256"],
        }
        selection.write_text(json.dumps(selection_record), encoding="utf-8")
        final["validation_selection_sha256"] = sha256(selection.read_bytes()).hexdigest()
        recorded = json.loads(self.record("final", final, selection=selection).read_bytes())
        self.assertEqual([row["exclusive_end_utc"] for row in recorded["windows"]],
                         ["2021-03-15", "2021-04-08"])
        selection.write_text(json.dumps({**selection_record, "scope": "synthetic-only"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.record("changed-selection", final, selection=selection)
        with self.assertRaisesRegex(PermissionError, "does not match"):
            self.record(
                "wrong-selection-scope",
                {**final, "validation_selection_sha256": sha256(selection.read_bytes()).hexdigest()},
                selection=selection,
            )
