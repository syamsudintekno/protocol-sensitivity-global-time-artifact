from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.baseline_data import digest

from development_diagnostics import diagnose_cell
from development_rehearsal import SCOPE, THRESHOLDS, WINDOW, run_development_parity
from release_inputs import read_bounded_cells


class DevelopmentRehearsalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        source = self.root / "fixture-csv"
        source.mkdir()
        self.source = source
        interactions = ["user_id,problem_id,end_time", "focal,00,2020-12-01"]
        interactions.extend(f"support,{index:02d},2020-12-01" for index in range(1, 44))
        interactions.extend([
            "focal,01,2021-01-01", "focal,02,2021-01-03", "focal,44,2021-02-01",
        ])
        mappings = ["problem_id,skill_id,node_code"]
        mappings.extend(f"{index:02d},s{index:02d},n{index:02d}" for index in range(45))
        (source / "Interactions.csv").write_text("\n".join(interactions) + "\n", encoding="utf-8")
        (source / "Skills.csv").write_text("\n".join(mappings) + "\n", encoding="utf-8")
        source_hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in source.iterdir()}
        cells, _ = read_bounded_cells(
            source, source_hashes, [dict(start_utc=WINDOW[0], exclusive_end_utc=WINDOW[1], horizon_days=31)],
        )
        history = diagnose_cell(cells[31].rows, *WINDOW, **THRESHOLDS)
        self.assertEqual(history["cells"]["node_code:calendar"]["graph_edges"], 44)
        self.assertEqual(history["cells"]["node_code:role_bounded"]["graph_edges"], 45)
        self.assertEqual(history["cells"]["node_code:calendar"]["evaluable"], 1)
        self.fixture_audit = {"cells": [history]}
        self.audit = self.root / "fixture-audit.json"
        self.audit.write_text(json.dumps(self.fixture_audit), encoding="utf-8")
        self.audit_ledger = self.root / "fixture-audit-ledger.json"
        self.audit_ledger.write_text(json.dumps({"source_sha256": source_hashes}), encoding="utf-8")
        self.plan = {
            "source_sha256": source_hashes, "candidate_commit": "fixture-revision",
            "code_sha256": {"code": "fixture-code-hash"},
            "audit_sha256": sha256(self.audit.read_bytes()).hexdigest(),
            "audit_ledger_sha256": sha256(self.audit_ledger.read_bytes()).hexdigest(),
        }

    def run_parity(self, output, *, scope=SCOPE, revision="fixture-revision"):
        approval = {"scope": scope, "approved_plan_sha256": digest(self.plan),
                    "authorization_reference": "synthetic parity fixture"}
        with patch("development_rehearsal.rehearsal_source_identity",
                   return_value=(revision, self.plan["code_sha256"])):
            return run_development_parity(
                self.source, self.root / output, plan=self.plan, approval=approval,
                audit=self.audit, audit_ledger=self.audit_ledger,
            )

    def test_preaccess_ledger_and_verified_parity_receipt(self):
        def verify_ledger(*args):
            ledger = json.loads((self.root / "parity" / "access-ledger.json").read_bytes())
            self.assertEqual(ledger["purpose"], "development parity verification only")
            self.assertEqual(ledger["plan"]["candidate_commit"], "fixture-revision")
            return read_bounded_cells(*args)

        with patch("development_rehearsal.read_bounded_cells", side_effect=verify_ledger):
            result = json.loads(self.run_parity("parity").read_bytes())
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["mismatch_fields_by_protocol"], {"calendar": [], "role_bounded": []})
        self.assertEqual(set(path.name for path in (self.root / "parity").iterdir()),
                         {"access-ledger.json", "parity-receipt.json"})

    def test_wrong_approval_or_code_stops_before_any_csv_read(self):
        with patch("development_rehearsal.read_bounded_cells") as reader:
            with self.assertRaisesRegex(PermissionError, "separate approval"):
                self.run_parity("wrong-scope", scope="foundationalassist-validation")
            with self.assertRaisesRegex(ValueError, "commit"):
                self.run_parity("wrong-revision", revision="changed")
            reader.assert_not_called()

    def test_mismatch_is_recorded_without_publishing_learner_counts(self):
        self.fixture_audit["cells"][0]["cells"]["node_code:role_bounded"]["evaluable"] = 2
        self.audit.write_text(json.dumps(self.fixture_audit), encoding="utf-8")
        self.plan["audit_sha256"] = sha256(self.audit.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "parity mismatch"):
            self.run_parity("mismatch")
        receipt = json.loads((self.root / "mismatch" / "parity-receipt.json").read_bytes())
        self.assertEqual(receipt["mismatch_fields_by_protocol"]["role_bounded"], ["evaluable"])
        self.assertEqual(receipt["status"], "mismatch")
