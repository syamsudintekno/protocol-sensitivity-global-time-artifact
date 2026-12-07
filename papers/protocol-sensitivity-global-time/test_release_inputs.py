from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.baseline_data import digest

from development_diagnostics import materialize_scoring_cases
from release_inputs import prepare_release_inputs
from run_development_candidate_screen import INTERACTIONS, SKILLS, _read_csv


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


class ReleaseInputTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "fixture-csv"
        self.source.mkdir()
        (self.source / INTERACTIONS).write_text(
            'user_id,problem_id,end_time\nfocal,01,2021-01-20\nsupport,02,2021-01-20\nfocal,02,2021-02-01\nfocal,03,2021-02-08T00:00:00+00:00\nfocal,04,2021-03-04T07:00:00+07:00\nfocal,04,invalid\n',
            encoding="utf-8",
        )
        (self.source / SKILLS).write_text(
            'problem_id,skill_id,node_code\n01,A,x\n02,B,y\n03,C,z\n04,D,outside\n',
            encoding="utf-8",
        )
        self.freeze = self.root / "fixture-freeze.json"
        self.freeze.write_text('{"status":"fixture"}', encoding="utf-8")
        self.config = self.root / "config.json"
        self.config.write_text('{"unit":"node_code","m":1,"q":1}', encoding="utf-8")
        self.plan = dict(
            role="validation", start_utc="2021-02-01", horizons_days=[7, 31],
            release="synthetic-fixture",
            source_sha256={name: file_hash(self.source / name) for name in (INTERACTIONS, SKILLS)},
            protocol_freeze_sha256=file_hash(self.freeze),
            run_configuration_sha256=file_hash(self.config),
        )
        self.approval = dict(
            scope="foundationalassist-validation", authorization_reference="synthetic fixture",
            approved_plan_sha256=digest(self.plan),
        )

    def prepare(self, output="run"):
        return prepare_release_inputs(
            self.source, self.root / output, plan=self.plan, approval=self.approval,
            run_configuration=self.config, freeze_receipt=self.freeze,
        )

    def test_ledger_precedes_reads_and_horizons_filter_before_mapping(self):
        def check_ledger(path, checksum, columns):
            record = json.loads((self.root / "run" / "access-ledger.json").read_bytes())
            self.assertEqual(record["approved_plan_sha256"], digest(self.plan))
            return _read_csv(path, checksum, columns)

        with patch("release_inputs._read_csv", side_effect=check_ledger) as reader:
            result = self.prepare()
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(result.source_missing_or_unparseable_times, 1)
        self.assertEqual(result.run_configuration["unit"], "node_code")
        self.assertEqual(list(result.cells[7].rows["source_key"]), [0, 1, 2])
        self.assertEqual(list(result.cells[31].rows["source_key"]), [0, 1, 2, 3])
        for cell in result.cells.values():
            cases = materialize_scoring_cases(
                cell.rows, cell.start_utc, cell.exclusive_end_utc,
                unit="node_code", min_seen=1, min_candidates=1,
            )
            self.assertEqual(cases["calendar"]["focal"].labels, frozenset(("y",)))
        self.assertEqual([path.name for path in (self.root / "run").iterdir()], ["access-ledger.json"])

    def test_bad_configuration_or_approval_prevents_source_reads(self):
        with patch("release_inputs._read_csv") as reader:
            self.approval["scope"] = "development-candidate-screen"
            with self.assertRaisesRegex(PermissionError, "separate approval"):
                self.prepare("bad-scope")
            self.config.write_text('{"unit":"skill_id"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration checksum"):
                self.prepare("bad-config")
            reader.assert_not_called()
        self.assertFalse((self.root / "bad-config").exists())
        self.assertFalse((self.root / "bad-scope").exists())

    def test_changed_source_leaves_ledger_only(self):
        with (self.source / SKILLS).open("a", encoding="utf-8") as stream:
            stream.write('05,E,changed\n')
        with self.assertRaisesRegex(ValueError, "Checksum mismatch for Skills.csv"):
            self.prepare()
        self.assertEqual([path.name for path in (self.root / "run").iterdir()], ["access-ledger.json"])
