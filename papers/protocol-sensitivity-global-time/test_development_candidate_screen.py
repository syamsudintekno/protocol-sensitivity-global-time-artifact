import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_development_candidate_screen import INTERACTIONS, MODE, SKILLS, run_candidate_screen


class CandidateScreenTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "source"
        self.data.mkdir()
        (self.data / INTERACTIONS).write_text(
            "user_id,problem_id,end_time\n"
            "learner-one,01,2019-12-20\n"
            "learner-two,02,2019-12-21\n"
            "learner-one,02,2020-01-02\n"
            "learner-one,03,2020-02-01\n"
            "learner-two,03,2021-01-02T02:00:00+02:00\n"
            "learner-two,04,2021-02-01\n"
            "learner-two,04,unreadable\n",
            encoding="utf-8",
        )
        (self.data / SKILLS).write_text(
            "problem_id,skill_id,node_code\n01,A,E\n02,B,F\n03,C,G\n", encoding="utf-8",
        )
        self.authorization = dict(
            scope=MODE, authorization_reference="synthetic test", release="synthetic",
            min_reporting_learners=2,
            source_sha256={name: hashlib.sha256((self.data / name).read_bytes()).hexdigest()
                           for name in (INTERACTIONS, SKILLS)},
        )

    def test_screen_records_scope_and_suppresses_small_groups(self):
        output = self.root / "run"
        report_path = run_candidate_screen(self.data, output, self.authorization)
        ledger = json.loads((output / "access-ledger.json").read_text(encoding="utf-8"))
        serialized = report_path.read_text(encoding="utf-8")
        report = json.loads(serialized)
        self.assertEqual(ledger["source_sha256"], self.authorization["source_sha256"])
        self.assertEqual(ledger["result_visibility"], "internal-only")
        self.assertEqual(ledger["windows"][0]["exclusive_end_utc"], "2020-02-01")
        self.assertEqual(report["source_qa"], dict(missing_or_unparseable_timestamps=1))
        first, second = report["windows"]
        expected = dict(n=2, median=None, p10=None, p90=None)
        self.assertEqual(first["cells"]["skill_id:calendar"]["pre_threshold_candidate_sizes"], expected)
        self.assertEqual(second["cells"]["node_code:calendar"]["pre_threshold_candidate_sizes"], expected)
        for window in report["windows"]:
            self.assertIsNone(window["cells"]["skill_id:role_bounded"]["pre_threshold_candidate_sizes"])
        self.assertNotIn("learner-one", serialized)
        self.assertNotIn("evaluable", serialized)
        with self.assertRaises(FileExistsError):
            run_candidate_screen(self.data, output, self.authorization)
        self.assertEqual(report_path.read_text(encoding="utf-8"), serialized)

    def test_full_allowed_scope_and_hash_are_required(self):
        refused = self.root / "refused"
        with self.assertRaisesRegex(ValueError, "Authorization scope"):
            run_candidate_screen(self.data, refused, {**self.authorization, "scope": "final"})
        self.assertFalse(refused.exists())

        mismatch = self.root / "mismatch"
        self.authorization["source_sha256"][INTERACTIONS] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            run_candidate_screen(self.data, mismatch, self.authorization)
        self.assertTrue((mismatch / "access-ledger.json").exists())
        self.assertFalse((mismatch / "candidate-screen.json").exists())


if __name__ == "__main__":
    unittest.main()
