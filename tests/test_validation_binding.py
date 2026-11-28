"""Reject stale replay proof while retaining an explicitly failed native check."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import validate_split
from scripts.check_replay import sha
from scripts.check_structure import digest


class ValidationBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.bank = self.root / "bank"
        self.bank.mkdir()
        self.structure = self.root / "inputs"
        self.structure.mkdir()

        def write(name, value):
            path = self.root / name
            path.write_text(json.dumps(value))
            return path

        self.write = write
        self.write(
            "bank/manifest.json",
            {"split": "dev", "status": "complete", "freeze_sha256": "frozen"},
        )
        bank_hash = sha(self.bank / "manifest.json")
        plan = self.write(
            "inputs/native-recheck-plan.json",
            {"answer_input_keys_by_split": {"dev": ["a", "b"]}},
        )
        replay = {
            "bank_manifest_sha256": bank_hash,
            "rows": [],
            "scope": "authored proof-binding fixture; no study data",
        }
        self.replay = self.write("replay.json", replay)
        self.saved = self.write(
            "saved.json",
            {
                "passed": True,
                "split": "dev",
                "bank_manifest_sha256": bank_hash,
                "freeze_sha256": "frozen",
                "answer_records_checked": 112,
                "attribution_records_checked": 0,
            },
        )
        self.causal = self.write(
            "causal.json",
            {
                "passed": True,
                "split": "dev",
                "bank_manifest_sha256": bank_hash,
                "rows_checked": 672,
                "replay_sha256": sha(self.replay),
                "replay_canonical_sha256": digest(replay),
            },
        )
        self.native = self.write(
            "native.json",
            {
                "passed": False,
                "split": "dev",
                "bank_manifest_sha256": bank_hash,
                "freeze_sha256": "frozen",
                "native_recheck_plan_sha256": sha(plan),
                "planned_keys": ["a", "b"],
                "records": [],
                "scope": "authored setup failure; no model calls",
            },
        )

    def tearDown(self):
        self.temporary.cleanup()

    def run_validator(self):
        with patch.object(validate_split, "frozen_inputs_match", return_value={}):
            return validate_split.validate(
                self.root,
                self.structure,
                self.bank,
                self.replay,
                self.saved,
                self.causal,
                self.native,
            )

    def test_failed_native_check_is_explicit_and_does_not_claim_parity(self):
        report = self.run_validator()
        self.assertTrue(report["passed"])
        self.assertFalse(report["native_parity_passed"])
        self.assertEqual(report["native_validation"]["records"], [])

    def test_modified_replay_with_same_bank_cannot_reuse_old_pass(self):
        replay = json.loads(self.replay.read_text())
        replay["rows"] = [{"forged": "authored corruption"}]
        self.replay.write_text(json.dumps(replay))
        with self.assertRaises(AssertionError):
            self.run_validator()

    def test_integer_passed_and_wrong_native_plan_are_rejected(self):
        native = json.loads(self.native.read_text())
        native["passed"] = 1
        self.native.write_text(json.dumps(native))
        with self.assertRaises(AssertionError):
            self.run_validator()
        native["passed"] = False
        native["planned_keys"] = ["replacement", "b"]
        self.native.write_text(json.dumps(native))
        with self.assertRaises(AssertionError):
            self.run_validator()


if __name__ == "__main__":
    unittest.main()
