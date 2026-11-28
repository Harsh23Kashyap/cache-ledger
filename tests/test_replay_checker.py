"""Authored bank fixtures test independent replay rejection; no model is loaded."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import check_replay, replay
from src.attribution import attribution_plan

ROOT = Path(__file__).resolve().parents[1]


class ReplayCheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure = ROOT / "inputs"
        cls.temporary = tempfile.TemporaryDirectory()
        cls.bank = Path(cls.temporary.name)
        references = json.loads((cls.structure / "input-references.json").read_text())
        keys = {row["input_sha256"] for row in references if row["split"] == "dev"}
        attribution_keys = {
            row["input_sha256"]
            for row in references
            if row["split"] == "dev" and row["arm"] == "declared"
        }
        adapters = []
        for supplied in json.loads(
            (cls.structure / "generation-inputs.json").read_text()
        ):
            key = supplied["input_sha256"]
            if key not in keys:
                continue
            context = json.loads(supplied["messages"][1]["content"])["context"]
            raw = " ".join(row["text"] for row in context)
            compact = None
            if key in attribution_keys:
                plan = attribution_plan(raw, context, supplied["model_config"])
                scores = {
                    row["label"]: (1.0 if row["mask"] == 1 else 0.0)
                    for row in plan["choices"]
                }
                compact = {"input_sha256": plan["input_sha256"], "logits": scores}
            adapters.append(
                {
                    "id": "authored:" + key,
                    "input_sha256": key,
                    "raw_model_text": raw,
                    "truncated": False,
                    "attribution": compact,
                    "provenance": "authored fixture; not model inference",
                }
            )
        (cls.bank / "adapters.json").write_text(json.dumps(adapters))
        (cls.bank / "manifest.json").write_text(
            json.dumps({"status": "authored_fixture", "scope": "No model execution"})
        )
        cls.produced = json.loads(
            json.dumps(replay.run(cls.structure, cls.bank, "dev"))
        )
        cls.expected_rows, cls.expected_summary = check_replay.reconstruct(
            cls.structure, adapters, "dev"
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_authored_full_replay_matches_independent_path(self):
        report = check_replay.check(self.structure, self.bank, self.produced, "dev")
        self.assertTrue(report["passed"])
        self.assertEqual(report["rows_checked"], 672)

    def test_altered_cache_decision_and_duplicate_row_are_rejected(self):
        changed = copy.deepcopy(self.produced["rows"])
        changed[0]["result"]["hit"] = not changed[0]["result"]["hit"]
        with self.assertRaises(AssertionError):
            check_replay.compare(changed, self.expected_rows)
        changed = copy.deepcopy(self.produced["rows"])
        changed[1] = copy.deepcopy(changed[0])
        with self.assertRaises(AssertionError):
            check_replay.compare(changed, self.expected_rows)

    def test_false_useful_count_is_rejected(self):
        changed = copy.deepcopy(self.produced["summary"])
        changed["declared"]["totals"]["useful_hits"] += 1
        with self.assertRaises(AssertionError):
            check_replay.compare(changed, self.expected_summary)

    def test_failed_attribution_is_preserved_as_abstention(self):
        adapters = json.loads((self.bank / "adapters.json").read_text())
        record = next(row for row in adapters if row["attribution"] is not None)
        record["attribution"] = {
            "input_sha256": record["attribution"]["input_sha256"],
            "error": {"type": "AuthoredFailure", "message": "No model execution"},
        }
        with tempfile.TemporaryDirectory() as folder:
            bank = Path(folder)
            (bank / "adapters.json").write_text(json.dumps(adapters))
            (bank / "manifest.json").write_text(
                json.dumps({"status": "authored_fixture"})
            )
            produced = json.loads(json.dumps(replay.run(self.structure, bank, "dev")))
            report = check_replay.check(self.structure, bank, produced, "dev")
            self.assertTrue(report["passed"])
            failed = [
                row
                for row in produced["rows"]
                if row["result"]["attribution_status"] == "attribution_failed"
            ]
            self.assertTrue(failed)
            self.assertTrue(
                all(
                    row["result"]["abstained"] and row["result"]["raw"]
                    for row in failed
                )
            )


if __name__ == "__main__":
    unittest.main()
