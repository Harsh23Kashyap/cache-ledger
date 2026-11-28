"""Authored callback/receipt tests; never import or execute a model."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import recheck_native


def cost(calls, tokens):
    return {
        "transformer_forward_calls": calls,
        "transformer_forward_input_tokens": tokens,
        "shared_machine_seconds": 0.1,
        "nonfinite_next_token_logits": [],
    }


class FixedCaseTests(unittest.TestCase):
    def setUp(self):
        self.original = {"status": "complete", "generated_token_ids": [11, 99]}
        self.attr = {"status": "complete"}
        self.events = []

    def answer(self, row):
        self.events.append("answer")
        row.update(
            answer_generation_calls=1,
            answer_cost=cost(2, 25),
            generated_token_ids=[11, 99],
            generated_tokens_equal=True,
        )

    def attribution(self, row):
        self.events.append("attribution")
        row.update(
            attribution_forwards=1,
            attribution_cost=cost(1, 30),
            logits_within_tolerance=True,
            selected_label_equal=True,
        )

    def test_new_answer_failure_does_not_skip_original_attribution_and_keeps_partial_cost(
        self,
    ):
        def fail(row):
            self.events.append("answer")
            row["answer_generation_calls"] = 1
            error = RuntimeError("Authored decoder failure")
            error.validation_cost = cost(3, 26)
            error.partial_generated_token_ids = [11]
            raise error

        saved = []
        row = recheck_native.validate_case(
            "fixture",
            self.original,
            self.attr,
            None,
            fail,
            self.attribution,
            lambda key, stage, value: saved.append(
                (stage, json.loads(json.dumps(value)))
            ),
        )
        self.assertEqual(self.events, ["answer", "attribution"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["answer_cost"], cost(3, 26))
        self.assertEqual(row["attribution_cost"], cost(1, 30))
        self.assertEqual(row["captured_generated_token_ids"], [11])
        self.assertEqual(row["attribution_validation_attempts"], 1)
        self.assertEqual([stage for stage, _ in saved], ["started", "finished"])
        self.assertEqual(saved[0][1]["answer_generation_calls"], 0)

    def test_two_phase_failures_keep_separate_errors_and_native_costs(self):
        def fail_answer(row):
            row["answer_generation_calls"] = 1
            error = RuntimeError("Authored answer failure")
            error.validation_cost = cost(2, 25)
            raise error

        def fail_attr(row):
            row["attribution_forwards"] = 1
            error = ValueError("Authored nonfinite attribution")
            error.validation_cost = {
                **cost(1, 30),
                "nonfinite_next_token_logits": [{"count": 1}],
            }
            raise error

        row = recheck_native.validate_case(
            "fixture", self.original, self.attr, None, fail_answer, fail_attr
        )
        self.assertEqual(
            [error["phase"] for error in row["errors"]], ["answer", "attribution"]
        )
        self.assertEqual(row["answer_cost"]["transformer_forward_calls"], 2)
        self.assertEqual(row["attribution_cost"]["transformer_forward_calls"], 1)
        self.assertEqual(row["attribution_forwards"], 1)

    def test_original_failure_or_changed_tokens_never_turns_into_replacement_success(
        self,
    ):
        original = {**self.original, "status": "failed"}
        row = recheck_native.validate_case(
            "fixture",
            original,
            None,
            "generation_truncated",
            self.answer,
            self.attribution,
        )
        self.assertEqual(self.events, ["answer"])
        self.assertFalse(row["passed"])
        self.events.clear()

        def changed(row):
            self.answer(row)
            row["generated_tokens_equal"] = False

        row = recheck_native.validate_case(
            "fixture", self.original, self.attr, None, changed, self.attribution
        )
        self.assertEqual(self.events, ["answer", "attribution"])
        self.assertFalse(row["passed"])
        self.events.clear()
        row = recheck_native.validate_case(
            "fixture",
            self.original,
            {"status": "failed"},
            None,
            self.answer,
            self.attribution,
        )
        self.assertEqual(self.events, ["answer", "attribution"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["errors"][0]["phase"], "attribution")

    def test_attribution_preparation_failure_is_attempted_with_zero_forwards(self):
        def boundary(row):
            raise ValueError("Authored full-prefix boundary failure")

        row = recheck_native.validate_case(
            "fixture", self.original, self.attr, None, self.answer, boundary
        )
        self.assertFalse(row["passed"])
        self.assertEqual(row["attribution_validation_attempts"], 1)
        self.assertEqual(row["attribution_forwards"], 0)
        self.assertEqual(row["attribution_cost"]["transformer_forward_calls"], 0)
        self.assertEqual(row["answer_cost"], cost(2, 25))

    def test_complete_original_eligible_pair_passes_without_changing_order(self):
        row = recheck_native.validate_case(
            "fixture", self.original, self.attr, None, self.answer, self.attribution
        )
        self.assertTrue(row["passed"])
        self.assertEqual(self.events, ["answer", "attribution"])
        self.assertEqual(row["errors"], [])


class ReceiptAndArtifactTests(unittest.TestCase):
    def test_inputs_changed_after_receipt_are_rejected_before_native_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            structure, bank = root / "structure", root / "bank"
            structure.mkdir()
            bank.mkdir()
            (bank / "manifest.json").write_text(json.dumps({"freeze_sha256": "f" * 64}))
            plan = structure / "native-recheck-plan.json"
            plan.write_text(
                '{"scope":"authored original","answer_input_keys_by_split":{"dev":["a","b"]}}'
            )
            artifact = root / "artifact.json"
            artifact.write_text("{}")
            binding = recheck_native.receipt_context(structure, bank, "dev", artifact)
            plan.write_text(
                '{"scope":"authored changed","answer_input_keys_by_split":{"dev":["a","b"]}}'
            )
            with self.assertRaises(AssertionError):
                recheck_native.run(
                    structure, bank, "dev", artifact, receipt_binding=binding
                )

    def test_only_the_canonical_frozen_artifact_manifest_is_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            canonical = root / "analysis/model-artifact.json"
            canonical.parent.mkdir()
            canonical.write_text('{"scope":"authored artifact fixture; no model"}\n')
            frozen = {
                "files": {"analysis/model-artifact.json": recheck_native.sha(canonical)}
            }
            self.assertEqual(
                recheck_native.bind_artifact(root, frozen, canonical)["scope"],
                "authored artifact fixture; no model",
            )
            other = root / "unfrozen-artifact.json"
            other.write_bytes(canonical.read_bytes())
            with self.assertRaises(AssertionError):
                recheck_native.bind_artifact(root, frozen, other)
            canonical.write_text('{"files":[]}\n')
            with self.assertRaises(AssertionError):
                recheck_native.bind_artifact(root, frozen, canonical)

    def test_success_and_setup_failure_both_bind_the_immutable_started_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            structure, bank = root / "structure", root / "bank"
            structure.mkdir()
            bank.mkdir()
            (bank / "manifest.json").write_text(
                json.dumps({"freeze_sha256": "f" * 64, "scope": "authored fixture"})
            )
            (structure / "native-recheck-plan.json").write_text(
                '{"scope":"authored plan; no cases","answer_input_keys_by_split":{"dev":["a","b"]}}'
            )
            artifact = root / "artifact.json"
            artifact.write_text('{"scope":"authored model manifest"}')
            for success in [True, False]:
                out = root / ("success.json" if success else "setup-failure.json")
                argv = [
                    "recheck_native",
                    "--structure",
                    str(structure),
                    "--bank",
                    str(bank),
                    "--split",
                    "dev",
                    "--artifact",
                    str(artifact),
                    "--out",
                    str(out),
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(recheck_native, "run") as runner,
                    redirect_stdout(io.StringIO()),
                ):
                    if success:
                        runner.return_value = {
                            "passed": True,
                            "records": [],
                            "scope": "authored callback only, not model inference",
                        }
                        recheck_native.main()
                    else:
                        runner.side_effect = RuntimeError(
                            "Authored model setup failure"
                        )
                        with self.assertRaises(SystemExit) as exit_code:
                            recheck_native.main()
                        self.assertEqual(exit_code.exception.code, 1)
                report = json.loads(out.read_text())
                started = out.with_suffix(".started.json")
                receipt = json.loads(started.read_text())
                for key in [
                    "split",
                    "freeze_sha256",
                    "bank_manifest_sha256",
                    "native_recheck_plan_sha256",
                    "artifact_manifest_sha256",
                ]:
                    self.assertEqual(report[key], receipt[key])
                self.assertEqual(
                    report["started_receipt_sha256"], recheck_native.sha(started)
                )
                self.assertEqual(report["records"], [])
                self.assertEqual(report["attempt_receipts"], [])
                self.assertEqual(report["passed"], success)


if __name__ == "__main__":
    unittest.main()
