"""Authored mocks only: no model, tokenizer, corpus answer or GPU is run."""

import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from scripts.generate_bank import (
    ForwardMeter,
    atomic_json,
    materialize,
    phase_inputs,
    read,
    sha,
    verify_freeze,
    verify_reserved_gate,
    verify_runtime,
)
from src.attribution import digest


class AuthoredBackend:
    loads = 0
    fail_load = False
    refuse = False
    fail_attribution = False

    def __init__(self, config, artifact):
        self.config = config

    def load(self):
        type(self).loads += 1
        if self.fail_load:
            raise ValueError("authored setup failure; no case was attempted")
        return {"provenance": "authored-mock-no-model"}

    def answer(self, row, save):
        result = {
            "status": "started",
            "input_sha256": row["input_sha256"],
            "raw_model_text": "UNAVAILABLE" if self.refuse else "AUTHORED_CORAL",
            "truncated": False,
            "answer_generation_attempts": 1,
            "answer_generation_calls": 1,
            "attribution_attempts": 0,
            "attribution_forwards": 0,
            "transformer_forward_calls": 3,
            "transformer_forward_input_tokens": 12,
            "prompt_tokens": 10,
            "generated_tokens": 3,
            "shared_machine_seconds": 0.1,
        }
        save(result)
        result["status"] = "complete"
        save(result)
        return result

    def attribution(self, plan, key, save):
        compact = (
            {
                "input_sha256": plan["input_sha256"],
                "error": {"type": "ValueError", "message": "authored boundary failure"},
            }
            if self.fail_attribution
            else {
                "input_sha256": plan["input_sha256"],
                "logits": {
                    row["label"]: int(row["mask"] == 1) for row in plan["choices"]
                },
            }
        )
        result = {
            "status": "started",
            "compact_record": compact,
            "answer_generation_attempts": 0,
            "answer_generation_calls": 0,
            "attribution_attempts": 1,
            "attribution_forwards": 0 if self.fail_attribution else 1,
            "transformer_forward_calls": 0 if self.fail_attribution else 1,
            "transformer_forward_input_tokens": 0 if self.fail_attribution else 20,
            "prompt_tokens": 20,
            "generated_tokens": 0,
            "shared_machine_seconds": 0.05,
        }
        save(result)
        result["status"] = "failed" if self.fail_attribution else "complete"
        save(result)
        return result


class BankTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / "data"
        self.folder.mkdir()
        self.output = self.root / "results/bank"
        self.freeze = self.root / "freeze.json"
        self.artifact = self.root / "artifact.json"
        self.choice = self.root / "results/control-choice.json"
        self.validation = self.root / "results/dev-validation.json"
        config = {"scope": "authored mock configuration, no real model"}
        inputs = []
        refs = []
        for split in ["dev", "reserved"]:
            messages = [
                {"role": "system", "content": "Authored test"},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": split,
                            "currently_allowed_source_ids": ["f1"],
                            "context": [{"id": "f1", "text": "Authored colour: coral"}],
                        }
                    ),
                },
            ]
            body = {"messages": messages, "model_config": config}
            identity = digest(body)
            inputs.append(
                {
                    **body,
                    "input_sha256": identity,
                    "context_ids": ["f1"],
                    "allowed_ids": ["f1"],
                }
            )
            refs.append({"split": split, "arm": "declared", "input_sha256": identity})
        self.write(self.folder / "generation-inputs.json", inputs)
        self.write(self.folder / "input-references.json", refs)
        self.write(
            self.folder / "attribution-answer-keys.json",
            {row["split"]: [row["input_sha256"]] for row in refs},
        )
        for name in ["worlds", "counts", "bootstrap-plan", "native-recheck-plan"]:
            self.write(
                self.folder / (name + ".json"),
                {"scope": "authored test placeholder, not a study manifest"},
            )
        self.write(self.artifact, {"scope": "authored backend; no model files loaded"})
        for name in [
            "scripts/generate_bank.py",
            "src/attribution.py",
            "src/cache_boundary.py",
        ]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Authored frozen-gate fixture\n")
        files = {
            path.relative_to(self.root).as_posix(): sha(path)
            for path in self.root.rglob("*")
            if path.is_file()
        }
        self.write(
            self.freeze, {"before_any_corpus_model_outputs": True, "files": files}
        )
        self.frozen_hash = sha(self.freeze)
        AuthoredBackend.loads = 0
        AuthoredBackend.fail_load = AuthoredBackend.refuse = (
            AuthoredBackend.fail_attribution
        ) = False

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + "\n")

    def run_bank(self, split):
        return materialize(
            self.root,
            self.folder,
            self.output,
            split,
            self.freeze,
            self.frozen_hash,
            self.artifact,
            self.choice,
            self.validation,
            backend_factory=AuthoredBackend,
        )

    def commit_gate(self):
        manifest = self.output / "dev/manifest.json"
        self.write(
            self.validation,
            {
                "passed": True,
                "split": "dev",
                "freeze_sha256": self.frozen_hash,
                "bank_manifest_sha256": sha(manifest),
            },
        )
        self.write(
            self.choice,
            {
                "selected": "whole-context",
                "freeze_sha256": self.frozen_hash,
                "development_bank_manifest_sha256": sha(manifest),
                "development_validation_sha256": sha(self.validation),
            },
        )
        for args in [
            ["init", "-q"],
            ["config", "user.name", "Authored Gate Test"],
            ["config", "user.email", "authored-test@example.invalid"],
            ["add", "."],
            ["commit", "-qm", "Authored gate fixture"],
        ]:
            subprocess.run(
                ["git", *args], cwd=self.root, check=True, capture_output=True
            )

    def test_dev_only_shared_answer_and_exact_adapter_projection(self):
        result = self.run_bank("dev")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["cost"]["answer_generation_calls"], 1)
        self.assertEqual(result["cost"]["attribution_forwards"], 1)
        self.assertEqual(result["cost"]["logical_model_invocations"], 2)
        self.assertEqual(result["cost"]["transformer_forward_calls"], 4)
        adapters = read(self.output / "dev/adapters.json")
        self.assertEqual(len(adapters), 1)
        self.assertEqual(
            set(adapters[0]),
            {
                "id",
                "input_sha256",
                "raw_model_text",
                "truncated",
                "attribution",
                "provenance",
            },
        )
        self.assertEqual(adapters[0]["provenance"], "authored-mock-no-model")
        self.assertEqual(
            result["adapters"]["sha256"], sha(self.output / "dev/adapters.json")
        )
        self.assertFalse((self.output / "reserved").exists())
        for entry in result["answer_records"] + result["attribution_records"]:
            self.assertEqual(
                read(self.output / "dev" / entry["started_file"])["status"], "started"
            )
            self.assertEqual(
                entry["started_sha256"],
                sha(self.output / "dev" / entry["started_file"]),
            )
        with self.assertRaises(FileExistsError):
            self.run_bank("dev")
        self.assertEqual(AuthoredBackend.loads, 1)

    def test_reserved_refuses_uncommitted_gate_before_load_or_directory(self):
        self.run_bank("dev")
        with self.assertRaises((FileNotFoundError, subprocess.CalledProcessError)):
            self.run_bank("reserved")
        self.assertEqual(AuthoredBackend.loads, 1)
        self.assertFalse((self.output / "reserved").exists())
        self.commit_gate()
        result = self.run_bank("reserved")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(AuthoredBackend.loads, 2)
        self.assertEqual(len(read(self.output / "reserved/adapters.json")), 1)

    def test_changed_committed_control_and_forged_validation_hash_rejected(self):
        self.run_bank("dev")
        self.commit_gate()
        changed = read(self.choice)
        changed["selected"] = "minimal-context"
        self.write(self.choice, changed)
        with self.assertRaises(ValueError):
            verify_reserved_gate(
                self.root,
                self.frozen_hash,
                self.choice,
                self.validation,
                self.output / "dev/manifest.json",
            )
        subprocess.run(
            ["git", "add", "."], cwd=self.root, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "-qm", "Authored changed gate"],
            cwd=self.root,
            check=True,
            capture_output=True,
        )
        changed["development_validation_sha256"] = "0" * 64
        self.write(self.choice, changed)
        subprocess.run(
            ["git", "add", "."], cwd=self.root, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "-qm", "Authored forged hash"],
            cwd=self.root,
            check=True,
            capture_output=True,
        )
        with self.assertRaises(ValueError):
            verify_reserved_gate(
                self.root,
                self.frozen_hash,
                self.choice,
                self.validation,
                self.output / "dev/manifest.json",
            )

    def test_validated_development_adapter_full_and_started_file_drift_blocks_gate(
        self,
    ):
        result = self.run_bank("dev")
        self.commit_gate()
        refs = [result["adapters"]["file"]]
        for row in result["answer_records"] + result["attribution_records"]:
            refs += [row["file"], row["started_file"]]
        for name in refs:
            path = self.output / "dev" / name
            old = path.read_bytes()
            path.write_bytes(old + b"\n")
            with self.subTest(file=name), self.assertRaises(ValueError):
                verify_reserved_gate(
                    self.root,
                    self.frozen_hash,
                    self.choice,
                    self.validation,
                    self.output / "dev/manifest.json",
                )
            path.write_bytes(old)

    def test_runtime_versions_are_an_exact_preload_gate(self):
        expected = {
            "python": "authored-python",
            "torch": "authored-torch",
            "transformers": "authored-transformers",
            "tokenizers": "authored-tokenizers",
        }
        self.assertEqual(
            verify_runtime({"runtime_versions": expected}, observed=expected), expected
        )
        for actual in [
            {**expected, "tokenizers": "other"},
            {**expected, "python": "other"},
            {**expected, "torch": "other"},
        ]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                verify_runtime({"runtime_versions": expected}, observed=actual)
        with self.assertRaises(ValueError):
            verify_runtime({}, observed=expected)

    def test_freeze_tampering_fails_before_model_load(self):
        (self.folder / "worlds.json").write_text("{}\n")
        with self.assertRaises(ValueError):
            self.run_bank("dev")
        self.assertEqual(AuthoredBackend.loads, 0)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            verify_freeze(self.root, self.freeze, "0" * 64, [])

    def test_load_failure_is_not_a_completed_or_fabricated_bank(self):
        AuthoredBackend.fail_load = True
        with self.assertRaises(ValueError):
            self.run_bank("dev")
        result = read(self.output / "dev/manifest.json")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["answer_records"], [])
        self.assertFalse((self.output / "dev/adapters.json").exists())

    def test_refused_answer_skips_attribution_but_retains_all_answer_records(self):
        AuthoredBackend.refuse = True
        result = self.run_bank("dev")
        self.assertEqual(len(result["answer_records"]), 1)
        self.assertEqual(len(result["attribution_skips"]), 1)
        self.assertEqual(result["cost"]["attribution_attempts"], 0)
        self.assertIsNone(read(self.output / "dev/adapters.json")[0]["attribution"])

    def test_recorded_boundary_failure_has_an_attempt_without_a_forward(self):
        AuthoredBackend.fail_attribution = True
        result = self.run_bank("dev")
        self.assertEqual(result["cost"]["attribution_attempts"], 1)
        self.assertEqual(result["cost"]["attribution_forwards"], 0)
        self.assertEqual(result["record_status_counts"], {"complete": 1, "failed": 1})
        self.assertIn(
            "error", read(self.output / "dev/adapters.json")[0]["attribution"]
        )

    def test_duplicate_hash_or_overlapping_split_fails(self):
        inputs = read(self.folder / "generation-inputs.json")
        self.write(self.folder / "generation-inputs.json", inputs + inputs[:1])
        with self.assertRaises(ValueError):
            phase_inputs(self.folder, "dev")
        self.write(self.folder / "generation-inputs.json", inputs)
        refs = read(self.folder / "input-references.json")
        refs.append({**refs[0], "split": "reserved"})
        self.write(self.folder / "input-references.json", refs)
        with self.assertRaises(ValueError):
            phase_inputs(self.folder, "dev")

    def test_initial_attempt_is_exclusive_and_invalid_unicode_is_retained(self):
        path = self.root / "authored-attempt.json"
        atomic_json(path, {"raw_model_text": "\ud800"}, initial=True)
        self.assertEqual(read(path)["raw_model_text"], "\ud800")
        with self.assertRaises(FileExistsError):
            atomic_json(path, {"raw_model_text": "replacement"}, initial=True)


class FakeHooks:
    def register_forward_pre_hook(self, callback, **kwargs):
        self.before = callback
        return SimpleNamespace(remove=lambda: setattr(self, "before", None))

    def register_forward_hook(self, callback, **kwargs):
        self.after = callback
        return SimpleNamespace(remove=lambda: setattr(self, "after", None))


class ForwardMeterTests(unittest.TestCase):
    def test_cached_decoder_counts_actual_tokens_instead_of_full_prefix_each_step(self):
        model = FakeHooks()
        meter = ForwardMeter(model, lambda output: None)
        with meter:
            for length, cached in [(11, False), (1, True), (1, True)]:
                kwargs = {
                    "input_ids": SimpleNamespace(shape=(1, length)),
                    "past_key_values": object() if cached else None,
                }
                model.before(model, (), kwargs)
                model.after(model, (), kwargs, None)
        self.assertEqual(meter.report()["transformer_forward_calls"], 3)
        self.assertEqual(meter.report()["transformer_forward_input_tokens"], 13)
        self.assertIsNone(model.before)
        self.assertIsNone(model.after)

    def test_embedding_tokens_and_nonfinite_attempt_retained(self):
        model = FakeHooks()
        meter = ForwardMeter(
            model, lambda output: {"count": 1, "first32_values": ["nan"]}
        )
        with self.assertRaises(ValueError), meter:
            kwargs = {"inputs_embeds": SimpleNamespace(shape=(1, 3, 8))}
            model.before(model, (), kwargs)
            model.after(model, (), kwargs, None)
        self.assertEqual(meter.report()["transformer_forward_input_tokens"], 3)
        self.assertEqual(len(meter.report()["nonfinite_next_token_logits"]), 1)
        self.assertIsNone(model.after)


if __name__ == "__main__":
    unittest.main()
