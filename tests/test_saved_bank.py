"""Authored full-record fixtures exercise bank integrity without loading weights."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_bank
from scripts.check_replay import sha
from scripts.check_structure import digest

ROOT = Path(__file__).resolve().parents[1]


class FixtureTokenizer:
    eos_token_id = 99
    is_fast = True

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages, ensure_ascii=False, sort_keys=True) + "<assistant>"

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, tokens, *, skip_special_tokens, **kwargs):
        assert tokens == [99]
        return "UNAVAILABLE" if skip_special_tokens else "UNAVAILABLE<eos>"


class SavedBankTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.bank = Path(self.temporary.name)
        self.tokenizer = FixtureTokenizer()
        self.structure = ROOT / "inputs"
        references = json.loads((self.structure / "input-references.json").read_text())
        keys = {row["input_sha256"] for row in references if row["split"] == "dev"}
        declared = sorted(
            {
                row["input_sha256"]
                for row in references
                if row["split"] == "dev" and row["arm"] == "declared"
            }
        )
        inputs = [
            row
            for row in json.loads(
                (self.structure / "generation-inputs.json").read_text()
            )
            if row["input_sha256"] in keys
        ]
        config = inputs[0]["model_config"]
        artifact = json.loads((ROOT / "analysis/model-artifact.json").read_text())
        identity = {
            "provenance": "actual-native-model-attempt",
            "model": artifact["model"],
            "revision": artifact["revision"],
            "files": artifact["files"],
            "artifact_sha256": digest(artifact),
            "model_config_sha256": digest(config),
            "device": "mps",
            "dtype": "float32",
            "attention": "eager",
            "cpu_threads": 1,
            "runtime_versions": config["runtime_versions"],
            "torch": config["runtime_versions"]["torch"],
            "transformers": config["runtime_versions"]["transformers"],
            "tokenizer_class": "FixtureTokenizer",
            "tokenizer_is_fast": True,
            "generation_config": {
                "do_sample": False,
                "use_cache": True,
                "max_new_tokens": 256,
                "num_beams": 1,
                "eos_token_id": [99],
                "pad_token_id": 99,
            },
        }
        records, adapters, totals = [], [], Counter()
        for supplied in inputs:
            key = supplied["input_sha256"]
            prefix = self.tokenizer.apply_chat_template(supplied["messages"])
            prompt_ids = self.tokenizer.encode(prefix)
            record = {
                "status": "complete",
                "kind": "answer_generation",
                "input_sha256": key,
                "model_config_sha256": digest(config),
                "model_identity_sha256": digest(identity),
                "messages": supplied["messages"],
                "rendered_prefix": prefix,
                "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
                "prompt_token_ids": prompt_ids,
                "prompt_tokens": len(prompt_ids),
                "generated_token_ids": [99],
                "generated_tokens": 1,
                "raw_model_text": "UNAVAILABLE",
                "raw_model_text_with_special_tokens": "UNAVAILABLE<eos>",
                "eos_token_ids": [99],
                "stop_reason": "eos",
                "truncated": False,
                "answer_generation_attempts": 1,
                "answer_generation_calls": 1,
                "attribution_attempts": 0,
                "attribution_forwards": 0,
                "transformer_forward_calls": 1,
                "transformer_forward_input_tokens": len(prompt_ids),
                "shared_machine_seconds": 0.0,
                "nonfinite_next_token_logits": [],
                "forward_trace": [
                    {
                        "input_shape": [1, len(prompt_ids)],
                        "input_tokens": len(prompt_ids),
                        "inputs_embeds": False,
                        "past_key_values_present": False,
                    }
                ],
            }
            file, started = key + ".json", key + ".started.json"
            (self.bank / file).write_text(json.dumps(record))
            (self.bank / started).write_text(
                json.dumps({**record, "status": "started"})
            )
            records.append(
                {
                    "answer_input_sha256": key,
                    "file": file,
                    "sha256": sha(self.bank / file),
                    "started_file": started,
                    "started_sha256": sha(self.bank / started),
                    "status": "complete",
                }
            )
            adapters.append(
                {
                    "id": "native-answer:" + key,
                    "input_sha256": key,
                    "raw_model_text": "UNAVAILABLE",
                    "truncated": False,
                    "attribution": None,
                    "provenance": identity["provenance"],
                }
            )
            for field in check_bank.COST_FIELDS:
                totals[field] += record.get(field, 0)
        totals["logical_model_invocations"] = len(inputs)
        (self.bank / "adapters.json").write_text(json.dumps(adapters))
        self.manifest = {
            "status": "complete",
            "split": "dev",
            "freeze_sha256": "authored-fixture-only",
            "model_identity": identity,
            "answer_input_keys": [row["input_sha256"] for row in inputs],
            "potential_attribution_answer_keys": declared,
            "answer_records": records,
            "attribution_records": [],
            "attribution_skips": [
                {"answer_input_sha256": key, "reason": "answer_ineligible"}
                for key in declared
            ],
            "adapters": {
                "file": "adapters.json",
                "sha256": sha(self.bank / "adapters.json"),
                "records": len(inputs),
            },
            "cost": dict(totals),
            "record_status_counts": {"complete": len(inputs)},
            "fixture_scope": "Entirely authored refusal records; no model inference or empirical result",
        }
        self.save_manifest()

    def save_manifest(self):
        (self.bank / "manifest.json").write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.temporary.cleanup()

    def run_check(self):
        with (
            patch.object(check_bank, "frozen_inputs_match", return_value={}),
            patch.object(check_bank, "runtime_check", return_value={}),
        ):
            return check_bank.check(self.structure, self.bank, "dev", self.tokenizer)

    def test_full_authored_refusal_bank_validates_without_weights(self):
        report = self.run_check()
        self.assertEqual(report["answer_records_checked"], 112)
        self.assertEqual(report["attribution_skips_checked"], 48)
        self.assertEqual(report["format_valid_nontruncated_answers"], 112)

    def test_forged_token_cost_and_recorded_tokenizer_identity_are_rejected(self):
        self.manifest["cost"]["transformer_forward_input_tokens"] += 1
        self.save_manifest()
        with self.assertRaises(AssertionError):
            self.run_check()
        self.manifest["cost"]["transformer_forward_input_tokens"] -= 1
        self.manifest["model_identity"]["tokenizer_class"] = "WrongTokenizer"
        self.save_manifest()
        with self.assertRaises(AssertionError):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
