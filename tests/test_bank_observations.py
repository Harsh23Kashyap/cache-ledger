"""Authored observation/corruption fixtures; no model or study bank is loaded."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts import check_bank_observations as observed
from scripts.check_structure import digest


class FixtureTokenizer:
    eos_token_id = 99

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages, sort_keys=True) + "<assistant>"

    def encode(self, text, **kwargs):
        return [ord(character) for character in text]

    def decode(self, tokens, *, skip_special_tokens, **kwargs):
        assert tokens == [99]
        return "authored" if skip_special_tokens else "authored<eos>"


def requested_config(beam=None):
    return {
        "do_sample": False,
        "use_cache": True,
        "max_new_tokens": 256,
        "num_beams": beam,
        "eos_token_id": [99],
        "pad_token_id": 99,
    }


def authored_answer(extra_calls=1):
    tokenizer = FixtureTokenizer()
    messages = [
        {"role": "system", "content": "Authored fixture only"},
        {"role": "user", "content": "Give the fixture answer"},
    ]
    supplied = {
        "input_sha256": "authored-input",
        "messages": messages,
        "model_config": {"scope": "authored no-model fixture"},
    }
    prefix = tokenizer.apply_chat_template(messages)
    ids = tokenizer.encode(prefix)
    trace = [
        {
            "input_shape": [1, len(ids)],
            "input_tokens": len(ids),
            "inputs_embeds": False,
            "past_key_values_present": False,
        }
    ]
    trace += [
        {
            "input_shape": [1, 1],
            "input_tokens": 1,
            "inputs_embeds": False,
            "past_key_values_present": True,
        }
        for _ in range(extra_calls)
    ]
    record = {
        "status": "complete",
        "kind": "answer_generation",
        "input_sha256": supplied["input_sha256"],
        "model_config_sha256": digest(supplied["model_config"]),
        "model_identity_sha256": "authored-identity",
        "messages": messages,
        "rendered_prefix": prefix,
        "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
        "prompt_token_ids": ids,
        "prompt_tokens": len(ids),
        "generated_token_ids": [99],
        "generated_tokens": 1,
        "raw_model_text": "authored",
        "raw_model_text_with_special_tokens": "authored<eos>",
        "eos_token_ids": [99],
        "stop_reason": "eos",
        "truncated": False,
        "answer_generation_attempts": 1,
        "answer_generation_calls": 1,
        "attribution_attempts": 0,
        "attribution_forwards": 0,
        "transformer_forward_calls": len(trace),
        "transformer_forward_input_tokens": sum(call["input_tokens"] for call in trace),
        "shared_machine_seconds": 0.125,
        "nonfinite_next_token_logits": [],
        "forward_trace": trace,
    }
    return record, supplied, tokenizer


class DefaultResolutionTests(unittest.TestCase):
    def test_none_and_explicit_one_resolve_to_one_sequence_greedy_without_model(self):
        for beam in [None, 1]:
            requested = requested_config(beam)
            before = deepcopy(requested)
            resolved = observed.resolve_generation(requested, {"eos_token_id": 99})
            self.assertEqual(resolved["num_beams"], 1)
            self.assertEqual(resolved["num_return_sequences"], 1)
            self.assertFalse(resolved["do_sample"])
            self.assertEqual(requested, before)

    def test_beam_sampling_multiple_sequences_and_non_greedy_modes_are_rejected(self):
        for field, value in [
            ("num_beams", 2),
            ("num_beams", True),
            ("num_beams", 1.0),
            ("do_sample", True),
            ("num_return_sequences", 2),
            ("use_cache", False),
            ("max_new_tokens", 128),
        ]:
            changed = requested_config()
            changed[field] = value
            with (
                self.subTest(field=field, value=value),
                self.assertRaises((AssertionError, ValueError)),
            ):
                observed.resolve_generation(changed, {})
        contrastive = {**requested_config(), "top_k": 5, "penalty_alpha": 0.5}
        with self.assertRaises((AssertionError, ValueError)):
            observed.resolve_generation(contrastive, {})
        with self.assertRaises(AssertionError):
            observed.resolve_generation(requested_config(), {"num_beams": 2})

    def test_actual_generation_sources_are_hash_bound_and_changed_certificate_fails(
        self,
    ):
        certificate = observed.library_source_certificate()
        self.assertEqual(certificate, observed.SOURCE_SHA256)
        changed = deepcopy(certificate)
        changed[next(iter(changed))] = "f" * 64
        with self.assertRaises(AssertionError):
            observed.validate_source_hashes(changed)


class TraceAndRecordTests(unittest.TestCase):
    def check_answer(self, record, supplied, tokenizer):
        return observed.answer_check(record, supplied, "authored-identity", tokenizer)

    def test_actual_extra_calls_are_preserved_without_a_tuned_token_formula(self):
        for extra in [0, 1, 2]:
            record, supplied, tokenizer = authored_answer(extra)
            original = deepcopy(record)
            self.check_answer(record, supplied, tokenizer)
            self.assertEqual(
                observed.single_sequence_trace(record, record["prompt_tokens"]), extra
            )
            self.assertEqual(record, original)
            self.assertEqual(
                record["transformer_forward_input_tokens"],
                record["prompt_tokens"] + extra,
            )

    def test_attribution_records_preserve_inapplicable_generated_token_field_absence(
        self,
    ):
        answer, _, _ = authored_answer(0)
        record = {
            key: deepcopy(answer[key])
            for key in [
                "status",
                "kind",
                "prompt_tokens",
                "answer_generation_attempts",
                "answer_generation_calls",
                "attribution_attempts",
                "attribution_forwards",
                "transformer_forward_calls",
                "transformer_forward_input_tokens",
                "shared_machine_seconds",
                "forward_trace",
                "nonfinite_next_token_logits",
            ]
        }
        record.update(
            kind="attribution_forward",
            answer_generation_attempts=0,
            answer_generation_calls=0,
            attribution_attempts=1,
            attribution_forwards=1,
        )
        original = deepcopy(record)
        self.assertNotIn("generated_tokens", record)
        self.assertEqual(
            observed.single_sequence_trace(record, record["prompt_tokens"]), 1
        )
        self.assertEqual(record, original)
        self.assertEqual(sum(row.get("generated_tokens", 0) for row in [record]), 0)
        for key, value in [
            ("attribution_attempts", True),
            ("transformer_forward_calls", 2),
            ("transformer_forward_input_tokens", record["prompt_tokens"] + 1),
        ]:
            changed = deepcopy(record)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                observed.single_sequence_trace(changed, changed["prompt_tokens"])

    def test_trace_cost_metadata_corruption_is_rejected_even_if_counts_are_rebalanced(
        self,
    ):
        record, supplied, tokenizer = authored_answer()
        for kind in [
            "calls",
            "total_tokens",
            "item_tokens",
            "beam_shape",
            "cached_shape",
            "flag_type",
            "embedding",
            "nan_seconds",
            "negative_seconds",
            "bool_counter",
        ]:
            changed = deepcopy(record)
            if kind == "calls":
                changed["transformer_forward_calls"] += 1
            elif kind == "total_tokens":
                changed["transformer_forward_input_tokens"] += 1
            elif kind == "item_tokens":
                changed["forward_trace"][1]["input_tokens"] += 1
            elif kind == "beam_shape":
                changed["forward_trace"][0]["input_shape"][0] = 2
                changed["forward_trace"][0]["input_tokens"] *= 2
                changed["transformer_forward_input_tokens"] += record["prompt_tokens"]
            elif kind == "cached_shape":
                changed["forward_trace"][1]["input_shape"] = [1, 2]
                changed["forward_trace"][1]["input_tokens"] = 2
                changed["transformer_forward_input_tokens"] += 1
            elif kind == "flag_type":
                changed["forward_trace"][1]["past_key_values_present"] = "false"
            elif kind == "embedding":
                changed["forward_trace"][1]["inputs_embeds"] = True
            elif kind == "nan_seconds":
                changed["shared_machine_seconds"] = float("nan")
            elif kind == "negative_seconds":
                changed["shared_machine_seconds"] = -0.1
            else:
                changed["answer_generation_attempts"] = True
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                self.check_answer(changed, supplied, tokenizer)

    def test_legacy_cache_flags_remain_descriptive_with_strict_boolean_types(self):
        record, supplied, tokenizer = authored_answer()
        for first in [False, True]:
            for later in [False, True]:
                changed = deepcopy(record)
                changed["forward_trace"][0]["past_key_values_present"] = first
                changed["forward_trace"][1]["past_key_values_present"] = later
                self.check_answer(changed, supplied, tokenizer)
                summary = observed.legacy_cache_flag_summary([changed])
                self.assertEqual(
                    summary["first_forward_legacy_flag_counts"], {str(first).lower(): 1}
                )
                self.assertEqual(
                    summary["later_forward_legacy_flag_counts"], {str(later).lower(): 1}
                )
                self.assertFalse(summary["actual_cache_length_recorded"])

    def test_prefix_decode_stop_identity_and_finite_checks_remain_enforced(self):
        record, supplied, tokenizer = authored_answer()
        for kind in [
            "prefix",
            "decode",
            "special_decode",
            "stop",
            "truncated",
            "identity",
            "nonfinite",
        ]:
            changed = deepcopy(record)
            if kind == "prefix":
                changed["prefix_sha256"] = "f" * 64
            elif kind == "decode":
                changed["raw_model_text"] = "forged"
            elif kind == "special_decode":
                changed["raw_model_text_with_special_tokens"] = "forged"
            elif kind == "stop":
                changed["stop_reason"] = "max_new_tokens"
            elif kind == "truncated":
                changed["truncated"] = True
            elif kind == "identity":
                changed["model_identity_sha256"] = "different"
            else:
                changed["nonfinite_next_token_logits"] = [{"count": 1}]
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                self.check_answer(changed, supplied, tokenizer)


class ArtifactCertificateTests(unittest.TestCase):
    def test_six_file_snapshot_proves_current_absence_and_rejects_extra_or_changed_bytes(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            rows = []
            for name in [
                "config.json",
                "merges.txt",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
            ]:
                path = snapshot / name
                path.write_bytes(("authored " + name).encode())
                rows.append(
                    {
                        "file": name,
                        "bytes": path.stat().st_size,
                        "sha256": observed.sha(path),
                    }
                )
            artifact = {"files": rows}
            proof = observed.snapshot_certificate(snapshot, artifact)
            self.assertFalse(proof["optional_generation_config_present"])
            self.assertIn("after the development run", proof["post_run_limitation"])
            extra = snapshot / "generation_config.json"
            extra.write_text('{"num_beams":2}')
            with self.assertRaises(AssertionError):
                observed.snapshot_certificate(snapshot, artifact)
            extra.unlink()
            (snapshot / "config.json").write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                observed.snapshot_certificate(snapshot, artifact)

    def test_original_failure_receipt_stays_bound_to_unchanged_strict_checker_and_dev_bank(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            (root / "analysis").mkdir()
            (root / "results/bank/dev").mkdir(parents=True)
            (root / "scripts/check_bank.py").write_bytes(
                (observed.ROOT / "scripts/check_bank.py").read_bytes()
            )
            manifest = root / "results/bank/dev/manifest.json"
            manifest.write_text('{"scope":"authored metadata fixture"}')
            receipt = {
                "exit_code": 1,
                "original_frozen_checker_sha256": observed.ORIGINAL_CHECKER_SHA256,
                "freeze_sha256": "authored-freeze",
                "bank_manifest_sha256": observed.sha(manifest),
                "failure": {
                    "type": "AssertionError",
                    "observed": {"max_new_tokens": 256, "num_beams": None},
                },
            }
            path = root / "analysis/dev-original-validator-failure.json"
            path.write_text(json.dumps(receipt))
            proof = observed.original_failure_certificate(root, "authored-freeze")
            self.assertTrue(proof["post_run_correction"])
            self.assertTrue(proof["original_strict_validator_failed"])
            self.assertFalse(proof["model_outputs_rerun_or_modified_by_this_check"])
            manifest.write_text('{"scope":"changed after validation"}')
            with self.assertRaises(AssertionError):
                observed.original_failure_certificate(root, "authored-freeze")


if __name__ == "__main__":
    unittest.main()
