"""Post-run observation validation; original frozen checks and outputs stay intact."""

import argparse
from collections import Counter
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path

from scripts import check_bank as sealed
from scripts.check_replay import construct, load, sha
from scripts.check_structure import digest

ROOT = Path(__file__).resolve().parents[1]
COST_FIELDS = sealed.COST_FIELDS

# The record/prefix/cost checks below retain the sealed checker helpers.
prefix_check = sealed.prefix_check
referenced_record = sealed.referenced_record
attribution_check = sealed.attribution_check
frozen_inputs_match = sealed.frozen_inputs_match
runtime_check = sealed.runtime_check

SOURCE_SHA256 = {
    "transformers.generation.configuration_utils": "11bb4fbae3c4562442af2286be4a2c33910aefe268a9a340b6a9605a8585af4d",
    "transformers.generation.utils": "d8f22301fc9ba6ff469ba9d56fa908dc48eed557fa60358e382e4beedd3ff3bd",
}
ORIGINAL_CHECKER_SHA256 = (
    "dbe86132bb473a696d146ae64521f400a9c9485eae292f3aab62d596f91f5560"
)


def library_source_certificate():
    checked = {}
    for name, expected in SOURCE_SHA256.items():
        module = importlib.import_module(name)
        actual = sha(Path(module.__file__))
        assert actual == expected, "Generation implementation differs: " + name
        checked[name] = actual
    validate_source_hashes(checked)
    return checked


def validate_source_hashes(checked):
    assert checked == SOURCE_SHA256, "Generation source certificate differs"


def resolve_generation(requested, model_defaults):
    from transformers import GenerationConfig

    beam = requested["num_beams"]
    assert beam is None or (type(beam) is int and beam == 1)
    assert requested["do_sample"] is False and requested["use_cache"] is True
    assert (
        type(requested["max_new_tokens"]) is int and requested["max_new_tokens"] == 256
    )
    observed = GenerationConfig.from_dict(requested)
    resolved = deepcopy(observed)
    model = GenerationConfig.from_dict(model_defaults)
    resolved.update(**model.to_dict(), defaults_only=True, allow_custom_entries=True)
    resolved.update(**model._get_default_generation_params(), defaults_only=True)
    assert type(resolved.num_beams) is int and resolved.num_beams == 1
    assert (
        type(resolved.num_return_sequences) is int
        and resolved.num_return_sequences == 1
    )
    assert resolved.do_sample is False and resolved.use_cache is True
    assert resolved.get_generation_mode().value == "greedy_search"
    return resolved.to_dict()


def snapshot_certificate(snapshot, artifact):
    names = {row["file"] for row in artifact["files"]}
    assert len(names) == 6 and names == {
        "config.json",
        "merges.txt",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    }
    assert snapshot.is_dir() and {path.name for path in snapshot.iterdir()} == names
    assert not (snapshot / "generation_config.json").exists()
    checked = []
    for row in artifact["files"]:
        assert Path(row["file"]).name == row["file"]
        path = snapshot / row["file"]
        assert (
            path.is_file()
            and path.stat().st_size == row["bytes"]
            and sha(path) == row["sha256"]
        )
        checked.append(row)
    return {
        "files_checked": checked,
        "optional_generation_config_present": False,
        "post_run_limitation": "The optional generation_config.json absence was observed after the development run; its absence was not separately hashed before generation. The six supplied model/tokenizer files and original records remain bound to the original freeze.",
    }


def generation_certificate(identity, tokenizer, snapshot, artifact):
    from transformers import GenerationConfig

    sources = library_source_certificate()
    snapshot_proof = snapshot_certificate(snapshot, artifact)
    model_defaults = GenerationConfig.from_pretrained(
        snapshot,
        config_file_name="config.json",
        _from_model_config=True,
        local_files_only=True,
    ).to_dict()
    requested = identity["generation_config"]
    assert requested["eos_token_id"] == [tokenizer.eos_token_id]
    assert requested["pad_token_id"] == tokenizer.eos_token_id
    resolved = resolve_generation(requested, model_defaults)
    return {
        "kind": "post-run-decoding-default-resolution-v1",
        "source_sha256": sources,
        "requested_generation_config_sha256": digest(requested),
        "model_generation_defaults_sha256": digest(model_defaults),
        "effective_generation_config_sha256": digest(resolved),
        "effective_generation_config": resolved,
        "resolution_order": "explicit requested config, loaded frozen config.json defaults, Transformers global defaults",
        "effective_mode": "GREEDY_SEARCH",
        "effective_num_beams": 1,
        "effective_num_return_sequences": 1,
        **snapshot_proof,
    }


def single_sequence_trace(record, prompt_tokens):
    sealed.meter_check(record)
    for field in COST_FIELDS:
        if field != "shared_machine_seconds" and field in record:
            assert type(record[field]) is int and record[field] >= 0
    for index, call in enumerate(record["forward_trace"]):
        expected = [1, prompt_tokens] if index == 0 else [1, 1]
        assert call["input_shape"] == expected
        assert type(call["input_tokens"]) is int and call["input_tokens"] == expected[1]
        assert call["inputs_embeds"] is False
    assert type(record["transformer_forward_input_tokens"]) is int
    return record["transformer_forward_calls"] - record.get("generated_tokens", 0)


def original_failure_certificate(root, frozen_hash):
    path = root / "analysis/dev-original-validator-failure.json"
    failure = load(path)
    assert sha(root / "scripts/check_bank.py") == ORIGINAL_CHECKER_SHA256
    assert failure["original_frozen_checker_sha256"] == ORIGINAL_CHECKER_SHA256
    assert (
        failure["freeze_sha256"] == frozen_hash
        and type(failure["exit_code"]) is int
        and failure["exit_code"] == 1
    )
    assert failure["bank_manifest_sha256"] == sha(
        root / "results/bank/dev/manifest.json"
    )
    assert failure["failure"]["type"] == "AssertionError"
    assert failure["failure"]["observed"] == {"max_new_tokens": 256, "num_beams": None}
    return {
        "original_strict_validator_failed": True,
        "original_failure_receipt_sha256": sha(path),
        "original_frozen_checker_sha256": ORIGINAL_CHECKER_SHA256,
        "original_freeze_unchanged": True,
        "post_run_correction": True,
        "model_outputs_rerun_or_modified_by_this_check": False,
        "endpoint_analysis_performed_by_this_check": False,
    }


def legacy_cache_flag_summary(records):
    first, later = Counter(), Counter()
    for record in records:
        for index, call in enumerate(record["forward_trace"]):
            (first if index == 0 else later)[
                str(call["past_key_values_present"]).lower()
            ] += 1
    return {
        "first_forward_legacy_flag_counts": dict(first),
        "later_forward_legacy_flag_counts": dict(later),
        "meaning": "The frozen hook inspected the legacy past_key_values keyword. The bound installed API uses cache. These booleans are retained descriptive observations and do not prove cache presence or cache length.",
        "actual_cache_length_recorded": False,
    }


def answer_check(record, supplied, identity_hash, tokenizer):
    assert record["input_sha256"] == supplied["input_sha256"]
    assert record["model_config_sha256"] == digest(supplied["model_config"])
    assert record["model_identity_sha256"] == identity_hash
    _, prompt_ids = prefix_check(record, supplied["messages"], tokenizer)
    tail = record["generated_token_ids"]
    assert type(tail) is list and all(
        type(token) is int and token >= 0 for token in tail
    )
    assert record["generated_tokens"] == len(tail) <= 256
    assert record["answer_generation_attempts"] == 1
    assert type(record["answer_generation_calls"]) is int and record[
        "answer_generation_calls"
    ] in (0, 1)
    assert record["attribution_attempts"] == record["attribution_forwards"] == 0
    assert type(record["truncated"]) is bool
    if record.get("stop_reason") != "decode_error":
        assert record["raw_model_text"] == tokenizer.decode(
            tail, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        assert record["raw_model_text_with_special_tokens"] == tokenizer.decode(
            tail, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    if record["forward_trace"]:
        assert record["forward_trace"][0]["input_shape"] == [1, len(prompt_ids)]
    single_sequence_trace(record, len(prompt_ids))
    if record["status"] == "complete":
        assert record["answer_generation_calls"] == 1
        assert record["transformer_forward_calls"] >= 1
        assert record["eos_token_ids"] == [tokenizer.eos_token_id]
        reason = (
            "eos"
            if tail and tail[-1] == tokenizer.eos_token_id
            else "max_new_tokens"
            if len(tail) == 256
            else "unexpected_stop"
        )
        assert record["stop_reason"] == reason and record["truncated"] == (
            reason != "eos"
        )
        assert not any(token == tokenizer.eos_token_id for token in tail[:-1])
    else:
        assert record["truncated"] is True


def check(structure, bank, split, tokenizer, snapshot):
    manifest = load(bank / "manifest.json")
    assert manifest["status"] == "complete" and manifest["split"] == split
    root = Path(__file__).resolve().parents[1]
    frozen = frozen_inputs_match(root, manifest["freeze_sha256"])
    assert len(frozen["files"]) == 40
    correction = original_failure_certificate(root, manifest["freeze_sha256"])
    supplied_rows = load(structure / "generation-inputs.json")
    references = [
        row
        for row in load(structure / "input-references.json")
        if row["split"] == split
    ]
    expected_keys = {row["input_sha256"] for row in references}
    inputs = {
        row["input_sha256"]: row
        for row in supplied_rows
        if row["input_sha256"] in expected_keys
    }
    assert manifest["answer_input_keys"] == [
        row["input_sha256"]
        for row in supplied_rows
        if row["input_sha256"] in expected_keys
    ]
    potential = sorted(
        {row["input_sha256"] for row in references if row["arm"] == "declared"}
    )
    assert manifest["potential_attribution_answer_keys"] == potential
    identity = manifest["model_identity"]
    assert identity["provenance"] == "actual-native-model-attempt"
    assert (
        identity["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
        and identity["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
    )
    assert (
        identity["dtype"] == "float32"
        and identity["device"] == "mps"
        and identity["attention"] == "eager"
    )
    assert identity["cpu_threads"] == 1
    artifact = load(root / "analysis/model-artifact.json")
    assert identity["files"] == artifact["files"] and identity[
        "artifact_sha256"
    ] == digest(artifact)
    config = next(iter(inputs.values()))["model_config"]
    runtime_check(config)
    assert identity["runtime_versions"] == config["runtime_versions"]
    assert identity["tokenizer_class"] == type(tokenizer).__name__
    assert (
        type(identity["tokenizer_is_fast"]) is bool
        and identity["tokenizer_is_fast"] == tokenizer.is_fast
    )
    assert identity["torch"] == config["runtime_versions"]["torch"]
    assert identity["transformers"] == config["runtime_versions"]["transformers"]
    assert identity["model_config_sha256"] == digest(config)
    decoding = generation_certificate(identity, tokenizer, snapshot, artifact)
    identity_hash = digest(identity)
    adapters = load(bank / "adapters.json")
    assert manifest["adapters"] == {
        "file": "adapters.json",
        "sha256": sha(bank / "adapters.json"),
        "records": len(inputs),
    }
    lookup = {row["input_sha256"]: row for row in adapters}
    assert (
        len(lookup) == len(adapters) == len(expected_keys)
        and set(lookup) == expected_keys
    )
    answers = {}
    for item in manifest["answer_records"]:
        key = item["answer_input_sha256"]
        assert key in inputs and key not in answers
        record = referenced_record(bank, item, "answer_generation")
        answer_check(record, inputs[key], identity_hash, tokenizer)
        answers[key] = record
    assert set(answers) == expected_keys
    attrs, skipped = {}, {}
    for item in manifest["attribution_records"]:
        key = item["answer_input_sha256"]
        assert key in potential and key not in attrs
        record = referenced_record(bank, item, "attribution_forward")
        assert item["input_sha256"] == record["input_sha256"]
        attribution_check(record, inputs[key], answers[key], identity_hash, tokenizer)
        single_sequence_trace(record, record["prompt_tokens"])
        attrs[key] = record
    for row in manifest["attribution_skips"]:
        assert row["answer_input_sha256"] not in skipped
        skipped[row["answer_input_sha256"]] = row["reason"]
    assert not set(attrs) & set(skipped) and set(attrs) | set(skipped) == set(potential)
    format_count = 0
    for key, answer in answers.items():
        adapter = {
            "id": "native-answer:" + key,
            "input_sha256": key,
            "raw_model_text": answer["raw_model_text"],
            "truncated": answer["truncated"],
            "attribution": attrs[key]["compact_record"] if key in attrs else None,
            "provenance": identity["provenance"],
        }
        assert lookup[key] == adapter
        _, valid, eligible, _, status = construct(
            "whole-context", inputs[key], inputs[key]["model_config"], adapter
        )
        format_count += valid and not adapter["truncated"]
        if key in potential:
            if eligible:
                assert key in attrs
            else:
                assert key in skipped and skipped[key] == status
    all_records = list(answers.values()) + list(attrs.values())
    cost = {
        key: sum(record.get(key, 0) for record in all_records) for key in COST_FIELDS
    }
    cost["logical_model_invocations"] = (
        cost["answer_generation_calls"] + cost["attribution_forwards"]
    )
    for key, value in cost.items():
        actual = manifest["cost"][key]
        assert (
            type(actual) is type(value)
            and math.isfinite(actual)
            and math.isclose(actual, value, abs_tol=1e-9, rel_tol=1e-12)
        )
    assert set(manifest["cost"]) == set(cost)
    assert manifest["record_status_counts"] == dict(
        Counter(record["status"] for record in all_records)
    )
    return {
        "passed": True,
        "split": split,
        "freeze_sha256": manifest["freeze_sha256"],
        "bank_manifest_sha256": sha(bank / "manifest.json"),
        "answer_records_checked": len(answers),
        "attribution_records_checked": len(attrs),
        "attribution_skips_checked": len(skipped),
        "format_valid_nontruncated_answers": int(format_count),
        "attribution_failed_records": sum(
            row["status"] == "failed" for row in attrs.values()
        ),
        "cost_recounted": cost,
        "post_run_correction": correction,
        "decoding_observation_certificate": decoding,
        "legacy_cache_flag_observations": legacy_cache_flag_summary(answers.values()),
        "first_addon_failure_receipt_sha256": sha(
            root / "analysis/dev-addon-observation-failure-v1.json"
        ),
        "second_addon_failure_receipt_sha256": sha(
            root / "analysis/dev-addon-observation-failure-v2.json"
        ),
        "answer_forward_minus_generated_token_counts": dict(
            sorted(
                Counter(
                    str(row["transformer_forward_calls"] - row["generated_tokens"])
                    for row in answers.values()
                ).items()
            )
        ),
        "addon_sha256": {
            name: sha(root / name)
            for name in (
                "scripts/check_bank_observations.py",
                "tests/test_bank_observations.py",
                "AMENDMENTS.md",
            )
        },
        "scope": "Every saved full/started record, prompt/hash/token decode, finite candidate selection and cost recount. No model replay; fixed native recheck is separate.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = load(args.bank / "manifest.json")
    frozen_inputs_match(ROOT, manifest["freeze_sha256"])
    runtime_check(load(args.structure / "generation-inputs.json")[0]["model_config"])
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    artifact = load(ROOT / "analysis/model-artifact.json")
    snapshot = Path(
        hf_hub_download(
            artifact["model"],
            "config.json",
            revision=artifact["revision"],
            local_files_only=True,
        )
    ).parent
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
    )
    report = check(args.structure, args.bank, args.split, tokenizer, snapshot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
