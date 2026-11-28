"""Check saved native prompts, token records and costs without the bank producer."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform

from scripts.check_replay import attribution, construct, load, sha
from scripts.check_structure import canonical, digest

COST_FIELDS = (
    "answer_generation_attempts",
    "answer_generation_calls",
    "attribution_attempts",
    "attribution_forwards",
    "transformer_forward_calls",
    "transformer_forward_input_tokens",
    "prompt_tokens",
    "generated_tokens",
    "shared_machine_seconds",
)


def frozen_inputs_match(root, expected_hash):
    path = root / "results/freeze.json"
    assert sha(path) == expected_hash
    frozen = load(path)
    assert frozen["before_any_corpus_model_outputs"] is True
    for name, expected in frozen["files"].items():
        current = file_inside(root, name)
        assert not current.is_symlink() and sha(current) == expected
    return frozen


def runtime_check(config):
    expected = config["runtime_versions"]
    actual = {
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "tokenizers")
        },
    }
    assert actual == expected
    return actual


def file_inside(folder, name):
    path = folder / name
    assert not Path(name).is_absolute() and path.resolve().is_relative_to(
        folder.resolve()
    )
    return path


def prefix_check(record, messages, tokenizer, suffix=""):
    prefix = (
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        + suffix
    )
    tokens = tokenizer.encode(prefix, add_special_tokens=False)
    assert record["messages"] == messages
    assert record["rendered_prefix"] == prefix
    assert record["prefix_sha256"] == hashlib.sha256(prefix.encode()).hexdigest()
    assert record["prompt_token_ids"] == tokens and record["prompt_tokens"] == len(
        tokens
    )
    return prefix, tokens


def meter_check(record):
    trace = record["forward_trace"]
    assert type(trace) is list
    assert type(record["transformer_forward_calls"]) is int and record[
        "transformer_forward_calls"
    ] == len(trace)
    total = 0
    for call in trace:
        shape = call["input_shape"]
        assert type(shape) is list and len(shape) in (2, 3)
        assert all(type(n) is int and n > 0 for n in shape)
        assert call["input_tokens"] == shape[0] * shape[1]
        assert (
            type(call["inputs_embeds"]) is bool
            and type(call["past_key_values_present"]) is bool
        )
        total += call["input_tokens"]
    assert record["transformer_forward_input_tokens"] == total
    assert (
        type(record["shared_machine_seconds"]) in (int, float)
        and math.isfinite(record["shared_machine_seconds"])
        and record["shared_machine_seconds"] >= 0
    )
    if record["status"] == "complete":
        assert record["nonfinite_next_token_logits"] == []


def referenced_record(folder, item, kind):
    path = file_inside(folder, item["file"])
    started_path = file_inside(folder, item["started_file"])
    assert sha(path) == item["sha256"] and sha(started_path) == item["started_sha256"]
    record, started = load(path), load(started_path)
    assert started["status"] == "started" and record["status"] == item["status"]
    assert record["status"] in ("complete", "failed") and record["kind"] == kind
    for key in (
        "kind",
        "input_sha256",
        "model_config_sha256",
        "model_identity_sha256",
        "messages",
        "rendered_prefix",
        "prefix_sha256",
        "prompt_token_ids",
        "prompt_tokens",
    ):
        assert started[key] == record[key]
    if record["status"] == "failed":
        assert set(record["error"]) == {"type", "message"}
        assert all(type(value) is str for value in record["error"].values())
    meter_check(record)
    return record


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
    if record["status"] == "complete":
        assert record["answer_generation_calls"] == 1 and record[
            "transformer_forward_calls"
        ] == len(tail)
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


def attribution_check(record, supplied, answer, identity_hash, tokenizer):
    config = supplied["model_config"]
    context = json.loads(supplied["messages"][1]["content"])["context"]
    choices = [
        {
            "label": chr(65 + mask),
            "mask": mask,
            "sources": [
                row["id"] for bit, row in enumerate(context) if mask & (1 << bit)
            ],
        }
        for mask in range(1 << len(context))
    ]
    messages = [
        {"role": "system", "content": config["attribution_system_prompt"]},
        {
            "role": "user",
            "content": canonical(
                {
                    "actual_answer": answer["raw_model_text"],
                    "original_supplied_context": context,
                    "options": choices,
                }
            ),
        },
    ]
    plan_hash = digest(
        {
            "kind": "finite-subset-next-token-v1",
            "model_config": config,
            "messages": messages,
            "assistant_suffix": "Choice:\n",
        }
    )
    assert record["input_sha256"] == plan_hash
    assert record["answer_input_sha256"] == supplied["input_sha256"]
    assert (
        record["model_config_sha256"] == digest(config)
        and record["model_identity_sha256"] == identity_hash
    )
    assert record["choices"] == choices
    prefix, prefix_ids = prefix_check(record, messages, tokenizer, "Choice:\n")
    assert (
        record["answer_generation_attempts"] == record["answer_generation_calls"] == 0
    )
    assert record["attribution_attempts"] == 1 and record["attribution_forwards"] in (
        0,
        1,
    )
    if record["status"] == "complete":
        token_ids = {}
        for choice in choices:
            label = choice["label"]
            appended = tokenizer.encode(prefix + label, add_special_tokens=False)
            assert appended[:-1] == prefix_ids and len(appended) == len(prefix_ids) + 1
            token_ids[label] = appended[-1]
        assert len(set(token_ids.values())) == len(token_ids)
        assert record["candidate_token_ids"] == token_ids
        assert record["prefix_token_count"] == len(prefix_ids)
        assert (
            record["attribution_forwards"] == record["transformer_forward_calls"] == 1
        )
        assert record["forward_trace"][0]["input_shape"] == [1, len(prefix_ids)]
        assert record["finite_full_next_token_logits"] is True
        _, expected, _ = attribution(
            answer["raw_model_text"], context, config, record["compact_record"]
        )
        assert record["selected"] == expected
    else:
        assert record["compact_record"] == {
            "input_sha256": plan_hash,
            "error": record["error"],
        }


def check(structure, bank, split, tokenizer):
    manifest = load(bank / "manifest.json")
    assert manifest["status"] == "complete" and manifest["split"] == split
    root = Path(__file__).resolve().parents[1]
    frozen_inputs_match(root, manifest["freeze_sha256"])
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
    generation = identity["generation_config"]
    assert generation["do_sample"] is False and generation["use_cache"] is True
    assert generation["max_new_tokens"] == 256 and generation["num_beams"] == 1
    assert generation["eos_token_id"] == [tokenizer.eos_token_id]
    assert generation["pad_token_id"] == tokenizer.eos_token_id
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
        "scope": "Every saved full/started record, prompt/hash/token decode, finite candidate selection and cost recount. No model replay; fixed native recheck is separate.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    frozen_inputs_match(root, load(args.bank / "manifest.json")["freeze_sha256"])
    runtime_check(load(args.structure / "generation-inputs.json")[0]["model_config"])
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    artifact = load(root / "analysis/model-artifact.json")
    for item in artifact["files"]:
        local = Path(
            hf_hub_download(
                artifact["model"],
                item["file"],
                revision=artifact["revision"],
                local_files_only=True,
            )
        )
        assert local.stat().st_size == item["bytes"] and sha(local) == item["sha256"]
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True,
        trust_remote_code=False,
    )
    report = check(args.structure, args.bank, args.split, tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
