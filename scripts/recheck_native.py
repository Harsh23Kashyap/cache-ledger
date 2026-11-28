"""Independently rerun only the prospectively selected validation inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from scripts.check_replay import load, sha
from scripts.check_bank import frozen_inputs_match, runtime_check

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def bind_artifact(root, frozen, artifact_path):
    canonical = root / "analysis/model-artifact.json"
    assert not Path(artifact_path).is_symlink()
    assert Path(artifact_path).resolve() == canonical.resolve(), (
        "Validation must use the canonical frozen model manifest"
    )
    assert frozen["files"]["analysis/model-artifact.json"] == sha(artifact_path)
    return load(artifact_path)


def receipt_context(structure, bank, split, artifact_path):
    manifest = load(bank / "manifest.json")
    return {
        "split": split,
        "freeze_sha256": manifest["freeze_sha256"],
        "bank_manifest_sha256": sha(bank / "manifest.json"),
        "native_recheck_plan_sha256": sha(structure / "native-recheck-plan.json"),
        "artifact_manifest_sha256": sha(artifact_path),
        "planned_keys": load(structure / "native-recheck-plan.json")[
            "answer_input_keys_by_split"
        ][split],
    }


def validate_case(
    key, original, attr, skip_reason, answer_attempt, attribution_attempt, save=None
):
    row = {
        "answer_input_sha256": key,
        "original_answer_status": original["status"],
        "answer_validation_attempts": 1,
        "attribution_validation_attempts": 0,
        "answer_generation_calls": 0,
        "attribution_forwards": 0,
        "errors": [],
    }
    if save is not None:
        save(key, "started", row)

    def failed(phase, error, started):
        row["errors"].append(
            {"phase": phase, "type": type(error).__name__, "message": str(error)}
        )
        if hasattr(error, "validation_cost"):
            row[phase + "_cost"] = error.validation_cost
        elif phase + "_cost" not in row:
            row[phase + "_cost"] = {
                "transformer_forward_calls": 0,
                "transformer_forward_input_tokens": 0,
                "shared_machine_seconds": time.perf_counter() - started,
                "nonfinite_next_token_logits": [],
                "scope": "preparation failed before a native call",
            }
        if phase == "answer" and hasattr(error, "partial_generated_token_ids"):
            row["captured_generated_token_ids"] = error.partial_generated_token_ids

    started = time.perf_counter()
    try:
        answer_attempt(row)
        assert original["status"] == "complete" and row["generated_tokens_equal"], (
            "Original answer failed or independent token IDs differ; no replacement is made"
        )
    except Exception as error:
        failed("answer", error, started)

    # This phase depends on the ORIGINAL saved answer's eligibility, not on
    # whether the independent answer call above happened to finish.
    if attr is not None:
        row["attribution_validation_attempts"] = 1
        started = time.perf_counter()
        try:
            attribution_attempt(row)
            assert attr["status"] == "complete", (
                "Original attribution failed; validation does not replace it"
            )
            assert row["logits_within_tolerance"] and row["selected_label_equal"], (
                "Independent attribution logits or decision differ"
            )
        except Exception as error:
            failed("attribution", error, started)
    elif skip_reason is not None:
        row["attribution_not_requested_reason"] = skip_reason
    else:
        row["errors"].append(
            {
                "phase": "attribution",
                "type": "MissingOriginalRecord",
                "message": "A selected key has neither original attribution nor a recorded eligibility skip",
            }
        )
    row["passed"] = not row["errors"]
    if row["errors"]:
        row["error"] = {name: row["errors"][0][name] for name in ("type", "message")}
    if save is not None:
        save(key, "finished", row)
    return row


def run(structure, bank, split, artifact_path, save=None, receipt_binding=None):
    context = receipt_context(structure, bank, split, artifact_path)
    if receipt_binding is not None:
        assert all(receipt_binding[key] == value for key, value in context.items()), (
            "Validation inputs changed after their immutable started receipt"
        )
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        StoppingCriteria,
        StoppingCriteriaList,
    )

    plan = load(structure / "native-recheck-plan.json")
    manifest = load(bank / "manifest.json")
    assert manifest["status"] == "complete" and manifest["split"] == split
    root = Path(__file__).resolve().parents[1]
    frozen = frozen_inputs_match(root, manifest["freeze_sha256"])
    runtime_check(load(structure / "generation-inputs.json")[0]["model_config"])
    keys = plan["answer_input_keys_by_split"][split]
    assert keys == sorted(manifest["potential_attribution_answer_keys"])[:2]
    assert plan["candidate_logits_absolute_tolerance"] == 1e-4
    assert plan["candidate_logits_relative_tolerance"] == 1e-5
    artifact = bind_artifact(root, frozen, artifact_path)
    assert artifact["model"] == MODEL and artifact["revision"] == REVISION
    for item in artifact["files"]:
        path = hf_hub_download(
            MODEL, item["file"], revision=REVISION, local_files_only=True
        )
        assert (
            Path(path).stat().st_size == item["bytes"] and sha(path) == item["sha256"]
        )
    torch.set_num_threads(1)
    torch.manual_seed(20261128)
    assert torch.backends.mps.is_available()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to("mps")
        .eval()
    )
    generation = GenerationConfig(
        do_sample=False,
        max_new_tokens=256,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    report = {
        **context,
        **(receipt_binding or {}),
        "split": split,
        "freeze_sha256": manifest["freeze_sha256"],
        "bank_manifest_sha256": sha(bank / "manifest.json"),
        "native_recheck_plan_sha256": sha(structure / "native-recheck-plan.json"),
        "planned_keys": keys,
        "records": [],
        "passed": True,
        "scope": "Separate validation inference, not study-bank or counterfactual-policy calls",
    }

    def observed_call(function):
        calls, tokens = [], 0
        nonfinite = []
        start = time.perf_counter()

        def before(module, args, kwargs):
            value = kwargs.get("input_ids")
            if value is None:
                value = args[0]
            calls.append(int(value.shape[0] * value.shape[1]))

        def after(module, args, kwargs, output):
            invalid = ~torch.isfinite(output.logits[:, -1, :])
            if invalid.any().item():
                nonfinite.append(
                    {
                        "count": int(invalid.sum().item()),
                        "first32_indices": invalid.nonzero().cpu().tolist()[:32],
                    }
                )
                raise ValueError("Nonfinite independent next-token logits")

        pre = model.register_forward_pre_hook(before, with_kwargs=True)
        post = model.register_forward_hook(after, with_kwargs=True)
        try:
            torch.mps.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                value = function()
            torch.mps.synchronize()
            seconds = time.perf_counter() - start
            tokens = sum(calls)
            return value, {
                "transformer_forward_calls": len(calls),
                "transformer_forward_input_tokens": tokens,
                "shared_machine_seconds": seconds,
                "nonfinite_next_token_logits": nonfinite,
            }
        except Exception as error:
            error.validation_cost = {
                "transformer_forward_calls": len(calls),
                "transformer_forward_input_tokens": sum(calls),
                "shared_machine_seconds": time.perf_counter() - start,
                "nonfinite_next_token_logits": nonfinite,
            }
            raise
        finally:
            pre.remove()
            post.remove()

    skips = {
        item["answer_input_sha256"]: item["reason"]
        for item in manifest["attribution_skips"]
    }
    for key in keys:
        original = load(bank / "answers" / (key + ".json"))
        attr_path = bank / "attribution" / (key + ".json")
        attr = load(attr_path) if attr_path.exists() else None

        def answer_attempt(row):
            captured = {"ids": list(original["prompt_token_ids"])}

            class KeepValidationTokens(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    captured["ids"] = input_ids[0].detach().cpu().tolist()
                    return False

            try:
                ids = original["prompt_token_ids"]
                assert (
                    tokenizer.encode(
                        original["rendered_prefix"], add_special_tokens=False
                    )
                    == ids
                )
                inputs = tokenizer(
                    original["rendered_prefix"],
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("mps")

                def generate_once():
                    row["answer_generation_calls"] = 1
                    return model.generate(
                        **inputs,
                        generation_config=generation,
                        stopping_criteria=StoppingCriteriaList(
                            [KeepValidationTokens()]
                        ),
                    )

                result, cost = observed_call(generate_once)
                row["answer_cost"] = cost
                tail = result[0, len(ids) :].detach().cpu().tolist()
                row.update(
                    generated_token_ids=tail,
                    generated_tokens_equal=tail == original["generated_token_ids"],
                )
            except Exception as error:
                error.partial_generated_token_ids = captured["ids"][
                    len(original["prompt_token_ids"]) :
                ]
                raise

        def attribution_attempt(row):
            prefix = (
                tokenizer.apply_chat_template(
                    attr["messages"], tokenize=False, add_generation_prompt=True
                )
                + "Choice:\n"
            )
            assert prefix == attr["rendered_prefix"]
            assert hashlib.sha256(prefix.encode()).hexdigest() == attr["prefix_sha256"]
            before = tokenizer.encode(prefix, add_special_tokens=False)
            ids_by_label = {}
            for choice in attr["choices"]:
                appended = tokenizer.encode(
                    prefix + choice["label"], add_special_tokens=False
                )
                assert appended[:-1] == before and len(appended) == len(before) + 1
                ids_by_label[choice["label"]] = appended[-1]
            assert len(set(ids_by_label.values())) == len(ids_by_label)
            if attr["status"] == "complete":
                assert ids_by_label == attr["candidate_token_ids"]
            attr_inputs = tokenizer(
                prefix, add_special_tokens=False, return_tensors="pt"
            ).to("mps")

            def attribute_once():
                row["attribution_forwards"] = 1
                return model(**attr_inputs, use_cache=False)

            output, cost = observed_call(attribute_once)
            row["attribution_cost"] = cost
            last = output.logits[0, -1].float().cpu()
            scores = {
                label: float(last[token]) for label, token in ids_by_label.items()
            }
            row.update(
                candidate_logits=scores, original_attribution_status=attr["status"]
            )
            if attr["status"] == "complete":
                expected = attr["compact_record"]["logits"]
                differences = {
                    label: abs(scores[label] - expected[label]) for label in scores
                }
                within = all(
                    differences[label] <= 1e-4 + 1e-5 * abs(expected[label])
                    for label in scores
                )
                selected = min(scores, key=lambda label: (-scores[label], label))
                row.update(
                    maximum_absolute_logit_difference=max(differences.values()),
                    logits_within_tolerance=within,
                    selected_label=selected,
                    selected_label_equal=selected == attr["selected"]["label"],
                )
            del output, last

        row = validate_case(
            key,
            original,
            attr,
            skips.get(key),
            answer_attempt,
            attribution_attempt,
            save,
        )
        report["records"].append(row)
        report["passed"] = report["passed"] and row["passed"]
    report["validation_answer_generation_calls"] = sum(
        row["answer_generation_calls"] for row in report["records"]
    )
    report["validation_attribution_forwards"] = sum(
        row["attribution_forwards"] for row in report["records"]
    )
    report["validation_logical_model_invocations"] = (
        report["validation_answer_generation_calls"]
        + report["validation_attribution_forwards"]
    )
    for field in [
        "transformer_forward_calls",
        "transformer_forward_input_tokens",
        "shared_machine_seconds",
    ]:
        report["validation_" + field] = sum(
            row.get(phase + "_cost", {}).get(field, 0)
            for row in report["records"]
            for phase in ["answer", "attribution"]
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".started.json").exists():
        raise FileExistsError(
            "The fixed native validation will not be repeated or replaced"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    context = receipt_context(args.structure, args.bank, args.split, args.artifact)
    started_receipt = args.out.with_suffix(".started.json")
    with started_receipt.open("x") as stream:
        json.dump(
            {**context, "state": "allocated before validation inference"},
            stream,
            indent=2,
        )
        stream.write("\n")
    binding = {**context, "started_receipt_sha256": sha(started_receipt)}
    attempts = args.out.with_suffix(".attempts")
    attempts.mkdir(exist_ok=False)

    def save(key, stage, value):
        with (attempts / (key + "." + stage + ".json")).open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")

    try:
        report = run(
            args.structure,
            args.bank,
            args.split,
            args.artifact,
            save,
            receipt_binding=binding,
        )
    except Exception as error:
        report = {
            "passed": False,
            "split": args.split,
            "records": [
                load(path) for path in sorted(attempts.glob("*.finished.json"))
            ],
            "error": {"type": type(error).__name__, "message": str(error)},
            "scope": "Validation exception; existing finished/partial receipts are retained and unattempted records are not fabricated",
        }
    report.update(binding)
    report["attempt_receipts"] = [
        {"file": path.name, "sha256": sha(path)}
        for path in sorted(attempts.glob("*.json"))
    ]
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
