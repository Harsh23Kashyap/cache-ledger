"""Materialize a frozen, staged native model bank. Importing runs no model."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from src.attribution import (
    attribution_plan,
    check_choice_tokens,
    compose_candidate,
    decode_scores,
    digest,
    render_choice_prefix,
    strict_json_loads,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return strict_json_loads(Path(path).read_text())


def relative(root, path):
    return Path(path).resolve().relative_to(root.resolve()).as_posix()


def atomic_json(path, value, *, initial=False):
    path = Path(path)
    # ASCII escaping retains a malformed Unicode emission without losing bytes
    # to an encoder exception. raw_model_text itself is never normalized.
    content = json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if initial:
        with path.open("x") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_freeze(root, freeze_path, expected_hash, required):
    if sha(freeze_path) != expected_hash:
        raise ValueError("Scientific freeze identity mismatch")
    frozen = read(freeze_path)
    if frozen.get("before_any_corpus_model_outputs") is not True:
        raise ValueError("Freeze must precede every corpus model output")
    files = frozen["files"]
    if type(files) is not dict or not files:
        raise ValueError("Empty scientific freeze")
    for name, expected in files.items():
        path = root / name
        if Path(name).is_absolute() or relative(root, path) != name:
            raise ValueError("Freeze paths must stay inside the project")
        if sha(path) != expected:
            raise ValueError(f"Frozen bytes changed: {name}")
    if not set(required) <= set(files):
        raise ValueError("Runner, model and structural identities must all be frozen")
    return frozen


def git_bytes(root, path):
    return subprocess.check_output(
        ["git", "show", "HEAD:" + relative(root, path)],
        cwd=root,
        stderr=subprocess.DEVNULL,
    )


def verify_reserved_gate(
    root, freeze_hash, choice_path, validation_path, development_manifest
):
    paths = [Path(choice_path), Path(validation_path), Path(development_manifest)]
    for path in paths:
        if git_bytes(root, path) != path.read_bytes():
            raise ValueError("Reserved gate evidence is not committed byte-for-byte")
    choice, validation, development = map(read, paths)
    if (
        choice.get("freeze_sha256") != freeze_hash
        or validation.get("freeze_sha256") != freeze_hash
    ):
        raise ValueError(
            "Development decision belongs to a different scientific freeze"
        )
    if choice.get("development_validation_sha256") != sha(validation_path):
        raise ValueError("Development validation identity mismatch")
    if choice.get("development_bank_manifest_sha256") != sha(development_manifest):
        raise ValueError("Development bank identity mismatch")
    if (
        validation.get("passed") is not True
        or validation.get("split") != "dev"
        or validation.get("bank_manifest_sha256") != sha(development_manifest)
    ):
        raise ValueError("No independently validated development bank")
    if (
        development.get("status") != "complete"
        or development.get("split") != "dev"
        or development.get("freeze_sha256") != freeze_hash
    ):
        raise ValueError("Development bank is incomplete or belongs to another freeze")
    base = Path(development_manifest).parent
    references = [development["adapters"]]
    for record in development["answer_records"] + development["attribution_records"]:
        references.extend(
            [
                {"file": record["file"], "sha256": record["sha256"]},
                {"file": record["started_file"], "sha256": record["started_sha256"]},
            ]
        )
    for record in references:
        target = base / record["file"]
        if (
            Path(record["file"]).is_absolute()
            or relative(base, target) != record["file"]
            or sha(target) != record["sha256"]
        ):
            raise ValueError(
                "Validated development bank record changed or escaped its split"
            )
    return {
        "control_choice_sha256": sha(choice_path),
        "development_validation_sha256": sha(validation_path),
        "development_bank_manifest_sha256": sha(development_manifest),
        "committed_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
    }


def verify_runtime(model_config, observed=None):
    actual = (
        observed
        if observed is not None
        else {
            "python": platform.python_version(),
            **{name: version(name) for name in ["torch", "transformers", "tokenizers"]},
        }
    )
    expected = model_config.get("runtime_versions")
    if (
        type(expected) is not dict
        or set(expected) != {"python", "torch", "transformers", "tokenizers"}
        or expected != actual
    ):
        raise ValueError("Runtime versions differ from the frozen model configuration")
    return actual


def phase_inputs(folder, split):
    if split not in {"dev", "reserved"}:
        raise ValueError("Unknown inference stage")
    inputs = read(folder / "generation-inputs.json")
    references = read(folder / "input-references.json")
    attribution_keys = read(folder / "attribution-answer-keys.json")
    identities = {row["input_sha256"]: row for row in inputs}
    if len(identities) != len(inputs) or len(inputs) > 384:
        raise ValueError("Duplicate inputs or answer-input cap exceeded")
    by_split = {
        name: {row["input_sha256"] for row in references if row["split"] == name}
        for name in ["dev", "reserved"]
    }
    if by_split["dev"] & by_split["reserved"] or set.union(*by_split.values()) != set(
        identities
    ):
        raise ValueError("Split overlap or unreferenced model input")
    if any(row["split"] not in by_split for row in references):
        raise ValueError("Unknown split in model references")
    config_hashes = set()
    for row in inputs:
        if (
            digest({"model_config": row["model_config"], "messages": row["messages"]})
            != row["input_sha256"]
        ):
            raise ValueError("Answer prompt/config identity mismatch")
        config_hashes.add(digest(row["model_config"]))
    if len(config_hashes) != 1:
        raise ValueError("All stages must use one frozen model configuration")
    for name in by_split:
        expected = sorted(
            {
                row["input_sha256"]
                for row in references
                if row["split"] == name and row["arm"] == "declared"
            }
        )
        if attribution_keys[name] != expected or not set(expected) <= by_split[name]:
            raise ValueError("Attribution keys do not match extension-reachable inputs")
    return [row for row in inputs if row["input_sha256"] in by_split[split]], set(
        attribution_keys[split]
    )


class ForwardMeter:
    """Count actual module calls/tokens; finite_check receives each native output."""

    def __init__(self, model, finite_check):
        self.model = model
        self.finite_check = finite_check
        self.calls = []
        self.nonfinite = []

    def before(self, module, args, kwargs):
        value = kwargs.get("input_ids")
        embedding = False
        if value is None and args:
            value = args[0]
        if value is None:
            value, embedding = kwargs.get("inputs_embeds"), True
        if value is None or len(value.shape) < 2:
            raise ValueError("Cannot count this native forward's actual input tokens")
        batch, sequence = map(int, value.shape[:2])
        self.calls.append(
            {
                "input_shape": list(value.shape),
                "input_tokens": batch * sequence,
                "inputs_embeds": embedding,
                "past_key_values_present": kwargs.get("past_key_values") is not None,
            }
        )

    def after(self, module, args, kwargs, output):
        problem = self.finite_check(output)
        if problem:
            self.nonfinite.append(problem)
            raise ValueError(
                "Nonfinite native next-token logits; failed attempt retained"
            )

    def __enter__(self):
        self.pre = self.model.register_forward_pre_hook(self.before, with_kwargs=True)
        self.post = self.model.register_forward_hook(self.after, with_kwargs=True)
        return self

    def __exit__(self, *args):
        self.pre.remove()
        self.post.remove()

    def report(self):
        return {
            "transformer_forward_calls": len(self.calls),
            "transformer_forward_input_tokens": sum(
                row["input_tokens"] for row in self.calls
            ),
            "forward_trace": self.calls,
            "nonfinite_next_token_logits": self.nonfinite,
        }


class NativeBackend:
    def __init__(self, model_config, artifact_manifest):
        self.config = model_config
        self.artifact = artifact_manifest

    def load(self):
        runtime_versions = verify_runtime(self.config)
        import torch
        import transformers
        from huggingface_hub import hf_hub_download

        if (
            self.artifact["model"] != MODEL
            or self.artifact["revision"] != REVISION
            or self.config["checkpoint"] != MODEL
            or self.config["revision"] != REVISION
        ):
            raise ValueError("Unexpected model artifact/config identity")
        if (
            self.config["device"] != "mps"
            or self.config["dtype"] != "float32"
            or self.config["generation"]
            != {"do_sample": False, "max_new_tokens": 256, "use_cache": True}
        ):
            raise ValueError("Unexpected frozen native generation settings")
        if not torch.backends.mps.is_available():
            raise ValueError(
                "Frozen MPS device unavailable; no implicit CPU substitution"
            )
        checked = []
        snapshot = None
        for row in self.artifact["files"]:
            path = Path(
                hf_hub_download(
                    MODEL, row["file"], revision=REVISION, local_files_only=True
                )
            )
            if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
                raise ValueError("Cached model bytes differ from frozen manifest")
            checked.append(
                {"file": row["file"], "bytes": row["bytes"], "sha256": row["sha256"]}
            )
            if row["file"] == "model.safetensors":
                snapshot = path.parent
        if snapshot is None or len(checked) != 6:
            raise ValueError("Expected the six pinned original model/tokenizer files")
        torch.set_num_threads(1)
        torch.manual_seed(20261128)
        self.torch = torch
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                snapshot,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .to("mps")
            .eval()
        )
        self.eos_ids = [int(self.tokenizer.eos_token_id)]
        self.generation_config = transformers.GenerationConfig(
            do_sample=False,
            max_new_tokens=256,
            use_cache=True,
            eos_token_id=self.eos_ids,
            pad_token_id=self.eos_ids[0],
            bos_token_id=self.tokenizer.bos_token_id,
        )
        self.identity = {
            "provenance": "actual-native-model-attempt",
            "model": MODEL,
            "revision": REVISION,
            "files": checked,
            "artifact_sha256": digest(self.artifact),
            "model_config_sha256": digest(self.config),
            "device": "mps",
            "dtype": "float32",
            "attention": "eager",
            "cpu_threads": 1,
            "runtime_versions": runtime_versions,
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer_is_fast": self.tokenizer.is_fast,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "generation_config": self.generation_config.to_dict(),
        }
        return self.identity

    def finite_check(self, output):
        last = output.logits[:, -1, :]
        mask = ~self.torch.isfinite(last)
        if not bool(mask.any().item()):
            return None
        positions = mask.nonzero().cpu().tolist()
        values = [str(last[tuple(index)].item()) for index in positions[:32]]
        return {
            "count": len(positions),
            "first32_indices": positions[:32],
            "first32_values": values,
            "scope": "all vocabulary logits at the last supplied position",
        }

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def render(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def answer(self, row, save):
        from transformers import StoppingCriteria, StoppingCriteriaList

        prefix = self.render(row["messages"])
        ids = self.encode(prefix)
        captured = {"tokens": ids.copy()}

        class Capture(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                captured["tokens"] = input_ids[0].detach().cpu().tolist()
                return False

        record = {
            "status": "started",
            "kind": "answer_generation",
            "input_sha256": row["input_sha256"],
            "model_config_sha256": digest(row["model_config"]),
            "model_identity_sha256": digest(self.identity),
            "messages": row["messages"],
            "rendered_prefix": prefix,
            "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "prompt_token_ids": ids,
            "prompt_tokens": len(ids),
            "answer_generation_attempts": 1,
            "answer_generation_calls": 0,
            "attribution_attempts": 0,
            "attribution_forwards": 0,
            "raw_model_text": "",
            "raw_model_text_with_special_tokens": "",
            "generated_token_ids": [],
            "truncated": True,
            "stop_reason": "not_started",
        }
        save(record)
        start = time.perf_counter()
        meter = ForwardMeter(self.model, self.finite_check)
        try:
            inputs = self.tokenizer(
                prefix, add_special_tokens=False, return_tensors="pt"
            ).to("mps")
            if inputs["input_ids"][0].cpu().tolist() != ids:
                raise ValueError(
                    "Actual first-pass input differs from saved prefix tokens"
                )
            self.torch.mps.synchronize()
            start = time.perf_counter()
            record["answer_generation_calls"] = 1
            with meter, self.torch.inference_mode():
                result = self.model.generate(
                    **inputs,
                    generation_config=self.generation_config,
                    stopping_criteria=StoppingCriteriaList([Capture()]),
                    return_dict_in_generate=True,
                )
                captured["tokens"] = result.sequences[0].detach().cpu().tolist()
            self.torch.mps.synchronize()
            tail = captured["tokens"][len(ids) :]
            reason = (
                "eos"
                if any(token in self.eos_ids for token in tail)
                else "max_new_tokens"
                if len(tail) >= 256
                else "unexpected_stop"
            )
            record.update(
                status="complete", stop_reason=reason, truncated=reason != "eos"
            )
        except Exception as exc:
            record.update(
                status="failed",
                error={"type": type(exc).__name__, "message": str(exc)},
                stop_reason="error",
                truncated=True,
            )
        finally:
            tail = captured["tokens"][len(ids) :]
            record.update(
                generated_token_ids=tail,
                generated_tokens=len(tail),
                eos_token_ids=self.eos_ids,
                shared_machine_seconds=time.perf_counter() - start,
                **meter.report(),
            )
            try:
                record.update(
                    raw_model_text=self.tokenizer.decode(
                        tail,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ),
                    raw_model_text_with_special_tokens=self.tokenizer.decode(
                        tail,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    ),
                )
            except Exception as exc:
                record.update(
                    status="failed",
                    error={"type": type(exc).__name__, "message": str(exc)},
                    truncated=True,
                    stop_reason="decode_error",
                )
            save(record)
        return record

    def attribution(self, plan, answer_input_hash, save):
        prefix = render_choice_prefix(self.render(plan["messages"]))
        ids = self.encode(prefix)
        record = {
            "status": "started",
            "kind": "attribution_forward",
            "answer_input_sha256": answer_input_hash,
            "input_sha256": plan["input_sha256"],
            "model_config_sha256": digest(plan["model_config"]),
            "model_identity_sha256": digest(self.identity),
            "messages": plan["messages"],
            "rendered_prefix": prefix,
            "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "prompt_token_ids": ids,
            "prompt_tokens": len(ids),
            "choices": plan["choices"],
            "answer_generation_attempts": 0,
            "answer_generation_calls": 0,
            "attribution_attempts": 1,
            "attribution_forwards": 0,
        }
        save(record)
        meter = ForwardMeter(self.model, self.finite_check)
        start = time.perf_counter()
        try:
            tokens = check_choice_tokens(
                prefix, [choice["label"] for choice in plan["choices"]], self.encode
            )
            record.update(tokens)
            inputs = self.tokenizer(
                prefix, add_special_tokens=False, return_tensors="pt"
            ).to("mps")
            if inputs["input_ids"][0].cpu().tolist() != ids:
                raise ValueError(
                    "Actual attribution input differs from saved prefix tokens"
                )
            self.torch.mps.synchronize()
            start = time.perf_counter()
            record["attribution_forwards"] = 1
            with meter, self.torch.inference_mode():
                output = self.model(**inputs, use_cache=False)
                last = output.logits[0, -1, :].float().cpu()
            self.torch.mps.synchronize()
            scores = {
                label: float(last[token])
                for label, token in tokens["candidate_token_ids"].items()
            }
            compact = {"input_sha256": plan["input_sha256"], "logits": scores}
            record.update(
                status="complete",
                finite_full_next_token_logits=True,
                compact_record=compact,
                selected=decode_scores(plan, compact),
            )
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            record.update(
                status="failed",
                error=error,
                compact_record={"input_sha256": plan["input_sha256"], "error": error},
            )
        finally:
            record.update(
                shared_machine_seconds=time.perf_counter() - start, **meter.report()
            )
            save(record)
        return record


def materialize(
    root,
    folder,
    output,
    split,
    freeze_path,
    freeze_hash,
    artifact_path,
    choice_path,
    validation_path,
    backend_factory=NativeBackend,
):
    root, folder, output = Path(root), Path(folder), Path(output)
    required = [
        relative(root, path)
        for path in [
            root / "scripts/generate_bank.py",
            root / "src/attribution.py",
            root / "src/cache_boundary.py",
            artifact_path,
            folder / "generation-inputs.json",
            folder / "input-references.json",
            folder / "attribution-answer-keys.json",
            folder / "worlds.json",
            folder / "counts.json",
            folder / "bootstrap-plan.json",
            folder / "native-recheck-plan.json",
        ]
    ]
    verify_freeze(root, freeze_path, freeze_hash, required)
    gate = None
    if split == "reserved":
        gate = verify_reserved_gate(
            root,
            freeze_hash,
            choice_path,
            validation_path,
            output / "dev/manifest.json",
        )
    rows, attribution_keys = phase_inputs(folder, split)
    destination = output / split
    # No model is loaded and no split directory exists until every gate passes.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "answers").mkdir()
    (destination / "attribution").mkdir()
    manifest = {
        "status": "started",
        "split": split,
        "freeze_sha256": freeze_hash,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "actual native generation bank; no cache replay",
        "gate": gate,
        "answer_input_keys": [row["input_sha256"] for row in rows],
        "potential_attribution_answer_keys": sorted(attribution_keys),
        "answer_records": [],
        "attribution_records": [],
        "attribution_skips": [],
    }
    manifest_path = destination / "manifest.json"
    atomic_json(manifest_path, manifest, initial=True)
    backend = backend_factory(rows[0]["model_config"], read(artifact_path))
    try:
        manifest["model_identity"] = backend.load()
        atomic_json(manifest_path, manifest)

        def saver(path):
            writes = 0

            def save(record):
                nonlocal writes
                if writes > 1:
                    raise ValueError(
                        "A native attempt cannot be overwritten or retried"
                    )
                target = (
                    path.with_name(path.stem + ".started.json") if writes == 0 else path
                )
                atomic_json(target, record, initial=True)
                writes += 1

            return save

        answers = {}
        for index, row in enumerate(rows):
            key = row["input_sha256"]
            path = destination / "answers" / (key + ".json")
            answer = backend.answer(row, saver(path))
            answers[key] = answer
            started = path.with_name(path.stem + ".started.json")
            manifest["answer_records"].append(
                {
                    "answer_input_sha256": key,
                    "file": relative(destination, path),
                    "sha256": sha(path),
                    "started_file": relative(destination, started),
                    "started_sha256": sha(started),
                    "status": answer["status"],
                }
            )
            atomic_json(manifest_path, manifest)
            print(
                json.dumps(
                    {
                        "split": split,
                        "answer_records_completed": index + 1,
                        "answer_records_total": len(rows),
                        "status": answer["status"],
                    }
                ),
                flush=True,
            )
        for row in rows:
            key = row["input_sha256"]
            if key not in attribution_keys:
                continue
            answer = answers[key]
            context = strict_json_loads(row["messages"][1]["content"])["context"]
            candidate = compose_candidate(
                answer["raw_model_text"],
                context,
                row["model_config"],
                require_attribution=False,
                truncated=answer["truncated"],
            )
            if not candidate["answer_eligible"] or not context:
                manifest["attribution_skips"].append(
                    {
                        "answer_input_sha256": key,
                        "reason": candidate["attribution_status"],
                    }
                )
                atomic_json(manifest_path, manifest)
                continue
            plan = attribution_plan(
                answer["raw_model_text"], context, row["model_config"]
            )
            path = destination / "attribution" / (key + ".json")
            record = backend.attribution(plan, key, saver(path))
            started = path.with_name(path.stem + ".started.json")
            manifest["attribution_records"].append(
                {
                    "answer_input_sha256": key,
                    "input_sha256": plan["input_sha256"],
                    "file": relative(destination, path),
                    "sha256": sha(path),
                    "started_file": relative(destination, started),
                    "started_sha256": sha(started),
                    "status": record["status"],
                }
            )
            atomic_json(manifest_path, manifest)
        attributions = {
            row["answer_input_sha256"]: read(destination / row["file"])[
                "compact_record"
            ]
            for row in manifest["attribution_records"]
        }
        adapters = [
            {
                "id": "native-answer:" + row["input_sha256"],
                "input_sha256": row["input_sha256"],
                "raw_model_text": answers[row["input_sha256"]]["raw_model_text"],
                "truncated": answers[row["input_sha256"]]["truncated"],
                "attribution": attributions.get(row["input_sha256"]),
                "provenance": manifest["model_identity"]["provenance"],
            }
            for row in rows
        ]
        atomic_json(destination / "adapters.json", adapters, initial=True)
        manifest["adapters"] = {
            "file": "adapters.json",
            "sha256": sha(destination / "adapters.json"),
            "records": len(adapters),
        }
        records = list(answers.values()) + [
            read(destination / row["file"]) for row in manifest["attribution_records"]
        ]
        manifest["cost"] = {
            field: sum(record.get(field, 0) for record in records)
            for field in [
                "answer_generation_attempts",
                "answer_generation_calls",
                "attribution_attempts",
                "attribution_forwards",
                "transformer_forward_calls",
                "transformer_forward_input_tokens",
                "prompt_tokens",
                "generated_tokens",
                "shared_machine_seconds",
            ]
        }
        manifest["cost"]["logical_model_invocations"] = (
            manifest["cost"]["answer_generation_calls"]
            + manifest["cost"]["attribution_forwards"]
        )
        manifest["record_status_counts"] = dict(
            Counter(record["status"] for record in records)
        )
        manifest.update(
            status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat()
        )
        atomic_json(manifest_path, manifest)
        return manifest
    except Exception as exc:
        manifest.update(
            status="failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
        atomic_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/bank")
    parser.add_argument("--freeze", type=Path, default=ROOT / "results/freeze.json")
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument(
        "--model-artifact", type=Path, default=ROOT / "analysis/model-artifact.json"
    )
    parser.add_argument(
        "--choice", type=Path, default=ROOT / "results/control-choice.json"
    )
    parser.add_argument(
        "--development-validation",
        type=Path,
        default=ROOT / "results/dev-validation.json",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            materialize(
                ROOT,
                args.inputs,
                args.output,
                args.split,
                args.freeze,
                args.freeze_sha256,
                args.model_artifact,
                args.choice,
                args.development_validation,
            )["cost"]
        )
    )


if __name__ == "__main__":
    main()
