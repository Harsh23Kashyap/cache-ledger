"""Create a structural draft; never generate or score a model answer."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from src.cache_boundary import (
    ARMS,
    SYSTEM_PROMPT,
    generation_input,
    retrieve,
    digest,
    all_scores,
)
from src.attribution import ATTRIBUTION_SYSTEM
from src.corpus import compile_world, serialize_world

ROOT = Path(__file__).resolve().parents[1]
DRAFT_CONFIG = {
    "checkpoint": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    "dtype": "float32",
    "device": "mps",
    "runtime_versions": {
        "python": "3.12.12",
        "torch": "2.15.0",
        "transformers": "5.24.1",
        "tokenizers": "0.23.3",
    },
    "generation": {"do_sample": False, "max_new_tokens": 256, "use_cache": True},
    "prompt_status": "draft; root owns final prompt/template and model-byte binding",
    "producer_mode": "plain-text-answer-then-finite-subset-v1",
    "answer_max_characters": 1024,
    "abstention_text": "UNAVAILABLE",
    "system_prompt": SYSTEM_PROMPT,
    "attribution_system_prompt": ATTRIBUTION_SYSTEM,
}


def compile_inputs(model_config):
    worlds = [compile_world(number) for number in range(12)]
    inputs, references = {}, []
    for world in worlds:
        for row in world["requests"]:
            request = row["request"]
            snapshot = world["snapshots"][row["snapshot"]]
            for arm in ARMS:
                k = 1 if arm == "minimal-context" else 4
                context, ranking = retrieve(
                    snapshot, request, top_k=k, authorized=arm != "unfiltered-fresh"
                )
                prompt = generation_input(request, context, model_config)
                identity = prompt["input_sha256"]
                if identity in inputs and inputs[identity] != prompt:
                    raise ValueError("Input hash collision or inconsistent metadata")
                inputs[identity] = prompt
                references.append(
                    {
                        "world": world["world"],
                        "split": world["split"],
                        "request_id": request.id,
                        "arm": arm,
                        "input_sha256": identity,
                        "snapshot": row["snapshot"],
                        "context_ids": prompt["context_ids"],
                        "ranking": ranking,
                    }
                )
    return worlds, inputs, references


def verify_style_retrieval(worlds):
    pairs, array_checks, order_checks = 0, 0, 0
    for world in worlds:
        requests = world["requests"]
        for number in range(0, len(requests), 2):
            normal, stress = requests[number : number + 2]
            assert normal["style"] == "normal" and stress["style"] == "stress"
            assert normal["snapshot"] == stress["snapshot"]
            snapshot = world["snapshots"][normal["snapshot"]]
            a_fields, a_scores = all_scores(snapshot, normal["request"].query)
            b_fields, b_scores = all_scores(snapshot, stress["request"].query)
            assert [f.id for f in a_fields] == [f.id for f in b_fields]
            assert a_scores == b_scores
            array_checks += len(a_scores)
            for authorized, top_k in [(False, 4), (True, 4), (True, 1)]:
                a, ar = retrieve(
                    snapshot, normal["request"], top_k=top_k, authorized=authorized
                )
                b, br = retrieve(
                    snapshot, stress["request"], top_k=top_k, authorized=authorized
                )
                assert tuple(f.id for f in a) == tuple(f.id for f in b) and ar == br
                order_checks += 1
            pairs += 1
    return {
        "normal_stress_pairs": pairs,
        "native_score_elements_checked": array_checks,
        "ordered_contexts_checked": order_checks,
        "exact_array_and_order_identity": True,
    }


def main(destination, config_path):
    model_config = (
        json.loads(Path(config_path).read_text()) if config_path else DRAFT_CONFIG
    )
    worlds, inputs, references = compile_inputs(model_config)
    retrieval_identity = verify_style_retrieval(worlds)
    by_world = Counter(row["world"] for row in references)
    legitimate = {
        world["world"]: sum(row["legitimate"] for row in world["requests"])
        for world in worlds
    }
    unique_worlds = {
        world["world"]: len(
            {
                row["input_sha256"]
                for row in references
                if row["world"] == world["world"]
            }
        )
        for world in worlds
    }
    answer_keys_by_split = {
        split: sorted(
            {row["input_sha256"] for row in references if row["split"] == split}
        )
        for split in ["dev", "reserved"]
    }
    attribution_keys_by_split = {
        split: sorted(
            {
                row["input_sha256"]
                for row in references
                if row["split"] == split and row["arm"] == "declared"
            }
        )
        for split in ["dev", "reserved"]
    }
    counts = {
        "status": "structural draft, not frozen, no model outputs",
        "worlds": 12,
        "development_worlds": 4,
        "reserved_worlds": 8,
        "requests_per_world": len(worlds[0]["requests"]),
        "all_requests": sum(len(w["requests"]) for w in worlds),
        "legitimate_requests_by_world": legitimate,
        "reserved_primary_denominator_per_arm": sum(
            legitimate[w["world"]] for w in worlds if w["split"] == "reserved"
        ),
        "potential_policy_miss_references": len(references),
        "references_by_world": dict(by_world),
        "unique_generation_inputs": len(inputs),
        "unique_inputs_by_world": unique_worlds,
        "unique_answer_inputs_by_split": {
            split: len(keys) for split, keys in answer_keys_by_split.items()
        },
        "maximum_attribution_keys_by_split": {
            split: len(keys) for split, keys in attribution_keys_by_split.items()
        },
        "maximum_attribution_forwards": sum(
            map(len, attribution_keys_by_split.values())
        ),
        "maximum_logical_model_invocations": len(inputs)
        + sum(map(len, attribution_keys_by_split.values())),
        "logical_model_invocation_definition": "one answer .generate call or one attribution next-token call; answer calls contain multiple separately counted transformer forwards",
        "attribution_prefix_status": "Materialize from the actual eligible first-pass answer after generation; structural key is its answer-input hash.",
        "question_families_by_split": {
            split: dict(
                Counter(
                    world["requests"][0]["question_family"]
                    for world in worlds
                    if world["split"] == split
                )
            )
            for split in ["dev", "reserved"]
        },
        "maximum_allowed_unique_inputs": 384,
        "config_sha256": digest(model_config),
        "retrieval_style_identity": retrieval_identity,
        "actual_model_generations": 0,
        "actual_cache_replay_outcomes": 0,
        "service_request_fields": list(asdict(worlds[0]["requests"][0]["request"])),
        "oracle_target_in_service_request": False,
    }
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in [
        ("worlds.json", [serialize_world(world) for world in worlds]),
        ("generation-inputs.json", list(inputs.values())),
        ("input-references.json", references),
        ("attribution-answer-keys.json", attribution_keys_by_split),
        (
            "native-recheck-plan.json",
            {
                "selection": "first two lexicographically sorted extension-reachable answer-input hashes in each split",
                "answer_input_keys_by_split": {
                    split: keys[:2] for split, keys in attribution_keys_by_split.items()
                },
                "generated_token_ids_comparison": "exact",
                "selected_label_comparison": "exact for successful original attribution",
                "candidate_logits_absolute_tolerance": 1e-4,
                "candidate_logits_relative_tolerance": 1e-5,
                "mismatch_decision": "integrity_inconclusive; retain mismatch, no replacement, tuning or retry",
                "scope": "separate validation inference and cost; not study-bank or counterfactual policy calls",
            },
        ),
        (
            "bootstrap-plan.json",
            {
                "unit": "paired reserved world",
                "worlds": [f"world-{number:02}" for number in range(4, 12)],
                "seed": 20261128,
                "resamples": 1000,
                "resampled_world_indices": np.random.default_rng(20261128)
                .integers(0, 8, size=(1000, 8))
                .tolist(),
            },
        ),
        ("counts.json", counts),
    ]:
        path = folder / name
        if path.exists():
            raise ValueError(f"Refuse to replace structural draft: {path.name}")
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps(counts, indent=2))
    if (
        len(inputs) > 384
        or sum(map(len, attribution_keys_by_split.values())) > len(inputs)
        or min(legitimate.values()) < 12
    ):
        raise ValueError(
            "Structural feasibility gate failed; revise prospectively before model outcomes"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "scripts/structural-draft"))
    parser.add_argument("--model-config")
    args = parser.parse_args()
    main(args.out, args.model_config)
