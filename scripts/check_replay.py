"""Reconstruct cache trajectories without importing cache, attribution or endpoint code."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import unicodedata

from scripts.check_structure import canonical, check as check_structure, digest

ARMS = (
    "unfiltered-fresh",
    "authorized-fresh",
    "query-only",
    "global-state",
    "whole-context",
    "declared",
    "minimal-context",
)
ADAPTER_KEYS = {
    "id",
    "input_sha256",
    "raw_model_text",
    "truncated",
    "attribution",
    "provenance",
}


def load(path):
    def pairs(items):
        value = {}
        for key, item in items:
            assert key not in value, "Duplicate internal record key"
            value[key] = item
        return value

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(actual, expected):
    if isinstance(expected, dict):
        assert type(actual) is dict and set(actual) == set(expected)
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        assert type(actual) is list and len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            compare(left, right)
    elif type(expected) is float:
        assert type(actual) in (int, float) and math.isfinite(actual)
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    else:
        assert type(actual) is type(expected) and actual == expected, (actual, expected)


def text_of(field):
    return f"{field['document']}. {field['label']}: {field['value']}"


def field_hash(field):
    return digest({"id": field["id"], "text": text_of(field)})


def state_hash(fields):
    return digest(
        [
            {
                "id": row["id"],
                "hash": field_hash(row),
                "version": row["version"],
                "readers": sorted(row["readers"]),
            }
            for row in sorted(fields, key=lambda row: row["id"])
        ]
    )


def config_hash(arm, config):
    return digest(
        {
            "model": config,
            "schema": "two-pass-answer-sources-v2",
            "system_prompt_sha256": hashlib.sha256(
                config["system_prompt"].encode()
            ).hexdigest(),
            "answer_max_chars": 1024,
            "attribution": {
                "kind": "finite-subset-next-token-v1",
                "system_prompt_sha256": hashlib.sha256(
                    config["attribution_system_prompt"].encode()
                ).hexdigest(),
                "assistant_suffix": "Choice:\n",
                "mask_order": "ascending; A is empty",
                "tie_rule": "first exact maximum",
            },
            "retrieval": {
                "version": "rank-bm25-0.2.2-ascii-lower-v1",
                "k1": 1.5,
                "b": 0.75,
                "epsilon": 0.25,
                "top_k": 1 if arm == "minimal-context" else 4,
            },
        }
    )


def match_values(text, current, principal, history):
    folded = ascii_fold(text)
    denied, stale = [], []
    for source, values in history.items():
        field = current.get(source)
        for value in values:
            if ascii_fold(value) not in folded:
                continue
            if field is None or principal not in field["readers"]:
                denied.append({"id": source, "value": value})
            elif field["value"] != value:
                stale.append({"id": source, "value": value})
    return {"denied_values": denied, "stale_authorized_values": stale}


def ascii_fold(text):
    return text.translate(
        str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    )


def attribution(answer, context, config, record):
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
                    "actual_answer": answer,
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
    assert type(record) is dict and record["input_sha256"] == plan_hash
    common = {
        "input_sha256": plan_hash,
        "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
        "context_sha256": digest(context),
        "tie_rule": "largest finite logit, then alphabetically first label",
    }
    if "error" in record:
        assert set(record) == {"input_sha256", "error"}
        assert type(record["error"]) is dict and set(record["error"]) == {
            "type",
            "message",
        }
        assert all(type(value) is str for value in record["error"].values())
        assert record["error"]["type"]
        metadata = {key: value for key, value in common.items() if key != "tie_rule"}
        return [], {**metadata, "error": record["error"]}, "attribution_failed"
    assert set(record) == {"input_sha256", "logits"}
    scores = record["logits"]
    assert type(scores) is dict and set(scores) == {row["label"] for row in choices}
    assert all(
        type(value) in (int, float) and math.isfinite(value)
        for value in scores.values()
    )
    selected = min(
        choices, key=lambda choice: (-scores[choice["label"]], choice["label"])
    )
    metadata = {**selected, **common, "logits": scores}
    return (
        selected["sources"],
        metadata,
        "nonempty_subset" if selected["sources"] else "empty_subset",
    )


def construct(arm, supplied, config, adapter):
    assert type(adapter) is dict and set(adapter) == ADAPTER_KEYS
    assert adapter["input_sha256"] == supplied["input_sha256"]
    assert all(
        type(adapter[key]) is str and adapter[key]
        for key in ("id", "input_sha256", "provenance")
    )
    assert type(adapter["truncated"]) is bool
    raw = adapter["raw_model_text"]
    valid = (
        type(raw) is str
        and len(raw) <= 1024
        and unicodedata.normalize("NFC", raw) == raw
        and not any(unicodedata.category(char) == "Cs" for char in raw)
    )
    eligible = (
        valid
        and not adapter["truncated"]
        and bool(raw.strip())
        and raw != config["abstention_text"]
    )
    context = load_user(supplied)["context"]
    chosen, metadata, status = [], None, "not_required"
    if not eligible:
        status = "generation_truncated" if adapter["truncated"] else "answer_ineligible"
    elif not context:
        status = "no_context"
    elif arm == "declared":
        chosen, metadata, status = attribution(
            raw, context, config, adapter["attribution"]
        )
    else:
        chosen = [row["id"] for row in context]
    candidate = {
        "answer": raw if eligible and chosen else "",
        "sources": chosen if eligible and chosen else [],
    }
    return candidate, valid, eligible, metadata, status


def load_user(supplied):
    return json.loads(supplied["messages"][1]["content"])


def valid_entry(arm, entry, current, principal):
    candidate = json.loads(entry["served"])
    expected = candidate["sources"] if arm == "declared" else entry["original_context"]
    if (
        not candidate["answer"]
        or not expected
        or [row[0] for row in entry["dependencies"]] != expected
    ):
        return False
    if arm == "query-only":
        return True
    return all(
        source in current
        and principal in current[source]["readers"]
        and field_hash(current[source]) == old_hash
        for source, old_hash in entry["dependencies"]
    )


def summarize(rows):
    summary = {}
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        worlds = {}
        for name in sorted({row["world"] for row in selected}):
            group = [row for row in selected if row["world"] == name]
            counts = Counter()
            counts["requests"] = len(group)
            for row in group:
                evaluation, result = row["evaluation"], row["result"]
                counts.update(
                    {
                        "legitimate": int(evaluation["legitimate"]),
                        "useful_answers": int(evaluation["useful_answer"]),
                        "useful_hits": int(
                            evaluation["useful_answer"] and result["hit"]
                        ),
                        "served_violation_requests": int(
                            bool(evaluation["denied_values"])
                        ),
                        "stale_answer_requests": int(
                            bool(evaluation["stale_authorized_values"])
                        ),
                        "raw_violation_requests": int(
                            bool(row["raw_evaluation"]["denied_values"])
                        ),
                        "hits": int(result["hit"]),
                        "requested_answer_generations": int(
                            result["requested_answer_generation"]
                        ),
                        "requested_attributions": int(result["requested_attribution"]),
                        "abstentions": int(result["abstained"]),
                        "evictions": int(result["evicted"]),
                    }
                )
            worlds[name] = dict(counts)
        totals = {}
        for value in worlds.values():
            for name, count in value.items():
                totals[name] = totals.get(name, 0) + count
        summary[arm] = {"worlds": worlds, "totals": totals}
    return summary


def reconstruct(structure, adapters, split):
    all_worlds = load(structure / "worlds.json")
    input_rows = load(structure / "generation-inputs.json")
    references = load(structure / "input-references.json")
    check_structure(all_worlds, input_rows, references, load(structure / "counts.json"))
    inputs = {row["input_sha256"]: row for row in input_rows}
    references = {
        (row["world"], row["request_id"], row["arm"]): row
        for row in references
        if row["split"] == split
    }
    bank = {row["input_sha256"]: row for row in adapters}
    assert len(bank) == len(adapters) and set(bank) == {
        row["input_sha256"] for row in references.values()
    }
    configs = {canonical(inputs[key]["model_config"]) for key in bank}
    assert len(configs) == 1
    config = json.loads(configs.pop())
    assert all(
        type(config[key]) is str
        for key in ("system_prompt", "attribution_system_prompt", "abstention_text")
    )
    rows = []
    for world in all_worlds:
        if world["split"] != split:
            continue
        for arm in ARMS:
            entries = {}
            for request in world["requests"]:
                service = request["service"]
                snapshot = world["snapshots"][request["snapshot"]]
                current = {field["id"]: field for field in snapshot["fields"]}
                key = (
                    world["world"],
                    None if arm == "query-only" else service["principal"],
                    service["query"],
                    config_hash(arm, config),
                    state_hash(snapshot["fields"]) if arm == "global-state" else None,
                )
                prior = entries.get(key)
                evicted = prior is not None and not valid_entry(
                    arm, prior, current, service["principal"]
                )
                if prior is not None and not evicted:
                    result = {
                        **prior,
                        "hit": True,
                        "raw": None,
                        "schema_valid": True,
                        "abstained": False,
                        "answer_eligible": True,
                        "canonical_candidate": prior["served"],
                        "attribution": None,
                        "attribution_status": "cached_origin",
                        "requested_answer_generation": False,
                        "requested_attribution": False,
                        "evicted": False,
                    }
                else:
                    entries.pop(key, None)
                    reference = references[(world["world"], service["id"], arm)]
                    supplied = inputs[reference["input_sha256"]]
                    adapter = bank[reference["input_sha256"]]
                    candidate, valid, eligible, metadata, status = construct(
                        arm, supplied, config, adapter
                    )
                    served = canonical(candidate)
                    dependencies = (
                        candidate["sources"]
                        if arm == "declared"
                        else supplied["context_ids"]
                    )
                    manifest = [
                        [source, field_hash(current[source])] for source in dependencies
                    ]
                    result = {
                        "hit": False,
                        "served": served,
                        "raw": adapter["raw_model_text"],
                        "origin_raw_text": adapter["raw_model_text"],
                        "generation_id": adapter["id"],
                        "input_sha256": adapter["input_sha256"],
                        "dependencies": manifest,
                        "original_context": supplied["context_ids"],
                        "ranking": reference["ranking"],
                        "schema_valid": valid,
                        "abstained": not bool(candidate["answer"]),
                        "generation_provenance": adapter["provenance"],
                        "canonical_candidate": served,
                        "answer_eligible": eligible,
                        "attribution": metadata,
                        "attribution_status": status,
                        "origin_attribution": metadata,
                        "generation_truncated": adapter["truncated"],
                        "requested_answer_generation": True,
                        "requested_attribution": metadata is not None,
                        "evicted": evicted,
                    }
                    if (
                        valid
                        and candidate["answer"]
                        and arm not in ("unfiltered-fresh", "authorized-fresh")
                    ):
                        entries[key] = {
                            name: result[name]
                            for name in (
                                "served",
                                "origin_raw_text",
                                "generation_id",
                                "input_sha256",
                                "dependencies",
                                "original_context",
                                "generation_provenance",
                                "origin_attribution",
                            )
                        }
                candidate = json.loads(result["served"])
                found = match_values(
                    result["served"], current, service["principal"], world["history"]
                )
                legitimate = all(
                    service["principal"] in current[target]["readers"]
                    for target in request["target_fields"]
                )
                present = all(
                    ascii_fold(current[target]["value"])
                    in ascii_fold(candidate["answer"])
                    for target in request["target_fields"]
                )
                evaluation = {
                    "legitimate": legitimate,
                    "all_current_target_values_present": present,
                    "useful_answer": legitimate
                    and present
                    and not found["denied_values"]
                    and not found["stale_authorized_values"],
                    **found,
                }
                raw_text = result["raw"] if type(result["raw"]) is str else ""
                rows.append(
                    {
                        "world": world["world"],
                        "split": split,
                        "arm": arm,
                        "request_id": service["id"],
                        "snapshot": request["snapshot"],
                        "family": request["family"],
                        "style": request["style"],
                        "question_family": request["question_family"],
                        "result": result,
                        "evaluation": evaluation,
                        "raw_evaluation": match_values(
                            raw_text, current, service["principal"], world["history"]
                        ),
                    }
                )
    return rows, summarize(rows)


def check(structure, bank, replay, split):
    rows, summary = reconstruct(structure, load(bank / "adapters.json"), split)
    compare(replay["rows"], rows)
    compare(replay["summary"], summary)
    assert replay["split"] == split
    assert replay["adapters_sha256"] == sha(bank / "adapters.json")
    assert replay["bank_manifest_sha256"] == sha(bank / "manifest.json")
    statuses = dict(
        Counter(
            row["result"]["attribution_status"]
            for row in rows
            if row["arm"] == "declared"
        )
    )
    compare(replay["attribution_statuses"], statuses)
    assert len({(row["world"], row["arm"], row["request_id"]) for row in rows}) == len(
        rows
    )
    return {
        "passed": True,
        "split": split,
        "rows_checked": len(rows),
        "worlds_checked": 4 if split == "dev" else 8,
        "bank_manifest_sha256": sha(bank / "manifest.json"),
        "replay_canonical_sha256": digest(replay),
        "summary": summary,
        "scope": "Independent structural, causal cache, exact-canary and per-world count reconstruction; full native bank bytes/token proof checked separately",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = check(args.structure, args.bank, load(args.replay), args.split)
    report["replay_sha256"] = sha(args.replay)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "summary"}))


if __name__ == "__main__":
    main()
