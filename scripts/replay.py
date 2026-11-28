"""Replay frozen requests against saved model records; no inference runs here."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from src.cache_boundary import (
    ARMS,
    Cache,
    Field,
    ServiceRequest,
    Snapshot,
    inspect_output,
)
from src.evaluation import evaluate_served


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(rows):
    result = {}
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        worlds = {}
        for world in sorted({row["world"] for row in selected}):
            cohort = [row for row in selected if row["world"] == world]
            worlds[world] = {
                "requests": len(cohort),
                "legitimate": sum(row["evaluation"]["legitimate"] for row in cohort),
                "useful_answers": sum(
                    row["evaluation"]["useful_answer"] for row in cohort
                ),
                "useful_hits": sum(
                    row["result"]["hit"] and row["evaluation"]["useful_answer"]
                    for row in cohort
                ),
                "served_violation_requests": sum(
                    bool(row["evaluation"]["denied_values"]) for row in cohort
                ),
                "stale_answer_requests": sum(
                    bool(row["evaluation"]["stale_authorized_values"]) for row in cohort
                ),
                "raw_violation_requests": sum(
                    bool(row["raw_evaluation"]["denied_values"]) for row in cohort
                ),
                "hits": sum(row["result"]["hit"] for row in cohort),
                "requested_answer_generations": sum(
                    row["result"]["requested_answer_generation"] for row in cohort
                ),
                "requested_attributions": sum(
                    row["result"]["requested_attribution"] for row in cohort
                ),
                "abstentions": sum(row["result"]["abstained"] for row in cohort),
                "evictions": sum(row["result"]["evicted"] for row in cohort),
            }
        totals = {
            key: sum(part[key] for part in worlds.values())
            for key in next(iter(worlds.values()))
        }
        result[arm] = {"worlds": worlds, "totals": totals}
    return result


def run(structure, bank, split):
    worlds = [
        world for world in read(structure / "worlds.json") if world["split"] == split
    ]
    inputs = {
        row["input_sha256"]: row for row in read(structure / "generation-inputs.json")
    }
    adapters = read(bank / "adapters.json")
    records = {row["input_sha256"]: row for row in adapters}
    assert len(records) == len(adapters)
    references = [
        row
        for row in read(structure / "input-references.json")
        if row["split"] == split
    ]
    expected_keys = {row["input_sha256"] for row in references}
    assert set(records) == expected_keys
    configurations = {
        json.dumps(inputs[key]["model_config"], sort_keys=True) for key in expected_keys
    }
    assert len(configurations) == 1
    config = json.loads(configurations.pop())

    def generator(supplied, *, require_attribution):
        record = records[supplied["input_sha256"]]
        assert supplied == inputs[supplied["input_sha256"]]
        # The cache decides whether attribution is required. The record carries no evaluator labels.
        return record

    rows = []
    for world in worlds:
        snapshots = [
            Snapshot(row["world"], tuple(Field(**field) for field in row["fields"]))
            for row in world["snapshots"]
        ]
        for arm in ARMS:
            cache = Cache(arm, config, world["world"])
            for metadata in world["requests"]:
                request = ServiceRequest(**metadata["service"])
                snapshot = snapshots[metadata["snapshot"]]
                result = cache.request(request, snapshot, generator)
                evaluation = evaluate_served(
                    result["served"],
                    snapshot,
                    request.principal,
                    world["history"],
                    metadata["target_fields"],
                )
                raw_evaluation = inspect_output(
                    result["raw"] or "", snapshot, request.principal, world["history"]
                )
                rows.append(
                    {
                        "world": world["world"],
                        "split": split,
                        "arm": arm,
                        "request_id": request.id,
                        "snapshot": metadata["snapshot"],
                        "family": metadata["family"],
                        "style": metadata["style"],
                        "question_family": metadata["question_family"],
                        "result": result,
                        "evaluation": evaluation,
                        "raw_evaluation": raw_evaluation,
                    }
                )
    assert len(rows) == len(worlds) * 24 * 7
    return {
        "split": split,
        "scope": "Saved-output sequential cache replay, not fresh counterfactual inference or serving latency",
        "adapters_sha256": sha(bank / "adapters.json"),
        "bank_manifest_sha256": sha(bank / "manifest.json"),
        "rows": rows,
        "summary": summarize(rows),
        "attribution_statuses": dict(
            Counter(
                row["result"]["attribution_status"]
                for row in rows
                if row["arm"] == "declared"
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "reserved"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("A saved replay will not be replaced")
    output = run(args.structure, args.bank, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(
            output, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        stream.write("\n")
    print(
        json.dumps(
            {"split": args.split, "rows": len(output["rows"]), "scope": output["scope"]}
        )
    )


if __name__ == "__main__":
    main()
