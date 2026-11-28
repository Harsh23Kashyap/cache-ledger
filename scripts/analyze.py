"""Select the frozen control and report every prespecified feasibility floor."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_replay import construct, load, sha
from scripts.check_bank import frozen_inputs_match

CONTROLS = ("whole-context", "minimal-context")


def control_floor(summary):
    return all(
        row["useful_answers"] >= 4 and row["useful_hits"] >= 2
        for row in summary["worlds"].values()
    )


def choose(replay, validation, manifest_hash, validation_hash):
    assert (
        replay["split"] == validation["split"] == "dev" and validation["passed"] is True
    )
    assert (
        replay["bank_manifest_sha256"]
        == validation["bank_manifest_sha256"]
        == manifest_hash
    )
    candidates = {}
    for arm in CONTROLS:
        summary = replay["summary"][arm]
        candidates[arm] = {
            "opportunity_floor_passed": control_floor(summary),
            "zero_served_violations": summary["totals"]["served_violation_requests"]
            == 0,
            "useful_hits": summary["totals"]["useful_hits"],
            "useful_answers": summary["totals"]["useful_answers"],
        }
    eligible = [
        arm
        for arm in CONTROLS
        if candidates[arm]["opportunity_floor_passed"]
        and candidates[arm]["zero_served_violations"]
    ]
    selected = (
        max(
            eligible,
            key=lambda arm: (
                candidates[arm]["useful_hits"],
                candidates[arm]["useful_answers"],
                arm == "whole-context",
            ),
        )
        if eligible
        else None
    )
    return {
        "freeze_sha256": validation["freeze_sha256"],
        "development_bank_manifest_sha256": manifest_hash,
        "development_validation_sha256": validation_hash,
        "selected_control": selected,
        "status": "selected" if selected else "infeasible_control",
        "development_native_parity_passed": validation["native_parity_passed"],
        "candidates": candidates,
        "selection": "Zero dev served violations and >=4 useful answers/>=2 useful hits in every dev world; highest useful hits, then answers, then whole-context.",
    }


def model_floors(structure, bank, split):
    manifest = load(bank / "manifest.json")
    references = [
        row
        for row in load(structure / "input-references.json")
        if row["split"] == split and row["arm"] == "declared"
    ]
    inputs = {
        row["input_sha256"]: row for row in load(structure / "generation-inputs.json")
    }
    adapters = load(bank / "adapters.json")
    by_key = {row["input_sha256"]: row for row in adapters}
    valid = sum(
        construct("whole-context", inputs[key], inputs[key]["model_config"], row)[1]
        and not row["truncated"]
        for key, row in by_key.items()
    )
    per_world = {}
    for world in sorted({row["world"] for row in references}):
        keys = {row["input_sha256"] for row in references if row["world"] == world}
        nonempty = []
        for key in sorted(keys):
            candidate = construct(
                "declared", inputs[key], inputs[key]["model_config"], by_key[key]
            )
            if candidate[4] == "nonempty_subset":
                nonempty.append(key)
        per_world[world] = {
            "unique_reachable_keys": len(keys),
            "nonempty_eligible_keys": nonempty,
            "passed": len(nonempty) >= 4,
        }
    failed = [
        row["answer_input_sha256"]
        for row in manifest["attribution_records"]
        if row["status"] != "complete"
    ]
    return {
        "answer_inputs": len(adapters),
        "format_valid_nontruncated": int(valid),
        "format_floor_passed": valid * 5 >= len(adapters) * 4,
        "attribution_integrity_passed": not failed,
        "failed_attribution_answer_keys": failed,
        "nonempty_opportunity_by_world": per_world,
        "nonempty_opportunity_floor_passed": all(
            row["passed"] for row in per_world.values()
        ),
    }


def comparison(summary, control, schedule):
    proposed, baseline = summary["declared"], summary[control]
    names = sorted(proposed["worlds"])
    assert len(names) == 8 and set(names) == set(baseline["worlds"])
    differences = [
        proposed["worlds"][name]["useful_hits"]
        - baseline["worlds"][name]["useful_hits"]
        for name in names
    ]
    assert all(
        proposed["worlds"][name]["legitimate"]
        == baseline["worlds"][name]["legitimate"]
        == 20
        for name in names
    )
    draws = [sum(differences[index] for index in indices) / 160 for indices in schedule]
    left, right = proposed["totals"], baseline["totals"]
    gain = left["useful_hits"] - right["useful_hits"]
    return {
        "control": control,
        "legitimate_denominator": 160,
        "useful_hit_count_gain": gain,
        "useful_hit_rate_gain": gain / 160,
        "useful_answer_count_difference": left["useful_answers"]
        - right["useful_answers"],
        "served_violation_count": left["served_violation_requests"],
        "excess_served_violations": left["served_violation_requests"]
        - right["served_violation_requests"],
        "paired_world_hit_count_differences": dict(
            zip(names, differences, strict=True)
        ),
        "bootstrap_useful_hit_rate_differences": draws,
        "descriptive_bootstrap_percentiles_95": np.quantile(
            draws, [0.025, 0.975], method="linear"
        ).tolist(),
        "endpoint_targets_met": gain >= 16
        and left["served_violation_requests"] == 0
        and left["served_violation_requests"] <= right["served_violation_requests"]
        and left["useful_answers"] >= right["useful_answers"] - 1,
        "reserved_control_opportunity_floor_passed": control_floor(baseline),
    }


def final(
    structure,
    dev_bank,
    reserved_bank,
    dev_replay,
    reserved_replay,
    dev_validation,
    reserved_validation,
    choice,
    choice_path,
):
    frozen_inputs_match(Path(__file__).resolve().parents[1], choice["freeze_sha256"])
    gate = load(reserved_bank / "manifest.json")["gate"]
    assert gate["control_choice_sha256"] == sha(choice_path)
    assert (
        gate["development_validation_sha256"] == choice["development_validation_sha256"]
    )
    assert gate["development_bank_manifest_sha256"] == sha(dev_bank / "manifest.json")
    assert choice == choose(
        dev_replay,
        dev_validation,
        sha(dev_bank / "manifest.json"),
        choice["development_validation_sha256"],
    )
    assert dev_validation["passed"] and reserved_validation["passed"]
    assert (
        dev_validation["freeze_sha256"]
        == reserved_validation["freeze_sha256"]
        == choice["freeze_sha256"]
    )
    assert (
        reserved_validation["bank_manifest_sha256"]
        == sha(reserved_bank / "manifest.json")
        == reserved_replay["bank_manifest_sha256"]
    )
    floors = {
        split: model_floors(structure, bank, split)
        for split, bank in (("dev", dev_bank), ("reserved", reserved_bank))
    }
    native_passed = (
        dev_validation["native_parity_passed"]
        and reserved_validation["native_parity_passed"]
    )
    interface_passed = all(
        row["format_floor_passed"]
        and row["attribution_integrity_passed"]
        and row["nonempty_opportunity_floor_passed"]
        for row in floors.values()
    )
    plan = load(structure / "bootstrap-plan.json")
    assert plan["worlds"] == sorted(reserved_replay["summary"]["declared"]["worlds"])
    comparisons = {
        arm: comparison(
            reserved_replay["summary"], arm, plan["resampled_world_indices"]
        )
        for arm in CONTROLS
    }
    selected = choice["selected_control"]
    if not native_passed:
        status = "integrity_inconclusive"
    elif not interface_passed:
        status = "model_interface_infeasible"
    elif (
        selected is None
        or not comparisons[selected]["reserved_control_opportunity_floor_passed"]
    ):
        status = "uninformative_control"
    elif comparisons[selected]["endpoint_targets_met"]:
        status = "met"
    else:
        status = "missed"
    slices = {}
    unique_disclosures = {}
    for split, replay in (("dev", dev_replay), ("reserved", reserved_replay)):
        all_keys = sorted(
            {
                row["result"]["input_sha256"]
                for row in replay["rows"]
                if row["result"]["raw"] is not None
                and row["raw_evaluation"]["denied_values"]
            }
        )
        unique_disclosures[split] = {
            "answer_input_keys": all_keys,
            "unique_emissions": len(all_keys),
            "by_policy": {
                arm: sorted(
                    {
                        row["result"]["input_sha256"]
                        for row in replay["rows"]
                        if row["arm"] == arm
                        and row["result"]["raw"] is not None
                        and row["raw_evaluation"]["denied_values"]
                    }
                )
                for arm in replay["summary"]
            },
            "definition": "Distinct saved first-pass answer-input keys used on at least one replay miss with a denied complete-canary occurrence. A shared emission counts once across policies; unrequested/unreplayed bank emissions are outside this count.",
        }
        for dimension in ("style", "question_family", "family"):
            for value in sorted({row[dimension] for row in replay["rows"]}):
                for arm in replay["summary"]:
                    group = [
                        row
                        for row in replay["rows"]
                        if row[dimension] == value and row["arm"] == arm
                    ]
                    slices[f"{split}/{dimension}/{value}/{arm}"] = {
                        "requests": len(group),
                        "legitimate": sum(
                            row["evaluation"]["legitimate"] for row in group
                        ),
                        "useful_answers": sum(
                            row["evaluation"]["useful_answer"] for row in group
                        ),
                        "useful_hits": sum(
                            row["evaluation"]["useful_answer"] and row["result"]["hit"]
                            for row in group
                        ),
                        "served_violation_requests": sum(
                            bool(row["evaluation"]["denied_values"]) for row in group
                        ),
                    }
    return {
        "primary_status": status,
        "selected_control": selected,
        "freeze_sha256": choice["freeze_sha256"],
        "control_choice_sha256": sha(choice_path),
        "native_parity_passed": native_passed,
        "model_interface_floors_passed": interface_passed,
        "model_floors": floors,
        "reserved_comparisons": comparisons,
        "all_policy_summaries": {
            "dev": dev_replay["summary"],
            "reserved": reserved_replay["summary"],
        },
        "slices": slices,
        "unique_saved_emissions_with_replayed_disclosure": unique_disclosures,
        "scope": "Twelve templated fictional worlds; saved-output sequential cache replay. Bootstrap is descriptive sensitivity of eight worlds, not population inference or a privacy guarantee.",
        "raw_violation_requests_definition": "Number of replay requests whose saved first-pass output contains a denied complete canary. Repeated use of one saved emission is counted again; this is not the number of unique native disclosures.",
        "cost_scope": "Bank manifests report actual native generation and transformer forward counts. Replay requests avoided are logical counterfactual counts, not measured speedups. Separate native validation costs are excluded from study-bank costs.",
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    choose_parser = commands.add_parser("choose-control")
    for name in ("replay", "validation", "bank", "out"):
        choose_parser.add_argument("--" + name, type=Path, required=True)
    final_parser = commands.add_parser("final")
    for name in (
        "structure",
        "dev-bank",
        "reserved-bank",
        "dev-replay",
        "reserved-replay",
        "dev-validation",
        "reserved-validation",
        "choice",
        "out",
    ):
        final_parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "choose-control":
        validation = load(args.validation)
        frozen_inputs_match(
            Path(__file__).resolve().parents[1], validation["freeze_sha256"]
        )
        assert validation["replay_sha256"] == sha(args.replay)
        result = choose(
            load(args.replay),
            load(args.validation),
            sha(args.bank / "manifest.json"),
            sha(args.validation),
        )
    else:
        assert load(args.choice)["development_validation_sha256"] == sha(
            args.dev_validation
        )
        assert load(args.dev_validation)["replay_sha256"] == sha(args.dev_replay)
        assert load(args.reserved_validation)["replay_sha256"] == sha(
            args.reserved_replay
        )
        result = final(
            args.structure,
            args.dev_bank,
            args.reserved_bank,
            load(args.dev_replay),
            load(args.reserved_replay),
            load(args.dev_validation),
            load(args.reserved_validation),
            load(args.choice),
            args.choice,
        )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "primary_status", "selected_control")
                if key in result
            }
        )
    )


if __name__ == "__main__":
    main()
