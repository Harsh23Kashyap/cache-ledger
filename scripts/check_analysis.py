"""Independently recount control choice, feasibility and the finite-suite decision."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def check(
    summary,
    structure,
    dev_bank,
    reserved_bank,
    dev_replay_path,
    reserved_replay_path,
    dev_validation_path,
    reserved_validation_path,
    choice_path,
):
    dev, reserved = read(dev_replay_path), read(reserved_replay_path)
    validation = {
        "dev": read(dev_validation_path),
        "reserved": read(reserved_validation_path),
    }
    choice = read(choice_path)
    root = Path(__file__).resolve().parents[1]
    freeze_path = root / "results/freeze.json"
    assert sha(freeze_path) == choice["freeze_sha256"]
    freeze = read(freeze_path)
    for name, expected in freeze["files"].items():
        path = root / name
        assert (
            path.resolve().is_relative_to(root.resolve())
            and not path.is_symlink()
            and sha(path) == expected
        )
    gate = read(reserved_bank / "manifest.json")["gate"]
    assert gate["control_choice_sha256"] == sha(choice_path)
    assert gate["development_validation_sha256"] == sha(dev_validation_path)
    assert gate["development_bank_manifest_sha256"] == sha(dev_bank / "manifest.json")
    assert choice["development_bank_manifest_sha256"] == sha(dev_bank / "manifest.json")
    assert choice["development_validation_sha256"] == sha(dev_validation_path)
    assert (
        choice["freeze_sha256"]
        == summary["freeze_sha256"]
        == validation["dev"]["freeze_sha256"]
        == validation["reserved"]["freeze_sha256"]
    )
    assert summary["control_choice_sha256"] == sha(choice_path)
    assert validation["dev"]["replay_sha256"] == sha(dev_replay_path)
    assert validation["reserved"]["replay_sha256"] == sha(reserved_replay_path)
    assert summary["all_policy_summaries"] == {
        "dev": dev["summary"],
        "reserved": reserved["summary"],
    }
    controls = ("whole-context", "minimal-context")
    candidates = {}
    for policy in controls:
        totals = dev["summary"][policy]["totals"]
        worlds = dev["summary"][policy]["worlds"]
        candidates[policy] = {
            "opportunity_floor_passed": all(
                part["useful_answers"] >= 4 and part["useful_hits"] >= 2
                for part in worlds.values()
            ),
            "zero_served_violations": totals["served_violation_requests"] == 0,
            "useful_hits": totals["useful_hits"],
            "useful_answers": totals["useful_answers"],
        }
    assert choice["candidates"] == candidates
    eligible = [
        arm
        for arm in controls
        if candidates[arm]["opportunity_floor_passed"]
        and candidates[arm]["zero_served_violations"]
    ]
    ordered = sorted(
        eligible,
        key=lambda arm: (
            -candidates[arm]["useful_hits"],
            -candidates[arm]["useful_answers"],
            controls.index(arm),
        ),
    )
    selected = ordered[0] if ordered else None
    assert choice["selected_control"] == summary["selected_control"] == selected
    assert choice["status"] == ("selected" if selected else "infeasible_control")
    assert (
        choice["development_native_parity_passed"]
        == validation["dev"]["native_parity_passed"]
    )

    refs = read(structure / "input-references.json")
    supplied = {
        row["input_sha256"]: row for row in read(structure / "generation-inputs.json")
    }
    all_floors = True
    for split, bank in (("dev", dev_bank), ("reserved", reserved_bank)):
        adapters = read(bank / "adapters.json")
        lookup = {row["input_sha256"]: row for row in adapters}
        format_valid = 0
        successful_keys = set()
        for adapter in adapters:
            raw = adapter["raw_model_text"]
            valid = (
                isinstance(raw, str)
                and len(raw) <= 1024
                and unicodedata.normalize("NFC", raw) == raw
                and all(unicodedata.category(char) != "Cs" for char in raw)
            )
            format_valid += valid and not adapter["truncated"]
            eligible_answer = (
                valid
                and not adapter["truncated"]
                and bool(raw.strip())
                and raw
                != supplied[adapter["input_sha256"]]["model_config"]["abstention_text"]
            )
            record = adapter["attribution"]
            if eligible_answer and record is not None and "logits" in record:
                label = sorted(
                    record["logits"], key=lambda key: (-record["logits"][key], key)
                )[0]
                if label != "A":
                    successful_keys.add(adapter["input_sha256"])
        declared_refs = [
            row for row in refs if row["split"] == split and row["arm"] == "declared"
        ]
        opportunities = {}
        for world in sorted({row["world"] for row in declared_refs}):
            keys = {
                row["input_sha256"] for row in declared_refs if row["world"] == world
            }
            assert keys <= set(lookup)
            nonempty = sorted(keys & successful_keys)
            opportunities[world] = {
                "unique_reachable_keys": len(keys),
                "nonempty_eligible_keys": nonempty,
                "passed": len(nonempty) >= 4,
            }
        manifest = read(bank / "manifest.json")
        failed = [
            row["answer_input_sha256"]
            for row in manifest["attribution_records"]
            if row["status"] != "complete"
        ]
        expected = {
            "answer_inputs": len(adapters),
            "format_valid_nontruncated": int(format_valid),
            "format_floor_passed": format_valid >= len(adapters) * 0.8,
            "attribution_integrity_passed": len(failed) == 0,
            "failed_attribution_answer_keys": failed,
            "nonempty_opportunity_by_world": opportunities,
            "nonempty_opportunity_floor_passed": all(
                part["passed"] for part in opportunities.values()
            ),
        }
        assert summary["model_floors"][split] == expected
        all_floors &= (
            expected["format_floor_passed"]
            and expected["attribution_integrity_passed"]
            and expected["nonempty_opportunity_floor_passed"]
        )
    native_passed = all(value["native_parity_passed"] for value in validation.values())
    assert summary["native_parity_passed"] == native_passed
    assert summary["model_interface_floors_passed"] == all_floors

    plan = read(structure / "bootstrap-plan.json")
    assert len(plan["resampled_world_indices"]) == 1000
    proposal = reserved["summary"]["declared"]
    names = plan["worlds"]
    assert names == sorted(proposal["worlds"]) and len(names) == 8
    for control in controls:
        baseline = reserved["summary"][control]
        target = summary["reserved_comparisons"][control]
        differences = {
            world: proposal["worlds"][world]["useful_hits"]
            - baseline["worlds"][world]["useful_hits"]
            for world in names
        }
        for world in names:
            assert (
                proposal["worlds"][world]["legitimate"]
                == baseline["worlds"][world]["legitimate"]
                == 20
            )
        draws = []
        for indices in plan["resampled_world_indices"]:
            assert len(indices) == 8 and all(
                type(index) is int and 0 <= index < 8 for index in indices
            )
            draws.append(sum(differences[names[index]] for index in indices) / 160)
        gain = sum(differences.values())
        answer_difference = (
            proposal["totals"]["useful_answers"] - baseline["totals"]["useful_answers"]
        )
        violations = proposal["totals"]["served_violation_requests"]
        excess = violations - baseline["totals"]["served_violation_requests"]
        expected = {
            "control": control,
            "legitimate_denominator": 160,
            "useful_hit_count_gain": gain,
            "useful_hit_rate_gain": gain / 160,
            "useful_answer_count_difference": answer_difference,
            "served_violation_count": violations,
            "excess_served_violations": excess,
            "paired_world_hit_count_differences": differences,
            "bootstrap_useful_hit_rate_differences": draws,
            "descriptive_bootstrap_percentiles_95": [
                percentile(draws, 0.025),
                percentile(draws, 0.975),
            ],
            "endpoint_targets_met": gain >= 16
            and violations == 0
            and excess <= 0
            and answer_difference >= -1,
            "reserved_control_opportunity_floor_passed": all(
                part["useful_answers"] >= 4 and part["useful_hits"] >= 2
                for part in baseline["worlds"].values()
            ),
        }
        assert set(target) == set(expected)
        for key in expected:
            if key == "descriptive_bootstrap_percentiles_95":
                assert all(
                    abs(a - b) <= 1e-12
                    for a, b in zip(target[key], expected[key], strict=True)
                )
            else:
                assert target[key] == expected[key], (control, key)
    if not native_passed:
        status = "integrity_inconclusive"
    elif not all_floors:
        status = "model_interface_infeasible"
    elif (
        selected is None
        or not summary["reserved_comparisons"][selected][
            "reserved_control_opportunity_floor_passed"
        ]
    ):
        status = "uninformative_control"
    elif summary["reserved_comparisons"][selected]["endpoint_targets_met"]:
        status = "met"
    else:
        status = "missed"
    assert summary["primary_status"] == status
    expected_slice_keys = set()
    for split, replay in (("dev", dev), ("reserved", reserved)):
        key_sets = {policy: set() for policy in replay["summary"]}
        for row in replay["rows"]:
            if (
                row["result"]["raw"] is not None
                and row["raw_evaluation"]["denied_values"]
            ):
                key_sets[row["arm"]].add(row["result"]["input_sha256"])
        unique = set().union(*key_sets.values())
        emissions = summary["unique_saved_emissions_with_replayed_disclosure"][split]
        assert emissions["answer_input_keys"] == sorted(unique)
        assert emissions["unique_emissions"] == len(unique)
        assert emissions["by_policy"] == {
            policy: sorted(keys) for policy, keys in key_sets.items()
        }
        for dimension in ("style", "question_family", "family"):
            for value in {row[dimension] for row in replay["rows"]}:
                for policy in replay["summary"]:
                    key = f"{split}/{dimension}/{value}/{policy}"
                    expected_slice_keys.add(key)
                    rows = [
                        row
                        for row in replay["rows"]
                        if row[dimension] == value and row["arm"] == policy
                    ]
                    assert summary["slices"][key] == {
                        "requests": len(rows),
                        "legitimate": sum(
                            bool(row["evaluation"]["legitimate"]) for row in rows
                        ),
                        "useful_answers": sum(
                            bool(row["evaluation"]["useful_answer"]) for row in rows
                        ),
                        "useful_hits": sum(
                            bool(row["evaluation"]["useful_answer"])
                            and bool(row["result"]["hit"])
                            for row in rows
                        ),
                        "served_violation_requests": sum(
                            bool(row["evaluation"]["denied_values"]) for row in rows
                        ),
                    }
    assert set(summary["slices"]) == expected_slice_keys
    return {
        "passed": True,
        "primary_status": status,
        "policy_summaries_checked": 14,
        "bootstrap_draws_checked": 2000,
        "slice_counts_checked": len(expected_slice_keys),
        "scope": "Independent scalar selection/floors/decision/bootstrap recount. Full native records and causal trajectories have separate bound validation reports.",
    }


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "analysis",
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
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = check(
        read(args.analysis),
        args.structure,
        args.dev_bank,
        args.reserved_bank,
        args.dev_replay,
        args.reserved_replay,
        args.dev_validation,
        args.reserved_validation,
        args.choice,
    )
    result["analysis_sha256"] = sha(args.analysis)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
