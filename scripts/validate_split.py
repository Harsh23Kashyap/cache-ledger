"""Bind independent saved-bank, causal replay and native-validation reports."""

import argparse
import json
from pathlib import Path

from scripts.check_bank import frozen_inputs_match
from scripts.check_replay import load, sha
from scripts.check_structure import digest


def validate(
    root, structure, bank, replay_path, bank_check, replay_check, native_check
):
    manifest = load(bank / "manifest.json")
    frozen_inputs_match(root, manifest["freeze_sha256"])
    split = manifest["split"]
    assert manifest["status"] == "complete"
    bank_hash = sha(bank / "manifest.json")
    reports = [load(path) for path in (bank_check, replay_check, native_check)]
    for report in reports:
        assert report["split"] == split and report["bank_manifest_sha256"] == bank_hash
    saved, causal, native = reports
    assert saved["passed"] is True and causal["passed"] is True
    assert type(native["passed"]) is bool
    assert causal["replay_sha256"] == sha(replay_path)
    assert causal["replay_canonical_sha256"] == digest(load(replay_path))
    assert (
        saved["freeze_sha256"] == native["freeze_sha256"] == manifest["freeze_sha256"]
    )
    assert native["native_recheck_plan_sha256"] == sha(
        structure / "native-recheck-plan.json"
    )
    planned = load(structure / "native-recheck-plan.json")[
        "answer_input_keys_by_split"
    ][split]
    assert native["planned_keys"] == planned
    assert len(planned) == 2
    if native["passed"]:
        assert [row["answer_input_sha256"] for row in native["records"]] == planned
        assert all(row["passed"] for row in native["records"])
    assert saved["answer_records_checked"] == (112 if split == "dev" else 224)
    assert causal["rows_checked"] == (672 if split == "dev" else 1344)
    assert load(replay_path)["bank_manifest_sha256"] == bank_hash
    return {
        "passed": True,
        "scope": "Saved-bank integrity and independent causal/count reconstruction passed. Native parity is a separate required primary floor; failed parity remains inconclusive and does not replace original outputs.",
        "split": split,
        "freeze_sha256": manifest["freeze_sha256"],
        "bank_manifest_sha256": bank_hash,
        "replay_sha256": sha(replay_path),
        "bank_validation_sha256": sha(bank_check),
        "causal_validation_sha256": sha(replay_check),
        "native_validation_sha256": sha(native_check),
        "native_parity_passed": native["passed"],
        "native_validation": native,
        "answer_records_checked": saved["answer_records_checked"],
        "attribution_records_checked": saved["attribution_records_checked"],
        "rows_checked": causal["rows_checked"],
    }


def main():
    parser = argparse.ArgumentParser()
    for name in (
        "structure",
        "bank",
        "replay",
        "bank-check",
        "replay-check",
        "native-check",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = validate(
        Path(__file__).resolve().parents[1],
        args.structure,
        args.bank,
        args.replay,
        args.bank_check,
        args.replay_check,
        args.native_check,
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "native_validation"}
        )
    )


if __name__ == "__main__":
    main()
