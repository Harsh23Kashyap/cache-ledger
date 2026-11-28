"""Seal committed scientific inputs before any corpus model output."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert not (ROOT / "results/bank").exists()
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT) == b""
    names = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    selected = [
        name
        for name in names
        if name.startswith(("src/", "scripts/", "tests/", "inputs/"))
        or name
        in (
            "PROTOCOL.md",
            "model-config.json",
            "requirements.txt",
            "analysis/model-artifact.json",
            "SOURCE_COVERAGE.md",
            "THIRD_PARTY.md",
        )
    ]
    assert selected and "scripts/freeze_inputs.py" in selected
    files = {}
    for name in sorted(selected):
        path = ROOT / name
        assert not path.is_symlink()
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "before_any_corpus_model_outputs": True,
        "scientific_input_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "files": files,
        "scope": "Owned fictional corpus and staged native answer/dependency bank; unrelated preflight failures are not study outputs and remain preserved locally.",
    }
    destination = ROOT / "results/freeze.json"
    destination.parent.mkdir(exist_ok=True)
    with destination.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "files": len(files),
                "freeze_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "input_commit": report["scientific_input_commit"],
            }
        )
    )


if __name__ == "__main__":
    main()
