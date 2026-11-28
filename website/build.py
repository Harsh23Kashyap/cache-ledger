"""Build a replay of independently checked saved outputs, never replacement data."""

import base64
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "website"
DIST = WEB / "dist"


def read(name):
    return json.loads((ROOT / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    proof = read("results/analysis-validation.json")
    assert proof["passed"] is True
    assert proof["analysis_sha256"] == sha(ROOT / "results/analysis.json")
    freeze = read("results/freeze.json")
    for name, expected in freeze["files"].items():
        assert sha(ROOT / name) == expected, name
    analysis = read("results/analysis.json")
    replay = read("results/reserved-replay.json")
    check = read("results/reserved-causal-validation.json")
    assert check["passed"] is True
    assert check["replay_sha256"] == sha(ROOT / "results/reserved-replay.json")
    assert len(replay["rows"]) == 1344 and check["rows_checked"] == 1344
    assert analysis["freeze_sha256"] == sha(ROOT / "results/freeze.json")
    worlds = [w for w in read("inputs/worlds.json") if w["split"] == "reserved"]
    assert len(worlds) == 8
    DIST.mkdir(exist_ok=True)
    html = (WEB / "template.html").read_text()
    assert html.count("/* PAGE_STYLES */") == html.count("<!-- EDITOR -->") == 1
    styles = (WEB / "styles.css").read_text()
    for name in ("barlow-condensed.woff2", "public-sans.woff2"):
        encoded = base64.b64encode((WEB / "assets/fonts" / name).read_bytes()).decode(
            "ascii"
        )
        styles = styles.replace(
            f'url("assets/fonts/{name}")', f'url("data:font/woff2;base64,{encoded}")'
        )
    html = html.replace("/* PAGE_STYLES */", styles)
    html = html.replace("<!-- EDITOR -->", (WEB / "editor.html").read_text())
    (DIST / "index.html").write_text(html)
    shutil.copyfile(WEB / "app.mjs", DIST / "app.mjs")
    shutil.copytree(WEB / "assets", DIST / "assets", dirs_exist_ok=True)
    (DIST / "worlds").mkdir(exist_ok=True)
    for world in worlds:
        rows = [r for r in replay["rows"] if r["world"] == world["world"]]
        assert len(rows) == 168
        assert len({(r["arm"], r["request_id"]) for r in rows}) == 168
        payload = {"schema": "cache-ledger/world-v1", "world": world, "rows": rows}
        (DIST / "worlds" / (world["world"] + ".json")).write_text(
            json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
        )
    comparison = analysis["reserved_comparisons"][analysis["selected_control"]]
    summary = {
        "schema": "cache-ledger/site-v1",
        "primary_status": analysis["primary_status"],
        "selected_control": analysis["selected_control"],
        "comparison": {
            k: v for k, v in comparison.items() if not k.startswith("bootstrap_")
        },
        "policies": {
            k: v["totals"]
            for k, v in analysis["all_policy_summaries"]["reserved"].items()
        },
        "worlds": [w["world"] for w in worlds],
        "freeze_sha256": analysis["freeze_sha256"],
        "analysis_sha256": proof["analysis_sha256"],
        "scope": replay["scope"],
    }
    (DIST / "site.json").write_text(
        json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "worlds": len(worlds),
                "saved_rows": len(replay["rows"]),
                "primary": analysis["primary_status"],
                "files": sum(p.is_file() for p in DIST.rglob("*")),
            }
        )
    )


if __name__ == "__main__":
    build()
