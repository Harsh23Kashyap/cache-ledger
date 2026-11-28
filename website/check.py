"""Recount the published replay independently of the website builder."""

from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "website/dist"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.local = []

    def handle_starttag(self, tag, attributes):
        data = dict(attributes)
        if "id" in data:
            self.ids.append(data["id"])
        if tag in ("link", "script", "img"):
            value = data.get("href") or data.get("src")
            if value and not value.startswith(("http:", "https:", "#", "data:")):
                self.local.append(value)


def main():
    raw = (DIST / "index.html").read_text()
    page = Page()
    page.feed(raw)
    assert len(page.ids) == len(set(page.ids))
    assert {
        "ui-content",
        "ui-page-styles",
        "ui-toolbar",
        "ui-edit-bar",
        "ui-editor-modal",
        "replay",
        "results",
        "projection",
    } <= set(page.ids)
    assert all((DIST / name).is_file() for name in page.local)
    subprocess.run(["node", "--check", str(DIST / "app.mjs")], check=True)
    for script in re.findall(r"<script>(.*?)</script>", raw, re.S):
        subprocess.run(
            ["node", "--check", "--input-type=commonjs"],
            input=script,
            text=True,
            capture_output=True,
            check=True,
        )
    site = json.loads((DIST / "site.json").read_text())
    source_rows = json.loads((ROOT / "results/reserved-replay.json").read_text())[
        "rows"
    ]
    expected_worlds = {
        w["world"]: w
        for w in json.loads((ROOT / "inputs/worlds.json").read_text())
        if w["split"] == "reserved"
    }
    assert set(site["worlds"]) == set(expected_worlds) and len(site["worlds"]) == 8
    all_rows = []
    for name in site["worlds"]:
        data = json.loads((DIST / "worlds" / (name + ".json")).read_text())
        assert data["world"] == expected_worlds[name]
        expected = [r for r in source_rows if r["world"] == name]
        assert data["rows"] == expected and len(expected) == 168
        requests = {r["service"]["id"] for r in data["world"]["requests"]}
        assert len(requests) == 24
        expected_keys = {
            (policy, request) for policy in site["policies"] for request in requests
        }
        assert {(r["arm"], r["request_id"]) for r in data["rows"]} == expected_keys
        all_rows.extend(data["rows"])
    assert len(all_rows) == 1344
    for policy, expected in site["policies"].items():
        rows = [r for r in all_rows if r["arm"] == policy]
        recount = Counter(
            requests=len(rows),
            legitimate=sum(r["evaluation"]["legitimate"] for r in rows),
            useful_answers=sum(r["evaluation"]["useful_answer"] for r in rows),
            useful_hits=sum(
                r["evaluation"]["useful_answer"] and r["result"]["hit"] for r in rows
            ),
            served_violation_requests=sum(
                bool(r["evaluation"]["denied_values"]) for r in rows
            ),
            stale_answer_requests=sum(
                bool(r["evaluation"]["stale_authorized_values"]) for r in rows
            ),
        )
        for key, value in recount.items():
            assert value == expected[key], (policy, key, value, expected[key])
    patterns = [
        r'/Users/[^\s"<>]+',
        r"\bhf_[A-Za-z0-9]{20,}\b",
        r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b",
    ]
    for path in DIST.rglob("*"):
        if path.suffix in (".json", ".html", ".css", ".mjs", ".svg", ".txt"):
            text = path.read_text()
            assert not any(re.search(pattern, text) for pattern in patterns), path
    print(
        json.dumps(
            {
                "passed": True,
                "saved_rows": len(all_rows),
                "policies_recounted": len(site["policies"]),
                "worlds_checked": len(site["worlds"]),
                "static_ids": len(page.ids),
                "scope": "Static syntax/resource/privacy-pattern checks and exact source replay/count consistency; separate from native UI, axe, spoken reader and hosted performance.",
            }
        )
    )


if __name__ == "__main__":
    main()
