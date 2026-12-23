#!/usr/bin/env python3
"""Check native vault CRUD and compare CLI contracts on isolated Markdown notes."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

FIXTURE = {
    "agents/atlas/decision.md": (
        "2026-03-03",
        "ops",
        "Atlas approval",
        "Café accepted. [[Beacon#Stage|lamp]] [[Beacon]] [[Unknown]].",
    ),
    "agents/atlas/log/day.md": ("2026-03-02", "ops", "Log", "Last entry [[projects/Beacon.md]]."),
    "projects/Beacon.md": ("2026-03-01", "launch", "Beacon", "Lantern checklist."),
    "projects/Other.md": ("2026-02-28", "", "Other", "Other entry [[Decision|call]]."),
    "Loose.md": ("2026-02-27", "", "Loose document", "Nothing relevant."),
}

FIELDS = "path,title,dir,subdir,tags,mtime,links_count,size"

# The installed CLI owns argument parsing and output. Only its HTTP transport
# and endpoint/index settings are overridden in the child, before calling main.
VS_WRAPPER = """
import json, runpy, sys, urllib.request
binary, url, index, *args = sys.argv[1:]
module = runpy.run_path(binary)
main = module["main"]
def req(method, path, body=None):
    request = urllib.request.Request(url + path, method=method,
        headers={"Content-Type":"application/json"},
        data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)
main.__globals__.update(req=req, MEILI_URL=url, INDEX=index, _VAULT_NAME="fixture")
main(args)
"""


@contextlib.contextmanager
def comparator(binary, temp):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    url = f"http://{address}"

    def request(path, method="GET", data=None):
        req = urllib.request.Request(
            url + path,
            data=None if data is None else json.dumps(data).encode(),
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3) as response:
            return json.load(response)

    def wait(path, is_ready):
        deadline = time.monotonic() + 30
        while process.poll() is None and time.monotonic() < deadline:
            try:
                value = request(path)
                if is_ready(value):
                    return value
            except OSError:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"isolated Meilisearch did not become ready: {path}")

    env = {k: v for k, v in os.environ.items() if not k.startswith("MEILI_")}
    with subprocess.Popen(
        [
            binary,
            "--http-addr",
            address,
            "--db-path",
            str(temp / "legacy.ms"),
            "--no-analytics",
            "--max-indexing-threads",
            "2",
        ],
        cwd=temp,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            wait("/health", lambda obj: obj["status"] == "available")

            def apply(path, method, data):
                uid = request(path, method, data)["taskUid"]
                task = wait(f"/tasks/{uid}", lambda obj: obj["status"] not in ("enqueued", "processing"))
                if task["status"] != "succeeded":
                    raise RuntimeError(task)

            apply("/indexes", "POST", {"uid": "vault", "primaryKey": "id"})
            apply(
                "/indexes/vault/settings",
                "PATCH",
                {
                    "searchableAttributes": ["title", "body", "path"],
                    "filterableAttributes": [
                        "dir",
                        "subdir",
                        "tags",
                        "ext",
                        "has_links",
                        "links_count",
                        "mtime",
                        "links",
                        "path",
                    ],
                    "sortableAttributes": ["mtime", "links_count", "size"],
                    "pagination": {"maxTotalHits": 50000},
                },
            )
            yield url, apply
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def run(command, *args, check=True):
    return subprocess.run(
        [*command, *args],
        text=True,
        capture_output=True,
        check=check,
        env={**os.environ, "TZ": "UTC", "NO_COLOR": "1"},
        timeout=30,
    )


def materialize(root):
    docs = []
    for path, (day, tag, title, content) in FIXTURE.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        separator = "\t" if path == "Loose.md" else " "
        body = f"\n#{separator}{title}\n\n{content}\n"
        file.write_text(f"---\ntags: [{tag}]\n---{body}", encoding="utf-8")
        ts = int(datetime.fromisoformat(day + "T12:00:00+00:00").timestamp())
        os.utime(file, (ts, ts))
        # Document contract of the legacy producer, for this simple fixture.
        links = sorted(set(re.findall(r"\[\[([^\]|#]+)", body)))
        parts = path.split("/")
        docs.append(
            {
                "id": hashlib.sha256(path.encode()).hexdigest(),
                "path": path,
                "ext": "md",
                "body": body,
                "title": title,
                "dir": parts[0],
                "subdir": "/".join(parts[:2]),
                "tags": [tag] if tag else [],
                "links": links,
                "has_links": bool(links),
                "links_count": len(links),
                "mtime": ts,
                "size": file.stat().st_size,
                "snippet": " ".join(body.split())[:500],
            }
        )
    return docs


def crud(native, root, temp):
    def refresh():
        return json.loads(run(native, "index", "--root", str(root), "--json").stdout)

    def paths(query):
        return run(native, query, "--all", "-q").stdout.splitlines()

    assert refresh() == dict(added=0, updated=0, deleted=0, unchanged=len(FIXTURE))
    note = root / "agents/atlas/log/day.md"
    note.write_text("# New title\n\nUnrepeatable xylophone. [[Beacon]]\n", encoding="utf-8")
    assert refresh() == dict(added=0, updated=1, deleted=0, unchanged=4)
    assert paths("xylophone") == ["agents/atlas/log/day.md"]
    assert paths("entry") == ["projects/Other.md"]
    new = note.with_name("renamed.md")
    note.rename(new)
    assert refresh() == dict(added=1, updated=0, deleted=1, unchanged=4)
    assert paths("xylophone") == ["agents/atlas/log/renamed.md"]
    assert run(native, "path", "agents/atlas/log/day.md", "--json", check=False).returncode != 0
    links = json.loads(run(native, "links-from", "agents/atlas/log/renamed.md", "--json").stdout)
    assert links["links"] == ["Beacon"]
    new.unlink()
    assert refresh() == dict(added=0, updated=0, deleted=1, unchanged=4)
    assert paths("xylophone") == []
    wrong = temp / "another-root"
    wrong.mkdir()
    assert run(native, "index", "--root", str(wrong), check=False).returncode != 0
    assert json.loads(run(native, "stats", "--json").stdout)["total_docs"] == 4
    for i in range(1_005):
        (wrong / f"{i:04}.md").write_text("# Page sentinel\n", encoding="utf-8")
    second = [*native[:2], "--db", str(temp / "second.db")]
    assert json.loads(run(second, "index", "--root", str(wrong), "--json").stdout)["added"] == 1005
    assert len(run(second, "sentinel", "--all", "-q").stdout.splitlines()) == 1005
    assert len(run(second, "sentinel", "--limit", "10", "--offset", "1000", "-q").stdout.splitlines()) == 5


def json_value(output):
    value = json.loads(output)
    value.pop("took_ms", None)
    value.pop("meili_url", None)
    if "obsidian_url" in value:
        assert value["obsidian_url"].startswith("obsidian://open?")
    if "links" in value:
        value["links"].sort()
    return value


def compare(native, legacy):
    cases = [
        (["atlas", "--json", "--fields", FIELDS], json_value),
        (["search", "lantern", "--json", "--fields", FIELDS], json_value),
        (["CAFÉ", "-q"], str),
        (
            [
                "count",
                "",
                "--json",
                "--dir",
                "agents",
                "--subdir",
                "agents/atlas",
                "--tag",
                "ops",
                "--ext",
                "md",
                "--has-links",
                "--min-links",
                "1",
                "--max-links",
                "2",
                "--after",
                "2026-03-02",
                "--before",
                "2026-03-03",
            ],
            json_value,
        ),
        (["", "--dir", "agents/atlas", "--limit", "0", "--json"], json_value),
        (["", "--ext", "pdf", "--json"], json_value),
        (["", "--no-links", "--count"], str),
        (["stats", "--json"], json_value),
        (["facets", "--dir", "agents", "--json"], json_value),
        (["orphans", "--json", "--fields", FIELDS], json_value),
        (
            ["top", "--sort", "links_count:desc", "--max-links", "0", "--json", "--fields", FIELDS],
            lambda out: sorted(hit["path"] for hit in json_value(out)["hits"]),
        ),
        (["recent", "3", "--offset", "1", "--json", "--fields", FIELDS], json_value),
        (["agent", "agents/atlas", "--json", "--fields", FIELDS], json_value),
        (["agent", "atlas", "-q", "--all", "--offset", "3"], str),
        (["agent", "atlas", "--json", "--count"], json_value),
        (["links-to", "Beacon", "--json", "--fields", FIELDS], json_value),
        (["links-to", "projects/Beacon.md", "--tsv"], str),
        (["links-from", "agents/atlas/decision.md", "--json"], json_value),
        (["path", "projects/Beacon.md", "--json"], json_value),
        (
            ["", "--all", "--jsonl", "--sort", "mtime:asc", "--fields", FIELDS],
            lambda out: [json.loads(line) for line in out.splitlines()],
        ),
        (
            ["", "--all", "--json", "--limit", "1", "--offset", "2", "--sort", "mtime:desc", "--fields", FIELDS],
            json_value,
        ),
        (["", "--sort", "size:desc", "--tsv", "--limit", "2"], str),
    ]
    differences = []
    for args, parse in cases:
        first, second = [parse(run(command, *args).stdout) for command in (native, legacy)]
        if first != second:
            differences.append({"args": args, "native": first, "legacy": second})
    evidence = []
    for query in ["atlas", "CAFÉ", "lanter", "lantren", "lantern nowhere", '"Atlas approval"']:
        both = {}
        for name, command in [("native", native), ("legacy", legacy)]:
            result = json.loads(run(command, query, "--json", "--limit", "3").stdout)
            both[name] = [hit["path"] for hit in result["hits"]]
            if query == "atlas":
                hit = result["hits"][0]
                assert "**" in hit["snippet"] and "**" not in hit["excerpt"]
                assert hit["score"] is not None and hit["match_count"] >= 1
        evidence.append({"query": query, **both})
    for args in (
        ["search"],
        ["--limit", "1001", ""],
        ["", "--has-links", "--no-links"],
        ["", "--sort", "mtime:bad"],
        ["", "--fields", "unknown"],
        ["--bogus"],
        ["path", "no-note.md"],
        ["", "--after", "bad"],
    ):
        assert all(run(command, *args, check=False).returncode != 0 for command in (native, legacy)), args
    return {
        "contract_cases": len(cases),
        "contract_matches": len(cases) - len(differences),
        "differences": differences,
        "rankings": evidence,
        "invalid_inputs": 8,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memento", default="target/debug/memento", type=Path)
    parser.add_argument("--vs", default="/usr/local/bin/vs", type=Path)
    parser.add_argument("--meilisearch", default="meilisearch")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="vault-vs-compat-") as path:
        temp = Path(path)
        root = temp / "fixture"
        docs = materialize(root)
        native = [str(args.memento.resolve()), "vault", "--db", str(temp / "native.db")]
        assert json.loads(run(native, "index", "--root", str(root), "--json").stdout)["added"] == len(docs)
        report = {}
        if not args.native_only:
            with comparator(args.meilisearch, temp) as (url, apply):
                apply("/indexes/vault/documents", "POST", docs)
                legacy = [sys.executable, "-c", VS_WRAPPER, str(args.vs.resolve()), url, "vault"]
                report = compare(native, legacy)
        crud(native, root, temp)
        print(json.dumps({"notes": len(docs), "crud_rename_pagination": "pass", **report}, indent=2))
        return int(bool(report.get("differences")))


if __name__ == "__main__":
    sys.exit(main())
