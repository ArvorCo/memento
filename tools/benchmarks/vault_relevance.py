#!/usr/bin/env python3
"""Compare native vault and installed vs on source-labeled lexical queries."""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from vault_vs_compat import VS_WRAPPER, comparator, run

NOTES = {
    "projects/lantern.md": "Lantern checklist for the harbor launch.",
    "projects/night.md": "Lantern emergency contact and rotation archive.",
    "projects/harbor.md": "Harbor maintenance inventory and logistics.",
    "ops/deployment.md": "Provisioning approval and deployment checklist.",
    "ops/policy.md": "Authorization for certificates and rotation.",
    "agents/atlas/resume.md": "Café rendezvous and logística checklist.",
}
# Declare gold paths before running either engine; null means no valid hit.
CASES = [
    ("literal", "lantern checklist", "projects/lantern.md", []),
    ("literal", "CAFÉ rendezvous", "agents/atlas/resume.md", []),
    ("literal", '"deployment checklist"', "ops/deployment.md", []),
    ("prefix", "provisio", "ops/deployment.md", []),
    ("typo", "lantren checklist", "projects/lantern.md", []),
    ("typo", "latern checklist", "projects/lantern.md", []),
    ("typo", "provisoinng approval", "ops/deployment.md", []),
    ("typo", "xuthorization", "ops/policy.md", []),
    ("typo", "logístcia", "agents/atlas/resume.md", ["--dir", "agents"]),
    ("extra", "lantern checklist nowhere", "projects/lantern.md", []),
    ("extra", "lantern checklist bogus absent", "projects/lantern.md", []),
    ("extra", 'nowhere "deployment checklist"', "ops/deployment.md", []),
    ("combined", "lantren checklist nowhere", "projects/lantern.md", []),
    ("negative", '"lantren checklist"', None, []),
    ("negative", "lantren checklist", None, ["--dir", "ops"]),
    ("negative", 'lantern "forbidden phrase"', None, []),
    ("negative", "zzqvx", None, []),
]


def setup(root):
    records = []
    for relative, body in NOTES.items():
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        title = file.stem
        text = f"# {title}\n\n{body}\n"
        file.write_text(text, encoding="utf-8")
        parts = relative.split("/")
        records.append(
            {
                "id": hashlib.sha256(relative.encode()).hexdigest(),
                "path": relative,
                "title": title,
                "body": text,
                "snippet": body,
                "dir": parts[0],
                "subdir": "/".join(parts[:2]),
                "tags": [],
                "links": [],
                "links_count": 0,
                "has_links": False,
                "size": file.stat().st_size,
                "mtime": int(file.stat().st_mtime),
            }
        )
    return records


def evaluate(cli):
    cases = []
    run(cli, CASES[0][1], "--limit", "3", "--json")
    for category, query, expected, filters in CASES:
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            response = run(cli, query, "--limit", "3", "--json", *filters)
            samples.append((time.perf_counter() - start) * 1000)
        hits = json.loads(response.stdout)["hits"]
        paths = [hit["path"] for hit in hits]
        rank = paths.index(expected) + 1 if expected in paths else None
        cases.append(
            {
                "category": category,
                "query": query,
                "expected": expected,
                "paths": paths,
                "rank": rank,
                "snippet": hits[0]["snippet"] if hits else None,
                "median_ms": statistics.median(samples),
            }
        )
    groups = defaultdict(list)
    for case in cases:
        groups[case["category"]].append(case)
    positives = [case for case in cases if case["expected"]]
    return {
        "top1": sum(case["rank"] == 1 for case in positives),
        "top3": sum(case["rank"] is not None for case in positives),
        "positives": len(positives),
        "mrr_at_3": statistics.mean(1 / case["rank"] if case["rank"] else 0 for case in positives),
        "negatives_rejected": sum(not case["paths"] for case in groups["negative"]),
        "negatives": len(groups["negative"]),
        "median_cli_ms": statistics.median(case["median_ms"] for case in cases),
        "by_category": {
            label: {
                "cases": len(rows),
                "gold_top1": sum(case["rank"] == 1 for case in rows),
                "gold_top3": sum(case["rank"] is not None for case in rows),
            }
            for label, rows in groups.items()
            if label != "negative"
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memento", type=Path, default=Path("target/debug/memento"))
    parser.add_argument("--vs", type=Path, default=Path("/usr/local/bin/vs"))
    parser.add_argument("--meilisearch", default="meilisearch")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="vault-relevance-") as path:
        temp = Path(path)
        root = temp / "fixture"
        docs = setup(root)
        cli = [str(args.memento.resolve()), "vault", "--db", str(temp / "vault.db")]
        run(cli, "index", "--root", str(root))
        native = evaluate(cli)
        report = {"native": native}
        if not args.native_only:
            with comparator(args.meilisearch, temp) as (url, apply):
                apply("/indexes/vault/documents", "POST", docs)
                report["vs"] = evaluate([sys.executable, "-c", VS_WRAPPER, str(args.vs.resolve()), url, "vault"])
        print(json.dumps(report, indent=2, ensure_ascii=False))
        assert native["top1"] == native["positives"], "a known relevant source was not ranked first"
        assert native["negatives_rejected"] == native["negatives"]
        typo = next(case for case in native["cases"] if case["query"] == "lantren checklist")
        assert "**Lantern**" in typo["snippet"], "recovery highlights must use the matched form"


if __name__ == "__main__":
    main()
