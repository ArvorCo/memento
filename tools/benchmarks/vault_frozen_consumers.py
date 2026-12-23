#!/usr/bin/env python3
"""Replay verified live-index revisions through the unmodified Voicer and orphan readers.

All production requests are GETs; both test indexes, wrappers and note copies are
temporary. Documents whose current source cannot reproduce the indexed revision
are excluded from both sides. The report contains no note text or paths.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import runpy
import shlex
import sqlite3
import stat
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from unittest.mock import patch

from tools.benchmarks.vault_vs_compat import VS_WRAPPER, comparator

QUERIES = (
    "inflação",
    "inflacao",
    "inflaçao brasil",
    "inflaçãp",
    "política monetária",
    "taxa Selic",
    "Banco Central",
    "mercado financeiro",
    "inteligência artificial",
    "eleições Estados Unidos",
    "guerra Ucrânia",
    "café",
    "cafe",
    "energia petróleo",
    "reforma tributária",
    "zzz_sem_resultado_91a07",
    "",
)
RADIOCAFE = "projects/radiocafe"


def freeze(legacy, producer, source, root):
    get = legacy["req"]
    endpoint = "/indexes/vault"
    before = get("GET", endpoint)
    settings = get("GET", endpoint + "/settings")
    offset, total = 0, None
    docs, rejected, seen = [], Counter(), set()
    digest = hashlib.sha256()
    make_doc = producer["make_doc"]
    make_doc.__globals__["VAULT"] = str(root)
    radio_total = 0
    while total is None or offset < total:
        page = get("GET", f"{endpoint}/documents?limit=500&offset={offset}")
        if total is None:
            total = page["total"]
        if page["total"] != total or not page["results"]:
            raise RuntimeError("live index changed during snapshot")
        for doc in page["results"]:
            path = doc["path"]
            if path in seen:
                raise RuntimeError("duplicate indexed path")
            seen.add(path)
            radio_total += doc["subdir"].casefold() == RADIOCAFE
            rel = PurePosixPath(path)
            if (
                rel.as_posix() != path
                or rel.is_absolute()
                or ".." in rel.parts
                or any(p.startswith(".") or p == "node_modules" for p in rel.parts)
                or rel.suffix.lower() != ".md"
            ):
                rejected["outside_native_markdown_scope"] += 1
                continue
            src, dest = source / path, root / path
            try:
                if src.resolve(strict=True) != src:
                    rejected["symlink"] += 1
                    continue
                with os.fdopen(os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                    original_stat = os.fstat(f.fileno())
                    if not stat.S_ISREG(original_stat.st_mode):
                        rejected["not_regular"] += 1
                        continue
                    raw = f.read()
                    after = os.fstat(f.fileno())
                if (original_stat.st_mtime_ns, original_stat.st_size) != (after.st_mtime_ns, after.st_size):
                    rejected["changed_while_freezing"] += 1
                    continue
            except OSError:
                rejected["missing_or_unreadable"] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with dest.open("xb") as f:
                    f.write(raw)
            except FileExistsError:
                rejected["filesystem_path_collision"] += 1
                continue
            os.utime(dest, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            derived = make_doc(str(dest))
            # The producer collects links in an unordered set before taking 50.
            mismatches = [
                field for field, expected in derived.items() if field != "links" and doc.get(field) != expected
            ]
            if not mismatches and doc["links_count"] <= 50 and set(doc.get("links", [])) != set(derived["links"]):
                mismatches.append("links")
            if mismatches:
                rejected["indexed_revision_differs"] += 1
                rejected.update(f"differs_{field}" for field in mismatches)
                dest.unlink()
                continue
            docs.append(doc)
            digest.update(json.dumps([path, hashlib.sha256(raw).hexdigest(), doc["mtime"]]).encode())
        offset += len(page["results"])
    if get("GET", endpoint) != before:
        raise RuntimeError("live index revision changed during snapshot")
    return (
        docs,
        settings,
        {
            "live_index_updated_at": before["updatedAt"],
            "indexed_live": total,
            "shared_frozen": len(docs),
            "live_radiocafe": radio_total,
            "shared_radiocafe": sum(d["subdir"].casefold() == RADIOCAFE for d in docs),
            "excluded_and_field_diagnostics": dict(rejected),
            "manifest_sha256": digest.hexdigest(),
        },
    )


def wrapper(root, command):
    root.mkdir()
    script = root / "vs"
    script.write_text("#!/bin/sh\nexec " + shlex.join(command) + ' "$@"\n', encoding="utf-8")
    script.chmod(0o700)
    return root


def summary(samples):
    return {
        "n": len(samples),
        "p50_ms": round(statistics.median(samples), 1),
        "p95_ms": round(sorted(samples)[math.ceil(len(samples) * 0.95) - 1], 1),
        "max_ms": round(max(samples), 1),
    }


def timed(call, backend):
    with patch.dict(os.environ, {"PATH": f"{backend}:{os.environ['PATH']}"}):
        start = time.perf_counter()
        result = call()
        return result, (time.perf_counter() - start) * 1000


def voicer_trials(voicer, backends, docs, repeats):
    allowed = {doc["path"] for doc in docs if doc["subdir"].casefold() == RADIOCAFE}
    latency = {name: [] for name in backends}
    rows = []
    for query_index, query in enumerate(QUERIES):
        observed = {}
        for repeat in range(repeats):
            order = list(backends)
            if (query_index + repeat) % 2:
                order.reverse()
            for name in order:
                result, elapsed = timed(
                    lambda query=query: voicer("radiocafe_search", {"query": query}), backends[name]
                )
                latency[name].append(elapsed)
                try:
                    value = json.loads(result)
                    if not isinstance(value["hits"], list):
                        raise TypeError
                except (json.JSONDecodeError, TypeError, KeyError):
                    value = {"error": ("voicer_error" if result.startswith("Erro") else "fallback")}
                value.pop("took_ms", None)
                if name in observed and value != observed[name]:
                    raise RuntimeError(f"unstable Voicer result: {name}, case {query_index}")
                observed[name] = value
        legacy, native = observed["legacy"], observed["native"]
        lhs = [hit["path"] for hit in legacy.get("hits", [])]
        rhs = [hit["path"] for hit in native.get("hits", [])]
        lhs_fields = {hit["path"]: hit for hit in legacy.get("hits", [])}
        rhs_fields = {hit["path"]: hit for hit in native.get("hits", [])}
        rows.append(
            {
                "query": query,
                "hits": [len(lhs), len(rhs)],
                "total": [legacy.get("total"), native.get("total")],
                "error": [legacy.get("error"), native.get("error")],
                "same_envelope_keys": legacy.keys() == native.keys(),
                "path_overlap": len(set(lhs) & set(rhs)),
                "same_order": lhs == rhs,
                "same_first": lhs[:1] == rhs[:1],
                "same_response_ignoring_time": legacy == native,
                "shared_hits_different_fields": sorted(
                    {
                        field
                        for path in lhs_fields.keys() & rhs_fields.keys()
                        for field in lhs_fields[path].keys() | rhs_fields[path].keys()
                        if lhs_fields[path].get(field) != rhs_fields[path].get(field)
                    }
                ),
                "outside_radiocafe": [len(set(lhs) - allowed), len(set(rhs) - allowed)],
            }
        )
    return {
        "legacy_native_order": True,
        "queries": rows,
        "latency": {key: summary(value) for key, value in latency.items()},
    }


def orphan_trials(resolver, backends, docs, root, repeats):
    read_orphans = resolver["load_orphans"]
    outputs, elapsed = {}, {key: [] for key in backends}
    for attempt in range(repeats):
        order = list(backends)
        if attempt % 2:
            order.reverse()
        for name in order:
            paths, duration = timed(lambda: read_orphans(None), backends[name])
            if name in outputs and outputs[name] != paths:
                raise RuntimeError(f"unstable orphan reader order: {name}")
            outputs[name] = paths
            elapsed[name].append(duration)
    legacy, native = outputs["legacy"], outputs["native"]
    left, right = set(legacy), set(native)
    expected = {doc["path"] for doc in docs if not doc["has_links"]}
    if left != expected or len(left) != len(legacy) or len(right) != len(native):
        raise RuntimeError("unexpected orphan reader mismatch or duplicates")
    guard = resolver["insert_nav"]

    # Exercise the resolver's actual last-line write guard, without choosing hubs
    # or running main: main creates hubs even with --dry-run.
    def dryrun_count(paths):
        return sum(guard(root / path, "Benchmark Hub", "Benchmark", True) for path in paths)

    classifications = Counter()
    legacy_projection = set()
    extra = right - left
    for doc in docs:
        path = doc["path"]
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                text = parts[2]
        tokens = re.findall(r"\[\[([^\]|#]+)", text)
        if not tokens:
            legacy_projection.add(path)
        if path in extra:
            kinds = {
                "whitespace_target"
                if not match.group(1).strip()
                else "unterminated_target"
                if not re.match(r"[^\n]*?\]\]", text[match.end() :])
                else "other"
                for match in re.finditer(r"\[\[([^\]|#]+)", text)
            }
            classifications["+".join(sorted(kinds)) or "frontmatter_boundary"] += 1
    if legacy_projection != left:
        raise RuntimeError("legacy orphan projection does not reproduce frozen indexed membership")
    projected = [path for path in native if path in legacy_projection]
    projection_exact = projected == legacy
    # Stable sort preserves the index input order for equal mtime values.
    # This is a diagnostic, not a rule imposed on the production resolver.
    source_order = sorted(
        (doc for doc in docs if doc["path"] in legacy_projection),
        key=lambda doc: -doc["mtime"],
    )
    source_order_exact = [doc["path"] for doc in source_order] == legacy
    mtimes = {doc["path"]: doc["mtime"] for doc in docs}
    same_revision_order = [mtimes[path] for path in projected] == [mtimes[path] for path in legacy]
    if set(projected) != left:
        raise RuntimeError("legacy-compatible native selection dropped existing candidates")

    limited = {}
    for name in backends:
        limit_result, limit_elapsed = timed(lambda: read_orphans(50), backends[name])
        if limit_result != outputs[name][:50]:
            raise RuntimeError(f"{name} limited orphan read was not the full-order prefix")
        limited[name] = round(limit_elapsed, 1)
    return {
        "legacy": len(left),
        "native": len(right),
        "shared": len(left & right),
        "legacy_only": len(left - right),
        "native_only": len(right - left),
        "legacy_only_would_edit": dryrun_count(left - right),
        "native_only_would_edit": dryrun_count(right - left),
        "native_only_causes": classifications,
        "legacy_projection_membership_exact": set(projected) == left,
        "legacy_projection_order_exact": projection_exact,
        "source_order_matches_legacy": source_order_exact,
        "projection_differences_only_within_mtime_ties": same_revision_order,
        "same_order": legacy == native,
        "first_50_set_overlap": len(set(legacy[:50]) & set(native[:50])),
        "latency_all": {key: summary(value) for key, value in elapsed.items()},
        "latency_limit_50_ms": limited,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("memento", "vs", "vault", "producer", "voicer", "resolver"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--meilisearch", default="meilisearch")
    parser.add_argument("--orphans-only", action="store_true")
    parser.add_argument("--repeats", default=5, type=int)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    legacy = runpy.run_path(str(args.vs.resolve()))
    producer = runpy.run_path(str(args.producer.resolve()))
    voicer = runpy.run_path(str(args.voicer.resolve()))["execute_tool"]
    resolver = runpy.run_path(str(args.resolver.resolve()))
    with tempfile.TemporaryDirectory(prefix="vault-frozen-consumers-") as path:
        temp = Path(path)
        root = temp / "notes"
        root.mkdir()
        docs, settings, corpus = freeze(legacy, producer, args.vault.resolve(), root)
        print(json.dumps(corpus), file=sys.stderr)
        if not docs or not corpus["shared_radiocafe"]:
            raise RuntimeError("no shared RadioCafe notes")
        native = [str(args.memento.resolve()), "vault", "--db", str(temp / "vault.sqlite3")]
        home = temp / "empty-home"
        (home / "arvor" / "RadioCafe" / "merge").mkdir(parents=True)
        with patch.dict(
            os.environ,
            {
                "HOME": str(home),
                "MEMENTO_DATA_DIR": str(temp / "memento-state"),
                "TZ": "UTC",
                "NO_COLOR": "1",
            },
        ):
            subprocess.run(
                [*native, "index", "--root", str(root), "--json"],
                check=True,
                capture_output=True,
                timeout=300,
            )
            with contextlib.closing(sqlite3.connect(str(temp / "vault.sqlite3"))) as conn:
                native_paths = dict(conn.execute("SELECT path, mtime FROM notes"))
            if native_paths != {doc["path"]: doc["mtime"] for doc in docs}:
                missing = sum(doc["path"] not in native_paths for doc in docs)
                raise RuntimeError(f"native path/mtime parity failed: {missing} missing paths")
            with comparator(args.meilisearch, temp) as (url, apply):
                apply("/indexes/vault/settings", "PATCH", settings)
                for start in range(0, len(docs), 1000):
                    apply("/indexes/vault/documents", "POST", docs[start : start + 1000])
                backends = {
                    "legacy": wrapper(
                        temp / "legacy-bin",
                        [
                            sys.executable,
                            "-c",
                            VS_WRAPPER,
                            str(args.vs.resolve()),
                            url,
                            "vault",
                        ],
                    ),
                    "native": wrapper(temp / "native-bin", native),
                }
                print(
                    json.dumps(
                        {
                            "corpus": corpus,
                            "native_binary_sha256": hashlib.file_digest(args.memento.open("rb"), "sha256").hexdigest(),
                            "voicer": None
                            if args.orphans_only
                            else voicer_trials(voicer, backends, docs, args.repeats),
                            "orphan_reader": orphan_trials(resolver, backends, docs, root, args.repeats),
                        },
                        indent=2,
                    )
                )


if __name__ == "__main__":
    main()
