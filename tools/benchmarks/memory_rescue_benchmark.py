"""Compare installed vs and Memento CLI on identical notes with a fixed source/fact oracle.

Example: python tools/benchmarks/memory_rescue_benchmark.py --report /tmp/rescue.json
For a private manifest, replace "documents" with "vault_paths" (relative Markdown paths)
and supply --vault-root. Keep the manifest and report outside the checkout.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from http.client import HTTPConnection
from pathlib import Path

from vault_vs_compat import VS_WRAPPER

LIMIT = 3
INDEX = "memory_rescue"
FIXTURE = Path(__file__).with_name("memory_rescue_oracle.json")
SETTINGS = {
    "searchableAttributes": ["title", "body"],
    "filterableAttributes": ["dir", "tags"],
    "sortableAttributes": ["mtime", "size"],
}


def normalized(text):
    return unicodedata.normalize("NFC", " ".join(text.casefold().split()))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_fixture(path, vault_root):
    data = path.read_bytes()
    fixture = json.loads(data)
    private = "vault_paths" in fixture
    if private != (vault_root is not None) or private == ("documents" in fixture):
        raise ValueError("Supply either documents or vault_paths with --vault-root")
    sources = fixture["vault_paths"] if private else fixture["documents"]
    documents = {}
    for name in sources:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".md" or name in documents:
            raise ValueError("Document paths must be unique, relative Markdown files")
        if private:
            root = vault_root.resolve()
            original = (root / relative).resolve()
            if not original.is_relative_to(root):
                raise ValueError("Document resolves outside the vault")
            documents[name] = original.read_bytes().decode("utf-8")
        else:
            documents[name] = fixture["documents"][name].rstrip("\n") + "\n"
    ids = set()
    for case in fixture["cases"]:
        gold, conflicts = case["gold"], set(case.get("conflicts", []))
        if (
            case["id"] in ids
            or not gold
            or (gold.keys() | conflicts) - documents.keys()
            or gold.keys() & conflicts
            or case["category"] not in {"literal", "paraphrase", "date_conflict"}
        ):
            raise ValueError("Invalid case or source labels")
        ids.add(case["id"])
        for source, facts in gold.items():
            if (
                not facts
                or len(set(facts)) != len(facts)
                or any(not normalized(fact) or normalized(fact) not in normalized(documents[source]) for fact in facts)
            ):
                raise ValueError(f"Oracle facts do not match their fixed source: {case['id']}")
    if not documents or not ids:
        raise ValueError("Fixture has no notes or cases")
    return fixture, documents, sha256(data)


def isolated_env(root):
    # Do not inherit application credentials, proxy settings or live store overrides.
    env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "TZ") if name in os.environ}
    env.update(HOME=str(root), TMPDIR=str(root), NO_COLOR="1", MEMENTO_DATA_DIR=str(root / "store"))
    return env


def run_cli(binary, args, env, root, timeout=60, check=True):
    result = subprocess.run(
        [binary, *args], cwd=root, env=env, capture_output=True, text=True, timeout=timeout, check=False
    )
    if check and result.returncode:
        raise RuntimeError(f"{Path(binary).name} {args[0]} exited {result.returncode}")
    return result


def cli_json(binary, args, env, root, timeout=60):
    result = run_cli(binary, args, env, root, timeout=timeout)
    return json.loads(result.stdout.strip().splitlines()[-1])


@contextlib.contextmanager
def daemon(argv, env, root):
    with subprocess.Popen(argv, env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def wait_ready(process, probe):
    deadline = time.monotonic() + 20
    while process.poll() is None and time.monotonic() < deadline:
        try:
            return probe()
        except (OSError, RuntimeError, ValueError):
            time.sleep(0.1)
    raise RuntimeError(f"Isolated {Path(process.args[0]).name} failed readiness (exit={process.poll()})")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def loopback_transport(port):
    def request(method, path, data=None):
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request(
                method,
                path,
                json.dumps(data) if data is not None else None,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = json.load(response)
            if response.status >= 400:
                raise RuntimeError(f"Isolated Meilisearch {method} failed: HTTP {response.status}")
            return body
        finally:
            connection.close()

    return request


def await_task(request, task):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = request("GET", f"/tasks/{task['taskUid']}")["status"]
        if status == "succeeded":
            return
        if status in {"failed", "canceled"}:
            raise RuntimeError(f"Isolated Meilisearch indexing task {status}")
        time.sleep(0.025)
    raise RuntimeError("Isolated Meilisearch indexing task timed out")


def index_notes(request, documents):
    await_task(request, request("POST", "/indexes", {"uid": INDEX, "primaryKey": "id"}))
    await_task(request, request("PATCH", f"/indexes/{INDEX}/settings", SETTINGS))
    records = []
    for path, body in sorted(documents.items()):
        heading = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        records.append(
            {
                "id": sha256(path.encode()),
                "path": path,
                "body": body,
                "title": heading.group(1) if heading else Path(path).stem,
                "dir": path.split("/")[0],
                "tags": [],
                "size": len(body.encode()),
            }
        )
    await_task(request, request("POST", f"/indexes/{INDEX}/documents", records))
    count = request("GET", f"/indexes/{INDEX}/stats")["numberOfDocuments"]
    if count != len(documents):
        raise RuntimeError("Meilisearch corpus size mismatch")
    return count


def vs_search(binary, port, env, root):
    def query(question):
        response = cli_json(
            sys.executable,
            ["-c", VS_WRAPPER, binary, f"http://127.0.0.1:{port}", INDEX, "--json", "--limit", str(LIMIT), question],
            env,
            root,
        )
        return response["hits"]

    return query


def memento_search(binary, env, root):
    def query(question):
        response = cli_json(
            binary,
            ["query", "--limit", str(LIMIT), "--output", "compact", "--max-content-chars", "340", "--", question],
            env,
            root,
        )
        return response["evidence"]

    return query


def relative_path(source, corpus):
    path = Path(source)
    if path.is_absolute() and path.resolve().is_relative_to(corpus.resolve()):
        return path.resolve().relative_to(corpus.resolve()).as_posix()
    return source


def score_case(case, hits, documents, corpus, elapsed):
    gold = case["gold"]
    conflicts = set(case.get("conflicts", []))
    observed = defaultdict(list)
    evidence = []
    for item in hits[:LIMIT]:
        source = relative_path(item["path"], corpus)
        if source not in documents:
            raise RuntimeError("Returned source outside the isolated corpus")
        excerpt = item.get("excerpt", "")
        observed[source].append(normalized(excerpt))
        evidence.append(
            {
                "source": source,
                "chunk": item.get("chunk"),
                "score": item.get("score"),
                "excerpt": excerpt,
                "label": "gold" if source in gold else "conflict" if source in conflicts else "distractor",
            }
        )
    first_rank = next((rank for rank, hit in enumerate(evidence, 1) if hit["label"] == "gold"), None)
    facts = [
        {
            "source": source,
            "fact": fact,
            "in_excerpt": any(normalized(fact) in passage for passage in observed.get(source, ())),
            "in_returned_full_source": source in observed,
        }
        for source, required_facts in gold.items()
        for fact in required_facts
    ]
    return {
        "category": case["category"],
        "query": case["query"],
        "gold_sources": list(gold),
        "conflict_sources": sorted(conflicts),
        "first_gold_rank": first_rank,
        "top1": first_rank == 1,
        "top3": first_rank is not None,
        "mrr_at_3": 1 / first_rank if first_rank else 0.0,
        "conflict_at_1": bool(evidence and evidence[0]["label"] == "conflict"),
        "conflict_in_top3": any(hit["label"] == "conflict" for hit in evidence),
        "unique_sources": len(observed),
        "fact_excerpt_coverage": statistics.mean(f["in_excerpt"] for f in facts),
        "fact_full_source_ceiling": statistics.mean(f["in_returned_full_source"] for f in facts),
        "facts": facts,
        "evidence": evidence,
        "latency_samples_ms": elapsed,
    }


def summarize(rows):
    samples = sorted(ms for row in rows for ms in row["latency_samples_ms"])
    metrics = {
        key: statistics.mean(row[key] for row in rows)
        for key in ("top1", "top3", "mrr_at_3", "fact_excerpt_coverage", "fact_full_source_ceiling", "unique_sources")
    }
    conflicts = [row for row in rows if row["conflict_sources"]]
    metrics.update(
        {
            "cases": len(rows),
            "latency_median_ms": statistics.median(samples),
            "latency_p95_ms": samples[math.ceil(0.95 * len(samples)) - 1],
            "complete_excerpt_cases": sum(row["fact_excerpt_coverage"] == 1 for row in rows),
            "audited_result_slots": sum(len(row["evidence"]) for row in rows),
            "empty_cases": sum(not row["evidence"] for row in rows),
            "conflict_cases": len(conflicts),
            "conflict_at_1_count": sum(row["conflict_at_1"] for row in conflicts),
            "conflict_in_top3_count": sum(row["conflict_in_top3"] for row in conflicts),
        }
    )
    return metrics


def evaluate(search, cases, documents, corpus, repeats):
    search(cases[0]["query"])  # Warm the service; each observation still includes CLI launch.
    rows = {}
    for case in cases:
        elapsed = []
        first_hits = None
        for _ in range(repeats):
            started = time.perf_counter_ns()
            hits = search(case["query"])
            elapsed.append((time.perf_counter_ns() - started) / 1_000_000)
            if first_hits is None:
                first_hits = hits
            elif [(hit["path"], hit.get("chunk")) for hit in hits] != [
                (hit["path"], hit.get("chunk")) for hit in first_hits
            ]:
                raise RuntimeError(f"Result order changed during repeated query: {case['id']}")
        rows[case["id"]] = score_case(case, first_hits, documents, corpus, elapsed)
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["category"]].append(row)
    return {
        "aggregate": summarize(list(rows.values())),
        "by_category": {label: summarize(group) for label, group in groups.items()},
        "cases": rows,
    }


def identify(binary, env, root, version=True):
    path = Path(binary).resolve()
    result = {"path": str(path), "sha256": sha256(path.read_bytes())}
    if version:
        result["version"] = run_cli(binary, ["--version"], env, root).stdout.strip()
    return result


def run(args):
    fixture, documents, fixture_hash = read_fixture(args.fixture, args.vault_root)
    # Keep socket and database paths short; temp directory and logs are never published.
    with tempfile.TemporaryDirectory(prefix="mr-", dir="/tmp") as temp:
        root = Path(temp)
        env = isolated_env(root)
        corpus = root / "corpus"
        for name, content in documents.items():
            path = corpus / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content.encode())
        identities = {
            "vs": identify(args.vs, env, root, version=False),
            "meilisearch": identify(args.meilisearch, env, root),
            "memento": identify(args.memento, env, root),
            "mementod": identify(args.mementod, env, root),
        }

        port = free_port()
        request = loopback_transport(port)
        meili_args = [
            args.meilisearch,
            "--http-addr",
            f"127.0.0.1:{port}",
            "--db-path",
            str(root / "meili"),
            "--env",
            "development",
            "--no-analytics",
        ]
        with daemon(meili_args, env, root) as process:
            wait_ready(process, lambda: request("GET", "/health"))
            vs_documents = index_notes(request, documents)
            vs = evaluate(vs_search(args.vs, port, env, root), fixture["cases"], documents, corpus, args.repeats)

        memento_args = [args.mementod, "--foreground", "--data-dir", env["MEMENTO_DATA_DIR"]]
        with daemon(memento_args, env, root) as process:
            initial = wait_ready(process, lambda: cli_json(args.memento, ["status", "--json"], env, root))
            if initial["total_chunks"] != 0:
                raise RuntimeError("Isolated Memento store must start empty")
            import_chunks = {}
            for path in sorted(documents):
                receipt = cli_json(args.memento, ["import", "file", str(corpus / path), "--json"], env, root)
                import_chunks[path] = receipt["chunks_imported"]
                if not import_chunks[path]:
                    raise RuntimeError(f"Memento did not import a fixture source: {path}")
            cli_json(args.memento, ["learn", "--json"], env, root, timeout=180)
            learned = cli_json(args.memento, ["status", "--json"], env, root)
            if learned["total_chunks"] != sum(import_chunks.values()):
                raise RuntimeError("Memento chunk count differs from the import receipts")
            memento = evaluate(
                memento_search(args.memento, env, root), fixture["cases"], documents, corpus, args.repeats
            )

    return {
        "label": fixture["label"],
        "fixture_sha256": fixture_hash,
        "build_label": args.build_label,
        "identities": identities,
        "repeats": args.repeats,
        "limit": LIMIT,
        "method": {
            "ranking": "Raw output slots, first gold document; repeated chunks consume slots; MRR truncated at 3.",
            "facts": "Macro mean of source-anchored, whitespace/case-normalized fact matches in unordered excerpts.",
            "full_source_ceiling": "Same fact metric if every returned source were followed to its full text.",
            "latency": "Wall time, warm local services; fresh CLI subprocess plus HTTP for VS or IPC for Memento.",
            "vs_index": "Explicit title/body fields; stock Meilisearch lexical ranking, not production settings.",
            "memento_index": "CLI file import and learn; compact query, maximum 340 characters per excerpt.",
        },
        "ingest": {
            "documents": len(documents),
            "vs_documents": vs_documents,
            "memento_chunks": learned["total_chunks"],
            "memento_embedding_ready": learned.get("runtime_embedding_ready"),
            "memento_chunks_by_source": import_chunks,
            "document_sha256": {path: sha256(body.encode()) for path, body in documents.items()},
        },
        "vs": vs,
        "memento": memento,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--vault-root", type=Path)
    parser.add_argument("--vs", default="/usr/local/bin/vs")
    parser.add_argument("--meilisearch", default="meilisearch")
    parser.add_argument("--memento", default="memento")
    parser.add_argument("--mementod", default="mementod")
    parser.add_argument("--build-label", default="selected binaries; see version and digest")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--report", type=Path, required=True, help="New owner-only JSON path")
    args = parser.parse_args()

    for name in ("vs", "meilisearch", "memento", "mementod"):
        binary = shutil.which(getattr(args, name))
        if binary is None:
            parser.error(f"{name} binary not found")
        setattr(args, name, str(Path(binary).resolve()))
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.report.exists():
        parser.error("--report already exists")
    result = run(args)
    descriptor = os.open(args.report, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
