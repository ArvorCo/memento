"""Black-box handoff benchmark for the installed Memento CLI and daemon."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path


def cli(args, env):
    result = subprocess.run(["memento", *args], env=env, capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"memento {args[0]} failed")
    return result.stdout.strip()


def normalized(text):
    return unicodedata.normalize("NFC", " ".join(text.casefold().split()))


def evaluate(cases, limit, env):
    results = {}
    for case in cases:
        started = time.perf_counter()
        response = json.loads(
            cli(
                ["query", "--limit", str(limit), "--output", "compact", "--max-content-chars", "600", case["query"]],
                env,
            )
        )
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        gold = case["gold"]
        ranked = []
        first_ranks = {}
        observed_facts = set()
        for rank, item in enumerate(response["evidence"], start=1):
            name = Path(item["path"]).name
            ranked.append({"source": name, "chunk": item["chunk"], "score": item["score"]})
            if name in gold:
                first_ranks.setdefault(name, rank)
                for fact in gold[name]:
                    if normalized(fact) in normalized(item["excerpt"]):
                        observed_facts.add((name, fact))
        row = {
            "evidence": ranked,
            "confidence": response["confidence"],
            "latency_ms": elapsed,
            "answer": response["answer"],
        }
        if gold:
            fact_count = sum(map(len, gold.values()))
            ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(limit, len(gold)) + 1))
            row.update(
                hit_at_1=1 in first_ranks.values(),
                recall=len(first_ranks) / len(gold),
                reciprocal_rank=1 / min(first_ranks.values()) if first_ranks else 0,
                ndcg=sum(1 / math.log2(rank + 1) for rank in first_ranks.values()) / ideal_dcg,
                fact_coverage=len(observed_facts) / fact_count,
                conflict_at_1=bool(ranked and ranked[0]["source"] in case.get("conflicts", [])),
            )
        else:
            row["empty_retrieval"] = not ranked
            row["contextual_negative"] = case.get("contextual_negative", False)
        results[case["id"]] = row

    positives = [row for row in results.values() if "recall" in row]
    metrics = {
        key: statistics.mean(row[key] for row in positives)
        for key in (
            "hit_at_1",
            "recall",
            "reciprocal_rank",
            "ndcg",
            "fact_coverage",
            "conflict_at_1",
        )
    }
    metrics["complete_handoffs"] = sum(row["fact_coverage"] == 1 for row in positives)
    metrics["median_cli_latency_ms"] = statistics.median(row["latency_ms"] for row in results.values())
    return {"metrics": metrics, "cases": results}


def wait_ready(daemon, env):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and daemon.poll() is None:
        try:
            return json.loads(cli(["status", "--json"], env))
        except RuntimeError:
            time.sleep(0.1)
    raise RuntimeError("isolated Memento daemon did not start")


def run(fixture_path, limit):
    data = fixture_path.read_bytes()
    fixture = json.loads(data)
    with tempfile.TemporaryDirectory(prefix="memento-handoff-", dir="/tmp") as temp:
        root = Path(temp)
        corpus = root / "corpus"
        corpus.mkdir()
        for filename, content in fixture["documents"].items():
            if Path(filename).name != filename or not filename.endswith(".md"):
                raise ValueError(f"Invalid document name: {filename}")
            (corpus / filename).write_text(content + "\n", encoding="utf-8")

        store = root / "store"
        env = {key: value for key, value in os.environ.items() if not key.startswith("MEMENTO_")}
        env["MEMENTO_DATA_DIR"] = str(store)
        version = cli(["--version"], env)
        daemon_version = subprocess.check_output(["mementod", "--version"], text=True).strip()

        with (root / "daemon.log").open("w+") as log:
            daemon = subprocess.Popen(
                ["mementod", "--foreground", "--data-dir", str(store)],
                env=env,
                stdout=log,
                stderr=log,
            )
            try:
                initial = wait_ready(daemon, env)
                if initial["total_chunks"]:
                    raise RuntimeError("new isolated store is not empty")
                cli(["import", "folder", str(corpus), "--json"], env)
                imported = json.loads(cli(["status", "--json"], env))
                if imported["total_chunks"] < len(fixture["documents"]):
                    raise RuntimeError("fixture corpus did not finish importing")
                before = evaluate(fixture["cases"], limit, env)
                cli(["learn", "--json"], env)
                learned = json.loads(cli(["status", "--json"], env))
                after = evaluate(fixture["cases"], limit, env)
            except Exception:
                log.seek(0)
                print(log.read()[-6000:], file=sys.stderr)
                raise
            finally:
                if daemon.poll() is None:
                    daemon.terminate()
                    try:
                        daemon.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        daemon.kill()
                        daemon.wait()

    return {
        "cli": version,
        "daemon": daemon_version,
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "documents": len(fixture["documents"]),
        "query_count": len(fixture["cases"]),
        "k": limit,
        "before_learn": {
            "chunks": imported["total_chunks"],
            "embedding_ready": imported["runtime_embedding_ready"],
            **before,
        },
        "after_learn": {
            "chunks": learned["total_chunks"],
            "embedding_ready": learned["runtime_embedding_ready"],
            **after,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("handoff_fixture.json"))
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    print(json.dumps(run(args.fixture, args.limit), indent=2))


if __name__ == "__main__":
    main()
