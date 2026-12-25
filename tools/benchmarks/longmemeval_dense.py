#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "fastembed==0.8.0",
#   "huggingface-hub==1.28.0",
#   "numpy==2.5.2",
#   "onnxruntime==1.29.0",
#   "tokenizers==0.23.1",
# ]
# ///
"""Compare a Memento LongMemEval report with a CPU-only dense retriever.

The Memento report is the selection manifest: this guarantees that the dense
baseline sees exactly the same questions, user-only session values, relevance
labels, and cutoffs. Passage vectors are cached under the ignored research
directory; queries are always encoded live for honest latency measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CUTOFFS = (1, 3, 5, 10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Official cleaned LongMemEval-S JSON file.")
    parser.add_argument("--memento-report", required=True, help="Memento LongMemEval JSON report to compare.")
    parser.add_argument("--report", required=True, help="Output JSON report.")
    parser.add_argument("--model", default=MODEL_NAME, help="FastEmbed dense model name.")
    parser.add_argument(
        "--model-cache",
        default="research/benchmarks/models",
        help="Local FastEmbed model cache.",
    )
    parser.add_argument(
        "--embedding-cache",
        default=None,
        help="Optional passage-vector SQLite path; derived from the dataset when omitted.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    parser.add_argument("--force-reembed", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return peak / divisor


def load_inputs(dataset_path: Path, memento_report_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    memento_report = json.loads(memento_report_path.read_text())
    if memento_report.get("benchmark") != "LongMemEval-S cleaned":
        raise ValueError("--memento-report is not a LongMemEval-S cleaned report")

    dataset_sha256 = sha256_file(dataset_path)
    if dataset_sha256 != memento_report.get("dataset_sha256"):
        raise ValueError(
            "dataset fingerprint differs from the Memento report: "
            f"{dataset_sha256} != {memento_report.get('dataset_sha256')}"
        )

    all_cases = json.loads(dataset_path.read_text())
    by_id = {case["question_id"]: case for case in all_cases}
    selected = []
    for manifest_case in memento_report["per_case"]:
        question_id = manifest_case["question_id"]
        if question_id not in by_id:
            raise ValueError(f"question {question_id} from report is absent from dataset")
        case = by_id[question_id]
        if len(case["haystack_sessions"]) != manifest_case["haystack_sessions"]:
            raise ValueError(f"session count differs for {question_id}")
        selected.append(case)

    if len(selected) != memento_report["scored_cases"]:
        raise ValueError("selected question count differs from scored_cases")
    return selected, memento_report


def session_texts(case: dict[str, Any]) -> list[str]:
    return [
        " ".join(turn["content"] for turn in session if turn["role"] == "user") for session in case["haystack_sessions"]
    ]


def relevant_indices(case: dict[str, Any]) -> set[int]:
    answers = set(case["answer_session_ids"])
    relevant = {index for index, session_id in enumerate(case["haystack_session_ids"]) if session_id in answers}
    if not relevant:
        raise ValueError(f"no answer_session_ids found in haystack for {case['question_id']}")
    return relevant


def build_unique_passages(cases: list[dict[str, Any]]) -> tuple[list[str], list[list[int]]]:
    passages: list[str] = []
    passage_indices: dict[str, int] = {}
    case_indices: list[list[int]] = []
    for case in cases:
        indices = []
        for text in session_texts(case):
            # Hashing avoids retaining duplicate, sometimes very large filler
            # sessions under multiple dictionary keys.
            key = hashlib.sha256(text.encode()).hexdigest()
            index = passage_indices.get(key)
            if index is None:
                index = len(passages)
                passage_indices[key] = index
                passages.append(text)
            elif passages[index] != text:
                raise RuntimeError("SHA-256 collision while deduplicating passages")
            indices.append(index)
        case_indices.append(indices)
    return passages, case_indices


def selection_fingerprint(cases: list[dict[str, Any]], model_name: str, model_revision: str | None, top_k: int) -> str:
    digest = hashlib.sha256()
    digest.update(b"longmemeval-dense-v2\0")

    def update(value: str) -> None:
        encoded = value.encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)

    update(model_name)
    update(model_revision or "unknown")
    digest.update(top_k.to_bytes(8, "little"))
    for case in cases:
        update(case["question_id"])
        update(case["question_type"])
        update(case["question"])
        for session_id in case["answer_session_ids"]:
            update(session_id)
        digest.update(b"\0haystack\0")
        for session_id, text in zip(case["haystack_session_ids"], session_texts(case), strict=True):
            update(session_id)
            digest.update(hashlib.sha256(text.encode()).digest())
    return digest.hexdigest()


def safe_model_name(model_name: str) -> str:
    return "".join(character.lower() if character.isalnum() else "-" for character in model_name).strip("-")


def default_embedding_cache(model_name: str, dataset_sha256: str) -> Path:
    return Path("research/benchmarks/longmemeval/cache") / (
        f"{safe_model_name(model_name)}-{dataset_sha256[:16]}-user-passages.sqlite3"
    )


def model_metadata(model_name: str, model_cache: Path, text_embedding: Any) -> dict[str, Any]:
    supported = next(
        (entry for entry in text_embedding.list_supported_models() if entry.get("model") == model_name),
        {},
    )
    source = (supported.get("sources") or {}).get("hf")
    revision = None
    if source:
        repo_dir = model_cache / f"models--{source.replace('/', '--').lower()}"
        revision_file = repo_dir / "refs" / "main"
        if revision_file.is_file():
            revision = revision_file.read_text().strip()
    return {
        "name": model_name,
        "source": source,
        "source_revision": revision,
        "dimension": supported.get("dim"),
        "model_size_gb": supported.get("size_in_GB"),
        "license": supported.get("license"),
        "description": supported.get("description"),
    }


def normalize_rows(matrix: Any, np: Any) -> Any:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, np.finfo(matrix.dtype).eps)


def passage_embeddings(
    model: Any,
    passages: list[str],
    cache_path: Path,
    model_name: str,
    model_revision: str | None,
    batch_size: int,
    force_reembed: bool,
    np: Any,
) -> tuple[Any, int, int, float]:
    passage_hashes = [hashlib.sha256(passage.encode()).hexdigest() for passage in passages]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # The connection's own context manager only commits; Windows cannot delete a file still open.
    with closing(sqlite3.connect(cache_path)) as cache, cache:
        cache.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        cache.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "text_sha256 TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, vector BLOB NOT NULL)"
        )
        metadata = dict(cache.execute("SELECT key, value FROM metadata"))
        expected_metadata = {
            "schema_version": "1",
            "model_name": model_name,
            "model_revision": model_revision or "unknown",
            "encoder": "passage_embed",
            "dtype": "float32",
        }
        incompatible = {
            key: (metadata.get(key), value)
            for key, value in expected_metadata.items()
            if metadata.get(key, value) != value
        }
        if incompatible and not force_reembed:
            raise ValueError(f"incompatible embedding cache {cache_path}: {incompatible}")
        if incompatible or force_reembed:
            cache.execute("DELETE FROM embeddings")
        cache.executemany("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", expected_metadata.items())
        cache.commit()

        cached_vectors: dict[str, Any] = {}
        for offset in range(0, len(passage_hashes), 800):
            chunk = passage_hashes[offset : offset + 800]
            placeholders = ",".join("?" for _ in chunk)
            for text_sha256, dimensions, vector in cache.execute(
                f"SELECT text_sha256, dimensions, vector FROM embeddings WHERE text_sha256 IN ({placeholders})",
                chunk,
            ):
                value = np.frombuffer(vector, dtype=np.float32)
                if len(value) != dimensions:
                    raise ValueError(f"corrupt vector {text_sha256} in {cache_path}")
                cached_vectors[text_sha256] = value.copy()

        missing = [
            (text_sha256, passage)
            for text_sha256, passage in zip(passage_hashes, passages, strict=True)
            if text_sha256 not in cached_vectors
        ]
        reused = len(passages) - len(missing)
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset : offset + batch_size]
            vectors = np.asarray(
                list(model.passage_embed([passage for _, passage in batch], batch_size=batch_size)),
                dtype=np.float32,
            )
            vectors = normalize_rows(vectors, np)
            rows = []
            for (text_sha256, _), vector in zip(batch, vectors, strict=True):
                cached_vectors[text_sha256] = vector
                rows.append((text_sha256, len(vector), vector.tobytes()))
            cache.executemany(
                "INSERT OR REPLACE INTO embeddings(text_sha256, dimensions, vector) VALUES (?, ?, ?)",
                rows,
            )
            cache.commit()
            completed = min(offset + len(batch), len(missing))
            if completed % (batch_size * 8) == 0 or completed == len(missing):
                print(f"embedded passages {completed}/{len(missing)} (reused {reused})", flush=True)

    embeddings = np.asarray([cached_vectors[text_sha256] for text_sha256 in passage_hashes], dtype=np.float32)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return embeddings, reused, len(missing), elapsed_ms


def discounted_gain(rank: int, relevance: float) -> float:
    return relevance if rank == 0 else relevance / math.log2(rank + 1)


def ndcg(ranking: list[int], relevant: set[int], cutoff: int) -> float:
    actual = sum(discounted_gain(rank, float(index in relevant)) for rank, index in enumerate(ranking[:cutoff]))
    ideal = sum(discounted_gain(rank, 1.0) for rank in range(min(len(relevant), cutoff)))
    return actual / ideal if ideal else 0.0


def score_ranking(ranking: list[int], relevant: set[int], top_k: int) -> dict[str, Any]:
    relevant_ranks = [rank + 1 for rank, index in enumerate(ranking[:top_k]) if index in relevant]
    recall_any: dict[str, float] = {}
    recall_all: dict[str, float] = {}
    session_recall: dict[str, float] = {}
    ndcg_at: dict[str, float] = {}
    for cutoff in (value for value in CUTOFFS if value <= top_k):
        recalled = set(ranking[:cutoff]) & relevant
        key = str(cutoff)
        recall_any[key] = float(bool(recalled))
        recall_all[key] = float(len(recalled) == len(relevant))
        session_recall[key] = len(recalled) / len(relevant)
        ndcg_at[key] = ndcg(ranking, relevant, cutoff)
    return {
        "relevant_ranks": relevant_ranks,
        "recall_any_at": recall_any,
        "recall_all_at": recall_all,
        "ndcg_at": ndcg_at,
        "session_recall_at": session_recall,
        "reciprocal_rank": 1.0 / relevant_ranks[0] if relevant_ranks else 0.0,
    }


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil((len(ordered) - 1) * quantile)] if ordered else 0.0


def latency_summary(values: list[float]) -> dict[str, float]:
    total = sum(values)
    return {
        "total": total,
        "average": statistics.fmean(values) if values else 0.0,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def system_summary(results: list[dict[str, Any]], latencies: list[float]) -> dict[str, Any]:
    count = len(results)
    metric_names = ("recall_any_at", "recall_all_at", "ndcg_at", "session_recall_at")
    metrics: dict[str, dict[str, float]] = {}
    for metric_name in metric_names:
        totals: dict[str, float] = defaultdict(float)
        for result in results:
            for cutoff, value in result[metric_name].items():
                totals[cutoff] += value
        report_name = "macro_session_recall_at" if metric_name == "session_recall_at" else metric_name
        metrics[report_name] = {cutoff: value / count for cutoff, value in sorted(totals.items())}
    return {
        "cases": count,
        **metrics,
        "mrr": sum(result["reciprocal_rank"] for result in results) / count,
        "query_latency_ms": latency_summary(latencies),
    }


def subtract_metrics(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {cutoff: value - right.get(cutoff, 0.0) for cutoff, value in left.items()}


def compare(memento: dict[str, Any], dense: dict[str, Any], per_case: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "memento_minus_dense": {
            "recall_any_at": subtract_metrics(memento["recall_any_at"], dense["recall_any_at"]),
            "recall_all_at": subtract_metrics(memento["recall_all_at"], dense["recall_all_at"]),
            "ndcg_at": subtract_metrics(memento["ndcg_at"], dense["ndcg_at"]),
            "mrr": memento["mrr"] - dense["mrr"],
        },
        "exclusive_hits_at_5": {
            "memento_only": sum(
                case["memento"]["recall_any_at"]["5"] > case["dense_embedding"]["recall_any_at"]["5"]
                for case in per_case
            ),
            "dense_only": sum(
                case["dense_embedding"]["recall_any_at"]["5"] > case["memento"]["recall_any_at"]["5"]
                for case in per_case
            ),
        },
    }


def ranking_sha256(per_case: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for case in per_case:
        question_id = case["question_id"].encode()
        digest.update(len(question_id).to_bytes(8, "little"))
        digest.update(question_id)
        ranking = case["dense_top_sessions"]
        digest.update(len(ranking).to_bytes(8, "little"))
        for session in ranking:
            digest.update(session.to_bytes(8, "little"))
    return digest.hexdigest()


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    import fastembed
    import huggingface_hub
    import numpy as np
    import onnxruntime
    import tokenizers
    from fastembed import TextEmbedding

    dataset_path = Path(args.dataset).resolve()
    memento_report_path = Path(args.memento_report).resolve()
    cases, memento_report = load_inputs(dataset_path, memento_report_path)
    passages, case_passage_indices = build_unique_passages(cases)
    cache_path = (
        Path(args.embedding_cache)
        if args.embedding_cache
        else default_embedding_cache(args.model, memento_report["dataset_sha256"])
    ).resolve()
    model_cache = Path(args.model_cache).resolve()

    print(f"dense model: {args.model}", flush=True)
    print(f"selected cases: {len(cases)} · unique passages: {len(passages)}", flush=True)
    model_started = time.perf_counter()
    model = TextEmbedding(
        model_name=args.model,
        cache_dir=str(model_cache),
        threads=args.threads,
        providers=["CPUExecutionProvider"],
    )
    model_init_ms = (time.perf_counter() - model_started) * 1000.0
    model_info = model_metadata(args.model, model_cache, TextEmbedding)
    top_k = int(memento_report["top_k"])
    selection_sha256 = selection_fingerprint(cases, args.model, model_info["source_revision"], top_k)
    embeddings, reused_passages, embedded_passages, passage_embedding_ms = passage_embeddings(
        model,
        passages,
        cache_path,
        args.model,
        model_info["source_revision"],
        args.batch_size,
        args.force_reembed,
        np,
    )
    print(
        f"passage vectors: embedded {embedded_passages} · reused {reused_passages} · "
        f"{passage_embedding_ms / 1000:.1f}s",
        flush=True,
    )

    per_case = []
    dense_results = []
    dense_latencies = []
    category_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_latencies: dict[str, list[float]] = defaultdict(list)
    for position, (case, passage_indices_for_case, memento_case) in enumerate(
        zip(cases, case_passage_indices, memento_report["per_case"], strict=True),
        start=1,
    ):
        started = time.perf_counter()
        query = np.asarray(list(model.query_embed([case["question"]], batch_size=1))[0], dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), float(np.finfo(query.dtype).eps))
        scores = embeddings[passage_indices_for_case] @ query
        ranking = np.argsort(-scores, kind="stable").tolist()
        query_ms = (time.perf_counter() - started) * 1000.0
        dense_result = score_ranking(ranking, relevant_indices(case), top_k)
        dense_results.append(dense_result)
        dense_latencies.append(query_ms)
        category_results[case["question_type"]].append(dense_result)
        category_latencies[case["question_type"]].append(query_ms)
        per_case.append(
            {
                "question_id": case["question_id"],
                "question_type": case["question_type"],
                "haystack_sessions": len(passage_indices_for_case),
                "relevant_sessions": len(relevant_indices(case)),
                "memento_top_sessions": memento_case["memento_top_sessions"],
                "dense_top_sessions": ranking[:top_k],
                "memento": memento_case["memento"],
                "dense_embedding": dense_result,
                "dense_query_ms": query_ms,
            }
        )
        if position % 25 == 0 or position == len(cases):
            hits = sum(result["recall_any_at"].get("5", 0.0) for result in dense_results)
            print(f"progress {position}/{len(cases)} · dense any@5 {hits / position * 100:.1f}%", flush=True)

    dense = system_summary(dense_results, dense_latencies)
    by_question_type = {
        category: {
            "memento": memento_report["by_question_type"][category]["memento"],
            "dense_embedding": system_summary(results, category_latencies[category]),
        }
        for category, results in sorted(category_results.items())
    }
    report = {
        "schema_version": 1,
        "benchmark": "LongMemEval-S cleaned",
        "track": "session retrieval",
        "platform": f"{platform.system().lower()}-{platform.machine().lower()}",
        "dataset_file": dataset_path.name,
        "dataset_sha256": memento_report["dataset_sha256"],
        "scored_cases": len(cases),
        "top_k": top_k,
        "protocol": memento_report["protocol"],
        "baseline": {
            "kind": "dense text embedding",
            "implementation": "FastEmbed ONNX CPU",
            "fastembed_version": fastembed.__version__,
            "huggingface_hub_version": huggingface_hub.__version__,
            "numpy_version": np.__version__,
            "onnxruntime_version": onnxruntime.__version__,
            "tokenizers_version": tokenizers.__version__,
            "execution_provider": "CPUExecutionProvider",
            "query_encoder": "query_embed",
            "passage_encoder": "passage_embed",
            "similarity": "cosine",
            "max_input_tokens": 512 if args.model == MODEL_NAME else None,
            **model_info,
        },
        "runtime": {
            "threads": args.threads,
            "batch_size": args.batch_size,
            "model_init_ms": model_init_ms,
            "unique_passages": len(passages),
            "reused_passages": reused_passages,
            "embedded_passages_this_run": embedded_passages,
            "passage_embedding_cache_hit": embedded_passages == 0,
            "passage_embedding_ms_this_run": passage_embedding_ms,
            "peak_rss_mb": peak_rss_mb(),
            "embedding_cache_file": portable_path(cache_path),
            "selection_sha256": selection_sha256,
        },
        "memento_source_report": portable_path(memento_report_path),
        "memento_ranking_sha256": memento_report["memento_ranking_sha256"],
        "dense_ranking_sha256": ranking_sha256(per_case),
        "memento": memento_report["memento"],
        "dense_embedding": dense,
        "comparison": compare(memento_report["memento"], dense, per_case),
        "by_question_type": by_question_type,
        "per_case": per_case,
    }
    return report


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("--batch-size and --threads must be positive")
    report = evaluate(args)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    memento = report["memento"]
    dense = report["dense_embedding"]
    print(f"report: {report_path}")
    print(f"Memento any@5 {memento['recall_any_at']['5'] * 100:.1f}% · dense {dense['recall_any_at']['5'] * 100:.1f}%")
    print(f"Memento nDCG@10 {memento['ndcg_at']['10']:.3f} · dense {dense['ndcg_at']['10']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
