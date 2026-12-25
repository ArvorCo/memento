from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from tools.benchmarks.longmemeval_dense import (
    build_unique_passages,
    passage_embeddings,
    score_ranking,
    selection_fingerprint,
)


class LongMemEvalDenseTests(unittest.TestCase):
    def test_scoring_matches_upstream_discount_convention(self) -> None:
        result = score_ranking([0, 1, 2, 3], {1, 3}, 10)

        self.assertEqual(result["recall_any_at"]["1"], 0.0)
        self.assertEqual(result["recall_any_at"]["3"], 1.0)
        self.assertEqual(result["recall_all_at"]["3"], 0.0)
        self.assertEqual(result["recall_all_at"]["5"], 1.0)
        self.assertAlmostEqual(result["ndcg_at"]["5"], 0.75)

    def test_passages_are_user_only_and_deduplicated(self) -> None:
        session = [
            {"role": "user", "content": "remember cobalt"},
            {"role": "assistant", "content": "assistant noise"},
        ]
        cases = [
            {"haystack_sessions": [session, session]},
            {"haystack_sessions": [[{"role": "user", "content": "other"}]]},
        ]

        passages, case_indices = build_unique_passages(cases)

        self.assertEqual(passages, ["remember cobalt", "other"])
        self.assertEqual(case_indices, [[0, 0], [1]])

    def test_selection_fingerprint_covers_query_labels_and_session_values(self) -> None:
        case = {
            "question_id": "q-1",
            "question_type": "single-session-user",
            "question": "What color?",
            "answer_session_ids": ["answer-1"],
            "haystack_session_ids": ["answer-1"],
            "haystack_sessions": [[{"role": "user", "content": "cobalt"}]],
        }
        original = selection_fingerprint([case], "model", "revision", 10)
        changed = {**case, "question": "Which color?"}

        self.assertNotEqual(original, selection_fingerprint([changed], "model", "revision", 10))
        self.assertNotEqual(original, selection_fingerprint([case], "model", "revision", 5))

    def test_force_reembed_replaces_incompatible_cache_metadata(self) -> None:
        class FakeNumpy:
            float32 = "float32"

            @staticmethod
            def asarray(values: list[object], dtype: object) -> list[object]:
                return values

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "vectors.sqlite3"
            with closing(sqlite3.connect(cache_path)) as cache, cache:
                cache.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                cache.execute(
                    "CREATE TABLE embeddings ("
                    "text_sha256 TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, vector BLOB NOT NULL)"
                )
                cache.execute("INSERT INTO metadata VALUES ('model_revision', 'old')")
                cache.execute("INSERT INTO embeddings VALUES ('stale', 1, X'00000000')")

            passage_embeddings(
                object(),
                [],
                cache_path,
                "model",
                "new",
                1,
                True,
                FakeNumpy(),
            )

            with closing(sqlite3.connect(cache_path)) as cache, cache:
                metadata = dict(cache.execute("SELECT key, value FROM metadata"))
                count = cache.execute("SELECT count(*) FROM embeddings").fetchone()[0]
            self.assertEqual(metadata["model_revision"], "new")
            self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
