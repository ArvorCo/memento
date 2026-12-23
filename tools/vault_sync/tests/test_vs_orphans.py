import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.vault_sync import vs_orphans


class OrphanSnapshotTests(unittest.TestCase):
    def test_keeps_legacy_tie_order_across_pages(self):
        paths = ["z.md", "a.md", "b.md"]
        pages = [
            {"hits": [{"path": path} for path in paths[:2]], "estimatedTotalHits": 3},
            {"hits": [{"path": paths[-1]}], "estimatedTotalHits": 3},
        ]
        with (
            patch.object(vs_orphans, "PAGE_SIZE", 2),
            patch.object(vs_orphans, "request", side_effect=pages) as request,
        ):
            self.assertEqual(vs_orphans.fetch_paths({}), paths)
            queries = [call.args[2] for call in request.call_args_list]
            self.assertEqual([query["offset"] for query in queries], [0, 2])
            self.assertEqual(queries[0]["sort"], ["mtime:desc"])
            self.assertEqual(queries[0]["filter"], "has_links = false")

    def test_reuses_snapshot_only_at_same_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            with (
                patch.object(vs_orphans, "revision", return_value=["index", "v1"]) as revision,
                patch.object(vs_orphans, "fetch_paths", side_effect=[["z.md", "a.md"], ["b.md"]]) as fetch,
            ):
                self.assertEqual(vs_orphans.select_paths(state, {}), ["z.md", "a.md"])
                self.assertEqual(vs_orphans.select_paths(state, {}), ["z.md", "a.md"])
                fetch.assert_called_once()
                revision.return_value = ["index", "v2"]
                self.assertEqual(vs_orphans.select_paths(state, {}), ["b.md"])
                self.assertEqual(fetch.call_count, 2)

    def test_changed_revision_does_not_publish_or_serve_old_snapshot(self):
        old = {"version": 1, "revision": ["index", "v1"], "total": 1, "paths": ["old.md"]}
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            path = state / "orphans.json"
            path.write_text(json.dumps(old))
            with (
                patch.object(vs_orphans, "revision", side_effect=[["index", "v2"]] * 2 + [["index", "v3"]]),
                patch.object(vs_orphans, "fetch_paths", return_value=["new.md"]),
                self.assertRaisesRegex(RuntimeError, "changed during orphan refresh"),
            ):
                vs_orphans.select_paths(state, {})
            self.assertEqual(json.loads(path.read_text()), old)

    def test_incomplete_pagination_fails_closed(self):
        with (
            patch.object(vs_orphans, "request", return_value={"hits": [], "estimatedTotalHits": 10}),
            self.assertRaisesRegex(RuntimeError, "incomplete legacy orphan page"),
        ):
            vs_orphans.fetch_paths({})

    def test_malformed_and_duplicate_paths_are_rejected(self):
        for paths in (["tree/../a.md"], ["/a.md"], ["a.md", "a.md"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                vs_orphans.validate_paths(paths)
