from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools.benchmarks.public_benchmarks import (
    DEFAULT_MANIFEST,
    fetch_dataset,
    load_manifest,
    nested_value,
    repository_path,
    select_benchmark,
    verify_report,
)


class Response(io.BytesIO):
    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def fixture_benchmark(payload: bytes) -> dict[str, object]:
    revision = "a" * 40
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "title": "Fixture",
        "dataset": {
            "path": "research/fixture.json",
            "url": f"https://example.invalid/{revision}/fixture.json",
            "revision": revision,
            "sha256": digest,
            "size_bytes": len(payload),
            "license": "MIT",
            "license_url": f"https://example.invalid/{revision}/LICENSE",
        },
        "runner": {
            "name": "fixture",
            "top_k": 5,
            "default_report": "research/reports/fixture.json",
        },
        "accepted_report": {
            "equal": {
                "benchmark": "Fixture",
                "dataset_sha256": digest,
                "memento_ranking_sha256": "b" * 64,
            },
            "metrics": {"memento.recall_at.5": 0.75},
        },
    }


class PublicBenchmarkTests(unittest.TestCase):
    def test_public_manifest_is_pinned_and_complete(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST)

        self.assertEqual(set(manifest["benchmarks"]), {"locomo", "longmemeval"})
        for benchmark in manifest["benchmarks"].values():
            dataset = benchmark["dataset"]
            self.assertIn(dataset["revision"], dataset["url"])
            self.assertEqual(len(dataset["sha256"]), 64)
            self.assertGreater(dataset["size_bytes"], 0)
            self.assertEqual(
                benchmark["accepted_report"]["equal"]["dataset_sha256"],
                dataset["sha256"],
            )

    def test_nested_value_supports_numeric_metric_keys(self) -> None:
        document = {"memento": {"recall_at": {"5": 0.75}}}

        self.assertEqual(nested_value(document, "memento.recall_at.5"), 0.75)

    def test_repository_path_rejects_escape(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "escapes"),
        ):
            repository_path("../private.json", Path(directory))

    def test_fetch_downloads_and_verifies_before_replacing(self) -> None:
        payload = b'{"public": true}\n'
        benchmark = fixture_benchmark(payload)
        requests = []

        def opener(request: object) -> Response:
            requests.append(request)
            return Response(payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = fetch_dataset(benchmark, repository_root=root, opener=opener)

            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(len(requests), 1)
            fetch_dataset(benchmark, repository_root=root, opener=opener)
            self.assertEqual(len(requests), 1, "a valid local dataset should not be downloaded again")

    def test_fetch_preserves_a_mismatched_existing_dataset_without_force(self) -> None:
        payload = b"accepted"
        benchmark = fixture_benchmark(payload)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = repository_path(benchmark["dataset"]["path"], root)
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"user data")

            with self.assertRaisesRegex(ValueError, "--force"):
                fetch_dataset(benchmark, repository_root=root, opener=lambda _request: Response(payload))
            self.assertEqual(destination.read_bytes(), b"user data")

    def test_fetch_rejects_an_oversized_response_without_leaving_a_dataset(self) -> None:
        payload = b"accepted"
        benchmark = fixture_benchmark(payload)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = repository_path(benchmark["dataset"]["path"], root)

            with self.assertRaisesRegex(ValueError, "exceeds pinned size"):
                fetch_dataset(
                    benchmark,
                    repository_root=root,
                    opener=lambda _request: Response(payload + b"unexpected"),
                )
            self.assertFalse(destination.exists())
            self.assertEqual(list(destination.parent.glob(f".{destination.name}.*")), [])

    def test_verify_report_accepts_only_the_fingerprinted_baseline(self) -> None:
        payload = b"dataset"
        benchmark = fixture_benchmark(payload)
        report = {
            "benchmark": "Fixture",
            "dataset_sha256": hashlib.sha256(payload).hexdigest(),
            "memento_ranking_sha256": "b" * 64,
            "memento": {"recall_at": {"5": 0.75}},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = repository_path(benchmark["dataset"]["path"], root)
            dataset_path.parent.mkdir(parents=True)
            dataset_path.write_bytes(payload)
            report_path = root / "report.json"
            report_path.write_text(json.dumps(report))

            self.assertEqual(verify_report(benchmark, report_path, repository_root=root), [])
            report["memento"]["recall_at"]["5"] = 0.74
            report_path.write_text(json.dumps(report))
            errors = verify_report(benchmark, report_path, repository_root=root)
            self.assertEqual(len(errors), 1)
            self.assertIn("memento.recall_at.5", errors[0])

    def test_select_benchmark_reports_valid_choices(self) -> None:
        manifest = {"benchmarks": {"alpha": {}}}

        with self.assertRaisesRegex(ValueError, "alpha"):
            select_benchmark(manifest, "missing")


if __name__ == "__main__":
    unittest.main()
