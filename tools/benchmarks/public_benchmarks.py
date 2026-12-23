"""Fetch, run, and verify Memento's reproducible public retrieval benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path(__file__).with_name("public_benchmarks.json")
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_path(value: str, repository_root: Path = REPOSITORY_ROOT) -> Path:
    path = (repository_root / value).resolve()
    try:
        path.relative_to(repository_root.resolve())
    except ValueError as error:
        raise ValueError(f"manifest path escapes the repository: {value}") from error
    return path


def nested_value(document: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = document
    for part in dotted_path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(dotted_path)
        value = value[part]
    return value


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported public benchmark manifest schema in {path}")
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, dict) or not benchmarks:
        raise ValueError(f"public benchmark manifest has no benchmarks: {path}")

    for name, benchmark in benchmarks.items():
        dataset = benchmark.get("dataset", {})
        runner = benchmark.get("runner", {})
        accepted = benchmark.get("accepted_report", {})
        required_dataset = {
            "path",
            "url",
            "revision",
            "sha256",
            "size_bytes",
            "license",
            "license_url",
        }
        missing = required_dataset - dataset.keys()
        if missing:
            raise ValueError(f"benchmark {name} dataset is missing: {', '.join(sorted(missing))}")
        if not dataset["url"].startswith("https://"):
            raise ValueError(f"benchmark {name} dataset URL must use HTTPS")
        if dataset["revision"] not in dataset["url"]:
            raise ValueError(f"benchmark {name} dataset URL is not pinned to its revision")
        if len(dataset["sha256"]) != 64:
            raise ValueError(f"benchmark {name} dataset SHA-256 is malformed")
        if not isinstance(dataset["size_bytes"], int) or dataset["size_bytes"] < 1:
            raise ValueError(f"benchmark {name} dataset size is malformed")
        if not {"name", "top_k", "default_report"} <= runner.keys():
            raise ValueError(f"benchmark {name} runner metadata is incomplete")
        if not isinstance(accepted.get("equal"), dict) or not isinstance(accepted.get("metrics"), dict):
            raise ValueError(f"benchmark {name} accepted report metadata is incomplete")
    return manifest


def select_benchmark(manifest: Mapping[str, Any], name: str) -> dict[str, Any]:
    try:
        return manifest["benchmarks"][name]
    except KeyError as error:
        choices = ", ".join(sorted(manifest["benchmarks"]))
        raise ValueError(f"unknown benchmark {name!r}; choose one of: {choices}") from error


def _open_download(request: urllib.request.Request) -> BinaryIO:
    return urllib.request.urlopen(request, timeout=120)  # noqa: S310 - pinned HTTPS plus SHA-256


def fetch_dataset(
    benchmark: Mapping[str, Any],
    *,
    repository_root: Path = REPOSITORY_ROOT,
    force: bool = False,
    opener: Callable[[urllib.request.Request], BinaryIO] = _open_download,
) -> Path:
    dataset = benchmark["dataset"]
    destination = repository_path(dataset["path"], repository_root)
    expected = dataset["sha256"]
    expected_size = dataset["size_bytes"]
    if destination.is_file():
        actual = sha256_file(destination)
        if actual == expected and destination.stat().st_size == expected_size:
            print(f"dataset verified: {destination} ({actual})")
            return destination
        if not force:
            raise ValueError(
                f"existing dataset fingerprint differs: {actual} != {expected}; "
                "inspect it, then pass --force only to replace it"
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(dataset["url"], headers={"User-Agent": "memento-public-benchmarks/1"})
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", dir=destination.parent, delete=False
        ) as output:
            temporary_path = Path(output.name)
            downloaded = 0
            with opener(request) as response:
                while block := response.read(DOWNLOAD_CHUNK_BYTES):
                    downloaded += len(block)
                    if downloaded > expected_size:
                        raise ValueError(f"downloaded dataset exceeds pinned size {expected_size}")
                    output.write(block)
        if downloaded != expected_size:
            raise ValueError(f"downloaded dataset size differs: {downloaded} != {expected_size}")
        actual = sha256_file(temporary_path)
        if actual != expected:
            raise ValueError(f"downloaded dataset fingerprint differs: {actual} != {expected}")
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"dataset downloaded and verified: {destination} ({expected})")
    return destination


def verify_report(
    benchmark: Mapping[str, Any],
    report_path: Path,
    *,
    repository_root: Path = REPOSITORY_ROOT,
) -> list[str]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    dataset = benchmark["dataset"]
    dataset_path = repository_path(dataset["path"], repository_root)
    errors: list[str] = []

    if not dataset_path.is_file():
        errors.append(f"dataset is missing: {dataset_path}")
    else:
        actual_dataset_size = dataset_path.stat().st_size
        if actual_dataset_size != dataset["size_bytes"]:
            errors.append(f"dataset size: expected {dataset['size_bytes']!r}, got {actual_dataset_size!r}")
        actual_dataset_sha = sha256_file(dataset_path)
        if actual_dataset_sha != dataset["sha256"]:
            errors.append(f"dataset SHA-256: expected {dataset['sha256']!r}, got {actual_dataset_sha!r}")

    accepted = benchmark["accepted_report"]
    for path, expected in accepted["equal"].items():
        try:
            actual = nested_value(report, path)
        except KeyError:
            errors.append(f"{path}: missing")
            continue
        if actual != expected:
            errors.append(f"{path}: expected {expected!r}, got {actual!r}")

    for path, expected in accepted["metrics"].items():
        try:
            actual = nested_value(report, path)
        except KeyError:
            errors.append(f"{path}: missing")
            continue
        if not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            errors.append(f"{path}: expected {expected!r}, got {actual!r}")
    return errors


def verify_or_raise(
    name: str,
    benchmark: Mapping[str, Any],
    report_path: Path,
    *,
    repository_root: Path = REPOSITORY_ROOT,
) -> None:
    errors = verify_report(benchmark, report_path, repository_root=repository_root)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise ValueError(f"{name} report does not reproduce the accepted baseline:\n{details}")
    print(f"accepted public baseline reproduced: {name} ({report_path})")


def research_binary(repository_root: Path = REPOSITORY_ROOT) -> Path:
    executable = "memento-research.exe" if os.name == "nt" else "memento-research"
    return repository_root / "target" / "release" / executable


def run_benchmark(
    name: str,
    benchmark: Mapping[str, Any],
    *,
    repository_root: Path = REPOSITORY_ROOT,
    report_path: Path | None = None,
    limit: int | None = None,
    skip_build: bool = False,
) -> Path:
    dataset_path = fetch_dataset(benchmark, repository_root=repository_root)
    runner = benchmark["runner"]
    destination = report_path or repository_path(runner["default_report"], repository_root)
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not skip_build:
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-p",
                "mementod",
                "-p",
                "memento-research",
            ],
            cwd=repository_root,
            check=True,
        )
    binary = research_binary(repository_root)
    if not binary.is_file():
        raise FileNotFoundError(f"benchmark binary is missing: {binary}; omit --skip-build")

    command = [
        str(binary),
        "benchmark",
        runner["name"],
        "--dataset",
        str(dataset_path),
        "--top-k",
        str(runner["top_k"]),
        "--report",
        str(destination),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    print("running:", " ".join(command))
    subprocess.run(command, cwd=repository_root, check=True)
    if limit is None:
        verify_or_raise(name, benchmark, destination, repository_root=repository_root)
    else:
        print(f"smoke report written without full-baseline verification: {destination}")
    return destination


def build_parser(benchmark_names: list[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help=argparse.SUPPRESS)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List pinned datasets and accepted fingerprints.")
    list_parser.add_argument("--json", action="store_true", help="Emit the manifest as JSON.")

    fetch_parser = subparsers.add_parser("fetch", help="Download and SHA-256 verify one public dataset.")
    fetch_parser.add_argument("benchmark", choices=[*benchmark_names, "all"])
    fetch_parser.add_argument("--force", action="store_true", help="Replace a mismatched existing dataset.")

    verify_parser = subparsers.add_parser("verify", help="Verify a full report against the accepted baseline.")
    verify_parser.add_argument("benchmark", choices=benchmark_names)
    verify_parser.add_argument("--report", type=Path, required=True)

    run_parser = subparsers.add_parser("run", help="Fetch, build, run, and verify a public benchmark.")
    run_parser.add_argument("benchmark", choices=benchmark_names)
    run_parser.add_argument("--report", type=Path)
    run_parser.add_argument("--limit", type=int, help="Smoke-run N cases; skips accepted-baseline verification.")
    run_parser.add_argument("--skip-build", action="store_true", help="Use the existing release benchmark binary.")
    return parser


def print_manifest(manifest: Mapping[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    for name, benchmark in sorted(manifest["benchmarks"].items()):
        dataset = benchmark["dataset"]
        accepted = benchmark["accepted_report"]["equal"]
        print(
            f"{name}: {benchmark['title']}\n"
            f"  license: {dataset['license']}\n"
            f"  dataset: {dataset['sha256']}\n"
            f"  ranking: {accepted['memento_ranking_sha256']}"
        )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    manifest_path = DEFAULT_MANIFEST
    if raw_argv:
        for index, argument in enumerate(raw_argv[:-1]):
            if argument == "--manifest":
                manifest_path = Path(raw_argv[index + 1])
                break
    manifest = load_manifest(manifest_path)
    names = sorted(manifest["benchmarks"])
    args = build_parser(names).parse_args(raw_argv)
    try:
        if args.command == "list":
            print_manifest(manifest, as_json=args.json)
        elif args.command == "fetch":
            selected = names if args.benchmark == "all" else [args.benchmark]
            for name in selected:
                fetch_dataset(select_benchmark(manifest, name), force=args.force)
        elif args.command == "verify":
            verify_or_raise(args.benchmark, select_benchmark(manifest, args.benchmark), args.report.resolve())
        elif args.command == "run":
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be greater than zero")
            run_benchmark(
                args.benchmark,
                select_benchmark(manifest, args.benchmark),
                report_path=args.report,
                limit=args.limit,
                skip_build=args.skip_build,
            )
    except (FileNotFoundError, OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
