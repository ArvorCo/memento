#!/usr/bin/env python3
"""Replay read-only vault requests through legacy and native CLIs before cutover."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

READ_COMMANDS = {
    "search",
    "count",
    "stats",
    "facets",
    "orphans",
    "top",
    "recent",
    "links-to",
    "links-from",
    "path",
    "agent",
}


def invoke(binary, arguments):
    result = subprocess.run([*binary, *arguments], capture_output=True, text=True, timeout=30, check=False)
    return result.returncode, result.stdout


def field(value, key):
    for component in key.split("."):
        value = [item[component] for item in value] if isinstance(value, list) else value[component]
    return value


def contract(output, case):
    mode = case["format"]
    if mode == "json":
        value = json.loads(output)
    elif mode == "jsonl":
        value = [json.loads(line) for line in output.splitlines()]
    elif mode == "tsv":
        value = [line.split("\t") for line in output.splitlines()]
        if any(len(row) != 3 for row in value):
            raise ValueError("expected three TSV columns")
    elif mode == "count":
        value = int(output.strip())
    elif mode == "paths":
        value = output.splitlines()
    else:
        raise ValueError("unknown format")
    keys = case.get("keys")
    return {key: field(value, key) for key in keys} if keys else value


def compare(case, legacy, native):
    arguments = case["args"]
    # Require explicit read-only verbs and keep local database selection under harness control.
    if (
        not arguments
        or arguments[0] not in READ_COMMANDS
        or any(arg.split("=")[0] in {"--db", "--root"} for arg in arguments)
    ):
        raise ValueError(f"{case['name']}: use an explicit read-only command and no root/db overrides")
    expected = case.get("exit", 0)
    left, right = (invoke(binary, arguments) for binary in (legacy, native))
    result = {"name": case["name"], "legacy_exit": left[0], "native_exit": right[0]}
    if left[0] != expected or right[0] != expected:
        return {**result, "pass": False, "reason": "unexpected exit code"}
    if expected != 0:
        return {**result, "pass": True}
    try:
        a, b = (contract(value[1], case) for value in (left, right))
    except (ValueError, KeyError, TypeError) as error:
        return {**result, "pass": False, "reason": f"parser contract: {type(error).__name__}"}
    if "required_paths" in case:
        # Relevance contracts permit incidental rank differences, never missing required sources.
        key = case.get("path_field", "hits.path")
        left_paths = a[key] if case.get("keys") else field(a, key)
        right_paths = b[key] if case.get("keys") else field(b, key)
        required = set(case["required_paths"])
        passed = required.issubset(left_paths) and required.issubset(right_paths)
        if case.get("keys"):
            passed = passed and {k: v for k, v in a.items() if k != key} == {k: v for k, v in b.items() if k != key}
        return {**result, "pass": passed, "required_count": len(required)}
    # Hash projections rather than publishing vault data or parser outputs.
    hashes = [
        hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for value in (a, b)
    ]
    return {**result, "pass": a == b, "legacy_digest": hashes[0], "native_digest": hashes[1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memento", default="target/debug/memento")
    parser.add_argument("--vs", default="/usr/local/bin/vs")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True, help="JSON list of consumer cases")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases:
        parser.error("no consumer cases supplied")
    results = [compare(case, [args.vs], [args.memento, "vault", "--db", str(args.db.resolve())]) for case in cases]
    print(json.dumps({"passed": sum(result["pass"] for result in results), "results": results}, indent=2))
    return int(not all(result["pass"] for result in results))


if __name__ == "__main__":
    sys.exit(main())
