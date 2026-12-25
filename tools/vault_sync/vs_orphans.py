"""Persist the ordered path selection for `vs orphans --all --jsonl`."""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path, PurePosixPath

if __package__:
    from .file_lock import exclusive_lock
    from .vs_corpus import atomic_text, settings
else:
    from file_lock import exclusive_lock
    from vs_corpus import atomic_text, settings

SNAPSHOT_VERSION = 1
PAGE_SIZE = 1000  # Match the legacy --all page size.


def request(config, suffix="", payload=None):
    req = urllib.request.Request(
        f"{config['MEILI_URL']}/indexes/{config['INDEX']}{suffix}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {config['MEILI_KEY']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def revision(config):
    index = request(config)
    if index["uid"] != config["INDEX"] or not index["createdAt"] or not index["updatedAt"]:
        raise RuntimeError("legacy index revision unavailable")
    return [index["createdAt"], index["updatedAt"]]


def validate_paths(paths):
    if not isinstance(paths, list):
        raise ValueError("invalid orphan path sequence")
    for path in paths:
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ValueError("invalid orphan path")
        rel = PurePosixPath(path)
        if rel.is_absolute() or ".." in rel.parts or rel.as_posix() != path or rel.suffix.lower() != ".md":
            raise ValueError("unsafe or non-Markdown orphan path")
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate orphan paths")


def fetch_paths(config):
    paths = []
    total = None
    while total is None or len(paths) < total:
        page = request(
            config,
            "/search",
            {
                "q": "",
                "filter": "has_links = false",
                "sort": ["mtime:desc"],
                "limit": PAGE_SIZE,
                "offset": len(paths),
                "attributesToRetrieve": ["path"],
                "showRankingScore": True,
                "showMatchesPosition": True,
            },
        )
        count = page["estimatedTotalHits"]
        hits = page["hits"]
        if type(count) is not int or count < 0 or (total is not None and count != total):
            raise RuntimeError("orphan count changed while paging")
        if len(hits) != min(PAGE_SIZE, count - len(paths)):
            raise RuntimeError("incomplete legacy orphan page")
        total = count
        # Preserve Meili's tie order; sorting or filtering against disk changes the selection.
        paths.extend(hit["path"] for hit in hits)
    validate_paths(paths)
    return paths


def load_snapshot(path, current_revision):
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if snapshot["version"] != SNAPSHOT_VERSION or snapshot["revision"] != current_revision:
            return None
        paths = snapshot["paths"]
        if snapshot["total"] != len(paths):
            return None
        validate_paths(paths)
        return paths
    except (OSError, ValueError, KeyError, TypeError):
        return None


def select_paths(state, config):
    """Reuse the exact sequence only while the authoritative index revision matches."""
    path = state / "orphans.json"
    current_revision = revision(config)
    cached = load_snapshot(path, current_revision)
    if cached is not None and revision(config) == current_revision:
        return cached

    # Serialize cold/stale refreshes and recheck after another process may have published.
    with exclusive_lock(state / "orphans.lock"):
        current_revision = revision(config)
        cached = load_snapshot(path, current_revision)
        if cached is not None and revision(config) == current_revision:
            return cached
        paths = fetch_paths(config)
        if revision(config) != current_revision:
            raise RuntimeError("legacy index changed during orphan refresh; retry")
        atomic_text(
            path,
            json.dumps(
                {
                    "version": SNAPSHOT_VERSION,
                    "revision": current_revision,
                    "total": len(paths),
                    "paths": paths,
                }
            ),
        )
        return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="Existing owner-only state directory")
    parser.add_argument("--vs", type=Path, required=True, help="Legacy vs executable supplying local index settings")
    parser.add_argument("--limit", type=int, help="Return only the first N paths from the complete selection")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    os.umask(0o077)
    try:
        state = args.state.resolve(strict=True)
        info = state.stat()
        # Windows has no owner id to compare, so the check refuses to run there.
        owner = os.getuid() if hasattr(os, "getuid") else None
        if not state.is_dir() or info.st_uid != owner or info.st_mode & 0o077:
            raise RuntimeError("orphan snapshot state must be an owner-only directory")
        paths = select_paths(state, settings(args.vs))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        print("Could not verify the orphan snapshot against the legacy index; no paths returned.", file=sys.stderr)
        return 1
    for path in paths[: args.limit]:
        print(json.dumps({"path": path}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
