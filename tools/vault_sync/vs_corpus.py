"""Refresh a local Markdown projection of the live vs corpus, without writing to it."""

import argparse
import ast
import errno
import fnmatch
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from collections import Counter
from contextlib import closing
from pathlib import Path, PurePosixPath

if __package__:
    from .file_lock import exclusive_lock
else:
    from file_lock import exclusive_lock

GENERATED = {
    "node_modules",
    "target",
    "dist",
    "build",
    "vendor",
    "coverage",
    "tmp",
    "temp",
    "__pycache__",
    "generated",
    "_generated",
}
PRIVATE = {
    "private",
    "_private",
    "privado",
    "privados",
    "personal",
    "secrets",
    "credentials",
    "confidential",
    "restricted",
    "noindex",
}
PRIVATE_FIELD = re.compile(
    r"(?im)^\s*(?:(?:private|noindex|do_not_index|confidential|exclude_from_search)"
    r"\s*:\s*(?:true|yes|on|1)\b|(?:index|searchable|include_in_index)\s*:\s*(?:false|no|off|0)\b"
    r"|(?:visibility|privacy|access)\s*:\s*['\"]?(?:private|restricted|personal|confidential)\b)"
)
PRIVATE_TAG = re.compile(
    r"(?im)^\s*(?:tags\s*:[^\n]*|-\s+|#)(?:\s|\[|,|#|['\"])*"
    r"(?:noindex|private|confidential|privado|restricted)\b"
)
PRIVATE_MARKER = re.compile(r"(?i)<!--\s*(?:noindex|private|do.not.index)\s*-->")


VOICER_COLLECTION = "projects/radiocafe"


def settings(vs):
    values = {}
    for node in ast.parse(vs.read_text()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in {"MEILI_URL", "MEILI_KEY", "INDEX"}:
            values[target.id] = ast.literal_eval(node.value)
    if values["MEILI_URL"] != "http://127.0.0.1:7700" or values["INDEX"] != "vault":
        raise RuntimeError("vs endpoint is not the expected local vault")
    return values


def paths_from_vs(vs):
    config = settings(vs)
    paths = set()
    offset = 0
    total = None
    while total is None or offset < total:
        params = urllib.parse.urlencode({"fields": "path", "limit": 1000, "offset": offset})
        req = urllib.request.Request(
            config["MEILI_URL"] + "/indexes/vault/documents?" + params,
            headers={"Authorization": "Bearer " + config["MEILI_KEY"]},
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            page = json.load(response)
        if total is None:
            total = page["total"]
        if page["total"] != total or not page["results"]:
            raise RuntimeError("vs corpus changed during pagination; retry")
        for row in page["results"]:
            paths.add(row["path"])
        offset += len(page["results"])
    if len(paths) != total:
        raise RuntimeError("vs snapshot incomplete or contains duplicate paths")
    return paths


def ignore_patterns(source):
    rules = []
    for name in (".mementoignore", ".obsidianignore"):
        path = source / name
        if path.is_symlink():
            raise RuntimeError("vault ignore file unexpectedly symlinked")
        if path.is_file():
            for line in path.read_text().splitlines():
                rule = line.strip()
                if rule and not rule.startswith(("#", "!", "\\#")):
                    rules.append(rule.strip("/"))
    return rules


def excluded(rel, rules):
    parts = rel.parts
    if any(part.startswith(".") for part in parts):
        return "hidden"
    lowered = {part.casefold() for part in parts}
    if lowered & GENERATED:
        return "generated"
    if lowered & PRIVATE or any(PurePosixPath(part).stem.casefold() in PRIVATE for part in parts):
        return "private_path"
    private_component = r"(?:^|[-_. ])(?:private|privado|noindex|secrets|credentials|confidential)(?:[-_. ]|$)"
    if any(re.search(private_component, part, re.I) for part in parts):
        return "private_path"
    for rule in rules:
        if "/" in rule:
            if any(fnmatch.fnmatchcase("/".join(parts[:end]), rule) for end in range(1, len(parts) + 1)):
                return "ignore_rule"
        elif any(fnmatch.fnmatchcase(part, rule) for part in parts):
            return "ignore_rule"
    return None


def read_body(source_fd, rel, *, full_body=False):
    # Refuse symlinks at every component, including under concurrent rename.
    fd = os.dup(source_fd)
    try:
        for part in rel.parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
        opened = os.open(rel.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(opened, "rb") as note:
            before = os.fstat(note.fileno())
            if not stat.S_ISREG(before.st_mode):
                return "not_regular", None
            raw = note.read() if full_body else note.read(128 * 1024)
            after = os.fstat(note.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("source changed during collection; retry")
    except FileNotFoundError:
        return "missing", None
    except NotADirectoryError:
        return "symlink_or_not_directory", None
    except OSError as error:
        if error.errno == errno.ELOOP:
            return "symlink_or_not_directory", None
        raise
    finally:
        os.close(fd)

    text = raw.decode("utf-8-sig", errors="replace")
    body = text
    if text.splitlines()[:1] == ["---"]:
        sections = re.split(r"(?m)^---\s*$", text, maxsplit=2)
        if len(sections) != 3:
            return "unclosed_frontmatter", None
        front, body = sections[1:]
        if PRIVATE_FIELD.search(front) or PRIVATE_TAG.search(front):
            return "private_frontmatter", None
    if PRIVATE_MARKER.search(text) or re.search(r"(?im)^\s*#(?:noindex|private|privado)\b", body):
        return "private_marker", None
    # Other consumers retain the existing vs body limit.
    payload = (body if full_body else body[:8000]).encode("utf-8")
    if not payload.strip():
        return "empty", None
    return None, payload


def atomic_text(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".state-", delete=False) as output:
        output.write(content.encode())
        name = output.name
    os.replace(name, path)


def fetch_to_mirror(source, destinations, pending, old_mirror, counters, recheck, *, full_body=False):
    rules = ignore_patterns(source)
    changed = set()
    manifest = set()
    root_fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for path in sorted(destinations):
            rel = PurePosixPath(path)
            if not rel.parts or rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".md":
                counters["unsafe_or_non_markdown"] += 1
                continue
            reason = excluded(rel, rules)
            if reason:
                counters[reason] += 1
                continue
            reason, data = read_body(root_fd, rel, full_body=full_body)
            if reason:
                counters[reason] += 1
                continue
            previous = old_mirror / rel if old_mirror else None
            if path == recheck or not previous or not previous.is_file() or previous.read_bytes() != data:
                dest = pending / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                changed.add(path)
            manifest.add(path)
            counters["eligible"] += 1
    finally:
        os.close(root_fd)
    return manifest, changed


def paths_in_database(path):
    if not path.is_file():
        return set()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return {row[0] for row in db.execute("select path from notes")}


def voicer_admission(state):
    pointer = state / "current"
    if not pointer.is_symlink():
        raise RuntimeError("Voicer requires the existing authorized generation")
    generation = pointer.resolve(strict=True)
    if generation.parent != state:
        raise RuntimeError("authorized pointer escapes generation store")
    database = generation / "vault.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("select path from notes where lower(subdir) = ?", (VOICER_COLLECTION,))
        paths = {path for (path,) in rows if "/".join(PurePosixPath(path).parts[:2]).casefold() == VOICER_COLLECTION}
    if not paths:
        raise RuntimeError("authorized Voicer collection is empty")
    return generation, paths


def clone_database(old, new, root, linked):
    # Prefer APFS copy-on-write; fall back to a SQLite snapshot on other volumes.
    if subprocess.run(["/bin/cp", "-c", str(old), str(new)], capture_output=True).returncode:
        with (
            closing(sqlite3.connect(old.as_uri() + "?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(new)) as candidate,
        ):
            source.backup(candidate)
    # Every generation has its own real root. Rebase the staged database only.
    with closing(sqlite3.connect(new)) as candidate, candidate:
        cursor = candidate.execute("update vault set root = ?", (str(root),))
        if cursor.rowcount != 1:
            raise RuntimeError("unexpected vault ownership metadata")

        sample = candidate.execute("select fingerprint from notes limit 1").fetchone()
        if sample and re.fullmatch(r"(?:v2:)?SystemTime \{ tv_sec: \d+, tv_nsec: \d+ \}:\d+:\d+:\d+:\d+", sample[0]):
            prefix = "v2:" if sample[0].startswith("v2:") else ""

            # A hard link changes ctime without changing bytes. The source of
            # truth is the equality check before linking, not this timestamp.
            def fingerprints():
                for path in linked:
                    metadata = (root / path).stat()
                    ms, mn = divmod(metadata.st_mtime_ns, 1_000_000_000)
                    cs, cn = divmod(metadata.st_ctime_ns, 1_000_000_000)
                    stamp = f"{prefix}SystemTime {{ tv_sec: {ms}, tv_nsec: {mn} }}"
                    value = f"{stamp}:{metadata.st_size}:{metadata.st_ino}:{cs}:{cn}"
                    yield value, path

            candidate.executemany("update notes set fingerprint = ? where path = ?", fingerprints())


def publish(source, base, binary, vs, *, voicer_authorized_state=None):
    started = time.monotonic()
    assertions = Counter()
    live = base / "current"
    if live.exists() and not live.is_symlink():
        raise RuntimeError("current pointer is not a symlink")
    old = live.resolve() if live.is_symlink() else None
    if old and old.parent != base:
        raise RuntimeError("current pointer escapes generation store")
    free = shutil.disk_usage(base).free
    if free < 8 * 2**30:
        raise RuntimeError("insufficient disk reserve")
    full_body = voicer_authorized_state is not None
    if full_body:
        authorized_generation, corpus = voicer_admission(voicer_authorized_state)
    else:
        corpus = paths_from_vs(vs)
    request = base / "operator-recheck.json"
    recheck = json.loads(request.read_text())["path"] if request.is_file() else None
    assertions["authorized_voicer_paths" if full_body else "vs_paths"] = len(corpus)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=base) as temp:
        stage = Path(temp)
        generation = base / f"snapshot-{time.time_ns()}"
        projected = stage / "markdown"
        projected.mkdir()
        manifest, changed = fetch_to_mirror(
            source,
            corpus,
            projected,
            old / "markdown" if old else None,
            assertions,
            recheck,
            full_body=full_body,
        )
        prior = paths_in_database(old / "vault.sqlite3") if old else set()
        if len(manifest) != assertions["eligible"] or len(manifest) < 0.80 * len(corpus):
            raise RuntimeError("corpus coverage unexpectedly low; retained prior generation")
        if recheck and recheck not in changed:
            raise RuntimeError("operator recheck is no longer eligible")
        assertions["projected_updates"] = len(changed)
        pilot_roots = ("council/tasks/", "daily-notes/", "plans/")
        assertions["updated_outside_pilot"] = sum(not path.startswith(pilot_roots) for path in changed)
        assertions["retained_only_in_prior_snapshot"] = len(prior - manifest)
        refresh = not old or changed or prior != manifest
        if refresh:
            # The CLI binds each DB to an absolute root; build a verified new
            # generation, then atomically update the consumer-facing pointer.
            if old:
                for path in sorted(manifest - changed):
                    destination = projected / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.link(old / "markdown" / path, destination)
            generation.mkdir(mode=0o700)
            os.replace(projected, generation / "markdown")
            db = generation / "vault.sqlite3"
            if old:
                clone_database(old / "vault.sqlite3", db, generation / "markdown", (manifest & prior) - changed)
            cmd = [str(binary), "vault", "--root", str(generation / "markdown"), "--db", str(db), "--json", "index"]
            stats = json.loads(subprocess.check_output(cmd, text=True, timeout=300))
            if stats["deleted"] != len(prior - manifest) or paths_in_database(db) != manifest:
                raise RuntimeError("database paths differ from validated projection")
            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
                if conn.execute("pragma quick_check").fetchone() != ("ok",):
                    raise RuntimeError("SQLite integrity check failed")
            assertions["db_added"] = stats["added"]
            assertions["db_updated"] = stats["updated"]
            assertions["db_unchanged"] = stats["unchanged"]
            link = stage / "current"
            link.symlink_to(generation.name, target_is_directory=True)
        if full_body and (voicer_authorized_state / "current").resolve() != authorized_generation:
            raise RuntimeError("authorized generation changed; retry refresh")
        if refresh:
            os.replace(link, live)
        result = dict(
            assertions,
            seconds=round(time.monotonic() - started, 2),
            indexed=len(manifest),
            updated_at_unix=int(time.time()),
        )
        if full_body:
            result["projection"] = "voicer-full-body"
            result["generation"] = live.readlink().name
            result["authorized_generation"] = authorized_generation.name
        atomic_text(base / "last-success.json", json.dumps(result, sort_keys=True) + "\n")
        if recheck:
            os.replace(request, base / f"recheck-completed-{time.time_ns()}.json")
        print(json.dumps(result, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    admission = parser.add_mutually_exclusive_group(required=True)
    admission.add_argument("--vs", type=Path)
    admission.add_argument(
        "--voicer-authorized-state",
        type=Path,
        help="project full bodies only for RadioCafe paths admitted by this existing capped store",
    )
    args = parser.parse_args()
    source, base = args.source.resolve(strict=True), args.state.resolve(strict=True)
    if base.is_relative_to(source) or source.is_relative_to(base):
        raise RuntimeError("source and state must be disjoint")
    authorized = args.voicer_authorized_state
    if authorized:
        authorized = authorized.resolve(strict=True)
        if base.is_relative_to(authorized) or authorized.is_relative_to(base):
            raise RuntimeError("Voicer projector must use a separate generation store")
    os.umask(0o077)
    with exclusive_lock(base / "worker.lock", wait=False):
        publish(source, base, args.binary, args.vs, voicer_authorized_state=authorized)


if __name__ == "__main__":
    main()
