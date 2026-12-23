# Agent runtime integration and verification

Memento provides retrieval, not agent scheduling or incident routing. Its daemon
scheduler supports `vault_sync` only. Keep agent schedules in their host, and
make Memento a read-only dependency of the agent turn.

| Runtime | Integration shipped by Memento | Gap to verify |
| --- | --- | --- |
| OpenClaw | Installer target, MCP setup instructions, CLI fallback | Verify tool visibility and CLI PATH in an actual cron executor, not just the shell or gateway registry. |
| Codex and Claude Code | Installer targets, MCP setup instructions, native session import | Register in the correct user/project scope and run a search through the actual host. |
| Droid | Vault feeder session importer | Import support does not configure live MCP. |
| Hermes, Grok, Gemini and OpenCode | Generic CLI or manually configured MCP stdio where supported | No dedicated installer targets or host-level smoke tests. A locally installed CLI does not prove that a remote or isolated bot can reach the daemon. |

Prefer `memento_search_memory` with bounded excerpts; if the tool is absent but
the host can execute locally, use
`memento query 'specific question' --output compact --limit 5`. Daemon, CLI,
and MCP must reach the same store. Explicitly align `MEMENTO_DATA_DIR` when
processes do not share their environment. Preserve source paths and do not
confuse a successful query with a relevant match or a fresh index.

## Non-destructive smoke test

1. Use a temporary `MEMENTO_DATA_DIR` and a separate folder containing one
   synthetic Markdown note with a distinctive phrase.
2. Start a separate `mementod --foreground` without HTTP. Do not stop or restart
   the live daemon. Wait for the isolated endpoint.
3. Run `memento sync folder <fixture-folder>`, `memento learn`, and
   `memento query '<distinctive phrase>' --output compact`. Assert both the
   fixture's path and exact text appear in the same evidence entry.
4. With the same environment, initialize `memento-mcp`, list tools and call
   `memento_search_memory`; require the same path and text. Repeat from each
   target host before labeling its integration verified. Stop only the test
   daemon and remove its temporary fixture.

On macOS with installed Memento 0.2.1: one fixture chunk synced, learning
completed, and CLI and MCP stdio returned the exact synthetic text and path.
That validates the engine and both local interfaces, not host registration.
In the same installation, OpenClaw, Codex, Claude Code, OpenCode and Gemini
did not list Memento in their local MCP registrations. OpenClaw's
`mcp doctor --probe` required offline ownership; the Gateway was left running.
Droid, Hermes and Grok were not functionally verified.

A production status check showed a ready kernel but the feeder's last result
was initially `could not locate repo root containing tools/vault_sync/cli.py`. Read-only
CLI and MCP stdio probes did not return the expected sources among 20 results
per surface. A ready kernel is not a freshness check.

For packaged installations, set `[vault_sync_runner].command` to the installed
feeder's absolute executable path; see [Configuration](CONFIGURATION.md). On
Memento 0.2.1 the scheduler reads this setting at daemon startup, not at each
run. A separate daemon with a minimal `PATH` and working directory outside the
checkout ran the packaged feeder, copied one synthetic Markdown file, and
indexed one chunk. CLI retrieval returned the generated file and exact marker.

Before applying the runner fix, confirm that the configured vault and feeder
source directories are accessible to the daemon. A missing Markdown source can
look empty to the feeder's walk and trigger cleanup when `delete_removed` is
true. In the observed installation both the destination vault and one configured
Markdown root were absent, so the production configuration and store were left
unchanged. After the expected paths are available and the daemon has loaded the
runner, verify its scheduled result and confirm an exact source and excerpt for
a recent in-scope document on both interfaces.

The macOS production recovery used a separate, positively scoped Markdown
mirror and a new source key in the existing semantic store. It left the old
vault and its manifest untouched. The cutover backed up the configuration and
made an offline copy of the index before starting Memento under launchd. Two
scheduled passes added 60 and then 2 files with zero removals. The expected
recent note ranked first through both the CLI and MCP stdio. The end-of-batch
`memento vault index` runs against the mirror with a separate SQLite file; it
publishes only an integrity-checked candidate with zero deletions. A missing
or empty file from the semantic manifest blocks the following semantic pass
rather than pruning it. Memento and SQLite reconciliation remain independent;
a SQLite failure leaves its last good snapshot available.

Start with a bounded allowlist rather than indexing a workspace recursively.
If a service rollback is required, disable the new feeder and restore the
prior daemon configuration before reloading only Memento; do not automatically
restore the old index snapshot over newer, verified state. Retain the previous
vault and the separate SQLite snapshot so the rollback need not delete data.

## Full vault search corpus

Use the [vs corpus feeder](../tools/vault_sync/vs_corpus.py) to build a separate
SQLite vault-search snapshot. It reads the legacy Meili index's path metadata
from loopback in pages, then reads only eligible Markdown files from the
original vault. It does not write to Meili or the original vault. Membership
is the intersection of the current Meili paths and eligible local Markdown;
producer-side additions become eligible after Meili lists them. Existing-file
edits do not wait for Meili to refresh its document body.

The projection rejects symlinks at every path component, checks local ignore
rules and private markers, excludes generated trees, discards frontmatter,
and limits indexed body text to the original `vs` 8,000-character boundary.
It cannot identify unmarked sensitive prose automatically. Keep the source
and state directories disjoint. Point consumers to `current/vault.sqlite3`
under the state directory. A generation becomes current only after its indexed
path set matches the projection and `PRAGMA quick_check` passes. Older
snapshots remain available for operator rollback, not normal search.

Under launchd the full corpus worker runs every five minutes independently of
the semantic daemon. Inspect `last-success.json` for freshness and coverage and
the worker error log for an incomplete pass; the last validated generation
remains current on failure. This broader lexical index does not expand the
semantic store or replace the active Meili consumer. On Unix, an operator may
enable hybrid CLI/MCP retrieval with `mementod --hybrid-vault <state-dir>`.
This attaches the verified lexical snapshot only to the owner-only local
socket, never to the HTTP listener. Evidence labeled `vault-lexical://` comes
from the lexical projection, not the semantic answer. The daemon caps lexical
results, allows one blocking lexical worker, and falls back to semantic
retrieval on lexical errors or overload. To roll back, start the previous
binary or remove the flag; neither index needs to be rebuilt.

### Exact legacy orphan selection

The lexical snapshot does not preserve the legacy orphan definition or tie
order. For the path-only selection used by `vs orphans --all --jsonl`, use the
[orphan snapshot selector](../tools/vault_sync/vs_orphans.py) independently:

```sh
python3 -m tools.vault_sync.vs_orphans --state "$ORPHAN_STATE_DIR" --vs "$(command -v vs)"
```

Use an existing owner-only state directory outside the source vault. This
selector returns JSONL records with a `path` key and preserves the original
selection order, including ties. It refreshes the path snapshot on demand
from the read-only legacy search and reuses it only while the index revision
matches. It never emits stale paths if verification fails. Do not substitute
the native lexical `vault orphans` results for this selection. Leave the
legacy command available as the caller's fallback or rollback.

## Automation failure handoff

Send failures observed by a running agent through the host's internal session
messaging tool when admitted. Include the job ID, occurrence timestamp, failed
step, sanitized error, and what remains incomplete; omit private excerpts.
Confirm acceptance separately from repair. If messaging is definitely absent
or refused, a permitted internal delegation to the same agent is a fallback.
Do not duplicate an uncertain send. If no route confirms acceptance, retain a
pending handoff in run history instead of claiming delivery or falling back to
an external message.

A turn-level handoff cannot cover failure before the turn starts or after the
worker is gone. OpenClaw 2026.11.6 uses channel or webhook destinations for cron
alerts. Its native repair notification goes to an eligible owning conversation;
an arbitrary internal repair recipient is not a cron update field. A host-side
failure receiver with an authorized repair destination and deduplication by
job and occurrence remains a gap. Verify it separately using a synthetic,
no-delivery failure rather than a production job.

An independent run of [the synthetic handoff fixture](../tools/benchmarks/handoff_fixture.json)
on 0.2.1 reproduced 5/8 complete handoffs at top-1 and 8/8 at top-3 after `learn`.
Top-3 still had only 5/8 correct first results in that run, and a simulation
ranked first in both language variants of one case. A hidden OpenClaw test
receiver received only the synthetic incident and the top-3 fixture texts in
retrieval order, not the benchmark oracle. It acknowledged the occurrence,
returned all expected facts with the correct sources for 8/8 positives, used no
conflicting source, and abstained in 2/2 negatives. This verifies receipt and
adoption through internal delegation once, not session messaging, automatic
cron alerting, or generalization to real handoffs.
