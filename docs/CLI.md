# Command-Line Reference

> Exact commands for operating the Memento daemon, memory store, feeder, and
> local agent interface.

[← Documentation](README.md) · [Quick start](QUICKSTART.md) ·
[Configuration](CONFIGURATION.md) · [Examples](EXAMPLES.md)

## Installed commands

| Command | Role | Needs `mementod`? |
| --- | --- | ---: |
| `memento` | Initialize, diagnose, import, sync, learn, query, and inspect | Usually |
| `mementod` | Own the local memory store and serve local APIs | — |
| `memento-vault-sync` | Normalize heterogeneous sources into a maintained vault | No |
| `memento-mcp` | Expose bounded memory tools to a local MCP host over `stdio` | Yes |
| `memento-agent-install` | Install/repair the skill and MCP or CLI host integration | No |

Running an operational `memento` command automatically waits for or attempts to
start the daemon. `memento init` and `memento doctor` have their own lifecycle
handling. `memento search` (aliases: `vault`, `vs`) uses a local Tantivy (Lucene
in Rust) document index directly and optionally fuses Memento's learned
eigenvectors via `--semantic` / `--hybrid`.

## `memento`

```text
Usage: memento <COMMAND>

Commands:
  search     High-speed full-text & eigenvector hybrid vault search (aliases: vault, vs)
  init       Generate initial daemon and vault sync config
  doctor     Validate config, feeder paths, and runtime health
  import     Import sessions or files into memory
  sync       Sync an existing source without duplicating content
  query      Query your memories
  status     Show memory status
  learn      Recompute learned spectral signals
  preflight  Build a token-budgeted preflight context pack across all memory planes
  diagnose   Match an error or stack trace against known fixes and related code symbols
  remember   Store a distilled operational memory (command, tool_recipe, error_fix, decision, env_fact, preference, handoff)
  handoff    Save an active working checkpoint for the next agent or session
  ops        List, search, or inspect operational memory & tool cache statistics
  code       Structural code memory (Tree-sitter AST index, symbol search, call/test graph)
  sessions   Agent & bot session traces (T3, Aginus, Entire, Claude, Codex, Droid, Pi, OpenClaw, Antigravity)
  graph      Emit unified knowledge graph (views: vault, code, all — Aginus v2 schema)
  orphans    List orphan Markdown note IDs in a vault
  hygiene    Generate safe vault hygiene suggestions (link_orphan, create_moc, promote_session_note)
```

Use `memento <command> --help` for the contract installed on your machine.

### `memento init`

Creates or reuses the vault, daemon configuration, feeder configuration, and
runtime directories. `memento onboard` is an alias.

```text
Usage: memento init [OPTIONS]

Options:
  --preset <PRESET>          auto, mac, linux, or windows [default: auto]
  --vault-root <PATH>        Vault to create or reuse [default: ~/MementoVault]
  --projects-root <PATH>     Projects / code workspace to create or reuse (alias: --workspace-root)
  --schedule <INTERVAL>      Default feeder interval [default: 8h]
  --force                    Overwrite changed generated config files
```

Examples:

```bash
memento init
memento init --vault-root "$HOME/Documents/MyVault"
memento init --preset linux --schedule 2h
MEMENTO_DATA_DIR=/tmp/memento-demo memento init \
  --vault-root /tmp/memento-demo-vault \
  --force
```

Without `--force`, initialization preserves a config file that differs from the
generated content. This prevents an upgrade from erasing manual source or
scheduler edits.

### `memento doctor`

Validates configuration and live runtime health.

```text
Usage: memento doctor
```

Checks include:

- daemon and feeder TOML syntax
- vault, source, connector, and runner paths
- scheduler interval and job definitions
- daemon reachability and runtime status
- document and database source configuration

Run it after installation, after configuration changes, and before collecting a
bug report.

### `memento import`

Imports a source as new input.

```text
Usage: memento import [OPTIONS] <SOURCE> [PATH]

Sources: claude, codex, file, folder, obsidian
Options: --json
```

| Source | Path | Behavior |
| --- | --- | --- |
| `claude` | Omit | Reads the local Claude session store |
| `codex` | Omit | Reads the local Codex session store |
| `file` | Required | Imports one supported document |
| `folder` | Required | Recursively imports supported files |
| `obsidian` | Required | Imports an Obsidian-compatible vault |

```bash
memento import codex
memento import file ./notes/decision.md
memento import folder ./project-notes --json
memento import obsidian "$HOME/Documents/MyVault"
```

Use `sync` for a source that will be revisited. Import is best for a one-time
load; sync keeps a manifest and reports added, updated, removed, and unchanged
files.

### `memento sync`

Synchronizes a source incrementally.

```text
Usage: memento sync [OPTIONS] <SOURCE> [PATH]

Sources: claude, codex, file, folder, obsidian
Options: --json
```

```bash
memento sync codex
memento sync file ./notes/decision.md
memento sync folder ./project-notes
memento sync obsidian "$HOME/Documents/MyVault" --json
```

The JSON response contains:

```json
{
  "chunks_synced": 42,
  "source_type": "obsidian",
  "removed_chunks": 3,
  "removed_sources": 1,
  "added_files": 2,
  "updated_files": 1,
  "removed_files": 1,
  "unchanged_files": 120,
  "coherence_after": 0.71,
  "eigenvectors_computed": 16
}
```

Numbers above are illustrative; field names are the stable interface for the
current release.

### `memento learn`

Recomputes corpus-derived spectral signals and publishes runtime state.

```text
Usage: memento learn [--json]
```

```bash
memento learn
memento learn --json
```

JSON fields are `coherence_before`, `coherence_after`, and
`eigenvectors_computed`. Learning is local and CPU-bound. It complements direct
lexical retrieval; exact matches do not depend on it.

### `memento query`

Retrieves ranked evidence and composes a grounded extractive answer.

```text
Usage: memento query [OPTIONS] <QUESTION>

Options:
  -l, --limit <N>                    Results [default: 5]
      --output <human|json|compact>  Output mode [default: human]
      --max-content-chars <N>        Per-result compact excerpt [default: 800]
```

```bash
memento query "What did we decide about authentication?"
memento query "ADR-0042" --limit 10
memento query "What changed?" --output compact --max-content-chars 300
memento query "Which source owns this policy?" --output json
```

| Output | Intended consumer | Content |
| --- | --- | --- |
| `human` | Terminal user | Styled answer, confidence, concepts, and evidence |
| `json` | Program needing full evidence | Complete answer and untruncated result content |
| `compact` | Agent or token-sensitive script | Same provenance with bounded excerpts |

Complete JSON has this shape:

```json
{
  "answer": "Grounded text assembled from retrieved evidence.",
  "results": [
    {
      "content": "Full chunk content",
      "score": 0.92,
      "source_path": "/vault/decisions/auth.md",
      "chunk_index": 3
    }
  ],
  "confidence": 0.84,
  "query_tokens": 6,
  "key_concepts": ["authentication"]
}
```

`--max-content-chars` affects compact output only and counts Unicode characters,
not bytes.

### `memento status`

Reports corpus and runtime readiness.

```text
Usage: memento status [--json]
```

Important fields:

| Field | Meaning |
| --- | --- |
| `total_sources`, `total_chunks` | Indexed corpus size |
| `vocabulary_size`, `non_zero_count` | Lexical/matrix footprint |
| `document_graph_edges` | Resolved graph relationships |
| `coherence_score` | Corpus-derived spectral coherence indicator |
| `runtime_manifest_generation` | Published runtime generation |
| `runtime_segment_count` | Durable runtime segments in that generation |
| `runtime_*_ready` | Segment, graph, and learned-signal readiness |
| `active_operation` | In-progress recoverable operation, when present |
| `scheduled_jobs` | Scheduler state and last/next run details |

## `mementod`

```text
Usage: mementod [OPTIONS]

Options:
  --http-port <PORT>       Add an HTTP listener
  --http-host <HOST>       Bind host [default: 127.0.0.1]
  --allow-remote-http      Permit a non-loopback HTTP host
  --data-dir <PATH>        Store path [default: ~/.memento]
  -f, --foreground         Keep the process attached
```

The platform-local endpoint is always created: a Unix socket on macOS/Linux or
a named pipe on Windows. HTTP is additional and opt-in. A non-loopback host is
rejected unless `--allow-remote-http` is explicit; every HTTP route except
`/health` requires a bearer token.

```bash
mementod --foreground
mementod --foreground --data-dir /tmp/memento-demo
mementod --foreground --http-port 8765
```

See [Configuration → HTTP](CONFIGURATION.md#optional-http-api) before exposing a
network listener.

## `memento-vault-sync`

The feeder converts external material into provenance-rich Markdown and
maintains vault links.

```text
Usage: memento-vault-sync [--config PATH] [--json] <COMMAND>
```

> [!CAUTION]
> `--config` and `--json` are global options. They must appear **before** the
> subcommand.

| Command | Purpose |
| --- | --- |
| `init-config` | Generate a platform-aware starter TOML |
| `capabilities` | Report available local converters and enabled sources |
| `sync-markdown` | Incrementally copy configured Markdown trees |
| `import-documents [NAME\|all]` | Convert configured document sources |
| `import-databases [NAME\|all]` | Execute configured read-only queries |
| `import-sessions <CONNECTOR>` | Import `all`, `codex`, `droid`, `claude`, or `chatgpt` |
| `sync-icloud` | Sync configured iCloud folders on macOS |
| `export-apple-notes` | Export Apple Notes on macOS |
| `import-whatsapp` | Convert configured WhatsApp exports |
| `link-vault` | Build hierarchy/topic hubs and navigation blocks |
| `run-all` | Run enabled stages in deterministic pipeline order |

Generate and inspect a config:

```bash
memento-vault-sync init-config \
  --preset auto \
  --output ~/.memento/config/vault_sync.toml \
  --vault-root "$HOME/Documents/MyVault"

memento-vault-sync --config ~/.memento/config/vault_sync.toml capabilities
```

Run selected or complete stages:

```bash
memento-vault-sync --config ~/.memento/config/vault_sync.toml \
  import-documents research

memento-vault-sync --config ~/.memento/config/vault_sync.toml \
  import-sessions all

memento-vault-sync --config ~/.memento/config/vault_sync.toml \
  --json run-all
```

`run-all` order is Markdown → documents → databases → iCloud → Apple Notes →
WhatsApp → AI sessions → wiki linker. JSON mode returns one captured status for
each stage.

## `memento-mcp`

`memento-mcp` accepts no operational arguments. It speaks MCP over standard
input/output and finds the daemon through `MEMENTO_DATA_DIR`, `MEMENTO_SOCKET`
on Unix, or `MEMENTO_PIPE` on Windows.

```bash
memento-mcp --version
codex mcp add memento -- memento-mcp
```

Do not run it interactively and type shell commands into it; an MCP host owns
the process. See the [MCP integration guide](MCP.md).

## Running from a source checkout

| Installed command | Source-checkout equivalent |
| --- | --- |
| `memento …` | `cargo run -p memento-cli -- …` |
| `mementod …` | `cargo run -p mementod -- …` |
| `memento-mcp` | `cargo run -p memento-mcp` |
| `memento-vault-sync …` | `uv run python -m tools.vault_sync.cli …` |

Keep the separator `--` between Cargo arguments and application arguments.

## Environment variables

| Variable | Used by | Purpose |
| --- | --- | --- |
| `MEMENTO_DATA_DIR` | CLI, daemon, MCP | Override the local store root |
| `MEMENTO_SOCKET` | MCP on Unix | Override only the daemon socket path |
| `MEMENTO_PIPE` | CLI, daemon, MCP on Windows | Override the local named-pipe name |
| `MEMENTO_HTTP_TOKEN` | Daemon | Supply HTTP bearer token instead of token file |
| `MEMENTO_VAULT_SYNC_CONFIG` | Feeder | Select feeder TOML without `--config` |
| `MEMENTO_REPO_ROOT` | Scheduler | Resolve a source-checkout feeder runner |
| `RUST_LOG` | Daemon | Configure Rust tracing verbosity |

Database DSN variable names are user-defined through `dsn_env`; see
[Configuration](CONFIGURATION.md#database-sources).

### `memento preflight`, `diagnose`, `remember`, `handoff`, `ops`, and `code`

Universal Operational Memory and Structural Code Memory let agents retrieve
high-signal context within a strict token budget instead of reading whole source
files or repeating failed commands. Full design spec:
[OPERATIONAL_MEMORY_SPEC.md](OPERATIONAL_MEMORY_SPEC.md).

```bash
# Single token-budgeted preflight context pack before starting a task
memento preflight "fix hybrid ranking" --repo memento --budget 1500

# Index a local repository (Rust, TypeScript/TSX, JavaScript, Python) via Tree-sitter AST
memento code index /path/to/repo --repo myrepo

# Index every project under a workspace root; later runs only read what changed
memento code index ~/work --workspace

# Search symbols by identifier, signature, or natural language (returns exact Lstart-Lend + callers + tests)
memento code search "search_hybrid_question" --repo myrepo --limit 5

# Search only the plain-text files (.txt) of the projects, in any language
memento code search "sequía y cosecha de café" --repo myrepo --kind text

# Inspect definitions, callers, callees, and related tests in < 1 ms
memento code graph "search_hybrid_question" --repo myrepo
memento code repos

# Diagnose an error or stack trace against known fixes + related symbols
memento diagnose "memory arena in bytes per thread" --repo myrepo

# Store verified operational memories (secrets are redacted automatically)
memento remember error_fix --repo myrepo --title "Arena floor" --content "Use >= 20 MB per thread" --tags tantivy
memento remember command --repo myrepo --title "Run unit tests" --command "cargo test -p libmemento" --content "Fast core test suite"
memento remember decision --repo myrepo --decision-id search-engine --title "Use Tantivy 0.27" --content "Replaces SQLite FTS5 & Meilisearch"
memento handoff --repo myrepo --title "Next session" --content "Deploy release build and verify"

# Inspect operational memory and tool cache savings
memento ops list --repo myrepo
memento ops search "tantivy" --repo myrepo
memento ops stats
```

Plain-text files (`.txt`) are indexed as prose, not as code. A search without
`--kind` lists up to three matching texts below the symbols, or above them when no
symbol answers the query well; `--kind text` searches the texts alone. Files are
split into passages of whole lines, and each passage is stemmed in the language
detected in it, so one file may mix languages. A query is tried in its own language
and in Portuguese, Spanish, English, French, Italian, and German; accents and
inflection do not matter. Text files above 2 MB, usually datasets and logs, are
counted in the report but not indexed, credential-like values are masked, and
binary files and files with private names are skipped. Texts are brought up to date
by `memento code index`, so schedule it for projects that receive new files.

# Agent & bot session traces (read-only direct indexing — never copies transcripts into your vault)
memento sessions index
memento sessions search "why did we switch to tantivy" --repo memento --limit 5
memento sessions search "quaest" --agent entire --file "quaest-july-audit.py"
memento sessions stats

# Unified 3-view Knowledge Graph (vault, code, all — Aginus v2 schema)
memento graph --vault /path/to/vault --json
memento graph --code /path/to/repo --json
memento graph --vault /path/to/vault --projects /path/to/projects --view all --json
memento orphans --vault /path/to/vault --json
memento hygiene --vault /path/to/vault --json

### `memento search` — high-speed full-text & eigenvector hybrid vault search

Use `memento search` (aliases: `memento vault`, `memento vs`) when you need fast
full-text search over note paths, metadata, tags, filters, or Obsidian links. A
hit is **one note**, not a chunk. Pass `--semantic` (or `--hybrid`) to fuse
Memento's learned eigenvectors from `mementod` directly into the FTS5/BM25F ranker
for conceptual and paraphrase recall. Use `memento query` for grounded extractive
answers and chunk-level memory retrieval. The note index uses SQLite FTS5 with
prefix indexes and BM25F, not Meilisearch, and needs no external service or API key.

```bash
cargo build --release --locked -p memento-cli
target/release/memento search index --root "/path/to/vault" --smart --json
target/release/memento search "release decision" --dir projects --limit 3 --json
target/release/memento search "arquitetura de autenticação" --semantic --limit 5
target/release/memento search links-to "Release Decision" --json
target/release/memento vs agent my-agent --all --jsonl --fields path,title,mtime
```

Use `--db FILE` for an isolated index or a second vault. Otherwise the file is
`vault.sqlite3` under `MEMENTO_DATA_DIR` (default `~/.memento`). If `--root` is
omitted on `index`, the CLI uses `[vault].root` from `daemon.toml`. An existing
database is bound to its canonical source root. The database contains local copies
of Markdown text; put it in the same access boundary as the vault. Dot-prefixed
paths, `node_modules` and symlinks are excluded.

Run `index` again after Markdown changes. It scans paths and file metadata but
only reads and reindexes changed notes, removes deleted paths, and handles a
rename as add+delete in one transaction. It does not rewrite vault notes or their
wikilinks. An unfinished refresh is not visible to readers. A feeder can invoke
`memento vault index --root ROOT --db FILE --json` **once after a successful
Markdown batch**; do not refresh once per file or send chunks to this index.
Rust services can use `libmemento::vault_search::VaultIndex` with the
`vault-search` feature. Existing scheduled jobs are unchanged.

#### Installed `vs` v2 contract

| Area | Supported commands and flags |
| --- | --- |
| Search | Default positional search, explicit `search`, `count QUERY`, and `--count`; `""` browses all notes. `help`, `-h`, `--help`; native command alias `memento vs`. |
| Analytics | `stats`, `facets`, `orphans` (no outgoing links, not zero graph degree), `top` (link count descending), `recent [N]` (mtime descending). |
| Graph and agents | `links-to TITLE_OR_PATH` (backlinks), `links-from PATH` (outgoing targets), `path PATH`, `agent NAME` (matches `agents/NAME` including descendants). `agent` also accepts `agents/NAME`. Wikilink display aliases and heading anchors do not change the link target. |
| Combinable filters | `--dir`, `--subdir`, `--tag`, `--ext`, `--after YYYY-MM-DD`, `--before YYYY-MM-DD`, `--has-links` / `--no-links`, `--min-links`, `--max-links`. Both dates are inclusive local dates. A slash in `--dir` is shorthand for `--subdir`; it matches the indexed first two path components, not an arbitrary-depth prefix. |
| Sort and page | `--sort FIELD:asc\|desc` where FIELD is `mtime`, `links_count` or `size`; `--limit` 0–1000 (default 15), `--offset` (default 0). Explicit `--limit` overrides `recent N`. |
| Output | Human, `--compact`, `--no-color` / `NO_COLOR`, JSON envelope (`--json`), one hit per line (`--jsonl`), `--quiet` / `-q`, and `--tsv` (`path<TAB>title<TAB>local date`). `--fields` accepts `path,title,dir,subdir,tags,mtime,snippet,links_count,size,score`; projecting `mtime` also yields `mtime_iso`. |
| `--all` | For list commands, human/quiet/JSONL/TSV start from offset zero and ignore page size. Bounded `--json` and `links-to` keep their normal pagination, as in the installed CLI. For a path-only agent stream, use `agent NAME --all -q` (bounded agent quiet historically includes a heading). |

The installed executable defines no extra named subcommand aliases beyond
implicit `search`; `-q` and `-h` are flag aliases. In JSON, snippets may contain
bold match markers; use `excerpt` for plain text, and use `path` or
`obsidian_url` for provenance. `stats` omits backend-specific `meili_url`.
TSV/JSON field envelopes are intended for parsers; human text and colors are
not byte-identical.

Ranking is intentionally not advertised as identical. SQLite uses weighted
BM25 over title/body/path, phrase matching, accent folding and last-token
prefix matching. When no hit matches all literal terms inside the requested
filters, the engine tries bounded typo correction (one edit for 5–8 characters,
two for 9 or more; transpositions count as one, first-character changes cost
two) and progressively drops unquoted terms from the right. Each shorter tier
tries literal before corrected terms. It never relaxes quotes, filters, or
numbers via typo correction. Only the first nonempty tier is returned; results
are not padded with weaker matches. Matching the legacy typo settings and scores
exactly is not guaranteed: the local vocabulary caps expansions at eight per
term, Meilisearch may return partial matches alongside exact ones, and the
rankers differ. Ties use path for
deterministic pagination. Counts are exact over the local snapshot and may
differ from a stale or differently configured legacy index. SQLite searches the
whole indexed body; legacy ingestion truncates the searchable body and link
list. The note parser accepts common frontmatter tag lists, not arbitrary
YAML. Frontmatter aliases are not a separate lookup field. Only Markdown is
indexed.

Reproduce the document-level contract experiment (the legacy comparator alone
runs an isolated Meilisearch instance on loopback):

```bash
cargo build --locked -p memento-cli
uv run python tools/benchmarks/vault_vs_compat.py --vs /path/to/vs
uv run python tools/benchmarks/vault_vs_compat.py --native-only
uv run python tools/benchmarks/vault_relevance.py --vs /path/to/vs
```

#### Verify consumers before replacing legacy search

Keep the legacy executable, index, and writers running. Build an independent
native index from the same Markdown snapshot. Verify that the two sides indexed
the same paths and revisions before treating differences as ranking regressions.

Run `uv run python tools/benchmarks/vault_consumer_shadow.py --db /path/to/shadow.sqlite3 --cases /path/to/private-cases.json`.
Each JSON case supplies `name`, explicit read-only `args`, and `format`
(`json`, `jsonl`, `tsv`, `paths`, or `count`). Optional `keys` specify the
consumer's actual projection (for example `hits.path`, `total`, and `offset`);
`required_paths` allows ranking differences without permitting missing gold
sources. Use `exit` for failure cases. Reports omit raw output.

Require strict equality for parsed metadata, counts, sort, paging and failure
behavior on a matched snapshot. Compare the consumer's final artifact as well
as its CLI input. For ranked queries use independently labeled required sources,
Top 1/Top 3/MRR, and no-result checks, not engine score equality. Direct
HTTP/SDK clients are not protocol-compatible with the native CLI; migrate each
caller or verify an explicit adapter before switching it. Never redirect the
legacy port. Switch one caller at a time via a configurable executable and
keep `/usr/local/bin/vs` usable for immediate rollback. Revert the caller on a
freshness, parser, required-source or latency regression.

### `memento graph`, `orphans`, `hygiene`, and `capabilities` (v0.4.0+)

Conforms to `contracts/orchestrator/v2/vault-graph.schema.json`.

```bash
memento graph --vault <PATH> --json
memento graph --vault <PATH> --max-nodes 5000 --json
memento graph --vault <PATH> --no-hygiene --json
memento graph --vault <PATH> --no-cache --json
memento graph --code <REPO_PATH> --max-nodes 120 --json
memento graph --vault <PATH> --projects <WORKSPACE> --view all --json
memento orphans --vault <PATH> --json
memento hygiene --vault <PATH> --json
memento capabilities --json
memento onboard --discover --json
```

- Degrees, `orphanNodeIds`, and `hygieneSuggestions` are always computed over the entire vault (no silent 5,000-note cut).
- When `--max-nodes <N>` truncates the output, the JSON snapshot adds optional fields `truncated: true`, `totalNodes`, and `totalEdges`.
- Notes with invalid UTF-8 are read with lossy replacement and reported in optional `warnings` instead of being silently dropped.
- Uses an external incremental per-file cache (`~/.memento/cache/vault_graph/`) and never writes inside the vault directory.
- Supports Obsidian frontmatter `title`, multiline YAML `tags:` and `aliases:`, relative Markdown note links (with `%20` decoding), and ignores links inside fenced or inline code.

