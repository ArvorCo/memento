---
name: memento-runtime
description: Install, configure, operate, and troubleshoot the local-first Memento memory system. Use when a user asks to install Memento, connect Codex, Claude Code, OpenClaw, or another agent through MCP or CLI, initialize an Obsidian vault or document collection, ingest or synchronize sources, learn, search memory, inspect evidence, or diagnose retrieval quality.
---

# Memento Runtime

Operate Memento as a local, evidence-first memory system. Keep source material
and the memory store on the user's machine unless the user explicitly chooses a
remote workflow.

## Choose the access surface

Memento runs as a unified local engine combining **Tantivy (Lucene in Rust) + Tree-sitter AST Code Memory + Operational Memory + learned Eigenvectors + Wikilink/Call Graphs + Reciprocal Rank Fusion (RRF)**. Do not start or query legacy Meilisearch (`localhost:7700`).

Use this priority order (know **when** to call Memento vs direct text search):

1. **Resuming work, decisions, known errors, or conceptual questions without a filename** — run **preflight** to get a single strictly token-budgeted context pack (active handoffs, known pitfalls, top 1–3 masked code snippets + compact 1-liners, verified commands, decisions, and vault notes):
   - MCP: `memento_preflight(task, repo, token_budget: 1500)` (compact text by default; pass `verbose: true` only when you need structured arrays)
   - CLI: `memento preflight "<task>" --repo <repo> --budget 1500`
2. **Conceptual / cross-language code lookup (20+ languages: Rust, Swift, Kotlin, TS/JS, Python, Go, Java, C/C++, Ruby, C#, PHP, Scala, Haskell, R, Julia, Lean 4, SQL, Shell, Markdown)**:
   - MCP: `memento_search_code`, `memento_code_graph`
   - CLI: `memento code search "<query>" --repo <repo>`, `memento code graph "<symbol>"`
   - Plain-text files (`.txt`: scripts, transcripts, articles) of the same projects are searched too, in any language; use `kind: "text"` / `--kind text` for them alone.
   - Top 1–3 hits include masked source snippets with `path:line`; read only the returned range when more context is needed.
   - **For a known exact identifier or filename**, direct local text search (`rg`/`grep`) is already fast and does not need a Memento round-trip.
3. **When any build, test, or command fails**, diagnose immediately before blind retries:
   - MCP: `memento_diagnose(error, repo)`
   - CLI: `memento diagnose "<error>" --repo <repo>`
4. **For vault notes, decisions, and history**:
   - MCP: `memento_search_memory`, `memento_get_document`, `memento_get_status`
   - CLI (`vs` == `memento search`): `vs "<query>" --limit 5`, `vs "<query>" --semantic --limit 5`, `memento query "<question>" --limit 5 --output compact`
5. **After solving a non-trivial bug, discovering a verified command/recipe, making a decision, or pausing work**, persist it (secrets are redacted automatically):
   - MCP: `memento_remember(...)`, `memento_tool_cache(action: "get"|"put", ...)`
   - CLI: `memento remember <kind> --title "..." --content "..." [--repo ...] [--command ...]`, `memento handoff --title "..." --content "..." --repo <repo>`
6. **Lean MCP profile & local telemetry**:
   - Start `memento-mcp --profile minimal` (or `MEMENTO_MCP_PROFILE=minimal`) on clients that preload every tool schema to expose only the 5 core tools (`memento_preflight`, `memento_search_code`, `memento_code_graph`, `memento_search_memory`, `memento_remember`, ~917 tokens total).
   - Inspect privacy-safe call telemetry (tool, session, real tokens sent, cited paths, latency — never query text) with `memento ops stats --json`.
7. Use `memento-vault-sync` only for heterogeneous source conversion or feeder workflows.
8. Use repository commands such as `cargo run` only when developing Memento itself from a source checkout.

Never assume MCP is configured merely because `memento-mcp` is installed.
Never assume the CLI can see the same store as MCP when `MEMENTO_DATA_DIR`
differs between processes.

For a new agent host, verify a read-only search from the actual runtime, not
only that the server binary or connector is installed. Session importers do
not register MCP servers. Use the shared local CLI when the host allows local
execution but does not expose MCP; do not assume a hosted bot can reach a
local socket. See [Agent runtime integration](../../../docs/AGENT_RUNTIME_INTEGRATION.md)
for the runtime matrix and isolated verification loop.

Check feeder health separately from query readiness. A query can succeed
against a stale index; verify a known recent source before using retrieval
for time-sensitive automation.

## Bootstrap or repair installation

Identify the operating system, then check the installation first.

macOS/Linux:

```bash
command -v memento
command -v mementod
command -v memento-mcp
memento --version
```

Windows PowerShell:

```powershell
Get-Command memento,mementod,memento-mcp -ErrorAction SilentlyContinue
memento --version
```

If any core binary is missing, follow the repository's agent installation
contract:

```text
https://github.com/ArvorCo/memento/blob/main/AGENT_INSTALL.md
```

When a package already provides `memento-agent-install`, use it to add or repair
the skill and host integration.

macOS/Linux:

```bash
memento-agent-install --agent auto --integration auto --program skip
```

Windows:

```powershell
memento-agent-install -Agent auto -Integration auto -Program skip
```

Do not pipe an unreviewed remote script directly into a shell. Clone or download
the repository. Inspect `scripts/install.sh` on Unix or `scripts/install.ps1` on
Windows, then execute the platform-native installer. Do not change a persistent
PowerShell execution policy; use a process-scoped override for the inspected
script.

## First-run sequence

Ask for or discover the intended vault path. Do not invent a personal path.
Then run:

```bash
memento init --vault-root "/absolute/path/to/vault"
memento doctor
memento status
```

Initialization creates editable configuration under `~/.memento/config` by
default. Use `MEMENTO_DATA_DIR` for an isolated store or non-default location,
and apply the same value to the daemon, CLI, and MCP server.

On Windows, pass `--preset windows` when the preset is explicit. Memento uses a
local named pipe instead of a socket file. `MEMENTO_PIPE` is an advanced
override and must match across daemon, CLI, and MCP.

Continue with a narrow vertical test:

```bash
memento sync obsidian "/absolute/path/to/vault"
memento learn
memento query "a distinctive phrase from the vault" --limit 5 --output compact
```

Only automate background synchronization after this loop succeeds.

## Use MCP as an agent

Prefer this token-efficient, evidence-bounded workflow:

1. Call `memento_preflight` at task start (`token_budget: 1500`) to load active handoffs, known pitfalls, exact code symbols + line spans, verified commands, and decisions in one call.
2. Use `memento_search_code` and `memento_code_graph` before reading full source files; read only the exact `line_start..line_end` span returned.
3. Call `memento_diagnose` immediately when a build, test, or tool command fails.
4. Use `memento_search_memory` (and `memento_get_document` only on exact returned `source_path`s) for vault notes and historical context.
5. Use `memento_remember` to persist verified fixes, commands, tool recipes, decisions (`decision_id` supersedes old revisions), env facts, preferences, and handoffs. Never store raw secrets (Memento also redacts automatically).
6. Use `memento_tool_cache` (`get`/`put` keyed by git HEAD SHA or file fingerprint) to avoid repeating expensive read-only inspections.
7. Call `memento_index_code`, `memento_sync_source`, or `memento_learn` only when mutation is requested or necessary.

Available tools:

| Tool | Mutation | Use |
| --- | --- | --- |
| `memento_preflight` | No | Single token-budgeted context pack across all memory planes |
| `memento_diagnose` | No | Match error/stack trace against known fixes + related code symbols |
| `memento_search_code` | No | Tree-sitter AST symbol search (signatures, `Lstart-Lend`, callers, tests) |
| `memento_code_graph` | No | `< 1 ms` definitions, callers, callees, and related tests for a symbol |
| `memento_search_sessions` | No | Search past agent/bot session traces (T3, Aginus, Entire, Claude, Codex, Droid, Pi, OpenClaw, Antigravity) |
| `memento_search_memory` | No | Search vault + semantic memory with bounded excerpts |
| `memento_get_document` | No | Page through an exact indexed source |
| `memento_get_status` | No | Inspect corpus and runtime readiness |
| `memento_remember` | Yes | Save distilled operational memory (auto-redacted, deduplicated) |
| `memento_tool_cache` | Yes | Get/put fingerprint-verified summary for read-only tool outputs |
| `memento_index_code` | Yes | Incrementally index a local code repository |
| `memento_sync_source` | Yes | Synchronize one tracked vault/session source |
| `memento_learn` | Yes | Recompute local learned retrieval state |

Do not use `memento_get_document` as an arbitrary filesystem reader. Copy the
exact path from search evidence. Keep result limits and excerpt sizes small
unless the task demonstrably needs more context.

## Use the CLI as an agent

Choose the narrowest, most token-efficient surface first:

```bash
# 1. Fast full-text, metadata, filters, and graph search (vs == memento search)
memento search "exact term or topic" --limit 5 --json --fields path,title,snippet,score
memento search "topic" --dir projects --after 2026-10-01 --limit 5 -q
memento search agent heisenberg --limit 10 -q
memento search links-to "Note Title" --limit 20 -q
memento search links-from "projects/memento/README.md" --json
memento search recent 10 --dir projects --tsv
memento search facets --dir projects --json
memento search orphans --dir agents --limit 20 -q

# 2. Conceptual / paraphrase search (Tantivy + Eigenvectors)
memento search "how does authentication work?" --semantic --limit 5 --json

# 3. Grounded memory query with RRF fusion (compact for agents)
memento query "What did we decide about authentication?" \
  --limit 5 \
  --output compact \
  --max-content-chars 600

# 4. Operational & Structural Code Memory (token-saving loop)
memento preflight "fix hybrid ranking" --repo memento --budget 1500
memento code search "search_hybrid_question" --repo memento --limit 5
memento code graph "search_hybrid_question" --repo memento
memento diagnose "memory arena in bytes per thread" --repo memento
memento remember error_fix --repo memento --title "Tantivy arena floor" \
  --content "Use >= 20 MB per writer thread" --tags tantivy
memento handoff --repo memento --title "WIP checkpoint" --content "Next step..."
memento ops stats
memento code repos
memento sessions search "what happened yesterday" --repo memento --limit 5
memento sessions stats

# 5. Inspect daemon readiness
memento status --json
```

If a lexical `memento search` (`vs`) query returns empty or weak hits, retry with
`memento search "<query>" --semantic` or `memento query "<query>" --output compact`
before concluding nothing exists.

Preserve provenance in the response. Distinguish retrieved facts from your own
inference. If the query returns weak or empty evidence, report that honestly
instead of fabricating memory.

Common operator commands:

```bash
memento doctor
memento status
memento search index --root "/absolute/path/to/vault" --smart
memento import file "/absolute/path/to/note.md"
memento import folder "/absolute/path/to/documents"
memento sync folder "/absolute/path/to/documents"
memento sync obsidian "/absolute/path/to/vault"
memento learn
memento query "question"
```

Do not manually run `memento search index`, `memento sync`, or `memento learn`
on every turn when background schedulers already refresh the store; run
`memento search index --root <vault> --smart` only after bulk edits that must
become searchable immediately. Repeated folders should normally use `sync`,
which removes stale indexed chunks for files removed from that tracked source.
Treat synchronization as a mutation.

## Use the vault feeder

Use `memento-vault-sync` for PDFs, Office documents, databases, AI session
exports, iCloud folders, Apple Notes, WhatsApp exports, or multiple Markdown
trees.

On Windows the installer exposes `memento-vault-sync.bat` from an isolated
Python 3.12 environment. If it is missing, repair with
`memento-agent-install -Program skip -Feeder always`; core Obsidian/folder sync
does not depend on Python. Current DOCX, PPTX, XLSX, PDF, and notebook conversion
does not require Microsoft Office.

Inspect capabilities and generated configuration before running everything:

```bash
memento-vault-sync --config ~/.memento/config/vault_sync.toml capabilities
memento-vault-sync --config ~/.memento/config/vault_sync.toml --json run-all
```

Keep global feeder options before the subcommand. Use a narrow connector command
when debugging instead of repeatedly running the entire feeder.

Never put database credentials, tokens, `.env` files, private keys, or unrelated
personal folders into the vault. Use read-only database credentials and
explicit queries.

## Diagnose failures

### Daemon unreachable

Run, in order:

```bash
memento doctor
mementod --foreground
memento status
```

Use an isolated `MEMENTO_DATA_DIR` to distinguish configuration or store damage
from a binary/runtime failure. Do not delete the user's primary store as a
diagnostic shortcut.

On Windows, also inspect `$HOME\.memento\mementod.log`. There is no socket file
to delete: the local endpoint is a named pipe derived from the data directory.

### Sync imported nothing

Verify:

1. the exact source path exists and is readable
2. ignore rules do not exclude it
3. the intended connector is enabled
4. the feeder config points at the intended vault
5. an incremental manifest is not correctly suppressing unchanged content

### Retrieval quality is poor

Verify ingest before blaming ranking:

1. confirm the expected source appears in status or a narrow exact query
2. run `memento learn`
3. retry with distinctive names, identifiers, or dates
4. inspect returned paths and excerpts
5. use `memento-research` only from a source checkout for systematic benchmark
   work

### MCP is installed but unavailable

Confirm the host registration and executable path:

```bash
codex mcp list
claude mcp list
openclaw mcp status --verbose
```

For OpenClaw, probe the configured server:

```bash
openclaw mcp doctor memento --probe
```

Restart or reload the host after changing skill or MCP configuration when its
runtime does not detect changes automatically.

## Safety invariants

- Keep Memento local-first and CPU-first.
- Never hardcode or disclose personal source paths.
- Never upload vault content as part of installation or diagnostics.
- Preserve user-authored files and protected vault hubs.
- Require clear authorization before changing ignore rules, deleting indexed
  state, or broadening source scope.
- Prefer generated, editable configuration over shell wrappers with embedded
  machine-specific paths.
- Validate a representative query and its source provenance after every
  meaningful ingest, configuration, or retrieval change.

## Canonical documentation

- Installation contract: <https://github.com/ArvorCo/memento/blob/main/AGENT_INSTALL.md>
- CLI and onboarding: <https://github.com/ArvorCo/memento/blob/main/docs/QUICKSTART.md>
- MCP tools and security: <https://github.com/ArvorCo/memento/blob/main/docs/MCP.md>
- Configuration: <https://github.com/ArvorCo/memento/blob/main/docs/CONFIGURATION.md>
- Troubleshooting: <https://github.com/ArvorCo/memento/blob/main/docs/TROUBLESHOOTING.md>
