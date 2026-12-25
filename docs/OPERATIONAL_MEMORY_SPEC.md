# Memento Operational & Code Memory Specification

> **Goal:** Turn Memento into a lightweight, CPU-first, universal operational memory layer
> for AI coding and reasoning agents (Aginus, Claude Code, Codex, OpenClaw, T3 agents)
> that cuts token consumption by **60–90%** while eliminating cross-session amnesia and
> repeated failure loops.

---

## 1. Problem Statement & Token Economics

Coding agents routinely spend **70–85%** of their token budget on rediscovery rather than
implementation:

1. **Multi-turn exploration snowball:** In an agent session with 30k tokens of conversation
   history, every extra `grep` / `ls` / `read_file` turn re-sends the entire history.
   Replacing 10 exploratory turns with **1 single preflight call** saves 200k–300k input tokens.
2. **Whole-file ingestion waste:** Reading five 500-line files to locate one 30-line function
   consumes ~10k–15k tokens when a symbol signature map + line range needs ~150 tokens.
3. **Repeated error loops:** Agents rediscover environment quirks, build flags, and subtle
   library constraints (`dyld` link issues, FTS5/Tantivy pragmas, repo-specific test commands)
   across every session and subagent.
4. **Context loss across agents & compactions:** Switching between Codex, Claude Code,
   OpenClaw, and Aginus loses active hypotheses, tried-and-failed paths, and architectural
   decisions.
5. **Hardware constraint (Aginus):** Aginus runs local model weights that compete for RAM/GPU.
   Memento must remain **CPU-only, mmap-backed, zero-GPU, and < 250 MB steady-state RSS**.

---

## 2. Architecture Overview

All operational memory planes run inside the **same local engine** (`libmemento` + `mementod`),
backed by **Tantivy 0.27** (mmap + Block-Max WAND + Zstd docstore + columnar Fast Fields),
**Tree-sitter** AST parsing, **in-memory/persisted Code Call & Test Graph**, and **Memento's
sub-millisecond row-major Eigenvector + Sparse Diffusion** engine.

```text
                        ┌──────────────────────────────────────────────┐
                        │  Agents: Aginus · MCP · CLI · OpenClaw      │
                        └───────────────┬──────────────────────────────┘
                                        │ 1-call primitives
                ┌───────────────────────┼───────────────────────┐
                ▼                       ▼                       ▼
     memento_preflight()      memento_diagnose()       memento_remember()
   (token-budgeted pack)    (error → root cause/fix)  (sanitized distill)
                │                       │                       │
                └───────────────────────┼───────────────────────┘
                                        ▼
                        ┌──────────────────────────────────────────────┐
                        │               mementod (local IPC)           │
                        │  ┌──────────────┐ ┌──────────────┐ ┌───────┐ │
                        │  │ Eigenvectors │ │ Hybrid Vault │ │ Graph │ │
                        │  │  (< 1 ms)    │ │  (Tantivy)   │ │ (PPR) │ │
                        │  └──────┬───────┘ └──────┬───────┘ └───┬───┘ │
                        │         └────────┬───────┴─────────────┘     │
                        │                  ▼                           │
                        │  ┌───────────────────────┐ ┌───────────────┐ │
                        │  │  OpsMemory (Tantivy)  │ │  CodeMemory   │ │
                        │  │  8 planes + ToolCache │ │ (Tree-sitter) │ │
                        │  └───────────────────────┘ └───────────────┘ │
                        └──────────────────────────────────────────────┘
```

---

## 3. The 8 Operational Memory Planes

Every durable operational item is stored as a typed `OpsRecord` in `~/.memento/ops.tantivy`
(with an append/compacted durable log `~/.memento/ops_records.jsonl` for crash-safe
rebuildability and human inspection):

| Plane (`kind`) | Purpose | Key Fields | Typical Token Budget |
| --- | --- | --- | ---: |
| `code_symbol` | Structural AST map (stored in `CodeMemory` `~/.memento/code.tantivy`) | `repo`, `path`, `symbol`, `qualified_name`, `symbol_kind`, `signature`, `line_start..line_end`, `doc`, `calls[]`, `imports[]`, `is_test` | 35–45% of preflight |
| `command` | Verified build/test/deploy/lint commands per repo/host | `repo`, `command`, `title`, `content` (env/notes), `success_count`, `avg_ms` | 10% |
| `tool_recipe` | Multi-step winning tool-call sequences (distilled runbooks) | `repo`, `title`, `content` (steps), `tags`, `use_count` | 10% |
| `error_fix` | Error signature / stack trace → root cause + verified fix + anti-patterns | `repo`, `error_signature`, `title`, `content` (cause + fix), `file_path`, `symbol` | 15% (100% in `diagnose`) |
| `decision` | Architectural & product decisions with revision superseding | `decision_id`, `status` (`active` \| `superseded`), `repo`, `title`, `content` | 10% |
| `env_fact` | Host topology: services, ports, toolchains, paths (zero secrets) | `repo` (or `global`), `title`, `content`, `fingerprint` | 8% |
| `preference` | Learned user/repo style, conventions, and hard constraints | `repo` (or `global`), `title`, `content` | 5% |
| `handoff` | Compact cross-agent working checkpoint (goal, diff state, dead ends, next step) | `repo`, `title`, `content`, `updated_at` | 7% |

Additionally, **Tool Output Memoization (`ToolCache`)** caches expensive read-only tool
outputs keyed by `(tool_name, args_hash, repo, fingerprint)` with TTL and instant
invalidation when `fingerprint` (e.g. `git HEAD` SHA or file mtime/size) changes.

---

## 4. Safety, Privacy & Freshness Invariants

### 4.1 Mandatory Secret Redaction (`libmemento::ops_memory::redact`)
Before any record, command, error log, or cached tool output is persisted or indexed,
the built-in redactor scans and masks sensitive patterns:
- Provider API keys (`sk-...`, `sk-ant-...`, `hf_...`, `ghp_...`, `gho_...`, `AIza...`, `AKIA...`)
- Authorization headers (`Bearer ...`, `Basic ...`)
- PEM private key blocks (`-----BEGIN ... PRIVATE KEY-----`)
- Stripe, Supabase, GitLab, npm, SendGrid, and Telegram keys, and JSON Web Tokens
- Generic secret assignments (`PASSWORD=...`, `TOKEN=...`, `SECRET=...`, `API_KEY=...`, DSNs with embedded credentials),
  whatever surrounds the name (`STRIPE_SECRET_KEY`, `dbPassword`, `senha`). Types, paths, and references such as
  `process.env.X` stay readable
- Table columns and JSON fields with such a name, in CSV files and in Markdown
- Passwords told in a sentence ("the password is ...", "a senha do wifi é ...")

The same masking applies to notes before they enter the vault index, and to the answers and
documents that the daemon returns. It makes a leak harder; it does not replace keeping
credentials out of notes, since a program that can open the files still reads them.

Redacted spans are replaced with `[REDACTED_SECRET]`, and `redacted: true` is recorded.

### 4.2 Staleness Verification
- Every `code_symbol` and repo-scoped `OpsRecord` optionally carries a `fingerprint`
  (file `mtime:size` or `git HEAD` SHA).
- During `preflight`, Memento checks if referenced files still exist or if the repo's
  `HEAD` changed significantly since capture. Records whose referenced file was deleted
  are demoted and flagged `stale: true` rather than presented as ground truth.

### 4.3 Revision Superseding & Deduplication
- Writing a `decision` with an existing `decision_id` automatically transitions prior
  active records with the same `decision_id` to `status = "superseded"`.
- Writing a record with the same `(kind, repo, dedup_key)` merges/updates in place and
  increments `use_count` rather than duplicating entries.

---

## 5. Code Memory (`libmemento::code_memory`)

### 5.1 Supported Languages (Tree-sitter AST)
- **Rust** (`.rs`): `fn`, `struct`, `enum`, `trait`, `impl`, `type`, `const`, `mod`, `#[test]` / `#[tokio::test]`
- **TypeScript / TSX** (`.ts`, `.tsx`): `function`, `class`, `interface`, `type`, `method`, arrow functions assigned to `const`, `describe`/`it`/`test`
- **JavaScript / JSX** (`.js`, `.jsx`): `function`, `class`, `method`, exported const functions
- **Python** (`.py`): `def`, `async def`, `class`, `test_*` functions

### 5.2 Extracted Metadata per Symbol
- `repo`: logical repository name (e.g. `memento`, `aginus`)
- `file_path`: repo-relative POSIX path
- `symbol`: short identifier (e.g. `search_hybrid_question`)
- `qualified_name`: scoped name (e.g. `VaultIndex::search_hybrid_question`)
- `symbol_kind`: `fn | method | struct | enum | trait | impl | class | interface | type | const | test`
- `signature`: compact declaration header (<= 240 chars, never the full body!)
- `doc`: first 300 chars of leading doc comment / docstring
- `line_start`, `line_end`: exact 1-indexed line span for targeted `read_file(StartLine, EndLine)`
- `calls`: deduplicated identifiers called inside the symbol body (up to 48)
- `imports`: file-level module imports
- `is_test`: boolean flag distinguishing test functions from production symbols

### 5.3 Code Graph Traversal
From the indexed symbols, `CodeMemory` builds an in-memory adjacency graph per repo:
- **Callers:** symbols whose `calls` list references `target.symbol`
- **Callees:** symbols defined in the repo whose `symbol` appears in `target.calls`
- **Related Tests:** `is_test == true` symbols that call `target.symbol` or live in the
  same file/module

Querying `code_graph(symbol)` returns callers, callees, and tests in **< 1 ms**, eliminating
chained `grep` calls.

---

## 6. High-Level Agent Primitives

### 6.1 `preflight(task, repo, token_budget)`
Single-call context packer bounded strictly to `token_budget` (default `1500`, max `8000`;
estimated at `ceil(chars / 4)`):
1. Runs `SemanticMatrix::expand_neighbors_cached(task)` (`< 1 ms`) to bridge natural
   language to corpus/code vocabulary.
2. Queries in parallel:
   - `OpsMemory` (active `env_fact`, `preference`, `handoff`, `decision`, `command`, `tool_recipe`, `error_fix`)
   - `CodeMemory` (top symbols + signatures + `path:L1-L2` + 1-hop callers/tests)
   - `Hybrid` Vault (top relevant architectural notes, when budget remains)
3. Allocates budget greedily by priority:
   - Active `handoff` + `env_fact` + `preference` (high leverage, tiny size)
   - Relevant `error_fix` / gotchas + `decision` + `command` + `tool_recipe`
   - Top `code_symbol` signatures + line spans + callers/tests
   - Vault architectural excerpts (if remaining budget >= 150 tokens)
4. Returns structured JSON + a compact pre-formatted `prompt_block` ready to inject directly
   into an agent's context, along with `estimated_tokens` and `budget_tokens`.

### 6.2 `diagnose(error_text, repo, limit)`
1. Normalizes volatile noise in `error_text` (hex addresses `0x...`, temp paths `/tmp/...`,
   timestamps, line/column numbers) while preserving error codes (`E0505`, `SQLITE_READONLY`,
   `dyld`, crate/symbol names).
2. Searches `OpsMemory` (`kind = error_fix | command | decision`) with BM25F + fuzzy +
   eigenvector expansion, plus `CodeMemory` for any file/symbol mentioned in the stack trace.
3. Returns ranked verified fixes, root causes, related commands, and implicated code locations.

### 6.3 `remember(record)`
Stores a validated operational memory item (`command`, `tool_recipe`, `error_fix`, `decision`,
`env_fact`, `preference`, `handoff`) with automatic secret redaction, deduplication, and
decision superseding.

---

## 7. API Surface (HTTP/IPC, CLI, and MCP)

### 7.1 `mementod` Local Endpoints
- `POST /ops/remember`
- `POST /ops/preflight`
- `POST /ops/diagnose`
- `POST /ops/search`
- `POST /ops/cache/get`
- `POST /ops/cache/put`
- `POST /code/index`
- `POST /code/search`
- `POST /code/graph`

### 7.2 `memento` CLI Commands
- `memento preflight "<task>" [--repo NAME] [--budget 1500] [--json]`
- `memento diagnose "<error>" [--repo NAME] [--limit 5] [--json]`
- `memento remember <kind> --title "..." --content "..." [--repo NAME] [--command "..."] [--error-sig "..."] [--file PATH] [--symbol SYM] [--decision-id ID] [--tags a,b] [--json]`
- `memento handoff --repo NAME --title "..." --content "..." [--json]`
- `memento ops list [--kind ...] [--repo ...] [--query "..."] [--limit 20] [--json]`
- `memento code index <path> [--repo NAME] [--json]`
- `memento code search "<query>" [--repo NAME] [--kind ...] [--limit 10] [--json]`
  (`--kind text` searches the `.txt` files of the projects; without `--kind` they are listed in `texts`)
- `memento code graph <symbol> [--repo NAME] [--json]`

### 7.3 `memento-mcp` Tools
Existing tools (`memento_search_memory`, `memento_get_document`, `memento_get_status`,
`memento_sync_source`, `memento_learn`) plus:
- `memento_preflight` (read-only)
- `memento_diagnose` (read-only)
- `memento_remember` (write, secret-redacted)
- `memento_search_code` (read-only)
- `memento_code_graph` (read-only)
- `memento_index_code` (write)
- `memento_tool_cache` (read/write, secret-redacted)

---

## 8. Success Metrics

- **Token Reduction:** `>= 75%` fewer input tokens on code discovery tasks vs whole-file reads.
- **Latency:** `preflight < 15 ms`, `diagnose < 10 ms`, `code search < 10 ms`, `code graph < 2 ms`.
- **Footprint:** `mementod` steady-state RSS `< 280 MB` with 54k vault notes + indexed codebases + ops memory.
- **Safety:** `100%` of test secret patterns redacted before disk write; zero unredacted credentials.
