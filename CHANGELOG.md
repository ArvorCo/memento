# Changelog

All notable changes to Memento are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.39] - 2026-12-30

### Fixed

- **CLI flag redaction under nested escapes & index assignment (`REDACTION_RULE_VERSION = 18`)**:
  - added `cli_markup_triggers()` to the multi-layer escape-decoding fast gate and deferred all
    unquoted CLI/markup value rules when a value begins with escaped quotes (`\"`, `\\\"`,
    `\\\\\\\"`, up to 6 layers) so backslashes are never masked in place of the secret across
    `docker login -p`, `curl -u`, `sshpass -p`, `mysql -p`, `redis-cli -a`, `gh auth login --with-token <<<`,
    `--password` / `--token` / `--api-key`, `dbt --vars`, `sops --set`, and XML/CLI commands in
    text, `tool_calls[].input_summary`, and `output_summary`
  - extended `named_secret()` to mask bracket-index credential assignments such as
    `os.environ["OPENAI_API_KEY"] = "..."` and `process.env["API_TOKEN"] = "..."` across escape
    depths 0–4 while preserving innocent lookups and references
- **T3 `sessions show` tool distribution, pagination, truncation markers, and cache freshness**:
  - removed the silent `MAX_T3_TOOLS_PER_RUN = 64` cut; distributed tool items across the turns of
    each run in `ordinal` order (matching `user_message`/`assistant_message` items, with
    `created_at <= updated_at` fallback) and batch-loaded `payload_json` only for the turns on the
    requested page
  - added optional `tool_calls_total` and `tool_calls_truncated` fields on `SessionTurn` whenever
    a single turn exceeds the per-turn cap or page character budget
  - included `MAX(updated_at)` from `orchestration_v2_projection_turn_items` in the per-thread
    cache stamp so in-place `running -> completed` tool updates invalidate immediately without
    evicting cached turns when other threads write to the same SQLite database
- **Oversized JSONL lines (> 512 KiB) no longer drop turns**:
  - replaced the 512 KiB hard line skip in both `parsers.rs` and `turns.rs` with a shared bounded
    JSONL reader (32 MiB hard safety cap) that strips oversized embedded image/binary payloads
    (`input_image`, `image_url`, base64 `source.data`) and safely clips oversized text/tool strings
    before JSON parsing, keeping user turns, assistant replies, clipped tool outputs, and
    `turn_count == total_turns` parity intact
- **Unique session IDs across all sources**:
  - derived distinct IDs for Claude Desktop `local-agent-mode-sessions/.../local_<id>/audit.jsonl`
    files from inner `session_id` (falling back to `local_<id>`) instead of colliding on `claude::audit`
  - deduplicated identical session IDs at both index-write time and list/search/show read time
    (preferring highest `turn_count`, then newest `timestamp`) so duplicate Claude `subagents/`
    files and multi-root Antigravity conversations appear once with the most complete copy
- **Exact T3 ↔ native session fusion**:
  - matched T3 threads to underlying Claude/Codex/Antigravity sessions via exact
    `orchestration_v2_projection_provider_threads.payload_json` `$.nativeThreadRef.nativeId`,
    falling back to repo/time proximity only when `nativeId` is absent and the native file
    explicitly declares T3 origin (`entrypoint: "t3-code"` or `originator: "T3 Code"`);
    independent CLI sessions are never fused or assigned false `parent_session_id` / `working`
- **`scripts/install.sh` isolated-home hardening (`MEMENTO_INSTALL_HOME != HOME`)**:
  - ran `codex`/`claude`/`openclaw` MCP remove/add commands with `HOME=$MEMENTO_INSTALL_HOME` and
    `--env MEMENTO_DATA_DIR=...`, ignored inherited host `MEMENTO_DATA_DIR` outside the isolated
    home, stopped unmanaged isolated `mementod` processes spawned by `memento doctor`, and skipped
    `brew install` under `--program auto` when isolated; extended `scripts/test-install.sh`
- **Offline glossary additions**: added multi-word phrase translations `tentar novamente` → `retry`
  and `mot de passe` → `password`

## [0.4.38] - 2026-12-29

### Fixed

- **Shared `MAX_LINE_BYTES` (512 KiB) between `parsers.rs` and `turns.rs`**: eliminated the last
  off-by-1 `turn_count` vs `total_turns` discrepancy on Codex sessions containing 256–512 KiB
  JSONL turn lines

## [0.4.37] - 2026-12-29

### Fixed

- **Multi-level escaped redaction & truncated PEM (`REDACTION_RULE_VERSION = 17`)**:
  - added span-mapped JSON escape decoding (up to 6 nested escape layers) so secrets inside
    single-, double-, and triple-escaped strings (`\"...\"`, `\\\"...\\\"`, `\\\\\\\"...\\\\\\\"`),
    values containing spaces, and nested JSON-in-JSON tool arguments (`tool_calls[].input_summary`,
    sessions, notes, code search, preflight, and ops) are matched after unescaping while preserving
    surrounding escape structure
  - extended unclosed/truncated PEM redaction to match multi-backslash `\\n` / `\\\\n` / `\\r\\n`
    line breaks and trailing escaped quotes so truncated PEM bodies inside JSON tool inputs never leak
- **Codex forked subagents**: kept the first `session_meta` record and ignored subsequent repeated
  parent `session_meta` lines so forked subagent rollouts keep their own `session_id`, avoid
  duplicate parent entries, never set `parent_session_id == session_id`, and resolve cleanly in
  `sessions show`
- **T3 long-thread `sessions show` performance & caching**:
  - attached each `run_id`'s tool calls only once to its single owning turn across the thread
    (instead of repeating them on every page) and bounded SQL item fetch per run
  - cached sanitized runs and sanitized turns per thread and added lightweight indexed thread-local
    stamp validation so unrelated writes to the shared T3 SQLite WAL do not evict cached threads
- **Zero-model Portuguese glossary under `--bm25-only` / `MEMENTO_NO_DOWNLOAD=1`**:
  - kept the deterministic technical glossary active under `--bm25-only` and `MEMENTO_NO_DOWNLOAD=1`
    (still respecting `--no-translate` and skipping ONNX models)
  - added partial word-by-word glossary fallback (plus common verbs like `redefinir` -> `reset`)
    so unknown words never drop the translation of known technical terms
  - added stopword-only fallback in `analyze_code_query` so single-word domain queries such as
    `arquivo` -> `file` match symbols like `read_file`
- **Pi `toolCall` and `toolResult` support**: `sessions show` and session indexing now parse Pi
  `content: [{"type": "toolCall", "arguments": ...}]` blocks and pair standalone
  `role: "toolResult"` messages into `tool_calls`
- **Unified `turn_count` / `total_turns` counting**: shared `CodexTurnReducer` and
  `t3_keep_message_turn` between `parsers.rs` and `turns.rs` (including T3 `streaming = 0` parity
  and Codex `# Context from my IDE setup` whitespace normalization) so `sessions list` `turn_count`
  matches `sessions show` `total_turns` by construction
- **`scripts/install.sh` isolated home**: passed `MEMENTO_DATA_DIR=$MEMENTO_INSTALL_HOME/.memento`
  to every `run_memento` invocation when `MEMENTO_INSTALL_HOME != HOME` and skipped host user
  service registration (`launchctl` / `systemctl`) in isolated mode
- **Session & ops edge cases**:
  - sessions started in a subfolder of a git repository now resolve `repo` to the git repository
    root name rather than the subfolder name
  - removed worktrees without a recorded branch no longer inherit the parent repository's current
    `HEAD` branch
  - `ops_records.json` or `tool_cache.json` replaced by a directory is now quarantined to
    `.corrupt-<timestamp>` just like an unreadable file

## [0.4.36] - 2026-12-29

### Fixed

- **Exact `turn_count` parity for tool-only turns**: Claude, Droid/Pi (`tool_use`-only assistant
  messages), Codex (`function_call` / `custom_tool_call` synthetic assistant turns), and Hermes
  (`tool_calls`-only assistant rows) now count tool-only turns during indexing so `sessions list`
  `turn_count` matches `sessions show` `total_turns` exactly across all agents
- **`scripts/install.sh` clean-machine `--dry-run`**: replaced bare `|| return` with `|| return 0`
  in `install_missing_support_files` and `remove_existing_mcp` so `set -e` no longer exits 1 when
  running `--dry-run` outside the repository tree without `memento-agent-install` on `PATH`

## [0.4.35] - 2026-12-29

### Added

- paginated `memento sessions list --offset <N>` returning `total`, `offset`, `has_more`, and
  `next_offset` in JSON responses (allowing callers to page beyond 500 sessions)
- `memento sessions search --since <unix> --working --parent <id>` across CLI, daemon, and
  `memento capabilities --json`
- `[security].allowed_roots` enforcement on `POST /code/index` and `POST /code/index-workspace`
  when explicitly configured in `daemon.toml` (HTTP `403 Forbidden`)
- bounded LRU turn cache for `memento sessions show` keyed by file/WAL mtime and size,
  eliminating full-session re-reads on paginated requests while invalidating immediately on append

### Fixed

- **Secret redaction (`REDACTION_RULE_VERSION = 16`)**:
  - masked escaped-quote credential values (`DB_PASSWORD=\"...\"`, `export GITHUB_TOKEN=\"...\"`,
    `password: \"...\"`, `api_key=\"...\"`, and single-escaped variants) across sessions, tool calls,
    code, vault search, preflight, and ops records
  - terminated unquoted named-secret values before literal `\n`/`\r`/`\t` escapes and stopped
    treating `[REDACTED_SECRET]` as a code array index, so `key=value\n-----BEGIN ... PRIVATE KEY-----`
    on one physical JSON line masks both the PEM block and the preceding secret value
- **Ops resilience**: unreadable `ops_records.json` or `tool_cache.json` is moved aside to
  `.corrupt-<timestamp>` once and the store boots empty with a warning instead of returning `503`
  across `ops`, `preflight`, `code`, and `sessions` or creating duplicate backups on every restart
- **Graceful shutdown & client recovery**:
  - `mementod` now uses `with_graceful_shutdown` on Unix socket, Windows named pipe, and HTTP
    listeners so in-flight writes finish sending HTTP responses before closing
  - `memento-cli` detects a shutting-down daemon's exit promptly instead of hanging for 90s and
    automatically spawns a fresh daemon after lock release
- **Portuguese code search without ONNX models**: `translate_short_technical_query` now runs
  regardless of `translator.is_enabled()`, so short PT/ES/FR queries like `"senha"` translate and
  match even when no local ONNX models are downloaded
- **Session metadata & parsers**:
  - populated `worktree_path`, derived parent `repo` name (instead of temporary worktree folder
    names like `<repo>/.claude/worktrees/<name>`), and derived missing git `branch` from `cwd`
    across Claude, Codex, Droid, Pi, T3, Hermes, Aginus, and Antigravity
  - indexed Pi sessions under agent `pi` with `cwd`, `model`, `effort`, `branch`, and `sessions show`
  - read Aginus `project_path`, `project_name`, `model_name`, and `effort_level`, and stopped
    marking stale `'active'` sessions untouched for >10 minutes as `running`
  - preserved full `turn_count` beyond the 60-turn distilled summary cap so `turn_count` matches
    `total_turns`, and stripped case-insensitive `<USER_REQUEST>` / truncated `<ADDITIONAL_METADATA>`
    tags from Antigravity titles
- **Installer (`scripts/install.sh`)**: `--dry-run` now succeeds outside a Memento checkout and
  `restart_persistent_service` / `start_persistent_service` no longer touch host Homebrew or
  production launchd services when `MEMENTO_INSTALL_HOME` points to an isolated home
- **HTTP status codes**: `POST /code/index` now returns `409 Conflict` (instead of `500`) when an
  existing repository name maps to a different canonical root directory

## [0.4.34] - 2026-12-29

### Fixed

- **Session filtering (`--agent`)**: `propagate_t3_state_to_filtered` no longer applies T3 parent
  propagation onto `t3/*` threads themselves, preventing top-level `t3/antigravity`, `t3/claude`,
  and `t3/codex` threads from self-referencing as their own `parent_session_id`
- **Antigravity titles & turns**: unwrapped uppercase `<USER_REQUEST>...</USER_REQUEST>` and
  stripped `<ADDITIONAL_METADATA>`, `<USER_SETTINGS_CHANGE>`, and `<SYSTEM_MESSAGE>` harness tags so
  standalone `agy -p` session titles, summaries, and turns surface the real user request cleanly
- **`sessions show` latency on large threads**: deferred secret redaction and path extraction until
  after slicing to the requested page (`--after-turn` / `--limit`), queried T3 tool-item and
  provider-turn payloads only for `run_id`s in the requested page, and pre-filtered Antigravity
  `transcript.jsonl` lines before JSON decoding
- **Windows legacy text index upgrade**: dropped `legacy_index` mmap handles before swapping
  `code/texts` on v5 -> v6 format upgrades so Windows no longer fails with `Access is denied`

## [0.4.33] - 2026-12-29

### Added

- unified session reader `memento sessions show <id> --json [--after-turn N] [--limit M] [--max-chars C]`,
  daemon `POST /sessions/show`, and MCP `memento_show_session`:
  - normalizes turns across Claude Code, Codex, Factory Droid, T3 Code, Hermes, Aginus, OpenClaw,
    and standalone Antigravity into a single schema (`turn_index`, `role`, `text`, `tool_calls` with
    `name`/`input_summary`/`output_summary`/`is_error`, `files_touched`, `timestamp`, `tokens`)
  - paginated with `--after-turn` for live tailing, bounded by a configurable character ceiling, and
    redacted across all fields
- richer session metadata in `sessions list`, `sessions search`, and `sessions show`:
  - `cwd` and `worktree_path`, `branch` (now populated for T3, Hermes, Droid, and Aginus when
    recorded), `model` and `effort`, finer lifecycle `status` (`running`, `awaiting_approval`,
    `awaiting_user`, `completed`, `error`), `parent_session_id` (including Codex and Droid subagents),
    and cumulative `tokens` (`input`, `cache_read`, `cache_write`, `output`)
- incremental session list filters `memento sessions list --since <unix> --working --parent <id>`
  (exposed in `memento capabilities --json` alongside `sessions show`)
- automatic discovery and indexing of standalone Antigravity CLI/app sessions
  (`conversation_summaries.db` + `brain/<id>/.system_generated/logs/transcript.jsonl`) under agent
  `antigravity`
- daemon `/health` now reports `version`, `commit`, and `build_version`
- configurable `[security]` section in `daemon.toml` (`allowed_roots` and `max_import_file_bytes`)
  enforcing canonicalized root boundaries, regular-file checks, and size caps on `import`/`sync`

### Fixed

- **Data integrity**:
  - preserved inline content of `>= 5 MiB` (`span: None`) chunks during `rebuild_state_from_chunks`
  - backed up unreadable `ops_records.json` and `tool_cache.json` to `.corrupt-<timestamp>` and
    returned an explicit error instead of silently resetting and overwriting them
  - refused `code index` when an existing project name maps to a different canonical root directory
  - included `diff.added` in `changed_paths` during incremental source sync and wrote manifests
    atomically (`tmp` + `fsync` + `rename`) after `learn_with_cap` completes
  - refused to advance background code-refresh fingerprints or `redaction_rule_version` unless the
    Tantivy writer commit succeeded, serialized Tantivy GC under `writer_lock`, and ensured GC
    waits for merging threads before releasing its writer lock
- **Secret redaction (`REDACTION_RULE_VERSION = 15`) & scoping**:
  - rejected `://` and `@` tokens from session `files_touched`, collected paths from redacted text,
    and masked `files_touched`, `branch`, `cwd`, `worktree_path`, and `model` on ingest and read
  - ran complete and unclosed/truncated PEM private-key redaction before named-variable rules so
    assignments like `PRIVATE_KEY="-----BEGIN ..."` never expose key bodies
  - masked whole code files while preserving 1-to-1 line counts before slicing code snippets or
    running code redaction migration
  - scoped decision superseding by `decision_id` strictly to the matching repository
- **Daemon, installer, UTF-8 & Portuguese search**:
  - held the daemon lock and runtime file guards in synchronous `main()` until Tokio
    `shutdown_timeout` finishes draining in-flight writes
  - fixed `scripts/install.sh` when invoked as installed `memento-agent-install --program release`,
    restarted or warned on stale running daemons during upgrades, and added safe rename-aside
    binary replacement for running `.exe` files in `scripts/install.ps1`
  - fixed UTF-8 slicing panics on non-ASCII git refs and Cyrillic/CJK `preflight` queries
  - enabled deterministic single-word Romance glossary translation (e.g. `senha` -> `password`),
    restored English lexical weight parity for deterministic glossary translations, and tracked
    incomplete/failed embedding batches so vector backfill retries missing symbols cleanly

## [0.4.32] - 2026-12-28

### Fixed

- upgraded legacy `v5 -> v6` `code/texts` conversion (`upgrade_format_if_needed`) to match the
  per-project, resumable, non-blocking model of redaction migrations:
  - converts and commits one project at a time into `texts.memento-rebuild` with per-project
    checkpoints in `texts.memento-rebuild/texts_meta.json`, so killing the daemon mid-upgrade
    resumes from the remaining projects instead of restarting at `0`
  - advances `completed_batches` per project during `texts_upgrade`
  - runs staging conversion under a separate staging lock without holding `TextIndex::writing`, so
    concurrent `code index` calls pass through immediately on the readable `v5` index and their
    updated repos are delta-synced right before the atomic `v6` swap
- fixed `active_operation` file progress reporting in `status --json` for both
  `texts_redaction_migration` and `texts_upgrade`:
  - `total_files` and `processed_files` now count actual files (matching `fingerprints.len()`)
    rather than raw passages
  - on resume after interruption, `total_files` sums only the remaining pending projects (matching
    `total_batches`), so progress always reaches `100%` (`processed_files == total_files`)
- fixed 3 false-positive secret masks on common phrases (`"mudaram a senha do wifi pra visitas"`,
  `"mudaram a senha do wifi pra evitar abuso"`, `"la clave ahora es escuchar"`, plus sibling
  PT/ES/EN audience nouns, purpose infinitive clauses, and figurative bare `clave` infinitives)
- bumped `REDACTION_RULE_VERSION` to `14` and added redaction for 14 additional secret formats:
  French `"le mot de passe est …"`, Italian `"la password è …"`, Portuguese `"segredo do app: …"`,
  paired `"senha antiga … nova …"`, `eas secret:create --name PW --value …`, `supabase link -p …`,
  `turso db tokens …`, `docker secret create pw - <<< …` (and pipe stdin), `rclone config create`
  / `update` secret key-value arguments, `mc alias set`, and service env vars `TELEGRAM_BOT`,
  `WEBHOOK_SIGNATURE`, `PAGERDUTY_ROUTING`, and `ELEVEN_LABS`

## [0.4.31] - 2026-12-27

### Fixed

- eliminated Portuguese/English prose and HTML SIMD prefilter false triggers in
  `ops_memory::redact` (~100x+ speedup on large multilingual prose corpora, scanning ~52k ~3.5 KB
  passages/sec per core in release):
  - tightened `secret_keyword_prefilter()` with word/case/UTF-8 boundaries so high-frequency
    ordinary words (`passou`/`passado`/`passar`, `opinião`/`campina`, `secretário`/`secretaria`,
    `serviço`/`service` without `role`, `digo`, `encode`/`decode`, `author`, `keyboard`, `tokens`)
    skip the regex suite cleanly while preserving all credential, camelCase, and Unicode arrow forms
  - tightened `cli_markup_triggers()` so `-rar` verbs (`mostrar`, `declarar`, `preparar`),
    `https://` links without `-a`/`--auth`, ordinary `</p>`/`</div>` HTML closing tags, `|`
    separators without `echo`/`printf`, `.py` filenames, and prose `expected`/`security`/`net`
    never wake up CLI/XML secret regexes
  - hoisted `secret_keyword_prefilter()` to a single check in `redact_secrets_cow()` (also gating
    `redact_tables()` and `redact_secret_phrases()` with zero allocation on clean passages) and
    scoped `redact_told_passwords()` plus typed/constructor/dict passes line-by-line
  - tightened `secret_patterns_prefilter()` to require the 16-char auth token suffix after
    `Bearer`/`Basic`/`Token`/`ApiKey`
- prevented `memento search` CLI stalls and duplicate multi-core vault rebuilds during large-vault
  redaction upgrades:
  - bounded synchronous `VaultIndex::open_up_to_date()` upgrades to small vaults
    (`<= SYNC_UPGRADE_NOTE_LIMIT` = 500 tracked notes), matching `mementod`'s `Hybrid::new` behavior;
    larger outdated vaults open immediately with on-read redaction across `search_paged`,
    `search_hybrid_question`, `get`, and `excerpts` while background indexing completes on disk
  - acquired Tantivy's exclusive `IndexWriter` lock before walking and redacting files in
    `VaultIndex::refresh_with_options()`, failing immediately with `LockBusy` instead of burning CPU
    in duplicate parallel vault parses when another indexer is already running, and releasing freed
    heap pages back to the OS after large upgrades

## [0.4.30] - 2026-12-27

### Fixed

- further accelerated `code/texts` and `code/tantivy` upgrades on large multi-gigabyte stores:
  - added line-by-line SIMD filtering in `redact_named_secrets()`, per-step ASCII byte gates in
    `redact_told_passwords()`, and `@`-gated URL credential matching in `secret_patterns()`,
    eliminating per-field scanning on clean JSON/YAML/CSV passages
  - batched `code/tantivy` deleted-segment expunge to run once at the end of
    `migrate_stale_redaction_repos()` instead of once per repository
  - restricted `code/texts` post-migration segment expunge to the exact segments touched by
    rewritten secrets (`expunge_deleted_segments_matching`) and removed whole-index compaction
    from single-project `TextIndex::refresh()` so `code index` returns immediately without
    triggering unrelated multi-gigabyte segment merges
  - wired `TextIndex::migration_progress()` directly to the live atomic passage scan counter so
    `status --json` (`active_operation.processed_files`) advances continuously during large
    repository scans

## [0.4.29] - 2026-12-27

### Fixed

- accelerated `code/texts` upgrades and redaction migrations by orders of magnitude while making
  them resumable, non-blocking, bounded-memory, and observable:
  - added sound SIMD ASCII-byte prefilters across all redaction stages and a zero-allocation
    `needs_redaction()` fast path (using `Cow<'_, str>` inside `redact_secrets`), skipping clean
    prose passages without running the full regex suite
  - rewrote `TextIndex::migrate_redaction_if_needed()` to scan each project in parallel across up
    to 8 cores **without holding the writer lock**, acquire the writer lock only per project,
    persist per-project `redaction_rule_version` in `texts_meta.json` after every project so
    interrupted runs resume where they left off, and allow concurrent `code index` runs to pass
    between projects
  - rewrote `TextIndex::upgrade_format_locked()` (`v5 -> v6`) to stream in bounded 2,000-passage
    batches with periodic commits and bounded 32 MiB writer heap instead of buffering all passages
    in RAM
  - exposed live `code/texts` upgrade/migration progress in `status --json` via `active_operation`
    (reusing the existing `OperationCheckpoint` schema)
- expunged deleted Tantivy documents from `.store` segments on disk during redaction upgrades
  (`ops_memory::expunge_deleted_segments`): force-merges each dirty segment individually in bounded
  RAM (even below `LogMergePolicy`'s 20% automatic delete threshold), reloads open readers before
  marking `redaction_rule_version` current, and immediately garbage-collects old segment files
  across `code/tantivy`, `code/texts`, `vault.tantivy`, and `sessions/tantivy`
- eliminated 4–51 s stalls on `preflight` and `code search` during multi-project workspace sweeps
  and returned freed migration heap pages promptly to macOS (`malloc_zone_pressure_relief`):
  - cross-workspace queries (`repo = None` across `> 1` indexed projects) never walk project
    directories inline — they hand off immediately to `memento-sweep`
  - targeted single-repo inline staleness checks enforce a hard deadline inside `scan_repo_files`
    and never spawn `git` subprocesses inline
  - background sweeps scan with a single low-impact thread and yield VFS I/O whenever live queries
    are active (`active_queries` counter)
- fixed 2 false-positive secret masks (`"mudaram a senha do wifi pra segurança"` and
  `"gem push --key interno a.gem"`, plus sibling PT/ES/FR/DE policy and profile words)
- bumped `REDACTION_RULE_VERSION` to `13` and added redaction for 18 additional secret formats
  (unquoted, single-quoted, double-quoted, 0–240 char prefixes, and 4-separator same-line
  repetition): `sops set f.yml '["pw"]' '"…"'`, `"anote: … é a senha do cofre"`,
  `"la clave ahora es …"`, `"mot de passe : …"`, `"Passwort: …"`, `op read --session …`,
  `az keyvault secret set … --value …`, `aws secretsmanager create-secret … --secret-string …`,
  `gcloud auth activate-refresh-token <account> …`, `doctl auth init -t …`,
  `netlify deploy --auth …`, `ngrok config add-authtoken …`, `tailscale up --authkey …`,
  `wrangler secret put … <<< …`, `kubeseal --raw <<< …`,
  `zfs create -o keylocation=prompt … <<< …`, `luksAddKey … <<< …`, and `SLACK_SIGNING=…`

## [0.4.28] - 2026-12-27

### Fixed

- fixed `code search --kind text` recency ordering and score monotonicity: freshness is now applied
  to each wording's passage ranking *before* multi-wording RRF fusion, the emitted `TextHit.score`
  is always the exact authoritative score used to sort the list (guaranteeing monotonically
  non-increasing scores across every result), and identical-text deduplication always retains the
  newest document
- spawned the background `code/texts` v5 -> v6 format and redaction upgrade on its own dedicated
  daemon startup thread (`memento-texts-upgrade`), preventing large code repositories (`> 1,500`
  symbols) from delaying `code/texts` conversion and ensuring unmasked `0.4.22` text `.store`
  segments are rewritten cleanly on disk at startup without requiring a manual `code index`; also
  added brief rename retries on Windows for concurrent readers
- removed `1.0` score saturation before freshness blending in `VaultIndex::rerank_interactive_page`
  so stronger exact/accented matches never tie-saturate with folded matches across 1-second `mtime`
  boundaries
- recognized standalone past calendar years in filenames and paths (e.g. `2023 nota.md`,
  `archive/2021/resumo.md`) as a fallback document date when no fuller date is present, while
  leaving current-year files, future years, and technical prefixes (`rfc-2023`, `port-2022`,
  `v2023`, `issue_2021`) untouched
- fixed 7 false-positive secret masks (`"voltei a senha para testar"`, `"the password was changed
  back to normal"`, `"cambié la contraseña a tiempo"`, `"gem push --key rubygems a.gem"`,
  `"wpa_passphrase prints the network block"`, `"pulumi config set --secret reads stdin"`, and
  `"SECRET_KEY_ROTATION=monthly"`)
- bumped `REDACTION_RULE_VERSION` to `12` and added redaction for 13 additional secret formats
  (unquoted, single-quoted, double-quoted, 0–240 char prefixes, and 4-separator same-line
  repetition): `"defini a senha como …"`, `"coloquei … como senha"`, `"ficou … a senha do banco"`,
  `"mudaram a senha do wifi pra …"`, `"new pw is …"`, `"use … as the password"`,
  `"la contraseña quedó en …"`, `bw unlock …`, `bw login <user> …`,
  `az storage blob list --account-key …`, `cypher-shell -u <user> -p …`, `zfs load-key … <<< …`,
  and `sops --set '["pw"] "…"' …`

## [0.4.27] - 2026-12-27

### Fixed

- preserved all indexed project documents across `code/texts` schema upgrades (`v5 -> v6`, e.g.
  `0.4.22 -> 0.4.27`) and missing-text recovery (`0.4.23 -> 0.4.27`):
  - readable legacy v5 indexes remain searchable with live defense-in-depth secret redaction and
    accurate per-project `text_files` counts in `status --json` while a background staging rebuild
    converts all projects atomically to v6
  - running `code index` on a single project upgrades v5 -> v6 while preserving every other
    indexed project instead of wiping `texts_meta.json`
  - missing `code/texts` stores auto-rebuild all projects from `repo_meta.json` in the background
    and emit `"textos sendo reindexados"` instead of `"nenhum texto encontrado"` while rebuilding
- added freshness / recency ranking and score blending to direct vault search (`search --path` and
  `search --vault` via `libmemento::vault_graph::search_vault_root`) so fresher notes consistently
  beat older equal notes in both rank and emitted score
- expanded calendar date recognition in `libmemento::freshness` and `vault_search` (`NOTES_VERSION`
  bumped to `7` with automatic zero-downtime staging migration):
  - added Obsidian YAML frontmatter date extraction (`date:`, `updated:`, `modified:`, `created:`,
    etc.) across `search --path`, `search --vault`, indexed `search` / `--semantic`, and project
    texts
  - added `YYYYMMDD`, `DD-MM-YYYY` / `DD.MM.YYYY` / `DD/MM/YYYY`, and `YYYY.MM.DD` date formats
  - ignored future dates (`> now + 1 day`, e.g. `2099-01-01`) so old notes with future dates fall
    back to real filesystem `mtime` instead of masquerading as brand new
- fixed 4 false-positive secret masks (`"a senha voltou a ser pedida"`, `"a senha voltou a ser
  exigida no login"`, `"ansible-vault encrypt_string reads stdin"`, and
  `"gh auth login --with-token reads stdin"`) by filtering passive password-state participles and
  expanding CLI documentation-prose detection (`stdin`, `stdout`, `stderr`, etc.)
- bumped `REDACTION_RULE_VERSION` to `11` and closed all remaining reported secret leaks:
  - `expect -c` scripts containing earlier `expect "..."` statements separated by `;` before `send`
  - unquoted common-word values assigned to named secret env keys (`STRIPE_TOKEN=…`,
    `API_KEY_PROD=…`, `SECRET_KEY_2=…`, `JWT_SIGNING_KEY=…`) while keeping code types and
    placeholders intact
  - 12 additional secret formats across unquoted, single-quoted, double-quoted, 0–240 char prefix,
    and same-line dual-occurrence forms (`"troca a senha pra …"`, `"voltei a senha para …"`,
    `"the password was changed back to …"`, `"cambié la contraseña a …"`,
    `poetry config http-basic.<repo> <user> …`, `cargo login …`, `gem push --key …`,
    `wpa_passphrase <ssid> …`, `pdftk … input_pw …`, `AGE-SECRET-KEY-…`,
    `pulumi config set --secret <key> …`, and `TWILIO_SID_AUTH=…`)
- enabled automatic `mementod.log` rotation (`3 × 20 MiB` default cap): `memento-cli` now passes
  `MEMENTO_LOG_FILE` when auto-starting `mementod` (backward-compatible with older daemon
  binaries), and `mementod` also rotates both `launchd.log` and `mementod.log` at startup and
  every 60 seconds when run without `--log-file`

## [0.4.26] - 2026-12-27

### Added

- added a shared freshness / recency scoring module (`libmemento::freshness`) using non-saturating
  hyperbolic decay (`base * (1 - w + w * 1 / (1 + age_days / half_life_days))`) and document-date
  resolution (explicit dates in paths/titles take precedence over filesystem `mtime` so bulk syncs
  never make dated archives appear brand new, while undated living documents use real `mtime`)
- embedded freshness boost across every retrieval surface with full TDD coverage:
  - interactive vault search (`search_paged`) with pre-rerank over-fetching and hybrid vault search
    (`search_hybrid_question`)
  - project document / passage search (`code/texts`)
  - agent session search (`sessions search`, applied after `low_confidence` gating so weak recent
    noise never masks `low_confidence`)
  - operational memory (`ops search` / `diagnose`)
  - code search (`code search`, subtle bounded preference using in-memory fingerprint mtimes after
    `low_confidence` gating so exact/semantic matches are preserved while active code wins ties)
  - semantic daemon search (`mementod /query`), falling back to file `mtime` when undated documents
    lack a date token in their path or title
- exposed `features.freshnessBoost: true` in `memento capabilities --json`

### Fixed

- fixed Claude, Codex, Droid, and legacy OpenClaw JSONL session parsers so real RFC3339 message
  timestamps take precedence over filesystem `mtime` instead of being overridden whenever a file
  copy or sync touches `mtime`

## [0.4.25] - 2026-12-27

### Fixed

- made `scripts/test-target-guard.sh` portable across Linux (`dash` `/bin/sh`) and macOS (`zsh`/`bash`)
  so the multi-platform release workflow and Homebrew tap publish all `0.4.24` disk, index, and
  log-rotation optimizations cleanly

## [0.4.24] - 2026-12-27

### Added

- added `scripts/target-guard.sh` (+ `make target-guard` / `make target-guard-test`, invoked at the
  end of `make release-check`) to prevent unbounded Cargo `target/` growth by cleaning only when
  size exceeds 30 GiB and no active `cargo`/`rustc` process is running
- added informative per-project file counts, source byte totals, and Tantivy index storage
  summaries to `/status` and `memento status` (`indexed_projects` and `index_storage`, additive
  optional JSON fields; deduplicates files shared between code and text indexes)
- added bounded log rotation (`3 × 20 MiB` by default, configurable via `MEMENTO_LOG_MAX_BYTES`
  and `MEMENTO_LOG_BACKUPS`) and optional `--log-file` / `MEMENTO_LOG_FILE` output in `mementod`,
  including safe in-place copy-truncate rotation for `launchd.log`

### Changed

- configured `[profile.dev]` with `debug = "line-tables-only"` and `[profile.dev.package."*"]`
  with `debug = false`, and set `CARGO_INCREMENTAL ?= 0` in `Makefile` to curb dev build disk
  growth while preserving file/line backtraces
- changed the default `mementod` tracing filter from `info` to `info,lopdf=error,pdf_extract=error`
  (preserving `RUST_LOG` as top priority) to eliminate multi-million-line PDF parser warning spam
- switched `unfolded_copy` and `tags_text` in the vault and passage indexes to `WithFreqs` (zero
  `.pos` overhead) and restricted `unfolded_copy` to non-ASCII tokens (avoiding ASCII duplication
  with `body`), intersecting folded positional phrases with `unfolded_copy` terms to preserve exact
  accent-sensitive ranking with zero retrieval loss; bumped `NOTES_VERSION` and passage
  `FORMAT_VERSION` to `6` for automatic migration via `replace_older_layout`

### Fixed

- prevented `TextIndex::open()` (`code/texts`) from discarding existing project document indexes on
  reads when `REDACTION_RULE_VERSION` advances; reads now keep serving all indexed projects with
  full defense-in-depth redaction while targeted in-place migration rewrites only affected
  documents and runs Tantivy orphan GC
- applied `compact_merge_policy()` and post-migration orphan GC in `migrate_stale_redaction_repos`,
  and logged background vault upgrade errors instead of silently ignoring them

## [0.4.23] - 2026-12-27

### Fixed

- fixed a regression in `ldappasswd`, `keytool`, `jarsigner`, and `snmpwalk`/`snmp*` where a
  stray quote in the outer command-span regex caused double-quoted credential arguments
  (`-s "SECRET"`, `-storepass "SECRET"`, `-A "SECRET"`) to be skipped
- eliminated first-call stale secret leaks on session upgrades with 60+ sessions (`sessions list`,
  `sessions search`, and `preflight`) by re-parsing small JSONL/Markdown hits directly from disk
  within an 80 ms budget while `is_redaction_outdated()` is active and withholding unverified
  stale titles/summaries for any remaining hits until background refresh completes
- supported quotes around only the password after `user:` or `user/` across CLI pair rules
  (`secretsdump.py`, `wmiexec.py`, `impacket-*`, `http --auth`, `curl -u`, `etcdctl --user`,
  `wfuzz --basic`, `sqlplus`, `smbclient -U`, `chpasswd`, `skopeo`, and `lftp`), plus direct
  token arguments on `gh auth login --with-token` and quoted values in `"wifi: ..., senha \"...\""`
- masked quoted secret values containing spaces across all named secret keys (`API_KEY_PROD="..."`,
  `SECRET_KEY_2="..."`, `STRIPE_TOKEN="..."`, `JWT_SIGNING_KEY="..."`, `client_secret_v3: "..."`),
  short truncated unclosed quotes at end-of-line (`DB_PASSWORD='ZxA…`), and multi-word unquoted
  values inside `dbt --vars 'pw: ...'`

### Security

- expanded secret redaction to 13 additional formats (tested unquoted, single-quoted, and
  double-quoted, with 3+ innocent controls, 4-separator repetition, and 0–240 char prefixes) and
  bumped `REDACTION_RULE_VERSION` to `10`: `"troque a senha para ..."`, `"a senha voltou a ser ..."`,
  `twine upload -p ...`, `skopeo copy --creds app:...`, `ansible-vault encrypt_string ...`,
  `impacket-getTGT dom/app:...`, `GetNPUsers.py dom/app:...`, `lftp -u app,...`, `ncftp -p ...`,
  `keepassxc-cli ... <<< ...`, `cryptsetup ... <<< ...`, `expect -c 'send "...\r"'`, and
  `rsync --password-file=<(echo ...)` (plus Tcl `$env(VAR)` reference recognition)

### Performance

- added automatic Tantivy orphan-segment garbage collection (`gc_tantivy_index_dir`, reclaiming
  both `.managed.json`-tracked and untracked orphaned segments safely under the exclusive writer
  lock, including on no-op refreshes and startup) and tuned `LogMergePolicy`
  (`min_num_segments = 6`, `del_docs_ratio_before_merge = 0.20`) across vault, code, passages, and
  session indexes

## [0.4.22] - 2026-12-27

### Fixed

- redacted code snippets, signatures, doc comments, and compact body digests in `code_memory`
  BEFORE truncating lines with `…` or capping character counts so long lines (e.g. 100–240 chars
  before a quoted credential) never lose their closing quote before redaction; also made quoted
  credential rules mask through end-of-line when a quote is unclosed
- upgraded `ldappasswd` redaction to a two-level quote-aware command span so multiple credential
  flags (`-a`, `-s`, `-w`) on the same command line are all masked
- added quote-position and escaping support across CLI secret rules: whole-option quotes
  (`xfreerdp '/p:...'` and `xfreerdp "/p:..."`), backslash-escaped double quotes (`\"`) and
  POSIX-escaped single quotes (`'\''`) inside `curl -u`, `http --auth`, and other quoted CLI
  credentials, `@` inside `sqlplus` and Impacket passwords, and unquoted `printf %s` format
  arguments in `--password-command`
- eliminated 5 prose false positives (`mosquitto_passwd -b needs three values`,
  `rabbitmqctl add_user creates the user`, `troquei a senha do banco, a nova é melhor`,
  `htpasswd -b takes the password`, and `openssl enc -k means the key`) while preserving masking
  of common-word passwords such as `ldapsearch -D cn=a -w primavera -b x`
- refreshed matched stale vault notes directly from disk during the brief background upgrade
  window (`outdated_refresh_plan`) so even prior-version escaped-quote artifacts never leak on
  the very first `search` or `preflight` call

### Security

- expanded secret redaction to 18 additional formats (with 3+ innocent phrase controls, same-line
  repetition across 4 separators, and 0–240 char prefix coverage) and bumped
  `REDACTION_RULE_VERSION` to `9`: `SUPABASE_SERVICE_ROLE=...`, `mongodump` (and sibling MongoDB
  tools) `-p`, `"a senha foi trocada, use ..."`, `psql -W`, `etcdctl --user app:...`,
  `az sql server create ... -p`, `hydra`/`medusa`/`patator -p`, `ncrack --pass` (leaving `-P`
  wordlist files intact), `wfuzz --basic`/`--ntlm`/`--digest app:...`, Impacket `.py` scripts
  (`wmiexec.py`, `secretsdump.py`, etc.), `kinit`/`passwd`/`smbpasswd`/`vncpasswd ... <<< ...`,
  `chpasswd <<< app:...`, `ipmitool -P`, `snmpwalk`/`snmp*` `-A` and `-X` (multi-flag same line),
  and `dbt --vars 'pw: ...'`

## [0.4.21] - 2026-12-27

### Fixed

- closed a first-call upgrade edge case where quoted credentials partially masked by older
  versions (e.g. `curl -u 'admin:[REDACTED_SECRET];tail'`, `http --auth 'app:[REDACTED_SECRET] & tail'`,
  or `restic --password-command 'echo [REDACTED_SECRET];tail'` stored by `0.4.19`) were skipped
  during read-time re-redaction because `is_reference` matched any string starting with `[redacted`;
  now only complete `[REDACTED...]` placeholders are treated as already masked

## [0.4.20] - 2026-12-27

### Fixed

- made quote-bearing CLI credential redaction (`curl -u`, `http --auth`, `smbclient -U`,
  `restic --password-command`, `impacket-*`, and `sqlplus`) quote-aware across single and double
  quotes so passwords containing spaces, `;`, or `&` inside quotes (e.g.,
  `curl -u 'admin:abc;def' url`, `restic --password-command 'echo abc & def'`) are masked all
  the way to the closing quote instead of stopping at the first shell separator
- prevented false redaction on CLI flag documentation prose (such as
  `ldapsearch -w reads the password` or `evil-winrm -p accepts the password`) by detecting
  unquoted documentation verbs followed by prose articles/prepositions

### Security

- expanded secret redaction to 18 additional credential formats (with 3+ innocent phrase controls
  and same-line repetition coverage per format) and bumped `REDACTION_RULE_VERSION` to `8`:
  `evil-winrm -p`, `crackmapexec`/`cme`/`nxc`/`netexec -p`, `rdesktop -p`, `cqlsh -p`,
  `smbmap -p`, `useradd`/`usermod -p`, `security add-generic-password -w` (plus
  `add-internet-password`/`unlock-keychain`/`set-keychain-password`, leaving
  `find-generic-password -w` intact), `ldappasswd -s`/`-a`, `mosquitto_passwd -b`,
  `rabbitmqctl add_user`/`change_password`, `op signin ... <<<` (and `echo ... | op signin`),
  `networksetup -setairportnetwork`, `sqlplus app/...@db`, `xfreerdp /p:...`,
  colon/comma-bridged change clauses (`a senha mudou: agora é ...`,
  `troquei a senha do banco, a nova é ...`), `service_role do supabase: ...`, and `chave anon: ...`

## [0.4.19] - 2026-12-26

### Fixed

- fixed greedy command/SQL regex spans across 15+ CLI and SQL redaction rules (`sqlcmd -P`,
  `mysql -p`, `mongosh -p`, `docker login -p`, `redis-cli -a`, `curl -u`, `http --auth`,
  `openssl -k`, `sshpass -p`, `ssh-keygen -N`, `zip -P`, `unzip -P`, `sudo -S <<<`,
  `GRANT ... IDENTIFIED BY`, `7z -p`, `smbclient -U`, `echo ... | ...`) by switching inter-token
  gaps to lazy quantifiers (`{0,N}?`), so repeated credentials on the same line separated by
  ` e depois `, ` · `, ` && `, `, `, or `; ` are all redacted
- prevented stale pre-upgrade leaks during the first moments after daemon startup: `OpsLayer::open`
  now starts outdated session `REDACTION_RULE_VERSION` upgrades immediately on daemon boot,
  on-read session masking covers repeated commands in `U: ... · A: ...` summaries, `VaultIndex::excerpts`
  redacts full `title` and outdated `body` text *before* Tantivy slices fragments or injects
  highlight markers (`\u{f}`/`\u{e}`), and `MementoManager::get_document` also redacts document
  titles on read

### Security

- expanded secret redaction to 9 additional credential formats (with 3+ innocent phrase controls
  and same-line repetition tests per format) and bumped `REDACTION_RULE_VERSION` to `7`:
  `net user app ... /add`, `restic --password-command 'echo ...'` (and generic `--password-command`
  with `echo`/`printf`), `htpasswd -b`/`-nb`, `mosquitto_pub`/`mosquitto_sub` `-P`/`--pw`,
  `ldapsearch`/`ldap*` `-w`, `impacket-*` `[domain/]user:pass@host`, `gpg --passphrase ...`,
  comma-bridged change clauses (`minha senha do banco mudou, agora é ...`), and extended key
  modifiers (`anon key do supabase: ...`, `service role key do supabase: ...`)

## [0.4.18] - 2026-12-26

### Fixed

- moved large-vault (> 500 notes) `REDACTION_RULE_VERSION` refreshes in `mementod`'s `Hybrid`
  vault search layer to a coalesced background thread (while small vaults <= 500 notes still
  refresh synchronously and all reads apply defense-in-depth redaction) so `mementod` binds its
  Unix socket in under a second even after upgrading machines with 20,000+ vault notes

## [0.4.17] - 2026-12-26

### Fixed

- moved large multi-repository `CodeStore` `REDACTION_RULE_VERSION` migrations (> 1,500 stale
  symbols) off the `mementod` startup path into a low-memory per-repo / per-file background
  thread (O(1) file RAM, 512 KB per-file cap) with defense-in-depth redaction on `CodeHit`
  metadata reads so `mementod` binds its Unix socket immediately after upgrading machines with
  dozens of indexed repositories

## [0.4.16] - 2026-12-26

### Fixed

- added a shared monotonic `REDACTION_RULE_VERSION` across vault graph disk caches (bumping
  magic to `MMVG0004`), vault search indexes (`vault_meta.json`), project text passage indexes
  (`text_meta.json`), session metadata (`sessions_meta.json`), and code repository metadata
  (`repo_meta.json`) so upgrading Memento automatically refreshes stale cached text, note
  titles, and session summaries without recomputing dense embeddings or requiring `--no-cache`
  or manual re-indexing
- preserved UI guidance phrases like `passphrase: leave empty`, `passphrase: leave blank`, and
  `frase secreta: deixe em branco` from false secret redaction while continuing to redact real
  multi-word passphrases
- expanded the short-query technical glossary (`excluir modelo baixado`, `validar formulário`,
  `cola de trabajos`, plus post-noun adjective reordering) and shielded `downloads` plus
  Romance software nouns (`fila`/`cola` -> `queue`, `pruebas` -> `tests`) before MarianMT so
  longer queries like `onde a fila de downloads é limitada` translate accurately
  (`Where is the queue of downloads limited?`)

### Security

- expanded secret redaction to 9 additional credential formats (with 3+ innocent phrase
  controls per format): `LDAP_BIND_PW=...` (and contextual `*pw` variables), driver-qualified
  database URLs (`mysql+pymysql://...`, `postgresql+asyncpg://...`), `keytool`/`jarsigner`
  password flags (`-storepass`, `-keypass`, etc.), `sqlcmd`/`bcp` `-P`, `rclone obscure`,
  Doppler tokens (`dp.st....`), Windows `net use` passwords (before and after `/user:`),
  space-separated `senha <secret>` (`wifi: rede Casa, senha ...`), and physical/entry numeric
  codes (`o código do alarme é 123456`, `código do portão`)
- added redaction for edge-case Python credential literals: multi-argument secret constructors
  (`Credential("app", "literal")`, preserving the 1st label argument), typed secret dictionary
  values (`dict[str, Credential] = {"a": "literal"}`, preserving keys and non-secret dicts),
  and Python f-string/byte-string constructor literals (`SecretStr(f"literal")`,
  `SecretStr(b"literal")`, while preserving pure interpolations like `SecretStr(f"{env_secret}")`)

## [0.4.15] - 2026-12-26

### Fixed

- eliminated false secret redaction regressions on ordinary text and Markdown tables
  (`second pass: remove dead code`, `first pass: tokenize input`,
  `new password -> confirm password`, `frase secreta: opcional`,
  `| suite | pass | fail |` with `todas`, and `| tabela | chave |` with `id_pedido`) by
  requiring credential-like entropy on ambiguous bare `pass`, `chave`, and `->` targets,
  guarding ordinal/stage modifiers before `pass`, and joining session `summary` lines with
  ` · ` instead of ` | ` so Markdown tables never bleed into adjacent reply turns
- preserved Python forward-reference (`credential: "Credential" = load()`) and dotted
  module-qualified (`credential: models.Credential = models.load()`) type annotations while
  redacting hardcoded string literals inside typed forward-ref assignments, PascalCase
  constructors (`Credential("...")`, `SecretStr("...")`), and container literals
  (`list[Credential] = ["..."]`) without falsely masking lowercase env/config getters
- added a fast deterministic short-query technical glossary before MarianMT so short PT/ES/FR
  queries (`mover arquivo`, `limite de tokens`, `fila de jobs`, `erro de login`,
  `tamanho do buffer`, `ejecutar pruebas`, `excluir sessão`, `validar token`) translate
  faithfully without NMT hallucinations, shielded `login` and `buffer` for longer queries, and
  kept English phrases (`social login`, `si units`) untranslated

### Security

- expanded secret redaction to 20 additional credential formats (with 3+ innocent phrase
  controls per format): password-only URLs (`redis://:...@host`), broker/automation secrets
  (`MQTT_PASS=...`, `RABBITMQ_DEFAULT_PASS=...`, `ansible_become_pass: ...`), CLI login and
  archive/key/vault flags (`az login ... -p ...`, `npm config set //registry.../:_authToken ...`,
  `unzip -P ...`, `7z x -p...`, `ssh-keygen -N ...`, `smbclient -U user%...`, `vault login ...`),
  `.netrc` entries (`machine ... login ... password ...`), sensitive `Cookie:`/`Set-Cookie:`
  session/auth values, SQL `CREATE/ALTER USER ... IDENTIFIED BY '...'`, Spanish
  `la clave del wifi es ...`, `my pass is ...`, multi-word `passphrase: ...`, persistence
  verbs (`a senha continua ...`), comma-separated chat credentials (`anota aí a senha, ...`),
  `código 2FA: ...`, and multi-line XML `<setting name="..."><value>...</value></setting>`
  inside `#`/`//` comments; bumped `NOTES_VERSION` and passage `FORMAT_VERSION` to `5`

## [0.4.14] - 2026-12-26

### Fixed

- restored and expanded short Portuguese/Spanish query translation detection so queries with
  Romance connectors (`de`, `da`, `del`, contextual `do`/`no`, `em`, `na`, `ao`), Romance
  infinitive verbs (`abrir`, `mover`, `cancelar`, `ler`, `copiar`, `-ar`/`-ir` verbs), or
  unambiguous Romance UI/code nouns (`arquivo`, `erro`, `tarefa`, `ajustes`, `rede`, `texto`,
  `servidor`, `disco`, `fila`, `limite`, `formato`) translate cleanly via the local Romance
  model (`opus-mt-ROMANCE-en`), while keeping English queries (`cancel download`, `open file`,
  `network error`, `parse config`, `parse doc comment`, and English tech stacks) untranslated
- prevented false secret redaction on single-word PascalCase type annotations (such as Python
  `credential: Credential = load()`, `credential: Optional[Credential] = load()`, and
  `credential: list[Credential] = []`) while still masking real literal values assigned to
  typed credential declarations (`credential: Credential = "RealLiteralSecret99"`)

### Security

- expanded secret redaction across sessions, code snippets, notes, CSV/Markdown tables,
  vault graphs, and preflight to cover `aws configure set <secret>`, `ftp://`/`sftp://` and
  additional protocol URLs with embedded credentials, `<service>_AUTH=...` (such as
  `REDIS_AUTH=...`), piped stdin credentials (`echo ... | docker login --password-stdin`),
  here-string credentials (`sudo -S <<< ...`), nested XML `<setting name="..."><value>...</value></setting>`,
  bare attribute pairs (`setting name="ApiKey" value="..."`), bare `pass: ...` (without
  masking test counts/percentages), space-separated `psw ...`, arrow separators
  (`senha do banco -> ...`, `new password -> ...`), modal copula linkers
  (`the api key should be ...`), 4–12 digit PINs (`o pin do cofre é 123456`, `PIN: 1234`),
  `código de acesso: ...`, `chave ssh: ...`, multi-word `frase secreta: ...`, and Markdown/CSV
  table columns named `chave` (while preserving `chave | valor` lookup tables); bumped
  `NOTES_VERSION` and passage `FORMAT_VERSION` to `4` so existing indexes refresh cleanly

## [0.4.13] - 2026-12-25

### Security

- expanded secret redaction across sessions, code snippets, notes, and preflight to cover
  bare backticked passwords without a verb (`senha \`...\``), compound secret variable names
  (`PGPASSWORD=...`, `PIN_COFRE=...` including 4+ digit PINs), Windows `setx <SECRET> ...`,
  `chave do wifi: ...`, `credencial: ...`, Portuguese/English password change sentences
  (`a nova senha ficou ...`, `troquei a senha para ...`, `the password was changed to ...`),
  `docker login -u ... -p ...`, `http --auth user:...`, `openssl enc -k ...`, and XML
  key/value attributes (`<add key="DbPassword" value="..."/>`); bumped `NOTES_VERSION` and
  Claude/Codex session parser stamps so existing indexes refresh cleanly
- prevented false redaction on PascalCase type annotations and scoped code calls/paths
  (`token: CancellationToken`, `password: PasswordField`,
  `let token = CancellationToken::new()`, `let password = rpassword::read_password()?`)
  across both named-secret and prose-secret redaction passes

### Fixed

- calibrated `low_confidence` dense similarity threshold smoothly for smaller repositories
  (`<10k` symbols), checked lexical agreement across the top 3 candidates, and preserved
  caller-requested large limits (`--limit 50`) while still emitting `low_confidence: true`
  and keeping compact 3-hit capping for default/small limits (`<= 10`)
- prevented English technical keyword queries (such as
  `"kubernetes ingress nginx helm chart"`) from triggering local translation when pure ASCII
  queries contain no non-English function words or morphological markers

## [0.4.12] - 2026-12-25

### Security

- secret redaction now masks credentials across Markdown tables in sessions (before newline
  flattening), numbered/commented and inline-escaped code snippets, suffixed secret variable
  names (`MINHA_APP_SECRET_KEY_V2`, `client_secret_v3`, `PASSWORD_DB`, `SENHA_BANCO`,
  `DATABASE_PASS`, `CHAVE_PRIVADA_APP`), Portuguese/English natural-language complements and
  backtick-quoted values, CLI secret flags (`mysql -p`, `sshpass -p`, `curl -u`,
  `redis-cli -a`), and XML/HTML secret tags (`<password>...</password>`), while bumping the
  vault notes and Claude session stamps so existing indexes refresh cleanly
- code declarations and UI validation text without real secrets (`let password: String`,
  `pub password: Option<String>`, `api_key: Option<String>`, `password = getpass()`,
  `"senha: obrigatória"`) are no longer falsely masked, and real assignments preserve the
  variable name (`password = [REDACTED_SECRET]`)

### Fixed

- `is_test` path classification is now versioned (`test_rule_version`) on `RepoMeta` and
  migrated in place across Tantivy and `vectors.bin` on open without re-embedding any
  vectors; `scripts/contracts/*` reference clients remain searchable in Top-50 (with gentle
  downranking instead of blanket test exclusion), while filename-based test/probe patterns
  stay classified as tests
- Portuguese code search on large (`>15k`-symbol) repositories now shields technical tokens,
  acronyms, filenames, and software loanwords with non-colliding prime placeholders around
  local MarianMT translation, formats Romance interrogatives cleanly for translation,
  recognizes dotted filenames/members as identifiers, eliminates the dense-vector cliff via
  targeted candidate `score_ids`, and balances dual-leg cosine alignment automatically
- `low_confidence` is always emitted in `code search --json` responses (including `false`),
  and Qwen3 out-of-domain threshold calibration flags unrelated queries with
  `low_confidence: true` and caps results to 3 candidates
- Claude session titles wrapped in `<pasted_content id="...">...</pasted_content ...>` are
  unwrapped cleanly while preserving the prompt text
- searches run immediately after `models download` skip cold query embedding while target
  repositories still have zero dense vectors (while still triggering background vector
  backfill), and background backfill yields immediately after cold model load when a live
  query is waiting

## [0.4.11] - 2026-12-25

### Fixed

- a daemon whose data directory was deleted stayed open forever, unreachable, beside the one
  in use. It now closes itself within 30 seconds, also when another daemon took over a new
  directory with the same name

## [0.4.10] - 2026-12-25

### Security

- credentials in notes no longer reach a search: they are masked before a note enters the
  index, and in the answers and documents that the daemon returns. The next
  `memento search index` reads every note again and replaces the index at once; the notes
  themselves are not changed
- passwords are also masked in Markdown tables and in sentences ("the password is ...",
  "a senha do wifi é ..."). The document index of the projects is built again on the next
  `memento code index`
- commands, fixes, and cached tool output stored under older rules are masked when loaded

### Fixed

- a vault index made by an older version kept its old layout forever, without the fields that
  match inflected words and accents. It is now made anew in the current layout, while
  searches keep using the old one

## [0.4.9] - 2026-12-25

### Security

- credentials are now masked whatever surrounds their name (`STRIPE_SECRET_KEY`,
  `dbPassword`, `AWS_SECRET_ACCESS_KEY`, `senha`), in the columns of a table and as
  whole JSON values; Stripe, Supabase, GitLab, npm, SendGrid, and Telegram keys and
  JSON Web Tokens are recognized without a name. The document index of the projects is
  discarded and built again on the next `memento code index`, because it may hold
  values that the previous rules let through
- updated `rmcp`, `serde_json`, `url`, `zstd`, `tokio`, and `rustix` to versions without
  known advisories
- the document tools now require Pillow 13 and pypdf 7.2 or later: earlier versions had
  critical flaws in how they read images and PDFs

### Fixed

- one broken document can no longer hold the index: text extraction stops after
  120 seconds and character recognition after 600, along with every program they
  started (`MEMENTO_DOC_TIMEOUT_SECS`)
- agent sessions kept in SQLite are read without the `sqlite3` program, which Windows
  and minimal Linux systems do not have; their sessions were silently missing there
- `vs_corpus` and `vs_orphans` load on Windows, with a lock that works there too
- the release check installs the published Homebrew formula through a local, trusted tap,
  as Homebrew no longer accepts loose formula files

## [0.4.8] - 2026-12-25

### Added

- layout-aware PDF reading (`pdf_visuals`, `extract-pdf`) that turns embedded
  screenshots into cited quotes: X posts, news articles, videos, and other social
  or official sources, classified from the picture itself and its hyperlink
- on-device OCR through Apple Vision, with Tesseract as the cross-platform
  engine and a content-addressed cache
- publication date and time for each screenshot, decided by repeated readings,
  URL and weekday evidence, and exact X status timestamps, with a confidence level
- PDF backgrounds that an exporter cut into pieces are no longer read as pictures,
  and no date later than the last dated link of a news document is accepted
- detection and repair of hyperlinks that a PDF attaches to the wrong picture, and
  of post links whose id does not match the clock printed in the screenshot
- multi-format document extraction for indexed project directories (`txt`, `md`,
  `csv`, `tsv`, `json`, `jsonl`, `ipynb`, `yaml`, `toml`, `html`, `xml`, `pdf`,
  `docx`, `pptx`, `xlsx`, `odt`, `ods`, `odp`, `epub`, `rtf`, and legacy office
  formats), searchable as multilingual prose beside the code (`memento code search`,
  `memento_search_code`) or alone with `--kind text`
- reading of pages merged into one bitmap: framed or linked pictures are told apart
  from the surrounding prose, which is recovered column by column
- automatic background dense-vector backfill (`POST /code/backfill` and on first
  search after `memento models download`) so repos indexed before models were
  downloaded gain hybrid vectors without manual re-indexing

### Fixed

- `sessions list`, `sessions search`, and `preflight` now respond immediately from
  the existing index (<500 ms even with multi-GB SQLite databases) and refresh
  changed session stores incrementally row-by-row in the background with a warning
- `preflight` stays under 500 ms during initial repository indexing by bounding
  background embedding micro-batches and launching code/session/pinned lookups in
  parallel with semantic expansion
- `sessions search` `low_confidence` now accepts clearly separated top-1 hits and
  transcript matches while still flagging weak single-word generic overlaps
- session title cleaning strips Codex `# Context from my IDE setup:` /
  `<user_action>` wrappers and Claude `Original request` / complementary guidance
  scaffolding
- Portuguese code search on large (>15k-symbol) repositories fixes MarianMT
  `unk_id` corruption, repeat loops, `"como ..."` -> `"as ..."` rewrites,
  preserved English technical nouns, contract/e2e probe filtering, and demotion of
  boilerplate constructors (`*.init`, short `default`/`new`, `__init__`,
  `constructor`) on behavioral questions
- macOS Intel (`x86_64-apple-darwin`) release binaries are now ad-hoc signed and
  verified with `codesign --verify --strict`, and Windows `.zip` release archives
  now emit POSIX `/` path separators
- projects that hold only documents were written again on every `memento code index`
  run, because their absent embeddings were taken for a pending backfill
- a code search over all projects walked every one of them on disk before it
  answered, which took seconds in a large workspace; projects that do not fit in
  the 150 ms budget, or are known to be slow to walk, are now checked in the
  background, at most once a minute

## Older Releases

Releases `0.1.0` through `0.3.0` have been archived in
[docs/changelog-archive-0.1-0.3.md](docs/changelog-archive-0.1-0.3.md).

[Unreleased]: https://github.com/ArvorCo/memento/compare/v0.4.38...HEAD
[0.4.38]: https://github.com/ArvorCo/memento/compare/v0.4.37...v0.4.38
[0.4.37]: https://github.com/ArvorCo/memento/compare/v0.4.36...v0.4.37
[0.4.36]: https://github.com/ArvorCo/memento/compare/v0.4.35...v0.4.36
[0.4.35]: https://github.com/ArvorCo/memento/compare/v0.4.34...v0.4.35
