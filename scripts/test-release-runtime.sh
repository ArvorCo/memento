#!/usr/bin/env bash

set -euo pipefail

memento_smoke_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
memento_smoke_bin_input="${1:-$memento_smoke_repo_root/target/release}"
memento_smoke_preset="${2:-auto}"

case "$memento_smoke_preset" in
  auto | mac | linux) ;;
  *)
    printf 'Usage: %s [binary-directory] [auto|mac|linux]\n' "$0" >&2
    exit 2
    ;;
esac

if [[ ! -d "$memento_smoke_bin_input" ]]; then
  printf 'Release binary directory is missing: %s\n' "$memento_smoke_bin_input" >&2
  exit 1
fi
memento_smoke_bin_dir="$(cd "$memento_smoke_bin_input" && pwd -P)"

for memento_smoke_binary in memento mementod memento-mcp; do
  if [[ ! -x "$memento_smoke_bin_dir/$memento_smoke_binary" ]]; then
    printf 'Release binary is missing or not executable: %s\n' \
      "$memento_smoke_bin_dir/$memento_smoke_binary" >&2
    exit 1
  fi
done

memento_smoke_temp_base="${RUNNER_TEMP:-${TMPDIR:-/tmp}}"
memento_smoke_temp_base="${memento_smoke_temp_base%/}"
mkdir -p "$memento_smoke_temp_base"
memento_smoke_root="$(mktemp -d "$memento_smoke_temp_base/memento-release-smoke.XXXXXX")"
memento_smoke_runtime="$memento_smoke_root/runtime"
memento_smoke_vault="$memento_smoke_root/vault"
memento_smoke_pid_path="$memento_smoke_runtime/mementod.pid"

memento_smoke_stop_daemon() {
  local pid=""
  local command=""
  if [[ -f "$memento_smoke_pid_path" ]]; then
    pid="$(tr -dc '0-9' <"$memento_smoke_pid_path")"
  fi
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return
  fi
  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  if [[ "$command" != *"$memento_smoke_bin_dir/mementod"* ]]; then
    printf 'Refusing to stop PID %s because it is not the smoke daemon: %s\n' \
      "$pid" "$command" >&2
    return
  fi

  kill "$pid" 2>/dev/null || true
  for _ in {1..50}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      return
    fi
    sleep 0.1
  done
  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  if [[ "$command" == *"$memento_smoke_bin_dir/mementod"* ]]; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

memento_smoke_cleanup() {
  memento_smoke_stop_daemon
  case "$memento_smoke_root" in
    "$memento_smoke_temp_base"/memento-release-smoke.*)
      rm -rf -- "$memento_smoke_root"
      ;;
    *)
      printf 'Refusing to remove unexpected smoke directory: %s\n' "$memento_smoke_root" >&2
      ;;
  esac
}

trap memento_smoke_cleanup EXIT

memento_smoke_capture() {
  local label="$1"
  shift
  if ! memento_smoke_output="$("$@" 2>&1)"; then
    printf 'Release smoke step failed: %s\n%s\n' "$label" "$memento_smoke_output" >&2
    return 1
  fi
}

memento_smoke_assert_contains() {
  local label="$1"
  local text="$2"
  local expected="$3"
  if ! grep -F -- "$expected" <<<"$text" >/dev/null; then
    printf 'Release smoke assertion failed: %s lacks %s\n%s\n' \
      "$label" "$expected" "$text" >&2
    return 1
  fi
}

memento_smoke_capture "memento version" "$memento_smoke_bin_dir/memento" --version
memento_smoke_cli_full="${memento_smoke_output#* }"
memento_smoke_cli_version="${memento_smoke_cli_full%% *}"
memento_smoke_capture "mementod version" "$memento_smoke_bin_dir/mementod" --version
memento_smoke_daemon_full="${memento_smoke_output#* }"
memento_smoke_capture "memento-mcp version" "$memento_smoke_bin_dir/memento-mcp" --version
memento_smoke_mcp_full="${memento_smoke_output#* }"

if [[ ! "$memento_smoke_cli_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
  printf 'Release CLI returned a malformed version: %s\n' "$memento_smoke_cli_full" >&2
  exit 1
fi
if [[ "$memento_smoke_cli_full" != "$memento_smoke_daemon_full" ]] || \
  [[ "$memento_smoke_cli_full" != "$memento_smoke_mcp_full" ]]; then
  printf 'Release binary versions differ: CLI=%s daemon=%s MCP=%s\n' \
    "$memento_smoke_cli_full" "$memento_smoke_daemon_full" "$memento_smoke_mcp_full" >&2
  exit 1
fi

mkdir -p "$memento_smoke_runtime" "$memento_smoke_vault"
printf '# Release evidence\n\nThe verified release memory phrase is heliotrope falcon 7319.\n' \
  >"$memento_smoke_vault/release-evidence.md"

export MEMENTO_DATA_DIR="$memento_smoke_runtime"
cd "$memento_smoke_root"

memento_smoke_capture \
  "init" \
  "$memento_smoke_bin_dir/memento" init \
  --preset "$memento_smoke_preset" \
  --vault-root "$memento_smoke_vault" \
  --schedule 24h \
  --force
memento_smoke_assert_contains "init" "$memento_smoke_output" "Daemon reachable"

memento_smoke_capture "doctor" "$memento_smoke_bin_dir/memento" doctor
memento_smoke_assert_contains "doctor" "$memento_smoke_output" "0 fail"

memento_smoke_capture \
  "initial sync" \
  "$memento_smoke_bin_dir/memento" sync obsidian "$memento_smoke_vault" --json
memento_smoke_assert_contains "initial sync" "$memento_smoke_output" '"added_files":1'
memento_smoke_assert_contains "initial sync" "$memento_smoke_output" '"chunks_synced":1'

memento_smoke_capture \
  "idempotent sync" \
  "$memento_smoke_bin_dir/memento" sync obsidian "$memento_smoke_vault" --json
memento_smoke_assert_contains "idempotent sync" "$memento_smoke_output" '"chunks_synced":0'
memento_smoke_assert_contains "idempotent sync" "$memento_smoke_output" '"unchanged_files":1'

memento_smoke_capture "learn" "$memento_smoke_bin_dir/memento" learn --json
memento_smoke_assert_contains "learn" "$memento_smoke_output" '"eigenvectors_computed":'

memento_smoke_capture "status" "$memento_smoke_bin_dir/memento" status --json
memento_smoke_assert_contains "status" "$memento_smoke_output" '"runtime_segments_ready":true'
memento_smoke_assert_contains "status" "$memento_smoke_output" '"total_chunks":1'
memento_smoke_assert_contains "status" "$memento_smoke_output" '"total_sources":1'

memento_smoke_capture \
  "grounded query" \
  "$memento_smoke_bin_dir/memento" query "heliotrope falcon 7319" \
  --limit 1 \
  --output compact \
  --max-content-chars 200
memento_smoke_assert_contains "grounded query" "$memento_smoke_output" "heliotrope falcon 7319"
memento_smoke_assert_contains "grounded query" "$memento_smoke_output" "release-evidence.md"

printf 'Release runtime smoke passed: version %s, idempotent sync, learned state, grounded provenance.\n' \
  "$memento_smoke_cli_version"
