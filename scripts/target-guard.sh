#!/usr/bin/env bash
set -euo pipefail

# Safeguard against unbounded Cargo target/ growth.
# If target/ exceeds TARGET_MAX_GB (default 30 GiB) and no active cargo/rustc
# process is running, cleans the target directory.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET_DIR="${TARGET_DIR:-${REPO_ROOT}/target}"
TARGET_MAX_GB="${TARGET_MAX_GB:-30}"
TARGET_MAX_KB="${TARGET_MAX_KB:-$((TARGET_MAX_GB * 1024 * 1024))}"
TARGET_GUARD_PGREP_PATTERN="${TARGET_GUARD_PGREP_PATTERN:-cargo|rustc}"
TARGET_GUARD_DRY_RUN="${TARGET_GUARD_DRY_RUN:-0}"

usage() {
  cat <<'EOF'
Usage: scripts/target-guard.sh [--target-dir DIR] [--max-gb N] [--dry-run]

Checks the disk usage of Cargo's target directory. When it exceeds the threshold
and no active cargo/rustc build is running, cleans the directory with `cargo clean`.

Environment overrides:
  TARGET_DIR                  Target directory to check (default: <repo>/target)
  TARGET_MAX_GB               Size threshold in GiB (default: 30)
  TARGET_MAX_KB               Exact threshold in KiB (overrides TARGET_MAX_GB)
  TARGET_GUARD_PGREP_PATTERN  pgrep -fl pattern for active builds (default: cargo|rustc)
  TARGET_GUARD_CLEAN_CMD      Custom clean command (used by tests)
  TARGET_GUARD_DRY_RUN        Set to 1 to report without cleaning
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --max-gb)
      TARGET_MAX_GB="$2"
      TARGET_MAX_KB="$((TARGET_MAX_GB * 1024 * 1024))"
      shift 2
      ;;
    --max-kb)
      TARGET_MAX_KB="$2"
      shift 2
      ;;
    --dry-run)
      TARGET_GUARD_DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "target-guard: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${TARGET_DIR}" ]]; then
  echo "target-guard: ${TARGET_DIR} does not exist (0 KiB <= ${TARGET_MAX_KB} KiB); nothing to do."
  exit 0
fi

size_kb="$(du -sk "${TARGET_DIR}" | awk '{print $1}')"
size_human="$(du -sh "${TARGET_DIR}" | awk '{print $1}')"

if (( size_kb <= TARGET_MAX_KB )); then
  echo "target-guard: ${TARGET_DIR} is ${size_human} (${size_kb} KiB <= ${TARGET_MAX_KB} KiB); OK."
  exit 0
fi

has_active_build() {
  if [[ -z "${TARGET_GUARD_PGREP_PATTERN}" ]]; then
    return 1
  fi
  local matches
  matches="$(pgrep -fl "${TARGET_GUARD_PGREP_PATTERN}" 2>/dev/null || true)"
  if [[ -z "${matches}" ]]; then
    return 1
  fi
  # Filter out this script itself and the pgrep subshell.
  local filtered
  filtered="$(printf '%s\n' "${matches}" | awk -v self="$$" -v parent="${PPID}" '
    $1 == self || $1 == parent { next }
    /target-guard\.sh/ { next }
    /pgrep/ { next }
    { print }
  ')"
  [[ -n "${filtered}" ]]
}

if has_active_build; then
  echo "target-guard: ${TARGET_DIR} is ${size_human} (> ${TARGET_MAX_KB} KiB), but an active build (${TARGET_GUARD_PGREP_PATTERN}) is running; skipping clean." >&2
  exit 0
fi

if [[ "${TARGET_GUARD_DRY_RUN}" == "1" ]]; then
  echo "target-guard: [dry-run] ${TARGET_DIR} is ${size_human} (> ${TARGET_MAX_KB} KiB) and no build is active; would run clean."
  exit 0
fi

echo "target-guard: ${TARGET_DIR} is ${size_human} (> ${TARGET_MAX_KB} KiB) and no build is active; cleaning..."
if [[ -n "${TARGET_GUARD_CLEAN_CMD:-}" ]]; then
  eval "${TARGET_GUARD_CLEAN_CMD}"
else
  cargo clean --manifest-path "${REPO_ROOT}/Cargo.toml" --target-dir "${TARGET_DIR}"
fi

if [[ -d "${TARGET_DIR}" ]]; then
  after_human="$(du -sh "${TARGET_DIR}" | awk '{print $1}')"
  echo "target-guard: clean finished (${size_human} -> ${after_human})."
else
  echo "target-guard: clean finished (${size_human} -> removed)."
fi
