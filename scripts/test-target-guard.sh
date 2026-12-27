#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUARD="${SCRIPT_DIR}/target-guard.sh"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/memento-target-guard-test.XXXXXX")"
SLEEPER_PID=""
cleanup() {
  if [[ -n "${SLEEPER_PID}" ]]; then
    kill "${SLEEPER_PID}" 2>/dev/null || true
    wait "${SLEEPER_PID}" 2>/dev/null || true
  fi
  rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

FAKE_TARGET="${TMP_ROOT}/target"
mkdir -p "${FAKE_TARGET}"
# Create a ~128 KiB file inside the fake target directory.
dd if=/dev/zero of="${FAKE_TARGET}/artifact.bin" bs=1024 count=128 >/dev/null 2>&1

MARKER="${TMP_ROOT}/cleaned.marker"
CLEAN_CMD="rm -rf '${FAKE_TARGET}' && touch '${MARKER}'"

# 1. Below threshold -> must NOT clean.
TARGET_GUARD_PGREP_PATTERN="" \
TARGET_GUARD_CLEAN_CMD="${CLEAN_CMD}" \
  bash "${GUARD}" --target-dir "${FAKE_TARGET}" --max-kb 512 >/dev/null
if [[ -f "${MARKER}" || ! -f "${FAKE_TARGET}/artifact.bin" ]]; then
  echo "FAIL: cleaned target directory while below threshold" >&2
  exit 1
fi

# 2. Above threshold WITH an active matching process -> must SKIP cleaning safely.
# Launch a harmless background script whose path carries a unique sentinel name so
# `pgrep -fl` matches it identically on both macOS (BSD pgrep) and Linux (procps).
SENTINEL="memento_guard_active_build_$$"
SENTINEL_SCRIPT="${TMP_ROOT}/${SENTINEL}.sh"
cat > "${SENTINEL_SCRIPT}" <<'EOF'
#!/usr/bin/env bash
sleep 30
EOF
chmod +x "${SENTINEL_SCRIPT}"
"${SENTINEL_SCRIPT}" >/dev/null 2>&1 &
SLEEPER_PID=$!
sleep 0.1
if ! kill -0 "${SLEEPER_PID}" 2>/dev/null; then
  echo "FAIL: sentinel process failed to start" >&2
  exit 1
fi

TARGET_GUARD_PGREP_PATTERN="${SENTINEL}" \
TARGET_GUARD_CLEAN_CMD="${CLEAN_CMD}" \
  bash "${GUARD}" --target-dir "${FAKE_TARGET}" --max-kb 32 >/dev/null 2>&1
if [[ -f "${MARKER}" || ! -f "${FAKE_TARGET}/artifact.bin" ]]; then
  echo "FAIL: cleaned target directory while active build process was running" >&2
  exit 1
fi

kill "${SLEEPER_PID}" 2>/dev/null || true
wait "${SLEEPER_PID}" 2>/dev/null || true
SLEEPER_PID=""

# 3. Above threshold with --dry-run -> must NOT clean.
TARGET_GUARD_PGREP_PATTERN="" \
TARGET_GUARD_CLEAN_CMD="${CLEAN_CMD}" \
  bash "${GUARD}" --target-dir "${FAKE_TARGET}" --max-kb 32 --dry-run >/dev/null
if [[ -f "${MARKER}" || ! -f "${FAKE_TARGET}/artifact.bin" ]]; then
  echo "FAIL: --dry-run unexpectedly cleaned target directory" >&2
  exit 1
fi

# 4. Above threshold with NO active build -> MUST clean.
TARGET_GUARD_PGREP_PATTERN="__no_such_build_process_$$__" \
TARGET_GUARD_CLEAN_CMD="${CLEAN_CMD}" \
  bash "${GUARD}" --target-dir "${FAKE_TARGET}" --max-kb 32 >/dev/null
if [[ ! -f "${MARKER}" || -d "${FAKE_TARGET}" ]]; then
  echo "FAIL: did not clean target directory above threshold with no active build" >&2
  exit 1
fi

# 5. Missing target directory -> exits cleanly.
TARGET_GUARD_PGREP_PATTERN="" \
  bash "${GUARD}" --target-dir "${FAKE_TARGET}" --max-kb 32 >/dev/null

echo "PASS: target-guard.sh verified (below-threshold, active-build-skip, dry-run, clean, missing-dir)"
