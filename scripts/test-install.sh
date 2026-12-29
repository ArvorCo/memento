#!/usr/bin/env bash

set -euo pipefail

memento_test_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
memento_test_temp="$(mktemp -d "${TMPDIR:-/tmp}/memento-install-test.XXXXXX")"
memento_test_fake_bin="$memento_test_temp/bin"
memento_test_home="$memento_test_temp/home"
memento_test_project="$memento_test_temp/project"
memento_test_log="$memento_test_temp/commands.log"
memento_release_test_log="$memento_test_temp/release-dry-run.log"

cleanup() {
  rm -rf "$memento_test_temp"
}

trap cleanup EXIT

mkdir -p "$memento_test_fake_bin" "$memento_test_home" "$memento_test_project"

for command_name in memento mementod memento-mcp codex claude openclaw; do
  command_path="$memento_test_fake_bin/$command_name"
  cat >"$command_path" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s' "$(basename "$0")" >>"$MEMENTO_TEST_LOG"
printf ' %s' "$@" >>"$MEMENTO_TEST_LOG"
printf '\n' >>"$MEMENTO_TEST_LOG"
if [[ "${1:-}" == "--version" ]]; then
  printf '%s 0.1.0\n' "$(basename "$0")"
fi
EOF
  chmod 755 "$command_path"
done

export MEMENTO_INSTALL_HOME="$memento_test_home"
export MEMENTO_INSTALL_PREFIX="$memento_test_home/.local"
export MEMENTO_SKILL_SOURCE="$memento_test_root/.agents/skills/memento-runtime"
export MEMENTO_TEST_LOG="$memento_test_log"
export OPENCLAW_STATE_DIR="$memento_test_temp/openclaw"
export PATH="$memento_test_fake_bin:$PATH"

"$memento_test_root/scripts/install.sh" \
  --program skip \
  --agent all \
  --integration both \
  --scope user \
  --skip-init

test -f "$memento_test_home/.agents/skills/memento-runtime/SKILL.md"
test -f "$memento_test_home/.claude/skills/memento-runtime/SKILL.md"
test -f "$OPENCLAW_STATE_DIR/skills/memento-runtime/SKILL.md"
grep -F "codex mcp add memento -- $memento_test_fake_bin/memento-mcp" "$memento_test_log" >/dev/null
grep -F "claude mcp add --transport stdio --scope user memento -- $memento_test_fake_bin/memento-mcp" \
  "$memento_test_log" >/dev/null
grep -F "openclaw mcp add memento --command $memento_test_fake_bin/memento-mcp --no-probe" \
  "$memento_test_log" >/dev/null

: >"$memento_test_log"
"$memento_test_root/scripts/install.sh" \
  --program skip \
  --agent all \
  --integration cli \
  --scope project \
  --project-dir "$memento_test_project" \
  --skip-init

test -f "$memento_test_project/.agents/skills/memento-runtime/SKILL.md"
test -f "$memento_test_project/.claude/skills/memento-runtime/SKILL.md"
if grep -F "mcp add" "$memento_test_log" >/dev/null; then
  printf 'CLI-only installation unexpectedly changed MCP configuration\n' >&2
  exit 1
fi

"$memento_test_root/scripts/install.sh" \
  --program release \
  --version 0.1.0 \
  --agent generic \
  --integration cli \
  --skip-init \
  --dry-run >"$memento_release_test_log" 2>&1

grep -F "would verify and install release 0.1.0" "$memento_release_test_log" >/dev/null
if grep -F "binaries already exist on PATH; preserving them" "$memento_release_test_log" >/dev/null; then
  printf 'Explicit release installation unexpectedly preserved PATH binaries\n' >&2
  exit 1
fi

# Audit Item 12: Running the installed helper `memento-agent-install --program release` (where no
# sibling `install.sh` exists!) MUST complete without aborting after replacing the binaries.
memento_item12_prefix="$memento_test_temp/item12-prefix"
memento_item12_payload="$memento_test_temp/item12-payload"
memento_item12_dist="$memento_test_temp/item12-dist"
memento_item12_bin="$memento_test_temp/item12-stub-bin"
mkdir -p "$memento_item12_prefix/bin" "$memento_item12_payload/.agents/skills/memento-runtime" \
  "$memento_item12_dist" "$memento_item12_bin"
cp "$memento_test_root/scripts/install.sh" "$memento_item12_prefix/bin/memento-agent-install"
chmod 755 "$memento_item12_prefix/bin/memento-agent-install"
cp "$memento_test_root/.agents/skills/memento-runtime/SKILL.md" \
  "$memento_item12_payload/.agents/skills/memento-runtime/SKILL.md"
for bin_name in memento mementod memento-mcp; do
  cp "$memento_test_fake_bin/$bin_name" "$memento_item12_payload/$bin_name"
  chmod 755 "$memento_item12_payload/$bin_name"
done
case "$(uname -s):$(uname -m)" in
  Darwin:arm64 | Darwin:aarch64) memento_item12_target="aarch64-apple-darwin" ;;
  Darwin:x86_64) memento_item12_target="x86_64-apple-darwin" ;;
  Linux:arm64 | Linux:aarch64) memento_item12_target="aarch64-unknown-linux-gnu" ;;
  Linux:x86_64) memento_item12_target="x86_64-unknown-linux-gnu" ;;
  *) memento_item12_target="x86_64-unknown-linux-gnu" ;;
esac
memento_item12_archive="memento-v0.9.9-${memento_item12_target}.tar.gz"
tar -czf "$memento_item12_dist/$memento_item12_archive" -C "$memento_item12_payload" .
if command -v sha256sum >/dev/null 2>&1; then
  memento_item12_sha="$(sha256sum "$memento_item12_dist/$memento_item12_archive" | awk '{print $1}')"
else
  memento_item12_sha="$(shasum -a 256 "$memento_item12_dist/$memento_item12_archive" | awk '{print $1}')"
fi
printf '%s  %s\n' "$memento_item12_sha" "$memento_item12_archive" >"$memento_item12_dist/SHA256SUMS"
cat >"$memento_item12_bin/curl" <<EOF
#!/usr/bin/env bash
set -euo pipefail
out=""
url=""
while [[ \$# -gt 0 ]]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    --retry) shift 2 ;;
    -*) shift ;;
    *) url="\$1"; shift ;;
  esac
done
file="\$(basename "\$url")"
cp "$memento_item12_dist/\$file" "\$out"
EOF
chmod 755 "$memento_item12_bin/curl"

PATH="$memento_item12_bin:$PATH" \
  MEMENTO_INSTALL_PREFIX="$memento_item12_prefix" \
  "$memento_item12_prefix/bin/memento-agent-install" \
  --program release \
  --version 0.9.9 \
  --agent generic \
  --integration cli \
  --skip-init

test -x "$memento_item12_prefix/bin/memento"
test -x "$memento_item12_prefix/bin/mementod"
test -x "$memento_item12_prefix/bin/memento-mcp"
test -x "$memento_item12_prefix/bin/memento-agent-install"

# Item 9a (0.4.35): `--dry-run` executed outside the Memento repo tree (standalone copy with no
# sibling SKILL.md yet AND no pre-existing memento-agent-install on PATH) MUST exit 0 and print
# its dry-run plan cleanly.
memento_item9_dir="$memento_test_temp/item9-outside"
memento_item9_home="$memento_test_temp/item9-home"
memento_item9_prefix="$memento_test_temp/item9-prefix"
mkdir -p "$memento_item9_dir" "$memento_item9_home" "$memento_item9_prefix"
cp "$memento_test_root/scripts/install.sh" "$memento_item9_dir/memento-agent-install"
chmod 755 "$memento_item9_dir/memento-agent-install"
(
  cd "$memento_item9_dir"
  env -u MEMENTO_SKILL_SOURCE \
    PATH="$memento_item12_bin:/usr/bin:/bin" \
    MEMENTO_INSTALL_HOME="$memento_item9_home" \
    MEMENTO_INSTALL_PREFIX="$memento_item9_prefix" \
    "$memento_item9_dir/memento-agent-install" \
    --program release \
    --version 0.9.9 \
    --agent generic \
    --integration cli \
    --dry-run
)

# Item 9b (0.4.35): when MEMENTO_INSTALL_HOME points to an isolated home different from $HOME,
# `restart_persistent_service` MUST NEVER call `launchctl kickstart` or `brew services restart`
# on the real user's production daemon!
memento_item9b_home="$memento_test_temp/item9b-home"
memento_item9b_prefix="$memento_test_temp/item9b-prefix"
memento_item9b_stub="$memento_test_temp/item9b-stub"
memento_item9b_log="$memento_test_temp/item9b-service-calls.log"
mkdir -p "$memento_item9b_home" "$memento_item9b_prefix/bin" "$memento_item9b_stub"
cp "$memento_test_root/scripts/install.sh" "$memento_item9b_prefix/bin/memento-agent-install"
chmod 755 "$memento_item9b_prefix/bin/memento-agent-install"
cat >"$memento_item9b_stub/launchctl" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "print" ]]; then
  exit 0
fi
printf 'launchctl %s\n' "\$*" >>"$memento_item9b_log"
exit 0
EOF
cat >"$memento_item9b_stub/brew" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "--prefix" ]]; then
  printf '%s\n' "$memento_item9b_prefix"
  exit 0
fi
printf 'brew %s\n' "\$*" >>"$memento_item9b_log"
exit 0
EOF
chmod 755 "$memento_item9b_stub/launchctl" "$memento_item9b_stub/brew"

PATH="$memento_item9b_stub:$memento_item12_bin:$PATH" \
  MEMENTO_INSTALL_HOME="$memento_item9b_home" \
  MEMENTO_INSTALL_PREFIX="$memento_item9b_prefix" \
  "$memento_item9b_prefix/bin/memento-agent-install" \
  --program release \
  --version 0.9.9 \
  --agent generic \
  --integration cli

if [[ -s "$memento_item9b_log" ]]; then
  printf 'FAIL: isolated MEMENTO_INSTALL_HOME touched real host service manager:\n' >&2
  cat "$memento_item9b_log" >&2
  exit 1
fi

printf 'Agent installer tests passed.\n'
