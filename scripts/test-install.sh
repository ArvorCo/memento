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
printf 'HOME=%s DATA_DIR=%s %s' "${HOME:-UNSET}" "${MEMENTO_DATA_DIR:-UNSET}" "$(basename "$0")" >>"$MEMENTO_TEST_LOG"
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

# Item 5 (0.4.40): Even when the caller's environment exports an outside MEMENTO_DATA_DIR,
# isolated MEMENTO_INSTALL_HOME MUST pass MEMENTO_DATA_DIR=$MEMENTO_INSTALL_HOME/.memento
# (never leaking the host's outside MEMENTO_DATA_DIR into codex/claude/openclaw env).
memento_item5_outside_data="$memento_test_temp/outside-mcp-data"
mkdir -p "$memento_item5_outside_data"
MEMENTO_DATA_DIR="$memento_item5_outside_data" \
  "$memento_test_root/scripts/install.sh" \
  --program skip \
  --agent all \
  --integration both \
  --scope user \
  --skip-init

test -f "$memento_test_home/.agents/skills/memento-runtime/SKILL.md"
test -f "$memento_test_home/.claude/skills/memento-runtime/SKILL.md"
test -f "$OPENCLAW_STATE_DIR/skills/memento-runtime/SKILL.md"
if grep -F "DATA_DIR=$memento_item5_outside_data" "$memento_test_log" >/dev/null; then
  printf 'FAIL (Item 5): isolated MCP CLI inherited outside MEMENTO_DATA_DIR:\n' >&2
  cat "$memento_test_log" >&2
  exit 1
fi
# Item 7a (0.4.39) + Item 5 (0.4.40): isolated MEMENTO_INSTALL_HOME must run agent MCP CLIs with
# HOME=$MEMENTO_INSTALL_HOME and MEMENTO_DATA_DIR=$MEMENTO_INSTALL_HOME/.memento in env.
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento codex mcp remove memento" "$memento_test_log" >/dev/null
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento codex mcp add --env MEMENTO_DATA_DIR=$memento_test_home/.memento memento -- $memento_test_fake_bin/memento-mcp" \
  "$memento_test_log" >/dev/null
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento claude mcp remove --scope user memento" "$memento_test_log" >/dev/null
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento claude mcp add --transport stdio --scope user --env MEMENTO_DATA_DIR=$memento_test_home/.memento memento -- $memento_test_fake_bin/memento-mcp" \
  "$memento_test_log" >/dev/null
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento openclaw mcp unset memento" "$memento_test_log" >/dev/null
grep -F "HOME=$memento_test_home DATA_DIR=$memento_test_home/.memento openclaw mcp add memento --command $memento_test_fake_bin/memento-mcp --env MEMENTO_DATA_DIR=$memento_test_home/.memento --no-probe" \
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

# Item 7 (0.4.37): isolated MEMENTO_INSTALL_HOME with `--vault` and NO `--data-dir` and NO running
# daemon MUST pass MEMENTO_DATA_DIR=$MEMENTO_INSTALL_HOME/.memento to every `memento` invocation
# (never writing into $HOME/.memento/config) and MUST NOT invoke `launchctl bootstrap` / host
# service registration (and must exit 0!).
memento_item7_home="$memento_test_temp/item7-home"
memento_item7_prefix="$memento_test_temp/item7-prefix"
memento_item7_vault="$memento_test_temp/item7-vault"
memento_item7_stub="$memento_test_temp/item7-stub"
memento_item7_svc_log="$memento_test_temp/item7-service.log"
memento_item7_env_log="$memento_test_temp/item7-memento-env.log"
mkdir -p "$memento_item7_home" "$memento_item7_prefix/bin" "$memento_item7_vault" "$memento_item7_stub"
cp "$memento_test_root/scripts/install.sh" "$memento_item7_prefix/bin/memento-agent-install"
chmod 755 "$memento_item7_prefix/bin/memento-agent-install"

cat >"$memento_item7_stub/memento" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "--version" ]]; then
  printf 'memento 0.1.0\n'
  exit 0
fi
printf 'DATA_DIR=%s ARGS=%s\n' "\${MEMENTO_DATA_DIR:-UNSET}" "\$*" >>"$memento_item7_env_log"
if [[ "\${1:-}" == "status" && "\$*" == *"--no-start"* ]]; then
  exit 1
fi
exit 0
EOF
cat >"$memento_item7_stub/mementod" <<'EOF'
#!/usr/bin/env bash
printf 'mementod 0.1.0\n'
EOF
cat >"$memento_item7_stub/memento-mcp" <<'EOF'
#!/usr/bin/env bash
printf 'memento-mcp 0.1.0\n'
EOF
cat >"$memento_item7_stub/launchctl" <<EOF
#!/usr/bin/env bash
printf 'launchctl %s\n' "\$*" >>"$memento_item7_svc_log"
exit 1
EOF
cat >"$memento_item7_stub/systemctl" <<EOF
#!/usr/bin/env bash
printf 'systemctl %s\n' "\$*" >>"$memento_item7_svc_log"
exit 1
EOF
chmod 755 "$memento_item7_stub/memento" "$memento_item7_stub/mementod" "$memento_item7_stub/memento-mcp" "$memento_item7_stub/launchctl" "$memento_item7_stub/systemctl"

env -u MEMENTO_DATA_DIR \
  PATH="$memento_item7_stub:/usr/bin:/bin" \
  MEMENTO_INSTALL_HOME="$memento_item7_home" \
  MEMENTO_INSTALL_PREFIX="$memento_item7_prefix" \
  MEMENTO_SKILL_SOURCE="$memento_test_root/.agents/skills/memento-runtime" \
  "$memento_item7_prefix/bin/memento-agent-install" \
  --program auto \
  --agent generic \
  --integration cli \
  --vault "$memento_item7_vault"

if [[ -s "$memento_item7_svc_log" ]]; then
  printf 'FAIL (Item 7): isolated MEMENTO_INSTALL_HOME called host service manager:\n' >&2
  cat "$memento_item7_svc_log" >&2
  exit 1
fi
if grep -q 'DATA_DIR=UNSET' "$memento_item7_env_log"; then
  printf 'FAIL (Item 7): run_memento did not pass MEMENTO_DATA_DIR for isolated home:\n' >&2
  cat "$memento_item7_env_log" >&2
  exit 1
fi
grep -q "DATA_DIR=$memento_item7_home/.memento ARGS=init --vault-root $memento_item7_vault --configure-only" "$memento_item7_env_log"

# Item 7b (0.4.39): isolated MEMENTO_INSTALL_HOME MUST ignore an inherited MEMENTO_DATA_DIR
# pointing outside $MEMENTO_INSTALL_HOME (e.g. $HOME/.memento) when --data-dir was not passed.
memento_item7b_home="$memento_test_temp/item7b-home"
memento_item7b_prefix="$memento_test_temp/item7b-prefix"
memento_item7b_vault="$memento_test_temp/item7b-vault"
memento_item7b_outside="$memento_test_temp/outside-host-data"
memento_item7b_env_log="$memento_test_temp/item7b-env.log"
mkdir -p "$memento_item7b_home" "$memento_item7b_prefix/bin" "$memento_item7b_vault" "$memento_item7b_outside"
cp "$memento_test_root/scripts/install.sh" "$memento_item7b_prefix/bin/memento-agent-install"
chmod 755 "$memento_item7b_prefix/bin/memento-agent-install"
memento_item7b_stub="$memento_test_temp/item7b-stub"
mkdir -p "$memento_item7b_stub"
cat >"$memento_item7b_stub/memento" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "--version" ]]; then
  printf 'memento 0.1.0\n'
  exit 0
fi
printf 'HOME=%s DATA_DIR=%s ARGS=%s\n' "\${HOME:-UNSET}" "\${MEMENTO_DATA_DIR:-UNSET}" "\$*" >>"$memento_item7b_env_log"
if [[ "\${1:-}" == "status" && "\$*" == *"--no-start"* ]]; then
  exit 1
fi
exit 0
EOF
cp "$memento_item7_stub/mementod" "$memento_item7_stub/memento-mcp" "$memento_item7b_stub/"
chmod 755 "$memento_item7b_stub/memento" "$memento_item7b_stub/mementod" "$memento_item7b_stub/memento-mcp"

MEMENTO_DATA_DIR="$memento_item7b_outside" \
  PATH="$memento_item7b_stub:/usr/bin:/bin" \
  MEMENTO_INSTALL_HOME="$memento_item7b_home" \
  MEMENTO_INSTALL_PREFIX="$memento_item7b_prefix" \
  MEMENTO_SKILL_SOURCE="$memento_test_root/.agents/skills/memento-runtime" \
  "$memento_item7b_prefix/bin/memento-agent-install" \
  --program skip \
  --agent generic \
  --integration cli \
  --vault "$memento_item7b_vault"

if grep -F "DATA_DIR=$memento_item7b_outside" "$memento_item7b_env_log" >/dev/null; then
  printf 'FAIL (Item 7b): isolated install inherited outside MEMENTO_DATA_DIR:\n' >&2
  cat "$memento_item7b_env_log" >&2
  exit 1
fi
grep -F "DATA_DIR=$memento_item7b_home/.memento ARGS=init --vault-root $memento_item7b_vault --configure-only" "$memento_item7b_env_log" >/dev/null

# Item 7c (0.4.39): isolated MEMENTO_INSTALL_HOME MUST stop an unmanaged mementod spawned during
# `memento doctor` (recorded in $data_dir/mementod.pid) before exiting.
memento_item7c_home="$memento_test_temp/item7c-home"
memento_item7c_prefix="$memento_test_temp/item7c-prefix"
memento_item7c_vault="$memento_test_temp/item7c-vault"
memento_item7c_stub="$memento_test_temp/item7c-stub"
memento_item7c_pid_record="$memento_test_temp/item7c-spawned.pid"
mkdir -p "$memento_item7c_home" "$memento_item7c_prefix/bin" "$memento_item7c_vault" "$memento_item7c_stub"
cp "$memento_test_root/scripts/install.sh" "$memento_item7c_prefix/bin/memento-agent-install"
chmod 755 "$memento_item7c_prefix/bin/memento-agent-install"
cat >"$memento_item7c_stub/fake-mementod" <<'EOF'
#!/usr/bin/env bash
trap 'exit 0' TERM INT
sleep 30 &
wait $!
EOF
cat >"$memento_item7c_stub/memento" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "--version" ]]; then
  printf 'memento 0.1.0\n'
  exit 0
fi
if [[ "\${1:-}" == "doctor" ]]; then
  mkdir -p "\$MEMENTO_DATA_DIR"
  "$memento_item7c_stub/fake-mementod" </dev/null >/dev/null 2>&1 &
  dpid=\$!
  printf '%s\n' "\$dpid" >"\$MEMENTO_DATA_DIR/mementod.pid"
  printf '%s\n' "\$dpid" >"$memento_item7c_pid_record"
  exit 0
fi
if [[ "\${1:-}" == "status" && "\$*" == *"--no-start"* ]]; then
  if [[ -f "\${MEMENTO_DATA_DIR:-}/mementod.pid" ]]; then
    dpid="\$(cat "\$MEMENTO_DATA_DIR/mementod.pid")"
    if kill -0 "\$dpid" 2>/dev/null; then
      exit 0
    fi
  fi
  exit 1
fi
exit 0
EOF
cp "$memento_item7_stub/mementod" "$memento_item7_stub/memento-mcp" "$memento_item7c_stub/"
chmod 755 "$memento_item7c_stub/fake-mementod" "$memento_item7c_stub/memento" "$memento_item7c_stub/mementod" "$memento_item7c_stub/memento-mcp"

env -u MEMENTO_DATA_DIR \
  PATH="$memento_item7c_stub:/usr/bin:/bin" \
  MEMENTO_INSTALL_HOME="$memento_item7c_home" \
  MEMENTO_INSTALL_PREFIX="$memento_item7c_prefix" \
  MEMENTO_SKILL_SOURCE="$memento_test_root/.agents/skills/memento-runtime" \
  "$memento_item7c_prefix/bin/memento-agent-install" \
  --program skip \
  --agent generic \
  --integration cli \
  --vault "$memento_item7c_vault"

item7c_pid="$(cat "$memento_item7c_pid_record")"
if kill -0 "$item7c_pid" 2>/dev/null; then
  kill -TERM "$item7c_pid" 2>/dev/null || true
  printf 'FAIL (Item 7c): isolated install left doctor-spawned mementod (pid %s) running\n' "$item7c_pid" >&2
  exit 1
fi

# Item 7d (0.4.39): `--program auto` under isolated MEMENTO_INSTALL_HOME MUST NOT call `brew install`,
# falling back to release install into MEMENTO_INSTALL_PREFIX instead.
memento_item7d_home="$memento_test_temp/item7d-home"
memento_item7d_prefix="$memento_test_temp/item7d-prefix"
memento_item7d_stub="$memento_test_temp/item7d-stub"
memento_item7d_brew_log="$memento_test_temp/item7d-brew.log"
mkdir -p "$memento_item7d_home" "$memento_item7d_prefix/bin" "$memento_item7d_stub"
cp "$memento_test_root/scripts/install.sh" "$memento_item7d_prefix/bin/memento-agent-install"
chmod 755 "$memento_item7d_prefix/bin/memento-agent-install"
cat >"$memento_item7d_stub/brew" <<EOF
#!/usr/bin/env bash
printf 'brew %s\n' "\$*" >>"$memento_item7d_brew_log"
exit 1
EOF
chmod 755 "$memento_item7d_stub/brew"

env -u MEMENTO_DATA_DIR \
  PATH="$memento_item7d_stub:$memento_item12_bin:/usr/bin:/bin" \
  MEMENTO_INSTALL_HOME="$memento_item7d_home" \
  MEMENTO_INSTALL_PREFIX="$memento_item7d_prefix" \
  "$memento_item7d_prefix/bin/memento-agent-install" \
  --program auto \
  --version 0.9.9 \
  --agent generic \
  --integration cli \
  --skip-init

if [[ -s "$memento_item7d_brew_log" ]]; then
  printf 'FAIL (Item 7d): isolated --program auto called brew:\n' >&2
  cat "$memento_item7d_brew_log" >&2
  exit 1
fi
test -x "$memento_item7d_prefix/bin/memento"

printf 'Agent installer tests passed.\n'
