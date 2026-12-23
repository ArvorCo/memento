# Release Guide

> Produce a versioned, tested, checksum-pinned, provenance-attested Memento
> release and optionally publish it to the Homebrew tap.

[← Documentation](README.md) · [Installation](INSTALLATION.md) ·
[Benchmarks](BENCHMARKS.md) · [Changelog](../CHANGELOG.md)

## Release model

Memento releases are driven by an annotated Git tag matching the shared Cargo
workspace version.

```mermaid
flowchart LR
    accTitle: Memento release pipeline
    accDescr: Maintainers validate code, docs, benchmarks, and version metadata; push an annotated semantic-version tag; GitHub Actions builds six platform archives, attests them, creates checksums and a Homebrew formula, publishes and verifies the GitHub release, and optionally updates the tap.

    prep["Version + changelog + validation"] --> tag["Annotated vX.Y.Z tag"]
    tag --> matrix["6-target release build"]
    matrix --> attest["Artifact attestations"]
    matrix --> sums["SHA256SUMS"]
    sums --> formula["Checksum-pinned memento.rb"]
    attest --> release["GitHub Release"]
    formula --> release
    release --> verify["Verify every published asset"]
    verify --> tap{"Tap token configured?"}
    tap -->|yes| publish["ArvorCo/homebrew-tap"]
    tap -->|no| attached["Formula remains attached"]
```

Current artifacts are macOS/Linux `.tar.gz` archives, Windows `.zip` archives,
and a Homebrew formula. The workflow does not publish crates or Python packages
to public registries.

## Version policy

Every workspace package inherits the version in root `Cargo.toml`:

```toml
[workspace.package]
version = "0.3.0"
```

Use semantic versions:

- patch: compatible fixes and retrieval improvements without contract breakage
- minor before 1.0: feature or contract evolution, called out explicitly
- major: stable incompatible contract change after 1.0

Tags have the form `vX.Y.Z`. The release workflow rejects a tag whose stripped
version does not equal `memento-cli`'s Cargo version.

The repository pins Rust 1.88.0 in `rust-toolchain.toml`; CI and all release
targets use that exact compiler. Update the workspace MSRV, toolchain file, and
workflow references together when deliberately raising the baseline.

## Maintainer preflight

### 1. Define the release

- [ ] Update the workspace version.
- [ ] Update `CHANGELOG.md` with user-visible changes, upgrade notes, and known limitations.
- [ ] Update benchmark baseline if retrieval behavior changed.
- [ ] Update commands, config, architecture, and installation docs where applicable.
- [ ] Confirm the supported-version table in `SECURITY.md` remains correct.
- [ ] Decide whether a format/config migration is required and document it.

Check version propagation:

```bash
cargo metadata --no-deps --format-version 1 \
  | jq -r '.packages[] | [.name, .version] | @tsv'
```

### 2. Validate the tree

```bash
make release-check
make docs-check
cd memento-web && npm ci && npm run lint && npm run build
```

`make release-check` runs Rust format, Clippy, workspace tests, Python lint/tests,
shell syntax checks, documentation checks, and a locked optimized build of the
three shipped Rust binaries.

### 3. Run release smoke tests

Exercise the optimized CLI, daemon, and MCP versions plus the complete local
runtime loop:

```bash
scripts/test-release-runtime.sh target/release auto
```

The script uses a private temporary store and synthetic vault, checks that all
three binaries report the same version, runs `init` and `doctor`, proves a
second sync is idempotent, learns durable runtime segments, and requires a
compact query to return both the distinctive phrase and its exact source path.
It never synchronizes auto-detected host sources. Release CI repeats this gate
natively on both macOS architectures and both static Linux architectures;
Windows has the corresponding named-pipe runtime gate.

Also run the packaged feeder against fixture documents and run it twice to prove
incremental conversion behavior.

### 4. Measure retrieval

For any ranking, chunking, learning, graph, or answer-composition change:

```bash
uv run python -m tools.benchmarks.public_benchmarks run longmemeval
uv run python -m tools.benchmarks.public_benchmarks run locomo

# Private-vault regression, when the maintainer has the frozen corpus
cargo run --release -p memento-research -- benchmark run \
  --dataset /absolute/path/to/benchmark.jsonl \
  --corpus /absolute/path/to/frozen-corpus \
  --top-k 5 \
  --warmup 1 \
  --repetitions 5 \
  --report /tmp/memento-release-benchmark.json
```

The public runner verifies immutable dataset fingerprints, exact non-latency
metrics, and ranking checksums against its checked-in accepted manifest. Compare
private-suite quality and p50/p95 with the previous release under the same
protocol. Investigate every regression before tagging.

### 5. Audit release content

```bash
git status --short
git diff --check
rg -n '/Users/|/home/[^/ ]+|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY|api[_-]?key|secret' \
  --glob '!target/**' \
  --glob '!node_modules/**' \
  .
```

Review matches manually. Confirm the tree contains no:

- personal vault paths or content
- credentials, DSNs, bearer tokens, or private keys
- private benchmark datasets/reports
- `.memento` stores or recovery snapshots
- generated build output

## Publish

Create and push an annotated tag from the intended release commit:

```bash
git tag -a v0.3.0 -m "Memento 0.3.0"
git show --show-signature v0.3.0
git push origin v0.3.0
```

Use a signed tag when maintainer signing infrastructure is configured. Do not
move a published release tag; issue a new version for corrections.

## CI pipeline

`.github/workflows/release.yml` performs:

### Validate

1. strip `v` from the tag
2. read `memento-cli` version through `cargo metadata`
3. fail if they differ

### Quality gate

Before any platform archive is built, the tag workflow runs `make
release-check` plus the web install, audit, lint, and production build. This
repeats the authoritative Rust, Python, installer, documentation, and web gates
inside the release workflow itself; a tag cannot rely on an unrelated branch CI
run having happened earlier.

### Build matrix

| Runner | Target |
| --- | --- |
| `macos-15` | `aarch64-apple-darwin` |
| `macos-15-intel` | `x86_64-apple-darwin` |
| `ubuntu-24.04-arm` | `aarch64-unknown-linux-musl` |
| `ubuntu-24.04` | `x86_64-unknown-linux-musl` |
| `windows-11-arm` | `aarch64-pc-windows-msvc` |
| `windows-2025` | `x86_64-pc-windows-msvc` |

Linux binaries are self-contained static-PIE executables linked against MUSL,
so the release archive does not inherit the build runner's glibc floor. The
workflow rejects any Linux binary with a dynamic-loader segment. This keeps the
direct installer and Linuxbrew formula usable across substantially more
distributions without requiring a container or a matching Ubuntu version.

Each job runs a locked optimized build of:

- `memento`
- `mementod`
- `memento-mcp`

The archive also includes `tools/vault_sync`, README, and both licenses. Each
archive receives a GitHub artifact attestation before upload, and every Unix
target must pass the native local-first runtime smoke test before packaging.

### Publish

The publish job:

1. downloads all six archives
2. creates `SHA256SUMS`
3. renders `memento.rb` with four immutable SHA-256 values
4. creates a GitHub release from the verified tag
5. attaches archives, checksums, and formula
6. verifies release-level provenance and every attached asset against its attestation
7. updates `ArvorCo/homebrew-tap/Formula/memento.rb` when authorized

`SHA256SUMS` and the rendered formula receive their own provenance attestation.
After publication, four clean macOS/Linux runners install the release through
the public checksum-verifying installer, validate helper/skill/feeder contents,
and repeat the full runtime smoke. A clean Apple Silicon runner also installs
the formula attached to the release, runs `brew test`, and exercises the same
runtime loop. The existing Windows job performs the corresponding public ZIP,
checksum, helper, and skill installation proof.

## Homebrew tap credentials

Set repository secret `HOMEBREW_TAP_TOKEN` only when automatic tap publication
is desired. The token needs the minimum permission required to update contents
in `ArvorCo/homebrew-tap`.

Without the secret, release publication still succeeds and `memento.rb` remains
attached for manual tap update or direct installation.

Review the generated formula:

```bash
ruby -c dist/memento.rb
brew style ./dist/memento.rb
```

The regular CI workflow already exercises formula rendering and Homebrew style
with synthetic checksums.

## Verify the published release

### Checksums

Linux:

```bash
sha256sum --check SHA256SUMS --ignore-missing
```

macOS:

```bash
shasum -a 256 memento-v0.3.0-aarch64-apple-darwin.tar.gz
grep 'memento-v0.3.0-aarch64-apple-darwin.tar.gz' SHA256SUMS
```

### Provenance

```bash
gh attestation verify memento-v0.3.0-x86_64-unknown-linux-musl.tar.gz \
  --repo ArvorCo/memento
gh attestation verify SHA256SUMS --repo ArvorCo/memento
gh attestation verify memento.rb --repo ArvorCo/memento
```

### Archive contents

```bash
tar -tzf memento-v0.3.0-x86_64-unknown-linux-musl.tar.gz | sort
```

Windows:

```powershell
Expand-Archive .\memento-v0.3.0-x86_64-pc-windows-msvc.zip .\memento-release
Get-ChildItem .\memento-release -Recurse
```

The release workflow runs these GitHub-native checks immediately after upload:

```bash
gh release verify v0.3.0
gh release verify-asset v0.3.0 memento-v0.3.0-x86_64-unknown-linux-musl.tar.gz
```

It retries briefly because the attestation index can lag the asset upload. A
missing, altered, or unattested asset fails publication before installer jobs
or tap publication can succeed.

Ensure expected binaries, feeder source, README, and licenses are present and no
unintended file appears.

### Installation smoke test

Test at least:

- current and previous macOS architecture when runners/hardware are available
- Linux x86_64
- Windows x64 and ARM64 release builds; run the native runtime smoke test on x64
- PowerShell installer, checksum verification, user PATH, and `.cmd` wrappers
- `memento init`, `doctor`, sync, learn, query
- feeder `--help`, `capabilities`, and one fixture conversion
- `memento-mcp --version` and MCP tool listing through a host
- Homebrew service start/restart/status

The tag workflow automatically covers both macOS architectures, both static
Linux architectures, Windows x64, and a real Homebrew installation after the
assets become publicly downloadable. Manual verification remains useful for
service lifecycle behavior and distribution environments outside GitHub's
hosted runners.

As a one-time repository hardening step, maintainers should enable GitHub's
immutable releases setting before the next publication. GitHub applies the
setting only to future releases; the workflow's provenance verification remains
the cryptographic gate for every release asset either way.

## Announce

A useful release note includes:

- outcome-oriented highlights
- installation and upgrade commands
- format/config compatibility notes
- measured retrieval deltas and benchmark limitations
- security-relevant changes
- known limitations
- links to changelog and documentation

Avoid claiming universal retrieval quality from a small private regression suite.

## Failed or bad release

### Workflow fails before publication

Fix the cause on a new commit, delete the unpublished local/remote tag only when
no release or consumer can have observed it, then retag deliberately. Prefer a
new patch version if the tag was public.

### Release is published with a defect

1. mark the GitHub release clearly with the defect
2. stop or revert tap distribution if installation is unsafe
3. publish a fixed patch version
4. add upgrade/recovery instructions
5. never replace existing archives under the same tag
6. document the incident in the changelog when users could be affected

For a security defect, follow coordinated disclosure in
[SECURITY.md](../SECURITY.md).

## Post-release checklist

- [ ] GitHub release contains all six archives, `SHA256SUMS`, and `memento.rb`.
- [ ] Attestation verification succeeds for each target, `SHA256SUMS`, and `memento.rb`.
- [ ] Published Unix installer matrix and Windows installer job pass.
- [ ] Tap formula matches the attached formula and checksums.
- [ ] Attached Homebrew formula install/runtime test and service smoke tests pass.
- [ ] Documentation default version/examples are still correct.
- [ ] Milestone/issues are updated with real release status.
- [ ] Next development section exists in `CHANGELOG.md`.
