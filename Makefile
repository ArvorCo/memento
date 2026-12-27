UV ?= uv
CARGO_INCREMENTAL ?= 0
export CARGO_INCREMENTAL

.PHONY: uv-sync py-lint py-format py-test-vault-sync py-test-benchmarks py-test
.PHONY: rust-test rust-check shell-check agent-install-test target-guard target-guard-test docs-check test check
.PHONY: release-runtime-smoke release-check fmt

uv-sync:
	$(UV) sync --group dev

py-lint:
	$(UV) run ruff check tools

py-format:
	$(UV) run ruff format tools

py-test-vault-sync:
	$(UV) run python -m unittest discover -s tools/vault_sync/tests -v

py-test-benchmarks:
	$(UV) run python -m unittest discover -s tools/benchmarks/tests -v

py-test: py-test-vault-sync py-test-benchmarks

rust-test:
	cargo test --workspace

rust-check:
	cargo fmt --all -- --check
	cargo clippy --workspace --all-targets -- -D warnings
	cargo build -p mementod
	cargo test --workspace

shell-check:
	bash -n scripts/*.sh

agent-install-test:
	scripts/test-install.sh

target-guard:
	scripts/target-guard.sh

target-guard-test:
	scripts/test-target-guard.sh

docs-check:
	python3 tools/check_docs.py

test: rust-test py-test

check: rust-check py-lint py-test shell-check agent-install-test target-guard-test docs-check

release-runtime-smoke:
	scripts/test-release-runtime.sh target/release auto

release-check: check
	cargo build --release --locked -p memento-cli -p mementod -p memento-mcp
	scripts/test-release-runtime.sh target/release auto
	scripts/target-guard.sh

fmt:
	cargo fmt --all
	$(UV) run ruff format tools
