#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Verifying zero .github/workflows files exist..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -mindepth 1 -print -quit)" ]; then
    echo "ERROR: Forbidden .github/workflows files detected:" >&2
    find .github/workflows -mindepth 1 >&2
    exit 1
fi
if [ -d ".github" ]; then
    echo "ERROR: Forbidden .github directory detected." >&2
    exit 1
fi

echo "[2/4] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[3/4] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "ALL CHECKS PASSED."
