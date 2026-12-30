---
description: Run Rust formatting, clippy, workspace tests, and crate purity checks
agent: rust-verifier
subagent: true
---

Run the full Tiepoint verification suite:
1. `cargo fmt --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace` (append `$ARGUMENTS` if a test filter or crate flag was provided)
4. `cargo tree --workspace` purity check against `docs/RULES.md` Section 1

Return a terse pass/fail table with exact `file:line` diagnostics for any failures.
