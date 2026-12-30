---
description: Plan and prepare implementation for a Tiepoint sprint (1-6)
agent: plan
---

Prepare a focused implementation plan for Tiepoint Sprint $ARGUMENTS.

1. Read the Sprint $ARGUMENTS section in `docs/SPRINT_PLAN.md` (delegate exact formula/struct extraction to `@spec-researcher` if `docs/SPEC.md` or `docs/SCHEMA.md` details are needed).
2. Cross-check relevant invariants in `docs/RULES.md` and inspect existing crate files (use `graphify` CLI first if `graphify-out/graph.json` exists).
3. Produce an ordered task checklist covering:
   - Exact files and crate boundaries (`sim-protocol`, `core-mna`, `host-app`)
   - Required `#[repr(C)]` / `const assert!` / zero-alloc / numerical guards
   - Concrete automated tests matching every Sprint $ARGUMENTS acceptance criterion
   - Verification commands (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`)

Do not edit files yet. Highlight any open design decisions or missing host tools (such as `ngspice` for Sprint 2).
