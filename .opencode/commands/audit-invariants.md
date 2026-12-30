---
description: Audit Tiepoint code against RULES.md physics, threading, and graphics invariants
agent: plan
---

Audit Tiepoint against `docs/RULES.md` for scope: `$ARGUMENTS` (treat empty or `all` as both `physics` and `graphics`).

- For `physics` or `all`, invoke `@physics-auditor` on `sim-protocol` and `core-mna`.
- For `graphics` or `all`, invoke `@graphics-auditor` on `host-app` and shared GPU/pick types in `sim-protocol`.

Merge their findings in severity order (`Critical`, `High`, `Medium`, `Low`) with exact `file:line` citations, without modifying any files.
