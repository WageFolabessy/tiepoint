# Tiepoint — Project Agent Instructions

Pure-Rust real-time 830-hole (MB-102) breadboard electronics simulator with a strict one-way 3-crate architecture: `sim-protocol` -> `core-mna` / `host-app`.

## On-Demand Specification Docs

Do NOT load all docs at once (they exceed 100 KB). Read only the targeted section needed for the current task, or delegate extraction to `@spec-researcher`:

- `docs/RULES.md` — Crate boundaries, pure-Rust rules, lock-free/zero-alloc threading invariants, numerical invariants, `wgpu`/SDF laws, error handling, and lint standards.
- `docs/SCHEMA.md` — `GenEntityId`, `SubPartId`, `PickId`, `TopologyEpoch`, `NetId`, `HoleCoord`, `BlueprintState`, `.bbsim` (`SceneFileV1`), and the 5 lock-free Host-Core channels.
- `docs/SPEC.md` — Spatial-to-netlist order, hot-plugging micro-ramps and island merges/splits, `TR-BDF2`, 3-point quadrature, `Dual`/`Dual2`, `DEVpnjlim`, 3-tier recovery, device/instrument models, SDF rendering.
- `docs/SPRINT_PLAN.md` — 3-phase / 6-sprint roadmap, deliverables, and quantitative acceptance criteria.

## Non-Negotiable Invariants

1. **One-Way Crate Separation**:
   - `sim-protocol`: identity types, 5-channel contracts, `PickPrimitive` / `SdfShape2D`, `.bbsim` schema. No GUI, GPU, HTTP, or linear algebra deps.
   - `core-mna`: depends only on `sim-protocol` and pure-Rust numeric crates (`faer` with `default-features = false`). Never import `winit`, `wgpu`, or `egui`.
   - `host-app`: window, `BlueprintState`, spatial-to-netlist compiler, `wgpu` 2D SDF renderer, CPU hit-testing, `egui`/`egui_tiles`, HTTP client, worker lifecycle.
2. **Pure Rust Runtime**: Zero third-party C/C++/Fortran solver or TLS libs (no OpenBLAS, C LAPACK, `libngspice.so`, `openssl-sys`, `native-tls`, or `cc-rs` native builds). HTTP uses pure-Rust TLS (e.g., `ureq` + `rustls`, `default-features = false`). `ngspice` is allowed only as an offline CLI test oracle inside `cargo test`.
3. **Zero Blocking Locks Across Host-Core**: Never use `Mutex`, `RwLock`, `Condvar`, or heap-allocating `mpsc` between Host and Core. Use the 5 lock-free channels (`rtrb`, `#[repr(C, align(64))]` `AtomicU64` slots verified by `const assert!`, triple buffer, heap-boxed `LocalCompactionRing`). Always validate `GenEntityId` and drop packets where `epoch < current_host_epoch`.
4. **Zero Heap Allocation in Hot Loops**: No allocations in `core-mna` timestep loops (`N <= 24`: static pre-allocated arrays; `N >= 25`: sequential `faer` `Par::Seq` over pre-allocated `dyn_stack::MemBuffer` with `PartialPivLuParams::recursion_threshold = usize::MAX` to avoid `gemm::gemm`'s per-call heap allocations in `gemm-common 0.18.2`, and warm up `faer` with `Acquire`/`Release` ordering only after warmup returns). Verify with single-test `GlobalAlloc` integration binaries using static atomics only (never `thread_local!`), an RAII `Drop` guard that disables counting before assertions, and dimensions `N >= 96` to catch threshold-gated paths (exercising `BDF-1` refresh, live parameter updates, and Dense Output on both `StaticDense` and `FaerPreallocated` backends; ~50 steps at `N >= 96` keeps debug runtime fast). In `host-app`, reuse pre-allocated GPU buffers via `Queue::write_buffer`.
5. **Physics & Numerical Purity**:
   - `u128` femtosecond master clock (`f64` only for local `dt` and offsets).
   - Gauge-invariant branch states `(Q_C, dV_C, I_C)` and `(Phi_L, I_L, V_L)`; charge/flux-conserving `TR-BDF2` (never `C(V) * dV/dt`).
   - Stack `Dual` (16 B) / `Dual2` (24 B) with analytic `softplus`; standard SPICE `DEVpnjlim` for `V_ref <= 0`; simultaneous current+charge evaluation at `V_lim` with first-order Taylor tangent projection (`lambda = 1.0` whenever clamped; reject convergence while `|V_hat - V_lim| > vntol`).
   - Place `Gmin` across two-terminal device/junction branches (not every node to 0 V). Attach `C_adj` only intra-island after Union-Find. Cold-Start (`Q = 0`, `Phi = 0`) without static `.op`.
   - After `faer::linalg::lu::partial_pivoting::factor::lu_in_place` (which does not error on zero pivots), check `U`'s diagonal in ascending `k` order against `SINGULAR_PIVOT_EPS` (`1e-30`) so `1e-12 S` (`G_float`/`Gmin`) passes and singular matrices report parity faults with `StaticDense`.
   - Assemble linear conductances through a single helper stamping `J`, `-F`, and `row_scale` together; inspect `-F(x_hat)` via `rhs_slice()` before `solve_in_place()` overwrites RHS with `delta_x`, and apply a final undamped (`lambda = 1.0`) polishing update before syncing reactive branch states.
   - Compute `TR-BDF2` Stage-2 rates in cancellation-free difference form (`c1 * (S_{n+1} - S_{n+gamma}) - c0 * (S_{n+gamma} - S_n)`) for bit-exact `0.0` at DC (`10 ps`), seed unramped (`startup_ramp_fs == 0`) tests with one `DT_MIN_FS` `BDF-1` refresh step, preserve post-breakpoint `current_dt_fs` momentum when `clamped_by_bp && scale >= 1.0`, and isolate `Gmin` leakage when testing `<= 1e-13 C` integrator charge conservation.
6. **`wgpu` & SDF Parity**:
   - Render board/components/wires via `wgpu` 2D SDF; reserve `egui`/`egui_tiles` for panels/inspectors/instruments.
   - GPU `#[repr(C)]` structs derive `bytemuck::Pod, bytemuck::Zeroable`, use explicit `_pad` fields, and pass `const assert!(size_of::<T>() % 16 == 0)`.
   - Bezier wires enforce 3 laws: `cull_mode: None` + `Depth32Float`/`Depth24Plus`, back-to-front `z` with `DepthCompare::Less` + `depth_write_enabled = true`, and `discard` when `alpha == 0.0`. Keep WGSL and CPU `PickPrimitive` SDF formulas identical, including collinear and `P0 == P2` / `P1 == P0` guards.
7. **Errors, `unsafe`, & Scope**: No `unwrap()`/`expect()` on production paths; isolate solver failure, non-finite device parameters (never mask `NaN` with bare `f64::max(floor)`), and `MnaIsland` public buffer-length mismatches into `IslandStatus::FaultPaused`. Manual `unsafe` forbidden unless strictly unavoidable with `// SAFETY:` proof. No speculative cross-domain physics traits, plugin DLLs, GPU compute solvers, or offscreen GPU picking during MVP.

## Live API Verification

- Before writing code against fast-moving Rust crate APIs (`faer 0.21`, `wgpu 24`, `winit 0.30`, `egui 0.31`, `egui_tiles`, `rtrb`, `ureq`), verify exact signatures via `context7` or `parallel-search` (`docs.rs`) instead of guessing from older versions.

## Verification Commands

Run each of these as a separate single shell command without `&&` chaining (or invoke `@rust-verifier` / `/verify`) before completing changes:

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`
- `cargo tree --workspace` (verify crate purity and zero C/TLS deps)

## Project Subagents & Commands

- `@spec-researcher` — extracts targeted formulas, structs, and acceptance criteria from `docs/`.
- `@physics-auditor` — audits `sim-protocol` and `core-mna` against `docs/RULES.md` Sections 1–3.
- `@graphics-auditor` — audits `host-app` and `sim-protocol` against `docs/RULES.md` Section 4.
- `@rust-verifier` — runs fmt, clippy, tests, and `cargo tree` checks.
- `/sprint <1..6>` — plan implementation for a specific sprint.
- `/verify` — run the full Rust verification suite.
- `/audit-invariants [physics|graphics|all]` — audit code against `RULES.md`.

## Local Toolchain Notes

- Installed: `rustc 1.100.1`, `cargo 1.100.1`, `rustfmt`, `clippy`, `rust-analyzer 1.100.1`, `ngspice-42`, `pkg-config 1.8.1`.
