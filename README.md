# Tiepoint

Tiepoint is an open-source, real-time 830-hole (MB-102) breadboard electronics simulator written in pure Rust for desktop platforms. It targets interactive nonlinear analog simulation without linking C, C++, or Fortran numerical solvers or native TLS libraries at runtime.

The codebase separates the physics engine from the desktop UI. Right now, the repository contains the shared protocol definitions and the headless Modified Nodal Analysis (MNA) solver core, while the interactive breadboard canvas is still on the roadmap.

## Project status

Phase 1, Sprint 1 is complete. `sim-protocol` and `core-mna` compile and pass 104 automated tests as of Sprint 1 (71 `core-mna` unit tests, 2 `core-mna` zero-allocation integration tests including a 100,000-step transient run, 28 `sim-protocol` unit tests, and 3 `host-app` GPU layout tests).

`host-app` is currently a minimal binary stub (`run_stub`) plus `#[repr(C)]` GPU buffer layout checks. There is no graphical window yet; the `wgpu` 2.5D breadboard canvas lands in Sprint 5.

| Phase | Sprint | Focus | Target crates | Status |
| :--- | :--- | :--- | :--- | :--- |
| Phase 1 | Sprint 1 | `u128` clock, stack auto-diff, hybrid linear solver, `TR-BDF2`, diodes (`pnjlim`) | `sim-protocol`, `core-mna` | Done |
| Phase 1 | Sprint 2 | 2nd-order BJT (`Dual2`), DC motor, thermal/$I^2t$, 3-tier recovery, `ngspice` oracle | `core-mna` | Next |
| Phase 2 | Sprint 3 | 830-hole `BlueprintState`, spatial-to-netlist compiler, island dynamics, `.bbsim` files | `sim-protocol`, `host-app`, `core-mna` | Planned |
| Phase 2 | Sprint 4 | Isolated worker thread, auto time-dilation watchdog, 5-channel lock-free pipeline | `sim-protocol`, `core-mna`, `host-app` | Planned |
| Phase 3 | Sprint 5 | `wgpu` 2D SDF canvas, depth-safe Bezier wires, CPU hit-testing, `egui` panels | `host-app` | Planned |
| Phase 3 | Sprint 6 | Remaining 2.5D packages, multimeter, min-max scope, physical VFX, bench calibration | `host-app`, `core-mna` | Planned |

## Workspace layout

The workspace enforces a one-way dependency graph: both `core-mna` and `host-app` depend on `sim-protocol`, and neither depends on the other.

- `crates/sim-protocol` defines generational entity IDs, breadboard hole coordinates, `NetId` mappings, the 5 lock-free Host-Core channel contracts, `PickPrimitive` / `SdfShape2D` geometry types, and the `.bbsim` scene file schema. It has no GUI, GPU, HTTP, or linear algebra dependencies.
- `crates/core-mna` holds the headless physics engine: the femtosecond clock, breakpoint queue, stack automatic differentiation, hybrid dense LU solver, `TR-BDF2` integrator, and nonlinear device models. It depends only on `sim-protocol` and `faer` (with default features disabled).
- `crates/host-app` will own the desktop window, `BlueprintState`, spatial-to-netlist compiler, `wgpu` 2D SDF renderer, CPU hit-testing, `egui` instrument panels, and worker lifecycle. Today it contains only the stub entry point and aligned GPU layout types.

## Technical overview

Circuit time runs on a `u128` femtosecond master clock. Local step sizes and offsets convert to `f64` only for each step, which prevents cumulative floating-point drift over long runs. Integration uses charge- and flux-conserving `TR-BDF2` over gauge-invariant branch states `(Q_C, dV_C, I_C)` and `(Phi_L, I_L, V_L)`. Updating total charge `Q` and flux `Phi` directly keeps charge balanced across nonlinear capacitances and lets two floating circuit islands merge or split during live jumper-wire hot-plugging without fake voltage spikes.

Nonlinear semiconductor models compute values and derivatives through stack-allocated `Dual` (16 bytes) and `Dual2` (24 bytes) forward-mode automatic differentiation with an analytic `softplus` function. Diode junctions use standard SPICE `DEVpnjlim` step limiting and evaluate current and charge together at the limited voltage `V_lim`, then apply a first-order Taylor tangent projection back to the trial voltage. Convergence is rejected until the trial voltage settles inside `vntol` of `V_lim`.

The transient loop allocates zero heap memory. Small circuit islands up to matrix dimension 24 run an inline static dense LU solver with partial pivoting over fixed arrays. Islands at dimension 25 and above switch to sequential `faer` (`Par::Seq`) over a pre-allocated `dyn_stack::MemBuffer`, with recursion disabled in `PartialPivLuParams` to avoid per-call scratch allocations inside `gemm`.

Host and Core threads will not share mutexes, `RwLock`s, or heap-allocating `mpsc` channels. Today, `sim-protocol` defines the message schemas for the five lock-free Host-Core channels, including 64-byte cache-aligned `ContinuousParamSlot` (`AtomicU64`) entries and the heap-boxed `LocalCompactionRing` that compacts telemetry locally during OS modal-loop UI freezes (such as window drags or resizes). The `rtrb` SPSC ring transport, visual triple buffer, and isolated worker thread arrive in Sprint 4. When the frontend lands in Phase 3, `wgpu` will render the breadboard, parts, and depth-sorted Bezier jumper wires using 2D signed distance fields (SDF) whose formulas match the CPU hit-test primitives, while `egui` draws inspector panels and bench instruments.

Full derivations, struct layouts, invariants, and sprint acceptance criteria live in `docs/`:

- [docs/SPEC.md](docs/SPEC.md): numerical formulation, device models, hot-plugging ramps, and SDF rendering rules.
- [docs/SCHEMA.md](docs/SCHEMA.md): identity types, 5-channel contracts, and `.bbsim` schema.
- [docs/RULES.md](docs/RULES.md): crate boundaries, lock-free/zero-alloc invariants, and lint rules.
- [docs/SPRINT_PLAN.md](docs/SPRINT_PLAN.md): 3-phase roadmap and quantitative test targets.

## Building and running tests

You need `rustc` 1.85 or newer because the workspace targets the Rust 2024 edition. Starting in Sprint 2, an optional `ngspice` CLI installation will run as an offline test oracle inside `cargo test`; the runtime binary never links `ngspice`.

`.cargo/config.toml` caps parallel compiles at `jobs = 4` so builds stay inside 6 GB WSL2 memory limits once `wgpu` and `egui` enter the dependency tree. Pass `-j <N>` (for example, `cargo test --workspace -j 8`) to override it on machines with more RAM.

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo tree --workspace
```

`cargo tree --workspace` confirms that no native C/C++/Fortran solver or OpenSSL/native-TLS crates enter the dependency graph.

## License

Tiepoint is licensed under the [MIT License](LICENSE).
