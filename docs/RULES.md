# RULES.md — Architectural Rules, Engineering Invariants, & Coding Standards

This document defines the architectural boundaries, memory and threading safety rules, numerical invariants, and code quality standards enforced across the Rust simulator workspace. Every code change (pull request) must be verified against all rules below.

---

## 1. Workspace Boundaries & Dependency Purity

1. **One-Way Crate Separation:** The workspace is divided into three crates with strict dependency boundaries:
   - `sim-protocol`: Identity types (`GenEntityId`, `TopologyEpoch`), the 5-channel lock-free messaging contracts, shared `PickPrimitive` / `SdfShape2D` structures, and the `.bbsim` scene file schema. Free of GUI, GPU, HTTP, and linear algebra dependencies.
   - `core-mna`: MNA physics engine, Auto-Diff semiconductor models, `TR-BDF2` time integrator, and circuit island manager. Depends only on `sim-protocol` and pure-Rust numerical crates (`faer` with `default-features = false`). Importing `winit`, `wgpu`, `egui`, or any visual UI types into `core-mna` is **strictly forbidden**.
   - `host-app`: Application window, `BlueprintState` ownership, spatial-to-netlist compiler, `wgpu` 2D SDF renderer, CPU hit-testing, `egui` / `egui_tiles` panels, lightweight HTTP scene-sharing client, and worker thread lifecycle management.
2. **Pure Rust Without External C Libraries at Runtime:**
   - Production binaries **must not** link third-party C/C++/Fortran libraries for solvers, math, or crypto/TLS (such as OpenBLAS, C LAPACK, `libngspice.so`, `openssl-sys`, `native-tls`, or native builds via `cc-rs`). Dynamic linking of standard OS system libraries for windowing and GPU APIs by `winit`/`wgpu` (DX12/Vulkan/Metal, Win32/Wayland/X11) remains permitted as expected.
   - The lightweight HTTP client in `host-app` (for downloading/sharing `.bbsim` experiment files) must use a pure-Rust TLS implementation (for example `ureq` with `rustls` and `default-features = false`).
   - `ngspice` may only be invoked as an external CLI process (offline test oracle) inside `cargo test`.
3. **MVP Scope Discipline (Anti-Overengineering):**
   - **Do not** introduce speculative generic cross-domain physics abstraction traits before the breadboard electronics MVP is complete.
   - **Do not** build a dynamic plugin system (`.dll`/`.so`), GPU compute shaders for the physics solver, or an offscreen GPU picking pass during the MVP phase.

---

## 2. Threading Invariants, Lock-Free Communication, & Real-Time Memory

1. **No Blocking Locks Across Host-Core:**
   - Using `std::sync::Mutex`, `RwLock`, `Condvar`, or heap-allocating `mpsc` channels on the active communication path between the main thread (Host) and the physics worker thread (Core) is **strictly forbidden**.
   - All cross-thread data exchange must go through the 5 lock-free channels defined in `SCHEMA.md`.
2. **False-Sharing Prevention on Atomic Slots:**
   - Every element in the Continuous Parameter Atomic Slot Table (`AtomicU64`) must be wrapped in a cache-line-aligned struct `#[repr(C, align(64))]` of exactly 64 bytes (verified by `const assert!`) so $500\text{--}1000\text{ Hz}$ mouse updates from Host do not trigger L1/L2 cache-line invalidation cascades on Core.
3. **SPSC Index Ownership During OS Modal Loops (Modal Loop Safety):**
   - When the SPSC telemetry queue (`rtrb`) fills up because the main thread is frozen by the OS (for example, while the user drags or resizes a window on Windows), the Core thread **must never** touch or advance the Host's consumer read pointer.
   - Core must divert new samples into its own thread-local `LocalCompactionRing` (heap-allocated once per oscilloscope channel via `Box` during worker initialization to avoid stack overflow on Windows) and compact samples hierarchically at a $2:1$ ratio safely across circular wrap-around (`head != 0`).
   - If `TopologyEpoch` changes while `LocalCompactionRing` still holds buckets from the previous epoch, all stale-epoch buckets must be cleared immediately and the target bucket span reset to `base_bucket_span_fs`.
4. **Zero Heap Allocation in Hot Loops:**
   - The internal timestep loop of `core-mna` (device evaluation, Jacobian assembly, LU factorization, convergence check, Dense Output, and telemetry emission) **must not** perform heap allocations or deallocations (`Vec::push` beyond capacity, `Box::new`, `String`, or dynamic `HashMap`).
   - For circuit islands with dimension $N \le 24$, all working matrices and vectors must reside in pre-allocated static buffers. For islands with $N \ge 25$, `faer` (`0.21+`, `default-features = false`) factorization must run sequentially (`Par::Seq`) over a `&mut MemStack` backed by a `dyn_stack::MemBuffer` pre-allocated once when the island topology is built.
   - The `wgpu` render loop in Host must not allocate new GPU buffers per frame; reuse pre-allocated buffers updated through `Queue::write_buffer`.
5. **Generational ID & `TopologyEpoch` Validation:**
   - Every component and wire must be identified using `GenEntityId` (index + generation).
   - Host must check `topology_epoch: u64` on every incoming visual and telemetry packet from Core; in-flight packets with `epoch < current_host_epoch` must be dropped immediately.

---

## 3. Time, Physics, & Numerical Stability Invariants

1. **Fixed-Point Femtosecond Master Clock:**
   - The global simulation time accumulator must be `u128` in femtoseconds ($1\text{ fs} = 10^{-15}\text{ s}$).
   - Floating-point `f64` may only be used for local timestep sizes $\Delta t$ and relative time offsets within a single integration step, never as an absolute time accumulator `t_total += dt`.
2. **Gauge-Invariant Branch States:**
   - Core **must not** treat global MNA node potentials as the source of truth for stored energy across topology changes.
   - All dynamic state must be stored on two-terminal physical branches along with their time derivatives: $(Q_C, \Delta V_C, I_C)$ for capacitors and $(\Phi_L, I_L, V_L)$ for inductors.
   - The last converged node potential vector is retained solely as the initial guess for Newton-Raphson iterations and the source for $O(N)$ potential reconstruction during island splits.
3. **Mandatory Charge- and Flux-Conserving Formulation:**
   - Assembling nonlinear capacitor current using the non-conservative form $I_C = C(V) \frac{dV}{dt}$ is **strictly forbidden**.
   - The time integrator must discretize $\frac{dQ(V)}{dt}$ and $\frac{d\Phi(I)}{dt}$ directly in terms of the state variables $Q$ and $\Phi$.
4. **Placement Rules for `Gmin`, `Cshunt`, & `C_adj`:**
   - Regularization conductance `Gmin` ($10^{-12}\text{ S}$, and elevated values during Tier-2 recovery) **must** be placed across two-terminal device/junction branches (plus minimal diagonal regularization only on truly floating single pins with no connections). Placing `Gmin` from every active node to the island's $0\text{ V}$ reference is **forbidden**, because it creates spurious DC voltage-divider leakage paths when a high-impedance instrument bridges two isolated circuits.
   - Baseline regularization capacitance `Cshunt` ($0.5\text{--}1.0\text{ pF}$) is attached from each active island node to the island's local $0\text{ V}$ reference, and **must** undergo gauge-rebase on inter-island merges and island splits followed by exactly one `BDF-1` refresh micro-step.
   - Adjacent-strip parasitic capacitance `C_adj` ($2\text{--}5\text{ pF}$) **must** be inserted after connected-components decomposition (Union-Find) and only between active strips belonging to the same galvanic island, so two independent circuits placed on adjacent columns remain isolated in separate `MnaIsland` instances.
5. **Auto-Diff Purity & Device Function Continuity:**
   - Every nonlinear device equation must be written once over stack-allocated Auto-Diff types (16-byte `Dual` for 1 independent variable, 24-byte `Dual2` for 2 coupled variables) so function values and Jacobian entries match to machine precision.
   - Breakdown transition curves (`softplus`) and Poon-Gummel depletion charge curves must preserve at least $C^1$ continuity on current and capacitance ($C^2$ on depletion charge $Q(V)$). The `softplus` implementation for `Dual` and `Dual2` must differentiate $\sigma(x) = \frac{1}{1 + e^{-x}}$ analytically without hard branching that breaks derivatives.
6. **Strict `pnjlim` Rules & Taylor Tangent Consistency:**
   - The forward-bias branch of `pnjlim` **must** implement the standard SPICE `DEVpnjlim` rule for $V_{\text{ref}} \le 0$ (jumping logarithmically to $N V_T \ln(\hat{V}/(N V_T))$) to prevent slow crawling when a junction transitions from reverse to forward bias.
   - Whenever `pnjlim` clamps raw junction voltage $\hat{\mathbf{V}}$ to $\mathbf{V}_{\text{lim}}$, both the current and charge models must be evaluated simultaneously at $\mathbf{V}_{\text{lim}}$, then projected back to $\hat{\mathbf{V}}$ along the first-order Taylor tangent expansion.
   - During Tier-1 recovery (Damped Newton with $\lambda < 1$), damping $\lambda$ **must not** hold back the clamping recovery step on iterations where `pnjlim` fires; use $\lambda = 1.0$ whenever any junction is clamped so the junction recovers rapidly to $\mathbf{V}_{\text{lim}}$.
   - Newton-Raphson iteration **must not** declare convergence while $\|\hat{\mathbf{V}} - \mathbf{V}_{\text{lim}}\|_\infty > \text{vntol}$ on any active junction.
7. **Cold-Start Initialization Without Static `.op`:**
   - Simulation startup and the `Reset Physical State` action must use Cold-Start ($Q = 0$, $\Phi = 0$, $T = T_{\text{amb}}$) with a power-on supply ramp ($10\text{--}50\ \mu\text{s}$) and deterministic component tolerances derived from `scene_seed: u64`.

---

## 4. `wgpu` Graphics Pipeline & SDF Hit-Testing Invariants

1. **Role Separation Between `wgpu` and `egui`:**
   - The breadboard, electronic components, pins, jumper wires, net highlights, and ghost previews must be rendered via a custom `wgpu` 2D SDF render pass.
   - `egui` and `egui_tiles` are reserved for toolbars, component palettes, parameter inspectors, multimeter panels, and oscilloscope controls.
2. **GPU Buffer Memory Layout Parity (WGSL Parity):**
   - Every Rust `#[repr(C)]` struct uploaded to `wgpu` `uniform` or `storage` buffers must have zero implicit padding (using explicit `_pad` fields), obey WGSL 16-byte alignment for uniform structs, and be verified with `const assert!(std::mem::size_of::<T>() % 16 == 0)`.
3. **Three Depth & Opacity Laws for Bezier Wires:**
   - The Bezier wire strip pipeline **must** set `cull_mode: None` (so folded inner-bend triangles on sharp turns are never discarded by back-face culling) and use a high-precision depth buffer format (`TextureFormat::Depth32Float` or `TextureFormat::Depth24Plus`) so $\Delta z_\epsilon = 2^{-17}$ resolution is never quantized.
   - In `wgpu` NDC depth space ($z \in [0.0, 1.0]$, with $0.0$ nearest to the camera and $1.0$ farthest):
     1. Draw order must be back-to-front ($z$ decreasing monotonically from breadboard $\to$ component bodies $\to$ lowest to highest wire layer, with a unique $z$ per `wire_id`).
     2. The pipeline must enable `DepthCompare::Less` and `depth_write_enabled = true` so overlapping pixels across internal triangle segments of the same wire (identical $z$) are automatically rejected without double-blending.
     3. The fragment shader must explicitly invoke `discard` when `alpha == 0.0` outside the SDF anti-aliasing feather so empty space inside the bounding polygon does not write $z$ into the depth buffer.
4. **GPU-CPU SDF Formula Parity & Collinear Bezier Guard:**
   - The 2D SDF distance formula in the WGSL fragment shader and the CPU `PickPrimitive` evaluator must be mathematically identical, including smooth fallback to `CapsuleSegment(P0, P2)` when $\|P_0 - 2 P_1 + P_2\|^2 \le 10^{-6} \max(\|P_2 - P_0\|^2, 10^{-12})$, fallback to `Circle(P0, r)` when $\|P_2 - P_0\| < 10^{-6}$, and endpoint tangent fallback to `P2 - P0` when $\|P_1 - P_0\| < 10^{-6}$ or $\|P_2 - P_1\| < 10^{-6}$ to prevent `0/0 = NaN` (including drag ghost previews over the start hole).

---

## 5. Error Handling, Testing, & Code Quality

1. **No `unwrap()` / `expect()` on Production Paths:**
   - Numerical convergence failure on one circuit island must never panic the worker thread or stall other islands; an island that exhausts the 3-tier recovery ladder must transition to the isolated `IslandStatus::FaultPaused` state with diagnostics reported to Host.
   - Reading corrupted local scene files or failed HTTP downloads must return `Result<SceneFileV1, SceneLoadError>` handled gracefully in the UI.
2. **Mandatory Oracle Regression & Conservation Tests:**
   - Every added or modified device model in `core-mna` must include automated `cargo test` coverage for charge/energy conservation under randomized adaptive timesteps and waveform verification against analytical solutions or the `ngspice` oracle using equivalent internal-node `(B', C', E')` subcircuits.
3. **Linting, Formatting, & `unsafe` Restrictions:**
   - All code must pass `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
   - All flat `#[repr(C)]` GPU transfer structs **must** use `#[derive(bytemuck::Pod, bytemuck::Zeroable)]` (zero manual `unsafe` blocks) accompanied by `const assert!` checks on size and byte alignment. Manual `unsafe` blocks are permitted only when strictly unavoidable and accompanied by invariant proofs in `// SAFETY:` comments.
