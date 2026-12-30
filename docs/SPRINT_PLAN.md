# SPRINT_PLAN.md — Execution Plan, Sprint Breakdown, & MVP Acceptance Criteria

MVP development is structured into **3 sequential phases (6 two-week sprints = 12 weeks)**: complete and validate the headless physics engine first, then build breadboard topology mapping and the 5-channel lock-free pipeline, and finish with the 2.5D SDF GPU canvas, bench instruments, and calibration against real hardware.

---

## MVP Milestone Roadmap Summary

| Phase | Sprint | Primary Focus | Target Crates |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Sprint 1 | `u128` Clock, Stack Auto-Diff, Hybrid Linear Solver, `TR-BDF2`, & Diodes (`pnjlim`) | `sim-protocol`, `core-mna` |
| **Phase 1** | Sprint 2 | 2nd-Order BJT (`Dual2`), DC Motor, Thermal/$I^2 t$, 3-Tier Recovery, & `ngspice` Oracle | `core-mna` |
| **Phase 2** | Sprint 3 | 830-Hole `BlueprintState`, Spatial-to-Netlist, Island Dynamics, & `.bbsim` Client | `sim-protocol`, `host-app`, `core-mna` |
| **Phase 2** | Sprint 4 | Isolated Worker Thread, Auto Time-Dilation Watchdog, & 5-Channel Lock-Free Pipeline | `sim-protocol`, `core-mna`, `host-app` |
| **Phase 3** | Sprint 5 | `wgpu` 2D SDF Canvas, Depth-Safe Bezier Strips, CPU Hit-Testing, & `egui` Panels | `host-app` |
| **Phase 3** | Sprint 6 | Remaining 2.5D Packages, Multimeter, Min-Max Scope, Physical VFX, & Bench Calibration | `host-app`, `core-mna` |

---

## Phase 1: Headless MNA Solver, Charge-Conserving `TR-BDF2`, & Auto-Diff Device Models

### Sprint 1 (Weeks 1–2): MNA Numerical Core, Charge Conservation, & `pnjlim` Guards
**Goal:** Build the zero-heap-allocation hot-loop numerical foundation of `core-mna` solving nonlinear RL/RC/diode circuits conservatively.

- **Technical Deliverables:**
  1. Initialize the Cargo workspace (`sim-protocol`, `core-mna`, `host-app`) with CI `clippy` checks, `const assert!` layout checks on `#[repr(C)]` structs, and verification of zero external C solver/TLS runtime links (`RULES.md` Section 1).
  2. Implement the `u128` femtosecond clock accumulator, pre-allocated `BreakpointQueue`, and stack Auto-Diff types `Dual` (16 bytes) and `Dual2` (24 bytes) with arithmetic operators, `exp`, `ln`, `sqrt`, and analytic $C^\infty$ `softplus`.
  3. Implement `HybridLinearWorkspace`:
     - Static dense LU with partial pivoting over pre-allocated arrays for islands with $N \le 24$.
     - `faer` (`0.21+`, `default-features = false`, sequential `Par::Seq` `lu_in_place` over `&mut MemStack` backed by pre-allocated `dyn_stack::MemBuffer`) for islands with $N \ge 25$.
  4. Implement the charge-/flux-conserving `TR-BDF2` integrator with Jacobian scale factor $\frac{2 + \sqrt{2}}{\Delta t}$ and exact BDF2 coefficients $(c_1, c_\gamma, c_0)$, branch state storage `(Q_C, dV_C, I_C)` and `(Phi_L, I_L, V_L)`, default tolerance constants (`SPEC.md` Section 2.D), $\frac{\Delta t}{3}$ LTE estimator, and quadratic Dense Output polynomial.
  5. Implement Cold-Start initialization ($Q = 0$, $\Phi = 0$) with a raised-cosine power-on supply ramp ($10\text{--}50\ \mu\text{s}$) and DC supply ESR.
  6. Implement basic components (Resistor, 3-pin Potentiometer with end-resistance guard $R_{\text{end}} \ge 0.05\ \Omega$, Capacitor, Inductor, DC Supply with ESR, Silicon Diode, Zener, LED) with bidirectional `pnjlim` (including SPICE `DEVpnjlim` $V_{\text{ref}} \le 0$ branch and undamped $\lambda = 1.0$ rule while active), simultaneous first-order Taylor tangent projection for current and charge at $V_{\text{lim}}$, and strict convergence rejection while $|\hat{V} - V_{\text{lim}}| > \text{vntol}$.
- **Acceptance Criteria:**
  - Numerical equivalence test between static dense LU ($N = 24$) and `faer` ($N = 25$) matches within relative error $\le 10^{-14}$.
  - Charge-pumping stress test on a nonlinear diode junction capacitance under sharply randomized $\Delta t$ keeps cumulative charge drift $< 10^{-13}\text{ C}$.
  - Reverse-to-forward junction transition test ($V_{\text{ref}} = -5\text{ V} \to \hat{V} = +5\text{ V}$) with `DEVpnjlim` converges rapidly without iteration crawling or spurious step rejections.
  - Global allocator counter inside `cargo test` confirms **0 heap allocations** across $100{,}000$ consecutive transient timesteps.

### Sprint 2 (Weeks 3–4): Extended 2nd-Order BJT, Coupled Multi-Physics, & `ngspice` Oracle
**Goal:** Complete all bench component models, multivariate `Dual2` Taylor projection, the 3-tier convergence recovery ladder, and automated `ngspice` oracle validation.

- **Technical Deliverables:**
  1. Implement the Extended Second-Order Transport Ebers-Moll BJT using `Dual2` with multivariate Taylor tangent-plane projection $\mathbf{f}_{\text{eff}}(\hat{\mathbf{V}}) = \mathbf{f}(\mathbf{V}_{\text{lim}}) + \mathbf{J}_f(\mathbf{V}_{\text{lim}})(\hat{\mathbf{V}} - \mathbf{V}_{\text{lim}})$:
     - Internal nodes $(B', C', E')$ with automatic node collapsing when $R_B, R_C,$ or $R_E$ is zero.
     - $C^\infty$ `softplus`-protected reduced Gummel-Poon base-charge factor $q_b$ ($V_{AF}, V_{AR}, I_{KF}, I_{KR}$) and cross-transcapacitance coupling.
     - Poon-Gummel depletion charge $C^2$-continuous in $Q(V)$ ($C^1$-continuous in $C(V)$).
     - Temperature dependence $I_S(T)$ and $C^1$-continuous `softplus` reverse breakdown branch $BV_{\text{EBO}}$ across $(B', E')$.
  2. Implement the Brushed DC Motor (rotor angular momentum $J_{\text{rotor}}\omega$ coupled **inside the MNA matrix**, back-EMF, $L_{\text{arm}}$, $C_{\text{par}}$, bidirectional $C^1$ arcing clamp), $C^1$-continuous CV/CC variable bench supply, reverse-leakage electrolytic capacitor, and microsecond-transition mechanical switches.
  3. Implement 3-point energy quadrature $(w_0, w_\gamma, w_1)$ on `(t_n, t_{n+gamma}, t_{n+1})` for **unconditionally stable implicit** thermal updates (static/resistive power only, excluding $V \cdot I_{\text{cap}}$) and $I^2 t$ fuse melt integration, step rejection when $\Delta T_{\max} > 5.0\,^\circ\text{C}$ or $\Delta \mathcal{J}_f > 0.25\,\mathcal{J}_{\text{rem}, f}$, and smooth $5\ \mu\text{s}$ failure transitions.
  4. Implement deterministic static tolerances (`SplitMix64` from `scene_seed`) and band-limited thermal noise.
  5. Implement the 3-Tier Convergence Recovery Ladder (Damped Newton without damping while `pnjlim` is active $\to$ `BDF-1` + Dynamic Branch `Gmin` Stepping $\to$ per-island `IslandStatus::FaultPaused`).
  6. Build the automated offline `ngspice` test harness generating equivalent internal-node `(B', C', E')` `.subckt` netlists (`SPEC.md` Section 5.B).
- **Acceptance Criteria:**
  - A symmetric BJT astable multivibrator self-starts oscillation deterministically from Cold-Start via `scene_seed` tolerances.
  - On a $9\text{ V}$ supply, astable multivibrator frequency captures $BV_{\text{EBO}}$ breakdown and matches the `ngspice` oracle within $\le 1.5\%$ and $V_{CE(\text{sat})}$ within $\le 15\text{ mV}$.
  - Opening the DC motor switch without a flyback diode yields a sharp inductive spike clamped smoothly with zero numerical ringing.
  - Implicit thermal update stability test at $\Delta t > 2 R_{\text{th}} C_{\text{th}}$ shows zero temperature oscillation, and static BJT power verification confirms junction capacitance charging adds zero spurious heat.
  - $I^2 t$ fuse blow time under ESR-limited DC short-circuit matches the analytical integral within $\le 0.5\%$.

---

## Phase 2: Spatial-to-Netlist, Gauge-Invariant MNA Islands, & 5-Channel Lock-Free Pipeline

### Sprint 3 (Weeks 5–6): 830-Hole Breadboard Mapping, Island Dynamics, & `.bbsim` Files
**Goal:** Build Host `BlueprintState`, the spatial-to-netlist compiler, charge-spike-free live hot-plugging across islands, and `.bbsim` scene persistence.

- **Technical Deliverables:**
  1. Implement `BlueprintState`, 830-hole board geometry rules (including MB-102 mid-board power rail split aligned between columns 30 and 31), strict one-pin/wire-end-per-hole validation, `Undo/Redo` history, kilobyte `.bbsim` serialization, and a lightweight pure-`rustls` HTTP client for importing/sharing scenes.
  2. Implement the spatial-to-netlist compiler over stable `NetId` identifiers (no delta renumbering):
     - Series contact resistance folding ($0.05\text{--}0.10\ \Omega$) and post-Union-Find parasitic `C_adj` ($2\text{--}5\text{ pF}$) strictly between adjacent active strips inside the same island.
     - Pre-topology instrument impedance injection ($10\text{ M}\Omega$ voltmeter, 2-range auto-ranging ohmmeter, ammeter shunts, oscilloscope probes) before connected-components decomposition.
     - Active node pruning, `NetId` $\to$ dense local `MnaIsland` row mapping, branch-based `Gmin`, and per-island `Cshunt` ($0.5\text{--}1.0\text{ pF}$).
  3. Implement the hot-plugging micro-ramp protocol ($1\text{--}10\ \mu\text{s}$): intra-island connect/disconnect, parallel multi-bridge classification (only the first spanning-tree edge labeled `InterIslandMerge`), `Cshunt` gauge-rebase, live active-device pin disconnect ramp (`DevicePinDisconnect`), $O(N)$ island split reconstruction, pending-ramp flush on patch re-entrancy, and single `BDF-1` refresh micro-step.
- **Acceptance Criteria:**
  - Bridging two galvanically isolated $9\text{ V}$ battery circuits with the $10\text{ M}\Omega$ voltmeter yields a steady $0.000\text{ V}$ reading with zero spurious DC divider leakage.
  - Randomized hot-plugging fuzz tests, simultaneous 2-bridge parallel island merges, live removal of current-carrying inductors, and back-to-back patches arriving mid-ramp produce zero spurious charge-redistribution spikes and preserve exact pure resistor-divider midpoint potentials.
  - Full fault isolation holds even on adjacent columns: forcing island A into `FaultPaused` does not slow down or halt oscillator island B in the neighboring column.

### Sprint 4 (Weeks 7–8): Isolated Worker Thread, Watchdog, & 5-Channel Lock-Free Contract
**Goal:** Connect Host and Core via the 5 lock-free channels resilient to $1000\text{ Hz}$ mouse input floods and OS modal-loop freezes.

- **Technical Deliverables:**
  1. Implement the isolated physics worker thread with a watchdog frame budget ($15\text{--}20\text{ ms}$) and auto time-dilation reporting `effective_time_dilation` to Host.
  2. Enforce `GenEntityId` validation and automatic dropping of stale-`TopologyEpoch` in-flight packets on Host.
  3. Complete all 5 lock-free channels (`SCHEMA.md` Section 3):
     - Channel 1: SPSC `rtrb` queue for `HostCommand` & `CompiledTopologyPatch`.
     - Channel 2: `ContinuousParamSlot` table (`#[repr(C, align(64))] AtomicU64`) with happens-before `store_f64` before `ApplyTopologyPatch`, delayed slot recycling, Core 1st-order low-pass filter ($\tau \approx 1.5\text{ ms}$), and `Undo/Redo` commit on mouse release.
     - Channel 3: Lock-free triple buffer for `VisualSnapshotBuffer` (`DeviceVisualGpuInstance`).
     - Channel 4: SPSC `rtrb` `TelemetryPacket` stream backed by per-channel Core heap-allocated `Box<LocalCompactionRing>` with circular-wrap-safe $2:1$ hierarchical compaction, stale-epoch clearing, and explicit `dt_span_fs` spans.
     - Channel 5: Static `ComponentParamSchema` in `sim-protocol` plus paired SPSC `rtrb` rings for `DiscreteParamUpdate` (including SPST/SPDT switch toggles) and `DiscreteParamReadback`.
- **Acceptance Criteria:**
  - *OS Modal Freeze Stress Test:* Freezing Host queue consumption for $1{,}500\text{ ms}$ while Core produces a $50\text{ kHz}$ waveform (covering circular wrap-around `head != 0` and a `TopologyEpoch` increment) proves zero data races, deadlocks, or stale-epoch buckets; upon Host recovery, the full $1{,}500\text{ ms}$ trace renders contiguously with no time gaps or lost `(min, max)` peaks.
  - Potentiometer slider updates at $1{,}000\text{ Hz}$ run smoothly without starving Channel 1 structural commands, reading zero on initial insert, or triggering solver divergence.

---

## Phase 3: 2.5D SDF Canvas, Bench Instruments, & Physical Bench Calibration

### Sprint 5 (Weeks 9–10): `wgpu` 2D SDF Renderer, Depth-Safe Bezier Strips, & Assembly Ergonomics
**Goal:** Deliver a crisp $60\text{--}144\text{ Hz}$ thin-oblique 2.5D canvas at all zoom levels with artifact-free transparency.

- **Technical Deliverables:**
  1. Integrate `winit`, `wgpu`, and `egui` + `egui_tiles` panels (component palette, time controls & time-dilation readout, parameter inspector, `.bbsim` manager/sharing, and `Reset Physical State` button).
  2. Build the custom `wgpu` 2D SDF render pass (`BoardHoleInstanceGpu`, `ComponentInstanceGpu`, and `DeviceVisualGpuInstance` deriving `bytemuck::Pod`/`Zeroable`) for the 830-hole breadboard plus a **vertical slice of 6 core `ComponentKind`s** in thin-oblique 2.5D (`ResistorCarbon`, flat-cathode `LedIndicator`, `BatteryDcWithEsr`, polarity-striped `CapacitorElectrolytic`, `BjtNpn`, and `BjtPnp` in TO-92 `2N2222A` vs `BC547`) plus jumper wires (`PlacedJumperWire`) with contextual hover pin labels.
  3. Build the instanced quadratic Bezier wire renderer (`WireInstanceGpu`) with tight bounding-strip extrusion ($8\text{--}16$ segments with sagitta margin $\delta_{\text{sag}}$), automatic arching away from underlying hole rows, collinear capsule fallback and `P0 == P2` / `P1 == P0` degeneracy guards, `cull_mode: None`, `TextureFormat::Depth32Float` depth buffer, and all three pipeline rules (back-to-front $z$, `DepthCompare::Less` + `depth_write_enabled = true`, and `discard` at `alpha == 0.0`).
  4. Implement CPU 2D SDF hit-testing (64-byte `PickPrimitive`), simultaneous `hovered_group_id` net highlighting, pin-insertion ghost preview, and **Assembly Transparency Mode**.
- **Acceptance Criteria:**
  - Visual inspection and framebuffer readback in Assembly Transparency Mode with dozens of overlapping straight wires, tight bends (verifying `cull_mode: None`), and collinear/`P0 == P2` ghost previews show **zero double-blending dark spots**, zero outer-arc clipping, zero `NaN` pixels, and zero depth-buffer holes around curves.
  - CPU hit-testing against $1{,}500$ active primitives completes in $< 50\ \mu\text{s}$ with pixel-accurate edge parity against the GPU SDF shader.

### Sprint 6 (Weeks 11–12): Remaining 2.5D Packages, Bench Instruments, & Hardware Calibration
**Goal:** Finish all remaining component visuals, realistic bench instruments, thermal/damage visual effects, and calibration against real bench hardware.

- **Technical Deliverables:**
  1. Complete thin-oblique 2D SDF visuals for the **10 remaining `ComponentKind`s** (`Potentiometer3Pin`, `CapacitorCeramic`, `InductorAxial`, `FuseGlass`, `SwitchTactileSpst`, `SwitchSpdt`, `BenchSupplyVariableDc`, `DiodeSilicon`, `DiodeZener`, `DcMotorBrushed`) plus the TO-220 metal-tab visual package variant, and connect `DeviceVisualGpuInstance` to fragment shaders (LED glow, motor rotor spin, overheat tint, and charred/blown-fuse visuals restored on `Reset Physical State`).
  2. Implement the Realistic Digital Multimeter panel and model: dial selector (`V DC`, AC-coupled `V AC RMS`, 2-range auto-ranging `Ohm` $10\text{ k}\Omega / 1\text{ M}\Omega$, `200 mA Fused`, `10 A Unfused`), breadboard probe placement, $300\text{ ms}$ ADC integration window, $I^2 t$ blow of the internal $200\text{ mA}$ fuse when misconnected across a supply, and fuse replacement button.
  3. Implement the 4-channel Per-Pixel Min-Max Decimation Oscilloscope panel with timebase, rising/falling-edge trigger, $\Delta t / \Delta V$ cursors, and strictly clamped pixel-column mapping from `dt_span_fs`.
  4. Author built-in example scenes (`.bbsim` $< 10\text{ KB}$) and run **Physical Bench Calibration** against 5 real hardware experiments:
     - $9\text{ V}$ battery voltage sag while driving a DC motor load,
     - RC charge/discharge transient and `1N4148` / `1N4007` diode rectifier,
     - Dual-LED `2N2222A` BJT astable multivibrator at $5\text{ V}$ and $9\text{ V}$,
     - Switched DC motor with and without a flyback protection diode,
     - Misconnected $200\text{ mA}$ ammeter across a battery ($I^2 t$ fuse blow time validation).
- **Final MVP Definition of Done:**
  - All unit, charge-conservation, 5-channel lock-free stress, and `ngspice` oracle tests pass 100% via `cargo test --workspace`.
  - Ohmmeter readings from $10\ \Omega$ to $10\text{ M}\Omega$ stay accurate without false `OL`, and `V AC RMS` rejects the DC component of DC-biased waveforms.
  - Runtime RAM usage for a full breadboard assembly (< 60 active components + 4-channel scope) remains under $80\text{ MB}$ with `.bbsim` scene files under $15\text{ KB}$.
  - Oscillation frequency, supply voltage sag, $V_{CE(\text{sat})}$, and flyback peak voltage match real bench hardware measurements within the component tolerance band ($\pm 5\%$).

---

## Technical Risk Mitigation Matrix

| Technical Risk | Potential Impact | Measurable Mitigation Strategy |
| :--- | :--- | :--- |
| **Symmetric oscillator fails to start from Cold-Start** | Multivibrator locks at a spurious equilibrium | Deterministic static tolerances from `scene_seed` + $10\text{--}50\ \mu\text{s}$ power-on supply ramp without static `.op` (verified in Sprint 2). |
| **`pnjlim` crawl when exiting reverse bias** | Newton stalls $> 30$ iterations with false rejections | Standard SPICE `DEVpnjlim` branch for $V_{\text{ref}} \le 0$ + $\lambda = 1.0$ rule while `pnjlim` fires (verified in Sprints 1–2). |
| **Thermal blow-up/oscillation at large $\Delta t$** | Corrupt temperatures on low-$\tau_{\text{th}}$ parts (fuses) | Unconditionally stable implicit thermal update + static-only power excluding reactive $V \cdot I_{\text{cap}}$ (verified in Sprint 2). |
| **Delta netlist mismatch & live current spikes** | Wrong net indices after delete or unphysical transients | Stable `NetId` across patches, post-Union-Find `C_adj`, `DevicePinDisconnect` ramp, re-entrancy flush, `Cshunt` gauge-rebase, $O(N)$ split, and 1 `BDF-1` step (verified in Sprint 3). |
| **BJT diffusion-charge exponential overflow in Newton** | Jacobian `NaN` and failed convergence | Simultaneous current-charge evaluation at clamped $\mathbf{V}_{\text{lim}}$ + multivariate Taylor tangent-plane projection + strict rejection for $\|\hat{\mathbf{V}} - \mathbf{V}_{\text{lim}}\|_\infty > \text{vntol}$ (verified in Sprints 1–2). |
| **OS UI freeze stalls telemetry consumption** | Dropped waveforms, stack overflow, or data race | Per-channel heap `LocalCompactionRing`, wrap-safe $2:1$ compaction, stale-epoch clear, and explicit `dt_span_fs` (verified in Sprint 4). |
| **Dark overlap spots, bend fold-out, or straight-wire `NaN`** | Visual defects on jumper wires in transparency mode | Sagitta-padded strip $\delta_{\text{sag}}$, `cull_mode: None`, `Depth32Float`, collinear/`P0 == P2` fallback, unique back-to-front $z$, `DepthCompare::Less`, and `discard` at `alpha == 0.0` (verified in Sprint 5). |
