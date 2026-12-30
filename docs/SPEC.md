# SPEC.md — Mathematical, Physical, Numerical, & Rendering Specification

This document specifies the mathematical equations, numerical algorithms, semiconductor models, circuit island dynamics, and graphics pipeline design for `core-mna` and `host-app`.

---

## 1. Spatial-to-Netlist Mapping, MNA Island Dynamics, & Hot-Plugging

### A. 830-Hole Board Physical Rules & Pre-Topology Instrument Injection
1. **Metal Strip Topology:**
   - The board has $63 \times 2 = 126$ vertical terminal strips (5 holes each: `A..E` and `F..J`) and 4 horizontal power rails (50 holes each). When `split_power_rails_mid == true`, all four power rails split at the center of the board (between rail holes 25 and 26, physically aligned between terminal columns 30 and 31 like the MB-102), forming 8 independent power rail segments.
2. **Contact Resistance Folding & Board Parasitics:**
   - Hole spring-clip resistance $R_{\text{contact}} \in [0.05, 0.10]\ \Omega$ is folded directly in series with each component lead or wire endpoint without adding extra MNA nodes.
   - Parasitic capacitance between physically adjacent active terminal strips $C_{\text{adj}} \in [2, 5]\text{ pF}$ ($|c_1 - c_2| = 1$ on the same row half) is inserted **after** connected-components decomposition (Step 2) and **only** between strips already belonging to the **same galvanic island**, ensuring two independent circuits on adjacent columns remain strictly isolated in separate `MnaIsland` instances.
3. **Mandatory Netlist Compilation Order:**
   - **Step 1 (Pre-Topology Instrument Injection):** Before running connected-components discovery, attached measurement probes are injected first as physical component branches:
     - DC Voltmeter (`DcVoltage`): resistor branch $R_{\text{in}} = 10\text{ M}\Omega$ in parallel with input capacitance $C_{\text{in}} = 15\text{ pF}$.
     - AC Voltmeter (`AcVoltageRms`): identical input impedance ($10\text{ M}\Omega \parallel 15\text{ pF}$) with **AC-coupled true RMS** readout:
       $$V_{\text{rms,AC}} = \sqrt{\max\left(\overline{V^2} - \bar{V}^2,\ 0\right)}$$
     - Ohmmeter (`ResistanceOhm`): open-circuit test voltage source $V_{\text{oc}} = 3.0\text{ V}$ in series with a **2-range auto-ranging reference resistor with hysteresis** ($R_{\text{ref,lo}} = 10\text{ k}\Omega$ and $R_{\text{ref,hi}} = 1\text{ M}\Omega$; switch up to $1\text{ M}\Omega$ when $R_{\text{meas}} > 250\text{ k}\Omega$ and switch down to $10\text{ k}\Omega$ when $R_{\text{meas}} < 150\text{ k}\Omega$ to prevent chattering around $200\text{ k}\Omega$) with PTC clamp protection. Measured resistance is computed as $R_{\text{meas}} = \frac{V_{\text{probe}}}{I_{\text{probe}}}$; the display shows `OL` if $V_{\text{probe}} \ge 0.995\,V_{\text{oc}}$ (covering up to $\approx 200\text{ M}\Omega$ without false `OL` on $2.2\text{--}10\text{ M}\Omega$ resistors) or if an external voltage is detected ($V_{\text{probe}} < -0.05\text{ V}$ or $V_{\text{probe}} > V_{\text{oc}} + 0.05\text{ V}$).
     - $200\text{ mA}$ Ammeter: series branch $R_{\text{shunt,200mA}} = 1.0\ \Omega$ with an internal $I^2 t$ fuse element.
     - $10\text{ A}$ Ammeter: unfused shunt branch $R_{\text{shunt,10A}} = 0.01\ \Omega$.
     - Oscilloscope Probe: branch $R_{\text{osc}} = 1\text{ M}\Omega$ in parallel with $C_{\text{osc}} = 12\text{ pF}$.
   - **Step 2 (Active Node Pruning & Island Decomposition):** Run connected-components discovery (Union-Find) over stable `NetId` values. Passive board strips of degree $\le 1$ that carry neither a closed current path nor active capacitive coupling are pruned from the matrix. Isolated floating pins on active multi-terminal devices (e.g., an open BJT base) remain inside the device's island with minimal diagonal regularization $G_{\text{float}} = 10^{-12}\text{ S}$. Once components are partitioned into islands, attach intra-island $C_{\text{adj}}$ branches between adjacent active terminal strips belonging to the same island.
   - **Step 3 (Local Reference Selection & `Cshunt` Placement):** Each connected component forms an independent `MnaIsland` with one automatically assigned local $0\text{ V}$ reference node (prioritizing oscilloscope ground clip, multimeter COM terminal, or power supply negative terminal). Every active node in the island connects to that island's local $0\text{ V}$ reference through baseline regularization capacitance $C_{\text{shunt}} \in [0.5, 1.0]\text{ pF}$, while `Gmin` is placed strictly across two-terminal device/junction branches.

### B. Hot-Plugging Micro-Ramp Protocol, Island Merges, & Splits
Every component/wire insertion or removal is modeled as a smooth conductance transition branch $G_{\text{bridge}}(t)$ over duration $T_{\text{ramp}} \in [1, 10]\ \mu\text{s}$ using a $C^1$-continuous raised-cosine profile:

$$s(\xi) = \frac{1}{2}\left(1 - \cos(\pi \xi)\right), \quad \xi = \text{clamp}\left(\frac{t - t_0}{T_{\text{ramp}}}, 0, 1\right)$$

$$G_{\text{bridge}}(t) = G_{\text{start}} + (G_{\text{end}} - G_{\text{start}}) s(\xi)$$

When Core receives a `TopologyPatch`, the initial timestep is clamped to $\Delta t_0 = \min(\Delta t_{\text{current}}, 0.05\, T_{\text{ramp}}) \approx 0.2\text{--}0.5\ \mu\text{s}$. Three topological cases apply:

1. **Intra-Island Connect/Disconnect (`IntraIslandBridge`):**
   - If both nodes $u$ and $v$ already reside in the same island before and after the transition, there is no gauge freedom. `Cshunt` states stay untouched and $G_{\text{bridge}}(t)$ follows the micro-ramp directly.
2. **Merging Two Separate Islands (`InterIslandMerge`):**
   - Suppose Island $A$ (reference $g_A$) and Island $B$ (reference $g_B$) are joined by a bridge between nodes $u \in A$ and $v \in B$, keeping $g_A$ as the merged $0\text{ V}$ reference and promoting $g_B$ to a regular KCL node.
   - Immediately before ramping $G_{\text{bridge}}(t)$ up from $G_{\min}$, Island $B$'s reference potential offset is set so the initial voltage drop across the bridge is zero ($\Delta V_{\text{bridge}}(t_0^+) = 0$):
     $$V_{\text{offset}, B} = V_A(u) - V_B(v)$$
   - All node potentials $k \in B$ (including $g_B$, previously $0\text{ V}$) are shifted by $V_{\text{new}}(k) = V_B(k) + V_{\text{offset}, B}$.
   - All `Cshunt` branches belonging to Island $B$ (plus one new `Cshunt` branch from $g_B$ to the merged reference $g_A$) are gauge-rebased to eliminate spurious DC charging pulses:
     $$\Delta V_{\text{shunt}, k}^{\text{new}} = V_{\text{new}}(k), \quad Q_{\text{shunt}, k}^{\text{new}} = C_{\text{shunt}} \cdot V_{\text{new}}(k), \quad I_{\text{shunt}, k}^{\text{new}} = 0$$
   - All physical two-terminal component branch states $(Q_C, \Delta V_C, I_C, \Phi_L, I_L, V_L)$ remain untouched.
3. **Splitting One Island Into Two (`IslandSplitCandidate`):**
   - When a separating wire is removed, graph splitting is deferred while $G_{\text{bridge}}(t)$ decays down toward $G_{\min}$.
   - Once $G_{\text{bridge}}(t) \le G_{\min}$, the graph splits into Island $A$ (reference $g_A$) and new Island $B$ with local reference $g_{\text{new}} \in B$.
   - Every node potential $k \in B$ relative to its new local reference is derived in $O(N)$ time directly from the last converged MNA solution vector $V_{\text{old}}$:
     $$V_{\text{new}}(k) = V_{\text{old}}(k) - V_{\text{old}}(g_{\text{new}})$$
     so even pure resistor-divider midpoints without capacitors remain exact. The old `Cshunt` branch on $g_{\text{new}}$ is removed, while `Cshunt` on active nodes $k \in B \setminus \{g_{\text{new}}\}$ is aligned to $\Delta V_{\text{shunt}, k}^{\text{new}} = V_{\text{new}}(k)$ and $Q_{\text{shunt}, k}^{\text{new}} = C_{\text{shunt}} \cdot V_{\text{new}}(k)$.
4. **`BDF-1` Refresh Micro-Step:**
   - Immediately after any island merge or split graph rewrite, the solver must execute **one Backward Euler (`BDF-1`) micro-step** ($\Delta t_{\text{refresh}} \approx 0.1\ \mu\text{s}$) to refresh all branch derivatives $(I_C, V_L)$ consistently with KCL before returning to `TR-BDF2`.
5. **Multi-Bridge Merges, Live Active-Device Removal, & Patch Re-Entrancy:**
   - **Multi-Bridge Classification:** If a single `TopologyPatch` (e.g., `Undo/Redo` or paste) adds $\ge 2$ parallel bridges joining two separate islands, only the first spanning-tree edge is classified as `InterIslandMerge`; all remaining edges must be classified as `IntraIslandBridge`.
   - **Live Removal of Active/Reactive Devices (`DevicePinDisconnect`):** When a current-carrying or auxiliary-current device (inductor, voltage source, or multi-pin BJT) is removed while simulation runs, its entity remains listed in `removed_device_ids`, and Core **defers final removal** until the series contact conductance of the disconnected lead ramps smoothly to `Gmin` via micro-ramp (or is flushed by a subsequent patch), preventing instantaneous inductive current interruption.
   - **Patch Re-Entrancy:** If a new `TopologyPatch` arrives at Core while a prior `IslandSplitCandidate` or `DevicePinDisconnect` micro-ramp is still active (e.g., during slow time-dilation), Core **must** immediately finish (flush) the pending ramp down to `Gmin` (including island split/device removal plus one `BDF-1` step where required) before applying the new patch.

---

## 2. Charge-/Flux-Conserving MNA Formulation & `TR-BDF2` Integrator

### A. Conservative Differential-Algebraic Equation (DAE) System
For each island with MNA unknown vector $x \in \mathbb{R}^N$ (containing active node potentials $v$, auxiliary branch currents for voltage sources and inductors $i_{\text{aux}}$, and DC motor rotor angular velocity $\omega_{\text{motor}}$), the system is formulated directly in terms of charge, flux, and angular momentum:

$$F_{\text{static}}(x(t)) + \frac{d}{dt} \mathcal{Q}(x(t)) = u_{\text{src}}(t)$$

### B. Two-Stage `TR-BDF2` Scheme With Identical Jacobian Scale Factor
With stage split $\gamma = 2 - \sqrt{2} \approx 0.5857864376269049$, both sub-steps share the exact same Jacobian scale factor:

$$\frac{2}{\gamma} = \frac{2 - \gamma}{1 - \gamma} = 2 + \sqrt{2} \approx 3.414213562373095$$

For timestep $\Delta t = t_{n+1} - t_n$:

1. **Stage 1 — Trapezoidal Sub-Step on $[t_n, t_{n+\gamma}]$ ($t_{n+\gamma} = t_n + \gamma \Delta t$):**
   Capacitive branch current is evaluated from history state $(Q_n, I_{C, n})$:
   $$I_{C, n+\gamma}(V_{n+\gamma}) = \alpha_{\text{int}} \left( Q(V_{n+\gamma}) - Q_n \right) - I_{C, n}, \quad \alpha_{\text{int}} = \frac{2}{\gamma \Delta t} = \frac{2 + \sqrt{2}}{\Delta t}$$
   (Dually for inductors: $V_{L, n+\gamma}(I_{L, n+\gamma}) = \alpha_{\text{int}} \left(\Phi(I_{L, n+\gamma}) - \Phi_n\right) - V_{L, n}$).
   The stage Jacobian contribution is $J = G + \alpha_{\text{int}} C$.

2. **Stage 2 — BDF2 Sub-Step on $[t_n, t_{n+\gamma}, t_{n+1}]$:**
   Capacitive branch current at $t_{n+1}$ is evaluated using the non-uniform 2nd-order BDF derivative operator over $\{0, \gamma, 1\}$:
   $$I_{C, n+1}(V_{n+1}) = \frac{1}{\Delta t} \left( c_1 Q(V_{n+1}) + c_\gamma Q_{n+\gamma} + c_0 Q_n \right)$$
   with exact closed-form coefficients ($c_1 + c_\gamma + c_0 = 0$):
   $$c_1 = \frac{2 - \gamma}{1 - \gamma} = 2 + \sqrt{2}, \quad c_\gamma = -\frac{1}{\gamma(1 - \gamma)} = -\left(2 + \frac{3\sqrt{2}}{2}\right), \quad c_0 = \frac{1 - \gamma}{\gamma} = \frac{\sqrt{2}}{2}$$
   The companion conductance added to the Jacobian is $\frac{c_1}{\Delta t} C(V_{n+1}) = \alpha_{\text{int}} C(V_{n+1})$—identical to Stage 1.
   Once $[t_n, t_{n+1}]$ is accepted, branch states advance to $(Q(V_{n+1}), V_{n+1}, I_{C, n+1}(V_{n+1}))$ and $(\Phi(I_{L, n+1}), I_{L, n+1}, V_{L, n+1}(I_{L, n+1}))$.

### C. Dense Output Polynomial & 3-Point Energy Quadrature
For normalized local time $\theta = \frac{t - t_n}{\Delta t} \in [0, 1]$, any solution variable or branch signal $y(t)$ passing through $(y_n, y_{n+\gamma}, y_{n+1})$ is interpolated in $O(1)$ time as a continuous quadratic:

$$y(\theta) = a_0 + a_1 \theta + a_2 \theta^2$$

$$a_0 = y_n, \quad a_2 = \frac{(1 - \gamma) y_n - y_{n+\gamma} + \gamma y_{n+1}}{\gamma (1 - \gamma)}, \quad a_1 = (y_{n+1} - y_n) - a_2$$

Thermal energy dissipation $\Delta E_{\text{th}} = \int_{t_n}^{t_{n+1}} P(t)\,dt$ and fuse melt integral $\Delta \mathcal{J}_{\text{fuse}} = \int_{t_n}^{t_{n+1}} I(t)^2\,dt$ are computed explicitly outside the Jacobian (staggered operator splitting) using exact degree-2 **3-point quadrature** over $g \in \{P, I^2\}$:

$$\int_{t_n}^{t_{n+1}} g(t)\,dt \approx \Delta t \left( w_0\, g(t_n) + w_\gamma\, g(t_{n+\gamma}) + w_1\, g(t_{n+1}) \right)$$

with exact strictly positive closed-form weights ($w_0 + w_\gamma + w_1 = 1$):

$$w_0 = \frac{3\gamma - 1}{6\gamma} = \frac{4 - \sqrt{2}}{12} \approx 0.2154822031355754$$

$$w_\gamma = \frac{1}{6\gamma(1 - \gamma)} = \frac{4 + 3\sqrt{2}}{12} \approx 0.6868867239266071$$

$$w_1 = \frac{2 - 3\gamma}{6(1 - \gamma)} = \frac{2 - \sqrt{2}}{6} \approx 0.0976310729378175$$

### D. Local Truncation Error (LTE) Estimation & Multi-Physics Step Control
1. **Conservative LTE Estimator:**
   Derivative mismatch across the three internal points yields a 3rd-order LTE estimator that vanishes identically for all polynomials of degree $\le 2$ and reproduces the Bank-Coughran constant $|k_\gamma| = \frac{3\sqrt{2} - 4}{6}$:
   $$\text{LTE}_Q = \frac{\Delta t}{3} \left| (1 - \gamma) I_{C, n} - I_{C, n+\gamma} + \gamma I_{C, n+1} \right|, \quad \text{LTE}_\Phi = \frac{\Delta t}{3} \left| (1 - \gamma) V_{L, n} - V_{L, n+\gamma} + \gamma V_{L, n+1} \right|, \quad \text{LTE}_{L_{\text{mech}}} = \frac{\Delta t}{3} \left| (1 - \gamma) \tau_{\text{net}, n} - \tau_{\text{net}, n+\gamma} + \gamma \tau_{\text{net}, n+1} \right|$$
   $$r_{\text{lte}} = \max_{\text{branch } k} \frac{\text{LTE}_k}{\text{reltol} \cdot \max(|S_{k, n}|, |S_{k, n+1}|) + \max(\text{abstol}_{\text{state}, k},\ \Delta t \cdot \text{abstol}_{\text{rate}, k})}, \quad S_k \in \{Q_k, \Phi_k, L_{\text{mech}, k}\}$$
   with $\text{abstol}_{\text{state}, k} = \text{chgtol}$ ($10^{-14}\text{ C}$) for capacitive charge branches and $0$ otherwise.
   The step is electrically accepted when $r_{\text{lte}} \le 1.0$, predicting:
   $$\Delta t_{\text{lte}} = \Delta t \cdot \text{clamp}\left( 0.9 \cdot r_{\text{lte}}^{-1/3},\ 0.2,\ 3.0 \right)$$

2. **Thermal & Fuse $I^2 t$ Step Acceptance and Prediction:**
   From the candidate step's 3-point quadrature over $[t_n, t_{n+1}]$, let $\Delta T_{\max}$ be the largest component temperature rise and $\Delta \mathcal{J}_f$ be the fuse energy increment against remaining capacity $\mathcal{J}_{\text{rem}, f} = \max(\mathcal{J}_{\text{melt}, f} - \mathcal{J}_f,\ 0.02\,\mathcal{J}_{\text{melt}, f})$:
   - **Mandatory Step Rejection:** Reject the candidate step and retry with a smaller $\Delta t$ if:
     $$\Delta T_{\max} > 5.0\,^\circ\text{C} \quad \text{or} \quad \Delta \mathcal{J}_f > 0.25\, \mathcal{J}_{\text{rem}, f}$$
   - **Next Step Prediction:**
     $$\Delta t_{\text{thermal}} = \Delta t \cdot \frac{2.0\,^\circ\text{C}}{\max(\Delta T_{\max}, 10^{-9})}, \quad \Delta t_{\text{fuse}} = \Delta t \cdot \frac{0.10\, \mathcal{J}_{\text{rem}, f}}{\max(\Delta \mathcal{J}_f, 10^{-18})}$$
     $$\Delta t_{\text{next}} = \text{clamp}\left( \min(\Delta t_{\text{lte}}, \Delta t_{\text{thermal}}, \Delta t_{\text{fuse}}, \Delta t_{\text{breakpoint}}),\ \Delta t_{\min},\ \Delta t_{\max} \right)$$

3. **Default Tolerance & Step-Limit Constants:**

   | Parameter | Default Value | Invariant Note |
   | :--- | :--- | :--- |
   | `reltol` | `1e-3` | Relative tolerance for LTE and Newton |
   | `vntol` | `1e-6` V | Absolute node potential tolerance & `pnjlim` delta limit |
   | `abstol_I` | `1e-11` A | Absolute KCL current residual tolerance for Newton |
   | `abstol_rate_Q` | `1e-10` A | $\ge 10 \times \text{abstol}_I$ so Newton residuals never trigger false LTE rejections |
   | `chgtol` | `1e-14` C | Absolute capacitive charge floor in LTE |
   | `abstol_rate_Phi` | `1e-5` V | $\ge 10 \times \text{vntol}$ for inductor-branch LTE control |
   | `abstol_rate_Lmech` | `1e-6` N$\cdot$m | LTE control for MNA-coupled DC motor angular momentum |
   | `dt_min` | `10` ps ($10^4$ fs) | Threshold to enter Tier-2 recovery (`BDF-1` + `Gmin` stepping) |
   | `dt_max` | `1` ms ($10^{12}$ fs) | Upper timestep cap in steady state |

### E. Bidirectional `pnjlim`, Multivariate Taylor Projection, & 3-Tier Recovery
1. **Bidirectional Junction Step Limiter (`pnjlim`):**
   - *Forward Bias (standard SPICE `DEVpnjlim`):* With $V_{\text{crit}} = N V_T \ln\frac{N V_T}{\sqrt{2} I_S}$, if $\hat{V} > V_{\text{crit}}$ and $|\hat{V} - V_{\text{ref}}| > 2 N V_T$:
     - If $V_{\text{ref}} > 0$:
       $$a = 1 + \frac{\hat{V} - V_{\text{ref}}}{N V_T}, \quad V_{\text{lim}} = \begin{cases} V_{\text{ref}} + N V_T \ln(a) & \text{if } a > 0 \\ V_{\text{crit}} & \text{if } a \le 0 \end{cases}$$
     - If $V_{\text{ref}} \le 0$ (prevents $\sim 0.15\text{ V}$ per-iteration crawling when exiting reverse bias):
       $$V_{\text{lim}} = N V_T \ln\left(\max\left(\frac{\hat{V}}{N V_T},\ 10^{-12}\right)\right)$$
   - *Reverse Breakdown:* For a junction breaking down at $-V_{\text{BV}}$ ($V_{\text{BV}} > 0$) with knee scale $V_{\text{knee}} = 2 V_T$, define $u = -(\hat{V} + V_{\text{BV}})$ and $u_{\text{ref}} = \max(-(V_{\text{ref}} + V_{\text{BV}}),\ 0)$. If $u > 0$ and $u - u_{\text{ref}} > 2 V_{\text{knee}}$:
     $$u_{\text{lim}} = u_{\text{ref}} + V_{\text{knee}} \ln\left(1 + \frac{u - u_{\text{ref}}}{V_{\text{knee}}}\right), \quad V_{\text{lim}} = -V_{\text{BV}} - u_{\text{lim}}$$
2. **Simultaneous Current-Charge Evaluation & Taylor Tangent Projection at $\mathbf{V}_{\text{lim}}$:**
   - For both single-junction (`Dual`, $\hat{V} \to V_{\text{lim}}$) and coupled multi-junction (`Dual2`, $\hat{\mathbf{V}} = (\hat{V}_1, \hat{V}_2)^T \to \mathbf{V}_{\text{lim}} = (V_{1,\text{lim}}, V_{2,\text{lim}})^T$) devices, static current $\mathbf{I}_{\text{st}}(\mathbf{V})$ and charge $\mathbf{Q}(\mathbf{V})$ are evaluated **simultaneously at $\mathbf{V}_{\text{lim}}$** to prevent diffusion-charge exponential overflow at $\hat{\mathbf{V}}$.
   - With total dynamic branch current $\mathbf{f}(\mathbf{V}_{\text{lim}}) = \mathbf{I}_{\text{st}}(\mathbf{V}_{\text{lim}}) + \mathbf{I}_{\text{cap}}(\mathbf{Q}(\mathbf{V}_{\text{lim}}))$ and its local Jacobian $\mathbf{J}_f(\mathbf{V}_{\text{lim}}) = \left.\frac{\partial \mathbf{f}}{\partial \mathbf{V}}\right|_{\mathbf{V}_{\text{lim}}}$, the contribution to the linear system $J \Delta x = -F_{\text{eff}}(\hat{x})$ is projected along the first-order Taylor tangent plane:
     $$\mathbf{f}_{\text{eff}}(\hat{\mathbf{V}}) = \mathbf{f}(\mathbf{V}_{\text{lim}}) + \mathbf{J}_f(\mathbf{V}_{\text{lim}}) \left( \hat{\mathbf{V}} - \mathbf{V}_{\text{lim}} \right)$$
     while updating the next iteration's reference voltage to $\mathbf{V}_{\text{ref}} \leftarrow \mathbf{V}_{\text{lim}}$.
   - **Strict Convergence Criterion:** Newton-Raphson **must reject convergence** while any junction has $\|\hat{\mathbf{V}} - \mathbf{V}_{\text{lim}}\|_\infty > \text{vntol}$ ($10^{-6}\text{ V}$), or node potential update $\|\Delta v\|_\infty > \text{vntol} + \text{reltol}\cdot \|v\|_\infty$, or KCL residual $\|F(\hat{x})\|_\infty > \text{abstol}_I$ ($10^{-11}\text{ A}$) $+ \text{reltol}\cdot I_{\text{scale}}$.
3. **3-Tier Convergence Recovery Ladder:**
   - **Tier 1 (Step Rejection & Damped Newton):** Reject the step, restore branch states $(Q_n, I_{C,n}, \Phi_n, V_{L,n})$, halve twice ($\Delta t \leftarrow 0.25\, \Delta t$), and enable Newton damping $\lambda \in (0.1, 1.0]$. On iterations where `pnjlim` clamps any junction, use $\lambda = 1.0$ (never damp the recovery step from $\hat{\mathbf{V}}$ toward $\mathbf{V}_{\text{lim}}$); apply $\lambda < 1$ only on unclamped iterations.
   - **Tier 2 (`BDF-1` Fallback & Dynamic Branch `Gmin` Stepping):** When $\Delta t$ reaches $\Delta t_{\min}$ ($10\text{ ps}$), switch to `BDF-1` (L-stable, Jacobian factor $\frac{1}{\Delta t}$) for $1\text{--}2$ steps while stepping `active_branch_gmin` upward from $10^{-12}\text{ S}$ to at most $10^{-7}\text{ S}$. Once past the stiff event, step `active_branch_gmin` back down to $10^{-12}\text{ S}$ and refresh branch rates $I_{C, n+1} = \frac{Q_{n+1} - Q_n}{\Delta t}$ before resuming `TR-BDF2`.
   - **Tier 3 (Per-Island Circuit Breaker):** If an island still fails to converge beyond retry limits or watchdog budget, move only that island to `IslandStatus::FaultPaused` with offending-device diagnostics without stalling the UI or other islands.

---

## 3. Semiconductor Models & Coupled Physics

### A. Extended Second-Order Transport Ebers-Moll BJT (`Dual2`)
For polarity $p = +1$ (NPN) and $p = -1$ (PNP):
1. **Internal Nodes & Zero-Resistance Collapsing:**
   - External pins $(B, C, E)$ connect to internal nodes $(B', C', E')$ through ohmic resistors $R_B, R_C, R_E$. Real bench transistors (`2N2222A`, `BC547`, `2N2907A`) set all three strictly positive; if a model sets $R_k = 0$, the netlist compiler automatically collapses internal node $k'$ into external pin $k$.
2. **Thermal Shifts $V_T(T)$ and $I_S(T)$:**
   $$V_T(T) = \frac{k_B T}{q_e}, \quad I_S(T) = I_{S0} \left(\frac{T}{T_{\text{nom}}}\right)^{X_{TI} / N_F} \exp\left[ \frac{q_e E_g}{N_F k_B} \left(\frac{1}{T_{\text{nom}}} - \frac{1}{T}\right) \right]$$
3. **Transport Currents & Reduced Gummel-Poon Base-Charge Factor ($q_b$):**
   Evaluate $V_1 = p(V_{B'} - V_{E'})$ and $V_2 = p(V_{B'} - V_{C'})$ as a `Dual2` pair:
   $$I_F(V_1) = I_S(T)\left[\exp\left(\frac{V_1}{N_F V_T}\right) - 1\right], \quad I_R(V_2) = I_S(T)\left[\exp\left(\frac{V_2}{N_R V_T}\right) - 1\right]$$
   Base-width modulation (Early effect) and the high-level injection square-root argument ($I_{KF}, I_{KR}$) are protected with $C^\infty$-smooth $\text{softplus}(x) = \max(x, 0) + \ln(1 + e^{-|x|})$:
   $$d_{\text{early}} = 1 - \frac{V_2}{V_{AF}} - \frac{V_1}{V_{AR}}, \quad q_1 = \left[ \epsilon_q + \delta_q\,\text{softplus}\left(\frac{d_{\text{early}} - \epsilon_q}{\delta_q}\right) \right]^{-1} \quad (\epsilon_q = 0.1,\ \delta_q = 0.02)$$
   $$q_2 = \frac{I_F(V_1)}{I_{KF}} + \frac{I_R(V_2)}{I_{KR}}, \quad u_{\text{rad}} = \epsilon_r + \delta_r\,\text{softplus}\left(\frac{(1 + 4 q_2) - \epsilon_r}{\delta_r}\right) \quad (\epsilon_r = 10^{-4},\ \delta_r = 10^{-3})$$
   $$q_b(V_1, V_2) = \frac{q_1}{2}\left(1 + \sqrt{u_{\text{rad}}}\right), \quad I_{CT}(V_1, V_2) = \frac{I_F(V_1) - I_R(V_2)}{q_b(V_1, V_2)}$$
   Junction base currents: $I_{BE}(V_1) = \frac{I_F(V_1)}{\beta_F}$ and $I_{BC}(V_2) = \frac{I_R(V_2)}{\beta_R}$.
4. **$C^1$-Continuous Base-Emitter Reverse Breakdown Branch ($BV_{\text{EBO}}$):**
   Connected directly between internal nodes $(B', E')$ with $BV_{\text{EBO}} \in [5.0, 7.5]\text{ V}$, $V_{\text{knee}} = 2 V_T$, and dynamic series breakdown resistance $R_{\text{BV}} \in [5, 25]\ \Omega$:
   $$I_{\text{BV,EBO}}(V_1) = -\frac{V_{\text{knee}}}{R_{\text{BV}}} \text{softplus}\left(\frac{-(V_1 + BV_{\text{EBO}})}{V_{\text{knee}}}\right)$$
5. **$C^2$-Continuous Poon-Gummel Depletion Charge & Coupled Transcapacitance:**
   For each junction $j \in \{BE, BC\}$ with parameters $(C_{J0}, V_J, M, F_C)$ and threshold $V_{\text{th}} = F_C V_J$:
   - For $V \le V_{\text{th}}$:
     $$Q_{\text{dep}}(V) = \frac{C_{J0} V_J}{1 - M}\left[1 - \left(1 - \frac{V}{V_J}\right)^{1 - M}\right]$$
   - For $V > V_{\text{th}}$ (Poon-Gummel polynomial extrapolation, $C^2$-continuous in $Q(V)$ so $C(V) = \frac{dQ}{dV}$ remains $C^1$-continuous and matches SPICE):
     $$Q_{\text{th}} = \frac{C_{J0} V_J}{1 - M}\left[1 - (1 - F_C)^{1 - M}\right], \quad C_{\text{th}} = C_{J0}(1 - F_C)^{-M}, \quad C'_{\text{th}} = \frac{C_{J0} M}{V_J}(1 - F_C)^{-(1 + M)}$$
     $$Q_{\text{dep}}(V) = Q_{\text{th}} + C_{\text{th}}(V - V_{\text{th}}) + \frac{1}{2} C'_{\text{th}}(V - V_{\text{th}})^2$$
   - Total internal junction charges evaluated via `Dual2` (matching SPICE3f5 / `ngspice` `LEVEL=1` Gummel-Poon, where forward diffusion charge is modulated by $q_b$ producing exact cross-transcapacitance $\frac{\partial Q_{B'E'}}{\partial V_{B'C'}}$, while reverse storage charge scales linearly with $\tau_R I_R$):
     $$Q_{B'E'}(V_1, V_2) = \tau_F \frac{I_F(V_1)}{q_b(V_1, V_2)} + Q_{\text{dep}, BE}(V_1), \quad Q_{B'C'}(V_2) = \tau_R I_R(V_2) + Q_{\text{dep}, BC}(V_2)$$
6. **Internal Node KCL Assembly $(B', C', E')$:**
   Net current leaving each intrinsic internal node:
   $$I_{C', \text{int}} = p \left( I_{CT} - I_{BC} - I_{\text{cap}, BC} \right)$$
   $$I_{B', \text{int}} = p \left( I_{BE} + I_{\text{BV,EBO}} + I_{BC} + I_{\text{cap}, BE} + I_{\text{cap}, BC} \right)$$
   $$I_{E', \text{int}} = - \left( I_{C', \text{int}} + I_{B', \text{int}} \right) = p \left( -I_{CT} - I_{BE} - I_{\text{BV,EBO}} - I_{\text{cap}, BE} \right)$$

### B. DC Supplies With ESR, Cold-Start Ramp, & Deterministic Tolerances
1. **Cold-Start Supply Ramp:**
   At simulation start or `Reset Physical State`, all $Q = 0$, $\Phi = 0$, $T = T_{\text{amb}}$, and DC supplies ramp from $0\text{ V}$ to $V_{\text{nom}}$ over $T_{\text{startup}} \in [10, 50]\ \mu\text{s}$ via $V_{\text{src}}(t) = V_{\text{nom}} \cdot \frac{1}{2}\left(1 - \cos\left(\pi \min\left(\frac{t}{T_{\text{startup}}}, 1\right)\right)\right)$ in series with realistic $R_{\text{ESR}}$ ($0.5\text{--}3.0\ \Omega$).
2. **Deterministic Tolerances & Band-Limited Noise:**
   Static component tolerance variations are derived deterministically via `SplitMix64(scene_seed ^ entity_stable_hash)` within component tolerance bands ($\pm 1\%$ or $\pm 5\%$). Thermal noise is modeled as a band-limited Ornstein-Uhlenbeck process ($f_c \le 100\text{ kHz}$) on a fixed time grid so adaptive `TR-BDF2` stepping is never throttled by unbounded high-frequency jitter.

### C. Diodes, Zeners, LEDs, Supporting Parts, DC Motor, Thermal, $I^2 t$ Fuses, & Multimeter
1. **Silicon Diode, Zener Diode, & LED (`Dual`):**
   - Modeled as series ohmic resistance $R_S$ with forward injection current $I_{\text{fwd}}(V) = I_S(T)[\exp(V/(N V_T)) - 1]$, total current $I_D(V) = I_{\text{fwd}}(V) + I_{\text{BV}}(V)$ ($C^1$-continuous `softplus` reverse breakdown at $-BV_R$), and total charge $Q_D(V) = \tau_T I_{\text{fwd}}(V) + Q_{\text{dep}}(V)$ ($C^2$-continuous Poon-Gummel depletion; reverse breakdown current $I_{\text{BV}}$ is intentionally excluded from diffusion storage charge to prevent spurious $\tau_T / R_{\text{BV}}$ capacitance in the Zener region).
   - LED profiles reflect color-specific forward drops ($V_F \in [1.8, 3.3]\text{ V}$, $BV_R \approx 5\text{ V}$) with visual emission intensity:
     $$\text{emission\_intensity} = \text{clamp}\left(\left(\frac{\max(I_{\text{LED}}, 0)}{I_{\text{nom}}}\right)^{0.75},\ 0.0,\ 1.5\right)$$
2. **Potentiometer, Switches, Variable Bench Supply, & Electrolytic Capacitor:**
   - **3-Pin Potentiometer (`Potentiometer3Pin`):** Normalized wiper position is clamped to $\alpha_{\text{eff}} = \text{clamp}(\alpha, 10^{-4}, 1 - 10^{-4})$ with explicit end-resistance floors $R_1 = \max(R_{\text{tot}} \alpha_{\text{eff}},\ 0.05\ \Omega)$ and $R_2 = \max(R_{\text{tot}} (1 - \alpha_{\text{eff}}),\ 0.05\ \Omega)$ to prevent infinite conductance ($R = 0$) at $0\%$ or $100\%$.
   - **Switches (`SwitchTactileSpst` / `SwitchSpdt`):** Toggle events from Channel 5 register a `Breakpoint` and transition contact conductance along a $5\ \mu\text{s}$ raised-cosine micro-ramp with timestep clamping.
   - **Variable Bench Supply (`BenchSupplyVariableDc`):** Modeled over `Dual` with a $C^1$-continuous `softplus` constant-voltage/constant-current (CV/CC) limit at $I_{\text{limit}}$:
     $$V_{\text{out}}(I) = V_{\text{set}} - I R_{\text{ESR}} - R_{\text{cc}} I_{\text{knee}}\,\text{softplus}\left(\frac{I - I_{\text{limit}}}{I_{\text{knee}}}\right), \quad I_{\text{knee}} = 0.02\,I_{\text{limit}},\ R_{\text{cc}} = 10^3\ \Omega$$
   - **Electrolytic Capacitor (`CapacitorElectrolytic`):** Includes series $R_{\text{ESR}}$ and exponential reverse-bias leakage ($V < -0.5\text{ V}$) driving thermal heating and permanent failure.
3. **Brushed DC Motor & Flyback Spike (Coupled Inside MNA):**
   - Models the series branch $(R_{\text{arm}}, L_{\text{arm}}, E_{\text{bemf}} = K_e \omega)$ in parallel with parasitic winding capacitance $C_{\text{par}} \in [20, 50]\text{ pF}$ and a bidirectional $C^1$-continuous `softplus` contact-arcing clamp ($V_{\text{arc}} \in [45, 80]\text{ V}$).
   - Rotor angular velocity $\omega$ is integrated **directly inside the island's MNA matrix** as 1 additional conservative angular-momentum state equation $L_{\text{mech}} = J_{\text{rotor}} \omega$:
     $$\frac{d(J_{\text{rotor}} \omega)}{dt} = K_t I_L - B_{\text{visc}} \omega - \tau_{\text{load}}(\omega)$$
     keeping back-EMF and torque implicitly coupled with zero stagger phase lag.
4. **Unconditionally Stable Implicit Thermal Update, Static Power, & Permanent Damage:**
   - Component temperature evolves using an **unconditionally stable implicit update** (safe when $\Delta t > 2 R_{\text{th}} C_{\text{th}}$, including small-$\tau_{\text{th}}$ fuse filaments):
     $$T_{n+1} = T_{\text{amb}} + \frac{(T_n - T_{\text{amb}}) + \Delta E_{\text{th}} / C_{\text{th}}}{1 + \Delta t / (R_{\text{th}} C_{\text{th}})}$$
   - Thermal energy integral $\Delta E_{\text{th}}$ counts **static/resistive power only** (excluding reactive $V \cdot I_{\text{cap}}$ so junction capacitance charging never produces fake heat). For the internal BJT:
     $$P_{\text{BJT}} = V_1 (I_{BE} + I_{\text{BV,EBO}}) + V_2 I_{BC} + (V_1 - V_2) I_{CT} + I_B^2 R_B + I_C^2 R_C + I_E^2 R_E$$
   - When thermal damage thresholds or fuse melt capacity $\mathcal{J}_{\text{melt}}$ are exceeded (e.g., fast $200\text{ mA}$ fuse with $I^2 t \approx 0.016\ \text{A}^2\text{s}$), component resistance transitions smoothly toward open ($G_{\min}$) or short via a $5\ \mu\text{s}$ raised-cosine curve.
5. **Digital Multimeter With ADC Integration Window:**
   - Displayed multimeter readings are computed from Dense Output quadrature averages across a rolling $T_{\text{ADC}} = 300\text{ ms}$ ($200\text{--}400\text{ ms}$) integration window for steady readouts on pulsed or PWM signals.

---

## 4. 2.5D SDF Canvas Rendering Pipeline & Oscilloscope

### A. Quadratic Bezier Bounding-Strip Extrusion & `wgpu` Depth Guards
1. **Tight Extruded Bounding Strip Without Outer-Arc Clipping:**
   - Each jumper wire curve $B(u) = (1-u)^2 P_0 + 2(1-u)u P_1 + u^2 P_2$, $u \in [0, 1]$, is extruded in the vertex shader into an $M$-segment `TriangleStrip` ($M \in [8, 16]$) joining samples $u_k = \frac{k}{M}$ ($k = 0, \dots, M$) from a single `WireInstanceGpu`.
   - To prevent sharp outer arcs from being clipped by segment chords or miter shrinkage, strip half-width relative to each chord $C_k = B(u_{k+1}) - B(u_k)$ (unit normal $\hat{m}_k$) incorporates the exact quadratic sagitta upper bound $\delta_{\text{sag}}$, extruded along a clamped miter join at interior vertices $k \in \{1, \dots, M-1\}$:
     $$\delta_{\text{sag}} = \frac{\|P_0 - 2 P_1 + P_2\|}{4 M^2}, \quad w_{\text{half}} = r_{\text{wire}} + 2.5\,\text{px}_{\text{world}} + \delta_{\text{sag}}$$
     $$\mathbf{d}_{\text{miter}, k} = w_{\text{half}} \cdot \frac{\hat{m}_{k-1} + \hat{m}_k}{\max\left(1 + \hat{m}_{k-1} \cdot \hat{m}_k,\ 0.5\right)}$$
     preserving the exact perpendicular projection $\mathbf{d}_{\text{miter}, k} \cdot \hat{m}_{k-1} = \mathbf{d}_{\text{miter}, k} \cdot \hat{m}_k = w_{\text{half}}$ with zero trigonometry, plus start ($u = 0$) and end ($u = 1$) caps extended by $r_{\text{wire}} + 2.5\,\text{px}_{\text{world}}$ along the endpoint tangents. When $\|P_1 - P_0\| < 10^{-6}$ or $\|P_2 - P_1\| < 10^{-6}$, the endpoint tangent falls back to $P_2 - P_0$ (and if $\|P_2 - P_0\| < 10^{-6}$, to $(1, 0)$).
   - The Bezier strip pipeline **must** set `cull_mode: None` (sharp inner bends can fold and invert winding order) and depth format `TextureFormat::Depth32Float` (or `TextureFormat::Depth24Plus`).
   - Each wire instance receives a unique NDC depth:
     $$z_{\text{wire}}(\text{rank}) = z_{\text{wire\_base}} - \text{rank} \cdot \Delta z_\epsilon, \quad \Delta z_\epsilon = 2^{-17}$$
2. **Collinear-Safe Analytic Bezier SDF & Three Pipeline Rules:**
   - In both the WGSL fragment shader and CPU `PickPrimitive`, when $\|P_2 - P_0\| < 10^{-6}$ (e.g., drag ghost preview centered on the start hole), distance evaluation falls back to `Circle(P0, r_wire)`. When nearly collinear ($\|P_0 - 2 P_1 + P_2\|^2 \le 10^{-6} \max(\|P_2 - P_0\|^2, 10^{-12})$), it falls back smoothly to `CapsuleSegment(P0, P2)` to avoid division-by-zero (`NaN`); otherwise closest distance $d(p, B)$ is solved analytically via the depressed cubic (Cardano-Vieta).
   - SDF edge opacity and **Assembly Transparency Mode** dimming near cursor $p_{\text{cursor}}$ are computed as:
     $$\alpha_{\text{edge}} = \text{clamp}\left(0.5 - \frac{d(p, B) - r_{\text{wire}}}{\text{world\_units\_per\_pixel}},\ 0.0,\ 1.0\right)$$
     $$\alpha_{\text{xray}} = \text{mix}\left(\alpha_{\min},\ 1.0,\ \text{smoothstep}\left(0.35 R_{\text{xray}},\ R_{\text{xray}},\ \|p - p_{\text{cursor}}\|\right)\right), \quad \alpha_{\text{final}} = \alpha_{\text{base}} \cdot \alpha_{\text{edge}} \cdot \alpha_{\text{xray}}$$
   - When $\alpha_{\text{final}} == 0.0$, the fragment shader **must** call `discard`.
   - Combined with back-to-front draw ordering ($z$ decreasing toward the camera), `DepthCompare::Less`, and `depth_write_enabled = true`, overlapping pixels across segments of the same wire (identical $z$) are rejected automatically with zero double-blending, while wires above it (smaller $z$) pass depth testing and blend cleanly.

### B. Per-Pixel Min-Max Decimation Oscilloscope & 2:1 Local Compaction
1. **Hierarchical $2:1$ Compaction in `LocalCompactionRing`:**
   When the SPSC queue is full and Core's local ring hits capacity `CAP`, consecutive pairs are indexed circularly via `i0 = (head + 2*k) % CAP` and `i1 = (head + 2*k + 1) % CAP` for $k = 0 \dots \frac{\text{CAP}}{2} - 1$, compacted into `buf[k]`, then `head = 0` and `len = CAP / 2`:
   $$t_{\text{end}} = b_{i_1}.t_{\text{start}} + b_{i_1}.\Delta t_{\text{span}}, \quad b'_k = \left( t_{\text{start}} = b_{i_0}.t_{\text{start}},\ \Delta t_{\text{span}} = t_{\text{end}} - b_{i_0}.t_{\text{start}},\ \min(b_{i_0}.v_{\min}, b_{i_1}.v_{\min}),\ \max(b_{i_0}.v_{\max}, b_{i_1}.v_{\max}) \right)$$
   while doubling `current_bucket_span_target_fs *= 2`. Computing `t_end - b_{i_0}.t_start` preserves exact duration even across probe gaps. Any `TopologyEpoch` change clears the ring immediately; during normal operation, once Host recovers and the ring drains fully into SPSC, `current_bucket_span_target_fs` resets to `base_bucket_span_fs`.
2. **Screen Pixel Column Mapping:**
   For display window $[T_{\text{left}}, T_{\text{right}}]$ spanning $W_{\text{px}} \ge 1$ pixels ($\Delta T_{\text{px}} = \frac{T_{\text{right}} - T_{\text{left}}}{W_{\text{px}}}$), buckets $[t_s, t_e]$ ($t_e = t_s + \Delta t_{\text{span}}$) completely outside $[T_{\text{left}}, T_{\text{right}}]$ (`t_e <= T_left || t_s >= T_right`) are skipped first. Remaining buckets are strictly clamped into valid column indices $[0, W_{\text{px}} - 1]$:
   $$x_0 = \text{clamp}\left(\left\lfloor \frac{\max(t_s, T_{\text{left}}) - T_{\text{left}}}{\Delta T_{\text{px}}} \right\rfloor,\ 0,\ W_{\text{px}} - 1\right), \quad x_1 = \text{clamp}\left(\left\lfloor \frac{\min(t_e, T_{\text{right}}) - T_{\text{left}}}{\Delta T_{\text{px}}} \right\rfloor,\ 0,\ W_{\text{px}} - 1\right)$$
   updating the vertical envelope `(col_min[x], col_max[x])` for each $x \in [x_0, x_1]$, eliminating drawing gaps, out-of-bounds indices when $t_e = T_{\text{right}}$, and last-sample duration ambiguity when paused.

---

## 5. Mixed-Signal Expansion Hooks & `ngspice` Oracle Verification Protocol

### A. Post-MVP Hooks on `MnaIsland`
Without adding speculative MVP abstractions, `MnaIsland` exposes two primitives actively used in the MVP that directly support future MCU co-simulation:
1. A pre-allocated `BreakpointQueue` that clamps $\Delta t_{\text{breakpoint}}$ at power-on ramp and hot-plug micro-ramp endpoints (and future digital/PWM MCU pin transitions).
2. An $O(1)$ `eval_dense_output(var_idx, t_query_fs) -> f64` evaluator over the quadratic interpolant on $[t_n, t_{n+1}]$ (used by the MVP multimeter ADC integrator and future ADC sampling / comparator interrupt root-finding).

### B. Equivalent Internal-Node Subcircuit for `ngspice` Oracle Verification
Inside `cargo test`, the `ngspice` reference netlist generator wraps each BJT in a `.subckt` that exposes identical internal nodes to `core-mna`:
1. The intrinsic model zeroes out terminal resistances: `.model Q_INT NPN (LEVEL=1 IS=... BF=... BR=... NF=... NR=... VAF=... VAR=... IKF=... IKR=... ISE=0 ISC=0 RB=0 RC=0 RE=0 CJE=... VJE=... MJE=... FC=... CJC=... VJC=... MJC=... TF=... TR=...)`.
2. Explicit ohmic resistors `R_B B B_INT`, `R_C C C_INT`, and `R_E E E_INT` are placed inside the `.subckt`.
3. A behavioral source `B_BVEBO B_INT E_INT I = ...` implementing the identical `softplus` $BV_{\text{EBO}}$ equation connects directly across `(B_INT, E_INT)`.
4. Transient analysis runs with `.tran ... UIC` from zero initial conditions using the exact same raised-cosine power-on ramp DC supply.

### Automated Pass Thresholds (`cargo test`):
- RC/RL transients & nonlinear capacitor charge conservation under randomized $\Delta t$: relative waveform error $\le 0.1\%$ and cumulative charge drift $\le 10^{-13}\text{ C}$.
- Diode rectifier & Zener regulator: peak and ripple voltage error $\le 0.5\%$.
- BJT astable multivibrator at $5\text{ V}$ and $9\text{ V}$ (exercising $BV_{\text{EBO}}$ breakdown): steady-state oscillation frequency error $\le 1.5\%$ and $V_{CE(\text{sat})}$ error $\le 15\text{ mV}$.
- $I^2 t$ fuse blow test under ESR-limited DC short-circuit: blow time $t_{\text{blow}}$ error vs. analytical energy integral $\le 0.5\%$.
