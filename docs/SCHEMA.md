# SCHEMA.md — Data Schemas, Memory Layouts, & Cross-Thread Contracts

This document defines the core data structures, `#[repr(C)]` memory layouts, 5-channel lock-free message formats between **Host** and **Core**, separation of `BlueprintState` from `PhysicsRuntimeState`, and the `.bbsim` scene file schema.

---

## 1. Generational Identity, Topology Epoch, & 830-Hole Board Geometry

~~~rust
/// SlotMap-based entity identity (8 bytes) to prevent cross-thread ABA bugs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GenEntityId {
    pub index: u32,
    pub generation: u32,
}

/// Identifies a specific subpart on an entity (0 = main body, 1..=N = pin 1..N).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SubPartId(pub u16);

/// Composite 64-bit identity for fast CPU hit-testing and GPU object highlighting.
/// Bits [63..32]: entity index (u32), Bits [31..16]: generation_low16 (u16), Bits [15..0]: sub_part_id (u16).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickId(pub u64);

impl PickId {
    #[inline]
    pub const fn pack(entity: GenEntityId, sub_part: SubPartId) -> Self {
        let hi = (entity.index as u64) << 32;
        let mid = ((entity.generation & 0xFFFF) as u64) << 16;
        let lo = sub_part.0 as u64;
        Self(hi | mid | lo)
    }

    #[inline]
    pub const fn to_u32_pair(self) -> [u32; 2] {
        [self.0 as u32, (self.0 >> 32) as u32]
    }
}

/// Monotonic topology version counter incremented whenever Host publishes a new TopologyPatch.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct TopologyEpoch(pub u64);

/// Numeric component parameter ID for the Inspector schema and AtomicU64 slot table.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ParamId(pub u16);

/// Physical netlist node identity that remains STABLE across `TopologyPatch` deltas (no renumbering).
/// - `0..126`   : 126 breadboard terminal strips (col * 2 + half_row).
/// - `126..134` : 8 MB-102 power rail half-segments (4 rails x left/right). **Host** canonicalizes
///                power rails during spatial-to-netlist compilation: when `split_power_rails_mid == false`,
///                both halves map to `126..130`; when `true`, each uses `126..134`.
/// - `>= 134`   : persistent nodes for floating pins or virtual instrument/internal nodes.
/// Core receives only final canonical `NetId` values (without inspecting physical board geometry)
/// and maps active `NetId` values to dense local matrix rows `0..N` inside each `MnaIsland`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct NetId(pub u32);

/// Physical hole coordinate on an 830-hole breadboard (MB-102 physical standard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum HoleCoord {
    /// Terminal strip area: `col` 0..63 (physical columns 1..=63), `row` 0..5 (A..=E) or 5..10 (F..=J).
    /// Total = 63 columns x 10 rows = 630 holes (126 terminal strips @ 5 holes each).
    TerminalStrip { col: u8, row: u8 },
    /// Power rail area: `rail_band` 0 (Top +), 1 (Top -), 2 (Bottom +), 3 (Bottom -);
    /// `hole_idx` 0..50 (10 groups @ 5 holes per rail row; 4 x 50 = 200 rail holes).
    /// The mid-board split between `hole_idx` 24 and 25 aligns physically between terminal columns 30 and 31.
    PowerRail { rail_band: u8, hole_idx: u8 },
}

/// Physical configuration parameters for the 830-hole breadboard.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct BreadboardConfig {
    /// When `true`, all four power rails (+/-) split at the center of the board (between `hole_idx` 0..25
    /// and 25..50, aligned between columns 30 and 31 like the MB-102 variant), forming 8 rail segments.
    pub split_power_rails_mid: bool,
    /// Spring-clip contact resistance per hole (default: 0.08 Ohm, range 0.05..0.10 Ohm).
    pub contact_resistance_ohm: f64,
    /// Parasitic capacitance between physically adjacent active terminal strips (default: 3.5e-12 F).
    pub adjacent_strip_cap_f: f64,
}
~~~

---

## 2. `BlueprintState` (Host-Owned) & Scene File Schema (`.bbsim`)

`BlueprintState` is managed entirely on the main thread (Host) so component dragging, pin-insertion ghost previews, single-pin-per-hole validation, and `Undo/Redo` always respond at $60\text{--}144\text{ Hz}$ regardless of Core solver load.

~~~rust
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SceneFileV1 {
    pub format_magic: [u8; 6], // *b"BBSIM1"
    pub schema_version: u16,   // 1
    pub title: String,
    pub author_notes: String,
    /// Deterministic 64-bit seed used to derive static per-component tolerance variations.
    pub scene_seed: u64,
    pub board: BreadboardConfig,
    pub components: Vec<PlacedComponent>,
    pub wires: Vec<PlacedJumperWire>,
    pub instruments: InstrumentRigState,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlacedComponent {
    pub id: GenEntityId,
    pub kind: ComponentKind,
    /// Body anchor position on the canvas (world millimeters) and orientation angle (radians).
    pub body_pos_mm: [f32; 2],
    pub rotation_rad: f32,
    /// Mapping of each component lead to a breadboard hole (`None` when the lead is uninserted).
    /// Board rule: each `HoleCoord` may hold at most one component lead or wire end.
    pub pin_placements: Vec<Option<HoleCoord>>,
    /// Nominal user-edited parameter values.
    pub params: Vec<(ParamId, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ComponentKind {
    ResistorCarbon,
    Potentiometer3Pin,
    CapacitorCeramic,
    CapacitorElectrolytic,
    InductorAxial,
    FuseGlass,
    SwitchTactileSpst,
    SwitchSpdt,
    BatteryDcWithEsr,      // e.g., 4xAA 6 V or 9 V block battery with realistic ESR
    BenchSupplyVariableDc,
    DiodeSilicon,          // e.g., 1N4148, 1N4007
    DiodeZener,
    LedIndicator,          // Red, Green, Blue, Yellow, White
    BjtNpn,                // e.g., 2N2222A (E-B-C pinout), BC547 (C-B-E pinout)
    BjtPnp,                // e.g., 2N2907A, BC557
    DcMotorBrushed,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlacedJumperWire {
    pub id: GenEntityId,
    pub start_hole: HoleCoord,
    pub end_hole: HoleCoord,
    pub color_rgba: [u8; 4],
    /// Bezier curve bend offset (mm) so the wire automatically arcs clear of underlying hole rows.
    pub arc_bend_offset_mm: f32,
    /// Placement stacking order used to assign a unique `z` depth value.
    pub z_order: u16,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InstrumentRigState {
    pub multimeter: MultimeterBlueprint,
    pub osc_probes: Vec<OscilloscopeProbePlacement>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MultimeterDialMode {
    Off,
    DcVoltage,             // Input impedance 10 MOhm // 15 pF
    AcVoltageRms,          // Input impedance 10 MOhm // 15 pF
    ResistanceOhm,         // Limited internal test source with external voltage protection
    DcCurrent200mAFused,   // mA terminal: 1.0 Ohm shunt + internal I^2*t 200 mA fuse
    DcCurrent10AUnfused,   // 10 A terminal: 0.01 Ohm shunt without fuse
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultimeterBlueprint {
    pub mode: MultimeterDialMode,
    pub probe_red: Option<HoleCoord>,
    pub probe_com: Option<HoleCoord>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OscilloscopeProbePlacement {
    pub channel_id: u8, // 0..4 (CH1..CH4)
    pub signal_tip: Option<HoleCoord>,
    pub ground_clip: Option<HoleCoord>,
}
~~~

### Serialization & Lightweight Scene Sharing
- Scene files are stored locally or shared over HTTP URLs in compact **RON** text or binary **MessagePack** format with the `.bbsim` extension (typical size $2\text{--}12\text{ KB}$).
- `.bbsim` files store only `SceneFileV1` (`BlueprintState`) with no internal transient vectors, guaranteeing deterministic reproduction from Cold-Start.

---

## 3. 5-Channel Lock-Free Communication Contract (Host $\leftrightarrow$ Core)

### Channel 1: Discrete Command & Topology Patch Queue (Host $\to$ Core, SPSC `rtrb`)

~~~rust
#[derive(Clone, Debug)]
pub enum HostCommand {
    /// Applies a circuit assembly delta (triggers hot-plugging micro-ramp & epoch update).
    ApplyTopologyPatch {
        new_epoch: TopologyEpoch,
        patch: CompiledTopologyPatch,
    },
    /// Pauses or resumes simulation.
    SetPaused(bool),
    /// Sets target simulation time scale ratio (1.0 = real-time, < 1.0 = slow motion).
    SetTargetTimeScale(f64),
    /// One-click Reset Physical State: restores Q=0, Phi=0, T=T_amb, repairs all damaged
    /// components/fuses, and restarts the power-on supply ramp without modifying the assembly.
    ResetPhysicalCondition,
    /// Replaces the multimeter's internal 200 mA fuse without resetting the main circuit.
    ReplaceMultimeterFuse,
    /// Shuts down the worker thread cleanly on application exit.
    Shutdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotPlugKind {
    /// Connecting/disconnecting a branch within a single already-connected island.
    IntraIslandBridge,
    /// Merging two separate islands into one (triggers Cshunt gauge-rebase + 1 BDF-1 step).
    InterIslandMerge { absorbed_old_ground_net: NetId },
    /// Disconnecting an island-splitting branch (micro-ramp decay to Gmin -> O(N) split + 1 BDF-1 step).
    IslandSplitCandidate { new_subisland_ground_net: NetId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotPlugTarget {
    /// Two-terminal wire/contact bridge between two stable nodes.
    WireBridge { node_a: NetId, node_b: NetId },
    /// Live unplugging of one pin on an active/reactive/multi-pin component: series pin contact
    /// conductance ramps smoothly down to `Gmin` before final device/pin removal from the island
    /// (for this variant, `bridge_id == device_id`).
    DevicePinDisconnect {
        device_id: GenEntityId,
        pin_index: u8,
        node: NetId,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct HotPlugTransition {
    pub bridge_id: GenEntityId,
    pub kind: HotPlugKind,
    pub target: HotPlugTarget,
    pub start_conductance_s: f64,
    pub target_conductance_s: f64,
    pub ramp_duration_fs: u64, // 1_000_000_000 .. 10_000_000_000 fs (1..10 microseconds)
}

/// Output of spatial-to-netlist compilation after pre-topology instrument injection & active node pruning.
/// Ordering invariants:
/// 1. When a single patch adds >= 2 parallel bridges connecting two separate islands,
///    only the first spanning-tree edge is labeled `InterIslandMerge`; all remaining edges must be `IntraIslandBridge`.
/// 2. When a new patch arrives at Core while a previous `IslandSplitCandidate` or `DevicePinDisconnect`
///    transition is still active, Core must finish (flush) the pending ramp first.
/// 3. Devices undergoing `DevicePinDisconnect` remain listed in `removed_device_ids`, and Core must
///    defer final removal of any referenced `device_id` until its ramp reaches `Gmin` or is flushed
///    by a subsequent patch.
#[derive(Clone, Debug)]
pub struct CompiledTopologyPatch {
    pub upserted_devices: Vec<NetlistDeviceDescriptor>,
    pub removed_device_ids: Vec<GenEntityId>,
    pub ramp_transitions: Vec<HotPlugTransition>,
    pub probe_bindings: Vec<ProbeNodeBinding>,
}

#[derive(Clone, Debug)]
pub struct NetlistDeviceDescriptor {
    pub id: GenEntityId,
    pub kind: ComponentKind,
    /// Stable netlist node IDs (`NetId`) for each component terminal; immune to delta renumbering.
    pub terminal_nets: smallvec::SmallVec<[NetId; 4]>,
    /// Hole contact resistance folded directly in series with each terminal.
    pub series_contact_r_ohm: smallvec::SmallVec<[f64; 4]>,
    /// Component parameters already scaled by deterministic tolerance variation from `scene_seed`.
    pub effective_params: smallvec::SmallVec<[(ParamId, f64); 8]>,
    /// Optional: slot index in the Channel 2 AtomicU64 table (MVP: max 1 continuous slider per component).
    pub continuous_slot_idx: Option<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeNodeBinding {
    pub channel_id: u8,
    pub pos_net: Option<NetId>,
    pub ref_net: Option<NetId>,
}
~~~

### Channel 2: Continuous Parameter Atomic Slot Table (Host $\to$ Core, Cache-Aligned `AtomicU64`)

> **Mandatory Ordering & Slot Reuse Invariants:**
> - Before pushing `ApplyTopologyPatch` into the Channel 1 SPSC queue, Host **must** write the initial continuous parameter value via `slots[idx].store_f64(initial_val)` (the `Release` ordering of the Channel 1 SPSC push establishes happens-before so Core never observes zero or stale values).
> - During MVP, each component owns at most one continuous slider (`continuous_slot_idx: Option<u16>`). Freed slots are recycled in delayed round-robin fashion only after the `TopologyEpoch` removing that component has passed.

~~~rust
use std::sync::atomic::{AtomicU64, Ordering};

/// Latest-value-wins continuous parameter slot padded to a full 64-byte cache line
/// to eliminate false sharing at 500..1000 Hz mouse polling rates.
#[repr(C, align(64))]
pub struct ContinuousParamSlot {
    pub bits: AtomicU64,
    _pad: [u8; 56],
}

const _: () = assert!(std::mem::size_of::<ContinuousParamSlot>() == 64);

impl ContinuousParamSlot {
    #[inline]
    pub fn store_f64(&self, val: f64) {
        self.bits.store(val.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn load_f64(&self) -> f64 {
        f64::from_bits(self.bits.load(Ordering::Relaxed))
    }
}

/// First-order low-pass filter state on Core (tau ~ 1..2 ms) to suppress step discontinuities.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmoothedParamState {
    pub slot_index: u16,
    pub _pad: [u16; 3],
    pub current_filtered: f64,
    pub tau_sec: f64,
}
~~~

### Channel 3: Dynamic Visual Triple Buffer (Core $\to$ Host, `#[repr(C)]` GPU-Upload Ready)

~~~rust
#[derive(Clone, Debug)]
pub struct VisualSnapshotBuffer {
    pub epoch: TopologyEpoch,
    pub sim_time_fs: u128,
    /// Actual simulation-to-wall-clock speed ratio (1.0 = real-time; < 1.0 = time-dilation active).
    pub effective_time_dilation: f32,
    pub multimeter_reading: MultimeterDisplaySnapshot,
    pub island_diagnostics: Vec<IslandHealthReport>,
    /// Flat per-component slice ready to upload directly to a wgpu buffer without transformation.
    pub device_visuals: Vec<DeviceVisualGpuInstance>,
}

/// 32-byte struct aligned to 16-byte WGSL rules for simulated per-component visual attributes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeviceVisualGpuInstance {
    pub entity_index: u32,
    /// Current component body temperature in degrees Celsius.
    pub temp_celsius: f32,
    /// Normalized LED luminous emission intensity [0.0 .. 1.0+].
    pub emission_intensity: f32,
    /// DC motor mechanical rotor angle in radians [0 .. 2*PI).
    pub rotor_angle_rad: f32,
    /// Thermal stress ratio or fuse I^2*t melt fraction [0.0 .. 1.0].
    pub stress_ratio: f32,
    /// Damage bitmask: 0=Normal, 1=BurnedOpen, 2=MeltedShort, 4=FuseBlown, 8=ReverseBreakdownActive.
    pub damage_flags: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<DeviceVisualGpuInstance>() == 32);

#[derive(Clone, Copy, Debug, Default)]
pub struct MultimeterDisplaySnapshot {
    pub displayed_value: f64,
    pub is_overrange_ol: bool,
    pub fuse_200ma_blown: bool,
}

#[derive(Clone, Debug)]
pub struct IslandHealthReport {
    pub island_id: u16,
    pub status: IslandStatus,
    pub matrix_dim: u16,
    pub last_dt_fs: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandStatus {
    RunningNominal,
    RecoveryDampedOrBdf1,
    FaultPaused { offending_device: Option<GenEntityId>, code: FaultCode },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultCode {
    NewtonDivergenceAtMinDt,
    SingularJacobianMatrix,
    WatchdogBudgetExhausted,
}
~~~

### Channel 4: Oscilloscope Telemetry Stream & Local Compaction Buffer (Core $\to$ Host)

~~~rust
/// Pre-aggregated sample bucket with explicit duration span (exact 32 bytes, #[repr(C)]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySpanBucket {
    /// Bucket start timestamp in femtoseconds.
    pub t_start_fs: u128,
    /// Bucket duration span in femtoseconds (doubles on every 2:1 hierarchical compaction).
    pub dt_span_fs: u64,
    /// Signal min/max envelope over [t_start_fs, t_start_fs + dt_span_fs].
    pub min_val: f32,
    pub max_val: f32,
}

const _: () = assert!(std::mem::size_of::<TelemetrySpanBucket>() == 32);

/// Telemetry packet transferred across SPSC `rtrb` (exact 48 bytes, zero implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TelemetryPacket {
    pub epoch: TopologyEpoch,
    pub channel_id: u8,
    pub _pad: [u8; 7],
    pub bucket: TelemetrySpanBucket,
}

const _: () = assert!(std::mem::size_of::<TelemetryPacket>() == 48);

/// Thread-local staging ring owned exclusively by Core (`CAP` even power of two, e.g., 4096).
/// Heap-allocated once per oscilloscope channel (`[Box<LocalCompactionRing<4096>>; 4]`) to stay safe
/// from Windows stack limits, absorbing samples when SPSC fills during OS modal loops without
/// touching the Host consumer pointer.
pub struct LocalCompactionRing<const CAP: usize> {
    pub buf: [TelemetrySpanBucket; CAP],
    pub head: usize,
    pub len: usize,
    /// Epoch currently buffered; any `TopologyEpoch` change immediately clears stale buckets.
    pub active_epoch: TopologyEpoch,
    /// Target base bucket width during normal streaming (e.g., 1_000_000_000 fs = 1 microsecond).
    pub base_bucket_span_fs: u64,
    /// Current target bucket width; doubled (*= 2) on each 2:1 compaction and restored to
    /// `base_bucket_span_fs` once the local ring drains completely into the SPSC queue.
    pub current_bucket_span_target_fs: u64,
}
~~~

### Channel 5: Static Schema & Inspector Discrete Parameter Updates (Host $\leftrightarrow$ Core, Paired SPSC `rtrb`)

- **`ComponentParamSchema`** has type `&'static [ParamFieldSpec]` declared statically in `sim-protocol` (no runtime registration IPC required at startup).
- **Runtime transport:** A pair of lock-free SPSC `rtrb` ring buffers with modest capacity (e.g., 256 entries):
  - **Host $\to$ Core (`DiscreteParamUpdate`):** Carries discrete inspector edits as well as switch state toggles (`SwitchTactileSpst` / `SwitchSpdt`, which schedule a breakpoint and a $5\ \mu\text{s}$ conductance micro-ramp).
  - **Core $\to$ Host (`DiscreteParamReadback`):** Reports the latest effective parameter value (including clamping or post-tolerance values) to keep the inspector panel synchronized.

~~~rust
#[derive(Clone, Debug)]
pub struct ComponentParamSchema {
    pub kind: ComponentKind,
    pub fields: &'static [ParamFieldSpec],
}

#[derive(Clone, Copy, Debug)]
pub struct ParamFieldSpec {
    pub param_id: ParamId,
    pub name: &'static str,
    pub unit: &'static str,
    pub min_val: f64,
    pub max_val: f64,
    pub default_val: f64,
    pub is_continuous_slider: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DiscreteParamUpdate {
    pub epoch: TopologyEpoch,
    pub entity_id: GenEntityId,
    pub param_id: ParamId,
    pub _pad: [u8; 6],
    pub value: f64,
}

const _: () = assert!(std::mem::size_of::<DiscreteParamUpdate>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DiscreteParamReadback {
    pub epoch: TopologyEpoch,
    pub entity_id: GenEntityId,
    pub param_id: ParamId,
    pub _pad: [u8; 6],
    pub value: f64,
}

const _: () = assert!(std::mem::size_of::<DiscreteParamReadback>() == 32);
~~~

---

## 4. `PhysicsRuntimeState`, Stack Auto-Diff, & Core MNA Island Workspace

### A. Stack Auto-Diff Types (`Dual` & `Dual2`)

~~~rust
/// Single-direction stack Auto-Diff value (16 bytes) for two-terminal nonlinear branches.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dual {
    pub val: f64,
    pub d_v: f64,
}

const _: () = assert!(std::mem::size_of::<Dual>() == 16);

/// Two-direction stack Auto-Diff value (24 bytes) for coupled multi-junction devices (BJT: V_B'E', V_B'C').
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dual2 {
    pub val: f64,
    pub d_v1: f64,
    pub d_v2: f64,
}

const _: () = assert!(std::mem::size_of::<Dual2>() == 24);
~~~

### B. Gauge-Invariant Branch States

~~~rust
/// Stored energy and derivative history for a two-terminal capacitor branch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CapacitorBranchState {
    pub q: f64,   // Stored charge Q_n (Coulombs)
    pub dv: f64,  // Terminal voltage difference dV_n = V_pos - V_neg (Volts)
    pub i_c: f64, // Branch current derivative history I_{C,n} = dQ/dt (Amps) for TR-BDF2 trapezoidal stage
}

/// Stored energy and derivative history for a two-terminal inductor branch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct InductorBranchState {
    pub phi: f64, // Stored magnetic flux Phi_n (Webers)
    pub i_l: f64, // Branch current I_{L,n} (Amps)
    pub v_l: f64, // Branch voltage derivative history V_{L,n} = dPhi/dt (Volts) for TR-BDF2 trapezoidal stage
}

/// Internal junction state for the Extended Second-Order Transport Ebers-Moll BJT.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BjtRuntimeState {
    pub junc_be: CapacitorBranchState, // Total charge (diffusion + depletion) & capacitive current B'-E'
    pub junc_bc: CapacitorBranchState, // Total charge (diffusion + depletion) & capacitive current B'-C'
    pub pnjlim_v_be_ref: f64,
    pub pnjlim_v_bc_ref: f64,
}

/// Thermal state, fuse I^2*t melt integral, and smooth permanent failure transition progress.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ThermalAndDamageState {
    pub temp_kelvin: f64,
    pub accumulated_i2t: f64,
    pub failure_mode: FailureMode,
    /// Post-failure conductance transition progress [0.0 .. 1.0] across the micro-transition duration.
    pub failure_ramp_progress: f64,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureMode {
    Intact,
    TransitioningOpen,
    TransitioningShort,
    PermanentOpen,
    PermanentShort,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DcMotorRuntimeState {
    pub winding_inductor: InductorBranchState,
    pub parasitic_cap: CapacitorBranchState,
    pub omega_rad_s: f64,
    /// Stored angular momentum L_mech = J_rotor * omega (kg*m^2/s) in the MNA system.
    pub l_mech: f64,
    /// Net torque derivative history tau_net = dL_mech/dt (N*m) for the TR-BDF2 trapezoidal stage.
    pub net_torque_nm: f64,
    pub rotor_angle_rad: f64,
}
~~~

### C. Independent MNA Island Instance (`MnaIsland`)

~~~rust
pub const MAX_STATIC_MNA_DIM: usize = 24;

pub enum HybridLinearWorkspace {
    /// Zero-heap-allocation fast path for circuit islands with N <= 24.
    StaticDense {
        dim: usize,
        lu_buf: [f64; MAX_STATIC_MNA_DIM * MAX_STATIC_MNA_DIM],
        rhs_buf: [f64; MAX_STATIC_MNA_DIM],
        pivots: [usize; MAX_STATIC_MNA_DIM],
    },
    /// Sequential `faer` (0.21+, `default-features = false`, `Par::Seq`) fallback
    /// backed by a pre-allocated `dyn_stack::MemBuffer` for islands with N >= 25.
    FaerPreallocated {
        dim: usize,
        mat: faer::Mat<f64>,
        rhs: faer::Col<f64>,
        perm_fwd: Vec<usize>,
        perm_inv: Vec<usize>,
        mem_buffer: faer::dyn_stack::MemBuffer,
    },
}

pub struct MnaIsland {
    pub island_id: u16,
    pub status: IslandStatus,
    /// Stable netlist node (`NetId`) automatically chosen as the island's local 0 V reference.
    pub local_ground_net: NetId,
    pub island_time_fs: u128,
    pub current_dt_fs: u64,
    /// Forces exactly one BDF-1 refresh micro-step immediately after an island merge or split.
    pub force_single_bdf1_refresh: bool,
    /// Active branch regularization conductance (nominal 1e-12 S; stepped up to 1e-7 S only in Tier 2).
    pub active_branch_gmin: f64,
    /// Baseline Cshunt capacitance states from each active island node to `local_ground_net`.
    pub cshunt_states: Vec<CapacitorBranchState>,
    /// Converged MNA solution vectors at the three internal stage times for Dense Output & O(N) split reconstruction.
    pub sol_n: Vec<f64>,
    pub sol_gamma: Vec<f64>,
    pub sol_np1: Vec<f64>,
    pub linear_workspace: HybridLinearWorkspace,
}
~~~

---

## 5. CPU SDF Hit-Testing (`PickPrimitive`) & GPU Buffers (`wgpu`)

~~~rust
pub mod pick_flags {
    pub const HOVERABLE: u16       = 1 << 0;
    pub const DRAGGABLE: u16       = 1 << 1;
    pub const SNAP_TARGET: u16     = 1 << 2;
    pub const HIGHLIGHT_GROUP: u16 = 1 << 3;
}

/// Explicitly `u32`-tagged 2D SDF shape (32 bytes) so PickPrimitive fits in exactly 64 bytes.
#[repr(C, u32)]
#[derive(Clone, Copy, Debug)]
pub enum SdfShape2D {
    Circle {
        center: [f32; 2],
        radius: f32,
    },
    OrientedBox {
        center: [f32; 2],
        half_extents: [f32; 2],
        cos_rot: f32,
        sin_rot: f32,
        corner_radius: f32,
    },
    CapsuleSegment {
        a: [f32; 2],
        b: [f32; 2],
        radius: f32,
    },
    QuadraticBezierWire {
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        radius: f32,
    },
}

const _: () = assert!(std::mem::size_of::<SdfShape2D>() == 32);

/// Flat CPU interaction primitive (exact 64 bytes = 1 CPU cache line) for microsecond hit-testing.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct PickPrimitive {
    pub pick_id: PickId,     // 8 bytes (offset 0..8)
    pub group_id: u32,       // 4 bytes (offset 8..12)
    pub layer_z: u16,        // 2 bytes (offset 12..14)
    pub flags: u16,          // 2 bytes (offset 14..16)
    pub aabb_min: [f32; 2],  // 8 bytes (offset 16..24)
    pub aabb_max: [f32; 2],  // 8 bytes (offset 24..32)
    pub shape: SdfShape2D,   // 32 bytes (offset 32..64)
}

const _: () = assert!(std::mem::size_of::<PickPrimitive>() == 64);

/// Per-hole breadboard GPU instance data (exact 32 bytes, 16-byte WGSL aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoardHoleInstanceGpu {
    pub pos_mm: [f32; 2], // offset 0..8
    pub radius_mm: f32,   // offset 8..12
    pub z_depth: f32,     // offset 12..16
    pub group_id: u32,    // offset 16..20
    pub pick_id_lo: u32,  // offset 20..24
    pub pick_id_hi: u32,  // offset 24..28
    /// Bitmask: bit0=occupied, bit1=power_plus, bit2=power_minus, bit3=hovered.
    pub hole_flags: u32,  // offset 28..32
}

const _: () = assert!(std::mem::size_of::<BoardHoleInstanceGpu>() == 32);

/// Per-component 2.5D oblique body geometry GPU instance data (exact 64 bytes, 16-byte WGSL aligned).
/// Linked to dynamic simulation attributes (`DeviceVisualGpuInstance`) via `visual_slot_idx`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ComponentInstanceGpu {
    pub body_pos_mm: [f32; 2],   // offset 0..8
    pub body_size_mm: [f32; 2],  // offset 8..16
    pub cos_rot: f32,            // offset 16..20
    pub sin_rot: f32,            // offset 20..24
    pub z_depth: f32,            // offset 24..28
    pub base_opacity: f32,       // offset 28..32
    pub primary_color: [f32; 4], // offset 32..48
    pub kind_code: u32,          // offset 48..52
    pub visual_slot_idx: u32,    // offset 52..56
    pub pick_id_lo: u32,         // offset 56..60
    pub pick_id_hi: u32,         // offset 60..64
}

const _: () = assert!(std::mem::size_of::<ComponentInstanceGpu>() == 64);

/// Per-wire jumper GPU instance data (exact 64 bytes, 16-byte WGSL aligned).
/// The vertex shader extrudes a tight M-segment bounding TriangleStrip (8..16 segments)
/// from `vertex_index` and forwards intact (P0, P1, P2) and unique `z_depth` to the fragment shader.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WireInstanceGpu {
    pub bezier_p0: [f32; 2], // offset 0..8
    pub bezier_p1: [f32; 2], // offset 8..16
    pub bezier_p2: [f32; 2], // offset 16..24
    pub wire_radius: f32,    // offset 24..28
    /// Unique NDC depth per `wire_id` within (0.0 .. 1.0), sorted monotonically back-to-front.
    pub z_depth: f32,        // offset 28..32
    pub color_rgba: [f32; 4],// offset 32..48
    pub group_id: u32,       // offset 48..52
    pub pick_id_lo: u32,     // offset 52..56
    pub pick_id_hi: u32,     // offset 56..60
    pub base_opacity: f32,   // offset 60..64
}

const _: () = assert!(std::mem::size_of::<WireInstanceGpu>() == 64);

/// Global canvas uniform buffer (exact 112 bytes, multiple of 16 bytes per WGSL uniform rules).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CanvasUniformsGpu {
    pub view_proj: [[f32; 4]; 4],     // offset 0..64   (mat4x4<f32>, align 16)
    pub cursor_world_mm: [f32; 2],    // offset 64..72  (vec2<f32>, align 8)
    pub world_units_per_pixel: f32,   // offset 72..76  (f32)
    pub assembly_xray_radius_mm: f32, // offset 76..80  (f32)
    pub hovered_pick_id: [u32; 2],    // offset 80..88  (vec2<u32>, align 8 — full 64-bit PickId)
    pub hovered_group_id: u32,        // offset 88..92  (u32; u32::MAX when no group is highlighted)
    pub assembly_xray_min_alpha: f32, // offset 92..96  (f32)
    pub time_ui_sec: f32,             // offset 96..100 (f32)
    pub wire_strip_segments: u32,     // offset 100..104 (u32; M in 8..=16)
    pub _pad: [u32; 2],               // offset 104..112 (padded to 16-byte multiple)
}

const _: () = assert!(std::mem::size_of::<CanvasUniformsGpu>() == 112);
