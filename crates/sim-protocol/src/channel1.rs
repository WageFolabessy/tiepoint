use crate::identity::{GenEntityId, NetId, ParamId, TopologyEpoch};
use crate::scene::ComponentKind;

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

/// Output of spatial-to-netlist compilation after pre-topology instrument injection & active
/// node pruning. Ordering invariants:
/// 1. When a single patch adds >= 2 parallel bridges connecting two separate islands,
///    only the first spanning-tree edge is labeled `InterIslandMerge`; all remaining edges
///    must be `IntraIslandBridge`.
/// 2. When a new patch arrives at Core while a previous `IslandSplitCandidate` or
///    `DevicePinDisconnect` transition is still active, Core must finish (flush) the pending
///    ramp first.
/// 3. Devices undergoing `DevicePinDisconnect` remain listed in `removed_device_ids`, and Core
///    must defer final removal of any referenced `device_id` until its ramp reaches `Gmin` or
///    is flushed by a subsequent patch.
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
