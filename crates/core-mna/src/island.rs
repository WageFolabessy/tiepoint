//! Independent MNA circuit island with conservative `TR-BDF2` / `BDF-1`
//! integration, adaptive LTE step control, Cold-Start supply ramping, and
//! `O(1)` quadratic Dense Output.

use std::fmt;

use sim_protocol::{FaultCode, GenEntityId, IslandStatus, NetId};

use crate::autodiff::Dual;
use crate::breakpoints::BreakpointQueue;
use crate::devices::{
    DeviceInstance, IntegrationStage, StampContext, VoltageWaveform, node_voltage,
    stamp_cshunt_branch, stamp_linear_conductance, switch_spdt_leg_conductances,
    switch_spst_conductance,
};
use crate::linear::HybridLinearWorkspace;
use crate::semiconductor::{
    BjtModelParams, BjtPolarity, DiodeModelParams, T_NOM_K, eval_bjt_intrinsic,
    eval_diode_intrinsic, led_emission_intensity,
};
use crate::state::{
    BjtRuntimeState, CapacitorBranchState, DcMotorRuntimeState, InductorBranchState,
};
use crate::time::{
    ABSTOL_I, ABSTOL_RATE_LMECH, ABSTOL_RATE_PHI, ABSTOL_RATE_Q, CHGTOL,
    DEFAULT_BDF1_REFRESH_DT_FS, DEFAULT_CSHUNT_F, DEFAULT_STARTUP_RAMP_FS, DEFAULT_SWITCH_RAMP_FS,
    DT_MAX_FS, DT_MIN_FS, FLOAT_PIN_GMIN, FemtoClock, NOMINAL_BRANCH_GMIN, OMEGA_ABSTOL,
    QUAD_W_GAMMA, QUAD_W0, QUAD_W1, RELTOL, TR_BDF2_C0, TR_BDF2_GAMMA, TR_BDF2_JACOBIAN_SCALE,
    VNTOL, dt_fs_to_sec, dt_sec_to_fs_clamped,
};

/// Maximum retry iterations per `MnaIsland::step` call before faulting.
const MAX_STEP_RETRIES: usize = 48;

/// Damping factors tried in order at a fixed timestep (`SPEC.md` §2.E.3).
const TIER1_DAMPING_SCHEDULE: [f64; 4] = [1.0, 0.5, 0.25, 0.1];

/// Dynamic branch `Gmin` escalation ladder used during Tier-2 `BDF-1` recovery (`SPEC.md` §2.E.3).
pub const TIER2_GMIN_LADDER: [f64; 6] = [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7];

/// Maximum elevated branch `Gmin` permitted during Tier-2 recovery (S).
pub const TIER2_GMIN_MAX: f64 = 1e-7;

/// Maximum number of consecutive Tier-2 recovery steps before faulting to Tier 3.
const MAX_TIER2_RECOVERY_STEPS: u8 = 24;

/// State machine tracking Tier-2 `BDF-1` + dynamic branch `Gmin` recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier2RecoveryPhase {
    Inactive,
    SteppingDown { ladder_idx: usize },
    FinalNominalBdf1Refresh,
}

/// Configuration parameters for constructing an [`MnaIsland`].
#[derive(Clone, Copy, Debug)]
pub struct IslandConfig {
    /// Baseline node-to-local-ground shunt capacitance (F). Default: `0.5 pF`.
    pub cshunt_f: f64,
    /// Nominal regularization conductance placed across two-terminal passive
    /// and reactive device branches (S). Default: `1e-12 S`.
    pub nominal_branch_gmin: f64,
    /// Cold-Start raised-cosine supply ramp duration (fs). Default: `20 us`.
    /// Setting `0` models an instantaneous Heaviside step with a single
    /// `DT_MIN_FS` `BDF-1` consistency refresh micro-step on Step 0.
    pub startup_ramp_fs: u64,
    /// Initial requested timestep (fs). Clamped by the Cold-Start ramp cap.
    pub initial_dt_fs: u64,
    /// Maximum Newton-Raphson iterations per damping schedule attempt.
    pub max_newton_iters: usize,
}

impl Default for IslandConfig {
    fn default() -> Self {
        Self {
            cshunt_f: DEFAULT_CSHUNT_F,
            nominal_branch_gmin: NOMINAL_BRANCH_GMIN,
            startup_ramp_fs: DEFAULT_STARTUP_RAMP_FS,
            initial_dt_fs: 1_000_000_000, // 1 us
            max_newton_iters: 30,
        }
    }
}

/// Summary returned by a successful [`MnaIsland::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOutcome {
    pub t_start_fs: u128,
    pub t_end_fs: u128,
    pub dt_fs: u64,
    pub used_bdf1_refresh: bool,
    pub lte_ratio: f64,
    pub newton_iters: usize,
    pub retries: usize,
}

/// Error returned when [`MnaIsland::step`] cannot advance the island.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandStepError {
    FaultPaused(FaultCode),
}

impl fmt::Display for IslandStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FaultPaused(code) => write!(f, "island paused with fault {code:?}"),
        }
    }
}

impl std::error::Error for IslandStepError {}

/// Handle returned by [`IslandBuilder::add_inductor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InductorHandle {
    pub ind_slot: usize,
    pub aux_offset: usize,
}

/// Handle returned by [`IslandBuilder::add_battery_dc_with_esr`] and
/// [`IslandBuilder::add_voltage_source_with_esr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryHandle {
    pub aux_offset: usize,
}

/// Handle returned by diode, Zener, and LED builder methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiodeHandle {
    pub dev_idx: usize,
    pub cap_slot: usize,
    pub junc_slot: usize,
    pub pos_prime_node: Option<usize>,
}

/// Handle returned by [`IslandBuilder::add_bjt_npn`] and [`IslandBuilder::add_bjt_pnp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BjtHandle {
    pub dev_idx: usize,
    pub cap_slot_be: usize,
    pub cap_slot_bc: usize,
    pub junc_slot_be: usize,
    pub junc_slot_bc: usize,
    pub b_prime_node: Option<usize>,
    pub c_prime_node: Option<usize>,
    pub e_prime_node: Option<usize>,
}

/// Pre-build device representation storing local auxiliary offsets so nodes
/// may be registered in any order before [`IslandBuilder::build`].
enum PendingDevice {
    ResistorCarbon {
        pos: Option<usize>,
        neg: Option<usize>,
        resistance_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    },
    Potentiometer3Pin {
        pin_a: Option<usize>,
        pin_w: Option<usize>,
        pin_b: Option<usize>,
        r_total_ohm: f64,
        alpha: f64,
        r_contact_a: f64,
        r_contact_w: f64,
        r_contact_b: f64,
    },
    CapacitorCeramic {
        pos: Option<usize>,
        neg: Option<usize>,
        capacitance_f: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        cap_slot: usize,
    },
    InductorAxial {
        pos: Option<usize>,
        neg: Option<usize>,
        aux_offset: usize,
        inductance_h: f64,
        r_dcr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        ind_slot: usize,
    },
    BatteryDcWithEsr {
        pos: Option<usize>,
        neg: Option<usize>,
        aux_offset: usize,
        waveform: VoltageWaveform,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    },
    DiodeSilicon {
        pos: Option<usize>,
        pos_prime: Option<usize>,
        neg: Option<usize>,
        params: DiodeModelParams,
        r_contact_pos: f64,
        r_contact_neg: f64,
        cap_slot: usize,
        junc_slot: usize,
    },
    DiodeZener {
        pos: Option<usize>,
        pos_prime: Option<usize>,
        neg: Option<usize>,
        params: DiodeModelParams,
        r_contact_pos: f64,
        r_contact_neg: f64,
        cap_slot: usize,
        junc_slot: usize,
    },
    LedIndicator {
        pos: Option<usize>,
        pos_prime: Option<usize>,
        neg: Option<usize>,
        params: DiodeModelParams,
        nominal_current_a: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        cap_slot: usize,
        junc_slot: usize,
    },
    Bjt {
        polarity: BjtPolarity,
        base: Option<usize>,
        collector: Option<usize>,
        emitter: Option<usize>,
        b_prime: Option<usize>,
        c_prime: Option<usize>,
        e_prime: Option<usize>,
        params: BjtModelParams,
        r_contact_b: f64,
        r_contact_c: f64,
        r_contact_e: f64,
        cap_slot_be: usize,
        cap_slot_bc: usize,
        junc_slot_be: usize,
        junc_slot_bc: usize,
    },
    DcMotorBrushed {
        pos: Option<usize>,
        neg: Option<usize>,
        ind_aux_offset: usize,
        omega_aux_offset: usize,
        inductance_h: f64,
        r_arm_ohm: f64,
        parasitic_cap_f: f64,
        k_t: f64,
        k_e: f64,
        j_rotor: f64,
        b_visc: f64,
        v_arc_v: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        ind_slot: usize,
        cap_slot: usize,
        motor_slot: usize,
    },
    BenchSupplyVariableDc {
        pos: Option<usize>,
        neg: Option<usize>,
        aux_offset: usize,
        v_set_v: f64,
        i_limit_a: f64,
        r_series_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    },
    CapacitorElectrolytic {
        pos: Option<usize>,
        pos_prime: Option<usize>,
        neg: Option<usize>,
        capacitance_f: f64,
        rated_voltage_v: f64,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        cap_slot: usize,
        junc_slot: usize,
    },
    SwitchTactileSpst {
        pos: Option<usize>,
        neg: Option<usize>,
        closed: bool,
        r_on_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        ramp_start_fs: u128,
        ramp_end_fs: u128,
        g_start: f64,
    },
    SwitchSpdt {
        common: Option<usize>,
        a: Option<usize>,
        b: Option<usize>,
        throw_a: bool,
        r_on_ohm: f64,
        r_contact_com: f64,
        r_contact_a: f64,
        r_contact_b: f64,
        ramp_start_fs: u128,
        ramp_end_fs: u128,
        g_a_start: f64,
        g_b_start: f64,
    },
}

/// Topology builder that allocates all [`MnaIsland`] buffers once off the hot loop.
pub struct IslandBuilder {
    island_id: u16,
    local_ground_net: NetId,
    config: IslandConfig,
    node_nets: Vec<Option<NetId>>,
    floating_pin_nodes: Vec<usize>,
    pending_devices: Vec<PendingDevice>,
    device_entities: Vec<Option<GenEntityId>>,
    cap_count: usize,
    ind_count: usize,
    junc_count: usize,
    aux_count: usize,
    motor_count: usize,
}

impl IslandBuilder {
    /// Creates a new builder anchored at `local_ground_net` (0 V reference).
    pub fn new(island_id: u16, local_ground_net: NetId, config: IslandConfig) -> Self {
        Self {
            island_id,
            local_ground_net,
            config,
            node_nets: Vec::new(),
            floating_pin_nodes: Vec::new(),
            pending_devices: Vec::new(),
            device_entities: Vec::new(),
            cap_count: 0,
            ind_count: 0,
            junc_count: 0,
            aux_count: 0,
            motor_count: 0,
        }
    }

    /// Maps `net` to its local MNA node index (`None` for `local_ground_net`),
    /// registering a new non-ground node if absent.
    pub fn node(&mut self, net: NetId) -> Option<usize> {
        if net == self.local_ground_net {
            return None;
        }
        if let Some(pos) = self.node_nets.iter().position(|&n| n == Some(net)) {
            return Some(pos);
        }
        let idx = self.node_nets.len();
        self.node_nets.push(Some(net));
        Some(idx)
    }

    fn alloc_internal_node(&mut self) -> usize {
        let idx = self.node_nets.len();
        self.node_nets.push(None);
        idx
    }

    fn allocate_pos_prime(
        &mut self,
        pos: Option<usize>,
        r_series_ohm: f64,
        r_contact_anode: f64,
        r_contact_cathode: f64,
    ) -> Option<usize> {
        if r_series_ohm == 0.0 && r_contact_anode == 0.0 && r_contact_cathode == 0.0 {
            pos
        } else {
            Some(self.alloc_internal_node())
        }
    }

    fn allocate_bjt_internal(
        &mut self,
        ext: Option<usize>,
        r_int_ohm: f64,
        r_contact_ohm: f64,
    ) -> Option<usize> {
        if r_int_ohm == 0.0 && r_contact_ohm == 0.0 {
            ext
        } else {
            Some(self.alloc_internal_node())
        }
    }

    /// Tags the most recently added device with a generational entity ID for
    /// `IslandStatus::FaultPaused { offending_device, .. }` diagnostics.
    pub fn tag_last_device(&mut self, entity_id: GenEntityId) -> &mut Self {
        if let Some(slot) = self.device_entities.last_mut() {
            *slot = Some(entity_id);
        }
        self
    }

    /// Tags device `dev_idx` with a generational entity ID for diagnostics.
    pub fn set_device_entity(&mut self, dev_idx: usize, entity_id: GenEntityId) -> &mut Self {
        if let Some(slot) = self.device_entities.get_mut(dev_idx) {
            *slot = Some(entity_id);
        }
        self
    }

    /// Flags a single disconnected active pin for minimal diagonal `FLOAT_PIN_GMIN`.
    pub fn mark_floating_pin(&mut self, net: NetId) {
        if let Some(idx) = self.node(net) {
            if !self.floating_pin_nodes.contains(&idx) {
                self.floating_pin_nodes.push(idx);
            }
        }
    }

    /// Adds a carbon resistor and returns its device index.
    pub fn add_resistor(
        &mut self,
        pos: NetId,
        neg: NetId,
        resistance_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::ResistorCarbon {
            pos: p,
            neg: n,
            resistance_ohm,
            r_contact_pos,
            r_contact_neg,
        });
        self.device_entities.push(None);
        idx
    }

    /// Adds a 3-pin potentiometer and returns its device index (for live wiper updates).
    #[allow(clippy::too_many_arguments)]
    pub fn add_potentiometer(
        &mut self,
        pin_a: NetId,
        pin_w: NetId,
        pin_b: NetId,
        r_total_ohm: f64,
        alpha: f64,
        r_contact_a: f64,
        r_contact_w: f64,
        r_contact_b: f64,
    ) -> usize {
        let a = self.node(pin_a);
        let w = self.node(pin_w);
        let b = self.node(pin_b);
        let idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::Potentiometer3Pin {
            pin_a: a,
            pin_w: w,
            pin_b: b,
            r_total_ohm,
            alpha,
            r_contact_a,
            r_contact_w,
            r_contact_b,
        });
        self.device_entities.push(None);
        idx
    }

    /// Adds a ceramic capacitor and returns its `cap_states` slot index.
    pub fn add_capacitor(
        &mut self,
        pos: NetId,
        neg: NetId,
        capacitance_f: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        self.pending_devices.push(PendingDevice::CapacitorCeramic {
            pos: p,
            neg: n,
            capacitance_f,
            r_contact_pos,
            r_contact_neg,
            cap_slot,
        });
        self.device_entities.push(None);
        cap_slot
    }

    /// Adds an axial inductor and returns handles to its flux state and aux current row.
    pub fn add_inductor(
        &mut self,
        pos: NetId,
        neg: NetId,
        inductance_h: f64,
        r_dcr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> InductorHandle {
        let p = self.node(pos);
        let n = self.node(neg);
        let ind_slot = self.ind_count;
        self.ind_count += 1;
        let aux_offset = self.aux_count;
        self.aux_count += 1;
        self.pending_devices.push(PendingDevice::InductorAxial {
            pos: p,
            neg: n,
            aux_offset,
            inductance_h,
            r_dcr_ohm,
            r_contact_pos,
            r_contact_neg,
            ind_slot,
        });
        self.device_entities.push(None);
        InductorHandle {
            ind_slot,
            aux_offset,
        }
    }

    /// Adds a Cold-Start DC voltage source with ESR and returns a handle to its aux current row.
    pub fn add_battery_dc_with_esr(
        &mut self,
        pos: NetId,
        neg: NetId,
        v_nom: f64,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> BatteryHandle {
        self.add_voltage_source_with_esr(
            pos,
            neg,
            VoltageWaveform::ColdStartDc { v_nom },
            r_esr_ohm,
            r_contact_pos,
            r_contact_neg,
        )
    }

    /// Adds a voltage source with ESR driven by `waveform`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_voltage_source_with_esr(
        &mut self,
        pos: NetId,
        neg: NetId,
        waveform: VoltageWaveform,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> BatteryHandle {
        let p = self.node(pos);
        let n = self.node(neg);
        let aux_offset = self.aux_count;
        self.aux_count += 1;
        self.pending_devices.push(PendingDevice::BatteryDcWithEsr {
            pos: p,
            neg: n,
            aux_offset,
            waveform,
            r_esr_ohm,
            r_contact_pos,
            r_contact_neg,
        });
        self.device_entities.push(None);
        BatteryHandle { aux_offset }
    }

    /// Adds a silicon diode, folding lead contact resistances into `pos_prime`.
    pub fn add_diode_silicon(
        &mut self,
        anode: NetId,
        cathode: NetId,
        params: DiodeModelParams,
        r_contact_anode: f64,
        r_contact_cathode: f64,
    ) -> DiodeHandle {
        let pos = self.node(anode);
        let neg = self.node(cathode);
        let pos_prime =
            self.allocate_pos_prime(pos, params.r_series_ohm, r_contact_anode, r_contact_cathode);
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        let junc_slot = self.junc_count;
        self.junc_count += 1;
        let dev_idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::DiodeSilicon {
            pos,
            pos_prime,
            neg,
            params,
            r_contact_pos: r_contact_anode,
            r_contact_neg: r_contact_cathode,
            cap_slot,
            junc_slot,
        });
        self.device_entities.push(None);
        DiodeHandle {
            dev_idx,
            cap_slot,
            junc_slot,
            pos_prime_node: pos_prime,
        }
    }

    /// Adds a Zener diode, folding lead contact resistances into `pos_prime`.
    pub fn add_diode_zener(
        &mut self,
        anode: NetId,
        cathode: NetId,
        params: DiodeModelParams,
        r_contact_anode: f64,
        r_contact_cathode: f64,
    ) -> DiodeHandle {
        let pos = self.node(anode);
        let neg = self.node(cathode);
        let pos_prime =
            self.allocate_pos_prime(pos, params.r_series_ohm, r_contact_anode, r_contact_cathode);
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        let junc_slot = self.junc_count;
        self.junc_count += 1;
        let dev_idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::DiodeZener {
            pos,
            pos_prime,
            neg,
            params,
            r_contact_pos: r_contact_anode,
            r_contact_neg: r_contact_cathode,
            cap_slot,
            junc_slot,
        });
        self.device_entities.push(None);
        DiodeHandle {
            dev_idx,
            cap_slot,
            junc_slot,
            pos_prime_node: pos_prime,
        }
    }

    /// Adds an indicator LED, folding lead contact resistances into `pos_prime`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_led_indicator(
        &mut self,
        anode: NetId,
        cathode: NetId,
        params: DiodeModelParams,
        nominal_current_a: f64,
        r_contact_anode: f64,
        r_contact_cathode: f64,
    ) -> DiodeHandle {
        let pos = self.node(anode);
        let neg = self.node(cathode);
        let pos_prime =
            self.allocate_pos_prime(pos, params.r_series_ohm, r_contact_anode, r_contact_cathode);
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        let junc_slot = self.junc_count;
        self.junc_count += 1;
        let dev_idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::LedIndicator {
            pos,
            pos_prime,
            neg,
            params,
            nominal_current_a,
            r_contact_pos: r_contact_anode,
            r_contact_neg: r_contact_cathode,
            cap_slot,
            junc_slot,
        });
        self.device_entities.push(None);
        DiodeHandle {
            dev_idx,
            cap_slot,
            junc_slot,
            pos_prime_node: pos_prime,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_bjt(
        &mut self,
        polarity: BjtPolarity,
        base: NetId,
        collector: NetId,
        emitter: NetId,
        params: BjtModelParams,
        r_contact_b: f64,
        r_contact_c: f64,
        r_contact_e: f64,
    ) -> BjtHandle {
        let b = self.node(base);
        let c = self.node(collector);
        let e = self.node(emitter);
        let b_prime = self.allocate_bjt_internal(b, params.rb_ohm, r_contact_b);
        let c_prime = self.allocate_bjt_internal(c, params.rc_ohm, r_contact_c);
        let e_prime = self.allocate_bjt_internal(e, params.re_ohm, r_contact_e);
        let cap_slot_be = self.cap_count;
        self.cap_count += 1;
        let cap_slot_bc = self.cap_count;
        self.cap_count += 1;
        let junc_slot_be = self.junc_count;
        self.junc_count += 1;
        let junc_slot_bc = self.junc_count;
        self.junc_count += 1;
        let dev_idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::Bjt {
            polarity,
            base: b,
            collector: c,
            emitter: e,
            b_prime,
            c_prime,
            e_prime,
            params,
            r_contact_b,
            r_contact_c,
            r_contact_e,
            cap_slot_be,
            cap_slot_bc,
            junc_slot_be,
            junc_slot_bc,
        });
        self.device_entities.push(None);
        BjtHandle {
            dev_idx,
            cap_slot_be,
            cap_slot_bc,
            junc_slot_be,
            junc_slot_bc,
            b_prime_node: b_prime,
            c_prime_node: c_prime,
            e_prime_node: e_prime,
        }
    }

    /// Adds an NPN BJT, collapsing each internal node `k'` into `k` when
    /// `r_k == 0.0 && r_contact_k == 0.0` (`SPEC.md` §3.A.1).
    #[allow(clippy::too_many_arguments)]
    pub fn add_bjt_npn(
        &mut self,
        base: NetId,
        collector: NetId,
        emitter: NetId,
        params: BjtModelParams,
        r_contact_b: f64,
        r_contact_c: f64,
        r_contact_e: f64,
    ) -> BjtHandle {
        self.add_bjt(
            BjtPolarity::Npn,
            base,
            collector,
            emitter,
            params,
            r_contact_b,
            r_contact_c,
            r_contact_e,
        )
    }

    /// Adds a PNP BJT, collapsing each internal node `k'` into `k` when
    /// `r_k == 0.0 && r_contact_k == 0.0` (`SPEC.md` §3.A.1).
    #[allow(clippy::too_many_arguments)]
    pub fn add_bjt_pnp(
        &mut self,
        base: NetId,
        collector: NetId,
        emitter: NetId,
        params: BjtModelParams,
        r_contact_b: f64,
        r_contact_c: f64,
        r_contact_e: f64,
    ) -> BjtHandle {
        self.add_bjt(
            BjtPolarity::Pnp,
            base,
            collector,
            emitter,
            params,
            r_contact_b,
            r_contact_c,
            r_contact_e,
        )
    }

    /// Adds a brushed DC motor with two MNA aux rows (winding current and
    /// mechanical angular velocity) and returns its device index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_dc_motor(
        &mut self,
        pos: NetId,
        neg: NetId,
        r_arm_ohm: f64,
        inductance_h: f64,
        parasitic_cap_f: f64,
        k_t: f64,
        k_e: f64,
        j_rotor: f64,
        b_visc: f64,
        v_arc_v: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let ind_slot = self.ind_count;
        self.ind_count += 1;
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        let motor_slot = self.motor_count;
        self.motor_count += 1;
        let ind_aux_offset = self.aux_count;
        self.aux_count += 1;
        let omega_aux_offset = self.aux_count;
        self.aux_count += 1;
        let idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::DcMotorBrushed {
            pos: p,
            neg: n,
            ind_aux_offset,
            omega_aux_offset,
            inductance_h,
            r_arm_ohm,
            parasitic_cap_f,
            k_t,
            k_e,
            j_rotor,
            b_visc,
            v_arc_v,
            r_contact_pos,
            r_contact_neg,
            ind_slot,
            cap_slot,
            motor_slot,
        });
        self.device_entities.push(None);
        idx
    }

    /// Adds a CV/CC variable bench supply and returns its device index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_bench_supply(
        &mut self,
        pos: NetId,
        neg: NetId,
        v_set_v: f64,
        i_limit_a: f64,
        r_series_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let aux_offset = self.aux_count;
        self.aux_count += 1;
        let idx = self.pending_devices.len();
        self.pending_devices
            .push(PendingDevice::BenchSupplyVariableDc {
                pos: p,
                neg: n,
                aux_offset,
                v_set_v,
                i_limit_a,
                r_series_ohm,
                r_contact_pos,
                r_contact_neg,
            });
        self.device_entities.push(None);
        idx
    }

    /// Adds an electrolytic capacitor, folding `r_esr` and lead contacts into
    /// `pos_prime` and returns its device index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_capacitor_electrolytic(
        &mut self,
        pos: NetId,
        neg: NetId,
        capacitance_f: f64,
        rated_voltage_v: f64,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let pos_prime = self.allocate_pos_prime(p, r_esr_ohm, r_contact_pos, r_contact_neg);
        let cap_slot = self.cap_count;
        self.cap_count += 1;
        let junc_slot = self.junc_count;
        self.junc_count += 1;
        let idx = self.pending_devices.len();
        self.pending_devices
            .push(PendingDevice::CapacitorElectrolytic {
                pos: p,
                pos_prime,
                neg: n,
                capacitance_f,
                rated_voltage_v,
                r_esr_ohm,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
                junc_slot,
            });
        self.device_entities.push(None);
        idx
    }

    /// Adds a tactile SPST switch (initially at its steady target) and returns
    /// its device index.
    pub fn add_switch_tactile_spst(
        &mut self,
        pos: NetId,
        neg: NetId,
        closed: bool,
        r_on_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    ) -> usize {
        let p = self.node(pos);
        let n = self.node(neg);
        let idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::SwitchTactileSpst {
            pos: p,
            neg: n,
            closed,
            r_on_ohm,
            r_contact_pos,
            r_contact_neg,
            ramp_start_fs: 0,
            ramp_end_fs: 0,
            g_start: 0.0,
        });
        self.device_entities.push(None);
        idx
    }

    /// Adds a SPDT switch (initially at its steady target) and returns its
    /// device index.
    #[allow(clippy::too_many_arguments)]
    pub fn add_switch_spdt(
        &mut self,
        common: NetId,
        a: NetId,
        b: NetId,
        throw_a: bool,
        r_on_ohm: f64,
        r_contact_com: f64,
        r_contact_a: f64,
        r_contact_b: f64,
    ) -> usize {
        let c = self.node(common);
        let na = self.node(a);
        let nb = self.node(b);
        let idx = self.pending_devices.len();
        self.pending_devices.push(PendingDevice::SwitchSpdt {
            common: c,
            a: na,
            b: nb,
            throw_a,
            r_on_ohm,
            r_contact_com,
            r_contact_a,
            r_contact_b,
            ramp_start_fs: 0,
            ramp_end_fs: 0,
            g_a_start: 0.0,
            g_b_start: 0.0,
        });
        self.device_entities.push(None);
        idx
    }

    /// Finalizes the topology, allocates all solver/history/scratch buffers once,
    /// and initializes the island to Cold-Start state.
    pub fn build(self) -> MnaIsland {
        let num_nodes = self.node_nets.len();
        let dim = num_nodes + self.aux_count;
        let devices: Vec<DeviceInstance> = self
            .pending_devices
            .into_iter()
            .map(|pd| match pd {
                PendingDevice::ResistorCarbon {
                    pos,
                    neg,
                    resistance_ohm,
                    r_contact_pos,
                    r_contact_neg,
                } => DeviceInstance::ResistorCarbon {
                    pos,
                    neg,
                    resistance_ohm,
                    r_contact_pos,
                    r_contact_neg,
                },
                PendingDevice::Potentiometer3Pin {
                    pin_a,
                    pin_w,
                    pin_b,
                    r_total_ohm,
                    alpha,
                    r_contact_a,
                    r_contact_w,
                    r_contact_b,
                } => DeviceInstance::Potentiometer3Pin {
                    pin_a,
                    pin_w,
                    pin_b,
                    r_total_ohm,
                    alpha,
                    r_contact_a,
                    r_contact_w,
                    r_contact_b,
                },
                PendingDevice::CapacitorCeramic {
                    pos,
                    neg,
                    capacitance_f,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                } => DeviceInstance::CapacitorCeramic {
                    pos,
                    neg,
                    capacitance_f,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                },
                PendingDevice::InductorAxial {
                    pos,
                    neg,
                    aux_offset,
                    inductance_h,
                    r_dcr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    ind_slot,
                } => DeviceInstance::InductorAxial {
                    pos,
                    neg,
                    aux_idx: num_nodes + aux_offset,
                    inductance_h,
                    r_dcr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    ind_slot,
                },
                PendingDevice::BatteryDcWithEsr {
                    pos,
                    neg,
                    aux_offset,
                    waveform,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                } => DeviceInstance::BatteryDcWithEsr {
                    pos,
                    neg,
                    aux_idx: num_nodes + aux_offset,
                    waveform,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                },
                PendingDevice::DiodeSilicon {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                } => DeviceInstance::DiodeSilicon {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                },
                PendingDevice::DiodeZener {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                } => DeviceInstance::DiodeZener {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                },
                PendingDevice::LedIndicator {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    nominal_current_a,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                } => DeviceInstance::LedIndicator {
                    pos,
                    pos_prime,
                    neg,
                    params,
                    nominal_current_a,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                },
                PendingDevice::Bjt {
                    polarity,
                    base,
                    collector,
                    emitter,
                    b_prime,
                    c_prime,
                    e_prime,
                    params,
                    r_contact_b,
                    r_contact_c,
                    r_contact_e,
                    cap_slot_be,
                    cap_slot_bc,
                    junc_slot_be,
                    junc_slot_bc,
                } => DeviceInstance::Bjt {
                    polarity,
                    base,
                    collector,
                    emitter,
                    b_prime,
                    c_prime,
                    e_prime,
                    params,
                    r_contact_b,
                    r_contact_c,
                    r_contact_e,
                    cap_slot_be,
                    cap_slot_bc,
                    junc_slot_be,
                    junc_slot_bc,
                },
                PendingDevice::DcMotorBrushed {
                    pos,
                    neg,
                    ind_aux_offset,
                    omega_aux_offset,
                    inductance_h,
                    r_arm_ohm,
                    parasitic_cap_f,
                    k_t,
                    k_e,
                    j_rotor,
                    b_visc,
                    v_arc_v,
                    r_contact_pos,
                    r_contact_neg,
                    ind_slot,
                    cap_slot,
                    motor_slot,
                } => DeviceInstance::DcMotorBrushed {
                    pos,
                    neg,
                    ind_aux_idx: num_nodes + ind_aux_offset,
                    omega_aux_idx: num_nodes + omega_aux_offset,
                    inductance_h,
                    r_arm_ohm,
                    parasitic_cap_f,
                    k_t,
                    k_e,
                    j_rotor,
                    b_visc,
                    v_arc_v,
                    r_contact_pos,
                    r_contact_neg,
                    ind_slot,
                    cap_slot,
                    motor_slot,
                },
                PendingDevice::BenchSupplyVariableDc {
                    pos,
                    neg,
                    aux_offset,
                    v_set_v,
                    i_limit_a,
                    r_series_ohm,
                    r_contact_pos,
                    r_contact_neg,
                } => DeviceInstance::BenchSupplyVariableDc {
                    pos,
                    neg,
                    aux_idx: num_nodes + aux_offset,
                    v_set_v,
                    i_limit_a,
                    r_series_ohm,
                    r_contact_pos,
                    r_contact_neg,
                },
                PendingDevice::CapacitorElectrolytic {
                    pos,
                    pos_prime,
                    neg,
                    capacitance_f,
                    rated_voltage_v,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                } => DeviceInstance::CapacitorElectrolytic {
                    pos,
                    pos_prime,
                    neg,
                    capacitance_f,
                    rated_voltage_v,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                },
                PendingDevice::SwitchTactileSpst {
                    pos,
                    neg,
                    closed,
                    r_on_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_start,
                } => DeviceInstance::SwitchTactileSpst {
                    pos,
                    neg,
                    closed,
                    r_on_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_start,
                },
                PendingDevice::SwitchSpdt {
                    common,
                    a,
                    b,
                    throw_a,
                    r_on_ohm,
                    r_contact_com,
                    r_contact_a,
                    r_contact_b,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_a_start,
                    g_b_start,
                } => DeviceInstance::SwitchSpdt {
                    common,
                    a,
                    b,
                    throw_a,
                    r_on_ohm,
                    r_contact_com,
                    r_contact_a,
                    r_contact_b,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_a_start,
                    g_b_start,
                },
            })
            .collect();

        let mut motor_omega_rows: Vec<usize> = devices
            .iter()
            .filter_map(|dev| match *dev {
                DeviceInstance::DcMotorBrushed { omega_aux_idx, .. } => Some(omega_aux_idx),
                _ => None,
            })
            .collect();
        motor_omega_rows.sort_unstable();
        let config_invalid = !self.config.cshunt_f.is_finite()
            || self.config.cshunt_f < 0.0
            || !self.config.nominal_branch_gmin.is_finite()
            || self.config.nominal_branch_gmin < 0.0;

        let mut island = MnaIsland {
            island_id: self.island_id,
            status: IslandStatus::RunningNominal,
            local_ground_net: self.local_ground_net,
            island_time_fs: 0,
            current_dt_fs: self.config.initial_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS),
            force_single_bdf1_refresh: false,
            active_branch_gmin: self.config.nominal_branch_gmin,
            cshunt_states: vec![CapacitorBranchState::default(); num_nodes],
            sol_n: vec![0.0; dim],
            sol_gamma: vec![0.0; dim],
            sol_np1: vec![0.0; dim],
            linear_workspace: HybridLinearWorkspace::new(dim),

            breakpoints: BreakpointQueue::new(),
            num_nodes,
            node_nets: self.node_nets,
            floating_pin_nodes: self.floating_pin_nodes,
            cshunt_f: self.config.cshunt_f,
            nominal_branch_gmin: self.config.nominal_branch_gmin,
            config_invalid,
            cold_start_t0_fs: 0,
            startup_ramp_fs: self.config.startup_ramp_fs,
            initial_dt_fs: self.config.initial_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS),
            max_newton_iters: self.config.max_newton_iters.max(1),

            last_step_t_n_fs: 0,
            last_step_dt_fs: 0,
            tier2_phase: Tier2RecoveryPhase::Inactive,
            tier2_recovery_steps: 0,

            devices,
            device_entities: self.device_entities,
            cap_states: vec![CapacitorBranchState::default(); self.cap_count],
            cap_stage1: vec![CapacitorBranchState::default(); self.cap_count],
            cap_stage2: vec![CapacitorBranchState::default(); self.cap_count],
            cshunt_stage1: vec![CapacitorBranchState::default(); num_nodes],
            cshunt_stage2: vec![CapacitorBranchState::default(); num_nodes],
            ind_states: vec![InductorBranchState::default(); self.ind_count],
            ind_stage1: vec![InductorBranchState::default(); self.ind_count],
            ind_stage2: vec![InductorBranchState::default(); self.ind_count],
            motor_states: vec![DcMotorRuntimeState::default(); self.motor_count],
            motor_stage1: vec![DcMotorRuntimeState::default(); self.motor_count],
            motor_stage2: vec![DcMotorRuntimeState::default(); self.motor_count],
            motor_omega_rows,
            junc_v_ref: vec![0.0; self.junc_count],

            newton_x: vec![0.0; dim],
            newton_row_scale: vec![0.0; dim],
            cand_sol_gamma: vec![0.0; dim],
            cand_sol_np1: vec![0.0; dim],
        };
        island.reset_physical_state();
        island
    }
}

/// Independent MNA circuit island (`SCHEMA.md` §4.C & `SPEC.md` §5.A).
pub struct MnaIsland {
    pub island_id: u16,
    pub status: IslandStatus,
    /// Stable netlist node (`NetId`) chosen as the island's local 0 V reference.
    pub local_ground_net: NetId,
    pub island_time_fs: u128,
    pub current_dt_fs: u64,
    /// Forces exactly one BDF-1 refresh micro-step immediately after a merge/split
    /// or unramped Heaviside cold start.
    pub force_single_bdf1_refresh: bool,
    /// Active branch regularization conductance (nominal `1e-12 S`).
    pub active_branch_gmin: f64,
    /// Baseline `Cshunt` states from each active island node to `local_ground_net`.
    pub cshunt_states: Vec<CapacitorBranchState>,
    /// Converged MNA solution vectors at the three stage times for Dense Output.
    pub sol_n: Vec<f64>,
    pub sol_gamma: Vec<f64>,
    pub sol_np1: Vec<f64>,
    pub linear_workspace: HybridLinearWorkspace,

    pub breakpoints: BreakpointQueue<128>,
    num_nodes: usize,
    node_nets: Vec<Option<NetId>>,
    floating_pin_nodes: Vec<usize>,
    cshunt_f: f64,
    nominal_branch_gmin: f64,
    /// True when `cshunt_f` or `nominal_branch_gmin` was non-finite or negative
    /// at build time; `step()` faults to `FaultPaused` instead of masking it.
    config_invalid: bool,
    cold_start_t0_fs: u128,
    startup_ramp_fs: u64,
    initial_dt_fs: u64,
    max_newton_iters: usize,

    last_step_t_n_fs: u128,
    last_step_dt_fs: u64,
    tier2_phase: Tier2RecoveryPhase,
    tier2_recovery_steps: u8,

    devices: Vec<DeviceInstance>,
    device_entities: Vec<Option<GenEntityId>>,
    cap_states: Vec<CapacitorBranchState>,
    cap_stage1: Vec<CapacitorBranchState>,
    cap_stage2: Vec<CapacitorBranchState>,
    cshunt_stage1: Vec<CapacitorBranchState>,
    cshunt_stage2: Vec<CapacitorBranchState>,
    ind_states: Vec<InductorBranchState>,
    ind_stage1: Vec<InductorBranchState>,
    ind_stage2: Vec<InductorBranchState>,
    motor_states: Vec<DcMotorRuntimeState>,
    motor_stage1: Vec<DcMotorRuntimeState>,
    motor_stage2: Vec<DcMotorRuntimeState>,
    /// Sorted MNA rows of `MechanicalOmega` aux unknowns (Newton tolerance split).
    motor_omega_rows: Vec<usize>,
    junc_v_ref: Vec<f64>,

    newton_x: Vec<f64>,
    newton_row_scale: Vec<f64>,
    cand_sol_gamma: Vec<f64>,
    cand_sol_np1: Vec<f64>,
}

/// Evaluates the conservative 3rd-order `TR-BDF2` LTE ratio across all active
/// capacitor, `Cshunt`, and inductor branches (`SPEC.md` §2.D.1).
#[allow(clippy::too_many_arguments)]
pub fn compute_conservative_lte_ratio(
    dt_sec: f64,
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_stage2: &[CapacitorBranchState],
    cshunt_f: f64,
    cshunt_hist: &[CapacitorBranchState],
    cshunt_stage1: &[CapacitorBranchState],
    cshunt_stage2: &[CapacitorBranchState],
    ind_hist: &[InductorBranchState],
    ind_stage1: &[InductorBranchState],
    ind_stage2: &[InductorBranchState],
    motor_hist: &[DcMotorRuntimeState],
    motor_stage1: &[DcMotorRuntimeState],
    motor_stage2: &[DcMotorRuntimeState],
) -> f64 {
    let one_minus_gamma = 1.0 - TR_BDF2_GAMMA;
    let third_dt = dt_sec / 3.0;
    let mut r_max = 0.0_f64;

    let cap_rate_floor = CHGTOL.max(dt_sec * ABSTOL_RATE_Q);
    for ((h, s1), s2) in cap_hist
        .iter()
        .zip(cap_stage1.iter())
        .zip(cap_stage2.iter())
    {
        let lte_q = third_dt * (one_minus_gamma * h.i_c - s1.i_c + TR_BDF2_GAMMA * s2.i_c).abs();
        let tol_q = RELTOL * h.q.abs().max(s2.q.abs()) + cap_rate_floor;
        let ratio = lte_q / tol_q;
        if !ratio.is_finite() {
            return ratio;
        }
        r_max = r_max.max(ratio);
    }

    if cshunt_f > 0.0 {
        for ((h, s1), s2) in cshunt_hist
            .iter()
            .zip(cshunt_stage1.iter())
            .zip(cshunt_stage2.iter())
        {
            let lte_q =
                third_dt * (one_minus_gamma * h.i_c - s1.i_c + TR_BDF2_GAMMA * s2.i_c).abs();
            let tol_q = RELTOL * h.q.abs().max(s2.q.abs()) + cap_rate_floor;
            let ratio = lte_q / tol_q;
            if !ratio.is_finite() {
                return ratio;
            }
            r_max = r_max.max(ratio);
        }
    }

    let ind_rate_floor = dt_sec * ABSTOL_RATE_PHI;
    for ((h, s1), s2) in ind_hist
        .iter()
        .zip(ind_stage1.iter())
        .zip(ind_stage2.iter())
    {
        let lte_phi = third_dt * (one_minus_gamma * h.v_l - s1.v_l + TR_BDF2_GAMMA * s2.v_l).abs();
        let tol_phi = RELTOL * h.phi.abs().max(s2.phi.abs()) + ind_rate_floor;
        let ratio = lte_phi / tol_phi;
        if !ratio.is_finite() {
            return ratio;
        }
        r_max = r_max.max(ratio);
    }

    let mech_rate_floor = dt_sec * ABSTOL_RATE_LMECH;
    for ((h, s1), s2) in motor_hist
        .iter()
        .zip(motor_stage1.iter())
        .zip(motor_stage2.iter())
    {
        let lte_lmech = third_dt
            * (one_minus_gamma * h.net_torque_nm - s1.net_torque_nm
                + TR_BDF2_GAMMA * s2.net_torque_nm)
                .abs();
        let tol_lmech = RELTOL * h.l_mech.abs().max(s2.l_mech.abs()) + mech_rate_floor;
        let ratio = lte_lmech / tol_lmech;
        if !ratio.is_finite() {
            return ratio;
        }
        r_max = r_max.max(ratio);
    }

    r_max
}

#[derive(Clone, Copy)]
struct StageEvalConfig {
    stage: IntegrationStage,
    t_base_fs: u128,
    substep_offset_fs: f64,
    cold_start_t0_fs: u128,
    startup_ramp_fs: u64,
    active_branch_gmin: f64,
    cshunt_f: f64,
    num_nodes: usize,
    max_newton_iters: usize,
}

#[derive(Clone, Copy)]
struct NewtonStageError {
    code: FaultCode,
    offending_device: Option<GenEntityId>,
    non_finite_input: bool,
}

fn resolve_offending_device(
    devices: &[DeviceInstance],
    device_entities: &[Option<GenEntityId>],
    saw_non_finite: bool,
    non_finite_entity: Option<GenEntityId>,
    worst_clamp_entity: Option<GenEntityId>,
    target_row: Option<usize>,
) -> Option<GenEntityId> {
    if non_finite_entity.is_some() {
        return non_finite_entity;
    }
    if !saw_non_finite && worst_clamp_entity.is_some() {
        return worst_clamp_entity;
    }
    if let Some(row) = target_row {
        let mut fallback = None;
        for (dev, &entity) in devices.iter().zip(device_entities.iter()) {
            if entity.is_none() || !dev.touches_row(row) {
                continue;
            }
            if dev.has_non_finite_param() {
                return entity;
            }
            if fallback.is_none() {
                fallback = entity;
            }
        }
        if fallback.is_some() {
            return fallback;
        }
    }
    for (dev, &entity) in devices.iter().zip(device_entities.iter()) {
        if entity.is_some() && dev.has_non_finite_param() {
            return entity;
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn solve_stage_newton(
    cfg: StageEvalConfig,
    devices: &[DeviceInstance],
    device_entities: &[Option<GenEntityId>],
    floating_pin_nodes: &[usize],
    ws: &mut HybridLinearWorkspace,
    newton_x: &mut [f64],
    newton_row_scale: &mut [f64],
    junc_v_ref: &mut [f64],
    init_guess: &[f64],
    out_sol: &mut [f64],
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_out: &mut [CapacitorBranchState],
    cshunt_hist: &[CapacitorBranchState],
    cshunt_stage1: &[CapacitorBranchState],
    cshunt_out: &mut [CapacitorBranchState],
    ind_hist: &[InductorBranchState],
    ind_stage1: &[InductorBranchState],
    ind_out: &mut [InductorBranchState],
    motor_hist: &[DcMotorRuntimeState],
    motor_stage1: &[DcMotorRuntimeState],
    motor_out: &mut [DcMotorRuntimeState],
    motor_omega_rows: &[usize],
) -> Result<usize, NewtonStageError> {
    let dim = ws.dim();
    let mut last_err = NewtonStageError {
        code: FaultCode::NewtonDivergenceAtMinDt,
        offending_device: None,
        non_finite_input: false,
    };

    'lambda_loop: for &lambda in &TIER1_DAMPING_SCHEDULE {
        newton_x.copy_from_slice(init_guess);
        for dev in devices {
            dev.seed_junction_refs(init_guess, junc_v_ref);
        }

        'iter_loop: for iter in 0..cfg.max_newton_iters {
            ws.clear();
            newton_row_scale.fill(0.0);
            let mut any_pnjlim_clamped = false;
            let mut max_pnjlim_delta = 0.0_f64;
            let mut worst_clamp_delta = 0.0_f64;
            let mut worst_clamp_entity = None;
            let mut saw_non_finite = false;
            let mut non_finite_entity = None;

            {
                let mut ctx = StampContext {
                    stage: cfg.stage,
                    t_base_fs: cfg.t_base_fs,
                    substep_offset_fs: cfg.substep_offset_fs,
                    cold_start_t0_fs: cfg.cold_start_t0_fs,
                    startup_ramp_fs: cfg.startup_ramp_fs,
                    active_branch_gmin: cfg.active_branch_gmin,
                    x_hat: newton_x,
                    junc_v_ref,
                    any_pnjlim_clamped: &mut any_pnjlim_clamped,
                    max_pnjlim_delta: &mut max_pnjlim_delta,
                    current_entity: None,
                    worst_clamp_delta: &mut worst_clamp_delta,
                    worst_clamp_entity: &mut worst_clamp_entity,
                    saw_non_finite: &mut saw_non_finite,
                    non_finite_entity: &mut non_finite_entity,
                    cap_hist,
                    cap_stage1,
                    cap_out,
                    ind_hist,
                    ind_stage1,
                    ind_out,
                    motor_hist,
                    motor_stage1,
                    motor_out,
                };
                for (dev_idx, dev) in devices.iter().enumerate() {
                    ctx.current_entity = device_entities.get(dev_idx).copied().flatten();
                    dev.stamp(ws, newton_row_scale, &mut ctx);
                }
            }

            if cfg.cshunt_f > 0.0 {
                for (node_idx, &v_node) in newton_x.iter().enumerate().take(cfg.num_nodes) {
                    let hist = cshunt_hist.get(node_idx).copied().unwrap_or_default();
                    let s1 = cshunt_stage1.get(node_idx).copied().unwrap_or_default();
                    let next = stamp_cshunt_branch(
                        ws,
                        newton_row_scale,
                        node_idx,
                        v_node,
                        cfg.cshunt_f,
                        cfg.stage,
                        hist,
                        s1,
                    );
                    if let Some(slot) = cshunt_out.get_mut(node_idx) {
                        *slot = next;
                    }
                }
            }

            for &pin_idx in floating_pin_nodes {
                let v_pin = node_voltage(newton_x, Some(pin_idx));
                stamp_linear_conductance(
                    ws,
                    newton_row_scale,
                    Some(pin_idx),
                    None,
                    v_pin,
                    0.0,
                    FLOAT_PIN_GMIN,
                );
            }

            // Read `-F(x_hat)` via `rhs_slice()` before `solve_in_place()` overwrites RHS.
            let mut residual_ok = true;
            let mut residual_finite = true;
            let mut worst_row = None;
            let mut worst_ratio = 0.0_f64;
            {
                let rhs = ws.rhs_slice();
                if rhs.len() < dim {
                    return Err(NewtonStageError {
                        code: FaultCode::SingularJacobianMatrix,
                        offending_device: resolve_offending_device(
                            devices,
                            device_entities,
                            saw_non_finite,
                            non_finite_entity,
                            worst_clamp_entity,
                            None,
                        ),
                        non_finite_input: saw_non_finite,
                    });
                }
                for (i, &neg_f) in rhs.iter().enumerate().take(dim) {
                    if !neg_f.is_finite() {
                        residual_finite = false;
                        residual_ok = false;
                        worst_row = Some(i);
                        break;
                    }
                    let abs_tol = if motor_omega_rows.binary_search(&i).is_ok() {
                        ABSTOL_RATE_LMECH
                    } else if i < cfg.num_nodes {
                        ABSTOL_I
                    } else {
                        VNTOL
                    };
                    let tol = RELTOL * newton_row_scale[i] + abs_tol;
                    let ratio = neg_f.abs() / tol;
                    if ratio > worst_ratio || worst_row.is_none() {
                        worst_ratio = ratio;
                        worst_row = Some(i);
                    }
                    if neg_f.abs() > tol {
                        residual_ok = false;
                    }
                }
            }
            if saw_non_finite || !residual_finite {
                let is_input_nan = saw_non_finite
                    && (iter == 0 || devices.iter().any(DeviceInstance::has_non_finite_param));
                last_err = NewtonStageError {
                    code: FaultCode::NewtonDivergenceAtMinDt,
                    offending_device: resolve_offending_device(
                        devices,
                        device_entities,
                        saw_non_finite,
                        non_finite_entity,
                        worst_clamp_entity,
                        worst_row,
                    ),
                    non_finite_input: is_input_nan,
                };
                if is_input_nan {
                    break 'lambda_loop;
                }
                break 'iter_loop;
            }

            let delta_x = match ws.solve_in_place() {
                Ok(sol) => sol,
                Err(err) => {
                    let (target_row, non_finite_input) = match err {
                        crate::linear::LinearSolveError::SingularMatrix { step } => {
                            (Some(step), false)
                        }
                        crate::linear::LinearSolveError::NonFiniteInput => (worst_row, true),
                    };
                    return Err(NewtonStageError {
                        code: err.fault_code(),
                        offending_device: resolve_offending_device(
                            devices,
                            device_entities,
                            saw_non_finite,
                            non_finite_entity,
                            worst_clamp_entity,
                            target_row,
                        ),
                        non_finite_input,
                    });
                }
            };

            let mut delta_ok = true;
            let mut delta_finite = true;
            for (i, &dx) in delta_x.iter().enumerate().take(dim) {
                if !dx.is_finite() {
                    delta_finite = false;
                    delta_ok = false;
                    worst_row = Some(i);
                    break;
                }
                let x_old = newton_x[i];
                let x_new = x_old + dx;
                let abs_tol = if motor_omega_rows.binary_search(&i).is_ok() {
                    OMEGA_ABSTOL
                } else if i < cfg.num_nodes {
                    VNTOL
                } else {
                    ABSTOL_I
                };
                let tol = RELTOL * x_old.abs().max(x_new.abs()) + abs_tol;
                if dx.abs() > tol {
                    delta_ok = false;
                }
            }
            if !delta_finite {
                last_err = NewtonStageError {
                    code: FaultCode::NewtonDivergenceAtMinDt,
                    offending_device: resolve_offending_device(
                        devices,
                        device_entities,
                        saw_non_finite,
                        non_finite_entity,
                        worst_clamp_entity,
                        worst_row,
                    ),
                    non_finite_input: false,
                };
                break 'iter_loop;
            }

            // Strict `RULES.md` §3.6 convergence gate: never converge while any
            // junction was clamped or `max |v_hat - v_lim| > VNTOL`.
            let pnjlim_ok =
                !any_pnjlim_clamped && max_pnjlim_delta.is_finite() && max_pnjlim_delta <= VNTOL;
            if pnjlim_ok && residual_ok && delta_ok {
                // Final undamped polishing update (`eff_lambda = 1.0`) for machine-precision finish.
                for (x_i, &dx) in newton_x.iter_mut().zip(delta_x.iter()) {
                    let polished = *x_i + dx;
                    if !polished.is_finite() {
                        last_err = NewtonStageError {
                            code: FaultCode::NewtonDivergenceAtMinDt,
                            offending_device: resolve_offending_device(
                                devices,
                                device_entities,
                                saw_non_finite,
                                non_finite_entity,
                                worst_clamp_entity,
                                worst_row,
                            ),
                            non_finite_input: false,
                        };
                        break 'iter_loop;
                    }
                    *x_i = polished;
                }

                // Sync reactive branch states directly at the polished `newton_x`.
                for dev in devices {
                    dev.sync_branch_state(
                        cfg.stage,
                        newton_x,
                        cap_hist,
                        cap_stage1,
                        cap_out,
                        ind_hist,
                        ind_stage1,
                        ind_out,
                        motor_hist,
                        motor_stage1,
                        motor_out,
                    );
                }
                if cfg.cshunt_f > 0.0 {
                    for (node_idx, &v_node) in newton_x.iter().enumerate().take(cfg.num_nodes) {
                        let hist = cshunt_hist.get(node_idx).copied().unwrap_or_default();
                        let s1 = cshunt_stage1.get(node_idx).copied().unwrap_or_default();
                        let (_, next) = crate::devices::eval_capacitor_branch(
                            cfg.stage,
                            cfg.cshunt_f,
                            0.0,
                            v_node,
                            hist,
                            s1,
                        );
                        if let Some(slot) = cshunt_out.get_mut(node_idx) {
                            *slot = next;
                        }
                    }
                }
                out_sol.copy_from_slice(newton_x);
                return Ok(iter + 1);
            }

            // Never damp iterations where `pnjlim` fired (`RULES.md` §3.6).
            let eff_lambda = if any_pnjlim_clamped { 1.0 } else { lambda };
            for (x_i, &dx) in newton_x.iter_mut().zip(delta_x.iter()) {
                let updated = *x_i + eff_lambda * dx;
                if !updated.is_finite() {
                    last_err = NewtonStageError {
                        code: FaultCode::NewtonDivergenceAtMinDt,
                        offending_device: resolve_offending_device(
                            devices,
                            device_entities,
                            saw_non_finite,
                            non_finite_entity,
                            worst_clamp_entity,
                            worst_row,
                        ),
                        non_finite_input: false,
                    };
                    break 'iter_loop;
                }
                *x_i = updated;
            }
            last_err = NewtonStageError {
                code: FaultCode::NewtonDivergenceAtMinDt,
                offending_device: resolve_offending_device(
                    devices,
                    device_entities,
                    saw_non_finite,
                    non_finite_entity,
                    worst_clamp_entity,
                    worst_row,
                ),
                non_finite_input: false,
            };
        }
    }

    Err(last_err)
}

impl MnaIsland {
    /// Returns the number of non-ground node voltage unknowns.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the global `NetId` mapped to local node index `node_idx`, or
    /// `None` for internal device nodes (such as diode `pos_prime`) or out of bounds.
    pub fn node_net(&self, node_idx: usize) -> Option<NetId> {
        self.node_nets.get(node_idx).copied().flatten()
    }

    /// Returns the MNA solution vector index for an auxiliary branch current offset.
    pub fn aux_var_index(&self, aux_offset: usize) -> usize {
        self.num_nodes + aux_offset
    }

    /// Returns the committed capacitor branch state for `cap_slot`.
    pub fn cap_state(&self, cap_slot: usize) -> Option<CapacitorBranchState> {
        self.cap_states.get(cap_slot).copied()
    }

    /// Returns the committed inductor branch state for `ind_slot`.
    pub fn ind_state(&self, ind_slot: usize) -> Option<InductorBranchState> {
        self.ind_states.get(ind_slot).copied()
    }

    /// Returns the intrinsic junction voltage `v_pos_prime - v_neg` from committed `sol_np1`.
    pub fn diode_junction_voltage(&self, dev_idx: usize) -> Option<f64> {
        let (pos_prime, neg) = match *self.devices.get(dev_idx)? {
            DeviceInstance::DiodeSilicon { pos_prime, neg, .. }
            | DeviceInstance::DiodeZener { pos_prime, neg, .. }
            | DeviceInstance::LedIndicator { pos_prime, neg, .. } => (pos_prime, neg),
            _ => return None,
        };
        Some(node_voltage(&self.sol_np1, pos_prime) - node_voltage(&self.sol_np1, neg))
    }

    /// Returns the intrinsic static diode current `I_D(V_junc)` (excluding displacement `I_C`)
    /// evaluated at committed `sol_np1`.
    pub fn diode_static_current(&self, dev_idx: usize) -> Option<f64> {
        let (pos_prime, neg, params) = match *self.devices.get(dev_idx)? {
            DeviceInstance::DiodeSilicon {
                pos_prime,
                neg,
                ref params,
                ..
            }
            | DeviceInstance::DiodeZener {
                pos_prime,
                neg,
                ref params,
                ..
            }
            | DeviceInstance::LedIndicator {
                pos_prime,
                neg,
                ref params,
                ..
            } => (pos_prime, neg, params),
            _ => return None,
        };
        let v_junc = node_voltage(&self.sol_np1, pos_prime) - node_voltage(&self.sol_np1, neg);
        let (i_st, _) = eval_diode_intrinsic(params, T_NOM_K, Dual::constant(v_junc));
        Some(i_st.val)
    }

    /// Returns the normalized LED emission intensity (`SPEC.md` §3.C.1) computed
    /// from committed `sol_np1`.
    pub fn led_emission_intensity(&self, dev_idx: usize) -> Option<f32> {
        let (pos_prime, neg, params, nominal_current_a) = match *self.devices.get(dev_idx)? {
            DeviceInstance::LedIndicator {
                pos_prime,
                neg,
                ref params,
                nominal_current_a,
                ..
            } => (pos_prime, neg, params, nominal_current_a),
            _ => return None,
        };
        let v_junc = node_voltage(&self.sol_np1, pos_prime) - node_voltage(&self.sol_np1, neg);
        let (i_st, _) = eval_diode_intrinsic(params, T_NOM_K, Dual::constant(v_junc));
        Some(led_emission_intensity(i_st.val, nominal_current_a))
    }

    /// Returns the committed [`BjtRuntimeState`] for `dev_idx`.
    ///
    /// `junc_be.dv` / `pnjlim_v_be_ref` and `junc_bc.dv` / `pnjlim_v_bc_ref`
    /// store polarity-normalized intrinsic junction voltages `(V_1, V_2)`.
    pub fn bjt_runtime_state(&self, dev_idx: usize) -> Option<BjtRuntimeState> {
        let (cap_slot_be, cap_slot_bc, junc_slot_be, junc_slot_bc) =
            match *self.devices.get(dev_idx)? {
                DeviceInstance::Bjt {
                    cap_slot_be,
                    cap_slot_bc,
                    junc_slot_be,
                    junc_slot_bc,
                    ..
                } => (cap_slot_be, cap_slot_bc, junc_slot_be, junc_slot_bc),
                _ => return None,
            };
        Some(BjtRuntimeState {
            junc_be: self
                .cap_states
                .get(cap_slot_be)
                .copied()
                .unwrap_or_default(),
            junc_bc: self
                .cap_states
                .get(cap_slot_bc)
                .copied()
                .unwrap_or_default(),
            pnjlim_v_be_ref: self.junc_v_ref.get(junc_slot_be).copied().unwrap_or(0.0),
            pnjlim_v_bc_ref: self.junc_v_ref.get(junc_slot_bc).copied().unwrap_or(0.0),
        })
    }

    /// Returns polarity-normalized intrinsic junction voltages `(V_1, V_2)`
    /// for BJT `dev_idx` from committed `sol_np1`.
    pub fn bjt_junction_voltages(&self, dev_idx: usize) -> Option<(f64, f64)> {
        let (polarity, b_prime, c_prime, e_prime) = match *self.devices.get(dev_idx)? {
            DeviceInstance::Bjt {
                polarity,
                b_prime,
                c_prime,
                e_prime,
                ..
            } => (polarity, b_prime, c_prime, e_prime),
            _ => return None,
        };
        let p = polarity.sign();
        let v_bp = node_voltage(&self.sol_np1, b_prime);
        let v_cp = node_voltage(&self.sol_np1, c_prime);
        let v_ep = node_voltage(&self.sol_np1, e_prime);
        Some((p * (v_bp - v_ep), p * (v_bp - v_cp)))
    }

    /// Returns physical static terminal currents `(I_B, I_C, I_E)` leaving
    /// `(B', C', E')` into the intrinsic BJT at committed `sol_np1`.
    pub fn bjt_static_terminal_currents(&self, dev_idx: usize) -> Option<(f64, f64, f64)> {
        let (polarity, b_prime, c_prime, e_prime, params) = match *self.devices.get(dev_idx)? {
            DeviceInstance::Bjt {
                polarity,
                b_prime,
                c_prime,
                e_prime,
                ref params,
                ..
            } => (polarity, b_prime, c_prime, e_prime, params),
            _ => return None,
        };
        let p = polarity.sign();
        let v_bp = node_voltage(&self.sol_np1, b_prime);
        let v_cp = node_voltage(&self.sol_np1, c_prime);
        let v_ep = node_voltage(&self.sol_np1, e_prime);
        let eval = eval_bjt_intrinsic(params, T_NOM_K, p * (v_bp - v_ep), p * (v_bp - v_cp));
        let i_c = p * (eval.i_ct.val - eval.i_bc.val);
        let i_b = p * (eval.i_be.val + eval.i_bv_ebo.val + eval.i_bc.val);
        let i_e = -(i_c + i_b);
        Some((i_b, i_c, i_e))
    }

    /// Returns the committed [`DcMotorRuntimeState`] for `dev_idx`.
    pub fn dc_motor_runtime_state(&self, dev_idx: usize) -> Option<DcMotorRuntimeState> {
        let motor_slot = match *self.devices.get(dev_idx)? {
            DeviceInstance::DcMotorBrushed { motor_slot, .. } => motor_slot,
            _ => return None,
        };
        self.motor_states.get(motor_slot).copied()
    }

    /// Requests exactly one `BDF-1` refresh micro-step on the next [`Self::step`].
    pub fn trigger_bdf1_refresh(&mut self) {
        self.force_single_bdf1_refresh = true;
    }

    /// Updates a bench supply's voltage setpoint in place (zero-alloc).
    /// Returns `false` for non-bench devices or non-finite setpoints.
    pub fn set_bench_supply_voltage(&mut self, dev_idx: usize, v_set_v: f64) -> bool {
        if !v_set_v.is_finite() {
            return false;
        }
        if let Some(DeviceInstance::BenchSupplyVariableDc { v_set_v: slot, .. }) =
            self.devices.get_mut(dev_idx)
        {
            *slot = v_set_v;
            true
        } else {
            false
        }
    }

    /// Updates a bench supply's current limit in place (zero-alloc).
    /// Returns `false` for non-bench devices or non-finite / non-positive limits.
    pub fn set_bench_supply_current_limit(&mut self, dev_idx: usize, i_limit_a: f64) -> bool {
        if !i_limit_a.is_finite() || i_limit_a <= 0.0 {
            return false;
        }
        if let Some(DeviceInstance::BenchSupplyVariableDc {
            i_limit_a: slot, ..
        }) = self.devices.get_mut(dev_idx)
        {
            *slot = i_limit_a;
            true
        } else {
            false
        }
    }

    /// Toggles a tactile SPST switch, capturing the current conductance as
    /// `g_start` and ramping to the new target over `DEFAULT_SWITCH_RAMP_FS`.
    /// Idempotent when the switch is already in the requested state.
    pub fn set_switch_spst_closed(&mut self, dev_idx: usize, closed: bool) -> bool {
        let Some(dev) = self.devices.get(dev_idx) else {
            return false;
        };
        let DeviceInstance::SwitchTactileSpst {
            closed: current,
            r_on_ohm,
            r_contact_pos,
            r_contact_neg,
            ramp_start_fs,
            ramp_end_fs,
            g_start,
            ..
        } = *dev
        else {
            return false;
        };
        if current == closed {
            return true;
        }
        let captured = switch_spst_conductance(
            current,
            r_on_ohm,
            r_contact_pos,
            r_contact_neg,
            ramp_start_fs,
            ramp_end_fs,
            g_start,
            self.island_time_fs,
            0.0,
            self.active_branch_gmin,
        );
        let ramp_end = self
            .island_time_fs
            .saturating_add(u128::from(DEFAULT_SWITCH_RAMP_FS));
        if let Some(DeviceInstance::SwitchTactileSpst {
            closed: target,
            ramp_start_fs: rs,
            ramp_end_fs: re,
            g_start: gs,
            ..
        }) = self.devices.get_mut(dev_idx)
        {
            *target = closed;
            *rs = self.island_time_fs;
            *re = ramp_end;
            *gs = captured;
        } else {
            return false;
        }
        let _ = self.breakpoints.schedule(ramp_end, self.island_time_fs);
        self.current_dt_fs = self
            .current_dt_fs
            .min((DEFAULT_SWITCH_RAMP_FS / 20).max(DT_MIN_FS));
        true
    }

    /// Throws a SPDT switch to `throw` (`0` = A, `1` = B), capturing both leg
    /// conductances as `g_a_start` / `g_b_start` and ramping over
    /// `DEFAULT_SWITCH_RAMP_FS`. Idempotent when already on that throw;
    /// returns `false` for `throw > 1` or non-SPDT devices.
    pub fn set_switch_spdt_throw(&mut self, dev_idx: usize, throw: u8) -> bool {
        if throw > 1 {
            return false;
        }
        let throw_a = throw == 0;
        let Some(dev) = self.devices.get(dev_idx) else {
            return false;
        };
        let DeviceInstance::SwitchSpdt {
            throw_a: current,
            r_on_ohm,
            r_contact_a,
            r_contact_b,
            ramp_start_fs,
            ramp_end_fs,
            g_a_start,
            g_b_start,
            ..
        } = *dev
        else {
            return false;
        };
        if current == throw_a {
            return true;
        }
        let (captured_a, captured_b) = switch_spdt_leg_conductances(
            current,
            r_on_ohm,
            r_contact_a,
            r_contact_b,
            ramp_start_fs,
            ramp_end_fs,
            g_a_start,
            g_b_start,
            self.island_time_fs,
            0.0,
            self.active_branch_gmin,
        );
        let ramp_end = self
            .island_time_fs
            .saturating_add(u128::from(DEFAULT_SWITCH_RAMP_FS));
        if let Some(DeviceInstance::SwitchSpdt {
            throw_a: target,
            ramp_start_fs: rs,
            ramp_end_fs: re,
            g_a_start: ga,
            g_b_start: gb,
            ..
        }) = self.devices.get_mut(dev_idx)
        {
            *target = throw_a;
            *rs = self.island_time_fs;
            *re = ramp_end;
            *ga = captured_a;
            *gb = captured_b;
        } else {
            return false;
        }
        let _ = self.breakpoints.schedule(ramp_end, self.island_time_fs);
        self.current_dt_fs = self
            .current_dt_fs
            .min((DEFAULT_SWITCH_RAMP_FS / 20).max(DT_MIN_FS));
        true
    }

    /// Updates a 3-pin potentiometer's normalized wiper position in place (zero-alloc).
    pub fn set_potentiometer_wiper(&mut self, dev_idx: usize, new_alpha: f64) -> bool {
        if let Some(DeviceInstance::Potentiometer3Pin { alpha, .. }) = self.devices.get_mut(dev_idx)
        {
            *alpha = new_alpha;
            true
        } else {
            false
        }
    }

    /// Updates a voltage source waveform in place (zero-alloc) and schedules
    /// any future `PiecewiseStep` edge breakpoints.
    pub fn set_source_waveform(&mut self, dev_idx: usize, new_waveform: VoltageWaveform) -> bool {
        if let Some(DeviceInstance::BatteryDcWithEsr { waveform, .. }) =
            self.devices.get_mut(dev_idx)
        {
            *waveform = new_waveform;
            if let VoltageWaveform::PiecewiseStep {
                t_start_fs,
                t_rise_fs,
                ..
            } = new_waveform
            {
                let _ = self.breakpoints.schedule(t_start_fs, self.island_time_fs);
                if t_rise_fs > 0 {
                    let t_end = t_start_fs.saturating_add(u128::from(t_rise_fs));
                    let _ = self.breakpoints.schedule(t_end, self.island_time_fs);
                }
            }
            true
        } else {
            false
        }
    }

    /// Resets all stored energy states and solution vectors to Cold-Start (`Q = 0`, `Phi = 0`)
    /// without allocating.
    pub fn reset_physical_state(&mut self) {
        self.status = IslandStatus::RunningNominal;
        self.active_branch_gmin = self.nominal_branch_gmin;
        self.tier2_phase = Tier2RecoveryPhase::Inactive;
        self.tier2_recovery_steps = 0;

        self.cap_states.fill(CapacitorBranchState::default());
        self.cap_stage1.fill(CapacitorBranchState::default());
        self.cap_stage2.fill(CapacitorBranchState::default());
        self.cshunt_states.fill(CapacitorBranchState::default());
        self.cshunt_stage1.fill(CapacitorBranchState::default());
        self.cshunt_stage2.fill(CapacitorBranchState::default());
        self.ind_states.fill(InductorBranchState::default());
        self.ind_stage1.fill(InductorBranchState::default());
        self.ind_stage2.fill(InductorBranchState::default());
        self.motor_states.fill(DcMotorRuntimeState::default());
        self.motor_stage1.fill(DcMotorRuntimeState::default());
        self.motor_stage2.fill(DcMotorRuntimeState::default());
        self.junc_v_ref.fill(0.0);
        for dev in &mut self.devices {
            match dev {
                DeviceInstance::SwitchTactileSpst {
                    ramp_start_fs,
                    ramp_end_fs,
                    ..
                } => {
                    *ramp_start_fs = 0;
                    *ramp_end_fs = 0;
                }
                DeviceInstance::SwitchSpdt {
                    ramp_start_fs,
                    ramp_end_fs,
                    ..
                } => {
                    *ramp_start_fs = 0;
                    *ramp_end_fs = 0;
                }
                _ => {}
            }
        }

        self.sol_n.fill(0.0);
        self.sol_gamma.fill(0.0);
        self.sol_np1.fill(0.0);
        self.newton_x.fill(0.0);
        self.newton_row_scale.fill(0.0);
        self.cand_sol_gamma.fill(0.0);
        self.cand_sol_np1.fill(0.0);

        self.cold_start_t0_fs = self.island_time_fs;
        self.last_step_t_n_fs = self.island_time_fs;
        self.last_step_dt_fs = 0;
        self.breakpoints.clear();

        if self.startup_ramp_fs > 0 {
            self.force_single_bdf1_refresh = false;
            let ramp_end = self
                .cold_start_t0_fs
                .saturating_add(u128::from(self.startup_ramp_fs));
            let _ = self.breakpoints.schedule(ramp_end, self.island_time_fs);
            let ramp_cap = (self.startup_ramp_fs / 20).max(DT_MIN_FS);
            self.current_dt_fs = self.initial_dt_fs.min(ramp_cap).clamp(DT_MIN_FS, DT_MAX_FS);
        } else {
            // Instantaneous Heaviside step at t = 0+: synchronize initial KCL/rates
            // with one 10 ps BDF-1 micro-step to avoid Trapezoidal ringing on Step 0.
            self.force_single_bdf1_refresh = true;
            self.current_dt_fs = DT_MIN_FS;
        }

        // Schedule breakpoints for all PiecewiseStep voltage sources.
        for dev in &self.devices {
            if let DeviceInstance::BatteryDcWithEsr {
                waveform:
                    VoltageWaveform::PiecewiseStep {
                        t_start_fs,
                        t_rise_fs,
                        ..
                    },
                ..
            } = *dev
            {
                let _ = self.breakpoints.schedule(t_start_fs, self.island_time_fs);
                if t_rise_fs > 0 {
                    let t_end = t_start_fs.saturating_add(u128::from(t_rise_fs));
                    let _ = self.breakpoints.schedule(t_end, self.island_time_fs);
                }
            }
        }
    }

    /// Evaluates MNA variable `var_idx` at `t_query_fs` using the `O(1)` quadratic
    /// Dense Output polynomial over the last accepted step (`SPEC.md` §2.C & §5.A.2).
    ///
    /// Performs integer `u128` subtraction before any `f64` conversion so timestamps
    /// above `2^53 fs` (~9 s) retain full resolution.
    pub fn eval_dense_output(&self, var_idx: usize, t_query_fs: u128) -> f64 {
        let Some(&y_np1) = self.sol_np1.get(var_idx) else {
            return 0.0;
        };
        if self.last_step_dt_fs == 0 {
            return y_np1;
        }
        let y_n = self.sol_n.get(var_idx).copied().unwrap_or(0.0);
        if t_query_fs <= self.last_step_t_n_fs {
            return y_n;
        }
        let delta_fs = t_query_fs - self.last_step_t_n_fs;
        if delta_fs >= u128::from(self.last_step_dt_fs) {
            return y_np1;
        }
        let y_gamma = self.sol_gamma.get(var_idx).copied().unwrap_or(y_n);
        let theta = (delta_fs as f64) / (self.last_step_dt_fs as f64);
        let gamma = TR_BDF2_GAMMA;
        let a2 =
            (gamma * (y_np1 - y_gamma) - (1.0 - gamma) * (y_gamma - y_n)) / (gamma * (1.0 - gamma));
        let a1 = (y_np1 - y_n) - a2;
        y_n + theta * (a1 + theta * a2)
    }

    fn enter_fault_paused(&mut self, err: NewtonStageError) -> IslandStepError {
        self.active_branch_gmin = self.nominal_branch_gmin;
        self.tier2_phase = Tier2RecoveryPhase::Inactive;
        self.tier2_recovery_steps = 0;
        self.sync_committed_junction_refs();
        self.status = IslandStatus::FaultPaused {
            offending_device: err.offending_device,
            code: err.code,
        };
        IslandStepError::FaultPaused(err.code)
    }

    fn sync_committed_junction_refs(&mut self) {
        for dev in &self.devices {
            dev.seed_junction_refs(&self.sol_np1, &mut self.junc_v_ref);
        }
    }

    fn solve_bdf1_stage(&mut self, t_end_fs: u128, dt_sec: f64) -> Result<usize, NewtonStageError> {
        let cfg = StageEvalConfig {
            stage: IntegrationStage::Bdf1 {
                alpha_bdf1: 1.0 / dt_sec,
            },
            t_base_fs: t_end_fs,
            substep_offset_fs: 0.0,
            cold_start_t0_fs: self.cold_start_t0_fs,
            startup_ramp_fs: self.startup_ramp_fs,
            active_branch_gmin: self.active_branch_gmin,
            cshunt_f: self.cshunt_f,
            num_nodes: self.num_nodes,
            max_newton_iters: self.max_newton_iters,
        };
        solve_stage_newton(
            cfg,
            &self.devices,
            &self.device_entities,
            &self.floating_pin_nodes,
            &mut self.linear_workspace,
            &mut self.newton_x,
            &mut self.newton_row_scale,
            &mut self.junc_v_ref,
            &self.sol_np1,
            &mut self.cand_sol_np1,
            &self.cap_states,
            &self.cap_states,
            &mut self.cap_stage2,
            &self.cshunt_states,
            &self.cshunt_states,
            &mut self.cshunt_stage2,
            &self.ind_states,
            &self.ind_states,
            &mut self.ind_stage2,
            &self.motor_states,
            &self.motor_states,
            &mut self.motor_stage2,
            &self.motor_omega_rows,
        )
    }

    fn commit_bdf1_step(&mut self, t_start_fs: u128, t_end_fs: u128, dt_fs: u64) {
        // Seed Stage-1 solution linearly so quadratic Dense Output
        // collapses identically to linear interpolation (`a2 == 0`).
        for ((g, &yn), &ynp1) in self
            .cand_sol_gamma
            .iter_mut()
            .zip(self.sol_np1.iter())
            .zip(self.cand_sol_np1.iter())
        {
            *g = yn + TR_BDF2_GAMMA * (ynp1 - yn);
        }
        // Trapezoidal rotor-angle advance from the committed history.
        let dt_sec = dt_fs_to_sec(dt_fs);
        for (hist, next) in self.motor_states.iter().zip(self.motor_stage2.iter_mut()) {
            next.rotor_angle_rad = (hist.rotor_angle_rad
                + 0.5 * (hist.omega_rad_s + next.omega_rad_s) * dt_sec)
                .rem_euclid(std::f64::consts::TAU);
        }
        self.sol_n.copy_from_slice(&self.sol_np1);
        self.sol_gamma.copy_from_slice(&self.cand_sol_gamma);
        self.sol_np1.copy_from_slice(&self.cand_sol_np1);
        self.cap_states.copy_from_slice(&self.cap_stage2);
        self.cshunt_states.copy_from_slice(&self.cshunt_stage2);
        self.ind_states.copy_from_slice(&self.ind_stage2);
        self.motor_states.copy_from_slice(&self.motor_stage2);
        self.sync_committed_junction_refs();

        self.last_step_t_n_fs = t_start_fs;
        self.last_step_dt_fs = dt_fs;
        self.island_time_fs = t_end_fs;
        self.breakpoints.prune_up_to(t_end_fs);
        self.force_single_bdf1_refresh = false;
    }

    fn run_tier2_escalation(
        &mut self,
        dt_fs: u64,
        try_nominal_bdf1_first: bool,
        start_rung: usize,
        base_retries: usize,
        initial_err: NewtonStageError,
    ) -> Result<StepOutcome, IslandStepError> {
        if initial_err.non_finite_input || self.tier2_recovery_steps >= MAX_TIER2_RECOVERY_STEPS {
            return Err(self.enter_fault_paused(initial_err));
        }

        let t_start_fs = self.island_time_fs;
        let t_end_fs = t_start_fs.saturating_add(u128::from(dt_fs));
        let dt_sec = dt_fs_to_sec(dt_fs);
        let mut last_err = initial_err;
        self.status = IslandStatus::RecoveryDampedOrBdf1;

        if try_nominal_bdf1_first {
            self.active_branch_gmin = self.nominal_branch_gmin;
            match self.solve_bdf1_stage(t_end_fs, dt_sec) {
                Ok(iters) => {
                    self.commit_bdf1_step(t_start_fs, t_end_fs, dt_fs);
                    self.tier2_phase = Tier2RecoveryPhase::Inactive;
                    self.tier2_recovery_steps = 0;
                    self.status = IslandStatus::RunningNominal;
                    self.current_dt_fs = dt_fs.saturating_mul(2).clamp(DT_MIN_FS, DT_MAX_FS);
                    return Ok(StepOutcome {
                        t_start_fs,
                        t_end_fs,
                        dt_fs,
                        used_bdf1_refresh: true,
                        lte_ratio: 0.0,
                        newton_iters: iters,
                        retries: base_retries,
                    });
                }
                Err(err) => {
                    last_err = err;
                    if err.non_finite_input {
                        return Err(self.enter_fault_paused(err));
                    }
                }
            }
        }

        for (idx, &gmin) in TIER2_GMIN_LADDER.iter().enumerate().skip(start_rung) {
            if gmin <= self.nominal_branch_gmin {
                continue;
            }
            self.active_branch_gmin = gmin;
            match self.solve_bdf1_stage(t_end_fs, dt_sec) {
                Ok(iters) => {
                    self.commit_bdf1_step(t_start_fs, t_end_fs, dt_fs);
                    self.tier2_recovery_steps = self.tier2_recovery_steps.saturating_add(1);
                    self.tier2_phase = Tier2RecoveryPhase::SteppingDown { ladder_idx: idx };
                    self.status = IslandStatus::RecoveryDampedOrBdf1;
                    self.current_dt_fs = DT_MIN_FS;
                    return Ok(StepOutcome {
                        t_start_fs,
                        t_end_fs,
                        dt_fs,
                        used_bdf1_refresh: true,
                        lte_ratio: 0.0,
                        newton_iters: iters,
                        retries: base_retries,
                    });
                }
                Err(err) => {
                    last_err = err;
                    if err.non_finite_input {
                        return Err(self.enter_fault_paused(err));
                    }
                }
            }
        }

        Err(self.enter_fault_paused(last_err))
    }

    /// Advances the island by one accepted adaptive `TR-BDF2` step (or one
    /// `BDF-1` refresh / Tier-2 recovery micro-step when active).
    ///
    /// Performs zero heap allocations. If convergence fails past Tier-2
    /// recovery, the island restores `active_branch_gmin` and transitions
    /// cleanly to `IslandStatus::FaultPaused` without panicking.
    pub fn step(&mut self) -> Result<StepOutcome, IslandStepError> {
        if let IslandStatus::FaultPaused { code, .. } = self.status {
            return Err(IslandStepError::FaultPaused(code));
        }
        if self.config_invalid {
            return Err(self.enter_fault_paused(NewtonStageError {
                code: FaultCode::SingularJacobianMatrix,
                offending_device: None,
                non_finite_input: false,
            }));
        }

        let dim = self.linear_workspace.dim();
        let buffers_consistent = self.sol_n.len() == dim
            && self.sol_gamma.len() == dim
            && self.sol_np1.len() == dim
            && self.newton_x.len() == dim
            && self.newton_row_scale.len() == dim
            && self.cand_sol_gamma.len() == dim
            && self.cand_sol_np1.len() == dim
            && self.cshunt_states.len() == self.num_nodes
            && self.cshunt_stage1.len() == self.num_nodes
            && self.cshunt_stage2.len() == self.num_nodes
            && self.device_entities.len() == self.devices.len()
            && self.cap_stage1.len() == self.cap_states.len()
            && self.cap_stage2.len() == self.cap_states.len()
            && self.ind_stage1.len() == self.ind_states.len()
            && self.ind_stage2.len() == self.ind_states.len()
            && self.motor_stage1.len() == self.motor_states.len()
            && self.motor_stage2.len() == self.motor_states.len();
        if !buffers_consistent {
            return Err(self.enter_fault_paused(NewtonStageError {
                code: FaultCode::SingularJacobianMatrix,
                offending_device: None,
                non_finite_input: false,
            }));
        }
        if dim == 0 {
            let dt_fs = self.breakpoints.clamp_dt(
                self.island_time_fs,
                self.current_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS),
                DT_MIN_FS,
            );
            let t_start_fs = self.island_time_fs;
            let t_end_fs = t_start_fs.saturating_add(u128::from(dt_fs));
            self.last_step_t_n_fs = t_start_fs;
            self.last_step_dt_fs = dt_fs;
            self.island_time_fs = t_end_fs;
            self.breakpoints.prune_up_to(t_end_fs);
            let used_bdf1_refresh = self.force_single_bdf1_refresh;
            self.force_single_bdf1_refresh = false;
            return Ok(StepOutcome {
                t_start_fs,
                t_end_fs,
                dt_fs,
                used_bdf1_refresh,
                lte_ratio: 0.0,
                newton_iters: 0,
                retries: 0,
            });
        }

        // Tier-2 ramp-down and nominal-Gmin derivative-refresh phases.
        match self.tier2_phase {
            Tier2RecoveryPhase::Inactive => {}
            Tier2RecoveryPhase::SteppingDown { ladder_idx } => {
                let dt_fs = self
                    .breakpoints
                    .clamp_dt(self.island_time_fs, DT_MIN_FS, DT_MIN_FS);
                let t_start_fs = self.island_time_fs;
                let t_end_fs = t_start_fs.saturating_add(u128::from(dt_fs));
                let dt_sec = dt_fs_to_sec(dt_fs);
                let next_idx = ladder_idx
                    .checked_sub(1)
                    .filter(|&i| TIER2_GMIN_LADDER[i] > self.nominal_branch_gmin);
                let target_gmin = match next_idx {
                    Some(i) => TIER2_GMIN_LADDER[i],
                    None => self.nominal_branch_gmin,
                };
                self.active_branch_gmin = target_gmin;
                return match self.solve_bdf1_stage(t_end_fs, dt_sec) {
                    Ok(iters) => {
                        self.commit_bdf1_step(t_start_fs, t_end_fs, dt_fs);
                        self.tier2_phase = match next_idx {
                            Some(lower) => Tier2RecoveryPhase::SteppingDown { ladder_idx: lower },
                            None => Tier2RecoveryPhase::FinalNominalBdf1Refresh,
                        };
                        self.status = IslandStatus::RecoveryDampedOrBdf1;
                        self.current_dt_fs = DT_MIN_FS;
                        Ok(StepOutcome {
                            t_start_fs,
                            t_end_fs,
                            dt_fs,
                            used_bdf1_refresh: true,
                            lte_ratio: 0.0,
                            newton_iters: iters,
                            retries: 0,
                        })
                    }
                    Err(err) => self.run_tier2_escalation(dt_fs, false, ladder_idx, 1, err),
                };
            }
            Tier2RecoveryPhase::FinalNominalBdf1Refresh => {
                let dt_fs = self
                    .breakpoints
                    .clamp_dt(self.island_time_fs, DT_MIN_FS, DT_MIN_FS);
                let t_start_fs = self.island_time_fs;
                let t_end_fs = t_start_fs.saturating_add(u128::from(dt_fs));
                let dt_sec = dt_fs_to_sec(dt_fs);
                self.active_branch_gmin = self.nominal_branch_gmin;
                return match self.solve_bdf1_stage(t_end_fs, dt_sec) {
                    Ok(iters) => {
                        self.commit_bdf1_step(t_start_fs, t_end_fs, dt_fs);
                        self.tier2_phase = Tier2RecoveryPhase::Inactive;
                        self.tier2_recovery_steps = 0;
                        self.status = IslandStatus::RunningNominal;
                        self.current_dt_fs = dt_fs.saturating_mul(2).clamp(DT_MIN_FS, DT_MAX_FS);
                        Ok(StepOutcome {
                            t_start_fs,
                            t_end_fs,
                            dt_fs,
                            used_bdf1_refresh: true,
                            lte_ratio: 0.0,
                            newton_iters: iters,
                            retries: 0,
                        })
                    }
                    Err(err) => self.run_tier2_escalation(dt_fs, false, 0, 1, err),
                };
            }
        }

        // DAE-consistent single BDF-1 refresh micro-step departing any
        // instantaneous PiecewiseStep edge (t_start_fs > cold_start_t0_fs).
        let auto_step_edge_bdf1 = !self.force_single_bdf1_refresh
            && self.island_time_fs > self.cold_start_t0_fs
            && self
                .devices
                .iter()
                .any(|d| d.has_instant_step_at(self.island_time_fs));
        let use_bdf1_refresh = self.force_single_bdf1_refresh || auto_step_edge_bdf1;

        let mut last_err = NewtonStageError {
            code: FaultCode::NewtonDivergenceAtMinDt,
            offending_device: None,
            non_finite_input: false,
        };
        let mut trial_dt_fs = if use_bdf1_refresh {
            self.current_dt_fs
                .clamp(DT_MIN_FS, DEFAULT_BDF1_REFRESH_DT_FS)
        } else {
            self.current_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS)
        };

        for attempt in 0..MAX_STEP_RETRIES {
            let dt_fs = self
                .breakpoints
                .clamp_dt(self.island_time_fs, trial_dt_fs, DT_MIN_FS);
            let clamped_by_bp = dt_fs < trial_dt_fs;
            let dt_sec = dt_fs_to_sec(dt_fs);
            let t_start_fs = self.island_time_fs;
            let t_end_fs = t_start_fs.saturating_add(u128::from(dt_fs));

            if use_bdf1_refresh {
                match self.solve_bdf1_stage(t_end_fs, dt_sec) {
                    Ok(iters) => {
                        self.commit_bdf1_step(t_start_fs, t_end_fs, dt_fs);
                        self.status = IslandStatus::RunningNominal;
                        self.current_dt_fs = dt_fs.saturating_mul(2).clamp(DT_MIN_FS, DT_MAX_FS);

                        return Ok(StepOutcome {
                            t_start_fs,
                            t_end_fs,
                            dt_fs,
                            used_bdf1_refresh: true,
                            lte_ratio: 0.0,
                            newton_iters: iters,
                            retries: attempt,
                        });
                    }
                    Err(err) => {
                        last_err = err;
                        if err.non_finite_input {
                            return Err(self.enter_fault_paused(err));
                        }
                        if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                            return self.run_tier2_escalation(dt_fs, false, 0, attempt + 1, err);
                        }
                        self.status = IslandStatus::RecoveryDampedOrBdf1;
                        trial_dt_fs = (dt_fs / 4).min(dt_fs.saturating_sub(1)).max(DT_MIN_FS);
                        continue;
                    }
                }
            }

            // Nominal TR-BDF2: Stage 1 (Trapezoidal on [t_n, t_n + gamma * dt]).
            let alpha_int = TR_BDF2_JACOBIAN_SCALE / dt_sec;
            let cfg_s1 = StageEvalConfig {
                stage: IntegrationStage::TrBdf2Stage1 { alpha_int },
                t_base_fs: t_start_fs,
                substep_offset_fs: FemtoClock::stage1_offset_fs(dt_fs),
                cold_start_t0_fs: self.cold_start_t0_fs,
                startup_ramp_fs: self.startup_ramp_fs,
                active_branch_gmin: self.active_branch_gmin,
                cshunt_f: self.cshunt_f,
                num_nodes: self.num_nodes,
                max_newton_iters: self.max_newton_iters,
            };

            let iters_s1 = match solve_stage_newton(
                cfg_s1,
                &self.devices,
                &self.device_entities,
                &self.floating_pin_nodes,
                &mut self.linear_workspace,
                &mut self.newton_x,
                &mut self.newton_row_scale,
                &mut self.junc_v_ref,
                &self.sol_np1,
                &mut self.cand_sol_gamma,
                &self.cap_states,
                &self.cap_states,
                &mut self.cap_stage1,
                &self.cshunt_states,
                &self.cshunt_states,
                &mut self.cshunt_stage1,
                &self.ind_states,
                &self.ind_states,
                &mut self.ind_stage1,
                &self.motor_states,
                &self.motor_states,
                &mut self.motor_stage1,
                &self.motor_omega_rows,
            ) {
                Ok(iters) => iters,
                Err(err) => {
                    last_err = err;
                    if err.non_finite_input {
                        return Err(self.enter_fault_paused(err));
                    }
                    if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                        return self.run_tier2_escalation(dt_fs, true, 0, attempt + 1, err);
                    }
                    self.status = IslandStatus::RecoveryDampedOrBdf1;
                    trial_dt_fs = (dt_fs / 4).min(dt_fs.saturating_sub(1)).max(DT_MIN_FS);
                    continue;
                }
            };

            // Nominal TR-BDF2: Stage 2 (BDF2 difference form at t_{n+1}).
            let cfg_s2 = StageEvalConfig {
                stage: IntegrationStage::TrBdf2Stage2 {
                    alpha_int,
                    c0_over_dt: TR_BDF2_C0 / dt_sec,
                },
                t_base_fs: t_end_fs,
                substep_offset_fs: 0.0,
                cold_start_t0_fs: self.cold_start_t0_fs,
                startup_ramp_fs: self.startup_ramp_fs,
                active_branch_gmin: self.active_branch_gmin,
                cshunt_f: self.cshunt_f,
                num_nodes: self.num_nodes,
                max_newton_iters: self.max_newton_iters,
            };

            let iters_s2 = match solve_stage_newton(
                cfg_s2,
                &self.devices,
                &self.device_entities,
                &self.floating_pin_nodes,
                &mut self.linear_workspace,
                &mut self.newton_x,
                &mut self.newton_row_scale,
                &mut self.junc_v_ref,
                &self.cand_sol_gamma,
                &mut self.cand_sol_np1,
                &self.cap_states,
                &self.cap_stage1,
                &mut self.cap_stage2,
                &self.cshunt_states,
                &self.cshunt_stage1,
                &mut self.cshunt_stage2,
                &self.ind_states,
                &self.ind_stage1,
                &mut self.ind_stage2,
                &self.motor_states,
                &self.motor_stage1,
                &mut self.motor_stage2,
                &self.motor_omega_rows,
            ) {
                Ok(iters) => iters,
                Err(err) => {
                    last_err = err;
                    if err.non_finite_input {
                        return Err(self.enter_fault_paused(err));
                    }
                    if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                        return self.run_tier2_escalation(dt_fs, true, 0, attempt + 1, err);
                    }
                    self.status = IslandStatus::RecoveryDampedOrBdf1;
                    trial_dt_fs = (dt_fs / 4).min(dt_fs.saturating_sub(1)).max(DT_MIN_FS);
                    continue;
                }
            };

            let r_lte = compute_conservative_lte_ratio(
                dt_sec,
                &self.cap_states,
                &self.cap_stage1,
                &self.cap_stage2,
                self.cshunt_f,
                &self.cshunt_states,
                &self.cshunt_stage1,
                &self.cshunt_stage2,
                &self.ind_states,
                &self.ind_stage1,
                &self.ind_stage2,
                &self.motor_states,
                &self.motor_stage1,
                &self.motor_stage2,
            );

            if !r_lte.is_finite() || (r_lte > 1.0 && dt_fs > DT_MIN_FS) {
                if !r_lte.is_finite() && dt_fs <= DT_MIN_FS {
                    return Err(self.enter_fault_paused(NewtonStageError {
                        code: FaultCode::NewtonDivergenceAtMinDt,
                        offending_device: None,
                        non_finite_input: true,
                    }));
                }
                trial_dt_fs = if !r_lte.is_finite() {
                    (dt_fs / 4).min(dt_fs.saturating_sub(1)).max(DT_MIN_FS)
                } else {
                    let scale = (0.9 * r_lte.powf(-1.0 / 3.0)).clamp(0.2, 0.5);
                    dt_sec_to_fs_clamped(dt_sec * scale)
                        .min(dt_fs.saturating_sub(1))
                        .max(DT_MIN_FS)
                };
                continue;
            }

            // Step accepted: commit history and solution buffers.
            // 3-point quadrature rotor-angle advance (`SPEC.md` §2.C).
            for ((hist, stage1), stage2) in self
                .motor_states
                .iter()
                .zip(self.motor_stage1.iter())
                .zip(self.motor_stage2.iter_mut())
            {
                stage2.rotor_angle_rad = (hist.rotor_angle_rad
                    + dt_sec
                        * (QUAD_W0 * hist.omega_rad_s
                            + QUAD_W_GAMMA * stage1.omega_rad_s
                            + QUAD_W1 * stage2.omega_rad_s))
                    .rem_euclid(std::f64::consts::TAU);
            }
            self.sol_n.copy_from_slice(&self.sol_np1);
            self.sol_gamma.copy_from_slice(&self.cand_sol_gamma);
            self.sol_np1.copy_from_slice(&self.cand_sol_np1);
            self.cap_states.copy_from_slice(&self.cap_stage2);
            self.cshunt_states.copy_from_slice(&self.cshunt_stage2);
            self.ind_states.copy_from_slice(&self.ind_stage2);
            self.motor_states.copy_from_slice(&self.motor_stage2);
            self.sync_committed_junction_refs();

            self.last_step_t_n_fs = t_start_fs;
            self.last_step_dt_fs = dt_fs;
            self.island_time_fs = t_end_fs;
            self.breakpoints.prune_up_to(t_end_fs);

            let scale = if r_lte == 0.0 {
                3.0
            } else {
                (0.9 * r_lte.powf(-1.0 / 3.0)).clamp(0.2, 3.0)
            };
            let dt_predicted = dt_sec_to_fs_clamped(dt_sec * scale);
            // Preserve step-size momentum when landing on a breakpoint via a tiny remainder.
            self.current_dt_fs = if clamped_by_bp && scale >= 1.0 {
                dt_predicted.max(trial_dt_fs).clamp(DT_MIN_FS, DT_MAX_FS)
            } else {
                dt_predicted
            };
            self.status = IslandStatus::RunningNominal;

            return Ok(StepOutcome {
                t_start_fs,
                t_end_fs,
                dt_fs,
                used_bdf1_refresh: false,
                lte_ratio: r_lte,
                newton_iters: iters_s1 + iters_s2,
                retries: attempt,
            });
        }

        Err(self.enter_fault_paused(last_err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::{FS_PER_SEC, TR_BDF2_C1};

    fn advance_until(island: &mut MnaIsland, t_target_fs: u128, max_steps: usize) -> usize {
        let mut steps = 0;
        while island.island_time_fs < t_target_fs {
            assert!(steps < max_steps, "exceeded max_steps={max_steps}");
            let remaining = t_target_fs - island.island_time_fs;
            if remaining < u128::from(island.current_dt_fs) {
                let _ = island
                    .breakpoints
                    .schedule(t_target_fs, island.island_time_fs);
            }
            let res = island.step();
            assert!(
                res.is_ok(),
                "step failed at t={}: {res:?}",
                island.island_time_fs
            );
            steps += 1;
        }
        steps
    }

    #[test]
    fn analytical_rc_instant_step_accuracy() {
        // R = 1 kOhm, C = 1 uF => tau = 1 ms; V = 5 V, startup_ramp_fs = 0 (Heaviside step).
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 50_000_000_000, // 50 us
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        let n_src = NetId(1);
        let n_cap = NetId(2);
        b.add_battery_dc_with_esr(n_src, NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_resistor(n_src, n_cap, 1_000.0, 0.0, 0.0);
        let cap_slot = b.add_capacitor(n_cap, NetId(0), 1e-6, 0.0, 0.0);
        let mut island = b.build();
        assert!(island.force_single_bdf1_refresh);

        // First step must be the 10 ps BDF-1 consistency refresh.
        let first = island.step();
        assert!(first.is_ok());
        if let Ok(o) = first {
            assert!(o.used_bdf1_refresh);
            assert_eq!(o.dt_fs, DT_MIN_FS);
        }
        assert!(!island.force_single_bdf1_refresh);

        let tau_fs = 1_000_000_000_000u128; // 1 ms
        let mut max_rel_err = 0.0_f64;
        for k in 1..=5u128 {
            let t_target = k * tau_fs;
            advance_until(&mut island, t_target, 50_000);
            let t_sec = t_target as f64 / FS_PER_SEC as f64;
            let expected = 5.0 * (1.0 - (-t_sec / 1e-3).exp());
            let v_c = island.cap_state(cap_slot).unwrap_or_default().dv;
            let rel_err = (v_c - expected).abs() / expected;
            max_rel_err = max_rel_err.max(rel_err);
        }
        assert!(
            max_rel_err <= 1e-3,
            "RC instant step max relative error {max_rel_err} exceeded 0.1%"
        );
    }

    #[test]
    fn analytical_rc_cold_start_ramp_and_schur_equivalence() {
        let ramp_fs = DEFAULT_STARTUP_RAMP_FS; // 20 us
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: ramp_fs,
            initial_dt_fs: 1_000_000_000, // 1 us
            max_newton_iters: 30,
        };

        // Schur-folded capacitor with R_s = 0.16 Ohm vs explicit 2-node reference.
        let mut b_schur = IslandBuilder::new(1, NetId(0), cfg);
        let n1 = NetId(1);
        let n2 = NetId(2);
        b_schur.add_battery_dc_with_esr(n1, NetId(0), 5.0, 1.5, 0.0, 0.0);
        b_schur.add_resistor(n1, n2, 100.0, 0.0, 0.0);
        let cap_schur = b_schur.add_capacitor(n2, NetId(0), 1e-6, 0.08, 0.08);
        let mut island_schur = b_schur.build();
        assert!(!island_schur.force_single_bdf1_refresh);
        assert_eq!(
            island_schur.breakpoints.peek_next(),
            Some(u128::from(ramp_fs))
        );

        let mut b_ref = IslandBuilder::new(2, NetId(0), cfg);
        let r1 = NetId(1);
        let r2 = NetId(2);
        let r_int = NetId(3);
        b_ref.add_battery_dc_with_esr(r1, NetId(0), 5.0, 1.5, 0.0, 0.0);
        b_ref.add_resistor(r1, r2, 100.0, 0.0, 0.0);
        b_ref.add_resistor(r2, r_int, 0.16, 0.0, 0.0);
        let cap_ref = b_ref.add_capacitor(r_int, NetId(0), 1e-6, 0.0, 0.0);
        let mut island_ref = b_ref.build();

        // Advance cleanly to ramp end (20 us) and verify smooth ramp start + exact hit.
        advance_until(&mut island_schur, u128::from(ramp_fs), 5_000);
        advance_until(&mut island_ref, u128::from(ramp_fs), 5_000);
        assert_eq!(island_schur.island_time_fs, u128::from(ramp_fs));

        let v_schur_20u = island_schur.cap_state(cap_schur).unwrap_or_default().dv;
        let v_ref_20u = island_ref.cap_state(cap_ref).unwrap_or_default().dv;
        assert!(
            (v_schur_20u - v_ref_20u).abs() <= 1e-6,
            "Schur vs explicit mismatch at 20 us: {v_schur_20u} vs {v_ref_20u}"
        );

        // Continue to 100 us and verify exact Schur equivalence against explicit node.
        let t_100u = 100_000_000_000u128;
        advance_until(&mut island_schur, t_100u, 5_000);
        advance_until(&mut island_ref, t_100u, 5_000);

        let v_schur = island_schur.cap_state(cap_schur).unwrap_or_default().dv;
        let v_ref = island_ref.cap_state(cap_ref).unwrap_or_default().dv;
        assert!(
            (v_schur - v_ref).abs() <= 1e-6,
            "Schur vs explicit mismatch at 100 us: {v_schur} vs {v_ref}"
        );

        // Verify analytical raised-cosine RC response at 20 us and 100 us (using fine fixed step).
        let cfg_fine = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: ramp_fs,
            initial_dt_fs: 500_000_000, // 0.5 us
            max_newton_iters: 30,
        };
        let mut b_rc = IslandBuilder::new(3, NetId(0), cfg_fine);
        b_rc.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.5, 0.0, 0.0);
        b_rc.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let cap_rc = b_rc.add_capacitor(NetId(2), NetId(0), 1e-6, 0.0, 0.0);
        let mut island_rc = b_rc.build();
        let r_tot = 101.5_f64;
        let tau = r_tot * 1e-6;
        let t_s = ramp_fs as f64 / FS_PER_SEC as f64;
        let omega = std::f64::consts::PI / t_s;
        // Exact analytical solution for V_src(t) = 0.5 * V0 * (1 - cos(omega * t)) on [0, T_s].
        let v_c_at = |t: f64| -> f64 {
            let v0 = 5.0;
            let a = 1.0 / tau;
            let denom = a * a + omega * omega;
            let c_part = a * (a * (omega * t).cos() + omega * (omega * t).sin()) / denom;
            let c0 = a * a / denom;
            0.5 * v0 * (1.0 - (-a * t).exp() - c_part + c0 * (-a * t).exp())
        };
        let mut steps_rc = 0usize;
        while island_rc.island_time_fs < u128::from(ramp_fs) {
            assert!(steps_rc < 5_000);
            island_rc.current_dt_fs = 1_000_000_000; // fixed 1 us step
            assert!(island_rc.step().is_ok());
            steps_rc += 1;
        }
        assert_eq!(island_rc.island_time_fs, u128::from(ramp_fs));
        let expected_ts = v_c_at(t_s);
        let actual_ts = island_rc.cap_state(cap_rc).unwrap_or_default().dv;
        let rel_err_ts = (actual_ts - expected_ts).abs() / expected_ts;
        assert!(
            rel_err_ts <= 1e-3,
            "raised-cosine RC error at T_startup: actual={actual_ts} expected={expected_ts} rel={rel_err_ts} steps={steps_rc}"
        );
    }

    #[test]
    fn analytical_rc_schur_single_step_matches_explicit_1e_12() {
        // Exact single-step TR-BDF2 comparison (zero adaptive-grid discrepancy).
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: 50_000_000_000,
            max_newton_iters: 30,
        };
        let mut b_schur = IslandBuilder::new(10, NetId(0), cfg);
        b_schur.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_schur.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let cap_schur = b_schur.add_capacitor(NetId(2), NetId(0), 1e-6, 0.08, 0.08);
        let mut i_schur = b_schur.build();

        let mut b_ref = IslandBuilder::new(11, NetId(0), cfg);
        b_ref.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_ref.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        b_ref.add_resistor(NetId(2), NetId(3), 0.16, 0.0, 0.0);
        let cap_ref = b_ref.add_capacitor(NetId(3), NetId(0), 1e-6, 0.0, 0.0);
        let mut i_ref = b_ref.build();

        // Run 20 matching fixed-size steps.
        let fixed_dt = 10_000_000_000u64; // 10 us
        for step_idx in 0..20 {
            if step_idx > 0 {
                i_schur.current_dt_fs = fixed_dt;
                i_ref.current_dt_fs = fixed_dt;
            }
            assert!(i_schur.step().is_ok());
            assert!(i_ref.step().is_ok());
            let cs = i_schur.cap_state(cap_schur).unwrap_or_default();
            let cr = i_ref.cap_state(cap_ref).unwrap_or_default();
            assert!(
                (cs.dv - cr.dv).abs() <= 1e-12,
                "step {step_idx}: dv mismatch {} vs {}",
                cs.dv,
                cr.dv
            );
            assert!(
                (cs.i_c - cr.i_c).abs() <= 1e-12,
                "step {step_idx}: i_c mismatch {} vs {}",
                cs.i_c,
                cr.i_c
            );
        }
    }

    #[test]
    fn analytical_rl_transient_and_pure_vl_storage() {
        // V = 5 V, R_tot = 10 Ohm (9.5 Ohm resistor + 0.5 Ohm DCR), L = 1 mH => tau = 100 us.
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 5_000_000_000, // 5 us
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(2), 9.5, 0.0, 0.0);
        let ind = b.add_inductor(NetId(2), NetId(0), 1e-3, 0.5, 0.0, 0.0);
        let mut island = b.build();

        let tau_fs = 100_000_000_000u128; // 100 us
        let mut max_rel_err = 0.0_f64;
        for k in 1..=5u128 {
            let t_target = k * tau_fs;
            advance_until(&mut island, t_target, 50_000);
            let t_sec = t_target as f64 / FS_PER_SEC as f64;
            let expected_i = 0.5 * (1.0 - (-t_sec / 1e-4).exp());
            let expected_vl = 5.0 * (-t_sec / 1e-4).exp();
            let st = island.ind_state(ind.ind_slot).unwrap_or_default();
            let rel_err_i = (st.i_l - expected_i).abs() / expected_i;
            max_rel_err = max_rel_err.max(rel_err_i);
            // Verify `v_l` stores strictly L * di/dt, excluding R_dcr * i_l.
            let v_l_rel = (st.v_l - expected_vl).abs() / 5.0;
            assert!(
                v_l_rel <= 2e-3,
                "k={k}: v_l={} expected={} rel={v_l_rel}",
                st.v_l,
                expected_vl
            );
            // Verify node 2 voltage equals R_dcr * i_l + v_l.
            let v_node2 = island.sol_np1[1];
            assert!((v_node2 - (0.5 * st.i_l + st.v_l)).abs() <= 1e-9);
        }
        assert!(
            max_rel_err <= 1e-3,
            "RL max relative error {max_rel_err} exceeded 0.1%"
        );
    }

    #[test]
    fn underdamped_series_rlc_ringing() {
        // V = 5 V, R = 2 Ohm, L = 1 mH, C = 1 uF => omega_0 = 31622.7766 rad/s, zeta = 0.03162.
        let r = 2.0_f64;
        let l = 1e-3_f64;
        let c = 1e-6_f64;
        let v0 = 5.0_f64;
        let alpha = r / (2.0 * l);
        let omega0 = 1.0 / (l * c).sqrt();
        let omega_d = (omega0 * omega0 - alpha * alpha).sqrt();

        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 2_000_000_000, // 2 us
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), v0, 0.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(2), r, 0.0, 0.0);
        let ind = b.add_inductor(NetId(2), NetId(3), l, 0.0, 0.0, 0.0);
        let cap_slot = b.add_capacitor(NetId(3), NetId(0), c, 0.0, 0.0);
        let mut island = b.build();

        // Check across ~2.5 oscillation periods (500 us) with fixed 1 us step
        // to isolate TR-BDF2 accuracy from RELTOL = 1e-3 phase accumulation.
        let checkpoints_us = [50u128, 100, 150, 200, 250, 300, 400, 500];
        let mut max_vc_err = 0.0_f64;
        let mut max_il_err = 0.0_f64;
        let mut total_steps = 0usize;
        for t_us in checkpoints_us {
            let t_target = t_us * 1_000_000_000;
            while island.island_time_fs < t_target {
                assert!(total_steps < 50_000);
                if total_steps > 0 {
                    island.current_dt_fs = 1_000_000_000; // 1 us
                }
                let remaining = t_target - island.island_time_fs;
                if remaining < u128::from(island.current_dt_fs) {
                    let _ = island.breakpoints.schedule(t_target, island.island_time_fs);
                }
                assert!(island.step().is_ok());
                total_steps += 1;
            }
            let t = t_target as f64 / FS_PER_SEC as f64;
            let env = (-alpha * t).exp();
            let vc_exact =
                v0 * (1.0 - env * ((omega_d * t).cos() + (alpha / omega_d) * (omega_d * t).sin()));
            let il_exact = (v0 / (l * omega_d)) * env * (omega_d * t).sin();
            let vc = island.cap_state(cap_slot).unwrap_or_default().dv;
            let il = island.ind_state(ind.ind_slot).unwrap_or_default().i_l;
            max_vc_err = max_vc_err.max((vc - vc_exact).abs() / v0);
            max_il_err = max_il_err.max((il - il_exact).abs() / (v0 / (l * omega_d)));
        }
        assert!(
            max_vc_err <= 1e-3,
            "RLC v_C max normalized error {max_vc_err} exceeded 0.1% (total_steps={total_steps}, last_dt={})",
            island.last_step_dt_fs
        );
        assert!(
            max_il_err <= 1e-3,
            "RLC i_L max normalized error {max_il_err} exceeded 0.1%"
        );
    }

    #[test]
    fn randomized_dt_capacitive_charge_conservation() {
        // Two-capacitor series divider with `cshunt_f = 0.0` and `nominal_branch_gmin = 0.0`
        // so parallel leakage current cannot be conflated with integrator charge drift.
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 20_000_000_000, // 20 us ramp
            initial_dt_fs: 500_000_000,
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let c1 = b.add_capacitor(NetId(2), NetId(3), 1.0e-6, 0.0, 0.0);
        let c2 = b.add_capacitor(NetId(3), NetId(0), 2.2e-6, 0.0, 0.0);
        let mut island = b.build();

        let mut rng_state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next_dt = move || -> u64 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_738_897_483)
                .wrapping_add(1_442_695_040_888_963_407);
            // Vary wildly between 20 ns and 2 us (100x span).
            let choices = [
                20_000_000u64,
                50_000_000,
                150_000_000,
                500_000_000,
                2_000_000_000,
            ];
            choices[(rng_state as usize) % choices.len()]
        };

        let mut max_drift = 0.0_f64;
        for _ in 0..400 {
            island.current_dt_fs = next_dt();
            assert!(island.step().is_ok());
            let s1 = island.cap_state(c1).unwrap_or_default();
            let s2 = island.cap_state(c2).unwrap_or_default();
            // Conservation of charge at floating midpoint node 3: Q1 == Q2.
            let drift = (s1.q - s2.q).abs();
            max_drift = max_drift.max(drift);
            // Exact constitutive law Q == C * dV.
            assert!((s1.q - 1.0e-6 * s1.dv).abs() <= 1e-18);
            assert!((s2.q - 2.2e-6 * s2.dv).abs() <= 1e-18);
        }
        assert!(
            max_drift <= 1e-13,
            "series capacitive charge drift {max_drift} exceeded 1e-13 C"
        );
    }

    #[test]
    fn dc_charged_capacitor_at_10ps_is_exact_zero_rate() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        let cap_slot = b.add_capacitor(NetId(1), NetId(0), 100e-6, 0.08, 0.08);
        let mut island = b.build();

        // Seed exact DC steady state: V = 5 V, Q = 5e-4 C, I_C = 0.0 A.
        island.force_single_bdf1_refresh = false;
        island.sol_n[0] = 5.0;
        island.sol_gamma[0] = 5.0;
        island.sol_np1[0] = 5.0;
        let dc_cap = CapacitorBranchState {
            q: 100e-6 * 5.0,
            dv: 5.0,
            i_c: 0.0,
        };
        island.cap_states[cap_slot] = dc_cap;
        island.current_dt_fs = DT_MIN_FS; // 10 ps

        for _ in 0..50 {
            island.current_dt_fs = DT_MIN_FS;
            let res = island.step();
            assert!(res.is_ok());
            let st = island.cap_state(cap_slot).unwrap_or_default();
            assert_eq!(
                st.i_c, 0.0,
                "expected bit-exact zero rate at 10 ps, got {}",
                st.i_c
            );
        }
    }

    #[test]
    fn potentiometer_ydelta_matches_4node_star_reference() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 30,
        };

        for &alpha in &[0.0_f64, 0.25, 0.5, 0.9, 1.0] {
            let mut b_yd = IslandBuilder::new(0, NetId(0), cfg);
            b_yd.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.5, 0.0, 0.0);
            let pot_idx = b_yd.add_potentiometer(
                NetId(1),
                NetId(2),
                NetId(0),
                1_000.0,
                alpha,
                0.08,
                0.08,
                0.08,
            );
            // Loaded wiper.
            b_yd.add_resistor(NetId(2), NetId(0), 470.0, 0.0, 0.0);
            let mut i_yd = b_yd.build();

            let alpha_eff = alpha.clamp(1e-4, 1.0 - 1e-4);
            let r1 = (1_000.0 * alpha_eff).max(0.05);
            let r2 = (1_000.0 * (1.0 - alpha_eff)).max(0.05);
            let mut b_ref = IslandBuilder::new(1, NetId(0), cfg);
            b_ref.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.5, 0.0, 0.0);
            b_ref.add_resistor(NetId(1), NetId(3), r1, 0.08, 0.0); // internal tap NetId(3)
            b_ref.add_resistor(NetId(3), NetId(0), r2, 0.0, 0.08);
            b_ref.add_resistor(NetId(3), NetId(2), 0.08, 0.0, 0.0);
            b_ref.add_resistor(NetId(2), NetId(0), 470.0, 0.0, 0.0);
            let mut i_ref = b_ref.build();

            assert!(i_yd.step().is_ok());
            assert!(i_ref.step().is_ok());
            assert!(
                (i_yd.sol_np1[0] - i_ref.sol_np1[0]).abs() <= 1e-12,
                "alpha={alpha}: V_a mismatch"
            );
            // In `b_ref`, NetId(3) was registered before NetId(2), so V_w is index 2.
            assert!(
                (i_yd.sol_np1[1] - i_ref.sol_np1[2]).abs() <= 1e-12,
                "alpha={alpha}: V_w mismatch ({} vs {})",
                i_yd.sol_np1[1],
                i_ref.sol_np1[2]
            );

            // Confirm in-place wiper update succeeds without panicking.
            assert!(i_yd.set_potentiometer_wiper(pot_idx, 0.33));
            assert!(!i_yd.set_potentiometer_wiper(pot_idx + 99, 0.5));
        }
    }

    #[test]
    fn dense_output_quadratic_large_time_bdf1_collapse_and_lte_order() {
        let cfg = IslandConfig::default();
        let mut island = IslandBuilder::new(0, NetId(0), cfg).build();
        // Manually populate a single variable slot for pure polynomial verification.
        island.sol_n.push(0.0);
        island.sol_gamma.push(0.0);
        island.sol_np1.push(0.0);

        let c0 = 1.25;
        let c1 = -3.5;
        let c2 = 4.75;
        let poly = |theta: f64| c0 + c1 * theta + c2 * theta * theta;

        let t0 = 1_000_000_000_000_000_000u128; // 10^18 fs (> 2^53 fs)
        let dt = 1_000_000_000u64; // 1 us
        island.last_step_t_n_fs = t0;
        island.last_step_dt_fs = dt;
        island.sol_n[0] = poly(0.0);
        island.sol_gamma[0] = poly(TR_BDF2_GAMMA);
        island.sol_np1[0] = poly(1.0);

        for k in 0..=10u128 {
            let theta = k as f64 / 10.0;
            let t_q = t0 + (dt as u128 * k) / 10;
            let actual = island.eval_dense_output(0, t_q);
            assert!(
                (actual - poly(theta)).abs() <= 1e-14,
                "theta={theta}: actual={actual} expected={}",
                poly(theta)
            );
        }
        // Clamp out-of-range queries & handle out-of-bounds var_idx safely.
        assert_eq!(island.eval_dense_output(0, t0 - 10), poly(0.0));
        assert_eq!(
            island.eval_dense_output(0, t0 + u128::from(dt) + 10),
            poly(1.0)
        );
        assert_eq!(island.eval_dense_output(99, t0), 0.0);

        // Verify BDF-1 refresh collapses quadratic Dense Output to exact linear interpolation.
        let cfg_lin = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 100_000_000,
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(1, NetId(0), cfg_lin);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        b.add_capacitor(NetId(2), NetId(0), 1e-6, 0.0, 0.0);
        let mut i_lin = b.build();
        assert!(i_lin.step().is_ok());
        let t_mid = i_lin.last_step_t_n_fs + u128::from(i_lin.last_step_dt_fs / 2);
        let y_mid = i_lin.eval_dense_output(1, t_mid);
        let y_avg = 0.5 * (i_lin.sol_n[1] + i_lin.sol_np1[1]);
        assert!((y_mid - y_avg).abs() <= 1e-15);

        // Verify LTE vanishes identically on linear current (quadratic charge) and scales O(dt^3) on cubic.
        let lte_quad = compute_conservative_lte_ratio(
            1e-6,
            &[CapacitorBranchState {
                q: 0.0,
                dv: 0.0,
                i_c: 2.0,
            }],
            &[CapacitorBranchState {
                q: 0.0,
                dv: 0.0,
                i_c: 2.0 + 3.0 * TR_BDF2_GAMMA,
            }],
            &[CapacitorBranchState {
                q: 0.0,
                dv: 0.0,
                i_c: 5.0,
            }],
            0.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
        );
        // Raw LTE on linear current (quadratic charge) is 2-ULP machine noise (~1.5e-22 C);
        // divided by CHGTOL = 1e-14 C it is ~1.5e-8.
        assert!(
            lte_quad <= 1e-6,
            "LTE ratio on quadratic trajectory should be machine-noise zero: {lte_quad}"
        );

        // Cubic Q(t) = t^3 => I(t) = 3 t^2 => mismatch is proportional to dt^3.
        let eval_cubic_lte = |dt: f64| {
            compute_conservative_lte_ratio(
                dt,
                &[CapacitorBranchState {
                    q: 0.0,
                    dv: 0.0,
                    i_c: 0.0,
                }],
                &[CapacitorBranchState {
                    q: 0.0,
                    dv: 0.0,
                    i_c: 3.0 * (TR_BDF2_GAMMA * dt).powi(2),
                }],
                &[CapacitorBranchState {
                    q: 0.0,
                    dv: 0.0,
                    i_c: 3.0 * dt * dt,
                }],
                0.0,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
        };
        let r1 = eval_cubic_lte(1e-3);
        let r2 = eval_cubic_lte(0.5e-3);
        // r ~ dt^3 / (dt * ABSTOL_RATE_Q) = dt^2 when Q is tiny, so check exact raw LTE = dt * |mismatch| / 3.
        assert!(r1 > r2 && r2 > 0.0, "expected r1={r1} > r2={r2} > 0");
    }

    #[test]
    fn post_breakpoint_momentum_and_branch_only_gmin() {
        // Post-breakpoint momentum: a tiny remainder step hitting a breakpoint
        // must not collapse current_dt_fs from microseconds down to picoseconds.
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 20_000_000_000,
            initial_dt_fs: 1_000_000_000, // 1 us
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        b.add_resistor(NetId(2), NetId(0), 1_000.0, 0.0, 0.0);
        let mut island = b.build();

        // Schedule a breakpoint only 100 ns ahead while current_dt_fs is 1 us.
        island.breakpoints.clear();
        let bp = 100_000_000u128; // 100 ns
        assert_eq!(island.breakpoints.schedule(bp, 0), Ok(true));
        let before_dt = island.current_dt_fs;
        let out = island.step();
        assert!(out.is_ok());
        if let Ok(o) = out {
            assert_eq!(o.dt_fs, 100_000_000);
        }
        assert!(
            island.current_dt_fs >= before_dt,
            "current_dt_fs collapsed after breakpoint hit: {} < {}",
            island.current_dt_fs,
            before_dt
        );

        // Branch-only Gmin non-leakage test: two nodes bridged by a 10 MOhm resistor
        // with NO ground-connected Gmin must sit at exact source voltage (5.0 V).
        let cfg_leak = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };
        let mut b_leak = IslandBuilder::new(1, NetId(0), cfg_leak);
        b_leak.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_leak.add_resistor(NetId(1), NetId(2), 10e6, 0.0, 0.0);
        let mut i_leak = b_leak.build();
        assert!(i_leak.step().is_ok());
        assert!(
            (i_leak.sol_np1[1] - 5.0).abs() <= 1e-12,
            "unexpected Gmin ground leakage: v_node2={}",
            i_leak.sol_np1[1]
        );
    }

    #[test]
    fn singular_matrix_isolates_to_fault_paused_and_recovers_on_reset() {
        // Two parallel ideal voltage sources (ESR = 0) create a singular Jacobian.
        let cfg = IslandConfig::default();
        let mut b = IslandBuilder::new(7, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        let mut island = b.build();

        let err = island.step();
        assert_eq!(
            err,
            Err(IslandStepError::FaultPaused(
                FaultCode::SingularJacobianMatrix
            ))
        );
        assert_eq!(
            island.status,
            IslandStatus::FaultPaused {
                offending_device: None,
                code: FaultCode::SingularJacobianMatrix
            }
        );
        // Subsequent step returns FaultPaused immediately without panicking.
        assert_eq!(
            island.step(),
            Err(IslandStepError::FaultPaused(
                FaultCode::SingularJacobianMatrix
            ))
        );

        // `reset_physical_state` cleanly clears FaultPaused.
        island.reset_physical_state();
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn nan_resistance_and_buffer_mismatch_fault_without_panicking() {
        // NaN resistance must propagate to NonFiniteInput -> FaultPaused rather
        // than silently clamping to MIN_RESISTOR_OHM.
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 10,
        };
        let mut b = IslandBuilder::new(8, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b.add_resistor(NetId(1), NetId(0), f64::NAN, 0.0, 0.0);
        let mut nan_island = b.build();
        assert_eq!(
            nan_island.step(),
            Err(IslandStepError::FaultPaused(
                FaultCode::NewtonDivergenceAtMinDt
            ))
        );

        // External mutation of public buffer length must fault cleanly, never panic.
        let mut b_ok = IslandBuilder::new(9, NetId(0), IslandConfig::default());
        b_ok.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b_ok.add_resistor(NetId(1), NetId(0), 100.0, 0.0, 0.0);
        let mut bad_island = b_ok.build();
        bad_island.sol_n.pop();
        assert_eq!(
            bad_island.step(),
            Err(IslandStepError::FaultPaused(
                FaultCode::SingularJacobianMatrix
            ))
        );
    }

    /// 1D bisection solver for exact algebraic resistor-diode KCL reference:
    /// `(V_src - V_j) / R_eq - I_D(V_j) = 0`.
    fn solve_resistor_diode_kcl(v_src: f64, r_eq: f64, params: &DiodeModelParams) -> f64 {
        let f = |v_j: f64| -> f64 {
            let (i_d, _) = eval_diode_intrinsic(params, T_NOM_K, Dual::constant(v_j));
            (v_j - v_src) / r_eq + i_d.val
        };
        let mut lo = -100.0_f64;
        let mut hi = 5.0_f64;
        while f(lo) > 0.0 {
            lo *= 2.0;
        }
        while f(hi) < 0.0 {
            hi *= 2.0;
        }
        for _ in 0..160 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    #[test]
    fn diode_pos_prime_collapsing_and_contact_folding_equivalence() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 30,
        };

        // Zero R_S and zero contact resistance collapses `pos_prime` onto `pos`.
        let mut ideal = DiodeModelParams::preset_1n4148();
        ideal.r_series_ohm = 0.0;
        let mut b_collapsed = IslandBuilder::new(0, NetId(0), cfg);
        b_collapsed.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_collapsed.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let d_collapsed = b_collapsed.add_diode_silicon(NetId(2), NetId(0), ideal, 0.0, 0.0);
        let i_collapsed = b_collapsed.build();
        assert_eq!(i_collapsed.num_nodes(), 2);
        assert_eq!(d_collapsed.pos_prime_node, Some(1));

        // Positive R_S + contact resistance folds into 1 internal node (zero extra contact nodes).
        let p_4148 = DiodeModelParams::preset_1n4148();
        let mut b_folded = IslandBuilder::new(1, NetId(0), cfg);
        b_folded.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_folded.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let d_folded = b_folded.add_diode_silicon(NetId(2), NetId(0), p_4148, 0.08, 0.08);
        let mut i_folded = b_folded.build();
        assert_eq!(i_folded.num_nodes(), 3);
        let pp = d_folded.pos_prime_node.expect("internal pos_prime node");
        assert_eq!(i_folded.node_net(pp), None);

        // Compare against explicit external resistor `R_S + R_ca + R_cc = 0.728 Ohm`.
        let r_s_tot = p_4148.r_series_ohm + 0.16;
        let mut b_ref = IslandBuilder::new(2, NetId(0), cfg);
        b_ref.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_ref.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        b_ref.add_resistor(NetId(2), NetId(3), r_s_tot, 0.0, 0.0);
        let d_ref = b_ref.add_diode_silicon(NetId(3), NetId(0), ideal, 0.0, 0.0);
        let mut i_ref = b_ref.build();

        for _ in 0..20 {
            i_folded.current_dt_fs = 1_000_000_000;
            i_ref.current_dt_fs = 1_000_000_000;
            assert!(i_folded.step().is_ok());
            assert!(i_ref.step().is_ok());
        }
        assert!(
            (i_folded.sol_np1[1] - i_ref.sol_np1[1]).abs() <= 1e-12,
            "anode voltage mismatch: {} vs {}",
            i_folded.sol_np1[1],
            i_ref.sol_np1[1]
        );
        let vj_f = i_folded.diode_junction_voltage(d_folded.dev_idx).unwrap();
        let vj_r = i_ref.diode_junction_voltage(d_ref.dev_idx).unwrap();
        assert!(
            (vj_f - vj_r).abs() <= 1e-12,
            "junction voltage mismatch: {vj_f} vs {vj_r}"
        );

        // Bit-exact zero displacement current at DC 10 ps steady state.
        let (i_dc, q_dc) = eval_diode_intrinsic(&p_4148, T_NOM_K, Dual::constant(vj_f));
        assert!(i_dc.val > 0.04);
        i_folded.force_single_bdf1_refresh = false;
        i_folded.sol_n.copy_from_slice(&i_folded.sol_np1);
        i_folded.sol_gamma.copy_from_slice(&i_folded.sol_np1);
        i_folded.cap_states[d_folded.cap_slot] = CapacitorBranchState {
            q: q_dc.val,
            dv: vj_f,
            i_c: 0.0,
        };
        for _ in 0..20 {
            i_folded.current_dt_fs = DT_MIN_FS;
            assert!(i_folded.step().is_ok());
            let st = i_folded.cap_state(d_folded.cap_slot).unwrap();
            assert_eq!(st.i_c, 0.0, "expected bit-exact zero i_c at 10 ps DC");
        }
    }

    #[test]
    fn nonlinear_diode_charge_pumping_randomized_dt() {
        // Sub-check (a): Floating-midpoint series C_lin + pure nonlinear Poon-Gummel
        // depletion capacitance (`is0_a = 0.0`, `bv_v = None`) under 1,200 sharply
        // randomized timesteps (20 ns .. 2 us) sweeping across V_th = FC * VJ.
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 20_000_000_000,
            initial_dt_fs: 200_000_000,
            max_newton_iters: 30,
        };
        let pure_dep = DiodeModelParams {
            is0_a: 0.0,
            n_ideality: 1.0,
            r_series_ohm: 0.0,
            bv_v: None,
            r_bv_ohm: 10.0,
            cj0_f: 100.0e-12,
            vj_v: 0.7,
            m_grading: 0.5,
            fc_coeff: 0.5,
            tt_s: 0.0,
            eg_ev: crate::semiconductor::SI_BANDGAP_EV,
            xti: crate::semiconductor::DEFAULT_XTI,
        };

        let mut b_a = IslandBuilder::new(0, NetId(0), cfg);
        b_a.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::Sinusoid {
                v_dc: 0.4,
                v_amp: 1.5,
                freq_hz: 100_000.0,
                phase_rad: 0.0,
                apply_startup_ramp: true,
            },
            1.0,
            0.0,
            0.0,
        );
        b_a.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        let c_lin = b_a.add_capacitor(NetId(2), NetId(3), 100.0e-12, 0.0, 0.0);
        let d_dep = b_a.add_diode_silicon(NetId(3), NetId(0), pure_dep, 0.0, 0.0);
        let mut island_a = b_a.build();

        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let choices = [
            20_000_000u64,
            50_000_000,
            150_000_000,
            500_000_000,
            2_000_000_000,
        ];
        let mut next_dt = || -> u64 {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_738_897_483)
                .wrapping_add(1_442_695_040_888_963_407);
            choices[(rng_state as usize) % choices.len()]
        };

        let mut max_drift_a = 0.0_f64;
        let mut min_v_dep = f64::INFINITY;
        let mut max_v_dep = f64::NEG_INFINITY;
        for _ in 0..1_200 {
            island_a.current_dt_fs = next_dt();
            assert!(island_a.step().is_ok());
            let q_lin = island_a.cap_state(c_lin).unwrap().q;
            let st_d = island_a.cap_state(d_dep.cap_slot).unwrap();
            min_v_dep = min_v_dep.min(st_d.dv);
            max_v_dep = max_v_dep.max(st_d.dv);
            let drift = (q_lin - st_d.q).abs();
            max_drift_a = max_drift_a.max(drift);
        }
        assert!(
            min_v_dep < 0.0 && max_v_dep > pure_dep.fc_coeff * pure_dep.vj_v,
            "stimulus must sweep across V_th=0.35 V (observed [{min_v_dep}, {max_v_dep}])"
        );
        assert!(
            max_drift_a < 1e-13,
            "nonlinear depletion charge drift {max_drift_a} exceeded 1e-13 C"
        );

        // Sub-check (b): Full active 1N4148 (`is0_a > 0`, `cj0_f > 0`, `tt_s > 0`)
        // under multi-cycle bidirectional stimulus with randomized dt returning to 0 V.
        let cfg_b = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: 100_000_000,
            max_newton_iters: 30,
        };
        let p_4148 = DiodeModelParams::preset_1n4148();
        let mut b_b = IslandBuilder::new(1, NetId(0), cfg_b);
        b_b.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::Sinusoid {
                v_dc: 0.0,
                v_amp: 2.0,
                freq_hz: 100_000.0,
                phase_rad: 0.0,
                apply_startup_ramp: false,
            },
            0.0,
            0.0,
            0.0,
        );
        b_b.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let d_act = b_b.add_diode_silicon(NetId(2), NetId(0), p_4148, 0.0, 0.0);
        let mut island_b = b_b.build();

        let mut max_bdf2_q_err = 0.0_f64;
        let mut max_constit_err = 0.0_f64;
        let mut step_b = 0usize;
        let t_drive_end = 50_000_000_000u128; // 5 cycles at 100 kHz
        while island_b.island_time_fs < t_drive_end {
            assert!(step_b < 5_000);
            if step_b > 0 {
                island_b.current_dt_fs = next_dt();
            }
            let q_n = island_b.cap_states[d_act.cap_slot].q;
            let outcome = island_b.step().expect("active diode pumping step");
            let st_s1 = island_b.cap_stage1[d_act.cap_slot];
            let st_np1 = island_b.cap_states[d_act.cap_slot];
            if !outcome.used_bdf1_refresh {
                let dt_s = dt_fs_to_sec(outcome.dt_fs);
                let q_bal = (TR_BDF2_C1 * (st_np1.q - st_s1.q)
                    - TR_BDF2_C0 * (st_s1.q - q_n)
                    - dt_s * st_np1.i_c)
                    .abs()
                    / TR_BDF2_C1;
                max_bdf2_q_err = max_bdf2_q_err.max(q_bal);
            }
            let (_, q_exact) = eval_diode_intrinsic(&p_4148, T_NOM_K, Dual::constant(st_np1.dv));
            max_constit_err = max_constit_err.max((st_np1.q - q_exact.val).abs());
            step_b += 1;
        }
        assert!(
            max_bdf2_q_err < 1e-13,
            "active diode BDF2 charge balance residual {max_bdf2_q_err} >= 1e-13 C"
        );
        assert!(
            max_constit_err <= 1e-18,
            "active diode Q_D constitutive mismatch {max_constit_err}"
        );

        // Return smoothly to 0 V rest and verify zero charge ratcheting.
        let t_now = island_b.island_time_fs;
        assert!(island_b.set_source_waveform(
            0,
            VoltageWaveform::PiecewiseStep {
                v_initial: 0.0,
                v_final: 0.0,
                t_start_fs: t_now,
                t_rise_fs: 0,
            }
        ));
        island_b.trigger_bdf1_refresh();
        for _ in 0..200 {
            island_b.current_dt_fs = 100_000_000;
            assert!(island_b.step().is_ok());
        }
        let q_end = island_b.cap_state(d_act.cap_slot).unwrap().q;
        assert!(
            q_end.abs() < 1e-13,
            "charge ratcheting detected at 0 V rest: Q_end={q_end}"
        );
    }

    #[test]
    fn reverse_to_forward_pnjlim_transition_no_crawling() {
        // Sub-check (a): Zero-capacitance silicon diode stepping -5 V -> +5 V
        // directly under TR-BDF2 (exercising DEVpnjlim v_ref <= 0 jump with zero crawling).
        let cfg_dc = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };
        let dc_diode = DiodeModelParams {
            is0_a: 1e-14,
            n_ideality: 1.0,
            r_series_ohm: 0.0,
            bv_v: Some(100.0),
            r_bv_ohm: 10.0,
            cj0_f: 0.0,
            vj_v: 0.7,
            m_grading: 0.5,
            fc_coeff: 0.5,
            tt_s: 0.0,
            eg_ev: crate::semiconductor::SI_BANDGAP_EV,
            xti: crate::semiconductor::DEFAULT_XTI,
        };
        let mut b_a = IslandBuilder::new(0, NetId(0), cfg_dc);
        b_a.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::ColdStartDc { v_nom: -5.0 },
            0.0,
            0.0,
            0.0,
        );
        b_a.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let d_a = b_a.add_diode_silicon(NetId(2), NetId(0), dc_diode, 0.0, 0.0);
        let mut i_a = b_a.build();
        assert!(i_a.step().is_ok());
        assert!(i_a.diode_junction_voltage(d_a.dev_idx).unwrap() < -4.9);

        // Flip source to +5 V directly under TR-BDF2 (no BDF-1 refresh flag).
        assert!(i_a.set_source_waveform(0, VoltageWaveform::ColdStartDc { v_nom: 5.0 }));
        i_a.current_dt_fs = 1_000_000_000;
        let out_a = i_a.step().expect("DC reverse-to-forward TR-BDF2 step");
        assert!(!out_a.used_bdf1_refresh);
        assert_eq!(out_a.retries, 0);
        assert!(
            out_a.newton_iters <= 30,
            "unexpected Newton iteration count across both stages: {}",
            out_a.newton_iters
        );
        let expected_a = solve_resistor_diode_kcl(5.0, 1_000.0, &dc_diode);
        let actual_a = i_a.diode_junction_voltage(d_a.dev_idx).unwrap();
        assert!(
            (actual_a - expected_a).abs() <= 1e-6,
            "Shockley operating point mismatch: {actual_a} vs {expected_a}"
        );

        // Sub-check (b): Full capacitive 1N4148 with PiecewiseStep(-5 V -> +5 V at 10 us).
        let cfg_cap = IslandConfig {
            cshunt_f: DEFAULT_CSHUNT_F,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };
        let p_4148 = DiodeModelParams::preset_1n4148();
        let t_step = 10_000_000_000u128; // 10 us
        let mut b_b = IslandBuilder::new(1, NetId(0), cfg_cap);
        b_b.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::PiecewiseStep {
                v_initial: -5.0,
                v_final: 5.0,
                t_start_fs: t_step,
                t_rise_fs: 0,
            },
            0.0,
            0.0,
            0.0,
        );
        b_b.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let d_b = b_b.add_diode_silicon(NetId(2), NetId(0), p_4148, 0.0, 0.0);
        let mut i_b = b_b.build();

        advance_until(&mut i_b, t_step, 5_000);
        assert!(i_b.diode_junction_voltage(d_b.dev_idx).unwrap() < -4.9);

        // Departing step at exact t_step must automatically trigger BDF-1 refresh with 0 retries.
        let edge_out = i_b.step().expect("capacitive 1N4148 departing edge step");
        assert!(edge_out.used_bdf1_refresh);
        assert_eq!(edge_out.retries, 0);

        advance_until(&mut i_b, t_step + 1_000_000_000, 5_000);
        let expected_b = solve_resistor_diode_kcl(5.0, 1_000.0 + p_4148.r_series_ohm, &p_4148);
        let actual_b = i_b.diode_junction_voltage(d_b.dev_idx).unwrap();
        assert!(
            (actual_b - expected_b).abs() <= 1e-6,
            "1N4148 operating point mismatch: {actual_b} vs {expected_b}"
        );

        // Sub-check (c): Verify RULES.md §3.6 convergence rejection while |v_hat - v_lim| > VNTOL
        // using max_newton_iters = 1 from a large -5 V -> +5 V jump.
        let cfg_one = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 1,
        };
        let mut b_c = IslandBuilder::new(2, NetId(0), cfg_one);
        b_c.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::ColdStartDc { v_nom: 5.0 },
            0.0,
            0.0,
            0.0,
        );
        b_c.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        b_c.add_diode_silicon(NetId(2), NetId(0), dc_diode, 0.0, 0.0);
        let mut i_c = b_c.build();
        i_c.force_single_bdf1_refresh = false;
        i_c.sol_np1[0] = -5.0;
        i_c.sol_np1[1] = -5.0;
        let single_iter_res = solve_stage_newton(
            StageEvalConfig {
                stage: IntegrationStage::Bdf1 { alpha_bdf1: 1e6 },
                t_base_fs: 1_000_000_000,
                substep_offset_fs: 0.0,
                cold_start_t0_fs: 0,
                startup_ramp_fs: 0,
                active_branch_gmin: 1e-12,
                cshunt_f: 0.0,
                num_nodes: i_c.num_nodes,
                max_newton_iters: 1,
            },
            &i_c.devices,
            &i_c.device_entities,
            &i_c.floating_pin_nodes,
            &mut i_c.linear_workspace,
            &mut i_c.newton_x,
            &mut i_c.newton_row_scale,
            &mut i_c.junc_v_ref,
            &i_c.sol_np1,
            &mut i_c.cand_sol_np1,
            &i_c.cap_states,
            &i_c.cap_states,
            &mut i_c.cap_stage2,
            &i_c.cshunt_states,
            &i_c.cshunt_states,
            &mut i_c.cshunt_stage2,
            &i_c.ind_states,
            &i_c.ind_states,
            &mut i_c.ind_stage2,
            &i_c.motor_states,
            &i_c.motor_states,
            &mut i_c.motor_stage2,
            &i_c.motor_omega_rows,
        );
        assert!(
            single_iter_res.is_err(),
            "Newton must reject convergence while pnjlim clamped junction"
        );
    }

    #[test]
    fn half_wave_rectifier_peak_and_ripple_accuracy() {
        let p_4148 = DiodeModelParams::preset_1n4148();
        let make_rectifier = |id: u16, init_dt_fs: u64| -> (MnaIsland, usize) {
            let cfg = IslandConfig {
                cshunt_f: DEFAULT_CSHUNT_F,
                nominal_branch_gmin: 1e-12,
                startup_ramp_fs: 0,
                initial_dt_fs: init_dt_fs,
                max_newton_iters: 30,
            };
            let mut b = IslandBuilder::new(id, NetId(0), cfg);
            b.add_voltage_source_with_esr(
                NetId(1),
                NetId(0),
                VoltageWaveform::Sinusoid {
                    v_dc: 0.0,
                    v_amp: 10.0,
                    freq_hz: 1_000.0,
                    phase_rad: 0.0,
                    apply_startup_ramp: false,
                },
                0.0,
                0.0,
                0.0,
            );
            b.add_diode_silicon(NetId(1), NetId(2), p_4148, 0.0, 0.0);
            b.add_resistor(NetId(2), NetId(0), 1_000.0, 0.0, 0.0);
            let c_filt = b.add_capacitor(NetId(2), NetId(0), 10.0e-6, 0.0, 0.0);
            (b.build(), c_filt)
        };

        let t_cycle_fs = 1_000_000_000_000u128; // 1 ms
        let t_9 = 9 * t_cycle_fs;
        let t_10 = 10 * t_cycle_fs;

        // Adaptive TR-BDF2 run over 10 cycles.
        let (mut i_adp, c_adp) = make_rectifier(0, 5_000_000_000);
        let mut adp_peak = f64::NEG_INFINITY;
        let mut adp_min = f64::INFINITY;
        let mut steps = 0usize;
        while i_adp.island_time_fs < t_10 {
            assert!(steps < 100_000);
            let rem = t_10 - i_adp.island_time_fs;
            if rem < u128::from(i_adp.current_dt_fs) {
                let _ = i_adp.breakpoints.schedule(t_10, i_adp.island_time_fs);
            }
            assert!(i_adp.step().is_ok());
            if i_adp.island_time_fs >= t_9 {
                let v = i_adp.cap_state(c_adp).unwrap().dv;
                adp_peak = adp_peak.max(v);
                adp_min = adp_min.min(v);
            }
            steps += 1;
        }
        let adp_ripple = adp_peak - adp_min;

        // Independent scalar Backward-Euler ODE reference (shares zero MNA/TR-BDF2 code):
        // C * (v_{k+1} - v_k) / dt = I_D(V_in(t_{k+1}) - v_{k+1}) - v_{k+1} / R_L,
        // where I_D solves Shockley with series R_S via exact 1D bisection.
        let dt_ref = 200e-9_f64;
        let r_load = 1_000.0_f64;
        let c_filt_val = 10.0e-6_f64;
        let n_steps_ref = (10e-3_f64 / dt_ref).round() as usize;
        let step_start_final = (9e-3_f64 / dt_ref).round() as usize;
        let mut v_ref = 0.0_f64;
        let mut ref_peak = f64::NEG_INFINITY;
        let mut ref_min = f64::INFINITY;
        for step_k in 1..=n_steps_ref {
            let t_s = step_k as f64 * dt_ref;
            let v_in = 10.0 * (std::f64::consts::TAU * 1_000.0 * t_s).sin();
            // Solve g(v) = C*(v - v_ref)/dt + v/R_L - I_D(v_in - v) = 0 (strictly increasing in v).
            let g = |v: f64| -> f64 {
                let i_d = if v_in - v > 0.0 {
                    let v_j = solve_resistor_diode_kcl(v_in - v, p_4148.r_series_ohm, &p_4148);
                    eval_diode_intrinsic(&p_4148, T_NOM_K, Dual::constant(v_j))
                        .0
                        .val
                } else {
                    0.0
                };
                c_filt_val * (v - v_ref) / dt_ref + v / r_load - i_d
            };
            let mut lo = 0.0_f64;
            let mut hi = v_ref.max(v_in).max(0.0) + 0.1;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if g(mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            v_ref = 0.5 * (lo + hi);
            if step_k >= step_start_final {
                ref_peak = ref_peak.max(v_ref);
                ref_min = ref_min.min(v_ref);
            }
        }
        let ref_ripple = ref_peak - ref_min;

        let peak_rel_err = (adp_peak - ref_peak).abs() / ref_peak;
        let ripple_rel_err = (adp_ripple - ref_ripple).abs() / ref_ripple;
        assert!(
            peak_rel_err <= 5e-3,
            "rectifier peak error {peak_rel_err} > 0.5% ({adp_peak} vs {ref_peak})"
        );
        assert!(
            ripple_rel_err <= 5e-3,
            "rectifier ripple error {ripple_rel_err} > 0.5% ({adp_ripple} vs {ref_ripple})"
        );
    }

    #[test]
    fn zener_shunt_regulator_regulation_and_ripple_rejection() {
        let cfg = IslandConfig {
            cshunt_f: DEFAULT_CSHUNT_F,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };
        let z51 = DiodeModelParams::zener(5.1);
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::Sinusoid {
                v_dc: 12.0,
                v_amp: 2.0,
                freq_hz: 1_000.0,
                phase_rad: 0.0,
                apply_startup_ramp: false,
            },
            0.0,
            0.0,
            0.0,
        );
        b.add_resistor(NetId(1), NetId(2), 220.0, 0.0, 0.0);
        // Zener reverse-biased: cathode at NetId(2), anode at ground.
        let _dz = b.add_diode_zener(NetId(0), NetId(2), z51, 0.0, 0.0);
        b.add_resistor(NetId(2), NetId(0), 1_000.0, 0.0, 0.0);
        let mut island = b.build();

        // Exact algebraic Thevenin KCL reference for peak (14 V) and trough (10 V).
        let r_th = (220.0 * 1_000.0) / (220.0 + 1_000.0);
        let v_th = |v_in: f64| v_in * 1_000.0 / 1_220.0;
        let ref_vout = |v_in: f64| -> f64 {
            let v_s = v_th(v_in);
            let v_j = solve_resistor_diode_kcl(-v_s, r_th + z51.r_series_ohm, &z51);
            let (i_d, _) = eval_diode_intrinsic(&z51, T_NOM_K, Dual::constant(v_j));
            -(v_j + z51.r_series_ohm * i_d.val)
        };
        let ref_peak = ref_vout(14.0);
        let ref_trough = ref_vout(10.0);
        let ref_ripple = ref_peak - ref_trough;

        let t_9 = 9_000_000_000_000u128;
        let t_10 = 10_000_000_000_000u128;
        let mut sim_peak = f64::NEG_INFINITY;
        let mut sim_trough = f64::INFINITY;
        let mut steps = 0usize;
        while island.island_time_fs < t_10 {
            assert!(steps < 100_000);
            if island.island_time_fs >= t_9 && island.current_dt_fs > 10_000_000_000 {
                island.current_dt_fs = 10_000_000_000;
            }
            let rem = t_10 - island.island_time_fs;
            if rem < u128::from(island.current_dt_fs) {
                let _ = island.breakpoints.schedule(t_10, island.island_time_fs);
            }
            assert!(island.step().is_ok());
            if island.island_time_fs >= t_9 {
                let v_out = island.sol_np1[1];
                sim_peak = sim_peak.max(v_out);
                sim_trough = sim_trough.min(v_out);
            }
            steps += 1;
        }
        let sim_ripple = sim_peak - sim_trough;
        assert!(
            (sim_peak - ref_peak).abs() / ref_peak <= 5e-3,
            "Zener peak error: {sim_peak} vs {ref_peak}"
        );
        assert!(
            (sim_trough - ref_trough).abs() / ref_trough <= 5e-3,
            "Zener trough error: {sim_trough} vs {ref_trough}"
        );
        assert!(
            (sim_ripple - ref_ripple).abs() / ref_ripple <= 5e-3,
            "Zener ripple error: {sim_ripple} vs {ref_ripple}"
        );
    }

    #[test]
    fn led_forward_drop_presets_and_emission_intensity() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };
        let i_nom = 0.01_f64;
        for (color, expected_vf) in [
            (crate::semiconductor::LedColor::Red, 2.0),
            (crate::semiconductor::LedColor::Yellow, 2.1),
            (crate::semiconductor::LedColor::Green, 2.2),
            (crate::semiconductor::LedColor::Blue, 3.2),
            (crate::semiconductor::LedColor::White, 3.3),
        ] {
            let params = DiodeModelParams::led_from_color(color);
            let mut b = IslandBuilder::new(0, NetId(0), cfg);
            b.add_battery_dc_with_esr(
                NetId(1),
                NetId(0),
                expected_vf + i_nom * 100.0,
                0.0,
                0.0,
                0.0,
            );
            b.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
            let led = b.add_led_indicator(NetId(2), NetId(0), params, i_nom, 0.0, 0.0);
            let mut island = b.build();
            advance_until(&mut island, 100_000_000_000, 5_000);
            let v_led = island.sol_np1[1];
            assert!(
                (v_led - expected_vf).abs() <= 1e-6,
                "{color:?}: expected V_F={expected_vf}, got {v_led}"
            );
            let em = island.led_emission_intensity(led.dev_idx).unwrap();
            assert!(
                (em - 1.0).abs() <= 1e-4,
                "{color:?}: expected emission 1.0, got {em}"
            );
        }

        // Check emission curve at 0.25x, 3.0x (clamped to 1.5), reverse bias, and breakdown.
        assert!(
            (crate::semiconductor::led_emission_intensity(0.25 * i_nom, i_nom)
                - (0.25_f64.powf(0.75) as f32))
                .abs()
                <= 1e-6
        );
        assert_eq!(
            crate::semiconductor::led_emission_intensity(3.0 * i_nom, i_nom),
            1.5
        );
        assert_eq!(
            crate::semiconductor::led_emission_intensity(-0.005, i_nom),
            0.0
        );
        assert_eq!(
            crate::semiconductor::led_emission_intensity(-0.2, i_nom),
            0.0
        );
    }

    #[test]
    fn offending_device_diagnostic_on_fault_paused() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 10,
        };
        let bad_diode_id = GenEntityId {
            index: 42,
            generation: 3,
        };
        let mut bad_params = DiodeModelParams::preset_1n4148();
        bad_params.is0_a = f64::NAN;
        let mut b_d = IslandBuilder::new(1, NetId(0), cfg);
        b_d.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b_d.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
        b_d.add_diode_silicon(NetId(2), NetId(0), bad_params, 0.0, 0.0);
        b_d.tag_last_device(bad_diode_id);
        let mut i_d = b_d.build();
        assert!(i_d.step().is_err());
        assert_eq!(
            i_d.status,
            IslandStatus::FaultPaused {
                offending_device: Some(bad_diode_id),
                code: FaultCode::NewtonDivergenceAtMinDt,
            }
        );

        let bad_res_id = GenEntityId {
            index: 7,
            generation: 1,
        };
        let mut b_r = IslandBuilder::new(2, NetId(0), cfg);
        b_r.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b_r.add_resistor(NetId(1), NetId(0), f64::NAN, 0.0, 0.0);
        b_r.tag_last_device(bad_res_id);
        let mut i_r = b_r.build();
        assert!(i_r.step().is_err());
        assert_eq!(
            i_r.status,
            IslandStatus::FaultPaused {
                offending_device: Some(bad_res_id),
                code: FaultCode::NewtonDivergenceAtMinDt,
            }
        );
    }

    #[test]
    fn bjt_internal_node_collapsing_and_contact_folding_equivalence() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };

        // Partial collapsing: only RC != 0 allocates an internal node.
        let mut partial = BjtModelParams::preset_2n2222a();
        partial.rb_ohm = 0.0;
        partial.rc_ohm = 2.0;
        partial.re_ohm = 0.0;
        let mut bp = IslandBuilder::new(0, NetId(0), cfg);
        let h_partial = bp.add_bjt_npn(NetId(1), NetId(2), NetId(0), partial, 0.0, 0.0, 0.0);
        let ip = bp.build();
        assert_eq!(ip.num_nodes(), 3); // NetId(1), NetId(2), c_prime
        assert_eq!(h_partial.b_prime_node, Some(0));
        assert!(h_partial.c_prime_node.is_some() && h_partial.c_prime_node != Some(1));
        assert_eq!(h_partial.e_prime_node, None);

        // Full equivalence: folded BJT (RB, RC, RE + contact resistances) vs
        // collapsed zero-R BJT with explicit external resistors.
        let p_folded = BjtModelParams::preset_2n2222a();
        let (rcb, rcc, rce) = (0.08, 0.07, 0.09);

        let mut b_fold = IslandBuilder::new(1, NetId(0), cfg);
        b_fold.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_fold.add_battery_dc_with_esr(NetId(2), NetId(0), 2.0, 0.0, 0.0, 0.0);
        b_fold.add_resistor(NetId(1), NetId(3), 1_000.0, 0.0, 0.0);
        b_fold.add_resistor(NetId(2), NetId(4), 10_000.0, 0.0, 0.0);
        b_fold.add_resistor(NetId(5), NetId(0), 100.0, 0.0, 0.0);
        let h_fold = b_fold.add_bjt_npn(NetId(4), NetId(3), NetId(5), p_folded, rcb, rcc, rce);
        let mut i_fold = b_fold.build();
        // 5 external + 2 aux + 3 internal = 10 total.
        assert_eq!(i_fold.num_nodes(), 8);

        let mut p_zero = p_folded;
        p_zero.rb_ohm = 0.0;
        p_zero.rc_ohm = 0.0;
        p_zero.re_ohm = 0.0;
        let mut b_exp = IslandBuilder::new(2, NetId(0), cfg);
        b_exp.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_exp.add_battery_dc_with_esr(NetId(2), NetId(0), 2.0, 0.0, 0.0, 0.0);
        b_exp.add_resistor(NetId(1), NetId(3), 1_000.0, 0.0, 0.0);
        b_exp.add_resistor(NetId(2), NetId(4), 10_000.0, 0.0, 0.0);
        b_exp.add_resistor(NetId(5), NetId(0), 100.0, 0.0, 0.0);
        b_exp.add_resistor(NetId(4), NetId(6), p_folded.rb_ohm + rcb, 0.0, 0.0);
        b_exp.add_resistor(NetId(3), NetId(7), p_folded.rc_ohm + rcc, 0.0, 0.0);
        b_exp.add_resistor(NetId(5), NetId(8), p_folded.re_ohm + rce, 0.0, 0.0);
        let h_exp = b_exp.add_bjt_npn(NetId(6), NetId(7), NetId(8), p_zero, 0.0, 0.0, 0.0);
        let mut i_exp = b_exp.build();
        assert_eq!(i_exp.num_nodes(), 8);

        advance_until(&mut i_fold, 50_000_000_000, 5_000);
        advance_until(&mut i_exp, 50_000_000_000, 5_000);

        for node in 0..5 {
            assert!(
                (i_fold.sol_np1[node] - i_exp.sol_np1[node]).abs() <= 1e-10,
                "node {node} mismatch: {} vs {}",
                i_fold.sol_np1[node],
                i_exp.sol_np1[node]
            );
        }
        let (v1_f, v2_f) = i_fold.bjt_junction_voltages(h_fold.dev_idx).unwrap();
        let (v1_e, v2_e) = i_exp.bjt_junction_voltages(h_exp.dev_idx).unwrap();
        assert!((v1_f - v1_e).abs() <= 1e-10);
        assert!((v2_f - v2_e).abs() <= 1e-10);
    }

    #[test]
    fn bjt_npn_and_pnp_dc_active_saturation_early_and_high_injection() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };

        // NPN (2N2222A) forward-active: V_CC = 5 V, R_C = 1 kOhm, V_BB = 2 V, R_B = 100 kOhm.
        let npn = BjtModelParams::preset_2n2222a();
        let mut b_act = IslandBuilder::new(0, NetId(0), cfg);
        b_act.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_act.add_battery_dc_with_esr(NetId(2), NetId(0), 2.0, 0.0, 0.0, 0.0);
        b_act.add_resistor(NetId(1), NetId(3), 1_000.0, 0.0, 0.0);
        b_act.add_resistor(NetId(2), NetId(4), 100_000.0, 0.0, 0.0);
        let h_act = b_act.add_bjt_npn(NetId(4), NetId(3), NetId(0), npn, 0.0, 0.0, 0.0);
        let mut i_act = b_act.build();
        advance_until(&mut i_act, 100_000_000_000, 5_000);
        let (ib, ic, ie) = i_act.bjt_static_terminal_currents(h_act.dev_idx).unwrap();
        let beta_eff = ic / ib;
        assert!(ib > 0.0 && ic > 0.0 && ie < 0.0);
        assert!(
            (ib + ic + ie).abs() <= 1e-15,
            "KCL violated: ib+ic+ie={}",
            ib + ic + ie
        );
        assert!(
            (beta_eff - npn.bf).abs() / npn.bf < 0.08,
            "unexpected NPN active beta_eff={beta_eff} vs bf={}",
            npn.bf
        );

        // NPN saturation: V_BB = 5 V, R_B = 10 kOhm, R_C = 1 kOhm.
        let mut b_sat = IslandBuilder::new(1, NetId(0), cfg);
        b_sat.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_sat.add_resistor(NetId(1), NetId(3), 1_000.0, 0.0, 0.0);
        b_sat.add_resistor(NetId(1), NetId(4), 10_000.0, 0.0, 0.0);
        let h_sat = b_sat.add_bjt_npn(NetId(4), NetId(3), NetId(0), npn, 0.0, 0.0, 0.0);
        let mut i_sat = b_sat.build();
        advance_until(&mut i_sat, 100_000_000_000, 5_000);
        let v_ce_sat = i_sat.sol_np1[1];
        let (v1_sat, v2_sat) = i_sat.bjt_junction_voltages(h_sat.dev_idx).unwrap();
        assert!(
            v1_sat > 0.5 && v2_sat > 0.3,
            "expected both junctions forward in sat"
        );
        assert!(
            (0.02..=0.25).contains(&v_ce_sat),
            "expected V_CE(sat) in [0.02, 0.25] V, got {v_ce_sat}"
        );

        // PNP (2N2907A) mirrored forward-active & saturation (emitter at +5 V).
        let pnp = BjtModelParams::preset_2n2907a();
        let mut b_pnp = IslandBuilder::new(2, NetId(0), cfg);
        b_pnp.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_pnp.add_battery_dc_with_esr(NetId(2), NetId(0), 3.0, 0.0, 0.0, 0.0);
        b_pnp.add_resistor(NetId(3), NetId(0), 1_000.0, 0.0, 0.0);
        b_pnp.add_resistor(NetId(2), NetId(4), 100_000.0, 0.0, 0.0);
        let h_pnp = b_pnp.add_bjt_pnp(NetId(4), NetId(3), NetId(1), pnp, 0.0, 0.0, 0.0);
        let mut i_pnp = b_pnp.build();
        advance_until(&mut i_pnp, 100_000_000_000, 5_000);
        let (ib_p, ic_p, ie_p) = i_pnp.bjt_static_terminal_currents(h_pnp.dev_idx).unwrap();
        let (v1_p, v2_p) = i_pnp.bjt_junction_voltages(h_pnp.dev_idx).unwrap();
        let st_p = i_pnp.bjt_runtime_state(h_pnp.dev_idx).unwrap();
        assert!(
            v1_p > 0.5 && v2_p < -1.0,
            "PNP junctions must be polarity-normalized"
        );
        assert!((st_p.pnjlim_v_be_ref - v1_p).abs() <= 1e-12);
        assert!((st_p.pnjlim_v_bc_ref - v2_p).abs() <= 1e-12);
        assert!(ib_p < 0.0 && ic_p < 0.0 && ie_p > 0.0);
        let beta_p = ic_p / ib_p;
        assert!(
            (beta_p - pnp.bf).abs() / pnp.bf < 0.08,
            "unexpected PNP active beta_eff={beta_p} vs bf={}",
            pnp.bf
        );

        // Early-effect slope dI_C / dV_CE ~ I_C / V_AF at fixed V_BE.
        let run_ic_at_vce = |vce: f64| -> f64 {
            let mut b = IslandBuilder::new(3, NetId(0), cfg);
            b.add_battery_dc_with_esr(NetId(1), NetId(0), 0.65, 0.0, 0.0, 0.0);
            b.add_battery_dc_with_esr(NetId(2), NetId(0), vce, 0.0, 0.0, 0.0);
            let h = b.add_bjt_npn(NetId(1), NetId(2), NetId(0), npn, 0.0, 0.0, 0.0);
            let mut island = b.build();
            advance_until(&mut island, 50_000_000_000, 5_000);
            island.bjt_static_terminal_currents(h.dev_idx).unwrap().1
        };
        let ic_lo = run_ic_at_vce(2.0);
        let ic_hi = run_ic_at_vce(10.0);
        let slope = (ic_hi - ic_lo) / 8.0;
        let expected_slope = ic_lo / (npn.vaf_v + 2.0 - 0.65);
        assert!(
            (slope - expected_slope).abs() / expected_slope < 0.05,
            "Early slope mismatch: got {slope}, expected ~{expected_slope}"
        );

        // High-injection beta roll-off when I_C > I_KF (0.2847 A).
        let mut b_hi = IslandBuilder::new(4, NetId(0), cfg);
        b_hi.add_battery_dc_with_esr(NetId(1), NetId(0), 1.05, 0.0, 0.0, 0.0);
        b_hi.add_battery_dc_with_esr(NetId(2), NetId(0), 5.0, 0.0, 0.0, 0.0);
        let h_hi = b_hi.add_bjt_npn(NetId(1), NetId(2), NetId(0), npn, 0.0, 0.0, 0.0);
        let mut i_hi = b_hi.build();
        advance_until(&mut i_hi, 50_000_000_000, 5_000);
        let (ib_hi, ic_hi_inj, _) = i_hi.bjt_static_terminal_currents(h_hi.dev_idx).unwrap();
        assert!(ic_hi_inj > npn.ikf_a);
        assert!(
            ic_hi_inj / ib_hi < 0.6 * npn.bf,
            "expected high-injection beta roll-off, got {}",
            ic_hi_inj / ib_hi
        );

        // Open-base floating-pin conditioning without ground leakage.
        let mut b_open = IslandBuilder::new(5, NetId(0), cfg);
        b_open.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b_open.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let h_open = b_open.add_bjt_npn(NetId(3), NetId(2), NetId(0), npn, 0.08, 0.08, 0.08);
        let mut i_open = b_open.build();
        advance_until(&mut i_open, 500_000_000_000, 5_000);
        assert_eq!(i_open.status, IslandStatus::RunningNominal);
        let v_c_open = i_open.sol_np1[1];
        assert!(
            (v_c_open - 5.0).abs() < 1e-3,
            "open-base BJT should remain cutoff near 5 V, got {v_c_open}"
        );
        let (v1_o, v2_o) = i_open.bjt_junction_voltages(h_open.dev_idx).unwrap();
        assert!(v1_o.is_finite() && v2_o.is_finite());
    }

    #[test]
    fn bjt_bv_ebo_reverse_breakdown_clamping_npn_and_pnp() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 1_000_000_000,
            max_newton_iters: 30,
        };

        // NPN 2N2222A: BV_EBO = 6.0 V, R_BV = 10 Ohm, driven by -15 V through 1 kOhm (collector open).
        let npn = BjtModelParams::preset_2n2222a();
        let mut b_npn = IslandBuilder::new(0, NetId(0), cfg);
        b_npn.add_battery_dc_with_esr(NetId(1), NetId(0), -15.0, 0.0, 0.0, 0.0);
        b_npn.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let h_npn = b_npn.add_bjt_npn(NetId(2), NetId(3), NetId(0), npn, 0.0, 0.0, 0.0);
        let mut i_npn = b_npn.build();
        advance_until(&mut i_npn, 50_000_000_000, 5_000);
        assert_eq!(i_npn.status, IslandStatus::RunningNominal);
        let (v1_npn, _) = i_npn.bjt_junction_voltages(h_npn.dev_idx).unwrap();
        let (ib_npn, _, _) = i_npn.bjt_static_terminal_currents(h_npn.dev_idx).unwrap();
        assert!(
            ib_npn < -8.0e-3,
            "expected NPN breakdown current < -8 mA, got {ib_npn}"
        );
        assert!(
            v1_npn < -npn.bv_ebo_v && v1_npn > -(npn.bv_ebo_v + 0.25),
            "expected NPN V_BE clamped near -6.0 V, got {v1_npn}"
        );

        // PNP 2N2907A: BV_EBO = 5.5 V, driven by +15 V through 1 kOhm (emitter at GND, collector open).
        let pnp = BjtModelParams::preset_2n2907a();
        let mut b_pnp = IslandBuilder::new(1, NetId(0), cfg);
        b_pnp.add_battery_dc_with_esr(NetId(1), NetId(0), 15.0, 0.0, 0.0, 0.0);
        b_pnp.add_resistor(NetId(1), NetId(2), 1_000.0, 0.0, 0.0);
        let h_pnp = b_pnp.add_bjt_pnp(NetId(2), NetId(3), NetId(0), pnp, 0.0, 0.0, 0.0);
        let mut i_pnp = b_pnp.build();
        advance_until(&mut i_pnp, 50_000_000_000, 5_000);
        assert_eq!(i_pnp.status, IslandStatus::RunningNominal);
        let (v1_pnp, _) = i_pnp.bjt_junction_voltages(h_pnp.dev_idx).unwrap();
        let (ib_pnp, _, _) = i_pnp.bjt_static_terminal_currents(h_pnp.dev_idx).unwrap();
        assert!(
            ib_pnp > 8.0e-3,
            "expected PNP breakdown current > 8 mA, got {ib_pnp}"
        );
        assert!(
            v1_pnp < -pnp.bv_ebo_v && v1_pnp > -(pnp.bv_ebo_v + 0.25),
            "expected PNP V_1 clamped near -5.5 V, got {v1_pnp}"
        );
    }

    #[test]
    fn bjt_nonlinear_charge_conservation_randomized_dt() {
        // Simple deterministic SplitMix64 PRNG for randomized timestep bounds.
        let mut rng_state = 0x51A6_2026_B170_C0DE_u64;
        let mut next_dt_fs = || -> u64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            200_000 + (z % 4_000_000_000) // 0.2 ns .. ~4 us
        };

        // Sub-check (a): Pure nonlinear depletion conservation for BOTH NPN and PNP.
        for (polarity, preset) in [
            (BjtPolarity::Npn, BjtModelParams::preset_2n2222a()),
            (BjtPolarity::Pnp, BjtModelParams::preset_2n2907a()),
        ] {
            let p = polarity.sign();
            let mut dep = preset;
            dep.is0_a = 0.0;
            dep.bv_ebo_v = f64::INFINITY;
            dep.rb_ohm = 0.0;
            dep.rc_ohm = 0.0;
            dep.re_ohm = 0.0;
            let cfg = IslandConfig {
                cshunt_f: 0.0,
                nominal_branch_gmin: 0.0,
                startup_ramp_fs: 0,
                initial_dt_fs: 500_000_000,
                max_newton_iters: 30,
            };
            let mut b = IslandBuilder::new(0, NetId(0), cfg);
            b.add_voltage_source_with_esr(
                NetId(1),
                NetId(0),
                VoltageWaveform::Sinusoid {
                    v_dc: 0.0,
                    v_amp: 3.0,
                    freq_hz: 200_000.0,
                    phase_rad: 0.0,
                    apply_startup_ramp: false,
                },
                0.0,
                0.0,
                0.0,
            );
            b.add_resistor(NetId(1), NetId(2), 100.0, 0.0, 0.0);
            let h = match polarity {
                BjtPolarity::Npn => b.add_bjt_npn(NetId(2), NetId(3), NetId(4), dep, 0.0, 0.0, 0.0),
                BjtPolarity::Pnp => b.add_bjt_pnp(NetId(2), NetId(3), NetId(4), dep, 0.0, 0.0, 0.0),
            };
            let c_ref_c = b.add_capacitor(NetId(3), NetId(0), 20.0e-12, 0.0, 0.0);
            let c_ref_e = b.add_capacitor(NetId(4), NetId(0), 25.0e-12, 0.0, 0.0);
            let mut island = b.build();

            let mut max_err_e = 0.0_f64;
            let mut max_err_c = 0.0_f64;
            let t_end = 10_000_000_000_u128; // 10 us (2 full cycles)
            let mut steps = 0usize;
            while island.island_time_fs < t_end {
                let cap_dt = next_dt_fs();
                island.current_dt_fs = island.current_dt_fs.min(cap_dt);
                assert!(island.step().is_ok());
                let st = island.bjt_runtime_state(h.dev_idx).unwrap();
                let q_e = island.cap_state(c_ref_e).unwrap().q;
                let q_c = island.cap_state(c_ref_c).unwrap().q;
                max_err_e = max_err_e.max((q_e - p * st.junc_be.q).abs());
                max_err_c = max_err_c.max((q_c - p * st.junc_bc.q).abs());
                steps += 1;
                assert!(steps < 5_000);
            }
            assert!(
                max_err_e <= 1e-13,
                "{polarity:?} BE depletion conservation error={max_err_e}"
            );
            assert!(
                max_err_c <= 1e-13,
                "{polarity:?} BC depletion conservation error={max_err_c}"
            );
        }

        // Sub-check (b): Active coupled transcapacitance cycle returning smoothly to 0 V rest.
        let active = BjtModelParams::preset_2n2222a();
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 100_000_000,
            max_newton_iters: 30,
        };
        let mut b = IslandBuilder::new(1, NetId(0), cfg);
        let src_b_idx = 0usize;
        let src_c_idx = 1usize;
        b.add_voltage_source_with_esr(
            NetId(1),
            NetId(0),
            VoltageWaveform::PiecewiseStep {
                v_initial: 0.0,
                v_final: 0.72,
                t_start_fs: 0,
                t_rise_fs: 1_000_000_000,
            },
            0.0,
            0.0,
            0.0,
        );
        b.add_voltage_source_with_esr(
            NetId(2),
            NetId(0),
            VoltageWaveform::PiecewiseStep {
                v_initial: 0.0,
                v_final: 5.0,
                t_start_fs: 0,
                t_rise_fs: 1_000_000_000,
            },
            0.0,
            0.0,
            0.0,
        );
        b.add_resistor(NetId(1), NetId(3), 100.0, 0.0, 0.0);
        b.add_resistor(NetId(2), NetId(4), 100.0, 0.0, 0.0);
        let h = b.add_bjt_npn(NetId(3), NetId(4), NetId(0), active, 0.0, 0.0, 0.0);
        let mut island = b.build();

        // Phase 1: drive into forward-active where cross-transcapacitance dQ_BE/dV_2 is active.
        let t1 = 2_000_000_000_u128;
        while island.island_time_fs < t1 {
            island.current_dt_fs = island.current_dt_fs.min(next_dt_fs());
            assert!(island.step().is_ok());
        }
        let (v1_pk, v2_pk) = island.bjt_junction_voltages(h.dev_idx).unwrap();
        let eval_pk = eval_bjt_intrinsic(&active, T_NOM_K, v1_pk, v2_pk);
        assert!(
            eval_pk.q_be.d_v2.abs() > 1e-16,
            "expected non-zero cross-transcapacitance during active cycle"
        );

        // Phase 2: modulate collector while active across randomized dt.
        island.set_source_waveform(
            src_c_idx,
            VoltageWaveform::Sinusoid {
                v_dc: 3.0,
                v_amp: 2.0,
                freq_hz: 250_000.0,
                phase_rad: 0.0,
                apply_startup_ramp: false,
            },
        );
        let t2 = 6_000_000_000_u128;
        while island.island_time_fs < t2 {
            island.current_dt_fs = island.current_dt_fs.min(next_dt_fs());
            assert!(island.step().is_ok());
        }

        // Phase 3: return both Base and Collector smoothly to 0 V rest.
        let (v1_now, v2_now) = island.bjt_junction_voltages(h.dev_idx).unwrap();
        assert!(v1_now.is_finite() && v2_now.is_finite());
        let v_c_now = island.sol_np1[1];
        island.set_source_waveform(
            src_b_idx,
            VoltageWaveform::PiecewiseStep {
                v_initial: 0.72,
                v_final: 0.0,
                t_start_fs: t2,
                t_rise_fs: 1_000_000_000,
            },
        );
        island.set_source_waveform(
            src_c_idx,
            VoltageWaveform::PiecewiseStep {
                v_initial: v_c_now,
                v_final: 0.0,
                t_start_fs: t2,
                t_rise_fs: 1_000_000_000,
            },
        );
        advance_until(&mut island, 20_000_000_000, 10_000);
        let st_end = island.bjt_runtime_state(h.dev_idx).unwrap();
        assert!(
            st_end.junc_be.q.abs() <= 1e-13,
            "BE charge ratcheted after active cycle: {}",
            st_end.junc_be.q
        );
        assert!(
            st_end.junc_bc.q.abs() <= 1e-13,
            "BC charge ratcheted after active cycle: {}",
            st_end.junc_bc.q
        );
    }

    #[test]
    fn bjt_common_emitter_inverter_switching_transient() {
        let cfg = IslandConfig {
            cshunt_f: 0.5e-12,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: 5_000_000_000,
            max_newton_iters: 30,
        };
        let npn = BjtModelParams::preset_2n2222a();
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.0, 0.0, 0.0);
        b.add_voltage_source_with_esr(
            NetId(2),
            NetId(0),
            VoltageWaveform::PiecewiseStep {
                v_initial: 0.0,
                v_final: 5.0,
                t_start_fs: 500_000_000_000, // 500 ns
                t_rise_fs: 10_000_000_000,   // 10 ns
            },
            0.0,
            0.0,
            0.0,
        );
        b.add_resistor(NetId(1), NetId(3), 1_000.0, 0.0, 0.0);
        b.add_resistor(NetId(2), NetId(4), 10_000.0, 0.0, 0.0);
        b.add_bjt_npn(NetId(4), NetId(3), NetId(0), npn, 0.08, 0.08, 0.08);
        let mut island = b.build();

        // Before input edge: cutoff, V_C ~= 5.0 V.
        advance_until(&mut island, 400_000_000_000, 5_000);
        assert!((island.sol_np1[2] - 5.0).abs() < 1e-2);

        // After rising edge: saturation, V_C < 0.25 V.
        advance_until(&mut island, 1_500_000_000_000, 10_000);
        assert!(island.sol_np1[2] < 0.25);

        // Turn off input and confirm recovery back to cutoff (~5.0 V).
        let t_off = 1_500_000_000_000_u128;
        island.set_source_waveform(
            1,
            VoltageWaveform::PiecewiseStep {
                v_initial: 5.0,
                v_final: 0.0,
                t_start_fs: t_off,
                t_rise_fs: 10_000_000_000,
            },
        );
        advance_until(&mut island, 3_500_000_000_000, 10_000);
        assert!((island.sol_np1[2] - 5.0).abs() < 1e-2);
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn tier2_bdf1_gmin_recovery_escalates_and_returns_to_nominal() {
        // Analytically matched stiff Gmin-stepping case accounting for `ResistorCarbon`
        // also stamping `active_branch_gmin` across (1, 2): at high `Gmin`, `R` and diode
        // form a 50/50 divider (`v_hat_0 = 0.55 V < V_crit ≈ 0.84 V`) that converges within
        // `max_newton_iters = 8`. At nominal `Gmin = 1e-12 S`, `v_hat_0 ≈ 1.01 V > V_crit`
        // triggers `pnjlim` beyond 8 iterations, forcing Tier-2 escalation, clean ramp-down
        // across every decade, `FinalNominalBdf1Refresh`, and resumed `TR-BDF2`.
        let stiff_diode = DiodeModelParams {
            is0_a: 1e-16,
            n_ideality: 1.0,
            r_series_ohm: 0.0,
            bv_v: None,
            r_bv_ohm: 10.0,
            cj0_f: 0.0,
            vj_v: 0.7,
            m_grading: 0.333,
            fc_coeff: 0.5,
            tt_s: 0.0,
            eg_ev: crate::semiconductor::SI_BANDGAP_EV,
            xti: crate::semiconductor::DEFAULT_XTI,
        };
        for use_branch_b in [false, true] {
            let cfg = IslandConfig {
                cshunt_f: 0.0,
                nominal_branch_gmin: 1e-12,
                startup_ramp_fs: 0,
                initial_dt_fs: DT_MIN_FS,
                max_newton_iters: 8,
            };
            let mut b = IslandBuilder::new(u16::from(use_branch_b), NetId(0), cfg);
            let wf = if use_branch_b {
                VoltageWaveform::PiecewiseStep {
                    v_initial: 0.0,
                    v_final: 1.1,
                    t_start_fs: u128::from(DT_MIN_FS),
                    t_rise_fs: 1,
                }
            } else {
                VoltageWaveform::ColdStartDc { v_nom: 1.1 }
            };
            b.add_voltage_source_with_esr(NetId(1), NetId(0), wf, 0.0, 0.0, 0.0);
            b.add_resistor(NetId(1), NetId(2), 100e9, 0.0, 0.0);
            b.add_diode_silicon(NetId(2), NetId(0), stiff_diode, 0.0, 0.0);
            let mut island = b.build();

            if use_branch_b {
                // Consume Step 0 (t=0..10ps BDF-1 refresh at 0 V) so Step 1 enters TR-BDF2.
                assert!(island.step().is_ok());
                island.current_dt_fs = DT_MIN_FS;
            }

            // Schedule a breakpoint slightly ahead to exercise Tier-2 clamping/pruning.
            let bp_fs = island.island_time_fs + 30_000;
            let _ = island.breakpoints.schedule(bp_fs, island.island_time_fs);

            let mut max_gmin_seen = island.active_branch_gmin;
            let mut saw_recovery_status = false;
            let mut saw_resumed_tr_bdf2 = false;
            for _ in 0..30 {
                let outcome = island.step().expect("Tier-2 should recover stiff diode");
                max_gmin_seen = max_gmin_seen.max(island.active_branch_gmin);
                if island.status == IslandStatus::RecoveryDampedOrBdf1 {
                    saw_recovery_status = true;
                }
                if saw_recovery_status
                    && !outcome.used_bdf1_refresh
                    && island.status == IslandStatus::RunningNominal
                    && island.active_branch_gmin == 1e-12
                {
                    saw_resumed_tr_bdf2 = true;
                    break;
                }
            }
            assert!(
                max_gmin_seen > 1e-12 && max_gmin_seen <= TIER2_GMIN_MAX,
                "branch_b={use_branch_b}: expected Tier-2 Gmin escalation in (1e-12, 1e-7], saw {max_gmin_seen}"
            );
            assert!(saw_recovery_status);
            assert!(
                saw_resumed_tr_bdf2,
                "branch_b={use_branch_b}: expected clean return to nominal TR-BDF2"
            );
            assert_eq!(island.active_branch_gmin, 1e-12);
            assert_eq!(island.tier2_phase, Tier2RecoveryPhase::Inactive);
            assert_eq!(island.status, IslandStatus::RunningNominal);
        }

        // Verify Tier-3 fault transition unconditionally restores active_branch_gmin
        // even when faulting from an elevated Gmin rung (budget exhausted) and syncs junc_v_ref.
        let cfg_fault = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 1,
        };
        let mut b_fault = IslandBuilder::new(2, NetId(0), cfg_fault);
        b_fault.add_battery_dc_with_esr(NetId(1), NetId(0), 50.0, 0.0, 0.0, 0.0);
        b_fault.add_resistor(NetId(1), NetId(2), 100e6, 0.0, 0.0);
        let h_bjt = b_fault.add_bjt_npn(
            NetId(2),
            NetId(1),
            NetId(0),
            BjtModelParams::preset_2n2222a(),
            0.0,
            0.0,
            0.0,
        );
        let mut i_fault = b_fault.build();
        i_fault.active_branch_gmin = 1e-8;
        i_fault.tier2_phase = Tier2RecoveryPhase::SteppingDown { ladder_idx: 4 };
        i_fault.tier2_recovery_steps = MAX_TIER2_RECOVERY_STEPS;
        assert!(i_fault.step().is_err());
        assert!(matches!(i_fault.status, IslandStatus::FaultPaused { .. }));
        assert_eq!(i_fault.active_branch_gmin, 1e-12);
        assert_eq!(i_fault.tier2_phase, Tier2RecoveryPhase::Inactive);
        assert_eq!(i_fault.tier2_recovery_steps, 0);
        let bjt_st = i_fault.bjt_runtime_state(h_bjt.dev_idx).unwrap();
        let (v1_c, v2_c) = i_fault.bjt_junction_voltages(h_bjt.dev_idx).unwrap();
        assert_eq!(bjt_st.pnjlim_v_be_ref, v1_c);
        assert_eq!(bjt_st.pnjlim_v_bc_ref, v2_c);
    }

    #[test]
    fn audit_followups_non_finite_pot_alpha_and_led_inom_fault_cleanly() {
        let cfg = IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 0.0,
            startup_ramp_fs: 0,
            initial_dt_fs: DT_MIN_FS,
            max_newton_iters: 10,
        };

        for bad_alpha in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let pot_id = GenEntityId {
                index: 11,
                generation: 2,
            };
            let mut b = IslandBuilder::new(0, NetId(0), cfg);
            b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
            b.add_potentiometer(
                NetId(1),
                NetId(2),
                NetId(0),
                1_000.0,
                bad_alpha,
                0.0,
                0.0,
                0.0,
            );
            b.tag_last_device(pot_id);
            let mut island = b.build();
            assert!(island.step().is_err());
            assert_eq!(
                island.status,
                IslandStatus::FaultPaused {
                    offending_device: Some(pot_id),
                    code: FaultCode::NewtonDivergenceAtMinDt,
                }
            );
            assert_eq!(island.active_branch_gmin, 0.0);
        }

        let led_id = GenEntityId {
            index: 19,
            generation: 4,
        };
        let mut b_led = IslandBuilder::new(1, NetId(0), cfg);
        b_led.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 1.0, 0.0, 0.0);
        b_led.add_resistor(NetId(1), NetId(2), 330.0, 0.0, 0.0);
        b_led.add_led_indicator(
            NetId(2),
            NetId(0),
            DiodeModelParams::led_from_color(crate::semiconductor::LedColor::Red),
            f64::NAN,
            0.0,
            0.0,
        );
        b_led.tag_last_device(led_id);
        let mut i_led = b_led.build();
        assert!(i_led.step().is_err());
        assert_eq!(
            i_led.status,
            IslandStatus::FaultPaused {
                offending_device: Some(led_id),
                code: FaultCode::NewtonDivergenceAtMinDt,
            }
        );
    }

    fn stage22_cfg() -> IslandConfig {
        IslandConfig {
            cshunt_f: 0.0,
            nominal_branch_gmin: 1e-12,
            startup_ramp_fs: DEFAULT_STARTUP_RAMP_FS,
            initial_dt_fs: 1_000_000_000, // 1 us
            max_newton_iters: 30,
        }
    }

    fn build_motor_flyback_island(with_diode: bool) -> (MnaIsland, usize, usize) {
        let mut b = IslandBuilder::new(0, NetId(0), stage22_cfg());
        let n_batt = NetId(1);
        let n_motor = NetId(2);
        b.add_battery_dc_with_esr(n_batt, NetId(0), 9.0, 0.1, 0.0, 0.0);
        let switch_idx = b.add_switch_tactile_spst(n_batt, n_motor, true, 0.05, 0.0, 0.0);
        let motor_idx = b.add_dc_motor(
            n_motor,
            NetId(0),
            2.0,  // R_arm
            5e-3, // inductance
            1e-9, // parasitic cap
            0.05, // K_t
            0.05, // K_e
            1e-5, // J_rotor
            1e-3, // B_visc
            6.0,  // V_arc
            0.0,
            0.0,
        );
        if with_diode {
            b.add_diode_silicon(
                NetId(0),
                n_motor,
                DiodeModelParams::preset_1n4007(),
                0.0,
                0.0,
            );
        }
        (b.build(), switch_idx, motor_idx)
    }

    /// Advances to `t_target_fs`, asserting every step succeeds and tracking
    /// the signed min/max of `sol_np1[1]` (the motor-pos node in flyback
    /// circuits). Callers must first advance past the switch ramp so the
    /// pre-opening ~9 V terminal voltage is not mistaken for a spike.
    fn advance_tracking_extrema(
        island: &mut MnaIsland,
        t_target_fs: u128,
        max_steps: usize,
    ) -> (f64, f64) {
        let mut steps = 0;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        while island.island_time_fs < t_target_fs {
            assert!(steps < max_steps, "exceeded max_steps={max_steps}");
            let remaining = t_target_fs - island.island_time_fs;
            if remaining < u128::from(island.current_dt_fs) {
                let _ = island
                    .breakpoints
                    .schedule(t_target_fs, island.island_time_fs);
            }
            assert!(
                island.step().is_ok(),
                "step failed at t={}",
                island.island_time_fs
            );
            v_min = v_min.min(island.sol_np1[1]);
            v_max = v_max.max(island.sol_np1[1]);
            steps += 1;
        }
        (v_min, v_max)
    }

    #[test]
    fn dc_motor_spins_up_and_runtime_state_tracks() {
        let (mut island, _switch_idx, motor_idx) = build_motor_flyback_island(false);
        advance_until(&mut island, 200_000_000_000_000, 200_000); // 200 ms
        let st = island.dc_motor_runtime_state(motor_idx).unwrap();
        assert!(st.omega_rad_s > 50.0, "omega={}", st.omega_rad_s);
        assert!(st.winding_inductor.phi.is_finite());
        assert!(st.parasitic_cap.q.is_finite());
        assert!(st.rotor_angle_rad >= 0.0 && st.rotor_angle_rad < std::f64::consts::TAU);
        assert_eq!(island.status, IslandStatus::RunningNominal);
        // Non-motor device index returns None.
        assert!(island.dc_motor_runtime_state(999).is_none());
    }

    #[test]
    fn motor_flyback_without_diode_hits_arcing_clamp_and_decays() {
        let (mut island, switch_idx, motor_idx) = build_motor_flyback_island(false);
        advance_until(&mut island, 200_000_000_000_000, 200_000); // spin up, 200 ms
        assert!(
            island
                .dc_motor_runtime_state(motor_idx)
                .unwrap()
                .omega_rad_s
                > 50.0,
            "motor must be spinning before switch opens"
        );
        assert!(island.set_switch_spst_closed(switch_idx, false));
        let t_open = island.island_time_fs;
        // Skip the 5 us opening ramp (terminal voltage still near 9 V there).
        advance_until(
            &mut island,
            t_open + u128::from(DEFAULT_SWITCH_RAMP_FS),
            200_000,
        );
        let (v_min, _v_max) =
            advance_tracking_extrema(&mut island, t_open + 35_000_000_000_000, 200_000);
        assert!(
            v_min < -6.0,
            "flyback undershoot {v_min} V must reach V_arc=6 V"
        );
        assert!(
            v_min > -30.0,
            "flyback undershoot {v_min} V must stay bounded by the arc clamp"
        );
        advance_until(&mut island, t_open + 130_000_000_000_000, 200_000);
        assert!(
            island.sol_np1[1].abs() < 1.0,
            "flyback must decay, |v|={}",
            island.sol_np1[1]
        );
        let st = island.dc_motor_runtime_state(motor_idx).unwrap();
        assert!(
            st.omega_rad_s > 0.0,
            "rotor must still coast, omega={}",
            st.omega_rad_s
        );
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn motor_flyback_with_antiparallel_diode_clamps_overshoot() {
        let (mut island, switch_idx, motor_idx) = build_motor_flyback_island(true);
        advance_until(&mut island, 200_000_000_000_000, 200_000); // spin up, 200 ms
        assert!(
            island
                .dc_motor_runtime_state(motor_idx)
                .unwrap()
                .omega_rad_s
                > 50.0,
            "motor must be spinning before switch opens"
        );
        assert!(island.set_switch_spst_closed(switch_idx, false));
        let t_open = island.island_time_fs;
        // Skip the 5 us opening ramp (terminal voltage still near 9 V there).
        advance_until(
            &mut island,
            t_open + u128::from(DEFAULT_SWITCH_RAMP_FS),
            200_000,
        );
        let (v_min, v_max) =
            advance_tracking_extrema(&mut island, t_open + 35_000_000_000_000, 200_000);
        assert!(
            v_min < -0.3,
            "diode should conduct during flyback, v_min={v_min}"
        );
        assert!(
            v_min > -1.3,
            "diode-clamped undershoot {v_min} V must stay near ~0.7-1.1 V"
        );
        // After winding current decays, the terminal settles at back-EMF
        // (Ke * omega < 9 V); it must never overshoot the supply.
        assert!(
            v_max < 9.0,
            "no positive overshoot after ramp, v_max={v_max}"
        );
        advance_until(&mut island, t_open + 130_000_000_000_000, 200_000);
        assert!(
            island
                .dc_motor_runtime_state(motor_idx)
                .unwrap()
                .omega_rad_s
                > 0.0,
            "rotor must still coast"
        );
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn bench_supply_cv_then_cc_droop_and_setter_validation() {
        let mut b = IslandBuilder::new(0, NetId(0), stage22_cfg());
        let bench_idx = b.add_bench_supply(NetId(1), NetId(0), 5.0, 0.1, 0.1, 0.08, 0.08);
        b.add_resistor(NetId(1), NetId(0), 100.0, 0.0, 0.0);
        let mut island = b.build();
        advance_until(&mut island, 5_000_000_000_000, 10_000); // 5 ms
        assert!(
            (island.sol_np1[0] - 5.0).abs() < 0.05,
            "CV mode: v={}",
            island.sol_np1[0]
        );
        assert!(!island.set_bench_supply_voltage(bench_idx, f64::NAN));
        assert!(!island.set_bench_supply_current_limit(bench_idx, 0.0));
        assert!(!island.set_bench_supply_current_limit(bench_idx, -1.0));
        assert!(!island.set_bench_supply_voltage(999, 5.0));
        assert!(island.set_bench_supply_current_limit(bench_idx, 0.01));
        advance_until(&mut island, 10_000_000_000_000, 10_000);
        assert!(
            island.sol_np1[0] < 3.0,
            "CC droop must pull output down, v={}",
            island.sol_np1[0]
        );
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn electrolytic_charges_forward_and_holds_reverse_bias() {
        let mut b = IslandBuilder::new(0, NetId(0), stage22_cfg());
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.1, 0.0, 0.0);
        b.add_capacitor_electrolytic(NetId(1), NetId(0), 100e-6, 25.0, 0.1, 0.08, 0.08);
        let mut island = b.build();
        advance_until(&mut island, 10_000_000_000_000, 10_000); // 10 ms
        assert!(
            island.cap_states[0].dv > 4.99,
            "forward cap dv={}",
            island.cap_states[0].dv
        );
        assert_eq!(island.status, IslandStatus::RunningNominal);

        // Reverse bias: cap pos on ground, neg on the 5 V rail (V_cap = -5 V).
        let mut b_rev = IslandBuilder::new(1, NetId(0), stage22_cfg());
        b_rev.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.1, 0.0, 0.0);
        b_rev.add_capacitor_electrolytic(NetId(0), NetId(1), 100e-6, 25.0, 0.1, 0.08, 0.08);
        let mut island_rev = b_rev.build();
        advance_until(&mut island_rev, 2_000_000_000_000, 10_000); // 2 ms
        // The smooth I_S,rev = 1e-14 A, N_rev = 1 exponential leakage cannot
        // hold a full -5 V reverse bias: it clamps the cap voltage to a
        // bounded negative value without faulting.
        assert!(
            island_rev.cap_states[0].dv < -0.1,
            "reverse leakage must conduct, cap dv={}",
            island_rev.cap_states[0].dv
        );
        assert!(
            island_rev.cap_states[0].dv > -2.0,
            "reverse leakage must clamp, cap dv={}",
            island_rev.cap_states[0].dv
        );
        assert_eq!(island_rev.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn switch_spst_ramp_and_spdt_throw_switching() {
        let mut b = IslandBuilder::new(0, NetId(0), stage22_cfg());
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.1, 0.0, 0.0);
        let spst_idx = b.add_switch_tactile_spst(NetId(1), NetId(2), false, 0.05, 0.0, 0.0);
        b.add_resistor(NetId(2), NetId(0), 1_000.0, 0.0, 0.0);
        let spdt_idx = b.add_switch_spdt(NetId(1), NetId(3), NetId(4), true, 0.05, 0.0, 0.0, 0.0);
        b.add_resistor(NetId(3), NetId(0), 1_000.0, 0.0, 0.0);
        b.add_resistor(NetId(4), NetId(0), 1_000.0, 0.0, 0.0);
        let mut island = b.build();
        // Node indices: 0=batt, 1=spst load, 2=spdt A, 3=spdt B.
        advance_until(&mut island, 1_000_000_000_000, 10_000); // 1 ms
        assert!(
            island.sol_np1[1] < 1e-6,
            "open SPST load v={}",
            island.sol_np1[1]
        );
        assert!(
            island.sol_np1[2] > 4.9,
            "SPDT throw A v={}",
            island.sol_np1[2]
        );
        assert!(
            island.sol_np1[3] < 1e-6,
            "SPDT throw B open v={}",
            island.sol_np1[3]
        );
        assert!(
            island.set_switch_spst_closed(spst_idx, false),
            "idempotent open"
        );
        assert!(
            island.set_switch_spdt_throw(spdt_idx, 0),
            "idempotent throw A"
        );
        assert!(
            !island.set_switch_spdt_throw(spdt_idx, 2),
            "throw > 1 rejected"
        );
        assert!(island.set_switch_spst_closed(spst_idx, true));
        assert!(island.set_switch_spdt_throw(spdt_idx, 1));
        advance_until(&mut island, 2_000_000_000_000, 10_000);
        assert!(
            island.sol_np1[1] > 4.9,
            "closed SPST load v={}",
            island.sol_np1[1]
        );
        assert!(
            island.sol_np1[2] < 1e-6,
            "SPDT throw A open v={}",
            island.sol_np1[2]
        );
        assert!(
            island.sol_np1[3] > 4.9,
            "SPDT throw B v={}",
            island.sol_np1[3]
        );
        assert_eq!(island.status, IslandStatus::RunningNominal);
    }

    #[test]
    fn invalid_island_config_faults_instead_of_masking() {
        let mut cfg = stage22_cfg();
        cfg.cshunt_f = f64::NAN;
        let mut b = IslandBuilder::new(0, NetId(0), cfg);
        b.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.1, 0.0, 0.0);
        let mut island = b.build();
        assert!(island.step().is_err());
        assert_eq!(
            island.status,
            IslandStatus::FaultPaused {
                offending_device: None,
                code: FaultCode::SingularJacobianMatrix,
            }
        );

        let mut cfg2 = stage22_cfg();
        cfg2.nominal_branch_gmin = -1e-12;
        let mut b2 = IslandBuilder::new(1, NetId(0), cfg2);
        b2.add_battery_dc_with_esr(NetId(1), NetId(0), 5.0, 0.1, 0.0, 0.0);
        let mut island2 = b2.build();
        assert!(island2.step().is_err());
        assert!(matches!(
            island2.status,
            IslandStatus::FaultPaused {
                code: FaultCode::SingularJacobianMatrix,
                ..
            }
        ));
    }
}
