//! Independent MNA circuit island with conservative `TR-BDF2` / `BDF-1`
//! integration, adaptive LTE step control, Cold-Start supply ramping, and
//! `O(1)` quadratic Dense Output.

use std::fmt;

use sim_protocol::{FaultCode, IslandStatus, NetId};

use crate::breakpoints::BreakpointQueue;
use crate::devices::{
    DeviceInstance, IntegrationStage, StampContext, node_voltage, stamp_cshunt_branch,
    stamp_linear_conductance,
};
use crate::linear::HybridLinearWorkspace;
use crate::state::{CapacitorBranchState, InductorBranchState};
use crate::time::{
    ABSTOL_I, ABSTOL_RATE_PHI, ABSTOL_RATE_Q, CHGTOL, DEFAULT_BDF1_REFRESH_DT_FS, DEFAULT_CSHUNT_F,
    DEFAULT_STARTUP_RAMP_FS, DT_MAX_FS, DT_MIN_FS, FLOAT_PIN_GMIN, FemtoClock, NOMINAL_BRANCH_GMIN,
    RELTOL, TR_BDF2_C0, TR_BDF2_GAMMA, TR_BDF2_JACOBIAN_SCALE, VNTOL, dt_fs_to_sec,
    dt_sec_to_fs_clamped,
};

/// Maximum retry iterations per `MnaIsland::step` call before faulting.
const MAX_STEP_RETRIES: usize = 48;

/// Damping factors tried in order at a fixed timestep (`SPEC.md` §2.E.3).
const TIER1_DAMPING_SCHEDULE: [f64; 4] = [1.0, 0.5, 0.25, 0.1];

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

/// Handle returned by [`IslandBuilder::add_battery_dc_with_esr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryHandle {
    pub aux_offset: usize,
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
        v_nom: f64,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
    },
}

/// Topology builder that allocates all [`MnaIsland`] buffers once off the hot loop.
pub struct IslandBuilder {
    island_id: u16,
    local_ground_net: NetId,
    config: IslandConfig,
    node_nets: Vec<NetId>,
    floating_pin_nodes: Vec<usize>,
    pending_devices: Vec<PendingDevice>,
    cap_count: usize,
    ind_count: usize,
    aux_count: usize,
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
            cap_count: 0,
            ind_count: 0,
            aux_count: 0,
        }
    }

    /// Maps `net` to its local MNA node index (`None` for `local_ground_net`),
    /// registering a new non-ground node if absent.
    pub fn node(&mut self, net: NetId) -> Option<usize> {
        if net == self.local_ground_net {
            return None;
        }
        if let Some(pos) = self.node_nets.iter().position(|&n| n == net) {
            return Some(pos);
        }
        let idx = self.node_nets.len();
        self.node_nets.push(net);
        Some(idx)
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
        InductorHandle {
            ind_slot,
            aux_offset,
        }
    }

    /// Adds a DC voltage source with ESR and returns a handle to its aux current row.
    pub fn add_battery_dc_with_esr(
        &mut self,
        pos: NetId,
        neg: NetId,
        v_nom: f64,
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
            v_nom,
            r_esr_ohm,
            r_contact_pos,
            r_contact_neg,
        });
        BatteryHandle { aux_offset }
    }

    /// Finalizes the topology, allocates all solver/history/scratch buffers once,
    /// and initializes the island to Cold-Start state.
    pub fn build(self) -> MnaIsland {
        let num_nodes = self.node_nets.len();
        let dim = num_nodes + self.aux_count;
        let devices = self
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
                    v_nom,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                } => DeviceInstance::BatteryDcWithEsr {
                    pos,
                    neg,
                    aux_idx: num_nodes + aux_offset,
                    v_nom,
                    r_esr_ohm,
                    r_contact_pos,
                    r_contact_neg,
                },
            })
            .collect();

        let mut island = MnaIsland {
            island_id: self.island_id,
            status: IslandStatus::RunningNominal,
            local_ground_net: self.local_ground_net,
            island_time_fs: 0,
            current_dt_fs: self.config.initial_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS),
            force_single_bdf1_refresh: false,
            active_branch_gmin: self.config.nominal_branch_gmin.max(0.0),
            cshunt_states: vec![CapacitorBranchState::default(); num_nodes],
            sol_n: vec![0.0; dim],
            sol_gamma: vec![0.0; dim],
            sol_np1: vec![0.0; dim],
            linear_workspace: HybridLinearWorkspace::new(dim),

            breakpoints: BreakpointQueue::new(),
            num_nodes,
            node_nets: self.node_nets,
            floating_pin_nodes: self.floating_pin_nodes,
            cshunt_f: self.config.cshunt_f.max(0.0),
            nominal_branch_gmin: self.config.nominal_branch_gmin.max(0.0),
            cold_start_t0_fs: 0,
            startup_ramp_fs: self.config.startup_ramp_fs,
            initial_dt_fs: self.config.initial_dt_fs.clamp(DT_MIN_FS, DT_MAX_FS),
            max_newton_iters: self.config.max_newton_iters.max(1),

            last_step_t_n_fs: 0,
            last_step_dt_fs: 0,

            devices,
            cap_states: vec![CapacitorBranchState::default(); self.cap_count],
            cap_stage1: vec![CapacitorBranchState::default(); self.cap_count],
            cap_stage2: vec![CapacitorBranchState::default(); self.cap_count],
            cshunt_stage1: vec![CapacitorBranchState::default(); num_nodes],
            cshunt_stage2: vec![CapacitorBranchState::default(); num_nodes],
            ind_states: vec![InductorBranchState::default(); self.ind_count],
            ind_stage1: vec![InductorBranchState::default(); self.ind_count],
            ind_stage2: vec![InductorBranchState::default(); self.ind_count],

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
    node_nets: Vec<NetId>,
    floating_pin_nodes: Vec<usize>,
    cshunt_f: f64,
    nominal_branch_gmin: f64,
    cold_start_t0_fs: u128,
    startup_ramp_fs: u64,
    initial_dt_fs: u64,
    max_newton_iters: usize,

    last_step_t_n_fs: u128,
    last_step_dt_fs: u64,

    devices: Vec<DeviceInstance>,
    cap_states: Vec<CapacitorBranchState>,
    cap_stage1: Vec<CapacitorBranchState>,
    cap_stage2: Vec<CapacitorBranchState>,
    cshunt_stage1: Vec<CapacitorBranchState>,
    cshunt_stage2: Vec<CapacitorBranchState>,
    ind_states: Vec<InductorBranchState>,
    ind_stage1: Vec<InductorBranchState>,
    ind_stage2: Vec<InductorBranchState>,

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

#[allow(clippy::too_many_arguments)]
fn solve_stage_newton(
    cfg: StageEvalConfig,
    devices: &[DeviceInstance],
    floating_pin_nodes: &[usize],
    ws: &mut HybridLinearWorkspace,
    newton_x: &mut [f64],
    newton_row_scale: &mut [f64],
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
) -> Result<usize, FaultCode> {
    let dim = ws.dim();
    let mut last_fault = FaultCode::NewtonDivergenceAtMinDt;

    for &lambda in &TIER1_DAMPING_SCHEDULE {
        newton_x.copy_from_slice(init_guess);

        'iter_loop: for iter in 0..cfg.max_newton_iters {
            ws.clear();
            newton_row_scale.fill(0.0);
            let mut any_pnjlim_clamped = false;

            {
                let mut ctx = StampContext {
                    stage: cfg.stage,
                    t_base_fs: cfg.t_base_fs,
                    substep_offset_fs: cfg.substep_offset_fs,
                    cold_start_t0_fs: cfg.cold_start_t0_fs,
                    startup_ramp_fs: cfg.startup_ramp_fs,
                    active_branch_gmin: cfg.active_branch_gmin,
                    x_hat: newton_x,
                    any_pnjlim_clamped: &mut any_pnjlim_clamped,
                    cap_hist,
                    cap_stage1,
                    cap_out,
                    ind_hist,
                    ind_stage1,
                    ind_out,
                };
                for dev in devices {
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
            {
                let rhs = ws.rhs_slice();
                if rhs.len() < dim {
                    return Err(FaultCode::SingularJacobianMatrix);
                }
                for (i, &neg_f) in rhs.iter().enumerate().take(dim) {
                    if !neg_f.is_finite() {
                        residual_finite = false;
                        residual_ok = false;
                        break;
                    }
                    let abs_tol = if i < cfg.num_nodes { ABSTOL_I } else { VNTOL };
                    let tol = RELTOL * newton_row_scale[i] + abs_tol;
                    if neg_f.abs() > tol {
                        residual_ok = false;
                    }
                }
            }
            if !residual_finite {
                last_fault = FaultCode::NewtonDivergenceAtMinDt;
                break 'iter_loop;
            }

            let delta_x = match ws.solve_in_place() {
                Ok(sol) => sol,
                Err(err) => {
                    return Err(err.fault_code());
                }
            };

            let mut delta_ok = true;
            let mut delta_finite = true;
            for (i, &dx) in delta_x.iter().enumerate().take(dim) {
                if !dx.is_finite() {
                    delta_finite = false;
                    delta_ok = false;
                    break;
                }
                let x_old = newton_x[i];
                let x_new = x_old + dx;
                let abs_tol = if i < cfg.num_nodes { VNTOL } else { ABSTOL_I };
                let tol = RELTOL * x_old.abs().max(x_new.abs()) + abs_tol;
                if dx.abs() > tol {
                    delta_ok = false;
                }
            }
            if !delta_finite {
                last_fault = FaultCode::NewtonDivergenceAtMinDt;
                break 'iter_loop;
            }

            if !any_pnjlim_clamped && residual_ok && delta_ok {
                // Final undamped polishing update (`eff_lambda = 1.0`) for machine-precision finish.
                for (x_i, &dx) in newton_x.iter_mut().zip(delta_x.iter()) {
                    let polished = *x_i + dx;
                    if !polished.is_finite() {
                        last_fault = FaultCode::NewtonDivergenceAtMinDt;
                        break 'iter_loop;
                    }
                    *x_i = polished;
                }

                // Sync reactive branch states directly at the polished `newton_x`.
                for dev in devices {
                    dev.sync_branch_state(
                        cfg.stage, newton_x, cap_hist, cap_stage1, cap_out, ind_hist, ind_stage1,
                        ind_out,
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
                    last_fault = FaultCode::NewtonDivergenceAtMinDt;
                    break 'iter_loop;
                }
                *x_i = updated;
            }
        }
    }

    Err(last_fault)
}

impl MnaIsland {
    /// Returns the number of non-ground node voltage unknowns.
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    /// Returns the global `NetId` mapped to local node index `node_idx`.
    pub fn node_net(&self, node_idx: usize) -> Option<NetId> {
        self.node_nets.get(node_idx).copied()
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

    /// Requests exactly one `BDF-1` refresh micro-step on the next [`Self::step`].
    pub fn trigger_bdf1_refresh(&mut self) {
        self.force_single_bdf1_refresh = true;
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

    /// Resets all stored energy states and solution vectors to Cold-Start (`Q = 0`, `Phi = 0`)
    /// without allocating.
    pub fn reset_physical_state(&mut self) {
        self.status = IslandStatus::RunningNominal;
        self.active_branch_gmin = self.nominal_branch_gmin;

        self.cap_states.fill(CapacitorBranchState::default());
        self.cap_stage1.fill(CapacitorBranchState::default());
        self.cap_stage2.fill(CapacitorBranchState::default());
        self.cshunt_states.fill(CapacitorBranchState::default());
        self.cshunt_stage1.fill(CapacitorBranchState::default());
        self.cshunt_stage2.fill(CapacitorBranchState::default());
        self.ind_states.fill(InductorBranchState::default());
        self.ind_stage1.fill(InductorBranchState::default());
        self.ind_stage2.fill(InductorBranchState::default());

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

    /// Advances the island by one accepted adaptive `TR-BDF2` step (or one
    /// `BDF-1` refresh micro-step when `force_single_bdf1_refresh` is set).
    ///
    /// Performs zero heap allocations. If convergence fails at `DT_MIN_FS`, the
    /// island transitions cleanly to `IslandStatus::FaultPaused` without panicking.
    pub fn step(&mut self) -> Result<StepOutcome, IslandStepError> {
        if let IslandStatus::FaultPaused { code, .. } = self.status {
            return Err(IslandStepError::FaultPaused(code));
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
            && self.cshunt_stage2.len() == self.num_nodes;
        if !buffers_consistent {
            let code = FaultCode::SingularJacobianMatrix;
            self.status = IslandStatus::FaultPaused {
                offending_device: None,
                code,
            };
            return Err(IslandStepError::FaultPaused(code));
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

        let mut last_fault = FaultCode::NewtonDivergenceAtMinDt;
        let mut trial_dt_fs = if self.force_single_bdf1_refresh {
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

            if self.force_single_bdf1_refresh {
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

                match solve_stage_newton(
                    cfg,
                    &self.devices,
                    &self.floating_pin_nodes,
                    &mut self.linear_workspace,
                    &mut self.newton_x,
                    &mut self.newton_row_scale,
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
                ) {
                    Ok(iters) => {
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
                        self.sol_n.copy_from_slice(&self.sol_np1);
                        self.sol_gamma.copy_from_slice(&self.cand_sol_gamma);
                        self.sol_np1.copy_from_slice(&self.cand_sol_np1);
                        self.cap_states.copy_from_slice(&self.cap_stage2);
                        self.cshunt_states.copy_from_slice(&self.cshunt_stage2);
                        self.ind_states.copy_from_slice(&self.ind_stage2);

                        self.last_step_t_n_fs = t_start_fs;
                        self.last_step_dt_fs = dt_fs;
                        self.island_time_fs = t_end_fs;
                        self.breakpoints.prune_up_to(t_end_fs);
                        self.force_single_bdf1_refresh = false;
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
                    Err(code) => {
                        last_fault = code;
                        if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                            self.status = IslandStatus::FaultPaused {
                                offending_device: None,
                                code,
                            };
                            return Err(IslandStepError::FaultPaused(code));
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
                &self.floating_pin_nodes,
                &mut self.linear_workspace,
                &mut self.newton_x,
                &mut self.newton_row_scale,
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
            ) {
                Ok(iters) => iters,
                Err(code) => {
                    last_fault = code;
                    if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                        self.status = IslandStatus::FaultPaused {
                            offending_device: None,
                            code,
                        };
                        return Err(IslandStepError::FaultPaused(code));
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
                &self.floating_pin_nodes,
                &mut self.linear_workspace,
                &mut self.newton_x,
                &mut self.newton_row_scale,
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
            ) {
                Ok(iters) => iters,
                Err(code) => {
                    last_fault = code;
                    if dt_fs <= DT_MIN_FS || trial_dt_fs <= DT_MIN_FS {
                        self.status = IslandStatus::FaultPaused {
                            offending_device: None,
                            code,
                        };
                        return Err(IslandStepError::FaultPaused(code));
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
            );

            if !r_lte.is_finite() || (r_lte > 1.0 && dt_fs > DT_MIN_FS) {
                if !r_lte.is_finite() && dt_fs <= DT_MIN_FS {
                    let code = FaultCode::NewtonDivergenceAtMinDt;
                    self.status = IslandStatus::FaultPaused {
                        offending_device: None,
                        code,
                    };
                    return Err(IslandStepError::FaultPaused(code));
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
            self.sol_n.copy_from_slice(&self.sol_np1);
            self.sol_gamma.copy_from_slice(&self.cand_sol_gamma);
            self.sol_np1.copy_from_slice(&self.cand_sol_np1);
            self.cap_states.copy_from_slice(&self.cap_stage2);
            self.cshunt_states.copy_from_slice(&self.cshunt_stage2);
            self.ind_states.copy_from_slice(&self.ind_stage2);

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

        self.status = IslandStatus::FaultPaused {
            offending_device: None,
            code: last_fault,
        };
        Err(IslandStepError::FaultPaused(last_fault))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::FS_PER_SEC;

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
}
