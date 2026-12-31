//! Linear and reactive Stage 1.4 device models with zero-extra-node contact
//! resistance folding.
//!
//! All stamping follows the residual-delta Newton-Raphson formulation
//! `J(x_hat) * delta_x = -F(x_hat)` with passive sign convention:
//! - Node KCL row `p`: `F_p(x) = sum I_leaving_p = 0`.
//! - Auxiliary branch current `i_aux`: defined flowing from `pos` to `neg`
//!   inside the branch (`+i_aux` leaves `pos`, `-i_aux` leaves `neg`).

use std::f64::consts::TAU;

use sim_protocol::GenEntityId;

use crate::autodiff::{Dual, Dual2};
use crate::linear::HybridLinearWorkspace;
use crate::semiconductor::{
    BjtModelParams, BjtPolarity, DiodeModelParams, T_NOM_K, eval_bjt_intrinsic,
    eval_diode_intrinsic, junction_vcrit, pnjlim_bidirectional, scale_saturation_current,
    thermal_voltage_vt,
};
use crate::state::{CapacitorBranchState, DcMotorRuntimeState, InductorBranchState};
use crate::time::{FemtoClock, raised_cosine};

/// Lower floor for folded resistor resistance (Ohm) to keep conductance finite.
pub const MIN_RESISTOR_OHM: f64 = 1e-6;

/// Brushed-motor brush/commutator arc resistance (Ohm), folded with the
/// terminal contact resistances into the arcing clamp.
pub const MOTOR_ARC_RESISTANCE_OHM: f64 = 0.5;

/// Smoothing scale (V) for the branch-free `C^infty` softplus arcing clamp.
/// Any positive value keeps `i_arc(0) == 0.0` bit-exact by symmetry.
pub const MOTOR_ARC_SMOOTH_V: f64 = 0.1;

/// Reverse-leakage saturation current for electrolytic capacitors at `T_nom` (A).
pub const ELECTROLYTIC_REV_IS_A: f64 = 1e-14;

/// Current-limit knee fraction for the bench supply CV/CC droop (`I_knee = 0.02 * I_limit`).
pub const BENCH_CC_KNEE_FRACTION: f64 = 0.02;

/// Droop resistance above the current limit for the bench supply (Ohm).
pub const BENCH_CC_RESISTANCE_OHM: f64 = 1e3;

/// Lower clamp for normalized potentiometer wiper position.
pub const POT_ALPHA_MIN: f64 = 1e-4;

/// Upper clamp for normalized potentiometer wiper position.
pub const POT_ALPHA_MAX: f64 = 1.0 - 1e-4;

/// Explicit end-resistance floor on each leg of a 3-pin potentiometer (`SPEC.md` §3.C.2).
pub const POT_MIN_END_OHM: f64 = 0.05;

/// Active time-integration sub-step parameters shared by all reactive branches.
#[derive(Clone, Copy, Debug)]
pub enum IntegrationStage {
    /// TR-BDF2 Stage 1 (Trapezoidal on `[t_n, t_n + gamma * dt]`).
    TrBdf2Stage1 { alpha_int: f64 },
    /// TR-BDF2 Stage 2 (BDF2 on `[t_n, t_n + gamma * dt, t_n + dt]`, difference form).
    TrBdf2Stage2 { alpha_int: f64, c0_over_dt: f64 },
    /// Single Backward Euler refresh micro-step (`BDF-1`).
    Bdf1 { alpha_bdf1: f64 },
}

/// Stack-only voltage source waveform profiles (zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoltageWaveform {
    ColdStartDc {
        v_nom: f64,
    },
    Sinusoid {
        v_dc: f64,
        v_amp: f64,
        freq_hz: f64,
        phase_rad: f64,
        apply_startup_ramp: bool,
    },
    PiecewiseStep {
        v_initial: f64,
        v_final: f64,
        t_start_fs: u128,
        t_rise_fs: u64,
    },
}

impl VoltageWaveform {
    /// Evaluates the source open-circuit voltage at `t_base_fs + substep_offset_fs`.
    #[inline]
    pub fn eval(
        self,
        t_base_fs: u128,
        substep_offset_fs: f64,
        cold_start_t0_fs: u128,
        startup_ramp_fs: u64,
    ) -> f64 {
        match self {
            Self::ColdStartDc { v_nom } => {
                v_nom
                    * raised_cosine(
                        t_base_fs,
                        substep_offset_fs,
                        cold_start_t0_fs,
                        startup_ramp_fs,
                    )
            }
            Self::Sinusoid {
                v_dc,
                v_amp,
                freq_hz,
                phase_rad,
                apply_startup_ramp,
            } => {
                let t_rel =
                    FemtoClock::relative_offset_sec(t_base_fs, cold_start_t0_fs, substep_offset_fs);
                let raw = v_dc + v_amp * (TAU * freq_hz * t_rel + phase_rad).sin();
                if apply_startup_ramp {
                    raw * raised_cosine(
                        t_base_fs,
                        substep_offset_fs,
                        cold_start_t0_fs,
                        startup_ramp_fs,
                    )
                } else {
                    raw
                }
            }
            Self::PiecewiseStep {
                v_initial,
                v_final,
                t_start_fs,
                t_rise_fs,
            } => {
                if t_rise_fs == 0 {
                    // Left-continuous at `t_start_fs` so a step landing on the edge
                    // sees `v_initial` in both stages and the departing step sees `v_final`.
                    let is_after = if !substep_offset_fs.is_finite() {
                        if substep_offset_fs.is_nan() {
                            return f64::NAN;
                        }
                        substep_offset_fs > 0.0
                    } else if t_base_fs > t_start_fs {
                        (t_base_fs - t_start_fs) as f64 + substep_offset_fs > 0.0
                    } else if t_base_fs < t_start_fs {
                        substep_offset_fs > (t_start_fs - t_base_fs) as f64
                    } else {
                        substep_offset_fs > 0.0
                    };
                    if is_after { v_final } else { v_initial }
                } else {
                    let s = raised_cosine(t_base_fs, substep_offset_fs, t_start_fs, t_rise_fs);
                    v_initial + (v_final - v_initial) * s
                }
            }
        }
    }
}

/// Basic linear, reactive, and single-junction semiconductor device variants
/// for Sprint 1 (`core-mna`).
#[derive(Clone, Copy, Debug)]
pub enum DeviceInstance {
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
        aux_idx: usize,
        inductance_h: f64,
        r_dcr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
        ind_slot: usize,
    },
    BatteryDcWithEsr {
        pos: Option<usize>,
        neg: Option<usize>,
        aux_idx: usize,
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
        ind_aux_idx: usize,
        omega_aux_idx: usize,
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
        aux_idx: usize,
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

/// Borrowed per-iteration evaluation context passed into device stamping.
pub struct StampContext<'a> {
    pub stage: IntegrationStage,
    pub t_base_fs: u128,
    pub substep_offset_fs: f64,
    pub cold_start_t0_fs: u128,
    pub startup_ramp_fs: u64,
    pub active_branch_gmin: f64,
    pub x_hat: &'a [f64],
    pub junc_v_ref: &'a mut [f64],
    pub any_pnjlim_clamped: &'a mut bool,
    pub max_pnjlim_delta: &'a mut f64,
    pub current_entity: Option<GenEntityId>,
    pub worst_clamp_delta: &'a mut f64,
    pub worst_clamp_entity: &'a mut Option<GenEntityId>,
    pub saw_non_finite: &'a mut bool,
    pub non_finite_entity: &'a mut Option<GenEntityId>,
    pub cap_hist: &'a [CapacitorBranchState],
    pub cap_stage1: &'a [CapacitorBranchState],
    pub cap_out: &'a mut [CapacitorBranchState],
    pub ind_hist: &'a [InductorBranchState],
    pub ind_stage1: &'a [InductorBranchState],
    pub ind_out: &'a mut [InductorBranchState],
    pub motor_hist: &'a [DcMotorRuntimeState],
    pub motor_stage1: &'a [DcMotorRuntimeState],
    pub motor_out: &'a mut [DcMotorRuntimeState],
}

/// Reads a node voltage from `x_hat`, returning `0.0` for local ground (`None`).
#[inline]
pub fn node_voltage(x_hat: &[f64], node: Option<usize>) -> f64 {
    match node {
        Some(idx) => x_hat.get(idx).copied().unwrap_or(0.0),
        None => 0.0,
    }
}

/// Unified linear conductance stamping helper.
///
/// Guarantees that the Jacobian contribution `g`, the negative residual `-F`
/// (`i = g * (v_pos - v_neg)`), and `row_scale` (`|i|`) remain strictly in sync.
#[inline]
pub fn stamp_linear_conductance(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    pos: Option<usize>,
    neg: Option<usize>,
    v_pos: f64,
    v_neg: f64,
    g: f64,
) {
    let i = g * (v_pos - v_neg);
    ws.stamp_conductance(pos, neg, g);
    ws.stamp_current(pos, neg, i);
    let abs_i = i.abs();
    if let Some(p) = pos {
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_i;
        }
    }
    if let Some(n) = neg {
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_i;
        }
    }
}

#[inline]
fn capacitor_stage_params(
    stage: IntegrationStage,
    hist: CapacitorBranchState,
    stage1: CapacitorBranchState,
) -> (f64, f64, f64) {
    match stage {
        IntegrationStage::TrBdf2Stage1 { alpha_int } => (alpha_int, hist.q, -hist.i_c),
        IntegrationStage::TrBdf2Stage2 {
            alpha_int,
            c0_over_dt,
        } => (alpha_int, stage1.q, -c0_over_dt * (stage1.q - hist.q)),
        IntegrationStage::Bdf1 { alpha_bdf1 } => (alpha_bdf1, hist.q, 0.0),
    }
}

#[inline]
fn inductor_stage_params(
    stage: IntegrationStage,
    hist: InductorBranchState,
    stage1: InductorBranchState,
) -> (f64, f64, f64) {
    match stage {
        IntegrationStage::TrBdf2Stage1 { alpha_int } => (alpha_int, hist.phi, -hist.v_l),
        IntegrationStage::TrBdf2Stage2 {
            alpha_int,
            c0_over_dt,
        } => (alpha_int, stage1.phi, -c0_over_dt * (stage1.phi - hist.phi)),
        IntegrationStage::Bdf1 { alpha_bdf1 } => (alpha_bdf1, hist.phi, 0.0),
    }
}

#[inline]
fn mechanical_stage_params(
    stage: IntegrationStage,
    hist: DcMotorRuntimeState,
    stage1: DcMotorRuntimeState,
) -> (f64, f64, f64) {
    match stage {
        IntegrationStage::TrBdf2Stage1 { alpha_int } => {
            (alpha_int, hist.l_mech, -hist.net_torque_nm)
        }
        IntegrationStage::TrBdf2Stage2 {
            alpha_int,
            c0_over_dt,
        } => (
            alpha_int,
            stage1.l_mech,
            -c0_over_dt * (stage1.l_mech - hist.l_mech),
        ),
        IntegrationStage::Bdf1 { alpha_bdf1 } => (alpha_bdf1, hist.l_mech, 0.0),
    }
}

#[inline]
fn clamp_min_preserving_non_finite(val: f64, floor: f64) -> f64 {
    if val.is_finite() {
        val.max(floor)
    } else {
        f64::NAN
    }
}

/// Evaluates a linear capacitor branch with optional series contact resistance
/// folded analytically via Schur elimination (zero extra MNA nodes).
#[inline]
pub fn eval_capacitor_branch(
    stage: IntegrationStage,
    capacitance_f: f64,
    r_series_ohm: f64,
    v_ext: f64,
    hist: CapacitorBranchState,
    stage1: CapacitorBranchState,
) -> (f64, CapacitorBranchState) {
    let q_ext = Dual::variable(v_ext) * capacitance_f;
    let (alpha, q_ref, i_bias) = capacitor_stage_params(stage, hist, stage1);
    let g_cap = alpha * q_ext.d_v;
    let inv_denom = if r_series_ohm == 0.0 {
        1.0
    } else {
        1.0 / (1.0 + g_cap * r_series_ohm)
    };
    let g_eq = g_cap * inv_denom;
    let i_c = (alpha * (q_ext.val - q_ref) + i_bias) * inv_denom;
    let v_cap = v_ext - r_series_ohm * i_c;
    let q_cap = (Dual::constant(v_cap) * capacitance_f).val;
    (
        g_eq,
        CapacitorBranchState {
            q: q_cap,
            dv: v_cap,
            i_c,
        },
    )
}

/// Evaluates and stamps an ideal baseline `Cshunt` branch from `Some(node_idx)`
/// to local ground (`None`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn stamp_cshunt_branch(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    node_idx: usize,
    v_node: f64,
    cshunt_f: f64,
    stage: IntegrationStage,
    hist: CapacitorBranchState,
    stage1: CapacitorBranchState,
) -> CapacitorBranchState {
    let (g_eq, next_state) = eval_capacitor_branch(stage, cshunt_f, 0.0, v_node, hist, stage1);
    let pos = Some(node_idx);
    ws.stamp_conductance(pos, None, g_eq);
    ws.stamp_current(pos, None, next_state.i_c);
    if let Some(s) = row_scale.get_mut(node_idx) {
        *s += next_state.i_c.abs();
    }
    next_state
}

/// Evaluates a linear inductor branch over `Dual`, returning `(r_l_eq, state)`.
///
/// `InductorBranchState::v_l` stores strictly the pure flux derivative `dPhi/dt`,
/// excluding resistive `R_tot * i_aux`.
#[inline]
pub fn eval_inductor_branch(
    stage: IntegrationStage,
    inductance_h: f64,
    i_aux: f64,
    hist: InductorBranchState,
    stage1: InductorBranchState,
) -> (f64, InductorBranchState) {
    let phi_d = Dual::variable(i_aux) * inductance_h;
    let (alpha, phi_ref, v_bias) = inductor_stage_params(stage, hist, stage1);
    let v_l = alpha * (phi_d.val - phi_ref) + v_bias;
    let r_l_eq = alpha * phi_d.d_v;
    (
        r_l_eq,
        InductorBranchState {
            phi: phi_d.val,
            i_l: i_aux,
            v_l,
        },
    )
}

/// Computes the overflow-safe Y-Delta conductances `(g_aw, g_bw, g_ab)` for a
/// 3-pin potentiometer with end-resistance floor `POT_MIN_END_OHM`.
#[inline]
pub fn potentiometer_ydelta_conductances(
    r_total_ohm: f64,
    alpha: f64,
    r_contact_a: f64,
    r_contact_w: f64,
    r_contact_b: f64,
) -> (f64, f64, f64) {
    if !alpha.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let alpha_eff = alpha.clamp(POT_ALPHA_MIN, POT_ALPHA_MAX);
    let r_tot = clamp_min_preserving_non_finite(r_total_ohm, 0.0);
    let r1 = clamp_min_preserving_non_finite(r_tot * alpha_eff, POT_MIN_END_OHM);
    let r2 = clamp_min_preserving_non_finite(r_tot * (1.0 - alpha_eff), POT_MIN_END_OHM);
    let g_a = 1.0 / (r1 + clamp_min_preserving_non_finite(r_contact_a, 0.0));
    let g_b = 1.0 / (r2 + clamp_min_preserving_non_finite(r_contact_b, 0.0));
    let r_cw = clamp_min_preserving_non_finite(r_contact_w, 0.0);
    if r_cw == 0.0 {
        (g_a, g_b, 0.0)
    } else {
        let denom = 1.0 + r_cw * (g_a + g_b);
        (g_a / denom, g_b / denom, (g_a * g_b * r_cw) / denom)
    }
}

#[inline]
fn switch_ramp_progress(
    ramp_start_fs: u128,
    ramp_end_fs: u128,
    t_base_fs: u128,
    substep_offset_fs: f64,
) -> Option<f64> {
    if ramp_end_fs <= ramp_start_fs {
        return None;
    }
    Some(raised_cosine(
        t_base_fs,
        substep_offset_fs,
        ramp_start_fs,
        (ramp_end_fs - ramp_start_fs) as u64,
    ))
}

#[inline]
fn switch_closed_conductance(r_on_ohm: f64, r_contact: f64) -> f64 {
    if !r_on_ohm.is_finite() || !r_contact.is_finite() {
        return f64::NAN;
    }
    let r_tot = clamp_min_preserving_non_finite(r_on_ohm + r_contact, MIN_RESISTOR_OHM);
    1.0 / r_tot
}

/// SPST conductance at `t_base_fs + substep_offset_fs`, interpolating from
/// `g_start` over the micro-ramp when one is active, else the steady target.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn switch_spst_conductance(
    closed: bool,
    r_on_ohm: f64,
    r_contact_pos: f64,
    r_contact_neg: f64,
    ramp_start_fs: u128,
    ramp_end_fs: u128,
    g_start: f64,
    t_base_fs: u128,
    substep_offset_fs: f64,
    active_branch_gmin: f64,
) -> f64 {
    let target = if closed {
        if !r_contact_pos.is_finite() || !r_contact_neg.is_finite() {
            f64::NAN
        } else {
            switch_closed_conductance(r_on_ohm, r_contact_pos + r_contact_neg)
        }
    } else {
        active_branch_gmin
    };
    match switch_ramp_progress(ramp_start_fs, ramp_end_fs, t_base_fs, substep_offset_fs) {
        Some(progress) => g_start + (target - g_start) * progress,
        None => target,
    }
}

/// Pre-Y-Delta SPDT leg conductances `(g_a, g_b)` at the given time, before
/// folding the common contact resistance. The selected throw is the closed
/// leg; the other leg targets `active_branch_gmin`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn switch_spdt_leg_conductances(
    throw_a: bool,
    r_on_ohm: f64,
    r_contact_a: f64,
    r_contact_b: f64,
    ramp_start_fs: u128,
    ramp_end_fs: u128,
    g_a_start: f64,
    g_b_start: f64,
    t_base_fs: u128,
    substep_offset_fs: f64,
    active_branch_gmin: f64,
) -> (f64, f64) {
    let target_a = if throw_a {
        switch_closed_conductance(r_on_ohm, r_contact_a)
    } else {
        active_branch_gmin
    };
    let target_b = if throw_a {
        active_branch_gmin
    } else {
        switch_closed_conductance(r_on_ohm, r_contact_b)
    };
    match switch_ramp_progress(ramp_start_fs, ramp_end_fs, t_base_fs, substep_offset_fs) {
        Some(progress) => (
            g_a_start + (target_a - g_a_start) * progress,
            g_b_start + (target_b - g_b_start) * progress,
        ),
        None => (target_a, target_b),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn stamp_dc_motor(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    ctx: &mut StampContext<'_>,
    pos: Option<usize>,
    neg: Option<usize>,
    ind_aux_idx: usize,
    omega_aux_idx: usize,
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
) {
    let v_pos = node_voltage(ctx.x_hat, pos);
    let v_neg = node_voltage(ctx.x_hat, neg);
    let i_aux = ctx.x_hat.get(ind_aux_idx).copied().unwrap_or(0.0);
    let omega = ctx.x_hat.get(omega_aux_idx).copied().unwrap_or(0.0);
    let params_finite = inductance_h.is_finite()
        && r_arm_ohm.is_finite()
        && parasitic_cap_f.is_finite()
        && k_t.is_finite()
        && k_e.is_finite()
        && j_rotor.is_finite()
        && b_visc.is_finite()
        && v_arc_v.is_finite()
        && r_contact_pos.is_finite()
        && r_contact_neg.is_finite();
    if !params_finite
        || inductance_h <= 0.0
        || r_arm_ohm < 0.0
        || parasitic_cap_f < 0.0
        || k_t < 0.0
        || k_e < 0.0
        || j_rotor <= 0.0
        || b_visc < 0.0
        || v_arc_v < 0.0
        || r_contact_pos < 0.0
        || r_contact_neg < 0.0
    {
        record_non_finite(ctx);
    }
    let r_contact_sum = clamp_min_preserving_non_finite(r_contact_pos, 0.0)
        + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
    let r_arm_tot = clamp_min_preserving_non_finite(r_arm_ohm, 0.0) + r_contact_sum;

    let ind_hist = ctx.ind_hist.get(ind_slot).copied().unwrap_or_default();
    let ind_stage1 = ctx.ind_stage1.get(ind_slot).copied().unwrap_or_default();
    let (r_l_eq, ind_next) =
        eval_inductor_branch(ctx.stage, inductance_h, i_aux, ind_hist, ind_stage1);
    let cap_hist = ctx.cap_hist.get(cap_slot).copied().unwrap_or_default();
    let cap_stage1 = ctx.cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (g_cap_eq, cap_next) = eval_capacitor_branch(
        ctx.stage,
        clamp_min_preserving_non_finite(parasitic_cap_f, 0.0),
        r_contact_sum,
        v_pos - v_neg,
        cap_hist,
        cap_stage1,
    );
    let motor_hist = ctx.motor_hist.get(motor_slot).copied().unwrap_or_default();
    let motor_stage1 = ctx
        .motor_stage1
        .get(motor_slot)
        .copied()
        .unwrap_or_default();
    let (alpha_mech, l_ref, rate_bias) =
        mechanical_stage_params(ctx.stage, motor_hist, motor_stage1);
    let rate_mech = alpha_mech * (j_rotor * omega - l_ref) + rate_bias;
    let tau_net = k_t * i_aux - b_visc * omega;

    if !r_arm_tot.is_finite()
        || !r_l_eq.is_finite()
        || !ind_next.phi.is_finite()
        || !ind_next.v_l.is_finite()
        || !g_cap_eq.is_finite()
        || !cap_next.q.is_finite()
        || !cap_next.i_c.is_finite()
        || !rate_mech.is_finite()
        || !tau_net.is_finite()
    {
        record_non_finite(ctx);
    }

    if let Some(slot) = ctx.ind_out.get_mut(ind_slot) {
        *slot = ind_next;
    }
    if let Some(slot) = ctx.cap_out.get_mut(cap_slot) {
        *slot = cap_next;
    }
    if let Some(slot) = ctx.motor_out.get_mut(motor_slot) {
        *slot = DcMotorRuntimeState {
            winding_inductor: ind_next,
            parasitic_cap: cap_next,
            omega_rad_s: omega,
            l_mech: j_rotor * omega,
            net_torque_nm: tau_net,
            rotor_angle_rad: motor_hist.rotor_angle_rad,
        };
    }

    // Parasitic capacitance across (pos, neg).
    ws.stamp_conductance(pos, neg, g_cap_eq);
    ws.stamp_current(pos, neg, cap_next.i_c);
    let abs_ic = cap_next.i_c.abs();
    if let Some(p) = pos {
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_ic;
        }
    }
    if let Some(n) = neg {
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_ic;
        }
    }

    // Branch-free C^infty arcing clamp in parallel across (pos, neg).
    let r_arc_tot = MOTOR_ARC_RESISTANCE_OHM + r_contact_sum;
    let v_d = Dual::variable(v_pos - v_neg);
    let sp_pos = ((v_d - v_arc_v) / MOTOR_ARC_SMOOTH_V).softplus();
    let sp_neg = ((-(v_d + v_arc_v)) / MOTOR_ARC_SMOOTH_V).softplus();
    let i_arc = (sp_pos - sp_neg) * (MOTOR_ARC_SMOOTH_V / r_arc_tot);
    if !i_arc.val.is_finite() || !i_arc.d_v.is_finite() {
        record_non_finite(ctx);
    }
    ws.stamp_conductance(pos, neg, i_arc.d_v);
    ws.stamp_current(pos, neg, i_arc.val);
    let abs_arc = i_arc.val.abs();
    if let Some(p) = pos {
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_arc;
        }
    }
    if let Some(n) = neg {
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_arc;
        }
    }

    // Winding KCL coupling for auxiliary current flowing from pos to neg.
    ws.stamp_current(pos, neg, i_aux);
    let abs_i = i_aux.abs();
    if let Some(p) = pos {
        ws.add_matrix(p, ind_aux_idx, 1.0);
        ws.add_matrix(ind_aux_idx, p, 1.0);
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_i;
        }
    }
    if let Some(n) = neg {
        ws.add_matrix(n, ind_aux_idx, -1.0);
        ws.add_matrix(ind_aux_idx, n, -1.0);
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_i;
        }
    }
    let f_ind = (v_pos - v_neg) - r_arm_tot * i_aux - ind_next.v_l - k_e * omega;
    ws.add_matrix(ind_aux_idx, ind_aux_idx, -(r_arm_tot + r_l_eq));
    ws.add_matrix(ind_aux_idx, omega_aux_idx, -k_e);
    ws.add_rhs(ind_aux_idx, -f_ind);
    if let Some(s) = row_scale.get_mut(ind_aux_idx) {
        *s += v_pos.abs()
            + v_neg.abs()
            + (r_arm_tot * i_aux).abs()
            + ind_next.v_l.abs()
            + (k_e * omega).abs();
    }

    // Mechanical momentum row: dL_mech/dt - tau_net = 0.
    let f_omega = rate_mech - tau_net;
    ws.add_matrix(omega_aux_idx, omega_aux_idx, alpha_mech * j_rotor + b_visc);
    ws.add_matrix(omega_aux_idx, ind_aux_idx, -k_t);
    ws.add_rhs(omega_aux_idx, -f_omega);
    if let Some(s) = row_scale.get_mut(omega_aux_idx) {
        *s += rate_mech.abs() + tau_net.abs();
    }

    if ctx.active_branch_gmin > 0.0 {
        stamp_linear_conductance(
            ws,
            row_scale,
            pos,
            neg,
            v_pos,
            v_neg,
            ctx.active_branch_gmin,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_dc_motor(
    stage: IntegrationStage,
    x_hat: &[f64],
    pos: Option<usize>,
    neg: Option<usize>,
    ind_aux_idx: usize,
    omega_aux_idx: usize,
    inductance_h: f64,
    parasitic_cap_f: f64,
    k_t: f64,
    j_rotor: f64,
    b_visc: f64,
    r_contact_pos: f64,
    r_contact_neg: f64,
    ind_slot: usize,
    cap_slot: usize,
    motor_slot: usize,
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_out: &mut [CapacitorBranchState],
    ind_hist: &[InductorBranchState],
    ind_stage1: &[InductorBranchState],
    ind_out: &mut [InductorBranchState],
    motor_hist: &[DcMotorRuntimeState],
    motor_stage1: &[DcMotorRuntimeState],
    motor_out: &mut [DcMotorRuntimeState],
) {
    let i_aux = x_hat.get(ind_aux_idx).copied().unwrap_or(0.0);
    let omega = x_hat.get(omega_aux_idx).copied().unwrap_or(0.0);
    let ind_h = ind_hist.get(ind_slot).copied().unwrap_or_default();
    let ind_s1 = ind_stage1.get(ind_slot).copied().unwrap_or_default();
    let (_, ind_next) = eval_inductor_branch(stage, inductance_h, i_aux, ind_h, ind_s1);
    let r_contact_sum = clamp_min_preserving_non_finite(r_contact_pos, 0.0)
        + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
    let v_ext = node_voltage(x_hat, pos) - node_voltage(x_hat, neg);
    let cap_h = cap_hist.get(cap_slot).copied().unwrap_or_default();
    let cap_s1 = cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (_, cap_next) = eval_capacitor_branch(
        stage,
        clamp_min_preserving_non_finite(parasitic_cap_f, 0.0),
        r_contact_sum,
        v_ext,
        cap_h,
        cap_s1,
    );
    let motor_h = motor_hist.get(motor_slot).copied().unwrap_or_default();
    let motor_s1 = motor_stage1.get(motor_slot).copied().unwrap_or_default();
    let (alpha_mech, l_ref, rate_bias) = mechanical_stage_params(stage, motor_h, motor_s1);
    let rate_mech = alpha_mech * (j_rotor * omega - l_ref) + rate_bias;
    let tau_net = k_t * i_aux - b_visc * omega;
    let _ = rate_mech;
    if let Some(slot) = ind_out.get_mut(ind_slot) {
        *slot = ind_next;
    }
    if let Some(slot) = cap_out.get_mut(cap_slot) {
        *slot = cap_next;
    }
    if let Some(slot) = motor_out.get_mut(motor_slot) {
        *slot = DcMotorRuntimeState {
            winding_inductor: ind_next,
            parasitic_cap: cap_next,
            omega_rad_s: omega,
            l_mech: j_rotor * omega,
            net_torque_nm: tau_net,
            rotor_angle_rad: motor_h.rotor_angle_rad,
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn stamp_capacitor_electrolytic(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    ctx: &mut StampContext<'_>,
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
) {
    if !capacitance_f.is_finite()
        || capacitance_f <= 0.0
        || !rated_voltage_v.is_finite()
        || rated_voltage_v <= 0.0
        || !r_esr_ohm.is_finite()
        || r_esr_ohm < 0.0
        || !r_contact_pos.is_finite()
        || r_contact_pos < 0.0
        || !r_contact_neg.is_finite()
        || r_contact_neg < 0.0
    {
        record_non_finite(ctx);
    }
    if pos_prime != pos {
        let v_pos = node_voltage(ctx.x_hat, pos);
        let v_pp = node_voltage(ctx.x_hat, pos_prime);
        let r_s_valid = r_esr_ohm.is_finite()
            && r_esr_ohm >= 0.0
            && r_contact_pos.is_finite()
            && r_contact_pos >= 0.0
            && r_contact_neg.is_finite()
            && r_contact_neg >= 0.0;
        let g_rs = if r_s_valid {
            1.0 / (r_esr_ohm + r_contact_pos + r_contact_neg).max(MIN_RESISTOR_OHM)
        } else {
            record_non_finite(ctx);
            f64::NAN
        };
        stamp_linear_conductance(ws, row_scale, pos, pos_prime, v_pos, v_pp, g_rs);
    }

    let v_pos_prime = node_voltage(ctx.x_hat, pos_prime);
    let v_neg = node_voltage(ctx.x_hat, neg);
    let v_cap_hat = v_pos_prime - v_neg;
    let v_rev_hat = -v_cap_hat;
    let v_rev_ref = ctx.junc_v_ref.get(junc_slot).copied().unwrap_or(0.0);
    let vt = thermal_voltage_vt(T_NOM_K);
    let n_rev_vt = vt;
    let v_crit_rev = junction_vcrit(n_rev_vt, ELECTROLYTIC_REV_IS_A);
    let lim = pnjlim_bidirectional(v_rev_hat, v_rev_ref, n_rev_vt, v_crit_rev, None, 2.0 * vt);
    if let Some(slot) = ctx.junc_v_ref.get_mut(junc_slot) {
        *slot = lim.v_lim;
    }
    if lim.clamped {
        *ctx.any_pnjlim_clamped = true;
    }
    *ctx.max_pnjlim_delta = max_preserving_nan(*ctx.max_pnjlim_delta, lim.abs_delta);
    if !lim.v_lim.is_finite() || !lim.abs_delta.is_finite() {
        record_non_finite(ctx);
    } else if lim.abs_delta > *ctx.worst_clamp_delta {
        *ctx.worst_clamp_delta = lim.abs_delta;
        *ctx.worst_clamp_entity = ctx.current_entity;
    }

    let v_cap_lim = -lim.v_lim;
    let i_rev = (Dual::variable(lim.v_lim) / n_rev_vt).exp_m1() * ELECTROLYTIC_REV_IS_A;
    let i_leak = -i_rev.val;
    let g_leak = i_rev.d_v;
    let hist = ctx.cap_hist.get(cap_slot).copied().unwrap_or_default();
    let stage1 = ctx.cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (alpha, q_ref, i_bias) = capacitor_stage_params(ctx.stage, hist, stage1);
    let c_eff = clamp_min_preserving_non_finite(capacitance_f, 0.0);
    let q_lim = c_eff * v_cap_lim;
    let i_cap = alpha * (q_lim - q_ref) + i_bias;
    if let Some(slot) = ctx.cap_out.get_mut(cap_slot) {
        *slot = CapacitorBranchState {
            q: q_lim,
            dv: v_cap_lim,
            i_c: i_cap,
        };
    }
    let j_f = g_leak + alpha * c_eff;
    let f_eff = (i_leak + i_cap) + j_f * (v_cap_hat - v_cap_lim);
    if !j_f.is_finite()
        || !f_eff.is_finite()
        || !i_leak.is_finite()
        || !i_cap.is_finite()
        || !q_lim.is_finite()
    {
        record_non_finite(ctx);
    }
    ws.stamp_conductance(pos_prime, neg, j_f);
    ws.stamp_current(pos_prime, neg, f_eff);
    let abs_scale = i_leak.abs() + i_cap.abs();
    if let Some(p) = pos_prime {
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_scale;
        }
    }
    if let Some(n) = neg {
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_scale;
        }
    }
    if ctx.active_branch_gmin > 0.0 {
        stamp_linear_conductance(
            ws,
            row_scale,
            pos_prime,
            neg,
            v_pos_prime,
            v_neg,
            ctx.active_branch_gmin,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_capacitor_electrolytic(
    stage: IntegrationStage,
    x_hat: &[f64],
    pos_prime: Option<usize>,
    neg: Option<usize>,
    capacitance_f: f64,
    cap_slot: usize,
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_out: &mut [CapacitorBranchState],
) {
    let v_cap = node_voltage(x_hat, pos_prime) - node_voltage(x_hat, neg);
    let hist = cap_hist.get(cap_slot).copied().unwrap_or_default();
    let stage1 = cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (alpha, q_ref, i_bias) = capacitor_stage_params(stage, hist, stage1);
    let q = capacitance_f * v_cap;
    let i_c = alpha * (q - q_ref) + i_bias;
    if let Some(slot) = cap_out.get_mut(cap_slot) {
        *slot = CapacitorBranchState { q, dv: v_cap, i_c };
    }
}

#[inline]
fn record_non_finite(ctx: &mut StampContext<'_>) {
    *ctx.saw_non_finite = true;
    if ctx.non_finite_entity.is_none() {
        *ctx.non_finite_entity = ctx.current_entity;
    }
}

#[inline]
fn max_preserving_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn stamp_diode_junction(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    ctx: &mut StampContext<'_>,
    pos: Option<usize>,
    pos_prime: Option<usize>,
    neg: Option<usize>,
    params: &DiodeModelParams,
    r_contact_pos: f64,
    r_contact_neg: f64,
    cap_slot: usize,
    junc_slot: usize,
) {
    let v_pos_prime = node_voltage(ctx.x_hat, pos_prime);
    let v_neg = node_voltage(ctx.x_hat, neg);

    // Series ohmic resistance folded with lead contact resistances (zero extra contact nodes).
    if pos_prime != pos {
        let v_pos = node_voltage(ctx.x_hat, pos);
        let r_s_valid = params.r_series_ohm.is_finite()
            && params.r_series_ohm >= 0.0
            && r_contact_pos.is_finite()
            && r_contact_pos >= 0.0
            && r_contact_neg.is_finite()
            && r_contact_neg >= 0.0;
        let g_rs = if r_s_valid {
            1.0 / (params.r_series_ohm + r_contact_pos + r_contact_neg).max(MIN_RESISTOR_OHM)
        } else {
            record_non_finite(ctx);
            f64::NAN
        };
        stamp_linear_conductance(ws, row_scale, pos, pos_prime, v_pos, v_pos_prime, g_rs);
    }

    let v_hat = v_pos_prime - v_neg;
    let v_ref = ctx.junc_v_ref.get(junc_slot).copied().unwrap_or(0.0);

    let vt = thermal_voltage_vt(T_NOM_K);
    let n_vt = params.n_ideality * vt;
    let is_t = scale_saturation_current(
        params.is0_a,
        T_NOM_K,
        params.n_ideality,
        params.eg_ev,
        params.xti,
    );
    let v_crit = junction_vcrit(n_vt, is_t);
    let lim = pnjlim_bidirectional(v_hat, v_ref, n_vt, v_crit, params.bv_v, 2.0 * vt);

    if let Some(slot) = ctx.junc_v_ref.get_mut(junc_slot) {
        *slot = lim.v_lim;
    }
    if lim.clamped {
        *ctx.any_pnjlim_clamped = true;
    }
    *ctx.max_pnjlim_delta = max_preserving_nan(*ctx.max_pnjlim_delta, lim.abs_delta);
    if !lim.v_lim.is_finite() || !lim.abs_delta.is_finite() {
        record_non_finite(ctx);
    } else if lim.abs_delta > *ctx.worst_clamp_delta {
        *ctx.worst_clamp_delta = lim.abs_delta;
        *ctx.worst_clamp_entity = ctx.current_entity;
    }

    // Evaluate both static current and total charge simultaneously at `v_lim`.
    let (i_st, q_d) = eval_diode_intrinsic(params, T_NOM_K, Dual::variable(lim.v_lim));
    let hist = ctx.cap_hist.get(cap_slot).copied().unwrap_or_default();
    let stage1 = ctx.cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (alpha, q_ref, i_bias) = capacitor_stage_params(ctx.stage, hist, stage1);
    let i_cap = (q_d - Dual::constant(q_ref)) * alpha + Dual::constant(i_bias);

    if let Some(slot) = ctx.cap_out.get_mut(cap_slot) {
        *slot = CapacitorBranchState {
            q: q_d.val,
            dv: lim.v_lim,
            i_c: i_cap.val,
        };
    }

    // First-order Taylor tangent projection from `v_lim` back to `v_hat`.
    let f = i_st + i_cap;
    let j_f = f.d_v;
    let f_eff = f.val + j_f * (v_hat - lim.v_lim);

    if !j_f.is_finite()
        || !f_eff.is_finite()
        || !i_st.val.is_finite()
        || !q_d.val.is_finite()
        || !i_cap.val.is_finite()
    {
        record_non_finite(ctx);
    }

    ws.stamp_conductance(pos_prime, neg, j_f);
    ws.stamp_current(pos_prime, neg, f_eff);

    // Scale KCL tolerance by currents evaluated at `v_lim` (not inflated `f_eff`).
    let abs_scale = i_st.val.abs() + i_cap.val.abs();
    if let Some(p) = pos_prime {
        if let Some(s) = row_scale.get_mut(p) {
            *s += abs_scale;
        }
    }
    if let Some(n) = neg {
        if let Some(s) = row_scale.get_mut(n) {
            *s += abs_scale;
        }
    }

    // Stamp branch-only Gmin separately so `CapacitorBranchState.i_c` stays pure dQ/dt.
    if ctx.active_branch_gmin > 0.0 {
        stamp_linear_conductance(
            ws,
            row_scale,
            pos_prime,
            neg,
            v_pos_prime,
            v_neg,
            ctx.active_branch_gmin,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_diode_branch_state(
    stage: IntegrationStage,
    x_hat: &[f64],
    pos_prime: Option<usize>,
    neg: Option<usize>,
    params: &DiodeModelParams,
    cap_slot: usize,
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_out: &mut [CapacitorBranchState],
) {
    let v_junc = node_voltage(x_hat, pos_prime) - node_voltage(x_hat, neg);
    let (_, q_d) = eval_diode_intrinsic(params, T_NOM_K, Dual::constant(v_junc));
    let hist = cap_hist.get(cap_slot).copied().unwrap_or_default();
    let stage1 = cap_stage1.get(cap_slot).copied().unwrap_or_default();
    let (alpha, q_ref, i_bias) = capacitor_stage_params(stage, hist, stage1);
    let i_c = alpha * (q_d.val - q_ref) + i_bias;
    if let Some(slot) = cap_out.get_mut(cap_slot) {
        *slot = CapacitorBranchState {
            q: q_d.val,
            dv: v_junc,
            i_c,
        };
    }
}

#[inline]
fn stamp_bjt_matrix_entry(
    ws: &mut HybridLinearWorkspace,
    row: Option<usize>,
    col: Option<usize>,
    val: f64,
) {
    if let (Some(r), Some(c)) = (row, col) {
        ws.add_matrix(r, c, val);
    }
}

#[inline]
fn stamp_bjt_terminal_resistance(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    ctx: &mut StampContext<'_>,
    ext: Option<usize>,
    prime: Option<usize>,
    r_int_ohm: f64,
    r_contact_ohm: f64,
) {
    if prime == ext {
        return;
    }
    let v_ext = node_voltage(ctx.x_hat, ext);
    let v_prime = node_voltage(ctx.x_hat, prime);
    let sum = r_int_ohm + r_contact_ohm;
    let valid = r_int_ohm.is_finite()
        && r_int_ohm >= 0.0
        && r_contact_ohm.is_finite()
        && r_contact_ohm >= 0.0
        && sum.is_finite();
    let g = if valid {
        1.0 / sum.max(MIN_RESISTOR_OHM)
    } else {
        record_non_finite(ctx);
        f64::NAN
    };
    stamp_linear_conductance(ws, row_scale, ext, prime, v_ext, v_prime, g);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn stamp_bjt(
    ws: &mut HybridLinearWorkspace,
    row_scale: &mut [f64],
    ctx: &mut StampContext<'_>,
    polarity: BjtPolarity,
    base: Option<usize>,
    collector: Option<usize>,
    emitter: Option<usize>,
    b_prime: Option<usize>,
    c_prime: Option<usize>,
    e_prime: Option<usize>,
    params: &BjtModelParams,
    r_contact_b: f64,
    r_contact_c: f64,
    r_contact_e: f64,
    cap_slot_be: usize,
    cap_slot_bc: usize,
    junc_slot_be: usize,
    junc_slot_bc: usize,
) {
    let lead_r_valid = params.rb_ohm.is_finite()
        && params.rb_ohm >= 0.0
        && params.rc_ohm.is_finite()
        && params.rc_ohm >= 0.0
        && params.re_ohm.is_finite()
        && params.re_ohm >= 0.0
        && r_contact_b.is_finite()
        && r_contact_b >= 0.0
        && r_contact_c.is_finite()
        && r_contact_c >= 0.0
        && r_contact_e.is_finite()
        && r_contact_e >= 0.0;
    if !lead_r_valid {
        record_non_finite(ctx);
    }

    // Fold lead contact resistances into B/C/E ohmic branches (zero extra contact nodes).
    stamp_bjt_terminal_resistance(
        ws,
        row_scale,
        ctx,
        base,
        b_prime,
        params.rb_ohm,
        r_contact_b,
    );
    stamp_bjt_terminal_resistance(
        ws,
        row_scale,
        ctx,
        collector,
        c_prime,
        params.rc_ohm,
        r_contact_c,
    );
    stamp_bjt_terminal_resistance(
        ws,
        row_scale,
        ctx,
        emitter,
        e_prime,
        params.re_ohm,
        r_contact_e,
    );

    let p = polarity.sign();
    let v_bp = node_voltage(ctx.x_hat, b_prime);
    let v_cp = node_voltage(ctx.x_hat, c_prime);
    let v_ep = node_voltage(ctx.x_hat, e_prime);
    let v1_hat = p * (v_bp - v_ep);
    let v2_hat = p * (v_bp - v_cp);

    let v1_ref = ctx.junc_v_ref.get(junc_slot_be).copied().unwrap_or(0.0);
    let v2_ref = ctx.junc_v_ref.get(junc_slot_bc).copied().unwrap_or(0.0);

    let vt = thermal_voltage_vt(T_NOM_K);
    let n_f_vt = params.nf * vt;
    let n_r_vt = params.nr * vt;
    let is_t = scale_saturation_current(params.is0_a, T_NOM_K, params.nf, params.eg_ev, params.xti);
    let vcrit_1 = junction_vcrit(n_f_vt, is_t);
    let vcrit_2 = junction_vcrit(n_r_vt, is_t);
    let bv_opt = if params.bv_ebo_v.is_finite() {
        Some(params.bv_ebo_v)
    } else if params.bv_ebo_v == f64::INFINITY {
        None
    } else {
        Some(f64::NAN)
    };

    let lim1 = pnjlim_bidirectional(v1_hat, v1_ref, n_f_vt, vcrit_1, bv_opt, 2.0 * vt);
    let lim2 = pnjlim_bidirectional(v2_hat, v2_ref, n_r_vt, vcrit_2, None, 2.0 * vt);

    if let Some(slot) = ctx.junc_v_ref.get_mut(junc_slot_be) {
        *slot = lim1.v_lim;
    }
    if let Some(slot) = ctx.junc_v_ref.get_mut(junc_slot_bc) {
        *slot = lim2.v_lim;
    }
    if lim1.clamped || lim2.clamped {
        *ctx.any_pnjlim_clamped = true;
    }
    let pair_max_delta = max_preserving_nan(lim1.abs_delta, lim2.abs_delta);
    *ctx.max_pnjlim_delta = max_preserving_nan(*ctx.max_pnjlim_delta, pair_max_delta);
    if !lim1.v_lim.is_finite()
        || !lim2.v_lim.is_finite()
        || !lim1.abs_delta.is_finite()
        || !lim2.abs_delta.is_finite()
    {
        record_non_finite(ctx);
    } else if pair_max_delta > *ctx.worst_clamp_delta {
        *ctx.worst_clamp_delta = pair_max_delta;
        *ctx.worst_clamp_entity = ctx.current_entity;
    }

    // Evaluate all static currents and coupled junction charges simultaneously at (v1_lim, v2_lim).
    let eval = eval_bjt_intrinsic(params, T_NOM_K, lim1.v_lim, lim2.v_lim);
    let hist_be = ctx.cap_hist.get(cap_slot_be).copied().unwrap_or_default();
    let s1_be = ctx.cap_stage1.get(cap_slot_be).copied().unwrap_or_default();
    let (alpha_be, q_ref_be, i_bias_be) = capacitor_stage_params(ctx.stage, hist_be, s1_be);
    let i_cap_be = (eval.q_be - Dual2::constant(q_ref_be)) * alpha_be + Dual2::constant(i_bias_be);

    let hist_bc = ctx.cap_hist.get(cap_slot_bc).copied().unwrap_or_default();
    let s1_bc = ctx.cap_stage1.get(cap_slot_bc).copied().unwrap_or_default();
    let (alpha_bc, q_ref_bc, i_bias_bc) = capacitor_stage_params(ctx.stage, hist_bc, s1_bc);
    let i_cap_bc = (eval.q_bc - Dual2::constant(q_ref_bc)) * alpha_bc + Dual2::constant(i_bias_bc);

    if let Some(slot) = ctx.cap_out.get_mut(cap_slot_be) {
        *slot = CapacitorBranchState {
            q: eval.q_be.val,
            dv: lim1.v_lim,
            i_c: i_cap_be.val,
        };
    }
    if let Some(slot) = ctx.cap_out.get_mut(cap_slot_bc) {
        *slot = CapacitorBranchState {
            q: eval.q_bc.val,
            dv: lim2.v_lim,
            i_c: i_cap_bc.val,
        };
    }

    // Polarity-normalized intrinsic dynamic terminal currents leaving (B', C', E').
    let j_c = eval.i_ct - eval.i_bc - i_cap_bc;
    let j_b = eval.i_be + eval.i_bv_ebo + eval.i_bc + i_cap_be + i_cap_bc;
    let j_e = -(j_c + j_b);

    let dv1 = v1_hat - lim1.v_lim;
    let dv2 = v2_hat - lim2.v_lim;
    let f_b_eff = p * (j_b.val + j_b.d_v1 * dv1 + j_b.d_v2 * dv2);
    let f_c_eff = p * (j_c.val + j_c.d_v1 * dv1 + j_c.d_v2 * dv2);
    let f_e_eff = -(f_b_eff + f_c_eff);

    if !j_b.d_v1.is_finite()
        || !j_b.d_v2.is_finite()
        || !j_c.d_v1.is_finite()
        || !j_c.d_v2.is_finite()
        || !f_b_eff.is_finite()
        || !f_c_eff.is_finite()
        || !f_e_eff.is_finite()
        || !eval.q_be.val.is_finite()
        || !eval.q_bc.val.is_finite()
        || !i_cap_be.val.is_finite()
        || !i_cap_bc.val.is_finite()
    {
        record_non_finite(ctx);
    }

    // Exact 3x3 node-potential Jacobian (p^2 == +1 for both NPN and PNP).
    stamp_bjt_matrix_entry(ws, b_prime, b_prime, j_b.d_v1 + j_b.d_v2);
    stamp_bjt_matrix_entry(ws, b_prime, c_prime, -j_b.d_v2);
    stamp_bjt_matrix_entry(ws, b_prime, e_prime, -j_b.d_v1);

    stamp_bjt_matrix_entry(ws, c_prime, b_prime, j_c.d_v1 + j_c.d_v2);
    stamp_bjt_matrix_entry(ws, c_prime, c_prime, -j_c.d_v2);
    stamp_bjt_matrix_entry(ws, c_prime, e_prime, -j_c.d_v1);

    stamp_bjt_matrix_entry(ws, e_prime, b_prime, j_e.d_v1 + j_e.d_v2);
    stamp_bjt_matrix_entry(ws, e_prime, c_prime, -j_e.d_v2);
    stamp_bjt_matrix_entry(ws, e_prime, e_prime, -j_e.d_v1);

    if let Some(r) = b_prime {
        ws.add_rhs(r, -f_b_eff);
    }
    if let Some(r) = c_prime {
        ws.add_rhs(r, -f_c_eff);
    }
    if let Some(r) = e_prime {
        ws.add_rhs(r, -f_e_eff);
    }

    // Scale KCL tolerance by currents evaluated at `(v1_lim, v2_lim)`.
    if let Some(r) = b_prime {
        if let Some(s) = row_scale.get_mut(r) {
            *s += eval.i_be.val.abs()
                + eval.i_bv_ebo.val.abs()
                + eval.i_bc.val.abs()
                + i_cap_be.val.abs()
                + i_cap_bc.val.abs();
        }
    }
    if let Some(r) = c_prime {
        if let Some(s) = row_scale.get_mut(r) {
            *s += eval.i_ct.val.abs() + eval.i_bc.val.abs() + i_cap_bc.val.abs();
        }
    }
    if let Some(r) = e_prime {
        if let Some(s) = row_scale.get_mut(r) {
            *s += eval.i_ct.val.abs()
                + eval.i_be.val.abs()
                + eval.i_bv_ebo.val.abs()
                + i_cap_be.val.abs();
        }
    }

    // Branch-only Gmin across intrinsic BE and BC junctions (zero ground leakage).
    if ctx.active_branch_gmin > 0.0 {
        stamp_linear_conductance(
            ws,
            row_scale,
            b_prime,
            e_prime,
            v_bp,
            v_ep,
            ctx.active_branch_gmin,
        );
        stamp_linear_conductance(
            ws,
            row_scale,
            b_prime,
            c_prime,
            v_bp,
            v_cp,
            ctx.active_branch_gmin,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_bjt_branch_state(
    stage: IntegrationStage,
    x_hat: &[f64],
    polarity: BjtPolarity,
    b_prime: Option<usize>,
    c_prime: Option<usize>,
    e_prime: Option<usize>,
    params: &BjtModelParams,
    cap_slot_be: usize,
    cap_slot_bc: usize,
    cap_hist: &[CapacitorBranchState],
    cap_stage1: &[CapacitorBranchState],
    cap_out: &mut [CapacitorBranchState],
) {
    let p = polarity.sign();
    let v_bp = node_voltage(x_hat, b_prime);
    let v_cp = node_voltage(x_hat, c_prime);
    let v_ep = node_voltage(x_hat, e_prime);
    let v1 = p * (v_bp - v_ep);
    let v2 = p * (v_bp - v_cp);
    let eval = eval_bjt_intrinsic(params, T_NOM_K, v1, v2);

    let hist_be = cap_hist.get(cap_slot_be).copied().unwrap_or_default();
    let s1_be = cap_stage1.get(cap_slot_be).copied().unwrap_or_default();
    let (alpha_be, q_ref_be, i_bias_be) = capacitor_stage_params(stage, hist_be, s1_be);
    let i_c_be = alpha_be * (eval.q_be.val - q_ref_be) + i_bias_be;
    if let Some(slot) = cap_out.get_mut(cap_slot_be) {
        *slot = CapacitorBranchState {
            q: eval.q_be.val,
            dv: v1,
            i_c: i_c_be,
        };
    }

    let hist_bc = cap_hist.get(cap_slot_bc).copied().unwrap_or_default();
    let s1_bc = cap_stage1.get(cap_slot_bc).copied().unwrap_or_default();
    let (alpha_bc, q_ref_bc, i_bias_bc) = capacitor_stage_params(stage, hist_bc, s1_bc);
    let i_c_bc = alpha_bc * (eval.q_bc.val - q_ref_bc) + i_bias_bc;
    if let Some(slot) = cap_out.get_mut(cap_slot_bc) {
        *slot = CapacitorBranchState {
            q: eval.q_bc.val,
            dv: v2,
            i_c: i_c_bc,
        };
    }
}

impl DeviceInstance {
    /// Returns `true` if this device is a voltage source with an instantaneous
    /// `PiecewiseStep` edge at exact timestamp `t_fs`.
    #[inline]
    pub fn has_instant_step_at(&self, t_fs: u128) -> bool {
        matches!(
            *self,
            Self::BatteryDcWithEsr {
                waveform: VoltageWaveform::PiecewiseStep {
                    t_start_fs,
                    t_rise_fs: 0,
                    ..
                },
                ..
            } if t_start_fs == t_fs
        )
    }

    /// Returns `true` if this device stamps into MNA row `row`.
    #[inline]
    pub fn touches_row(&self, row: usize) -> bool {
        match *self {
            Self::ResistorCarbon { pos, neg, .. } | Self::CapacitorCeramic { pos, neg, .. } => {
                pos == Some(row) || neg == Some(row)
            }
            Self::Potentiometer3Pin {
                pin_a,
                pin_w,
                pin_b,
                ..
            } => pin_a == Some(row) || pin_w == Some(row) || pin_b == Some(row),
            Self::InductorAxial {
                pos, neg, aux_idx, ..
            }
            | Self::BatteryDcWithEsr {
                pos, neg, aux_idx, ..
            } => pos == Some(row) || neg == Some(row) || aux_idx == row,
            Self::DiodeSilicon {
                pos,
                pos_prime,
                neg,
                ..
            }
            | Self::DiodeZener {
                pos,
                pos_prime,
                neg,
                ..
            }
            | Self::LedIndicator {
                pos,
                pos_prime,
                neg,
                ..
            } => pos == Some(row) || pos_prime == Some(row) || neg == Some(row),
            Self::Bjt {
                base,
                collector,
                emitter,
                b_prime,
                c_prime,
                e_prime,
                ..
            } => {
                base == Some(row)
                    || collector == Some(row)
                    || emitter == Some(row)
                    || b_prime == Some(row)
                    || c_prime == Some(row)
                    || e_prime == Some(row)
            }
            Self::DcMotorBrushed {
                pos,
                neg,
                ind_aux_idx,
                omega_aux_idx,
                ..
            } => pos == Some(row) || neg == Some(row) || ind_aux_idx == row || omega_aux_idx == row,
            Self::BenchSupplyVariableDc {
                pos, neg, aux_idx, ..
            } => pos == Some(row) || neg == Some(row) || aux_idx == row,
            Self::CapacitorElectrolytic {
                pos,
                pos_prime,
                neg,
                ..
            } => pos == Some(row) || pos_prime == Some(row) || neg == Some(row),
            Self::SwitchTactileSpst { pos, neg, .. } => pos == Some(row) || neg == Some(row),
            Self::SwitchSpdt { common, a, b, .. } => {
                common == Some(row) || a == Some(row) || b == Some(row)
            }
        }
    }

    /// Returns `true` if any physical parameter on this device is non-finite.
    #[inline]
    pub fn has_non_finite_param(&self) -> bool {
        match *self {
            Self::ResistorCarbon {
                resistance_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !resistance_ohm.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::Potentiometer3Pin {
                r_total_ohm,
                alpha,
                r_contact_a,
                r_contact_w,
                r_contact_b,
                ..
            } => {
                !r_total_ohm.is_finite()
                    || !alpha.is_finite()
                    || !r_contact_a.is_finite()
                    || !r_contact_w.is_finite()
                    || !r_contact_b.is_finite()
            }
            Self::CapacitorCeramic {
                capacitance_f,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !capacitance_f.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::InductorAxial {
                inductance_h,
                r_dcr_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !inductance_h.is_finite()
                    || !r_dcr_ohm.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::BatteryDcWithEsr {
                waveform,
                r_esr_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                let wf_ok = match waveform {
                    VoltageWaveform::ColdStartDc { v_nom } => v_nom.is_finite(),
                    VoltageWaveform::Sinusoid {
                        v_dc,
                        v_amp,
                        freq_hz,
                        phase_rad,
                        ..
                    } => {
                        v_dc.is_finite()
                            && v_amp.is_finite()
                            && freq_hz.is_finite()
                            && phase_rad.is_finite()
                    }
                    VoltageWaveform::PiecewiseStep {
                        v_initial, v_final, ..
                    } => v_initial.is_finite() && v_final.is_finite(),
                };
                !wf_ok
                    || !r_esr_ohm.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::DiodeSilicon {
                params,
                r_contact_pos,
                r_contact_neg,
                ..
            }
            | Self::DiodeZener {
                params,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !params.is0_a.is_finite()
                    || !params.n_ideality.is_finite()
                    || !params.r_series_ohm.is_finite()
                    || !params.r_bv_ohm.is_finite()
                    || !params.cj0_f.is_finite()
                    || !params.vj_v.is_finite()
                    || !params.m_grading.is_finite()
                    || !params.fc_coeff.is_finite()
                    || !params.tt_s.is_finite()
                    || !params.eg_ev.is_finite()
                    || !params.xti.is_finite()
                    || params.bv_v.is_some_and(|bv| !bv.is_finite())
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::LedIndicator {
                params,
                nominal_current_a,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !nominal_current_a.is_finite()
                    || !params.is0_a.is_finite()
                    || !params.n_ideality.is_finite()
                    || !params.r_series_ohm.is_finite()
                    || !params.r_bv_ohm.is_finite()
                    || !params.cj0_f.is_finite()
                    || !params.vj_v.is_finite()
                    || !params.m_grading.is_finite()
                    || !params.fc_coeff.is_finite()
                    || !params.tt_s.is_finite()
                    || !params.eg_ev.is_finite()
                    || !params.xti.is_finite()
                    || params.bv_v.is_some_and(|bv| !bv.is_finite())
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::Bjt {
                params,
                r_contact_b,
                r_contact_c,
                r_contact_e,
                ..
            } => {
                params.has_invalid_non_finite()
                    || !r_contact_b.is_finite()
                    || !r_contact_c.is_finite()
                    || !r_contact_e.is_finite()
            }
            Self::DcMotorBrushed {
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
                ..
            } => {
                !inductance_h.is_finite()
                    || !r_arm_ohm.is_finite()
                    || !parasitic_cap_f.is_finite()
                    || !k_t.is_finite()
                    || !k_e.is_finite()
                    || !j_rotor.is_finite()
                    || !b_visc.is_finite()
                    || !v_arc_v.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::BenchSupplyVariableDc {
                v_set_v,
                i_limit_a,
                r_series_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !v_set_v.is_finite()
                    || !i_limit_a.is_finite()
                    || !r_series_ohm.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::CapacitorElectrolytic {
                capacitance_f,
                rated_voltage_v,
                r_esr_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => {
                !capacitance_f.is_finite()
                    || !rated_voltage_v.is_finite()
                    || !r_esr_ohm.is_finite()
                    || !r_contact_pos.is_finite()
                    || !r_contact_neg.is_finite()
            }
            Self::SwitchTactileSpst {
                r_on_ohm,
                r_contact_pos,
                r_contact_neg,
                ..
            } => !r_on_ohm.is_finite() || !r_contact_pos.is_finite() || !r_contact_neg.is_finite(),
            Self::SwitchSpdt {
                r_on_ohm,
                r_contact_com,
                r_contact_a,
                r_contact_b,
                ..
            } => {
                !r_on_ohm.is_finite()
                    || !r_contact_com.is_finite()
                    || !r_contact_a.is_finite()
                    || !r_contact_b.is_finite()
            }
        }
    }

    /// Initializes the device's `pnjlim` reference voltage slot(s) from `x`
    /// in polarity-normalized junction space.
    #[inline]
    pub fn seed_junction_refs(&self, x: &[f64], junc_v_ref: &mut [f64]) {
        match *self {
            Self::DiodeSilicon {
                pos_prime,
                neg,
                junc_slot,
                ..
            }
            | Self::DiodeZener {
                pos_prime,
                neg,
                junc_slot,
                ..
            }
            | Self::LedIndicator {
                pos_prime,
                neg,
                junc_slot,
                ..
            } => {
                if let Some(slot) = junc_v_ref.get_mut(junc_slot) {
                    *slot = node_voltage(x, pos_prime) - node_voltage(x, neg);
                }
            }
            Self::Bjt {
                polarity,
                b_prime,
                c_prime,
                e_prime,
                junc_slot_be,
                junc_slot_bc,
                ..
            } => {
                let p = polarity.sign();
                let v_bp = node_voltage(x, b_prime);
                let v_cp = node_voltage(x, c_prime);
                let v_ep = node_voltage(x, e_prime);
                if let Some(slot) = junc_v_ref.get_mut(junc_slot_be) {
                    *slot = p * (v_bp - v_ep);
                }
                if let Some(slot) = junc_v_ref.get_mut(junc_slot_bc) {
                    *slot = p * (v_bp - v_cp);
                }
            }
            Self::CapacitorElectrolytic {
                pos_prime,
                neg,
                junc_slot,
                ..
            } => {
                if let Some(slot) = junc_v_ref.get_mut(junc_slot) {
                    *slot = -(node_voltage(x, pos_prime) - node_voltage(x, neg));
                }
            }
            Self::ResistorCarbon { .. }
            | Self::Potentiometer3Pin { .. }
            | Self::CapacitorCeramic { .. }
            | Self::InductorAxial { .. }
            | Self::BatteryDcWithEsr { .. }
            | Self::DcMotorBrushed { .. }
            | Self::BenchSupplyVariableDc { .. }
            | Self::SwitchTactileSpst { .. }
            | Self::SwitchSpdt { .. } => {}
        }
    }

    /// Stamps this device's Jacobian entries, negative residual `-F(x_hat)`,
    /// and row scaling contributions into `ws` and `row_scale`, and writes
    /// updated reactive branch state candidates into `ctx.cap_out` / `ctx.ind_out`.
    pub fn stamp(
        &self,
        ws: &mut HybridLinearWorkspace,
        row_scale: &mut [f64],
        ctx: &mut StampContext<'_>,
    ) {
        match *self {
            Self::ResistorCarbon {
                pos,
                neg,
                resistance_ohm,
                r_contact_pos,
                r_contact_neg,
            } => {
                let r_eff = clamp_min_preserving_non_finite(
                    resistance_ohm
                        + clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                        + clamp_min_preserving_non_finite(r_contact_neg, 0.0),
                    MIN_RESISTOR_OHM,
                );
                let g_total = 1.0 / r_eff + ctx.active_branch_gmin;
                if !g_total.is_finite() {
                    record_non_finite(ctx);
                }
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                stamp_linear_conductance(ws, row_scale, pos, neg, v_pos, v_neg, g_total);
            }
            Self::Potentiometer3Pin {
                pin_a,
                pin_w,
                pin_b,
                r_total_ohm,
                alpha,
                r_contact_a,
                r_contact_w,
                r_contact_b,
            } => {
                let (g_aw, g_bw, g_ab) = potentiometer_ydelta_conductances(
                    r_total_ohm,
                    alpha,
                    r_contact_a,
                    r_contact_w,
                    r_contact_b,
                );
                if !g_aw.is_finite() || !g_bw.is_finite() || !g_ab.is_finite() {
                    record_non_finite(ctx);
                }
                let v_a = node_voltage(ctx.x_hat, pin_a);
                let v_w = node_voltage(ctx.x_hat, pin_w);
                let v_b = node_voltage(ctx.x_hat, pin_b);
                stamp_linear_conductance(
                    ws,
                    row_scale,
                    pin_a,
                    pin_w,
                    v_a,
                    v_w,
                    g_aw + ctx.active_branch_gmin,
                );
                stamp_linear_conductance(
                    ws,
                    row_scale,
                    pin_b,
                    pin_w,
                    v_b,
                    v_w,
                    g_bw + ctx.active_branch_gmin,
                );
                if g_ab > 0.0 {
                    stamp_linear_conductance(ws, row_scale, pin_a, pin_b, v_a, v_b, g_ab);
                }
            }
            Self::CapacitorCeramic {
                pos,
                neg,
                capacitance_f,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
            } => {
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                let v_ext = v_pos - v_neg;
                let r_s = clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
                let hist = ctx.cap_hist.get(cap_slot).copied().unwrap_or_default();
                let stage1 = ctx.cap_stage1.get(cap_slot).copied().unwrap_or_default();
                let (g_eq, next_state) =
                    eval_capacitor_branch(ctx.stage, capacitance_f, r_s, v_ext, hist, stage1);
                if !g_eq.is_finite() || !next_state.i_c.is_finite() || !next_state.q.is_finite() {
                    record_non_finite(ctx);
                }
                if let Some(slot) = ctx.cap_out.get_mut(cap_slot) {
                    *slot = next_state;
                }
                ws.stamp_conductance(pos, neg, g_eq);
                ws.stamp_current(pos, neg, next_state.i_c);
                let abs_ic = next_state.i_c.abs();
                if let Some(p) = pos {
                    if let Some(s) = row_scale.get_mut(p) {
                        *s += abs_ic;
                    }
                }
                if let Some(n) = neg {
                    if let Some(s) = row_scale.get_mut(n) {
                        *s += abs_ic;
                    }
                }
                if ctx.active_branch_gmin > 0.0 {
                    stamp_linear_conductance(
                        ws,
                        row_scale,
                        pos,
                        neg,
                        v_pos,
                        v_neg,
                        ctx.active_branch_gmin,
                    );
                }
            }
            Self::InductorAxial {
                pos,
                neg,
                aux_idx,
                inductance_h,
                r_dcr_ohm,
                r_contact_pos,
                r_contact_neg,
                ind_slot,
            } => {
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                let i_aux = ctx.x_hat.get(aux_idx).copied().unwrap_or(0.0);
                let r_tot = clamp_min_preserving_non_finite(r_dcr_ohm, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
                let hist = ctx.ind_hist.get(ind_slot).copied().unwrap_or_default();
                let stage1 = ctx.ind_stage1.get(ind_slot).copied().unwrap_or_default();
                let (r_l_eq, next_state) =
                    eval_inductor_branch(ctx.stage, inductance_h, i_aux, hist, stage1);
                if !r_tot.is_finite()
                    || !r_l_eq.is_finite()
                    || !next_state.phi.is_finite()
                    || !next_state.v_l.is_finite()
                {
                    record_non_finite(ctx);
                }
                if let Some(slot) = ctx.ind_out.get_mut(ind_slot) {
                    *slot = next_state;
                }

                // KCL coupling for auxiliary current flowing from pos to neg.
                ws.stamp_current(pos, neg, i_aux);
                let abs_i = i_aux.abs();
                if let Some(p) = pos {
                    ws.add_matrix(p, aux_idx, 1.0);
                    ws.add_matrix(aux_idx, p, 1.0);
                    if let Some(s) = row_scale.get_mut(p) {
                        *s += abs_i;
                    }
                }
                if let Some(n) = neg {
                    ws.add_matrix(n, aux_idx, -1.0);
                    ws.add_matrix(aux_idx, n, -1.0);
                    if let Some(s) = row_scale.get_mut(n) {
                        *s += abs_i;
                    }
                }

                let f_aux = (v_pos - v_neg) - r_tot * i_aux - next_state.v_l;
                ws.add_matrix(aux_idx, aux_idx, -(r_tot + r_l_eq));
                ws.add_rhs(aux_idx, -f_aux);
                if let Some(s) = row_scale.get_mut(aux_idx) {
                    *s += v_pos.abs() + v_neg.abs() + (r_tot * i_aux).abs() + next_state.v_l.abs();
                }

                if ctx.active_branch_gmin > 0.0 {
                    stamp_linear_conductance(
                        ws,
                        row_scale,
                        pos,
                        neg,
                        v_pos,
                        v_neg,
                        ctx.active_branch_gmin,
                    );
                }
            }
            Self::BatteryDcWithEsr {
                pos,
                neg,
                aux_idx,
                waveform,
                r_esr_ohm,
                r_contact_pos,
                r_contact_neg,
            } => {
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                let i_aux = ctx.x_hat.get(aux_idx).copied().unwrap_or(0.0);
                let r_tot = clamp_min_preserving_non_finite(r_esr_ohm, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
                let v_src = waveform.eval(
                    ctx.t_base_fs,
                    ctx.substep_offset_fs,
                    ctx.cold_start_t0_fs,
                    ctx.startup_ramp_fs,
                );
                if !r_tot.is_finite() || !v_src.is_finite() {
                    record_non_finite(ctx);
                }

                // KCL coupling for auxiliary current flowing from pos to neg inside source.
                ws.stamp_current(pos, neg, i_aux);
                let abs_i = i_aux.abs();
                if let Some(p) = pos {
                    ws.add_matrix(p, aux_idx, 1.0);
                    ws.add_matrix(aux_idx, p, 1.0);
                    if let Some(s) = row_scale.get_mut(p) {
                        *s += abs_i;
                    }
                }
                if let Some(n) = neg {
                    ws.add_matrix(n, aux_idx, -1.0);
                    ws.add_matrix(aux_idx, n, -1.0);
                    if let Some(s) = row_scale.get_mut(n) {
                        *s += abs_i;
                    }
                }

                // Never attach active_branch_gmin across voltage sources.
                let f_aux = (v_pos - v_neg) - r_tot * i_aux - v_src;
                ws.add_matrix(aux_idx, aux_idx, -r_tot);
                ws.add_rhs(aux_idx, -f_aux);
                if let Some(s) = row_scale.get_mut(aux_idx) {
                    *s += v_pos.abs() + v_neg.abs() + (r_tot * i_aux).abs() + v_src.abs();
                }
            }
            Self::DiodeSilicon {
                pos,
                pos_prime,
                neg,
                ref params,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
                junc_slot,
            }
            | Self::DiodeZener {
                pos,
                pos_prime,
                neg,
                ref params,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
                junc_slot,
            } => {
                stamp_diode_junction(
                    ws,
                    row_scale,
                    ctx,
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                );
            }
            Self::LedIndicator {
                pos,
                pos_prime,
                neg,
                ref params,
                nominal_current_a,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
                junc_slot,
            } => {
                if !nominal_current_a.is_finite() || nominal_current_a <= 0.0 {
                    record_non_finite(ctx);
                }
                stamp_diode_junction(
                    ws,
                    row_scale,
                    ctx,
                    pos,
                    pos_prime,
                    neg,
                    params,
                    r_contact_pos,
                    r_contact_neg,
                    cap_slot,
                    junc_slot,
                );
            }
            Self::Bjt {
                polarity,
                base,
                collector,
                emitter,
                b_prime,
                c_prime,
                e_prime,
                ref params,
                r_contact_b,
                r_contact_c,
                r_contact_e,
                cap_slot_be,
                cap_slot_bc,
                junc_slot_be,
                junc_slot_bc,
            } => {
                stamp_bjt(
                    ws,
                    row_scale,
                    ctx,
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
                );
            }
            Self::DcMotorBrushed {
                pos,
                neg,
                ind_aux_idx,
                omega_aux_idx,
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
            } => {
                stamp_dc_motor(
                    ws,
                    row_scale,
                    ctx,
                    pos,
                    neg,
                    ind_aux_idx,
                    omega_aux_idx,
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
                );
            }
            Self::BenchSupplyVariableDc {
                pos,
                neg,
                aux_idx,
                v_set_v,
                i_limit_a,
                r_series_ohm,
                r_contact_pos,
                r_contact_neg,
            } => {
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                let i_aux = ctx.x_hat.get(aux_idx).copied().unwrap_or(0.0);
                let r_tot = clamp_min_preserving_non_finite(r_series_ohm, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
                let v_set_t = v_set_v
                    * raised_cosine(
                        ctx.t_base_fs,
                        ctx.substep_offset_fs,
                        ctx.cold_start_t0_fs,
                        ctx.startup_ramp_fs,
                    );
                let i_knee_raw = BENCH_CC_KNEE_FRACTION * i_limit_a;
                let i_knee_valid = i_knee_raw.is_finite() && i_knee_raw > 0.0;
                if !r_tot.is_finite()
                    || !v_set_t.is_finite()
                    || !i_knee_valid
                    || !v_set_v.is_finite()
                    || !i_limit_a.is_finite()
                    || i_limit_a <= 0.0
                    || r_series_ohm < 0.0
                    || r_contact_pos < 0.0
                    || r_contact_neg < 0.0
                {
                    record_non_finite(ctx);
                }
                let i_knee = if i_knee_valid { i_knee_raw } else { 1.0 };
                let sp0 = Dual::constant(-i_limit_a / i_knee).softplus().val;
                let i_load_dual = -Dual::variable(i_aux);
                let arg = (i_load_dual - i_limit_a) / i_knee;
                let droop =
                    (arg.softplus() - Dual::constant(sp0)) * (BENCH_CC_RESISTANCE_OHM * i_knee);
                let v_out = Dual::constant(v_set_t) - droop;
                if !v_out.val.is_finite() || !v_out.d_v.is_finite() {
                    record_non_finite(ctx);
                }
                ws.stamp_current(pos, neg, i_aux);
                let abs_i = i_aux.abs();
                if let Some(p) = pos {
                    ws.add_matrix(p, aux_idx, 1.0);
                    ws.add_matrix(aux_idx, p, 1.0);
                    if let Some(s) = row_scale.get_mut(p) {
                        *s += abs_i;
                    }
                }
                if let Some(n) = neg {
                    ws.add_matrix(n, aux_idx, -1.0);
                    ws.add_matrix(aux_idx, n, -1.0);
                    if let Some(s) = row_scale.get_mut(n) {
                        *s += abs_i;
                    }
                }
                // Never attach active_branch_gmin across voltage sources.
                let f_aux = (v_pos - v_neg) - r_tot * i_aux - v_out.val;
                ws.add_matrix(aux_idx, aux_idx, -r_tot - v_out.d_v);
                ws.add_rhs(aux_idx, -f_aux);
                if let Some(s) = row_scale.get_mut(aux_idx) {
                    *s += v_pos.abs() + v_neg.abs() + (r_tot * i_aux).abs() + v_out.val.abs();
                }
            }
            Self::CapacitorElectrolytic {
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
            } => {
                stamp_capacitor_electrolytic(
                    ws,
                    row_scale,
                    ctx,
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
                );
            }
            Self::SwitchTactileSpst {
                pos,
                neg,
                closed,
                r_on_ohm,
                r_contact_pos,
                r_contact_neg,
                ramp_start_fs,
                ramp_end_fs,
                g_start,
            } => {
                let g = switch_spst_conductance(
                    closed,
                    r_on_ohm,
                    r_contact_pos,
                    r_contact_neg,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_start,
                    ctx.t_base_fs,
                    ctx.substep_offset_fs,
                    ctx.active_branch_gmin,
                );
                if !g.is_finite() || r_on_ohm < 0.0 || r_contact_pos < 0.0 || r_contact_neg < 0.0 {
                    record_non_finite(ctx);
                }
                let v_pos = node_voltage(ctx.x_hat, pos);
                let v_neg = node_voltage(ctx.x_hat, neg);
                stamp_linear_conductance(ws, row_scale, pos, neg, v_pos, v_neg, g);
            }
            Self::SwitchSpdt {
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
            } => {
                let (g_a, g_b) = switch_spdt_leg_conductances(
                    throw_a,
                    r_on_ohm,
                    r_contact_a,
                    r_contact_b,
                    ramp_start_fs,
                    ramp_end_fs,
                    g_a_start,
                    g_b_start,
                    ctx.t_base_fs,
                    ctx.substep_offset_fs,
                    ctx.active_branch_gmin,
                );
                let r_cw = clamp_min_preserving_non_finite(r_contact_com, 0.0);
                let (g_ca, g_cb, g_ab) = if r_cw == 0.0 {
                    (g_a, g_b, 0.0)
                } else {
                    let denom = 1.0 + r_cw * (g_a + g_b);
                    (g_a / denom, g_b / denom, (g_a * g_b * r_cw) / denom)
                };
                if !g_ca.is_finite()
                    || !g_cb.is_finite()
                    || !g_ab.is_finite()
                    || r_on_ohm < 0.0
                    || r_contact_com < 0.0
                    || r_contact_a < 0.0
                    || r_contact_b < 0.0
                {
                    record_non_finite(ctx);
                }
                let v_com = node_voltage(ctx.x_hat, common);
                let v_a = node_voltage(ctx.x_hat, a);
                let v_b = node_voltage(ctx.x_hat, b);
                stamp_linear_conductance(ws, row_scale, common, a, v_com, v_a, g_ca);
                stamp_linear_conductance(ws, row_scale, common, b, v_com, v_b, g_cb);
                if g_ab > 0.0 {
                    stamp_linear_conductance(ws, row_scale, a, b, v_a, v_b, g_ab);
                }
            }
        }
    }

    /// Re-evaluates stored reactive branch state at the final converged `x_hat`
    /// without touching the linear workspace.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn sync_branch_state(
        &self,
        stage: IntegrationStage,
        x_hat: &[f64],
        cap_hist: &[CapacitorBranchState],
        cap_stage1: &[CapacitorBranchState],
        cap_out: &mut [CapacitorBranchState],
        ind_hist: &[InductorBranchState],
        ind_stage1: &[InductorBranchState],
        ind_out: &mut [InductorBranchState],
        motor_hist: &[DcMotorRuntimeState],
        motor_stage1: &[DcMotorRuntimeState],
        motor_out: &mut [DcMotorRuntimeState],
    ) {
        match *self {
            Self::CapacitorCeramic {
                pos,
                neg,
                capacitance_f,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
            } => {
                let v_ext = node_voltage(x_hat, pos) - node_voltage(x_hat, neg);
                let r_s = clamp_min_preserving_non_finite(r_contact_pos, 0.0)
                    + clamp_min_preserving_non_finite(r_contact_neg, 0.0);
                let hist = cap_hist.get(cap_slot).copied().unwrap_or_default();
                let stage1 = cap_stage1.get(cap_slot).copied().unwrap_or_default();
                let (_, next_state) =
                    eval_capacitor_branch(stage, capacitance_f, r_s, v_ext, hist, stage1);
                if let Some(slot) = cap_out.get_mut(cap_slot) {
                    *slot = next_state;
                }
            }
            Self::InductorAxial {
                aux_idx,
                inductance_h,
                ind_slot,
                ..
            } => {
                let i_aux = x_hat.get(aux_idx).copied().unwrap_or(0.0);
                let hist = ind_hist.get(ind_slot).copied().unwrap_or_default();
                let stage1 = ind_stage1.get(ind_slot).copied().unwrap_or_default();
                let (_, next_state) =
                    eval_inductor_branch(stage, inductance_h, i_aux, hist, stage1);
                if let Some(slot) = ind_out.get_mut(ind_slot) {
                    *slot = next_state;
                }
            }
            Self::DiodeSilicon {
                pos_prime,
                neg,
                ref params,
                cap_slot,
                ..
            }
            | Self::DiodeZener {
                pos_prime,
                neg,
                ref params,
                cap_slot,
                ..
            }
            | Self::LedIndicator {
                pos_prime,
                neg,
                ref params,
                cap_slot,
                ..
            } => {
                sync_diode_branch_state(
                    stage, x_hat, pos_prime, neg, params, cap_slot, cap_hist, cap_stage1, cap_out,
                );
            }
            Self::Bjt {
                polarity,
                b_prime,
                c_prime,
                e_prime,
                ref params,
                cap_slot_be,
                cap_slot_bc,
                ..
            } => {
                sync_bjt_branch_state(
                    stage,
                    x_hat,
                    polarity,
                    b_prime,
                    c_prime,
                    e_prime,
                    params,
                    cap_slot_be,
                    cap_slot_bc,
                    cap_hist,
                    cap_stage1,
                    cap_out,
                );
            }
            Self::DcMotorBrushed {
                pos,
                neg,
                ind_aux_idx,
                omega_aux_idx,
                inductance_h,
                parasitic_cap_f,
                k_t,
                j_rotor,
                b_visc,
                r_contact_pos,
                r_contact_neg,
                ind_slot,
                cap_slot,
                motor_slot,
                ..
            } => {
                sync_dc_motor(
                    stage,
                    x_hat,
                    pos,
                    neg,
                    ind_aux_idx,
                    omega_aux_idx,
                    inductance_h,
                    parasitic_cap_f,
                    k_t,
                    j_rotor,
                    b_visc,
                    r_contact_pos,
                    r_contact_neg,
                    ind_slot,
                    cap_slot,
                    motor_slot,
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
            Self::CapacitorElectrolytic {
                pos_prime,
                neg,
                capacitance_f,
                cap_slot,
                ..
            } => {
                sync_capacitor_electrolytic(
                    stage,
                    x_hat,
                    pos_prime,
                    neg,
                    capacitance_f,
                    cap_slot,
                    cap_hist,
                    cap_stage1,
                    cap_out,
                );
            }
            Self::ResistorCarbon { .. }
            | Self::Potentiometer3Pin { .. }
            | Self::BatteryDcWithEsr { .. }
            | Self::BenchSupplyVariableDc { .. }
            | Self::SwitchTactileSpst { .. }
            | Self::SwitchSpdt { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn potentiometer_ydelta_clamps_alpha_and_enforces_end_floor() {
        let (g_aw_0, g_bw_0, g_ab_0) = potentiometer_ydelta_conductances(100.0, 0.0, 0.0, 0.0, 0.0);
        // R1 = max(100 * 1e-4, 0.05) = 0.05 Ohm => G_A = 20 S.
        assert!((g_aw_0 - 20.0).abs() <= 1e-12);
        assert!((g_bw_0 - 1.0 / (100.0 * (1.0 - 1e-4))).abs() <= 1e-12);
        assert_eq!(g_ab_0, 0.0);

        let (g_aw_1, g_bw_1, _) = potentiometer_ydelta_conductances(100.0, 1.0, 0.0, 0.0, 0.0);
        assert!((g_bw_1 - 20.0).abs() <= 1e-12);
        assert!((g_aw_1 - 1.0 / (100.0 * (1.0 - 1e-4))).abs() <= 1e-12);

        let (g_aw_nan, g_bw_nan, g_ab_nan) =
            potentiometer_ydelta_conductances(100.0, f64::NAN, 0.0, 0.0, 0.0);
        assert!(g_aw_nan.is_nan() && g_bw_nan.is_nan() && g_ab_nan.is_nan());

        let (g_aw_pinf, g_bw_pinf, g_ab_pinf) =
            potentiometer_ydelta_conductances(100.0, f64::INFINITY, 0.0, 0.0, 0.0);
        assert!(g_aw_pinf.is_nan() && g_bw_pinf.is_nan() && g_ab_pinf.is_nan());

        let (g_aw_ninf, g_bw_ninf, g_ab_ninf) =
            potentiometer_ydelta_conductances(100.0, f64::NEG_INFINITY, 0.0, 0.0, 0.0);
        assert!(g_aw_ninf.is_nan() && g_bw_ninf.is_nan() && g_ab_ninf.is_nan());
    }

    #[test]
    fn capacitor_schur_folding_reduces_identically_when_rs_zero() {
        let hist = CapacitorBranchState {
            q: 2e-6,
            dv: 2.0,
            i_c: 0.001,
        };
        let stage = IntegrationStage::TrBdf2Stage1 { alpha_int: 1e6 };
        let (g_eq, st) = eval_capacitor_branch(stage, 1e-6, 0.0, 2.5, hist, hist);
        assert!((g_eq - 1.0).abs() <= 1e-14);
        assert!((st.dv - 2.5).abs() <= 1e-14);
        assert!((st.q - 2.5e-6).abs() <= 1e-18);
        assert!((st.i_c - (1e6 * 0.5e-6 - 0.001)).abs() <= 1e-12);
    }
}
