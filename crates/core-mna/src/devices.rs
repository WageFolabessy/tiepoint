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

use crate::autodiff::Dual;
use crate::linear::HybridLinearWorkspace;
use crate::semiconductor::{
    DiodeModelParams, T_NOM_K, eval_diode_intrinsic, junction_vcrit, pnjlim_bidirectional,
    scale_saturation_current, thermal_voltage_vt,
};
use crate::state::{CapacitorBranchState, InductorBranchState};
use crate::time::{FemtoClock, raised_cosine};

/// Lower floor for folded resistor resistance (Ohm) to keep conductance finite.
pub const MIN_RESISTOR_OHM: f64 = 1e-6;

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
    let alpha_eff = if alpha.is_nan() {
        0.5
    } else {
        alpha.clamp(POT_ALPHA_MIN, POT_ALPHA_MAX)
    };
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
            }
            | Self::LedIndicator {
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
        }
    }

    /// Initializes the device's `pnjlim` reference voltage slot from `x`.
    #[inline]
    pub fn seed_junction_refs(&self, x: &[f64], junc_v_ref: &mut [f64]) {
        let (pos_prime, neg, junc_slot) = match *self {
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
            } => (pos_prime, neg, junc_slot),
            Self::ResistorCarbon { .. }
            | Self::Potentiometer3Pin { .. }
            | Self::CapacitorCeramic { .. }
            | Self::InductorAxial { .. }
            | Self::BatteryDcWithEsr { .. } => return,
        };
        if let Some(slot) = junc_v_ref.get_mut(junc_slot) {
            *slot = node_voltage(x, pos_prime) - node_voltage(x, neg);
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
            }
            | Self::LedIndicator {
                pos,
                pos_prime,
                neg,
                ref params,
                r_contact_pos,
                r_contact_neg,
                cap_slot,
                junc_slot,
                ..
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
            Self::ResistorCarbon { .. }
            | Self::Potentiometer3Pin { .. }
            | Self::BatteryDcWithEsr { .. } => {}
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

        let (g_aw_nan, g_bw_nan, _) =
            potentiometer_ydelta_conductances(100.0, f64::NAN, 0.0, 0.0, 0.0);
        assert!((g_aw_nan - 1.0 / 50.0).abs() <= 1e-12);
        assert!((g_bw_nan - 1.0 / 50.0).abs() <= 1e-12);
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
