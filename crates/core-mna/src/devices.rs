//! Linear and reactive Stage 1.4 device models with zero-extra-node contact
//! resistance folding.
//!
//! All stamping follows the residual-delta Newton-Raphson formulation
//! `J(x_hat) * delta_x = -F(x_hat)` with passive sign convention:
//! - Node KCL row `p`: `F_p(x) = sum I_leaving_p = 0`.
//! - Auxiliary branch current `i_aux`: defined flowing from `pos` to `neg`
//!   inside the branch (`+i_aux` leaves `pos`, `-i_aux` leaves `neg`).

use crate::autodiff::Dual;
use crate::linear::HybridLinearWorkspace;
use crate::state::{CapacitorBranchState, InductorBranchState};
use crate::time::raised_cosine;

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

/// Basic linear and reactive device variants for Stage 1.4.
///
/// Stage 1.5 extends this enum with nonlinear semiconductor variants referencing
/// `cap_states` slots for charge-conserving junction capacitance.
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
        v_nom: f64,
        r_esr_ohm: f64,
        r_contact_pos: f64,
        r_contact_neg: f64,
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
    /// Set to `true` when a future Stage 1.5 `pnjlim` limiter clamps a junction.
    pub any_pnjlim_clamped: &'a mut bool,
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

impl DeviceInstance {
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
                v_nom,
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
                let v_src = v_nom
                    * raised_cosine(
                        ctx.t_base_fs,
                        ctx.substep_offset_fs,
                        ctx.cold_start_t0_fs,
                        ctx.startup_ramp_fs,
                    );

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
