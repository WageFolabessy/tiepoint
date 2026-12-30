//! Pure-Rust, zero-allocation semiconductor physics primitives shared by
//! single-junction Stage 1.5 devices (`Dual`) and Sprint 2 BJTs (`Dual2`).

use crate::autodiff::{Dual, chain_deriv};

/// Boltzmann constant (exact SI 2019 value, J/K).
pub const K_BOLTZMANN: f64 = 1.380_649e-23;

/// Elementary charge (exact SI 2019 value, C).
pub const Q_ELECTRON: f64 = 1.602_176_634e-19;

/// SPICE nominal reference temperature (27 C in Kelvin).
pub const T_NOM_K: f64 = 300.15;

/// Nominal thermal voltage `k_B * T_nom / q_e` (V).
pub const VT_NOM: f64 = K_BOLTZMANN * T_NOM_K / Q_ELECTRON;

/// Silicon bandgap energy at nominal temperature (eV).
pub const SI_BANDGAP_EV: f64 = 1.11;

/// Default saturation-current temperature exponent (`XTI`).
pub const DEFAULT_XTI: f64 = 3.0;

/// Lower floor for `v_hat / (N * V_T)` in SPICE `DEVpnjlim` when `v_ref <= 0`.
pub const PNJLIM_ZERO_REF_FLOOR: f64 = 1e-12;

/// Outcome of [`pnjlim_bidirectional`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PnjlimResult {
    pub v_lim: f64,
    pub clamped: bool,
    pub abs_delta: f64,
}

/// Indicator LED color presets matching `LED_COLOR_CODE` in `sim-protocol`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedColor {
    Red = 0,
    Green = 1,
    Blue = 2,
    Yellow = 3,
    White = 4,
}

/// Unified single-junction model parameters for silicon diodes, Zeners, and LEDs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiodeModelParams {
    pub is0_a: f64,
    pub n_ideality: f64,
    pub r_series_ohm: f64,
    pub bv_v: Option<f64>,
    pub r_bv_ohm: f64,
    pub cj0_f: f64,
    pub vj_v: f64,
    pub m_grading: f64,
    pub fc_coeff: f64,
    pub tt_s: f64,
    pub eg_ev: f64,
    pub xti: f64,
}

impl DiodeModelParams {
    /// Built-in 1N4148 fast switching silicon diode preset (`model_preset = 0`).
    pub const fn preset_1n4148() -> Self {
        Self {
            is0_a: 2.52e-9,
            n_ideality: 1.752,
            r_series_ohm: 0.568,
            bv_v: Some(100.0),
            r_bv_ohm: 10.0,
            cj0_f: 4.0e-12,
            vj_v: 0.7,
            m_grading: 0.333,
            fc_coeff: 0.5,
            tt_s: 4.32e-9,
            eg_ev: SI_BANDGAP_EV,
            xti: DEFAULT_XTI,
        }
    }

    /// Built-in 1N4007 general-purpose rectifier diode preset (`model_preset = 1`).
    pub const fn preset_1n4007() -> Self {
        Self {
            is0_a: 7.02e-9,
            n_ideality: 1.80,
            r_series_ohm: 0.1,
            bv_v: Some(400.0),
            r_bv_ohm: 10.0,
            cj0_f: 26.5e-12,
            vj_v: 0.7,
            m_grading: 0.333,
            fc_coeff: 0.5,
            tt_s: 5.0e-6,
            eg_ev: SI_BANDGAP_EV,
            xti: DEFAULT_XTI,
        }
    }

    /// Selects the silicon diode preset matching `DIODE_SILICON_MODEL_PRESET`.
    pub const fn silicon_from_preset(preset: u8) -> Self {
        match preset {
            1 => Self::preset_1n4007(),
            _ => Self::preset_1n4148(),
        }
    }

    /// Zener diode model configured for breakdown voltage `v_z` (V).
    pub const fn zener(v_z: f64) -> Self {
        Self {
            is0_a: 1e-14,
            n_ideality: 1.0,
            r_series_ohm: 1.0,
            bv_v: Some(v_z),
            r_bv_ohm: 5.0,
            cj0_f: 50.0e-12,
            vj_v: 0.75,
            m_grading: 0.333,
            fc_coeff: 0.5,
            tt_s: 50.0e-9,
            eg_ev: SI_BANDGAP_EV,
            xti: DEFAULT_XTI,
        }
    }

    /// Derives `is0_a` analytically from `(V_F, I_nom, R_S, N)` so that
    /// `V_anode - V_cathode == forward_voltage_v` at `I == nominal_current_a`
    /// and nominal temperature `T_NOM_K`.
    pub fn led(
        forward_voltage_v: f64,
        nominal_current_a: f64,
        series_resistance_ohm: f64,
        n_ideality: f64,
        reverse_breakdown_v: f64,
    ) -> Self {
        let v_junc_nom = forward_voltage_v - nominal_current_a * series_resistance_ohm;
        let valid = forward_voltage_v.is_finite()
            && nominal_current_a.is_finite()
            && series_resistance_ohm.is_finite()
            && n_ideality.is_finite()
            && reverse_breakdown_v.is_finite()
            && v_junc_nom.is_finite()
            && v_junc_nom > 0.0
            && nominal_current_a > 0.0
            && series_resistance_ohm >= 0.0
            && n_ideality > 0.0
            && reverse_breakdown_v > 0.0;
        let denom = (v_junc_nom / (n_ideality * VT_NOM)).exp_m1();
        let is0_a = if valid && denom.is_finite() && denom > 0.0 {
            let raw = nominal_current_a / denom;
            if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        Self {
            is0_a,
            n_ideality,
            r_series_ohm: series_resistance_ohm,
            bv_v: Some(reverse_breakdown_v),
            r_bv_ohm: 10.0,
            cj0_f: 25.0e-12,
            vj_v: 1.5,
            m_grading: 0.333,
            fc_coeff: 0.5,
            tt_s: 50.0e-9,
            eg_ev: forward_voltage_v,
            xti: DEFAULT_XTI,
        }
    }

    /// Built-in LED model preset for the given indicator color at `I_nom = 10 mA`.
    pub fn led_from_color(color: LedColor) -> Self {
        let vf = match color {
            LedColor::Red => 2.0,
            LedColor::Green => 2.2,
            LedColor::Blue => 3.2,
            LedColor::Yellow => 2.1,
            LedColor::White => 3.3,
        };
        Self::led(vf, 0.01, 2.0, 2.0, 5.0)
    }
}

/// Thermal voltage `V_T(T) = k_B * T / q_e` (V). Returns `NaN` for non-finite
/// or non-positive temperatures.
#[inline]
pub fn thermal_voltage_vt(temp_k: f64) -> f64 {
    if !temp_k.is_finite() || temp_k <= 0.0 {
        return f64::NAN;
    }
    K_BOLTZMANN * temp_k / Q_ELECTRON
}

/// Temperature-scaled saturation current `I_S(T)` (`SPEC.md` §3.A.2).
///
/// Validates all parameters before taking the `temp_k == T_NOM_K` fast path so
/// non-finite or out-of-domain inputs never bypass validation. `is0 == 0.0` is
/// allowed and returns `0.0` to support pure nonlinear depletion-capacitance tests.
#[inline]
pub fn scale_saturation_current(is0: f64, temp_k: f64, n: f64, eg_ev: f64, xti: f64) -> f64 {
    if !is0.is_finite()
        || is0 < 0.0
        || !temp_k.is_finite()
        || temp_k <= 0.0
        || !n.is_finite()
        || n <= 0.0
        || !eg_ev.is_finite()
        || !xti.is_finite()
    {
        return f64::NAN;
    }
    if is0 == 0.0 || temp_k == T_NOM_K {
        return is0;
    }
    let ratio = temp_k / T_NOM_K;
    let exp_arg = (Q_ELECTRON * eg_ev) / (n * K_BOLTZMANN) * (1.0 / T_NOM_K - 1.0 / temp_k);
    is0 * ratio.powf(xti / n) * exp_arg.exp()
}

/// Scalar kernel for `C^2`-continuous Poon-Gummel depletion charge and
/// differential capacitance `(Q_dep(V), C_dep(V))` (`SPEC.md` §3.A.5).
///
/// Uses `ln_1p` and `exp_m1` in both regions so `Q(0) == 0.0` is bit-exact,
/// small-signal voltages near `0 V` avoid catastrophic cancellation, and
/// Region 1 / Region 2 match to 0 ULP at `V_th = F_C * V_J`.
#[inline]
pub fn poon_gummel_depletion_charge_and_cap(
    v_val: f64,
    cj0: f64,
    vj: f64,
    m: f64,
    fc: f64,
) -> (f64, f64) {
    if !v_val.is_finite()
        || !cj0.is_finite()
        || !vj.is_finite()
        || !m.is_finite()
        || !fc.is_finite()
        || cj0 < 0.0
        || vj <= 0.0
        || m < 0.0
        || m >= 1.0
        || fc <= 0.0
        || fc >= 1.0
    {
        return (f64::NAN, f64::NAN);
    }
    if cj0 == 0.0 {
        return (0.0, 0.0);
    }
    let v_th = fc * vj;
    let one_minus_m = 1.0 - m;
    if v_val <= v_th {
        let ln_u = if v_val == v_th {
            (-fc).ln_1p()
        } else {
            (-v_val / vj).ln_1p()
        };
        let q_val = if v_val == 0.0 {
            0.0
        } else {
            -(cj0 * vj / one_minus_m) * (one_minus_m * ln_u).exp_m1()
        };
        let c_diff = cj0 * (-m * ln_u).exp();
        (q_val, c_diff)
    } else {
        let ln_th = (-fc).ln_1p();
        let q_th = -(cj0 * vj / one_minus_m) * (one_minus_m * ln_th).exp_m1();
        let c_th = cj0 * (-m * ln_th).exp();
        let c_prime_th = (cj0 * m / vj) * (-(1.0 + m) * ln_th).exp();
        let dv = v_val - v_th;
        let q_val = q_th + dv * (c_th + 0.5 * c_prime_th * dv);
        let c_diff = c_th + c_prime_th * dv;
        (q_val, c_diff)
    }
}

/// `C^2`-continuous Poon-Gummel depletion charge over `Dual`, reusable by
/// Sprint 2 BJTs via `Dual2::from_var1` / `Dual2::from_var2`.
#[inline]
pub fn poon_gummel_depletion_charge(v: Dual, cj0: f64, vj: f64, m: f64, fc: f64) -> Dual {
    let (q_val, c_diff) = poon_gummel_depletion_charge_and_cap(v.val, cj0, vj, m, fc);
    Dual {
        val: q_val,
        d_v: chain_deriv(c_diff, v.d_v),
    }
}

/// SPICE forward critical voltage `V_crit = N * V_T * ln(N * V_T / (sqrt(2) * I_S))`.
///
/// Returns `+inf` when `is_t == 0.0` so pure depletion-capacitance tests skip
/// forward clamping cleanly without producing `NaN`.
#[inline]
pub fn junction_vcrit(n_vt: f64, is_t: f64) -> f64 {
    if !n_vt.is_finite() || n_vt <= 0.0 || !is_t.is_finite() || is_t < 0.0 {
        return f64::NAN;
    }
    if is_t == 0.0 {
        return f64::INFINITY;
    }
    n_vt * (n_vt / (std::f64::consts::SQRT_2 * is_t)).ln()
}

/// Bidirectional `DEVpnjlim` step limiter (`SPEC.md` §2.E.1 & `RULES.md` §3.6).
#[inline]
pub fn pnjlim_bidirectional(
    v_hat: f64,
    v_ref: f64,
    n_vt: f64,
    v_crit: f64,
    bv_v: Option<f64>,
    v_knee: f64,
) -> PnjlimResult {
    if !v_hat.is_finite()
        || !v_ref.is_finite()
        || !n_vt.is_finite()
        || n_vt <= 0.0
        || v_crit.is_nan()
        || v_crit == f64::NEG_INFINITY
    {
        return PnjlimResult {
            v_lim: f64::NAN,
            clamped: false,
            abs_delta: f64::NAN,
        };
    }

    if v_hat > v_crit && (v_hat - v_ref).abs() > 2.0 * n_vt {
        let v_lim = if v_ref > 0.0 {
            let a = 1.0 + (v_hat - v_ref) / n_vt;
            if a > 0.0 {
                v_ref + n_vt * a.ln()
            } else {
                v_crit
            }
        } else {
            n_vt * (v_hat / n_vt).max(PNJLIM_ZERO_REF_FLOOR).ln()
        };
        return PnjlimResult {
            v_lim,
            clamped: true,
            abs_delta: (v_hat - v_lim).abs(),
        };
    }

    if let Some(v_bv) = bv_v {
        if !v_bv.is_finite() || v_bv <= 0.0 || !v_knee.is_finite() || v_knee <= 0.0 {
            return PnjlimResult {
                v_lim: f64::NAN,
                clamped: false,
                abs_delta: f64::NAN,
            };
        }
        let u = -(v_hat + v_bv);
        let u_ref = (-(v_ref + v_bv)).max(0.0);
        if u > 0.0 && (u - u_ref) > 2.0 * v_knee {
            let u_lim = u_ref + v_knee * ((u - u_ref) / v_knee).ln_1p();
            let v_lim = -v_bv - u_lim;
            return PnjlimResult {
                v_lim,
                clamped: true,
                abs_delta: (v_hat - v_lim).abs(),
            };
        }
    }

    PnjlimResult {
        v_lim: v_hat,
        clamped: false,
        abs_delta: 0.0,
    }
}

/// Evaluates intrinsic single-junction static current and total stored charge
/// `(I_D(V), Q_D(V))` simultaneously over `Dual` (`SPEC.md` §3.C.1).
///
/// Reverse breakdown current `I_BV` subtracts its zero-bias softplus offset so
/// `I_D(0) == 0.0` is bit-exact at Cold-Start (even for 2.4 V Zeners) and is
/// intentionally excluded from diffusion storage charge.
#[inline]
pub fn eval_diode_intrinsic(params: &DiodeModelParams, temp_k: f64, v_junc: Dual) -> (Dual, Dual) {
    if !params.tt_s.is_finite() || params.tt_s < 0.0 {
        let nan = Dual {
            val: f64::NAN,
            d_v: f64::NAN,
        };
        return (nan, nan);
    }

    let vt = thermal_voltage_vt(temp_k);
    let n_vt = params.n_ideality * vt;
    let is_t = scale_saturation_current(
        params.is0_a,
        temp_k,
        params.n_ideality,
        params.eg_ev,
        params.xti,
    );
    if !vt.is_finite() || !n_vt.is_finite() || n_vt <= 0.0 || !is_t.is_finite() {
        let nan = Dual {
            val: f64::NAN,
            d_v: f64::NAN,
        };
        return (nan, nan);
    }

    let i_fwd = if is_t == 0.0 {
        Dual::constant(0.0)
    } else {
        (v_junc / n_vt).exp_m1() * is_t
    };

    let i_bv = match params.bv_v {
        None => Dual::constant(0.0),
        Some(bv) => {
            if !bv.is_finite()
                || bv <= 0.0
                || !params.r_bv_ohm.is_finite()
                || params.r_bv_ohm <= 0.0
            {
                let nan = Dual {
                    val: f64::NAN,
                    d_v: f64::NAN,
                };
                return (nan, nan);
            }
            let v_knee = 2.0 * vt;
            let sp0 = Dual::constant(-bv / v_knee).softplus().val;
            let sp = ((-(v_junc + Dual::constant(bv))) / v_knee).softplus();
            (sp - Dual::constant(sp0)) * (-v_knee / params.r_bv_ohm)
        }
    };

    let i_st = i_fwd + i_bv;
    let q_dep = poon_gummel_depletion_charge(
        v_junc,
        params.cj0_f,
        params.vj_v,
        params.m_grading,
        params.fc_coeff,
    );
    let q_total = i_fwd * params.tt_s + q_dep;
    (i_st, q_total)
}

/// Normalized LED luminous emission intensity (`SPEC.md` §3.C.1).
#[inline]
pub fn led_emission_intensity(i_led_a: f64, i_nom_a: f64) -> f32 {
    if !i_led_a.is_finite() || !i_nom_a.is_finite() || i_nom_a <= 0.0 {
        return 0.0;
    }
    ((i_led_a.max(0.0) / i_nom_a).powf(0.75).clamp(0.0, 1.5)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poon_gummel_c2_continuity_and_zero_cj0() {
        let cj0 = 50.0e-12;
        let vj = 0.75;
        let m = 0.333;
        let fc = 0.5;
        let v_th = fc * vj;

        // Zero capacitance returns exact zero.
        assert_eq!(
            poon_gummel_depletion_charge_and_cap(0.4, 0.0, vj, m, fc),
            (0.0, 0.0)
        );
        let zero_d = poon_gummel_depletion_charge(Dual::variable(0.4), 0.0, vj, m, fc);
        assert_eq!(zero_d.val, 0.0);
        assert_eq!(zero_d.d_v, 0.0);

        // Bit-exact zero charge at zero bias.
        let (q0, c0) = poon_gummel_depletion_charge_and_cap(0.0, cj0, vj, m, fc);
        assert_eq!(q0, 0.0);
        assert_eq!(c0, cj0);

        // Small-signal accuracy near 0 V without catastrophic cancellation.
        let v_tiny = 1e-15;
        let (q_tiny, _) = poon_gummel_depletion_charge_and_cap(v_tiny, cj0, vj, m, fc);
        let rel_tiny = (q_tiny - cj0 * v_tiny).abs() / (cj0 * v_tiny);
        assert!(
            rel_tiny <= 1e-14,
            "small-signal cancellation: rel={rel_tiny}"
        );

        // Exact 0-ULP continuity at V_th (Region 1 value vs Region 2 limit).
        let (q_at, c_at) = poon_gummel_depletion_charge_and_cap(v_th, cj0, vj, m, fc);
        let ln_th = (-fc).ln_1p();
        let one_minus_m = 1.0 - m;
        let q_r2_limit = -(cj0 * vj / one_minus_m) * (one_minus_m * ln_th).exp_m1();
        let c_r2_limit = cj0 * (-m * ln_th).exp();
        assert_eq!(q_at.to_bits(), q_r2_limit.to_bits());
        assert_eq!(c_at.to_bits(), c_r2_limit.to_bits());

        // C^2 continuity across V_th via one-sided finite differences of C(V).
        let eps = 1e-7;
        let (_, c_left) = poon_gummel_depletion_charge_and_cap(v_th - eps, cj0, vj, m, fc);
        let (_, c_right) = poon_gummel_depletion_charge_and_cap(v_th + eps, cj0, vj, m, fc);
        let cp_left = (c_at - c_left) / eps;
        let cp_right = (c_right - c_at) / eps;
        let cp_rel = (cp_left - cp_right).abs() / cp_right.abs();
        assert!(cp_rel <= 1e-6, "C' discontinuity across V_th: rel={cp_rel}");

        // Dual wrapper matches scalar kernel and preserves zero derivative guard.
        let qd = poon_gummel_depletion_charge(Dual::variable(0.25), cj0, vj, m, fc);
        let (qs, cs) = poon_gummel_depletion_charge_and_cap(0.25, cj0, vj, m, fc);
        assert_eq!(qd.val, qs);
        assert_eq!(qd.d_v, cs);
    }

    #[test]
    fn diode_autodiff_matches_central_differences_and_zero_bias_exact() {
        // Validation runs before temp_k == T_NOM_K fast path.
        assert!(
            scale_saturation_current(1e-14, T_NOM_K, f64::NAN, SI_BANDGAP_EV, DEFAULT_XTI).is_nan()
        );
        assert!(scale_saturation_current(1e-14, T_NOM_K, 1.0, f64::NAN, DEFAULT_XTI).is_nan());
        assert!(
            scale_saturation_current(-1e-14, T_NOM_K, 1.0, SI_BANDGAP_EV, DEFAULT_XTI).is_nan()
        );
        assert_eq!(
            scale_saturation_current(0.0, T_NOM_K, 1.0, SI_BANDGAP_EV, DEFAULT_XTI),
            0.0
        );
        assert_eq!(
            scale_saturation_current(0.0, 350.0, 1.0, SI_BANDGAP_EV, DEFAULT_XTI),
            0.0
        );

        // Bit-exact zero bias current and charge even for low-voltage 2.4 V Zener.
        let z24 = DiodeModelParams::zener(2.4);
        let (i0, q0) = eval_diode_intrinsic(&z24, T_NOM_K, Dual::variable(0.0));
        assert_eq!(i0.val, 0.0);
        assert_eq!(q0.val, 0.0);

        // I_BV must be excluded from diffusion charge in deep reverse breakdown.
        let (i_rev, q_rev) = eval_diode_intrinsic(&z24, T_NOM_K, Dual::variable(-3.0));
        assert!(i_rev.val < -0.05);
        let (q_dep_rev, _) = poon_gummel_depletion_charge_and_cap(
            -3.0,
            z24.cj0_f,
            z24.vj_v,
            z24.m_grading,
            z24.fc_coeff,
        );
        // Only negligible (-I_S * tt_s) differs from pure depletion charge.
        assert!((q_rev.val - q_dep_rev).abs() <= 1e-20);

        // Central finite-difference check across all regimes.
        let h = 1e-6;
        for &v in &[-3.2_f64, -2.4, -0.5, 0.0, 0.35, 0.65] {
            let (i_d, q_d) = eval_diode_intrinsic(&z24, T_NOM_K, Dual::variable(v));
            let (i_p, q_p) = eval_diode_intrinsic(&z24, T_NOM_K, Dual::constant(v + h));
            let (i_m, q_m) = eval_diode_intrinsic(&z24, T_NOM_K, Dual::constant(v - h));
            let di_fd = (i_p.val - i_m.val) / (2.0 * h);
            let dq_fd = (q_p.val - q_m.val) / (2.0 * h);
            let i_tol = 1e-6 * i_d.d_v.abs().max(di_fd.abs()).max(1e-12);
            let q_tol = 1e-6 * q_d.d_v.abs().max(dq_fd.abs()).max(1e-15);
            assert!(
                (i_d.d_v - di_fd).abs() <= i_tol,
                "v={v}: dI/dV mismatch {} vs {di_fd}",
                i_d.d_v
            );
            assert!(
                (q_d.d_v - dq_fd).abs() <= q_tol,
                "v={v}: dQ/dV mismatch {} vs {dq_fd}",
                q_d.d_v
            );
        }
    }

    #[test]
    fn pnjlim_bidirectional_forward_zero_ref_and_breakdown() {
        let vt = VT_NOM;
        let n_vt = 1.0 * vt;
        let is_t = 1e-14;
        let v_crit = junction_vcrit(n_vt, is_t);

        // Pure depletion capacitance (is_t == 0) returns +inf and never clamps forward.
        let v_crit_inf = junction_vcrit(n_vt, 0.0);
        assert_eq!(v_crit_inf, f64::INFINITY);
        let no_fwd = pnjlim_bidirectional(5.0, -5.0, n_vt, v_crit_inf, None, 2.0 * vt);
        assert!(!no_fwd.clamped);
        assert_eq!(no_fwd.v_lim, 5.0);

        // Forward branch with v_ref <= 0 jumps logarithmically instead of crawling.
        let r_zero_ref = pnjlim_bidirectional(5.0, -5.0, n_vt, v_crit, Some(100.0), 2.0 * vt);
        assert!(r_zero_ref.clamped);
        let expected_jump = n_vt * (5.0 / n_vt).ln();
        assert!((r_zero_ref.v_lim - expected_jump).abs() <= 1e-14);
        assert!((r_zero_ref.abs_delta - (5.0 - expected_jump).abs()).abs() <= 1e-14);

        // Forward branch with v_ref > 0 and a > 0.
        let r_pos_a = pnjlim_bidirectional(1.0, 0.7, n_vt, v_crit, None, 2.0 * vt);
        assert!(r_pos_a.clamped);
        let expected_pos = 0.7 + n_vt * (1.0 + (1.0 - 0.7) / n_vt).ln();
        assert!((r_pos_a.v_lim - expected_pos).abs() <= 1e-14);

        // Forward branch with v_ref > 0 and a <= 0 falls back to v_crit.
        let r_neg_a = pnjlim_bidirectional(0.8, 1.5, n_vt, v_crit, None, 2.0 * vt);
        assert!(r_neg_a.clamped);
        assert_eq!(r_neg_a.v_lim, v_crit);

        // Reverse breakdown branch clamps smoothly past -BV.
        let v_knee = 2.0 * vt;
        let r_bv = pnjlim_bidirectional(-8.0, 0.0, n_vt, v_crit, Some(5.1), v_knee);
        assert!(r_bv.clamped);
        let u = -(-8.0 + 5.1);
        let expected_bv = -5.1 - v_knee * (u / v_knee).ln_1p();
        assert!((r_bv.v_lim - expected_bv).abs() <= 1e-14);

        // Unclamped small step passes through identically.
        let r_pass = pnjlim_bidirectional(0.71, 0.70, n_vt, v_crit, Some(5.1), v_knee);
        assert!(!r_pass.clamped);
        assert_eq!(r_pass.v_lim, 0.71);
        assert_eq!(r_pass.abs_delta, 0.0);
    }
}
