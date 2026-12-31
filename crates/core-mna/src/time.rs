//! Femtosecond master clock, step-limit constants, and precision-safe
//! relative-time helpers.
//!
//! Absolute simulation time is always `u128` femtoseconds. `f64` is used
//! only for local step sizes and relative offsets within one step: since
//! `2^53` fs is only about 9.007 s, converting an absolute `t_fs` directly
//! to `f64` would lose 1-fs resolution after roughly nine seconds.

use std::f64::consts::PI;

/// Femtoseconds per second.
pub const FS_PER_SEC: u128 = 1_000_000_000_000_000;

/// Minimum timestep: 10 ps.
pub const DT_MIN_FS: u64 = 10_000;

/// Maximum timestep: 1 ms.
pub const DT_MAX_FS: u64 = 1_000_000_000_000;

/// Relative tolerance for LTE and Newton convergence.
pub const RELTOL: f64 = 1e-3;

/// Absolute node-potential tolerance and `pnjlim` delta limit (V).
pub const VNTOL: f64 = 1e-6;

/// Absolute KCL current residual tolerance (A).
pub const ABSTOL_I: f64 = 1e-11;

/// Rate tolerance for capacitive charge branches (A).
pub const ABSTOL_RATE_Q: f64 = 1e-10;

/// Absolute capacitive charge floor in LTE (C).
pub const CHGTOL: f64 = 1e-14;

/// Rate tolerance for inductor flux branches (V).
pub const ABSTOL_RATE_PHI: f64 = 1e-5;

/// Rate tolerance for DC motor angular momentum (N*m).
pub const ABSTOL_RATE_LMECH: f64 = 1e-6;

/// Absolute angular-velocity tolerance for the `MechanicalOmega` Newton row
/// (rad/s).
pub const OMEGA_ABSTOL: f64 = 1e-6;

/// 3-point TR-BDF2 quadrature weight at `t_n` (`SPEC.md` §2.C).
#[allow(clippy::excessive_precision)]
pub const QUAD_W0: f64 = 0.21548220313557540;

/// 3-point TR-BDF2 quadrature weight at `t_{n+gamma}` (`SPEC.md` §2.C).
#[allow(clippy::excessive_precision)]
pub const QUAD_W_GAMMA: f64 = 0.68688672392660710;

/// 3-point TR-BDF2 quadrature weight at `t_{n+1}` (`SPEC.md` §2.C).
#[allow(clippy::excessive_precision)]
pub const QUAD_W1: f64 = 0.09763107293781750;

/// Default mechanical switch contact micro-ramp duration: 5 us.
pub const DEFAULT_SWITCH_RAMP_FS: u64 = 5_000_000_000;

/// TR-BDF2 stage split `gamma = 2 - sqrt(2)`.
#[allow(clippy::excessive_precision)]
pub const TR_BDF2_GAMMA: f64 = 0.58578643762690495120_f64;

/// TR-BDF2 Jacobian scale `2 + sqrt(2)`, equal to `2 / gamma`.
#[allow(clippy::excessive_precision)]
pub const TR_BDF2_JACOBIAN_SCALE: f64 = 3.41421356237309504880_f64;

/// TR-BDF2 Stage-2 BDF2 coefficient `c1 = (2 - gamma) / (1 - gamma) = 2 + sqrt(2)`.
pub const TR_BDF2_C1: f64 = TR_BDF2_JACOBIAN_SCALE;

/// TR-BDF2 Stage-2 BDF2 coefficient `c0 = (1 - gamma) / gamma = sqrt(2) / 2`.
pub const TR_BDF2_C0: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// TR-BDF2 Stage-2 BDF2 coefficient `c_gamma = -1 / (gamma * (1 - gamma)) = -(c1 + c0)`.
pub const TR_BDF2_C_GAMMA: f64 = -(TR_BDF2_C1 + TR_BDF2_C0);

/// Default Cold-Start raised-cosine supply ramp duration: 20 us.
pub const DEFAULT_STARTUP_RAMP_FS: u64 = 20_000_000_000;

/// Default single BDF-1 refresh micro-step cap: 0.1 us.
pub const DEFAULT_BDF1_REFRESH_DT_FS: u64 = 100_000_000;

/// Default baseline node-to-local-ground shunt capacitance: 0.5 pF.
pub const DEFAULT_CSHUNT_F: f64 = 0.5e-12;

/// Nominal regularization conductance placed across two-terminal device branches (S).
pub const NOMINAL_BRANCH_GMIN: f64 = 1e-12;

/// Diagonal regularization conductance placed only on explicitly floating single pins (S).
pub const FLOAT_PIN_GMIN: f64 = 1e-12;

/// Monotonic `u128` femtosecond master clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FemtoClock {
    t_fs: u128,
}

impl FemtoClock {
    /// Create a clock at `t = 0`.
    pub const fn new() -> Self {
        Self { t_fs: 0 }
    }

    /// Reset the clock to `t = 0`.
    pub fn reset(&mut self) {
        self.t_fs = 0;
    }

    /// Current absolute time in femtoseconds.
    pub fn now_fs(&self) -> u128 {
        self.t_fs
    }

    /// Advance by `dt_fs` femtoseconds (saturating) and return the new time.
    pub fn advance(&mut self, dt_fs: u64) -> u128 {
        self.t_fs = self.t_fs.saturating_add(u128::from(dt_fs));
        self.t_fs
    }

    /// Integer elapsed femtoseconds since `t_ref_fs` (0 if `t_ref_fs` is
    /// in the future relative to the clock).
    pub fn elapsed_fs_since(&self, t_ref_fs: u128) -> u128 {
        self.t_fs.saturating_sub(t_ref_fs)
    }

    /// Precision-safe relative offset in seconds: `(t_now_fs - t_ref_fs)`
    /// plus an `f64` sub-step offset in femtoseconds.
    ///
    /// The integer delta is formed first and decomposed into whole seconds
    /// and a sub-second remainder; only those bounded parts are converted
    /// to `f64`. The remainder and the sub-step offset are combined before
    /// a single division by `FS_PER_SEC`.
    pub fn relative_offset_sec(t_now_fs: u128, t_ref_fs: u128, substep_offset_fs: f64) -> f64 {
        if t_now_fs >= t_ref_fs {
            let delta = t_now_fs - t_ref_fs;
            let sec = delta / FS_PER_SEC;
            let rem = delta % FS_PER_SEC;
            sec as f64 + ((rem as f64) + substep_offset_fs) / (FS_PER_SEC as f64)
        } else {
            let delta = t_ref_fs - t_now_fs;
            let sec = delta / FS_PER_SEC;
            let rem = delta % FS_PER_SEC;
            -((sec as f64) + ((rem as f64) - substep_offset_fs) / (FS_PER_SEC as f64))
        }
    }

    /// Stage-1 offset `gamma * dt_fs` in femtoseconds, as an `f64`
    /// sub-step offset relative to an integer anchor.
    pub fn stage1_offset_fs(dt_fs: u64) -> f64 {
        TR_BDF2_GAMMA * dt_fs as f64
    }
}

/// Convert a step size in seconds to femtoseconds, clamped to
/// `[DT_MIN_FS, DT_MAX_FS]`. Panic-free: `NaN` or `<= 0.0` yields
/// `DT_MIN_FS`, `+inf` yields `DT_MAX_FS`.
pub fn dt_sec_to_fs_clamped(dt_sec: f64) -> u64 {
    if dt_sec.is_nan() || dt_sec <= 0.0 {
        return DT_MIN_FS;
    }
    if dt_sec.is_infinite() {
        return DT_MAX_FS;
    }
    // Clamp before multiplying so huge finite inputs cannot overflow the
    // scaled value; rounding (not truncation) keeps the round trip with
    // `dt_fs_to_sec` exact across [DT_MIN_FS, DT_MAX_FS].
    let upper_sec = DT_MAX_FS as f64 / FS_PER_SEC as f64;
    let scaled = dt_sec.min(upper_sec) * FS_PER_SEC as f64;
    (scaled.round() as u64).clamp(DT_MIN_FS, DT_MAX_FS)
}

/// Convert a local step size in femtoseconds to seconds. Only call this
/// with local step sizes, never with absolute times.
pub fn dt_fs_to_sec(dt_fs: u64) -> f64 {
    dt_fs as f64 / FS_PER_SEC as f64
}

/// `C^1` raised-cosine profile `s(xi) = 1/2 (1 - cos(pi * xi))` with
/// `xi = clamp(elapsed / duration_fs, 0, 1)`, where elapsed is the
/// integer delta `t_base_fs - t_start_fs` plus an `f64` sub-step offset
/// in femtoseconds.
///
/// Clearly out-of-window integer deltas are resolved in pure integer
/// math before any `f64` conversion, and non-finite sub-step offsets are
/// guarded so the result is always finite.
pub fn raised_cosine(
    t_base_fs: u128,
    substep_offset_fs: f64,
    t_start_fs: u128,
    duration_fs: u64,
) -> f64 {
    if !substep_offset_fs.is_finite() {
        if substep_offset_fs.is_nan() {
            return 0.0;
        }
        return if substep_offset_fs > 0.0 { 1.0 } else { 0.0 };
    }
    if t_base_fs > t_start_fs {
        if t_base_fs - t_start_fs > u128::from(duration_fs) && substep_offset_fs >= 0.0 {
            return 1.0;
        }
    } else if t_base_fs < t_start_fs && substep_offset_fs <= 0.0 {
        return 0.0;
    }
    // Remaining deltas are bounded by the ramp duration plus one step in
    // all call sites, so converting the integer difference is safe.
    let elapsed = if t_base_fs >= t_start_fs {
        (t_base_fs - t_start_fs) as f64 + substep_offset_fs
    } else {
        substep_offset_fs - (t_start_fs - t_base_fs) as f64
    };
    if duration_fs == 0 {
        return if elapsed >= 0.0 { 1.0 } else { 0.0 };
    }
    let xi = (elapsed / duration_fs as f64).clamp(0.0, 1.0);
    0.5 * (1.0 - (PI * xi).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_spec() {
        assert_eq!(FS_PER_SEC, 1_000_000_000_000_000);
        assert_eq!(DT_MIN_FS, 10_000);
        assert_eq!(DT_MAX_FS, 1_000_000_000_000);
        assert_eq!(RELTOL, 1e-3);
        assert_eq!(VNTOL, 1e-6);
        assert_eq!(ABSTOL_I, 1e-11);
        assert_eq!(ABSTOL_RATE_Q, 1e-10);
        assert_eq!(CHGTOL, 1e-14);
        assert_eq!(ABSTOL_RATE_PHI, 1e-5);
        assert_eq!(ABSTOL_RATE_LMECH, 1e-6);
    }

    #[test]
    fn tr_bdf2_constants_are_full_precision() {
        assert!(
            (2.0 / TR_BDF2_GAMMA - TR_BDF2_JACOBIAN_SCALE).abs() <= f64::EPSILON,
            "2/gamma must match the Jacobian scale to one ulp"
        );
        assert!((TR_BDF2_GAMMA - (2.0 - std::f64::consts::SQRT_2)).abs() <= f64::EPSILON);
        assert!((TR_BDF2_JACOBIAN_SCALE - (2.0 + std::f64::consts::SQRT_2)).abs() <= f64::EPSILON);
        assert_eq!(TR_BDF2_C1, TR_BDF2_JACOBIAN_SCALE);
        let expected_c0 = (1.0 - TR_BDF2_GAMMA) / TR_BDF2_GAMMA;
        assert!((TR_BDF2_C0 - expected_c0).abs() <= 4.0 * f64::EPSILON);
        let expected_c_gamma = -1.0 / (TR_BDF2_GAMMA * (1.0 - TR_BDF2_GAMMA));
        assert!((TR_BDF2_C_GAMMA - expected_c_gamma).abs() <= 4.0 * f64::EPSILON);
        assert!((TR_BDF2_C1 + TR_BDF2_C_GAMMA + TR_BDF2_C0).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(DEFAULT_STARTUP_RAMP_FS, 20_000_000_000);
        assert_eq!(DEFAULT_BDF1_REFRESH_DT_FS, 100_000_000);
        assert_eq!(DEFAULT_CSHUNT_F, 0.5e-12);
        assert_eq!(NOMINAL_BRANCH_GMIN, 1e-12);
        assert_eq!(FLOAT_PIN_GMIN, 1e-12);
    }

    #[test]
    fn clock_advance_reset_and_elapsed() {
        let mut clock = FemtoClock::new();
        assert_eq!(clock.now_fs(), 0);
        assert_eq!(clock.advance(10_000), 10_000);
        assert_eq!(clock.advance(DT_MAX_FS), 1_000_000_010_000);
        assert_eq!(clock.elapsed_fs_since(10_000), 1_000_000_000_000);
        assert_eq!(clock.elapsed_fs_since(u128::MAX), 0);
        clock.reset();
        assert_eq!(clock.now_fs(), 0);
    }

    #[test]
    fn clock_precision_above_1e18_fs() {
        // 1,000,000 steps of 1 ms reach exactly 10^18 fs (1,000 s).
        let mut clock = FemtoClock::new();
        for _ in 0..1_000_000 {
            clock.advance(DT_MAX_FS);
        }
        assert_eq!(clock.now_fs(), 1_000_000_000_000_000_000);
        clock.advance(12_345);
        assert_eq!(clock.elapsed_fs_since(1_000_000_000_000_000_000), 12_345);
        // Relative offsets stay exact at this magnitude because only the
        // integer delta is converted.
        let rel = FemtoClock::relative_offset_sec(
            1_000_000_000_000_012_345,
            1_000_000_000_000_000_000,
            0.0,
        );
        assert!((rel - 12_345.0 / 1e15).abs() <= 1e-24);
        let rel_sub = FemtoClock::relative_offset_sec(
            1_000_000_000_000_000_000,
            1_000_000_000_000_000_000,
            12_345.5,
        );
        assert!((rel_sub - 12_345.5 / 1e15).abs() <= 1e-24);
        let rel_neg = FemtoClock::relative_offset_sec(
            1_000_000_000_000_000_000,
            1_000_000_000_000_012_345,
            0.0,
        );
        assert!((rel_neg + 12_345.0 / 1e15).abs() <= 1e-24);
        // Raised cosine anchored at 10^18 fs behaves like a small-time one.
        let v = raised_cosine(
            1_000_000_000_000_000_000,
            5_000.0,
            1_000_000_000_000_000_000,
            10_000,
        );
        assert!((v - 0.5).abs() <= 1e-15);
    }

    #[test]
    fn relative_offset_sec_handles_substep_sign() {
        // Sub-step offset crossing the reference in the negative direction.
        let rel = FemtoClock::relative_offset_sec(1_000, 5_000, 6_000.0);
        assert!((rel - 2_000.0 / 1e15).abs() <= 1e-24);
        let rel = FemtoClock::relative_offset_sec(5_000, 1_000, -1_000.0);
        assert!((rel - 3_000.0 / 1e15).abs() <= 1e-24);
    }

    #[test]
    fn dt_sec_to_fs_clamped_edge_cases() {
        assert_eq!(dt_sec_to_fs_clamped(f64::NAN), DT_MIN_FS);
        assert_eq!(dt_sec_to_fs_clamped(-1.0), DT_MIN_FS);
        assert_eq!(dt_sec_to_fs_clamped(0.0), DT_MIN_FS);
        assert_eq!(dt_sec_to_fs_clamped(f64::NEG_INFINITY), DT_MIN_FS);
        assert_eq!(dt_sec_to_fs_clamped(f64::INFINITY), DT_MAX_FS);
        assert_eq!(dt_sec_to_fs_clamped(1e-12), DT_MIN_FS); // 1,000 fs -> floored
        assert_eq!(dt_sec_to_fs_clamped(1e-11), 10_000);
        assert_eq!(dt_sec_to_fs_clamped(1e-9), 1_000_000);
        assert_eq!(dt_sec_to_fs_clamped(5e-4), 500_000_000_000);
        assert_eq!(dt_sec_to_fs_clamped(1e-3), DT_MAX_FS);
        assert_eq!(dt_sec_to_fs_clamped(1.0), DT_MAX_FS);
        assert_eq!(dt_sec_to_fs_clamped(1e300), DT_MAX_FS);
    }

    #[test]
    fn dt_fs_to_sec_values() {
        assert_eq!(dt_fs_to_sec(0), 0.0);
        assert!((dt_fs_to_sec(10_000) - 1e-11).abs() <= 1e-27);
        assert!((dt_fs_to_sec(DT_MAX_FS) - 1e-3).abs() <= 1e-19);
    }

    #[test]
    fn dt_sec_fs_roundtrip_exact() {
        // Representative integers across the full range, including both
        // endpoints, powers of ten, and off-by-one neighbours.
        let mut samples: Vec<u64> = vec![
            DT_MIN_FS,
            DT_MIN_FS + 1,
            10_001,
            10_123,
            99_999,
            100_000,
            999_999,
            1_000_000,
            12_345_678,
            100_000_000,
            999_999_999,
            1_000_000_000,
            123_456_789_012,
            500_000_000_000,
            999_999_999_999,
            DT_MAX_FS - 1,
            DT_MAX_FS,
        ];
        // Deterministic stride sweep across the range.
        let mut v = DT_MIN_FS;
        while v < DT_MAX_FS {
            samples.push(v);
            v = v.saturating_add(9_876_543_210).min(DT_MAX_FS);
        }
        for dt in samples {
            assert_eq!(
                dt_sec_to_fs_clamped(dt_fs_to_sec(dt)),
                dt,
                "round trip failed for {dt}"
            );
        }
    }

    #[test]
    fn raised_cosine_endpoints_and_midpoint() {
        assert_eq!(raised_cosine(0, 0.0, 0, 10_000), 0.0);
        assert!((raised_cosine(5_000, 0.0, 0, 10_000) - 0.5).abs() <= 1e-15);
        assert!((raised_cosine(10_000, 0.0, 0, 10_000) - 1.0).abs() <= 1e-15);
        assert_eq!(raised_cosine(20_000, 0.0, 0, 10_000), 1.0);
        assert_eq!(raised_cosine(0, 0.0, 10_000, 10_000), 0.0);
    }

    #[test]
    fn raised_cosine_gamma_substep() {
        // Stage-1 point t_n + gamma*dt on a ramp of duration dt.
        let dt: u64 = 100_000;
        let v = raised_cosine(0, FemtoClock::stage1_offset_fs(dt), 0, dt);
        let expected = 0.5 * (1.0 - (PI * TR_BDF2_GAMMA).cos());
        assert!((v - expected).abs() <= 1e-15);
    }

    #[test]
    fn raised_cosine_zero_duration_and_non_finite() {
        assert_eq!(raised_cosine(10_000, 0.0, 10_000, 0), 1.0);
        assert_eq!(raised_cosine(0, 0.0, 10_000, 0), 0.0);
        assert_eq!(raised_cosine(0, f64::NAN, 0, 10_000), 0.0);
        assert_eq!(raised_cosine(0, f64::INFINITY, 0, 10_000), 1.0);
        assert_eq!(raised_cosine(0, f64::NEG_INFINITY, 0, 10_000), 0.0);
        // Out-of-window integer fast paths.
        assert_eq!(raised_cosine(50_000, 0.0, 0, 10_000), 1.0);
        assert_eq!(raised_cosine(0, -1.0, 10_000, 10_000), 0.0);
        // Negative sub-step can pull an integer-past point back in window.
        let v = raised_cosine(15_000, -10_000.0, 0, 10_000);
        assert!((v - 0.5).abs() <= 1e-15);
    }
}
