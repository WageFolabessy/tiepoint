//! Stack auto-differentiation types.
//!
//! `Dual` carries one partial derivative (16 bytes) and `Dual2` carries
//! two (24 bytes). Device equations are written once over these types so
//! function values and Jacobian entries match to machine precision. No
//! non-smooth `abs`/`min`/`max` operations are provided, preserving `C^1`
//! device purity by construction.

/// Single-direction stack auto-diff value (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dual {
    pub val: f64,
    pub d_v: f64,
}

const _: () = assert!(std::mem::size_of::<Dual>() == 16);
const _: () = assert!(std::mem::align_of::<Dual>() == 8);

/// Two-direction stack auto-diff value (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dual2 {
    pub val: f64,
    pub d_v1: f64,
    pub d_v2: f64,
}

const _: () = assert!(std::mem::size_of::<Dual2>() == 24);
const _: () = assert!(std::mem::align_of::<Dual2>() == 8);

/// Chain-rule product that preserves structural zero derivatives: a
/// derivative that is exactly `0.0` stays `0.0` even when the slope is
/// infinite (e.g. `exp(1000.0)` or `sqrt(0.0)`), instead of becoming
/// `NaN` via `inf * 0.0`. Genuine `NaN` slopes still propagate.
#[inline]
pub(crate) fn chain_deriv(slope: f64, d: f64) -> f64 {
    if d == 0.0 && !slope.is_nan() {
        0.0
    } else {
        slope * d
    }
}

/// Overflow-safe logistic sigmoid `1 / (1 + e^-x)`.
#[inline]
fn logistic_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Dual {
    /// Constant value with zero derivative.
    pub fn constant(val: f64) -> Self {
        Self { val, d_v: 0.0 }
    }

    /// Independent variable with derivative 1.
    pub fn variable(val: f64) -> Self {
        Self { val, d_v: 1.0 }
    }

    pub fn exp(self) -> Self {
        let e = self.val.exp();
        Self {
            val: e,
            d_v: chain_deriv(e, self.d_v),
        }
    }

    pub fn exp_m1(self) -> Self {
        Self {
            val: self.val.exp_m1(),
            d_v: chain_deriv(self.val.exp(), self.d_v),
        }
    }

    pub fn ln(self) -> Self {
        Self {
            val: self.val.ln(),
            d_v: chain_deriv(1.0 / self.val, self.d_v),
        }
    }

    pub fn ln_1p(self) -> Self {
        Self {
            val: self.val.ln_1p(),
            d_v: chain_deriv(1.0 / (1.0 + self.val), self.d_v),
        }
    }

    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        Self {
            val: s,
            d_v: chain_deriv(0.5 / s, self.d_v),
        }
    }

    pub fn recip(self) -> Self {
        let q = 1.0 / self.val;
        Self {
            val: q,
            d_v: chain_deriv(-(q * q), self.d_v),
        }
    }

    pub fn powf(self, n: f64) -> Self {
        if n == 0.0 {
            return Self { val: 1.0, d_v: 0.0 };
        }
        if n == 1.0 {
            return self;
        }
        Self {
            val: self.val.powf(n),
            d_v: chain_deriv(n * self.val.powf(n - 1.0), self.d_v),
        }
    }

    /// `C^infty` softplus: `max(x, 0) + ln(1 + e^-|x|)`, differentiated
    /// analytically via the logistic sigmoid.
    pub fn softplus(self) -> Self {
        let primal = self.val.max(0.0) + (-self.val.abs()).exp().ln_1p();
        Self {
            val: primal,
            d_v: chain_deriv(logistic_sigmoid(self.val), self.d_v),
        }
    }
}

impl Dual2 {
    /// Constant value with zero derivatives.
    pub fn constant(val: f64) -> Self {
        Self {
            val,
            d_v1: 0.0,
            d_v2: 0.0,
        }
    }

    /// Independent variable in direction 1.
    pub fn var1(val: f64) -> Self {
        Self {
            val,
            d_v1: 1.0,
            d_v2: 0.0,
        }
    }

    /// Independent variable in direction 2.
    pub fn var2(val: f64) -> Self {
        Self {
            val,
            d_v1: 0.0,
            d_v2: 1.0,
        }
    }

    /// Lift a one-variable `Dual` onto direction 1.
    pub fn from_var1(d: Dual) -> Self {
        Self {
            val: d.val,
            d_v1: d.d_v,
            d_v2: 0.0,
        }
    }

    /// Lift a one-variable `Dual` onto direction 2.
    pub fn from_var2(d: Dual) -> Self {
        Self {
            val: d.val,
            d_v1: 0.0,
            d_v2: d.d_v,
        }
    }

    pub fn exp(self) -> Self {
        let e = self.val.exp();
        Self {
            val: e,
            d_v1: chain_deriv(e, self.d_v1),
            d_v2: chain_deriv(e, self.d_v2),
        }
    }

    pub fn exp_m1(self) -> Self {
        let slope = self.val.exp();
        Self {
            val: self.val.exp_m1(),
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    pub fn ln(self) -> Self {
        let slope = 1.0 / self.val;
        Self {
            val: self.val.ln(),
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    pub fn ln_1p(self) -> Self {
        let slope = 1.0 / (1.0 + self.val);
        Self {
            val: self.val.ln_1p(),
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let slope = 0.5 / s;
        Self {
            val: s,
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    pub fn recip(self) -> Self {
        let q = 1.0 / self.val;
        let slope = -(q * q);
        Self {
            val: q,
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    pub fn powf(self, n: f64) -> Self {
        if n == 0.0 {
            return Self {
                val: 1.0,
                d_v1: 0.0,
                d_v2: 0.0,
            };
        }
        if n == 1.0 {
            return self;
        }
        let slope = n * self.val.powf(n - 1.0);
        Self {
            val: self.val.powf(n),
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }

    /// `C^infty` softplus, differentiated analytically per direction.
    pub fn softplus(self) -> Self {
        let primal = self.val.max(0.0) + (-self.val.abs()).exp().ln_1p();
        let slope = logistic_sigmoid(self.val);
        Self {
            val: primal,
            d_v1: chain_deriv(slope, self.d_v1),
            d_v2: chain_deriv(slope, self.d_v2),
        }
    }
}

// ---------------------------------------------------------------------------
// Dual operators
// ---------------------------------------------------------------------------

impl std::ops::Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d_v: -self.d_v,
        }
    }
}

impl std::ops::Add for Dual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d_v: self.d_v + rhs.d_v,
        }
    }
}

impl std::ops::Add<f64> for Dual {
    type Output = Self;
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            d_v: self.d_v,
        }
    }
}

impl std::ops::Add<Dual> for f64 {
    type Output = Dual;
    fn add(self, rhs: Dual) -> Dual {
        Dual {
            val: self + rhs.val,
            d_v: rhs.d_v,
        }
    }
}

impl std::ops::Sub for Dual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d_v: self.d_v - rhs.d_v,
        }
    }
}

impl std::ops::Sub<f64> for Dual {
    type Output = Self;
    fn sub(self, rhs: f64) -> Self {
        Self {
            val: self.val - rhs,
            d_v: self.d_v,
        }
    }
}

impl std::ops::Sub<Dual> for f64 {
    type Output = Dual;
    fn sub(self, rhs: Dual) -> Dual {
        Dual {
            val: self - rhs.val,
            d_v: -rhs.d_v,
        }
    }
}

impl std::ops::Mul for Dual {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d_v: self.d_v * rhs.val + self.val * rhs.d_v,
        }
    }
}

impl std::ops::Mul<f64> for Dual {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            val: self.val * rhs,
            d_v: self.d_v * rhs,
        }
    }
}

impl std::ops::Mul<Dual> for f64 {
    type Output = Dual;
    fn mul(self, rhs: Dual) -> Dual {
        Dual {
            val: self * rhs.val,
            d_v: self * rhs.d_v,
        }
    }
}

impl std::ops::Div for Dual {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // Overflow-safe quotient rule: never forms `rhs.val * rhs.val`.
        let q = self.val / rhs.val;
        Self {
            val: q,
            d_v: (self.d_v - q * rhs.d_v) / rhs.val,
        }
    }
}

impl std::ops::Div<f64> for Dual {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self {
            val: self.val / rhs,
            d_v: self.d_v / rhs,
        }
    }
}

impl std::ops::Div<Dual> for f64 {
    type Output = Dual;
    fn div(self, rhs: Dual) -> Dual {
        let q = self / rhs.val;
        Dual {
            val: q,
            d_v: (-q * rhs.d_v) / rhs.val,
        }
    }
}

impl std::ops::AddAssign for Dual {
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        self.d_v += rhs.d_v;
    }
}

impl std::ops::AddAssign<f64> for Dual {
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl std::ops::SubAssign for Dual {
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        self.d_v -= rhs.d_v;
    }
}

impl std::ops::SubAssign<f64> for Dual {
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl std::ops::MulAssign for Dual {
    fn mul_assign(&mut self, rhs: Self) {
        let old_val = self.val;
        self.val *= rhs.val;
        self.d_v = self.d_v * rhs.val + old_val * rhs.d_v;
    }
}

impl std::ops::MulAssign<f64> for Dual {
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        self.d_v *= rhs;
    }
}

impl std::ops::DivAssign for Dual {
    fn div_assign(&mut self, rhs: Self) {
        let q = self.val / rhs.val;
        self.d_v = (self.d_v - q * rhs.d_v) / rhs.val;
        self.val = q;
    }
}

impl std::ops::DivAssign<f64> for Dual {
    fn div_assign(&mut self, rhs: f64) {
        self.val /= rhs;
        self.d_v /= rhs;
    }
}

// ---------------------------------------------------------------------------
// Dual2 operators
// ---------------------------------------------------------------------------

impl std::ops::Neg for Dual2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d_v1: -self.d_v1,
            d_v2: -self.d_v2,
        }
    }
}

impl std::ops::Add for Dual2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d_v1: self.d_v1 + rhs.d_v1,
            d_v2: self.d_v2 + rhs.d_v2,
        }
    }
}

impl std::ops::Add<f64> for Dual2 {
    type Output = Self;
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            d_v1: self.d_v1,
            d_v2: self.d_v2,
        }
    }
}

impl std::ops::Add<Dual2> for f64 {
    type Output = Dual2;
    fn add(self, rhs: Dual2) -> Dual2 {
        Dual2 {
            val: self + rhs.val,
            d_v1: rhs.d_v1,
            d_v2: rhs.d_v2,
        }
    }
}

impl std::ops::Sub for Dual2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d_v1: self.d_v1 - rhs.d_v1,
            d_v2: self.d_v2 - rhs.d_v2,
        }
    }
}

impl std::ops::Sub<f64> for Dual2 {
    type Output = Self;
    fn sub(self, rhs: f64) -> Self {
        Self {
            val: self.val - rhs,
            d_v1: self.d_v1,
            d_v2: self.d_v2,
        }
    }
}

impl std::ops::Sub<Dual2> for f64 {
    type Output = Dual2;
    fn sub(self, rhs: Dual2) -> Dual2 {
        Dual2 {
            val: self - rhs.val,
            d_v1: -rhs.d_v1,
            d_v2: -rhs.d_v2,
        }
    }
}

impl std::ops::Mul for Dual2 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d_v1: self.d_v1 * rhs.val + self.val * rhs.d_v1,
            d_v2: self.d_v2 * rhs.val + self.val * rhs.d_v2,
        }
    }
}

impl std::ops::Mul<f64> for Dual2 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            val: self.val * rhs,
            d_v1: self.d_v1 * rhs,
            d_v2: self.d_v2 * rhs,
        }
    }
}

impl std::ops::Mul<Dual2> for f64 {
    type Output = Dual2;
    fn mul(self, rhs: Dual2) -> Dual2 {
        Dual2 {
            val: self * rhs.val,
            d_v1: self * rhs.d_v1,
            d_v2: self * rhs.d_v2,
        }
    }
}

impl std::ops::Div for Dual2 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let q = self.val / rhs.val;
        Self {
            val: q,
            d_v1: (self.d_v1 - q * rhs.d_v1) / rhs.val,
            d_v2: (self.d_v2 - q * rhs.d_v2) / rhs.val,
        }
    }
}

impl std::ops::Div<f64> for Dual2 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self {
            val: self.val / rhs,
            d_v1: self.d_v1 / rhs,
            d_v2: self.d_v2 / rhs,
        }
    }
}

impl std::ops::Div<Dual2> for f64 {
    type Output = Dual2;
    fn div(self, rhs: Dual2) -> Dual2 {
        let q = self / rhs.val;
        Dual2 {
            val: q,
            d_v1: (-q * rhs.d_v1) / rhs.val,
            d_v2: (-q * rhs.d_v2) / rhs.val,
        }
    }
}

impl std::ops::AddAssign for Dual2 {
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        self.d_v1 += rhs.d_v1;
        self.d_v2 += rhs.d_v2;
    }
}

impl std::ops::AddAssign<f64> for Dual2 {
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl std::ops::SubAssign for Dual2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        self.d_v1 -= rhs.d_v1;
        self.d_v2 -= rhs.d_v2;
    }
}

impl std::ops::SubAssign<f64> for Dual2 {
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl std::ops::MulAssign for Dual2 {
    fn mul_assign(&mut self, rhs: Self) {
        let old_val = self.val;
        self.val *= rhs.val;
        self.d_v1 = self.d_v1 * rhs.val + old_val * rhs.d_v1;
        self.d_v2 = self.d_v2 * rhs.val + old_val * rhs.d_v2;
    }
}

impl std::ops::MulAssign<f64> for Dual2 {
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        self.d_v1 *= rhs;
        self.d_v2 *= rhs;
    }
}

impl std::ops::DivAssign for Dual2 {
    fn div_assign(&mut self, rhs: Self) {
        let q = self.val / rhs.val;
        self.d_v1 = (self.d_v1 - q * rhs.d_v1) / rhs.val;
        self.d_v2 = (self.d_v2 - q * rhs.d_v2) / rhs.val;
        self.val = q;
    }
}

impl std::ops::DivAssign<f64> for Dual2 {
    fn div_assign(&mut self, rhs: f64) {
        self.val /= rhs;
        self.d_v1 /= rhs;
        self.d_v2 /= rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "expected {a} ≈ {b} (tol {tol})");
    }

    #[test]
    fn layout_sizes_and_alignments() {
        assert_eq!(std::mem::size_of::<Dual>(), 16);
        assert_eq!(std::mem::align_of::<Dual>(), 8);
        assert_eq!(std::mem::size_of::<Dual2>(), 24);
        assert_eq!(std::mem::align_of::<Dual2>(), 8);
    }

    #[test]
    fn constructors() {
        let c = Dual::constant(3.0);
        assert_eq!((c.val, c.d_v), (3.0, 0.0));
        let v = Dual::variable(3.0);
        assert_eq!((v.val, v.d_v), (3.0, 1.0));
        let c2 = Dual2::constant(3.0);
        assert_eq!((c2.val, c2.d_v1, c2.d_v2), (3.0, 0.0, 0.0));
        let a = Dual2::var1(3.0);
        assert_eq!((a.val, a.d_v1, a.d_v2), (3.0, 1.0, 0.0));
        let b = Dual2::var2(3.0);
        assert_eq!((b.val, b.d_v1, b.d_v2), (3.0, 0.0, 1.0));
        let lifted1 = Dual2::from_var1(Dual::variable(2.0));
        assert_eq!((lifted1.val, lifted1.d_v1, lifted1.d_v2), (2.0, 1.0, 0.0));
        let lifted2 = Dual2::from_var2(Dual::variable(2.0));
        assert_eq!((lifted2.val, lifted2.d_v1, lifted2.d_v2), (2.0, 0.0, 1.0));
    }

    #[test]
    fn dual_arithmetic_and_mixed_scalar_ops() {
        let x = Dual::variable(3.0);
        let y = Dual::variable(4.0);
        let p = x * y;
        assert_eq!((p.val, p.d_v), (12.0, 7.0));
        let q = x / y;
        assert_eq!(q.val, 0.75);
        approx(q.d_v, (1.0 - 0.75) / 4.0, 1e-15);
        let s = 2.0 + x;
        assert_eq!((s.val, s.d_v), (5.0, 1.0));
        let d = 10.0 - x;
        assert_eq!((d.val, d.d_v), (7.0, -1.0));
        let m = 3.0 * x;
        assert_eq!((m.val, m.d_v), (9.0, 3.0));
        let r = 12.0 / x;
        assert_eq!(r.val, 4.0);
        approx(r.d_v, -4.0 / 3.0, 1e-15);
        let n = -x;
        assert_eq!((n.val, n.d_v), (-3.0, -1.0));
        let mut a = x;
        a += y;
        assert_eq!((a.val, a.d_v), (7.0, 2.0));
        a -= 2.0;
        assert_eq!((a.val, a.d_v), (5.0, 2.0));
        a *= 2.0;
        assert_eq!((a.val, a.d_v), (10.0, 4.0));
        a /= y;
        assert_eq!(a.val, 2.5);
        approx(a.d_v, (4.0 - 2.5) / 4.0, 1e-15);
    }

    #[test]
    fn dual2_arithmetic_and_mixed_scalar_ops() {
        let x = Dual2::var1(3.0);
        let y = Dual2::var2(4.0);
        let p = x * y;
        assert_eq!((p.val, p.d_v1, p.d_v2), (12.0, 4.0, 3.0));
        let q = x / y;
        assert_eq!(q.val, 0.75);
        approx(q.d_v1, 0.25, 1e-15);
        approx(q.d_v2, -0.1875, 1e-15);
        let s = 2.0 + x;
        assert_eq!((s.val, s.d_v1, s.d_v2), (5.0, 1.0, 0.0));
        let d = 10.0 - y;
        assert_eq!((d.val, d.d_v1, d.d_v2), (6.0, 0.0, -1.0));
        let mut a = x;
        a += 1.0;
        a *= y;
        assert_eq!((a.val, a.d_v1, a.d_v2), (16.0, 4.0, 4.0));
        a /= 2.0;
        assert_eq!((a.val, a.d_v1, a.d_v2), (8.0, 2.0, 2.0));
    }

    #[test]
    fn div_is_overflow_safe_at_1e200() {
        let u = Dual {
            val: 2e200,
            d_v: 3.0,
        };
        let v = Dual {
            val: 1e200,
            d_v: 1.0,
        };
        let q = u / v;
        assert_eq!(q.val, 2.0);
        assert!(q.d_v.is_finite());
        approx(q.d_v, 1e-200, 1e-215);
        let u2 = Dual2 {
            val: 2e200,
            d_v1: 3.0,
            d_v2: 5.0,
        };
        let v2 = Dual2 {
            val: 1e200,
            d_v1: 1.0,
            d_v2: 2.0,
        };
        let q2 = u2 / v2;
        assert_eq!(q2.val, 2.0);
        assert!(q2.d_v1.is_finite() && q2.d_v2.is_finite());
    }

    #[test]
    fn univariate_functions_match_central_differences() {
        let h = 1e-6;
        let xs = [0.25, 0.7, 1.3, 2.5];
        for &x in &xs {
            let e = Dual::variable(x).exp();
            approx(e.val, x.exp(), 1e-12);
            approx(e.d_v, x.exp(), 1e-8);
            let em = Dual::variable(x).exp_m1();
            approx(em.val, x.exp_m1(), 1e-12);
            approx(em.d_v, x.exp(), 1e-8);
            let l = Dual::variable(x).ln();
            approx(l.val, x.ln(), 1e-12);
            approx(l.d_v, 1.0 / x, 1e-8);
            let l1 = Dual::variable(x).ln_1p();
            approx(l1.val, x.ln_1p(), 1e-12);
            approx(l1.d_v, 1.0 / (1.0 + x), 1e-8);
            let s = Dual::variable(x).sqrt();
            approx(s.val, x.sqrt(), 1e-12);
            approx(s.d_v, 1.0 / (2.0 * x.sqrt()), 1e-8);
            let r = Dual::variable(x).recip();
            approx(r.val, 1.0 / x, 1e-12);
            approx(r.d_v, -1.0 / (x * x), 1e-8);
            for &n in &[0.5, -1.5, 2.5] {
                let p = Dual::variable(x).powf(n);
                approx(p.val, x.powf(n), 1e-10);
                approx(p.d_v, n * x.powf(n - 1.0), 1e-6);
            }
            // Central-difference cross-check for softplus.
            let sp = Dual::variable(x).softplus();
            let fd = ((x + h).max(0.0) + (-(x + h).abs()).exp().ln_1p()
                - ((x - h).max(0.0) + (-(x - h).abs()).exp().ln_1p()))
                / (2.0 * h);
            approx(sp.d_v, fd, 1e-6);
        }
    }

    #[test]
    fn powf_zero_and_one_special_cases() {
        let p0 = Dual::variable(5.0).powf(0.0);
        assert_eq!((p0.val, p0.d_v), (1.0, 0.0));
        let p1 = Dual::variable(5.0).powf(1.0);
        assert_eq!((p1.val, p1.d_v), (5.0, 1.0));
        let p0_2 = Dual2::var1(5.0).powf(0.0);
        assert_eq!((p0_2.val, p0_2.d_v1, p0_2.d_v2), (1.0, 0.0, 0.0));
        let p1_2 = Dual2::var2(5.0).powf(1.0);
        assert_eq!((p1_2.val, p1_2.d_v1, p1_2.d_v2), (5.0, 0.0, 1.0));
    }

    #[test]
    fn poon_gummel_depletion_power_derivative() {
        // Q_dep proportional to 1 - (1 - V/V_J)^(1-M); check d/dV.
        let v_j = 0.7;
        let m = 0.5;
        let v = 0.35;
        let base = Dual::variable(v) / v_j;
        let term = (Dual::constant(1.0) - base).powf(1.0 - m);
        let expected = -(1.0 - m) / v_j * (1.0 - v / v_j).powf(-m);
        approx(term.d_v, expected, 1e-12);
    }

    #[test]
    fn softplus_extreme_inputs() {
        let cases: [(f64, f64, f64); 7] = [
            (-1000.0, 0.0, 0.0),
            (-720.0, 0.0, 0.0),
            (-40.0, 4.248354255291589e-18, 4.248354255291589e-18),
            (-0.0, std::f64::consts::LN_2, 0.5),
            (0.0, std::f64::consts::LN_2, 0.5),
            (40.0, 40.0, 1.0 - 4.248354255291589e-18),
            (1000.0, 1000.0, 1.0),
        ];
        for (x, primal, deriv) in cases {
            let sp = Dual::variable(x).softplus();
            assert!(sp.val.is_finite(), "softplus primal at {x}");
            approx(sp.val, primal, 1e-12);
            approx(sp.d_v, deriv, 1e-15);
            // Dual2 lifted onto var1 keeps d_v2 exactly zero.
            let sp2 = Dual2::var1(x).softplus();
            assert_eq!(sp2.d_v2, 0.0);
            approx(sp2.d_v1, deriv, 1e-15);
        }
        // Signed-zero derivatives are exact.
        assert_eq!(Dual::variable(-0.0).softplus().d_v, 0.5);
        assert_eq!(Dual::variable(0.0).softplus().d_v, 0.5);
    }

    #[test]
    fn exp_and_exp_m1_extreme_inputs() {
        assert_eq!(Dual::variable(-1000.0).exp().val, 0.0);
        assert_eq!(Dual::variable(-1000.0).exp().d_v, 0.0);
        assert!(Dual::variable(1000.0).exp().val.is_infinite());
        assert!(Dual::variable(1000.0).exp().d_v.is_infinite());
        assert_eq!(Dual::variable(-1000.0).exp_m1().val, -1.0);
        assert_eq!(Dual::variable(0.0).exp_m1().val, 0.0);
        assert_eq!(Dual::variable(0.0).exp_m1().d_v, 1.0);
        assert!(Dual::variable(1000.0).exp_m1().val.is_infinite());
    }

    #[test]
    fn dual2_var1_exp_overflow_keeps_dv2_zero_not_nan() {
        let e = Dual2::var1(1000.0).exp();
        assert!(e.val.is_infinite());
        assert!(e.d_v1.is_infinite());
        assert_eq!(e.d_v2, 0.0);
        // Constant lifts keep both partials zero even at overflow.
        let c = Dual2::constant(1000.0).exp();
        assert_eq!((c.d_v1, c.d_v2), (0.0, 0.0));
        // sqrt(0) has an infinite slope but structural zeros survive.
        let s = Dual2::var1(0.0).sqrt();
        assert_eq!(s.val, 0.0);
        assert!(s.d_v1.is_infinite());
        assert_eq!(s.d_v2, 0.0);
        let sc = Dual::constant(0.0).sqrt();
        assert_eq!(sc.d_v, 0.0);
        // Genuine NaN still propagates.
        assert!(Dual::variable(-1.0).ln().val.is_nan());
        assert!(Dual::variable(-1.0).sqrt().val.is_nan());
    }

    #[test]
    fn dual2_cross_derivatives() {
        // f(x, y) = exp(x) * y: df/dx = exp(x) * y, df/dy = exp(x).
        let x = Dual2::var1(0.5);
        let y = Dual2::var2(2.0);
        let f = x.exp() * y;
        approx(f.d_v1, 0.5f64.exp() * 2.0, 1e-12);
        approx(f.d_v2, 0.5f64.exp(), 1e-12);
        // g(x, y) = x^2 + y^2 via powf.
        let g = x.powf(2.0) + y.powf(2.0);
        assert_eq!(g.val, 0.25 + 4.0);
        approx(g.d_v1, 1.0, 1e-15);
        approx(g.d_v2, 4.0, 1e-15);
    }
}
