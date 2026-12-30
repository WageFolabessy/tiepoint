//! Hybrid dense linear solver workspace for Modified Nodal Analysis (MNA).
//!
//! Islands with dimension `N <= MAX_STATIC_MNA_DIM` (24) run entirely on inline
//! arrays using Doolittle `PA = LU` factorization with row partial pivoting.
//! Larger islands (`N >= 25`) use sequential `faer` (`default-features = false`,
//! `Par::Seq`) over a `dyn_stack::MemBuffer` pre-allocated during topology
//! build or resize so the timestep hot loop performs zero heap allocations.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::lu::partial_pivoting::{factor, solve};
use faer::{Col, Mat, Par, Spec};
use sim_protocol::FaultCode;

/// Maximum MNA matrix dimension solved on the inline static fast path.
pub const MAX_STATIC_MNA_DIM: usize = 24;

/// Minimum pivot magnitude accepted as non-singular in MNA systems.
///
/// Floating active pins carry `G_float = 1e-12 S` (`Gmin = 1e-12 S`) and
/// auxiliary voltage-source/inductor rows start with `0.0` on the diagonal
/// before row pivoting. Only non-finite or deeply underflowed pivots at or
/// below `1e-30` are rejected so valid `1e-12 S` conductances always pass.
pub const SINGULAR_PIVOT_EPS: f64 = 1e-30;

/// Dimension used for one-time `faer`/`pulp` dispatch warmup off the hot loop.
const FAER_WARMUP_DIM: usize = 128;

static FAER_WARMUP_DONE: AtomicBool = AtomicBool::new(false);

/// Failure returned by [`HybridLinearWorkspace::solve_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearSolveError {
    /// Active matrix or right-hand side contained `NaN` or `±inf`.
    NonFiniteInput,
    /// Matrix is rank-deficient, pivot underflowed `SINGULAR_PIVOT_EPS`, or
    /// triangular solve produced a non-finite entry at `step`.
    SingularMatrix { step: usize },
}

impl LinearSolveError {
    /// Maps this linear solver failure to its protocol-level fault code.
    pub const fn fault_code(self) -> FaultCode {
        FaultCode::SingularJacobianMatrix
    }
}

impl From<LinearSolveError> for FaultCode {
    fn from(err: LinearSolveError) -> Self {
        err.fault_code()
    }
}

impl fmt::Display for LinearSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteInput => f.write_str("MNA matrix or RHS contains a non-finite value"),
            Self::SingularMatrix { step } => {
                write!(
                    f,
                    "MNA Jacobian is singular or overflowed at pivot step {step}"
                )
            }
        }
    }
}

impl std::error::Error for LinearSolveError {}

/// Pre-allocated linear solver workspace selected by island dimension `N`.
///
/// `StaticDense` stays inline (~5 KB) instead of being boxed so small islands
/// (`N <= 24`) avoid heap indirection and allocation per `SCHEMA.md` §4.C and
/// `RULES.md` §2.4.
#[allow(clippy::large_enum_variant)]
pub enum HybridLinearWorkspace {
    /// Zero-heap-allocation fast path for circuit islands with `N <= 24`.
    StaticDense {
        dim: usize,
        lu_buf: [f64; MAX_STATIC_MNA_DIM * MAX_STATIC_MNA_DIM],
        rhs_buf: [f64; MAX_STATIC_MNA_DIM],
        pivots: [usize; MAX_STATIC_MNA_DIM],
    },
    /// Sequential `faer` (0.21+, `default-features = false`, `Par::Seq`) fallback
    /// backed by a pre-allocated `dyn_stack::MemBuffer` for islands with `N >= 25`.
    FaerPreallocated {
        dim: usize,
        mat: Mat<f64>,
        rhs: Col<f64>,
        perm_fwd: Vec<usize>,
        perm_inv: Vec<usize>,
        mem_buffer: MemBuffer,
    },
}

/// Returns LU parameters that avoid `gemm::gemm`'s per-call heap allocations.
///
/// In `faer 0.21.9` + `gemm-common 0.18.2`, recursive LU splits with
/// `M * N * K > 4096` (reached at `N > 32`) enter `gemm::gemm`, which allocates
/// packing `MemBuffer`s and `Vec<bool>` flags on every call. Keeping
/// `recursion_threshold = usize::MAX` stays on `lu_in_place_unblocked`, whose
/// rank-1 updates dispatch to allocation-free `rank_update` (`Par::Seq`).
fn faer_lu_params() -> Spec<factor::PartialPivLuParams, f64> {
    let mut params = Spec::<factor::PartialPivLuParams, f64>::default();
    params.recursion_threshold = usize::MAX;
    params
}

fn faer_scratch_req(dim: usize) -> StackReq {
    let factor_req =
        factor::lu_in_place_scratch::<usize, f64>(dim, dim, Par::Seq, faer_lu_params());
    let solve_req = solve::solve_in_place_scratch::<usize, f64>(dim, 1, Par::Seq);
    factor_req.or(solve_req)
}

/// Performs one-time `faer` LU and triangular-solve warmup off the hot loop so
/// any lazy `faer`/`pulp` dispatch initialization finishes during workspace
/// construction.
///
/// Stores `true` only after both operations return so concurrent callers
/// cannot observe the flag before initialization finishes.
fn prime_faer_once() {
    if FAER_WARMUP_DONE.load(Ordering::Acquire) {
        return;
    }

    let mut a = Mat::<f64>::zeros(FAER_WARMUP_DIM, FAER_WARMUP_DIM);
    let mut rhs = Col::<f64>::zeros(FAER_WARMUP_DIM);
    for i in 0..FAER_WARMUP_DIM {
        a[(i, i)] = 1.0;
        rhs[i] = 1.0;
    }

    let mut perm_fwd = vec![0usize; FAER_WARMUP_DIM];
    let mut perm_inv = vec![0usize; FAER_WARMUP_DIM];
    let mut mem_buffer = MemBuffer::new(faer_scratch_req(FAER_WARMUP_DIM));
    let (_info, row_perm) = factor::lu_in_place(
        a.as_mut(),
        perm_fwd.as_mut_slice(),
        perm_inv.as_mut_slice(),
        Par::Seq,
        MemStack::new(&mut mem_buffer),
        faer_lu_params(),
    );
    solve::solve_in_place(
        a.as_ref(),
        a.as_ref(),
        row_perm,
        rhs.as_mat_mut(),
        Par::Seq,
        MemStack::new(&mut mem_buffer),
    );

    FAER_WARMUP_DONE.store(true, Ordering::Release);
}

impl HybridLinearWorkspace {
    fn new_static(dim: usize) -> Self {
        Self::StaticDense {
            dim,
            lu_buf: [0.0; MAX_STATIC_MNA_DIM * MAX_STATIC_MNA_DIM],
            rhs_buf: [0.0; MAX_STATIC_MNA_DIM],
            pivots: [0; MAX_STATIC_MNA_DIM],
        }
    }

    fn new_faer(dim: usize) -> Self {
        prime_faer_once();
        Self::FaerPreallocated {
            dim,
            mat: Mat::zeros(dim, dim),
            rhs: Col::zeros(dim),
            perm_fwd: vec![0; dim],
            perm_inv: vec![0; dim],
            mem_buffer: MemBuffer::new(faer_scratch_req(dim)),
        }
    }

    /// Allocates a workspace sized for an `dim x dim` MNA system.
    ///
    /// Dimensions `0..=24` use `StaticDense` (`dim == 0` is a valid no-op);
    /// dimensions `>= 25` pre-allocate a sequential `faer` workspace.
    pub fn new(dim: usize) -> Self {
        if dim <= MAX_STATIC_MNA_DIM {
            Self::new_static(dim)
        } else {
            Self::new_faer(dim)
        }
    }

    /// Resizes the workspace for a new topology dimension and clears all active
    /// entries. Reuses existing buffers without allocating whenever capacity
    /// and backend variant already suffice.
    pub fn reconfigure(&mut self, new_dim: usize) {
        if new_dim <= MAX_STATIC_MNA_DIM {
            match self {
                Self::StaticDense { dim, .. } => {
                    *dim = new_dim;
                    self.clear();
                }
                Self::FaerPreallocated { .. } => {
                    *self = Self::new_static(new_dim);
                }
            }
        } else {
            match self {
                Self::FaerPreallocated {
                    dim,
                    mat,
                    rhs,
                    perm_fwd,
                    perm_inv,
                    mem_buffer,
                } => {
                    mat.resize_with(new_dim, new_dim, |_, _| 0.0);
                    rhs.resize_with(new_dim, |_| 0.0);
                    perm_fwd.resize(new_dim, 0);
                    perm_inv.resize(new_dim, 0);
                    let req = faer_scratch_req(new_dim);
                    if !MemStack::new(mem_buffer).can_hold(req) {
                        *mem_buffer = MemBuffer::new(req);
                    }
                    *dim = new_dim;
                    self.clear();
                }
                Self::StaticDense { .. } => {
                    *self = Self::new_faer(new_dim);
                }
            }
        }
    }

    /// Returns the active matrix dimension `N`.
    pub fn dim(&self) -> usize {
        match self {
            Self::StaticDense { dim, .. } | Self::FaerPreallocated { dim, .. } => *dim,
        }
    }

    /// Zeros the active `N x N` matrix and `N`-element RHS vector in place.
    pub fn clear(&mut self) {
        match self {
            Self::StaticDense {
                dim,
                lu_buf,
                rhs_buf,
                ..
            } => {
                lu_buf[..(*dim) * (*dim)].fill(0.0);
                rhs_buf[..*dim].fill(0.0);
            }
            Self::FaerPreallocated { mat, rhs, .. } => {
                mat.as_mut().fill(0.0);
                rhs.as_mat_mut().fill(0.0);
            }
        }
    }

    /// Adds `delta` to matrix entry `(row, col)`.
    pub fn add_matrix(&mut self, row: usize, col: usize, delta: f64) {
        match self {
            Self::StaticDense { dim, lu_buf, .. } => {
                debug_assert!(row < *dim && col < *dim);
                if row < *dim && col < *dim {
                    lu_buf[row * (*dim) + col] += delta;
                }
            }
            Self::FaerPreallocated { dim, mat, .. } => {
                debug_assert!(row < *dim && col < *dim);
                if row < *dim && col < *dim {
                    mat[(row, col)] += delta;
                }
            }
        }
    }

    /// Reads matrix entry `(row, col)`, returning `0.0` if out of bounds in
    /// release builds.
    pub fn matrix_get(&self, row: usize, col: usize) -> f64 {
        match self {
            Self::StaticDense { dim, lu_buf, .. } => {
                debug_assert!(row < *dim && col < *dim);
                if row < *dim && col < *dim {
                    lu_buf[row * (*dim) + col]
                } else {
                    0.0
                }
            }
            Self::FaerPreallocated { dim, mat, .. } => {
                debug_assert!(row < *dim && col < *dim);
                if row < *dim && col < *dim {
                    mat[(row, col)]
                } else {
                    0.0
                }
            }
        }
    }

    /// Adds `delta` to RHS entry `row`.
    pub fn add_rhs(&mut self, row: usize, delta: f64) {
        match self {
            Self::StaticDense { dim, rhs_buf, .. } => {
                debug_assert!(row < *dim);
                if row < *dim {
                    rhs_buf[row] += delta;
                }
            }
            Self::FaerPreallocated { dim, rhs, .. } => {
                debug_assert!(row < *dim);
                if row < *dim {
                    rhs[row] += delta;
                }
            }
        }
    }

    /// Reads RHS entry `row`, returning `0.0` if out of bounds in release
    /// builds.
    pub fn rhs_get(&self, row: usize) -> f64 {
        match self {
            Self::StaticDense { dim, rhs_buf, .. } => {
                debug_assert!(row < *dim);
                if row < *dim { rhs_buf[row] } else { 0.0 }
            }
            Self::FaerPreallocated { dim, rhs, .. } => {
                debug_assert!(row < *dim);
                if row < *dim { rhs[row] } else { 0.0 }
            }
        }
    }

    /// Stamps a two-terminal conductance `g` between `node_pos` and `node_neg`,
    /// where `None` denotes the island's local `0 V` reference.
    ///
    /// When `node_pos == node_neg`, finite conductances are exact no-ops so
    /// shorted branches do not introduce roundoff error into the diagonal.
    /// Non-finite values still touch a valid entry so
    /// [`LinearSolveError::NonFiniteInput`] is caught during solve.
    pub fn stamp_conductance(&mut self, node_pos: Option<usize>, node_neg: Option<usize>, g: f64) {
        if node_pos == node_neg {
            if !g.is_finite() {
                if let Some(p) = node_pos {
                    self.add_matrix(p, p, g);
                } else if self.dim() > 0 {
                    self.add_matrix(0, 0, g);
                }
            }
            return;
        }

        if let Some(p) = node_pos {
            self.add_matrix(p, p, g);
        }
        if let Some(n) = node_neg {
            self.add_matrix(n, n, g);
        }
        if let (Some(p), Some(n)) = (node_pos, node_neg) {
            self.add_matrix(p, n, -g);
            self.add_matrix(n, p, -g);
        }
    }

    /// Stamps an independent current source following SPICE KCL sign convention:
    /// `current` flows out of `node_from` and into `node_to`, subtracting
    /// `current` from `rhs[node_from]` and adding `current` to `rhs[node_to]`.
    /// `None` denotes the island's local `0 V` reference.
    ///
    /// When `node_from == node_to`, finite currents are exact no-ops to avoid
    /// roundoff drift. Non-finite values still touch a valid RHS entry so
    /// [`LinearSolveError::NonFiniteInput`] is caught during solve.
    pub fn stamp_current(
        &mut self,
        node_from: Option<usize>,
        node_to: Option<usize>,
        current: f64,
    ) {
        if node_from == node_to {
            if !current.is_finite() {
                if let Some(n) = node_from {
                    self.add_rhs(n, current);
                } else if self.dim() > 0 {
                    self.add_rhs(0, current);
                }
            }
            return;
        }

        if let Some(from) = node_from {
            self.add_rhs(from, -current);
        }
        if let Some(to) = node_to {
            self.add_rhs(to, current);
        }
    }

    /// Returns the active RHS slice of exact length `self.dim()`.
    ///
    /// Use this before [`Self::solve_in_place`] to inspect residual vector `-F(x_hat)`
    /// because solving overwrites the RHS buffer in place with `delta_x`.
    pub fn rhs_slice(&self) -> &[f64] {
        match self {
            Self::StaticDense { dim, rhs_buf, .. } => &rhs_buf[..*dim],
            Self::FaerPreallocated { dim, rhs, .. } => rhs.try_as_col_major().map_or(&[], |c| {
                let s = c.as_slice();
                &s[..s.len().min(*dim)]
            }),
        }
    }

    /// Returns the active RHS / solution slice of exact length `self.dim()`.
    pub fn solution(&self) -> &[f64] {
        self.rhs_slice()
    }

    /// Solves `A * x = b` in place using `PA = LU` with row partial pivoting,
    /// overwriting the active matrix with `L`/`U` factors and RHS with `x`.
    pub fn solve_in_place(&mut self) -> Result<&[f64], LinearSolveError> {
        match self {
            Self::StaticDense {
                dim,
                lu_buf,
                rhs_buf,
                pivots,
            } => solve_static_dense(*dim, lu_buf, rhs_buf, pivots),
            Self::FaerPreallocated {
                dim,
                mat,
                rhs,
                perm_fwd,
                perm_inv,
                mem_buffer,
            } => solve_faer_preallocated(*dim, mat, rhs, perm_fwd, perm_inv, mem_buffer),
        }
    }
}

fn solve_static_dense<'a>(
    dim: usize,
    lu_buf: &mut [f64; MAX_STATIC_MNA_DIM * MAX_STATIC_MNA_DIM],
    rhs_buf: &'a mut [f64; MAX_STATIC_MNA_DIM],
    pivots: &mut [usize; MAX_STATIC_MNA_DIM],
) -> Result<&'a [f64], LinearSolveError> {
    if dim == 0 {
        return Ok(&[]);
    }

    let mat = &mut lu_buf[..dim * dim];
    let rhs = &mut rhs_buf[..dim];

    if mat.iter().any(|v| !v.is_finite()) || rhs.iter().any(|v| !v.is_finite()) {
        return Err(LinearSolveError::NonFiniteInput);
    }

    for k in 0..dim {
        let mut pivot_row = k;
        let mut max_abs = mat[k * dim + k].abs();
        for i in (k + 1)..dim {
            let abs_val = mat[i * dim + k].abs();
            if abs_val > max_abs {
                max_abs = abs_val;
                pivot_row = i;
            }
        }

        let pivot = mat[pivot_row * dim + k];
        if !pivot.is_finite() || pivot.abs() <= SINGULAR_PIVOT_EPS {
            return Err(LinearSolveError::SingularMatrix { step: k });
        }

        pivots[k] = pivot_row;
        if pivot_row != k {
            // Swap the full rows (stored L multipliers and active U entries).
            let (top, bottom) = mat.split_at_mut(pivot_row * dim);
            let row_k = &mut top[k * dim..(k + 1) * dim];
            let row_p = &mut bottom[..dim];
            row_k.swap_with_slice(row_p);
        }

        for i in (k + 1)..dim {
            let mult = mat[i * dim + k] / pivot;
            mat[i * dim + k] = mult;
            for j in (k + 1)..dim {
                let u_kj = mat[k * dim + j];
                mat[i * dim + j] -= mult * u_kj;
            }
        }
    }

    for (k, &pivot_row) in pivots[..dim].iter().enumerate() {
        if pivot_row != k {
            rhs.swap(k, pivot_row);
        }
    }

    // Forward substitution: L * y = P * b (unit lower-triangular).
    for i in 1..dim {
        let mut sum = rhs[i];
        let row_offset = i * dim;
        for j in 0..i {
            sum -= mat[row_offset + j] * rhs[j];
        }
        rhs[i] = sum;
    }

    // Back substitution: U * x = y (upper-triangular).
    for i in (0..dim).rev() {
        let mut sum = rhs[i];
        let row_offset = i * dim;
        for j in (i + 1)..dim {
            sum -= mat[row_offset + j] * rhs[j];
        }
        let x_i = sum / mat[row_offset + i];
        if !x_i.is_finite() {
            return Err(LinearSolveError::SingularMatrix { step: i });
        }
        rhs[i] = x_i;
    }

    Ok(&rhs[..dim])
}

fn solve_faer_preallocated<'a>(
    dim: usize,
    mat: &mut Mat<f64>,
    rhs: &'a mut Col<f64>,
    perm_fwd: &mut [usize],
    perm_inv: &mut [usize],
    mem_buffer: &mut MemBuffer,
) -> Result<&'a [f64], LinearSolveError> {
    if dim == 0 {
        return Ok(&[]);
    }

    // Column-major traversal matches `faer::Mat` storage order.
    for col in 0..dim {
        for row in 0..dim {
            if !mat[(row, col)].is_finite() {
                return Err(LinearSolveError::NonFiniteInput);
            }
        }
    }
    for row in 0..dim {
        if !rhs[row].is_finite() {
            return Err(LinearSolveError::NonFiniteInput);
        }
    }

    let (_info, row_perm) = factor::lu_in_place(
        mat.as_mut(),
        &mut perm_fwd[..dim],
        &mut perm_inv[..dim],
        Par::Seq,
        MemStack::new(mem_buffer),
        faer_lu_params(),
    );

    // `faer`'s `lu_in_place` never returns an error on zero pivots; inspect U's
    // diagonal in ascending order to match `StaticDense`'s singularity guard.
    for k in 0..dim {
        let u_kk = mat[(k, k)];
        if !u_kk.is_finite() || u_kk.abs() <= SINGULAR_PIVOT_EPS {
            return Err(LinearSolveError::SingularMatrix { step: k });
        }
    }

    solve::solve_in_place(
        mat.as_ref(),
        mat.as_ref(),
        row_perm,
        rhs.as_mat_mut(),
        Par::Seq,
        MemStack::new(mem_buffer),
    );

    let sol: &[f64] = rhs.try_as_col_major().map_or(&[], |c| c.as_slice());
    if sol.len() < dim {
        return Err(LinearSolveError::SingularMatrix { step: sol.len() });
    }
    for (i, &x_i) in sol[..dim].iter().enumerate() {
        if !x_i.is_finite() {
            return Err(LinearSolveError::SingularMatrix { step: i });
        }
    }

    Ok(&sol[..dim])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Populates a deterministic, non-symmetric `n x n` MNA system containing
    /// negative off-diagonals and zero-diagonal saddle-point auxiliary
    /// voltage-source rows `[G, B; B^T, 0]` that force partial pivoting.
    fn populate_mna_saddle_system(
        ws: &mut HybridLinearWorkspace,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        ws.clear();
        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n];

        let aux_count = if n >= 6 { (n / 6).min(4) } else { 0 };
        let node_count = n - aux_count;

        for i in 0..node_count {
            let g_self = 0.05 + 0.013 * ((i * 7 + 3) % 11) as f64;
            ws.add_matrix(i, i, g_self);
            a[i * n + i] += g_self;
            if i + 1 < node_count {
                let g_c = 0.02 + 0.004 * (i % 5) as f64;
                ws.add_matrix(i, i, g_c);
                a[i * n + i] += g_c;
                ws.add_matrix(i + 1, i + 1, g_c);
                a[(i + 1) * n + (i + 1)] += g_c;
                ws.add_matrix(i, i + 1, -g_c);
                a[i * n + (i + 1)] -= g_c;
                ws.add_matrix(i + 1, i, -g_c);
                a[(i + 1) * n + i] -= g_c;
            }
            // Mild non-symmetric transconductance coupling (e.g. BJT g_m).
            if i >= 2 && i + 1 < node_count {
                let gm = 0.007 * (1.0 + (i % 3) as f64 * 0.5);
                ws.add_matrix(i, i - 2, gm);
                a[i * n + (i - 2)] += gm;
                ws.add_matrix(i + 1, i - 1, -0.5 * gm);
                a[(i + 1) * n + (i - 1)] -= 0.5 * gm;
            }
            let rhs_i = 0.1 * ((i as f64) * 1.3).sin();
            ws.add_rhs(i, rhs_i);
            b[i] += rhs_i;
        }

        for k in 0..aux_count {
            let aux = node_count + k;
            let p = (k * 3) % node_count;
            let q = (k * 3 + 2) % node_count;
            // Zero diagonal at (aux, aux) forces row pivoting against B^T.
            ws.add_matrix(p, aux, 1.0);
            a[p * n + aux] += 1.0;
            ws.add_matrix(aux, p, 1.0);
            a[aux * n + p] += 1.0;
            if q != p && k % 2 == 1 {
                ws.add_matrix(q, aux, -1.0);
                a[q * n + aux] -= 1.0;
                ws.add_matrix(aux, q, -1.0);
                a[aux * n + q] -= 1.0;
            }
            let rhs_aux = 1.5 + 0.75 * k as f64;
            ws.add_rhs(aux, rhs_aux);
            b[aux] += rhs_aux;
        }

        (a, b)
    }

    fn relative_backward_residual(a: &[f64], b: &[f64], x: &[f64], n: usize) -> f64 {
        let mut r_inf = 0.0_f64;
        let mut a_inf = 0.0_f64;
        let mut x_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;

        for &xi in x {
            x_inf = x_inf.max(xi.abs());
        }
        for i in 0..n {
            let mut ax_i = 0.0;
            let mut row_abs = 0.0;
            for j in 0..n {
                let aij = a[i * n + j];
                ax_i += aij * x[j];
                row_abs += aij.abs();
            }
            a_inf = a_inf.max(row_abs);
            b_inf = b_inf.max(b[i].abs());
            r_inf = r_inf.max((ax_i - b[i]).abs());
        }

        let denom = a_inf * x_inf + b_inf;
        if denom == 0.0 { r_inf } else { r_inf / denom }
    }

    #[test]
    fn dim_zero_and_small_systems() {
        for &n in &[0usize, 1, 24, 25, 48] {
            let ws = HybridLinearWorkspace::new(n);
            assert_eq!(ws.dim(), n);
            assert_eq!(ws.solution().len(), n);
        }

        let mut ws0 = HybridLinearWorkspace::new(0);
        let sol0 = ws0.solve_in_place();
        assert_eq!(sol0, Ok(&[][..]));
        assert_eq!(ws0.solution().len(), 0);
        assert_eq!(
            LinearSolveError::NonFiniteInput.fault_code(),
            FaultCode::SingularJacobianMatrix
        );
        assert_eq!(
            FaultCode::from(LinearSolveError::SingularMatrix { step: 3 }),
            FaultCode::SingularJacobianMatrix
        );

        // N = 1: 2 S conductance driven by 10 A -> V = 5 V.
        let mut ws1 = HybridLinearWorkspace::new(1);
        ws1.stamp_conductance(Some(0), None, 2.0);
        ws1.stamp_current(None, Some(0), 10.0);
        let sol1 = ws1.solve_in_place();
        assert!(sol1.is_ok());
        assert_eq!(ws1.solution().len(), 1);
        assert!((ws1.solution()[0] - 5.0).abs() <= 1e-15);

        // N = 2: divider with 5 V source -> V0 = 5 V, V1 = 2.5 V.
        let mut ws2 = HybridLinearWorkspace::new(2);
        ws2.stamp_conductance(Some(0), Some(1), 1.0);
        ws2.stamp_conductance(Some(1), None, 1.0);
        // Shorted finite conductance and current must be exact no-ops.
        ws2.stamp_conductance(Some(0), Some(0), 1e12);
        ws2.stamp_conductance(None, None, 1e12);
        ws2.stamp_current(Some(1), Some(1), 1e9);
        assert_eq!(ws2.matrix_get(0, 0), 1.0);
        assert_eq!(ws2.rhs_get(1), 0.0);
        // Inject current leaving node 0 -> V0 = -2 V, V1 = -1 V.
        ws2.stamp_current(Some(0), None, 1.0);
        assert_eq!(ws2.rhs_slice(), &[-1.0, 0.0]);
        assert!(ws2.solve_in_place().is_ok());
        assert!((ws2.solution()[0] + 2.0).abs() <= 1e-15);
        assert!((ws2.solution()[1] + 1.0).abs() <= 1e-15);

        // Non-finite same-node stamps must still trigger NonFiniteInput.
        ws2.clear();
        ws2.stamp_conductance(Some(0), Some(0), f64::NAN);
        assert_eq!(ws2.solve_in_place(), Err(LinearSolveError::NonFiniteInput));
        ws2.clear();
        ws2.stamp_current(Some(1), Some(1), f64::INFINITY);
        assert_eq!(ws2.solve_in_place(), Err(LinearSolveError::NonFiniteInput));
        ws2.clear();
        ws2.stamp_conductance(None, None, f64::NEG_INFINITY);
        assert_eq!(ws2.solve_in_place(), Err(LinearSolveError::NonFiniteInput));
    }

    #[test]
    fn static_vs_faer_equivalence_24_vs_25() {
        let mut ws24 = HybridLinearWorkspace::new(24);
        let mut ws25 = HybridLinearWorkspace::new(25);
        assert!(matches!(ws24, HybridLinearWorkspace::StaticDense { .. }));
        assert!(matches!(
            ws25,
            HybridLinearWorkspace::FaerPreallocated { .. }
        ));

        let (a24, b24) = populate_mna_saddle_system(&mut ws24, 24);
        for r in 0..24 {
            for c in 0..24 {
                ws25.add_matrix(r, c, a24[r * 24 + c]);
            }
            ws25.add_rhs(r, b24[r]);
        }
        // Uncoupled 25th row to trigger the FaerPreallocated backend.
        ws25.add_matrix(24, 24, 1.0);
        ws25.add_rhs(24, 3.25);

        let sol24_res = ws24.solve_in_place();
        let sol25_res = ws25.solve_in_place();
        assert!(sol24_res.is_ok());
        assert!(sol25_res.is_ok());

        let x24 = ws24.solution();
        let x25 = ws25.solution();
        assert_eq!(x24.len(), 24);
        assert_eq!(x25.len(), 25);
        assert!((x25[24] - 3.25).abs() <= 1e-15);

        for i in 0..24 {
            let rel_err = (x24[i] - x25[i]).abs() / x25[i].abs().max(1.0);
            assert!(
                rel_err <= 1e-14,
                "mismatch at index {i}: static={} faer={} rel_err={rel_err}",
                x24[i],
                x25[i]
            );
        }
    }

    #[test]
    fn backward_residual_across_dimensions() {
        for &n in &[1usize, 2, 24, 25, 48] {
            let mut ws = HybridLinearWorkspace::new(n);
            let (a, b) = populate_mna_saddle_system(&mut ws, n);
            assert_eq!(ws.solution().len(), n);
            let res = ws.solve_in_place();
            assert!(res.is_ok(), "solve failed for n={n}: {res:?}");
            let x = ws.solution();
            assert_eq!(x.len(), n);
            let resid = relative_backward_residual(&a, &b, x, n);
            assert!(
                resid <= 1e-14,
                "relative backward residual too large for n={n}: {resid}"
            );
        }
    }

    #[test]
    fn wide_dynamic_range_mna_scale() {
        for &n in &[6usize, 26] {
            let mut ws = HybridLinearWorkspace::new(n);
            let mut a = vec![0.0; n * n];
            let mut b = vec![0.0; n];

            // Pair 20.0 S (0.05 Ohm contact/pot end resistance) with 1e-12 S
            // (G_float / Gmin) on separate nodes to prove 1e-12 S pivots pass.
            let half = n / 2;
            for i in 0..half {
                let g = 20.0 + 0.5 * i as f64;
                ws.stamp_conductance(Some(i), None, g);
                a[i * n + i] += g;
                let cur = 0.25 * (i + 1) as f64;
                ws.stamp_current(None, Some(i), cur);
                b[i] += cur;
            }
            for i in half..n {
                let g = 1e-12;
                ws.stamp_conductance(Some(i), None, g);
                a[i * n + i] += g;
                let cur = 2e-12 * (i - half + 1) as f64;
                ws.stamp_current(None, Some(i), cur);
                b[i] += cur;
            }

            let res = ws.solve_in_place();
            assert!(res.is_ok(), "valid 1e-12 S pivot rejected for n={n}");
            let resid = relative_backward_residual(&a, &b, ws.solution(), n);
            assert!(resid <= 1e-13, "residual too large for n={n}: {resid}");
        }
    }

    #[test]
    fn singularity_and_non_finite_rejection_parity() {
        for &n in &[4usize, 26] {
            // Case 1: unregularized all-zero floating row and column.
            let mut ws = HybridLinearWorkspace::new(n);
            for i in 0..n {
                if i != 2 {
                    ws.stamp_conductance(Some(i), None, 1.0);
                    ws.stamp_current(None, Some(i), 1.0);
                }
            }
            assert!(matches!(
                ws.solve_in_place(),
                Err(LinearSolveError::SingularMatrix { .. })
            ));

            // Case 2: duplicate parallel ideal voltage sources [0, 1, 1; 1, 0, 0; 1, 0, 0].
            ws.clear();
            ws.add_matrix(0, 1, 1.0);
            ws.add_matrix(0, 2, 1.0);
            ws.add_matrix(1, 0, 1.0);
            ws.add_matrix(2, 0, 1.0);
            ws.add_rhs(1, 5.0);
            ws.add_rhs(2, 5.0);
            for i in 3..n {
                ws.stamp_conductance(Some(i), None, 1.0);
                ws.stamp_current(None, Some(i), 1.0);
            }
            assert!(matches!(
                ws.solve_in_place(),
                Err(LinearSolveError::SingularMatrix { .. })
            ));

            // Case 3: NaN in matrix.
            ws.clear();
            for i in 0..n {
                ws.stamp_conductance(Some(i), None, 1.0);
            }
            ws.add_matrix(1, 0, f64::NAN);
            assert_eq!(ws.solve_in_place(), Err(LinearSolveError::NonFiniteInput));

            // Case 4: +Inf in RHS.
            ws.clear();
            for i in 0..n {
                ws.stamp_conductance(Some(i), None, 1.0);
            }
            ws.add_rhs(n - 1, f64::INFINITY);
            assert_eq!(ws.solve_in_place(), Err(LinearSolveError::NonFiniteInput));
        }
    }

    #[test]
    fn reconfigure_transitions() {
        let mut ws = HybridLinearWorkspace::new(12);
        assert!(matches!(ws, HybridLinearWorkspace::StaticDense { .. }));

        for &target in &[30usize, 26, 40, 8, 0, 24, 25] {
            ws.reconfigure(target);
            assert_eq!(ws.dim(), target);
            assert_eq!(ws.solution().len(), target);
            if target <= MAX_STATIC_MNA_DIM {
                assert!(matches!(ws, HybridLinearWorkspace::StaticDense { .. }));
            } else {
                assert!(matches!(ws, HybridLinearWorkspace::FaerPreallocated { .. }));
            }
            let (a, b) = populate_mna_saddle_system(&mut ws, target);
            assert!(ws.solve_in_place().is_ok());
            if target > 0 {
                let resid = relative_backward_residual(&a, &b, ws.solution(), target);
                assert!(resid <= 1e-14, "target={target} resid={resid}");
            }
        }
    }
}
