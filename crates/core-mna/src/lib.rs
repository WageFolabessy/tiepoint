//! MNA physics engine.
//!
//! Stage 1.2–1.3 provides the `u128` femtosecond clock, the pre-allocated
//! `BreakpointQueue`, stack auto-diff types (`Dual` / `Dual2`), and the
//! zero-allocation `HybridLinearWorkspace` (`StaticDense` for `N <= 24`,
//! sequential `faer` `Par::Seq` for `N >= 25`). The `TR-BDF2` integrator
//! arrives next.

pub mod autodiff;
pub mod breakpoints;
pub mod linear;
pub mod time;

pub use autodiff::{Dual, Dual2};
pub use breakpoints::{BreakpointError, BreakpointQueue};
pub use linear::{HybridLinearWorkspace, LinearSolveError, MAX_STATIC_MNA_DIM, SINGULAR_PIVOT_EPS};
pub use sim_protocol as protocol;
pub use time::{
    ABSTOL_I, ABSTOL_RATE_LMECH, ABSTOL_RATE_PHI, ABSTOL_RATE_Q, CHGTOL, DT_MAX_FS, DT_MIN_FS,
    FS_PER_SEC, FemtoClock, RELTOL, TR_BDF2_GAMMA, TR_BDF2_JACOBIAN_SCALE, VNTOL, dt_fs_to_sec,
    dt_sec_to_fs_clamped, raised_cosine,
};
