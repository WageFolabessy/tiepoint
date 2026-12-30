//! MNA physics engine.
//!
//! Stage 1.2 provides the `u128` femtosecond clock, the pre-allocated
//! `BreakpointQueue`, and the stack auto-diff types (`Dual` / `Dual2`).
//! The linear workspace and `TR-BDF2` integrator arrive in Stage 1.3.

pub mod autodiff;
pub mod breakpoints;
pub mod time;

pub use autodiff::{Dual, Dual2};
pub use breakpoints::{BreakpointError, BreakpointQueue};
pub use sim_protocol as protocol;
pub use time::{
    ABSTOL_I, ABSTOL_RATE_LMECH, ABSTOL_RATE_PHI, ABSTOL_RATE_Q, CHGTOL, DT_MAX_FS, DT_MIN_FS,
    FS_PER_SEC, FemtoClock, RELTOL, TR_BDF2_GAMMA, TR_BDF2_JACOBIAN_SCALE, VNTOL, dt_fs_to_sec,
    dt_sec_to_fs_clamped, raised_cosine,
};
