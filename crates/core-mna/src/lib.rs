//! MNA physics engine.
//!
//! Sprint 1 provides the `u128` femtosecond clock, the pre-allocated
//! `BreakpointQueue`, stack auto-diff types (`Dual` / `Dual2`), the
//! zero-allocation `HybridLinearWorkspace` (`StaticDense` for `N <= 24`,
//! sequential `faer` `Par::Seq` for `N >= 25`), gauge-invariant branch states,
//! linear/reactive and single-junction semiconductor device models (silicon
//! diode, Zener, LED) with bidirectional `DEVpnjlim` and Taylor tangent
//! projection, and the conservative `TR-BDF2` / `BDF-1` `MnaIsland` integrator
//! with quadratic Dense Output and Cold-Start supply ramping.

pub mod autodiff;
pub mod breakpoints;
pub mod devices;
pub mod island;
pub mod linear;
pub mod semiconductor;
pub mod state;
pub mod time;

pub use autodiff::{Dual, Dual2};
pub use breakpoints::{BreakpointError, BreakpointQueue};
pub use devices::{
    DeviceInstance, IntegrationStage, MIN_RESISTOR_OHM, POT_ALPHA_MAX, POT_ALPHA_MIN,
    POT_MIN_END_OHM, StampContext, VoltageWaveform, eval_capacitor_branch, eval_inductor_branch,
    potentiometer_ydelta_conductances, stamp_linear_conductance, switch_spdt_leg_conductances,
    switch_spst_conductance,
};
pub use island::{
    BatteryHandle, BjtHandle, DiodeHandle, InductorHandle, IslandBuilder, IslandConfig,
    IslandStepError, MnaIsland, StepOutcome, TIER2_GMIN_LADDER, TIER2_GMIN_MAX,
    compute_conservative_lte_ratio,
};
pub use linear::{HybridLinearWorkspace, LinearSolveError, MAX_STATIC_MNA_DIM, SINGULAR_PIVOT_EPS};
pub use semiconductor::{
    BjtIntrinsicEval, BjtModelParams, BjtPolarity, DEFAULT_XTI, DiodeModelParams, K_BOLTZMANN,
    LedColor, PNJLIM_ZERO_REF_FLOOR, PnjlimResult, Q_ELECTRON, SI_BANDGAP_EV, T_NOM_K, VT_NOM,
    eval_bjt_intrinsic, eval_diode_intrinsic, junction_vcrit, led_emission_intensity,
    pnjlim_bidirectional, poon_gummel_depletion_charge, poon_gummel_depletion_charge_and_cap,
    scale_saturation_current, thermal_voltage_vt,
};
pub use sim_protocol as protocol;
pub use state::{BjtRuntimeState, CapacitorBranchState, DcMotorRuntimeState, InductorBranchState};
pub use time::{
    ABSTOL_I, ABSTOL_RATE_LMECH, ABSTOL_RATE_PHI, ABSTOL_RATE_Q, CHGTOL,
    DEFAULT_BDF1_REFRESH_DT_FS, DEFAULT_CSHUNT_F, DEFAULT_STARTUP_RAMP_FS, DEFAULT_SWITCH_RAMP_FS,
    DT_MAX_FS, DT_MIN_FS, FLOAT_PIN_GMIN, FS_PER_SEC, FemtoClock, NOMINAL_BRANCH_GMIN,
    OMEGA_ABSTOL, QUAD_W_GAMMA, QUAD_W0, QUAD_W1, RELTOL, TR_BDF2_C_GAMMA, TR_BDF2_C0, TR_BDF2_C1,
    TR_BDF2_GAMMA, TR_BDF2_JACOBIAN_SCALE, VNTOL, dt_fs_to_sec, dt_sec_to_fs_clamped,
    raised_cosine,
};
