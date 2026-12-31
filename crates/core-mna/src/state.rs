//! Gauge-invariant dynamic branch states for conservative `TR-BDF2` integration.
//!
//! Physical stored energy is tracked on two-terminal branches (`Q_C`, `Phi_L`)
//! rather than global node potentials so topology merges and splits remain
//! free of spurious charging or inductive impulses (`SCHEMA.md` §4.B).

/// Stored energy and derivative history for a two-terminal capacitor branch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CapacitorBranchState {
    pub q: f64,
    pub dv: f64,
    pub i_c: f64,
}

const _: () = assert!(std::mem::size_of::<CapacitorBranchState>() == 24);
const _: () = assert!(std::mem::align_of::<CapacitorBranchState>() == 8);

/// Stored energy and derivative history for a two-terminal inductor branch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InductorBranchState {
    pub phi: f64,
    pub i_l: f64,
    pub v_l: f64,
}

const _: () = assert!(std::mem::size_of::<InductorBranchState>() == 24);
const _: () = assert!(std::mem::align_of::<InductorBranchState>() == 8);

/// Internal junction state for the Extended Second-Order Transport Ebers-Moll BJT.
///
/// `junc_be.dv` / `pnjlim_v_be_ref` and `junc_bc.dv` / `pnjlim_v_bc_ref` store
/// polarity-normalized intrinsic junction voltages
/// `(V_1, V_2) = (p * (v_B' - v_E'), p * (v_B' - v_C'))` (`p = +1` NPN, `p = -1` PNP),
/// ready for `SPEC.md` §3.C.4 thermal power evaluation in Stage 2.3.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BjtRuntimeState {
    pub junc_be: CapacitorBranchState,
    pub junc_bc: CapacitorBranchState,
    pub pnjlim_v_be_ref: f64,
    pub pnjlim_v_bc_ref: f64,
}

const _: () = assert!(std::mem::size_of::<BjtRuntimeState>() == 64);
const _: () = assert!(std::mem::align_of::<BjtRuntimeState>() == 8);

/// Runtime state for a brushed DC motor coupled inside the MNA matrix
/// (`SCHEMA.md` §4.B).
///
/// `winding_inductor` and `parasitic_cap` mirror the gauge-invariant branch
/// histories of the winding branch and the parallel parasitic capacitance;
/// `l_mech` / `net_torque_nm` carry the angular-momentum state and its
/// derivative history used by the TR-BDF2 trapezoidal stage.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DcMotorRuntimeState {
    pub winding_inductor: InductorBranchState,
    pub parasitic_cap: CapacitorBranchState,
    pub omega_rad_s: f64,
    pub l_mech: f64,
    pub net_torque_nm: f64,
    pub rotor_angle_rad: f64,
}

const _: () = assert!(std::mem::size_of::<DcMotorRuntimeState>() == 80);
const _: () = assert!(std::mem::align_of::<DcMotorRuntimeState>() == 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_state_layout_and_default() {
        assert_eq!(std::mem::size_of::<CapacitorBranchState>(), 24);
        assert_eq!(std::mem::align_of::<CapacitorBranchState>(), 8);
        assert_eq!(std::mem::size_of::<InductorBranchState>(), 24);
        assert_eq!(std::mem::align_of::<InductorBranchState>(), 8);

        let cap = CapacitorBranchState::default();
        assert_eq!(cap.q, 0.0);
        assert_eq!(cap.dv, 0.0);
        assert_eq!(cap.i_c, 0.0);

        let ind = InductorBranchState::default();
        assert_eq!(ind.phi, 0.0);
        assert_eq!(ind.i_l, 0.0);
        assert_eq!(ind.v_l, 0.0);
    }

    #[test]
    fn dc_motor_runtime_state_layout_and_default() {
        assert_eq!(std::mem::size_of::<DcMotorRuntimeState>(), 80);
        assert_eq!(std::mem::align_of::<DcMotorRuntimeState>(), 8);

        let motor = DcMotorRuntimeState::default();
        assert_eq!(motor.winding_inductor, InductorBranchState::default());
        assert_eq!(motor.parasitic_cap, CapacitorBranchState::default());
        assert_eq!(motor.omega_rad_s, 0.0);
        assert_eq!(motor.l_mech, 0.0);
        assert_eq!(motor.net_torque_nm, 0.0);
        assert_eq!(motor.rotor_angle_rad, 0.0);
    }

    #[test]
    fn bjt_runtime_state_layout_and_default() {
        assert_eq!(std::mem::size_of::<BjtRuntimeState>(), 64);
        assert_eq!(std::mem::align_of::<BjtRuntimeState>(), 8);

        let bjt = BjtRuntimeState::default();
        assert_eq!(bjt.junc_be, CapacitorBranchState::default());
        assert_eq!(bjt.junc_bc, CapacitorBranchState::default());
        assert_eq!(bjt.pnjlim_v_be_ref, 0.0);
        assert_eq!(bjt.pnjlim_v_bc_ref, 0.0);
    }
}
