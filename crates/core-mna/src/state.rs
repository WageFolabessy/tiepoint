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
}
