//! MNA physics engine (Stage 1.1 stub).
//!
//! This crate is intentionally a compiling stub for Stage 1.1: it depends only on
//! `sim-protocol`. The `u128` femtosecond clock, stack auto-diff types (`Dual` /
//! `Dual2`), linear workspace, and `TR-BDF2` integrator arrive in Stages 1.2-1.3.

pub use sim_protocol as protocol;
