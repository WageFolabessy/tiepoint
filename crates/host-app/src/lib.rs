//! Host application (Stage 1.1 stub).
//!
//! Only the GPU buffer layout types are implemented in this stage. The window,
//! `BlueprintState`, spatial-to-netlist compiler, `wgpu` SDF renderer, and worker
//! lifecycle arrive in later sprints.

pub mod gpu_layouts;

pub use gpu_layouts::*;
pub use sim_protocol as protocol;

/// Stage 1.1 placeholder entry point; replaced by the `winit` event loop in Sprint 5.
pub fn run_stub() {}
