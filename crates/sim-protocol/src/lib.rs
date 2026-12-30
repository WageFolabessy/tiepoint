//! Shared data contracts between `host-app` and `core-mna`: identity types, the
//! `.bbsim` scene schema, the 5-channel lock-free messaging contracts, and CPU
//! SDF hit-testing primitives. Free of GUI, GPU, HTTP, queue, and linear-algebra
//! dependencies.

pub mod channel1;
pub mod channel2;
pub mod channel3;
pub mod channel4;
pub mod channel5;
pub mod identity;
pub mod picking;
pub mod scene;

pub use channel1::*;
pub use channel2::*;
pub use channel3::*;
pub use channel4::*;
pub use channel5::*;
pub use identity::*;
pub use picking::*;
pub use scene::*;
