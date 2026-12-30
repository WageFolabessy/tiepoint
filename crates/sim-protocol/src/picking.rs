use crate::identity::PickId;

pub mod pick_flags {
    pub const HOVERABLE: u16 = 1 << 0;
    pub const DRAGGABLE: u16 = 1 << 1;
    pub const SNAP_TARGET: u16 = 1 << 2;
    pub const HIGHLIGHT_GROUP: u16 = 1 << 3;
}

/// Explicitly `u32`-tagged 2D SDF shape (32 bytes) so PickPrimitive fits in exactly 64 bytes.
#[repr(C, u32)]
#[derive(Clone, Copy, Debug)]
pub enum SdfShape2D {
    Circle {
        center: [f32; 2],
        radius: f32,
    },
    OrientedBox {
        center: [f32; 2],
        half_extents: [f32; 2],
        cos_rot: f32,
        sin_rot: f32,
        corner_radius: f32,
    },
    CapsuleSegment {
        a: [f32; 2],
        b: [f32; 2],
        radius: f32,
    },
    QuadraticBezierWire {
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        radius: f32,
    },
}

const _: () = assert!(std::mem::size_of::<SdfShape2D>() == 32);
const _: () = assert!(std::mem::align_of::<SdfShape2D>() == 4);

/// Flat CPU interaction primitive (exact 64 bytes = 1 CPU cache line) for microsecond hit-testing.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct PickPrimitive {
    pub pick_id: PickId,    // 8 bytes (offset 0..8)
    pub group_id: u32,      // 4 bytes (offset 8..12)
    pub layer_z: u16,       // 2 bytes (offset 12..14)
    pub flags: u16,         // 2 bytes (offset 14..16)
    pub aabb_min: [f32; 2], // 8 bytes (offset 16..24)
    pub aabb_max: [f32; 2], // 8 bytes (offset 24..32)
    pub shape: SdfShape2D,  // 32 bytes (offset 32..64)
}

const _: () = assert!(std::mem::size_of::<PickPrimitive>() == 64);
const _: () = assert!(std::mem::align_of::<PickPrimitive>() == 64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_shape_size_32() {
        assert_eq!(std::mem::size_of::<SdfShape2D>(), 32);
    }

    #[test]
    fn pick_primitive_size_align_and_shape_offset() {
        assert_eq!(std::mem::size_of::<PickPrimitive>(), 64);
        assert_eq!(std::mem::align_of::<PickPrimitive>(), 64);
        assert_eq!(std::mem::offset_of!(PickPrimitive, shape), 32);
        assert_eq!(std::mem::offset_of!(PickPrimitive, pick_id), 0);
        assert_eq!(std::mem::offset_of!(PickPrimitive, aabb_min), 16);
    }
}
