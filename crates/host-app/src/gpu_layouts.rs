//! Canvas-only GPU buffer layout types (SCHEMA.md Section 5). These are
//! renderer-owned: they live in `host-app` so `core-mna` never depends on GPU
//! layout types. All structs are `#[repr(C)]`, 16-byte aligned, and verified
//! with `const assert!` size/alignment checks.

/// Per-hole breadboard GPU instance data (exact 32 bytes, 16-byte WGSL aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoardHoleInstanceGpu {
    pub pos_mm: [f32; 2], // offset 0..8
    pub radius_mm: f32,   // offset 8..12
    pub z_depth: f32,     // offset 12..16
    pub group_id: u32,    // offset 16..20
    pub pick_id_lo: u32,  // offset 20..24
    pub pick_id_hi: u32,  // offset 24..28
    /// Bitmask: bit0=occupied, bit1=power_plus, bit2=power_minus, bit3=hovered.
    pub hole_flags: u32, // offset 28..32
}

const _: () = assert!(std::mem::size_of::<BoardHoleInstanceGpu>() == 32);
const _: () = assert!(std::mem::align_of::<BoardHoleInstanceGpu>() == 16);
const _: () = assert!(std::mem::size_of::<BoardHoleInstanceGpu>() % 16 == 0);

/// Per-component 2.5D oblique body geometry GPU instance data (exact 64 bytes,
/// 16-byte WGSL aligned). Linked to dynamic simulation attributes
/// (`DeviceVisualGpuInstance`) via `visual_slot_idx`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ComponentInstanceGpu {
    pub body_pos_mm: [f32; 2],   // offset 0..8
    pub body_size_mm: [f32; 2],  // offset 8..16
    pub cos_rot: f32,            // offset 16..20
    pub sin_rot: f32,            // offset 20..24
    pub z_depth: f32,            // offset 24..28
    pub base_opacity: f32,       // offset 28..32
    pub primary_color: [f32; 4], // offset 32..48
    pub kind_code: u32,          // offset 48..52
    pub visual_slot_idx: u32,    // offset 52..56
    pub pick_id_lo: u32,         // offset 56..60
    pub pick_id_hi: u32,         // offset 60..64
}

const _: () = assert!(std::mem::size_of::<ComponentInstanceGpu>() == 64);
const _: () = assert!(std::mem::align_of::<ComponentInstanceGpu>() == 16);
const _: () = assert!(std::mem::size_of::<ComponentInstanceGpu>() % 16 == 0);

/// Per-wire jumper GPU instance data (exact 64 bytes, 16-byte WGSL aligned).
/// The vertex shader extrudes a tight M-segment bounding TriangleStrip (8..16 segments)
/// from `vertex_index` and forwards intact (P0, P1, P2) and unique `z_depth` to the
/// fragment shader.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WireInstanceGpu {
    pub bezier_p0: [f32; 2], // offset 0..8
    pub bezier_p1: [f32; 2], // offset 8..16
    pub bezier_p2: [f32; 2], // offset 16..24
    pub wire_radius: f32,    // offset 24..28
    /// Unique NDC depth per `wire_id` within (0.0 .. 1.0), sorted monotonically back-to-front.
    pub z_depth: f32, // offset 28..32
    pub color_rgba: [f32; 4], // offset 32..48
    pub group_id: u32,       // offset 48..52
    pub pick_id_lo: u32,     // offset 52..56
    pub pick_id_hi: u32,     // offset 56..60
    pub base_opacity: f32,   // offset 60..64
}

const _: () = assert!(std::mem::size_of::<WireInstanceGpu>() == 64);
const _: () = assert!(std::mem::align_of::<WireInstanceGpu>() == 16);
const _: () = assert!(std::mem::size_of::<WireInstanceGpu>() % 16 == 0);

/// Global canvas uniform buffer (exact 112 bytes, multiple of 16 bytes per WGSL uniform rules).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CanvasUniformsGpu {
    pub view_proj: [[f32; 4]; 4],   // offset 0..64   (mat4x4<f32>, align 16)
    pub cursor_world_mm: [f32; 2],  // offset 64..72  (vec2<f32>, align 8)
    pub world_units_per_pixel: f32, // offset 72..76  (f32)
    pub assembly_xray_radius_mm: f32, // offset 76..80  (f32)
    pub hovered_pick_id: [u32; 2],  // offset 80..88  (vec2<u32>, align 8 — full 64-bit PickId)
    pub hovered_group_id: u32,      // offset 88..92  (u32; u32::MAX when no group is highlighted)
    pub assembly_xray_min_alpha: f32, // offset 92..96  (f32)
    pub time_ui_sec: f32,           // offset 96..100 (f32)
    pub wire_strip_segments: u32,   // offset 100..104 (u32; M in 8..=16)
    pub _pad: [u32; 2],             // offset 104..112 (padded to 16-byte multiple)
}

const _: () = assert!(std::mem::size_of::<CanvasUniformsGpu>() == 112);
const _: () = assert!(std::mem::align_of::<CanvasUniformsGpu>() == 16);
const _: () = assert!(std::mem::size_of::<CanvasUniformsGpu>() % 16 == 0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_layout_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<BoardHoleInstanceGpu>(), 32);
        assert_eq!(std::mem::size_of::<ComponentInstanceGpu>(), 64);
        assert_eq!(std::mem::size_of::<WireInstanceGpu>(), 64);
        assert_eq!(std::mem::size_of::<CanvasUniformsGpu>(), 112);
        for align in [
            std::mem::align_of::<BoardHoleInstanceGpu>(),
            std::mem::align_of::<ComponentInstanceGpu>(),
            std::mem::align_of::<WireInstanceGpu>(),
            std::mem::align_of::<CanvasUniformsGpu>(),
        ] {
            assert_eq!(align, 16);
        }
        for size in [
            std::mem::size_of::<BoardHoleInstanceGpu>(),
            std::mem::size_of::<ComponentInstanceGpu>(),
            std::mem::size_of::<WireInstanceGpu>(),
            std::mem::size_of::<CanvasUniformsGpu>(),
        ] {
            assert_eq!(size % 16, 0);
        }
    }

    #[test]
    fn gpu_layout_defaults_are_zeroed() {
        assert_eq!(
            bytemuck::bytes_of(&BoardHoleInstanceGpu::default()),
            &[0u8; 32]
        );
        assert_eq!(
            bytemuck::bytes_of(&ComponentInstanceGpu::default()),
            &[0u8; 64]
        );
        assert_eq!(bytemuck::bytes_of(&WireInstanceGpu::default()), &[0u8; 64]);
        assert_eq!(
            bytemuck::bytes_of(&CanvasUniformsGpu::default()),
            &[0u8; 112]
        );
    }

    #[test]
    fn gpu_layout_bytemuck_roundtrip() {
        let holes = [BoardHoleInstanceGpu {
            pos_mm: [12.5, -3.25],
            radius_mm: 0.8,
            z_depth: 0.1,
            group_id: 7,
            pick_id_lo: 0x2345_0007,
            pick_id_hi: 42,
            hole_flags: 0b1011,
        }];
        let bytes: &[u8] = bytemuck::cast_slice(&holes);
        assert_eq!(bytes.len(), 32);
        let back: &[BoardHoleInstanceGpu] = bytemuck::cast_slice(bytes);
        assert_eq!(back[0].pos_mm, [12.5, -3.25]);
        assert_eq!(back[0].pick_id_hi, 42);
        assert_eq!(back[0].hole_flags, 0b1011);

        let wire = WireInstanceGpu {
            bezier_p0: [0.0, 0.0],
            bezier_p1: [10.0, 5.0],
            bezier_p2: [20.0, 0.0],
            wire_radius: 0.4,
            z_depth: 0.5,
            color_rgba: [1.0, 0.0, 0.0, 1.0],
            group_id: 3,
            pick_id_lo: 1,
            pick_id_hi: 2,
            base_opacity: 0.9,
        };
        let back_wire: WireInstanceGpu =
            *bytemuck::from_bytes::<WireInstanceGpu>(bytemuck::bytes_of(&wire));
        assert_eq!(back_wire.bezier_p1, [10.0, 5.0]);
        assert_eq!(back_wire.z_depth, 0.5);
        assert_eq!(back_wire.pick_id_hi, 2);
    }
}
