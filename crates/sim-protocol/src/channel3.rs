use crate::identity::{GenEntityId, TopologyEpoch};

#[derive(Clone, Debug)]
pub struct VisualSnapshotBuffer {
    pub epoch: TopologyEpoch,
    pub sim_time_fs: u128,
    /// Actual simulation-to-wall-clock speed ratio (1.0 = real-time; < 1.0 = time-dilation active).
    pub effective_time_dilation: f32,
    pub multimeter_reading: MultimeterDisplaySnapshot,
    pub island_diagnostics: Vec<IslandHealthReport>,
    /// Flat per-component slice ready to upload directly to a wgpu buffer without transformation.
    pub device_visuals: Vec<DeviceVisualGpuInstance>,
}

/// 32-byte struct aligned to 16-byte WGSL rules for simulated per-component visual attributes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DeviceVisualGpuInstance {
    pub entity_index: u32,
    /// Current component body temperature in degrees Celsius.
    pub temp_celsius: f32,
    /// Normalized LED luminous emission intensity [0.0 .. 1.0+].
    pub emission_intensity: f32,
    /// DC motor mechanical rotor angle in radians [0 .. 2*PI).
    pub rotor_angle_rad: f32,
    /// Thermal stress ratio or fuse I^2*t melt fraction [0.0 .. 1.0].
    pub stress_ratio: f32,
    /// Damage bitmask: 0=Normal, 1=BurnedOpen, 2=MeltedShort, 4=FuseBlown, 8=ReverseBreakdownActive.
    pub damage_flags: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<DeviceVisualGpuInstance>() == 32);
const _: () = assert!(std::mem::align_of::<DeviceVisualGpuInstance>() == 16);
const _: () = assert!(std::mem::size_of::<DeviceVisualGpuInstance>() % 16 == 0);

#[derive(Clone, Copy, Debug, Default)]
pub struct MultimeterDisplaySnapshot {
    pub displayed_value: f64,
    pub is_overrange_ol: bool,
    pub fuse_200ma_blown: bool,
}

#[derive(Clone, Debug)]
pub struct IslandHealthReport {
    pub island_id: u16,
    pub status: IslandStatus,
    pub matrix_dim: u16,
    pub last_dt_fs: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IslandStatus {
    RunningNominal,
    RecoveryDampedOrBdf1,
    FaultPaused {
        offending_device: Option<GenEntityId>,
        code: FaultCode,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultCode {
    NewtonDivergenceAtMinDt,
    SingularJacobianMatrix,
    WatchdogBudgetExhausted,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_visual_bytemuck_cast_slice_roundtrip() {
        let instances = [
            DeviceVisualGpuInstance {
                entity_index: 42,
                temp_celsius: 37.5,
                emission_intensity: 0.75,
                rotor_angle_rad: 1.25,
                stress_ratio: 0.5,
                damage_flags: 8,
                _pad: [0, 0],
            },
            DeviceVisualGpuInstance::default(),
        ];
        let bytes: &[u8] = bytemuck::cast_slice(&instances);
        assert_eq!(bytes.len(), 2 * 32);
        let back: &[DeviceVisualGpuInstance] = bytemuck::cast_slice(bytes);
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].entity_index, 42);
        assert_eq!(back[0].temp_celsius, 37.5);
        assert_eq!(back[0].emission_intensity, 0.75);
        assert_eq!(back[0].damage_flags, 8);
        assert_eq!(
            bytemuck::bytes_of(&back[1]),
            bytemuck::bytes_of(&DeviceVisualGpuInstance::default())
        );
    }

    #[test]
    fn multimeter_snapshot_default() {
        let snapshot = MultimeterDisplaySnapshot::default();
        assert_eq!(snapshot.displayed_value, 0.0);
        assert!(!snapshot.is_overrange_ol);
        assert!(!snapshot.fuse_200ma_blown);
    }
}
