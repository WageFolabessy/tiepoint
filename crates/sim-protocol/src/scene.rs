use crate::identity::{BreadboardConfig, GenEntityId, HoleCoord, ParamId};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SceneFileV1 {
    pub format_magic: [u8; 6], // *b"BBSIM1"
    pub schema_version: u16,   // 1
    pub title: String,
    pub author_notes: String,
    /// Deterministic 64-bit seed used to derive static per-component tolerance variations.
    pub scene_seed: u64,
    pub board: BreadboardConfig,
    pub components: Vec<PlacedComponent>,
    pub wires: Vec<PlacedJumperWire>,
    pub instruments: InstrumentRigState,
}

impl SceneFileV1 {
    pub const FORMAT_MAGIC: [u8; 6] = *b"BBSIM1";
    pub const SCHEMA_VERSION: u16 = 1;
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlacedComponent {
    pub id: GenEntityId,
    pub kind: ComponentKind,
    /// Body anchor position on the canvas (world millimeters) and orientation angle (radians).
    pub body_pos_mm: [f32; 2],
    pub rotation_rad: f32,
    /// Mapping of each component lead to a breadboard hole (`None` when the lead is uninserted).
    /// Board rule: each `HoleCoord` may hold at most one component lead or wire end.
    pub pin_placements: Vec<Option<HoleCoord>>,
    /// Nominal user-edited parameter values.
    pub params: Vec<(ParamId, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ComponentKind {
    ResistorCarbon,
    Potentiometer3Pin,
    CapacitorCeramic,
    CapacitorElectrolytic,
    InductorAxial,
    FuseGlass,
    SwitchTactileSpst,
    SwitchSpdt,
    BatteryDcWithEsr, // e.g., 4xAA 6 V or 9 V block battery with realistic ESR
    BenchSupplyVariableDc,
    DiodeSilicon, // e.g., 1N4148, 1N4007
    DiodeZener,
    LedIndicator, // Red, Green, Blue, Yellow, White
    BjtNpn,       // e.g., 2N2222A (E-B-C pinout), BC547 (C-B-E pinout)
    BjtPnp,       // e.g., 2N2907A, BC557
    DcMotorBrushed,
}

impl ComponentKind {
    /// All 16 component kinds, in declaration order.
    pub const ALL: [ComponentKind; 16] = [
        ComponentKind::ResistorCarbon,
        ComponentKind::Potentiometer3Pin,
        ComponentKind::CapacitorCeramic,
        ComponentKind::CapacitorElectrolytic,
        ComponentKind::InductorAxial,
        ComponentKind::FuseGlass,
        ComponentKind::SwitchTactileSpst,
        ComponentKind::SwitchSpdt,
        ComponentKind::BatteryDcWithEsr,
        ComponentKind::BenchSupplyVariableDc,
        ComponentKind::DiodeSilicon,
        ComponentKind::DiodeZener,
        ComponentKind::LedIndicator,
        ComponentKind::BjtNpn,
        ComponentKind::BjtPnp,
        ComponentKind::DcMotorBrushed,
    ];
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlacedJumperWire {
    pub id: GenEntityId,
    pub start_hole: HoleCoord,
    pub end_hole: HoleCoord,
    pub color_rgba: [u8; 4],
    /// Bezier curve bend offset (mm) so the wire automatically arcs clear of underlying hole rows.
    pub arc_bend_offset_mm: f32,
    /// Placement stacking order used to assign a unique `z` depth value.
    pub z_order: u16,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InstrumentRigState {
    pub multimeter: MultimeterBlueprint,
    pub osc_probes: Vec<OscilloscopeProbePlacement>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MultimeterDialMode {
    Off,
    DcVoltage,           // Input impedance 10 MOhm // 15 pF
    AcVoltageRms,        // Input impedance 10 MOhm // 15 pF
    ResistanceOhm,       // Limited internal test source with external voltage protection
    DcCurrent200mAFused, // mA terminal: 1.0 Ohm shunt + internal I^2*t 200 mA fuse
    DcCurrent10AUnfused, // 10 A terminal: 0.01 Ohm shunt without fuse
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultimeterBlueprint {
    pub mode: MultimeterDialMode,
    pub probe_red: Option<HoleCoord>,
    pub probe_com: Option<HoleCoord>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OscilloscopeProbePlacement {
    pub channel_id: u8, // 0..4 (CH1..CH4)
    pub signal_tip: Option<HoleCoord>,
    pub ground_clip: Option<HoleCoord>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_file_constants() {
        assert_eq!(SceneFileV1::FORMAT_MAGIC, *b"BBSIM1");
        assert_eq!(SceneFileV1::SCHEMA_VERSION, 1);
    }

    #[test]
    fn component_kind_all_has_16_unique_variants() {
        assert_eq!(ComponentKind::ALL.len(), 16);
        for (i, kind) in ComponentKind::ALL.iter().enumerate() {
            for other in &ComponentKind::ALL[i + 1..] {
                assert_ne!(kind, other);
            }
        }
    }
}
