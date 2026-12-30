use crate::identity::{GenEntityId, ParamId, TopologyEpoch};
use crate::scene::ComponentKind;

#[derive(Clone, Debug)]
pub struct ComponentParamSchema {
    pub kind: ComponentKind,
    pub fields: &'static [ParamFieldSpec],
}

#[derive(Clone, Copy, Debug)]
pub struct ParamFieldSpec {
    pub param_id: ParamId,
    pub name: &'static str,
    pub unit: &'static str,
    pub min_val: f64,
    pub max_val: f64,
    pub default_val: f64,
    pub is_continuous_slider: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DiscreteParamUpdate {
    pub epoch: TopologyEpoch,
    pub entity_id: GenEntityId,
    pub param_id: ParamId,
    pub _pad: [u8; 6],
    pub value: f64,
}

const _: () = assert!(std::mem::size_of::<DiscreteParamUpdate>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DiscreteParamReadback {
    pub epoch: TopologyEpoch,
    pub entity_id: GenEntityId,
    pub param_id: ParamId,
    pub _pad: [u8; 6],
    pub value: f64,
}

const _: () = assert!(std::mem::size_of::<DiscreteParamReadback>() == 32);

/// Globally unique `ParamId` constants, grouped by component kind (multiples of 10
/// per kind leave room for future fields).
pub mod param_ids {
    use crate::identity::ParamId;

    pub const RESISTOR_RESISTANCE_OHM: ParamId = ParamId(1);
    pub const RESISTOR_POWER_RATING_W: ParamId = ParamId(2);

    pub const POT_TOTAL_RESISTANCE_OHM: ParamId = ParamId(10);
    pub const POT_WIPER_POSITION: ParamId = ParamId(11);

    pub const CAP_CERAMIC_CAPACITANCE_F: ParamId = ParamId(20);

    pub const CAP_ELECTROLYTIC_CAPACITANCE_F: ParamId = ParamId(30);
    pub const CAP_ELECTROLYTIC_RATED_VOLTAGE_V: ParamId = ParamId(31);
    pub const CAP_ELECTROLYTIC_ESR_OHM: ParamId = ParamId(32);

    pub const INDUCTOR_INDUCTANCE_H: ParamId = ParamId(40);
    pub const INDUCTOR_SERIES_RESISTANCE_OHM: ParamId = ParamId(41);

    pub const FUSE_RATED_CURRENT_A: ParamId = ParamId(50);
    pub const FUSE_I2T_MELT_A2S: ParamId = ParamId(51);

    pub const SWITCH_TACTILE_CLOSED: ParamId = ParamId(60);
    pub const SWITCH_SPDT_THROW: ParamId = ParamId(70);

    pub const BATTERY_NOMINAL_VOLTAGE_V: ParamId = ParamId(80);
    pub const BATTERY_SERIES_RESISTANCE_OHM: ParamId = ParamId(81);

    pub const BENCH_OUTPUT_VOLTAGE_V: ParamId = ParamId(90);
    pub const BENCH_CURRENT_LIMIT_A: ParamId = ParamId(91);
    pub const BENCH_SERIES_RESISTANCE_OHM: ParamId = ParamId(92);

    pub const DIODE_SILICON_MODEL_PRESET: ParamId = ParamId(100);
    pub const DIODE_SILICON_SATURATION_CURRENT_A: ParamId = ParamId(101);
    pub const DIODE_SILICON_IDEALITY_FACTOR: ParamId = ParamId(102);
    pub const DIODE_SILICON_SERIES_RESISTANCE_OHM: ParamId = ParamId(103);
    pub const DIODE_SILICON_BREAKDOWN_VOLTAGE_V: ParamId = ParamId(104);

    pub const DIODE_ZENER_ZENER_VOLTAGE_V: ParamId = ParamId(110);
    pub const DIODE_ZENER_SATURATION_CURRENT_A: ParamId = ParamId(111);
    pub const DIODE_ZENER_SERIES_RESISTANCE_OHM: ParamId = ParamId(112);
    pub const DIODE_ZENER_IDEALITY_FACTOR: ParamId = ParamId(113);

    pub const LED_FORWARD_VOLTAGE_V: ParamId = ParamId(120);
    pub const LED_NOMINAL_CURRENT_A: ParamId = ParamId(121);
    pub const LED_SERIES_RESISTANCE_OHM: ParamId = ParamId(122);
    pub const LED_REVERSE_BREAKDOWN_V: ParamId = ParamId(123);
    pub const LED_COLOR_CODE: ParamId = ParamId(124);

    pub const BJT_NPN_MODEL_PRESET: ParamId = ParamId(130);
    pub const BJT_NPN_BETA_FORWARD: ParamId = ParamId(131);
    pub const BJT_NPN_SATURATION_CURRENT_A: ParamId = ParamId(132);
    pub const BJT_NPN_BASE_RESISTANCE_OHM: ParamId = ParamId(133);
    pub const BJT_NPN_COLLECTOR_RESISTANCE_OHM: ParamId = ParamId(134);
    pub const BJT_NPN_EMITTER_RESISTANCE_OHM: ParamId = ParamId(135);
    pub const BJT_NPN_BV_EBO_V: ParamId = ParamId(136);

    pub const BJT_PNP_MODEL_PRESET: ParamId = ParamId(140);
    pub const BJT_PNP_BETA_FORWARD: ParamId = ParamId(141);
    pub const BJT_PNP_SATURATION_CURRENT_A: ParamId = ParamId(142);
    pub const BJT_PNP_BASE_RESISTANCE_OHM: ParamId = ParamId(143);
    pub const BJT_PNP_COLLECTOR_RESISTANCE_OHM: ParamId = ParamId(144);
    pub const BJT_PNP_EMITTER_RESISTANCE_OHM: ParamId = ParamId(145);
    pub const BJT_PNP_BV_EBO_V: ParamId = ParamId(146);

    pub const MOTOR_ARMATURE_RESISTANCE_OHM: ParamId = ParamId(150);
    pub const MOTOR_ARMATURE_INDUCTANCE_H: ParamId = ParamId(151);
    pub const MOTOR_PARASITIC_CAPACITANCE_F: ParamId = ParamId(152);
    pub const MOTOR_TORQUE_CONSTANT_KT: ParamId = ParamId(153);
    pub const MOTOR_BACK_EMF_CONSTANT_KE: ParamId = ParamId(154);
    pub const MOTOR_ROTOR_INERTIA_KG_M2: ParamId = ParamId(155);
    pub const MOTOR_VISCOUS_DAMPING_N_M_S_PER_RAD: ParamId = ParamId(156);
    pub const MOTOR_ARC_VOLTAGE_V: ParamId = ParamId(157);
}

const fn spec(
    param_id: ParamId,
    name: &'static str,
    unit: &'static str,
    min_val: f64,
    max_val: f64,
    default_val: f64,
    is_continuous_slider: bool,
) -> ParamFieldSpec {
    ParamFieldSpec {
        param_id,
        name,
        unit,
        min_val,
        max_val,
        default_val,
        is_continuous_slider,
    }
}

static RESISTOR_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::RESISTOR_RESISTANCE_OHM,
        "resistance_ohm",
        "ohm",
        0.1,
        1e8,
        1000.0,
        false,
    ),
    spec(
        param_ids::RESISTOR_POWER_RATING_W,
        "power_rating_w",
        "W",
        0.0625,
        5.0,
        0.25,
        false,
    ),
];

static POTENTIOMETER_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::POT_TOTAL_RESISTANCE_OHM,
        "total_resistance_ohm",
        "ohm",
        100.0,
        1e6,
        1e4,
        false,
    ),
    spec(
        param_ids::POT_WIPER_POSITION,
        "wiper_position",
        "",
        0.0,
        1.0,
        0.5,
        true,
    ),
];

static CAPACITOR_CERAMIC_FIELDS: &[ParamFieldSpec] = &[spec(
    param_ids::CAP_CERAMIC_CAPACITANCE_F,
    "capacitance_f",
    "F",
    1e-12,
    1e-5,
    1e-7,
    false,
)];

static CAPACITOR_ELECTROLYTIC_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::CAP_ELECTROLYTIC_CAPACITANCE_F,
        "capacitance_f",
        "F",
        1e-6,
        1e-2,
        1e-4,
        false,
    ),
    spec(
        param_ids::CAP_ELECTROLYTIC_RATED_VOLTAGE_V,
        "rated_voltage_v",
        "V",
        3.3,
        400.0,
        16.0,
        false,
    ),
    spec(
        param_ids::CAP_ELECTROLYTIC_ESR_OHM,
        "esr_ohm",
        "ohm",
        0.05,
        5.0,
        0.5,
        false,
    ),
];

static INDUCTOR_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::INDUCTOR_INDUCTANCE_H,
        "inductance_h",
        "H",
        1e-7,
        10.0,
        1e-3,
        false,
    ),
    spec(
        param_ids::INDUCTOR_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.01,
        500.0,
        0.5,
        false,
    ),
];

static FUSE_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::FUSE_RATED_CURRENT_A,
        "rated_current_a",
        "A",
        0.1,
        30.0,
        0.2,
        false,
    ),
    spec(
        param_ids::FUSE_I2T_MELT_A2S,
        "i2t_melt_a2s",
        "A^2 s",
        0.001,
        10.0,
        0.016,
        false,
    ),
];

static SWITCH_TACTILE_FIELDS: &[ParamFieldSpec] = &[spec(
    param_ids::SWITCH_TACTILE_CLOSED,
    "closed",
    "",
    0.0,
    1.0,
    0.0,
    false,
)];

static SWITCH_SPDT_FIELDS: &[ParamFieldSpec] = &[spec(
    param_ids::SWITCH_SPDT_THROW,
    "throw",
    "",
    0.0,
    1.0,
    0.0,
    false,
)];

static BATTERY_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::BATTERY_NOMINAL_VOLTAGE_V,
        "nominal_voltage_v",
        "V",
        1.5,
        12.0,
        9.0,
        false,
    ),
    spec(
        param_ids::BATTERY_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.5,
        3.0,
        1.0,
        false,
    ),
];

static BENCH_SUPPLY_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::BENCH_OUTPUT_VOLTAGE_V,
        "output_voltage_v",
        "V",
        0.0,
        30.0,
        5.0,
        true,
    ),
    spec(
        param_ids::BENCH_CURRENT_LIMIT_A,
        "current_limit_a",
        "A",
        0.01,
        5.0,
        1.0,
        false,
    ),
    spec(
        param_ids::BENCH_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.5,
        3.0,
        1.0,
        false,
    ),
];

static DIODE_SILICON_FIELDS: &[ParamFieldSpec] = &[
    // model_preset: 0 = 1N4148, 1 = 1N4007.
    spec(
        param_ids::DIODE_SILICON_MODEL_PRESET,
        "model_preset",
        "",
        0.0,
        1.0,
        0.0,
        false,
    ),
    spec(
        param_ids::DIODE_SILICON_SATURATION_CURRENT_A,
        "saturation_current_a",
        "A",
        1e-15,
        1e-8,
        1e-14,
        false,
    ),
    spec(
        param_ids::DIODE_SILICON_IDEALITY_FACTOR,
        "ideality_factor",
        "",
        1.0,
        2.0,
        1.0,
        false,
    ),
    spec(
        param_ids::DIODE_SILICON_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.1,
        100.0,
        1.0,
        false,
    ),
    spec(
        param_ids::DIODE_SILICON_BREAKDOWN_VOLTAGE_V,
        "breakdown_voltage_v",
        "V",
        10.0,
        400.0,
        100.0,
        false,
    ),
];

static DIODE_ZENER_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::DIODE_ZENER_ZENER_VOLTAGE_V,
        "zener_voltage_v",
        "V",
        2.4,
        100.0,
        5.1,
        false,
    ),
    spec(
        param_ids::DIODE_ZENER_SATURATION_CURRENT_A,
        "saturation_current_a",
        "A",
        1e-15,
        1e-8,
        1e-14,
        false,
    ),
    spec(
        param_ids::DIODE_ZENER_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.1,
        100.0,
        1.0,
        false,
    ),
    spec(
        param_ids::DIODE_ZENER_IDEALITY_FACTOR,
        "ideality_factor",
        "",
        1.0,
        2.0,
        1.0,
        false,
    ),
];

static LED_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::LED_FORWARD_VOLTAGE_V,
        "forward_voltage_v",
        "V",
        1.6,
        3.6,
        2.0,
        false,
    ),
    spec(
        param_ids::LED_NOMINAL_CURRENT_A,
        "nominal_current_a",
        "A",
        0.001,
        0.03,
        0.01,
        false,
    ),
    spec(
        param_ids::LED_SERIES_RESISTANCE_OHM,
        "series_resistance_ohm",
        "ohm",
        0.1,
        100.0,
        2.0,
        false,
    ),
    spec(
        param_ids::LED_REVERSE_BREAKDOWN_V,
        "reverse_breakdown_v",
        "V",
        3.0,
        15.0,
        5.0,
        false,
    ),
    // color_code: 0 = Red, 1 = Green, 2 = Blue, 3 = Yellow, 4 = White.
    spec(
        param_ids::LED_COLOR_CODE,
        "color_code",
        "",
        0.0,
        4.0,
        0.0,
        false,
    ),
];

static BJT_NPN_FIELDS: &[ParamFieldSpec] = &[
    // model_preset: 0 = 2N2222A [E-B-C], 1 = BC547 [C-B-E].
    spec(
        param_ids::BJT_NPN_MODEL_PRESET,
        "model_preset",
        "",
        0.0,
        1.0,
        0.0,
        false,
    ),
    spec(
        param_ids::BJT_NPN_BETA_FORWARD,
        "beta_forward",
        "",
        10.0,
        400.0,
        100.0,
        false,
    ),
    spec(
        param_ids::BJT_NPN_SATURATION_CURRENT_A,
        "saturation_current_a",
        "A",
        1e-18,
        1e-12,
        5e-14,
        false,
    ),
    spec(
        param_ids::BJT_NPN_BASE_RESISTANCE_OHM,
        "base_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_NPN_COLLECTOR_RESISTANCE_OHM,
        "collector_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_NPN_EMITTER_RESISTANCE_OHM,
        "emitter_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_NPN_BV_EBO_V,
        "bv_ebo_v",
        "V",
        5.0,
        7.5,
        6.0,
        false,
    ),
];

static BJT_PNP_FIELDS: &[ParamFieldSpec] = &[
    // model_preset: 0 = 2N2907A [E-B-C], 1 = BC557 [C-B-E].
    spec(
        param_ids::BJT_PNP_MODEL_PRESET,
        "model_preset",
        "",
        0.0,
        1.0,
        0.0,
        false,
    ),
    spec(
        param_ids::BJT_PNP_BETA_FORWARD,
        "beta_forward",
        "",
        10.0,
        400.0,
        100.0,
        false,
    ),
    spec(
        param_ids::BJT_PNP_SATURATION_CURRENT_A,
        "saturation_current_a",
        "A",
        1e-18,
        1e-12,
        5e-14,
        false,
    ),
    spec(
        param_ids::BJT_PNP_BASE_RESISTANCE_OHM,
        "base_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_PNP_COLLECTOR_RESISTANCE_OHM,
        "collector_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_PNP_EMITTER_RESISTANCE_OHM,
        "emitter_resistance_ohm",
        "ohm",
        0.0,
        100.0,
        10.0,
        false,
    ),
    spec(
        param_ids::BJT_PNP_BV_EBO_V,
        "bv_ebo_v",
        "V",
        5.0,
        7.5,
        6.0,
        false,
    ),
];

static DC_MOTOR_FIELDS: &[ParamFieldSpec] = &[
    spec(
        param_ids::MOTOR_ARMATURE_RESISTANCE_OHM,
        "armature_resistance_ohm",
        "ohm",
        0.5,
        20.0,
        3.0,
        false,
    ),
    spec(
        param_ids::MOTOR_ARMATURE_INDUCTANCE_H,
        "armature_inductance_h",
        "H",
        10e-6,
        5e-3,
        200e-6,
        false,
    ),
    spec(
        param_ids::MOTOR_PARASITIC_CAPACITANCE_F,
        "parasitic_capacitance_f",
        "F",
        20e-12,
        50e-12,
        30e-12,
        false,
    ),
    spec(
        param_ids::MOTOR_TORQUE_CONSTANT_KT,
        "torque_constant_kt",
        "N m/A",
        0.001,
        0.1,
        0.01,
        false,
    ),
    spec(
        param_ids::MOTOR_BACK_EMF_CONSTANT_KE,
        "back_emf_constant_ke",
        "V s/rad",
        0.001,
        0.1,
        0.01,
        false,
    ),
    spec(
        param_ids::MOTOR_ROTOR_INERTIA_KG_M2,
        "rotor_inertia_kg_m2",
        "kg m^2",
        1e-6,
        1e-3,
        1e-5,
        false,
    ),
    spec(
        param_ids::MOTOR_VISCOUS_DAMPING_N_M_S_PER_RAD,
        "viscous_damping_n_m_s_per_rad",
        "N m s/rad",
        1e-6,
        1e-2,
        1e-4,
        false,
    ),
    spec(
        param_ids::MOTOR_ARC_VOLTAGE_V,
        "arc_voltage_v",
        "V",
        45.0,
        80.0,
        60.0,
        false,
    ),
];

impl ComponentKind {
    /// Static parameter schema for this kind. At most one field per kind is a
    /// continuous slider (MVP rule).
    pub const fn param_schema(self) -> ComponentParamSchema {
        let fields = match self {
            ComponentKind::ResistorCarbon => RESISTOR_FIELDS,
            ComponentKind::Potentiometer3Pin => POTENTIOMETER_FIELDS,
            ComponentKind::CapacitorCeramic => CAPACITOR_CERAMIC_FIELDS,
            ComponentKind::CapacitorElectrolytic => CAPACITOR_ELECTROLYTIC_FIELDS,
            ComponentKind::InductorAxial => INDUCTOR_FIELDS,
            ComponentKind::FuseGlass => FUSE_FIELDS,
            ComponentKind::SwitchTactileSpst => SWITCH_TACTILE_FIELDS,
            ComponentKind::SwitchSpdt => SWITCH_SPDT_FIELDS,
            ComponentKind::BatteryDcWithEsr => BATTERY_FIELDS,
            ComponentKind::BenchSupplyVariableDc => BENCH_SUPPLY_FIELDS,
            ComponentKind::DiodeSilicon => DIODE_SILICON_FIELDS,
            ComponentKind::DiodeZener => DIODE_ZENER_FIELDS,
            ComponentKind::LedIndicator => LED_FIELDS,
            ComponentKind::BjtNpn => BJT_NPN_FIELDS,
            ComponentKind::BjtPnp => BJT_PNP_FIELDS,
            ComponentKind::DcMotorBrushed => DC_MOTOR_FIELDS,
        };
        ComponentParamSchema { kind: self, fields }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn discrete_param_value_offset_is_24() {
        assert_eq!(std::mem::offset_of!(DiscreteParamUpdate, value), 24);
        assert_eq!(std::mem::offset_of!(DiscreteParamReadback, value), 24);
    }

    #[test]
    fn param_schema_covers_all_16_kinds() {
        for kind in ComponentKind::ALL {
            let schema = kind.param_schema();
            assert_eq!(schema.kind, kind);
            assert!(!schema.fields.is_empty(), "{kind:?} has no fields");
        }
    }

    #[test]
    fn param_schema_at_most_one_continuous_slider_per_kind() {
        for kind in ComponentKind::ALL {
            let sliders = kind
                .param_schema()
                .fields
                .iter()
                .filter(|field| field.is_continuous_slider)
                .count();
            assert!(sliders <= 1, "{kind:?} has {sliders} continuous sliders");
        }
    }

    #[test]
    fn param_schema_ids_globally_unique() {
        let mut seen = HashSet::new();
        for kind in ComponentKind::ALL {
            for field in kind.param_schema().fields {
                assert!(
                    seen.insert(field.param_id),
                    "duplicate ParamId {:?} ({:?})",
                    field.param_id,
                    kind
                );
            }
        }
    }

    #[test]
    fn param_schema_defaults_within_min_max() {
        for kind in ComponentKind::ALL {
            for field in kind.param_schema().fields {
                assert!(
                    field.min_val < field.max_val,
                    "{kind:?} field {:?} has min >= max",
                    field.param_id
                );
                assert!(
                    field.default_val >= field.min_val && field.default_val <= field.max_val,
                    "{kind:?} field {:?} default {} outside [{}, {}]",
                    field.param_id,
                    field.default_val,
                    field.min_val,
                    field.max_val
                );
            }
        }
    }

    #[test]
    fn resistor_range_covers_ohmmeter_values() {
        let schema = ComponentKind::ResistorCarbon.param_schema();
        let resistance = schema
            .fields
            .iter()
            .find(|field| field.param_id == param_ids::RESISTOR_RESISTANCE_OHM)
            .expect("resistance field");
        assert_eq!(resistance.min_val, 0.1);
        assert_eq!(resistance.max_val, 1e8);
        assert_eq!(resistance.default_val, 1000.0);
        assert!(2.2e6 >= resistance.min_val && 2.2e6 <= resistance.max_val);
        assert!(1e7 >= resistance.min_val && 1e7 <= resistance.max_val);
    }

    #[test]
    fn led_schema_has_no_saturation_current() {
        let schema = ComponentKind::LedIndicator.param_schema();
        assert_eq!(schema.fields.len(), 5);
        assert!(
            schema
                .fields
                .iter()
                .all(|field| field.name != "saturation_current_a")
        );
    }
}
