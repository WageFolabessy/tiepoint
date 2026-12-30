/// SlotMap-based entity identity (8 bytes) to prevent cross-thread ABA bugs.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GenEntityId {
    pub index: u32,
    pub generation: u32,
}

/// Identifies a specific subpart on an entity (0 = main body, 1..=N = pin 1..N).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SubPartId(pub u16);

/// Composite 64-bit identity for fast CPU hit-testing and GPU object highlighting.
/// Bits [63..32]: entity index (u32), Bits [31..16]: generation_low16 (u16),
/// Bits [15..0]: sub_part_id (u16).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PickId(pub u64);

impl PickId {
    #[inline]
    pub const fn pack(entity: GenEntityId, sub_part: SubPartId) -> Self {
        let hi = (entity.index as u64) << 32;
        let mid = ((entity.generation & 0xFFFF) as u64) << 16;
        let lo = sub_part.0 as u64;
        Self(hi | mid | lo)
    }

    /// Returns `[low, high]`: index 0 is the low 32 bits (sub-part +
    /// generation_low16), index 1 is the high 32 bits (entity index).
    /// This matches the `pick_id_lo` / `pick_id_hi` GPU fields.
    #[inline]
    pub const fn to_u32_pair(self) -> [u32; 2] {
        [self.0 as u32, (self.0 >> 32) as u32]
    }

    #[inline]
    pub const fn entity_index(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    pub const fn generation_low16(self) -> u16 {
        ((self.0 >> 16) & 0xFFFF) as u16
    }

    #[inline]
    pub const fn sub_part(self) -> SubPartId {
        SubPartId((self.0 & 0xFFFF) as u16)
    }
}

/// Monotonic topology version counter incremented whenever Host publishes a new TopologyPatch.
#[repr(transparent)]
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct TopologyEpoch(pub u64);

/// Numeric component parameter ID for the Inspector schema and AtomicU64 slot table.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ParamId(pub u16);

/// Physical netlist node identity that remains STABLE across `TopologyPatch` deltas
/// (no renumbering).
/// - `0..126`   : 126 breadboard terminal strips (col * 2 + half_row).
/// - `126..134` : 8 MB-102 power rail half-segments (4 rails x left/right).
/// - `>= 134`   : persistent nodes for floating pins or virtual instrument/internal nodes.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct NetId(pub u32);

impl NetId {
    pub const TERMINAL_STRIP_COUNT: u32 = 126;
    pub const POWER_RAIL_FIRST: u32 = 126;
    pub const POWER_RAIL_COUNT: u32 = 8;
    pub const DYNAMIC_FIRST: u32 = 134;

    #[inline]
    pub const fn is_terminal_strip(self) -> bool {
        self.0 < Self::TERMINAL_STRIP_COUNT
    }

    #[inline]
    pub const fn is_power_rail(self) -> bool {
        self.0 >= Self::POWER_RAIL_FIRST && self.0 < Self::DYNAMIC_FIRST
    }

    #[inline]
    pub const fn is_dynamic(self) -> bool {
        self.0 >= Self::DYNAMIC_FIRST
    }

    /// Terminal strip for column `col` (0..63) and `half_row` (0 = rows A..E,
    /// 1 = rows F..J). Returns `None` for out-of-range inputs.
    #[inline]
    pub const fn terminal_strip(col: u8, half_row: u8) -> Option<Self> {
        if col < 63 && half_row <= 1 {
            Some(Self((col as u32) * 2 + half_row as u32))
        } else {
            None
        }
    }

    /// Unsplit power-rail net for `rail_band` (0..4): `126..130`.
    #[inline]
    pub const fn power_rail_unsplit(rail_band: u8) -> Option<Self> {
        if rail_band < 4 {
            Some(Self(Self::POWER_RAIL_FIRST + rail_band as u32))
        } else {
            None
        }
    }

    /// Split power-rail net for `rail_band` (0..4): left half maps to `126..130`,
    /// right half (`right == true`) maps to `130..134`.
    #[inline]
    pub const fn power_rail_split(rail_band: u8, right: bool) -> Option<Self> {
        if rail_band < 4 {
            if right {
                Some(Self(130 + rail_band as u32))
            } else {
                Some(Self(Self::POWER_RAIL_FIRST + rail_band as u32))
            }
        } else {
            None
        }
    }

    /// Canonical net for a physical hole. Terminal strips use `col * 2 + half_row`
    /// where `half_row` is 0 for rows 0..5 (A..E) and 1 for rows 5..10 (F..J).
    /// Power rails map the left/unsplit half (`hole_idx < 25` or
    /// `!split_power_rails_mid`) to `126 + rail_band` and the split right half
    /// (`split_power_rails_mid && hole_idx >= 25`) to `130 + rail_band`.
    /// Returns `None` for holes failing [`HoleCoord::is_valid`].
    #[inline]
    pub const fn from_hole(hole: HoleCoord, split_power_rails_mid: bool) -> Option<Self> {
        match hole {
            HoleCoord::TerminalStrip { col, row } => {
                if col < 63 && row < 10 {
                    let half_row = if row >= 5 { 1 } else { 0 };
                    Some(Self((col as u32) * 2 + half_row))
                } else {
                    None
                }
            }
            HoleCoord::PowerRail {
                rail_band,
                hole_idx,
            } => {
                if rail_band < 4 && hole_idx < 50 {
                    if split_power_rails_mid && hole_idx >= 25 {
                        Some(Self(130 + rail_band as u32))
                    } else {
                        Some(Self(Self::POWER_RAIL_FIRST + rail_band as u32))
                    }
                } else {
                    None
                }
            }
        }
    }
}

/// Physical hole coordinate on an 830-hole breadboard (MB-102 physical standard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum HoleCoord {
    /// Terminal strip area: `col` 0..63 (physical columns 1..=63), `row` 0..5 (A..=E)
    /// or 5..10 (F..=J). Total = 63 columns x 10 rows = 630 holes (126 terminal
    /// strips @ 5 holes each).
    TerminalStrip { col: u8, row: u8 },
    /// Power rail area: `rail_band` 0 (Top +), 1 (Top -), 2 (Bottom +), 3 (Bottom -);
    /// `hole_idx` 0..50 (10 groups @ 5 holes per rail row; 4 x 50 = 200 rail holes).
    /// The mid-board split between `hole_idx` 24 and 25 aligns physically between
    /// terminal columns 30 and 31.
    PowerRail { rail_band: u8, hole_idx: u8 },
}

impl HoleCoord {
    /// True iff the coordinate lies inside the 830-hole MB-102 layout:
    /// 63 x 10 terminal holes plus 4 x 50 rail holes.
    #[inline]
    pub const fn is_valid(self) -> bool {
        match self {
            Self::TerminalStrip { col, row } => col < 63 && row < 10,
            Self::PowerRail {
                rail_band,
                hole_idx,
            } => rail_band < 4 && hole_idx < 50,
        }
    }
}

/// Physical configuration parameters for the 830-hole breadboard.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct BreadboardConfig {
    /// When `true`, all four power rails (+/-) split at the center of the board
    /// (between `hole_idx` 0..25 and 25..50, aligned between columns 30 and 31
    /// like the MB-102 variant), forming 8 rail segments.
    pub split_power_rails_mid: bool,
    /// Spring-clip contact resistance per hole (default: 0.08 Ohm, range 0.05..0.10 Ohm).
    pub contact_resistance_ohm: f64,
    /// Parasitic capacitance between physically adjacent active terminal strips
    /// (default: 3.5e-12 F).
    pub adjacent_strip_cap_f: f64,
}

impl Default for BreadboardConfig {
    fn default() -> Self {
        Self {
            split_power_rails_mid: false,
            contact_resistance_ohm: 0.08,
            adjacent_strip_cap_f: 3.5e-12,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn pick_id_pack_unpack_roundtrip() {
        let entity = GenEntityId {
            index: 0xDEAD_BEEF,
            generation: 0x1_2345,
        };
        let id = PickId::pack(entity, SubPartId(7));
        assert_eq!(id.entity_index(), 0xDEAD_BEEF);
        assert_eq!(id.generation_low16(), 0x2345);
        assert_eq!(id.sub_part(), SubPartId(7));
        assert_eq!(id.to_u32_pair(), [7 | (0x2345 << 16), 0xDEAD_BEEF]);
        assert_eq!(PickId::pack(entity, SubPartId(7)), id);
    }

    #[test]
    fn hole_coord_is_valid_boundaries() {
        assert!(HoleCoord::TerminalStrip { col: 0, row: 0 }.is_valid());
        assert!(HoleCoord::TerminalStrip { col: 62, row: 9 }.is_valid());
        assert!(!HoleCoord::TerminalStrip { col: 63, row: 0 }.is_valid());
        assert!(!HoleCoord::TerminalStrip { col: 0, row: 10 }.is_valid());
        assert!(
            HoleCoord::PowerRail {
                rail_band: 0,
                hole_idx: 0
            }
            .is_valid()
        );
        assert!(
            HoleCoord::PowerRail {
                rail_band: 3,
                hole_idx: 49
            }
            .is_valid()
        );
        assert!(
            !HoleCoord::PowerRail {
                rail_band: 4,
                hole_idx: 0
            }
            .is_valid()
        );
        assert!(
            !HoleCoord::PowerRail {
                rail_band: 0,
                hole_idx: 50
            }
            .is_valid()
        );
    }

    #[test]
    fn hole_coord_total_count_is_830() {
        let mut count = 0usize;
        for col in 0..63u8 {
            for row in 0..10u8 {
                assert!(HoleCoord::TerminalStrip { col, row }.is_valid());
                count += 1;
            }
        }
        for rail_band in 0..4u8 {
            for hole_idx in 0..50u8 {
                assert!(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx
                    }
                    .is_valid()
                );
                count += 1;
            }
        }
        assert_eq!(count, 830);
    }

    #[test]
    fn net_id_range_predicates() {
        assert!(NetId(0).is_terminal_strip());
        assert!(NetId(125).is_terminal_strip());
        assert!(!NetId(126).is_terminal_strip());
        assert!(NetId(126).is_power_rail());
        assert!(NetId(133).is_power_rail());
        assert!(!NetId(134).is_power_rail());
        assert!(NetId(134).is_dynamic());
        assert!(NetId(u32::MAX).is_dynamic());
    }

    #[test]
    fn net_id_constructors() {
        assert_eq!(NetId::terminal_strip(62, 1), Some(NetId(125)));
        assert_eq!(NetId::terminal_strip(0, 0), Some(NetId(0)));
        assert_eq!(NetId::terminal_strip(63, 0), None);
        assert_eq!(NetId::terminal_strip(0, 2), None);
        assert_eq!(NetId::power_rail_unsplit(3), Some(NetId(129)));
        assert_eq!(NetId::power_rail_unsplit(4), None);
        assert_eq!(NetId::power_rail_split(3, false), Some(NetId(129)));
        assert_eq!(NetId::power_rail_split(3, true), Some(NetId(133)));
    }

    #[test]
    fn net_id_from_hole_unsplit_covers_130_nets() {
        let mut nets = HashSet::new();
        for col in 0..63u8 {
            for row in 0..10u8 {
                let net = NetId::from_hole(HoleCoord::TerminalStrip { col, row }, false)
                    .expect("valid terminal hole");
                nets.insert(net);
            }
        }
        for rail_band in 0..4u8 {
            for hole_idx in 0..50u8 {
                let net = NetId::from_hole(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx,
                    },
                    false,
                )
                .expect("valid rail hole");
                nets.insert(net);
            }
        }
        assert_eq!(nets.len(), 130);
        assert!(nets.iter().all(|net| net.0 < 130));
        for expected in 0..130u32 {
            assert!(nets.contains(&NetId(expected)), "missing NetId({expected})");
        }
    }

    #[test]
    fn net_id_from_hole_split_covers_134_nets() {
        let mut nets = HashSet::new();
        for col in 0..63u8 {
            for row in 0..10u8 {
                let net = NetId::from_hole(HoleCoord::TerminalStrip { col, row }, true)
                    .expect("valid terminal hole");
                nets.insert(net);
            }
        }
        for rail_band in 0..4u8 {
            for hole_idx in 0..50u8 {
                let net = NetId::from_hole(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx,
                    },
                    true,
                )
                .expect("valid rail hole");
                nets.insert(net);
            }
            // Left half (hole_idx < 25) maps to 126 + rail_band, right half to 130 + rail_band.
            assert_eq!(
                NetId::from_hole(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx: 24
                    },
                    true
                ),
                Some(NetId(126 + u32::from(rail_band)))
            );
            assert_eq!(
                NetId::from_hole(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx: 25
                    },
                    true
                ),
                Some(NetId(130 + u32::from(rail_band)))
            );
            // Unsplit mode collapses both halves to 126 + rail_band.
            assert_eq!(
                NetId::from_hole(
                    HoleCoord::PowerRail {
                        rail_band,
                        hole_idx: 49
                    },
                    false
                ),
                Some(NetId(126 + u32::from(rail_band)))
            );
        }
        assert_eq!(nets.len(), 134);
        assert!(nets.iter().all(|net| net.0 < 134));
        for expected in 0..134u32 {
            assert!(nets.contains(&NetId(expected)), "missing NetId({expected})");
        }
    }

    #[test]
    fn net_id_from_hole_rejects_invalid() {
        assert_eq!(
            NetId::from_hole(HoleCoord::TerminalStrip { col: 63, row: 0 }, false),
            None
        );
        assert_eq!(
            NetId::from_hole(
                HoleCoord::PowerRail {
                    rail_band: 4,
                    hole_idx: 0
                },
                true
            ),
            None
        );
    }

    #[test]
    fn breadboard_config_default_values() {
        let config = BreadboardConfig::default();
        assert!(!config.split_power_rails_mid);
        assert_eq!(config.contact_resistance_ohm, 0.08);
        assert_eq!(config.adjacent_strip_cap_f, 3.5e-12);
    }
}
