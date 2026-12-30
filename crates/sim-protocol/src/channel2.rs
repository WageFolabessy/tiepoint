use std::sync::atomic::{AtomicU64, Ordering};

/// Latest-value-wins continuous parameter slot padded to a full 64-byte cache line
/// to eliminate false sharing at 500..1000 Hz mouse polling rates.
#[repr(C, align(64))]
pub struct ContinuousParamSlot {
    pub bits: AtomicU64,
    _pad: [u8; 56],
}

const _: () = assert!(std::mem::size_of::<ContinuousParamSlot>() == 64);
const _: () = assert!(std::mem::align_of::<ContinuousParamSlot>() == 64);

impl ContinuousParamSlot {
    #[inline]
    pub const fn new() -> Self {
        Self {
            bits: AtomicU64::new(0),
            _pad: [0; 56],
        }
    }

    #[inline]
    pub fn store_f64(&self, val: f64) {
        self.bits.store(val.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn load_f64(&self) -> f64 {
        f64::from_bits(self.bits.load(Ordering::Relaxed))
    }
}

impl Default for ContinuousParamSlot {
    fn default() -> Self {
        Self::new()
    }
}

/// First-order low-pass filter state on Core (tau ~ 1..2 ms) to suppress step discontinuities.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmoothedParamState {
    pub slot_index: u16,
    pub _pad: [u16; 3],
    pub current_filtered: f64,
    pub tau_sec: f64,
}

const _: () = assert!(std::mem::size_of::<SmoothedParamState>() == 24);
const _: () = assert!(std::mem::align_of::<SmoothedParamState>() == 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_store_load_f64_roundtrip() {
        let slot = ContinuousParamSlot::new();
        for value in [
            0.0,
            -0.0,
            0.5,
            -1.25,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            slot.store_f64(value);
            assert_eq!(slot.load_f64().to_bits(), value.to_bits());
        }
        let nan_bits = 0x7FF8_0000_0000_0001u64;
        slot.store_f64(f64::from_bits(nan_bits));
        assert_eq!(slot.load_f64().to_bits(), nan_bits);
    }

    #[test]
    fn slot_default_is_zero_bits() {
        let slot = ContinuousParamSlot::default();
        assert_eq!(slot.load_f64().to_bits(), 0.0f64.to_bits());
    }
}
