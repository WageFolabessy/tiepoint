use crate::identity::TopologyEpoch;

/// Pre-aggregated sample bucket with explicit duration span (exact 32 bytes, #[repr(C)]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySpanBucket {
    /// Bucket start timestamp in femtoseconds.
    pub t_start_fs: u128,
    /// Bucket duration span in femtoseconds (doubles on every 2:1 hierarchical compaction).
    pub dt_span_fs: u64,
    /// Signal min/max envelope over [t_start_fs, t_start_fs + dt_span_fs].
    pub min_val: f32,
    pub max_val: f32,
}

const _: () = assert!(std::mem::size_of::<TelemetrySpanBucket>() == 32);
const _: () = assert!(std::mem::align_of::<TelemetrySpanBucket>() == 16);

/// Telemetry packet transferred across SPSC `rtrb` (exact 48 bytes, zero implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TelemetryPacket {
    pub epoch: TopologyEpoch,
    pub channel_id: u8,
    pub _pad: [u8; 7],
    pub bucket: TelemetrySpanBucket,
}

const _: () = assert!(std::mem::size_of::<TelemetryPacket>() == 48);
const _: () = assert!(std::mem::align_of::<TelemetryPacket>() == 16);
const _: () = assert!(std::mem::size_of::<TelemetryPacket>() % 16 == 0);

/// Thread-local staging ring owned exclusively by Core (`CAP` even power of two, e.g., 4096).
/// Heap-allocated once per oscilloscope channel (`[Box<LocalCompactionRing<4096>>; 4]`) to stay
/// safe from Windows stack limits, absorbing samples when SPSC fills during OS modal loops
/// without touching the Host consumer pointer.
pub struct LocalCompactionRing<const CAP: usize> {
    pub buf: [TelemetrySpanBucket; CAP],
    pub head: usize,
    pub len: usize,
    /// Epoch currently buffered; any `TopologyEpoch` change immediately clears stale buckets.
    pub active_epoch: TopologyEpoch,
    /// Target base bucket width during normal streaming (e.g., 1_000_000_000 fs = 1 microsecond).
    pub base_bucket_span_fs: u64,
    /// Current target bucket width; doubled (*= 2) on each 2:1 compaction and restored to
    /// `base_bucket_span_fs` once the local ring drains completely into the SPSC queue.
    pub current_bucket_span_target_fs: u64,
}

impl<const CAP: usize> LocalCompactionRing<CAP> {
    /// Allocates the ring directly on the heap and initializes every field in place,
    /// without ever materializing a `[TelemetrySpanBucket; CAP]` stack temporary
    /// (even in unoptimized debug builds).
    #[allow(unsafe_code)]
    pub fn new_boxed(base_bucket_span_fs: u64) -> Box<Self> {
        const {
            assert!(
                CAP >= 2 && CAP.is_power_of_two(),
                "CAP must be an even power of two"
            )
        };
        let mut uninit = Box::<Self>::new_uninit();
        // SAFETY: `uninit` owns a uniquely allocated, properly aligned heap block of
        // `size_of::<Self>()` bytes. Every field is written exactly once through a
        // raw-pointer projection before `assume_init()` is called: each of the `CAP`
        // bucket elements is written in place via `add(i).write(...)`, and each scalar
        // field is written via `std::ptr::write` on its projected address. No field is
        // read before initialization, no aliasing reference to the uninitialized block
        // is created, and `TelemetrySpanBucket::default()` is a plain value write.
        // After all writes, the block is fully initialized, so `assume_init()` is sound.
        unsafe {
            let ptr = uninit.as_mut_ptr().cast::<Self>();
            let buf_ptr = (&raw mut (*ptr).buf).cast::<TelemetrySpanBucket>();
            for i in 0..CAP {
                buf_ptr.add(i).write(TelemetrySpanBucket::default());
            }
            std::ptr::write(&raw mut (*ptr).head, 0usize);
            std::ptr::write(&raw mut (*ptr).len, 0usize);
            std::ptr::write(&raw mut (*ptr).active_epoch, TopologyEpoch(0));
            std::ptr::write(&raw mut (*ptr).base_bucket_span_fs, base_bucket_span_fs);
            std::ptr::write(
                &raw mut (*ptr).current_bucket_span_target_fs,
                base_bucket_span_fs,
            );
            uninit.assume_init()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_field_offsets() {
        assert_eq!(std::mem::offset_of!(TelemetrySpanBucket, t_start_fs), 0);
        assert_eq!(std::mem::offset_of!(TelemetrySpanBucket, dt_span_fs), 16);
        assert_eq!(std::mem::offset_of!(TelemetrySpanBucket, min_val), 24);
        assert_eq!(std::mem::offset_of!(TelemetrySpanBucket, max_val), 28);
    }

    #[test]
    fn packet_bucket_offset_is_16() {
        assert_eq!(std::mem::offset_of!(TelemetryPacket, epoch), 0);
        assert_eq!(std::mem::offset_of!(TelemetryPacket, channel_id), 8);
        assert_eq!(std::mem::offset_of!(TelemetryPacket, bucket), 16);
    }

    #[test]
    fn ring_new_boxed_4096() {
        let ring = LocalCompactionRing::<4096>::new_boxed(1_000_000_000);
        assert_eq!(ring.buf.len(), 4096);
        assert_eq!(ring.head, 0);
        assert_eq!(ring.len, 0);
        assert_eq!(ring.active_epoch, TopologyEpoch(0));
        assert_eq!(ring.base_bucket_span_fs, 1_000_000_000);
        assert_eq!(ring.current_bucket_span_target_fs, 1_000_000_000);
        assert!(ring.buf.iter().all(|bucket| {
            bucket.t_start_fs == 0
                && bucket.dt_span_fs == 0
                && bucket.min_val == 0.0
                && bucket.max_val == 0.0
        }));
    }

    #[test]
    fn ring_new_boxed_small_cap() {
        let ring = LocalCompactionRing::<2>::new_boxed(42);
        assert_eq!(ring.buf.len(), 2);
        assert_eq!(ring.base_bucket_span_fs, 42);
        assert_eq!(ring.current_bucket_span_target_fs, 42);
    }
}
