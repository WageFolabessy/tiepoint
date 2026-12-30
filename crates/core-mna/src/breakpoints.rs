//! Pre-allocated, zero-heap-allocation breakpoint queue.
//!
//! Breakpoints clamp the integrator step at ramp endpoints and other
//! future discrete events. Storage is a fixed inline array; `buf[0..len]`
//! is always strictly ascending. No heap allocation and no `unsafe` are
//! required.

use crate::time::DT_MIN_FS;

/// Error returned by [`BreakpointQueue::schedule`] when the queue is full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BreakpointError {
    QueueFull,
}

/// Fixed-capacity sorted queue of future breakpoint timestamps (fs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BreakpointQueue<const CAP: usize = 128> {
    buf: [u128; CAP],
    len: usize,
}

impl<const CAP: usize> Default for BreakpointQueue<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> BreakpointQueue<CAP> {
    /// Create an empty queue.
    pub const fn new() -> Self {
        Self {
            buf: [0; CAP],
            len: 0,
        }
    }

    /// Drop all queued breakpoints (stale bytes beyond `len` are ignored).
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Number of queued breakpoints.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the queue holds no breakpoints.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Earliest queued breakpoint, respecting `len` (never reads stale
    /// bytes beyond the live range).
    pub fn peek_next(&self) -> Option<u128> {
        self.buf[..self.len].first().copied()
    }

    /// Drop every breakpoint at or before `t_now_fs`.
    pub fn prune_up_to(&mut self, t_now_fs: u128) {
        let idx = self.buf[..self.len].partition_point(|&t| t <= t_now_fs);
        if idx > 0 {
            self.buf.copy_within(idx..self.len, 0);
            self.len -= idx;
        }
    }

    /// Schedule a breakpoint at `t_bp_fs`.
    ///
    /// Returns `Ok(true)` if inserted, `Ok(false)` if dropped (past,
    /// snapped-to-duplicate, or within `DT_MIN_FS` of an existing entry),
    /// and `Err(BreakpointError::QueueFull)` if the queue is full. Stale
    /// entries are pruned first so they never cause a spurious
    /// `QueueFull`. A breakpoint less than `DT_MIN_FS` ahead of
    /// `t_now_fs` is snapped forward to `t_now_fs + DT_MIN_FS` before
    /// deduplication, so a sub-`DT_MIN_FS` gap can never force an illegal
    /// step.
    pub fn schedule(&mut self, t_bp_fs: u128, t_now_fs: u128) -> Result<bool, BreakpointError> {
        if t_bp_fs <= t_now_fs {
            return Ok(false);
        }
        self.prune_up_to(t_now_fs);
        let mut t_bp_fs = t_bp_fs;
        if t_bp_fs - t_now_fs < u128::from(DT_MIN_FS) {
            t_bp_fs = t_now_fs.saturating_add(u128::from(DT_MIN_FS));
        }
        let dt_min = u128::from(DT_MIN_FS);
        if self.buf[..self.len]
            .iter()
            .any(|&existing| existing.abs_diff(t_bp_fs) < dt_min)
        {
            return Ok(false);
        }
        if self.len >= CAP {
            return Err(BreakpointError::QueueFull);
        }
        let idx = self.buf[..self.len].partition_point(|&t| t < t_bp_fs);
        self.buf.copy_within(idx..self.len, idx + 1);
        self.buf[idx] = t_bp_fs;
        self.len += 1;
        Ok(true)
    }

    /// Clamp a candidate step so the integrator lands on the next active
    /// breakpoint without ever enlarging the candidate.
    ///
    /// An unpruned stale head (`buf[0] <= t_now_fs`) is skipped via
    /// `partition_point`, so it never hides an active breakpoint behind
    /// it. All gap comparisons use `u128` so huge future timestamps never
    /// truncate. The sliver branch always returns `gap / 2` (strictly
    /// less than `candidate`), never `gap`, so a step that just diverged
    /// and shrank `candidate` is never re-enlarged.
    pub fn clamp_dt(&self, t_now_fs: u128, candidate_dt_fs: u64, dt_min_fs: u64) -> u64 {
        let dt_min_eff = dt_min_fs.max(1);
        let candidate = candidate_dt_fs.max(dt_min_eff);
        let idx = self.buf[..self.len].partition_point(|&t| t <= t_now_fs);
        let Some(&t_bp_fs) = self.buf[..self.len].get(idx) else {
            return candidate;
        };
        let gap = t_bp_fs - t_now_fs;
        if gap <= u128::from(candidate) {
            return gap as u64;
        }
        if gap - u128::from(candidate) >= u128::from(dt_min_eff) {
            return candidate;
        }
        // Sliver: taking `candidate` would leave a < dt_min remainder.
        // Halving the gap is strictly smaller than `candidate` and leaves
        // a remainder >= dt_min_eff for gap >= 2 * dt_min_eff.
        (gap / 2) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue_with(points: &[u128]) -> BreakpointQueue<128> {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        for &p in points {
            assert_eq!(q.schedule(p, 0), Ok(true));
        }
        q
    }

    #[test]
    fn new_is_empty() {
        let q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.len(), 0);
        assert!(q.is_empty());
        assert_eq!(q.peek_next(), None);
    }

    #[test]
    fn schedule_inserts_sorted_and_peeks_first() {
        let q = queue_with(&[300_000, 100_000, 200_000]);
        assert_eq!(q.len(), 3);
        assert_eq!(q.peek_next(), Some(100_000));
    }

    #[test]
    fn schedule_drops_past_and_present() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.schedule(1_000, 1_000), Ok(false));
        assert_eq!(q.schedule(500, 1_000), Ok(false));
        assert!(q.is_empty());
    }

    #[test]
    fn schedule_deduplicates_within_dt_min() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.schedule(100_000, 0), Ok(true));
        assert_eq!(q.schedule(100_005, 0), Ok(false)); // < DT_MIN_FS away
        assert_eq!(q.schedule(99_999, 0), Ok(false));
        assert_eq!(q.schedule(110_000, 0), Ok(true)); // exactly DT_MIN_FS away
        assert_eq!(q.len(), 2);
        assert_eq!(q.peek_next(), Some(100_000));
    }

    #[test]
    fn schedule_snaps_sub_dt_min_gap_forward() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        // 5 fs ahead of now: snapped to now + DT_MIN_FS, then inserted.
        assert_eq!(q.schedule(1_005, 1_000), Ok(true));
        assert_eq!(q.peek_next(), Some(11_000));
        // A second near-identical request now dedupes against the snap.
        assert_eq!(q.schedule(1_006, 1_000), Ok(false));
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn full_queue_errors_without_mutation() {
        let mut q: BreakpointQueue<4> = BreakpointQueue::new();
        for i in 0..4u128 {
            assert_eq!(q.schedule(100_000 + i * 20_000, 0), Ok(true));
        }
        assert_eq!(q.schedule(200_000, 0), Err(BreakpointError::QueueFull));
        assert_eq!(q.len(), 4);
        assert_eq!(q.peek_next(), Some(100_000));
        // Duplicates and past entries still succeed as Ok(false).
        assert_eq!(q.schedule(100_001, 0), Ok(false));
        assert_eq!(q.schedule(0, 0), Ok(false));
        // Pruning frees space.
        q.prune_up_to(100_000);
        assert_eq!(q.schedule(200_000, 100_000), Ok(true));
    }

    #[test]
    fn schedule_prunes_stale_before_full_check() {
        let mut q: BreakpointQueue<2> = BreakpointQueue::new();
        assert_eq!(q.schedule(10_000, 0), Ok(true));
        assert_eq!(q.schedule(20_000, 0), Ok(true));
        // Queue is full, but the first entry is stale at t_now = 15_000.
        assert_eq!(q.schedule(30_000, 15_000), Ok(true));
        assert_eq!(q.len(), 2);
        assert_eq!(q.peek_next(), Some(20_000));
    }

    #[test]
    fn prune_up_to_drops_le_and_is_idempotent() {
        let mut q = queue_with(&[10_000, 20_000, 30_000]);
        q.prune_up_to(20_000);
        assert_eq!(q.len(), 1);
        assert_eq!(q.peek_next(), Some(30_000));
        q.prune_up_to(20_000);
        assert_eq!(q.len(), 1);
        q.prune_up_to(30_000);
        assert!(q.is_empty());
    }

    #[test]
    fn clear_empties_queue() {
        let mut q = queue_with(&[10_000, 20_000]);
        q.clear();
        assert!(q.is_empty());
        assert_eq!(q.peek_next(), None);
    }

    #[test]
    fn clamp_dt_no_breakpoint_floors_candidate() {
        let q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.clamp_dt(0, 50_000, DT_MIN_FS), 50_000);
        assert_eq!(q.clamp_dt(0, 5_000, DT_MIN_FS), DT_MIN_FS);
        assert_eq!(q.clamp_dt(0, 0, DT_MIN_FS), DT_MIN_FS);
    }

    #[test]
    fn clamp_dt_exact_hit_when_gap_le_candidate() {
        let q = queue_with(&[100_000]);
        assert_eq!(q.clamp_dt(0, 200_000, DT_MIN_FS), 100_000);
        assert_eq!(q.clamp_dt(0, 100_000, DT_MIN_FS), 100_000);
        // Sub-DT_MIN gap that is still an exact hit.
        assert_eq!(q.clamp_dt(95_000, 50_000, DT_MIN_FS), 5_000);
    }

    #[test]
    fn clamp_dt_returns_candidate_when_remainder_ok() {
        let q = queue_with(&[100_000]);
        assert_eq!(q.clamp_dt(0, 50_000, DT_MIN_FS), 50_000);
        assert_eq!(q.clamp_dt(0, 90_000, DT_MIN_FS), 90_000); // remainder == DT_MIN_FS
    }

    #[test]
    fn clamp_dt_sliver_halves_gap() {
        let q = queue_with(&[30_000]);
        // candidate 25_000 leaves a 5_000 remainder (< DT_MIN_FS).
        assert_eq!(q.clamp_dt(0, 25_000, DT_MIN_FS), 15_000);
        let q = queue_with(&[20_000]);
        // candidate 19_999 leaves a 1 remainder; gap == 2 * DT_MIN_FS.
        assert_eq!(q.clamp_dt(0, 19_999, DT_MIN_FS), 10_000);
    }

    #[test]
    fn clamp_dt_skips_unpruned_stale_head_and_hits_second_entry() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.schedule(10_000, 0), Ok(true));
        assert_eq!(q.schedule(60_000, 0), Ok(true));
        // Deliberately do not prune: head (10_000) is stale at t_now.
        assert_eq!(q.clamp_dt(20_000, 100_000, DT_MIN_FS), 40_000);
        assert_eq!(q.clamp_dt(20_000, 30_000, DT_MIN_FS), 30_000);
        // All entries stale -> floored candidate.
        assert_eq!(q.clamp_dt(70_000, 30_000, DT_MIN_FS), 30_000);
    }

    #[test]
    fn clamp_dt_never_exceeds_candidate_when_gap_is_15ps_and_candidate_is_10ps() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        // t_bp 15 ps (15_000 fs) ahead; candidate shrunk to 10 ps.
        assert_eq!(q.schedule(15_000, 0), Ok(true));
        let result = q.clamp_dt(0, 10_000, DT_MIN_FS);
        assert_eq!(result, 7_500);
        assert!(result < 10_000);
        // Next step lands exactly on the breakpoint.
        assert_eq!(q.clamp_dt(7_500, 10_000, DT_MIN_FS), 7_500);
    }

    #[test]
    fn clamp_dt_handles_huge_gap_without_truncation() {
        let mut q: BreakpointQueue<128> = BreakpointQueue::new();
        assert_eq!(q.schedule(u128::from(u64::MAX) + 500, 0), Ok(true));
        // gap > u64::MAX but remainder >= dt_min: candidate unchanged.
        assert_eq!(q.clamp_dt(0, 1_000_000, DT_MIN_FS), 1_000_000);
    }

    #[test]
    fn clamp_dt_sliver_fuzz_never_leaves_sub_dt_min_remainder() {
        // Deterministic LCG; no external randomness in tests.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_738_897_483)
                .wrapping_add(1);
            state
        };
        for _ in 0..10_000 {
            let gap = (next() % 1_000_000) + 1; // 1..=1_000_000 fs
            let candidate = (next() % 200_000) + 1;
            let mut q: BreakpointQueue<4> = BreakpointQueue::new();
            // Schedule relative to t_now = 0; sub-DT_MIN gaps are snapped
            // by schedule, so build the queue directly via a far anchor
            // is not possible: instead use t_now = 0 and gap >= 1, and
            // accept the snap by using the queued peek as the gap.
            let _ = q.schedule(u128::from(gap), 0);
            let Some(t_bp) = q.peek_next() else { continue };
            let effective_gap = t_bp;
            let result = q.clamp_dt(0, candidate, DT_MIN_FS);
            assert!(result > 0, "no progress: gap={gap} candidate={candidate}");
            assert!(
                u128::from(result) <= effective_gap,
                "overshoot: gap={effective_gap} result={result}"
            );
            if u128::from(result) < effective_gap {
                if effective_gap >= 2 * u128::from(DT_MIN_FS) {
                    // Never a sub-DT_MIN remainder after a non-hitting step.
                    assert!(
                        effective_gap - u128::from(result) >= u128::from(DT_MIN_FS),
                        "sliver remainder: gap={effective_gap} result={result}"
                    );
                    assert!(result >= DT_MIN_FS);
                } else {
                    // Stiff-retry corner (gap < 2 * DT_MIN_FS): the
                    // unconditional gap/2 step is allowed below DT_MIN_FS;
                    // the next step then hits the breakpoint exactly.
                    assert_eq!(u128::from(result), effective_gap / 2);
                }
            }
        }
    }
}
