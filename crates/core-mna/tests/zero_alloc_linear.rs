//! Zero-heap-allocation proof for `HybridLinearWorkspace` hot loops.
//!
//! This integration test file intentionally contains a single `#[test]` so
//! Cargo runs it in its own OS process with no sibling threads contending on
//! the global allocator counters. Only static atomics are touched inside
//! `GlobalAlloc` (never `thread_local!`) to avoid lazy TLS initialization
//! re-entering the allocator on Linux.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use core_mna::HybridLinearWorkspace;

static COUNTING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

// SAFETY: `GlobalAlloc` is an unsafe trait required to install a custom global
// allocator. Every method forwards directly to `std::alloc::System` with the
// caller's original pointer and layout invariants unchanged, touching only
// lock-free static atomics that never allocate or re-enter the allocator.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Acquire) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Acquire) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.load(Ordering::Acquire) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct CountingGuard;

impl CountingGuard {
    fn start() -> Self {
        ALLOC_COUNT.store(0, Ordering::Relaxed);
        ALLOC_BYTES.store(0, Ordering::Relaxed);
        COUNTING_ENABLED.store(true, Ordering::Release);
        Self
    }
}

impl Drop for CountingGuard {
    fn drop(&mut self) {
        // Always stop counting before any assertion formatting can allocate.
        COUNTING_ENABLED.store(false, Ordering::Release);
    }
}

fn stamp_saddle_system(ws: &mut HybridLinearWorkspace, n: usize, iter: usize) {
    ws.clear();
    let aux = n - 1;
    let phase = (iter % 17) as f64 * 0.001;
    for i in 0..aux {
        let g = 0.05 + 0.01 * (i % 7) as f64 + phase;
        ws.stamp_conductance(Some(i), None, g);
        if i + 1 < aux {
            ws.stamp_conductance(Some(i), Some(i + 1), 0.02);
        }
        ws.stamp_current(None, Some(i), 0.1 + 0.005 * i as f64);
    }
    // Zero-diagonal voltage-source auxiliary row forces partial pivoting.
    ws.add_matrix(0, aux, 1.0);
    ws.add_matrix(aux, 0, 1.0);
    ws.add_rhs(aux, 3.3 + phase);
}

#[test]
fn zero_heap_allocations_in_linear_hot_loop() {
    // Construct `N = 25` first to prove `new_faer` warms `faer` at 128 x 128
    // even when the first workspace sits just above the static threshold.
    let mut ws_faer_small = HybridLinearWorkspace::new(25);
    let mut ws_static = HybridLinearWorkspace::new(24);
    let mut ws_faer = HybridLinearWorkspace::new(32);
    let mut ws_faer_large = HybridLinearWorkspace::new(96);

    let mut checksum = 0.0_f64;
    let mut all_ok = true;

    let guard = CountingGuard::start();

    for iter in 0..10_000 {
        stamp_saddle_system(&mut ws_static, 24, iter);
        if let Ok(sol) = ws_static.solve_in_place() {
            checksum += black_box(sol[0]);
        } else {
            all_ok = false;
        }
    }

    for iter in 0..10_000 {
        stamp_saddle_system(&mut ws_faer, 32, iter);
        if let Ok(sol) = ws_faer.solve_in_place() {
            checksum += black_box(sol[0]);
        } else {
            all_ok = false;
        }
    }

    for iter in 0..1_000 {
        stamp_saddle_system(&mut ws_faer_small, 25, iter);
        if let Ok(sol) = ws_faer_small.solve_in_place() {
            checksum += black_box(sol[0]);
        } else {
            all_ok = false;
        }
    }

    for iter in 0..200 {
        stamp_saddle_system(&mut ws_faer_large, 96, iter);
        if let Ok(sol) = ws_faer_large.solve_in_place() {
            checksum += black_box(sol[0]);
        } else {
            all_ok = false;
        }
    }

    // In-capacity reconfigurations must reuse existing allocations.
    ws_static.reconfigure(16);
    ws_static.reconfigure(24);
    ws_faer.reconfigure(28);
    ws_faer.reconfigure(32);
    ws_faer_large.reconfigure(64);
    ws_faer_large.reconfigure(96);

    drop(guard);

    let alloc_count = ALLOC_COUNT.load(Ordering::Relaxed);
    let alloc_bytes = ALLOC_BYTES.load(Ordering::Relaxed);

    assert!(all_ok, "one or more linear solves returned an error");
    assert!(checksum.is_finite(), "checksum must remain finite");
    assert_eq!(
        alloc_count, 0,
        "expected 0 heap allocations in hot loop, observed {alloc_count} ({alloc_bytes} bytes)"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 heap bytes allocated in hot loop, observed {alloc_bytes}"
    );
}
