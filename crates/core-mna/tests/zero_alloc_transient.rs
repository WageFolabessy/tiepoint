//! Zero-heap-allocation proof for `MnaIsland` transient stepping hot loops.
//!
//! This integration test file intentionally contains a single `#[test]` so
//! Cargo runs it in its own OS process with no sibling threads contending on
//! the global allocator counters. Only static atomics are touched inside
//! `GlobalAlloc` (never `thread_local!`) to avoid lazy TLS initialization
//! re-entering the allocator on Linux.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use core_mna::protocol::NetId;
use core_mna::{
    BjtModelParams, DiodeModelParams, IslandBuilder, IslandConfig, LedColor, MnaIsland,
    VoltageWaveform,
};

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

fn build_static_rlc_pot_diode_island() -> (MnaIsland, usize, usize, usize, usize) {
    let cfg = IslandConfig::default();
    let mut b = IslandBuilder::new(0, NetId(0), cfg);
    let n_src = NetId(1);
    let n_r = NetId(2);
    let n_l = NetId(3);
    let n_w = NetId(4);
    let n_led = NetId(5);
    let n_b_npn = NetId(6);
    let n_c_npn = NetId(7);
    let n_b_pnp = NetId(8);
    let n_c_pnp = NetId(9);
    b.add_voltage_source_with_esr(
        n_src,
        NetId(0),
        VoltageWaveform::Sinusoid {
            v_dc: 5.0,
            v_amp: 3.0,
            freq_hz: 1_000.0,
            phase_rad: 0.0,
            apply_startup_ramp: true,
        },
        1.0,
        0.08,
        0.08,
    );
    b.add_resistor(n_src, n_r, 47.0, 0.08, 0.08);
    b.add_inductor(n_r, n_l, 1e-3, 0.5, 0.08, 0.08);
    b.add_capacitor(n_l, NetId(0), 1e-6, 0.08, 0.08);
    let pot_idx = b.add_potentiometer(n_l, n_w, NetId(0), 1_000.0, 0.5, 0.08, 0.08, 0.08);
    b.add_resistor(n_w, NetId(0), 2_200.0, 0.08, 0.08);
    b.add_diode_silicon(n_l, NetId(0), DiodeModelParams::preset_1n4148(), 0.08, 0.08);
    b.add_diode_zener(NetId(0), n_l, DiodeModelParams::zener(5.1), 0.08, 0.08);
    b.add_resistor(n_l, n_led, 330.0, 0.08, 0.08);
    let led_handle = b.add_led_indicator(
        n_led,
        NetId(0),
        DiodeModelParams::led_from_color(LedColor::Red),
        0.01,
        0.08,
        0.08,
    );
    b.add_resistor(n_w, n_b_npn, 47_000.0, 0.08, 0.08);
    b.add_resistor(n_src, n_c_npn, 1_000.0, 0.08, 0.08);
    let npn_handle = b.add_bjt_npn(
        n_b_npn,
        n_c_npn,
        NetId(0),
        BjtModelParams::preset_2n2222a(),
        0.08,
        0.08,
        0.08,
    );
    b.add_resistor(n_w, n_b_pnp, 47_000.0, 0.08, 0.08);
    b.add_resistor(n_c_pnp, NetId(0), 1_000.0, 0.08, 0.08);
    let pnp_handle = b.add_bjt_pnp(
        n_b_pnp,
        n_c_pnp,
        n_src,
        BjtModelParams::preset_2n2907a(),
        0.08,
        0.08,
        0.08,
    );
    let island = b.build();
    assert!(island.linear_workspace.dim() <= 24);
    (
        island,
        pot_idx,
        led_handle.dev_idx,
        npn_handle.dev_idx,
        pnp_handle.dev_idx,
    )
}

fn build_faer_ladder_island_dim_ge_96() -> (
    MnaIsland,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) {
    // 98+ external nodes + internal device nodes + 2 aux rows (dim >= 96).
    let cfg = IslandConfig::default();
    let mut b = IslandBuilder::new(1, NetId(0), cfg);
    let n_src = NetId(1);
    b.add_voltage_source_with_esr(
        n_src,
        NetId(0),
        VoltageWaveform::Sinusoid {
            v_dc: 5.0,
            v_amp: 3.0,
            freq_hz: 1_000.0,
            phase_rad: 0.0,
            apply_startup_ramp: true,
        },
        1.0,
        0.08,
        0.08,
    );
    b.add_inductor(n_src, NetId(2), 1e-3, 0.5, 0.08, 0.08);
    for idx in 2u32..98 {
        b.add_resistor(NetId(idx), NetId(idx + 1), 100.0, 0.0, 0.0);
        if idx % 4 == 0 {
            b.add_capacitor(NetId(idx + 1), NetId(0), 100e-9, 0.08, 0.08);
        }
    }
    let pot_idx = b.add_potentiometer(
        NetId(97),
        NetId(98),
        NetId(0),
        1_000.0,
        0.5,
        0.08,
        0.08,
        0.08,
    );
    b.add_diode_silicon(
        NetId(20),
        NetId(0),
        DiodeModelParams::preset_1n4148(),
        0.08,
        0.08,
    );
    b.add_diode_zener(
        NetId(0),
        NetId(50),
        DiodeModelParams::zener(5.1),
        0.08,
        0.08,
    );
    let led_handle = b.add_led_indicator(
        NetId(80),
        NetId(0),
        DiodeModelParams::led_from_color(LedColor::Red),
        0.01,
        0.08,
        0.08,
    );
    let npn_handle = b.add_bjt_npn(
        NetId(30),
        NetId(35),
        NetId(0),
        BjtModelParams::preset_2n2222a(),
        0.08,
        0.08,
        0.08,
    );
    // Collapsed zero-R PNP BJT path on faer backend.
    let mut pnp_collapsed = BjtModelParams::preset_2n2907a();
    pnp_collapsed.rb_ohm = 0.0;
    pnp_collapsed.rc_ohm = 0.0;
    pnp_collapsed.re_ohm = 0.0;
    let pnp_handle = b.add_bjt_pnp(NetId(60), NetId(65), n_src, pnp_collapsed, 0.0, 0.0, 0.0);
    // Stage 2.2 device kinds on the faer backend (dim headroom is ample).
    let motor_idx = b.add_dc_motor(
        n_src,
        NetId(0),
        2.0,
        5e-3,
        1e-9,
        0.05,
        0.05,
        1e-5,
        1e-3,
        12.0,
        0.08,
        0.08,
    );
    let bench_idx = b.add_bench_supply(n_src, NetId(0), 5.0, 1.0, 0.1, 0.08, 0.08);
    b.add_capacitor_electrolytic(NetId(20), NetId(0), 100e-6, 25.0, 0.1, 0.08, 0.08);
    let spst_idx = b.add_switch_tactile_spst(n_src, NetId(97), true, 0.05, 0.08, 0.08);
    let spdt_idx = b.add_switch_spdt(n_src, NetId(98), NetId(97), true, 0.05, 0.08, 0.08, 0.08);
    let island = b.build();
    assert!(island.linear_workspace.dim() >= 96);
    (
        island,
        pot_idx,
        led_handle.dev_idx,
        npn_handle.dev_idx,
        pnp_handle.dev_idx,
        motor_idx,
        bench_idx,
        spst_idx,
        spdt_idx,
    )
}

#[test]
fn zero_heap_allocations_in_transient_hot_loop() {
    let (mut static_island, pot_idx, led_idx, npn_idx, pnp_idx) =
        build_static_rlc_pot_diode_island();
    let (
        mut faer_island,
        faer_pot_idx,
        faer_led_idx,
        faer_npn_idx,
        faer_pnp_idx,
        faer_motor_idx,
        faer_bench_idx,
        faer_spst_idx,
        faer_spdt_idx,
    ) = build_faer_ladder_island_dim_ge_96();

    assert!(static_island.linear_workspace.dim() <= 24);
    assert!(faer_island.linear_workspace.dim() >= 96);

    let mut checksum = 0.0_f64;
    let mut all_ok = true;

    let guard = CountingGuard::start();

    for step in 0..100_000usize {
        if step == 25_000 || step == 75_000 {
            let alpha = if step == 25_000 { 0.25 } else { 0.75 };
            static_island.set_potentiometer_wiper(pot_idx, alpha);
            static_island.trigger_bdf1_refresh();
        }
        match static_island.step() {
            Ok(outcome) => {
                let t_mid = outcome.t_start_fs + u128::from(outcome.dt_fs / 2);
                checksum += black_box(static_island.eval_dense_output(2, t_mid));
                checksum += black_box(f64::from(
                    static_island.led_emission_intensity(led_idx).unwrap_or(0.0),
                ));
                if let Some(st) = static_island.bjt_runtime_state(npn_idx) {
                    checksum += black_box(st.junc_be.q + st.junc_bc.q);
                }
                if let Some(st) = static_island.bjt_runtime_state(pnp_idx) {
                    checksum += black_box(st.junc_be.q + st.junc_bc.q);
                }
            }
            Err(_) => {
                all_ok = false;
            }
        }
    }

    for step in 0..50usize {
        if step == 25 {
            faer_island.set_potentiometer_wiper(faer_pot_idx, 0.25);
            faer_island.set_bench_supply_voltage(faer_bench_idx, 4.5);
            faer_island.set_bench_supply_current_limit(faer_bench_idx, 0.5);
            faer_island.set_switch_spst_closed(faer_spst_idx, false);
            faer_island.set_switch_spdt_throw(faer_spdt_idx, 1);
            faer_island.trigger_bdf1_refresh();
        }
        match faer_island.step() {
            Ok(outcome) => {
                let t_mid = outcome.t_start_fs + u128::from(outcome.dt_fs / 2);
                checksum += black_box(faer_island.eval_dense_output(1, t_mid));
                checksum += black_box(f64::from(
                    faer_island
                        .led_emission_intensity(faer_led_idx)
                        .unwrap_or(0.0),
                ));
                if let Some(st) = faer_island.bjt_runtime_state(faer_npn_idx) {
                    checksum += black_box(st.junc_be.q + st.junc_bc.q);
                }
                if let Some(st) = faer_island.bjt_runtime_state(faer_pnp_idx) {
                    checksum += black_box(st.junc_be.q + st.junc_bc.q);
                }
                if let Some(st) = faer_island.dc_motor_runtime_state(faer_motor_idx) {
                    checksum += black_box(st.omega_rad_s + st.l_mech + st.net_torque_nm);
                }
            }
            Err(_) => {
                all_ok = false;
            }
        }
    }

    drop(guard);

    let alloc_count = ALLOC_COUNT.load(Ordering::Relaxed);
    let alloc_bytes = ALLOC_BYTES.load(Ordering::Relaxed);

    assert!(all_ok, "one or more transient steps returned an error");
    assert!(checksum.is_finite(), "checksum must remain finite");
    assert_eq!(
        alloc_count, 0,
        "expected 0 heap allocations in transient hot loop, observed {alloc_count} ({alloc_bytes} bytes)"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 heap bytes allocated in transient hot loop, observed {alloc_bytes}"
    );
}
