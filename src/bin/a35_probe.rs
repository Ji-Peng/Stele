//! Microarchitectural instruction throughput/latency and L1-resident CRT2 kernel probe for
//! AArch64 (targeting Cortex-A35).
//!
//! Measures fixed-length inline assembly loops with `std::time::Instant` and prints cycles per
//! instruction/column assuming the CPU clock in `PROBE_MHZ` (default `1104`).
//! On non-`aarch64` targets this binary prints a notice and exits cleanly.

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    println!("a35_probe: requires an aarch64 target (no-op on this architecture).");
}

#[cfg(target_arch = "aarch64")]
mod aarch64_probe {
    use core::arch::asm;
    use std::hint::black_box;
    use std::time::Instant;
    use stele::mac16::crt2::{
        forward_4x_u8_into_crt2, mac_slab_crt2_acc_mode, mac_slab_crt2_acc_mode_mpf,
        probe_dot24_2x_a35_1slot, probe_dot24_4x_a35_1slot, probe_dot24_4x_a35_pf_1slot,
        probe_dot24_4x_a35_pipe0pf_1slot, probe_dot24_4x_a35_pipe1pf_1slot,
        probe_dot24_hybrid_1slot, probe_dot24_neon_1slot, probe_forward_4x_u8_a35,
        probe_forward_4x_u8_neon, probe_forward_4x_u8_opt, probe_mac_group_mode,
        probe_set_2cols_a35, probe_set_2cols_opt, Crt2Acc, Crt2AccGroup, Crt2BlockA, Crt2Z,
        Crt2ZGroup, Crt2ZPrime1, Crt2ZSlabs, MacA35Mode, MpfA35Mode, SharedCrt2SlabA,
        CRT2_SLAB_COLS, CRT2_SLAB_COLS_PF, CRT2_SLOTS, CRT2_TILED_SUB_COLS,
    };
    use stele::prg::Aes128Key;
    use stele::ring::D;

    const REPS: usize = 3;

    /// Whether unprivileged EL0 `DC ZVA` is enabled with a 64-byte cache-line size (`BS == 4`).
    #[inline]
    fn dczva_64b_supported() -> bool {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            let dczid: u64;
            // SAFETY: `DCZID_EL0` is readable from EL0 on all ARMv8-A CPUs.
            // Bit 4 (`DZP == 0`) indicates EL0 `DC ZVA` is enabled; bits 3:0 == 4 means 64 B.
            unsafe {
                asm!(
                    "mrs {}, dczid_el0",
                    out(reg) dczid,
                    options(nomem, nostack, preserves_flags),
                );
            }
            (dczid & 0x1f) == 4
        })
    }

    #[repr(C, align(64))]
    struct Buf16K([u8; 16 * 1024]);

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Line64([u64; 8]);

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn measure_cycles_per_op<F: FnMut() -> u64>(
        mhz: f64,
        ops_per_call: u64,
        mut f: F,
    ) -> (f64, f64) {
        // Warm-up run.
        black_box(f());
        let mut secs = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t0 = Instant::now();
            black_box(f());
            secs.push(t0.elapsed().as_secs_f64());
        }
        let med_s = median(secs);
        let cyc_per_op = (med_s * mhz * 1e6) / (ops_per_call as f64);
        (cyc_per_op, med_s)
    }

    // =========================================================================
    // SMLAL / SMLAL2 chain probes (24 instructions per loop iteration)
    // =========================================================================

    macro_rules! def_smlal_probe {
        ($fn_name:ident, $op:literal, $s_sfx:literal, [$($reg:literal),+ $(,)?]) => {
            #[inline(never)]
            fn $fn_name(iters: u64) -> u64 {
                let n = iters;
                let sink: u64;
                // SAFETY: pure NEON register arithmetic; all touched vector registers are declared.
                unsafe {
                    asm!(
                        "movi v0.4s, #3",
                        "movi v1.4s, #5",
                        "movi v8.4s, #1",  "movi v9.4s, #1",  "movi v10.4s, #1", "movi v11.4s, #1",
                        "movi v12.4s, #1", "movi v13.4s, #1", "movi v14.4s, #1", "movi v15.4s, #1",
                        "movi v16.4s, #1", "movi v17.4s, #1", "movi v18.4s, #1", "movi v19.4s, #1",
                        "movi v20.4s, #1", "movi v21.4s, #1", "movi v22.4s, #1", "movi v23.4s, #1",
                        "movi v24.4s, #1", "movi v25.4s, #1", "movi v26.4s, #1", "movi v27.4s, #1",
                        "movi v28.4s, #1", "movi v29.4s, #1", "movi v30.4s, #1", "movi v31.4s, #1",
                        "2:",
                        $(concat!($op, " ", $reg, ".2d, v1.", $s_sfx, ", v0.s[0]"),)+
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        "add v16.2d, v16.2d, v8.2d",
                        "umov {sink}, v16.d[0]",
                        n = inout(reg) n => _,
                        sink = out(reg) sink,
                        out("v0") _, out("v1") _,
                        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                        out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                        options(nomem, nostack),
                    );
                }
                sink
            }
        };
    }

    def_smlal_probe!(smlal_c1, "smlal", "2s", [
        "v16","v16","v16","v16","v16","v16","v16","v16",
        "v16","v16","v16","v16","v16","v16","v16","v16",
        "v16","v16","v16","v16","v16","v16","v16","v16"
    ]);
    def_smlal_probe!(smlal_c2, "smlal", "2s", [
        "v16","v17","v16","v17","v16","v17","v16","v17",
        "v16","v17","v16","v17","v16","v17","v16","v17",
        "v16","v17","v16","v17","v16","v17","v16","v17"
    ]);
    def_smlal_probe!(smlal_c4, "smlal", "2s", [
        "v16","v17","v18","v19","v16","v17","v18","v19",
        "v16","v17","v18","v19","v16","v17","v18","v19",
        "v16","v17","v18","v19","v16","v17","v18","v19"
    ]);
    def_smlal_probe!(smlal_c8, "smlal", "2s", [
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v16","v17","v18","v19","v20","v21","v22","v23"
    ]);
    def_smlal_probe!(smlal_c12, "smlal", "2s", [
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27"
    ]);
    def_smlal_probe!(smlal_c24, "smlal", "2s", [
        "v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v24","v25","v26","v27","v28","v29","v30","v31"
    ]);

    def_smlal_probe!(smlal2_c1, "smlal2", "4s", [
        "v16","v16","v16","v16","v16","v16","v16","v16",
        "v16","v16","v16","v16","v16","v16","v16","v16",
        "v16","v16","v16","v16","v16","v16","v16","v16"
    ]);
    def_smlal_probe!(smlal2_c2, "smlal2", "4s", [
        "v16","v17","v16","v17","v16","v17","v16","v17",
        "v16","v17","v16","v17","v16","v17","v16","v17",
        "v16","v17","v16","v17","v16","v17","v16","v17"
    ]);
    def_smlal_probe!(smlal2_c4, "smlal2", "4s", [
        "v16","v17","v18","v19","v16","v17","v18","v19",
        "v16","v17","v18","v19","v16","v17","v18","v19",
        "v16","v17","v18","v19","v16","v17","v18","v19"
    ]);
    def_smlal_probe!(smlal2_c8, "smlal2", "4s", [
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v16","v17","v18","v19","v20","v21","v22","v23"
    ]);
    def_smlal_probe!(smlal2_c12, "smlal2", "4s", [
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27",
        "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27"
    ]);
    def_smlal_probe!(smlal2_c24, "smlal2", "4s", [
        "v8","v9","v10","v11","v12","v13","v14","v15",
        "v16","v17","v18","v19","v20","v21","v22","v23",
        "v24","v25","v26","v27","v28","v29","v30","v31"
    ]);

    #[inline(never)]
    fn smlal_pair_c12(iters: u64) -> u64 {
        let n = iters;
        let sink: u64;
        // SAFETY: pure NEON register arithmetic on caller-saved registers.
        unsafe {
            asm!(
                "movi v0.4s, #3",
                "movi v1.4s, #5",
                "movi v20.4s, #1", "movi v21.4s, #1", "movi v22.4s, #1", "movi v23.4s, #1",
                "movi v24.4s, #1", "movi v25.4s, #1", "movi v26.4s, #1", "movi v27.4s, #1",
                "movi v28.4s, #1", "movi v29.4s, #1", "movi v30.4s, #1", "movi v31.4s, #1",
                "2:",
                "smlal  v20.2d, v1.2s, v0.s[0]",
                "smlal2 v21.2d, v1.4s, v0.s[0]",
                "smlal  v22.2d, v1.2s, v0.s[0]",
                "smlal2 v23.2d, v1.4s, v0.s[0]",
                "smlal  v24.2d, v1.2s, v0.s[0]",
                "smlal2 v25.2d, v1.4s, v0.s[0]",
                "smlal  v26.2d, v1.2s, v0.s[0]",
                "smlal2 v27.2d, v1.4s, v0.s[0]",
                "smlal  v28.2d, v1.2s, v0.s[0]",
                "smlal2 v29.2d, v1.4s, v0.s[0]",
                "smlal  v30.2d, v1.2s, v0.s[0]",
                "smlal2 v31.2d, v1.4s, v0.s[0]",
                "smlal  v20.2d, v1.2s, v0.s[1]",
                "smlal2 v21.2d, v1.4s, v0.s[1]",
                "smlal  v22.2d, v1.2s, v0.s[1]",
                "smlal2 v23.2d, v1.4s, v0.s[1]",
                "smlal  v24.2d, v1.2s, v0.s[1]",
                "smlal2 v25.2d, v1.4s, v0.s[1]",
                "smlal  v26.2d, v1.2s, v0.s[1]",
                "smlal2 v27.2d, v1.4s, v0.s[1]",
                "smlal  v28.2d, v1.2s, v0.s[1]",
                "smlal2 v29.2d, v1.4s, v0.s[1]",
                "smlal  v30.2d, v1.2s, v0.s[1]",
                "smlal2 v31.2d, v1.4s, v0.s[1]",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "umov {sink}, v20.d[0]",
                n = inout(reg) n => _,
                sink = out(reg) sink,
                out("v0") _, out("v1") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nomem, nostack),
            );
        }
        sink
    }

    // =========================================================================
    // 128-bit NEON arithmetic latency (1 chain) and throughput (8 chains)
    // =========================================================================

    macro_rules! def_vec_arith_lat_tp {
        ($lat_fn:ident, $tp_fn:ident, $insn_lat:literal, $insn_tp_prefix:literal, $insn_tp_suffix:literal) => {
            #[inline(never)]
            fn $lat_fn(iters: u64) -> u64 {
                let n = iters;
                let sink: u64;
                // SAFETY: pure NEON register arithmetic on caller-saved registers.
                unsafe {
                    asm!(
                        "movi v0.4s, #3",
                        "movi v1.4s, #5",
                        "movi v16.4s, #1",
                        "2:",
                        $insn_lat, $insn_lat, $insn_lat, $insn_lat,
                        $insn_lat, $insn_lat, $insn_lat, $insn_lat,
                        $insn_lat, $insn_lat, $insn_lat, $insn_lat,
                        $insn_lat, $insn_lat, $insn_lat, $insn_lat,
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        "umov {sink}, v16.d[0]",
                        n = inout(reg) n => _,
                        sink = out(reg) sink,
                        out("v0") _, out("v1") _, out("v16") _,
                        options(nomem, nostack),
                    );
                }
                sink
            }

            #[inline(never)]
            fn $tp_fn(iters: u64) -> u64 {
                let n = iters;
                let sink: u64;
                // SAFETY: pure NEON register arithmetic on caller-saved registers.
                unsafe {
                    asm!(
                        "movi v0.4s, #3",
                        "movi v1.4s, #5",
                        "movi v16.4s, #1", "movi v17.4s, #1", "movi v18.4s, #1", "movi v19.4s, #1",
                        "movi v20.4s, #1", "movi v21.4s, #1", "movi v22.4s, #1", "movi v23.4s, #1",
                        "2:",
                        concat!($insn_tp_prefix, " v16", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v17", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v18", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v19", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v20", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v21", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v22", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v23", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v16", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v17", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v18", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v19", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v20", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v21", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v22", $insn_tp_suffix),
                        concat!($insn_tp_prefix, " v23", $insn_tp_suffix),
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        "umov {sink}, v16.d[0]",
                        n = inout(reg) n => _,
                        sink = out(reg) sink,
                        out("v0") _, out("v1") _,
                        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                        options(nomem, nostack),
                    );
                }
                sink
            }
        };
    }

    def_vec_arith_lat_tp!(
        sqrdmulh_4s_lat,
        sqrdmulh_4s_tp,
        "sqrdmulh v16.4s, v16.4s, v0.4s",
        "sqrdmulh",
        ".4s, v1.4s, v0.4s"
    );
    def_vec_arith_lat_tp!(
        sqrdmulh_idx_lat,
        sqrdmulh_idx_tp,
        "sqrdmulh v16.4s, v16.4s, v0.s[0]",
        "sqrdmulh",
        ".4s, v1.4s, v0.s[0]"
    );
    def_vec_arith_lat_tp!(
        mul_4s_lat,
        mul_4s_tp,
        "mul v16.4s, v16.4s, v0.4s",
        "mul",
        ".4s, v1.4s, v0.4s"
    );
    def_vec_arith_lat_tp!(
        mul_idx_lat,
        mul_idx_tp,
        "mul v16.4s, v16.4s, v0.s[0]",
        "mul",
        ".4s, v1.4s, v0.s[0]"
    );
    def_vec_arith_lat_tp!(
        mla_4s_lat,
        mla_4s_tp,
        "mla v16.4s, v1.4s, v0.4s",
        "mla",
        ".4s, v1.4s, v0.4s"
    );
    def_vec_arith_lat_tp!(
        mls_idx_lat,
        mls_idx_tp,
        "mls v16.4s, v1.4s, v0.s[0]",
        "mls",
        ".4s, v1.4s, v0.s[0]"
    );
    def_vec_arith_lat_tp!(
        add_4s_lat,
        add_4s_tp,
        "add v16.4s, v16.4s, v0.4s",
        "add",
        ".4s, v1.4s, v0.4s"
    );
    def_vec_arith_lat_tp!(
        add_2d_lat,
        add_2d_tp,
        "add v16.2d, v16.2d, v0.2d",
        "add",
        ".2d, v1.2d, v0.2d"
    );

    // =========================================================================
    // L1D NEON load probes over a 16 KiB buffer
    // =========================================================================

    /// 1024 `ldr q` instructions per pass over `buf` (`16 KiB`).
    #[inline(never)]
    fn load_ldr_q_l1(buf: &Buf16K, passes: u64) -> u64 {
        let base = buf.0.as_ptr();
        let p_out = passes;
        let sink: u64;
        // SAFETY: `buf` is 64B-aligned and 16 KiB = 64 * 256 B; every read stays within `buf`.
        unsafe {
            asm!(
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, #64",
                "3:",
                "ldr q16, [{p}, #0]",   "ldr q17, [{p}, #16]",
                "ldr q18, [{p}, #32]",  "ldr q19, [{p}, #48]",
                "ldr q20, [{p}, #64]",  "ldr q21, [{p}, #80]",
                "ldr q22, [{p}, #96]",  "ldr q23, [{p}, #112]",
                "ldr q24, [{p}, #128]", "ldr q25, [{p}, #144]",
                "ldr q26, [{p}, #160]", "ldr q27, [{p}, #176]",
                "ldr q28, [{p}, #192]", "ldr q29, [{p}, #208]",
                "ldr q30, [{p}, #224]", "ldr q31, [{p}, #240]",
                "add {p}, {p}, #256",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                "umov {sink}, v31.d[0]",
                base = in(reg) base,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                sink = out(reg) sink,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(readonly, nostack),
            );
        }
        sink
    }

    /// 512 `ldp q, q` instructions per pass over `buf` (`16 KiB`).
    #[inline(never)]
    fn load_ldp_qq_l1(buf: &Buf16K, passes: u64) -> u64 {
        let base = buf.0.as_ptr();
        let p_out = passes;
        let sink: u64;
        // SAFETY: `buf` is 64B-aligned and 16 KiB = 64 * 256 B; every read stays within `buf`.
        unsafe {
            asm!(
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, #64",
                "3:",
                "ldp q16, q17, [{p}, #0]",
                "ldp q18, q19, [{p}, #32]",
                "ldp q20, q21, [{p}, #64]",
                "ldp q22, q23, [{p}, #96]",
                "ldp q24, q25, [{p}, #128]",
                "ldp q26, q27, [{p}, #160]",
                "ldp q28, q29, [{p}, #192]",
                "ldp q30, q31, [{p}, #224]",
                "add {p}, {p}, #256",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                "umov {sink}, v31.d[0]",
                base = in(reg) base,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                sink = out(reg) sink,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(readonly, nostack),
            );
        }
        sink
    }

    /// 256 `ld1 {4 regs}` instructions per pass over `buf` (`16 KiB`).
    #[inline(never)]
    fn load_ld1_4q_l1(buf: &Buf16K, passes: u64) -> u64 {
        let base = buf.0.as_ptr();
        let p_out = passes;
        let sink: u64;
        // SAFETY: `buf` is 64B-aligned and 16 KiB = 64 * 256 B; every read stays within `buf`.
        unsafe {
            asm!(
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, #64",
                "3:",
                "ld1 {{v16.16b, v17.16b, v18.16b, v19.16b}}, [{p}], #64",
                "ld1 {{v20.16b, v21.16b, v22.16b, v23.16b}}, [{p}], #64",
                "ld1 {{v24.16b, v25.16b, v26.16b, v27.16b}}, [{p}], #64",
                "ld1 {{v28.16b, v29.16b, v30.16b, v31.16b}}, [{p}], #64",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                "umov {sink}, v31.d[0]",
                base = in(reg) base,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                sink = out(reg) sink,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(readonly, nostack),
            );
        }
        sink
    }

    // =========================================================================
    // Isolated DRAM store (`stp` / `stnp` / `dc zva`) & strided-slot probes
    // =========================================================================

    #[inline(never)]
    fn store_seq_stp_dram(buf: &mut [Line64], passes: u64) -> u64 {
        let base = buf.as_mut_ptr() as *mut u8;
        let n_lines = buf.len() as u64;
        let p_out = passes;
        // SAFETY: `buf` is 64B-aligned with `n_lines` 64-byte elements; every write stays in bounds.
        unsafe {
            asm!(
                "movi v16.16b, #0x33",
                "movi v17.16b, #0x55",
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, {n}",
                "3:",
                "stp q16, q17, [{p}]",
                "stp q16, q17, [{p}, #32]",
                "add {p}, {p}, #64",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                base = in(reg) base,
                n = in(reg) n_lines,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                out("v16") _, out("v17") _,
                options(nostack),
            );
        }
        buf[0].0[0]
    }

    #[inline(never)]
    fn store_seq_zva_stp_dram(buf: &mut [Line64], passes: u64) -> u64 {
        let base = buf.as_mut_ptr() as *mut u8;
        let n_lines = buf.len() as u64;
        let p_out = passes;
        // SAFETY: caller verifies `dczva_64b_supported()`; `buf` is 64B-aligned with `n_lines` lines.
        unsafe {
            asm!(
                "movi v16.16b, #0x33",
                "movi v17.16b, #0x55",
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, {n}",
                "3:",
                "dc zva, {p}",
                "stp q16, q17, [{p}]",
                "stp q16, q17, [{p}, #32]",
                "add {p}, {p}, #64",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                base = in(reg) base,
                n = in(reg) n_lines,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                out("v16") _, out("v17") _,
                options(nostack),
            );
        }
        buf[0].0[0]
    }

    #[inline(never)]
    fn store_seq_stnp_dram(buf: &mut [Line64], passes: u64) -> u64 {
        let base = buf.as_mut_ptr() as *mut u8;
        let n_lines = buf.len() as u64;
        let p_out = passes;
        // SAFETY: `buf` is 64B-aligned with `n_lines` 64-byte elements; every write stays in bounds.
        unsafe {
            asm!(
                "movi v16.16b, #0x33",
                "movi v17.16b, #0x55",
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, {n}",
                "3:",
                "stnp q16, q17, [{p}]",
                "stnp q16, q17, [{p}, #32]",
                "add {p}, {p}, #64",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                base = in(reg) base,
                n = in(reg) n_lines,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                out("v16") _, out("v17") _,
                options(nostack),
            );
        }
        buf[0].0[0]
    }

    #[inline(never)]
    fn store_seq_zva_only_dram(buf: &mut [Line64], passes: u64) -> u64 {
        let base = buf.as_mut_ptr() as *mut u8;
        let n_lines = buf.len() as u64;
        let p_out = passes;
        // SAFETY: caller verifies `dczva_64b_supported()`; `buf` is 64B-aligned with `n_lines` lines.
        unsafe {
            asm!(
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, {n}",
                "3:",
                "dc zva, {p}",
                "add {p}, {p}, #64",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                base = in(reg) base,
                n = in(reg) n_lines,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                options(nostack),
            );
        }
        buf[0].0[0]
    }

    /// Mimic staged burst copies across `n_slots` (`128` for 2-prime or `64` for 1-prime) slots
    /// separated by `slot_stride_bytes`, writing `lines_per_slot` consecutive 64-byte lines per slot
    /// with either `stnp` or `stp`.
    #[inline(never)]
    fn store_strided_burst_dram(
        buf: &mut [Line64],
        n_slots: usize,
        slot_stride_bytes: usize,
        n_bursts: usize,
        lines_per_slot: usize,
        non_temporal: bool,
    ) -> u64 {
        let burst_bytes = lines_per_slot * 64;
        debug_assert!(n_slots * slot_stride_bytes <= buf.len() * 64);
        debug_assert!(n_bursts * burst_bytes <= slot_stride_bytes);
        let base = buf.as_mut_ptr() as *mut u8;
        // SAFETY: all writes stay inside `n_slots * slot_stride_bytes <= buf.len() * 64`.
        unsafe {
            for bi in 0..n_bursts {
                let mut slot_ptr = base.add(bi * burst_bytes);
                for _ in 0..n_slots {
                    let p = slot_ptr;
                    let cnt = lines_per_slot;
                    if non_temporal {
                        asm!(
                            "movi v16.16b, #0x42",
                            "movi v17.16b, #0x24",
                            "2:",
                            "stnp q16, q17, [{p}]",
                            "stnp q16, q17, [{p}, #32]",
                            "add {p}, {p}, #64",
                            "subs {cnt}, {cnt}, #1",
                            "b.ne 2b",
                            p = inout(reg) p => _,
                            cnt = inout(reg) cnt => _,
                            out("v16") _, out("v17") _,
                            options(nostack),
                        );
                    } else {
                        asm!(
                            "movi v16.16b, #0x42",
                            "movi v17.16b, #0x24",
                            "2:",
                            "stp q16, q17, [{p}]",
                            "stp q16, q17, [{p}, #32]",
                            "add {p}, {p}, #64",
                            "subs {cnt}, {cnt}, #1",
                            "b.ne 2b",
                            p = inout(reg) p => _,
                            cnt = inout(reg) cnt => _,
                            out("v16") _, out("v17") _,
                            options(nostack),
                        );
                    }
                    slot_ptr = slot_ptr.add(slot_stride_bytes);
                }
            }
        }
        buf[0].0[0]
    }

    /// L1D load + `prfm pldl1keep` probe (1 `prfm` per 64B line alongside 4 `ldr q`) to isolate
    /// raw L1 `prfm` issue cost on Cortex-A35.
    #[inline(never)]
    fn load_ldr_q_plus_prfm_l1(buf: &Buf16K, passes: u64) -> u64 {
        let base = buf.0.as_ptr();
        let p_out = passes;
        let sink: u64;
        // SAFETY: `buf` is 64B-aligned and 16 KiB = 64 * 256 B; `prfm` is non-faulting.
        unsafe {
            asm!(
                "2:",
                "mov {p}, {base}",
                "mov {cnt}, #64",
                "3:",
                "prfm pldl1keep, [{p}, #256]",
                "ldr q16, [{p}, #0]",   "ldr q17, [{p}, #16]",
                "ldr q18, [{p}, #32]",  "ldr q19, [{p}, #48]",
                "prfm pldl1keep, [{p}, #320]",
                "ldr q20, [{p}, #64]",  "ldr q21, [{p}, #80]",
                "ldr q22, [{p}, #96]",  "ldr q23, [{p}, #112]",
                "prfm pldl1keep, [{p}, #384]",
                "ldr q24, [{p}, #128]", "ldr q25, [{p}, #144]",
                "ldr q26, [{p}, #160]", "ldr q27, [{p}, #176]",
                "prfm pldl1keep, [{p}, #448]",
                "ldr q28, [{p}, #192]", "ldr q29, [{p}, #208]",
                "ldr q30, [{p}, #224]", "ldr q31, [{p}, #240]",
                "add {p}, {p}, #256",
                "subs {cnt}, {cnt}, #1",
                "b.ne 3b",
                "subs {p_out}, {p_out}, #1",
                "b.ne 2b",
                "umov {sink}, v31.d[0]",
                base = in(reg) base,
                p = out(reg) _,
                cnt = out(reg) _,
                p_out = inout(reg) p_out => _,
                sink = out(reg) sink,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(readonly, nostack),
            );
        }
        sink
    }

    pub fn run() {
        let mhz: f64 = std::env::var("PROBE_MHZ")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&x: &f64| x > 0.0)
            .unwrap_or(1104.0);
        println!(
            "# a35_probe PROBE_MHZ={mhz:.1} reps={REPS} dczva_64b={}",
            dczva_64b_supported()
        );
        println!("{:<32} {:>12} {:>12}", "probe", "cyc/op", "extra");

        let iters_24: u64 = 500_000; // 12M instructions per rep
        let smlal_cases: &[(&str, fn(u64) -> u64)] = &[
            ("smlal  .2d/.2s chains=1", smlal_c1),
            ("smlal  .2d/.2s chains=2", smlal_c2),
            ("smlal  .2d/.2s chains=4", smlal_c4),
            ("smlal  .2d/.2s chains=8", smlal_c8),
            ("smlal  .2d/.2s chains=12", smlal_c12),
            ("smlal  .2d/.2s chains=24", smlal_c24),
            ("smlal2 .2d/.4s chains=1", smlal2_c1),
            ("smlal2 .2d/.4s chains=2", smlal2_c2),
            ("smlal2 .2d/.4s chains=4", smlal2_c4),
            ("smlal2 .2d/.4s chains=8", smlal2_c8),
            ("smlal2 .2d/.4s chains=12", smlal2_c12),
            ("smlal2 .2d/.4s chains=24", smlal2_c24),
            ("smlal+smlal2   chains=12", smlal_pair_c12),
        ];
        for &(name, f) in smlal_cases {
            let (cpo, s) = measure_cycles_per_op(mhz, iters_24 * 24, || f(iters_24));
            println!("{name:<32} {cpo:>12.3} {:>10.4} s", s);
        }

        let iters_16: u64 = 750_000; // 12M instructions per rep
        let arith_cases: &[(&str, fn(u64) -> u64)] = &[
            ("sqrdmulh .4s (vec) lat", sqrdmulh_4s_lat),
            ("sqrdmulh .4s (vec) tp8", sqrdmulh_4s_tp),
            ("sqrdmulh .4s (idx) lat", sqrdmulh_idx_lat),
            ("sqrdmulh .4s (idx) tp8", sqrdmulh_idx_tp),
            ("mul      .4s (vec) lat", mul_4s_lat),
            ("mul      .4s (vec) tp8", mul_4s_tp),
            ("mul      .4s (idx) lat", mul_idx_lat),
            ("mul      .4s (idx) tp8", mul_idx_tp),
            ("mla      .4s (vec) lat", mla_4s_lat),
            ("mla      .4s (vec) tp8", mla_4s_tp),
            ("mls      .4s (idx) lat", mls_idx_lat),
            ("mls      .4s (idx) tp8", mls_idx_tp),
            ("add      .4s       lat", add_4s_lat),
            ("add      .4s       tp8", add_4s_tp),
            ("add      .2d       lat", add_2d_lat),
            ("add      .2d       tp8", add_2d_tp),
        ];
        for &(name, f) in arith_cases {
            let (cpo, s) = measure_cycles_per_op(mhz, iters_16 * 16, || f(iters_16));
            println!("{name:<32} {cpo:>12.3} {:>10.4} s", s);
        }

        let mut buf = Box::new(Buf16K([0u8; 16 * 1024]));
        for (i, b) in buf.0.iter_mut().enumerate() {
            *b = (i.wrapping_mul(131) ^ 0x5a) as u8;
        }
        let passes: u64 = 16_384; // 256 MiB read per rep from 16 KiB L1 buffer
        let total_bytes = (passes as f64) * 16384.0;
        let load_cases: &[(&str, u64, fn(&Buf16K, u64) -> u64)] = &[
            ("ldr q       (16B, L1 16KB)", 1024, load_ldr_q_l1),
            ("ldr q+prfm  (16B, L1 16KB)", 1024, load_ldr_q_plus_prfm_l1),
            ("ldp q,q     (32B, L1 16KB)", 512, load_ldp_qq_l1),
            ("ld1 {4q}    (64B, L1 16KB)", 256, load_ld1_4q_l1),
        ];
        for &(name, ops_per_pass, f) in load_cases {
            let (cpo, s) = measure_cycles_per_op(mhz, passes * ops_per_pass, || f(&buf, passes));
            let gbps = total_bytes / (s * 1e9);
            println!("{name:<32} {cpo:>12.3} {:>7.2} GB/s", gbps);
        }

        // Isolated DRAM store probes (`12 MiB` >> `256 KiB` L2): `stp`, `stnp`, `dc zva`, and
        // `Crt2ZSlabs`-geometry strided writes (`71.74 KiB` slot stride).
        {
            let dram_lines = 192 * 1024usize; // 12 MiB = 196,608 x 64B lines
            let mut dram_buf = vec![Line64([0u64; 8]); dram_lines];
            let seq_passes = 2u64;
            let seq_lines = seq_passes * (dram_lines as u64);
            let seq_bytes = (seq_lines as f64) * 64.0;

            let (c_stp, s_stp) =
                measure_cycles_per_op(mhz, seq_lines, || store_seq_stp_dram(&mut dram_buf, seq_passes));
            println!(
                "{:<32} {:>12.3} {:>7.2} GB/s",
                "store seq stp     (12MB, /64B)",
                c_stp,
                seq_bytes / (s_stp * 1e9)
            );
            let (c_stnp, s_stnp) = measure_cycles_per_op(mhz, seq_lines, || {
                store_seq_stnp_dram(&mut dram_buf, seq_passes)
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} GB/s",
                "store seq stnp    (12MB, /64B)",
                c_stnp,
                seq_bytes / (s_stnp * 1e9)
            );
            if dczva_64b_supported() {
                let (c_zva, s_zva) = measure_cycles_per_op(mhz, seq_lines, || {
                    store_seq_zva_only_dram(&mut dram_buf, seq_passes)
                });
                println!(
                    "{:<32} {:>12.3} {:>7.2} GB/s",
                    "store seq zva     (12MB, /64B)",
                    c_zva,
                    seq_bytes / (s_zva * 1e9)
                );
                let (c_zs, s_zs) = measure_cycles_per_op(mhz, seq_lines, || {
                    store_seq_zva_stp_dram(&mut dram_buf, seq_passes)
                });
                println!(
                    "{:<32} {:>12.3} {:>7.2} GB/s",
                    "store seq zva+stp (12MB, /64B)",
                    c_zs,
                    seq_bytes / (s_zs * 1e9)
                );
            }

            // Strided slot store probes matching `Crt2ZSlabs(tc=35, n_cols=512, s64)`:
            // `slot_stride = 71,744 B` (`1,121` lines), `128 * 71,744 B = 9.18 MiB < 12 MiB`.
            let slot_stride_bytes = 71_744usize;
            let n_chunks = 34usize; // even for 2-chunk bursts; 34 * 256B = 8,704B/slot
            let strided_lines = (128 * n_chunks * 4) as u64; // 17,408 lines = 1.114 MiB per pass
            let strided_reps = 4u64;
            let strided_ops = strided_reps * strided_lines;
            let strided_bytes = (strided_ops as f64) * 64.0;

            let (c_128_stp, s_128_stp) = measure_cycles_per_op(mhz, strided_ops, || {
                let mut acc_x = 0u64;
                for _ in 0..strided_reps {
                    acc_x ^= store_strided_burst_dram(
                        &mut dram_buf,
                        128,
                        slot_stride_bytes,
                        n_chunks * 2,
                        2,
                        false,
                    );
                }
                acc_x
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} GB/s",
                "store 128x71K 128B(stp,  /64B)",
                c_128_stp,
                strided_bytes / (s_128_stp * 1e9)
            );
            let (c_512_stnp, s_512_stnp) = measure_cycles_per_op(mhz, strided_ops, || {
                let mut acc_x = 0u64;
                for _ in 0..strided_reps {
                    // Two halves (P1 + P2) of 64 slots x 8 lines (`512 B` = 2 chunks) each.
                    acc_x ^= store_strided_burst_dram(
                        &mut dram_buf,
                        64,
                        slot_stride_bytes,
                        n_chunks / 2,
                        8,
                        true,
                    );
                    acc_x ^= store_strided_burst_dram(
                        &mut dram_buf[64 * (slot_stride_bytes / 64)..],
                        64,
                        slot_stride_bytes,
                        n_chunks / 2,
                        8,
                        true,
                    );
                }
                acc_x
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} GB/s",
                "store 64x71K 512B (stnp, /64B)",
                c_512_stnp,
                strided_bytes / (s_512_stnp * 1e9)
            );
            let (c_512_stp, s_512_stp) = measure_cycles_per_op(mhz, strided_ops, || {
                let mut acc_x = 0u64;
                for _ in 0..strided_reps {
                    acc_x ^= store_strided_burst_dram(
                        &mut dram_buf,
                        64,
                        slot_stride_bytes,
                        n_chunks / 2,
                        8,
                        false,
                    );
                    acc_x ^= store_strided_burst_dram(
                        &mut dram_buf[64 * (slot_stride_bytes / 64)..],
                        64,
                        slot_stride_bytes,
                        n_chunks / 2,
                        8,
                        false,
                    );
                }
                acc_x
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} GB/s",
                "store 64x71K 512B (stp,  /64B)",
                c_512_stp,
                strided_bytes / (s_512_stp * 1e9)
            );
        }

        // Kernel probes on L1-resident data.
        let key_a = Aes128Key::from_seed(0xC0FFEE);
        let mut a_blk = Crt2BlockA::new(12, 64);
        for col in 0..64 {
            for row in 0..12 {
                let elt = key_a.expand_ring_elt(row, col);
                a_blk.set(row, col, &elt);
            }
        }
        let mut z_buf = Crt2Z::new(64);
        let mut px = [[0u8; D]; 64];
        for (c, blk) in px.iter_mut().enumerate() {
            for (k, b) in blk.iter_mut().enumerate() {
                *b = ((c * 37 + k * 13 + 7) & 0xff) as u8;
            }
        }
        for q in 0..16 {
            let j = q * 4;
            forward_4x_u8_into_crt2(&px[j], &px[j + 1], &px[j + 2], &px[j + 3], &mut z_buf, j);
        }
        let mut acc = Crt2Acc::new(12);

        for &n_cols in &[16usize, 32, 64] {
            let dot_iters: u64 = (400_000 / n_cols as u64).max(1);
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64), || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_neon_1slot(
                        black_box(&a_blk),
                        black_box(&z_buf),
                        n_cols,
                        black_box(&mut acc),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_neon L1 (1slot n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }

        {
            let n_cols = 64usize;
            let dot_iters: u64 = 400_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64), || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_hybrid_1slot(
                        black_box(&a_blk),
                        black_box(&z_buf),
                        n_cols,
                        black_box(&mut acc),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                "dot24_hybrid L1 (1slot n=64)",
                cyc_col,
                cyc_col / 12.0
            );
        }

        // Multi-chunk A35 MAC kernels on L1-resident data (cycles per chunk-col & per smlal).
        let mut z_grp4 = Crt2ZGroup::new(4, 64);
        for ci in 0..4 {
            z_grp4.copy_from_tmp(0, ci, 0, 64, &z_buf);
        }
        let mut acc_grp4 = Crt2AccGroup::new(12, 4);
        for &n_cols in &[32usize, 64] {
            let dot_iters: u64 = 200_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64) * 2, || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_2x_a35_1slot(
                        black_box(&a_blk),
                        black_box(&z_grp4),
                        n_cols,
                        black_box(&mut acc_grp4),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_2x_a35 L1 (1slot n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }
        for &n_cols in &[32usize, 64] {
            let dot_iters: u64 = 100_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64) * 4, || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_4x_a35_1slot(
                        black_box(&a_blk),
                        black_box(&z_grp4),
                        n_cols,
                        black_box(&mut acc_grp4),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_4x_a35 L1 (1slot n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }
        for &n_cols in &[32usize, 64] {
            let dot_iters: u64 = 100_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64) * 4, || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_4x_a35_pipe0pf_1slot(
                        black_box(&a_blk),
                        black_box(&z_grp4),
                        n_cols,
                        black_box(&mut acc_grp4),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_4x_p0  L1 (0pf  n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }
        for &n_cols in &[32usize, 64] {
            let dot_iters: u64 = 100_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64) * 4, || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_4x_a35_pipe1pf_1slot(
                        black_box(&a_blk),
                        black_box(&z_grp4),
                        n_cols,
                        black_box(&mut acc_grp4),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_4x_p1  L1 (1pf  n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }
        for &n_cols in &[32usize, 64] {
            let dot_iters: u64 = 100_000 / n_cols as u64;
            let (cyc_col, _) = measure_cycles_per_op(mhz, dot_iters * (n_cols as u64) * 4, || {
                let mut sum = 0i64;
                for _ in 0..dot_iters {
                    sum = sum.wrapping_add(probe_dot24_4x_a35_pf_1slot(
                        black_box(&a_blk),
                        black_box(&z_grp4),
                        n_cols,
                        black_box(&mut acc_grp4),
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                format!("dot24_4x_p7  L1 (7pf  n={n_cols})"),
                cyc_col,
                cyc_col / 12.0
            );
        }

        // In-situ multi-slot MAC probes across L2-resident and full-block working sets.
        // Reports cycles per (slot, chunk, col) and cycles per `smlal` (`cyc / 12.0`).
        let insitu_cases: &[(&str, usize, usize, usize, u64)] = &[
            // (label, n_cols, slab_cols, tc, iters)
            ("L2-156KB n=12 tc=24", 12, 12, 24, 40),
            ("slab32   n=32 tc=24", 32, CRT2_SLAB_COLS, 24, 16),
            ("blk512   n=512 tc=35", 512, CRT2_SLAB_COLS, 35, 2),
        ];
        let modes: &[(&str, MacA35Mode)] = &[
            ("1x", MacA35Mode::Neon1x),
            ("2x", MacA35Mode::A35_2x),
            ("4x", MacA35Mode::A35_4x),
        ];
        for &(label, n_cols, slab_cols, tc, iters) in insitu_cases {
            let a_slabs = SharedCrt2SlabA::new(12, n_cols, slab_cols);
            let mut col = 0usize;
            while col + 2 <= n_cols {
                for row in 0..12 {
                    let a0 = key_a.expand_ring_elt(row, col);
                    let a1 = key_a.expand_ring_elt(row, col + 1);
                    // SAFETY: Single-threaded probe initialization.
                    unsafe { a_slabs.set_disjoint_2cols(row, col, &a0, &a1) };
                }
                col += 2;
            }
            if col < n_cols {
                for row in 0..12 {
                    let a0 = key_a.expand_ring_elt(row, col);
                    // SAFETY: Single-threaded probe initialization.
                    unsafe { a_slabs.set_disjoint_col(row, col, &a0) };
                }
            }
            let mut z_slabs = Crt2ZSlabs::new(tc, n_cols, slab_cols);
            let n_slabs = n_cols.div_ceil(slab_cols);
            for slab in 0..n_slabs {
                let n_slab = (n_cols - slab * slab_cols).min(slab_cols);
                for ci in 0..tc {
                    z_slabs.copy_from_tmp(slab, ci, 0, n_slab, &z_buf);
                }
            }
            let mut acc_grp = Crt2AccGroup::new(12, tc);
            // SAFETY: All writes to `a_slabs` completed above.
            let a_ref = unsafe { a_slabs.as_ref_ro() };
            let ops = iters * (CRT2_SLOTS as u64) * (n_cols as u64) * (tc as u64);
            for &(m_lbl, mode) in modes {
                let (cyc_col, _) = measure_cycles_per_op(mhz, ops, || {
                    for _ in 0..iters {
                        mac_slab_crt2_acc_mode(
                            black_box(a_ref),
                            black_box(&z_slabs),
                            n_cols,
                            black_box(&mut acc_grp),
                            0,
                            tc,
                            mode,
                        );
                    }
                    0
                });
                println!(
                    "{:<32} {:>12.3} {:>7.2} c/smlal",
                    format!("mac_slab {m_lbl} {label}"),
                    cyc_col,
                    cyc_col / 12.0
                );
            }
        }

        // Legacy `mac_group_crt2_acc` comparison at Kb=512, tc=24 (`4x` mode).
        {
            let n_cols = 512usize;
            let tc = 24usize;
            let iters = 2u64;
            let mut a_old = Crt2BlockA::new(12, n_cols);
            for col in (0..n_cols).step_by(2) {
                for row in 0..12 {
                    let a0 = key_a.expand_ring_elt(row, col);
                    let a1 = key_a.expand_ring_elt(row, col + 1);
                    a_old.set_2cols(row, col, &a0, &a1);
                }
            }
            let mut z_old = Crt2ZGroup::new(tc, n_cols);
            let n_subs = n_cols.div_ceil(CRT2_TILED_SUB_COLS);
            for sub in 0..n_subs {
                let n_sub = (n_cols - sub * CRT2_TILED_SUB_COLS).min(CRT2_TILED_SUB_COLS);
                for ci in 0..tc {
                    z_old.copy_from_tmp(sub, ci, 0, n_sub, &z_buf);
                }
            }
            let mut acc_old = Crt2AccGroup::new(12, tc);
            let ops = iters * (CRT2_SLOTS as u64) * (n_cols as u64) * (tc as u64);
            let (cyc_col, _) = measure_cycles_per_op(mhz, ops, || {
                let mut sum = 0i64;
                for _ in 0..iters {
                    sum = sum.wrapping_add(probe_mac_group_mode(
                        black_box(&a_old),
                        black_box(&z_old),
                        n_cols,
                        black_box(&mut acc_old),
                        tc,
                        MacA35Mode::A35_4x,
                    ));
                }
                sum as u64
            });
            println!(
                "{:<32} {:>12.3} {:>7.2} c/smlal",
                "mac_grp 4x blk512 n=512 tc=24",
                cyc_col,
                cyc_col / 12.0
            );
        }

        // Prefetched vs non-prefetched `mac_slab` on full 12 MP single-worker block (n=512, tc=35)
        // across slab widths 32 and 64.
        for &(slab_cols, s_lbl) in &[(CRT2_SLAB_COLS, "s32"), (CRT2_SLAB_COLS_PF, "s64")] {
            let n_cols = 512usize;
            let tc = 35usize;
            let iters = 2u64;
            let a_slabs = SharedCrt2SlabA::new(12, n_cols, slab_cols);
            for col in (0..n_cols).step_by(2) {
                for row in 0..12 {
                    let a0 = key_a.expand_ring_elt(row, col);
                    let a1 = key_a.expand_ring_elt(row, col + 1);
                    // SAFETY: Single-threaded probe initialization.
                    unsafe { a_slabs.set_disjoint_2cols(row, col, &a0, &a1) };
                }
            }
            let mut z_slabs = Crt2ZSlabs::new(tc, n_cols, slab_cols);
            let n_slabs = n_cols.div_ceil(slab_cols);
            for slab in 0..n_slabs {
                let n_slab = (n_cols - slab * slab_cols).min(slab_cols);
                for ci in 0..tc {
                    z_slabs.copy_from_tmp(slab, ci, 0, n_slab, &z_buf);
                }
            }
            let mut acc_grp = Crt2AccGroup::new(12, tc);
            // SAFETY: All writes to `a_slabs` completed above.
            let a_ref = unsafe { a_slabs.as_ref_ro() };
            let ops = iters * (CRT2_SLOTS as u64) * (n_cols as u64) * (tc as u64);
            let pf_cases: &[(&str, MacA35Mode, MpfA35Mode)] = if slab_cols == CRT2_SLAB_COLS_PF {
                &[
                    ("4x-no", MacA35Mode::A35_4x, MpfA35Mode::Off),
                    ("2x-pf", MacA35Mode::A35_2x, MpfA35Mode::ColdHot),
                    ("4x-cold", MacA35Mode::A35_4x, MpfA35Mode::AllCold),
                    ("4x-hot", MacA35Mode::A35_4x, MpfA35Mode::ColdHot),
                ]
            } else {
                &[("4x-hot", MacA35Mode::A35_4x, MpfA35Mode::ColdHot)]
            };
            for &(tag, mode, mpf) in pf_cases {
                let (cyc_col, _) = measure_cycles_per_op(mhz, ops, || {
                    for _ in 0..iters {
                        mac_slab_crt2_acc_mode_mpf(
                            black_box(a_ref),
                            black_box(&z_slabs),
                            n_cols,
                            black_box(&mut acc_grp),
                            0,
                            tc,
                            mode,
                            mpf,
                        );
                    }
                    0
                });
                println!(
                    "{:<32} {:>12.3} {:>7.2} c/smlal",
                    format!("mac_slab {tag} {s_lbl} blk512 tc=35"),
                    cyc_col,
                    cyc_col / 12.0
                );
            }
        }

        // In-situ DRAM `ztrans` probe matching 12 MP single-worker geometry (`m = 4096`, `tc = 35`
        // chunks at `256 KiB` stride => `9.18 MiB` pixel buffer, writing `9.18 MiB` `Crt2ZSlabs`).
        {
            let m_stride = 4096usize;
            let tc = 35usize;
            let n_cols = 512usize;
            let zt_iters = 2u64;
            let ops = zt_iters * (tc as u64) * (n_cols as u64);
            let mut dram_px = vec![0u8; tc * m_stride * D];
            for (i, b) in dram_px.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(73) ^ (i >> 8)) & 0xff) as u8;
            }
            let px_at = |idx: usize| -> &[u8] { &dram_px[idx * D..(idx + 1) * D] };

            // 1. Staged copy (`z_tmp(32)` + `copy_from_tmp`, `slab = 32`).
            let mut z_slabs32 = Crt2ZSlabs::new(tc, n_cols, CRT2_SLAB_COLS);
            let mut z_tmp32 = Crt2Z::new(32);
            let n_slabs32 = n_cols / CRT2_SLAB_COLS;
            let (c_stg, s_stg) = measure_cycles_per_op(mhz, ops, || {
                for _ in 0..zt_iters {
                    for slab in 0..n_slabs32 {
                        let k0 = slab * CRT2_SLAB_COLS;
                        for ci in 0..tc {
                            let base = ci * m_stride + k0;
                            for q in 0..(CRT2_SLAB_COLS / 4) {
                                let j = q * 4;
                                forward_4x_u8_into_crt2(
                                    px_at(base + j),
                                    px_at(base + j + 1),
                                    px_at(base + j + 2),
                                    px_at(base + j + 3),
                                    &mut z_tmp32,
                                    j,
                                );
                            }
                            z_slabs32.copy_from_tmp(slab, ci, 0, CRT2_SLAB_COLS, &z_tmp32);
                        }
                    }
                }
                0
            });
            println!(
                "{:<32} {:>12.3} {:>10.4} s",
                "ztrans DRAM staged (s32, /col)", c_stg, s_stg
            );

            // 2. Staged `stnp` non-temporal store (`z_tmp(32)` + `copy_from_tmp_stnp`, `slab = 64`).
            let mut z_slabs64 = Crt2ZSlabs::new(tc, n_cols, CRT2_SLAB_COLS_PF);
            let n_slabs64 = n_cols / CRT2_SLAB_COLS_PF;
            let (c_stnp, s_stnp) = measure_cycles_per_op(mhz, ops, || {
                for _ in 0..zt_iters {
                    for slab in 0..n_slabs64 {
                        let k0 = slab * CRT2_SLAB_COLS_PF;
                        for ci in 0..tc {
                            let base = ci * m_stride + k0;
                            for half in 0..2 {
                                let off = half * 32;
                                for q in 0..8 {
                                    let j = q * 4;
                                    forward_4x_u8_into_crt2(
                                        px_at(base + off + j),
                                        px_at(base + off + j + 1),
                                        px_at(base + off + j + 2),
                                        px_at(base + off + j + 3),
                                        &mut z_tmp32,
                                        j,
                                    );
                                }
                                z_slabs64.copy_from_tmp_stnp(slab, ci, off, 32, &z_tmp32);
                            }
                        }
                    }
                }
                0
            });
            println!(
                "{:<32} {:>12.3} {:>10.4} s",
                "ztrans DRAM stnp   (s64, /col)", c_stnp, s_stnp
            );

            // 3, 4, 5. 1-prime contiguous burst `ztrans` (`STELE_CAM_ZCOPY_A35`):
            // `1p-1c stnp` (`20 KiB` L1D staging, `256 B` = 4-line burst),
            // `1p-2c stnp` (`36 KiB` L2 staging, `512 B` = 8-line burst, `=1`),
            // and `1p-2c stp` (`36 KiB` L2 staging, `512 B` = 8-line allocating burst, `=2`).
            for &(lbl, step, non_temporal) in &[
                ("ztrans DRAM 1p-1c stnp (s64)", 1usize, true),
                ("ztrans DRAM 1p-2c stnp (s64)", 2usize, true),
                ("ztrans DRAM 1p-2c stp  (s64)", 2usize, false),
            ] {
                let mut z_p1 = Crt2ZPrime1::new(step * CRT2_SLAB_COLS_PF);
                let (c_1p, s_1p) = measure_cycles_per_op(mhz, ops, || {
                    for _ in 0..zt_iters {
                        for slab in 0..n_slabs64 {
                            let k0 = slab * CRT2_SLAB_COLS_PF;
                            let mut ci = 0usize;
                            while ci < tc {
                                let nc = (tc - ci).min(step);
                                z_p1.transform_chunks_into_zslabs_1p(
                                    &mut z_slabs64,
                                    slab,
                                    ci,
                                    nc,
                                    CRT2_SLAB_COLS_PF,
                                    non_temporal,
                                    |c_rel, j| px_at((ci + c_rel) * m_stride + k0 + j),
                                );
                                ci += nc;
                            }
                        }
                    }
                    0
                });
                println!("{lbl:<32} {c_1p:>12.3} {s_1p:>10.4} s");
            }
        }

        // Forward CRT2 pixel NTT kernel per column (default, opt-N1, neon-old, a35).
        let mut z_small = Crt2Z::new(4);
        let ntt_iters: u64 = 10_000; // 40k columns per rep
        let (cyc_col_def, s_def) = measure_cycles_per_op(mhz, ntt_iters * 4, || {
            for _ in 0..ntt_iters {
                forward_4x_u8_into_crt2(
                    black_box(&px[0]),
                    black_box(&px[1]),
                    black_box(&px[2]),
                    black_box(&px[3]),
                    black_box(&mut z_small),
                    0,
                );
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "fwd_4x_u8_crt2 (default, /col)", cyc_col_def, s_def
        );

        let (cyc_col_opt, s_opt) = measure_cycles_per_op(mhz, ntt_iters * 4, || {
            for _ in 0..ntt_iters {
                probe_forward_4x_u8_opt(
                    black_box(&px[0]),
                    black_box(&px[1]),
                    black_box(&px[2]),
                    black_box(&px[3]),
                    black_box(&mut z_small),
                    0,
                );
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "fwd_4x_u8_crt2 (opt-N1, /col)", cyc_col_opt, s_opt
        );

        let (cyc_col_neon, s_neon) = measure_cycles_per_op(mhz, ntt_iters * 4, || {
            for _ in 0..ntt_iters {
                probe_forward_4x_u8_neon(
                    black_box(&px[0]),
                    black_box(&px[1]),
                    black_box(&px[2]),
                    black_box(&px[3]),
                    black_box(&mut z_small),
                    0,
                );
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "fwd_4x_u8_crt2 (neon-old, /col)", cyc_col_neon, s_neon
        );

        let (cyc_col_a35, s_a35) = measure_cycles_per_op(mhz, ntt_iters * 4, || {
            for _ in 0..ntt_iters {
                probe_forward_4x_u8_a35(
                    black_box(&px[0]),
                    black_box(&px[1]),
                    black_box(&px[2]),
                    black_box(&px[3]),
                    black_box(&mut z_small),
                    0,
                );
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "fwd_4x_u8_crt2 (a35, /col)", cyc_col_a35, s_a35
        );

        // Matrix A transform (set_2cols) per column (default, opt-N1, a35).
        let a0 = key_a.expand_ring_elt(0, 0);
        let a1 = key_a.expand_ring_elt(0, 1);
        let mut a_small = Crt2BlockA::new(12, 4);
        let a_iters: u64 = 5_000; // 10k ring elts per rep
        let (cyc_a_elt, s_a) = measure_cycles_per_op(mhz, a_iters * 2, || {
            for _ in 0..a_iters {
                a_small.set_2cols(0, 0, black_box(&a0), black_box(&a1));
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "set_2cols A-NTT (default, /Rq)", cyc_a_elt, s_a
        );

        let (cyc_a_opt, s_a_opt) = measure_cycles_per_op(mhz, a_iters * 2, || {
            for _ in 0..a_iters {
                probe_set_2cols_opt(black_box(&mut a_small), 0, 0, black_box(&a0), black_box(&a1));
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "set_2cols A-NTT (opt-N1, /Rq)", cyc_a_opt, s_a_opt
        );

        let (cyc_a_a35, s_a_a35) = measure_cycles_per_op(mhz, a_iters * 2, || {
            for _ in 0..a_iters {
                probe_set_2cols_a35(black_box(&mut a_small), 0, 0, black_box(&a0), black_box(&a1));
            }
            0
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "set_2cols A-NTT (a35, /Rq elt)", cyc_a_a35, s_a_a35
        );

        // AES-CTR expansion (`expand_ring_elt`) and in-situ full-slab expand (`expand + set_2cols`).
        let aes_iters: u64 = 5_000;
        let (cyc_aes, s_aes) = measure_cycles_per_op(mhz, aes_iters, || {
            let mut acc_x = 0u64;
            for i in 0..aes_iters {
                let elt = key_a.expand_ring_elt((i % 12) as usize, (i / 12) as usize);
                acc_x ^= elt.0[0].0;
            }
            acc_x
        });
        println!(
            "{:<32} {:>12.3} {:>10.4} s",
            "expand_ring_elt AES (/Rq elt)", cyc_aes, s_aes
        );

        let a_slab_full = SharedCrt2SlabA::new(12, 512, CRT2_SLAB_COLS_PF);
        let exp_ops = (512 * 12) as u64;
        let (cyc_exp, s_exp) = measure_cycles_per_op(mhz, exp_ops, || {
            for col in (0..512).step_by(2) {
                for row in 0..12 {
                    let e0 = key_a.expand_ring_elt(row, col);
                    let e1 = key_a.expand_ring_elt(row, col + 1);
                    // SAFETY: Single-threaded probe with exclusive access.
                    unsafe { a_slab_full.set_disjoint_2cols(row, col, &e0, &e1) };
                }
            }
            0
        });
        println!(
            "{:<32} {cyc_exp:>12.3} {s_exp:>10.4} s",
            "expand+NTT blk512 (/Rq)"
        );

        // 4-thread DRAM contention probes matching 12 MP per-block geometry
        // (`n_cols = 512`, `tc = 35` chunks/worker, `s64`).
        {
            use std::sync::Barrier;
            let n_threads = 4usize;
            let m_stride = 4096usize;
            let tc = 35usize;
            let n_cols = 512usize;
            let n_slabs64 = n_cols / CRT2_SLAB_COLS_PF;
            let chunk_bytes = m_stride * D;
            let mut dram_px4 = vec![0u8; n_threads * tc * chunk_bytes];
            for (i, b) in dram_px4.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(53) ^ (i >> 9)) & 0xff) as u8;
            }
            let mut z_slabs_vec: Vec<Crt2ZSlabs> = (0..n_threads)
                .map(|_| Crt2ZSlabs::new(tc, n_cols, CRT2_SLAB_COLS_PF))
                .collect();
            let mut acc_vec: Vec<Crt2AccGroup> = (0..n_threads)
                .map(|_| Crt2AccGroup::new(12, tc))
                .collect();

            // SAFETY: `a_slab_full` was fully populated above and is read-only below.
            let a_ref_4t = unsafe { a_slab_full.as_ref_ro() };

            // 4T `ztrans` probes: `1p-2c stnp`, `1p-1c 20KB stnp`, and `1p-2c stp`.
            // Reports per-core `cyc/col` (`wall * 4 * mhz / total_cols`) and aggregate DRAM `GB/s`
            // assuming `576 B/col` (`64 B` pixel read + `512 B` zero-RFO `z` write).
            let zt_reps = 2u64;
            let total_cols_4t = zt_reps * (n_threads as u64) * (tc as u64) * (n_cols as u64);
            let total_bytes_4t = (total_cols_4t as f64) * 576.0;
            for &(lbl, step, non_temporal) in &[
                ("4T ztrans 1p-2c stnp (s64)", 2usize, true),
                ("4T ztrans 1p-1c 20KB (s64)", 1usize, true),
                ("4T ztrans 1p-2c stp  (s64)", 2usize, false),
            ] {
                let mut secs = Vec::with_capacity(REPS);
                for rep in 0..=REPS {
                    let bar = Barrier::new(n_threads);
                    let px_ref: &[u8] = &dram_px4;
                    let wall = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (tid, z_sl) in z_slabs_vec.iter_mut().enumerate() {
                            let bar = &bar;
                            let w_px = &px_ref[tid * tc * chunk_bytes..(tid + 1) * tc * chunk_bytes];
                            handles.push(scope.spawn(move || {
                                let mut z_p1 = Crt2ZPrime1::new(step * CRT2_SLAB_COLS_PF);
                                bar.wait();
                                let t0 = Instant::now();
                                for _ in 0..zt_reps {
                                    for slab in 0..n_slabs64 {
                                        let k0 = slab * CRT2_SLAB_COLS_PF;
                                        let mut ci = 0usize;
                                        while ci < tc {
                                            let nc = (tc - ci).min(step);
                                            z_p1.transform_chunks_into_zslabs_1p(
                                                z_sl,
                                                slab,
                                                ci,
                                                nc,
                                                CRT2_SLAB_COLS_PF,
                                                non_temporal,
                                                |c_rel, j| {
                                                    let off = ((ci + c_rel) * m_stride + k0 + j) * D;
                                                    &w_px[off..off + D]
                                                },
                                            );
                                            ci += nc;
                                        }
                                    }
                                }
                                t0.elapsed().as_secs_f64()
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    });
                    if rep > 0 {
                        secs.push(wall);
                    }
                }
                let med_s = median(secs);
                let cyc_col = (med_s * (n_threads as f64) * mhz * 1e6) / (total_cols_4t as f64);
                let gbps = total_bytes_4t / (med_s * 1e9);
                println!("{lbl:<32} {cyc_col:>12.3} {:>7.2} GB/s", gbps);
            }

            // 4T `mac_slab 4x-hot (s64 blk512 tc=35)` probe.
            {
                let mac_reps = 2u64;
                let total_ops_4t =
                    mac_reps * (n_threads as u64) * (CRT2_SLOTS as u64) * (n_cols as u64) * (tc as u64);
                let mut secs = Vec::with_capacity(REPS);
                for rep in 0..=REPS {
                    let bar = Barrier::new(n_threads);
                    let wall = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (z_sl, acc_g) in z_slabs_vec.iter().zip(acc_vec.iter_mut()) {
                            let bar = &bar;
                            handles.push(scope.spawn(move || {
                                bar.wait();
                                let t0 = Instant::now();
                                for _ in 0..mac_reps {
                                    mac_slab_crt2_acc_mode_mpf(
                                        black_box(a_ref_4t),
                                        black_box(z_sl),
                                        n_cols,
                                        black_box(acc_g),
                                        0,
                                        tc,
                                        MacA35Mode::A35_4x,
                                        MpfA35Mode::ColdHot,
                                    );
                                }
                                t0.elapsed().as_secs_f64()
                            }));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    });
                    if rep > 0 {
                        secs.push(wall);
                    }
                }
                let med_s = median(secs);
                let cyc_col = (med_s * (n_threads as f64) * mhz * 1e6) / (total_ops_4t as f64);
                println!(
                    "{:<32} {:>12.3} {:>7.2} c/smlal",
                    "4T mac_slab 4x-hot (s64, /col)",
                    cyc_col,
                    cyc_col / 12.0
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn main() {
    aarch64_probe::run();
}
