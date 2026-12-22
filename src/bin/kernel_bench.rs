//! Micro-benchmarks of the editor's hot kernels: the NTT-domain multiply-accumulate at several
//! working-set sizes (cache-resident and streamed), the forward transforms, the SHAKE256
//! randomness stream, and the constant-time discrete Gaussian sampler.
//!
//! Each line reports the best of `KB_REPS` (default 7) repetitions in nanoseconds per
//! operation. `KB_SIGMA` sets the Gaussian width (default 1_000_003).

use std::hint::black_box;
use std::time::Instant;

use stele::field::F;
use stele::mac16::{RqNtt, RqNttAcc};
use stele::ring::D;
use stele::zk::{DiscreteGaussian, Shake256Rng, ZkRng};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn best_ns(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_nanos() as f64);
    }
    best
}

fn lcg_ntt(n: usize, seed: u64) -> Vec<RqNtt> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut e = [F::ZERO; D];
            for c in e.iter_mut() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *c = F::from_u64(s ^ (s >> 29));
            }
            RqNtt(e)
        })
        .collect()
}


/// Instruction-rate probes: each loop body holds eight copies of one instruction (or pair)
/// with independent destinations (throughput) or one dependent chain (latency).
#[cfg(target_arch = "aarch64")]
mod probes {
    use core::arch::asm;
    use std::time::Instant;

    const ITERS: u64 = 2_000_000;

    macro_rules! gpr_tput {
        ($name:ident, $($ins:literal),+) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: the loop only writes the declared scratch registers.
                unsafe {
                    asm!(
                        "2:",
                        $($ins,)+
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        in("x0") 0x9E37_79B9_7F4A_7C15u64, in("x1") 0xC2B2_AE3D_27D4_EB4Fu64,
                        in("x10") 3u64, in("x11") 5u64,
                        out("x2") _, out("x3") _, out("x4") _, out("x5") _,
                        out("x6") _, out("x7") _, out("x8") _, out("x9") _,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }

    gpr_tput!(mul64, "mul x2, x0, x1", "mul x3, x0, x1", "mul x4, x0, x1", "mul x5, x0, x1",
        "mul x6, x0, x1", "mul x7, x0, x1", "mul x8, x0, x1", "mul x9, x0, x1");
    gpr_tput!(umulh64, "umulh x2, x0, x1", "umulh x3, x0, x1", "umulh x4, x0, x1", "umulh x5, x0, x1",
        "umulh x6, x0, x1", "umulh x7, x0, x1", "umulh x8, x0, x1", "umulh x9, x0, x1");
    gpr_tput!(umull32, "umull x2, w0, w1", "umull x3, w0, w1", "umull x4, w0, w1", "umull x5, w0, w1",
        "umull x6, w0, w1", "umull x7, w0, w1", "umull x8, w0, w1", "umull x9, w0, w1");
    gpr_tput!(mul_umulh_pair, "mul x2, x0, x1", "umulh x3, x0, x1", "mul x4, x0, x1", "umulh x5, x0, x1",
        "mul x6, x0, x1", "umulh x7, x0, x1", "mul x8, x0, x1", "umulh x9, x0, x1");
    gpr_tput!(add64, "add x2, x0, x1", "add x3, x0, x1", "add x4, x0, x1", "add x5, x0, x1",
        "add x6, x0, x1", "add x7, x0, x1", "add x8, x0, x1", "add x9, x0, x1");

    gpr_tput!(add_lsl32, "add x2, x0, x1, lsl #32", "add x3, x0, x1, lsl #32", "add x4, x0, x1, lsl #32",
        "add x5, x0, x1, lsl #32", "add x6, x0, x1, lsl #32", "add x7, x0, x1, lsl #32",
        "add x8, x0, x1, lsl #32", "add x9, x0, x1, lsl #32");
    gpr_tput!(add_lsl2, "add x2, x0, x1, lsl #2", "add x3, x0, x1, lsl #2", "add x4, x0, x1, lsl #2",
        "add x5, x0, x1, lsl #2", "add x6, x0, x1, lsl #2", "add x7, x0, x1, lsl #2",
        "add x8, x0, x1, lsl #2", "add x9, x0, x1, lsl #2");
    gpr_tput!(eor_ror, "eor x2, x0, x1, ror #32", "eor x3, x0, x1, ror #32", "eor x4, x0, x1, ror #32",
        "eor x5, x0, x1, ror #32", "eor x6, x0, x1, ror #32", "eor x7, x0, x1, ror #32",
        "eor x8, x0, x1, ror #32", "eor x9, x0, x1, ror #32");
    gpr_tput!(umull_add_lsl32, "umull x2, w0, w1", "add x3, x0, x1, lsl #32", "umull x4, w0, w1",
        "add x5, x0, x1, lsl #32", "umull x6, w0, w1", "add x7, x0, x1, lsl #32",
        "umull x8, w0, w1", "add x9, x0, x1, lsl #32");
    gpr_tput!(mul64_small, "mul x2, x10, x11", "mul x3, x10, x11", "mul x4, x10, x11", "mul x5, x10, x11",
        "mul x6, x10, x11", "mul x7, x10, x11", "mul x8, x10, x11", "mul x9, x10, x11");
    gpr_tput!(umulh64_small, "umulh x2, x10, x11", "umulh x3, x10, x11", "umulh x4, x10, x11",
        "umulh x5, x10, x11", "umulh x6, x10, x11", "umulh x7, x10, x11", "umulh x8, x10, x11",
        "umulh x9, x10, x11");

    macro_rules! gpr_lat {
        ($name:ident, $ins:literal) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: the loop only writes the declared scratch registers.
                unsafe {
                    asm!(
                        "2:",
                        $ins, $ins, $ins, $ins, $ins, $ins, $ins, $ins,
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        inout("x0") 0x9E37_79B9_7F4A_7C15u64 => _, in("x1") 0xC2B2_AE3D_27D4_EB4Fu64,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }
    gpr_lat!(mul64_lat, "mul x0, x0, x1");
    gpr_lat!(umulh64_lat, "umulh x0, x0, x1");
    gpr_lat!(umull32_lat, "umull x0, w0, w1");

    macro_rules! neon_tput {
        ($name:ident, $($ins:literal),+) => {
            #[inline(never)]
            pub fn $name() -> f64 {
                let t0 = Instant::now();
                // SAFETY: NEON is mandatory on AArch64; the loop only writes scratch registers.
                unsafe {
                    asm!(
                        "movi v0.16b, #0x35",
                        "movi v1.16b, #0x5b",
                        "2:",
                        $($ins,)+
                        "subs {n}, {n}, #1",
                        "b.ne 2b",
                        n = inout(reg) ITERS => _,
                        out("v0") _, out("v1") _,
                        out("v2") _, out("v3") _, out("v4") _, out("v5") _,
                        out("v6") _, out("v7") _, out("v16") _, out("v17") _,
                        options(nostack),
                    );
                }
                t0.elapsed().as_nanos() as f64 / (ITERS as f64 * 8.0)
            }
        };
    }
    neon_tput!(neon_umull, "umull v2.2d, v0.2s, v1.2s", "umull v3.2d, v0.2s, v1.2s",
        "umull v4.2d, v0.2s, v1.2s", "umull v5.2d, v0.2s, v1.2s", "umull v6.2d, v0.2s, v1.2s",
        "umull v7.2d, v0.2s, v1.2s", "umull v16.2d, v0.2s, v1.2s", "umull v17.2d, v0.2s, v1.2s");
    neon_tput!(neon_umlal, "umlal v2.2d, v0.2s, v1.2s", "umlal v3.2d, v0.2s, v1.2s",
        "umlal v4.2d, v0.2s, v1.2s", "umlal v5.2d, v0.2s, v1.2s", "umlal v6.2d, v0.2s, v1.2s",
        "umlal v7.2d, v0.2s, v1.2s", "umlal v16.2d, v0.2s, v1.2s", "umlal v17.2d, v0.2s, v1.2s");
    neon_tput!(neon_usra, "usra v2.2d, v0.2d, #32", "usra v3.2d, v0.2d, #32",
        "usra v4.2d, v0.2d, #32", "usra v5.2d, v0.2d, #32", "usra v6.2d, v0.2d, #32",
        "usra v7.2d, v0.2d, #32", "usra v16.2d, v0.2d, #32", "usra v17.2d, v0.2d, #32");
    neon_tput!(neon_add, "add v2.2d, v0.2d, v1.2d", "add v3.2d, v0.2d, v1.2d",
        "add v4.2d, v0.2d, v1.2d", "add v5.2d, v0.2d, v1.2d", "add v6.2d, v0.2d, v1.2d",
        "add v7.2d, v0.2d, v1.2d", "add v16.2d, v0.2d, v1.2d", "add v17.2d, v0.2d, v1.2d");
    neon_tput!(neon_tbl4, "tbl v2.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v3.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v16.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v17.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v0.16b",
        "tbl v2.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v3.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v16.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b",
        "tbl v17.16b, {{v4.16b, v5.16b, v6.16b, v7.16b}}, v1.16b");

    pub fn run() {
        for (name, f) in [
            ("mul64", mul64 as fn() -> f64),
            ("umulh64", umulh64),
            ("mul+umulh", mul_umulh_pair),
            ("umull32", umull32),
            ("add64", add64),
            ("add_lsl32", add_lsl32),
            ("add_lsl2", add_lsl2),
            ("eor_ror32", eor_ror),
            ("umull32+add_lsl32", umull_add_lsl32),
            ("mul64_operands_3x5", mul64_small),
            ("umulh64_operands_3x5", umulh64_small),
            ("mul64_latency", mul64_lat),
            ("umulh64_latency", umulh64_lat),
            ("umull32_latency", umull32_lat),
            ("neon_umull", neon_umull),
            ("neon_umlal", neon_umlal),
            ("neon_usra", neon_usra),
            ("neon_add", neon_add),
            ("neon_tbl4", neon_tbl4),
        ] {
            let best = (0..5).map(|_| f()).fold(f64::INFINITY, f64::min);
            println!("KB probe {name} ns_per_insn={best:.3}");
        }
    }
}

fn main() {
    let sections = std::env::var("KB_SECTIONS").unwrap_or_else(|_| "probe+mac+ntt+fq4+shake+gauss".into());
    let on = |name: &str| sections.split('+').any(|s| s == name);
    #[cfg(target_arch = "aarch64")]
    if on("probe") {
        probes::run();
    }
    #[cfg(target_arch = "aarch64")]
    println!("KB ntt_mac_kernel={:?}", stele::mac16::a64_ntt_mac());
    let reps = env_usize("KB_REPS", 7);
    let sigma = env_usize("KB_SIGMA", 1_000_003) as u64;

    // NTT-domain multiply-accumulate: one accumulator over `n` element pairs (`n = 1` is one
    // product followed by the final reduction).
    let mac_sizes: &[usize] = if on("mac") { &[1, 2, 16, 1500, 40_000] } else { &[] };
    for &n in mac_sizes {
        let a = lcg_ntt(n, 1);
        let b = lcg_ntt(n, 2);
        let passes = (200_000 / n).max(1);
        let ns = best_ns(reps, || {
            for _ in 0..passes {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a, &b);
                black_box(acc.finish_ntt());
            }
        });
        println!(
            "KB mac_slice n={n} bytes_per_operand={} ns_per_mac={:.1}",
            n * 512,
            ns / (passes * n) as f64
        );
        let ns = best_ns(reps, || {
            for _ in 0..passes {
                let mut acc = RqNttAcc::new();
                for (x, y) in a.iter().zip(b.iter()) {
                    acc.mac(x, y);
                }
                black_box(acc.finish_ntt());
            }
        });
        println!("KB mac n={n} ns_per_mac={:.1}", ns / (passes * n) as f64);
    }

    // Row-major matrix times vector with one accumulator per row (the terminal trial shape).
    let matvec_shapes: &[(usize, usize)] = if on("mac") { &[(26, 299)] } else { &[] };
    for &(rows, cols) in matvec_shapes {
        let a = lcg_ntt(rows * cols, 3);
        let x = lcg_ntt(cols, 4);
        let ns = best_ns(reps, || {
            for row in 0..rows {
                let mut acc = RqNttAcc::new();
                acc.mac_slice(&a[row * cols..(row + 1) * cols], &x);
                black_box(acc.finish_ntt());
            }
        });
        println!("KB matvec rows={rows} cols={cols} ns_per_mac={:.1}", ns / (rows * cols) as f64);
    }

    // Forward and inverse transforms.
    if on("ntt") {
        let n = 4096usize;
        let src: Vec<[i16; D]> =
            (0..n).map(|i| std::array::from_fn(|k| ((i * 31 + k * 7) % 2048) as i16 - 1024)).collect();
        let src64: Vec<[i64; D]> = src.iter().map(|p| std::array::from_fn(|k| (p[k] as i64) << 20)).collect();
        let mut dst = vec![RqNtt([F::ZERO; D]); n];
        let ns = best_ns(reps, || {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = RqNtt::forward_i16(s);
            }
            black_box(&dst);
        });
        println!("KB forward_i16 ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            for (d, s) in dst.iter_mut().zip(src64.iter()) {
                *d = RqNtt::forward_i64(s);
            }
            black_box(&dst);
        });
        println!("KB forward_i64 ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            for d in dst.iter() {
                black_box(d.inverse());
            }
        });
        println!("KB inverse ns={:.1}", ns / n as f64);
    }

    // F_{q^4}: product, square, and the delayed-reduction product accumulators.
    if on("fq4") {
        use stele::fext::{ExtProdAcc, Fq4};
        let n = 4096usize;
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            F::from_u64(s ^ (s >> 31))
        };
        let xs: Vec<Fq4> = (0..n).map(|_| Fq4::from_base_coeffs(next(), next(), next(), next())).collect();
        let ys: Vec<Fq4> = (0..n).map(|_| Fq4::from_base_coeffs(next(), next(), next(), next())).collect();
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_karatsuba(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_karatsuba ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_lazy(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_lazy ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for (x, y) in xs.iter().zip(ys.iter()) {
                acc = acc.add(black_box(*x).mul_kara_lazy(*y));
            }
            black_box(acc);
        });
        println!("KB fq4_mul_kara_lazy ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for x in xs.iter() {
                acc = acc.add(black_box(*x).square_karatsuba());
            }
            black_box(acc);
        });
        println!("KB fq4_square_karatsuba ns={:.1}", ns / n as f64);
        let ns = best_ns(reps, || {
            let mut acc = Fq4::ZERO;
            for x in xs.iter() {
                acc = acc.add(black_box(*x).square_lazy());
            }
            black_box(acc);
        });
        println!("KB fq4_square_lazy ns={:.1}", ns / n as f64);
        {
            let ns = best_ns(reps, || {
                let mut acc = stele::fext::Fq4ProdAcc::default();
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc.mac(*x, *y);
                }
                black_box(acc.reduce());
            });
            println!("KB fq4_prod_acc_schoolbook ns_per_mac={:.1}", ns / n as f64);
            let ns = best_ns(reps, || {
                let mut acc = stele::fext::Fq4KaraProdAcc::default();
                for (x, y) in xs.iter().zip(ys.iter()) {
                    acc.mac(*x, *y);
                }
                black_box(acc.reduce());
            });
            println!("KB fq4_prod_acc_karatsuba ns_per_mac={:.1}", ns / n as f64);
            // Segments of eight terms, as in the sum-check inner loops.
            for (name, kara) in [("schoolbook", false), ("karatsuba", true)] {
                let ns = best_ns(reps, || {
                    let mut total = Fq4::ZERO;
                    for (xc, yc) in xs.as_chunks::<8>().0.iter().zip(ys.as_chunks::<8>().0.iter()) {
                        if kara {
                            let mut acc = stele::fext::Fq4KaraProdAcc::default();
                            for (x, y) in xc.iter().zip(yc.iter()) {
                                acc.mac(*x, *y);
                            }
                            total = total.add(acc.reduce());
                        } else {
                            let mut acc = stele::fext::Fq4ProdAcc::default();
                            for (x, y) in xc.iter().zip(yc.iter()) {
                                acc.mac(*x, *y);
                            }
                            total = total.add(acc.reduce());
                        }
                    }
                    black_box(total);
                });
                println!("KB fq4_prod_acc_{name}_segments_of_8 ns_per_mac={:.1}", ns / n as f64);
            }
        }
    }

    // SHAKE256 randomness stream.
    if on("shake") {
        let seed = [7u8; 64];
        let mut buf = vec![0u8; 1 << 20];
        let ns = best_ns(reps, || {
            let mut rng = Shake256Rng::from_seed(b"kernel-bench", &seed);
            rng.fill_bytes(&mut buf);
            black_box(&buf);
        });
        println!("KB shake256_stream ns_per_byte={:.3}", ns / buf.len() as f64);
    }

    // Centered discrete Gaussian, 64 coefficients per call as in the proof system.
    if on("gauss") {
        let seed = [9u8; 64];
        let gauss = DiscreteGaussian::new_centered(sigma);
        let polys = 2048usize;
        let mut out = vec![[0i64; D]; polys];
        let mut digest = 0u64;
        let ns = best_ns(reps, || {
            let mut rng = Shake256Rng::from_seed(b"kernel-bench", &seed);
            for poly in out.iter_mut() {
                gauss.sample_into(&mut rng, poly);
            }
            digest = out.iter().flatten().fold(rng.next_u64(), |h, &v| {
                (h ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23)
            });
        });
        println!(
            "KB gauss sigma={sigma} ns_per_sample={:.1} digest={digest:016x}",
            ns / (polys * D) as f64
        );
        // One attempt on fixed randomness (keeps the out-of-line attempt in the binary).
        let (accept, value) = gauss.centered_attempt_outlined(&[1, 2, 3], 1, sigma / 3, &[4, 5, 6]);
        println!("KB gauss_attempt accept={accept} value={value}");
    }
}
