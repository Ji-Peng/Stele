//! Verifier evaluations `T~(rho_w, sigma_v)` for the rotation and `k x k` downscale edits.
//!
//! Both use split `eq` tables `eq(x, i) = hi[i >> L] lo[i & mask]` and keep the high factors
//! out of the inner loops: every inner term is one delayed-reduction product of two low-table
//! entries (or of a cached high factor and a precomputed low-table combination), and the high
//! factors are applied once per run of equal high indices.

use super::*;
use crate::fext::ExtProdAcc;

/// Runtime toggle for [`eval_q_t_downscale_window_comb`] (`STELE_VQT_DOWN_FAST=0` restores the
/// per-term evaluation).
pub(super) fn vqt_down_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_DOWN_FAST").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// `T~(rho_w, sigma_v)` of a `factor x factor` downscale of the crop window
/// `(x0, y0, cw, ch)` (`C` channels): every output byte `k = yo row_out + xo C + c` sums the
/// input bytes `j = ((y0 + yo f + dy) w_in + x0 + xo f + dx) C + c`, `dx, dy < f`.
///
/// With `comb[l] = sum_{dx < f} eq_v_lo[l + dx C]`, an output byte whose `f` bytes per input row
/// stay in one low group of `sigma_v` contributes
/// `eq_w_hi * eq_w_lo[k] * sum_dy eq_v_hi[j_dy] * comb[j_dy & mask]`; runs of output bytes with
/// equal high indices accumulate `eq_w_lo * comb` per `dy` with delayed reduction.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_q_t_downscale_window_comb<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    n_v: usize,
    m_w: usize,
    rho_w: &[E],
    sigma_v: &[E],
    threads: usize,
) -> E {
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_out = w_out * channels;
    let c_n = channels;
    let f = factor;

    let eff_ell_w = eff_bit_len(m_w);
    let eff_ell_v = eff_bit_len(n_v);
    let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
    let rho_eff = &rho_w[..eff_ell_w];
    let sig_eff = &sigma_v[..eff_ell_v];

    let lo_w = eff_ell_w / 2;
    let mask_w = (1usize << lo_w) - 1;
    let eq_w_lo = eq_table_ext(&rho_eff[..lo_w]);
    let eq_w_hi = eq_table_ext(&rho_eff[lo_w..]);

    let lo_v = eff_ell_v / 2;
    let mask_v = (1usize << lo_v) - 1;
    let group_v = mask_v + 1;
    let eq_v_lo = eq_table_ext(&sig_eff[..lo_v]);
    let eq_v_hi = eq_table_ext(&sig_eff[lo_v..]);

    // A pixel's `f` bytes of one channel span `(f - 1) C + 1` low entries.
    let reach = (f - 1) * c_n;
    let comb: Vec<E> = if group_v > reach {
        (0..group_v - reach)
            .map(|l| {
                let mut s = eq_v_lo[l];
                for dx in 1..f {
                    s = s.add(eq_v_lo[l + dx * c_n]);
                }
                s
            })
            .collect()
    } else {
        Vec::new()
    };

    let eval_v = |j: usize| eq_v_hi[j >> lo_v].mul(eq_v_lo[j & mask_v]);
    let eval_w = |k: usize| eq_w_hi[k >> lo_w].mul(eq_w_lo[k & mask_w]);

    let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
        let mut total = E::ZERO;
        let mut j_rows = vec![0usize; f];
        let mut acc: Vec<E::ProdAcc> = vec![E::ProdAcc::default(); f];
        let mut hv: Vec<usize> = vec![usize::MAX; f];
        for yo in yo_lo..yo_hi {
            let k_row = yo * row_out;
            for (dy, jr) in j_rows.iter_mut().enumerate() {
                *jr = ((y0 + yo * f + dy) * w_in + x0) * c_n;
            }
            let mut hw = usize::MAX;
            let mut open = false;
            // Applies the high factors of the current run and clears its accumulators.
            let flush = |acc: &mut [E::ProdAcc], hv: &[usize], hw: usize, total: &mut E| {
                let mut s = E::ZERO;
                for dy in 0..f {
                    let a = core::mem::take(&mut acc[dy]).reduce();
                    s = s.add(eq_v_hi[hv[dy]].mul(a));
                }
                *total = total.add(eq_w_hi[hw].mul(s));
            };
            for xo in 0..w_out {
                let k_pix = k_row + xo * c_n;
                let ok_w = (k_pix & mask_w) + c_n - 1 <= mask_w;
                let mut ok = ok_w && !comb.is_empty();
                for &jr in j_rows.iter() {
                    let j0 = jr + xo * f * c_n;
                    ok &= (j0 & mask_v) + reach + c_n - 1 <= mask_v;
                }
                if !ok {
                    // Exact per-term evaluation for pixels whose bytes cross a low group.
                    for c in 0..c_n {
                        let ew = eval_w(k_pix + c);
                        let mut sv = E::ZERO;
                        for &jr in j_rows.iter() {
                            let j0 = jr + xo * f * c_n + c;
                            for dx in 0..f {
                                sv = sv.add(eval_v(j0 + dx * c_n));
                            }
                        }
                        total = total.add(ew.mul(sv));
                    }
                    continue;
                }
                let hw_i = k_pix >> lo_w;
                let mut same = open && hw_i == hw;
                for dy in 0..f {
                    same &= ((j_rows[dy] + xo * f * c_n) >> lo_v) == hv[dy];
                }
                if !same {
                    if open {
                        flush(&mut acc, &hv, hw, &mut total);
                    }
                    hw = hw_i;
                    for dy in 0..f {
                        hv[dy] = (j_rows[dy] + xo * f * c_n) >> lo_v;
                    }
                    open = true;
                }
                let lw = k_pix & mask_w;
                for dy in 0..f {
                    let lv = (j_rows[dy] + xo * f * c_n) & mask_v;
                    for c in 0..c_n {
                        acc[dy].mac(eq_w_lo[lw + c], comb[lv + c]);
                    }
                }
            }
            if open {
                flush(&mut acc, &hv, hw, &mut total);
            }
        }
        total
    };

    let threads = threads.max(1);
    let workers = threads.min(h_out.max(1));
    let raw = if workers <= 1 || m_w.saturating_mul(factor) < 8192 {
        eval_rows(0, h_out)
    } else {
        let mut acc = E::ZERO;
        for part in crate::pool::par_map_range(workers, h_out, eval_rows) {
            acc = acc.add(part);
        }
        acc
    };
    hi_factor.mul(raw)
}

/// Runtime toggle for [`eval_q_t_rotate_dtab`] (`STELE_VQT_ROT_FAST=0` restores the per-term
/// evaluation).
pub(super) fn vqt_rot_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_ROT_FAST").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Runtime toggle for the crossing tables of [`eval_q_t_rotate_dtab`] (`STELE_VQT_ROT_XTAB=0`
/// restores the per-segment evaluation of pixels whose channels cross a low group).
fn vqt_rot_xtab_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_ROT_XTAB").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Runtime toggle for the AVX2 products of [`eval_q_t_rotate_dtab`] over `F_{q^4}`
/// (`STELE_VQT_ROT_SIMD=0` restores the scalar delayed-reduction products; same value).
#[cfg(target_arch = "x86_64")]
fn vqt_rot_simd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_ROT_SIMD").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// AVX2 run accumulator of `F_{q^4}` products `sum h * d` with a cached factor `h`.
///
/// In the power basis of `v` (`v^4 = 3`) the product `r = p * q` has coordinates
/// `r_k = sum_i p_i M[k][i]` with `M` built from `q` and `3 q` (as in [`Fq4::mul_lazy`]).
/// `rows(q)[i]` holds column `i` of `M`, so one term is four lane-parallel `p_i * M[.][i]`
/// products, accumulated as `lo + mid * 2^32 (mod P)` per output coordinate.
#[cfg(target_arch = "x86_64")]
mod rot_simd {
    use crate::fext::Fq4;
    use crate::field::F;
    use core::arch::x86_64::*;

    /// The four columns of the product matrix of `q` (lane `k` = output coordinate `k`).
    pub(super) type QRows = [[u64; 4]; 4];

    pub(super) fn rows(q: Fq4) -> QRows {
        let q = [q.c0.c0.0, q.c1.c0.0, q.c0.c1.0, q.c1.c1.0];
        let (q1x3, q2x3, q3x3) = (F(q[1]).mul_eta().0, F(q[2]).mul_eta().0, F(q[3]).mul_eta().0);
        [
            [q[0], q[1], q[2], q[3]],
            [q3x3, q[0], q[1], q[2]],
            [q2x3, q3x3, q[0], q[1]],
            [q1x3, q2x3, q3x3, q[0]],
        ]
    }

    #[repr(C, align(32))]
    #[derive(Default)]
    pub(super) struct Acc {
        lo: [u64; 4],
        mid: [u64; 4],
    }

    impl Acc {
        /// `self += q * d` with `rows = rows(q)`.
        ///
        /// # Safety
        /// AVX2 must be available.
        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn mac(&mut self, rows: &QRows, d: &Fq4) {
            let p = [d.c0.c0.0, d.c1.c0.0, d.c0.c1.0, d.c1.c1.0];
            let lo = self.lo.as_mut_ptr();
            let mid = self.mid.as_mut_ptr();
            let m32 = _mm256_set1_epi64x(0xFFFF_FFFF);
            for i in 0..4 {
                let x = _mm256_set1_epi64x(p[i] as i64);
                let y = _mm256_loadu_si256(rows[i].as_ptr() as *const __m256i);
                crate::mac16::limb2_mac_prod_avx2(x, y, m32, lo, mid);
            }
        }

        /// The accumulated sum; resets the accumulator.
        ///
        /// # Safety
        /// AVX2 must be available.
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn take(&mut self) -> Fq4 {
            let v = crate::mac16::finish_avx2::reduce_lo_mid(
                _mm256_load_si256(self.lo.as_ptr() as *const __m256i),
                _mm256_load_si256(self.mid.as_ptr() as *const __m256i),
            );
            let mut r = [0u64; 4];
            _mm256_storeu_si256(r.as_mut_ptr() as *mut __m256i, v);
            *self = Self::default();
            Fq4::from_base_coeffs(F(r[0]), F(r[2]), F(r[1]), F(r[3]))
        }
    }
}

/// Runtime toggle for carrying the next-group channels of [`eval_q_t_rotate_dtab`]'s 90/270
/// degree runs into the following run (`STELE_VQT_ROT_CARRY=0` multiplies them by their own
/// high factors at once; same value).
fn vqt_rot_carry_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_ROT_CARRY").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Low bits of the channel table of [`eval_q_t_rotate_dtab`].
const ROT_A: usize = 6;
/// Crop columns per band of the column-band traversal of [`eval_q_t_rotate_dtab`].
const ROT_BAND: usize = 64;

/// `eq(x, i)` split as `top[i >> (a + m)] * mid[(i >> a) & (2^m - 1)] * low[i & (2^a - 1)]`.
struct Eq3<E: ExtField> {
    m: usize,
    low: Vec<E>,
    mid: Vec<E>,
    top: Vec<E>,
}

impl<E: ExtField> Eq3<E> {
    fn new(x: &[E], a: usize) -> Self {
        let m = (x.len() - a) / 2;
        Self {
            m,
            low: eq_table_ext(&x[..a]),
            mid: eq_table_ext(&x[a..a + m]),
            top: eq_table_ext(&x[a + m..]),
        }
    }

    /// The high factor of every index `i` with `i >> a == key`.
    #[inline(always)]
    fn high(&self, key: usize) -> E {
        self.top[key >> self.m].mul(self.mid[key & ((1usize << self.m) - 1)])
    }
}

/// `T~(rho_w, sigma_v)` of `CropRotate`: `sum` over crop pixels and channels of
/// `eq(sigma_v, j + c) eq(rho_w, k + c)` (input byte `j`, output byte `k` of the pixel).
///
/// With `D[jl][kl] = sum_c eq_v_low[jl + c] eq_w_low[kl + c]` over the low `a = 6` bits, a pixel
/// whose channels stay inside one low group of both indices contributes
/// `Hv(j >> a) Hw(k >> a) D[j & 63][k & 63]`. For 90 and 270 degrees, `k` runs contiguously
/// down each crop column, so the crop is swept in bands of columns: every column caches its
/// `Hw`, and every run of a band row with equal `Hv` accumulates `Hw * D` with delayed
/// reduction. For 180 degrees both indices run contiguously along crop rows, and every run with
/// equal `(Hv, Hw)` just sums `D` entries. Other pixels are evaluated term by term.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_q_t_rotate_dtab<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    rot: u16,
    n_v: usize,
    m_w: usize,
    rho_w: &[E],
    sigma_v: &[E],
    threads: usize,
) -> Option<E> {
    let c_n = channels;
    let eff_ell_w = eff_bit_len(m_w);
    let eff_ell_v = eff_bit_len(n_v);
    if eff_ell_w < ROT_A + 2 || eff_ell_v < ROT_A + 2 || c_n > 1 << (ROT_A - 1) {
        return None;
    }
    let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
    let ev = Eq3::new(&sigma_v[..eff_ell_v], ROT_A);
    let ew = Eq3::new(&rho_w[..eff_ell_w], ROT_A);
    let g = 1usize << ROT_A;
    let mask = g - 1;
    let xt = vqt_rot_xtab_enabled();
    let mut dtab = vec![E::ZERO; g * g];
    // With crossing tables, `dtab[jl][kl]` holds the channels that stay in both low groups and
    // `xtab[jl][kl]` the channels that move to the next group of `k` only, of `j` only, and of
    // both (`C <= 2^(a - 1)`, so a pixel touches at most two groups of either index).
    let mut xtab: Vec<[E; 3]> = Vec::new();
    if xt {
        xtab = vec![[E::ZERO; 3]; g * g];
        for jl in 0..g {
            for kl in 0..g {
                let mut acc = [E::ProdAcc::default(); 4];
                for c in 0..c_n {
                    let (a, b) = (jl + c, kl + c);
                    acc[2 * (a >> ROT_A) + (b >> ROT_A)].mac(ev.low[a & mask], ew.low[b & mask]);
                }
                dtab[jl * g + kl] = acc[0].reduce();
                if jl + c_n > g || kl + c_n > g {
                    xtab[jl * g + kl] = [acc[1].reduce(), acc[2].reduce(), acc[3].reduce()];
                }
            }
        }
    } else {
        for jl in 0..=g - c_n {
            for kl in 0..=g - c_n {
                let mut acc = E::ProdAcc::default();
                for c in 0..c_n {
                    acc.mac(ev.low[jl + c], ew.low[kl + c]);
                }
                dtab[jl * g + kl] = acc.reduce();
            }
        }
    }
    let (cwi, chi, ci) = (cw as isize, ch as isize, c_n as isize);
    // Output byte of crop pixel `(0, cy)` and the signed output step per crop column.
    let row_map = |cy: usize| -> (isize, isize) {
        let cy = cy as isize;
        match rot {
            90 => ((chi - 1 - cy) * ci, chi * ci),
            180 => (((chi - 1 - cy) * cwi + (cwi - 1)) * ci, -ci),
            270 => (((cwi - 1) * chi + cy) * ci, -chi * ci),
            _ => unreachable!("validated rot"),
        }
    };
    let row_start = |cy: usize| ((y0 + cy) * w_in + x0) * c_n;
    let fits = |i: usize| (i & mask) + c_n <= g;
    // A pixel whose channels cross a low group of either index: channels with equal high
    // indices form at most three segments, each one `Hv Hw * sum(low * low)` term.
    let crossing = |j: usize,
                    k: usize,
                    hv: &mut Hi2<E>,
                    hw: &mut Hi2<E>,
                    out: &mut CrossAcc<E>| {
        let mut c = 0usize;
        while c < c_n {
            let (vk, wk) = ((j + c) >> ROT_A, (k + c) >> ROT_A);
            let mut seg = E::ProdAcc::default();
            while c < c_n && ((j + c) >> ROT_A, (k + c) >> ROT_A) == (vk, wk) {
                seg.mac(ev.low[(j + c) & mask], ew.low[(k + c) & mask]);
                c += 1;
            }
            let h = hv.get(vk, |t| ev.high(t)).mul(hw.get(wk, |t| ew.high(t)));
            out.mac(h, seg.reduce());
        }
    };

    let raw = if rot == 180 {
        let eval_rows = |cy_lo: usize, cy_hi: usize| -> E {
            let mut total = E::ZERO;
            let mut cross = CrossAcc::<E>::new();
            for cy in cy_lo..cy_hi {
                let js = row_start(cy);
                let (k0, step) = row_map(cy);
                let mut key = (usize::MAX, usize::MAX);
                let mut run = E::ZERO;
                let mut hv = Hi2::<E>::new();
                let mut hw = Hi2::<E>::new();
                if xt {
                    // Runs of equal `(Hv, Hw)` sum `dtab` entries; the cached high factors turn
                    // each run into one product, and crossing channels add table terms.
                    for cx in 0..cw {
                        let j = js + cx * c_n;
                        let k = (k0 + cx as isize * step) as usize;
                        let kk = (j >> ROT_A, k >> ROT_A);
                        if kk != key {
                            if key.0 != usize::MAX {
                                let h = hv.get(key.0, |t| ev.high(t)).mul(hw.get(key.1, |t| ew.high(t)));
                                cross.mac(h, run);
                            }
                            key = kk;
                            run = E::ZERO;
                        }
                        let id = (j & mask) * g + (k & mask);
                        run = run.add(dtab[id]);
                        let (jc, kc) = (!fits(j), !fits(k));
                        if jc || kc {
                            let x = &xtab[id];
                            if kc {
                                let h = hv.get(kk.0, |t| ev.high(t)).mul(hw.get(kk.1 + 1, |t| ew.high(t)));
                                cross.mac(h, x[0]);
                            }
                            if jc {
                                let h1 = hv.get(kk.0 + 1, |t| ev.high(t));
                                cross.mac(h1.mul(hw.get(kk.1, |t| ew.high(t))), x[1]);
                                if kc {
                                    cross.mac(h1.mul(hw.get(kk.1 + 1, |t| ew.high(t))), x[2]);
                                }
                            }
                        }
                    }
                    if key.0 != usize::MAX {
                        let h = hv.get(key.0, |t| ev.high(t)).mul(hw.get(key.1, |t| ew.high(t)));
                        cross.mac(h, run);
                    }
                    continue;
                }
                for cx in 0..cw {
                    let j = js + cx * c_n;
                    let k = (k0 + cx as isize * step) as usize;
                    if !(fits(j) && fits(k)) {
                        crossing(j, k, &mut hv, &mut hw, &mut cross);
                        continue;
                    }
                    let kk = (j >> ROT_A, k >> ROT_A);
                    if kk != key {
                        if key.0 != usize::MAX {
                            total = total.add(ev.high(key.0).mul(ew.high(key.1)).mul(run));
                        }
                        key = kk;
                        run = E::ZERO;
                    }
                    run = run.add(dtab[(j & mask) * g + (k & mask)]);
                }
                if key.0 != usize::MAX {
                    total = total.add(ev.high(key.0).mul(ew.high(key.1)).mul(run));
                }
            }
            total.add(cross.finish())
        };
        let workers = threads.max(1).min(ch);
        if workers <= 1 || m_w < 8192 {
            eval_rows(0, ch)
        } else {
            let mut acc = E::ZERO;
            for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                acc = acc.add(part);
            }
            acc
        }
    } else {
        let bands = cw.div_ceil(ROT_BAND);
        // AVX2 products for `F_{q^4}`: every column caches the product rows of its `Hw`.
        #[cfg(target_arch = "x86_64")]
        let simd = xt
            && core::any::TypeId::of::<E>() == core::any::TypeId::of::<crate::fext::Fq4>()
            && crate::simd::avx2_allowed()
            && vqt_rot_simd_enabled();
        #[cfg(target_arch = "x86_64")]
        // SAFETY: when `simd` holds, `E` is `Fq4` (checked above).
        let dtab4: &[crate::fext::Fq4] = if simd {
            unsafe { core::slice::from_raw_parts(dtab.as_ptr() as *const crate::fext::Fq4, dtab.len()) }
        } else {
            &[]
        };
        let carry = xt && vqt_rot_carry_enabled();
        let eval_bands = |b_lo: usize, b_hi: usize| -> E {
            let mut total = E::ZERO;
            let mut cross = CrossAcc::<E>::new();
            let mut hw_val = [E::ZERO; ROT_BAND];
            #[cfg(target_arch = "x86_64")]
            let mut hw_rows = [[[0u64; 4]; 4]; ROT_BAND];
            #[cfg(target_arch = "x86_64")]
            let mut vacc = rot_simd::Acc::default();
            // Sum of the current run: the scalar accumulator plus, with `simd`, the AVX2 one.
            macro_rules! run_sum {
                ($acc:expr) => {{
                    let s: E = $acc.reduce();
                    #[cfg(target_arch = "x86_64")]
                    let s = if simd {
                        // SAFETY: `simd` implies AVX2 and `E == Fq4`.
                        let v = unsafe { vacc.take() };
                        s.add(unsafe { core::mem::transmute_copy::<crate::fext::Fq4, E>(&v) })
                    } else {
                        s
                    };
                    s
                }};
            }
            for band in b_lo..b_hi {
                let cx_a = band * ROT_BAND;
                let cx_b = (cx_a + ROT_BAND).min(cw);
                let mut hw_key = [usize::MAX; ROT_BAND];
                let mut hw_cross: Vec<Hi2<E>> = (cx_a..cx_b).map(|_| Hi2::new()).collect();
                for cy in 0..ch {
                    let js = row_start(cy);
                    let (k0, step) = row_map(cy);
                    let mut hv_key = usize::MAX;
                    let mut acc = E::ProdAcc::default();
                    let mut dirty = false;
                    let mut hv_cross = Hi2::<E>::new();
                    // Channels of a run's last pixel that fall into the next group of `j`
                    // (`carry_key`); they join the next run when it has that key.
                    let mut carry_acc = E::ProdAcc::default();
                    let mut carry_key = usize::MAX;
                    for cx in cx_a..cx_b {
                        let j = js + cx * c_n;
                        let k = (k0 + cx as isize * step) as usize;
                        let (jc, kc) = (!fits(j), !fits(k));
                        if (jc || kc) && !xt {
                            crossing(j, k, &mut hv_cross, &mut hw_cross[cx - cx_a], &mut cross);
                            continue;
                        }
                        let vk = j >> ROT_A;
                        if vk != hv_key {
                            if dirty {
                                let run = run_sum!(core::mem::take(&mut acc));
                                total = total.add(ev.high(hv_key).mul(run));
                            }
                            if carry_key != usize::MAX {
                                // The current pixel marks the run as non-empty below.
                                let c = core::mem::take(&mut carry_acc);
                                if carry_key == vk {
                                    acc = c;
                                } else {
                                    total = total.add(ev.high(carry_key).mul(c.reduce()));
                                }
                                carry_key = usize::MAX;
                            }
                            hv_key = vk;
                        }
                        let i = cx - cx_a;
                        let wk = k >> ROT_A;
                        if hw_key[i] != wk {
                            hw_key[i] = wk;
                            hw_val[i] = ew.high(wk);
                            #[cfg(target_arch = "x86_64")]
                            if simd {
                                // SAFETY: `simd` implies `E == Fq4`.
                                hw_rows[i] = rot_simd::rows(unsafe {
                                    core::mem::transmute_copy::<E, crate::fext::Fq4>(&hw_val[i])
                                });
                            }
                        }
                        let id = (j & mask) * g + (k & mask);
                        #[cfg(target_arch = "x86_64")]
                        if simd {
                            // SAFETY: `simd` implies AVX2; `dtab4` is `dtab` as `Fq4`.
                            unsafe { vacc.mac(&hw_rows[i], &dtab4[id]) };
                        } else {
                            acc.mac(hw_val[i], dtab[id]);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        acc.mac(hw_val[i], dtab[id]);
                        dirty = true;
                        if jc || kc {
                            // Channels in the next group of `k` share this run's `Hv`; those in
                            // the next group of `j` take `Hv(vk + 1)` explicitly.
                            let x = &xtab[id];
                            let hw1 = if kc {
                                let h = hw_cross[i].get(wk + 1, |t| ew.high(t));
                                acc.mac(h, x[0]);
                                h
                            } else {
                                E::ZERO
                            };
                            if jc && carry {
                                carry_acc.mac(hw_val[i], x[1]);
                                if kc {
                                    carry_acc.mac(hw1, x[2]);
                                }
                                carry_key = vk + 1;
                            } else if jc {
                                let hv1 = hv_cross.get(vk + 1, |t| ev.high(t));
                                cross.mac(hv1.mul(hw_val[i]), x[1]);
                                if kc {
                                    cross.mac(hv1.mul(hw1), x[2]);
                                }
                            }
                        }
                    }
                    if dirty {
                        let run = run_sum!(acc);
                        total = total.add(ev.high(hv_key).mul(run));
                    }
                    if carry_key != usize::MAX {
                        total = total.add(ev.high(carry_key).mul(carry_acc.reduce()));
                    }
                }
            }
            total.add(cross.finish())
        };
        let workers = threads.max(1).min(bands);
        if workers <= 1 || m_w < 8192 {
            eval_bands(0, bands)
        } else {
            let mut acc = E::ZERO;
            for part in crate::pool::par_map_range(workers, bands, eval_bands) {
                acc = acc.add(part);
            }
            acc
        }
    };
    Some(hi_factor.mul(raw))
}

/// Two most recent `(key, high factor)` pairs; keys along one traversal direction are
/// monotone, so the two groups a crossing pixel touches stay cached.
struct Hi2<E: ExtField> {
    key: [usize; 2],
    val: [E; 2],
}

impl<E: ExtField> Hi2<E> {
    fn new() -> Self {
        Self { key: [usize::MAX; 2], val: [E::ZERO; 2] }
    }

    #[inline(always)]
    fn get(&mut self, key: usize, f: impl Fn(usize) -> E) -> E {
        if self.key[0] == key {
            return self.val[0];
        }
        if self.key[1] == key {
            return self.val[1];
        }
        self.key[1] = self.key[0];
        self.val[1] = self.val[0];
        self.key[0] = key;
        self.val[0] = f(key);
        self.val[0]
    }
}

/// Delayed-reduction sum of products, reduced before the accumulator's exactness bound.
struct CrossAcc<E: ExtField> {
    acc: E::ProdAcc,
    terms: usize,
    total: E,
}

impl<E: ExtField> CrossAcc<E> {
    const MAX_TERMS: usize = 1 << 20;

    fn new() -> Self {
        Self { acc: E::ProdAcc::default(), terms: 0, total: E::ZERO }
    }

    #[inline(always)]
    fn mac(&mut self, a: E, b: E) {
        self.acc.mac(a, b);
        self.terms += 1;
        if self.terms == Self::MAX_TERMS {
            self.total = self.total.add(core::mem::take(&mut self.acc).reduce());
            self.terms = 0;
        }
    }

    fn finish(self) -> E {
        self.total.add(self.acc.reduce())
    }
}
