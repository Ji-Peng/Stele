//! AVX2 CRT-NTT kernels for the binary inner commitment
//! `t[i][row] = sum_col A[row, col] * b_{col, i}` with `b_{col, i} in {0, 1}^64` given as
//! column-major bitmasks.
//!
//! Layout: chunks are processed in groups of 8, one chunk per 32-bit lane. The forward NTT of
//! a binary column runs on 8 chunks at once; each matrix entry is split into balanced 32-bit
//! limbs and 4 rows x 2 limbs share one 8-lane NTT. The multiply-accumulate step broadcasts one
//! transformed matrix limb and multiplies it by the even and odd chunk lanes of `z` with
//! `vpmuldq` (signed 32 x 32 -> 64), accumulating into `i64` lanes that stay in registers across
//! a column block.
//!
//! Exactness. Forward NTT outputs are centered (`|x| <= (P_i - 1) / 2`), so one product is at
//! most `((P_i - 1) / 2)^2 < 1.16e16`. Every `CRT2_FLUSH_COLS = 512` columns each `i64` lane is
//! folded modulo its prime via `2^32 == C_i (mod P_i)` twice, reducing any `|v| < 2^63` to
//! `|x| < 6.7e9 < 32 P_i`, so a lane never exceeds `512 * 1.16e16 + 6.7e9 < 5.95e18 < i64::MAX`.
//! The integer limb sums need CRT recovery only once per `CRT_COLS` columns: with binary
//! coefficients and `|limb| <= 2^31`, each coefficient of an exact limb sum over `n` columns is
//! at most `n * 64 * 2^31`, and `CRT_COLS * 2^37 = 1.80e16 < P1 * P2 / 2 = 2.31e16`. The result
//! is therefore the exact sum modulo `P`, identical to every other inner-commitment path.

use super::{
    center_i64_mod_p1, center_i64_mod_p2, crt_signed_i64, ntt_inv_64, NttTables, C1_POW32,
    C2_POW32, CRT2_FLUSH_COLS, HALF_P_GOLD, P1, P2, T1, T2,
};
use crate::field::{reduce128_pub, F, P};
use crate::ring::{Rq, D};
use core::arch::x86_64::*;

/// `2^62 * P`: keeps `sum_lo + 2^32 sum_hi + bias` non-negative before the `u128` reduction
/// (`|sum_lo + 2^32 sum_hi| < 2^87`) without changing it modulo `P`.
const CRT_I128_BIAS: i128 = (1i128 << 62) * (P as i128);

/// Columns transformed and accumulated per block (divides `CRT2_FLUSH_COLS`).
const COLB: usize = 64;
/// Chunks per lane group (one chunk per 32-bit lane).
const LANES: usize = 8;
/// Slots across both primes (`0..64` mod `P1`, `64..128` mod `P2`).
const SLOTS: usize = 2 * D;
/// Columns between two exact CRT reconstructions (see the module bound).
pub const CRT_COLS: usize = 131_072;
/// Largest number of `(row, limb)` streams kept in registers by one kernel call
/// (`2 * MAX_TILE = 12` accumulator registers out of 16 YMM registers).
const MAX_TILE: usize = 6;

const _: () = assert!(CRT2_FLUSH_COLS.is_multiple_of(COLB));
const _: () = assert!(CRT_COLS.is_multiple_of(CRT2_FLUSH_COLS));
const _: () = assert!((CRT_COLS as u128) * (1u128 << 37) < (P1 as u128) * (P2 as u128) / 2);

/// 32-byte-aligned 8-lane `i32` vector (one slot of one column for 8 chunks).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct V8([i32; 8]);

/// 32-byte-aligned 4-lane `i64` accumulator.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct V4([i64; 4]);

struct SyncPtr<T>(*mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}
// SAFETY: workers write disjoint index ranges; phases are separated by the pool's join.
unsafe impl<T> Send for SyncPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SyncPtr<T> {}

/// Whether the AVX2 kernels may run (AVX2 present on the host).
pub fn enabled() -> bool {
    crate::simd::avx2_allowed()
}

/// Lane-wise `round(a * b / 2^31)` (low 32 bits), as ARMv8 `SQRDMULH`; `b` is a broadcast.
#[inline]
#[target_feature(enable = "avx2")]
fn sqrdmulh(a: __m256i, b: __m256i) -> __m256i {
    let rnd = _mm256_set1_epi64x(1 << 30);
    let pe = _mm256_add_epi64(_mm256_mul_epi32(a, b), rnd);
    let po = _mm256_add_epi64(_mm256_mul_epi32(_mm256_shuffle_epi32::<0xF5>(a), b), rnd);
    // Bits 31..62 of each product: low dword for even lanes, high dword for odd lanes.
    _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<31>(pe), _mm256_slli_epi64::<1>(po))
}

/// Lane-wise `a * w - sqrdmulh(a, whi) * p` (wrapping), as the scalar twiddle product.
#[inline]
#[target_feature(enable = "avx2")]
fn mul_tw(a: __m256i, wc: __m256i, whi: __m256i, p: __m256i) -> __m256i {
    let q = sqrdmulh(a, whi);
    _mm256_sub_epi32(_mm256_mullo_epi32(a, wc), _mm256_mullo_epi32(q, p))
}

/// Lane-wise centered Barrett reduction, as the scalar `barrett_center_scalar`.
#[inline]
#[target_feature(enable = "avx2")]
fn barrett_center(a: __m256i, t: &NttTables) -> __m256i {
    let p = _mm256_set1_epi32(t.p);
    let half = _mm256_set1_epi32(t.half);
    let nhalf = _mm256_set1_epi32(-t.half);
    let q = sqrdmulh(a, _mm256_set1_epi32(t.bhi));
    let r = _mm256_sub_epi32(a, _mm256_mullo_epi32(q, p));
    let gt = _mm256_cmpgt_epi32(r, half);
    let r = _mm256_sub_epi32(r, _mm256_and_si256(gt, p));
    let lt = _mm256_cmpgt_epi32(nhalf, r);
    _mm256_add_epi32(r, _mm256_and_si256(lt, p))
}

/// NTT layers from butterfly half `half0` (twiddle index `k0`) down to half 1, followed by the
/// final centered reduction; this continues the scalar forward NTT lane by lane.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_layers_from(x: &mut [__m256i; D], t: &NttTables, k0: usize, half0: usize) {
    let p = _mm256_set1_epi32(t.p);
    let mut k = k0;
    let mut half = half0;
    while half >= 1 {
        let mut start = 0usize;
        while start < D {
            let wc = _mm256_set1_epi32(t.fwd_w[k]);
            let whi = _mm256_set1_epi32(t.fwd_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let tr = mul_tw(x[j + half], wc, whi, p);
                x[j] = _mm256_add_epi32(u, tr);
                x[j + half] = _mm256_sub_epi32(u, tr);
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
}

/// Factored centered coefficients for the first three forward-NTT layers on binary inputs.
///
/// For any `j < 8` and 8 binary coefficients `b[i] = x_in[j + 8 * i] in {0, 1}`:
/// - Even-bit pairs:
///   `x0 = b0 + w1 * b4`, `x4 = b0 - w1 * b4`,
///   `u02 = w2 * b2 + w2_w1 * b6`, `u46 = w3 * b2 + neg_w3_w1 * b6`,
///   `y = [x0 + u02, x0 - u02, x4 + u46, x4 - u46]`.
/// - Odd-bit sums: `v[q] = odd[q][0] * b1 + odd[q][1] * b3 + odd[q][2] * b5 + odd[q][3] * b7`.
/// - Outputs after layer 2: `x[j + 16 * q] = y[q] + v[q]`, `x[j + 16 * q + 8] = y[q] - v[q]`.
struct First3Bits {
    w1: i32,
    w2: i32,
    w2_w1: i32,
    w3: i32,
    neg_w3_w1: i32,
    odd: [[i32; 4]; 4],
}

fn build_first3_bits(t: &NttTables) -> First3Bits {
    let p = t.p as i64;
    let mut c = [[0i64; 8]; 8];
    for (q, row) in c.iter_mut().enumerate() {
        row[q] = 1;
    }
    let mut k = 1usize;
    let mut half = 4usize;
    while half >= 1 {
        let mut start = 0usize;
        while start < 8 {
            let w = t.fwd_w[k] as i64;
            k += 1;
            for q in start..start + half {
                for i in 0..8 {
                    let u = c[q][i];
                    let v = (c[q + half][i] * w).rem_euclid(p);
                    c[q][i] = (u + v).rem_euclid(p);
                    c[q + half][i] = (u - v).rem_euclid(p);
                }
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    let center = |v: i64| -> i32 {
        if v > p / 2 {
            (v - p) as i32
        } else {
            v as i32
        }
    };
    let mut odd = [[0i32; 4]; 4];
    for q in 0..4 {
        let r = 2 * q;
        odd[q] = [
            center(c[r][1]),
            center(c[r][3]),
            center(c[r][5]),
            center(c[r][7]),
        ];
    }
    First3Bits {
        w1: center(c[0][4]),
        w2: center(c[0][2]),
        w2_w1: center(c[0][6]),
        w3: center(c[4][2]),
        neg_w3_w1: center(c[4][6]),
        odd,
    }
}

/// 8-lane forward NTT with input reduction, identical lane by lane to the scalar forward NTT
/// with `reduce_input = true`.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_fwd_reduce(x: &mut [__m256i; D], t: &NttTables) {
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
    let p = _mm256_set1_epi32(t.p);
    let wc = _mm256_set1_epi32(t.fwd_w[1]);
    let whi = _mm256_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm256_add_epi32(u, tr);
        x[j + 32] = _mm256_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
}

/// 8-lane forward NTT of binary vectors: lane `l` holds the polynomial whose coefficient `k`
/// is bit `k` of `lo[l]` (`k < 32`) or bit `k - 32` of `hi[l]` (`k >= 32`). The first three
/// layers apply the factored linear map [`First3Bits`] with bitwise masks and additions (no
/// multiplications); intermediate values satisfy `|x| <= 3.5 p + 1 < 4 p`, so the remaining
/// three layers and final centered reduction match the scalar forward NTT identically.
#[inline]
#[target_feature(enable = "avx2")]
fn ntt_fwd_bits(lo: __m256i, hi: __m256i, x: &mut [__m256i; D], t: &NttTables, f3: &First3Bits) {
    let mut lo_s = lo;
    let mut hi_s = hi;
    for j in (0..8).rev() {
        // Even-bit contributions `y0, y2, y4, y6` from bits `(j, j+16, j+32, j+48)`.
        let b0 = _mm256_srli_epi32::<31>(_mm256_slli_epi32::<24>(lo_s));
        let m2 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<8>(lo_s));
        let m4 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<24>(hi_s));
        let m6 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<8>(hi_s));

        let t4 = _mm256_and_si256(m4, _mm256_set1_epi32(f3.w1));
        let x0 = _mm256_add_epi32(b0, t4);
        let x4 = _mm256_sub_epi32(b0, t4);

        let u02 = _mm256_add_epi32(
            _mm256_and_si256(m2, _mm256_set1_epi32(f3.w2)),
            _mm256_and_si256(m6, _mm256_set1_epi32(f3.w2_w1)),
        );
        let u46 = _mm256_add_epi32(
            _mm256_and_si256(m2, _mm256_set1_epi32(f3.w3)),
            _mm256_and_si256(m6, _mm256_set1_epi32(f3.neg_w3_w1)),
        );
        let y = [
            _mm256_add_epi32(x0, u02),
            _mm256_sub_epi32(x0, u02),
            _mm256_add_epi32(x4, u46),
            _mm256_sub_epi32(x4, u46),
        ];

        // Odd-bit contributions `v0..v3` from bits `(j+8, j+24, j+40, j+56)`.
        let m1 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(lo_s));
        let m3 = _mm256_srai_epi32::<31>(lo_s);
        let m5 = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(hi_s));
        let m7 = _mm256_srai_epi32::<31>(hi_s);

        for q in 0..4 {
            let c = &f3.odd[q];
            let s01 = _mm256_add_epi32(
                _mm256_and_si256(m1, _mm256_set1_epi32(c[0])),
                _mm256_and_si256(m3, _mm256_set1_epi32(c[1])),
            );
            let s23 = _mm256_add_epi32(
                _mm256_and_si256(m5, _mm256_set1_epi32(c[2])),
                _mm256_and_si256(m7, _mm256_set1_epi32(c[3])),
            );
            let v = _mm256_add_epi32(s01, s23);
            x[j + 16 * q] = _mm256_add_epi32(y[q], v);
            x[j + 16 * q + 8] = _mm256_sub_epi32(y[q], v);
        }

        lo_s = _mm256_slli_epi32::<1>(lo_s);
        hi_s = _mm256_slli_epi32::<1>(hi_s);
    }
    ntt_layers_from(x, t, 8, 4);
}

/// Store the first `2 * nrows` (`1 <= nrows <= 4`) 32-bit lanes of `v` to `dst`.
///
/// # Safety
/// `dst` must be valid for `2 * nrows` `i32` writes.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_a_lanes(dst: *mut i32, v: __m256i, nrows: usize) {
    match nrows {
        4 => _mm256_storeu_si256(dst as *mut __m256i, v),
        3 => {
            _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(v));
            let hi = _mm256_extracti128_si256::<1>(v);
            (dst.add(4) as *mut i64).write_unaligned(_mm_cvtsi128_si64(hi));
        }
        2 => _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(v)),
        1 => (dst as *mut i64).write_unaligned(_mm_cvtsi128_si64(_mm256_castsi256_si128(v))),
        _ => unreachable!(),
    }
}

/// Transform the matrix entries `rows[rr]` (`rr < 4`, one column) and store limb `limb` of slot
/// `s` at `a_out[s * a_slot_stride + 2 * rr + limb]` for both primes.
///
/// # Safety
/// `a_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx2")]
unsafe fn transform_a_rows(rows: &[Rq], a_out: *mut i32, a_slot_stride: usize) {
    let nrows = rows.len();
    debug_assert!((1..=4).contains(&nrows));
    let sign = _mm256_set1_epi64x(i64::MIN);
    let half_p_bias = _mm256_set1_epi64x((HALF_P_GOLD ^ (1u64 << 63)) as i64);
    let pp = _mm256_set1_epi64x(P as i64);
    let carry_bit31 = _mm256_set1_epi64x(0x8000_0000);
    let mut x = core::mem::MaybeUninit::<[__m256i; D]>::uninit();
    let xp = x.as_mut_ptr() as *mut __m256i;
    for k in 0..D {
        let v = if nrows == 4 {
            _mm256_set_epi64x(
                rows[3].0[k].0 as i64,
                rows[2].0[k].0 as i64,
                rows[1].0[k].0 as i64,
                rows[0].0[k].0 as i64,
            )
        } else {
            let mut lane = [0i64; 4];
            for (rr, a) in rows.iter().enumerate() {
                lane[rr] = a.0[k].0 as i64;
            }
            _mm256_loadu_si256(lane.as_ptr() as *const __m256i)
        };
        // Unsigned `v > HALF_P_GOLD` via sign-bit flip, then center to `[-(P-1)/2, (P-1)/2]`.
        let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(v, sign), half_p_bias);
        let v = _mm256_sub_epi64(v, _mm256_and_si256(gt, pp));
        // Balanced limbs `lo = (i32) v`, `hi = (v - lo) >> 32` packed as dwords `[lo, hi]`:
        // adding `2^31` carries +1 into the high dword iff `lo < 0`, without overflowing bit 63
        // because `|v| <= HALF_P_GOLD = 2^63 - 2^31 - 16`.
        let v_adj = _mm256_add_epi64(v, carry_bit31);
        xp.add(k).write(_mm256_blend_epi32::<0xAA>(v, v_adj));
    }
    let mut x = x.assume_init();
    let mut y = x;
    ntt_fwd_reduce(&mut x, &T1);
    ntt_fwd_reduce(&mut y, &T2);
    for s in 0..D {
        store_a_lanes(a_out.add(s * a_slot_stride), x[s], nrows);
        store_a_lanes(a_out.add((D + s) * a_slot_stride), y[s], nrows);
    }
}

/// Transform `n_cols` columns of up to 8 binary chunks (masks at `masks[col * r + l]` for the
/// `nch` valid lanes `l`, other lanes zero) modulo `t.p`, storing slot `s` of column `col` at
/// `z_out[s * COLB + col]`.
///
/// # Safety
/// `masks[col * r + l]` must be readable for `col < n_cols`, `l < nch`; `z_out` must be valid
/// for `D * COLB` vectors, and no other thread may access them concurrently.
#[target_feature(enable = "avx2")]
unsafe fn transform_z_cols(
    masks: *const u64,
    r: usize,
    nch: usize,
    n_cols: usize,
    t: &NttTables,
    f3: &First3Bits,
    z_out: *mut V8,
) {
    let mut x = [_mm256_setzero_si256(); D];
    for col in 0..n_cols {
        let base = masks.add(col * r);
        let (q0, q1) = if nch == LANES {
            (
                _mm256_loadu_si256(base as *const __m256i),
                _mm256_loadu_si256(base.add(4) as *const __m256i),
            )
        } else {
            let mut tmp = [0u64; LANES];
            core::ptr::copy_nonoverlapping(base, tmp.as_mut_ptr(), nch);
            (
                _mm256_loadu_si256(tmp.as_ptr() as *const __m256i),
                _mm256_loadu_si256(tmp.as_ptr().add(4) as *const __m256i),
            )
        };
        // Deinterleave 8 x u64 `(lo, hi)` pairs into `lo = [m0_lo..m7_lo]` and `hi = [m0_hi..m7_hi]`.
        let q0_ps = _mm256_castsi256_ps(q0);
        let q1_ps = _mm256_castsi256_ps(q1);
        let lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(
            _mm256_shuffle_ps::<0x88>(q0_ps, q1_ps),
        ));
        let hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(
            _mm256_shuffle_ps::<0xDD>(q0_ps, q1_ps),
        ));
        ntt_fwd_bits(lo, hi, &mut x, t, f3);
        for s in 0..D {
            _mm256_store_si256(z_out.add(s * COLB + col) as *mut __m256i, x[s]);
        }
    }
}

/// Lane-wise pure-integer congruence reduction of four `i64` accumulators modulo `P1`
/// (`cv = broadcast(C1_POW32)`) or `P2` (`cv = broadcast(C2_POW32)`): two folds using
/// `2^32 == c (mod p)` shrink any `|v| < 2^63` to `|result| < 6.7e9 < 32 p`.
#[inline]
#[target_feature(enable = "avx2")]
fn reduce_i64(v: __m256i, cv: __m256i, low32: __m256i) -> __m256i {
    // `_mm256_srli_epi64::<32>` moves the signed high dword into bits `0..31`;
    // `_mm256_mul_epi32` multiplies signed low dwords `vh * c -> i64`.
    let vh = _mm256_srli_epi64::<32>(v);
    let vl = _mm256_and_si256(v, low32);
    let t = _mm256_add_epi64(_mm256_mul_epi32(vh, cv), vl);
    let th = _mm256_srli_epi64::<32>(t);
    let tl = _mm256_and_si256(t, low32);
    _mm256_add_epi64(_mm256_mul_epi32(th, cv), tl)
}

/// Accumulate `R` streams of one slot and one chunk group over `n_cols` columns:
/// `acc[2j + par] += A[col][j] * z[col]` on the chunk lanes of parity `par`, then optionally
/// fold every lane modulo `p` using `2^32 == c_pow32 (mod p)`.
///
/// # Safety
/// `z` holds `n_cols` vectors, `a` holds `n_cols` columns of `a_col_stride` limbs with this
/// tile's streams at offsets `0..R`, and `acc` holds `2R` aligned accumulators.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mac_tile<const R: usize>(
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V4,
    reduce_c: Option<i32>,
) {
    let mut ae = [_mm256_setzero_si256(); R];
    let mut ao = [_mm256_setzero_si256(); R];
    for j in 0..R {
        ae[j] = _mm256_load_si256(acc.add(2 * j) as *const __m256i);
        ao[j] = _mm256_load_si256(acc.add(2 * j + 1) as *const __m256i);
    }
    for c in 0..n_cols {
        let ze = _mm256_load_si256(z.add(c) as *const __m256i);
        // Duplicate odd 32-bit lanes `[1,1,3,3,5,5,7,7]` in one Port-5 shuffle; `vpmuldq` reads
        // only even lanes.
        let zo = _mm256_shuffle_epi32::<0xF5>(ze);
        let ap = a.add(c * a_col_stride);
        for j in 0..R {
            let av = _mm256_set1_epi32(*ap.add(j));
            ae[j] = _mm256_add_epi64(ae[j], _mm256_mul_epi32(ze, av));
            ao[j] = _mm256_add_epi64(ao[j], _mm256_mul_epi32(zo, av));
        }
    }
    if let Some(c_pow32) = reduce_c {
        let cv = _mm256_set1_epi32(c_pow32);
        let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, reduce_i64(ae[j], cv, low32));
            _mm256_store_si256(
                acc.add(2 * j + 1) as *mut __m256i,
                reduce_i64(ao[j], cv, low32),
            );
        }
    } else {
        for j in 0..R {
            _mm256_store_si256(acc.add(2 * j) as *mut __m256i, ae[j]);
            _mm256_store_si256(acc.add(2 * j + 1) as *mut __m256i, ao[j]);
        }
    }
}

/// [`mac_tile`] for a runtime tile width `w <= MAX_TILE`.
///
/// # Safety
/// As [`mac_tile`] with `R = w`.
#[target_feature(enable = "avx2")]
unsafe fn mac_tile_dyn(
    w: usize,
    z: *const V8,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V4,
    reduce_c: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile::<$n>(z, a, a_col_stride, n_cols, acc, reduce_c),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6)
}

/// Recover the exact limb sums of chunk lane `lane` of one group, add `sum_lo + 2^32 sum_hi`
/// modulo `P` into `dst[row]` for every row, and zero those accumulator lanes.
///
/// # Safety
/// `acc` points at the group's `SLOTS * ns * 2` accumulators (`ns = 2 * dst.len()`), and no
/// other thread accesses lane `lane` concurrently.
unsafe fn crt_flush_lane(acc: *mut V4, lane: usize, dst: &mut [[F; D]]) {
    let ns = 2 * dst.len();
    let par = lane & 1;
    let q = lane >> 1;
    for (row, out_row) in dst.iter_mut().enumerate() {
        let mut res = [[0i32; D]; 4];
        for s in 0..SLOTS {
            let (k, sp) = if s < D { (0, s) } else { (2, s - D) };
            for limb in 0..2 {
                let cell = &mut (*acc.add((s * ns + 2 * row + limb) * 2 + par)).0[q];
                res[k + limb][sp] = if s < D {
                    center_i64_mod_p1(*cell)
                } else {
                    center_i64_mod_p2(*cell)
                };
                *cell = 0;
            }
        }
        let [mut r1_lo, mut r1_hi, mut r2_lo, mut r2_hi] = res;
        ntt_inv_64(&mut r1_lo, &T1);
        ntt_inv_64(&mut r1_hi, &T1);
        ntt_inv_64(&mut r2_lo, &T2);
        ntt_inv_64(&mut r2_hi, &T2);
        for k in 0..D {
            let s_lo = crt_signed_i64(r1_lo[k], r2_lo[k]);
            let s_hi = crt_signed_i64(r1_hi[k], r2_hi[k]);
            let comb = (s_lo as i128) + ((s_hi as i128) << 32) + CRT_I128_BIAS;
            out_row[k] = out_row[k].add(F(reduce128_pub(comb as u128)));
        }
    }
}

/// Inner binary commitment `t[i][row] = sum_col A[row, col] * b_{col, i}` for `row < kappa`,
/// `i < r`, from `col_masks[col * r + i]` (bit `k` is coefficient `k`); `expand(row, col)`
/// returns the matrix entry. The result is the exact sum modulo `P` for every thread count.
///
/// # Panics
/// If [`enabled`] is false or `col_masks.len() != m * r`.
pub fn inner_bits_col_masks<E>(
    kappa: usize,
    m: usize,
    r: usize,
    expand: E,
    col_masks: &[u64],
    threads: usize,
) -> Vec<Vec<[F; D]>>
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert!(enabled(), "AVX2 CRT kernels unavailable");
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return t_acc;
    }
    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(4);
    let n_blocks = m.div_ceil(COLB);
    // Two buffer sets: block `b` is transformed into set `b % 2` while block `b - 1` is
    // multiplied out of the other set, so each block costs one fork-join.
    // Matrix block `[slot][col][stream]`, stream = `2 * row + limb`.
    let a_col_stride = ns;
    let a_slot_stride = COLB * ns;
    let a_set = SLOTS * a_slot_stride;
    let mut a_buf = vec![0i32; 2 * a_set];
    // Binary block `[group][slot][col]`.
    let z_set = groups * SLOTS * COLB;
    let mut z_buf = vec![V8([0; 8]); 2 * z_set];
    // Accumulators `[group][slot][stream][parity]`.
    let mut acc = vec![V4([0; 4]); groups * SLOTS * ns * 2];
    let a_ptr = SyncPtr(a_buf.as_mut_ptr());
    let z_ptr = SyncPtr(z_buf.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let masks_ptr = SyncPtr(col_masks.as_ptr() as *mut u64);
    let f3 = [build_first3_bits(&T1), build_first3_bits(&T2)];

    // Stream tiles of near-equal width `<= MAX_TILE`.
    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    // Multiply-accumulate units own `(group, slot range)` cells; one task per unit.
    let slot_parts = (threads * 4).div_ceil(groups).clamp(1, SLOTS);
    let slot_chunk = SLOTS.div_ceil(slot_parts);
    let slot_parts = SLOTS.div_ceil(slot_chunk);
    let n_tasks = groups * slot_parts;

    // Transform items of a block with `n_cols` columns: `(group, prime, col)` binary columns
    // first, then `(col, row group)` matrix entries; each task takes a contiguous item range
    // of near-equal estimated cost (a matrix item costs about 2.5 binary columns).
    let split = |n_cols: usize| -> (usize, Vec<(usize, usize)>) {
        let n_z = groups * 2 * n_cols;
        let n_items = n_z + n_cols * row_groups;
        let weight = |i: usize| if i < n_z { 2u64 } else { 5u64 };
        let total: u64 = 2 * n_z as u64 + 5 * (n_items - n_z) as u64;
        let mut ranges = Vec::with_capacity(n_tasks);
        let mut i = 0usize;
        let mut cum = 0u64;
        for k in 0..n_tasks {
            let lo = i;
            let target = total * (k as u64 + 1) / n_tasks as u64;
            while i < n_items && cum + weight(i) / 2 < target {
                cum += weight(i);
                i += 1;
            }
            if k + 1 == n_tasks {
                i = n_items;
            }
            ranges.push((lo, i));
        }
        (n_z, ranges)
    };
    let full_split = split(COLB);

    let expand = &expand;
    let tiles = &tiles;
    let f3 = &f3;
    let mut since_reduce = 0usize;
    let mut since_crt = 0usize;
    for step in 0..=n_blocks {
        // Transform block `step` (if any) and multiply out block `step - 1` (if any).
        let tb = (step < n_blocks).then_some(step);
        let mb = step.checked_sub(1);
        let tail_split;
        let (n_z, ranges) = match tb {
            Some(b) if COLB.min(m - b * COLB) < COLB => {
                tail_split = split(m - b * COLB);
                (tail_split.0, &tail_split.1)
            }
            _ => (full_split.0, &full_split.1),
        };
        let mut reduce = false;
        if let Some(b) = mb {
            let n_cols = COLB.min(m - b * COLB);
            since_reduce += n_cols;
            since_crt += n_cols;
            reduce = since_reduce >= CRT2_FLUSH_COLS;
        }
        crate::pool::par_map(threads, n_tasks, |task| {
            if let Some(b) = tb {
                let c0 = b * COLB;
                let n_cols = COLB.min(m - c0);
                let set = b % 2;
                let (lo, hi) = ranges[task];
                let mut item = lo;
                while item < hi {
                    if item < n_z {
                        let gp = item / n_cols;
                        let col0 = item % n_cols;
                        let gp_end = ((gp + 1) * n_cols).min(hi).min(n_z);
                        let run = gp_end - item;
                        let (g, prime) = (gp / 2, gp % 2);
                        let nch = LANES.min(r - g * LANES);
                        let t = if prime == 0 { &T1 } else { &T2 };
                        // SAFETY: features checked; the masks read lie in `col_masks`; this
                        // task alone writes columns `col0..col0 + run` of these slots of `set`.
                        unsafe {
                            transform_z_cols(
                                masks_ptr.get().add((c0 + col0) * r + g * LANES),
                                r,
                                nch,
                                run,
                                t,
                                &f3[prime],
                                z_ptr
                                    .get()
                                    .add(set * z_set + (g * SLOTS + prime * D) * COLB + col0),
                            );
                        }
                        item = gp_end;
                    } else {
                        let col = (item - n_z) / row_groups;
                        let row0 = ((item - n_z) % row_groups) * 4;
                        let nrows = (kappa - row0).min(4);
                        let mut rows = [Rq::zero(); 4];
                        for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                            *dst = expand(row0 + rr, c0 + col);
                        }
                        // SAFETY: features checked; this item alone writes streams
                        // `2 * row0..2 * (row0 + nrows)` of column `col` of set `set`.
                        unsafe {
                            transform_a_rows(
                                &rows[..nrows],
                                a_ptr.get().add(set * a_set + col * a_col_stride + 2 * row0),
                                a_slot_stride,
                            );
                        }
                        item += 1;
                    }
                }
            }
            if let Some(b) = mb {
                let n_cols = COLB.min(m - b * COLB);
                let set = b % 2;
                let g = task / slot_parts;
                let sp = task % slot_parts;
                for s in sp * slot_chunk..SLOTS.min((sp + 1) * slot_chunk) {
                    let reduce_c = reduce.then_some(if s < D { C1_POW32 } else { C2_POW32 });
                    for &(lo, hi) in tiles.iter() {
                        // SAFETY: features checked; offsets lie in the buffers sized above;
                        // set `set` was completed by the previous fork-join; this task alone
                        // touches the accumulators of `(g, s)`.
                        unsafe {
                            mac_tile_dyn(
                                hi - lo,
                                z_ptr.get().add(set * z_set + (g * SLOTS + s) * COLB),
                                a_ptr.get().add(set * a_set + s * a_slot_stride + lo),
                                a_col_stride,
                                n_cols,
                                acc_ptr.get().add(((g * SLOTS + s) * ns + lo) * 2),
                                reduce_c,
                            );
                        }
                    }
                }
            }
        });
        if reduce {
            since_reduce = 0;
        }
        if mb.is_some() && (since_crt >= CRT_COLS || step == n_blocks) {
            let items: Vec<(usize, &mut Vec<[F; D]>)> = t_acc.iter_mut().enumerate().collect();
            crate::pool::par_for_each(threads, items, |_, (i, t_i)| {
                // SAFETY: chunk `i` alone owns lane `i % LANES` of group `i / LANES`.
                unsafe {
                    crt_flush_lane(
                        acc_ptr.get().add((i / LANES) * SLOTS * ns * 2),
                        i % LANES,
                        t_i,
                    )
                };
            });
            since_crt = 0;
        }
    }
    t_acc
}

// ---------------------------------------------------------------------------------------------
// Products of full-size ring elements with a small-coefficient witness
// ---------------------------------------------------------------------------------------------

/// Largest `sum over columns of max_i ||y_{i, col}||_1` between two exact CRT reconstructions
/// of [`rows_times_small_witness`]: with `|limb| <= 2^31`, every coefficient of an exact limb sum
/// is at most `2^31 * sum ||y||_1` in absolute value, which must not exceed `(P1 * P2 - 1) / 2`.
pub const SMALL_L1_BUDGET: u64 = (((P1 as u64) * (P2 as u64) - 1) / 2) >> 31;

/// Per-block witness bounds for [`rows_times_small_witness`]: entry `b` is the largest over
/// chunks `i` of `sum_{col in block b} ||y_{i, col}||_1` (chunk `i` is `y[i * m ..]`, at most
/// `m` elements; blocks have `COLB` columns). Returns `None` when one block alone exceeds
/// [`SMALL_L1_BUDGET`].
pub fn small_witness_block_l1(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    threads: usize,
) -> Option<Vec<u64>> {
    let n_blocks = m.div_ceil(COLB);
    let parts = crate::pool::par_map_range(threads, n_blocks, |lo, hi| {
        let mut out = Vec::with_capacity(hi - lo);
        for b in lo..hi {
            let c_lo = b * COLB;
            let c_hi = (c_lo + COLB).min(m);
            let mut worst = 0u64;
            for i in 0..r {
                let lo_i = (i * m + c_lo).min(y.len());
                let hi_i = (i * m + c_hi).min(y.len());
                let s: u64 = y[lo_i..hi_i]
                    .iter()
                    .map(|p| p.iter().map(|v| v.unsigned_abs() as u64).sum::<u64>())
                    .sum();
                worst = worst.max(s);
            }
            out.push(worst);
        }
        out
    });
    let bounds: Vec<u64> = parts.into_iter().flatten().collect();
    bounds.iter().all(|&b| b <= SMALL_L1_BUDGET).then_some(bounds)
}

/// Transform `run` columns `c0 + col0 ..` of the 8 witness chunks `g * 8 .. g * 8 + 8` (missing
/// chunks and entries beyond `y` are zero) modulo both primes, storing slot `s` of column `col`
/// at `z_out[s * COLB + col]` (`s < 2 D`, primes `P1` then `P2`).
///
/// # Safety
/// `z_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_small_z_cols(
    y: &[[i16; D]],
    r: usize,
    m: usize,
    g: usize,
    c0: usize,
    col0: usize,
    run: usize,
    z_out: *mut V8,
) {
    for col in col0..col0 + run {
        let mut tmp = [V8([0; LANES]); D];
        for l in 0..LANES {
            let i = g * LANES + l;
            let idx = i * m + c0 + col;
            if i >= r || idx >= y.len() {
                continue;
            }
            let poly = &y[idx];
            for k in 0..D {
                tmp[k].0[l] = poly[k] as i32;
            }
        }
        let mut x = [_mm256_setzero_si256(); D];
        for k in 0..D {
            x[k] = _mm256_load_si256(tmp[k].0.as_ptr() as *const __m256i);
        }
        let mut x2 = x;
        ntt_fwd_reduce(&mut x, &T1);
        ntt_fwd_reduce(&mut x2, &T2);
        for s in 0..D {
            _mm256_store_si256(z_out.add(s * COLB + col) as *mut __m256i, x[s]);
            _mm256_store_si256(z_out.add((D + s) * COLB + col) as *mut __m256i, x2[s]);
        }
    }
}

/// `out[i * n_rows + a] = sum_c entry(a, c) * y_i[c]` in `R_q` for every chunk `i < r` of `y`
/// (chunk `i` is `y[i * m ..]`, at most `m` elements) and every row `a < n_rows`, where
/// `entry(a, c)` is the full-size ring element of row `a` at chunk-local column `c < m`.
/// `block_l1` comes from [`small_witness_block_l1`] for the same `(y, r, m)`.
///
/// Chunks occupy the 32-bit lanes of 8-chunk groups, as in [`inner_bits_col_masks`]: blocks of
/// `COLB` columns are transformed (witness columns and matrix entries, in parallel) and then
/// multiplied out with one broadcast matrix limb per `vpmuldq` pair. Each exact limb sum is
/// recovered by CRT before the accumulated `sum ||y||_1` of the next block would exceed
/// [`SMALL_L1_BUDGET`], so the result is the exact sum modulo `P` for every thread count and
/// equals the NTT-domain inner products.
///
/// # Panics
/// If [`enabled`] is false or `block_l1` does not have one entry per block.
pub fn rows_times_small_witness<E>(
    n_rows: usize,
    y: &[[i16; D]],
    r: usize,
    m: usize,
    block_l1: &[u64],
    entry: E,
    threads: usize,
) -> Vec<Rq>
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    rows_times_small_witness_with(
        n_rows,
        y,
        r,
        m,
        block_l1,
        entry,
        threads,
        crate::mac16::t_hat_calloc_enabled(),
    )
}

/// [`rows_times_small_witness`] with an explicit choice of how the witness and accumulator
/// buffers are zeroed (zero pages faulted in by the workers, or a serial fill); both choices
/// give the same output.
#[allow(clippy::too_many_arguments)]
fn rows_times_small_witness_with<E>(
    n_rows: usize,
    y: &[[i16; D]],
    r: usize,
    m: usize,
    block_l1: &[u64],
    entry: E,
    threads: usize,
    zeroed: bool,
) -> Vec<Rq>
where
    E: Fn(usize, usize) -> Rq + Sync,
{
    assert!(enabled(), "AVX2 CRT kernels unavailable");
    let threads = threads.max(1);
    let n_blocks = m.div_ceil(COLB);
    assert_eq!(block_l1.len(), n_blocks, "one witness bound per block");
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; n_rows]; r];
    if m == 0 || r == 0 || n_rows == 0 {
        return vec![Rq::zero(); r * n_rows];
    }
    let ns = 2 * n_rows;
    let groups = r.div_ceil(LANES);
    let row_groups = n_rows.div_ceil(4);
    // Two buffer sets: block `b` is transformed into set `b % 2` while block `b - 1` is
    // multiplied out of the other set, so each block costs one fork-join.
    // Matrix block `[slot][col][stream]`, stream = `2 * row + limb`.
    let a_col_stride = ns;
    let a_slot_stride = COLB * ns;
    let a_set = SLOTS * a_slot_stride;
    let mut a_buf = vec![0i32; 2 * a_set];
    // Witness block `[group][slot][col]`.
    let z_set = groups * SLOTS * COLB;
    // SAFETY: `V8` and `V4` are integer arrays; all-zero bytes are their zero values.
    let mut z_buf = unsafe { crate::mac16::zero_buffer(2 * z_set, V8([0; 8]), zeroed) };
    // Accumulators `[group][slot][stream][parity]`.
    let mut acc =
        unsafe { crate::mac16::zero_buffer(groups * SLOTS * ns * 2, V4([0; 4]), zeroed) };
    let a_ptr = SyncPtr(a_buf.as_mut_ptr());
    let z_ptr = SyncPtr(z_buf.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());

    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    let slot_parts = (threads * 4).div_ceil(groups).clamp(1, SLOTS);
    let slot_chunk = SLOTS.div_ceil(slot_parts);
    let slot_parts = SLOTS.div_ceil(slot_chunk);
    let n_tasks = groups * slot_parts;

    // Transform items of a block with `n_cols` columns: `(group, col)` witness columns (both
    // primes) first, then `(col, row group)` matrix entries, split into contiguous ranges of
    // near-equal estimated cost.
    let split = |n_cols: usize| -> (usize, Vec<(usize, usize)>) {
        let n_z = groups * n_cols;
        let n_items = n_z + n_cols * row_groups;
        let weight = |i: usize| if i < n_z { 4u64 } else { 5u64 };
        let total: u64 = 4 * n_z as u64 + 5 * (n_items - n_z) as u64;
        let mut ranges = Vec::with_capacity(n_tasks);
        let mut i = 0usize;
        let mut cum = 0u64;
        for k in 0..n_tasks {
            let lo = i;
            let target = total * (k as u64 + 1) / n_tasks as u64;
            while i < n_items && cum + weight(i) / 2 < target {
                cum += weight(i);
                i += 1;
            }
            if k + 1 == n_tasks {
                i = n_items;
            }
            ranges.push((lo, i));
        }
        (n_z, ranges)
    };
    let full_split = split(COLB);

    let entry = &entry;
    let tiles = &tiles;
    let mut since_reduce = 0usize;
    let mut crt_used = 0u64;
    for step in 0..=n_blocks {
        let tb = (step < n_blocks).then_some(step);
        let mb = step.checked_sub(1);
        let tail_split;
        let (n_z, ranges) = match tb {
            Some(b) if COLB.min(m - b * COLB) < COLB => {
                tail_split = split(m - b * COLB);
                (tail_split.0, &tail_split.1)
            }
            _ => (full_split.0, &full_split.1),
        };
        let mut reduce = false;
        if let Some(b) = mb {
            since_reduce += COLB.min(m - b * COLB);
            reduce = since_reduce >= CRT2_FLUSH_COLS;
            crt_used += block_l1[b];
        }
        crate::pool::par_map(threads, n_tasks, |task| {
            if let Some(b) = tb {
                let c0 = b * COLB;
                let n_cols = COLB.min(m - c0);
                let set = b % 2;
                let (lo, hi) = ranges[task];
                let mut item = lo;
                while item < hi {
                    if item < n_z {
                        let g = item / n_cols;
                        let col0 = item % n_cols;
                        let g_end = ((g + 1) * n_cols).min(hi).min(n_z);
                        let run = g_end - item;
                        // SAFETY: features checked; this task alone writes columns
                        // `col0..col0 + run` of group `g` of set `set`.
                        unsafe {
                            transform_small_z_cols(
                                y,
                                r,
                                m,
                                g,
                                c0,
                                col0,
                                run,
                                z_ptr.get().add(set * z_set + g * SLOTS * COLB),
                            );
                        }
                        item = g_end;
                    } else {
                        let col = (item - n_z) / row_groups;
                        let row0 = ((item - n_z) % row_groups) * 4;
                        let nrows = (n_rows - row0).min(4);
                        let mut rows = [Rq::zero(); 4];
                        for (rr, dst) in rows[..nrows].iter_mut().enumerate() {
                            *dst = entry(row0 + rr, c0 + col);
                        }
                        // SAFETY: features checked; this item alone writes streams
                        // `2 * row0..2 * (row0 + nrows)` of column `col` of set `set`.
                        unsafe {
                            transform_a_rows(
                                &rows[..nrows],
                                a_ptr.get().add(set * a_set + col * a_col_stride + 2 * row0),
                                a_slot_stride,
                            );
                        }
                        item += 1;
                    }
                }
            }
            if let Some(b) = mb {
                let n_cols = COLB.min(m - b * COLB);
                let set = b % 2;
                let g = task / slot_parts;
                let sp = task % slot_parts;
                for s in sp * slot_chunk..SLOTS.min((sp + 1) * slot_chunk) {
                    let reduce_c = reduce.then_some(if s < D { C1_POW32 } else { C2_POW32 });
                    for &(lo, hi) in tiles.iter() {
                        // SAFETY: features checked; offsets lie in the buffers sized above;
                        // set `set` was completed by the previous fork-join; this task alone
                        // touches the accumulators of `(g, s)`.
                        unsafe {
                            mac_tile_dyn(
                                hi - lo,
                                z_ptr.get().add(set * z_set + (g * SLOTS + s) * COLB),
                                a_ptr.get().add(set * a_set + s * a_slot_stride + lo),
                                a_col_stride,
                                n_cols,
                                acc_ptr.get().add(((g * SLOTS + s) * ns + lo) * 2),
                                reduce_c,
                            );
                        }
                    }
                }
            }
        });
        if reduce {
            since_reduce = 0;
        }
        if let Some(b) = mb {
            let last = b + 1 == n_blocks;
            if last || crt_used + block_l1[b + 1] > SMALL_L1_BUDGET {
                let items: Vec<(usize, &mut Vec<[F; D]>)> = t_acc.iter_mut().enumerate().collect();
                crate::pool::par_for_each(threads, items, |_, (i, t_i)| {
                    // SAFETY: chunk `i` alone owns lane `i % LANES` of group `i / LANES`.
                    unsafe {
                        crt_flush_lane(
                            acc_ptr.get().add((i / LANES) * SLOTS * ns * 2),
                            i % LANES,
                            t_i,
                        )
                    };
                });
                crt_used = 0;
            }
        }
    }
    let mut out = Vec::with_capacity(r * n_rows);
    for t_i in t_acc {
        out.extend(t_i.into_iter().map(Rq));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Lane-by-lane agreement of the AVX2 vector forward NTTs with the scalar forward NTT.
    #[test]
    fn avx2_ntt_matches_scalar() {
        if !enabled() {
            return;
        }
        let mut st = 7u64;
        for t in [&T1, &T2] {
            for case in 0..6 {
                let mut lanes = [[0i32; D]; LANES];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    for (k, v) in lane.iter_mut().enumerate() {
                        let w = splitmix(&mut st) as u32 as i32;
                        *v = match case {
                            0 => w,
                            1 => i32::MIN + (l as i32),
                            2 => i32::MAX - (k as i32),
                            3 => {
                                if (k + l) % 2 == 0 {
                                    i32::MIN
                                } else {
                                    i32::MAX
                                }
                            }
                            _ => w >> (case * 3),
                        };
                    }
                }
                let mut x = [[0i32; LANES]; D];
                for (l, lane) in lanes.iter().enumerate() {
                    for k in 0..D {
                        x[k][l] = lane[k];
                    }
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v: [__m256i; D] = core::mem::transmute(x);
                    ntt_fwd_reduce(&mut v, t);
                    core::mem::transmute::<[__m256i; D], [[i32; LANES]; D]>(v)
                };
                for (l, lane) in lanes.iter().enumerate() {
                    let mut want = *lane;
                    super::super::ntt_fwd_64(&mut want, t, true);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "reduce case {case} lane {l} slot {s}");
                    }
                }
            }
            let f3 = build_first3_bits(t);
            for case in 0..4 {
                let mut lo = [0u32; LANES];
                let mut hi = [0u32; LANES];
                for l in 0..LANES {
                    let w = splitmix(&mut st);
                    let w = match case {
                        0 => w,
                        1 => u64::MAX,
                        2 => 0,
                        _ => 1u64 << (l * 8 + 3),
                    };
                    lo[l] = w as u32;
                    hi[l] = (w >> 32) as u32;
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v = [_mm256_setzero_si256(); D];
                    ntt_fwd_bits(
                        _mm256_loadu_si256(lo.as_ptr() as *const __m256i),
                        _mm256_loadu_si256(hi.as_ptr() as *const __m256i),
                        &mut v,
                        t,
                        &f3,
                    );
                    core::mem::transmute::<[__m256i; D], [[i32; LANES]; D]>(v)
                };
                for l in 0..LANES {
                    let w = (lo[l] as u64) | ((hi[l] as u64) << 32);
                    let mut want = [0i32; D];
                    for (k, v) in want.iter_mut().enumerate() {
                        *v = ((w >> k) & 1) as i32;
                    }
                    super::super::ntt_fwd_64(&mut want, t, false);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "bits case {case} lane {l} slot {s}");
                    }
                }
            }
        }
    }

    /// `reduce_i64` preserves congruence mod `P1` / `P2` and bounds output magnitude across the
    /// full `i64` range (including `i64::MIN` and `i64::MAX`).
    #[test]
    fn avx2_reduce_i64_exact_and_bounded() {
        if !enabled() {
            return;
        }
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let samples: Vec<i64> = [
            0,
            1,
            -1,
            i64::MIN,
            i64::MAX,
            i64::MIN + 1,
            i64::MAX - 1,
            -(1i64 << 62),
            1i64 << 62,
            5_950_000_000_000_000_000,
            -5_950_000_000_000_000_000,
            (1i64 << 32) - 1,
            -(1i64 << 32),
        ]
        .into_iter()
        .chain((0..203).map(|_| splitmix(&mut st) as i64))
        .collect();

        for (c_pow32, p) in [(C1_POW32, P1 as i64), (C2_POW32, P2 as i64)] {
            for &arr in samples.as_chunks::<4>().0 {
                // SAFETY: features checked above.
                let out = unsafe {
                    let v = _mm256_loadu_si256(arr.as_ptr() as *const __m256i);
                    let cv = _mm256_set1_epi32(c_pow32);
                    let low32 = _mm256_set1_epi64x(0xFFFF_FFFF);
                    let r = reduce_i64(v, cv, low32);
                    let mut dst = [0i64; 4];
                    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, r);
                    dst
                };
                for (&orig, &red) in arr.iter().zip(out.iter()) {
                    assert!(red.abs() < 32 * p, "bound exceeded: orig={orig} red={red} p={p}");
                    let m_orig = (orig as i128).rem_euclid(p as i128);
                    let m_red = (red as i128).rem_euclid(p as i128);
                    assert_eq!(m_orig, m_red, "congruence failed: orig={orig} red={red} p={p}");
                }
            }
        }
    }

    /// The commitment equals the schoolbook sum mod `P` for random and extreme matrices and
    /// masks, odd shapes, and several thread counts, including more than `CRT2_FLUSH_COLS`
    /// columns (lane reductions) with all-ones masks and maximal limbs.
    #[test]
    fn avx2_inner_matches_schoolbook() {
        if !enabled() {
            return;
        }
        let entry = |seed: u64, row: usize, col: usize, case: usize| -> Rq {
            let mut st = seed ^ ((row as u64) << 32) ^ (col as u64);
            let mut a = Rq::zero();
            for (k, c) in a.0.iter_mut().enumerate() {
                let v = match case {
                    0 => splitmix(&mut st) % P,
                    1 => P - 1,
                    2 => HALF_P_GOLD + ((k + row + col) as u64 % 2),
                    _ => [0, 1, P - 1, HALF_P_GOLD, HALF_P_GOLD + 1, 1u64 << 63][(k + col) % 6],
                };
                *c = F(v);
            }
            a
        };
        let schoolbook = |kappa: usize, m: usize, r: usize, case: usize, masks: &[u64]| {
            let mut t = vec![vec![[F::ZERO; D]; kappa]; r];
            for row in 0..kappa {
                for col in 0..m {
                    let a = entry(11, row, col, case);
                    for (i, t_i) in t.iter_mut().enumerate() {
                        let mask = masks[col * r + i];
                        for b in 0..D {
                            if (mask >> b) & 1 == 0 {
                                continue;
                            }
                            for k in 0..D {
                                let (idx, neg) = if k + b < D {
                                    (k + b, false)
                                } else {
                                    (k + b - D, true)
                                };
                                let v = a.0[k];
                                t_i[row][idx] = if neg {
                                    t_i[row][idx].sub(v)
                                } else {
                                    t_i[row][idx].add(v)
                                };
                            }
                        }
                    }
                }
            }
            t
        };
        let shapes = [
            (15usize, 70usize, 19usize),
            (3, 9, 1),
            (1, 5, 7),
            (2, 64, 8),
            (4, 130, 17),
            (15, 1100, 5),
        ];
        for (si, &(kappa, m, r)) in shapes.iter().enumerate() {
            for case in 0..4 {
                let mut st = 99 + si as u64 * 13 + case as u64;
                let masks: Vec<u64> = (0..m * r)
                    .map(|j| match (case + j) % 5 {
                        0 | 1 => splitmix(&mut st),
                        2 => u64::MAX,
                        3 => 0,
                        _ => 1u64 << (j % 64),
                    })
                    .map(|v| if case == 1 { u64::MAX } else { v })
                    .collect();
                let want = schoolbook(kappa, m, r, case, &masks);
                for th in [1usize, 3, 16] {
                    let got = inner_bits_col_masks(
                        kappa,
                        m,
                        r,
                        |row, col| entry(11, row, col, case),
                        &masks,
                        th,
                    );
                    assert!(got == want, "kappa={kappa} m={m} r={r} case={case} th={th}");
                }
            }
        }
    }

    /// The small-witness products equal the schoolbook sums mod `P` for random and extreme
    /// matrices and witnesses, chunk counts around the 8-lane groups, short and empty last
    /// chunks, witnesses that force a CRT reconstruction after every block or after several,
    /// more than `CRT2_FLUSH_COLS` columns, and several thread counts.
    #[test]
    fn avx2_small_witness_matches_schoolbook() {
        if !enabled() {
            return;
        }
        let entry = |row: usize, col: usize, case: usize| -> Rq {
            let mut st = 0xA5A5 ^ ((row as u64) << 32) ^ (col as u64) ^ ((case as u64) << 48);
            let mut a = Rq::zero();
            for (k, c) in a.0.iter_mut().enumerate() {
                let v = match case {
                    0 => splitmix(&mut st) % P,
                    1 => P - 1,
                    2 => HALF_P_GOLD + ((k + row + col) as u64 % 2),
                    _ => [0, 1, P - 1, HALF_P_GOLD, HALF_P_GOLD + 1, 1u64 << 63][(k + col) % 6],
                };
                *c = F(v);
            }
            a
        };
        // (rows, chunks, chunk width, witness length, coefficient bound)
        let shapes: [(usize, usize, usize, usize, i16); 7] = [
            (5, 3, 37, 100, 1024),
            (1, 9, 70, 600, 512),
            (13, 8, 64, 512, 2500),
            (4, 17, 130, 2000, 300),
            (2, 2, 1100, 2200, 4),
            (3, 1, 5, 5, 32_767),
            (6, 31, 40, 1210, 1024),
        ];
        for (si, &(n_rows, r, m, n, bound)) in shapes.iter().enumerate() {
            for case in 0..4 {
                let mut st = 7 + si as u64 * 31 + case as u64;
                let y: Vec<[i16; D]> = (0..n)
                    .map(|col| {
                        std::array::from_fn(|k| {
                            if case == 1 || col % 7 == 0 {
                                if (k + col) % 2 == 0 { bound } else { -bound }
                            } else {
                                let span = 2 * bound as u64 + 1;
                                ((splitmix(&mut st) % span) as i64 - bound as i64) as i16
                            }
                        })
                    })
                    .collect();
                let Some(block_l1) = small_witness_block_l1(&y, r, m, 2) else {
                    assert!(bound as u64 * 64 * 64 > SMALL_L1_BUDGET, "shape {si}");
                    continue;
                };
                let mut want = vec![Rq::zero(); r * n_rows];
                for i in 0..r {
                    let lo = (i * m).min(n);
                    let len = (n - lo).min(m);
                    for a in 0..n_rows {
                        let dst = &mut want[i * n_rows + a].0;
                        for c in 0..len {
                            let e = entry(a, c, case);
                            let w = &y[lo + c];
                            for (b, &wb) in w.iter().enumerate() {
                                if wb == 0 {
                                    continue;
                                }
                                let wf = if wb < 0 { F(P - wb.unsigned_abs() as u64) } else { F(wb as u64) };
                                for k in 0..D {
                                    let prod = e.0[k].mul(wf);
                                    if k + b < D {
                                        dst[k + b] = dst[k + b].add(prod);
                                    } else {
                                        dst[k + b - D] = dst[k + b - D].sub(prod);
                                    }
                                }
                            }
                        }
                    }
                }
                for th in [1usize, 3, 16] {
                    // Both buffer allocations (zero pages and serial fill) give the same sums.
                    for zeroed in [false, true] {
                        let got = rows_times_small_witness_with(
                            n_rows,
                            &y,
                            r,
                            m,
                            &block_l1,
                            |a, c| entry(a, c, case),
                            th,
                            zeroed,
                        );
                        assert!(got == want, "shape {si} case {case} threads {th} zeroed {zeroed}");
                    }
                }
            }
        }
    }
}
