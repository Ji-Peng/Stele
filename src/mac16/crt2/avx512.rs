//! AVX-512 CRT-NTT kernels for the binary inner commitment
//! `t[i][row] = sum_col A[row, col] * b_{col, i}` with `b_{col, i} in {0, 1}^64` given as
//! column-major bitmasks.
//!
//! Layout: chunks are processed in groups of 16, one chunk per 32-bit lane. The forward NTT of
//! a binary column runs on 16 chunks at once; each matrix entry is split into balanced 32-bit
//! limbs and 8 rows x 2 limbs share one 16-lane NTT. The multiply-accumulate step broadcasts one
//! transformed matrix limb and multiplies it by the even and odd chunk lanes of `z` with
//! `vpmuldq` (signed 32 x 32 -> 64), accumulating into `i64` lanes that stay in registers across
//! a column block.
//!
//! Exactness. Forward NTT outputs are centered (`|x| <= (P_i - 1) / 2`), so one product is at
//! most `((P_i - 1) / 2)^2 < 1.16e16`. Every `CRT2_FLUSH_COLS = 512` columns each `i64` lane is
//! reduced modulo its prime to `|x| <= 1.5 P_i`, so a lane never exceeds
//! `512 * 1.16e16 + 3.3e8 < 5.95e18 < i64::MAX`. The integer limb sums need CRT recovery only
//! once per `CRT_COLS` columns: with binary coefficients and `|limb| <= 2^31`, each coefficient
//! of an exact limb sum over `n` columns is at most `n * 64 * 2^31`, and
//! `CRT_COLS * 2^37 = 1.80e16 < P1 * P2 / 2 = 2.31e16`. The result is therefore the exact sum
//! modulo `P`, identical to every other inner-commitment path.

use super::{
    center_i64_mod_p1, center_i64_mod_p2, crt_signed_i64, ntt_inv_64, NttTables, CRT2_FLUSH_COLS,
    HALF_P_GOLD, P1, P2, T1, T2,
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
const LANES: usize = 16;
/// Slots across both primes (`0..64` mod `P1`, `64..128` mod `P2`).
const SLOTS: usize = 2 * D;
/// Columns between two exact CRT reconstructions (see the module bound).
pub const CRT_COLS: usize = 131_072;
/// Largest number of `(row, limb)` streams kept in registers by one kernel call.
const MAX_TILE: usize = 12;

const _: () = assert!(CRT2_FLUSH_COLS.is_multiple_of(COLB));
const _: () = assert!(CRT_COLS.is_multiple_of(CRT2_FLUSH_COLS));
const _: () = assert!((CRT_COLS as u128) * (1u128 << 37) < (P1 as u128) * (P2 as u128) / 2);

/// 64-byte-aligned 16-lane `i32` vector (one slot of one column for 16 chunks).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct V16([i32; 16]);

/// 64-byte-aligned 8-lane `i64` accumulator.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct V8([i64; 8]);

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

/// Whether `STELE_CRT2_PROF=1` prints the per-phase thread time of [`inner_bits_col_masks`].
fn prof_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_CRT2_PROF").is_some_and(|v| v == "1"))
}

/// Whether binary columns use the nibble-table transform [`transform_z_col_tab`]
/// (`STELE_CRT2_ZTAB`, default on; `=0` restores the masked-add transform). Same output.
fn ztab_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_CRT2_ZTAB").is_none_or(|v| v != "0"))
}

/// Fork-join tasks per thread in each block step of [`inner_bits_col_masks`]
/// (`STELE_CRT2_TASKS`, default 8; the previous split used 4). Same output.
fn tasks_per_thread() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("STELE_CRT2_TASKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (1..=64).contains(&n))
            .unwrap_or(8)
    })
}

/// Whether the AVX-512 kernels may run (AVX-512F/BW/DQ present and AVX-512 not disabled).
pub fn enabled() -> bool {
    crate::simd::avx512_allowed()
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512bw")
}

/// Lane-wise `round(a * b / 2^31)` (low 32 bits), as ARMv8 `SQRDMULH`; `b` is a broadcast.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn sqrdmulh(a: __m512i, b: __m512i) -> __m512i {
    let rnd = _mm512_set1_epi64(1 << 30);
    let pe = _mm512_add_epi64(_mm512_mul_epi32(a, b), rnd);
    let po = _mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64::<32>(a), b), rnd);
    // Bits 31..62 of each product: low dword for even lanes, high dword for odd lanes.
    _mm512_mask_blend_epi32(
        0xAAAA,
        _mm512_srli_epi64::<31>(pe),
        _mm512_slli_epi64::<1>(po),
    )
}

/// Lane-wise `a * w - sqrdmulh(a, whi) * p` (wrapping), as the scalar twiddle product.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn mul_tw(a: __m512i, wc: __m512i, whi: __m512i, p: __m512i) -> __m512i {
    let q = sqrdmulh(a, whi);
    _mm512_sub_epi32(_mm512_mullo_epi32(a, wc), _mm512_mullo_epi32(q, p))
}

/// Lane-wise centered Barrett reduction, as the scalar `barrett_center_scalar`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn barrett_center(a: __m512i, t: &NttTables) -> __m512i {
    let p = _mm512_set1_epi32(t.p);
    let half = _mm512_set1_epi32(t.half);
    let nhalf = _mm512_set1_epi32(-t.half);
    let q = sqrdmulh(a, _mm512_set1_epi32(t.bhi));
    let r = _mm512_sub_epi32(a, _mm512_mullo_epi32(q, p));
    let r = _mm512_mask_sub_epi32(r, _mm512_cmpgt_epi32_mask(r, half), r, p);
    _mm512_mask_add_epi32(r, _mm512_cmplt_epi32_mask(r, nhalf), r, p)
}

/// NTT layers from butterfly half `half0` (twiddle index `k0`) down to half 1, followed by the
/// final centered reduction; this continues the scalar forward NTT lane by lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_layers_from(x: &mut [__m512i; D], t: &NttTables, k0: usize, half0: usize) {
    let p = _mm512_set1_epi32(t.p);
    let mut k = k0;
    let mut half = half0;
    while half >= 1 {
        let mut start = 0usize;
        while start < D {
            let wc = _mm512_set1_epi32(t.fwd_w[k]);
            let whi = _mm512_set1_epi32(t.fwd_whi[k]);
            k += 1;
            for j in start..start + half {
                let u = x[j];
                let tr = mul_tw(x[j + half], wc, whi, p);
                x[j] = _mm512_add_epi32(u, tr);
                x[j + half] = _mm512_sub_epi32(u, tr);
            }
            start += 2 * half;
        }
        half >>= 1;
    }
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
}

/// Linear map of the first three forward-NTT layers on a stride-8 group: after those layers
/// `x[j + 8q] = sum_i C[q][i] * x_in[j + 8i] (mod p)` for every `j < 8`, with centered `C`.
fn first3_matrix(t: &NttTables) -> [[i32; 8]; 8] {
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
    let mut out = [[0i32; 8]; 8];
    for q in 0..8 {
        for i in 0..8 {
            let v = c[q][i];
            out[q][i] = if v > p / 2 { (v - p) as i32 } else { v as i32 };
        }
    }
    out
}

/// 16-lane forward NTT with input reduction, identical lane by lane to the scalar forward NTT
/// with `reduce_input = true`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_reduce(x: &mut [__m512i; D], t: &NttTables) {
    for v in x.iter_mut() {
        *v = barrett_center(*v, t);
    }
    let p = _mm512_set1_epi32(t.p);
    let wc = _mm512_set1_epi32(t.fwd_w[1]);
    let whi = _mm512_set1_epi32(t.fwd_whi[1]);
    for j in 0..32 {
        let u = x[j];
        let tr = mul_tw(x[j + 32], wc, whi, p);
        x[j] = _mm512_add_epi32(u, tr);
        x[j + 32] = _mm512_sub_epi32(u, tr);
    }
    ntt_layers_from(x, t, 2, 16);
}

/// 16-lane forward NTT of binary vectors: lane `l` holds the polynomial whose coefficient `k`
/// is bit `k` of `lo[l]` (`k < 32`) or bit `k - 32` of `hi[l]` (`k >= 32`). The first three
/// layers are the linear map `c3` (from [`first3_matrix`]) applied with masked additions, so
/// they need no multiplication; the intermediate values stay below `4 p` in absolute value and
/// the final centered reduction makes the output equal to the scalar forward NTT.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn ntt_fwd_bits(lo: __m512i, hi: __m512i, x: &mut [__m512i; D], t: &NttTables, c3: &[[i32; 8]; 8]) {
    for j in 0..8 {
        let mut km = [0 as __mmask16; 8];
        for (i, k) in km.iter_mut().enumerate() {
            let src = if i < 4 { lo } else { hi };
            *k = _mm512_test_epi32_mask(src, _mm512_set1_epi32(1i32 << (j + 8 * (i % 4))));
        }
        for q in 0..8 {
            let row = &c3[q];
            let mut v = _mm512_maskz_mov_epi32(km[0], _mm512_set1_epi32(row[0]));
            for i in 1..8 {
                v = _mm512_mask_add_epi32(v, km[i], v, _mm512_set1_epi32(row[i]));
            }
            x[j + 8 * q] = v;
        }
    }
    ntt_layers_from(x, t, 8, 4);
}

/// Linear map of the first four forward-NTT layers on a stride-4 group: after those layers
/// `x[j + 4q] = sum_i C[q][i] * x_in[j + 4i] (mod p)` for every `j < 4`, with centered `C`.
fn first4_matrix(t: &NttTables) -> [[i64; 16]; 16] {
    let p = t.p as i64;
    let mut c = [[0i64; 16]; 16];
    for (q, row) in c.iter_mut().enumerate() {
        row[q] = 1;
    }
    let mut k = 1usize;
    let mut half = 8usize;
    while half >= 1 {
        let mut start = 0usize;
        while start < 16 {
            let w = t.fwd_w[k] as i64;
            k += 1;
            for q in start..start + half {
                for i in 0..16 {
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
    c
}

/// Nibble tables of the first four forward-NTT layers for binary inputs, plus the twiddles of
/// the last two layers. `tab[q][n][v]` is the centered value of
/// `sum_{b < 4} bit_b(v) * C[q][4n + b] mod p` (`C` from [`first4_matrix`]), so output `q` of
/// stride-4 group `j` is `sum_n tab[q][n][nib(j, n)]`, where nibble `nib(j, n)` holds the input
/// bits `j + 16n + 4b`, `b < 4`.
#[repr(C, align(64))]
struct BitsNttTables {
    tab: [[[i32; 16]; 4]; 16],
    /// `(w, whi)` of layer 5 (`half = 2`) for block `q`: twiddle index `16 + q`.
    l5: [(i32, i32); 16],
    /// `(w, whi)` of layer 6 (`half = 1`) for blocks `2q`, `2q + 1`: indices `32 + 2q`, `33 + 2q`.
    l6: [[(i32, i32); 2]; 16],
}

impl BitsNttTables {
    fn new(t: &NttTables) -> Box<Self> {
        let p = t.p as i64;
        let c = first4_matrix(t);
        let mut out = Box::new(BitsNttTables {
            tab: [[[0; 16]; 4]; 16],
            l5: [(0, 0); 16],
            l6: [[(0, 0); 2]; 16],
        });
        for q in 0..16 {
            for n in 0..4 {
                for v in 0..16usize {
                    let mut acc = 0i64;
                    for b in 0..4 {
                        if (v >> b) & 1 == 1 {
                            acc += c[q][4 * n + b];
                        }
                    }
                    let r = acc.rem_euclid(p);
                    out.tab[q][n][v] = if r > p / 2 { (r - p) as i32 } else { r as i32 };
                }
            }
            out.l5[q] = (t.fwd_w[16 + q], t.fwd_whi[16 + q]);
            out.l6[q] = [
                (t.fwd_w[32 + 2 * q], t.fwd_whi[32 + 2 * q]),
                (t.fwd_w[33 + 2 * q], t.fwd_whi[33 + 2 * q]),
            ];
        }
        out
    }
}

/// Lane-wise centered representative in `[-(p - 1) / 2, (p - 1) / 2]` of `|v| < 2^30`: an `f32`
/// quotient `round(v / p)` (off by at most one), then one conditional correction per side.
/// Equal to [`barrett_center`] on its input range.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn center_f32(v: __m512i, p: __m512i, half: __m512i, nhalf: __m512i, inv_p: __m512) -> __m512i {
    let q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_cvtepi32_ps(v), inv_p));
    let r = _mm512_sub_epi32(v, _mm512_mullo_epi32(q, p));
    let r = _mm512_mask_sub_epi32(r, _mm512_cmpgt_epi32_mask(r, half), r, p);
    _mm512_mask_add_epi32(r, _mm512_cmplt_epi32_mask(r, nhalf), r, p)
}

/// One binary column of up to 16 chunks (as [`transform_z_cols`] with `n_cols = 1`), computed
/// with nibble-table lookups (`vpermd`) for the first four layers and register-resident
/// butterflies for the last two; the output equals the scalar forward NTT lane by lane.
///
/// # Safety
/// As [`transform_z_cols`] with `n_cols = 1`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transform_z_col_tab(
    masks: *const u64,
    nch: usize,
    t: &NttTables,
    bt: &BitsNttTables,
    z_out: *mut V16,
) {
    let m_lo: __mmask8 = if nch >= 8 {
        0xFF
    } else {
        ((1u16 << nch) - 1) as u8
    };
    let m_hi: __mmask8 = if nch >= 16 {
        0xFF
    } else if nch > 8 {
        ((1u16 << (nch - 8)) - 1) as u8
    } else {
        0
    };
    let q0 = _mm512_maskz_loadu_epi64(m_lo, masks as *const _);
    let q1 = _mm512_maskz_loadu_epi64(m_hi, masks.add(8) as *const _);
    let lo = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtepi64_epi32(q0)),
        _mm512_cvtepi64_epi32(q1),
    );
    let hi = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(q0))),
        _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(q1)),
    );
    // Nibble indices `idx[j][n]`: bits `j + 16n + 4b` gathered into bit `b` (only the low four
    // bits matter to `vpermd`).
    let m1111 = _mm512_set1_epi32(0x1111);
    let mul = _mm512_set1_epi32(0x1248);
    let mut idx = [[_mm512_setzero_si512(); 4]; 4];
    for (j, row) in idx.iter_mut().enumerate() {
        for (n, v) in row.iter_mut().enumerate() {
            let src = if n < 2 { lo } else { hi };
            let sh = _mm_set_epi64x(0, (j + 16 * (n % 2)) as i64);
            let tq = _mm512_and_si512(_mm512_srl_epi32(src, sh), m1111);
            *v = _mm512_srli_epi32::<12>(_mm512_mullo_epi32(tq, mul));
        }
    }
    let p = _mm512_set1_epi32(t.p);
    let half = _mm512_set1_epi32(t.half);
    let nhalf = _mm512_set1_epi32(-t.half);
    let inv_p = _mm512_set1_ps(1.0 / t.p as f32);
    for q in 0..16 {
        let tb = &bt.tab[q];
        let mut x = [_mm512_setzero_si512(); 4];
        for (j, xj) in x.iter_mut().enumerate() {
            let a0 =
                _mm512_permutexvar_epi32(idx[j][0], _mm512_load_si512(tb[0].as_ptr() as *const _));
            let a1 =
                _mm512_permutexvar_epi32(idx[j][1], _mm512_load_si512(tb[1].as_ptr() as *const _));
            let a2 =
                _mm512_permutexvar_epi32(idx[j][2], _mm512_load_si512(tb[2].as_ptr() as *const _));
            let a3 =
                _mm512_permutexvar_epi32(idx[j][3], _mm512_load_si512(tb[3].as_ptr() as *const _));
            *xj = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
        }
        // Layer 5 (half = 2): pairs (0, 2), (1, 3).
        let (w, whi) = bt.l5[q];
        let (wv, whv) = (_mm512_set1_epi32(w), _mm512_set1_epi32(whi));
        let t0 = mul_tw(x[2], wv, whv, p);
        let t1 = mul_tw(x[3], wv, whv, p);
        let (y0, y2) = (_mm512_add_epi32(x[0], t0), _mm512_sub_epi32(x[0], t0));
        let (y1, y3) = (_mm512_add_epi32(x[1], t1), _mm512_sub_epi32(x[1], t1));
        // Layer 6 (half = 1): pairs (0, 1), (2, 3).
        let [(wa, wha), (wb, whb)] = bt.l6[q];
        let ta = mul_tw(y1, _mm512_set1_epi32(wa), _mm512_set1_epi32(wha), p);
        let tb6 = mul_tw(y3, _mm512_set1_epi32(wb), _mm512_set1_epi32(whb), p);
        let out = [
            _mm512_add_epi32(y0, ta),
            _mm512_sub_epi32(y0, ta),
            _mm512_add_epi32(y2, tb6),
            _mm512_sub_epi32(y2, tb6),
        ];
        for (j, o) in out.iter().enumerate() {
            _mm512_store_si512(
                z_out.add((4 * q + j) * COLB) as *mut _,
                center_f32(*o, p, half, nhalf, inv_p),
            );
        }
    }
}

/// Transform the matrix entries `rows[rr]` (`rr < 8`, one column) and store limb `limb` of slot
/// `s` at `a_out[s * a_slot_stride + 2 * rr + limb]` for both primes.
///
/// # Safety
/// `a_out` must be valid for those writes, and no other thread may access them concurrently.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transform_a_rows(rows: &[Rq], a_out: *mut i32, a_slot_stride: usize) {
    let nrows = rows.len();
    debug_assert!((1..=8).contains(&nrows));
    // Coefficient-major transpose `tr[k][rr]`.
    let mut tr = [[0u64; 8]; D];
    for (rr, a) in rows.iter().enumerate() {
        for k in 0..D {
            tr[k][rr] = a.0[k].0;
        }
    }
    let half_p = _mm512_set1_epi64(HALF_P_GOLD as i64);
    let pp = _mm512_set1_epi64(P as i64);
    let low = _mm512_set1_epi64(0xFFFF_FFFF);
    let mut x = [_mm512_setzero_si512(); D];
    for k in 0..D {
        let v = _mm512_loadu_si512(tr[k].as_ptr() as *const _);
        // Center: `x > (P - 1) / 2` becomes `x - P`.
        let gt = _mm512_cmpgt_epu64_mask(v, half_p);
        let v = _mm512_mask_sub_epi64(v, gt, v, pp);
        // Balanced limbs `lo = (i32) v`, `hi = (v - lo) >> 32`, packed as dwords `[lo, hi]`:
        // `v - sext(lo)` is `hi * 2^32`, and adding `zext(lo)` fills the low dword.
        let sext = _mm512_srai_epi64::<32>(_mm512_slli_epi64::<32>(v));
        x[k] = _mm512_add_epi64(_mm512_sub_epi64(v, sext), _mm512_and_si512(v, low));
    }
    let mut y = x;
    let store_mask: __mmask16 = if nrows == 8 {
        0xFFFF
    } else {
        (1u16 << (2 * nrows)) - 1
    };
    ntt_fwd_reduce(&mut x, &T1);
    ntt_fwd_reduce(&mut y, &T2);
    for s in 0..D {
        _mm512_mask_storeu_epi32(a_out.add(s * a_slot_stride), store_mask, x[s]);
        _mm512_mask_storeu_epi32(a_out.add((D + s) * a_slot_stride), store_mask, y[s]);
    }
}

/// Transform `n_cols` columns of up to 16 binary chunks (masks at `masks[col * r + l]` for the
/// `nch` valid lanes `l`, other lanes zero) modulo `t.p`, storing slot `s` of column `col` at
/// `z_out[s * COLB + col]`.
///
/// # Safety
/// `masks[col * r + l]` must be readable for `col < n_cols`, `l < nch`; `z_out` must be valid
/// for `D * COLB` vectors, and no other thread may access them concurrently.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn transform_z_cols(
    masks: *const u64,
    r: usize,
    nch: usize,
    n_cols: usize,
    t: &NttTables,
    c3: &[[i32; 8]; 8],
    z_out: *mut V16,
) {
    let m_lo: __mmask8 = if nch >= 8 {
        0xFF
    } else {
        ((1u16 << nch) - 1) as u8
    };
    let m_hi: __mmask8 = if nch >= 16 {
        0xFF
    } else if nch > 8 {
        ((1u16 << (nch - 8)) - 1) as u8
    } else {
        0
    };
    let mut x = [_mm512_setzero_si512(); D];
    for col in 0..n_cols {
        let base = masks.add(col * r);
        let q0 = _mm512_maskz_loadu_epi64(m_lo, base as *const _);
        let q1 = _mm512_maskz_loadu_epi64(m_hi, base.add(8) as *const _);
        let lo = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi64_epi32(q0)),
            _mm512_cvtepi64_epi32(q1),
        );
        let hi = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(q0))),
            _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(q1)),
        );
        ntt_fwd_bits(lo, hi, &mut x, t, c3);
        for s in 0..D {
            _mm512_store_si512(z_out.add(s * COLB + col) as *mut _, x[s]);
        }
    }
}

/// Lane-wise `v - round(v / p) * p` for `|v| < 2^63`: the `f64` quotient is within 1 of
/// `v / p`, so the result is congruent to `v` with `|result| <= 1.5 p`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn reduce_i64(v: __m512i, pv: __m512i, inv: __m512d) -> __m512i {
    let d = _mm512_mul_pd(_mm512_cvtepi64_pd(v), inv);
    let q = _mm512_cvtpd_epi64(_mm512_roundscale_pd::<0x08>(d));
    _mm512_sub_epi64(v, _mm512_mullo_epi64(q, pv))
}

/// Accumulate `R` streams of one slot and one chunk group over `n_cols` columns:
/// `acc[2j + par] += A[col][j] * z[col]` on the chunk lanes of parity `par`, then optionally
/// reduce every lane modulo `p`.
///
/// # Safety
/// `z` holds `n_cols` vectors, `a` holds `n_cols` columns of `a_col_stride` limbs with this
/// tile's streams at offsets `0..R`, and `acc` holds `2R` aligned accumulators.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn mac_tile<const R: usize>(
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V8,
    reduce_p: Option<i32>,
) {
    let mut ae = [_mm512_setzero_si512(); R];
    let mut ao = [_mm512_setzero_si512(); R];
    for j in 0..R {
        ae[j] = _mm512_load_si512(acc.add(2 * j) as *const _);
        ao[j] = _mm512_load_si512(acc.add(2 * j + 1) as *const _);
    }
    for c in 0..n_cols {
        let ze = _mm512_load_si512(z.add(c) as *const _);
        let zo = _mm512_srli_epi64::<32>(ze);
        let ap = a.add(c * a_col_stride);
        for j in 0..R {
            let av = _mm512_set1_epi32(*ap.add(j));
            ae[j] = _mm512_add_epi64(ae[j], _mm512_mul_epi32(ze, av));
            ao[j] = _mm512_add_epi64(ao[j], _mm512_mul_epi32(zo, av));
        }
    }
    if let Some(p) = reduce_p {
        let pv = _mm512_set1_epi64(p as i64);
        let inv = _mm512_set1_pd(1.0 / p as f64);
        for j in 0..R {
            ae[j] = reduce_i64(ae[j], pv, inv);
            ao[j] = reduce_i64(ao[j], pv, inv);
        }
    }
    for j in 0..R {
        _mm512_store_si512(acc.add(2 * j) as *mut _, ae[j]);
        _mm512_store_si512(acc.add(2 * j + 1) as *mut _, ao[j]);
    }
}

/// [`mac_tile`] for a runtime tile width `w <= MAX_TILE`.
///
/// # Safety
/// As [`mac_tile`] with `R = w`.
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
unsafe fn mac_tile_dyn(
    w: usize,
    z: *const V16,
    a: *const i32,
    a_col_stride: usize,
    n_cols: usize,
    acc: *mut V8,
    reduce_p: Option<i32>,
) {
    macro_rules! go {
        ($($n:literal),*) => {
            match w {
                $($n => mac_tile::<$n>(z, a, a_col_stride, n_cols, acc, reduce_p),)*
                _ => unreachable!("tile width {w}"),
            }
        };
    }
    go!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
}

/// Recover the exact limb sums of chunk lane `lane` of one group, add `sum_lo + 2^32 sum_hi`
/// modulo `P` into `dst[row]` for every row, and zero those accumulator lanes.
///
/// # Safety
/// `acc` points at the group's `SLOTS * ns * 2` accumulators (`ns = 2 * dst.len()`), and no
/// other thread accesses lane `lane` concurrently.
unsafe fn crt_flush_lane(acc: *mut V8, lane: usize, dst: &mut [[F; D]]) {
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
    assert!(enabled(), "AVX-512 CRT kernels unavailable");
    assert_eq!(col_masks.len(), m * r, "col_masks length must equal m * r");
    let threads = threads.max(1);
    let mut t_acc: Vec<Vec<[F; D]>> = vec![vec![[F::ZERO; D]; kappa]; r];
    if m == 0 || r == 0 || kappa == 0 {
        return t_acc;
    }
    let ns = 2 * kappa;
    let groups = r.div_ceil(LANES);
    let row_groups = kappa.div_ceil(8);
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
    let mut z_buf = vec![V16([0; 16]); 2 * z_set];
    // Accumulators `[group][slot][stream][parity]`.
    let mut acc = vec![V8([0; 8]); groups * SLOTS * ns * 2];
    let a_ptr = SyncPtr(a_buf.as_mut_ptr());
    let z_ptr = SyncPtr(z_buf.as_mut_ptr());
    let acc_ptr = SyncPtr(acc.as_mut_ptr());
    let masks_ptr = SyncPtr(col_masks.as_ptr() as *mut u64);
    let c3 = [first3_matrix(&T1), first3_matrix(&T2)];
    let ztab = ztab_on();
    let bt = [BitsNttTables::new(&T1), BitsNttTables::new(&T2)];
    let bt = &bt;

    // Stream tiles of near-equal width `<= MAX_TILE`.
    let n_tiles = ns.div_ceil(MAX_TILE);
    let tiles: Vec<(usize, usize)> = (0..n_tiles)
        .map(|tt| (tt * ns / n_tiles, (tt + 1) * ns / n_tiles))
        .collect();
    // Multiply-accumulate units own `(group, slot range)` cells; one task per unit.
    let slot_parts = (threads * tasks_per_thread())
        .div_ceil(groups)
        .clamp(1, SLOTS);
    let slot_chunk = SLOTS.div_ceil(slot_parts);
    let slot_parts = SLOTS.div_ceil(slot_chunk);
    let n_tasks = groups * slot_parts;

    // Transform items of a block with `n_cols` columns: `(group, prime, col)` binary columns
    // first, then `(col, row group)` matrix entries; each task takes a contiguous item range
    // of near-equal estimated cost (a matrix item costs about 2.5 binary columns of the
    // masked-add transform, or about 5 of the nibble-table transform).
    let w_a: u64 = if ztab { 10 } else { 5 };
    let split = |n_cols: usize| -> (usize, Vec<(usize, usize)>) {
        let n_z = groups * 2 * n_cols;
        let n_items = n_z + n_cols * row_groups;
        let weight = |i: usize| if i < n_z { 2u64 } else { w_a };
        let total: u64 = 2 * n_z as u64 + w_a * (n_items - n_z) as u64;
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
    let c3 = &c3;
    let mut since_reduce = 0usize;
    let mut since_crt = 0usize;
    let prof = prof_on();
    let ns_tz = std::sync::atomic::AtomicU64::new(0);
    let ns_ta = std::sync::atomic::AtomicU64::new(0);
    let ns_mac = std::sync::atomic::AtomicU64::new(0);
    let mut wall_steps = 0f64;
    let mut wall_crt = 0f64;
    let t_all = std::time::Instant::now();
    for step in 0..=n_blocks {
        let t_step = std::time::Instant::now();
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
            let mut tp = prof.then(std::time::Instant::now);
            if let Some(b) = tb {
                let c0 = b * COLB;
                let set = b % 2;
                let (lo, hi) = ranges[task];
                for item in lo..hi {
                    if item == n_z.max(lo) {
                        if let Some(t) = tp.as_mut() {
                            ns_tz.fetch_add(
                                t.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            *t = std::time::Instant::now();
                        }
                    }
                    if item < n_z {
                        let col = item % COLB.min(m - c0);
                        let gp = item / COLB.min(m - c0);
                        let (g, prime) = (gp / 2, gp % 2);
                        let nch = LANES.min(r - g * LANES);
                        let t = if prime == 0 { &T1 } else { &T2 };
                        // SAFETY: features checked; the masks read lie in `col_masks`; this
                        // item alone writes column `col` of these slots of set `set`.
                        let z_dst = z_ptr
                            .get()
                            .wrapping_add(set * z_set + (g * SLOTS + prime * D) * COLB + col);
                        let m_src = masks_ptr.get().wrapping_add((c0 + col) * r + g * LANES);
                        unsafe {
                            if ztab {
                                transform_z_col_tab(m_src, nch, t, &bt[prime], z_dst);
                            } else {
                                transform_z_cols(m_src, r, nch, 1, t, &c3[prime], z_dst);
                            }
                        }
                    } else {
                        let col = (item - n_z) / row_groups;
                        let row0 = ((item - n_z) % row_groups) * 8;
                        let rows: Vec<Rq> = (row0..kappa.min(row0 + 8))
                            .map(|row| expand(row, c0 + col))
                            .collect();
                        // SAFETY: features checked; this item alone writes streams
                        // `2 * row0..2 * row0 + 16` of column `col` of set `set`.
                        unsafe {
                            transform_a_rows(
                                &rows,
                                a_ptr.get().add(set * a_set + col * a_col_stride + 2 * row0),
                                a_slot_stride,
                            );
                        }
                    }
                }
            }
            if let Some(t) = tp.as_mut() {
                let e = t.elapsed().as_nanos() as u64;
                let in_a = tb.is_some() && ranges[task].1 > n_z;
                if in_a {
                    ns_ta.fetch_add(e, std::sync::atomic::Ordering::Relaxed);
                } else {
                    ns_tz.fetch_add(e, std::sync::atomic::Ordering::Relaxed);
                }
                *t = std::time::Instant::now();
            }
            if let Some(b) = mb {
                let n_cols = COLB.min(m - b * COLB);
                let set = b % 2;
                let g = task / slot_parts;
                let sp = task % slot_parts;
                for s in sp * slot_chunk..SLOTS.min((sp + 1) * slot_chunk) {
                    let reduce_p = reduce.then_some(if s < D { P1 } else { P2 });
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
                                reduce_p,
                            );
                        }
                    }
                }
            }
            if let Some(t) = tp {
                ns_mac.fetch_add(
                    t.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        });
        wall_steps += t_step.elapsed().as_secs_f64();
        if reduce {
            since_reduce = 0;
        }
        let t_crt = std::time::Instant::now();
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
        wall_crt += t_crt.elapsed().as_secs_f64();
    }
    if prof {
        let ms = |a: &std::sync::atomic::AtomicU64| {
            a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6
        };
        eprintln!(
            "CRT2_PROF kappa={kappa} m={m} r={r} threads={threads} wall_ms={:.2} steps_ms={:.2} crt_ms={:.2} cpu_tz_ms={:.2} cpu_ta_ms={:.2} cpu_mac_ms={:.2}",
            t_all.elapsed().as_secs_f64() * 1e3,
            wall_steps * 1e3,
            wall_crt * 1e3,
            ms(&ns_tz),
            ms(&ns_ta),
            ms(&ns_mac)
        );
    }
    t_acc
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

    /// Lane-by-lane agreement of the vector forward NTTs with the scalar forward NTT.
    #[test]
    fn avx512_ntt_matches_scalar() {
        if !enabled() {
            return;
        }
        let mut st = 7u64;
        for t in [&T1, &T2] {
            for case in 0..6 {
                let mut lanes = [[0i32; D]; 16];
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
                let mut x = [[0i32; 16]; D];
                for (l, lane) in lanes.iter().enumerate() {
                    for k in 0..D {
                        x[k][l] = lane[k];
                    }
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v: [__m512i; D] = core::mem::transmute(x);
                    ntt_fwd_reduce(&mut v, t);
                    core::mem::transmute::<[__m512i; D], [[i32; 16]; D]>(v)
                };
                for (l, lane) in lanes.iter().enumerate() {
                    let mut want = *lane;
                    super::super::ntt_fwd_64(&mut want, t, true);
                    for s in 0..D {
                        assert_eq!(got[s][l], want[s], "reduce case {case} lane {l} slot {s}");
                    }
                }
            }
            for case in 0..4 {
                let mut lo = [0u32; 16];
                let mut hi = [0u32; 16];
                for l in 0..16 {
                    let w = splitmix(&mut st);
                    let w = match case {
                        0 => w,
                        1 => u64::MAX,
                        2 => 0,
                        _ => 1u64 << (l * 4 + 3),
                    };
                    lo[l] = w as u32;
                    hi[l] = (w >> 32) as u32;
                }
                // SAFETY: features checked above.
                let got = unsafe {
                    let mut v = [_mm512_setzero_si512(); D];
                    ntt_fwd_bits(
                        _mm512_loadu_si512(lo.as_ptr() as *const _),
                        _mm512_loadu_si512(hi.as_ptr() as *const _),
                        &mut v,
                        t,
                        &first3_matrix(t),
                    );
                    core::mem::transmute::<[__m512i; D], [[i32; 16]; D]>(v)
                };
                for l in 0..16 {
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

    /// The nibble-table binary transform equals the masked-add transform (and hence the scalar
    /// forward NTT) for random, all-ones, zero and single-bit masks and every lane count.
    #[test]
    fn avx512_ztab_matches_masked_add() {
        if !enabled() {
            return;
        }
        let mut st = 5u64;
        for (t, prime) in [(&T1, 0usize), (&T2, 1usize)] {
            let c3 = first3_matrix(t);
            let bt = BitsNttTables::new(t);
            for case in 0..5 {
                for nch in 1..=LANES {
                    let masks: Vec<u64> = (0..LANES)
                        .map(|l| match case {
                            0 | 1 => splitmix(&mut st),
                            2 => u64::MAX,
                            3 => 0,
                            _ => 1u64 << ((l * 5 + prime) % 64),
                        })
                        .collect();
                    let mut a = vec![V16([0; 16]); D * COLB];
                    let mut b = vec![V16([0; 16]); D * COLB];
                    // SAFETY: features checked; buffers hold `D * COLB` vectors; masks hold 16.
                    unsafe {
                        transform_z_cols(masks.as_ptr(), LANES, nch, 1, t, &c3, a.as_mut_ptr());
                        transform_z_col_tab(masks.as_ptr(), nch, t, &bt, b.as_mut_ptr());
                    }
                    for s in 0..D {
                        assert_eq!(
                            a[s * COLB].0,
                            b[s * COLB].0,
                            "case {case} nch {nch} slot {s}"
                        );
                    }
                }
            }
        }
    }

    /// The commitment equals the schoolbook sum mod `P` for random and extreme matrices and
    /// masks, odd shapes, and several thread counts, including more than `CRT2_FLUSH_COLS`
    /// columns (lane reductions) with all-ones masks and maximal limbs.
    #[test]
    fn avx512_inner_matches_schoolbook() {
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
            (8, 130, 33),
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
}
