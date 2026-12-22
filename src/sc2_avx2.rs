//! AVX2 + BMI2 + ADX kernels for the range sum-check `sc2` (rounds R0–R7+).
//!
//! - Rounds R0–R5: branchless 256-bit 32-bit-split `Fq4` bucket accumulation ([`YmmBucket`]).
//!   Each 64-byte aligned bucket stores `[lo0, lo1, lo2, lo3]` and `[hi0, hi1, hi2, hi3]`
//!   (low and high 32-bit halves of the four `u64` coordinates of `Fq4` in memory order). Splitting
//!   via `vmovdqu` + `vpand` + `vpsrlq` avoids port-5 shuffle bottlenecks and accumulates up to
//!   `2^32` terms without inter-lane carries before reducing once via `reduce128_pub`.
//! - Dense rounds R5, R6, and R7+: 4-wide SoA `vpmuludq` (`32x32->64`) `F_{q^4}` kernels with
//!   4-limb lazy reduction, Karatsuba-9 constant folding, and operand-shared Karatsuba-9 product
//!   accumulators (`r5_seg_avx2_soa`, `r6_seg_avx2_soa`, `r7_seg_avx2_soa`).

use crate::fext::{ExtProdAcc, Fq4};
use crate::field::{reduce128_pub, F};
use core::arch::x86_64::*;

const P: u64 = crate::field::P;
const EPSILON: u64 = (1u64 << 32) + 31;
const MASK32: u64 = 0xffff_ffff;
/// `2^96 mod P = 32 * 2^32 + 31`.
const K96: u128 = (32u128 << 32) + 31;

/// 64-byte aligned 2x4x`u64` bucket accumulator for one `F_{q^4}` element in 32-bit-split form.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct YmmBucket {
    pub(crate) lo: [u64; 4],
    pub(crate) hi: [u64; 4],
}

impl YmmBucket {
    pub(crate) const ZERO: Self = Self { lo: [0u64; 4], hi: [0u64; 4] };
}

/// Row offsets for `0 <= a <= b <= 15` (`136` total entries; `a == 0` slots are dummy sinks).
const TRI16_OFF: [usize; 16] =
    [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120];

/// Row offsets for `1 <= a <= b <= 15` (`120` total entries, matching `prod_ll`/`prod_hh`/`prod_diag`).
const NIBBLE_TRI_OFF: [usize; 16] =
    [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];

#[inline(always)]
fn tri16_idx(x: usize, y: usize) -> usize {
    let (a, b) = if x <= y { (x, y) } else { (y, x) };
    TRI16_OFF[b] + a
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_from_fq4(p: *const Fq4, mask32: __m256i) -> (__m256i, __m256i) {
    let v = _mm256_loadu_si256(p as *const __m256i);
    (_mm256_and_si256(v, mask32), _mm256_srli_epi64::<32>(v))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_add_bucket(dst: *mut YmmBucket, v_lo: __m256i, v_hi: __m256i) {
    let p = dst as *mut __m256i;
    let cur_lo = _mm256_load_si256(p);
    let cur_hi = _mm256_load_si256(p.add(1));
    _mm256_store_si256(p, _mm256_add_epi64(cur_lo, v_lo));
    _mm256_store_si256(p.add(1), _mm256_add_epi64(cur_hi, v_hi));
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_pair_is_zero(lo: __m256i, hi: __m256i) -> bool {
    let any = _mm256_or_si256(lo, hi);
    _mm256_testz_si256(any, any) != 0
}

#[target_feature(enable = "avx2,bmi2,adx")]
#[inline]
unsafe fn ymm_reduce_fq4(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut lo_a = [0u64; 4];
    let mut hi_a = [0u64; 4];
    _mm256_storeu_si256(lo_a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(hi_a.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((lo_a[0] as u128) + ((hi_a[0] as u128) << 32)));
    let c1 = F(reduce128_pub((lo_a[1] as u128) + ((hi_a[1] as u128) << 32)));
    let c2 = F(reduce128_pub((lo_a[2] as u128) + ((hi_a[2] as u128) << 32)));
    let c3 = F(reduce128_pub((lo_a[3] as u128) + ((hi_a[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

#[target_feature(enable = "avx2,bmi2,adx")]
#[inline]
unsafe fn bucket_reduce_if_nonzero(b: &YmmBucket) -> Option<Fq4> {
    let p = b as *const YmmBucket as *const __m256i;
    let lo = _mm256_load_si256(p);
    let hi = _mm256_load_si256(p.add(1));
    if ymm_pair_is_zero(lo, hi) {
        None
    } else {
        Some(ymm_reduce_fq4(lo, hi))
    }
}

/// Vectorized reduction of a small sum of `Fq4` elements (`<= 2^20` canonical terms) held in
/// 32-bit-split form `(lo_sum, hi_sum)` directly into one canonical `__m256i` (`Fq4`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_reduce_small_sum(
    lo_sum: __m256i,
    hi_sum: __m256i,
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    let hi1 = _mm256_add_epi64(hi_sum, _mm256_srli_epi64::<32>(lo_sum));
    let lo32 = _mm256_and_si256(lo_sum, mask32);
    let carry = _mm256_srli_epi64::<32>(hi1);
    let c31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(carry), carry);
    let t0 = _mm256_add_epi64(lo32, c31);
    let t1 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_and_si256(hi1, mask32), carry),
        _mm256_srli_epi64::<32>(t0),
    );
    let c2 = _mm256_srli_epi64::<32>(t1);
    let val = _mm256_or_si256(_mm256_and_si256(t0, mask32), _mm256_slli_epi64::<32>(t1));
    let c2_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c2);
    let val = _mm256_add_epi64(val, _mm256_and_si256(c2_mask, v_eps));
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(val, v_sign), v_pm1_s);
    _mm256_sub_epi64(val, _mm256_and_si256(gt, v_p))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn ymm_to_fq4(v: __m256i) -> Fq4 {
    let mut out = core::mem::MaybeUninit::<Fq4>::uninit();
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
    out.assume_init()
}

/// Fast AVX2 4-byte LUT decoder for Round 5 (`u32` -> canonical `__m256i`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_u32_avx2_raw(
    u: u32,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    let (a0, h0) = ymm_from_fq4(l0r.as_ptr().add((u & 0xff) as usize), mask32);
    let (a1, h1) = ymm_from_fq4(l1r.as_ptr().add(((u >> 8) & 0xff) as usize), mask32);
    let (a2, h2) = ymm_from_fq4(l2r.as_ptr().add(((u >> 16) & 0xff) as usize), mask32);
    let (a3, h3) = ymm_from_fq4(l3r.as_ptr().add((u >> 24) as usize), mask32);
    let lo = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let hi = _mm256_add_epi64(_mm256_add_epi64(h0, h1), _mm256_add_epi64(h2, h3));
    ymm_reduce_small_sum(lo, hi, mask32, v_eps, v_p, v_sign, v_pm1_s)
}

/// Fast AVX2 8-byte LUT word decoder for Round 6 switchover (`u64` -> canonical `__m256i`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn decode_word_avx2_raw(
    w: u64,
    lut6: &[[Fq4; 256]; 8],
    mask32: __m256i,
    v_eps: __m256i,
    v_p: __m256i,
    v_sign: __m256i,
    v_pm1_s: __m256i,
) -> __m256i {
    if w == 0 {
        return _mm256_setzero_si256();
    }
    let (a0, h0) = ymm_from_fq4(lut6[0].as_ptr().add((w & 0xff) as usize), mask32);
    let (a1, h1) = ymm_from_fq4(lut6[1].as_ptr().add(((w >> 8) & 0xff) as usize), mask32);
    let (a2, h2) = ymm_from_fq4(lut6[2].as_ptr().add(((w >> 16) & 0xff) as usize), mask32);
    let (a3, h3) = ymm_from_fq4(lut6[3].as_ptr().add(((w >> 24) & 0xff) as usize), mask32);
    let (a4, h4) = ymm_from_fq4(lut6[4].as_ptr().add(((w >> 32) & 0xff) as usize), mask32);
    let (a5, h5) = ymm_from_fq4(lut6[5].as_ptr().add(((w >> 40) & 0xff) as usize), mask32);
    let (a6, h6) = ymm_from_fq4(lut6[6].as_ptr().add(((w >> 48) & 0xff) as usize), mask32);
    let (a7, h7) = ymm_from_fq4(lut6[7].as_ptr().add((w >> 56) as usize), mask32);
    let lo0123 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let lo4567 = _mm256_add_epi64(_mm256_add_epi64(a4, a5), _mm256_add_epi64(a6, a7));
    let hi0123 = _mm256_add_epi64(_mm256_add_epi64(h0, h1), _mm256_add_epi64(h2, h3));
    let hi4567 = _mm256_add_epi64(_mm256_add_epi64(h4, h5), _mm256_add_epi64(h6, h7));
    ymm_reduce_small_sum(
        _mm256_add_epi64(lo0123, lo4567),
        _mm256_add_epi64(hi0123, hi4567),
        mask32,
        v_eps,
        v_p,
        v_sign,
        v_pm1_s,
    )
}

/// Branchless AVX2 Round-0 segment accumulator using in-register 256-bit SIMD masks.
#[target_feature(enable = "avx2,bmi2,adx")]
pub(crate) unsafe fn r0_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
) -> (Fq4, Fq4, Fq4) {
    static BIT_MASK: [i64; 2] = [0, -1];
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let mut r0_lo = _mm256_setzero_si256();
    let mut r0_hi = _mm256_setzero_si256();
    let mut r1_lo = _mm256_setzero_si256();
    let mut r1_hi = _mm256_setzero_si256();
    let mut tx_lo = _mm256_setzero_si256();
    let mut tx_hi = _mm256_setzero_si256();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 5;
        let off = j & 31;
        let take = (seg_end - j).min(32 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (2 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let m0 = _mm256_set1_epi64x(*BIT_MASK.get_unchecked((w & 1) as usize));
                let m1 = _mm256_set1_epi64x(*BIT_MASK.get_unchecked(((w >> 1) & 1) as usize));
                let mx = _mm256_xor_si256(m0, m1);
                w >>= 2;

                let vr = _mm256_loadu_si256(rho_ptr.add(lo_base + t) as *const __m256i);
                let vr_lo = _mm256_and_si256(vr, mask32);
                let vr_hi = _mm256_srli_epi64::<32>(vr);
                r0_lo = _mm256_add_epi64(r0_lo, _mm256_and_si256(vr_lo, m0));
                r0_hi = _mm256_add_epi64(r0_hi, _mm256_and_si256(vr_hi, m0));
                r1_lo = _mm256_add_epi64(r1_lo, _mm256_and_si256(vr_lo, m1));
                r1_hi = _mm256_add_epi64(r1_hi, _mm256_and_si256(vr_hi, m1));

                let vt = _mm256_and_si256(
                    _mm256_loadu_si256(tau_ptr.add(lo_base + t) as *const __m256i),
                    mx,
                );
                tx_lo = _mm256_add_epi64(tx_lo, _mm256_and_si256(vt, mask32));
                tx_hi = _mm256_add_epi64(tx_hi, _mm256_srli_epi64::<32>(vt));
            }
        }
        j += take;
    }

    let r0 = if ymm_pair_is_zero(r0_lo, r0_hi) { Fq4::ZERO } else { ymm_reduce_fq4(r0_lo, r0_hi) };
    let r1 = if ymm_pair_is_zero(r1_lo, r1_hi) { Fq4::ZERO } else { ymm_reduce_fq4(r1_lo, r1_hi) };
    let tx = if ymm_pair_is_zero(tx_lo, tx_hi) { Fq4::ZERO } else { ymm_reduce_fq4(tx_lo, tx_hi) };
    (r0, r1, tx)
}

/// Branchless AVX2 Round-1 segment accumulator (4-bit nibbles into 4/4/16 YMM buckets).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 4],
    tot_r1: &mut [Fq4; 4],
    tot_t: &mut [Fq4; 16],
) {
    let mut b_r0 = [YmmBucket::ZERO; 4];
    let mut b_r1 = [YmmBucket::ZERO; 4];
    let mut b_t = [YmmBucket::ZERO; 16];
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();
    let br1_ptr = b_r1.as_mut_ptr();
    let bt_ptr = b_t.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 4;
        let off = j & 15;
        let take = (seg_end - j).min(16 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (4 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pat = (w & 0xf) as usize;
                w >>= 4;
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                ymm_add_bucket(br0_ptr.add(pat & 3), vr_lo, vr_hi);
                ymm_add_bucket(br1_ptr.add(pat >> 2), vr_lo, vr_hi);
                ymm_add_bucket(bt_ptr.add(pat), vt_lo, vt_hi);
            }
        }
        j += take;
    }

    for p in 1..4 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[p]) {
            tot_r0[p] = tot_r0[p].add(hr.mul(v));
        }
        if let Some(v) = bucket_reduce_if_nonzero(&b_r1[p]) {
            tot_r1[p] = tot_r1[p].add(hr.mul(v));
        }
    }
    for pat in 1..15 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[pat]) {
            tot_t[pat] = tot_t[pat].add(ht.mul(v));
        }
    }
}

/// Branchless AVX2 Round-2 segment accumulator (8-bit bytes into 16/16/256 YMM buckets).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r2_seg_avx2(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    hr: Fq4,
    ht: Fq4,
    tot_r0: &mut [Fq4; 16],
    tot_r1: &mut [Fq4; 16],
    tot_t: &mut [Fq4],
    b_t: &mut [YmmBucket; 256],
) {
    let mut b_r0 = [YmmBucket::ZERO; 16];
    let mut b_r1 = [YmmBucket::ZERO; 16];
    let zero = _mm256_setzero_si256();
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let bt_ptr = b_t.as_mut_ptr();
    for slot in 0..256 {
        let p = bt_ptr.add(slot) as *mut __m256i;
        _mm256_store_si256(p, zero);
        _mm256_store_si256(p.add(1), zero);
    }

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_ptr = b_r0.as_mut_ptr();
    let br1_ptr = b_r1.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 3;
        let off = j & 7;
        let take = (seg_end - j).min(8 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (8 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let byte = (w & 0xff) as usize;
                w >>= 8;
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                ymm_add_bucket(br0_ptr.add(byte & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(br1_ptr.add(byte >> 4), vr_lo, vr_hi);
                ymm_add_bucket(bt_ptr.add(byte), vt_lo, vt_hi);
            }
        }
        j += take;
    }

    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_r0[n]) {
            tot_r0[n] = tot_r0[n].add(hr.mul(v));
        }
        if let Some(v) = bucket_reduce_if_nonzero(&b_r1[n]) {
            tot_r1[n] = tot_r1[n].add(hr.mul(v));
        }
    }
    for byte in 1..255 {
        if let Some(v) = bucket_reduce_if_nonzero(&b_t[byte]) {
            tot_t[byte] = tot_t[byte].add(ht.mul(v));
        }
    }
}

/// Scratch buffers for AVX2 Round-3 full-bucketed evaluation (`~68 KB` per worker).
pub(crate) struct R3YmmScratch {
    bt0: Box<[YmmBucket; 256]>,
    bt1: Box<[YmmBucket; 256]>,
    c_ll: Box<[YmmBucket; 136]>,
    c_hh: Box<[YmmBucket; 136]>,
    c_lh: Box<[YmmBucket; 256]>,
}

impl R3YmmScratch {
    pub(crate) fn new() -> Self {
        Self {
            bt0: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            bt1: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            c_ll: vec![YmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_hh: vec![YmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_lh: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn zero_buckets(ptr: *mut YmmBucket, len: usize) {
    let zero = _mm256_setzero_si256();
    for k in 0..len {
        let p = ptr.add(k) as *mut __m256i;
        _mm256_store_si256(p, zero);
        _mm256_store_si256(p.add(1), zero);
    }
}

/// Branchless AVX2 Round-3 segment evaluator returning `(seg_l0, seg_l1, q0, q1, d2)`.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r3_seg_avx2<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    v_lo: &[Fq4; 16],
    v_hi: &[Fq4; 16],
    lut8_q: &[Fq4; 256],
    prod_ll: &[Fq4; 120],
    prod_hh: &[Fq4; 120],
    prod_lh: &[Fq4; 256],
    sc: &mut R3YmmScratch,
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0_lo = [YmmBucket::ZERO; 16];
    let mut br0_hi = [YmmBucket::ZERO; 16];
    let mut br1_lo = [YmmBucket::ZERO; 16];
    let mut br1_hi = [YmmBucket::ZERO; 16];

    let zero = _mm256_setzero_si256();
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let bt0_ptr = sc.bt0.as_mut_ptr();
    let bt1_ptr = sc.bt1.as_mut_ptr();
    let cll_ptr = sc.c_ll.as_mut_ptr();
    let chh_ptr = sc.c_hh.as_mut_ptr();
    let clh_ptr = sc.c_lh.as_mut_ptr();
    zero_buckets(bt0_ptr, 256);
    zero_buckets(bt1_ptr, 256);
    zero_buckets(clh_ptr, 256);
    zero_buckets(cll_ptr, 136);
    zero_buckets(chh_ptr, 136);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let br0_lo_ptr = br0_lo.as_mut_ptr();
    let br0_hi_ptr = br0_hi.as_mut_ptr();
    let br1_lo_ptr = br1_lo.as_mut_ptr();
    let br1_hi_ptr = br1_hi.as_mut_ptr();

    let mut j = j_start;
    while j < seg_end {
        let wi = j >> 2;
        let off = j & 3;
        let take = (seg_end - j).min(4 - off);
        let raw = *plane.get_unchecked(wi);
        if raw != 0 {
            let mut w = raw >> (16 * off);
            let lo_base = j & mask;
            for t in 0..take {
                let pair = (w & 0xffff) as usize;
                w >>= 16;
                if pair != 0 {
                    let b0 = pair & 0xff;
                    let b1 = pair >> 8;
                    let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + t), mask32);
                    let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(lo_base + t), mask32);
                    let lo0 = b0 & 0xf;
                    let hi0 = b0 >> 4;
                    let lo1 = b1 & 0xf;
                    let hi1 = b1 >> 4;
                    ymm_add_bucket(br0_lo_ptr.add(lo0), vr_lo, vr_hi);
                    ymm_add_bucket(br0_hi_ptr.add(hi0), vr_lo, vr_hi);
                    ymm_add_bucket(br1_lo_ptr.add(lo1), vr_lo, vr_hi);
                    ymm_add_bucket(br1_hi_ptr.add(hi1), vr_lo, vr_hi);
                    ymm_add_bucket(bt0_ptr.add(b0), vt_lo, vt_hi);
                    ymm_add_bucket(bt1_ptr.add(b1), vt_lo, vt_hi);
                    ymm_add_bucket(cll_ptr.add(tri16_idx(lo0, lo1)), vt_lo, vt_hi);
                    ymm_add_bucket(chh_ptr.add(tri16_idx(hi0, hi1)), vt_lo, vt_hi);
                    ymm_add_bucket(clh_ptr.add((lo0 << 4) | hi1), vt_lo, vt_hi);
                    ymm_add_bucket(clh_ptr.add((lo1 << 4) | hi0), vt_lo, vt_hi);
                }
            }
        }
        j += take;
    }

    let mut seg_l0 = P::default();
    let mut seg_l1 = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&br0_lo[n]) {
            seg_l0.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&br0_hi[n]) {
            seg_l0.mac(v_hi[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&br1_lo[n]) {
            seg_l1.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&br1_hi[n]) {
            seg_l1.mac(v_hi[n], v);
        }
    }

    let mut seg_q0 = P::default();
    let mut seg_q1 = P::default();
    let mut t_lo = [YmmBucket::ZERO; 16];
    let mut t_hi = [YmmBucket::ZERO; 16];
    let t_lo_ptr = t_lo.as_mut_ptr();
    let t_hi_ptr = t_hi.as_mut_ptr();
    for b in 1..255 {
        let lo_n = b & 0xf;
        let hi_n = b >> 4;
        let p0 = bt0_ptr.add(b) as *const __m256i;
        let p1 = bt1_ptr.add(b) as *const __m256i;
        let v0_lo = _mm256_load_si256(p0);
        let v0_hi = _mm256_load_si256(p0.add(1));
        let v1_lo = _mm256_load_si256(p1);
        let v1_hi = _mm256_load_si256(p1.add(1));
        let (mut s_lo, mut s_hi) = (zero, zero);
        if !ymm_pair_is_zero(v0_lo, v0_hi) {
            seg_q0.mac(lut8_q[b], ymm_reduce_fq4(v0_lo, v0_hi));
            s_lo = v0_lo;
            s_hi = v0_hi;
        }
        if !ymm_pair_is_zero(v1_lo, v1_hi) {
            seg_q1.mac(lut8_q[b], ymm_reduce_fq4(v1_lo, v1_hi));
            s_lo = _mm256_add_epi64(s_lo, v1_lo);
            s_hi = _mm256_add_epi64(s_hi, v1_hi);
        }
        if !ymm_pair_is_zero(s_lo, s_hi) {
            ymm_add_bucket(t_lo_ptr.add(lo_n), s_lo, s_hi);
            ymm_add_bucket(t_hi_ptr.add(hi_n), s_lo, s_hi);
        }
    }
    let mut t_sum = Fq4::ZERO;
    if let Some(v) = bucket_reduce_if_nonzero(&sc.bt0[255]) {
        t_sum = t_sum.add(v);
    }
    if let Some(v) = bucket_reduce_if_nonzero(&sc.bt1[255]) {
        t_sum = t_sum.add(v);
    }
    let mut seg_t = P::default();
    for n in 1..16 {
        if let Some(v) = bucket_reduce_if_nonzero(&t_lo[n]) {
            seg_t.mac(v_lo[n], v);
        }
        if let Some(v) = bucket_reduce_if_nonzero(&t_hi[n]) {
            seg_t.mac(v_hi[n], v);
        }
    }
    t_sum = t_sum.add(seg_t.reduce());

    let mut seg_c01 = P::default();
    for b in 1..16 {
        let t_row = TRI16_OFF[b];
        let p_row = NIBBLE_TRI_OFF[b];
        for a in 1..=b {
            let ti = t_row + a;
            let pi = p_row + a - 1;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_ll[ti]) {
                seg_c01.mac(prod_ll[pi], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_hh[ti]) {
                seg_c01.mac(prod_hh[pi], v);
            }
        }
    }
    for lo_n in 1..16 {
        let base = lo_n << 4;
        for hi_n in 1..16 {
            let idx = base | hi_n;
            if let Some(v) = bucket_reduce_if_nonzero(&sc.c_lh[idx]) {
                seg_c01.mac(prod_lh[idx], v);
            }
        }
    }

    let q0_v = seg_q0.reduce();
    let q1_v = seg_q1.reduce();
    let c01_v = seg_c01.reduce();
    let d2_v = q0_v.add(q1_v).add(t_sum).sub(c01_v.add(c01_v));
    (seg_l0.reduce(), seg_l1.reduce(), q0_v, q1_v, d2_v)
}

/// Scratch buffers for AVX2 Round-4 bucketed evaluation (`96 KB` for Q0/Q1, optional `130 KB` for C01).
pub(crate) struct R4YmmScratch {
    bt_lo: Box<[YmmBucket; 256]>,
    bt_hi: Box<[YmmBucket; 256]>,
    q_cross: Box<[[YmmBucket; 256]; 4]>,
    c_diag: Option<Box<[[YmmBucket; 136]; 4]>>,
    c_off: Option<Box<[[YmmBucket; 256]; 6]>>,
}

impl R4YmmScratch {
    pub(crate) fn new(need_c01: bool) -> Self {
        Self {
            bt_lo: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            bt_hi: vec![YmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            q_cross: vec![[YmmBucket::ZERO; 256]; 4].into_boxed_slice().try_into().ok().unwrap(),
            c_diag: if need_c01 {
                Some(vec![[YmmBucket::ZERO; 136]; 4].into_boxed_slice().try_into().ok().unwrap())
            } else {
                None
            },
            c_off: if need_c01 {
                Some(vec![[YmmBucket::ZERO; 256]; 6].into_boxed_slice().try_into().ok().unwrap())
            } else {
                None
            },
        }
    }
}

/// Branchless AVX2 Round-4 halfword quadratic evaluator (`Q` and optional `T`).
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
unsafe fn r4_halfword_quad_avx2<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    half_shift: usize,
    need_t: bool,
    w: &[[Fq4; 16]; 4],
    lut_lo_q: &[Fq4; 256],
    lut_hi_q: &[Fq4; 256],
    prod_off: &[[Fq4; 256]; 6],
    bt_lo: &mut [YmmBucket; 256],
    bt_hi: &mut [YmmBucket; 256],
    q_cross: &mut [[YmmBucket; 256]; 4],
) -> (Fq4, Fq4) {
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let bt_lo_ptr = bt_lo.as_mut_ptr();
    let bt_hi_ptr = bt_hi.as_mut_ptr();
    zero_buckets(bt_lo_ptr, 256);
    zero_buckets(bt_hi_ptr, 256);
    let q0_ptr = q_cross[0].as_mut_ptr();
    let q1_ptr = q_cross[1].as_mut_ptr();
    let q2_ptr = q_cross[2].as_mut_ptr();
    let q3_ptr = q_cross[3].as_mut_ptr();
    zero_buckets(q0_ptr, 256);
    zero_buckets(q1_ptr, 256);
    zero_buckets(q2_ptr, 256);
    zero_buckets(q3_ptr, 256);

    let tau_ptr = tau_lo.as_ptr();
    for j in j_start..seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let h = ((raw >> (32 * (j & 1) + half_shift)) & 0xffff) as usize;
        if h != 0 {
            let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(j & mask), mask32);
            let a0 = h & 0xff;
            let a1 = h >> 8;
            let n0 = (a0 & 0xf) << 4;
            let n1 = (a0 >> 4) << 4;
            let n2 = a1 & 0xf;
            let n3 = a1 >> 4;
            ymm_add_bucket(bt_lo_ptr.add(a0), vt_lo, vt_hi);
            ymm_add_bucket(bt_hi_ptr.add(a1), vt_lo, vt_hi);
            ymm_add_bucket(q0_ptr.add(n0 | n2), vt_lo, vt_hi);
            ymm_add_bucket(q1_ptr.add(n0 | n3), vt_lo, vt_hi);
            ymm_add_bucket(q2_ptr.add(n1 | n2), vt_lo, vt_hi);
            ymm_add_bucket(q3_ptr.add(n1 | n3), vt_lo, vt_hi);
        }
    }

    let mut seg_q = P::default();
    let mut t_w = [[YmmBucket::ZERO; 16]; 4];
    for b in 1..256 {
        let p_lo = bt_lo_ptr.add(b) as *const __m256i;
        let vlo_lo = _mm256_load_si256(p_lo);
        let vlo_hi = _mm256_load_si256(p_lo.add(1));
        if !ymm_pair_is_zero(vlo_lo, vlo_hi) {
            seg_q.mac(lut_lo_q[b], ymm_reduce_fq4(vlo_lo, vlo_hi));
            if need_t {
                ymm_add_bucket(t_w[0].as_mut_ptr().add(b & 0xf), vlo_lo, vlo_hi);
                ymm_add_bucket(t_w[1].as_mut_ptr().add(b >> 4), vlo_lo, vlo_hi);
            }
        }
        let p_hi = bt_hi_ptr.add(b) as *const __m256i;
        let vhi_lo = _mm256_load_si256(p_hi);
        let vhi_hi = _mm256_load_si256(p_hi.add(1));
        if !ymm_pair_is_zero(vhi_lo, vhi_hi) {
            seg_q.mac(lut_hi_q[b], ymm_reduce_fq4(vhi_lo, vhi_hi));
            if need_t {
                ymm_add_bucket(t_w[2].as_mut_ptr().add(b & 0xf), vhi_lo, vhi_hi);
                ymm_add_bucket(t_w[3].as_mut_ptr().add(b >> 4), vhi_lo, vhi_hi);
            }
        }
    }
    let mut seg_cross = P::default();
    for c in 0..4 {
        let tbl = &q_cross[c];
        let prod = &prod_off[c + 1];
        for x in 1..16 {
            let base = x << 4;
            for y in 1..16 {
                let idx = base | y;
                if let Some(v) = bucket_reduce_if_nonzero(&tbl[idx]) {
                    seg_cross.mac(prod[idx], v);
                }
            }
        }
    }
    let cross_v = seg_cross.reduce();
    let q_val = seg_q.reduce().add(cross_v).add(cross_v);

    let t_val = if need_t {
        let mut seg_t = P::default();
        for p in 0..4 {
            for n in 1..16 {
                if let Some(v) = bucket_reduce_if_nonzero(&t_w[p][n]) {
                    seg_t.mac(w[p][n], v);
                }
            }
        }
        seg_t.reduce()
    } else {
        Fq4::ZERO
    };
    (q_val, t_val)
}

/// Branchless AVX2 Round-4 cross-term `C01` evaluator.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
unsafe fn r4_c01_avx2<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    prod_diag: &[[Fq4; 120]; 4],
    prod_off: &[[Fq4; 256]; 6],
    c_diag: &mut [[YmmBucket; 136]; 4],
    c_off: &mut [[YmmBucket; 256]; 6],
) -> Fq4 {
    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    for diag in c_diag.iter_mut() {
        zero_buckets(diag.as_mut_ptr(), 136);
    }
    for off in c_off.iter_mut() {
        zero_buckets(off.as_mut_ptr(), 256);
    }

    let tau_ptr = tau_lo.as_ptr();
    let d0 = c_diag[0].as_mut_ptr();
    let d1 = c_diag[1].as_mut_ptr();
    let d2 = c_diag[2].as_mut_ptr();
    let d3 = c_diag[3].as_mut_ptr();
    let o0 = c_off[0].as_mut_ptr();
    let o1 = c_off[1].as_mut_ptr();
    let o2 = c_off[2].as_mut_ptr();
    let o3 = c_off[3].as_mut_ptr();
    let o4 = c_off[4].as_mut_ptr();
    let o5 = c_off[5].as_mut_ptr();

    for j in j_start..seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let pair = ((raw >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        let h0 = (pair & 0xffff) as usize;
        let h1 = (pair >> 16) as usize;
        if h0 != 0 && h1 != 0 {
            let (vt_lo, vt_hi) = ymm_from_fq4(tau_ptr.add(j & mask), mask32);
            let n0 = h0 & 0xf;
            let n1 = (h0 >> 4) & 0xf;
            let n2 = (h0 >> 8) & 0xf;
            let n3 = h0 >> 12;
            let m0 = h1 & 0xf;
            let m1 = (h1 >> 4) & 0xf;
            let m2 = (h1 >> 8) & 0xf;
            let m3 = h1 >> 12;

            ymm_add_bucket(d0.add(tri16_idx(n0, m0)), vt_lo, vt_hi);
            ymm_add_bucket(d1.add(tri16_idx(n1, m1)), vt_lo, vt_hi);
            ymm_add_bucket(d2.add(tri16_idx(n2, m2)), vt_lo, vt_hi);
            ymm_add_bucket(d3.add(tri16_idx(n3, m3)), vt_lo, vt_hi);

            ymm_add_bucket(o0.add((n0 << 4) | m1), vt_lo, vt_hi);
            ymm_add_bucket(o0.add((m0 << 4) | n1), vt_lo, vt_hi);
            ymm_add_bucket(o1.add((n0 << 4) | m2), vt_lo, vt_hi);
            ymm_add_bucket(o1.add((m0 << 4) | n2), vt_lo, vt_hi);
            ymm_add_bucket(o2.add((n0 << 4) | m3), vt_lo, vt_hi);
            ymm_add_bucket(o2.add((m0 << 4) | n3), vt_lo, vt_hi);
            ymm_add_bucket(o3.add((n1 << 4) | m2), vt_lo, vt_hi);
            ymm_add_bucket(o3.add((m1 << 4) | n2), vt_lo, vt_hi);
            ymm_add_bucket(o4.add((n1 << 4) | m3), vt_lo, vt_hi);
            ymm_add_bucket(o4.add((m1 << 4) | n3), vt_lo, vt_hi);
            ymm_add_bucket(o5.add((n2 << 4) | m3), vt_lo, vt_hi);
            ymm_add_bucket(o5.add((m2 << 4) | n3), vt_lo, vt_hi);
        }
    }

    let mut seg_c01 = P::default();
    for p in 0..4 {
        let tbl = &c_diag[p];
        let prod = &prod_diag[p];
        for b in 1..16 {
            let t_row = TRI16_OFF[b];
            let p_row = NIBBLE_TRI_OFF[b];
            for a in 1..=b {
                if let Some(v) = bucket_reduce_if_nonzero(&tbl[t_row + a]) {
                    seg_c01.mac(prod[p_row + a - 1], v);
                }
            }
        }
    }
    for pq in 0..6 {
        let tbl = &c_off[pq];
        let prod = &prod_off[pq];
        for x in 1..16 {
            let base = x << 4;
            for y in 1..16 {
                let idx = base | y;
                if let Some(v) = bucket_reduce_if_nonzero(&tbl[idx]) {
                    seg_c01.mac(prod[idx], v);
                }
            }
        }
    }
    seg_c01.reduce()
}

/// AVX2 Round-4 segment evaluator returning `(seg_l0, seg_l1, q0, q1, d2)`.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r4_seg_avx2<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    bucket_c01: bool,
    lut_lo: &[Fq4; 256],
    lut_hi: &[Fq4; 256],
    w: &[[Fq4; 16]; 4],
    lut_lo_q: &[Fq4; 256],
    lut_hi_q: &[Fq4; 256],
    prod_diag: &[[Fq4; 120]; 4],
    prod_off: &[[Fq4; 256]; 6],
    sc: &mut R4YmmScratch,
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0 = [[YmmBucket::ZERO; 16]; 4];
    let mut br1 = [[YmmBucket::ZERO; 16]; 4];
    let mut seg_d2_direct = P::default();

    let mask32 = _mm256_set1_epi64x(MASK32 as i64);
    let rho_ptr = rho_lo.as_ptr();
    let r0p0 = br0[0].as_mut_ptr();
    let r0p1 = br0[1].as_mut_ptr();
    let r0p2 = br0[2].as_mut_ptr();
    let r0p3 = br0[3].as_mut_ptr();
    let r1p0 = br1[0].as_mut_ptr();
    let r1p1 = br1[1].as_mut_ptr();
    let r1p2 = br1[2].as_mut_ptr();
    let r1p3 = br1[3].as_mut_ptr();

    for j in j_start..seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let pair = ((raw >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        if pair != 0 {
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let lo_idx = j & mask;
            let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_idx), mask32);
            if h0 != 0 {
                ymm_add_bucket(r0p0.add(h0 & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r0p1.add((h0 >> 4) & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r0p2.add((h0 >> 8) & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r0p3.add(h0 >> 12), vr_lo, vr_hi);
            }
            if h1 != 0 {
                ymm_add_bucket(r1p0.add(h1 & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r1p1.add((h1 >> 4) & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r1p2.add((h1 >> 8) & 0xf), vr_lo, vr_hi);
                ymm_add_bucket(r1p3.add(h1 >> 12), vr_lo, vr_hi);
            }
            if !bucket_c01 && h0 != h1 {
                let b0 = if h0 == 0 {
                    Fq4::ZERO
                } else {
                    lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8])
                };
                let b1 = if h1 == 0 {
                    Fq4::ZERO
                } else {
                    lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8])
                };
                let d = b1.sub(b0);
                seg_d2_direct.mac(*tau_lo.get_unchecked(lo_idx), d.square());
            }
        }
    }

    let mut seg_l0 = P::default();
    let mut seg_l1 = P::default();
    for p in 0..4 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[p][n]) {
                seg_l0.mac(w[p][n], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&br1[p][n]) {
                seg_l1.mac(w[p][n], v);
            }
        }
    }

    let (q0_v, t0_v) = r4_halfword_quad_avx2::<P>(
        plane,
        tau_lo,
        mask,
        j_start,
        seg_end,
        0,
        bucket_c01,
        w,
        lut_lo_q,
        lut_hi_q,
        prod_off,
        &mut sc.bt_lo,
        &mut sc.bt_hi,
        &mut sc.q_cross,
    );
    let (q1_v, t1_v) = r4_halfword_quad_avx2::<P>(
        plane,
        tau_lo,
        mask,
        j_start,
        seg_end,
        16,
        bucket_c01,
        w,
        lut_lo_q,
        lut_hi_q,
        prod_off,
        &mut sc.bt_lo,
        &mut sc.bt_hi,
        &mut sc.q_cross,
    );
    let d2_v = if bucket_c01 {
        let c_diag = sc.c_diag.as_mut().unwrap();
        let c_off = sc.c_off.as_mut().unwrap();
        let c01_v = r4_c01_avx2::<P>(
            plane,
            tau_lo,
            mask,
            j_start,
            seg_end,
            prod_diag,
            prod_off,
            c_diag,
            c_off,
        );
        q0_v.add(q1_v).add(t0_v).add(t1_v).sub(c01_v.add(c01_v))
    } else {
        seg_d2_direct.reduce()
    };

    (seg_l0.reduce(), seg_l1.reduce(), q0_v, q1_v, d2_v)
}

// ============================================================================
// AVX2 4-wide SoA F_{q^4} with 32x32->64 `vpmuludq` (R5, R6, R7+)
// ============================================================================

/// Four `F_{q^4}` elements in Structure-of-Arrays power basis of `v` (`v^4 = 3`):
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`, each coordinate canonical in `[0, P)`.
type Fq4x4 = [__m256i; 4];

/// Broadcast constants shared across 4-wide AVX2 SoA `F_{q^4}` routines.
#[derive(Clone, Copy)]
struct Fq4x4Consts {
    mask32: __m256i,
    eps: __m256i,
    p: __m256i,
    sign: __m256i,
    pm1_s: __m256i,
}

impl Fq4x4Consts {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new() -> Self {
        Self {
            mask32: _mm256_set1_epi64x(MASK32 as i64),
            eps: _mm256_set1_epi64x(EPSILON as i64),
            p: _mm256_set1_epi64x(P as i64),
            sign: _mm256_set1_epi64x(i64::MIN),
            pm1_s: _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_lazy_f4(u: __m256i, t_canon: __m256i, c: &Fq4x4Consts) -> __m256i {
    let s = _mm256_add_epi64(u, t_canon);
    // Unsigned carry iff u > s.
    let carry = _mm256_cmpgt_epi64(_mm256_xor_si256(u, c.sign), _mm256_xor_si256(s, c.sign));
    _mm256_add_epi64(s, _mm256_and_si256(carry, c.eps))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_f4(x: __m256i, y: __m256i, c: &Fq4x4Consts) -> __m256i {
    let s = add_lazy_f4(x, y, c);
    let ge = _mm256_cmpgt_epi64(_mm256_xor_si256(s, c.sign), c.pm1_s);
    _mm256_sub_epi64(s, _mm256_and_si256(ge, c.p))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sub_f4(x: __m256i, y: __m256i, c: &Fq4x4Consts) -> __m256i {
    let d = _mm256_sub_epi64(x, y);
    // Unsigned borrow iff y > x.
    let borrow = _mm256_cmpgt_epi64(_mm256_xor_si256(y, c.sign), _mm256_xor_si256(x, c.sign));
    _mm256_sub_epi64(d, _mm256_and_si256(borrow, c.eps))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mul_eta_f4(x: __m256i, c: &Fq4x4Consts) -> __m256i {
    let two = add_f4(x, x, c);
    add_f4(two, x, c)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_add(a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    [
        add_f4(a[0], b[0], c),
        add_f4(a[1], b[1], c),
        add_f4(a[2], b[2], c),
        add_f4(a[3], b[3], c),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_sub(a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    [
        sub_f4(a[0], b[0], c),
        sub_f4(a[1], b[1], c),
        sub_f4(a[2], b[2], c),
        sub_f4(a[3], b[3], c),
    ]
}

/// Transpose 4 `Fq4` registers (memory order `[c0.c0, c0.c1, c1.c0, c1.c1]`) into SoA power basis
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_aos_to_soa(e0: __m256i, e1: __m256i, e2: __m256i, e3: __m256i) -> Fq4x4 {
    let t0 = _mm256_unpacklo_epi64(e0, e1);
    let t1 = _mm256_unpackhi_epi64(e0, e1);
    let t2 = _mm256_unpacklo_epi64(e2, e3);
    let t3 = _mm256_unpackhi_epi64(e2, e3);
    let p0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
    let p1 = _mm256_permute2x128_si256::<0x31>(t0, t2);
    let p2 = _mm256_permute2x128_si256::<0x20>(t1, t3);
    let p3 = _mm256_permute2x128_si256::<0x31>(t1, t3);
    [p0, p1, p2, p3]
}

/// Transpose SoA power basis `[p0, p1, p2, p3]` back to 4 `Fq4` AoS registers.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_soa_to_aos(v: Fq4x4) -> [__m256i; 4] {
    let u0 = _mm256_unpacklo_epi64(v[0], v[2]);
    let u1 = _mm256_unpackhi_epi64(v[0], v[2]);
    let u2 = _mm256_unpacklo_epi64(v[1], v[3]);
    let u3 = _mm256_unpackhi_epi64(v[1], v[3]);
    let e0 = _mm256_permute2x128_si256::<0x20>(u0, u2);
    let e1 = _mm256_permute2x128_si256::<0x20>(u1, u3);
    let e2 = _mm256_permute2x128_si256::<0x31>(u0, u2);
    let e3 = _mm256_permute2x128_si256::<0x31>(u1, u3);
    [e0, e1, e2, e3]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_fq4x4(ptr: *const Fq4) -> Fq4x4 {
    let p = ptr as *const __m256i;
    transpose_aos_to_soa(
        _mm256_loadu_si256(p),
        _mm256_loadu_si256(p.add(1)),
        _mm256_loadu_si256(p.add(2)),
        _mm256_loadu_si256(p.add(3)),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_fq4x4_stride4(ptr: *const Fq4) -> Fq4x4 {
    let p = ptr as *const __m256i;
    transpose_aos_to_soa(
        _mm256_loadu_si256(p),
        _mm256_loadu_si256(p.add(4)),
        _mm256_loadu_si256(p.add(8)),
        _mm256_loadu_si256(p.add(12)),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_fq4x4_stride2(ptr: *mut Fq4, v: Fq4x4) {
    let p = ptr as *mut __m256i;
    let [e0, e1, e2, e3] = transpose_soa_to_aos(v);
    _mm256_storeu_si256(p, e0);
    _mm256_storeu_si256(p.add(2), e1);
    _mm256_storeu_si256(p.add(4), e2);
    _mm256_storeu_si256(p.add(6), e3);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_fq4x4(ptr: *mut Fq4, v: Fq4x4) {
    let p = ptr as *mut __m256i;
    let [e0, e1, e2, e3] = transpose_soa_to_aos(v);
    _mm256_storeu_si256(p, e0);
    _mm256_storeu_si256(p.add(1), e1);
    _mm256_storeu_si256(p.add(2), e2);
    _mm256_storeu_si256(p.add(3), e3);
}

/// 4-wide 64x64->128 multiply-accumulate into four 32-bit-radix `u64` limbs (`r0..r3`).
/// `u, v` carry their low 32 bits in each `u64` lane; `uh = u >> 32`, `vh = v >> 32`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_mac_4limb(
    r0: &mut __m256i,
    r1: &mut __m256i,
    r2: &mut __m256i,
    r3: &mut __m256i,
    u: __m256i,
    uh: __m256i,
    v: __m256i,
    vh: __m256i,
    mask32: __m256i,
) {
    let p_ll = _mm256_mul_epu32(u, v);
    let p_lh = _mm256_mul_epu32(u, vh);
    let p_hl = _mm256_mul_epu32(uh, v);
    let p_hh = _mm256_mul_epu32(uh, vh);

    *r0 = _mm256_add_epi64(*r0, _mm256_and_si256(p_ll, mask32));
    let m1 = _mm256_add_epi64(
        _mm256_srli_epi64::<32>(p_ll),
        _mm256_add_epi64(_mm256_and_si256(p_lh, mask32), _mm256_and_si256(p_hl, mask32)),
    );
    *r1 = _mm256_add_epi64(*r1, m1);
    let m2 = _mm256_add_epi64(
        _mm256_and_si256(p_hh, mask32),
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_lh), _mm256_srli_epi64::<32>(p_hl)),
    );
    *r2 = _mm256_add_epi64(*r2, m2);
    *r3 = _mm256_add_epi64(*r3, _mm256_srli_epi64::<32>(p_hh));
}

/// 4-wide 64x64->128 squaring accumulate into four 32-bit-radix `u64` limbs (3 `vpmuludq`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_sqr_4limb(
    r0: &mut __m256i,
    r1: &mut __m256i,
    r2: &mut __m256i,
    r3: &mut __m256i,
    u: __m256i,
    uh: __m256i,
    mask32: __m256i,
) {
    let p_ll = _mm256_mul_epu32(u, u);
    let p_lh = _mm256_mul_epu32(u, uh);
    let p_hh = _mm256_mul_epu32(uh, uh);

    *r0 = _mm256_add_epi64(*r0, _mm256_and_si256(p_ll, mask32));
    let lh_lo = _mm256_and_si256(p_lh, mask32);
    let lh_hi = _mm256_srli_epi64::<32>(p_lh);
    *r1 = _mm256_add_epi64(
        *r1,
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_ll), _mm256_add_epi64(lh_lo, lh_lo)),
    );
    *r2 = _mm256_add_epi64(
        *r2,
        _mm256_add_epi64(_mm256_and_si256(p_hh, mask32), _mm256_add_epi64(lh_hi, lh_hi)),
    );
    *r3 = _mm256_add_epi64(*r3, _mm256_srli_epi64::<32>(p_hh));
}

/// 4-wide 64x64->128 product returning four 32-bit-radix `u64` limbs.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_mul_4limb(
    u: __m256i,
    uh: __m256i,
    v: __m256i,
    vh: __m256i,
    mask32: __m256i,
) -> [__m256i; 4] {
    let p_ll = _mm256_mul_epu32(u, v);
    let p_lh = _mm256_mul_epu32(u, vh);
    let p_hl = _mm256_mul_epu32(uh, v);
    let p_hh = _mm256_mul_epu32(uh, vh);

    let r0 = _mm256_and_si256(p_ll, mask32);
    let r1 = _mm256_add_epi64(
        _mm256_srli_epi64::<32>(p_ll),
        _mm256_add_epi64(_mm256_and_si256(p_lh, mask32), _mm256_and_si256(p_hl, mask32)),
    );
    let r2 = _mm256_add_epi64(
        _mm256_and_si256(p_hh, mask32),
        _mm256_add_epi64(_mm256_srli_epi64::<32>(p_lh), _mm256_srli_epi64::<32>(p_hl)),
    );
    let r3 = _mm256_srli_epi64::<32>(p_hh);
    [r0, r1, r2, r3]
}

/// Reduce 4 lanes of `r0 + r1 * 2^32 + r2 * 2^64 + r3 * 2^96` modulo `P` into canonical `[0, P)`.
/// Valid whenever each limb is `< 2^40` (covers sums of up to 64 products / Karatsuba-9 biased folds).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce4_f4(
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
    c: &Fq4x4Consts,
) -> __m256i {
    // 2^64 ≡ 2^32 + 31 (mod P), 2^96 ≡ 32 * 2^32 + 31 (mod P).
    let s23 = _mm256_add_epi64(r2, r3);
    let t31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(s23), s23);
    let a0 = _mm256_add_epi64(r0, t31);
    let a1 = _mm256_add_epi64(_mm256_add_epi64(r1, r2), _mm256_slli_epi64::<5>(r3));

    let a1 = _mm256_add_epi64(a1, _mm256_srli_epi64::<32>(a0));
    let lo32 = _mm256_and_si256(a0, c.mask32);
    let hi = _mm256_srli_epi64::<32>(a1);

    let h31 = _mm256_sub_epi64(_mm256_slli_epi64::<5>(hi), hi);
    let t0 = _mm256_add_epi64(lo32, h31);
    let t1 = _mm256_add_epi64(
        _mm256_add_epi64(_mm256_and_si256(a1, c.mask32), hi),
        _mm256_srli_epi64::<32>(t0),
    );
    let c2 = _mm256_srli_epi64::<32>(t1);
    let val = _mm256_or_si256(_mm256_and_si256(t0, c.mask32), _mm256_slli_epi64::<32>(t1));
    let c2_mask = _mm256_sub_epi64(_mm256_setzero_si256(), c2);
    let val = _mm256_add_epi64(val, _mm256_and_si256(c2_mask, c.eps));
    let gt = _mm256_cmpgt_epi64(_mm256_xor_si256(val, c.sign), c.pm1_s);
    _mm256_sub_epi64(val, _mm256_and_si256(gt, c.p))
}

/// 4-wide AVX2 `Fq4::square` using the 10-product lazy formula (4 modular reductions total).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_square(p: Fq4x4, c: &Fq4x4Consts) -> Fq4x4 {
    let d0 = add_f4(p[0], p[0], c);
    let d1 = add_f4(p[1], p[1], c);
    let d2 = add_f4(p[2], p[2], c);
    let t2 = mul_eta_f4(p[2], c);
    let t3 = mul_eta_f4(p[3], c);

    let p0h = _mm256_srli_epi64::<32>(p[0]);
    let p1h = _mm256_srli_epi64::<32>(p[1]);
    let p2h = _mm256_srli_epi64::<32>(p[2]);
    let p3h = _mm256_srli_epi64::<32>(p[3]);
    let d0h = _mm256_srli_epi64::<32>(d0);
    let d1h = _mm256_srli_epi64::<32>(d1);
    let d2h = _mm256_srli_epi64::<32>(d2);
    let t2h = _mm256_srli_epi64::<32>(t2);
    let t3h = _mm256_srli_epi64::<32>(t3);

    let z = _mm256_setzero_si256();
    let m = c.mask32;

    // r0 = p0*p0 + d1*t3 + p2*t2
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    avx2_sqr_4limb(&mut a0, &mut a1, &mut a2, &mut a3, p[0], p0h, m);
    avx2_mac_4limb(&mut a0, &mut a1, &mut a2, &mut a3, d1, d1h, t3, t3h, m);
    avx2_mac_4limb(&mut a0, &mut a1, &mut a2, &mut a3, p[2], p2h, t2, t2h, m);
    let r0 = reduce4_f4(a0, a1, a2, a3, c);

    // r1 = d0*p1 + d2*t3
    let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
    avx2_mac_4limb(&mut b0, &mut b1, &mut b2, &mut b3, d0, d0h, p[1], p1h, m);
    avx2_mac_4limb(&mut b0, &mut b1, &mut b2, &mut b3, d2, d2h, t3, t3h, m);
    let r1 = reduce4_f4(b0, b1, b2, b3, c);

    // r2 = d0*p2 + p1*p1 + p3*t3
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    avx2_mac_4limb(&mut c0, &mut c1, &mut c2, &mut c3, d0, d0h, p[2], p2h, m);
    avx2_sqr_4limb(&mut c0, &mut c1, &mut c2, &mut c3, p[1], p1h, m);
    avx2_mac_4limb(&mut c0, &mut c1, &mut c2, &mut c3, p[3], p3h, t3, t3h, m);
    let r2 = reduce4_f4(c0, c1, c2, c3, c);

    // r3 = d0*p3 + d1*p2
    let (mut e0, mut e1, mut e2, mut e3) = (z, z, z, z);
    avx2_mac_4limb(&mut e0, &mut e1, &mut e2, &mut e3, d0, d0h, p[3], p3h, m);
    avx2_mac_4limb(&mut e0, &mut e1, &mut e2, &mut e3, d1, d1h, p[2], p2h, m);
    let r3 = reduce4_f4(e0, e1, e2, e3, c);

    [r0, r1, r2, r3]
}

/// Pre-broadcast Karatsuba-9 operands of a scalar `Fq4` constant `r` for 4-wide AVX2 multiplication.
struct Fq4ConstAvx2 {
    q: [__m256i; 9],
    qh: [__m256i; 9],
}

impl Fq4ConstAvx2 {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new(r: Fq4) -> Self {
        #[inline(always)]
        fn add_lazy(u: u64, t: u64) -> u64 {
            let (s, c) = u.overflowing_add(t);
            if c { s.wrapping_add(EPSILON) } else { s }
        }
        let (q0, q1, q2, q3) = (r.c0.c0.0, r.c1.c0.0, r.c0.c1.0, r.c1.c1.0);
        let q01 = add_lazy(q0, q1);
        let q23 = add_lazy(q2, q3);
        let q02 = add_lazy(q0, q2);
        let q13 = add_lazy(q1, q3);
        let q0123 = add_lazy(add_lazy(q01, q2), q3);
        let vals = [q0, q1, q01, q2, q3, q23, q02, q13, q0123];
        Self {
            q: core::array::from_fn(|k| _mm256_set1_epi64x(vals[k] as i64)),
            qh: core::array::from_fn(|k| _mm256_set1_epi64x((vals[k] >> 32) as i64)),
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_4l(a: [__m256i; 4], b: [__m256i; 4]) -> [__m256i; 4] {
    [
        _mm256_add_epi64(a[0], b[0]),
        _mm256_add_epi64(a[1], b[1]),
        _mm256_add_epi64(a[2], b[2]),
        _mm256_add_epi64(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sub_4l(a: [__m256i; 4], b: [__m256i; 4]) -> [__m256i; 4] {
    [
        _mm256_sub_epi64(a[0], b[0]),
        _mm256_sub_epi64(a[1], b[1]),
        _mm256_sub_epi64(a[2], b[2]),
        _mm256_sub_epi64(a[3], b[3]),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn triple_4l(a: [__m256i; 4]) -> [__m256i; 4] {
    add_4l(add_4l(a, a), a)
}

/// 4-wide AVX2 Karatsuba-9 multiplication of `p` by a pre-broadcast constant `rc`
/// (36 `vpmuludq` + 4 modular reductions total).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_mul_const(p: Fq4x4, rc: &Fq4ConstAvx2, c: &Fq4x4Consts) -> Fq4x4 {
    let p0 = p[0];
    let p1 = p[1];
    let p2 = p[2];
    let p3 = p[3];
    let p01 = add_lazy_f4(p0, p1, c);
    let p23 = add_lazy_f4(p2, p3, c);
    let p02 = add_lazy_f4(p0, p2, c);
    let p13 = add_lazy_f4(p1, p3, c);
    let p0123 = add_lazy_f4(add_lazy_f4(p01, p2, c), p3, c);
    let ps = [p0, p1, p01, p2, p3, p23, p02, p13, p0123];

    let m = c.mask32;
    let mut k = [[_mm256_setzero_si256(); 4]; 9];
    for ch in 0..9 {
        let ph = _mm256_srli_epi64::<32>(ps[ch]);
        k[ch] = avx2_mul_4limb(ps[ch], ph, rc.q[ch], rc.qh[ch], m);
    }

    // 25 * P * (2^64 + 1) ≡ 0 (mod P) in 4-limb form so limb-wise subtraction never underflows.
    let b_even = _mm256_set1_epi64x((25u64 * ((1u64 << 32) - 31)) as i64);
    let b_odd = _mm256_set1_epi64x((25u64 * ((1u64 << 32) - 2)) as i64);
    let bias = [b_even, b_odd, b_even, b_odd];

    let c01 = add_4l(k[0], k[1]);
    let c34 = add_4l(k[3], k[4]);
    let r0 = sub_4l(
        add_4l(add_4l(k[0], triple_4l(add_4l(k[3], k[7]))), bias),
        triple_4l(add_4l(k[1], k[4])),
    );
    let r1 = sub_4l(
        add_4l(add_4l(k[2], triple_4l(k[5])), bias),
        add_4l(c01, triple_4l(c34)),
    );
    let r2 = sub_4l(
        add_4l(add_4l(add_4l(k[1], k[6]), triple_4l(k[4])), bias),
        add_4l(k[0], k[3]),
    );
    let r3 = sub_4l(
        add_4l(add_4l(add_4l(k[8], c01), c34), bias),
        add_4l(add_4l(k[2], k[5]), add_4l(k[6], k[7])),
    );

    [
        reduce4_f4(r0[0], r0[1], r0[2], r0[3], c),
        reduce4_f4(r1[0], r1[1], r1[2], r1[3], c),
        reduce4_f4(r2[0], r2[1], r2[2], r2[3], c),
        reduce4_f4(r3[0], r3[1], r3[2], r3[3], c),
    ]
}

/// Pre-expanded Karatsuba-9 operand (`9` values) for sharing across multiple [`Avx2Fq4ProdAcc`]s.
struct Kara9Vec {
    v: [__m256i; 9],
}

impl Kara9Vec {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new(a: Fq4x4, c: &Fq4x4Consts) -> Self {
        let p0 = a[0];
        let p1 = a[1];
        let p2 = a[2];
        let p3 = a[3];
        let p01 = add_lazy_f4(p0, p1, c);
        let p23 = add_lazy_f4(p2, p3, c);
        let p02 = add_lazy_f4(p0, p2, c);
        let p13 = add_lazy_f4(p1, p3, c);
        let p0123 = add_lazy_f4(add_lazy_f4(p01, p2, c), p3, c);
        Self { v: [p0, p1, p01, p2, p3, p23, p02, p13, p0123] }
    }
}

/// 4-wide AVX2 Karatsuba-9 product accumulator (`sum_i a_i * b_i` in `F_{q^4}`).
///
/// Each channel accumulates 4 parallel 32-bit-radix products in `[u64; 4]` limbs (`a0..a3`),
/// exact for over `10^9` batches without flushing; reduced once at segment end.
#[repr(C, align(32))]
struct Avx2Fq4ProdAcc {
    a0: [[u64; 4]; 9],
    a1: [[u64; 4]; 9],
    a2: [[u64; 4]; 9],
    a3: [[u64; 4]; 9],
}

impl Avx2Fq4ProdAcc {
    #[inline]
    fn new() -> Self {
        Self {
            a0: [[0u64; 4]; 9],
            a1: [[0u64; 4]; 9],
            a2: [[0u64; 4]; 9],
            a3: [[0u64; 4]; 9],
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_ch(
        &mut self,
        ch: usize,
        u: __m256i,
        uh: __m256i,
        v: __m256i,
        mask32: __m256i,
    ) {
        let mut r0 = _mm256_load_si256(self.a0[ch].as_ptr() as *const __m256i);
        let mut r1 = _mm256_load_si256(self.a1[ch].as_ptr() as *const __m256i);
        let mut r2 = _mm256_load_si256(self.a2[ch].as_ptr() as *const __m256i);
        let mut r3 = _mm256_load_si256(self.a3[ch].as_ptr() as *const __m256i);
        let vh = _mm256_srli_epi64::<32>(v);
        avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, u, uh, v, vh, mask32);
        _mm256_store_si256(self.a0[ch].as_mut_ptr() as *mut __m256i, r0);
        _mm256_store_si256(self.a1[ch].as_mut_ptr() as *mut __m256i, r1);
        _mm256_store_si256(self.a2[ch].as_mut_ptr() as *mut __m256i, r2);
        _mm256_store_si256(self.a3[ch].as_mut_ptr() as *mut __m256i, r3);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4(&mut self, a: Fq4x4, b: Fq4x4, c: &Fq4x4Consts) {
        let pa = Kara9Vec::new(a, c);
        let pb = Kara9Vec::new(b, c);
        let m = c.mask32;
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            self.mac4_ch(ch, u, uh, pb.v[ch], m);
        }
    }

    /// Accumulate `acc0 += a * b0` and `acc1 += a * b1`, sharing the Karatsuba expansion of `a`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_pair(
        acc0: &mut Self,
        acc1: &mut Self,
        a: Fq4x4,
        b0: Fq4x4,
        b1: Fq4x4,
        c: &Fq4x4Consts,
    ) {
        let pa = Kara9Vec::new(a, c);
        let pb0 = Kara9Vec::new(b0, c);
        let pb1 = Kara9Vec::new(b1, c);
        let m = c.mask32;
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            acc0.mac4_ch(ch, u, uh, pb0.v[ch], m);
            acc1.mac4_ch(ch, u, uh, pb1.v[ch], m);
        }
    }

    /// Accumulate `acc0 += a * b0`, `acc1 += a * b1`, and `acc2 += a * b2`, sharing `a`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_triple(
        acc0: &mut Self,
        acc1: &mut Self,
        acc2: &mut Self,
        a: Fq4x4,
        b0: Fq4x4,
        b1: Fq4x4,
        b2: Fq4x4,
        c: &Fq4x4Consts,
    ) {
        let pa = Kara9Vec::new(a, c);
        let pb0 = Kara9Vec::new(b0, c);
        let pb1 = Kara9Vec::new(b1, c);
        let pb2 = Kara9Vec::new(b2, c);
        let m = c.mask32;
        for ch in 0..9 {
            let u = pa.v[ch];
            let uh = _mm256_srli_epi64::<32>(u);
            acc0.mac4_ch(ch, u, uh, pb0.v[ch], m);
            acc1.mac4_ch(ch, u, uh, pb1.v[ch], m);
            acc2.mac4_ch(ch, u, uh, pb2.v[ch], m);
        }
    }

    #[inline]
    fn reduce(self) -> Fq4 {
        let mut c = [F::ZERO; 9];
        for ch in 0..9 {
            let mut s0 = 0u128;
            let mut s1 = 0u128;
            let mut s2 = 0u128;
            let mut s3 = 0u128;
            for lane in 0..4 {
                s0 += self.a0[ch][lane] as u128;
                s1 += self.a1[ch][lane] as u128;
                s2 += self.a2[ch][lane] as u128;
                s3 += self.a3[ch][lane] as u128;
            }
            let total = s0 + (s1 << 32) + s2 * (EPSILON as u128) + s3 * K96;
            c[ch] = F(reduce128_pub(total));
        }
        let d1 = c[2].sub(c[0]).sub(c[1]);
        let d5 = c[5].sub(c[3]).sub(c[4]);
        let d2 = c[1].add(c[6]).sub(c[0]).sub(c[3]);
        let d4 = c[3].add(c[7]).sub(c[1]).sub(c[4]);
        let d3 = c[8].sub(c[6]).sub(c[7]).sub(d1).sub(d5);
        let r0 = c[0].add(d4.mul_eta());
        let r1 = d1.add(d5.mul_eta());
        let r2 = d2.add(c[4].mul_eta());
        let r3 = d3;
        Fq4::from_base_coeffs(r0, r2, r1, r3)
    }
}

/// AVX2 4-wide SoA Round-5 segment evaluator: branchless YMM nibble buckets for `L0/L1` plus
/// 4-wide `vpmuludq` `fq4x4_square` and `Avx2Fq4ProdAcc` for `Q0/Q1/D2`.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    l0r: &[Fq4; 256],
    l1r: &[Fq4; 256],
    l2r: &[Fq4; 256],
    l3r: &[Fq4; 256],
    nib5: &[[Fq4; 16]; 8],
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0 = [[YmmBucket::ZERO; 16]; 8];
    let mut br1 = [[YmmBucket::ZERO; 16]; 8];
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_q1 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let zero = _mm256_setzero_si256();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();

    let mut j = j_start;
    while j + 4 <= seg_end {
        let lo_base = j & mask;
        let mut r_b0 = [zero; 4];
        let mut r_b1 = [zero; 4];
        for lane in 0..4 {
            let w = *plane.get_unchecked(j + lane);
            if w != 0 {
                let u0 = w as u32;
                let u1 = (w >> 32) as u32;
                let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_base + lane), c.mask32);
                if u0 != 0 {
                    let mut t = u0;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        ymm_add_bucket(br0[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                    }
                    r_b0[lane] = decode_u32_avx2_raw(
                        u0, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                    );
                }
                if u1 != 0 {
                    let mut t = u1;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        ymm_add_bucket(br1[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                    }
                    r_b1[lane] = decode_u32_avx2_raw(
                        u1, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                    );
                }
            }
        }
        let b0 = transpose_aos_to_soa(r_b0[0], r_b0[1], r_b0[2], r_b0[3]);
        let b1 = transpose_aos_to_soa(r_b1[0], r_b1[1], r_b1[2], r_b1[3]);
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let b1_sq = fq4x4_square(b1, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let q1_t = fq4x4_sub(b1_sq, b1, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        Avx2Fq4ProdAcc::mac4_triple(&mut acc_q0, &mut acc_q1, &mut acc_d2, et, q0_t, q1_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let (vr_lo, vr_hi) = ymm_from_fq4(rho_ptr.add(lo_idx), c.mask32);
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    ymm_add_bucket(br0[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                }
                ymm_to_fq4(decode_u32_avx2_raw(
                    u0, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                ))
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u1;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    ymm_add_bucket(br1[k].as_mut_ptr().add(n), vr_lo, vr_hi);
                }
                ymm_to_fq4(decode_u32_avx2_raw(
                    u1, l0r, l1r, l2r, l3r, c.mask32, c.eps, c.p, c.sign, c.pm1_s,
                ))
            };
            if u0 != 0 && u0 != u32::MAX {
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if u1 != 0 && u1 != u32::MAX {
                tail_q1.mac(et_l, b1.square().sub(b1));
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    let mut seg_l0 = P::default();
    let mut seg_l1 = P::default();
    for k in 0..8 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[k][n]) {
                seg_l0.mac(nib5[k][n], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&br1[k][n]) {
                seg_l1.mac(nib5[k][n], v);
            }
        }
    }
    (
        seg_l0.reduce(),
        seg_l1.reduce(),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_q1.reduce().add(tail_q1.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX2 4-wide SoA Round-6 switchover segment evaluator: decodes `src` words into `dst_sl` and
/// accumulates `(seg_l0, seg_l1, seg_q0, seg_q1, seg_d2)` 4 pairs at a time.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r6_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    src: &[u64],
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    lut6: &[[Fq4; 256]; 8],
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = Avx2Fq4ProdAcc::new();
    let mut acc_l1 = Avx2Fq4ProdAcc::new();
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_q1 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_l1 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut __m256i;

    let mut j = j_start;
    while j + 4 <= seg_end && 2 * (j - j_lo) + 8 <= sl_len {
        let off = j - j_lo;
        let i0 = 2 * j;
        let dst_base = dst_ptr.add(2 * off);
        let w0 = decode_word_avx2_raw(*src.get_unchecked(i0), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w1 = decode_word_avx2_raw(*src.get_unchecked(i0 + 1), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w2 = decode_word_avx2_raw(*src.get_unchecked(i0 + 2), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w3 = decode_word_avx2_raw(*src.get_unchecked(i0 + 3), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w4 = decode_word_avx2_raw(*src.get_unchecked(i0 + 4), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w5 = decode_word_avx2_raw(*src.get_unchecked(i0 + 5), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w6 = decode_word_avx2_raw(*src.get_unchecked(i0 + 6), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);
        let w7 = decode_word_avx2_raw(*src.get_unchecked(i0 + 7), lut6, c.mask32, c.eps, c.p, c.sign, c.pm1_s);

        _mm256_storeu_si256(dst_base, w0);
        _mm256_storeu_si256(dst_base.add(1), w1);
        _mm256_storeu_si256(dst_base.add(2), w2);
        _mm256_storeu_si256(dst_base.add(3), w3);
        _mm256_storeu_si256(dst_base.add(4), w4);
        _mm256_storeu_si256(dst_base.add(5), w5);
        _mm256_storeu_si256(dst_base.add(6), w6);
        _mm256_storeu_si256(dst_base.add(7), w7);

        let b0 = transpose_aos_to_soa(w0, w2, w4, w6);
        let b1 = transpose_aos_to_soa(w1, w3, w5, w7);

        let lo_base = j & mask;
        let er = load_fq4x4(rho_ptr.add(lo_base));
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let b1_sq = fq4x4_square(b1, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let q1_t = fq4x4_sub(b1_sq, b1, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        Avx2Fq4ProdAcc::mac4_pair(&mut acc_l0, &mut acc_l1, er, b0, b1, &c);
        Avx2Fq4ProdAcc::mac4_triple(&mut acc_q0, &mut acc_q1, &mut acc_d2, et, q0_t, q1_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let off = j - j_lo;
        let i0 = 2 * j;
        let b0 = ymm_to_fq4(decode_word_avx2_raw(
            *src.get_unchecked(i0),
            lut6,
            c.mask32,
            c.eps,
            c.p,
            c.sign,
            c.pm1_s,
        ));
        dst_sl[2 * off].write(b0);
        let b1 = if 2 * off + 1 < sl_len {
            let v = ymm_to_fq4(decode_word_avx2_raw(
                *src.get_unchecked(i0 + 1),
                lut6,
                c.mask32,
                c.eps,
                c.p,
                c.sign,
                c.pm1_s,
            ));
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };
        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if !b1.is_zero() {
                tail_l1.mac(er_l, b1);
                tail_q1.mac(et_l, b1.square().sub(b1));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_l1.reduce().add(tail_l1.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_q1.reduce().add(tail_q1.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// AVX2 4-wide SoA dense Round-7+ segment evaluator: folds `src` into `dst_sl` and evaluates
/// `(seg_l0, seg_l1, seg_q0, seg_q1, seg_d2)` 4 pairs (`16` source elements) at a time.
#[target_feature(enable = "avx2,bmi2,adx")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r7_seg_avx2_soa<P: ExtProdAcc<Fq4>>(
    src: &[Fq4],
    active_len: usize,
    r: Fq4,
    one_minus_r: Fq4,
    dst_sl: &mut [core::mem::MaybeUninit<Fq4>],
    j_lo: usize,
    j_start: usize,
    seg_end: usize,
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let sl_len = dst_sl.len();
    let mut acc_l0 = Avx2Fq4ProdAcc::new();
    let mut acc_l1 = Avx2Fq4ProdAcc::new();
    let mut acc_q0 = Avx2Fq4ProdAcc::new();
    let mut acc_q1 = Avx2Fq4ProdAcc::new();
    let mut acc_d2 = Avx2Fq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_l1 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r);
    let src_ptr = src.as_ptr();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let mut j = j_start;
    while j + 4 <= seg_end && 2 * (j - j_lo) + 8 <= sl_len && 4 * j + 16 <= active_len {
        let off = j - j_lo;
        let s0 = 4 * j;
        // Load 16 source elements directly into (ev0, od0) for b0 and (ev1, od1) for b1.
        let ev0 = load_fq4x4_stride4(src_ptr.add(s0));
        let od0 = load_fq4x4_stride4(src_ptr.add(s0 + 1));
        let d0 = fq4x4_sub(od0, ev0, &c);
        let b0 = fq4x4_add(ev0, fq4x4_mul_const(d0, &r_const, &c), &c);

        let ev1 = load_fq4x4_stride4(src_ptr.add(s0 + 2));
        let od1 = load_fq4x4_stride4(src_ptr.add(s0 + 3));
        let d1 = fq4x4_sub(od1, ev1, &c);
        let b1 = fq4x4_add(ev1, fq4x4_mul_const(d1, &r_const, &c), &c);

        let dst_base = dst_ptr.add(2 * off);
        store_fq4x4_stride2(dst_base, b0);
        store_fq4x4_stride2(dst_base.add(1), b1);

        let lo_base = j & mask;
        let er = load_fq4x4(rho_ptr.add(lo_base));
        let et = load_fq4x4(tau_ptr.add(lo_base));

        let b0_sq = fq4x4_square(b0, &c);
        let b1_sq = fq4x4_square(b1, &c);
        let q0_t = fq4x4_sub(b0_sq, b0, &c);
        let q1_t = fq4x4_sub(b1_sq, b1, &c);
        let diff = fq4x4_sub(b1, b0, &c);
        let d_sq = fq4x4_square(diff, &c);

        Avx2Fq4ProdAcc::mac4_pair(&mut acc_l0, &mut acc_l1, er, b0, b1, &c);
        Avx2Fq4ProdAcc::mac4_triple(&mut acc_q0, &mut acc_q1, &mut acc_d2, et, q0_t, q1_t, d_sq, &c);
        j += 4;
    }

    while j < seg_end {
        let off = j - j_lo;
        let p0 = 2 * j;
        let s0 = 2 * p0;
        let a0 = *src_ptr.add(s0);
        let b0 = if s0 + 1 < active_len {
            a0.add(r.mul((*src_ptr.add(s0 + 1)).sub(a0)))
        } else {
            a0.mul(one_minus_r)
        };
        dst_sl[2 * off].write(b0);

        let b1 = if 2 * off + 1 < sl_len {
            let s1 = s0 + 2;
            let a1 = *src_ptr.add(s1);
            let v = if s1 + 1 < active_len {
                a1.add(r.mul((*src_ptr.add(s1 + 1)).sub(a1)))
            } else {
                a1.mul(one_minus_r)
            };
            dst_sl[2 * off + 1].write(v);
            v
        } else {
            Fq4::ZERO
        };

        if !(b0.is_zero() && b1.is_zero()) {
            let lo_idx = j & mask;
            let er_l = *rho_ptr.add(lo_idx);
            let et_l = *tau_ptr.add(lo_idx);
            if !b0.is_zero() {
                tail_l0.mac(er_l, b0);
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if !b1.is_zero() {
                tail_l1.mac(er_l, b1);
                tail_q1.mac(et_l, b1.square().sub(b1));
            }
            let d = b1.sub(b0);
            if !d.is_zero() {
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    (
        acc_l0.reduce().add(tail_l0.reduce()),
        acc_l1.reduce().add(tail_l1.reduce()),
        acc_q0.reduce().add(tail_q0.reduce()),
        acc_q1.reduce().add(tail_q1.reduce()),
        acc_d2.reduce().add(tail_d2.reduce()),
    )
}

/// Reduce two 256-bit accumulators holding interleaved 32-bit halves
/// `[c0_lo, c0_hi, c1_lo, c1_hi]` and `[c2_lo, c2_hi, c3_lo, c3_hi]` into a canonical `Fq4`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_fq4_ymm2_avx2(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut a = [0u64; 4];
    let mut b = [0u64; 4];
    _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((a[0] as u128) + ((a[1] as u128) << 32)));
    let c1 = F(reduce128_pub((a[2] as u128) + ((a[3] as u128) << 32)));
    let c2 = F(reduce128_pub((b[0] as u128) + ((b[1] as u128) << 32)));
    let c3 = F(reduce128_pub((b[2] as u128) + ((b[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Load 4 strided `Fq4` elements (`ptr[k * stride]` for `k in 0..4`) into SoA power basis.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_fq4x4_strided(ptr: *const Fq4, stride: usize) -> Fq4x4 {
    transpose_aos_to_soa(
        _mm256_loadu_si256(ptr as *const __m256i),
        _mm256_loadu_si256(ptr.add(stride) as *const __m256i),
        _mm256_loadu_si256(ptr.add(2 * stride) as *const __m256i),
        _mm256_loadu_si256(ptr.add(3 * stride) as *const __m256i),
    )
}

/// Exact `u8` dot product against pre-expanded 32-bit-split `Fq4` weights (`[u64; 8]` per element),
/// avoiding per-element `vpmovzxdq` zero-extension inside hot AVX2 streaming loops.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_preexp_avx2(eq_exp: &[[u64; 8]], bytes: &[u8]) -> Fq4 {
    let n = eq_exp.len().min(bytes.len());
    debug_assert!(n <= (1 << 23));
    let ep = eq_exp.as_ptr() as *const __m256i;
    let bp = bytes.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let a_lo = _mm256_loadu_si256(ep.add(2 * s));
        let a_hi = _mm256_loadu_si256(ep.add(2 * s + 1));
        let b_lo = _mm256_loadu_si256(ep.add(2 * s + 2));
        let b_hi = _mm256_loadu_si256(ep.add(2 * s + 3));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        let c1 = _mm256_set1_epi64x(*bp.add(s + 1) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, c1));
        s += 2;
    }
    if s < n {
        let a_lo = _mm256_loadu_si256(ep.add(2 * s));
        let a_hi = _mm256_loadu_si256(ep.add(2 * s + 1));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
    }
    reduce_fq4_ymm2_avx2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

/// 4-wide AVX2 box-blur streaming run accumulator over a constant-`split.hi` run of
/// `run` pair-blocks (`bconv[lo0 + t * 2 * span]` paired with 1, 2, or 3 `g_ring` rows).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_avx2(
    bconv: &[Fq4],
    lo0: usize,
    span: usize,
    ga: &[Fq4],
    gb: Option<&[Fq4]>,
    gc: Option<&[Fq4]>,
    h_base: usize,
    run: usize,
) -> [Fq4; 3] {
    let pair_span = span << 1;
    let c = Fq4x4Consts::new();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let bptr = bconv.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 4 <= run {
        let lo = lo0 + t * pair_span;
        let r0 = load_fq4x4_strided(bptr.add(lo), pair_span);
        let r1 = load_fq4x4_strided(bptr.add(lo + span), pair_span);
        let r2 = fq4x4_sub(fq4x4_add(r1, r1, &c), r0, &c);

        let h = h_base + 2 * t;
        let mut g0 = load_fq4x4_strided(gap.add(h), 2);
        let mut g1 = load_fq4x4_strided(gap.add(h + 1), 2);
        if let Some(p) = gbp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }
        if let Some(p) = gcp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);

        acc0.mac4(r0, g0, &c);
        acc1.mac4(r1, g1, &c);
        acc2.mac4(r2, g2, &c);
        t += 4;
    }

    while t < run {
        let lo = lo0 + t * pair_span;
        let r0 = *bptr.add(lo);
        let r1 = *bptr.add(lo + span);
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = *gap.add(h);
        let mut g1 = *gap.add(h + 1);
        if let Some(p) = gbp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        if let Some(p) = gcp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        let g2 = g1.add(g1).sub(g0);
        tail0.mac(r0, g0);
        tail1.mac(r1, g1);
        tail2.mac(r2, g2);
        t += 1;
    }

    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// 4-wide AVX2 interior run kernel for switchover round `b = 5` (or general `eval_pairs`):
/// evaluates `f0, f1` via Karatsuba-9 `fq4x4_mul_const`, optionally writes `(out0, out1)`,
/// evaluates `g0, g1` with pre-expanded `eq_r`, and accumulates `[e0, e1, e2]` in `Avx2Fq4ProdAcc`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_avx2(
    bconv: &[Fq4],
    hi_vals: &[Fq4],
    lo_starts: &[usize],
    span: usize,
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    mut out0: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    mut out1: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    vec_pairs: usize,
) -> [Fq4; 3] {
    let n_rows = hi_vals.len();
    debug_assert!((1..=3).contains(&n_rows));
    debug_assert_eq!(lo_starts.len(), n_rows);
    debug_assert_eq!(vec_pairs % 4, 0);

    let pair_span = span << 1;
    let c = Fq4x4Consts::new();
    let c_hi = [
        Fq4ConstAvx2::new(hi_vals[0]),
        Fq4ConstAvx2::new(hi_vals[1.min(n_rows - 1)]),
        Fq4ConstAvx2::new(hi_vals[2.min(n_rows - 1)]),
    ];

    let bptr = bconv.as_ptr();
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();

    let mut t = 0usize;
    while t < vec_pairs {
        let lo0 = lo_starts[0] + t * pair_span;
        let mut f0 = fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo0), pair_span), &c_hi[0], &c);
        let mut f1 =
            fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo0 + span), pair_span), &c_hi[0], &c);
        for row_i in 1..n_rows {
            let lo = lo_starts[row_i] + t * pair_span;
            let p0 =
                fq4x4_mul_const(load_fq4x4_strided(bptr.add(lo), pair_span), &c_hi[row_i], &c);
            let p1 = fq4x4_mul_const(
                load_fq4x4_strided(bptr.add(lo + span), pair_span),
                &c_hi[row_i],
                &c,
            );
            f0 = fq4x4_add(f0, p0, &c);
            f1 = fq4x4_add(f1, p1, &c);
        }

        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
            store_fq4x4((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
            store_fq4x4((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
        }

        let mut g0_arr = [Fq4::ZERO; 4];
        let mut g1_arr = [Fq4::ZERO; 4];
        for lane in 0..4 {
            let base = (t + lane) * pair_span;
            g0_arr[lane] = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base..base + span]);
            g1_arr[lane] = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base + span..base + pair_span]);
        }
        let g0 = load_fq4x4(g0_arr.as_ptr());
        let g1 = load_fq4x4(g1_arr.as_ptr());
        let f2 = fq4x4_sub(fq4x4_add(f1, f1, &c), f0, &c);
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);

        acc0.mac4(f0, g0, &c);
        acc1.mac4(f1, g1, &c);
        acc2.mac4(f2, g2, &c);
        t += 4;
    }

    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Exact AVX2 Round-0 box-blur pair-dot over `npairs` column-sum pairs `(col[2t], col[2t+1])`
/// using precomputed canonical `blur_sum[t] = blur_lo[2t] + blur_lo[2t+1]` (`6` `vpmuludq` per
/// pair = 2x fewer than `dot_u16x3_avx2`, working set `<= 384 KiB` in L2).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_r0_blur_pairs_avx2(
    blur_lo: &[Fq4],
    blur_sum: &[Fq4],
    col: &[u16],
) -> [Fq4; 3] {
    let npairs = (blur_lo.len() / 2).min(blur_sum.len()).min(col.len() / 2);
    if npairs > (1 << 16) {
        let mid_p = npairs / 2;
        let mid = 2 * mid_p;
        let a = sc1_r0_blur_pairs_avx2(&blur_lo[..mid], &blur_sum[..mid_p], &col[..mid]);
        let b = sc1_r0_blur_pairs_avx2(
            &blur_lo[mid..2 * npairs],
            &blur_sum[mid_p..npairs],
            &col[mid..2 * npairs],
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }
    let bp = blur_lo.as_ptr() as *const __m128i;
    let sp = blur_sum.as_ptr() as *const __m128i;
    let cp = col.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut ls, mut hs) = (z, z, z, z, z, z);
    for t in 0..npairs {
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vc0 = _mm256_set1_epi64x(c0);
        let vc1 = _mm256_set1_epi64x(c1);
        let vcs = _mm256_set1_epi64x(c0 + c1);

        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 1)));
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, vc0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, vc0));

        let b_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 2)));
        let b_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(bp.add(4 * t + 3)));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, vc1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, vc1));

        let s_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(sp.add(2 * t)));
        let s_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(sp.add(2 * t + 1)));
        ls = _mm256_add_epi64(ls, _mm256_mul_epu32(s_lo, vcs));
        hs = _mm256_add_epi64(hs, _mm256_mul_epu32(s_hi, vcs));
    }
    [
        reduce_fq4_ymm2_avx2(l0, h0),
        reduce_fq4_ymm2_avx2(l1, h1),
        reduce_fq4_ymm2_avx2(ls, hs),
    ]
}

/// Exact AVX2 biased 3-MAC pair-block dot product over phase-packed contiguous triples
/// `[w0_a, w0_b, w2]` and pre-summed `u16` column sums `col` (`0 <= col[idx] <= 765`):
/// `[sum w0_a * x, sum w0_b * y, sum w2 * (2 * y + 765 - x)]`.
///
/// Uses 6 YMM accumulators (`l0, h0, l1, h1, l2, h2`) with 2x unrolling (no register spills) and
/// 6 `vpmuludq` + 6 `vpaddq` per element (25% fewer MACs than 4-MAC `dot_u8x3_pair_blocks`).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_dot_pair_blocks_packed3_avx2(
    col: &[u16],
    triples: &[Fq4],
    span: usize,
) -> [Fq4; 3] {
    debug_assert!(span >= 2 && span.is_power_of_two());
    let pair_span = span << 1;
    let run = (col.len() / pair_span).min(triples.len() / (3 * span));
    if run == 0 {
        return [Fq4::ZERO; 3];
    }
    let max_run = (1usize << 16) / span;
    if run > max_run {
        let mid = run / 2;
        let a = sc1_dot_pair_blocks_packed3_avx2(
            &col[..mid * pair_span],
            &triples[..mid * 3 * span],
            span,
        );
        let b = sc1_dot_pair_blocks_packed3_avx2(
            &col[mid * pair_span..run * pair_span],
            &triples[mid * 3 * span..run * 3 * span],
            span,
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }

    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut l2, mut h2) = (z, z, z, z, z, z);
    let mut cp = col.as_ptr();
    let mut tp = triples.as_ptr() as *const __m128i;

    if span == 2 {
        for _ in 0..run {
            let x0 = *cp as i64;
            let x1 = *cp.add(1) as i64;
            let y0 = *cp.add(2) as i64;
            let y1 = *cp.add(3) as i64;

            let vx0 = _mm256_set1_epi64x(x0);
            let vy0 = _mm256_set1_epi64x(y0);
            let vz0 = _mm256_set1_epi64x(2 * y0 + 765 - x0);
            l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp)), vx0));
            h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(1))), vx0));
            l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(2))), vy0));
            h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(3))), vy0));
            l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(4))), vz0));
            h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(5))), vz0));

            let vx1 = _mm256_set1_epi64x(x1);
            let vy1 = _mm256_set1_epi64x(y1);
            let vz1 = _mm256_set1_epi64x(2 * y1 + 765 - x1);
            l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(6))), vx1));
            h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(7))), vx1));
            l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(8))), vy1));
            h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(9))), vy1));
            l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(10))), vz1));
            h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(11))), vz1));

            cp = cp.add(4);
            tp = tp.add(12);
        }
    } else {
        for _ in 0..run {
            let yp = cp.add(span);
            let mut i = 0usize;
            while i < span {
                let x0 = *cp.add(i) as i64;
                let y0 = *yp.add(i) as i64;
                let vx0 = _mm256_set1_epi64x(x0);
                let vy0 = _mm256_set1_epi64x(y0);
                let vz0 = _mm256_set1_epi64x(2 * y0 + 765 - x0);
                l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp)), vx0));
                h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(1))), vx0));
                l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(2))), vy0));
                h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(3))), vy0));
                l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(4))), vz0));
                h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(5))), vz0));

                let x1 = *cp.add(i + 1) as i64;
                let y1 = *yp.add(i + 1) as i64;
                let vx1 = _mm256_set1_epi64x(x1);
                let vy1 = _mm256_set1_epi64x(y1);
                let vz1 = _mm256_set1_epi64x(2 * y1 + 765 - x1);
                l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(6))), vx1));
                h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(7))), vx1));
                l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(8))), vy1));
                h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(9))), vy1));
                l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(10))), vz1));
                h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(_mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(11))), vz1));

                tp = tp.add(12);
                i += 2;
            }
            cp = cp.add(pair_span);
        }
    }

    [
        reduce_fq4_ymm2_avx2(l0, h0),
        reduce_fq4_ymm2_avx2(l1, h1),
        reduce_fq4_ymm2_avx2(l2, h2),
    ]
}

/// Fast AVX2 biased 3-MAC pair-block dot product over phase-packed contiguous triples
/// `[w0_a, w0_b, w2]` and pre-summed `u16` column sums `col`:
/// - Replaces `6× vpmovzxdq` + `6× 128-bit load` per element with `3× 256-bit load` +
///   `3× vpsrlq` (runs on Zen 3 FP2 with zero contention against FP0/FP1 `vpmuludq`).
/// - Computes `z = 2 * y + 765 - x` in XMM and broadcasts via `vpbroadcastd` with zero
///   GPR-to-FP `vmovq` transfers, with specialized unrolled bodies for `span == 2, 4, 8`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_dot_pair_blocks_packed3_v2_avx2(
    col: &[u16],
    triples: &[Fq4],
    span: usize,
) -> [Fq4; 3] {
    assert!((2..=(1 << 16)).contains(&span) && span.is_power_of_two());
    let pair_span = span << 1;
    let run = (col.len() / pair_span).min(triples.len() / (3 * span));
    if run == 0 {
        return [Fq4::ZERO; 3];
    }
    let max_run = (1usize << 16) / span;
    if run > max_run {
        let mid = run / 2;
        let a = sc1_dot_pair_blocks_packed3_v2_avx2(
            &col[..mid * pair_span],
            &triples[..mid * 3 * span],
            span,
        );
        let b = sc1_dot_pair_blocks_packed3_v2_avx2(
            &col[mid * pair_span..run * pair_span],
            &triples[mid * 3 * span..run * 3 * span],
            span,
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }

    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut l2, mut h2) = (z, z, z, z, z, z);
    let v765 = _mm_set1_epi32(765);
    let mut cp = col.as_ptr();
    let mut tp = triples.as_ptr() as *const __m256i;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac1_lohi(
        l0: &mut __m256i,
        h0: &mut __m256i,
        l1: &mut __m256i,
        h1: &mut __m256i,
        l2: &mut __m256i,
        h2: &mut __m256i,
        vx_xmm: __m128i,
        vy_xmm: __m128i,
        vz_xmm: __m128i,
        tp: *const __m256i,
    ) {
        let vx = _mm256_broadcastd_epi32(vx_xmm);
        let w0 = _mm256_loadu_si256(tp);
        *l0 = _mm256_add_epi64(*l0, _mm256_mul_epu32(w0, vx));
        *h0 = _mm256_add_epi64(*h0, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w0), vx));

        let vy = _mm256_broadcastd_epi32(vy_xmm);
        let w1 = _mm256_loadu_si256(tp.add(1));
        *l1 = _mm256_add_epi64(*l1, _mm256_mul_epu32(w1, vy));
        *h1 = _mm256_add_epi64(*h1, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w1), vy));

        let vz = _mm256_broadcastd_epi32(vz_xmm);
        let w2 = _mm256_loadu_si256(tp.add(2));
        *l2 = _mm256_add_epi64(*l2, _mm256_mul_epu32(w2, vz));
        *h2 = _mm256_add_epi64(*h2, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w2), vz));
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mac4_lohi(
        l0: &mut __m256i,
        h0: &mut __m256i,
        l1: &mut __m256i,
        h1: &mut __m256i,
        l2: &mut __m256i,
        h2: &mut __m256i,
        vx4: __m128i,
        vy4: __m128i,
        v765: __m128i,
        tp: *const __m256i,
    ) {
        let vz4 = _mm_sub_epi32(_mm_add_epi32(_mm_slli_epi32::<1>(vy4), v765), vx4);
        mac1_lohi(l0, h0, l1, h1, l2, h2, vx4, vy4, vz4, tp);
        mac1_lohi(
            l0,
            h0,
            l1,
            h1,
            l2,
            h2,
            _mm_srli_si128::<4>(vx4),
            _mm_srli_si128::<4>(vy4),
            _mm_srli_si128::<4>(vz4),
            tp.add(3),
        );
        mac1_lohi(
            l0,
            h0,
            l1,
            h1,
            l2,
            h2,
            _mm_srli_si128::<8>(vx4),
            _mm_srli_si128::<8>(vy4),
            _mm_srli_si128::<8>(vz4),
            tp.add(6),
        );
        mac1_lohi(
            l0,
            h0,
            l1,
            h1,
            l2,
            h2,
            _mm_srli_si128::<12>(vx4),
            _mm_srli_si128::<12>(vy4),
            _mm_srli_si128::<12>(vz4),
            tp.add(9),
        );
    }

    match span {
        2 => {
            let mut k = 0usize;
            while k + 2 <= run {
                let raw = _mm_loadu_si128(cp as *const __m128i);
                let xy0 = _mm_cvtepu16_epi32(raw);
                let yy0 = _mm_shuffle_epi32::<0xEE>(xy0);
                let zz0 = _mm_sub_epi32(_mm_add_epi32(_mm_slli_epi32::<1>(yy0), v765), xy0);
                mac1_lohi(&mut l0, &mut h0, &mut l1, &mut h1, &mut l2, &mut h2, xy0, yy0, zz0, tp);
                mac1_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    _mm_srli_si128::<4>(xy0),
                    _mm_srli_si128::<4>(yy0),
                    _mm_srli_si128::<4>(zz0),
                    tp.add(3),
                );

                let xy1 = _mm_cvtepu16_epi32(_mm_srli_si128::<8>(raw));
                let yy1 = _mm_shuffle_epi32::<0xEE>(xy1);
                let zz1 = _mm_sub_epi32(_mm_add_epi32(_mm_slli_epi32::<1>(yy1), v765), xy1);
                mac1_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    xy1,
                    yy1,
                    zz1,
                    tp.add(6),
                );
                mac1_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    _mm_srli_si128::<4>(xy1),
                    _mm_srli_si128::<4>(yy1),
                    _mm_srli_si128::<4>(zz1),
                    tp.add(9),
                );
                cp = cp.add(8);
                tp = tp.add(12);
                k += 2;
            }
            if k < run {
                let xy = _mm_cvtepu16_epi32(_mm_loadl_epi64(cp as *const __m128i));
                let yy = _mm_shuffle_epi32::<0xEE>(xy);
                let zz = _mm_sub_epi32(_mm_add_epi32(_mm_slli_epi32::<1>(yy), v765), xy);
                mac1_lohi(&mut l0, &mut h0, &mut l1, &mut h1, &mut l2, &mut h2, xy, yy, zz, tp);
                mac1_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    _mm_srli_si128::<4>(xy),
                    _mm_srli_si128::<4>(yy),
                    _mm_srli_si128::<4>(zz),
                    tp.add(3),
                );
            }
        }
        4 => {
            for _ in 0..run {
                let raw = _mm_loadu_si128(cp as *const __m128i);
                let vx4 = _mm_cvtepu16_epi32(raw);
                let vy4 = _mm_cvtepu16_epi32(_mm_srli_si128::<8>(raw));
                mac4_lohi(
                    &mut l0, &mut h0, &mut l1, &mut h1, &mut l2, &mut h2, vx4, vy4, v765, tp,
                );
                cp = cp.add(8);
                tp = tp.add(12);
            }
        }
        8 => {
            for _ in 0..run {
                let raw_x = _mm_loadu_si128(cp as *const __m128i);
                let raw_y = _mm_loadu_si128(cp.add(8) as *const __m128i);
                mac4_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    _mm_cvtepu16_epi32(raw_x),
                    _mm_cvtepu16_epi32(raw_y),
                    v765,
                    tp,
                );
                mac4_lohi(
                    &mut l0,
                    &mut h0,
                    &mut l1,
                    &mut h1,
                    &mut l2,
                    &mut h2,
                    _mm_cvtepu16_epi32(_mm_srli_si128::<8>(raw_x)),
                    _mm_cvtepu16_epi32(_mm_srli_si128::<8>(raw_y)),
                    v765,
                    tp.add(12),
                );
                cp = cp.add(16);
                tp = tp.add(24);
            }
        }
        _ => {
            for _ in 0..run {
                let yp = cp.add(span);
                let mut i = 0usize;
                while i + 4 <= span {
                    let vx4 = _mm_cvtepu16_epi32(_mm_loadl_epi64(cp.add(i) as *const __m128i));
                    let vy4 = _mm_cvtepu16_epi32(_mm_loadl_epi64(yp.add(i) as *const __m128i));
                    mac4_lohi(
                        &mut l0, &mut h0, &mut l1, &mut h1, &mut l2, &mut h2, vx4, vy4, v765, tp,
                    );
                    tp = tp.add(12);
                    i += 4;
                }
                cp = cp.add(pair_span);
            }
        }
    }

    [
        reduce_fq4_lohi_avx2(l0, h0),
        reduce_fq4_lohi_avx2(l1, h1),
        reduce_fq4_lohi_avx2(l2, h2),
    ]
}

/// Fused AVX2 switchover pass for `SC1`: folds `fa_cur_sl` in place against `fa_1_sl` with `r_sw`,
/// materializes `ga_dst` from `g_bytes` using pre-expanded `eq_exp`, and accumulates `[e0, e1, e2]`
/// in 4-pair (`8`-element) SoA batches.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_fa_and_mat_ga_avx2(
    fa_cur_sl: &mut [Fq4],
    fa_1_sl: &[Fq4],
    r_sw: Fq4,
    ga_dst: &mut [core::mem::MaybeUninit<Fq4>],
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    pair_lo: usize,
    active_blocks: usize,
    k_switch: usize,
) -> [Fq4; 3] {
    let count = ga_dst.len() >> 1;
    debug_assert_eq!(fa_cur_sl.len(), 2 * count);
    debug_assert_eq!(fa_1_sl.len(), 2 * count);
    let block_span = 1usize << k_switch;

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r_sw);
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa0_ptr = fa_cur_sl.as_mut_ptr();
    let fa1_ptr = fa_1_sl.as_ptr();
    let mut off = 0usize;
    while off + 4 <= count
        && 2 * (pair_lo + off) + 8 <= active_blocks
        && ((2 * (pair_lo + off) + 8) << k_switch) <= g_bytes.len()
    {
        let idx = 2 * off;
        let ev_a = load_fq4x4_strided(fa0_ptr.add(idx), 2);
        let ev_b = load_fq4x4_strided(fa1_ptr.add(idx), 2);
        let f0 = fq4x4_add(ev_a, fq4x4_mul_const(fq4x4_sub(ev_b, ev_a, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fa0_ptr.add(idx), f0);

        let od_a = load_fq4x4_strided(fa0_ptr.add(idx + 1), 2);
        let od_b = load_fq4x4_strided(fa1_ptr.add(idx + 1), 2);
        let f1 = fq4x4_add(od_a, fq4x4_mul_const(fq4x4_sub(od_b, od_a, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fa0_ptr.add(idx + 1), f1);

        let mut g0_arr = [Fq4::ZERO; 4];
        let mut g1_arr = [Fq4::ZERO; 4];
        let blk_base = 2 * (pair_lo + off);
        for lane in 0..4 {
            let b_start = (blk_base + 2 * lane) << k_switch;
            let v0 = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[b_start..b_start + block_span]);
            let v1 = fq4_dot_u8_preexp_avx2(
                eq_exp,
                &g_bytes[b_start + block_span..b_start + 2 * block_span],
            );
            ga_dst.get_unchecked_mut(idx + 2 * lane).write(v0);
            ga_dst.get_unchecked_mut(idx + 2 * lane + 1).write(v1);
            g0_arr[lane] = v0;
            g1_arr[lane] = v1;
        }
        let g0 = load_fq4x4(g0_arr.as_ptr());
        let g1 = load_fq4x4(g1_arr.as_ptr());
        let f2 = fq4x4_sub(fq4x4_add(f1, f1, &c), f0, &c);
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);

        acc0.mac4(f0, g0, &c);
        acc1.mac4(f1, g1, &c);
        acc2.mac4(f2, g2, &c);
        off += 4;
    }

    while off < count {
        let idx = 2 * off;
        let a0 = fa_cur_sl[idx];
        let f0 = a0.add(r_sw.mul(fa_1_sl[idx].sub(a0)));
        fa_cur_sl[idx] = f0;
        let a1 = fa_cur_sl[idx + 1];
        let f1 = a1.add(r_sw.mul(fa_1_sl[idx + 1].sub(a1)));
        fa_cur_sl[idx + 1] = f1;

        let blk0 = 2 * (pair_lo + off);
        let base0 = blk0 << k_switch;
        let avail0 = (g_bytes.len() - base0).min(block_span);
        let g0 = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base0..base0 + avail0]);
        ga_dst[idx].write(g0);

        let blk1 = blk0 + 1;
        let g1 = if blk1 < active_blocks {
            let base1 = blk1 << k_switch;
            let avail1 = (g_bytes.len() - base1).min(block_span);
            let v = fq4_dot_u8_preexp_avx2(eq_exp, &g_bytes[base1..base1 + avail1]);
            ga_dst[idx + 1].write(v);
            v
        } else {
            ga_dst[idx + 1].write(Fq4::ZERO);
            Fq4::ZERO
        };

        if !(f0.is_zero() && f1.is_zero()) {
            tail0.mac(f0, g0);
            tail1.mac(f1, g1);
            tail2.mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        }
        off += 1;
    }

    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// Fused AVX2 dense degree-2 sum-check chunk: folds `fa_cur` and `ga_cur` with `r` into
/// uninitialized `(fa_dst, ga_dst)` and accumulates `[e0, e1, e2]` 4 pairs (`16` source elements)
/// at a time.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_dense_fold_eval_avx2(
    fa_cur: &[Fq4],
    ga_cur: &[Fq4],
    fa_dst: &mut [core::mem::MaybeUninit<Fq4>],
    ga_dst: &mut [core::mem::MaybeUninit<Fq4>],
    r: Fq4,
    pair_lo: usize,
) -> [Fq4; 3] {
    let count = fa_dst.len() >> 1;
    debug_assert_eq!(ga_dst.len(), 2 * count);
    debug_assert!(fa_cur.len() >= (pair_lo + count) << 2);
    debug_assert!(ga_cur.len() >= (pair_lo + count) << 2);

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r);
    let mut acc0 = Avx2Fq4ProdAcc::new();
    let mut acc1 = Avx2Fq4ProdAcc::new();
    let mut acc2 = Avx2Fq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa_ptr = fa_cur.as_ptr();
    let ga_ptr = ga_cur.as_ptr();
    let fd_ptr = fa_dst.as_mut_ptr() as *mut Fq4;
    let gd_ptr = ga_dst.as_mut_ptr() as *mut Fq4;

    let mut off = 0usize;
    while off + 4 <= count {
        let s = (pair_lo + off) << 2;
        let d = 2 * off;

        let fev0 = load_fq4x4_stride4(fa_ptr.add(s));
        let fod0 = load_fq4x4_stride4(fa_ptr.add(s + 1));
        let f0 = fq4x4_add(fev0, fq4x4_mul_const(fq4x4_sub(fod0, fev0, &c), &r_const, &c), &c);
        let fev1 = load_fq4x4_stride4(fa_ptr.add(s + 2));
        let fod1 = load_fq4x4_stride4(fa_ptr.add(s + 3));
        let f1 = fq4x4_add(fev1, fq4x4_mul_const(fq4x4_sub(fod1, fev1, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fd_ptr.add(d), f0);
        store_fq4x4_stride2(fd_ptr.add(d + 1), f1);

        let gev0 = load_fq4x4_stride4(ga_ptr.add(s));
        let god0 = load_fq4x4_stride4(ga_ptr.add(s + 1));
        let g0 = fq4x4_add(gev0, fq4x4_mul_const(fq4x4_sub(god0, gev0, &c), &r_const, &c), &c);
        let gev1 = load_fq4x4_stride4(ga_ptr.add(s + 2));
        let god1 = load_fq4x4_stride4(ga_ptr.add(s + 3));
        let g1 = fq4x4_add(gev1, fq4x4_mul_const(fq4x4_sub(god1, gev1, &c), &r_const, &c), &c);
        store_fq4x4_stride2(gd_ptr.add(d), g0);
        store_fq4x4_stride2(gd_ptr.add(d + 1), g1);

        let f2 = fq4x4_sub(fq4x4_add(f1, f1, &c), f0, &c);
        let g2 = fq4x4_sub(fq4x4_add(g1, g1, &c), g0, &c);
        acc0.mac4(f0, g0, &c);
        acc1.mac4(f1, g1, &c);
        acc2.mac4(f2, g2, &c);
        off += 4;
    }

    while off < count {
        let s = (pair_lo + off) << 2;
        let a0 = *fa_ptr.add(s);
        let f0 = a0.add(r.mul((*fa_ptr.add(s + 1)).sub(a0)));
        let a1 = *fa_ptr.add(s + 2);
        let f1 = a1.add(r.mul((*fa_ptr.add(s + 3)).sub(a1)));
        fa_dst[2 * off].write(f0);
        fa_dst[2 * off + 1].write(f1);

        let b0 = *ga_ptr.add(s);
        let g0 = b0.add(r.mul((*ga_ptr.add(s + 1)).sub(b0)));
        let b1 = *ga_ptr.add(s + 2);
        let g1 = b1.add(r.mul((*ga_ptr.add(s + 3)).sub(b1)));
        ga_dst[2 * off].write(g0);
        ga_dst[2 * off + 1].write(g1);

        if !(f0.is_zero() && f1.is_zero()) {
            tail0.mac(f0, g0);
            tail1.mac(f1, g1);
            tail2.mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        }
        off += 1;
    }

    [
        acc0.reduce().add(tail0.reduce()),
        acc1.reduce().add(tail1.reduce()),
        acc2.reduce().add(tail2.reduce()),
    ]
}

/// Exact AVX2 1-step shifted fold for `SC1` `conv_lo` incremental table build:
/// `dst[i] = src[i] + r * (src[i + half_span] - src[i])` for `i in 0..dst.len()`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_fold_shift_avx2(
    src: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
    half_span: usize,
    r: Fq4,
) {
    let n = dst.len();
    debug_assert!(src.len() >= n + half_span);
    let c = Fq4x4Consts::new();
    let rc = Fq4ConstAvx2::new(r);

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr() as *mut Fq4;
    let mut i = 0usize;
    while i + 4 <= n {
        let a = load_fq4x4(sp.add(i));
        let b = load_fq4x4(sp.add(i + half_span));
        let res = fq4x4_add(a, fq4x4_mul_const(fq4x4_sub(b, a, &c), &rc, &c), &c);
        store_fq4x4(dp.add(i), res);
        i += 4;
    }
    while i < n {
        let a = *sp.add(i);
        dst[i].write(a.add(r.mul((*sp.add(i + half_span)).sub(a))));
        i += 1;
    }
}

/// Exact AVX2 stride-2 constant multiply: `dst[m] = src[2 * m] * c` for `m in 0..dst.len()`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_mul_const_stride2_avx2(
    src: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
    c_val: Fq4,
) {
    let n = dst.len();
    debug_assert!(n == 0 || 2 * (n - 1) < src.len());
    let c = Fq4x4Consts::new();
    let cc = Fq4ConstAvx2::new(c_val);

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr() as *mut Fq4;
    let mut m = 0usize;
    while m + 4 <= n {
        let f = load_fq4x4_strided(sp.add(2 * m), 2);
        let p = fq4x4_mul_const(f, &cc, &c);
        store_fq4x4(dp.add(m), p);
        m += 4;
    }
    while m < n {
        dst[m].write((*sp.add(2 * m)).mul(c_val));
        m += 1;
    }
}

/// Exact AVX2 outer product chunk: `dst[lo * eq_r.len() + i] = src[lo] * eq_r[i]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_mul_outer_chunk_avx2(
    src: &[Fq4],
    eq_r: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
) {
    let span = eq_r.len();
    let n = src.len();
    debug_assert_eq!(dst.len(), n * span);
    let c = Fq4x4Consts::new();
    let eq_c: Vec<Fq4ConstAvx2> = eq_r.iter().map(|&e| Fq4ConstAvx2::new(e)).collect();

    let sp = src.as_ptr();
    let mut lo = 0usize;
    while lo + 4 <= n {
        let f = load_fq4x4(sp.add(lo));
        let mut tmp = [Fq4::ZERO; 4];
        for (i, ec) in eq_c.iter().enumerate() {
            let p = fq4x4_mul_const(f, ec, &c);
            store_fq4x4(tmp.as_mut_ptr(), p);
            for (lane, &val) in tmp.iter().enumerate() {
                dst.get_unchecked_mut((lo + lane) * span + i).write(val);
            }
        }
        lo += 4;
    }
    while lo < n {
        let f = *sp.add(lo);
        for (i, &e) in eq_r.iter().enumerate() {
            dst[lo * span + i].write(f.mul(e));
        }
        lo += 1;
    }
}

/// Reduce two 256-bit accumulators holding separate low and high 32-bit halves
/// `[c0_lo, c1_lo, c2_lo, c3_lo]` and `[c0_hi, c1_hi, c2_hi, c3_hi]` into a canonical `Fq4`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_fq4_lohi_avx2(lo: __m256i, hi: __m256i) -> Fq4 {
    let mut a = [0u64; 4];
    let mut b = [0u64; 4];
    _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, lo);
    _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, hi);
    let c0 = F(reduce128_pub((a[0] as u128) + ((b[0] as u128) << 32)));
    let c1 = F(reduce128_pub((a[1] as u128) + ((b[1] as u128) << 32)));
    let c2 = F(reduce128_pub((a[2] as u128) + ((b[2] as u128) << 32)));
    let c3 = F(reduce128_pub((a[3] as u128) + ((b[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Exact AVX2 `u8` dot product directly against raw `eq_r: &[Fq4]` using `loadu_si256 + srli_epi64::<32>`
/// (no `vpmovzxdq`, half the L1 footprint of `eq_exp`).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_lohi_avx2(eq_r: &[Fq4], bytes: &[u8]) -> Fq4 {
    let n = eq_r.len().min(bytes.len());
    debug_assert!(n <= (1 << 23));
    let ep = eq_r.as_ptr() as *const __m256i;
    let bp = bytes.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let w0 = _mm256_loadu_si256(ep.add(s));
        let w1 = _mm256_loadu_si256(ep.add(s + 1));
        let c0 = _mm256_set1_epi32(*bp.add(s) as i32);
        let c1 = _mm256_set1_epi32(*bp.add(s + 1) as i32);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(w0, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w0), c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(w1, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w1), c1));
        s += 2;
    }
    if s < n {
        let w0 = _mm256_loadu_si256(ep.add(s));
        let c0 = _mm256_set1_epi32(*bp.add(s) as i32);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(w0, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(_mm256_srli_epi64::<32>(w0), c0));
    }
    reduce_fq4_lohi_avx2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

/// Exact 4-output register-blocked AVX2 `u8` dot product directly against raw `eq_r: &[Fq4]`:
/// 1 load + 1 `vpsrlq` per 4 outputs (8x fewer weight loads than `fq4_dot_u8_preexp_avx2`, 12 YMMs).
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_x4_avx2(
    eq_r: &[Fq4],
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
) -> [Fq4; 4] {
    let n = eq_r.len();
    assert!(n <= (1 << 23) && b0.len() >= n && b1.len() >= n && b2.len() >= n && b3.len() >= n);
    let ep = eq_r.as_ptr() as *const __m256i;
    let p0 = b0.as_ptr();
    let p1 = b1.as_ptr();
    let p2 = b2.as_ptr();
    let p3 = b3.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0) = (z, z);
    let (mut l1, mut h1) = (z, z);
    let (mut l2, mut h2) = (z, z);
    let (mut l3, mut h3) = (z, z);
    for s in 0..n {
        let w_lo = _mm256_loadu_si256(ep.add(s));
        let w_hi = _mm256_srli_epi64::<32>(w_lo);

        let c0 = _mm256_set1_epi32(*p0.add(s) as i32);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(w_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(w_hi, c0));

        let c1 = _mm256_set1_epi32(*p1.add(s) as i32);
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(w_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(w_hi, c1));

        let c2 = _mm256_set1_epi32(*p2.add(s) as i32);
        l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(w_lo, c2));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(w_hi, c2));

        let c3 = _mm256_set1_epi32(*p3.add(s) as i32);
        l3 = _mm256_add_epi64(l3, _mm256_mul_epu32(w_lo, c3));
        h3 = _mm256_add_epi64(h3, _mm256_mul_epu32(w_hi, c3));
    }
    [
        reduce_fq4_lohi_avx2(l0, h0),
        reduce_fq4_lohi_avx2(l1, h1),
        reduce_fq4_lohi_avx2(l2, h2),
        reduce_fq4_lohi_avx2(l3, h3),
    ]
}

/// Fill an entire `g_ring` row (`dst[h] = dot_u8(eq_r, &row[h * span..(h + 1) * span])`) inside
/// one `#[target_feature(enable = "avx2")]` call using 4-output register blocking.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_fill_g_ring_row_avx2(eq_r: &[Fq4], row: &[u8], dst: &mut [Fq4]) {
    let span = eq_r.len();
    let h_cnt = dst.len();
    assert!(row.len() >= h_cnt * span);
    let mut h = 0usize;
    while h + 4 <= h_cnt {
        let base = h * span;
        let out = fq4_dot_u8_x4_avx2(
            eq_r,
            &row[base..base + span],
            &row[base + span..base + 2 * span],
            &row[base + 2 * span..base + 3 * span],
            &row[base + 3 * span..base + 4 * span],
        );
        dst[h] = out[0];
        dst[h + 1] = out[1];
        dst[h + 2] = out[2];
        dst[h + 3] = out[3];
        h += 4;
    }
    while h < h_cnt {
        let base = h * span;
        dst[h] = fq4_dot_u8_lohi_avx2(eq_r, &row[base..base + span]);
        h += 1;
    }
}

/// 4-wide AVX2 lazy Karatsuba-9 fused multi-row constant multiply-sum
/// `sum_{r=0}^{n_rows-1} ps[r] * cs[r]` (`1 <= n_rows <= 3`) with ONE Karatsuba recombination and
/// ONE `reduce4_f4` per component (3x fewer recombinations/reductions at `n_rows = 3`).
///
/// For `n_rows <= 3`, max subtracted limb is `< 72 * 2^32`, so bias `75 * P * (2^64 + 1)` keeps
/// every limb non-negative and `< 138 * 2^32 < 2^40`, strictly within `reduce4_f4`'s exact range.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fq4x4_mul_const_sum_n(
    ps: &[Fq4x4; 3],
    cs: &[Fq4ConstAvx2; 3],
    n_rows: usize,
    c: &Fq4x4Consts,
) -> Fq4x4 {
    debug_assert!((1..=3).contains(&n_rows));
    let m = c.mask32;
    let z = _mm256_setzero_si256();
    let mut k = [[z; 4]; 9];

    for row in 0..n_rows {
        let p = ps[row];
        let rc = &cs[row];
        let p0 = p[0];
        let p1 = p[1];
        let p2 = p[2];
        let p3 = p[3];
        let p01 = add_lazy_f4(p0, p1, c);
        let p23 = add_lazy_f4(p2, p3, c);
        let p02 = add_lazy_f4(p0, p2, c);
        let p13 = add_lazy_f4(p1, p3, c);
        let p0123 = add_lazy_f4(add_lazy_f4(p01, p2, c), p3, c);
        let pv = [p0, p1, p01, p2, p3, p23, p02, p13, p0123];
        for ch in 0..9 {
            let ph = _mm256_srli_epi64::<32>(pv[ch]);
            if row == 0 {
                k[ch] = avx2_mul_4limb(pv[ch], ph, rc.q[ch], rc.qh[ch], m);
            } else {
                let [mut r0, mut r1, mut r2, mut r3] = k[ch];
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, pv[ch], ph, rc.q[ch], rc.qh[ch], m);
                k[ch] = [r0, r1, r2, r3];
            }
        }
    }

    // 75 * P * (2^64 + 1) ≡ 0 (mod P) in 4-limb form (covers up to 3 summed rows without underflow).
    let b_even = _mm256_set1_epi64x((75u64 * ((1u64 << 32) - 31)) as i64);
    let b_odd = _mm256_set1_epi64x((75u64 * ((1u64 << 32) - 2)) as i64);
    let bias = [b_even, b_odd, b_even, b_odd];

    let c01 = add_4l(k[0], k[1]);
    let c34 = add_4l(k[3], k[4]);
    let r0 = sub_4l(
        add_4l(add_4l(k[0], triple_4l(add_4l(k[3], k[7]))), bias),
        triple_4l(add_4l(k[1], k[4])),
    );
    let r1 = sub_4l(
        add_4l(add_4l(k[2], triple_4l(k[5])), bias),
        add_4l(c01, triple_4l(c34)),
    );
    let r2 = sub_4l(
        add_4l(add_4l(add_4l(k[1], k[6]), triple_4l(k[4])), bias),
        add_4l(k[0], k[3]),
    );
    let r3 = sub_4l(
        add_4l(add_4l(add_4l(k[8], c01), c34), bias),
        add_4l(add_4l(k[2], k[5]), add_4l(k[6], k[7])),
    );

    [
        reduce4_f4(r0[0], r0[1], r0[2], r0[3], c),
        reduce4_f4(r1[0], r1[1], r1[2], r1[3], c),
        reduce4_f4(r2[0], r2[1], r2[2], r2[3], c),
        reduce4_f4(r3[0], r3[1], r3[2], r3[3], c),
    ]
}

const AVX2_TRIPLE_TILE: usize = 8;

/// Blocked channel-outer AVX2 triple product accumulator computing
/// `[sum f0*g0, sum f1*g1, sum (2*f1 - f0)*(2*g1 - g0)]` via the exact identity
/// `e2 = 3*e0 + 6*e1 - 2 * sum (f0 + f1)*(g0 + g1)`.
///
/// Buffers `AVX2_TRIPLE_TILE = 8` batches (`32` pairs, `9 KiB` L1D) of Karatsuba-9 expansions
/// (`f0, g0` lazy; `f1, g1` canonical `< P` so `add_lazy(u0, u1)` never wraps) and keeps `(r0..r3)`
/// in 4 YMM registers across each 8-batch channel pass, cutting accumulator memory traffic 8x.
#[repr(C, align(32))]
pub(crate) struct Avx2TripleProdAcc {
    a0: [[[u64; 4]; 9]; 3],
    a1: [[[u64; 4]; 9]; 3],
    a2: [[[u64; 4]; 9]; 3],
    a3: [[[u64; 4]; 9]; 3],
    u0: [[[u64; 4]; AVX2_TRIPLE_TILE]; 9],
    u1: [[[u64; 4]; AVX2_TRIPLE_TILE]; 9],
    v0: [[[u64; 4]; AVX2_TRIPLE_TILE]; 9],
    v1: [[[u64; 4]; AVX2_TRIPLE_TILE]; 9],
    buf_len: usize,
}

const _: () = {
    assert!(core::mem::align_of::<Avx2TripleProdAcc>() == 32);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, a0) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, a1) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, a2) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, a3) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, u0) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, u1) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, v0) % 32 == 0);
    assert!(core::mem::offset_of!(Avx2TripleProdAcc, v1) % 32 == 0);
};

impl Avx2TripleProdAcc {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            a0: [[[0u64; 4]; 9]; 3],
            a1: [[[0u64; 4]; 9]; 3],
            a2: [[[0u64; 4]; 9]; 3],
            a3: [[[0u64; 4]; 9]; 3],
            u0: [[[0u64; 4]; AVX2_TRIPLE_TILE]; 9],
            u1: [[[0u64; 4]; AVX2_TRIPLE_TILE]; 9],
            v0: [[[0u64; 4]; AVX2_TRIPLE_TILE]; 9],
            v1: [[[0u64; 4]; AVX2_TRIPLE_TILE]; 9],
            buf_len: 0,
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn flush_tile(&mut self, c: &Fq4x4Consts) {
        debug_assert_eq!((self as *const Self as usize) % 32, 0);
        let n = self.buf_len;
        if n == 0 {
            return;
        }
        let m = c.mask32;
        for ch in 0..9 {
            // Pass 0: acc0 += u0 * v0
            let mut r0 = _mm256_load_si256(self.a0[0][ch].as_ptr() as *const __m256i);
            let mut r1 = _mm256_load_si256(self.a1[0][ch].as_ptr() as *const __m256i);
            let mut r2 = _mm256_load_si256(self.a2[0][ch].as_ptr() as *const __m256i);
            let mut r3 = _mm256_load_si256(self.a3[0][ch].as_ptr() as *const __m256i);
            for k in 0..n {
                let u = _mm256_load_si256(self.u0[ch][k].as_ptr() as *const __m256i);
                let v = _mm256_load_si256(self.v0[ch][k].as_ptr() as *const __m256i);
                let uh = _mm256_srli_epi64::<32>(u);
                let vh = _mm256_srli_epi64::<32>(v);
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, u, uh, v, vh, m);
            }
            _mm256_store_si256(self.a0[0][ch].as_mut_ptr() as *mut __m256i, r0);
            _mm256_store_si256(self.a1[0][ch].as_mut_ptr() as *mut __m256i, r1);
            _mm256_store_si256(self.a2[0][ch].as_mut_ptr() as *mut __m256i, r2);
            _mm256_store_si256(self.a3[0][ch].as_mut_ptr() as *mut __m256i, r3);

            // Pass 1: acc1 += u1 * v1
            let mut r0 = _mm256_load_si256(self.a0[1][ch].as_ptr() as *const __m256i);
            let mut r1 = _mm256_load_si256(self.a1[1][ch].as_ptr() as *const __m256i);
            let mut r2 = _mm256_load_si256(self.a2[1][ch].as_ptr() as *const __m256i);
            let mut r3 = _mm256_load_si256(self.a3[1][ch].as_ptr() as *const __m256i);
            for k in 0..n {
                let u = _mm256_load_si256(self.u1[ch][k].as_ptr() as *const __m256i);
                let v = _mm256_load_si256(self.v1[ch][k].as_ptr() as *const __m256i);
                let uh = _mm256_srli_epi64::<32>(u);
                let vh = _mm256_srli_epi64::<32>(v);
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, u, uh, v, vh, m);
            }
            _mm256_store_si256(self.a0[1][ch].as_mut_ptr() as *mut __m256i, r0);
            _mm256_store_si256(self.a1[1][ch].as_mut_ptr() as *mut __m256i, r1);
            _mm256_store_si256(self.a2[1][ch].as_mut_ptr() as *mut __m256i, r2);
            _mm256_store_si256(self.a3[1][ch].as_mut_ptr() as *mut __m256i, r3);

            // Pass 2: acc_sum += (u0 + u1) * (v0 + v1)
            let mut r0 = _mm256_load_si256(self.a0[2][ch].as_ptr() as *const __m256i);
            let mut r1 = _mm256_load_si256(self.a1[2][ch].as_ptr() as *const __m256i);
            let mut r2 = _mm256_load_si256(self.a2[2][ch].as_ptr() as *const __m256i);
            let mut r3 = _mm256_load_si256(self.a3[2][ch].as_ptr() as *const __m256i);
            for k in 0..n {
                let u0 = _mm256_load_si256(self.u0[ch][k].as_ptr() as *const __m256i);
                let u1 = _mm256_load_si256(self.u1[ch][k].as_ptr() as *const __m256i);
                let v0 = _mm256_load_si256(self.v0[ch][k].as_ptr() as *const __m256i);
                let v1 = _mm256_load_si256(self.v1[ch][k].as_ptr() as *const __m256i);
                let us = add_lazy_f4(u0, u1, c);
                let vs = add_lazy_f4(v0, v1, c);
                let ush = _mm256_srli_epi64::<32>(us);
                let vsh = _mm256_srli_epi64::<32>(vs);
                avx2_mac_4limb(&mut r0, &mut r1, &mut r2, &mut r3, us, ush, vs, vsh, m);
            }
            _mm256_store_si256(self.a0[2][ch].as_mut_ptr() as *mut __m256i, r0);
            _mm256_store_si256(self.a1[2][ch].as_mut_ptr() as *mut __m256i, r1);
            _mm256_store_si256(self.a2[2][ch].as_mut_ptr() as *mut __m256i, r2);
            _mm256_store_si256(self.a3[2][ch].as_mut_ptr() as *mut __m256i, r3);
        }
        self.buf_len = 0;
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn push4(
        &mut self,
        f0: Fq4x4,
        f1: Fq4x4,
        g0: Fq4x4,
        g1: Fq4x4,
        c: &Fq4x4Consts,
    ) {
        debug_assert_eq!((self as *const Self as usize) % 32, 0);
        let k = self.buf_len;
        debug_assert!(k < AVX2_TRIPLE_TILE);
        let f0_01 = add_lazy_f4(f0[0], f0[1], c);
        let f0_23 = add_lazy_f4(f0[2], f0[3], c);
        let f0_02 = add_lazy_f4(f0[0], f0[2], c);
        let f0_13 = add_lazy_f4(f0[1], f0[3], c);
        let f0_0123 = add_lazy_f4(add_lazy_f4(f0_01, f0[2], c), f0[3], c);
        let u0s = [f0[0], f0[1], f0_01, f0[2], f0[3], f0_23, f0_02, f0_13, f0_0123];

        let f1_01 = add_f4(f1[0], f1[1], c);
        let f1_23 = add_f4(f1[2], f1[3], c);
        let f1_02 = add_f4(f1[0], f1[2], c);
        let f1_13 = add_f4(f1[1], f1[3], c);
        let f1_0123 = add_f4(f1_01, f1_23, c);
        let u1s = [f1[0], f1[1], f1_01, f1[2], f1[3], f1_23, f1_02, f1_13, f1_0123];

        let g0_01 = add_lazy_f4(g0[0], g0[1], c);
        let g0_23 = add_lazy_f4(g0[2], g0[3], c);
        let g0_02 = add_lazy_f4(g0[0], g0[2], c);
        let g0_13 = add_lazy_f4(g0[1], g0[3], c);
        let g0_0123 = add_lazy_f4(add_lazy_f4(g0_01, g0[2], c), g0[3], c);
        let v0s = [g0[0], g0[1], g0_01, g0[2], g0[3], g0_23, g0_02, g0_13, g0_0123];

        let g1_01 = add_f4(g1[0], g1[1], c);
        let g1_23 = add_f4(g1[2], g1[3], c);
        let g1_02 = add_f4(g1[0], g1[2], c);
        let g1_13 = add_f4(g1[1], g1[3], c);
        let g1_0123 = add_f4(g1_01, g1_23, c);
        let v1s = [g1[0], g1[1], g1_01, g1[2], g1[3], g1_23, g1_02, g1_13, g1_0123];

        for ch in 0..9 {
            _mm256_store_si256(self.u0[ch][k].as_mut_ptr() as *mut __m256i, u0s[ch]);
            _mm256_store_si256(self.u1[ch][k].as_mut_ptr() as *mut __m256i, u1s[ch]);
            _mm256_store_si256(self.v0[ch][k].as_mut_ptr() as *mut __m256i, v0s[ch]);
            _mm256_store_si256(self.v1[ch][k].as_mut_ptr() as *mut __m256i, v1s[ch]);
        }
        self.buf_len = k + 1;
        if self.buf_len == AVX2_TRIPLE_TILE {
            self.flush_tile(c);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn finish(mut self) -> [Fq4; 3] {
        if self.buf_len > 0 {
            let c = Fq4x4Consts::new();
            self.flush_tile(&c);
        }
        let reduce_one = |acc_i: usize| -> Fq4 {
            let mut ch_f = [F::ZERO; 9];
            for ch in 0..9 {
                let mut s0 = 0u128;
                let mut s1 = 0u128;
                let mut s2 = 0u128;
                let mut s3 = 0u128;
                for lane in 0..4 {
                    s0 += self.a0[acc_i][ch][lane] as u128;
                    s1 += self.a1[acc_i][ch][lane] as u128;
                    s2 += self.a2[acc_i][ch][lane] as u128;
                    s3 += self.a3[acc_i][ch][lane] as u128;
                }
                let total = s0 + (s1 << 32) + s2 * (EPSILON as u128) + s3 * K96;
                ch_f[ch] = F(reduce128_pub(total));
            }
            let d1 = ch_f[2].sub(ch_f[0]).sub(ch_f[1]);
            let d5 = ch_f[5].sub(ch_f[3]).sub(ch_f[4]);
            let d2 = ch_f[1].add(ch_f[6]).sub(ch_f[0]).sub(ch_f[3]);
            let d4 = ch_f[3].add(ch_f[7]).sub(ch_f[1]).sub(ch_f[4]);
            let d3 = ch_f[8].sub(ch_f[6]).sub(ch_f[7]).sub(d1).sub(d5);
            let r0 = ch_f[0].add(d4.mul_eta());
            let r1 = d1.add(d5.mul_eta());
            let r2 = d2.add(ch_f[4].mul_eta());
            let r3 = d3;
            Fq4::from_base_coeffs(r0, r2, r1, r3)
        };
        let e0 = reduce_one(0);
        let e1 = reduce_one(1);
        let es = reduce_one(2);
        let three_e0 = e0.add(e0).add(e0);
        let two_e1 = e1.add(e1);
        let six_e1 = two_e1.add(two_e1).add(two_e1);
        let e2 = three_e0.add(six_e1).sub(es.add(es));
        [e0, e1, e2]
    }
}

/// 4-wide AVX2 box-blur run accumulator over phase-packed sequential `(r0_sl, r1_sl)` and
/// `g_ring` rows using blocked channel-outer [`Avx2TripleProdAcc`].
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_v2_avx2(
    r0_sl: &[Fq4],
    r1_sl: &[Fq4],
    ga: &[Fq4],
    gb: Option<&[Fq4]>,
    gc: Option<&[Fq4]>,
    h_base: usize,
    run: usize,
) -> [Fq4; 3] {
    assert!(r0_sl.len() >= run && r1_sl.len() >= run);
    assert!(ga.len() >= h_base + 2 * run);
    if let Some(s) = gb {
        assert!(s.len() >= h_base + 2 * run);
    }
    if let Some(s) = gc {
        assert!(s.len() >= h_base + 2 * run);
    }
    let c = Fq4x4Consts::new();
    let mut acc = Avx2TripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let r0p = r0_sl.as_ptr();
    let r1p = r1_sl.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 4 <= run {
        let r0 = load_fq4x4(r0p.add(t));
        let r1 = load_fq4x4(r1p.add(t));

        let h = h_base + 2 * t;
        let mut g0 = load_fq4x4_strided(gap.add(h), 2);
        let mut g1 = load_fq4x4_strided(gap.add(h + 1), 2);
        if let Some(p) = gbp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }
        if let Some(p) = gcp {
            g0 = fq4x4_add(g0, load_fq4x4_strided(p.add(h), 2), &c);
            g1 = fq4x4_add(g1, load_fq4x4_strided(p.add(h + 1), 2), &c);
        }

        acc.push4(r0, r1, g0, g1, &c);
        t += 4;
    }

    while t < run {
        let r0 = *r0p.add(t);
        let r1 = *r1p.add(t);
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = *gap.add(h);
        let mut g1 = *gap.add(h + 1);
        if let Some(p) = gbp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        if let Some(p) = gcp {
            g0 = g0.add(*p.add(h));
            g1 = g1.add(*p.add(h + 1));
        }
        let g2 = g1.add(g1).sub(g0);
        tail0.mac(r0, g0);
        tail1.mac(r1, g1);
        tail2.mac(r2, g2);
        t += 1;
    }

    let [e0, e1, e2] = acc.finish();
    [
        e0.add(tail0.reduce()),
        e1.add(tail1.reduce()),
        e2.add(tail2.reduce()),
    ]
}

/// 4-wide AVX2 switchover R5 interior run kernel with persistent per-worker [`Avx2TripleProdAcc`],
/// lazy multi-row `fq4x4_mul_const_sum_n` (1 recombination + 1 reduction per output), sequential
/// phase-packed `bconv`, 4-output `fq4_dot_u8_x4_avx2`, and in-kernel `< 4` tail.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_v2_avx2(
    acc: &mut Avx2TripleProdAcc,
    tail: &mut [crate::fext::Fq4KaraProdAcc; 3],
    r0_rows: [&[Fq4]; 3],
    r1_rows: [&[Fq4]; 3],
    hi_vals: &[Fq4],
    span: usize,
    g_bytes: &[u8],
    eq_r: &[Fq4],
    mut out0: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    mut out1: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    run: usize,
) {
    let n_rows = hi_vals.len();
    assert!((1..=3).contains(&n_rows));
    assert_eq!(eq_r.len(), span);
    let pair_span = span << 1;
    assert!(g_bytes.len() >= run * pair_span);
    for row_i in 0..n_rows {
        assert!(r0_rows[row_i].len() >= run && r1_rows[row_i].len() >= run);
    }
    if let (Some(s0), Some(s1)) = (out0.as_deref(), out1.as_deref()) {
        assert!(s0.len() >= run && s1.len() >= run);
    }

    let mut t = 0usize;
    if run >= 4 {
        let c = Fq4x4Consts::new();
        let c_hi = [
            Fq4ConstAvx2::new(hi_vals[0]),
            Fq4ConstAvx2::new(hi_vals[1.min(n_rows - 1)]),
            Fq4ConstAvx2::new(hi_vals[2.min(n_rows - 1)]),
        ];
        let zero4 = [_mm256_setzero_si256(); 4];
        while t + 4 <= run {
            let mut p0s = [zero4; 3];
            let mut p1s = [zero4; 3];
            for row_i in 0..n_rows {
                p0s[row_i] = load_fq4x4(r0_rows[row_i].as_ptr().add(t));
                p1s[row_i] = load_fq4x4(r1_rows[row_i].as_ptr().add(t));
            }
            let f0 = fq4x4_mul_const_sum_n(&p0s, &c_hi, n_rows, &c);
            let f1 = fq4x4_mul_const_sum_n(&p1s, &c_hi, n_rows, &c);

            if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                store_fq4x4((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
                store_fq4x4((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
            }

            let base0 = t * pair_span;
            let q0 = fq4_dot_u8_x4_avx2(
                eq_r,
                &g_bytes[base0..base0 + span],
                &g_bytes[base0 + span..base0 + 2 * span],
                &g_bytes[base0 + 2 * span..base0 + 3 * span],
                &g_bytes[base0 + 3 * span..base0 + 4 * span],
            );
            let base1 = base0 + 4 * span;
            let q1 = fq4_dot_u8_x4_avx2(
                eq_r,
                &g_bytes[base1..base1 + span],
                &g_bytes[base1 + span..base1 + 2 * span],
                &g_bytes[base1 + 2 * span..base1 + 3 * span],
                &g_bytes[base1 + 3 * span..base1 + 4 * span],
            );
            let g0_arr = [q0[0], q0[2], q1[0], q1[2]];
            let g1_arr = [q0[1], q0[3], q1[1], q1[3]];
            let g0 = load_fq4x4(g0_arr.as_ptr());
            let g1 = load_fq4x4(g1_arr.as_ptr());

            acc.push4(f0, f1, g0, g1, &c);
            t += 4;
        }
    }

    while t < run {
        let mut f0 = hi_vals[0].mul(*r0_rows[0].get_unchecked(t));
        let mut f1 = hi_vals[0].mul(*r1_rows[0].get_unchecked(t));
        for row_i in 1..n_rows {
            f0 = f0.add(hi_vals[row_i].mul(*r0_rows[row_i].get_unchecked(t)));
            f1 = f1.add(hi_vals[row_i].mul(*r1_rows[row_i].get_unchecked(t)));
        }
        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
            s0.get_unchecked_mut(t).write(f0);
            s1.get_unchecked_mut(t).write(f1);
        }
        let base = t * pair_span;
        let g0 = fq4_dot_u8_lohi_avx2(eq_r, &g_bytes[base..base + span]);
        let g1 = fq4_dot_u8_lohi_avx2(eq_r, &g_bytes[base + span..base + pair_span]);
        tail[0].mac(f0, g0);
        tail[1].mac(f1, g1);
        tail[2].mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        t += 1;
    }
}

/// Fused AVX2 switchover v2 pass for `SC1`: folds `fa_cur_sl` in place against `fa_1_sl` with
/// `r_sw`, materializes `ga_dst` via 4-output `fq4_dot_u8_x4_avx2` directly on raw `eq_full`
/// (8x fewer weight loads, zero `vpmovzxdq`), and accumulates `[e0, e1, e2]` in blocked
/// channel-outer [`Avx2TripleProdAcc`].
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_fa_and_mat_ga_v2_avx2(
    fa_cur_sl: &mut [Fq4],
    fa_1_sl: &[Fq4],
    r_sw: Fq4,
    ga_dst: &mut [core::mem::MaybeUninit<Fq4>],
    g_bytes: &[u8],
    eq_full: &[Fq4],
    pair_lo: usize,
    active_blocks: usize,
    k_switch: usize,
) -> [Fq4; 3] {
    let count = ga_dst.len() >> 1;
    assert_eq!(ga_dst.len(), 2 * count);
    assert_eq!(fa_cur_sl.len(), 2 * count);
    assert_eq!(fa_1_sl.len(), 2 * count);
    let block_span = 1usize << k_switch;
    assert_eq!(eq_full.len(), block_span);

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r_sw);
    let mut acc = Avx2TripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa0_ptr = fa_cur_sl.as_mut_ptr();
    let fa1_ptr = fa_1_sl.as_ptr();
    let mut off = 0usize;
    while off + 4 <= count
        && 2 * (pair_lo + off) + 8 <= active_blocks
        && ((2 * (pair_lo + off) + 8) << k_switch) <= g_bytes.len()
    {
        let idx = 2 * off;
        let ev_a = load_fq4x4_strided(fa0_ptr.add(idx), 2);
        let ev_b = load_fq4x4_strided(fa1_ptr.add(idx), 2);
        let f0 = fq4x4_add(ev_a, fq4x4_mul_const(fq4x4_sub(ev_b, ev_a, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fa0_ptr.add(idx), f0);

        let od_a = load_fq4x4_strided(fa0_ptr.add(idx + 1), 2);
        let od_b = load_fq4x4_strided(fa1_ptr.add(idx + 1), 2);
        let f1 = fq4x4_add(od_a, fq4x4_mul_const(fq4x4_sub(od_b, od_a, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fa0_ptr.add(idx + 1), f1);

        let b0 = (2 * (pair_lo + off)) << k_switch;
        let q0 = fq4_dot_u8_x4_avx2(
            eq_full,
            &g_bytes[b0..b0 + block_span],
            &g_bytes[b0 + block_span..b0 + 2 * block_span],
            &g_bytes[b0 + 2 * block_span..b0 + 3 * block_span],
            &g_bytes[b0 + 3 * block_span..b0 + 4 * block_span],
        );
        let b1 = b0 + 4 * block_span;
        let q1 = fq4_dot_u8_x4_avx2(
            eq_full,
            &g_bytes[b1..b1 + block_span],
            &g_bytes[b1 + block_span..b1 + 2 * block_span],
            &g_bytes[b1 + 2 * block_span..b1 + 3 * block_span],
            &g_bytes[b1 + 3 * block_span..b1 + 4 * block_span],
        );
        ga_dst.get_unchecked_mut(idx).write(q0[0]);
        ga_dst.get_unchecked_mut(idx + 1).write(q0[1]);
        ga_dst.get_unchecked_mut(idx + 2).write(q0[2]);
        ga_dst.get_unchecked_mut(idx + 3).write(q0[3]);
        ga_dst.get_unchecked_mut(idx + 4).write(q1[0]);
        ga_dst.get_unchecked_mut(idx + 5).write(q1[1]);
        ga_dst.get_unchecked_mut(idx + 6).write(q1[2]);
        ga_dst.get_unchecked_mut(idx + 7).write(q1[3]);

        let g0_arr = [q0[0], q0[2], q1[0], q1[2]];
        let g1_arr = [q0[1], q0[3], q1[1], q1[3]];
        let g0 = load_fq4x4(g0_arr.as_ptr());
        let g1 = load_fq4x4(g1_arr.as_ptr());

        acc.push4(f0, f1, g0, g1, &c);
        off += 4;
    }

    while off < count {
        let idx = 2 * off;
        let a0 = fa_cur_sl[idx];
        let f0 = a0.add(r_sw.mul(fa_1_sl[idx].sub(a0)));
        fa_cur_sl[idx] = f0;
        let a1 = fa_cur_sl[idx + 1];
        let f1 = a1.add(r_sw.mul(fa_1_sl[idx + 1].sub(a1)));
        fa_cur_sl[idx + 1] = f1;

        let blk0 = 2 * (pair_lo + off);
        let base0 = blk0 << k_switch;
        let avail0 = (g_bytes.len() - base0).min(block_span);
        let g0 = fq4_dot_u8_lohi_avx2(eq_full, &g_bytes[base0..base0 + avail0]);
        ga_dst[idx].write(g0);

        let blk1 = blk0 + 1;
        let g1 = if blk1 < active_blocks {
            let base1 = blk1 << k_switch;
            let avail1 = (g_bytes.len() - base1).min(block_span);
            let v = fq4_dot_u8_lohi_avx2(eq_full, &g_bytes[base1..base1 + avail1]);
            ga_dst[idx + 1].write(v);
            v
        } else {
            ga_dst[idx + 1].write(Fq4::ZERO);
            Fq4::ZERO
        };

        if !(f0.is_zero() && f1.is_zero()) {
            tail0.mac(f0, g0);
            tail1.mac(f1, g1);
            tail2.mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        }
        off += 1;
    }

    let [e0, e1, e2] = acc.finish();
    [
        e0.add(tail0.reduce()),
        e1.add(tail1.reduce()),
        e2.add(tail2.reduce()),
    ]
}

/// Fused AVX2 dense degree-2 sum-check v2 chunk using blocked channel-outer
/// [`Avx2TripleProdAcc`] (8x less accumulator memory traffic, 33% fewer Karatsuba expansions).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn sc1_dense_fold_eval_v2_avx2(
    fa_cur: &[Fq4],
    ga_cur: &[Fq4],
    fa_dst: &mut [core::mem::MaybeUninit<Fq4>],
    ga_dst: &mut [core::mem::MaybeUninit<Fq4>],
    r: Fq4,
    pair_lo: usize,
) -> [Fq4; 3] {
    let count = fa_dst.len() >> 1;
    assert_eq!(fa_dst.len(), 2 * count);
    assert_eq!(ga_dst.len(), 2 * count);
    assert!(fa_cur.len() >= (pair_lo + count) << 2);
    assert!(ga_cur.len() >= (pair_lo + count) << 2);

    let c = Fq4x4Consts::new();
    let r_const = Fq4ConstAvx2::new(r);
    let mut acc = Avx2TripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa_ptr = fa_cur.as_ptr();
    let ga_ptr = ga_cur.as_ptr();
    let fd_ptr = fa_dst.as_mut_ptr() as *mut Fq4;
    let gd_ptr = ga_dst.as_mut_ptr() as *mut Fq4;

    let mut off = 0usize;
    while off + 4 <= count {
        let s = (pair_lo + off) << 2;
        let d = 2 * off;

        let fev0 = load_fq4x4_stride4(fa_ptr.add(s));
        let fod0 = load_fq4x4_stride4(fa_ptr.add(s + 1));
        let f0 = fq4x4_add(fev0, fq4x4_mul_const(fq4x4_sub(fod0, fev0, &c), &r_const, &c), &c);
        let fev1 = load_fq4x4_stride4(fa_ptr.add(s + 2));
        let fod1 = load_fq4x4_stride4(fa_ptr.add(s + 3));
        let f1 = fq4x4_add(fev1, fq4x4_mul_const(fq4x4_sub(fod1, fev1, &c), &r_const, &c), &c);
        store_fq4x4_stride2(fd_ptr.add(d), f0);
        store_fq4x4_stride2(fd_ptr.add(d + 1), f1);

        let gev0 = load_fq4x4_stride4(ga_ptr.add(s));
        let god0 = load_fq4x4_stride4(ga_ptr.add(s + 1));
        let g0 = fq4x4_add(gev0, fq4x4_mul_const(fq4x4_sub(god0, gev0, &c), &r_const, &c), &c);
        let gev1 = load_fq4x4_stride4(ga_ptr.add(s + 2));
        let god1 = load_fq4x4_stride4(ga_ptr.add(s + 3));
        let g1 = fq4x4_add(gev1, fq4x4_mul_const(fq4x4_sub(god1, gev1, &c), &r_const, &c), &c);
        store_fq4x4_stride2(gd_ptr.add(d), g0);
        store_fq4x4_stride2(gd_ptr.add(d + 1), g1);

        acc.push4(f0, f1, g0, g1, &c);
        off += 4;
    }

    while off < count {
        let s = (pair_lo + off) << 2;
        let a0 = *fa_ptr.add(s);
        let f0 = a0.add(r.mul((*fa_ptr.add(s + 1)).sub(a0)));
        let a1 = *fa_ptr.add(s + 2);
        let f1 = a1.add(r.mul((*fa_ptr.add(s + 3)).sub(a1)));
        fa_dst[2 * off].write(f0);
        fa_dst[2 * off + 1].write(f1);

        let b0 = *ga_ptr.add(s);
        let g0 = b0.add(r.mul((*ga_ptr.add(s + 1)).sub(b0)));
        let b1 = *ga_ptr.add(s + 2);
        let g1 = b1.add(r.mul((*ga_ptr.add(s + 3)).sub(b1)));
        ga_dst[2 * off].write(g0);
        ga_dst[2 * off + 1].write(g1);

        if !(f0.is_zero() && f1.is_zero()) {
            tail0.mac(f0, g0);
            tail1.mac(f1, g1);
            tail2.mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        }
        off += 1;
    }

    let [e0, e1, e2] = acc.finish();
    [
        e0.add(tail0.reduce()),
        e1.add(tail1.reduce()),
        e2.add(tail2.reduce()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake256;

    #[test]
    fn avx2_fq4x4_ops_and_prod_acc_match_scalar_exact() {
        if !crate::simd::avx2_bmi2_adx_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-avx2-fq4x4-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let edge0 = [Fq4::ZERO, Fq4::ONE, Fq4::U, top];
        let edge1 = [
            Fq4::V,
            Fq4::UV,
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
            Fq4::sample_uniform(&mut xof),
        ];
        // SAFETY: `avx2_bmi2_adx_allowed()` checked above.
        unsafe {
            verify_avx2_ops(&edge0, &edge1, &mut xof);
        }
    }

    #[target_feature(enable = "avx2,bmi2,adx")]
    unsafe fn verify_avx2_ops(edge0: &[Fq4; 4], edge1: &[Fq4; 4], xof: &mut Shake256) {
        let c = Fq4x4Consts::new();

        // 1. Load/store roundtrip, add, sub, square, mul_const (AVX2 & scalar) on edge + random.
        for batch in 0..64usize {
            let xs: [Fq4; 4] = match batch {
                0 => *edge0,
                1 => *edge1,
                _ => core::array::from_fn(|_| Fq4::sample_uniform(xof)),
            };
            let ys: [Fq4; 4] = match batch {
                0 => *edge1,
                1 => *edge0,
                _ => core::array::from_fn(|_| Fq4::sample_uniform(xof)),
            };
            let r = if batch == 0 { edge0[3] } else { Fq4::sample_uniform(xof) };

            let vx = load_fq4x4(xs.as_ptr());
            let vy = load_fq4x4(ys.as_ptr());
            let mut rt = [Fq4::ZERO; 4];
            store_fq4x4(rt.as_mut_ptr(), vx);
            assert_eq!(rt, xs, "load/store roundtrip batch={batch}");

            let mut add_out = [Fq4::ZERO; 4];
            store_fq4x4(add_out.as_mut_ptr(), fq4x4_add(vx, vy, &c));
            let mut sub_out = [Fq4::ZERO; 4];
            store_fq4x4(sub_out.as_mut_ptr(), fq4x4_sub(vx, vy, &c));
            for k in 0..4 {
                assert_eq!(add_out[k], xs[k].add(ys[k]), "add batch={batch} lane={k}");
                assert_eq!(sub_out[k], xs[k].sub(ys[k]), "sub batch={batch} lane={k}");
            }

            let sq = fq4x4_square(vx, &c);
            let mut sq_out = [Fq4::ZERO; 4];
            store_fq4x4(sq_out.as_mut_ptr(), sq);
            for k in 0..4 {
                assert_eq!(sq_out[k], xs[k].square(), "square batch={batch} lane={k}");
            }

            let rc = Fq4ConstAvx2::new(r);
            let prod = fq4x4_mul_const(vx, &rc, &c);
            let mut prod_out = [Fq4::ZERO; 4];
            store_fq4x4(prod_out.as_mut_ptr(), prod);
            for k in 0..4 {
                let want = xs[k].mul(r);
                assert_eq!(prod_out[k], want, "mul_const_avx2 batch={batch} lane={k}");
            }
        }

        // 2. Vectorized small-sum reducer (8 copies of P-1 and random 8-LUT decodes).
        let top = edge0[3];
        let mut lut = [[Fq4::ZERO; 256]; 8];
        for t in 0..8 {
            lut[t][255] = top;
            for b in 1..255 {
                lut[t][b] = Fq4::sample_uniform(xof);
            }
        }
        for w in [0u64, u64::MAX, 0x0102_0304_0506_0708, 0xff00_ff00_00ff_ffff, 0xdead_beef_cafe_1234] {
            let got = ymm_to_fq4(decode_word_avx2_raw(w, &lut, c.mask32, c.eps, c.p, c.sign, c.pm1_s));
            let mut want = Fq4::ZERO;
            for t in 0..8 {
                want = want.add(lut[t][((w >> (8 * t)) & 0xff) as usize]);
            }
            assert_eq!(got, want, "decode_word_avx2_raw mismatch w={w:#x}");
        }

        // 3. Avx2Fq4ProdAcc stress test (1200 batches = 4800 terms, including all P-1).
        let mut acc = Avx2Fq4ProdAcc::new();
        let mut want = Fq4::ZERO;
        let top4 = [top; 4];
        let v_top = load_fq4x4(top4.as_ptr());
        for b in 0..1200usize {
            if b % 5 == 0 {
                acc.mac4(v_top, v_top, &c);
                for _ in 0..4 {
                    want = want.add(top.mul(top));
                }
            } else {
                let xs: [Fq4; 4] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let ys: [Fq4; 4] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                acc.mac4(load_fq4x4(xs.as_ptr()), load_fq4x4(ys.as_ptr()), &c);
                for k in 0..4 {
                    want = want.add(xs[k].mul(ys[k]));
                }
            }
        }
        assert_eq!(acc.reduce(), want, "Avx2Fq4ProdAcc 4800-term stress mismatch");
    }
}
