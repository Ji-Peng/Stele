//! AVX-512F 32-bit-split `Fq4` bucket-accumulation kernels for `sc2` (rounds R0–R5).
//!
//! Each 64-byte aligned [`ZmmBucket`] holds one `F_{q^4}` accumulator as eight `u64` lanes
//! (`[c0.c0_lo, c0.c0_hi, c0.c1_lo, c0.c1_hi, c1.c0_lo, c1.c0_hi, c1.c1_lo, c1.c1_hi]`),
//! widening each 32-byte `Fq4` via `vpmovzxdq` (`_mm512_cvtepu32_epi64`) and accumulating
//! without inter-lane carries (exact for up to `2^32` additions per bucket before a single
//! `reduce128_pub` per coordinate). Zero-index / all-ones dummy bucket slots allow branchless
//! inner loops over random bit patterns.

use crate::fext::{ExtProdAcc, Fq4};
use crate::field::{reduce128_pub, F};
use core::arch::x86_64::*;

/// 64-byte aligned 8x`u64` bucket accumulator for one `F_{q^4}` element in 32-bit-split form.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct ZmmBucket(pub(crate) [u64; 8]);

impl ZmmBucket {
    pub(crate) const ZERO: Self = Self([0u64; 8]);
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

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_from_fq4(p: *const Fq4) -> __m512i {
    _mm512_cvtepu32_epi64(_mm256_loadu_si256(p as *const __m256i))
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_add_bucket(dst: *mut ZmmBucket, v: __m512i) {
    let cur = _mm512_load_si512(dst as *const __m512i);
    _mm512_store_si512(dst as *mut __m512i, _mm512_add_epi64(cur, v));
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_is_zero(v: __m512i) -> bool {
    _mm512_test_epi64_mask(v, v) == 0
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn zmm_reduce_fq4(v: __m512i) -> Fq4 {
    let mut lanes = [0u64; 8];
    _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v);
    let c0 = F(reduce128_pub((lanes[0] as u128) + ((lanes[1] as u128) << 32)));
    let c1 = F(reduce128_pub((lanes[2] as u128) + ((lanes[3] as u128) << 32)));
    let c2 = F(reduce128_pub((lanes[4] as u128) + ((lanes[5] as u128) << 32)));
    let c3 = F(reduce128_pub((lanes[6] as u128) + ((lanes[7] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn bucket_reduce_if_nonzero(b: &ZmmBucket) -> Option<Fq4> {
    let v = _mm512_load_si512(b as *const ZmmBucket as *const __m512i);
    if zmm_is_zero(v) {
        None
    } else {
        Some(zmm_reduce_fq4(v))
    }
}

/// Branchless AVX-512F Round-0 segment accumulator using native `__mmask8` opmasks.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn r0_seg_avx512(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
) -> (Fq4, Fq4, Fq4) {
    let mut z_r0 = _mm512_setzero_si512();
    let mut z_r1 = _mm512_setzero_si512();
    let mut z_tx = _mm512_setzero_si512();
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
                let k0 = 0u8.wrapping_sub((w & 1) as u8);
                let k1 = 0u8.wrapping_sub(((w >> 1) & 1) as u8);
                let kx = k0 ^ k1;
                w >>= 2;
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                z_r0 = _mm512_mask_add_epi64(z_r0, k0, z_r0, vr);
                z_r1 = _mm512_mask_add_epi64(z_r1, k1, z_r1, vr);
                z_tx = _mm512_mask_add_epi64(z_tx, kx, z_tx, vt);
            }
        }
        j += take;
    }

    let r0 = if zmm_is_zero(z_r0) { Fq4::ZERO } else { zmm_reduce_fq4(z_r0) };
    let r1 = if zmm_is_zero(z_r1) { Fq4::ZERO } else { zmm_reduce_fq4(z_r1) };
    let tx = if zmm_is_zero(z_tx) { Fq4::ZERO } else { zmm_reduce_fq4(z_tx) };
    (r0, r1, tx)
}

/// Branchless AVX-512F Round-1 segment accumulator (4-bit nibbles into 4/4/16 ZMM buckets).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r1_seg_avx512(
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
    let mut b_r0 = [ZmmBucket::ZERO; 4];
    let mut b_r1 = [ZmmBucket::ZERO; 4];
    let mut b_t = [ZmmBucket::ZERO; 16];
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
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                zmm_add_bucket(br0_ptr.add(pat & 3), vr);
                zmm_add_bucket(br1_ptr.add(pat >> 2), vr);
                zmm_add_bucket(bt_ptr.add(pat), vt);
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

/// Branchless AVX-512F Round-2 segment accumulator (8-bit bytes into 16/16/256 ZMM buckets).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r2_seg_avx512(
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
    b_t: &mut [ZmmBucket; 256],
) {
    let mut b_r0 = [ZmmBucket::ZERO; 16];
    let mut b_r1 = [ZmmBucket::ZERO; 16];
    let zero = _mm512_setzero_si512();
    let bt_ptr = b_t.as_mut_ptr();
    for slot in 0..256 {
        _mm512_store_si512(bt_ptr.add(slot) as *mut __m512i, zero);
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
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                zmm_add_bucket(br0_ptr.add(byte & 0xf), vr);
                zmm_add_bucket(br1_ptr.add(byte >> 4), vr);
                zmm_add_bucket(bt_ptr.add(byte), vt);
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

/// Scratch buffers for AVX-512F Round-3 full-bucketed evaluation (`~68 KB` per worker).
pub(crate) struct R3ZmmScratch {
    bt0: Box<[ZmmBucket; 256]>,
    bt1: Box<[ZmmBucket; 256]>,
    c_ll: Box<[ZmmBucket; 136]>,
    c_hh: Box<[ZmmBucket; 136]>,
    c_lh: Box<[ZmmBucket; 256]>,
}

impl R3ZmmScratch {
    pub(crate) fn new() -> Self {
        Self {
            bt0: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            bt1: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            c_ll: vec![ZmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_hh: vec![ZmmBucket::ZERO; 136].into_boxed_slice().try_into().ok().unwrap(),
            c_lh: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
        }
    }
}

/// Branchless AVX-512F Round-3 segment evaluator returning `(seg_l0, seg_l1, q0, q1, d2)`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r3_seg_avx512<P: ExtProdAcc<Fq4>>(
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
    sc: &mut R3ZmmScratch,
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0_lo = [ZmmBucket::ZERO; 16];
    let mut br0_hi = [ZmmBucket::ZERO; 16];
    let mut br1_lo = [ZmmBucket::ZERO; 16];
    let mut br1_hi = [ZmmBucket::ZERO; 16];

    let zero = _mm512_setzero_si512();
    let bt0_ptr = sc.bt0.as_mut_ptr();
    let bt1_ptr = sc.bt1.as_mut_ptr();
    let cll_ptr = sc.c_ll.as_mut_ptr();
    let chh_ptr = sc.c_hh.as_mut_ptr();
    let clh_ptr = sc.c_lh.as_mut_ptr();
    for b in 0..256 {
        _mm512_store_si512(bt0_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(bt1_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(clh_ptr.add(b) as *mut __m512i, zero);
    }
    for k in 0..136 {
        _mm512_store_si512(cll_ptr.add(k) as *mut __m512i, zero);
        _mm512_store_si512(chh_ptr.add(k) as *mut __m512i, zero);
    }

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
                    let vr = zmm_from_fq4(rho_ptr.add(lo_base + t));
                    let vt = zmm_from_fq4(tau_ptr.add(lo_base + t));
                    let lo0 = b0 & 0xf;
                    let hi0 = b0 >> 4;
                    let lo1 = b1 & 0xf;
                    let hi1 = b1 >> 4;
                    zmm_add_bucket(br0_lo_ptr.add(lo0), vr);
                    zmm_add_bucket(br0_hi_ptr.add(hi0), vr);
                    zmm_add_bucket(br1_lo_ptr.add(lo1), vr);
                    zmm_add_bucket(br1_hi_ptr.add(hi1), vr);
                    zmm_add_bucket(bt0_ptr.add(b0), vt);
                    zmm_add_bucket(bt1_ptr.add(b1), vt);
                    zmm_add_bucket(cll_ptr.add(tri16_idx(lo0, lo1)), vt);
                    zmm_add_bucket(chh_ptr.add(tri16_idx(hi0, hi1)), vt);
                    zmm_add_bucket(clh_ptr.add((lo0 << 4) | hi1), vt);
                    zmm_add_bucket(clh_ptr.add((lo1 << 4) | hi0), vt);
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
    let mut t_lo = [ZmmBucket::ZERO; 16];
    let mut t_hi = [ZmmBucket::ZERO; 16];
    let t_lo_ptr = t_lo.as_mut_ptr();
    let t_hi_ptr = t_hi.as_mut_ptr();
    for b in 1..255 {
        let lo_n = b & 0xf;
        let hi_n = b >> 4;
        let v0 = _mm512_load_si512(bt0_ptr.add(b) as *const __m512i);
        let v1 = _mm512_load_si512(bt1_ptr.add(b) as *const __m512i);
        let mut s = zero;
        if !zmm_is_zero(v0) {
            seg_q0.mac(lut8_q[b], zmm_reduce_fq4(v0));
            s = v0;
        }
        if !zmm_is_zero(v1) {
            seg_q1.mac(lut8_q[b], zmm_reduce_fq4(v1));
            s = _mm512_add_epi64(s, v1);
        }
        if !zmm_is_zero(s) {
            zmm_add_bucket(t_lo_ptr.add(lo_n), s);
            zmm_add_bucket(t_hi_ptr.add(hi_n), s);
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

/// Scratch buffers for AVX-512F Round-4 bucketed evaluation (`96 KB` for Q0/Q1, optional `130 KB` for C01).
pub(crate) struct R4ZmmScratch {
    bt_lo: Box<[ZmmBucket; 256]>,
    bt_hi: Box<[ZmmBucket; 256]>,
    q_cross: Box<[[ZmmBucket; 256]; 4]>,
    c_diag: Option<Box<[[ZmmBucket; 136]; 4]>>,
    c_off: Option<Box<[[ZmmBucket; 256]; 6]>>,
}

impl R4ZmmScratch {
    pub(crate) fn new(need_c01: bool) -> Self {
        Self {
            bt_lo: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            bt_hi: vec![ZmmBucket::ZERO; 256].into_boxed_slice().try_into().ok().unwrap(),
            q_cross: vec![[ZmmBucket::ZERO; 256]; 4].into_boxed_slice().try_into().ok().unwrap(),
            c_diag: if need_c01 {
                Some(vec![[ZmmBucket::ZERO; 136]; 4].into_boxed_slice().try_into().ok().unwrap())
            } else {
                None
            },
            c_off: if need_c01 {
                Some(vec![[ZmmBucket::ZERO; 256]; 6].into_boxed_slice().try_into().ok().unwrap())
            } else {
                None
            },
        }
    }
}

/// Branchless AVX-512F Round-4 halfword quadratic evaluator (`Q` and optional `T`).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn r4_halfword_quad_avx512<P: ExtProdAcc<Fq4>>(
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
    bt_lo: &mut [ZmmBucket; 256],
    bt_hi: &mut [ZmmBucket; 256],
    q_cross: &mut [[ZmmBucket; 256]; 4],
) -> (Fq4, Fq4) {
    let zero = _mm512_setzero_si512();
    let bt_lo_ptr = bt_lo.as_mut_ptr();
    let bt_hi_ptr = bt_hi.as_mut_ptr();
    for b in 0..256 {
        _mm512_store_si512(bt_lo_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(bt_hi_ptr.add(b) as *mut __m512i, zero);
    }
    let q0_ptr = q_cross[0].as_mut_ptr();
    let q1_ptr = q_cross[1].as_mut_ptr();
    let q2_ptr = q_cross[2].as_mut_ptr();
    let q3_ptr = q_cross[3].as_mut_ptr();
    for b in 0..256 {
        _mm512_store_si512(q0_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(q1_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(q2_ptr.add(b) as *mut __m512i, zero);
        _mm512_store_si512(q3_ptr.add(b) as *mut __m512i, zero);
    }

    let tau_ptr = tau_lo.as_ptr();
    for j in j_start..seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let h = ((raw >> (32 * (j & 1) + half_shift)) & 0xffff) as usize;
        if h != 0 {
            let vt = zmm_from_fq4(tau_ptr.add(j & mask));
            let a0 = h & 0xff;
            let a1 = h >> 8;
            let n0 = (a0 & 0xf) << 4;
            let n1 = (a0 >> 4) << 4;
            let n2 = a1 & 0xf;
            let n3 = a1 >> 4;
            zmm_add_bucket(bt_lo_ptr.add(a0), vt);
            zmm_add_bucket(bt_hi_ptr.add(a1), vt);
            zmm_add_bucket(q0_ptr.add(n0 | n2), vt);
            zmm_add_bucket(q1_ptr.add(n0 | n3), vt);
            zmm_add_bucket(q2_ptr.add(n1 | n2), vt);
            zmm_add_bucket(q3_ptr.add(n1 | n3), vt);
        }
    }

    let mut seg_q = P::default();
    let mut t_w = [[ZmmBucket::ZERO; 16]; 4];
    for b in 1..256 {
        let v_lo = _mm512_load_si512(bt_lo_ptr.add(b) as *const __m512i);
        if !zmm_is_zero(v_lo) {
            seg_q.mac(lut_lo_q[b], zmm_reduce_fq4(v_lo));
            if need_t {
                zmm_add_bucket(t_w[0].as_mut_ptr().add(b & 0xf), v_lo);
                zmm_add_bucket(t_w[1].as_mut_ptr().add(b >> 4), v_lo);
            }
        }
        let v_hi = _mm512_load_si512(bt_hi_ptr.add(b) as *const __m512i);
        if !zmm_is_zero(v_hi) {
            seg_q.mac(lut_hi_q[b], zmm_reduce_fq4(v_hi));
            if need_t {
                zmm_add_bucket(t_w[2].as_mut_ptr().add(b & 0xf), v_hi);
                zmm_add_bucket(t_w[3].as_mut_ptr().add(b >> 4), v_hi);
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

/// Branchless AVX-512F Round-4 cross-term `C01` evaluator.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn r4_c01_avx512<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    prod_diag: &[[Fq4; 120]; 4],
    prod_off: &[[Fq4; 256]; 6],
    c_diag: &mut [[ZmmBucket; 136]; 4],
    c_off: &mut [[ZmmBucket; 256]; 6],
) -> Fq4 {
    let zero = _mm512_setzero_si512();
    for p in 0..4 {
        let ptr = c_diag[p].as_mut_ptr();
        for k in 0..136 {
            _mm512_store_si512(ptr.add(k) as *mut __m512i, zero);
        }
    }
    for pq in 0..6 {
        let ptr = c_off[pq].as_mut_ptr();
        for k in 0..256 {
            _mm512_store_si512(ptr.add(k) as *mut __m512i, zero);
        }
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
            let vt = zmm_from_fq4(tau_ptr.add(j & mask));
            let n0 = h0 & 0xf;
            let n1 = (h0 >> 4) & 0xf;
            let n2 = (h0 >> 8) & 0xf;
            let n3 = h0 >> 12;
            let m0 = h1 & 0xf;
            let m1 = (h1 >> 4) & 0xf;
            let m2 = (h1 >> 8) & 0xf;
            let m3 = h1 >> 12;

            zmm_add_bucket(d0.add(tri16_idx(n0, m0)), vt);
            zmm_add_bucket(d1.add(tri16_idx(n1, m1)), vt);
            zmm_add_bucket(d2.add(tri16_idx(n2, m2)), vt);
            zmm_add_bucket(d3.add(tri16_idx(n3, m3)), vt);

            zmm_add_bucket(o0.add((n0 << 4) | m1), vt);
            zmm_add_bucket(o0.add((m0 << 4) | n1), vt);
            zmm_add_bucket(o1.add((n0 << 4) | m2), vt);
            zmm_add_bucket(o1.add((m0 << 4) | n2), vt);
            zmm_add_bucket(o2.add((n0 << 4) | m3), vt);
            zmm_add_bucket(o2.add((m0 << 4) | n3), vt);
            zmm_add_bucket(o3.add((n1 << 4) | m2), vt);
            zmm_add_bucket(o3.add((m1 << 4) | n2), vt);
            zmm_add_bucket(o4.add((n1 << 4) | m3), vt);
            zmm_add_bucket(o4.add((m1 << 4) | n3), vt);
            zmm_add_bucket(o5.add((n2 << 4) | m3), vt);
            zmm_add_bucket(o5.add((m2 << 4) | n3), vt);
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

/// AVX-512F Round-4 segment evaluator returning `(seg_l0, seg_l1, q0, q1, d2)`.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r4_seg_avx512<P: ExtProdAcc<Fq4>>(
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
    sc: &mut R4ZmmScratch,
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0 = [[ZmmBucket::ZERO; 16]; 4];
    let mut br1 = [[ZmmBucket::ZERO; 16]; 4];
    let mut seg_d2_direct = P::default();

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
            let vr = zmm_from_fq4(rho_ptr.add(lo_idx));
            if h0 != 0 {
                zmm_add_bucket(r0p0.add(h0 & 0xf), vr);
                zmm_add_bucket(r0p1.add((h0 >> 4) & 0xf), vr);
                zmm_add_bucket(r0p2.add((h0 >> 8) & 0xf), vr);
                zmm_add_bucket(r0p3.add(h0 >> 12), vr);
            }
            if h1 != 0 {
                zmm_add_bucket(r1p0.add(h1 & 0xf), vr);
                zmm_add_bucket(r1p1.add((h1 >> 4) & 0xf), vr);
                zmm_add_bucket(r1p2.add((h1 >> 8) & 0xf), vr);
                zmm_add_bucket(r1p3.add(h1 >> 12), vr);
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

    let (q0_v, t0_v) = r4_halfword_quad_avx512::<P>(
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
    let (q1_v, t1_v) = r4_halfword_quad_avx512::<P>(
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
        let c01_v = r4_c01_avx512::<P>(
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

/// AVX-512F Round-5 segment evaluator (branchless ZMM nibble buckets for `L0/L1` + `P` for `Q0/Q1/D2`).
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_avx512<P: ExtProdAcc<Fq4>>(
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
    let mut br0 = [[ZmmBucket::ZERO; 16]; 8];
    let mut br1 = [[ZmmBucket::ZERO; 16]; 8];
    let mut seg_q0 = P::default();
    let mut seg_q1 = P::default();
    let mut seg_d2 = P::default();
    let rho_ptr = rho_lo.as_ptr();

    for j in j_start..seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let vr = zmm_from_fq4(rho_ptr.add(lo_idx));
            let et_l = *tau_lo.get_unchecked(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u0 & 0xff) as usize]
                    .add(l1r[((u0 >> 8) & 0xff) as usize])
                    .add(l2r[((u0 >> 16) & 0xff) as usize])
                    .add(l3r[(u0 >> 24) as usize])
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u1;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br1[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u1 & 0xff) as usize]
                    .add(l1r[((u1 >> 8) & 0xff) as usize])
                    .add(l2r[((u1 >> 16) & 0xff) as usize])
                    .add(l3r[(u1 >> 24) as usize])
            };
            if u0 != 0 && u0 != u32::MAX {
                seg_q0.mac(et_l, b0.square().sub(b0));
            }
            if u1 != 0 && u1 != u32::MAX {
                seg_q1.mac(et_l, b1.square().sub(b1));
            }
            if u0 != u1 {
                let d = b1.sub(b0);
                seg_d2.mac(et_l, d.square());
            }
        }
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
    (seg_l0.reduce(), seg_l1.reduce(), seg_q0.reduce(), seg_q1.reduce(), seg_d2.reduce())
}

// ============================================================================
// AVX-512IFMA 8-wide SoA F_{q^4} arithmetic and segment kernels (R5, R6, R7+)
// ============================================================================

const P: u64 = crate::field::P;
const EPSILON: u64 = (1u64 << 32) + 31;
const MASK52: u64 = (1u64 << 52) - 1;
const K104: u64 = (1u64 << 45) + 7936;
const IFMA_FLUSH_LIMIT: u32 = 512;

/// Eight `F_{q^4}` elements in Structure-of-Arrays power basis of `v` (`v^4 = 3`):
/// `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`, each coordinate canonical in `[0, P)`.
type Fq4x8 = [__m512i; 4];

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_f8(x: __m512i, y: __m512i, v_eps: __m512i, v_p: __m512i) -> __m512i {
    let s = _mm512_add_epi64(x, y);
    let c = _mm512_cmplt_epu64_mask(s, x);
    let s = _mm512_mask_add_epi64(s, c, s, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s, v_p);
    _mm512_mask_sub_epi64(s, ge, s, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn add_lazy_f8(u: __m512i, t_canon: __m512i, v_eps: __m512i) -> __m512i {
    let s = _mm512_add_epi64(u, t_canon);
    let c = _mm512_cmplt_epu64_mask(s, u);
    _mm512_mask_add_epi64(s, c, s, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn sub_f8(x: __m512i, y: __m512i, v_eps: __m512i) -> __m512i {
    let d = _mm512_sub_epi64(x, y);
    let b = _mm512_cmplt_epu64_mask(x, y);
    _mm512_mask_sub_epi64(d, b, d, v_eps)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn mul_eta_f8(x: __m512i, v_eps: __m512i, v_p: __m512i) -> __m512i {
    let two = add_f8(x, x, v_eps, v_p);
    add_f8(two, x, v_eps, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_add(a: Fq4x8, b: Fq4x8, v_eps: __m512i, v_p: __m512i) -> Fq4x8 {
    [
        add_f8(a[0], b[0], v_eps, v_p),
        add_f8(a[1], b[1], v_eps, v_p),
        add_f8(a[2], b[2], v_eps, v_p),
        add_f8(a[3], b[3], v_eps, v_p),
    ]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fq4x8_sub(a: Fq4x8, b: Fq4x8, v_eps: __m512i) -> Fq4x8 {
    [
        sub_f8(a[0], b[0], v_eps),
        sub_f8(a[1], b[1], v_eps),
        sub_f8(a[2], b[2], v_eps),
        sub_f8(a[3], b[3], v_eps),
    ]
}

/// Load 8 consecutive `Fq4` elements (memory layout `[c0.c0, c0.c1, c1.c0, c1.c1]`) into
/// SoA power basis `[p0, p1, p2, p3] = [c0.c0, c1.c0, c0.c1, c1.c1]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_zmm4_to_fq4x8(
    z0: __m512i,
    z1: __m512i,
    z2: __m512i,
    z3: __m512i,
    idx01: __m512i,
    idx23: __m512i,
) -> Fq4x8 {
    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    let p0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let p2 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
    let p1 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let p3 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
    [p0, p1, p2, p3]
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8(ptr: *const Fq4, idx01: __m512i, idx23: __m512i) -> Fq4x8 {
    let p = ptr as *const u64;
    let z0 = _mm512_loadu_si512(p as *const __m512i);
    let z1 = _mm512_loadu_si512(p.add(8) as *const __m512i);
    let z2 = _mm512_loadu_si512(p.add(16) as *const __m512i);
    let z3 = _mm512_loadu_si512(p.add(24) as *const __m512i);
    transpose_zmm4_to_fq4x8(z0, z1, z2, z3, idx01, idx23)
}

/// Store 8 `Fq4` elements from SoA power basis `[p0, p1, p2, p3]` into contiguous memory
/// layout `[c0.c0, c0.c1, c1.c0, c1.c1]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_fq4x8(ptr: *mut Fq4, v: Fq4x8) {
    let p = ptr as *mut u64;
    // Interleave (p0, p2) = (c0.c0, c0.c1) and (p1, p3) = (c1.c0, c1.c1) per 128-bit lane.
    let lo_c0 = _mm512_unpacklo_epi64(v[0], v[2]); // [e0.c0, e2.c0, e4.c0, e6.c0]
    let hi_c0 = _mm512_unpackhi_epi64(v[0], v[2]); // [e1.c0, e3.c0, e5.c0, e7.c0]
    let lo_c1 = _mm512_unpacklo_epi64(v[1], v[3]); // [e0.c1, e2.c1, e4.c1, e6.c1]
    let hi_c1 = _mm512_unpackhi_epi64(v[1], v[3]); // [e1.c1, e3.c1, e5.c1, e7.c1]

    // Combine c0 and c1 into full 256-bit Fq4s in 128-bit pairs.
    let a0 = _mm512_shuffle_i64x2::<0x44>(lo_c0, lo_c1); // [e0.c0, e2.c0, e0.c1, e2.c1]
    let a1 = _mm512_shuffle_i64x2::<0x44>(hi_c0, hi_c1); // [e1.c0, e3.c0, e1.c1, e3.c1]
    let a2 = _mm512_shuffle_i64x2::<0xEE>(lo_c0, lo_c1); // [e4.c0, e6.c0, e4.c1, e6.c1]
    let a3 = _mm512_shuffle_i64x2::<0xEE>(hi_c0, hi_c1); // [e5.c0, e7.c0, e5.c1, e7.c1]

    let e0 = _mm512_shuffle_i64x2::<0x88>(a0, a1); // [e0.c0, e0.c1, e1.c0, e1.c1]
    let e2 = _mm512_shuffle_i64x2::<0xDD>(a0, a1); // [e2.c0, e2.c1, e3.c0, e3.c1]
    let e4 = _mm512_shuffle_i64x2::<0x88>(a2, a3); // [e4.c0, e4.c1, e5.c0, e5.c1]
    let e6 = _mm512_shuffle_i64x2::<0xDD>(a2, a3); // [e6.c0, e6.c1, e7.c0, e7.c1]

    _mm512_storeu_si512(p as *mut __m512i, e0);
    _mm512_storeu_si512(p.add(8) as *mut __m512i, e2);
    _mm512_storeu_si512(p.add(16) as *mut __m512i, e4);
    _mm512_storeu_si512(p.add(24) as *mut __m512i, e6);
}

/// De-interleave two contiguous 8-element SoA batches `(f0, f1)` representing 16 elements
/// `e0..e15` into `(even, odd)` = `([e0,e2,...,e14], [e1,e3,...,e15])`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn deinterleave_fq4x8(
    f0: Fq4x8,
    f1: Fq4x8,
    idx_even: __m512i,
    idx_odd: __m512i,
) -> (Fq4x8, Fq4x8) {
    let ev = [
        _mm512_permutex2var_epi64(f0[0], idx_even, f1[0]),
        _mm512_permutex2var_epi64(f0[1], idx_even, f1[1]),
        _mm512_permutex2var_epi64(f0[2], idx_even, f1[2]),
        _mm512_permutex2var_epi64(f0[3], idx_even, f1[3]),
    ];
    let od = [
        _mm512_permutex2var_epi64(f0[0], idx_odd, f1[0]),
        _mm512_permutex2var_epi64(f0[1], idx_odd, f1[1]),
        _mm512_permutex2var_epi64(f0[2], idx_odd, f1[2]),
        _mm512_permutex2var_epi64(f0[3], idx_odd, f1[3]),
    ];
    (ev, od)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_mac_3limb(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    u0: __m512i,
    u1: __m512i,
    v0: __m512i,
    v1: __m512i,
) {
    *r0 = _mm512_madd52lo_epu64(*r0, u0, v0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, v0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, v1);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, v1);
    *r1 = _mm512_madd52lo_epu64(*r1, u1, v0);
    *r2 = _mm512_madd52hi_epu64(*r2, u1, v0);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, v1);
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn ifma_sqr_3limb(
    r0: &mut __m512i,
    r1: &mut __m512i,
    r2: &mut __m512i,
    u0: __m512i,
    u1: __m512i,
) {
    let u1_x2 = _mm512_add_epi64(u1, u1);
    *r0 = _mm512_madd52lo_epu64(*r0, u0, u0);
    *r1 = _mm512_madd52hi_epu64(*r1, u0, u0);
    *r1 = _mm512_madd52lo_epu64(*r1, u0, u1_x2);
    *r2 = _mm512_madd52hi_epu64(*r2, u0, u1_x2);
    *r2 = _mm512_madd52lo_epu64(*r2, u1, u1);
}

/// Reduce 8 lanes of `r0 + r1 * 2^52 + r2 * 2^104` modulo `P` into canonical `[0, P)`.
/// Valid for sums of up to 4 products of `< 2^64` operands (`r0, r1 < 2^56`, `r2 < 2^30`).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn reduce3_f8(
    r0: __m512i,
    r1: __m512i,
    r2: __m512i,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> __m512i {
    let zero = _mm512_setzero_si512();
    let t0 = _mm512_madd52lo_epu64(r0, r2, v_k104);
    let t1 = _mm512_madd52hi_epu64(r1, r2, v_k104);
    let t1 = _mm512_add_epi64(t1, _mm512_srli_epi64::<52>(t0));
    let t0 = _mm512_and_si512(t0, v_mask52);

    let lo64 = _mm512_or_si512(t0, _mm512_slli_epi64::<52>(t1));
    let hi = _mm512_srli_epi64::<12>(t1);

    let e0 = _mm512_madd52lo_epu64(zero, hi, v_eps);
    let e1 = _mm512_madd52hi_epu64(zero, hi, v_eps);
    let e_lo64 = _mm512_or_si512(e0, _mm512_slli_epi64::<52>(e1));
    let e_hi = _mm512_srli_epi64::<12>(e1);

    let s1 = _mm512_add_epi64(lo64, e_lo64);
    let c1 = _mm512_cmplt_epu64_mask(s1, lo64);
    let hi2 = _mm512_mask_add_epi64(e_hi, c1, e_hi, v_one);

    let fold2 = _mm512_madd52lo_epu64(zero, hi2, v_eps);
    let s2 = _mm512_add_epi64(s1, fold2);
    let c2 = _mm512_cmplt_epu64_mask(s2, s1);
    let s3 = _mm512_mask_add_epi64(s2, c2, s2, v_eps);
    let ge = _mm512_cmpge_epu64_mask(s3, v_p);
    _mm512_mask_sub_epi64(s3, ge, s3, v_p)
}

/// 8-wide IFMA `Fq4::square` using the 10-product lazy formula (4 modular reductions total).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_square(
    p: Fq4x8,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let d0 = add_f8(p[0], p[0], v_eps, v_p);
    let d1 = add_f8(p[1], p[1], v_eps, v_p);
    let d2 = add_f8(p[2], p[2], v_eps, v_p);
    let t2 = mul_eta_f8(p[2], v_eps, v_p);
    let t3 = mul_eta_f8(p[3], v_eps, v_p);

    let p0l = _mm512_and_si512(p[0], v_mask52);
    let p0h = _mm512_srli_epi64::<52>(p[0]);
    let p1l = _mm512_and_si512(p[1], v_mask52);
    let p1h = _mm512_srli_epi64::<52>(p[1]);
    let p2l = _mm512_and_si512(p[2], v_mask52);
    let p2h = _mm512_srli_epi64::<52>(p[2]);
    let p3l = _mm512_and_si512(p[3], v_mask52);
    let p3h = _mm512_srli_epi64::<52>(p[3]);

    let d0l = _mm512_and_si512(d0, v_mask52);
    let d0h = _mm512_srli_epi64::<52>(d0);
    let d1l = _mm512_and_si512(d1, v_mask52);
    let d1h = _mm512_srli_epi64::<52>(d1);
    let d2l = _mm512_and_si512(d2, v_mask52);
    let d2h = _mm512_srli_epi64::<52>(d2);
    let t2l = _mm512_and_si512(t2, v_mask52);
    let t2h = _mm512_srli_epi64::<52>(t2);
    let t3l = _mm512_and_si512(t3, v_mask52);
    let t3h = _mm512_srli_epi64::<52>(t3);

    let z = _mm512_setzero_si512();

    // r0 = p0*p0 + d1*t3 + p2*t2
    let (mut a0, mut a1, mut a2) = (z, z, z);
    ifma_sqr_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, d1l, d1h, t3l, t3h);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, t2l, t2h);
    let r0 = reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r1 = d0*p1 + d2*t3
    let (mut b0, mut b1, mut b2) = (z, z, z);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, d0l, d0h, p1l, p1h);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, d2l, d2h, t3l, t3h);
    let r1 = reduce3_f8(b0, b1, b2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r2 = d0*p2 + p1*p1 + p3*t3
    let (mut c0, mut c1, mut c2) = (z, z, z);
    ifma_mac_3limb(&mut c0, &mut c1, &mut c2, d0l, d0h, p2l, p2h);
    ifma_sqr_3limb(&mut c0, &mut c1, &mut c2, p1l, p1h);
    ifma_mac_3limb(&mut c0, &mut c1, &mut c2, p3l, p3h, t3l, t3h);
    let r2 = reduce3_f8(c0, c1, c2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r3 = d0*p3 + d1*p2
    let (mut e0, mut e1, mut e2) = (z, z, z);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, d0l, d0h, p3l, p3h);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, d1l, d1h, p2l, p2h);
    let r3 = reduce3_f8(e0, e1, e2, v_mask52, v_k104, v_eps, v_p, v_one);

    [r0, r1, r2, r3]
}

/// Pre-split broadcast of a scalar `Fq4` constant `q` (and `3*q1, 3*q2, 3*q3`) for 8-wide IFMA
/// multiplication `p * q`.
struct Fq4ConstIfma {
    ql: [__m512i; 4],
    qh: [__m512i; 4],
    q3l: [__m512i; 4],
    q3h: [__m512i; 4],
}

impl Fq4ConstIfma {
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn new(q: Fq4) -> Self {
        let vals = [q.c0.c0.0, q.c1.c0.0, q.c0.c1.0, q.c1.c1.0];
        let vals3 = [
            F(vals[0]).mul_eta().0,
            F(vals[1]).mul_eta().0,
            F(vals[2]).mul_eta().0,
            F(vals[3]).mul_eta().0,
        ];
        Self {
            ql: core::array::from_fn(|k| _mm512_set1_epi64((vals[k] & MASK52) as i64)),
            qh: core::array::from_fn(|k| _mm512_set1_epi64((vals[k] >> 52) as i64)),
            q3l: core::array::from_fn(|k| _mm512_set1_epi64((vals3[k] & MASK52) as i64)),
            q3h: core::array::from_fn(|k| _mm512_set1_epi64((vals3[k] >> 52) as i64)),
        }
    }
}

/// 8-wide IFMA multiplication of `p` by a broadcast constant `c` (4 modular reductions total).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
unsafe fn fq4x8_mul_const(
    p: Fq4x8,
    c: &Fq4ConstIfma,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    let p0l = _mm512_and_si512(p[0], v_mask52);
    let p0h = _mm512_srli_epi64::<52>(p[0]);
    let p1l = _mm512_and_si512(p[1], v_mask52);
    let p1h = _mm512_srli_epi64::<52>(p[1]);
    let p2l = _mm512_and_si512(p[2], v_mask52);
    let p2h = _mm512_srli_epi64::<52>(p[2]);
    let p3l = _mm512_and_si512(p[3], v_mask52);
    let p3h = _mm512_srli_epi64::<52>(p[3]);

    let z = _mm512_setzero_si512();

    // r0 = p0*q0 + p1*3q3 + p2*3q2 + p3*3q1
    let (mut a0, mut a1, mut a2) = (z, z, z);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p1l, p1h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, c.q3l[2], c.q3h[2]);
    ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p3l, p3h, c.q3l[1], c.q3h[1]);
    let r0 = reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r1 = p0*q1 + p1*q0 + p2*3q3 + p3*3q2
    let (mut b0, mut b1, mut b2) = (z, z, z);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p0l, p0h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p1l, p1h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p2l, p2h, c.q3l[3], c.q3h[3]);
    ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p3l, p3h, c.q3l[2], c.q3h[2]);
    let r1 = reduce3_f8(b0, b1, b2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r2 = p0*q2 + p1*q1 + p2*q0 + p3*3q3
    let (mut d0, mut d1, mut d2) = (z, z, z);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p0l, p0h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p1l, p1h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p2l, p2h, c.ql[0], c.qh[0]);
    ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p3l, p3h, c.q3l[3], c.q3h[3]);
    let r2 = reduce3_f8(d0, d1, d2, v_mask52, v_k104, v_eps, v_p, v_one);

    // r3 = p0*q3 + p1*q2 + p2*q1 + p3*q0
    let (mut e0, mut e1, mut e2) = (z, z, z);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p0l, p0h, c.ql[3], c.qh[3]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p1l, p1h, c.ql[2], c.qh[2]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p2l, p2h, c.ql[1], c.qh[1]);
    ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p3l, p3h, c.ql[0], c.qh[0]);
    let r3 = reduce3_f8(e0, e1, e2, v_mask52, v_k104, v_eps, v_p, v_one);

    [r0, r1, r2, r3]
}

/// 8-wide AVX-512IFMA Karatsuba-9 product accumulator (`sum_i a_i * b_i` in `F_{q^4}`).
///
/// Each channel accumulates 8 parallel 52-bit radix-3 products via 7 IFMA instructions (63 IFMAs
/// per 8 `Fq4` MACs) and flushes every `512` batches (`4096` terms) into canonical `F` sums.
#[repr(C, align(64))]
struct IfmaFq4ProdAcc {
    a0: [[u64; 8]; 9],
    a1: [[u64; 8]; 9],
    a2: [[u64; 8]; 9],
    flushed: [F; 9],
    count: u32,
}

impl IfmaFq4ProdAcc {
    #[inline]
    fn new() -> Self {
        Self {
            a0: [[0u64; 8]; 9],
            a1: [[0u64; 8]; 9],
            a2: [[0u64; 8]; 9],
            flushed: [F::ZERO; 9],
            count: 0,
        }
    }

    #[inline(never)]
    fn flush(&mut self) {
        for ch in 0..9 {
            let mut sum = 0u128;
            for lane in 0..8 {
                sum += (self.a0[ch][lane] as u128)
                    + ((self.a1[ch][lane] as u128) << 52)
                    + (self.a2[ch][lane] as u128) * (K104 as u128);
            }
            self.flushed[ch] = self.flushed[ch].add(F(reduce128_pub(sum)));
            self.a0[ch] = [0u64; 8];
            self.a1[ch] = [0u64; 8];
            self.a2[ch] = [0u64; 8];
        }
        self.count = 0;
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac8(&mut self, a: Fq4x8, b: Fq4x8, v_mask52: __m512i, v_eps: __m512i) {
        let p0 = a[0];
        let p1 = a[1];
        let p2 = a[2];
        let p3 = a[3];
        let q0 = b[0];
        let q1 = b[1];
        let q2 = b[2];
        let q3 = b[3];

        let p01 = add_lazy_f8(p0, p1, v_eps);
        let p23 = add_lazy_f8(p2, p3, v_eps);
        let q01 = add_lazy_f8(q0, q1, v_eps);
        let q23 = add_lazy_f8(q2, q3, v_eps);
        let p02 = add_lazy_f8(p0, p2, v_eps);
        let q02 = add_lazy_f8(q0, q2, v_eps);
        let p13 = add_lazy_f8(p1, p3, v_eps);
        let q13 = add_lazy_f8(q1, q3, v_eps);
        let p0123 = add_lazy_f8(add_lazy_f8(p01, p2, v_eps), p3, v_eps);
        let q0123 = add_lazy_f8(add_lazy_f8(q01, q2, v_eps), q3, v_eps);

        let ps = [p0, p1, p01, p2, p3, p23, p02, p13, p0123];
        let qs = [q0, q1, q01, q2, q3, q23, q02, q13, q0123];

        for ch in 0..9 {
            let mut r0 = _mm512_load_si512(self.a0[ch].as_ptr() as *const __m512i);
            let mut r1 = _mm512_load_si512(self.a1[ch].as_ptr() as *const __m512i);
            let mut r2 = _mm512_load_si512(self.a2[ch].as_ptr() as *const __m512i);
            let ul = _mm512_and_si512(ps[ch], v_mask52);
            let uh = _mm512_srli_epi64::<52>(ps[ch]);
            let vl = _mm512_and_si512(qs[ch], v_mask52);
            let vh = _mm512_srli_epi64::<52>(qs[ch]);
            ifma_mac_3limb(&mut r0, &mut r1, &mut r2, ul, uh, vl, vh);
            _mm512_store_si512(self.a0[ch].as_mut_ptr() as *mut __m512i, r0);
            _mm512_store_si512(self.a1[ch].as_mut_ptr() as *mut __m512i, r1);
            _mm512_store_si512(self.a2[ch].as_mut_ptr() as *mut __m512i, r2);
        }

        self.count += 1;
        if self.count == IFMA_FLUSH_LIMIT {
            self.flush();
        }
    }

    #[inline]
    fn reduce(mut self) -> Fq4 {
        if self.count > 0 {
            self.flush();
        }
        let c = self.flushed;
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

/// Fast AVX-512F 8-byte LUT word decoder for Round 6 switchover (7 `vpaddq` + 1 reduction).
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn decode_word_avx512(w: u64, lut6: &[[Fq4; 256]; 8]) -> Fq4 {
    if w == 0 {
        return Fq4::ZERO;
    }
    let mut acc = zmm_from_fq4(&lut6[0][(w & 0xff) as usize]);
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[1][((w >> 8) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[2][((w >> 16) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[3][((w >> 24) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[4][((w >> 32) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[5][((w >> 40) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[6][((w >> 48) & 0xff) as usize]));
    acc = _mm512_add_epi64(acc, zmm_from_fq4(&lut6[7][(w >> 56) as usize]));
    zmm_reduce_fq4(acc)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn karatsuba9_expand(a: Fq4x8, v_eps: __m512i) -> [__m512i; 9] {
    let p0 = a[0];
    let p1 = a[1];
    let p2 = a[2];
    let p3 = a[3];
    let p01 = add_lazy_f8(p0, p1, v_eps);
    let p23 = add_lazy_f8(p2, p3, v_eps);
    let p02 = add_lazy_f8(p0, p2, v_eps);
    let p13 = add_lazy_f8(p1, p3, v_eps);
    let p0123 = add_lazy_f8(add_lazy_f8(p01, p2, v_eps), p3, v_eps);
    [p0, p1, p01, p2, p3, p23, p02, p13, p0123]
}

/// Accumulate `(u * v0, u * v1, u * v2)` into three `IfmaFq4ProdAcc`s while expanding and
/// limb-splitting the shared operand `u` only once.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn mac8_shared3(
    acc0: &mut IfmaFq4ProdAcc,
    acc1: &mut IfmaFq4ProdAcc,
    acc2: &mut IfmaFq4ProdAcc,
    u: Fq4x8,
    v0: Fq4x8,
    v1: Fq4x8,
    v2: Fq4x8,
    v_mask52: __m512i,
    v_eps: __m512i,
) {
    let us = karatsuba9_expand(u, v_eps);
    let qs0 = karatsuba9_expand(v0, v_eps);
    let qs1 = karatsuba9_expand(v1, v_eps);
    let qs2 = karatsuba9_expand(v2, v_eps);

    for ch in 0..9 {
        let ul = _mm512_and_si512(us[ch], v_mask52);
        let uh = _mm512_srli_epi64::<52>(us[ch]);

        let mut r00 = _mm512_load_si512(acc0.a0[ch].as_ptr() as *const __m512i);
        let mut r01 = _mm512_load_si512(acc0.a1[ch].as_ptr() as *const __m512i);
        let mut r02 = _mm512_load_si512(acc0.a2[ch].as_ptr() as *const __m512i);
        let v0l = _mm512_and_si512(qs0[ch], v_mask52);
        let v0h = _mm512_srli_epi64::<52>(qs0[ch]);
        ifma_mac_3limb(&mut r00, &mut r01, &mut r02, ul, uh, v0l, v0h);
        _mm512_store_si512(acc0.a0[ch].as_mut_ptr() as *mut __m512i, r00);
        _mm512_store_si512(acc0.a1[ch].as_mut_ptr() as *mut __m512i, r01);
        _mm512_store_si512(acc0.a2[ch].as_mut_ptr() as *mut __m512i, r02);

        let mut r10 = _mm512_load_si512(acc1.a0[ch].as_ptr() as *const __m512i);
        let mut r11 = _mm512_load_si512(acc1.a1[ch].as_ptr() as *const __m512i);
        let mut r12 = _mm512_load_si512(acc1.a2[ch].as_ptr() as *const __m512i);
        let v1l = _mm512_and_si512(qs1[ch], v_mask52);
        let v1h = _mm512_srli_epi64::<52>(qs1[ch]);
        ifma_mac_3limb(&mut r10, &mut r11, &mut r12, ul, uh, v1l, v1h);
        _mm512_store_si512(acc1.a0[ch].as_mut_ptr() as *mut __m512i, r10);
        _mm512_store_si512(acc1.a1[ch].as_mut_ptr() as *mut __m512i, r11);
        _mm512_store_si512(acc1.a2[ch].as_mut_ptr() as *mut __m512i, r12);

        let mut r20 = _mm512_load_si512(acc2.a0[ch].as_ptr() as *const __m512i);
        let mut r21 = _mm512_load_si512(acc2.a1[ch].as_ptr() as *const __m512i);
        let mut r22 = _mm512_load_si512(acc2.a2[ch].as_ptr() as *const __m512i);
        let v2l = _mm512_and_si512(qs2[ch], v_mask52);
        let v2h = _mm512_srli_epi64::<52>(qs2[ch]);
        ifma_mac_3limb(&mut r20, &mut r21, &mut r22, ul, uh, v2l, v2h);
        _mm512_store_si512(acc2.a0[ch].as_mut_ptr() as *mut __m512i, r20);
        _mm512_store_si512(acc2.a1[ch].as_mut_ptr() as *mut __m512i, r21);
        _mm512_store_si512(acc2.a2[ch].as_mut_ptr() as *mut __m512i, r22);
    }

    acc0.count += 1;
    if acc0.count == IFMA_FLUSH_LIMIT {
        acc0.flush();
    }
    acc1.count += 1;
    if acc1.count == IFMA_FLUSH_LIMIT {
        acc1.flush();
    }
    acc2.count += 1;
    if acc2.count == IFMA_FLUSH_LIMIT {
        acc2.flush();
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn r4_decode_word_b0(
    w: u64,
    llo: *const Fq4,
    lhi: *const Fq4,
    v_eps: __m512i,
    v_p: __m512i,
) -> __m512i {
    let lo = load_pair_zmm(llo.add((w & 0xff) as usize), llo.add(((w >> 32) & 0xff) as usize));
    let hi = load_pair_zmm(
        lhi.add(((w >> 8) & 0xff) as usize),
        lhi.add(((w >> 40) & 0xff) as usize),
    );
    add_f8(lo, hi, v_eps, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn r4_decode_word_b1(
    w: u64,
    llo: *const Fq4,
    lhi: *const Fq4,
    v_eps: __m512i,
    v_p: __m512i,
) -> __m512i {
    let lo = load_pair_zmm(
        llo.add(((w >> 16) & 0xff) as usize),
        llo.add(((w >> 48) & 0xff) as usize),
    );
    let hi = load_pair_zmm(
        lhi.add(((w >> 24) & 0xff) as usize),
        lhi.add((w >> 56) as usize),
    );
    add_f8(lo, hi, v_eps, v_p)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn r4_add_lin_pair(
    pair: u32,
    vr: __m512i,
    br0: &mut [[ZmmBucket; 16]; 4],
    br1: &mut [[ZmmBucket; 16]; 4],
) {
    let h0 = (pair & 0xffff) as usize;
    let h1 = (pair >> 16) as usize;
    if h0 != 0 {
        zmm_add_bucket(br0[0].as_mut_ptr().add(h0 & 0xf), vr);
        zmm_add_bucket(br0[1].as_mut_ptr().add((h0 >> 4) & 0xf), vr);
        zmm_add_bucket(br0[2].as_mut_ptr().add((h0 >> 8) & 0xf), vr);
        zmm_add_bucket(br0[3].as_mut_ptr().add(h0 >> 12), vr);
    }
    if h1 != 0 {
        zmm_add_bucket(br1[0].as_mut_ptr().add(h1 & 0xf), vr);
        zmm_add_bucket(br1[1].as_mut_ptr().add((h1 >> 4) & 0xf), vr);
        zmm_add_bucket(br1[2].as_mut_ptr().add((h1 >> 8) & 0xf), vr);
        zmm_add_bucket(br1[3].as_mut_ptr().add(h1 >> 12), vr);
    }
}

/// Single-pass 8-wide AVX-512IFMA Round-4 segment evaluator: accumulates `L0/L1` into L1D-resident
/// ZMM nibble buckets (`8 KiB`), decodes 16-bit halfword pairs `(h0, h1)` from L1D-resident byte
/// LUTs `(lut_lo, lut_hi)` directly into SoA registers, and evaluates `(Q0, Q1, D2)` via 3-square
/// finite differences and `mac8_shared3`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r4_seg_ifma<P: ExtProdAcc<Fq4>>(
    plane: &[u64],
    rho_lo: &[Fq4],
    tau_lo: &[Fq4],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    lut_lo: &[Fq4; 256],
    lut_hi: &[Fq4; 256],
    w_nib: &[[Fq4; 16]; 4],
) -> (Fq4, Fq4, Fq4, Fq4, Fq4) {
    let mut br0 = [[ZmmBucket::ZERO; 16]; 4];
    let mut br1 = [[ZmmBucket::ZERO; 16]; 4];
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_q1 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let llo = lut_lo.as_ptr();
    let lhi = lut_hi.as_ptr();

    let mut j = j_start;
    if (j & 1) != 0 && j < seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let pair = ((raw >> 32) & 0xffff_ffff) as u32;
        if pair != 0 {
            let lo_idx = j & mask;
            r4_add_lin_pair(pair, zmm_from_fq4(rho_ptr.add(lo_idx)), &mut br0, &mut br1);
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 && h0 != 0xffff {
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if h1 != 0 && h1 != 0xffff {
                tail_q1.mac(et_l, b1.square().sub(b1));
            }
            if h0 != h1 {
                let d = b1.sub(b0);
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    while j + 8 <= seg_end {
        let wi = j >> 1;
        let w0 = *plane.get_unchecked(wi);
        let w1 = *plane.get_unchecked(wi + 1);
        let w2 = *plane.get_unchecked(wi + 2);
        let w3 = *plane.get_unchecked(wi + 3);
        if (w0 | w1 | w2 | w3) != 0 {
            let lo_base = j & mask;
            debug_assert!(lo_base + 8 <= rho_lo.len() && lo_base + 8 <= tau_lo.len());
            for (i, w) in [w0, w1, w2, w3].into_iter().enumerate() {
                if w != 0 {
                    let p_ev = w as u32;
                    let p_od = (w >> 32) as u32;
                    if p_ev != 0 {
                        r4_add_lin_pair(
                            p_ev,
                            zmm_from_fq4(rho_ptr.add(lo_base + 2 * i)),
                            &mut br0,
                            &mut br1,
                        );
                    }
                    if p_od != 0 {
                        r4_add_lin_pair(
                            p_od,
                            zmm_from_fq4(rho_ptr.add(lo_base + 2 * i + 1)),
                            &mut br0,
                            &mut br1,
                        );
                    }
                }
            }

            let b0 = transpose_zmm4_to_fq4x8(
                r4_decode_word_b0(w0, llo, lhi, v_eps, v_p),
                r4_decode_word_b0(w1, llo, lhi, v_eps, v_p),
                r4_decode_word_b0(w2, llo, lhi, v_eps, v_p),
                r4_decode_word_b0(w3, llo, lhi, v_eps, v_p),
                idx01,
                idx23,
            );
            let b1 = transpose_zmm4_to_fq4x8(
                r4_decode_word_b1(w0, llo, lhi, v_eps, v_p),
                r4_decode_word_b1(w1, llo, lhi, v_eps, v_p),
                r4_decode_word_b1(w2, llo, lhi, v_eps, v_p),
                r4_decode_word_b1(w3, llo, lhi, v_eps, v_p),
                idx01,
                idx23,
            );

            let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);
            let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
            let b1_sq = fq4x8_square(b1, v_mask52, v_k104, v_eps, v_p, v_one);
            let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
            let q1_t = fq4x8_sub(b1_sq, b1, v_eps);
            let diff = fq4x8_sub(b1, b0, v_eps);
            let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

            mac8_shared3(&mut acc_q0, &mut acc_q1, &mut acc_d2, et, q0_t, q1_t, d_sq, v_mask52, v_eps);
        }
        j += 8;
    }

    while j < seg_end {
        let raw = *plane.get_unchecked(j >> 1);
        let pair = ((raw >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        if pair != 0 {
            let lo_idx = j & mask;
            r4_add_lin_pair(pair, zmm_from_fq4(rho_ptr.add(lo_idx)), &mut br0, &mut br1);
            let h0 = (pair & 0xffff) as usize;
            let h1 = (pair >> 16) as usize;
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if h0 == 0 { Fq4::ZERO } else { lut_lo[h0 & 0xff].add(lut_hi[h0 >> 8]) };
            let b1 = if h1 == 0 { Fq4::ZERO } else { lut_lo[h1 & 0xff].add(lut_hi[h1 >> 8]) };
            if h0 != 0 && h0 != 0xffff {
                tail_q0.mac(et_l, b0.square().sub(b0));
            }
            if h1 != 0 && h1 != 0xffff {
                tail_q1.mac(et_l, b1.square().sub(b1));
            }
            if h0 != h1 {
                let d = b1.sub(b0);
                tail_d2.mac(et_l, d.square());
            }
        }
        j += 1;
    }

    let mut seg_l0 = P::default();
    let mut seg_l1 = P::default();
    for p in 0..4 {
        for n in 1..16 {
            if let Some(v) = bucket_reduce_if_nonzero(&br0[p][n]) {
                seg_l0.mac(w_nib[p][n], v);
            }
            if let Some(v) = bucket_reduce_if_nonzero(&br1[p][n]) {
                seg_l1.mac(w_nib[p][n], v);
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

/// AVX-512IFMA Round-5 segment evaluator: branchless ZMM nibble buckets for `L0/L1` plus
/// 8-wide IFMA `square8` and `IfmaFq4ProdAcc` for `Q0/Q1/D2`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r5_seg_ifma<P: ExtProdAcc<Fq4>>(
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
    let mut br0 = [[ZmmBucket::ZERO; 16]; 8];
    let mut br1 = [[ZmmBucket::ZERO; 16]; 8];
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_q1 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let mut buf_b0 = [Fq4::ZERO; 8];
    let mut buf_b1 = [Fq4::ZERO; 8];

    let mut j = j_start;
    while j + 8 <= seg_end {
        let lo_base = j & mask;
        for lane in 0..8 {
            let w = *plane.get_unchecked(j + lane);
            if w == 0 {
                buf_b0[lane] = Fq4::ZERO;
                buf_b1[lane] = Fq4::ZERO;
            } else {
                let u0 = w as u32;
                let u1 = (w >> 32) as u32;
                let vr = zmm_from_fq4(rho_ptr.add(lo_base + lane));
                buf_b0[lane] = if u0 == 0 {
                    Fq4::ZERO
                } else {
                    let mut t = u0;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                    }
                    l0r[(u0 & 0xff) as usize]
                        .add(l1r[((u0 >> 8) & 0xff) as usize])
                        .add(l2r[((u0 >> 16) & 0xff) as usize])
                        .add(l3r[(u0 >> 24) as usize])
                };
                buf_b1[lane] = if u1 == 0 {
                    Fq4::ZERO
                } else {
                    let mut t = u1;
                    for k in 0..8 {
                        let n = (t & 0xf) as usize;
                        t >>= 4;
                        zmm_add_bucket(br1[k].as_mut_ptr().add(n), vr);
                    }
                    l0r[(u1 & 0xff) as usize]
                        .add(l1r[((u1 >> 8) & 0xff) as usize])
                        .add(l2r[((u1 >> 16) & 0xff) as usize])
                        .add(l3r[(u1 >> 24) as usize])
                };
            }
        }
        let b0 = load_fq4x8(buf_b0.as_ptr(), idx01, idx23);
        let b1 = load_fq4x8(buf_b1.as_ptr(), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);
        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let b1_sq = fq4x8_square(b1, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let q1_t = fq4x8_sub(b1_sq, b1, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_q1.mac8(et, q1_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
    }

    while j < seg_end {
        let w = *plane.get_unchecked(j);
        if w != 0 {
            let u0 = w as u32;
            let u1 = (w >> 32) as u32;
            let lo_idx = j & mask;
            let vr = zmm_from_fq4(rho_ptr.add(lo_idx));
            let et_l = *tau_ptr.add(lo_idx);
            let b0 = if u0 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u0;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br0[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u0 & 0xff) as usize]
                    .add(l1r[((u0 >> 8) & 0xff) as usize])
                    .add(l2r[((u0 >> 16) & 0xff) as usize])
                    .add(l3r[(u0 >> 24) as usize])
            };
            let b1 = if u1 == 0 {
                Fq4::ZERO
            } else {
                let mut t = u1;
                for k in 0..8 {
                    let n = (t & 0xf) as usize;
                    t >>= 4;
                    zmm_add_bucket(br1[k].as_mut_ptr().add(n), vr);
                }
                l0r[(u1 & 0xff) as usize]
                    .add(l1r[((u1 >> 8) & 0xff) as usize])
                    .add(l2r[((u1 >> 16) & 0xff) as usize])
                    .add(l3r[(u1 >> 24) as usize])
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

/// AVX-512IFMA Round-6 switchover segment evaluator: decodes `src` words into `dst_sl` and
/// accumulates `(seg_l0, seg_l1, seg_q0, seg_q1, seg_d2)` 8 pairs at a time.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r6_seg_ifma<P: ExtProdAcc<Fq4>>(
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
    let mut acc_l0 = IfmaFq4ProdAcc::new();
    let mut acc_l1 = IfmaFq4ProdAcc::new();
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_q1 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_l1 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let mut j = j_start;
    while j + 8 <= seg_end && 2 * (j - j_lo) + 16 <= sl_len {
        let off = j - j_lo;
        let i0 = 2 * j;
        let dst_base = dst_ptr.add(2 * off);
        for k in 0..16 {
            let v = decode_word_avx512(*src.get_unchecked(i0 + k), lut6);
            dst_base.add(k).write(v);
        }
        let f0 = load_fq4x8(dst_base, idx01, idx23);
        let f1 = load_fq4x8(dst_base.add(8), idx01, idx23);
        let (b0, b1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);

        let lo_base = j & mask;
        let er = load_fq4x8(rho_ptr.add(lo_base), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);

        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let b1_sq = fq4x8_square(b1, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let q1_t = fq4x8_sub(b1_sq, b1, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

        acc_l0.mac8(er, b0, v_mask52, v_eps);
        acc_l1.mac8(er, b1, v_mask52, v_eps);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_q1.mac8(et, q1_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
    }

    while j < seg_end {
        let off = j - j_lo;
        let i0 = 2 * j;
        let b0 = decode_word_avx512(*src.get_unchecked(i0), lut6);
        dst_sl[2 * off].write(b0);
        let b1 = if 2 * off + 1 < sl_len {
            let v = decode_word_avx512(*src.get_unchecked(i0 + 1), lut6);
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

/// AVX-512IFMA dense Round-7+ segment evaluator: folds `src` into `dst_sl` and evaluates
/// `(seg_l0, seg_l1, seg_q0, seg_q1, seg_d2)` 8 pairs (`32` source elements) at a time.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn r7_seg_ifma<P: ExtProdAcc<Fq4>>(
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
    let mut acc_l0 = IfmaFq4ProdAcc::new();
    let mut acc_l1 = IfmaFq4ProdAcc::new();
    let mut acc_q0 = IfmaFq4ProdAcc::new();
    let mut acc_q1 = IfmaFq4ProdAcc::new();
    let mut acc_d2 = IfmaFq4ProdAcc::new();
    let mut tail_l0 = P::default();
    let mut tail_l1 = P::default();
    let mut tail_q0 = P::default();
    let mut tail_q1 = P::default();
    let mut tail_d2 = P::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r);

    let src_ptr = src.as_ptr();
    let rho_ptr = rho_lo.as_ptr();
    let tau_ptr = tau_lo.as_ptr();
    let dst_ptr = dst_sl.as_mut_ptr() as *mut Fq4;

    let mut j = j_start;
    while j + 8 <= seg_end && 2 * (j - j_lo) + 16 <= sl_len && 4 * j + 32 <= active_len {
        let off = j - j_lo;
        let s0 = 4 * j;
        // Load 32 source Fq4s -> fold into 16 contiguous dst Fq4s (f0, f1).
        let x0 = load_fq4x8(src_ptr.add(s0), idx01, idx23);
        let x1 = load_fq4x8(src_ptr.add(s0 + 8), idx01, idx23);
        let (ev0, od0) = deinterleave_fq4x8(x0, x1, idx_even, idx_odd);
        let d0 = fq4x8_sub(od0, ev0, v_eps);
        let f0 = fq4x8_add(
            ev0,
            fq4x8_mul_const(d0, &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );

        let x2 = load_fq4x8(src_ptr.add(s0 + 16), idx01, idx23);
        let x3 = load_fq4x8(src_ptr.add(s0 + 24), idx01, idx23);
        let (ev1, od1) = deinterleave_fq4x8(x2, x3, idx_even, idx_odd);
        let d1 = fq4x8_sub(od1, ev1, v_eps);
        let f1 = fq4x8_add(
            ev1,
            fq4x8_mul_const(d1, &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );

        let dst_base = dst_ptr.add(2 * off);
        store_fq4x8(dst_base, f0);
        store_fq4x8(dst_base.add(8), f1);

        let (b0, b1) = deinterleave_fq4x8(f0, f1, idx_even, idx_odd);
        let lo_base = j & mask;
        let er = load_fq4x8(rho_ptr.add(lo_base), idx01, idx23);
        let et = load_fq4x8(tau_ptr.add(lo_base), idx01, idx23);

        let b0_sq = fq4x8_square(b0, v_mask52, v_k104, v_eps, v_p, v_one);
        let b1_sq = fq4x8_square(b1, v_mask52, v_k104, v_eps, v_p, v_one);
        let q0_t = fq4x8_sub(b0_sq, b0, v_eps);
        let q1_t = fq4x8_sub(b1_sq, b1, v_eps);
        let diff = fq4x8_sub(b1, b0, v_eps);
        let d_sq = fq4x8_square(diff, v_mask52, v_k104, v_eps, v_p, v_one);

        acc_l0.mac8(er, b0, v_mask52, v_eps);
        acc_l1.mac8(er, b1, v_mask52, v_eps);
        acc_q0.mac8(et, q0_t, v_mask52, v_eps);
        acc_q1.mac8(et, q1_t, v_mask52, v_eps);
        acc_d2.mac8(et, d_sq, v_mask52, v_eps);
        j += 8;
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

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_pair_zmm(a: *const Fq4, b: *const Fq4) -> __m512i {
    let lo = _mm256_loadu_si256(a as *const __m256i);
    let hi = _mm256_loadu_si256(b as *const __m256i);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Load 8 strided `Fq4` elements (`ptr[k * stride]` for `k in 0..8`) into SoA power basis.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_fq4x8_strided(
    ptr: *const Fq4,
    stride: usize,
    idx01: __m512i,
    idx23: __m512i,
) -> Fq4x8 {
    let z0 = load_pair_zmm(ptr, ptr.add(stride));
    let z1 = load_pair_zmm(ptr.add(2 * stride), ptr.add(3 * stride));
    let z2 = load_pair_zmm(ptr.add(4 * stride), ptr.add(5 * stride));
    let z3 = load_pair_zmm(ptr.add(6 * stride), ptr.add(7 * stride));

    let t0 = _mm512_permutex2var_epi64(z0, idx01, z1);
    let t1 = _mm512_permutex2var_epi64(z0, idx23, z1);
    let t2 = _mm512_permutex2var_epi64(z2, idx01, z3);
    let t3 = _mm512_permutex2var_epi64(z2, idx23, z3);

    let p0 = _mm512_shuffle_i64x2::<0x44>(t0, t2);
    let p2 = _mm512_shuffle_i64x2::<0xEE>(t0, t2);
    let p1 = _mm512_shuffle_i64x2::<0x44>(t1, t3);
    let p3 = _mm512_shuffle_i64x2::<0xEE>(t1, t3);
    [p0, p1, p2, p3]
}

/// Exact `u8` dot product against pre-expanded 32-bit-split `Fq4` weights (`[u64; 8]` per element),
/// avoiding per-element `vpmovzxdq` zero-extension inside hot streaming loops.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_preexp_ifma(eq_exp: &[[u64; 8]], bytes: &[u8]) -> Fq4 {
    let n = eq_exp.len().min(bytes.len());
    debug_assert!(n <= (1 << 23));
    let ep = eq_exp.as_ptr() as *const __m512i;
    let bp = bytes.as_ptr();
    let z = _mm512_setzero_si512();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let mut s = 0usize;
    while s + 4 <= n {
        let v0 = _mm512_loadu_si512(ep.add(s));
        let v1 = _mm512_loadu_si512(ep.add(s + 1));
        let v2 = _mm512_loadu_si512(ep.add(s + 2));
        let v3 = _mm512_loadu_si512(ep.add(s + 3));
        a0 = _mm512_madd52lo_epu64(a0, v0, _mm512_set1_epi64(*bp.add(s) as i64));
        a1 = _mm512_madd52lo_epu64(a1, v1, _mm512_set1_epi64(*bp.add(s + 1) as i64));
        a2 = _mm512_madd52lo_epu64(a2, v2, _mm512_set1_epi64(*bp.add(s + 2) as i64));
        a3 = _mm512_madd52lo_epu64(a3, v3, _mm512_set1_epi64(*bp.add(s + 3) as i64));
        s += 4;
    }
    while s < n {
        let v = _mm512_loadu_si512(ep.add(s));
        a0 = _mm512_madd52lo_epu64(a0, v, _mm512_set1_epi64(*bp.add(s) as i64));
        s += 1;
    }
    let sum = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
    zmm_reduce_fq4(sum)
}

/// 8-wide AVX-512IFMA box-blur streaming run accumulator over a constant-`split.hi` run of
/// `run` pair-blocks (`bconv[lo0 + t * 2 * span]` paired with 1, 2, or 3 `g_ring` rows).
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_ifma(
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
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let bptr = bconv.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 8 <= run {
        let lo = lo0 + t * pair_span;
        let r0 = load_fq4x8_strided(bptr.add(lo), pair_span, idx01, idx23);
        let r1 = load_fq4x8_strided(bptr.add(lo + span), pair_span, idx01, idx23);
        let r2 = fq4x8_sub(fq4x8_add(r1, r1, v_eps, v_p), r0, v_eps);

        let h = h_base + 2 * t;
        let a0 = load_fq4x8(gap.add(h), idx01, idx23);
        let a1 = load_fq4x8(gap.add(h + 8), idx01, idx23);
        let (mut g0, mut g1) = deinterleave_fq4x8(a0, a1, idx_even, idx_odd);
        if let Some(p) = gbp {
            let b0 = load_fq4x8(p.add(h), idx01, idx23);
            let b1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gb0, gb1) = deinterleave_fq4x8(b0, b1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gb0, v_eps, v_p);
            g1 = fq4x8_add(g1, gb1, v_eps, v_p);
        }
        if let Some(p) = gcp {
            let c0 = load_fq4x8(p.add(h), idx01, idx23);
            let c1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gc0, gc1) = deinterleave_fq4x8(c0, c1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gc0, v_eps, v_p);
            g1 = fq4x8_add(g1, gc1, v_eps, v_p);
        }
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);

        acc0.mac8(r0, g0, v_mask52, v_eps);
        acc1.mac8(r1, g1, v_mask52, v_eps);
        acc2.mac8(r2, g2, v_mask52, v_eps);
        t += 8;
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

/// 8-wide AVX-512IFMA interior run kernel for switchover round `b = 5` (or general `eval_pairs`):
/// evaluates `f0, f1` via broadcast `split.hi[hi_yo]` constants, optionally writes `(out0, out1)`,
/// evaluates `g0, g1` with pre-expanded `eq_r`, and accumulates `[e0, e1, e2]` in `IfmaFq4ProdAcc`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_ifma(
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
    debug_assert_eq!(vec_pairs % 8, 0);

    let pair_span = span << 1;
    let c_hi = [
        Fq4ConstIfma::new(hi_vals[0]),
        Fq4ConstIfma::new(hi_vals[1.min(n_rows - 1)]),
        Fq4ConstIfma::new(hi_vals[2.min(n_rows - 1)]),
    ];

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let bptr = bconv.as_ptr();
    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();

    let mut t = 0usize;
    while t < vec_pairs {
        let lo0 = lo_starts[0] + t * pair_span;
        let mut f0 = fq4x8_mul_const(
            load_fq4x8_strided(bptr.add(lo0), pair_span, idx01, idx23),
            &c_hi[0],
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        let mut f1 = fq4x8_mul_const(
            load_fq4x8_strided(bptr.add(lo0 + span), pair_span, idx01, idx23),
            &c_hi[0],
            v_mask52,
            v_k104,
            v_eps,
            v_p,
            v_one,
        );
        for row_i in 1..n_rows {
            let lo = lo_starts[row_i] + t * pair_span;
            let p0 = fq4x8_mul_const(
                load_fq4x8_strided(bptr.add(lo), pair_span, idx01, idx23),
                &c_hi[row_i],
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            let p1 = fq4x8_mul_const(
                load_fq4x8_strided(bptr.add(lo + span), pair_span, idx01, idx23),
                &c_hi[row_i],
                v_mask52,
                v_k104,
                v_eps,
                v_p,
                v_one,
            );
            f0 = fq4x8_add(f0, p0, v_eps, v_p);
            f1 = fq4x8_add(f1, p1, v_eps, v_p);
        }

        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
            store_fq4x8((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
            store_fq4x8((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
        }

        let mut g0_arr = [Fq4::ZERO; 8];
        let mut g1_arr = [Fq4::ZERO; 8];
        for lane in 0..8 {
            let base = (t + lane) * pair_span;
            g0_arr[lane] = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base..base + span]);
            g1_arr[lane] = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base + span..base + pair_span]);
        }
        let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
        let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);
        let f2 = fq4x8_sub(fq4x8_add(f1, f1, v_eps, v_p), f0, v_eps);
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);

        acc0.mac8(f0, g0, v_mask52, v_eps);
        acc1.mac8(f1, g1, v_mask52, v_eps);
        acc2.mac8(f2, g2, v_mask52, v_eps);
        t += 8;
    }

    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Exact AVX-512IFMA Round-0 box-blur pair-dot over `npairs` column-sum pairs `(col[2t], col[2t+1])`:
/// `[sum blur_lo[2t] * col[2t], sum blur_lo[2t+1] * col[2t+1],
///   sum (blur_lo[2t] + blur_lo[2t+1]) * (col[2t] + col[2t+1])]`.
///
/// Uses `v0 + v1 < 2^33` directly in registers (`(v0 + v1) * (c0 + c1) < 2^44 < 2^52`), so each
/// pair takes only 3 `vpmadd52luq` instructions and 2 table loads (2x fewer MACs than `dot_u16x3`).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_r0_blur_pairs_ifma(blur_lo: &[Fq4], col: &[u16]) -> [Fq4; 3] {
    let npairs = blur_lo.len().min(col.len()) / 2;
    if npairs > (1 << 16) {
        let mid = 2 * (npairs / 2);
        let a = sc1_r0_blur_pairs_ifma(&blur_lo[..mid], &col[..mid]);
        let b = sc1_r0_blur_pairs_ifma(&blur_lo[mid..2 * npairs], &col[mid..2 * npairs]);
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }
    let bp = blur_lo.as_ptr() as *const __m256i;
    let cp = col.as_ptr();
    let z = _mm512_setzero_si512();
    let (mut a0a, mut a0b) = (z, z);
    let (mut a1a, mut a1b) = (z, z);
    let (mut asa, mut asb) = (z, z);
    let mut t = 0usize;
    while t + 2 <= npairs {
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t)));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 1)));
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vs = _mm512_add_epi64(v0, v1);
        a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(c0));
        a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(c1));
        asa = _mm512_madd52lo_epu64(asa, vs, _mm512_set1_epi64(c0 + c1));

        let u0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 2)));
        let u1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 3)));
        let d0 = *cp.add(2 * t + 2) as i64;
        let d1 = *cp.add(2 * t + 3) as i64;
        let us = _mm512_add_epi64(u0, u1);
        a0b = _mm512_madd52lo_epu64(a0b, u0, _mm512_set1_epi64(d0));
        a1b = _mm512_madd52lo_epu64(a1b, u1, _mm512_set1_epi64(d1));
        asb = _mm512_madd52lo_epu64(asb, us, _mm512_set1_epi64(d0 + d1));
        t += 2;
    }
    if t < npairs {
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t)));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(bp.add(2 * t + 1)));
        let c0 = *cp.add(2 * t) as i64;
        let c1 = *cp.add(2 * t + 1) as i64;
        let vs = _mm512_add_epi64(v0, v1);
        a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(c0));
        a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(c1));
        asa = _mm512_madd52lo_epu64(asa, vs, _mm512_set1_epi64(c0 + c1));
    }
    [
        zmm_reduce_fq4(_mm512_add_epi64(a0a, a0b)),
        zmm_reduce_fq4(_mm512_add_epi64(a1a, a1b)),
        zmm_reduce_fq4(_mm512_add_epi64(asa, asb)),
    ]
}

/// Exact AVX-512IFMA biased 3-MAC pair-block dot product over phase-packed contiguous triples
/// `[w0_a, w0_b, w2]` and pre-summed `u16` column sums `col` (`0 <= col[idx] <= 765`):
/// `[sum w0_a * x, sum w0_b * y, sum w2 * (2 * y + 765 - x)]`.
///
/// Since `0 <= 2 * y + 765 - x <= 2295 < 2^12`, every 32x12 product is `< 2^44 < 2^52` (exact in
/// `vpmadd52luq`), and chunking at `65536` elements keeps every 64-bit lane `< 2^60 < 2^64`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_dot_pair_blocks_packed3_ifma(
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
        let a = sc1_dot_pair_blocks_packed3_ifma(
            &col[..mid * pair_span],
            &triples[..mid * 3 * span],
            span,
        );
        let b = sc1_dot_pair_blocks_packed3_ifma(
            &col[mid * pair_span..run * pair_span],
            &triples[mid * 3 * span..run * 3 * span],
            span,
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }

    let z = _mm512_setzero_si512();
    let (mut a0a, mut a0b) = (z, z);
    let (mut a1a, mut a1b) = (z, z);
    let (mut a2a, mut a2b) = (z, z);
    let mut cp = col.as_ptr();
    let mut tp = triples.as_ptr() as *const __m256i;

    if span == 2 {
        for _ in 0..run {
            let x0 = *cp as i64;
            let x1 = *cp.add(1) as i64;
            let y0 = *cp.add(2) as i64;
            let y1 = *cp.add(3) as i64;
            let z0 = 2 * y0 + 765 - x0;
            let z1 = 2 * y1 + 765 - x1;

            let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp));
            let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(1)));
            let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(2)));
            a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(x0));
            a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(y0));
            a2a = _mm512_madd52lo_epu64(a2a, v2, _mm512_set1_epi64(z0));

            let u0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(3)));
            let u1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(4)));
            let u2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(5)));
            a0b = _mm512_madd52lo_epu64(a0b, u0, _mm512_set1_epi64(x1));
            a1b = _mm512_madd52lo_epu64(a1b, u1, _mm512_set1_epi64(y1));
            a2b = _mm512_madd52lo_epu64(a2b, u2, _mm512_set1_epi64(z1));

            cp = cp.add(4);
            tp = tp.add(6);
        }
    } else {
        for _ in 0..run {
            let yp = cp.add(span);
            let mut i = 0usize;
            while i < span {
                let x0 = *cp.add(i) as i64;
                let y0 = *yp.add(i) as i64;
                let z0 = 2 * y0 + 765 - x0;
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(1)));
                let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(2)));
                a0a = _mm512_madd52lo_epu64(a0a, v0, _mm512_set1_epi64(x0));
                a1a = _mm512_madd52lo_epu64(a1a, v1, _mm512_set1_epi64(y0));
                a2a = _mm512_madd52lo_epu64(a2a, v2, _mm512_set1_epi64(z0));

                let x1 = *cp.add(i + 1) as i64;
                let y1 = *yp.add(i + 1) as i64;
                let z1 = 2 * y1 + 765 - x1;
                let u0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(3)));
                let u1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(4)));
                let u2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(5)));
                a0b = _mm512_madd52lo_epu64(a0b, u0, _mm512_set1_epi64(x1));
                a1b = _mm512_madd52lo_epu64(a1b, u1, _mm512_set1_epi64(y1));
                a2b = _mm512_madd52lo_epu64(a2b, u2, _mm512_set1_epi64(z1));

                tp = tp.add(6);
                i += 2;
            }
            cp = cp.add(pair_span);
        }
    }

    [
        zmm_reduce_fq4(_mm512_add_epi64(a0a, a0b)),
        zmm_reduce_fq4(_mm512_add_epi64(a1a, a1b)),
        zmm_reduce_fq4(_mm512_add_epi64(a2a, a2b)),
    ]
}

/// Specialized AVX-512IFMA biased 3-MAC pair-block dot product with 2-pair unrolling for
/// `span == 2` and straight-line unrolled bodies for `span == 4` and `span == 8`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_dot_pair_blocks_packed3_v2_ifma(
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
        let a = sc1_dot_pair_blocks_packed3_v2_ifma(
            &col[..mid * pair_span],
            &triples[..mid * 3 * span],
            span,
        );
        let b = sc1_dot_pair_blocks_packed3_v2_ifma(
            &col[mid * pair_span..run * pair_span],
            &triples[mid * 3 * span..run * 3 * span],
            span,
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }

    let z = _mm512_setzero_si512();
    let (mut a0a, mut a0b) = (z, z);
    let (mut a1a, mut a1b) = (z, z);
    let (mut a2a, mut a2b) = (z, z);
    let mut cp = col.as_ptr();
    let mut tp = triples.as_ptr() as *const __m256i;

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mac2_ifma(
        a0a: &mut __m512i,
        a1a: &mut __m512i,
        a2a: &mut __m512i,
        a0b: &mut __m512i,
        a1b: &mut __m512i,
        a2b: &mut __m512i,
        x0: i64,
        y0: i64,
        x1: i64,
        y1: i64,
        tp: *const __m256i,
    ) {
        let z0 = 2 * y0 + 765 - x0;
        let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp));
        let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(1)));
        let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(2)));
        *a0a = _mm512_madd52lo_epu64(*a0a, v0, _mm512_set1_epi64(x0));
        *a1a = _mm512_madd52lo_epu64(*a1a, v1, _mm512_set1_epi64(y0));
        *a2a = _mm512_madd52lo_epu64(*a2a, v2, _mm512_set1_epi64(z0));

        let z1 = 2 * y1 + 765 - x1;
        let u0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(3)));
        let u1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(4)));
        let u2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(5)));
        *a0b = _mm512_madd52lo_epu64(*a0b, u0, _mm512_set1_epi64(x1));
        *a1b = _mm512_madd52lo_epu64(*a1b, u1, _mm512_set1_epi64(y1));
        *a2b = _mm512_madd52lo_epu64(*a2b, u2, _mm512_set1_epi64(z1));
    }

    match span {
        2 => {
            let mut k = 0usize;
            while k + 2 <= run {
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp as i64, *cp.add(2) as i64, *cp.add(1) as i64, *cp.add(3) as i64, tp,
                );
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp.add(4) as i64, *cp.add(6) as i64, *cp.add(5) as i64, *cp.add(7) as i64,
                    tp.add(6),
                );
                cp = cp.add(8);
                tp = tp.add(12);
                k += 2;
            }
            if k < run {
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp as i64, *cp.add(2) as i64, *cp.add(1) as i64, *cp.add(3) as i64, tp,
                );
            }
        }
        4 => {
            for _ in 0..run {
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp as i64, *cp.add(4) as i64, *cp.add(1) as i64, *cp.add(5) as i64, tp,
                );
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp.add(2) as i64, *cp.add(6) as i64, *cp.add(3) as i64, *cp.add(7) as i64,
                    tp.add(6),
                );
                cp = cp.add(8);
                tp = tp.add(12);
            }
        }
        8 => {
            for _ in 0..run {
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp as i64, *cp.add(8) as i64, *cp.add(1) as i64, *cp.add(9) as i64, tp,
                );
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp.add(2) as i64, *cp.add(10) as i64, *cp.add(3) as i64, *cp.add(11) as i64,
                    tp.add(6),
                );
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp.add(4) as i64, *cp.add(12) as i64, *cp.add(5) as i64, *cp.add(13) as i64,
                    tp.add(12),
                );
                mac2_ifma(
                    &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                    *cp.add(6) as i64, *cp.add(14) as i64, *cp.add(7) as i64, *cp.add(15) as i64,
                    tp.add(18),
                );
                cp = cp.add(16);
                tp = tp.add(24);
            }
        }
        _ => {
            for _ in 0..run {
                let yp = cp.add(span);
                let mut i = 0usize;
                while i < span {
                    mac2_ifma(
                        &mut a0a, &mut a1a, &mut a2a, &mut a0b, &mut a1b, &mut a2b,
                        *cp.add(i) as i64, *yp.add(i) as i64,
                        *cp.add(i + 1) as i64, *yp.add(i + 1) as i64,
                        tp,
                    );
                    tp = tp.add(6);
                    i += 2;
                }
                cp = cp.add(pair_span);
            }
        }
    }

    [
        zmm_reduce_fq4(_mm512_add_epi64(a0a, a0b)),
        zmm_reduce_fq4(_mm512_add_epi64(a1a, a1b)),
        zmm_reduce_fq4(_mm512_add_epi64(a2a, a2b)),
    ]
}

/// Fused AVX-512IFMA switchover pass for `SC1`: folds `fa_cur_sl` in place against `fa_1_sl`
/// with `r_sw`, materializes `ga_dst` from `g_bytes` using pre-expanded `eq_exp`, and accumulates
/// `[e0, e1, e2]` in 8-pair (`16`-element) SoA batches.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_fa_and_mat_ga_ifma(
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

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r_sw);

    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa0_ptr = fa_cur_sl.as_mut_ptr();
    let fa1_ptr = fa_1_sl.as_ptr();
    let mut off = 0usize;
    while off + 8 <= count
        && 2 * (pair_lo + off) + 16 <= active_blocks
        && ((2 * (pair_lo + off) + 16) << k_switch) <= g_bytes.len()
    {
        let idx = 2 * off;
        let a0 = load_fq4x8(fa0_ptr.add(idx), idx01, idx23);
        let b0 = load_fq4x8(fa1_ptr.add(idx), idx01, idx23);
        let fa0 = fq4x8_add(
            a0,
            fq4x8_mul_const(fq4x8_sub(b0, a0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fa0_ptr.add(idx), fa0);

        let a1 = load_fq4x8(fa0_ptr.add(idx + 8), idx01, idx23);
        let b1 = load_fq4x8(fa1_ptr.add(idx + 8), idx01, idx23);
        let fa1 = fq4x8_add(
            a1,
            fq4x8_mul_const(fq4x8_sub(b1, a1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fa0_ptr.add(idx + 8), fa1);

        let (f0, f1) = deinterleave_fq4x8(fa0, fa1, idx_even, idx_odd);

        let mut g0_arr = [Fq4::ZERO; 8];
        let mut g1_arr = [Fq4::ZERO; 8];
        let blk_base = 2 * (pair_lo + off);
        for lane in 0..8 {
            let b_start = (blk_base + 2 * lane) << k_switch;
            let v0 = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[b_start..b_start + block_span]);
            let v1 = fq4_dot_u8_preexp_ifma(
                eq_exp,
                &g_bytes[b_start + block_span..b_start + 2 * block_span],
            );
            ga_dst.get_unchecked_mut(idx + 2 * lane).write(v0);
            ga_dst.get_unchecked_mut(idx + 2 * lane + 1).write(v1);
            g0_arr[lane] = v0;
            g1_arr[lane] = v1;
        }
        let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
        let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);
        let f2 = fq4x8_sub(fq4x8_add(f1, f1, v_eps, v_p), f0, v_eps);
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);

        acc0.mac8(f0, g0, v_mask52, v_eps);
        acc1.mac8(f1, g1, v_mask52, v_eps);
        acc2.mac8(f2, g2, v_mask52, v_eps);
        off += 8;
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
        let g0 = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base0..base0 + avail0]);
        ga_dst[idx].write(g0);

        let blk1 = blk0 + 1;
        let g1 = if blk1 < active_blocks {
            let base1 = blk1 << k_switch;
            let avail1 = (g_bytes.len() - base1).min(block_span);
            let v = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base1..base1 + avail1]);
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

/// Fused AVX-512IFMA dense degree-2 sum-check chunk: folds `fa_cur` and `ga_cur` with `r` into
/// uninitialized `(fa_dst, ga_dst)` and accumulates `[e0, e1, e2]` 8 pairs (`32` source elements)
/// at a time.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_dense_fold_eval_ifma(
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

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r);

    let mut acc0 = IfmaFq4ProdAcc::new();
    let mut acc1 = IfmaFq4ProdAcc::new();
    let mut acc2 = IfmaFq4ProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa_ptr = fa_cur.as_ptr();
    let ga_ptr = ga_cur.as_ptr();
    let fd_ptr = fa_dst.as_mut_ptr() as *mut Fq4;
    let gd_ptr = ga_dst.as_mut_ptr() as *mut Fq4;

    let mut off = 0usize;
    while off + 8 <= count {
        let s = (pair_lo + off) << 2;
        let d = 2 * off;

        let x0 = load_fq4x8(fa_ptr.add(s), idx01, idx23);
        let x1 = load_fq4x8(fa_ptr.add(s + 8), idx01, idx23);
        let (fev0, fod0) = deinterleave_fq4x8(x0, x1, idx_even, idx_odd);
        let fa0 = fq4x8_add(
            fev0,
            fq4x8_mul_const(fq4x8_sub(fod0, fev0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let x2 = load_fq4x8(fa_ptr.add(s + 16), idx01, idx23);
        let x3 = load_fq4x8(fa_ptr.add(s + 24), idx01, idx23);
        let (fev1, fod1) = deinterleave_fq4x8(x2, x3, idx_even, idx_odd);
        let fa1 = fq4x8_add(
            fev1,
            fq4x8_mul_const(fq4x8_sub(fod1, fev1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fd_ptr.add(d), fa0);
        store_fq4x8(fd_ptr.add(d + 8), fa1);
        let (f0, f1) = deinterleave_fq4x8(fa0, fa1, idx_even, idx_odd);

        let y0 = load_fq4x8(ga_ptr.add(s), idx01, idx23);
        let y1 = load_fq4x8(ga_ptr.add(s + 8), idx01, idx23);
        let (gev0, god0) = deinterleave_fq4x8(y0, y1, idx_even, idx_odd);
        let ga0 = fq4x8_add(
            gev0,
            fq4x8_mul_const(fq4x8_sub(god0, gev0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let y2 = load_fq4x8(ga_ptr.add(s + 16), idx01, idx23);
        let y3 = load_fq4x8(ga_ptr.add(s + 24), idx01, idx23);
        let (gev1, god1) = deinterleave_fq4x8(y2, y3, idx_even, idx_odd);
        let ga1 = fq4x8_add(
            gev1,
            fq4x8_mul_const(fq4x8_sub(god1, gev1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(gd_ptr.add(d), ga0);
        store_fq4x8(gd_ptr.add(d + 8), ga1);
        let (g0, g1) = deinterleave_fq4x8(ga0, ga1, idx_even, idx_odd);

        let f2 = fq4x8_sub(fq4x8_add(f1, f1, v_eps, v_p), f0, v_eps);
        let g2 = fq4x8_sub(fq4x8_add(g1, g1, v_eps, v_p), g0, v_eps);
        acc0.mac8(f0, g0, v_mask52, v_eps);
        acc1.mac8(f1, g1, v_mask52, v_eps);
        acc2.mac8(f2, g2, v_mask52, v_eps);
        off += 8;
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

/// Exact AVX-512IFMA 1-step shifted fold for `SC1` `conv_lo` incremental table build:
/// `dst[i] = src[i] + r * (src[i + half_span] - src[i])` for `i in 0..dst.len()`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_fold_shift_ifma(
    src: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
    half_span: usize,
    r: Fq4,
) {
    let n = dst.len();
    debug_assert!(src.len() >= n + half_span);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let rc = Fq4ConstIfma::new(r);

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr() as *mut Fq4;
    let mut i = 0usize;
    while i + 8 <= n {
        let a = load_fq4x8(sp.add(i), idx01, idx23);
        let b = load_fq4x8(sp.add(i + half_span), idx01, idx23);
        let res = fq4x8_add(
            a,
            fq4x8_mul_const(fq4x8_sub(b, a, v_eps), &rc, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(dp.add(i), res);
        i += 8;
    }
    while i < n {
        let a = *sp.add(i);
        dst[i].write(a.add(r.mul((*sp.add(i + half_span)).sub(a))));
        i += 1;
    }
}

/// Exact AVX-512IFMA stride-2 constant multiply: `dst[m] = src[2 * m] * c` for `m in 0..dst.len()`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_mul_const_stride2_ifma(
    src: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
    c: Fq4,
) {
    let n = dst.len();
    debug_assert!(n == 0 || 2 * (n - 1) < src.len());
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let cc = Fq4ConstIfma::new(c);

    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr() as *mut Fq4;
    let mut m = 0usize;
    while m + 8 <= n {
        let f = load_fq4x8_strided(sp.add(2 * m), 2, idx01, idx23);
        let p = fq4x8_mul_const(f, &cc, v_mask52, v_k104, v_eps, v_p, v_one);
        store_fq4x8(dp.add(m), p);
        m += 8;
    }
    while m < n {
        dst[m].write((*sp.add(2 * m)).mul(c));
        m += 1;
    }
}

/// Exact AVX-512IFMA outer product chunk: `dst[lo * eq_r.len() + i] = src[lo] * eq_r[i]`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_mul_outer_chunk_ifma(
    src: &[Fq4],
    eq_r: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
) {
    let span = eq_r.len();
    let n = src.len();
    debug_assert_eq!(dst.len(), n * span);
    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let eq_c: Vec<Fq4ConstIfma> = eq_r.iter().map(|&e| Fq4ConstIfma::new(e)).collect();

    let sp = src.as_ptr();
    let mut lo = 0usize;
    while lo + 8 <= n {
        let f = load_fq4x8(sp.add(lo), idx01, idx23);
        let mut tmp = [Fq4::ZERO; 8];
        for (i, ec) in eq_c.iter().enumerate() {
            let p = fq4x8_mul_const(f, ec, v_mask52, v_k104, v_eps, v_p, v_one);
            store_fq4x8(tmp.as_mut_ptr(), p);
            for (lane, &val) in tmp.iter().enumerate() {
                dst.get_unchecked_mut((lo + lane) * span + i).write(val);
            }
        }
        lo += 8;
    }
    while lo < n {
        let f = *sp.add(lo);
        for (i, &e) in eq_r.iter().enumerate() {
            dst[lo * span + i].write(f.mul(e));
        }
        lo += 1;
    }
}

/// Exact 4-output register-blocked AVX-512IFMA `u8` dot product against pre-expanded `eq_exp`:
/// loads each `eq_exp[s]` once for 4 outputs (4x fewer loads, 2x unrolled in `s` with 8 ZMM accs).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
pub(crate) unsafe fn fq4_dot_u8_x4_ifma(
    eq_exp: &[[u64; 8]],
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
) -> [Fq4; 4] {
    let n = eq_exp.len();
    assert!(n <= (1 << 23) && b0.len() >= n && b1.len() >= n && b2.len() >= n && b3.len() >= n);
    let ep = eq_exp.as_ptr() as *const __m512i;
    let p0 = b0.as_ptr();
    let p1 = b1.as_ptr();
    let p2 = b2.as_ptr();
    let p3 = b3.as_ptr();
    let z = _mm512_setzero_si512();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let v0 = _mm512_loadu_si512(ep.add(s));
        a0 = _mm512_madd52lo_epu64(a0, v0, _mm512_set1_epi64(*p0.add(s) as i64));
        a1 = _mm512_madd52lo_epu64(a1, v0, _mm512_set1_epi64(*p1.add(s) as i64));
        a2 = _mm512_madd52lo_epu64(a2, v0, _mm512_set1_epi64(*p2.add(s) as i64));
        a3 = _mm512_madd52lo_epu64(a3, v0, _mm512_set1_epi64(*p3.add(s) as i64));

        let v1 = _mm512_loadu_si512(ep.add(s + 1));
        c0 = _mm512_madd52lo_epu64(c0, v1, _mm512_set1_epi64(*p0.add(s + 1) as i64));
        c1 = _mm512_madd52lo_epu64(c1, v1, _mm512_set1_epi64(*p1.add(s + 1) as i64));
        c2 = _mm512_madd52lo_epu64(c2, v1, _mm512_set1_epi64(*p2.add(s + 1) as i64));
        c3 = _mm512_madd52lo_epu64(c3, v1, _mm512_set1_epi64(*p3.add(s + 1) as i64));
        s += 2;
    }
    if s < n {
        let v0 = _mm512_loadu_si512(ep.add(s));
        a0 = _mm512_madd52lo_epu64(a0, v0, _mm512_set1_epi64(*p0.add(s) as i64));
        a1 = _mm512_madd52lo_epu64(a1, v0, _mm512_set1_epi64(*p1.add(s) as i64));
        a2 = _mm512_madd52lo_epu64(a2, v0, _mm512_set1_epi64(*p2.add(s) as i64));
        a3 = _mm512_madd52lo_epu64(a3, v0, _mm512_set1_epi64(*p3.add(s) as i64));
    }
    [
        zmm_reduce_fq4(_mm512_add_epi64(a0, c0)),
        zmm_reduce_fq4(_mm512_add_epi64(a1, c1)),
        zmm_reduce_fq4(_mm512_add_epi64(a2, c2)),
        zmm_reduce_fq4(_mm512_add_epi64(a3, c3)),
    ]
}

/// Fill an entire `g_ring` row (`dst[h] = dot_u8(eq_exp, &row[h * span..(h + 1) * span])`) inside
/// one `#[target_feature]` call, eliminating per-block cross-ABI call/vzeroupper overhead and
/// register-blocking 4 outputs per `eq_exp` load.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_fill_g_ring_row_ifma(eq_exp: &[[u64; 8]], row: &[u8], dst: &mut [Fq4]) {
    let span = eq_exp.len();
    let h_cnt = dst.len();
    assert!(row.len() >= h_cnt * span);
    let mut h = 0usize;
    while h + 4 <= h_cnt {
        let base = h * span;
        let out = fq4_dot_u8_x4_ifma(
            eq_exp,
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
        dst[h] = fq4_dot_u8_preexp_ifma(eq_exp, &row[base..base + span]);
        h += 1;
    }
}

/// 8-wide IFMA fused multi-row constant multiply-sum `sum_{r=0}^{n_rows-1} ps[r] * cs[r]`
/// (`1 <= n_rows <= 3`) with ONE `reduce3_f8` per output component (3x fewer reductions at `n_rows=3`).
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fq4x8_mul_const_sum_n(
    ps: &[Fq4x8; 3],
    cs: &[Fq4ConstIfma; 3],
    n_rows: usize,
    v_mask52: __m512i,
    v_k104: __m512i,
    v_eps: __m512i,
    v_p: __m512i,
    v_one: __m512i,
) -> Fq4x8 {
    debug_assert!((1..=3).contains(&n_rows));
    let z = _mm512_setzero_si512();
    let (mut a0, mut a1, mut a2) = (z, z, z);
    let (mut b0, mut b1, mut b2) = (z, z, z);
    let (mut d0, mut d1, mut d2) = (z, z, z);
    let (mut e0, mut e1, mut e2) = (z, z, z);

    for row in 0..n_rows {
        let p = ps[row];
        let c = &cs[row];
        let p0l = _mm512_and_si512(p[0], v_mask52);
        let p0h = _mm512_srli_epi64::<52>(p[0]);
        let p1l = _mm512_and_si512(p[1], v_mask52);
        let p1h = _mm512_srli_epi64::<52>(p[1]);
        let p2l = _mm512_and_si512(p[2], v_mask52);
        let p2h = _mm512_srli_epi64::<52>(p[2]);
        let p3l = _mm512_and_si512(p[3], v_mask52);
        let p3h = _mm512_srli_epi64::<52>(p[3]);

        ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p0l, p0h, c.ql[0], c.qh[0]);
        ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p1l, p1h, c.q3l[3], c.q3h[3]);
        ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p2l, p2h, c.q3l[2], c.q3h[2]);
        ifma_mac_3limb(&mut a0, &mut a1, &mut a2, p3l, p3h, c.q3l[1], c.q3h[1]);

        ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p0l, p0h, c.ql[1], c.qh[1]);
        ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p1l, p1h, c.ql[0], c.qh[0]);
        ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p2l, p2h, c.q3l[3], c.q3h[3]);
        ifma_mac_3limb(&mut b0, &mut b1, &mut b2, p3l, p3h, c.q3l[2], c.q3h[2]);

        ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p0l, p0h, c.ql[2], c.qh[2]);
        ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p1l, p1h, c.ql[1], c.qh[1]);
        ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p2l, p2h, c.ql[0], c.qh[0]);
        ifma_mac_3limb(&mut d0, &mut d1, &mut d2, p3l, p3h, c.q3l[3], c.q3h[3]);

        ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p0l, p0h, c.ql[3], c.qh[3]);
        ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p1l, p1h, c.ql[2], c.qh[2]);
        ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p2l, p2h, c.ql[1], c.qh[1]);
        ifma_mac_3limb(&mut e0, &mut e1, &mut e2, p3l, p3h, c.ql[0], c.qh[0]);
    }

    [
        reduce3_f8(a0, a1, a2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(b0, b1, b2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(d0, d1, d2, v_mask52, v_k104, v_eps, v_p, v_one),
        reduce3_f8(e0, e1, e2, v_mask52, v_k104, v_eps, v_p, v_one),
    ]
}

const IFMA_TRIPLE_TILE: usize = 8;

/// Blocked channel-outer AVX-512IFMA triple product accumulator computing
/// `[sum f0*g0, sum f1*g1, sum (2*f1 - f0)*(2*g1 - g0)]` via the exact identity
/// `e2 = 3*e0 + 6*e1 - 2 * sum (f0 + f1)*(g0 + g1)`.
///
/// Buffers `IFMA_TRIPLE_TILE = 8` batches (`64` pairs) of Karatsuba-9 expansions (`f0, g0` lazy;
/// `f1, g1` canonical `< P` so `add_lazy(u0, u1)` never wraps) and keeps all 3 channels' 3-limb
/// accumulators (`9` ZMMs) in registers across the tile, cutting accumulator memory traffic 8x.
#[repr(C, align(64))]
pub(crate) struct IfmaTripleProdAcc {
    a0: [[[u64; 8]; 9]; 3],
    a1: [[[u64; 8]; 9]; 3],
    a2: [[[u64; 8]; 9]; 3],
    u0: [[[u64; 8]; IFMA_TRIPLE_TILE]; 9],
    u1: [[[u64; 8]; IFMA_TRIPLE_TILE]; 9],
    v0: [[[u64; 8]; IFMA_TRIPLE_TILE]; 9],
    v1: [[[u64; 8]; IFMA_TRIPLE_TILE]; 9],
    flushed: [[F; 9]; 3],
    buf_len: usize,
    batch_count: u32,
}

const _: () = {
    assert!(core::mem::align_of::<IfmaTripleProdAcc>() == 64);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, a0) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, a1) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, a2) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, u0) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, u1) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, v0) % 64 == 0);
    assert!(core::mem::offset_of!(IfmaTripleProdAcc, v1) % 64 == 0);
};

impl IfmaTripleProdAcc {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            a0: [[[0u64; 8]; 9]; 3],
            a1: [[[0u64; 8]; 9]; 3],
            a2: [[[0u64; 8]; 9]; 3],
            u0: [[[0u64; 8]; IFMA_TRIPLE_TILE]; 9],
            u1: [[[0u64; 8]; IFMA_TRIPLE_TILE]; 9],
            v0: [[[0u64; 8]; IFMA_TRIPLE_TILE]; 9],
            v1: [[[0u64; 8]; IFMA_TRIPLE_TILE]; 9],
            flushed: [[F::ZERO; 9]; 3],
            buf_len: 0,
            batch_count: 0,
        }
    }

    #[inline(never)]
    fn flush_limbs(&mut self) {
        for acc_i in 0..3 {
            for ch in 0..9 {
                let mut sum = 0u128;
                for lane in 0..8 {
                    sum += (self.a0[acc_i][ch][lane] as u128)
                        + ((self.a1[acc_i][ch][lane] as u128) << 52)
                        + (self.a2[acc_i][ch][lane] as u128) * (K104 as u128);
                }
                self.flushed[acc_i][ch] = self.flushed[acc_i][ch].add(F(reduce128_pub(sum)));
                self.a0[acc_i][ch] = [0u64; 8];
                self.a1[acc_i][ch] = [0u64; 8];
                self.a2[acc_i][ch] = [0u64; 8];
            }
        }
        self.batch_count = 0;
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn flush_tile(&mut self, v_mask52: __m512i, v_eps: __m512i) {
        debug_assert_eq!((self as *const Self as usize) % 64, 0);
        let n = self.buf_len;
        if n == 0 {
            return;
        }
        if self.batch_count + (n as u32) > IFMA_FLUSH_LIMIT {
            self.flush_limbs();
        }
        for ch in 0..9 {
            let mut r00 = _mm512_load_si512(self.a0[0][ch].as_ptr() as *const __m512i);
            let mut r01 = _mm512_load_si512(self.a1[0][ch].as_ptr() as *const __m512i);
            let mut r02 = _mm512_load_si512(self.a2[0][ch].as_ptr() as *const __m512i);

            let mut r10 = _mm512_load_si512(self.a0[1][ch].as_ptr() as *const __m512i);
            let mut r11 = _mm512_load_si512(self.a1[1][ch].as_ptr() as *const __m512i);
            let mut r12 = _mm512_load_si512(self.a2[1][ch].as_ptr() as *const __m512i);

            let mut rs0 = _mm512_load_si512(self.a0[2][ch].as_ptr() as *const __m512i);
            let mut rs1 = _mm512_load_si512(self.a1[2][ch].as_ptr() as *const __m512i);
            let mut rs2 = _mm512_load_si512(self.a2[2][ch].as_ptr() as *const __m512i);

            for k in 0..n {
                let u0 = _mm512_load_si512(self.u0[ch][k].as_ptr() as *const __m512i);
                let u1 = _mm512_load_si512(self.u1[ch][k].as_ptr() as *const __m512i);
                let v0 = _mm512_load_si512(self.v0[ch][k].as_ptr() as *const __m512i);
                let v1 = _mm512_load_si512(self.v1[ch][k].as_ptr() as *const __m512i);

                let u0l = _mm512_and_si512(u0, v_mask52);
                let u0h = _mm512_srli_epi64::<52>(u0);
                let v0l = _mm512_and_si512(v0, v_mask52);
                let v0h = _mm512_srli_epi64::<52>(v0);
                ifma_mac_3limb(&mut r00, &mut r01, &mut r02, u0l, u0h, v0l, v0h);

                let u1l = _mm512_and_si512(u1, v_mask52);
                let u1h = _mm512_srli_epi64::<52>(u1);
                let v1l = _mm512_and_si512(v1, v_mask52);
                let v1h = _mm512_srli_epi64::<52>(v1);
                ifma_mac_3limb(&mut r10, &mut r11, &mut r12, u1l, u1h, v1l, v1h);

                let us = add_lazy_f8(u0, u1, v_eps);
                let vs = add_lazy_f8(v0, v1, v_eps);
                let usl = _mm512_and_si512(us, v_mask52);
                let ush = _mm512_srli_epi64::<52>(us);
                let vsl = _mm512_and_si512(vs, v_mask52);
                let vsh = _mm512_srli_epi64::<52>(vs);
                ifma_mac_3limb(&mut rs0, &mut rs1, &mut rs2, usl, ush, vsl, vsh);
            }

            _mm512_store_si512(self.a0[0][ch].as_mut_ptr() as *mut __m512i, r00);
            _mm512_store_si512(self.a1[0][ch].as_mut_ptr() as *mut __m512i, r01);
            _mm512_store_si512(self.a2[0][ch].as_mut_ptr() as *mut __m512i, r02);

            _mm512_store_si512(self.a0[1][ch].as_mut_ptr() as *mut __m512i, r10);
            _mm512_store_si512(self.a1[1][ch].as_mut_ptr() as *mut __m512i, r11);
            _mm512_store_si512(self.a2[1][ch].as_mut_ptr() as *mut __m512i, r12);

            _mm512_store_si512(self.a0[2][ch].as_mut_ptr() as *mut __m512i, rs0);
            _mm512_store_si512(self.a1[2][ch].as_mut_ptr() as *mut __m512i, rs1);
            _mm512_store_si512(self.a2[2][ch].as_mut_ptr() as *mut __m512i, rs2);
        }
        self.batch_count += n as u32;
        self.buf_len = 0;
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn push8(
        &mut self,
        f0: Fq4x8,
        f1: Fq4x8,
        g0: Fq4x8,
        g1: Fq4x8,
        v_mask52: __m512i,
        v_eps: __m512i,
        v_p: __m512i,
    ) {
        debug_assert_eq!((self as *const Self as usize) % 64, 0);
        let k = self.buf_len;
        debug_assert!(k < IFMA_TRIPLE_TILE);
        // Lazy Karatsuba-9 expansion for `f0` and `g0` (`< 2^64`).
        let f0_01 = add_lazy_f8(f0[0], f0[1], v_eps);
        let f0_23 = add_lazy_f8(f0[2], f0[3], v_eps);
        let f0_02 = add_lazy_f8(f0[0], f0[2], v_eps);
        let f0_13 = add_lazy_f8(f0[1], f0[3], v_eps);
        let f0_0123 = add_lazy_f8(add_lazy_f8(f0_01, f0[2], v_eps), f0[3], v_eps);
        let u0s = [f0[0], f0[1], f0_01, f0[2], f0[3], f0_23, f0_02, f0_13, f0_0123];

        // Canonical `< P` Karatsuba-9 expansion for `f1` so `add_lazy(u0, u1)` never wraps.
        let f1_01 = add_f8(f1[0], f1[1], v_eps, v_p);
        let f1_23 = add_f8(f1[2], f1[3], v_eps, v_p);
        let f1_02 = add_f8(f1[0], f1[2], v_eps, v_p);
        let f1_13 = add_f8(f1[1], f1[3], v_eps, v_p);
        let f1_0123 = add_f8(f1_01, f1_23, v_eps, v_p);
        let u1s = [f1[0], f1[1], f1_01, f1[2], f1[3], f1_23, f1_02, f1_13, f1_0123];

        let g0_01 = add_lazy_f8(g0[0], g0[1], v_eps);
        let g0_23 = add_lazy_f8(g0[2], g0[3], v_eps);
        let g0_02 = add_lazy_f8(g0[0], g0[2], v_eps);
        let g0_13 = add_lazy_f8(g0[1], g0[3], v_eps);
        let g0_0123 = add_lazy_f8(add_lazy_f8(g0_01, g0[2], v_eps), g0[3], v_eps);
        let v0s = [g0[0], g0[1], g0_01, g0[2], g0[3], g0_23, g0_02, g0_13, g0_0123];

        let g1_01 = add_f8(g1[0], g1[1], v_eps, v_p);
        let g1_23 = add_f8(g1[2], g1[3], v_eps, v_p);
        let g1_02 = add_f8(g1[0], g1[2], v_eps, v_p);
        let g1_13 = add_f8(g1[1], g1[3], v_eps, v_p);
        let g1_0123 = add_f8(g1_01, g1_23, v_eps, v_p);
        let v1s = [g1[0], g1[1], g1_01, g1[2], g1[3], g1_23, g1_02, g1_13, g1_0123];

        for ch in 0..9 {
            _mm512_store_si512(self.u0[ch][k].as_mut_ptr() as *mut __m512i, u0s[ch]);
            _mm512_store_si512(self.u1[ch][k].as_mut_ptr() as *mut __m512i, u1s[ch]);
            _mm512_store_si512(self.v0[ch][k].as_mut_ptr() as *mut __m512i, v0s[ch]);
            _mm512_store_si512(self.v1[ch][k].as_mut_ptr() as *mut __m512i, v1s[ch]);
        }
        self.buf_len = k + 1;
        if self.buf_len == IFMA_TRIPLE_TILE {
            self.flush_tile(v_mask52, v_eps);
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) unsafe fn finish(mut self) -> [Fq4; 3] {
        if self.buf_len > 0 {
            let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
            let v_eps = _mm512_set1_epi64(EPSILON as i64);
            self.flush_tile(v_mask52, v_eps);
        }
        if self.batch_count > 0 {
            self.flush_limbs();
        }
        let recombine = |c: [F; 9]| -> Fq4 {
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
        };
        let e0 = recombine(self.flushed[0]);
        let e1 = recombine(self.flushed[1]);
        let es = recombine(self.flushed[2]);
        let three_e0 = e0.add(e0).add(e0);
        let two_e1 = e1.add(e1);
        let six_e1 = two_e1.add(two_e1).add(two_e1);
        let e2 = three_e0.add(six_e1).sub(es.add(es));
        [e0, e1, e2]
    }
}

/// 8-wide AVX-512IFMA box-blur run accumulator over phase-packed sequential `(r0_sl, r1_sl)` and
/// `g_ring` rows using blocked channel-outer `IfmaTripleProdAcc`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_blur_run_prod_v2_ifma(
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
    let mut acc = IfmaTripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);

    let r0p = r0_sl.as_ptr();
    let r1p = r1_sl.as_ptr();
    let gap = ga.as_ptr();
    let gbp = gb.map(|s| s.as_ptr());
    let gcp = gc.map(|s| s.as_ptr());

    let mut t = 0usize;
    while t + 8 <= run {
        let r0 = load_fq4x8(r0p.add(t), idx01, idx23);
        let r1 = load_fq4x8(r1p.add(t), idx01, idx23);

        let h = h_base + 2 * t;
        let a0 = load_fq4x8(gap.add(h), idx01, idx23);
        let a1 = load_fq4x8(gap.add(h + 8), idx01, idx23);
        let (mut g0, mut g1) = deinterleave_fq4x8(a0, a1, idx_even, idx_odd);
        if let Some(p) = gbp {
            let b0 = load_fq4x8(p.add(h), idx01, idx23);
            let b1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gb0, gb1) = deinterleave_fq4x8(b0, b1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gb0, v_eps, v_p);
            g1 = fq4x8_add(g1, gb1, v_eps, v_p);
        }
        if let Some(p) = gcp {
            let c0 = load_fq4x8(p.add(h), idx01, idx23);
            let c1 = load_fq4x8(p.add(h + 8), idx01, idx23);
            let (gc0, gc1) = deinterleave_fq4x8(c0, c1, idx_even, idx_odd);
            g0 = fq4x8_add(g0, gc0, v_eps, v_p);
            g1 = fq4x8_add(g1, gc1, v_eps, v_p);
        }

        acc.push8(r0, r1, g0, g1, v_mask52, v_eps, v_p);
        t += 8;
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

/// 8-wide AVX-512IFMA switchover R5 interior run kernel with persistent per-worker
/// [`IfmaTripleProdAcc`], lazy multi-row `fq4x8_mul_const_sum_n` (1 reduction/output),
/// sequential phase-packed `bconv`, 4-output `fq4_dot_u8_x4_ifma`, and in-kernel `< 8` tail.
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_r5_interior_run_v2_ifma(
    acc: &mut IfmaTripleProdAcc,
    tail: &mut [crate::fext::Fq4KaraProdAcc; 3],
    r0_rows: [&[Fq4]; 3],
    r1_rows: [&[Fq4]; 3],
    hi_vals: &[Fq4],
    span: usize,
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    mut out0: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    mut out1: Option<&mut [core::mem::MaybeUninit<Fq4>]>,
    run: usize,
) {
    let n_rows = hi_vals.len();
    assert!((1..=3).contains(&n_rows));
    assert_eq!(eq_exp.len(), span);
    let pair_span = span << 1;
    assert!(g_bytes.len() >= run * pair_span);
    for row_i in 0..n_rows {
        assert!(r0_rows[row_i].len() >= run && r1_rows[row_i].len() >= run);
    }
    if let (Some(s0), Some(s1)) = (out0.as_deref(), out1.as_deref()) {
        assert!(s0.len() >= run && s1.len() >= run);
    }

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);

    let mut t = 0usize;
    if run >= 8 {
        let c_hi = [
            Fq4ConstIfma::new(hi_vals[0]),
            Fq4ConstIfma::new(hi_vals[1.min(n_rows - 1)]),
            Fq4ConstIfma::new(hi_vals[2.min(n_rows - 1)]),
        ];
        let zero4 = [_mm512_setzero_si512(); 4];
        while t + 8 <= run {
            let mut p0s = [zero4; 3];
            let mut p1s = [zero4; 3];
            for row_i in 0..n_rows {
                p0s[row_i] = load_fq4x8(r0_rows[row_i].as_ptr().add(t), idx01, idx23);
                p1s[row_i] = load_fq4x8(r1_rows[row_i].as_ptr().add(t), idx01, idx23);
            }
            let f0 =
                fq4x8_mul_const_sum_n(&p0s, &c_hi, n_rows, v_mask52, v_k104, v_eps, v_p, v_one);
            let f1 =
                fq4x8_mul_const_sum_n(&p1s, &c_hi, n_rows, v_mask52, v_k104, v_eps, v_p, v_one);

            if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                store_fq4x8((s0.as_mut_ptr() as *mut Fq4).add(t), f0);
                store_fq4x8((s1.as_mut_ptr() as *mut Fq4).add(t), f1);
            }

            let base0 = t * pair_span;
            let q0 = fq4_dot_u8_x4_ifma(
                eq_exp,
                &g_bytes[base0..base0 + span],
                &g_bytes[base0 + span..base0 + 2 * span],
                &g_bytes[base0 + 2 * span..base0 + 3 * span],
                &g_bytes[base0 + 3 * span..base0 + 4 * span],
            );
            let base1 = base0 + 4 * span;
            let q1 = fq4_dot_u8_x4_ifma(
                eq_exp,
                &g_bytes[base1..base1 + span],
                &g_bytes[base1 + span..base1 + 2 * span],
                &g_bytes[base1 + 2 * span..base1 + 3 * span],
                &g_bytes[base1 + 3 * span..base1 + 4 * span],
            );
            let base2 = base0 + 8 * span;
            let q2 = fq4_dot_u8_x4_ifma(
                eq_exp,
                &g_bytes[base2..base2 + span],
                &g_bytes[base2 + span..base2 + 2 * span],
                &g_bytes[base2 + 2 * span..base2 + 3 * span],
                &g_bytes[base2 + 3 * span..base2 + 4 * span],
            );
            let base3 = base0 + 12 * span;
            let q3 = fq4_dot_u8_x4_ifma(
                eq_exp,
                &g_bytes[base3..base3 + span],
                &g_bytes[base3 + span..base3 + 2 * span],
                &g_bytes[base3 + 2 * span..base3 + 3 * span],
                &g_bytes[base3 + 3 * span..base3 + 4 * span],
            );
            let g0_arr = [q0[0], q0[2], q1[0], q1[2], q2[0], q2[2], q3[0], q3[2]];
            let g1_arr = [q0[1], q0[3], q1[1], q1[3], q2[1], q2[3], q3[1], q3[3]];
            let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
            let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);

            acc.push8(f0, f1, g0, g1, v_mask52, v_eps, v_p);
            t += 8;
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
        let g0 = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base..base + span]);
        let g1 = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base + span..base + pair_span]);
        tail[0].mac(f0, g0);
        tail[1].mac(f1, g1);
        tail[2].mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
        t += 1;
    }
}

/// Fused AVX-512IFMA switchover v2 pass for `SC1`: folds `fa_cur_sl` in place against `fa_1_sl`
/// with `r_sw`, materializes `ga_dst` via 4-output `fq4_dot_u8_x4_ifma` (4x fewer `eq_exp` loads),
/// and accumulates `[e0, e1, e2]` in blocked channel-outer [`IfmaTripleProdAcc`].
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sc1_fold_fa_and_mat_ga_v2_ifma(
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
    assert_eq!(ga_dst.len(), 2 * count);
    assert_eq!(fa_cur_sl.len(), 2 * count);
    assert_eq!(fa_1_sl.len(), 2 * count);
    let block_span = 1usize << k_switch;
    assert_eq!(eq_exp.len(), block_span);

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r_sw);

    let mut acc = IfmaTripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa0_ptr = fa_cur_sl.as_mut_ptr();
    let fa1_ptr = fa_1_sl.as_ptr();
    let mut off = 0usize;
    while off + 8 <= count
        && 2 * (pair_lo + off) + 16 <= active_blocks
        && ((2 * (pair_lo + off) + 16) << k_switch) <= g_bytes.len()
    {
        let idx = 2 * off;
        let a0 = load_fq4x8(fa0_ptr.add(idx), idx01, idx23);
        let b0 = load_fq4x8(fa1_ptr.add(idx), idx01, idx23);
        let fa0 = fq4x8_add(
            a0,
            fq4x8_mul_const(fq4x8_sub(b0, a0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fa0_ptr.add(idx), fa0);

        let a1 = load_fq4x8(fa0_ptr.add(idx + 8), idx01, idx23);
        let b1 = load_fq4x8(fa1_ptr.add(idx + 8), idx01, idx23);
        let fa1 = fq4x8_add(
            a1,
            fq4x8_mul_const(fq4x8_sub(b1, a1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fa0_ptr.add(idx + 8), fa1);

        let (f0, f1) = deinterleave_fq4x8(fa0, fa1, idx_even, idx_odd);

        let b0 = (2 * (pair_lo + off)) << k_switch;
        let q0 = fq4_dot_u8_x4_ifma(
            eq_exp,
            &g_bytes[b0..b0 + block_span],
            &g_bytes[b0 + block_span..b0 + 2 * block_span],
            &g_bytes[b0 + 2 * block_span..b0 + 3 * block_span],
            &g_bytes[b0 + 3 * block_span..b0 + 4 * block_span],
        );
        let b1 = b0 + 4 * block_span;
        let q1 = fq4_dot_u8_x4_ifma(
            eq_exp,
            &g_bytes[b1..b1 + block_span],
            &g_bytes[b1 + block_span..b1 + 2 * block_span],
            &g_bytes[b1 + 2 * block_span..b1 + 3 * block_span],
            &g_bytes[b1 + 3 * block_span..b1 + 4 * block_span],
        );
        let b2 = b0 + 8 * block_span;
        let q2 = fq4_dot_u8_x4_ifma(
            eq_exp,
            &g_bytes[b2..b2 + block_span],
            &g_bytes[b2 + block_span..b2 + 2 * block_span],
            &g_bytes[b2 + 2 * block_span..b2 + 3 * block_span],
            &g_bytes[b2 + 3 * block_span..b2 + 4 * block_span],
        );
        let b3 = b0 + 12 * block_span;
        let q3 = fq4_dot_u8_x4_ifma(
            eq_exp,
            &g_bytes[b3..b3 + block_span],
            &g_bytes[b3 + block_span..b3 + 2 * block_span],
            &g_bytes[b3 + 2 * block_span..b3 + 3 * block_span],
            &g_bytes[b3 + 3 * block_span..b3 + 4 * block_span],
        );
        for (k, q) in [q0, q1, q2, q3].iter().enumerate() {
            let base = idx + 4 * k;
            ga_dst.get_unchecked_mut(base).write(q[0]);
            ga_dst.get_unchecked_mut(base + 1).write(q[1]);
            ga_dst.get_unchecked_mut(base + 2).write(q[2]);
            ga_dst.get_unchecked_mut(base + 3).write(q[3]);
        }
        let g0_arr = [q0[0], q0[2], q1[0], q1[2], q2[0], q2[2], q3[0], q3[2]];
        let g1_arr = [q0[1], q0[3], q1[1], q1[3], q2[1], q2[3], q3[1], q3[3]];
        let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
        let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);

        acc.push8(f0, f1, g0, g1, v_mask52, v_eps, v_p);
        off += 8;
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
        let g0 = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base0..base0 + avail0]);
        ga_dst[idx].write(g0);

        let blk1 = blk0 + 1;
        let g1 = if blk1 < active_blocks {
            let base1 = blk1 << k_switch;
            let avail1 = (g_bytes.len() - base1).min(block_span);
            let v = fq4_dot_u8_preexp_ifma(eq_exp, &g_bytes[base1..base1 + avail1]);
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

/// Fused AVX-512IFMA dense degree-2 sum-check v2 chunk using blocked channel-outer
/// [`IfmaTripleProdAcc`] (8x less accumulator memory traffic, 33% fewer Karatsuba expansions).
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn sc1_dense_fold_eval_v2_ifma(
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

    let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let idx_even = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    let idx_odd = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
    let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
    let v_k104 = _mm512_set1_epi64(K104 as i64);
    let v_eps = _mm512_set1_epi64(EPSILON as i64);
    let v_p = _mm512_set1_epi64(P as i64);
    let v_one = _mm512_set1_epi64(1);
    let r_const = Fq4ConstIfma::new(r);

    let mut acc = IfmaTripleProdAcc::new();
    let mut tail0 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail1 = crate::fext::Fq4KaraProdAcc::default();
    let mut tail2 = crate::fext::Fq4KaraProdAcc::default();

    let fa_ptr = fa_cur.as_ptr();
    let ga_ptr = ga_cur.as_ptr();
    let fd_ptr = fa_dst.as_mut_ptr() as *mut Fq4;
    let gd_ptr = ga_dst.as_mut_ptr() as *mut Fq4;

    let mut off = 0usize;
    while off + 8 <= count {
        let s = (pair_lo + off) << 2;
        let d = 2 * off;

        let x0 = load_fq4x8(fa_ptr.add(s), idx01, idx23);
        let x1 = load_fq4x8(fa_ptr.add(s + 8), idx01, idx23);
        let (fev0, fod0) = deinterleave_fq4x8(x0, x1, idx_even, idx_odd);
        let fa0 = fq4x8_add(
            fev0,
            fq4x8_mul_const(fq4x8_sub(fod0, fev0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let x2 = load_fq4x8(fa_ptr.add(s + 16), idx01, idx23);
        let x3 = load_fq4x8(fa_ptr.add(s + 24), idx01, idx23);
        let (fev1, fod1) = deinterleave_fq4x8(x2, x3, idx_even, idx_odd);
        let fa1 = fq4x8_add(
            fev1,
            fq4x8_mul_const(fq4x8_sub(fod1, fev1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(fd_ptr.add(d), fa0);
        store_fq4x8(fd_ptr.add(d + 8), fa1);
        let (f0, f1) = deinterleave_fq4x8(fa0, fa1, idx_even, idx_odd);

        let y0 = load_fq4x8(ga_ptr.add(s), idx01, idx23);
        let y1 = load_fq4x8(ga_ptr.add(s + 8), idx01, idx23);
        let (gev0, god0) = deinterleave_fq4x8(y0, y1, idx_even, idx_odd);
        let ga0 = fq4x8_add(
            gev0,
            fq4x8_mul_const(fq4x8_sub(god0, gev0, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        let y2 = load_fq4x8(ga_ptr.add(s + 16), idx01, idx23);
        let y3 = load_fq4x8(ga_ptr.add(s + 24), idx01, idx23);
        let (gev1, god1) = deinterleave_fq4x8(y2, y3, idx_even, idx_odd);
        let ga1 = fq4x8_add(
            gev1,
            fq4x8_mul_const(fq4x8_sub(god1, gev1, v_eps), &r_const, v_mask52, v_k104, v_eps, v_p, v_one),
            v_eps,
            v_p,
        );
        store_fq4x8(gd_ptr.add(d), ga0);
        store_fq4x8(gd_ptr.add(d + 8), ga1);
        let (g0, g1) = deinterleave_fq4x8(ga0, ga1, idx_even, idx_odd);

        acc.push8(f0, f1, g0, g1, v_mask52, v_eps, v_p);
        off += 8;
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
    fn ifma_fq4x8_ops_and_prod_acc_match_scalar_exact() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-ifma-fq4x8-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let edge = [
            Fq4::ZERO,
            Fq4::ONE,
            Fq4::U,
            Fq4::V,
            Fq4::UV,
            top,
            Fq4::from_base_coeffs(F(P - 1), F(0), F(1 << 32), F(P - 2)),
            Fq4::sample_uniform(&mut xof),
        ];
        // SAFETY: `ifma_allowed()` checked above.
        unsafe {
            verify_ifma_ops(&edge, &mut xof);
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn verify_ifma_ops(edge: &[Fq4; 8], xof: &mut Shake256) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);

        // 1. Load/store roundtrip + square + mul_const on edge + random batches.
        for batch in 0..32usize {
            let xs: [Fq4; 8] = if batch == 0 {
                *edge
            } else {
                core::array::from_fn(|_| Fq4::sample_uniform(xof))
            };
            let r = if batch == 0 {
                edge[5]
            } else {
                Fq4::sample_uniform(xof)
            };
            let v = load_fq4x8(xs.as_ptr(), idx01, idx23);
            let mut rt = [Fq4::ZERO; 8];
            store_fq4x8(rt.as_mut_ptr(), v);
            assert_eq!(rt, xs, "load/store roundtrip batch={batch}");

            let sq = fq4x8_square(v, v_mask52, v_k104, v_eps, v_p, v_one);
            let mut sq_out = [Fq4::ZERO; 8];
            store_fq4x8(sq_out.as_mut_ptr(), sq);
            for k in 0..8 {
                assert_eq!(sq_out[k], xs[k].square(), "square batch={batch} lane={k}");
            }

            let rc = Fq4ConstIfma::new(r);
            let prod = fq4x8_mul_const(v, &rc, v_mask52, v_k104, v_eps, v_p, v_one);
            let mut prod_out = [Fq4::ZERO; 8];
            store_fq4x8(prod_out.as_mut_ptr(), prod);
            for k in 0..8 {
                assert_eq!(prod_out[k], xs[k].mul(r), "mul_const batch={batch} lane={k}");
            }
        }

        // 2. IfmaFq4ProdAcc crossing IFMA_FLUSH_LIMIT=512 (600 batches = 4800 terms, including all P-1).
        let mut acc = IfmaFq4ProdAcc::new();
        let mut want = Fq4::ZERO;
        let top = edge[5];
        let top8 = [top; 8];
        let v_top = load_fq4x8(top8.as_ptr(), idx01, idx23);
        for b in 0..600usize {
            if b % 5 == 0 {
                acc.mac8(v_top, v_top, v_mask52, v_eps);
                for _ in 0..8 {
                    want = want.add(top.mul(top));
                }
            } else {
                let xs: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let ys: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let vx = load_fq4x8(xs.as_ptr(), idx01, idx23);
                let vy = load_fq4x8(ys.as_ptr(), idx01, idx23);
                acc.mac8(vx, vy, v_mask52, v_eps);
                for k in 0..8 {
                    want = want.add(xs[k].mul(ys[k]));
                }
            }
        }
        assert_eq!(acc.reduce(), want, "IfmaFq4ProdAcc 4800-term flush stress mismatch");
    }

    fn expand_eq_test(eq: &[Fq4]) -> Vec<[u64; 8]> {
        eq.iter()
            .map(|q| {
                let c = q.to_base_coeffs();
                [
                    c[0].0 & 0xffff_ffff,
                    c[0].0 >> 32,
                    c[1].0 & 0xffff_ffff,
                    c[1].0 >> 32,
                    c[2].0 & 0xffff_ffff,
                    c[2].0 >> 32,
                    c[3].0 & 0xffff_ffff,
                    c[3].0 >> 32,
                ]
            })
            .collect()
    }

    fn scalar_dot_u8(eq: &[Fq4], bytes: &[u8]) -> Fq4 {
        let mut acc = Fq4::ZERO;
        for (&w, &b) in eq.iter().zip(bytes.iter()) {
            acc = acc.add(w.mul_f(F(b as u64)));
        }
        acc
    }

    #[test]
    fn ifma_triple_prod_acc_and_mul_const_sum_n_match_scalar_exact() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-ifma-triple-acc-and-sum-n-test");
        // SAFETY: `ifma_allowed()` checked above.
        unsafe {
            verify_ifma_triple_and_sum_n(&mut xof);
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn verify_ifma_triple_and_sum_n(xof: &mut Shake256) {
        let idx01 = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
        let idx23 = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
        let v_mask52 = _mm512_set1_epi64(MASK52 as i64);
        let v_k104 = _mm512_set1_epi64(K104 as i64);
        let v_eps = _mm512_set1_epi64(EPSILON as i64);
        let v_p = _mm512_set1_epi64(P as i64);
        let v_one = _mm512_set1_epi64(1);
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));

        // 1. IfmaTripleProdAcc (stack & Box) across odd batch counts, tile boundaries, and flush limit.
        for &n_batches in &[1usize, 3, 7, 8, 9, 17, 65, 520] {
            let mut stack_acc = IfmaTripleProdAcc::new();
            let mut box_acc = Box::new(IfmaTripleProdAcc::new());
            let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
            for b in 0..n_batches {
                let f0_arr: [Fq4; 8] = if b % 7 == 0 {
                    [top; 8]
                } else {
                    core::array::from_fn(|_| Fq4::sample_uniform(xof))
                };
                let f1_arr: [Fq4; 8] = if b % 11 == 0 {
                    [top; 8]
                } else {
                    core::array::from_fn(|_| Fq4::sample_uniform(xof))
                };
                let g0_arr: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let g1_arr: [Fq4; 8] = core::array::from_fn(|_| Fq4::sample_uniform(xof));
                let f0 = load_fq4x8(f0_arr.as_ptr(), idx01, idx23);
                let f1 = load_fq4x8(f1_arr.as_ptr(), idx01, idx23);
                let g0 = load_fq4x8(g0_arr.as_ptr(), idx01, idx23);
                let g1 = load_fq4x8(g1_arr.as_ptr(), idx01, idx23);
                stack_acc.push8(f0, f1, g0, g1, v_mask52, v_eps, v_p);
                box_acc.push8(f0, f1, g0, g1, v_mask52, v_eps, v_p);
                for lane in 0..8 {
                    let a0 = f0_arr[lane];
                    let a1 = f1_arr[lane];
                    let b0 = g0_arr[lane];
                    let b1 = g1_arr[lane];
                    w0 = w0.add(a0.mul(b0));
                    w1 = w1.add(a1.mul(b1));
                    w2 = w2.add(a1.add(a1).sub(a0).mul(b1.add(b1).sub(b0)));
                }
            }
            assert_eq!(stack_acc.finish(), [w0, w1, w2], "stack TripleProdAcc n_batches={n_batches}");
            assert_eq!(box_acc.finish(), [w0, w1, w2], "box TripleProdAcc n_batches={n_batches}");
        }

        // 2. fq4x8_mul_const_sum_n for n_rows = 1, 2, 3 including worst-case P-1 limbs.
        for n_rows in 1..=3usize {
            for trial in 0..8usize {
                let mut p_arrs = [[Fq4::ZERO; 8]; 3];
                let mut cs_val = [Fq4::ZERO; 3];
                let mut ps = [[_mm512_setzero_si512(); 4]; 3];
                for r in 0..n_rows {
                    p_arrs[r] = if trial == 0 {
                        [top; 8]
                    } else {
                        core::array::from_fn(|_| Fq4::sample_uniform(xof))
                    };
                    cs_val[r] = if trial == 0 { top } else { Fq4::sample_uniform(xof) };
                    ps[r] = load_fq4x8(p_arrs[r].as_ptr(), idx01, idx23);
                }
                let cs = [
                    Fq4ConstIfma::new(cs_val[0]),
                    Fq4ConstIfma::new(cs_val[1]),
                    Fq4ConstIfma::new(cs_val[2]),
                ];
                let got_v =
                    fq4x8_mul_const_sum_n(&ps, &cs, n_rows, v_mask52, v_k104, v_eps, v_p, v_one);
                let mut got = [Fq4::ZERO; 8];
                store_fq4x8(got.as_mut_ptr(), got_v);
                for lane in 0..8 {
                    let mut want = Fq4::ZERO;
                    for r in 0..n_rows {
                        want = want.add(p_arrs[r][lane].mul(cs_val[r]));
                    }
                    assert_eq!(got[lane], want, "mul_const_sum_n n_rows={n_rows} trial={trial} lane={lane}");
                }
            }
        }
    }

    #[test]
    fn ifma_sc1_v2_kernels_match_scalar_across_odd_lengths() {
        if !crate::simd::ifma_allowed() {
            return;
        }
        let mut xof = Shake256::new();
        xof.absorb(b"sc2-ifma-sc1-v2-kernels-odd-lengths");
        // SAFETY: `ifma_allowed()` checked above.
        unsafe {
            verify_ifma_sc1_v2_kernels(&mut xof);
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn verify_ifma_sc1_v2_kernels(xof: &mut Shake256) {
        // 1. sc1_dot_pair_blocks_packed3_v2_ifma across span = 2, 4, 8, 16 and odd/even runs.
        for &span in &[2usize, 4, 8, 16] {
            let pair_span = span << 1;
            for &run in &[0usize, 1, 2, 3, 5, 7, 9, 13] {
                let mut raw = vec![0u8; (run * pair_span + 3) * 2];
                xof.squeeze(&mut raw);
                let col: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c) % 766)
                    .collect();
                let triples: Vec<Fq4> =
                    (0..run * 3 * span + 5).map(|_| Fq4::sample_uniform(xof)).collect();
                let got = sc1_dot_pair_blocks_packed3_v2_ifma(&col, &triples, span);
                let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
                for k in 0..run {
                    let cb = k * pair_span;
                    let tb = k * 3 * span;
                    for i in 0..span {
                        let x = col[cb + i] as u64;
                        let y = col[cb + span + i] as u64;
                        let z = 2 * y + 765 - x;
                        w0 = w0.add(triples[tb + 3 * i].mul_f(F(x)));
                        w1 = w1.add(triples[tb + 3 * i + 1].mul_f(F(y)));
                        w2 = w2.add(triples[tb + 3 * i + 2].mul_f(F(z)));
                    }
                }
                assert_eq!(got, [w0, w1, w2], "packed3_v2_ifma span={span} run={run}");
            }
        }

        // 2. fq4_dot_u8_x4_ifma & sc1_fill_g_ring_row_ifma across odd span and odd h_cnt.
        for &span in &[1usize, 2, 3, 7, 16, 32, 33] {
            let eq: Vec<Fq4> = (0..span).map(|_| Fq4::sample_uniform(xof)).collect();
            let eq_exp = expand_eq_test(&eq);
            for &h_cnt in &[0usize, 1, 2, 3, 4, 5, 7, 9, 13] {
                let mut row = vec![0u8; h_cnt * span + 5];
                xof.squeeze(&mut row);
                let mut dst = vec![Fq4::ZERO; h_cnt];
                sc1_fill_g_ring_row_ifma(&eq_exp, &row, &mut dst);
                for h in 0..h_cnt {
                    let want = scalar_dot_u8(&eq, &row[h * span..(h + 1) * span]);
                    assert_eq!(dst[h], want, "fill_g_ring_row_ifma span={span} h_cnt={h_cnt} h={h}");
                }
            }
        }

        // 3. sc1_blur_run_prod_v2_ifma across odd runs (including > 64 pairs) and odd h_base.
        for &run in &[0usize, 1, 3, 7, 8, 9, 15, 17, 65] {
            for &h_base in &[0usize, 1, 3] {
                let r0: Vec<Fq4> = (0..run + 2).map(|_| Fq4::sample_uniform(xof)).collect();
                let r1: Vec<Fq4> = (0..run + 2).map(|_| Fq4::sample_uniform(xof)).collect();
                let glen = h_base + 2 * run + 3;
                let ga: Vec<Fq4> = (0..glen).map(|_| Fq4::sample_uniform(xof)).collect();
                let gb: Vec<Fq4> = (0..glen).map(|_| Fq4::sample_uniform(xof)).collect();
                let gc: Vec<Fq4> = (0..glen).map(|_| Fq4::sample_uniform(xof)).collect();
                for mode in 0..3usize {
                    let (ob, oc) = match mode {
                        0 => (None, None),
                        1 => (Some(gb.as_slice()), None),
                        _ => (Some(gb.as_slice()), Some(gc.as_slice())),
                    };
                    let got = sc1_blur_run_prod_v2_ifma(&r0, &r1, &ga, ob, oc, h_base, run);
                    let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
                    for t in 0..run {
                        let h = h_base + 2 * t;
                        let mut g0 = ga[h];
                        let mut g1 = ga[h + 1];
                        if let Some(s) = ob {
                            g0 = g0.add(s[h]);
                            g1 = g1.add(s[h + 1]);
                        }
                        if let Some(s) = oc {
                            g0 = g0.add(s[h]);
                            g1 = g1.add(s[h + 1]);
                        }
                        w0 = w0.add(r0[t].mul(g0));
                        w1 = w1.add(r1[t].mul(g1));
                        w2 = w2.add(r1[t].add(r1[t]).sub(r0[t]).mul(g1.add(g1).sub(g0)));
                    }
                    assert_eq!(got, [w0, w1, w2], "blur_run_prod_v2_ifma run={run} h_base={h_base} mode={mode}");
                }
            }
        }

        // 4. sc1_r5_interior_run_v2_ifma with persistent Box<IfmaTripleProdAcc>, odd runs, n_rows=1..=3.
        for &span in &[4usize, 16, 32] {
            let eq: Vec<Fq4> = (0..span).map(|_| Fq4::sample_uniform(xof)).collect();
            let eq_exp = expand_eq_test(&eq);
            let mut acc = Box::new(IfmaTripleProdAcc::new());
            let mut tail = [
                crate::fext::Fq4KaraProdAcc::default(),
                crate::fext::Fq4KaraProdAcc::default(),
                crate::fext::Fq4KaraProdAcc::default(),
            ];
            let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
            for &run in &[1usize, 3, 7, 8, 9, 17, 65] {
                for n_rows in 1..=3usize {
                    let r0v: [Vec<Fq4>; 3] = core::array::from_fn(|_| {
                        (0..run + 1).map(|_| Fq4::sample_uniform(xof)).collect()
                    });
                    let r1v: [Vec<Fq4>; 3] = core::array::from_fn(|_| {
                        (0..run + 1).map(|_| Fq4::sample_uniform(xof)).collect()
                    });
                    let hi: Vec<Fq4> = (0..n_rows).map(|_| Fq4::sample_uniform(xof)).collect();
                    let mut g_bytes = vec![0u8; run * 2 * span + 3];
                    xof.squeeze(&mut g_bytes);
                    let mut out0 = vec![core::mem::MaybeUninit::<Fq4>::uninit(); run];
                    let mut out1 = vec![core::mem::MaybeUninit::<Fq4>::uninit(); run];
                    sc1_r5_interior_run_v2_ifma(
                        &mut acc,
                        &mut tail,
                        [&r0v[0], &r0v[1], &r0v[2]],
                        [&r1v[0], &r1v[1], &r1v[2]],
                        &hi,
                        span,
                        &g_bytes,
                        &eq_exp,
                        Some(&mut out0),
                        Some(&mut out1),
                        run,
                    );
                    for t in 0..run {
                        let mut f0 = Fq4::ZERO;
                        let mut f1 = Fq4::ZERO;
                        for r in 0..n_rows {
                            f0 = f0.add(hi[r].mul(r0v[r][t]));
                            f1 = f1.add(hi[r].mul(r1v[r][t]));
                        }
                        assert_eq!(out0[t].assume_init(), f0, "r5 out0 span={span} run={run} n_rows={n_rows} t={t}");
                        assert_eq!(out1[t].assume_init(), f1, "r5 out1 span={span} run={run} n_rows={n_rows} t={t}");
                        let base = t * 2 * span;
                        let g0 = scalar_dot_u8(&eq, &g_bytes[base..base + span]);
                        let g1 = scalar_dot_u8(&eq, &g_bytes[base + span..base + 2 * span]);
                        w0 = w0.add(f0.mul(g0));
                        w1 = w1.add(f1.mul(g1));
                        w2 = w2.add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
                    }
                }
            }
            let [e0, e1, e2] = acc.finish();
            assert_eq!(
                [e0.add(tail[0].reduce()), e1.add(tail[1].reduce()), e2.add(tail[2].reduce())],
                [w0, w1, w2],
                "r5_interior_run_v2_ifma persistent acc span={span}"
            );
        }

        // 5. sc1_fold_fa_and_mat_ga_v2_ifma across odd count, odd pair_lo, partial trailing g_bytes.
        let k_switch = 4usize;
        let block_span = 1usize << k_switch;
        let eq: Vec<Fq4> = (0..block_span).map(|_| Fq4::sample_uniform(xof)).collect();
        let eq_exp = expand_eq_test(&eq);
        for &(pair_lo, count, odd_active, partial_tail) in &[
            (0usize, 1usize, false, 0usize),
            (0, 3, true, 5),
            (1, 7, false, 3),
            (3, 8, false, 0),
            (2, 9, true, 7),
            (5, 17, false, 1),
            (3, 65, true, 9),
        ] {
            let active_blocks = 2 * (pair_lo + count) - usize::from(odd_active);
            let total_bytes = active_blocks * block_span - partial_tail;
            let mut g_bytes = vec![0u8; total_bytes];
            xof.squeeze(&mut g_bytes);
            let r_sw = Fq4::sample_uniform(xof);
            let fa0_orig: Vec<Fq4> = (0..2 * count).map(|_| Fq4::sample_uniform(xof)).collect();
            let fa1: Vec<Fq4> = (0..2 * count).map(|_| Fq4::sample_uniform(xof)).collect();
            let mut fa0 = fa0_orig.clone();
            let mut ga_dst = vec![core::mem::MaybeUninit::<Fq4>::uninit(); 2 * count];

            let got = sc1_fold_fa_and_mat_ga_v2_ifma(
                &mut fa0,
                &fa1,
                r_sw,
                &mut ga_dst,
                &g_bytes,
                &eq_exp,
                pair_lo,
                active_blocks,
                k_switch,
            );
            let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
            for off in 0..count {
                let idx = 2 * off;
                let f0 = fa0_orig[idx].add(r_sw.mul(fa1[idx].sub(fa0_orig[idx])));
                let f1 = fa0_orig[idx + 1].add(r_sw.mul(fa1[idx + 1].sub(fa0_orig[idx + 1])));
                assert_eq!(fa0[idx], f0);
                assert_eq!(fa0[idx + 1], f1);
                let blk0 = 2 * (pair_lo + off);
                let base0 = blk0 << k_switch;
                let avail0 = (g_bytes.len() - base0).min(block_span);
                let g0 = scalar_dot_u8(&eq, &g_bytes[base0..base0 + avail0]);
                assert_eq!(ga_dst[idx].assume_init(), g0);
                let blk1 = blk0 + 1;
                let g1 = if blk1 < active_blocks {
                    let base1 = blk1 << k_switch;
                    let avail1 = (g_bytes.len() - base1).min(block_span);
                    scalar_dot_u8(&eq, &g_bytes[base1..base1 + avail1])
                } else {
                    Fq4::ZERO
                };
                assert_eq!(ga_dst[idx + 1].assume_init(), g1);
                w0 = w0.add(f0.mul(g0));
                w1 = w1.add(f1.mul(g1));
                w2 = w2.add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
            }
            assert_eq!(got, [w0, w1, w2], "fold_fa_and_mat_ga_v2_ifma pair_lo={pair_lo} count={count}");
        }

        // 6. sc1_dense_fold_eval_v2_ifma across odd count and odd pair_lo.
        for &(pair_lo, count) in &[(0usize, 1usize), (1, 3), (2, 7), (0, 8), (3, 9), (5, 17), (3, 65)] {
            let src_len = (pair_lo + count) << 2;
            let fa_cur: Vec<Fq4> = (0..src_len).map(|_| Fq4::sample_uniform(xof)).collect();
            let ga_cur: Vec<Fq4> = (0..src_len).map(|_| Fq4::sample_uniform(xof)).collect();
            let mut fa_dst = vec![core::mem::MaybeUninit::<Fq4>::uninit(); 2 * count];
            let mut ga_dst = vec![core::mem::MaybeUninit::<Fq4>::uninit(); 2 * count];
            let r = Fq4::sample_uniform(xof);

            let got = sc1_dense_fold_eval_v2_ifma(&fa_cur, &ga_cur, &mut fa_dst, &mut ga_dst, r, pair_lo);
            let (mut w0, mut w1, mut w2) = (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO);
            for off in 0..count {
                let s = (pair_lo + off) << 2;
                let f0 = fa_cur[s].add(r.mul(fa_cur[s + 1].sub(fa_cur[s])));
                let f1 = fa_cur[s + 2].add(r.mul(fa_cur[s + 3].sub(fa_cur[s + 2])));
                let g0 = ga_cur[s].add(r.mul(ga_cur[s + 1].sub(ga_cur[s])));
                let g1 = ga_cur[s + 2].add(r.mul(ga_cur[s + 3].sub(ga_cur[s + 2])));
                assert_eq!(fa_dst[2 * off].assume_init(), f0);
                assert_eq!(fa_dst[2 * off + 1].assume_init(), f1);
                assert_eq!(ga_dst[2 * off].assume_init(), g0);
                assert_eq!(ga_dst[2 * off + 1].assume_init(), g1);
                w0 = w0.add(f0.mul(g0));
                w1 = w1.add(f1.mul(g1));
                w2 = w2.add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
            }
            assert_eq!(got, [w0, w1, w2], "dense_fold_eval_v2_ifma pair_lo={pair_lo} count={count}");
        }
    }
}
