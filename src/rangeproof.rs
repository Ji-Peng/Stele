//! Weighted bit-plane remainder range proof and compact per-plane linear functional bridge.
//!
//! For any integer divisor `D >= 2`, let `L = ceil(log2(D))` and define positive weights:
//! `w_l = 2^l` for `0 <= l < L - 1`, and `w_{L - 1} = D - 2^(L - 1) in [1, 2^(L - 1)]`.
//! Then `sum_{l=0}^{L-1} w_l = D - 1`, every integer `r in [0, D - 1]` admits a canonical binary
//! decomposition `r = sum_l w_l * b_l`, and conversely every `b in {0, 1}^L` represents an exact
//! integer in `[0, D - 1]` with zero slack.
//!
//! In the compact per-plane physical layout, each plane `l in 0..L` occupies
//! `r_plane = ceil(m_w / (64 * m_rem))` chunks of width `m_rem` (zero-filled on
//! `[m_w, 64 * m_rem * r_plane)`), stacked consecutively for `r_rem = L * r_plane` total chunks,
//! while hypercube slots `[64 * m_rem * r_plane, 2^{ell_w})` are virtual zeros. Weighting plane
//! `l`'s outer vector by `eta_fold^l` yields a single rank-1-per-plane linear functional sharing
//! `(bin_0, ...)` across all `L` planes with constant term `sum_l eta_fold^l * b_l~(sigma_rem)`.

use crate::bridge::{build_ring_eval_vectors_fq4, conjugate_fq4};
use crate::fext::{ExtField, Fq4};
use crate::field::{F, P};
use crate::greyhound;
use crate::rel::{
    fq4_limb_weights, gadget_weighted_packed_fq4_term, CtRow, PackedFq4GadgetSpec, RowTerm,
};
use crate::ring::{Rq, D};
use crate::sumcheck_ext::{
    eq_eval_ext, eq_table_ext, sample_fq4_from_rng, CubicUniSumMask4, Transcript,
};
use crate::pool;
use crate::zk::ZkRng;

/// Domain-separation tag for the `nu_bits` quadratic-evaluation Schnorr linearization.
pub const NU_BITS_SCHNORR_DOMAIN: &[u8] = b"stele-nu-bits-schnorr-v1";
const NU_BITS_SCHNORR_CHI_LABEL: &[u8] = b"nu-schnorr-chi";
const NU_BITS_SCHNORR_ETA_LABEL: &[u8] = b"eta_fold";
const TWO_INV: F = F(P.div_ceil(2));

/// Branchless unsigned comparison returning `1u64` if `a >= b` and `0u64` otherwise.
#[inline(always)]
fn ct_ge_u64(a: u64, b: u64) -> u64 {
    let (_, borrow) = a.overflowing_sub(b);
    1u64 ^ (borrow as u64)
}

/// Compute the exact overlap-weighted binary bit-plane weights for interval `[0, divisor - 1]`.
///
/// Returns an empty vector when `divisor <= 1`. For `divisor >= 2`, returns `L = ceil(log2(divisor))`
/// positive weights `[1, 2, ..., 2^{L-2}, divisor - 2^{L-1}]` summing identically to `divisor - 1`.
pub fn overlap_weights(divisor: u64) -> Vec<u64> {
    if divisor <= 1 {
        return Vec::new();
    }
    let l = (64 - (divisor - 1).leading_zeros()) as usize;
    let mut weights = Vec::with_capacity(l);
    for bit in 0..(l - 1) {
        weights.push(1u64 << bit);
    }
    let top = divisor - (1u64 << (l - 1));
    weights.push(top);
    weights
}

/// Canonical greedy binary decomposition of `rem in [0, divisor - 1]` under `weights = overlap_weights(divisor)`.
///
/// Panics if `weights` is empty or `rem >= sum(weights) + 1`.
pub fn decompose_rem(rem: u64, weights: &[u64]) -> Vec<u8> {
    assert!(!weights.is_empty(), "decompose_rem requires at least one bit-plane");
    let l = weights.len();
    let max_val: u64 = weights.iter().sum();
    assert!(rem <= max_val, "remainder {rem} exceeds representable range [0, {max_val}]");
    let mut bits = vec![0u8; l];
    let top_w = weights[l - 1];
    let top_bit = ct_ge_u64(rem, top_w);
    let mask = 0u64.wrapping_sub(top_bit);
    bits[l - 1] = top_bit as u8;
    let rest = rem.wrapping_sub(top_w & mask);
    for bit in 0..(l - 1) {
        bits[bit] = ((rest >> bit) & 1) as u8;
    }
    bits
}

/// Decompose a remainder slice `rem[0..m_w]` into `L` compact bit-planes of length `m_w`
/// (`compact_planes[l][k] in {0, 1}`), leaving slots `[m_w, 2^{ell_w})` as virtual zeros.
///
/// Uses branchless bit-plane extraction with respect to secret remainder values.
pub fn decompose_remainders_compact(rem: &[u64], divisor: u64) -> Vec<Vec<u8>> {
    let weights = overlap_weights(divisor);
    let l = weights.len();
    if l == 0 {
        return Vec::new();
    }
    let m_w = rem.len();
    let mut planes = vec![vec![0u8; m_w]; l];
    let top_w = weights[l - 1];
    for (k, &r) in rem.iter().enumerate() {
        assert!(r < divisor, "remainder {r} out of range [0, {divisor}) at index {k}");
        let top_bit = ct_ge_u64(r, top_w);
        let mask = 0u64.wrapping_sub(top_bit);
        planes[l - 1][k] = top_bit as u8;
        let rest = r.wrapping_sub(top_w & mask);
        for bit in 0..(l - 1) {
            planes[bit][k] = ((rest >> bit) & 1) as u8;
        }
    }
    planes
}

/// Pack `rem[0..m_w]` into the compact per-plane physical ring witness `b_rem` of length
/// `L * r_plane * m_rem` (plus compact per-plane byte vectors and `r_plane`).
///
/// Plane `l in 0..L` occupies physical chunks `[l * r_plane .. (l + 1) * r_plane]` with zero-fill
/// on `[m_w, 64 * m_rem * r_plane)` and virtual zeros beyond `64 * m_rem * r_plane`.
pub fn pack_compact_bit_planes(
    rem: &[u64],
    divisor: u64,
    m_rem: usize,
) -> (Vec<[u8; D]>, Vec<Vec<u8>>, usize) {
    assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
    let compact_planes = decompose_remainders_compact(rem, divisor);
    let l = compact_planes.len();
    if l == 0 {
        return (Vec::new(), compact_planes, 0);
    }
    let m_w = rem.len();
    let slots_per_chunk = D * m_rem;
    let r_plane = m_w.div_ceil(slots_per_chunk).max(1);
    let b_rem = pack_compact_planes_from_bits(&compact_planes, m_rem, r_plane);
    (b_rem, compact_planes, r_plane)
}

/// Runtime toggle for the fixed-plane-count packing arms of
/// [`pack_compact_bit_planes_u64_par`] (`STELE_REM_PACK_FIXED=0` restores the generic loop for
/// plane counts without a dedicated arm). Both produce the same words.
fn pack_fixed_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_REM_PACK_FIXED").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Packs the words `w_lo..w_lo + dst_planes[0].len()` of `L` planes (`L - 1` binary planes of
/// `rest` plus the top-weight plane), with the plane count fixed at compile time.
#[inline]
fn pack_words_fixed<const L: usize, R: crate::edit::RemWord>(
    rem: &[R],
    m_w: usize,
    top_w: u64,
    w_lo: usize,
    dst_planes: &mut [&mut [u64]],
) {
    let count = dst_planes[0].len();
    for local in 0..count {
        let base = (w_lo + local) * D;
        let end = (base + D).min(m_w);
        let mut words = [0u64; L];
        for (off, r) in rem[base..end].iter().enumerate() {
            let r = r.to_u64();
            let top_bit = ct_ge_u64(r, top_w);
            let rest = r.wrapping_sub(top_w & 0u64.wrapping_sub(top_bit));
            for (p, w) in words[..L - 1].iter_mut().enumerate() {
                *w |= ((rest >> p) & 1) << off;
            }
            words[L - 1] |= top_bit << off;
        }
        for (dst, w) in dst_planes.iter_mut().zip(words) {
            dst[local] = w;
        }
    }
}

/// Parallel single-pass decomposition of `rem[0..m_w]` directly into compact bit-packed `u64`
/// planes (`L` vectors of length `ceil(m_w / 64)`) and `r_plane`, without materializing any
/// expanded `[u8; D]` witness buffer.
///
/// Reads `rem` once and keeps all bit-plane extraction branchless with respect to secret
/// remainder values.
pub fn pack_compact_bit_planes_u64_par<R: crate::edit::RemWord>(
    rem: &[R],
    divisor: u64,
    m_rem: usize,
    threads: usize,
) -> (Vec<Vec<u64>>, usize) {
    assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
    let weights = overlap_weights(divisor);
    let l = weights.len();
    if l == 0 {
        return (Vec::new(), 0);
    }
    let m_w = rem.len();
    let top_w = weights[l - 1];
    let slots_per_chunk = D * m_rem;
    let r_plane = m_w.div_ceil(slots_per_chunk).max(1);
    let n_words = m_w.div_ceil(64);

    let mut packed_planes = vec![vec![0u64; n_words]; l];
    if n_words == 0 {
        return (packed_planes, r_plane);
    }

    let pack_word_range = |w_lo: usize, dst_planes: &mut [&mut [u64]]| {
        let count = dst_planes[0].len();
        match l {
            2 => {
                for local in 0..count {
                    let base = (w_lo + local) * D;
                    let end = (base + D).min(m_w);
                    let mut w0 = 0u64;
                    let mut w1 = 0u64;
                    for off in 0..(end - base) {
                        let r = rem[base + off].to_u64();
                        debug_assert!(r < divisor, "remainder {r} out of range [0, {divisor})");
                        let top_bit = ct_ge_u64(r, top_w);
                        let sub_mask = 0u64.wrapping_sub(top_bit);
                        let rest = r.wrapping_sub(top_w & sub_mask);
                        w0 |= (rest & 1) << off;
                        w1 |= top_bit << off;
                    }
                    dst_planes[0][local] = w0;
                    dst_planes[1][local] = w1;
                }
            }
            4 => {
                for local in 0..count {
                    let base = (w_lo + local) * D;
                    let end = (base + D).min(m_w);
                    let mut w0 = 0u64;
                    let mut w1 = 0u64;
                    let mut w2 = 0u64;
                    let mut w3 = 0u64;
                    for off in 0..(end - base) {
                        let r = rem[base + off].to_u64();
                        debug_assert!(r < divisor, "remainder {r} out of range [0, {divisor})");
                        let top_bit = ct_ge_u64(r, top_w);
                        let sub_mask = 0u64.wrapping_sub(top_bit);
                        let rest = r.wrapping_sub(top_w & sub_mask);
                        w0 |= (rest & 1) << off;
                        w1 |= ((rest >> 1) & 1) << off;
                        w2 |= ((rest >> 2) & 1) << off;
                        w3 |= top_bit << off;
                    }
                    dst_planes[0][local] = w0;
                    dst_planes[1][local] = w1;
                    dst_planes[2][local] = w2;
                    dst_planes[3][local] = w3;
                }
            }
            7 => {
                for local in 0..count {
                    let base = (w_lo + local) * D;
                    let end = (base + D).min(m_w);
                    let mut w0 = 0u64;
                    let mut w1 = 0u64;
                    let mut w2 = 0u64;
                    let mut w3 = 0u64;
                    let mut w4 = 0u64;
                    let mut w5 = 0u64;
                    let mut w6 = 0u64;
                    for off in 0..(end - base) {
                        let r = rem[base + off].to_u64();
                        debug_assert!(r < divisor, "remainder {r} out of range [0, {divisor})");
                        let top_bit = ct_ge_u64(r, top_w);
                        let sub_mask = 0u64.wrapping_sub(top_bit);
                        let rest = r.wrapping_sub(top_w & sub_mask);
                        w0 |= (rest & 1) << off;
                        w1 |= ((rest >> 1) & 1) << off;
                        w2 |= ((rest >> 2) & 1) << off;
                        w3 |= ((rest >> 3) & 1) << off;
                        w4 |= ((rest >> 4) & 1) << off;
                        w5 |= ((rest >> 5) & 1) << off;
                        w6 |= top_bit << off;
                    }
                    dst_planes[0][local] = w0;
                    dst_planes[1][local] = w1;
                    dst_planes[2][local] = w2;
                    dst_planes[3][local] = w3;
                    dst_planes[4][local] = w4;
                    dst_planes[5][local] = w5;
                    dst_planes[6][local] = w6;
                }
            }
            1 if pack_fixed_enabled() => pack_words_fixed::<1, R>(rem, m_w, top_w, w_lo, dst_planes),
            3 if pack_fixed_enabled() => pack_words_fixed::<3, R>(rem, m_w, top_w, w_lo, dst_planes),
            5 if pack_fixed_enabled() => pack_words_fixed::<5, R>(rem, m_w, top_w, w_lo, dst_planes),
            6 if pack_fixed_enabled() => pack_words_fixed::<6, R>(rem, m_w, top_w, w_lo, dst_planes),
            8 if pack_fixed_enabled() => pack_words_fixed::<8, R>(rem, m_w, top_w, w_lo, dst_planes),
            _ => {
                for local in 0..count {
                    let base = (w_lo + local) * D;
                    let end = (base + D).min(m_w);
                    let mut words = [0u64; 64];
                    for off in 0..(end - base) {
                        let r = rem[base + off].to_u64();
                        debug_assert!(r < divisor, "remainder {r} out of range [0, {divisor})");
                        let top_bit = ct_ge_u64(r, top_w);
                        let sub_mask = 0u64.wrapping_sub(top_bit);
                        let rest = r.wrapping_sub(top_w & sub_mask);
                        words[l - 1] |= top_bit << off;
                        for plane_idx in 0..(l - 1) {
                            words[plane_idx] |= ((rest >> plane_idx) & 1) << off;
                        }
                    }
                    for plane_idx in 0..l {
                        dst_planes[plane_idx][local] = words[plane_idx];
                    }
                }
            }
        }
    };

    let workers = threads.max(1).min((n_words / 512).max(1));
    if workers <= 1 || m_w < 8192 {
        let mut dsts: Vec<&mut [u64]> =
            packed_planes.iter_mut().map(|pl| pl.as_mut_slice()).collect();
        pack_word_range(0, &mut dsts);
    } else {
        let words_per = crate::pool::split_len(n_words, workers);
        let mut worker_dsts: Vec<Vec<&mut [u64]>> =
            (0..n_words.div_ceil(words_per)).map(|_| Vec::with_capacity(l)).collect();
        let mut active_w = 0usize;
        for pl in &mut packed_planes {
            for (tid, sl) in pl.chunks_mut(words_per).enumerate() {
                worker_dsts[tid].push(sl);
                active_w = active_w.max(tid + 1);
            }
        }
        worker_dsts.truncate(active_w);
        let pack_ref = &pack_word_range;
        pool::par_for_each(workers, worker_dsts, |tid, mut dsts| {
            pack_ref(tid * words_per, &mut dsts);
        });
    }

    (packed_planes, r_plane)
}

/// Transpose compact row-major `packed_planes[0..L]` (each holding `<= r_plane * m_rem` 64-bit
/// words) into column-major `u64` masks `col_masks[col * (L * r_plane) + (l * r_plane + c)]`
/// suitable for zero-copy binary commitment, Stage-1 bridge inner products, and `z_rem` folding.
///
/// Any plane slot beyond `packed_planes[l].len()` (including padding when `r_plane` exceeds the
/// actual chunk count of the image) is zero-filled.
pub fn build_col_masks_from_packed_planes(
    packed_planes: &[Vec<u64>],
    m_rem: usize,
    r_plane: usize,
    threads: usize,
) -> Vec<u64> {
    let l_planes = packed_planes.len();
    let r_rem = l_planes * r_plane;
    let total = m_rem * r_rem;
    let mut col_masks = vec![0u64; total];
    if total == 0 {
        return col_masks;
    }

    let transpose_cols = |col_lo: usize, dst_chunk: &mut [u64]| {
        let cols = dst_chunk.len() / r_rem;
        for off_base in (0..cols).step_by(16) {
            let off_end = (off_base + 16).min(cols);
            for (l, plane) in packed_planes.iter().enumerate() {
                let plen = plane.len();
                let i_base = l * r_plane;
                for c in 0..r_plane {
                    let row_start = c * m_rem + col_lo;
                    if row_start + off_base >= plen {
                        break;
                    }
                    let valid_end = off_end.min(plen - row_start);
                    let i = i_base + c;
                    for off in off_base..valid_end {
                        dst_chunk[off * r_rem + i] = plane[row_start + off];
                    }
                }
            }
        }
    };

    let workers = threads.max(1).min(m_rem);
    if workers <= 1 || total < 4096 {
        transpose_cols(0, &mut col_masks);
    } else {
        let cols_per = crate::pool::split_len(m_rem, workers);
        let tr_ref = &transpose_cols;
        pool::par_chunks_mut(workers, &mut col_masks, cols_per * r_rem, |tid, dst_chunk| {
            tr_ref(tid * cols_per, dst_chunk);
        });
    }

    col_masks
}

/// Parallel single-pass decomposition of `rem[0..m_w]` directly into the physical ring witness
/// `b_rem` (`L * r_plane * m_rem` binary polynomials) AND compact bit-packed `u64` planes
/// (`L` vectors of length `ceil(m_w / 64)`), avoiding any intermediate `Vec<Vec<u8>>` allocation.
pub fn pack_compact_bit_planes_packed_par(
    rem: &[u64],
    divisor: u64,
    m_rem: usize,
    threads: usize,
) -> (Vec<[u8; D]>, Vec<Vec<u64>>, usize) {
    let (packed_planes, r_plane) = pack_compact_bit_planes_u64_par(rem, divisor, m_rem, threads);
    let l = packed_planes.len();
    if l == 0 {
        return (Vec::new(), packed_planes, 0);
    }
    let polys_per_plane = r_plane * m_rem;
    let mut b_rem = vec![[0u8; D]; l * polys_per_plane];
    for (plane_idx, plane) in packed_planes.iter().enumerate() {
        let b_slice = &mut b_rem[plane_idx * polys_per_plane..(plane_idx + 1) * polys_per_plane];
        for (w_idx, &word) in plane.iter().enumerate() {
            let poly = &mut b_slice[w_idx];
            for off in 0..D {
                poly[off] = ((word >> off) & 1) as u8;
            }
        }
    }
    (b_rem, packed_planes, r_plane)
}

/// Pack already-decomposed per-plane slices `compact_planes[0..L]` into `L * r_plane * m_rem`
/// ring elements of degree `D = 64`.
pub fn pack_compact_planes_from_bits(
    compact_planes: &[Vec<u8>],
    m_rem: usize,
    r_plane: usize,
) -> Vec<[u8; D]> {
    assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
    let l = compact_planes.len();
    let polys_per_plane = r_plane * m_rem;
    let mut b_rem = vec![[0u8; D]; l * polys_per_plane];
    for (plane_idx, plane) in compact_planes.iter().enumerate() {
        assert!(
            plane.len() <= polys_per_plane * D,
            "plane length {} exceeds compact plane capacity {}",
            plane.len(),
            polys_per_plane * D
        );
        let base_poly = plane_idx * polys_per_plane;
        for (idx, &bit) in plane.iter().enumerate() {
            b_rem[base_poly + idx / D][idx % D] = bit;
        }
    }
    b_rem
}

/// Choose valid compact per-plane `greyhound::Params` for remainder bit-planes under the given
/// rank profile `(kappa, kappa2)` (e.g., arbitrary-commitment editor ranks `kappa = 15, kappa2 = 6`).
///
/// Returns `(params_rem, r_plane)` with power-of-two `m_rem`, `r_rem = L * r_plane`, and
/// `greyhound::Params::honest_bounds(m_rem, r_rem)`.
pub fn default_rem_params(
    m_w: usize,
    divisor: u64,
    kappa: usize,
    kappa2: usize,
    seed_a: u64,
    seed_b: u64,
) -> (greyhound::Params, usize) {
    assert!(m_w >= 1, "m_w must be positive");
    let l = overlap_weights(divisor).len();
    assert!(l >= 1, "default_rem_params requires divisor >= 2");

    let n_ring_plane = m_w.div_ceil(D);
    let max_m_for_ell_w = (m_w.next_power_of_two() / D).max(1);
    let total_ring = n_ring_plane * l;
    let m_sqrt = ((total_ring as f64).sqrt().ceil() as usize).max(1).next_power_of_two();
    let m_cap_r = total_ring.div_ceil(203).max(1).next_power_of_two();
    let m_rem = m_sqrt.max(m_cap_r).min(max_m_for_ell_w).max(1);
    let r_plane = n_ring_plane.div_ceil(m_rem);
    let r_rem = l * r_plane;
    let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m_rem, r_rem);
    (
        greyhound::Params { kappa, kappa2, m: m_rem, r: r_rem, seed_a, seed_b, beta_sq, linf_cap },
        r_plane,
    )
}

/// Compute the power-weighted scalar target `sum_{l=0}^{L-1} eta_fold^l * nu_bits[l]` over `E`.
pub fn combine_folded_nu_evals<E: ExtField>(nu_bits: &[E], eta_fold: E) -> E {
    let mut acc = E::ZERO;
    let mut pow = E::ONE;
    for &nu in nu_bits {
        acc = acc.add(pow.mul(nu));
        pow = pow.mul(eta_fold);
    }
    acc
}

/// Compact-plane power-weighted linear functional over `F_{q^4}` for ring dimension `D = 64`:
/// returns `(bout_rem, [bin0, bin1, bin2, bin3])` where
/// `bout_rem[l * r_plane + i] = eta_fold^l * bout_plane[i]`.
pub fn build_compact_planes_eval_vectors_fq4(
    sigma_rem: &[Fq4],
    eta_fold: Fq4,
    m_rem: usize,
    r_plane: usize,
    num_planes: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    let (bout_plane, bins) = build_ring_eval_vectors_fq4(sigma_rem, m_rem, r_plane);
    let mut bout_rem = Vec::with_capacity(num_planes * r_plane);
    let mut eta_pow = Fq4::ONE;
    for _ in 0..num_planes {
        for &bp in &bout_plane {
            bout_rem.push(eta_pow.mul(bp));
        }
        eta_pow = eta_pow.mul(eta_fold);
    }
    (bout_rem, bins)
}

/// Outer vector `bout_rem[l * r_plane + i] = eta_fold^l * bout_plane[i]` of
/// [`build_compact_planes_eval_vectors_fq4_par`] without the inner bridge vectors.
pub fn compact_planes_bout_fq4(
    sigma_rem: &[Fq4],
    eta_fold: Fq4,
    m_rem: usize,
    r_plane: usize,
    num_planes: usize,
) -> Vec<Fq4> {
    let coeff_in = 6 + m_rem.trailing_zeros() as usize;
    let bout_plane = &eq_table_ext(&sigma_rem[coeff_in..])[0..r_plane];
    let mut bout_rem = Vec::with_capacity(num_planes * r_plane);
    let mut eta_pow = Fq4::ONE;
    for _ in 0..num_planes {
        for &bp in bout_plane {
            bout_rem.push(eta_pow.mul(bp));
        }
        eta_pow = eta_pow.mul(eta_fold);
    }
    bout_rem
}

/// Multithreaded compact-plane power-weighted linear functional over `F_{q^4}` for `D = 64`.
pub fn build_compact_planes_eval_vectors_fq4_par(
    sigma_rem: &[Fq4],
    eta_fold: Fq4,
    m_rem: usize,
    r_plane: usize,
    num_planes: usize,
    threads: usize,
) -> (Vec<Fq4>, [Vec<Rq>; 4]) {
    assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
    let ell_m = m_rem.trailing_zeros() as usize;
    let coeff_in = 6 + ell_m;
    assert!(
        sigma_rem.len() >= coeff_in,
        "sigma_rem length {} must be at least 6 + log2(m_rem) = {}",
        sigma_rem.len(),
        coeff_in
    );
    let ell_r = sigma_rem.len() - coeff_in;
    let max_chunks = 1usize
        .checked_shl(ell_r as u32)
        .expect("chunk variable count exceeds usize bit width");
    assert!(r_plane <= max_chunks, "r_plane = {r_plane} exceeds 2^{ell_r} = {max_chunks}");

    let e_coeff_vec = eq_table_ext(&sigma_rem[0..6]);
    let mut e_coeff = [Fq4::ZERO; D];
    e_coeff.copy_from_slice(&e_coeff_vec);
    let g = conjugate_fq4(&e_coeff);
    let e_in = eq_table_ext(&sigma_rem[6..coeff_in]);
    let bout_plane = &eq_table_ext(&sigma_rem[coeff_in..])[0..r_plane];

    let mut bout_rem = Vec::with_capacity(num_planes * r_plane);
    let mut eta_pow = Fq4::ONE;
    for _ in 0..num_planes {
        for &bp in bout_plane {
            bout_rem.push(eta_pow.mul(bp));
        }
        eta_pow = eta_pow.mul(eta_fold);
    }

    let mut bins = [
        vec![Rq::zero(); m_rem],
        vec![Rq::zero(); m_rem],
        vec![Rq::zero(); m_rem],
        vec![Rq::zero(); m_rem],
    ];
    let workers = threads.max(1).min((m_rem / 64).max(1));
    if workers <= 1 {
        for (j, &ej) in e_in.iter().enumerate() {
            let mut p = [[F::ZERO; D]; 4];
            for k in 0..D {
                let coeffs = ej.mul(g[k]).to_base_coeffs();
                p[0][k] = coeffs[0];
                p[1][k] = coeffs[1];
                p[2][k] = coeffs[2];
                p[3][k] = coeffs[3];
            }
            for c in 0..4 {
                bins[c][j] = Rq(p[c]);
            }
        }
    } else {
        let chunk = crate::pool::split_len(m_rem, workers);
        let mut worker_dsts: Vec<Vec<&mut [Rq]>> =
            (0..m_rem.div_ceil(chunk)).map(|_| Vec::with_capacity(4)).collect();
        let mut active_w = 0usize;
        for b_vec in &mut bins {
            for (tid, sl) in b_vec.chunks_mut(chunk).enumerate() {
                worker_dsts[tid].push(sl);
                active_w = active_w.max(tid + 1);
            }
        }
        worker_dsts.truncate(active_w);
        let e_in_ref = &e_in;
        let g_ref = &g;
        pool::par_for_each(workers, worker_dsts, |tid, mut dsts| {
            let lo = tid * chunk;
            let len = dsts[0].len();
            for off in 0..len {
                let ej = e_in_ref[lo + off];
                let mut p = [[F::ZERO; D]; 4];
                for k in 0..D {
                    let coeffs = ej.mul(g_ref[k]).to_base_coeffs();
                    p[0][k] = coeffs[0];
                    p[1][k] = coeffs[1];
                    p[2][k] = coeffs[2];
                    p[3][k] = coeffs[3];
                }
                for c in 0..4 {
                    dsts[c][off] = Rq(p[c]);
                }
            }
        });
    }

    (bout_rem, bins)
}

// ============================================================================
// Zero-knowledge Schnorr linearization of `nu_bits[0..L]` and root `ct_rows`
// ============================================================================

/// Secret masks `(delta_nu[0..L], mu_Q0, mu_Q1) in F_{q^4}^{L + 2}` committed inside `u_alg`
/// prior to `rho_w` to hide the `L` bit-plane evaluations `nu_l = b_l~(sigma_rem)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NuBitsSchnorrMask4 {
    /// Per-plane response blinding scalars `delta_{nu, 0..L}`.
    pub delta_nu: Vec<Fq4>,
    /// Quadratic-term mask `mu_{Q, 0}` hiding `sum_l A_l * delta_{nu, l}^2`.
    pub mu0: Fq4,
    /// Cross-term mask `mu_{Q, 1}` hiding `sum_l (2 * A_l * nu_l + B_l) * delta_{nu, l}`.
    pub mu1: Fq4,
}

impl NuBitsSchnorrMask4 {
    /// Sample uniform masks `(delta_nu[0..l_planes], mu0, mu1)` over `F_{q^4}^{l_planes + 2}`.
    pub fn sample_uniform(rng: &mut impl ZkRng, l_planes: usize) -> Self {
        assert!(l_planes >= 1, "NuBitsSchnorrMask4 requires l_planes >= 1");
        let mut delta_nu = Vec::with_capacity(l_planes);
        for _ in 0..l_planes {
            delta_nu.push(sample_fq4_from_rng(rng));
        }
        Self {
            delta_nu,
            mu0: sample_fq4_from_rng(rng),
            mu1: sample_fq4_from_rng(rng),
        }
    }

    /// Number of bit-planes `L`.
    #[inline]
    pub fn num_planes(&self) -> usize {
        self.delta_nu.len()
    }

    /// Total number of packed `F_{q^4}` scalars (`L + 2`).
    #[inline]
    pub fn num_scalars(&self) -> usize {
        self.delta_nu.len() + 2
    }

    /// Check that every backing `F_q` limb lies strictly below `P`.
    pub fn is_canonical(&self) -> bool {
        self.mu0.is_canonical()
            && self.mu1.is_canonical()
            && self.delta_nu.iter().all(|d| d.is_canonical())
    }

    /// Flatten into `[delta_nu[0], ..., delta_nu[L - 1], mu0, mu1]`.
    pub fn to_scalars(&self) -> Vec<Fq4> {
        let mut out = Vec::with_capacity(self.num_scalars());
        out.extend_from_slice(&self.delta_nu);
        out.push(self.mu0);
        out.push(self.mu1);
        out
    }

    /// Reconstruct from `L + 2` scalars in the exact order produced by [`Self::to_scalars`].
    pub fn from_scalars(scalars: &[Fq4]) -> Option<Self> {
        if scalars.len() < 3 {
            return None;
        }
        let l = scalars.len() - 2;
        Some(Self {
            delta_nu: scalars[..l].to_vec(),
            mu0: scalars[l],
            mu1: scalars[l + 1],
        })
    }
}

/// Wire transcript `(C_0, C_1, z_nu[0..L]) in F_{q^4}^{L + 2}` (`64 + 32 * L` bytes) of the
/// remainder bit-plane quadratic-evaluation Schnorr proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NuBitsSchnorrProof4 {
    pub c0: Fq4,
    pub c1: Fq4,
    pub z_nu: Vec<Fq4>,
}

impl NuBitsSchnorrProof4 {
    /// Check that every backing `F_q` limb lies strictly below `P`.
    pub fn is_canonical(&self) -> bool {
        self.c0.is_canonical()
            && self.c1.is_canonical()
            && self.z_nu.iter().all(|z| z.is_canonical())
    }

    /// Canonical serialized byte length (`64 + 32 * L`).
    #[inline]
    pub fn serialized_bytes(&self) -> usize {
        (2 + self.z_nu.len()) * 32
    }
}

/// Public linear claims emitted by [`verify_nu_bits_schnorr`] to be discharged via 8 base-field
/// `ct_rows` in the root relation `R_0^ZK` (two `F_{q^4}` equations):
/// 1. `mu_Q0 + chi * mu_Q1 - chi^2 * (2^{-ell_w} * delta_link + rho_sc2 * g_sc2(sigma_rem)) == quad_rhs`
/// 2. `sum_{l=0}^{L-1} eta_fold^l * delta_{nu, l} + chi * ct(y_rem(w_hat_rem)) == bind_rhs`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NuBitsSchnorrLinearClaim4 {
    /// Nonzero Schnorr challenge `chi in F_{q^4} \ {0}`.
    pub chi: Fq4,
    /// `chi^2`, the negated coefficient on `m_lin2 = 2^{-ell_w} * delta_link + rho_sc2 * g_sc2(sigma_rem)`.
    pub chi_sq: Fq4,
    /// Public RHS `sum_l (A_l * z_{nu,l}^2 + chi * B_l * z_{nu,l}) - C_0 - chi * C_1 - chi^2 * e_final2`.
    pub quad_rhs: Fq4,
    /// Bit-plane folding challenge `eta_fold in F_{q^4}` squeezed immediately after absorbing `z_nu`.
    pub eta_fold: Fq4,
    /// Public RHS `sum_l eta_fold^l * z_{nu,l}` for the folded binding equation.
    pub bind_rhs: Fq4,
}

impl NuBitsSchnorrLinearClaim4 {
    /// Directly check both linearized opening equations against secret openings
    /// `(y_rem_ct = sum_l eta_fold^l * nu_l, m_lin2, mask)`.
    pub fn check_openings(
        &self,
        y_rem_ct: Fq4,
        m_lin2: Fq4,
        mask: &NuBitsSchnorrMask4,
    ) -> bool {
        let lhs_quad = mask
            .mu0
            .add(self.chi.mul(mask.mu1))
            .sub(self.chi_sq.mul(m_lin2));
        let folded_delta = combine_folded_nu_evals(&mask.delta_nu, self.eta_fold);
        let lhs_bind = folded_delta.add(self.chi.mul(y_rem_ct));
        lhs_quad == self.quad_rhs && lhs_bind == self.bind_rhs
    }
}

/// Compute the public quadratic and linear coefficients `(A_l, B_l)` for `l in 0..weights.len()`
/// in the `SC2` final oracle equation `sum_l (A_l * nu_l^2 + B_l * nu_l) + m_lin2 == e_final2`:
/// - `A_l = gamma * eq(tau_w, sigma_rem) * beta_bit^l`
/// - `B_l = eq(rho_w, sigma_rem) * w_l - A_l`
pub fn nu_bits_quadratic_coeffs(
    weights: &[u64],
    rho_w: &[Fq4],
    tau_w: &[Fq4],
    sigma_rem: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
) -> (Vec<Fq4>, Vec<Fq4>) {
    let l_planes = weights.len();
    assert!(l_planes >= 1, "weights must be non-empty");
    assert_eq!(rho_w.len(), sigma_rem.len(), "rho_w length must equal sigma_rem length");
    assert_eq!(tau_w.len(), sigma_rem.len(), "tau_w length must equal sigma_rem length");

    let eq_rho = eq_eval_ext(rho_w, sigma_rem);
    let eq_tau = eq_eval_ext(tau_w, sigma_rem);
    let gamma_eq_tau = gamma.mul(eq_tau);

    let mut a_coeffs = Vec::with_capacity(l_planes);
    let mut b_coeffs = Vec::with_capacity(l_planes);
    let mut bp = Fq4::ONE;
    for &w_l in weights {
        let a_l = gamma_eq_tau.mul(bp);
        let b_l = eq_rho.mul_f(F::from_u64(w_l)).sub(a_l);
        a_coeffs.push(a_l);
        b_coeffs.push(b_l);
        bp = bp.mul(beta_bit);
    }
    (a_coeffs, b_coeffs)
}

/// Prove the masked `SC2` final quadratic identity
/// `sum_{l=0}^{L-1} (A_l * nu_l^2 + B_l * nu_l) + m_lin2 == e_final2` without revealing
/// `nu_bits[0..L]`.
///
/// Follows the causal transcript order: absorbs `(domain, L, C_0, C_1)`, squeezes nonzero
/// `chi in F_{q^4} \ {0}`, forms `z_{nu,l} = delta_{nu,l} + chi * nu_l`, absorbs `z_nu[0..L]`,
/// and squeezes `eta_fold in F_{q^4}`. Returns `(proof, chi, eta_fold)`.
pub fn prove_nu_bits_schnorr(
    a_coeffs: &[Fq4],
    b_coeffs: &[Fq4],
    nu_bits: &[Fq4],
    mask: &NuBitsSchnorrMask4,
    tr: &mut Transcript,
) -> (NuBitsSchnorrProof4, Fq4, Fq4) {
    let l_planes = a_coeffs.len();
    assert!(l_planes >= 1, "a_coeffs must be non-empty");
    assert_eq!(b_coeffs.len(), l_planes, "b_coeffs length mismatch");
    assert_eq!(nu_bits.len(), l_planes, "nu_bits length mismatch");
    assert_eq!(mask.num_planes(), l_planes, "mask plane count mismatch");
    debug_assert!(
        mask.is_canonical()
            && a_coeffs.iter().all(|x| x.is_canonical())
            && b_coeffs.iter().all(|x| x.is_canonical())
            && nu_bits.iter().all(|x| x.is_canonical())
    );

    let mut sum_c0 = Fq4::ZERO;
    let mut sum_c1 = Fq4::ZERO;
    for l in 0..l_planes {
        let d = mask.delta_nu[l];
        let a = a_coeffs[l];
        let b = b_coeffs[l];
        let nu = nu_bits[l];
        sum_c0 = sum_c0.add(a.mul(d.square()));
        let two_a_nu_plus_b = a.mul(nu).mul_f(F(2)).add(b);
        sum_c1 = sum_c1.add(two_a_nu_plus_b.mul(d));
    }
    let c0 = sum_c0.sub(mask.mu0);
    let c1 = sum_c1.sub(mask.mu1);

    tr.absorb_bytes(b"schnorr-domain", NU_BITS_SCHNORR_DOMAIN);
    tr.absorb_u64(b"num_planes", l_planes as u64);
    tr.absorb_ext(c0);
    tr.absorb_ext(c1);
    let chi = tr.challenge_fq4_nonzero(NU_BITS_SCHNORR_CHI_LABEL);

    let mut z_nu = Vec::with_capacity(l_planes);
    for l in 0..l_planes {
        let z = mask.delta_nu[l].add(chi.mul(nu_bits[l]));
        tr.absorb_ext(z);
        z_nu.push(z);
    }
    let eta_fold = tr.challenge_fq4(NU_BITS_SCHNORR_ETA_LABEL);

    (NuBitsSchnorrProof4 { c0, c1, z_nu }, chi, eta_fold)
}

/// Verify the transcript of a remainder bit-plane quadratic-evaluation Schnorr proof and return
/// the two public `F_{q^4}` linear claims (`8` base-field `ct_rows`) to discharge in `R_0^ZK`.
pub fn verify_nu_bits_schnorr(
    proof: &NuBitsSchnorrProof4,
    a_coeffs: &[Fq4],
    b_coeffs: &[Fq4],
    e_final2: Fq4,
    tr: &mut Transcript,
) -> Option<NuBitsSchnorrLinearClaim4> {
    let l_planes = a_coeffs.len();
    if l_planes == 0
        || b_coeffs.len() != l_planes
        || proof.z_nu.len() != l_planes
        || !proof.is_canonical()
        || !e_final2.is_canonical()
        || !a_coeffs.iter().all(|x| x.is_canonical())
        || !b_coeffs.iter().all(|x| x.is_canonical())
    {
        return None;
    }

    tr.absorb_bytes(b"schnorr-domain", NU_BITS_SCHNORR_DOMAIN);
    tr.absorb_u64(b"num_planes", l_planes as u64);
    tr.absorb_ext(proof.c0);
    tr.absorb_ext(proof.c1);
    let chi = tr.challenge_fq4_nonzero(NU_BITS_SCHNORR_CHI_LABEL);

    for &z in &proof.z_nu {
        tr.absorb_ext(z);
    }
    let eta_fold = tr.challenge_fq4(NU_BITS_SCHNORR_ETA_LABEL);

    let chi_sq = chi.square();
    let mut quad_sum = Fq4::ZERO;
    for l in 0..l_planes {
        let z = proof.z_nu[l];
        quad_sum = quad_sum
            .add(a_coeffs[l].mul(z.square()))
            .add(chi.mul(b_coeffs[l]).mul(z));
    }
    let quad_rhs = quad_sum
        .sub(proof.c0)
        .sub(chi.mul(proof.c1))
        .sub(chi_sq.mul(e_final2));
    let bind_rhs = combine_folded_nu_evals(&proof.z_nu, eta_fold);

    Some(NuBitsSchnorrLinearClaim4 {
        chi,
        chi_sq,
        quad_rhs,
        eta_fold,
        bind_rhs,
    })
}

/// Compile the 8 base-field constant-term rows (`2` `F_{q^4}` equations) discharging the masked
/// `SC2` + `nu_bits` Schnorr final claims against committed `(w_hat_rem, m_alg_hat)` inside `R_0^ZK`:
/// - Rows `0..4`:
///   `mu_Q0 + chi * mu_Q1 - chi^2 * (2^{-ell_w} * delta_link + rho_sc2 * g_sc2(sigma_rem)) == claim.quad_rhs`
/// - Rows `4..8`:
///   `sum_{l=0}^{L-1} eta_fold^l * delta_{nu,l} + chi * ct(y_rem(w_hat_rem)) == claim.bind_rhs`
///
/// Expects `sc2_alg_spec` to address the `4 + 3 * ell_w + L` packed `F_{q^4}` scalars in exact
/// order `[delta_link, g_sc2.to_scalars() (1 + 3 * ell_w), delta_nu[0..L], mu_Q0, mu_Q1]`, and
/// `rem_w_off` to point at `w_hat_rem` (`4 * r_rem * digits` ring elements, `r_rem = L * r_plane`).
#[allow(clippy::too_many_arguments)]
pub fn nu_bits_schnorr_ct_rows(
    rem_w_off: usize,
    m_rem: usize,
    r_plane: usize,
    l_planes: usize,
    log_base: u32,
    digits: usize,
    sigma_rem: &[Fq4],
    rho_sc2: Fq4,
    sc2_alg_spec: &PackedFq4GadgetSpec,
    claim: &NuBitsSchnorrLinearClaim4,
) -> [CtRow; 8] {
    let ell_w = sigma_rem.len();
    assert!(m_rem.is_power_of_two(), "m_rem must be a power of two");
    assert!(r_plane >= 1 && l_planes >= 1, "r_plane and l_planes must be positive");
    let ell_m_rem = m_rem.trailing_zeros() as usize;
    assert!(
        ell_w >= 6 + ell_m_rem,
        "sigma_rem length {ell_w} too short for m_rem = {m_rem}"
    );
    let g_weights = CubicUniSumMask4::eval_weights(sigma_rem);
    let g_len = g_weights.len(); // 1 + 3 * ell_w
    let expected_scalars = 1 + g_len + l_planes + 2;
    assert_eq!(
        sc2_alg_spec.num_scalars, expected_scalars,
        "sc2_alg_spec must address 4 + 3*ell_w + L = {expected_scalars} Fq4 scalars"
    );

    // Local scalar indices inside `sc2_alg_spec`:
    //   0                         : delta_link
    //   1 .. 1 + g_len            : g_sc2.to_scalars()
    //   1 + g_len .. + l_planes   : delta_nu[0..L]
    //   1 + g_len + l_planes      : mu_Q0
    //   2 + g_len + l_planes      : mu_Q1
    let delta_nu_base = 1 + g_len;
    let mu0_idx = delta_nu_base + l_planes;
    let mu1_idx = mu0_idx + 1;

    // Equation 1 weights on `sc2_alg_spec`.
    let neg_chi_sq = claim.chi_sq.neg();
    let neg_chi_sq_inv_2ell = neg_chi_sq.mul_f(TWO_INV.pow(ell_w as u64));
    let neg_chi_sq_rho = neg_chi_sq.mul(rho_sc2);
    let mut quad_scalars = Vec::with_capacity(g_len + 3);
    quad_scalars.push((0, neg_chi_sq_inv_2ell));
    for (t, &wt) in g_weights.iter().enumerate() {
        quad_scalars.push((1 + t, neg_chi_sq_rho.mul(wt)));
    }
    quad_scalars.push((mu0_idx, Fq4::ONE));
    quad_scalars.push((mu1_idx, claim.chi));

    // Equation 2 weights on `delta_nu[0..L]` and `w_hat_rem`.
    let mut delta_scalars = Vec::with_capacity(l_planes);
    let mut eta_pow = Fq4::ONE;
    for l in 0..l_planes {
        delta_scalars.push((delta_nu_base + l, eta_pow));
        eta_pow = eta_pow.mul(claim.eta_fold);
    }

    let r_rem = l_planes * r_plane;
    let bout_plane = &eq_table_ext(&sigma_rem[6 + ell_m_rem..])[0..r_plane];
    let mut bout_rem = Vec::with_capacity(r_rem);
    let mut eta_p = Fq4::ONE;
    for _ in 0..l_planes {
        for &bp in bout_plane {
            bout_rem.push(eta_p.mul(bp));
        }
        eta_p = eta_p.mul(claim.eta_fold);
    }

    let quad_rhs = claim.quad_rhs.to_base_coeffs();
    let bind_rhs = claim.bind_rhs.to_base_coeffs();

    std::array::from_fn(|idx| {
        if idx < 4 {
            let limb = idx as u8;
            let term = gadget_weighted_packed_fq4_term(sc2_alg_spec, &quad_scalars, limb);
            CtRow::new(vec![term], quad_rhs[idx])
        } else {
            let s = idx - 4;
            let limb = s as u8;
            let delta_term = gadget_weighted_packed_fq4_term(sc2_alg_spec, &delta_scalars, limb);
            let mut yrem_entries = Vec::with_capacity(4 * r_rem);
            for c_idx in 0..r_rem {
                let lam = claim.chi.mul(bout_rem[c_idx]);
                let lw = fq4_limb_weights(lam, limb);
                for a in 0..4 {
                    if lw[a] != F::ZERO {
                        yrem_entries.push((rem_w_off + (a * r_rem + c_idx) * digits, lw[a]));
                    }
                }
            }
            let yrem_term = RowTerm::GadgetScalarWeighted {
                log_base,
                digits,
                entries: yrem_entries,
            };
            CtRow::new(vec![delta_term, yrem_term], bind_rhs[s])
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::{check_constant_term_fq4, eval_ring_ext_fq4};
    use crate::field::P;
    use crate::sumcheck_ext::{
        mle_eval_u8_ext, prove_fused_range_cubic_ext, verify_fused_range_cubic_ext, Transcript,
    };
    use crate::xof::Shake256;

    #[test]
    fn overlap_weights_and_decomposition_exact_range() {
        assert!(overlap_weights(1).is_empty());
        assert_eq!(overlap_weights(4), vec![1, 2]);
        assert_eq!(overlap_weights(9), vec![1, 2, 4, 1]);
        assert_eq!(overlap_weights(100), vec![1, 2, 4, 8, 16, 32, 36]);

        // 1080p bilinear resize divisor D = 1919 * 1079 = 2_070_601 -> L = 21, w_20 = 1_022_025.
        let w_resize = overlap_weights(2_070_601);
        assert_eq!(w_resize.len(), 21);
        assert_eq!(w_resize[20], 1_022_025);
        assert_eq!(w_resize.iter().sum::<u64>(), 2_070_600);

        // Exhaustive bijective-range check for every divisor D in 2..=128.
        for d in 2u64..=128 {
            let weights = overlap_weights(d);
            assert_eq!(weights.iter().sum::<u64>(), d - 1);
            // Every r in [0, D - 1] decomposes cleanly and recomposes back to r.
            for r in 0..d {
                let bits = decompose_rem(r, &weights);
                assert!(bits.iter().all(|&b| b <= 1));
                let recomposed: u64 =
                    bits.iter().zip(weights.iter()).map(|(&b, &w)| (b as u64) * w).sum();
                assert_eq!(recomposed, r, "D={d} r={r}");
            }
            // Conversely, every binary vector b in {0, 1}^L lands strictly in [0, D - 1].
            let l = weights.len();
            for mask in 0u64..(1u64 << l) {
                let val: u64 = (0..l).map(|i| ((mask >> i) & 1) * weights[i]).sum();
                assert!(val < d, "D={d} mask={mask} gave out-of-range {val}");
            }
        }

        // Check default_rem_params geometry at 30 MP canonical sizes.
        let (p_gray, rp_gray) = default_rem_params(30_000_000, 100, 15, 6, 1, 2);
        assert_eq!((p_gray.m, rp_gray, p_gray.r), (16_384, 29, 203));
        let (p_blur, rp_blur) = default_rem_params(89_934_012, 9, 15, 6, 1, 2);
        assert_eq!((p_blur.m, rp_blur, p_blur.r), (32_768, 43, 172));
        let (p_res, rp_res) = default_rem_params(6_220_800, 2_070_601, 15, 6, 1, 2);
        assert_eq!((p_res.m, rp_res, p_res.r), (16_384, 6, 126));
    }

    #[test]
    fn compact_planes_fq4_bridge_matches_mle_and_parallel() {
        let mut xof = Shake256::new();
        xof.absorb(b"compact-planes-fq4-bridge");

        for &(m_w, divisor, m_rem) in &[(300usize, 100u64, 2usize), (500, 9, 4), (170, 2_070_601, 2)]
        {
            let rem: Vec<u64> = (0..m_w)
                .map(|i| ((i as u64).wrapping_mul(1_000_003) + 17) % divisor)
                .collect();
            let (b_rem, compact_planes, r_plane) = pack_compact_bit_planes(&rem, divisor, m_rem);
            let l_planes = compact_planes.len();
            let r_rem = l_planes * r_plane;
            let ell_w = (m_w.next_power_of_two().trailing_zeros() as usize)
                .max(6 + m_rem.trailing_zeros() as usize);

            let sigma: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let eta_fold = Fq4::sample_uniform(&mut xof);

            let nu_bits: Vec<Fq4> =
                compact_planes.iter().map(|pl| mle_eval_u8_ext(pl, &sigma)).collect();
            let target_ct = combine_folded_nu_evals(&nu_bits, eta_fold);

            let (bout_seq, bins_seq) =
                build_compact_planes_eval_vectors_fq4(&sigma, eta_fold, m_rem, r_plane, l_planes);
            let (bout_par, bins_par) = build_compact_planes_eval_vectors_fq4_par(
                &sigma, eta_fold, m_rem, r_plane, l_planes, 4,
            );
            assert_eq!(bout_seq, bout_par);
            for c in 0..4 {
                assert!(bins_seq[c] == bins_par[c]);
            }

            let y_ring = eval_ring_ext_fq4(&b_rem, m_rem, r_rem, &bout_par, &bins_par);
            assert!(check_constant_term_fq4(&y_ring, target_ct));
        }
    }

    #[test]
    fn cubic_sc2_completeness_soundness_and_non_binary_rejection() {
        let mut xof = Shake256::new();
        xof.absorb(b"cubic-sc2-test");

        // Test over Fq4 (multithreaded + serial), including virtual-zero padding
        // (non-power-of-two m_w) and ell_w = 0 edge case.
        for &(m_w, divisor) in &[(1usize, 9u64), (5, 9), (37, 100), (257, 2_070_601)] {
            let weights = overlap_weights(divisor);
            let rem: Vec<u64> = (0..m_w)
                .map(|i| ((i as u64).wrapping_mul(7919) + 13) % divisor)
                .collect();
            let planes = decompose_remainders_compact(&rem, divisor);
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            // --- Fq4 check (serial vs 4 threads) ---
            let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let tau4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let gamma4 = Fq4::sample_uniform(&mut xof);
            let beta4 = Fq4::sample_uniform(&mut xof);

            let mut tr_p4_1 = Transcript::new(b"sc2-fq4");
            let (pf4_1, sig4_1, nu4_1, _pk1) = prove_fused_range_cubic_ext(
                &planes, m_w, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_p4_1, 1,
            );
            let mut tr_p4_4 = Transcript::new(b"sc2-fq4");
            let (pf4_4, sig4_4, nu4_4, _pk4) = prove_fused_range_cubic_ext(
                &planes, m_w, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_p4_4, 4,
            );
            assert_eq!(pf4_1, pf4_4);
            assert_eq!(sig4_1, sig4_4);
            assert_eq!(nu4_1, nu4_4);

            let eq_r4 = eq_table_ext(&rho4);
            let expected_rem4: Fq4 = rem
                .iter()
                .enumerate()
                .fold(Fq4::ZERO, |acc, (k, &r)| acc.add(eq_r4[k].mul_f(F::from_u64(r))));
            assert_eq!(pf4_1.claim, expected_rem4);
            for (l, pl) in planes.iter().enumerate() {
                assert_eq!(nu4_1[l], mle_eval_u8_ext(pl, &sig4_1));
            }

            let mut tr_v4 = Transcript::new(b"sc2-fq4");
            assert_eq!(
                verify_fused_range_cubic_ext(
                    &pf4_1, &nu4_1, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_v4,
                ),
                Some((expected_rem4, sig4_1.clone()))
            );

            // Tampering every stored round polynomial evaluation t in {0, 1, 2} must fail.
            for round in 0..ell_w {
                for t in 0..3 {
                    let mut bad = pf4_1.clone();
                    bad.round_polys[round][t] = bad.round_polys[round][t].add(Fq4::ONE);
                    let mut tr_b = Transcript::new(b"sc2-fq4");
                    assert!(
                        verify_fused_range_cubic_ext(
                            &bad, &nu4_1, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_b,
                        )
                        .is_none(),
                        "accepted tampered cubic round={round} t={t}"
                    );
                }
            }

            // Tampering `nu_bits` or introducing non-canonical limb must fail.
            let mut bad_nu = nu4_1.clone();
            bad_nu[0] = bad_nu[0].add(Fq4::V);
            let mut tr_bn = Transcript::new(b"sc2-fq4");
            assert!(verify_fused_range_cubic_ext(
                &pf4_1, &bad_nu, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_bn,
            )
            .is_none());

            let mut nc_nu = nu4_1.clone();
            nc_nu[0].c0.c0 = F(P);
            let mut tr_nc = Transcript::new(b"sc2-fq4");
            assert!(verify_fused_range_cubic_ext(
                &pf4_1, &nc_nu, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_nc,
            )
            .is_none());

            // Non-binary forged plane entry (`b = 2` -> represents out-of-range remainder):
            // SC2 claim deviates from the pure weighted remainder MLE `rem~(rho_w)` because
            // the Booleanity penalty `gamma * eq(tau_w, k) * beta^l * 2 * (2 - 1) != 0`.
            let mut bad_planes = planes.clone();
            bad_planes[0][0] = 2;
            let mut tr_nb = Transcript::new(b"sc2-fq4");
            let (pf_nb, sig_nb, nu_nb, _) = prove_fused_range_cubic_ext(
                &bad_planes, m_w, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_nb, 1,
            );
            // The forged non-binary proof is self-consistent with its polluted claim,
            // which strictly disagrees with the pure weighted remainder MLE!
            let mut forged_rem_mle = Fq4::ZERO;
            for k in 0..m_w {
                let rk: u64 = (0..weights.len())
                    .map(|l| (bad_planes[l][k] as u64) * weights[l])
                    .sum();
                forged_rem_mle = forged_rem_mle.add(eq_r4[k].mul_f(F::from_u64(rk)));
            }
            assert_ne!(pf_nb.claim, forged_rem_mle, "non-binary entry must pollute SC2 claim");
            let mut tr_vnb = Transcript::new(b"sc2-fq4");
            assert_eq!(
                verify_fused_range_cubic_ext(
                    &pf_nb, &nu_nb, ell_w, &weights, &rho4, &tau4, gamma4, beta4, &mut tr_vnb,
                ),
                Some((pf_nb.claim, sig_nb))
            );
        }
    }

    #[test]
    fn cubic_sc2_thread_count_invariance() {
        let thread_counts = [1usize, 2, 3, 7, 16, 31, 32, 64];
        let mut xof = Shake256::new();
        xof.absorb(b"cubic-sc2-thread-invariance");

        // Cover both small virtual-zero-padded sizes (threads > active_pairs) and sizes exceeding
        // all parallel chunking thresholds (`active_pairs0 > 4096` so every parallel round and
        // ping-pong fold executes with non-dividing, odd, and oversubscribed worker counts).
        for &(m_w, divisor) in &[(5usize, 9u64), (257, 2_070_601), (9001, 100)] {
            let weights = overlap_weights(divisor);
            let rem: Vec<u64> = (0..m_w)
                .map(|i| ((i as u64).wrapping_mul(1_000_003) + 19) % divisor)
                .collect();
            let planes = decompose_remainders_compact(&rem, divisor);
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let tau: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let gamma = Fq4::sample_uniform(&mut xof);
            let beta = Fq4::sample_uniform(&mut xof);

            let mut tr_ref = Transcript::new(b"sc2-threads-fq4");
            let (pf_ref, sig_ref, nu_ref, _) = prove_fused_range_cubic_ext(
                &planes, m_w, ell_w, &weights, &rho, &tau, gamma, beta, &mut tr_ref, 1,
            );
            let mut tr_vref = Transcript::new(b"sc2-threads-fq4");
            assert_eq!(
                verify_fused_range_cubic_ext(
                    &pf_ref, &nu_ref, ell_w, &weights, &rho, &tau, gamma, beta, &mut tr_vref,
                ),
                Some((pf_ref.claim, sig_ref.clone())),
                "serial cubic SC2 verify failed for m_w={m_w} D={divisor}"
            );

            for &th in &thread_counts {
                let mut tr_p = Transcript::new(b"sc2-threads-fq4");
                let (pf, sig, nu, _) = prove_fused_range_cubic_ext(
                    &planes, m_w, ell_w, &weights, &rho, &tau, gamma, beta, &mut tr_p, th,
                );
                assert_eq!(pf, pf_ref, "proof mismatch at threads={th} m_w={m_w} D={divisor}");
                assert_eq!(sig, sig_ref, "sigma mismatch at threads={th} m_w={m_w} D={divisor}");
                assert_eq!(nu, nu_ref, "nu_bits mismatch at threads={th} m_w={m_w} D={divisor}");

                let mut tr_v = Transcript::new(b"sc2-threads-fq4");
                assert_eq!(
                    verify_fused_range_cubic_ext(
                        &pf, &nu, ell_w, &weights, &rho, &tau, gamma, beta, &mut tr_v,
                    ),
                    Some((pf_ref.claim, sig_ref.clone())),
                    "verify failed at threads={th} m_w={m_w} D={divisor}"
                );
            }
        }
    }

    #[test]
    fn branchless_bit_plane_packing_matches_reference_serial_and_parallel() {
        for &(m_w, divisor, m_rem) in &[
            (1usize, 9u64, 1usize),
            (65, 100, 2),
            (9_001, 9, 4),
            (10_000, 100, 4),
            (8_500, 2_070_601, 4),
        ] {
            let weights = overlap_weights(divisor);
            let top_w = *weights.last().unwrap();
            let mut rem = Vec::with_capacity(m_w);
            for i in 0..m_w {
                let r = match i % 7 {
                    0 => 0,
                    1 => top_w.saturating_sub(1),
                    2 => top_w,
                    3 => divisor - 1,
                    _ => ((i as u64).wrapping_mul(1_000_003) + 37) % divisor,
                };
                rem.push(r);
            }
            let (b_ref, planes_ref, rp_ref) = pack_compact_bit_planes(&rem, divisor, m_rem);
            let (b_1, packed_1, rp_1) = pack_compact_bit_planes_packed_par(&rem, divisor, m_rem, 1);
            let (b_4, packed_4, rp_4) = pack_compact_bit_planes_packed_par(&rem, divisor, m_rem, 4);
            assert_eq!(rp_1, rp_ref);
            assert_eq!(rp_4, rp_ref);
            assert_eq!(b_1, b_ref);
            assert_eq!(b_4, b_ref);
            assert_eq!(packed_1, packed_4);

            // Reconstruct every remainder from packed u64 words and check exact equality.
            for k in 0..m_w {
                let mut acc = 0u64;
                for (l, &wl) in weights.iter().enumerate() {
                    let bit = (packed_4[l][k / 64] >> (k % 64)) & 1;
                    assert_eq!(bit as u8, planes_ref[l][k]);
                    acc += bit * wl;
                }
                assert_eq!(acc, rem[k]);
            }

            // Verify zero-copy column-major mask transposition matches `b_ref` across both exact
            // and padded `r_plane` values and thread counts.
            for extra_r in [0usize, 2usize] {
                let r_plane_padded = rp_ref + extra_r;
                let l_planes = weights.len();
                let r_rem = l_planes * r_plane_padded;
                let cm_1 = build_col_masks_from_packed_planes(&packed_4, m_rem, r_plane_padded, 1);
                let cm_3 = build_col_masks_from_packed_planes(&packed_4, m_rem, r_plane_padded, 3);
                assert_eq!(cm_1, cm_3);
                assert_eq!(cm_1.len(), m_rem * r_rem);
                for l in 0..l_planes {
                    for c in 0..r_plane_padded {
                        let chunk_idx = l * r_plane_padded + c;
                        for col in 0..m_rem {
                            let mask = cm_1[col * r_rem + chunk_idx];
                            let expected = if c < rp_ref {
                                let poly = &b_ref[(l * rp_ref + c) * m_rem + col];
                                let mut w = 0u64;
                                for off in 0..D {
                                    w |= (poly[off] as u64) << off;
                                }
                                w
                            } else {
                                0u64
                            };
                            assert_eq!(mask, expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nu_bits_schnorr_and_ct_rows_completeness_tamper_and_hiding() {
        use crate::compress::{decompose_w_evals_balanced, BYTE_DIGITS, BYTE_LOG_BASE};
        use crate::decomp;
        use crate::e2e::compute_four_chunk_inner_products_bits_par;
        use crate::rel::{pack_fq4_scalars, LinearRelation};
        use crate::zk::Shake256Rng;

        let mut rng = Shake256Rng::from_seed(b"test-nu-bits-schnorr", &[0x71u8; crate::zk::SECRET_SEED_BYTES]);

        for &(m_w, divisor, m_rem) in &[(130usize, 9u64, 2usize), (300, 100, 2), (200, 2_070_601, 2)]
        {
            let weights = overlap_weights(divisor);
            let l_planes = weights.len();
            let rem: Vec<u64> = (0..m_w)
                .map(|i| ((i as u64).wrapping_mul(7919) + 17) % divisor)
                .collect();
            let (b_rem, compact_planes, r_plane) = pack_compact_bit_planes(&rem, divisor, m_rem);
            let r_rem = l_planes * r_plane;
            let ell_w = (m_w.next_power_of_two().trailing_zeros() as usize)
                .max(6 + (m_rem.trailing_zeros() as usize) + (r_plane.next_power_of_two().trailing_zeros() as usize));

            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let tau_w: Vec<Fq4> = (0..ell_w).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let sigma_rem: Vec<Fq4> = (0..ell_w).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let gamma = sample_fq4_from_rng(&mut rng);
            let beta_bit = sample_fq4_from_rng(&mut rng);
            let rho_sc2 = sample_fq4_from_rng(&mut rng);

            let delta_link = sample_fq4_from_rng(&mut rng);
            let g_sc2 = CubicUniSumMask4::sample_uniform(&mut rng, ell_w);
            let nu_mask = NuBitsSchnorrMask4::sample_uniform(&mut rng, l_planes);
            assert_eq!(
                NuBitsSchnorrMask4::from_scalars(&nu_mask.to_scalars()),
                Some(nu_mask.clone())
            );

            let nu_bits: Vec<Fq4> =
                compact_planes.iter().map(|pl| mle_eval_u8_ext(pl, &sigma_rem)).collect();
            let (a_c, b_c) =
                nu_bits_quadratic_coeffs(&weights, &rho_w, &tau_w, &sigma_rem, gamma, beta_bit);
            let m_lin2 = delta_link
                .mul_f(TWO_INV.pow(ell_w as u64))
                .add(rho_sc2.mul(g_sc2.eval(&sigma_rem)));
            let mut e_final2 = m_lin2;
            for l in 0..l_planes {
                e_final2 = e_final2
                    .add(a_c[l].mul(nu_bits[l].square()))
                    .add(b_c[l].mul(nu_bits[l]));
            }

            let mut tr_p = Transcript::new(b"test-nu-schnorr");
            let (proof, chi_p, eta_p) =
                prove_nu_bits_schnorr(&a_c, &b_c, &nu_bits, &nu_mask, &mut tr_p);
            assert_eq!(proof.serialized_bytes(), 64 + 32 * l_planes);

            let mut tr_v = Transcript::new(b"test-nu-schnorr");
            let claim = verify_nu_bits_schnorr(&proof, &a_c, &b_c, e_final2, &mut tr_v)
                .expect("honest nu_bits Schnorr must verify");
            assert_eq!(claim.chi, chi_p);
            assert_eq!(claim.eta_fold, eta_p);

            let y_rem_ct = combine_folded_nu_evals(&nu_bits, claim.eta_fold);
            assert!(claim.check_openings(y_rem_ct, m_lin2, &nu_mask));

            // Pack `[w_hat_rem || m_alg_hat]` (with a nonzero `scalar_base = 5` to test non-zero offsets)
            // and verify all 8 compiled `ct_rows` directly via `LinearRelation::check_witness`.
            let (_bout_rem, bins_rem) = build_compact_planes_eval_vectors_fq4_par(
                &sigma_rem,
                claim.eta_fold,
                m_rem,
                r_plane,
                l_planes,
                2,
            );
            let w_evals_rem =
                compute_four_chunk_inner_products_bits_par(&b_rem, m_rem, r_rem, &bins_rem, 2);
            let w_hat_rem = decompose_w_evals_balanced(&w_evals_rem).expect("canonical w_evals_rem");

            let scalar_base = 5usize;
            let mut alg_scalars: Vec<Fq4> =
                (0..scalar_base).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            alg_scalars.push(delta_link);
            alg_scalars.extend_from_slice(&g_sc2.to_scalars());
            alg_scalars.extend_from_slice(&nu_mask.to_scalars());
            let sc2_num_scalars = 1 + g_sc2.num_scalars() + nu_mask.num_scalars();
            let alg_rings = pack_fq4_scalars(&alg_scalars);
            let mut m_alg_hat = Vec::with_capacity(alg_rings.len() * BYTE_DIGITS);
            for elem in &alg_rings {
                m_alg_hat.extend_from_slice(&decomp::dig_balanced(elem, BYTE_LOG_BASE, BYTE_DIGITS));
            }

            let rem_w_off = 0usize;
            let m_alg_off = w_hat_rem.len();
            let mut witness = Vec::with_capacity(w_hat_rem.len() + m_alg_hat.len());
            witness.extend_from_slice(&w_hat_rem);
            witness.extend_from_slice(&m_alg_hat);

            let sc2_spec = PackedFq4GadgetSpec {
                offset: m_alg_off,
                log_base: BYTE_LOG_BASE,
                digits: BYTE_DIGITS,
                scalar_base,
                num_scalars: sc2_num_scalars,
            };
            let ct_rows = nu_bits_schnorr_ct_rows(
                rem_w_off,
                m_rem,
                r_plane,
                l_planes,
                BYTE_LOG_BASE,
                BYTE_DIGITS,
                &sigma_rem,
                rho_sc2,
                &sc2_spec,
                &claim,
            );
            let rel = LinearRelation {
                num_vars: witness.len(),
                beta_l2: u64::MAX,
                rows: Vec::new(),
                ct_rows: ct_rows.to_vec(),
            };
            assert!(rel.check_witness(&witness), "honest 8 ct_rows must pass for D={divisor}");

            // Tamper checks: c0, c1, z_nu[0], e_final2, non-canonical limb, witness w_hat_rem, m_alg_hat.
            let mut bad_c0 = proof.clone();
            bad_c0.c0 = bad_c0.c0.add(Fq4::ONE);
            let c_bad_c0 =
                verify_nu_bits_schnorr(&bad_c0, &a_c, &b_c, e_final2, &mut Transcript::new(b"test-nu-schnorr")).unwrap();
            assert!(!c_bad_c0.check_openings(y_rem_ct, m_lin2, &nu_mask));

            let mut bad_c1 = proof.clone();
            bad_c1.c1 = bad_c1.c1.add(Fq4::ONE);
            let c_bad_c1 =
                verify_nu_bits_schnorr(&bad_c1, &a_c, &b_c, e_final2, &mut Transcript::new(b"test-nu-schnorr")).unwrap();
            assert!(!c_bad_c1.check_openings(y_rem_ct, m_lin2, &nu_mask));

            let mut bad_z = proof.clone();
            bad_z.z_nu[0] = bad_z.z_nu[0].add(Fq4::ONE);
            let c_bad_z =
                verify_nu_bits_schnorr(&bad_z, &a_c, &b_c, e_final2, &mut Transcript::new(b"test-nu-schnorr")).unwrap();
            assert!(!c_bad_z.check_openings(y_rem_ct, m_lin2, &nu_mask));

            let c_bad_ef = verify_nu_bits_schnorr(
                &proof,
                &a_c,
                &b_c,
                e_final2.add(Fq4::ONE),
                &mut Transcript::new(b"test-nu-schnorr"),
            )
            .unwrap();
            assert!(!c_bad_ef.check_openings(y_rem_ct, m_lin2, &nu_mask));

            let mut nc_pf = proof.clone();
            nc_pf.z_nu[0].c0.c0 = F(P);
            assert!(verify_nu_bits_schnorr(
                &nc_pf,
                &a_c,
                &b_c,
                e_final2,
                &mut Transcript::new(b"test-nu-schnorr"),
            )
            .is_none());

            let mut bad_w = witness.clone();
            bad_w[0][0] ^= 1;
            assert!(!rel.check_witness(&bad_w), "tampered w_hat_rem must fail ct_rows");

            // Flipping an unrelated scalar before `scalar_base` must not affect `ct_rows`.
            let mut untouched = witness.clone();
            untouched[m_alg_off][0] ^= 1;
            assert!(rel.check_witness(&untouched), "unrelated scalar must not affect sc2 ct_rows");

            // Flipping `delta_link` (at `scalar_base = 5`, coeff 20 of ring 0) must fail Equation 1.
            let mut bad_delta_link = witness.clone();
            bad_delta_link[m_alg_off][scalar_base * 4] ^= 1;
            assert!(!rel.check_witness(&bad_delta_link), "tampered delta_link must fail ct_rows");

            // Flipping `delta_nu[0]` must fail Equation 2.
            let dnu_abs = scalar_base + 1 + g_sc2.num_scalars();
            let dnu_ring = dnu_abs / (D / 4);
            let dnu_coeff = (dnu_abs % (D / 4)) * 4;
            let mut bad_dnu = witness.clone();
            bad_dnu[m_alg_off + dnu_ring * BYTE_DIGITS][dnu_coeff] ^= 1;
            assert!(!rel.check_witness(&bad_dnu), "tampered delta_nu[0] must fail ct_rows");
        }

        // Hiding check on grayscale rem=50 vs rem=80 (D=100, L=7): (C_0, C_1, z_nu) are identically uniform.
        let weights = overlap_weights(100);
        let l_planes = weights.len();
        let nu_a: Vec<Fq4> = decompose_rem(50, &weights).into_iter().map(|b| Fq4::from_base(F(b as u64))).collect();
        let nu_b: Vec<Fq4> = decompose_rem(80, &weights).into_iter().map(|b| Fq4::from_base(F(b as u64))).collect();
        let a_c: Vec<Fq4> = (0..l_planes).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let b_c: Vec<Fq4> = (0..l_planes).map(|_| sample_fq4_from_rng(&mut rng)).collect();
        let mut ha = [0u64; 16];
        let mut hb = [0u64; 16];
        for _ in 0..1000 {
            let ma = NuBitsSchnorrMask4::sample_uniform(&mut rng, l_planes);
            let mb = NuBitsSchnorrMask4::sample_uniform(&mut rng, l_planes);
            let (pa, _, _) = prove_nu_bits_schnorr(&a_c, &b_c, &nu_a, &ma, &mut Transcript::new(b"hide"));
            let (pb, _, _) = prove_nu_bits_schnorr(&a_c, &b_c, &nu_b, &mb, &mut Transcript::new(b"hide"));
            ha[(pa.c0.c0.c0.0 & 15) as usize] += 1;
            hb[(pb.c0.c0.c0.0 & 15) as usize] += 1;
            ha[(pa.z_nu[0].c0.c0.0 & 15) as usize] += 1;
            hb[(pb.z_nu[0].c0.c0.0 & 15) as usize] += 1;
        }
        let chi2: f64 = ha
            .iter()
            .zip(hb.iter())
            .map(|(&a, &b)| {
                let s = (a + b) as f64;
                if s > 0.0 { let d = (a as f64) - (b as f64); d * d / s } else { 0.0 }
            })
            .sum();
        assert!(chi2 < 38.0, "nu_bits Schnorr two-sample chi2 too large: {chi2}");
    }
}
