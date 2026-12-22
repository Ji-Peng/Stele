//! Public monotone tone curves (brightness, contrast, levels, gamma) as a canonical edit.
//!
//! A tone edit applies a public 256-entry table `tau` to every byte of a crop window (the full
//! frame is the window `(0, 0, w_in, h_in)`). For every output value `b` in the image of `tau`
//! the prover and the verifier derive, from the table alone, a multiplier `mu_b >= 1`, an integer
//! offset `a_b`, and one global range `R` such that for all `v in [0, 255]`
//!
//! ```text
//! 0 <= mu_b * v - a_b <= R - 1   if and only if   tau(v) = b          (predicate P)
//! ```
//!
//! The relation row of output byte `k`, read from input byte `j(k)`, is
//! `rem_k + a_{w_k} = mu_{w_k} * v_{j(k)}` with `rem_k in [0, R - 1]`. This is the uniform edit
//! relation with divisor `D_div = R`, the single nonzero `T_{k, j(k)} = mu_{w_k}`, and an integer
//! public offset. The derivation is a search; soundness does not rely on it, because predicate P
//! is checked exhaustively (65,536 integer tests) before an encoding is accepted. A
//! non-monotone table has a non-interval preimage, while `{v : 0 <= mu v - a <= R - 1}` is always
//! an interval, so such a table admits no encoding and the descriptor is invalid. Output values
//! outside the image of `tau` have no encoding and are rejected by statement validation.
//!
//! Every table byte follows integer-only formulas (Euclidean floor with positive divisors,
//! `clamp(x) = min(255, max(0, x))`):
//! - `brightness:k`, `k in [-255, 255]`: `T[v] = clamp(v + k)`.
//! - `contrast:num/den`, `1 <= num, den <= 255`:
//!   `T[v] = clamp(floor((2 num (v - 128) + den) / (2 den)) + 128)`.
//! - `levels:lo/hi`, `0 <= lo < hi <= 255`:
//!   `T[v] = clamp(floor((2 * 255 (v - lo) + (hi - lo)) / (2 (hi - lo))))`.
//! - `gamma:num/den`, `1 <= num, den <= 7`:
//!   `T[v] = #{t in [1, 255] : (2t - 1)^den * 255^num <= v^num * 510^den}` (exact in `u128`).
//!
//! The identity table admits no tone descriptor (it is a plain crop).

use crate::fext::ExtField;
use crate::sumcheck_ext::eq_table_ext;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Bias added to every offset `a_b` so that the evaluation kernels work with nonnegative small
/// scalars: every derived offset satisfies `a_b >= mu_b * hi(b) - (R - 1) >= -255`.
pub const TONE_OFFSET_BIAS: i64 = 255;

/// Named public tone curve. Equal curves with unreduced fractions (`contrast:2/2` and
/// `contrast:1/1`) are distinct descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToneCurve {
    /// `T[v] = clamp(v + k)`, `k in [-255, 255]`.
    Brightness { k: i16 },
    /// `T[v] = clamp(floor((2 num (v - 128) + den) / (2 den)) + 128)`, `1 <= num, den <= 255`.
    Contrast { num: u8, den: u8 },
    /// `T[v] = clamp(floor((510 (v - lo) + (hi - lo)) / (2 (hi - lo))))`, `lo < hi`.
    Levels { lo: u8, hi: u8 },
    /// `T[v] = #{t in [1, 255] : (2t - 1)^den 255^num <= v^num 510^den}`, `1 <= num, den <= 7`.
    Gamma { num: u8, den: u8 },
}

#[inline]
fn clamp_byte(x: i64) -> u8 {
    x.clamp(0, 255) as u8
}

impl ToneCurve {
    /// Whether the curve parameters lie in their admissible ranges.
    pub fn params_valid(&self) -> bool {
        match *self {
            ToneCurve::Brightness { k } => (-255..=255).contains(&k),
            ToneCurve::Contrast { num, den } => num >= 1 && den >= 1,
            ToneCurve::Levels { lo, hi } => lo < hi,
            ToneCurve::Gamma { num, den } => (1..=7).contains(&num) && (1..=7).contains(&den),
        }
    }

    /// Transcript form code: `0` brightness, `1` contrast, `2` levels, `3` gamma.
    pub fn form_code(&self) -> u64 {
        match self {
            ToneCurve::Brightness { .. } => 0,
            ToneCurve::Contrast { .. } => 1,
            ToneCurve::Levels { .. } => 2,
            ToneCurve::Gamma { .. } => 3,
        }
    }

    /// Transcript parameter words `(p0, p1)`: brightness absorbs `(k + 255, 0)`, the other
    /// forms their two parameters in order.
    pub fn param_words(&self) -> (u64, u64) {
        match *self {
            ToneCurve::Brightness { k } => ((k as i64 + 255) as u64, 0),
            ToneCurve::Contrast { num, den } => (num as u64, den as u64),
            ToneCurve::Levels { lo, hi } => (lo as u64, hi as u64),
            ToneCurve::Gamma { num, den } => (num as u64, den as u64),
        }
    }

    /// The 256-entry table, or `None` for parameters outside their ranges.
    pub fn table(&self) -> Option<[u8; 256]> {
        if !self.params_valid() {
            return None;
        }
        let mut t = [0u8; 256];
        match *self {
            ToneCurve::Brightness { k } => {
                for (v, out) in t.iter_mut().enumerate() {
                    *out = clamp_byte(v as i64 + k as i64);
                }
            }
            ToneCurve::Contrast { num, den } => {
                let (n, d) = (num as i64, den as i64);
                for (v, out) in t.iter_mut().enumerate() {
                    let q = (2 * n * (v as i64 - 128) + d).div_euclid(2 * d);
                    *out = clamp_byte(q + 128);
                }
            }
            ToneCurve::Levels { lo, hi } => {
                let (lo, span) = (lo as i64, hi as i64 - lo as i64);
                for (v, out) in t.iter_mut().enumerate() {
                    let q = (2 * 255 * (v as i64 - lo) + span).div_euclid(2 * span);
                    *out = clamp_byte(q);
                }
            }
            ToneCurve::Gamma { num, den } => {
                let (n, d) = (num as u32, den as u32);
                let lhs_scale = 255u128.pow(n);
                let rhs_scale = 510u128.pow(d);
                for (v, out) in t.iter_mut().enumerate() {
                    let rhs = (v as u128).pow(n) * rhs_scale;
                    let mut count = 0u32;
                    for tt in 1..=255u128 {
                        if (2 * tt - 1).pow(d) * lhs_scale <= rhs {
                            count += 1;
                        }
                    }
                    *out = count as u8;
                }
            }
        }
        Some(t)
    }

    /// Parse `brightness:K`, `contrast:N/D`, `levels:LO/HI`, or `gamma:N/D` (case-insensitive
    /// form name; `K` may carry a sign). Returns `None` for malformed text or parameters out of
    /// range.
    pub fn parse(s: &str) -> Option<ToneCurve> {
        let (form, rest) = s.trim().split_once(':')?;
        let form = form.trim().to_ascii_lowercase();
        let pair = |r: &str| -> Option<(u8, u8)> {
            let (a, b) = r.split_once('/')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        };
        let c = match form.as_str() {
            "brightness" => ToneCurve::Brightness { k: rest.trim().parse().ok()? },
            "contrast" => {
                let (num, den) = pair(rest)?;
                ToneCurve::Contrast { num, den }
            }
            "levels" => {
                let (lo, hi) = pair(rest)?;
                ToneCurve::Levels { lo, hi }
            }
            "gamma" => {
                let (num, den) = pair(rest)?;
                ToneCurve::Gamma { num, den }
            }
            _ => return None,
        };
        c.params_valid().then_some(c)
    }
}

impl std::fmt::Display for ToneCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            ToneCurve::Brightness { k } => write!(f, "brightness:{k}"),
            ToneCurve::Contrast { num, den } => write!(f, "contrast:{num}/{den}"),
            ToneCurve::Levels { lo, hi } => write!(f, "levels:{lo}/{hi}"),
            ToneCurve::Gamma { num, den } => write!(f, "gamma:{num}/{den}"),
        }
    }
}

/// Derived integer encoding `(R, mu, a)` of a tone table (see the module docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToneEnc {
    /// The table `tau`.
    pub lut: [u8; 256],
    /// Global remainder range `R` (`2 <= R <= 256`); remainders lie in `[0, R - 1]`.
    pub r: u16,
    /// Multiplier `mu_b` (`1 <= mu_b <= R`) for `b` in the image, `0` elsewhere (never used).
    pub mu: [u8; 256],
    /// Offset `a_b` for `b` in the image, `0` elsewhere (never used).
    pub a: [i32; 256],
    /// Membership of every byte value in the image of `tau`.
    pub in_image: [bool; 256],
    /// Largest preimage size `max_b #{v : tau(v) = b}`.
    pub max_preimage: u16,
}

impl ToneEnc {
    /// Derive the encoding of `table`: the least `R >= max(max_preimage, 2)` for which every
    /// image value has an admissible `(mu, a)`; per value, the least `mu >= 1` with an admissible
    /// offset and the greatest admissible offset. Returns `None` for the identity table, for a
    /// non-decreasing violation, and whenever predicate P or a bound check fails.
    pub fn derive(table: &[u8; 256]) -> Option<ToneEnc> {
        if table.windows(2).any(|p| p[1] < p[0]) {
            return None;
        }
        let mut lo = [0i64; 256];
        let mut hi = [-1i64; 256];
        let mut in_image = [false; 256];
        for (v, &b) in table.iter().enumerate() {
            let b = b as usize;
            if !in_image[b] {
                in_image[b] = true;
                lo[b] = v as i64;
            }
            hi[b] = v as i64;
        }
        let max_n = (0..256).filter(|&b| in_image[b]).map(|b| hi[b] - lo[b] + 1).max()?;
        if max_n <= 1 {
            return None;
        }
        let mut mu = [0u8; 256];
        let mut a = [0i32; 256];
        let mut found_r = None;
        'r: for r in max_n.max(2)..=256i64 {
            for b in 0..256usize {
                if !in_image[b] {
                    continue;
                }
                let (l, h) = (lo[b], hi[b]);
                let n = h - l + 1;
                let mu_max = if n > 1 { (r - 1) / (n - 1) } else { r };
                let mut hit = None;
                for m in 1..=mu_max {
                    let mut a_max = m * l;
                    let mut a_min = m * h - (r - 1);
                    if l > 0 {
                        a_min = a_min.max(m * (l - 1) + 1);
                    }
                    if h < 255 {
                        a_max = a_max.min(m * (h + 1) - r);
                    }
                    if a_min <= a_max {
                        hit = Some((m, a_max));
                        break;
                    }
                }
                let Some((m, off)) = hit else {
                    continue 'r;
                };
                if m > 255 {
                    continue 'r;
                }
                mu[b] = m as u8;
                a[b] = off as i32;
            }
            found_r = Some(r);
            break;
        }
        let r = found_r?;
        let enc = ToneEnc {
            lut: *table,
            r: r as u16,
            mu,
            a,
            in_image,
            max_preimage: max_n as u16,
        };
        enc.predicate_holds().then_some(enc)
    }

    /// Exhaustive check of predicate P over every image value and every byte, together with
    /// `1 <= mu_b <= R`, `2 <= R <= 256`, `a_b >= -TONE_OFFSET_BIAS`, and the table itself
    /// being the one whose image is recorded.
    pub fn predicate_holds(&self) -> bool {
        let r = self.r as i64;
        if !(2..=256).contains(&r) {
            return false;
        }
        for b in 0..256usize {
            if self.in_image[b] != self.lut.contains(&(b as u8)) {
                return false;
            }
            if !self.in_image[b] {
                continue;
            }
            let (m, off) = (self.mu[b] as i64, self.a[b] as i64);
            if m < 1 || m > r || off < -TONE_OFFSET_BIAS {
                return false;
            }
            for v in 0..256i64 {
                let x = m * v - off;
                if ((0..r).contains(&x)) != (self.lut[v as usize] as usize == b) {
                    return false;
                }
            }
        }
        true
    }

    /// Remainder `mu_{tau(v)} * v - a_{tau(v)}` of input byte `v` (in `[0, R - 1]`).
    #[inline(always)]
    pub fn rem_of(&self, v: u8) -> u8 {
        let b = self.lut[v as usize] as usize;
        (self.mu[b] as i32 * v as i32 - self.a[b]) as u8
    }

    /// Exact integer bound on `|rem + a_w - mu_w * v|` over `v in [0, 255]`, `w` in the image,
    /// and `rem in [0, R - 1]`.
    pub fn max_abs_residual(&self) -> u128 {
        let mut best = 0u128;
        for b in 0..256usize {
            if !self.in_image[b] {
                continue;
            }
            let (m, off) = (self.mu[b] as i128, self.a[b] as i128);
            let r1 = self.r as i128 - 1;
            // `E = rem + a - m v` is extremal at the corners of its box.
            for (rem, v) in [(0i128, 0i128), (0, 255), (r1, 0), (r1, 255)] {
                best = best.max((rem + off - m * v).unsigned_abs());
            }
        }
        best
    }

    /// Biased offsets `a_b + TONE_OFFSET_BIAS` (nonnegative, at most `255 * 255 + 255`).
    pub fn biased_offsets(&self) -> [u64; 256] {
        let mut out = [0u64; 256];
        for b in 0..256usize {
            if self.in_image[b] {
                out[b] = (self.a[b] as i64 + TONE_OFFSET_BIAS) as u64;
            }
        }
        out
    }

    /// Multipliers as `u64` weights.
    pub fn mu_weights(&self) -> [u64; 256] {
        let mut out = [0u64; 256];
        for b in 0..256usize {
            out[b] = self.mu[b] as u64;
        }
        out
    }
}

/// Cached encoding of `curve` (`None` for invalid parameters, the identity table, or a table
/// without an encoding). The cache initialiser does no parallel work.
pub fn tone_encoding(curve: &ToneCurve) -> Option<Arc<ToneEnc>> {
    type Cache = Mutex<HashMap<ToneCurve, Option<Arc<ToneEnc>>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(curve) {
        return hit.clone();
    }
    let enc = curve.table().and_then(|t| ToneEnc::derive(&t)).map(Arc::new);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(*curve, enc.clone());
    enc
}

/// Runtime toggle for the table-mapped SIMD dot products in [`weighted_split_sum_u8`]
/// (`STELE_TONE_WSUM_SIMD=0` restores the scalar multiply-accumulate loop). Both give the same
/// exact sum.
fn tone_wsum_simd_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_TONE_WSUM_SIMD").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Little-endian tensor table `t[idx] = prod_i pairs[i].{0 if bit i of idx is 0, else 1}`, in the
/// index order of [`eq_table_ext`].
pub(crate) fn tensor_table_ext<E: ExtField>(pairs: &[(E, E)]) -> Vec<E> {
    let mut table = Vec::with_capacity(1usize << pairs.len());
    table.push(E::ONE);
    for &(p0, p1) in pairs.iter().rev() {
        let mut next = Vec::with_capacity(table.len() * 2);
        for &t in &table {
            next.push(t.mul(p0));
            next.push(t.mul(p1));
        }
        table = next;
    }
    table
}

/// `sum_{k < w_pub.len()} weight[w_pub[k]] * hi[k >> lo_bits] * lo[k & (2^lo_bits - 1)]`, with
/// small nonnegative weights (`< 2^20`), one delayed-reduction accumulator per `lo` block and
/// parallel over blocks. The sum is exact, so it does not depend on `threads`.
pub(crate) fn weighted_split_sum_u8<E: ExtField>(
    w_pub: &[u8],
    weight: &[u64; 256],
    lo: &[E],
    hi: &[E],
    lo_bits: usize,
    threads: usize,
) -> E {
    use crate::fext::ExtAcc;
    if w_pub.is_empty() {
        return E::ZERO;
    }
    let block = 1usize << lo_bits;
    debug_assert!(lo.len() >= block.min(w_pub.len()));
    let blocks = w_pub.len().div_ceil(block);
    debug_assert!(hi.len() >= blocks);
    let max_weight = weight.iter().copied().max().unwrap_or(0);
    let simd = tone_wsum_simd_enabled() && max_weight <= u16::MAX as u64;
    let eval_blocks = |b_lo: usize, b_hi: usize| -> E {
        let mut total = E::ZERO;
        if simd && max_weight <= u8::MAX as u64 {
            // Byte weights: map each block through the table, then one SIMD byte dot product.
            let lut: [u8; 256] = core::array::from_fn(|b| weight[b] as u8);
            let mut buf = vec![0u8; block.min(w_pub.len())];
            for bi in b_lo..b_hi {
                let start = bi * block;
                let end = (start + block).min(w_pub.len());
                let n = end - start;
                for (d, &wk) in buf[..n].iter_mut().zip(&w_pub[start..end]) {
                    *d = lut[wk as usize];
                }
                total = total.add(hi[bi].mul(E::dot_u8(&lo[..n], &buf[..n])));
            }
            return total;
        }
        if simd {
            // 16-bit weights: the same through a `u16` buffer and the SIMD `u16` dot product.
            let lut: [u16; 256] = core::array::from_fn(|b| weight[b] as u16);
            let mut buf = vec![0u16; block.min(w_pub.len())];
            for bi in b_lo..b_hi {
                let start = bi * block;
                let end = (start + block).min(w_pub.len());
                let n = end - start;
                for (d, &wk) in buf[..n].iter_mut().zip(&w_pub[start..end]) {
                    *d = lut[wk as usize];
                }
                total = total.add(hi[bi].mul(E::dot_u16(&lo[..n], &buf[..n])));
            }
            return total;
        }
        for bi in b_lo..b_hi {
            let start = bi * block;
            let end = (start + block).min(w_pub.len());
            let mut acc = E::Acc::ZERO;
            for (&wk, &e) in w_pub[start..end].iter().zip(lo.iter()) {
                acc.mac_small(e, weight[wk as usize]);
            }
            total = total.add(hi[bi].mul(acc.reduce()));
        }
        total
    };
    let workers = threads.max(1).min(blocks);
    if workers <= 1 || w_pub.len() < 16_384 {
        return eval_blocks(0, blocks);
    }
    let mut total = E::ZERO;
    for part in crate::pool::par_map_range(workers, blocks, eval_blocks) {
        total = total.add(part);
    }
    total
}

/// Public offset MLE `a~(rho) = sum_{k < m_w} a_{w_k} eq(rho, k)` for a tone statement.
pub fn eval_tone_offset_ext<E: ExtField>(enc: &ToneEnc, w_pub: &[u8], rho: &[E], threads: usize) -> E {
    assert!(w_pub.len() <= (1usize << rho.len()), "w_pub exceeds 2^rho.len()");
    let lo_bits = rho.len() / 2;
    let lo = eq_table_ext(&rho[..lo_bits]);
    let hi = eq_table_ext(&rho[lo_bits..]);
    let biased = weighted_split_sum_u8(w_pub, &enc.biased_offsets(), &lo, &hi, lo_bits, threads);
    let ones = crate::edit::eval_mle_ones_ext(w_pub.len(), rho);
    biased.sub(ones.mul(E::from_u64(TONE_OFFSET_BIAS as u64)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain SHA-256 (FIPS 180-4), used only to pin table digests shared with other artifacts.
    fn sha256(msg: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut data = msg.to_vec();
        data.push(0x80);
        while data.len() % 64 != 56 {
            data.push(0);
        }
        data.extend_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
        for block in data.chunks(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let mut s = h;
            for i in 0..64 {
                let s1 = s[4].rotate_right(6) ^ s[4].rotate_right(11) ^ s[4].rotate_right(25);
                let ch = (s[4] & s[5]) ^ (!s[4] & s[6]);
                let t1 = s[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
                let s0 = s[0].rotate_right(2) ^ s[0].rotate_right(13) ^ s[0].rotate_right(22);
                let maj = (s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]);
                let t2 = s0.wrapping_add(maj);
                s = [t1.wrapping_add(t2), s[0], s[1], s[2], s[3].wrapping_add(t1), s[4], s[5], s[6]];
            }
            for i in 0..8 {
                h[i] = h[i].wrapping_add(s[i]);
            }
        }
        h.iter().map(|x| format!("{x:08x}")).collect()
    }

    #[test]
    fn sha256_known_answer() {
        assert_eq!(sha256(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn benchmark_tables_match_pinned_vectors() {
        let b = ToneCurve::parse("brightness:+32").unwrap().table().unwrap();
        assert_eq!(sha256(&b), "bbfa0a09e2a0d689c403562e64b233b1d1ee117f4b418c6c0ec276a20b4390c0");
        assert_eq!((b[0], b[222], b[223], b[255]), (32, 254, 255, 255));

        let c = ToneCurve::parse("contrast:3/2").unwrap().table().unwrap();
        assert_eq!(sha256(&c), "16c5a57ea2481e4ac1c96988c3cb7844a1fa56589b3ab21947df9a1285819281");
        assert_eq!((c[42], c[43], c[64], c[128], c[200], c[212], c[213]), (0, 1, 32, 128, 236, 254, 255));

        let g = ToneCurve::parse("gamma:1/2").unwrap().table().unwrap();
        assert_eq!(sha256(&g), "b10c349fd56b298262a26a52ea4c628810218deb2ff4a6fd82266e3da41322f6");
        assert_eq!((g[1], g[16], g[64], g[128], g[200], g[254]), (16, 64, 128, 181, 226, 254));

        let l = ToneCurve::parse("levels:16/235").unwrap().table().unwrap();
        assert_eq!(sha256(&l), "dd4494a2c58b506561b5174bc5aa3178ef2983b7552f063b10f566c04546b68c");
        assert_eq!((l[16], l[17], l[128], l[234], l[235]), (0, 1, 130, 254, 255));
    }

    #[test]
    fn benchmark_encodings_match_reference_derivation() {
        let enc = |s: &str| tone_encoding(&ToneCurve::parse(s).unwrap()).unwrap();
        let b = enc("brightness:32");
        assert_eq!(b.r, 33);
        assert_eq!((b.mu[32], b.a[32]), (1, -32));
        assert_eq!((b.mu[33], b.a[33]), (17, 1));
        assert_eq!((b.mu[254], b.a[254]), (17, 3758));
        assert_eq!((b.mu[255], b.a[255]), (1, 223));
        assert!(!b.in_image[0] && !b.in_image[31]);

        let c = enc("contrast:3/2");
        assert_eq!(c.r, 43);
        assert_eq!((c.mu[0], c.a[0]), (1, 0));
        assert_eq!((c.mu[1], c.a[1]), (22, 925));
        assert_eq!((c.mu[255], c.a[255]), (1, 213));

        let g = enc("gamma:1/2");
        assert_eq!(g.r, 2);
        assert_eq!((g.mu[0], g.a[0]), (1, -1));
        assert_eq!((g.mu[16], g.a[16]), (2, 2));

        let l = enc("levels:16/235");
        assert_eq!(l.r, 21);
        assert_eq!((l.mu[0], l.a[0]), (1, -4));
        assert_eq!((l.mu[1], l.a[1]), (11, 177));
        assert_eq!((l.mu[255], l.a[255]), (1, 235));

        for e in [&b, &c, &g, &l] {
            for v in 0..=255u8 {
                assert!((e.rem_of(v) as u16) < e.r);
            }
        }
    }

    #[test]
    fn invalid_tables_and_parameters_are_rejected() {
        // Identity tables are crops, not tone edits.
        for c in [
            ToneCurve::Brightness { k: 0 },
            ToneCurve::Contrast { num: 1, den: 1 },
            ToneCurve::Contrast { num: 7, den: 7 },
            ToneCurve::Levels { lo: 0, hi: 255 },
            ToneCurve::Gamma { num: 3, den: 3 },
        ] {
            assert!(c.params_valid());
            assert!(tone_encoding(&c).is_none(), "{c} must be invalid");
        }
        // Out-of-range parameters and malformed text.
        for s in [
            "brightness:256",
            "brightness:-256",
            "contrast:0/1",
            "contrast:1/0",
            "levels:5/5",
            "levels:9/3",
            "gamma:8/1",
            "gamma:1/0",
            "hue:3",
            "contrast:3",
        ] {
            assert!(ToneCurve::parse(s).is_none(), "{s} must not parse");
        }
        assert!(ToneCurve::Brightness { k: 300 }.table().is_none());

        // A non-monotone table has a non-interval preimage and admits no encoding.
        let mut t = ToneCurve::Brightness { k: 32 }.table().unwrap();
        t.swap(10, 11);
        t[10] = 50;
        assert!(ToneEnc::derive(&t).is_none());
        let mut t2 = [0u8; 256];
        for (v, x) in t2.iter_mut().enumerate() {
            *x = (v / 2) as u8;
        }
        t2[100] = 49; // 99 -> 49, 100 -> 49, 101 -> 50 stays monotone
        assert!(ToneEnc::derive(&t2).is_some());
        t2[100] = 200; // a single spike makes the table non-monotone
        assert!(ToneEnc::derive(&t2).is_none());

        // A forced zero multiplier makes predicate P fail (the row would ignore `v`).
        let mut e = (*tone_encoding(&ToneCurve::Brightness { k: 32 }).unwrap()).clone();
        assert!(e.predicate_holds());
        e.mu[100] = 0;
        assert!(!e.predicate_holds());
        let mut e = (*tone_encoding(&ToneCurve::Brightness { k: 32 }).unwrap()).clone();
        e.a[100] += 1;
        assert!(!e.predicate_holds());
        let mut e = (*tone_encoding(&ToneCurve::Brightness { k: 32 }).unwrap()).clone();
        e.r -= 1;
        assert!(!e.predicate_holds());
    }

    /// Every named parameter set (511 brightness, 65,025 contrast, 32,640 levels, 49 gamma):
    /// non-decreasing table, an encoding unless the table is the identity, predicate P, `R <= 256`,
    /// `mu <= min(R, 128)`, and the bound on the integer residual.
    #[test]
    fn all_named_parameter_sets_admit_encodings() {
        let mut curves = Vec::new();
        for k in -255i16..=255 {
            curves.push(ToneCurve::Brightness { k });
        }
        for num in 1..=255u8 {
            for den in 1..=255u8 {
                curves.push(ToneCurve::Contrast { num, den });
            }
        }
        for lo in 0..=255u8 {
            for hi in (lo as u16 + 1)..=255 {
                curves.push(ToneCurve::Levels { lo, hi: hi as u8 });
            }
        }
        for num in 1..=7u8 {
            for den in 1..=7u8 {
                curves.push(ToneCurve::Gamma { num, den });
            }
        }
        assert_eq!(curves.len(), 511 + 65_025 + 32_640 + 49);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
        let chunk = curves.len().div_ceil(threads);
        let results: Vec<(usize, u128)> = std::thread::scope(|s| {
            let handles: Vec<_> = curves
                .chunks(chunk)
                .map(|part| {
                    s.spawn(move || {
                        let mut identity = 0usize;
                        let mut worst = 0u128;
                        for c in part {
                            let t = c.table().expect("named parameters are in range");
                            assert!(t.windows(2).all(|p| p[0] <= p[1]), "{c}: not monotone");
                            let is_identity = t.iter().enumerate().all(|(v, &x)| v == x as usize);
                            match ToneEnc::derive(&t) {
                                None => {
                                    assert!(is_identity, "{c}: no encoding");
                                    identity += 1;
                                }
                                Some(e) => {
                                    assert!(!is_identity);
                                    assert!(e.predicate_holds());
                                    assert!(e.r <= 256 && e.r >= e.max_preimage.max(2));
                                    for b in 0..256 {
                                        if e.in_image[b] {
                                            assert!(e.mu[b] as u16 <= e.r.min(128), "{c}: mu");
                                        }
                                    }
                                    worst = worst.max(e.max_abs_residual());
                                }
                            }
                        }
                        (identity, worst)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let identity: usize = results.iter().map(|r| r.0).sum();
        let worst = results.iter().map(|r| r.1).max().unwrap();
        assert_eq!(identity, 1 + 256 + 1 + 7);
        assert!(worst < (1u128 << 17), "residual bound {worst}");
    }

    #[test]
    fn parse_and_display_round_trip() {
        for s in ["brightness:32", "brightness:-17", "contrast:3/2", "levels:16/235", "gamma:1/2"] {
            let c = ToneCurve::parse(s).unwrap();
            assert_eq!(c.to_string(), s);
        }
        assert_eq!(ToneCurve::parse("Brightness:+32"), Some(ToneCurve::Brightness { k: 32 }));
        assert_eq!(ToneCurve::Brightness { k: -255 }.param_words(), (0, 0));
        assert_eq!(ToneCurve::Gamma { num: 1, den: 2 }.param_words(), (1, 2));
    }
}
