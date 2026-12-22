//! Canonical edits under the uniform relation `D*w_k + r_k - shift - c_k = sum_j T_kj v_j`,
//! `r_k in [0, D)`. Constants match the VerITAS reference implementation (grayscale 30/59/11 over
//! 100; box-blur 3x3 over 9; resize bilinear over (W'-1)(H'-1); crop = selection; redact = masked
//! identity with public constant box fill `c_k = 1_B(k) * color`; crop-then-redact = composed
//! selection minus box with public constant box fill). We generate the witness `(w, r)` and check
//! the relation exactly, which is what the editor proves in zero knowledge.

use crate::fext::{ExtAcc, ExtField, Fq4};
use crate::field::{F, P};
use crate::sumcheck_ext::eq_table_ext;
use crate::tone::{tone_encoding, ToneCurve, ToneEnc};
use std::sync::Arc;
#[cfg(test)]
use std::thread;

#[path = "edit_geom_eval.rs"]
mod geom_eval;

/// Exact integer worst-case bound `E_max(D_div, S_shift)` on the residual
/// `E_k = D_div * w_k + rem_k - S_shift - (T * v)_k` over `v_j, w_k in [0, 255]`,
/// `rem_k in [0, D_div - 1]`, and row weight sum `<= D_div`:
/// `E_max = max(255 * D_div + S_shift, 256 * D_div - 1 - S_shift)`.
///
/// Whenever `E_max < P / 2`, `E_k == 0 (mod P)` holds if and only if `E_k == 0` in `Z`.
#[inline]
pub fn max_abs_residual(divisor: u64, shift: u64) -> u128 {
    let d = divisor as u128;
    let s = shift as u128;
    let max_neg = 255u128 * d + s;
    let max_pos = 256u128 * d - 1 - s;
    max_neg.max(max_pos)
}

/// Default redaction fill byte (black `0` across every channel).
pub const DEFAULT_REDACT_COLOR: u8 = 0;

/// Mid-grey redaction fill byte (`128` across every channel) for benchmark redaction profiles.
pub const REDACT_COLOR_MID_GREY: u8 = 128;

/// Validated public descriptor for the canonical edits, each satisfying the exact integer
/// relation `D * w_k + rem_k - shift - c_k = (T * v)_k` with `0 <= rem_k < D`,
/// `shift = floor(D / 2)`, and public affine constant offset `c_k` (`0` for all edits except
/// `Redact` and `CropRedact`, where `c_k = color` inside the redaction box and `0` outside).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditDesc {
    /// Rectangular sub-image selection (`D = 1, shift = 0`).
    Crop {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
    },
    /// Interleaved RGB to single-channel grayscale: `round((30*R + 59*G + 11*B) / 100)`
    /// (`D = 100, shift = 50`).
    Grayscale { w_in: usize, h_in: usize },
    /// Interior 3x3 uniform box blur on a `channels`-channel image (`w_out = w_in - 2`,
    /// `h_out = h_in - 2`, `D = 9, shift = 4`).
    BoxBlur { w_in: usize, h_in: usize, channels: usize },
    /// Bilinear resize from `w_in x h_in x channels` to `w_out x h_out x channels`
    /// (`w_out >= 2, h_out >= 2`, `D = (w_out - 1) * (h_out - 1)`, `shift = D / 2`).
    Resize { w_in: usize, h_in: usize, channels: usize, w_out: usize, h_out: usize },
    /// Axis-aligned rectangular redaction (`D = 1, shift = 0`): preserves input dimensions,
    /// copies committed input pixels outside `[x0, x0 + rw) x [y0, y0 + rh)`, and replaces every
    /// channel inside the box with the public constant `color`.
    ///
    /// Differences from `Crop`:
    /// - Geometry: `output_dims() == input_dims()` instead of shrinking to `(cw, ch)`.
    /// - Selection map: outside pixels keep identity indexing `k == j` (no row compaction), while
    ///   inside pixels have `q_T[j] = 0` so redacted committed pixels need no opening.
    /// - Public offset: `w_k = color` inside the box adds an affine constant term
    ///   `c_k = 1_B(k) * color` subtracted from the SC1 claim (vanishing identically when `color == 0`),
    ///   and the verifier also checks `w_pub[p] == color` directly on the public box.
    Redact {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
        color: u8,
    },
    /// Composed crop-then-redact (`D = 1, shift = 0`): crops the sub-rectangle
    /// `[crop_x0, crop_x0 + cw) x [crop_y0, crop_y0 + ch)` from the `w_in x h_in x channels`
    /// input image, then replaces every channel inside `[box_x0, box_x0 + rw) x [box_y0, box_y0 + rh)`
    /// (in cropped-output coordinates) with the public constant `color`.
    CropRedact {
        w_in: usize,
        h_in: usize,
        channels: usize,
        crop_x0: usize,
        crop_y0: usize,
        cw: usize,
        ch: usize,
        box_x0: usize,
        box_y0: usize,
        rw: usize,
        rh: usize,
        color: u8,
    },
    /// 2x2 block-average downscale (`D = 4, shift = 2`): maps an even-dimensioned
    /// `w_in x h_in x channels` image to `(w_in / 2) x (h_in / 2) x channels`, with each output
    /// channel byte equal to `floor((sum of the 2x2 source block + 2) / 4)`.
    Downscale2x { w_in: usize, h_in: usize, channels: usize },
    /// Rectangular sub-image selection followed by a clockwise rotation by `rot` degrees in
    /// `{90, 180, 270}` (`D = 1, shift = 0`).
    ///
    /// Output dimensions are `(ch, cw, channels)` for `rot in {90, 270}` and `(cw, ch, channels)`
    /// for `rot == 180`, with clockwise 90° defined by `out[y'][x'] = crop[ch - 1 - x'][y']`.
    CropRotate {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        rot: u16,
    },
    /// `factor x factor` block-average downscale for `factor in {4, 8}` (`D = factor^2`,
    /// `shift = D / 2`): maps a `w_in x h_in x channels` image (dimensions divisible by `factor`)
    /// to `(w_in / factor) x (h_in / factor) x channels`, with each output byte equal to
    /// `floor((sum of the factor x factor source block + D / 2) / D)`.
    ///
    /// For `factor == 2`, use [`EditDesc::Downscale2x`] (or [`EditDesc::downscale`]).
    Downscale { w_in: usize, h_in: usize, channels: usize, factor: usize },
    /// Composed crop-then-grayscale (`D = 100, shift = 50`): crops the RGB rectangle
    /// `[x0, x0 + cw) x [y0, y0 + ch)` from a `w_in x h_in x 3` image and converts it to
    /// single-channel `cw x ch` grayscale with `round((30*R + 59*G + 11*B) / 100)`.
    CropGrayscale { w_in: usize, h_in: usize, x0: usize, y0: usize, cw: usize, ch: usize },
    /// Composed crop-then-box-blur (`D = 9, shift = 4`): crops `[x0, x0 + cw) x [y0, y0 + ch)`
    /// (`cw >= 3, ch >= 3`) from `w_in x h_in x channels` and applies interior 3x3 uniform box
    /// blur to produce `(cw - 2) x (ch - 2) x channels`.
    CropBoxBlur {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
    },
    /// Composed crop-then-resize (`D = (w_out - 1) * (h_out - 1), shift = D / 2`): crops
    /// `[x0, x0 + cw) x [y0, y0 + ch)` from `w_in x h_in x channels` and applies exact bilinear
    /// resize to `w_out x h_out x channels` (`w_out >= 2, h_out >= 2`).
    CropResize {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        w_out: usize,
        h_out: usize,
    },
    /// Composed crop-then-downscale for `factor in {2, 4, 8}` (`D = factor^2, shift = D / 2`):
    /// crops `[x0, x0 + cw) x [y0, y0 + ch)` (with `cw, ch` divisible by `factor`) from
    /// `w_in x h_in x channels` and block-averages each `factor x factor` block to produce
    /// `(cw / factor) x (ch / factor) x channels`.
    CropDownscale {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        factor: usize,
    },
    /// Public monotone tone curve applied to every byte of the window
    /// `[x0, x0 + cw) x [y0, y0 + ch)` (geometry rules of `Crop`; the full frame is the window
    /// `(0, 0, w_in, h_in)`). With the curve's encoding `(R, mu, a)` (see [`crate::tone`]),
    /// `D = R`, and the row of output byte `k` read from input byte `j(k)` is
    /// `rem_k + a_{w_k} = mu_{w_k} * v_{j(k)}`, `rem_k in [0, R - 1]`: the single nonzero
    /// `T_{k, j(k)} = mu_{w_k}` and the integer public offset depend on the public output `w`.
    Tone {
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        curve: ToneCurve,
    },
}

/// Evaluate `eq(pt, idx)` directly over `E` in `O(pt.len())` multiplications for one index.
#[cfg(test)]
#[inline]
fn eq_point_single_ext<E: ExtField>(pt: &[E], idx: usize) -> E {
    let mut acc = E::ONE;
    for (b, &rb) in pt.iter().enumerate() {
        let factor = if ((idx >> b) & 1) == 1 { rb } else { E::ONE.sub(rb) };
        acc = acc.mul(factor);
    }
    acc
}

/// Evaluate `sum_{k=0}^{count - 1} eq(rho, k)` over `E` in `O(rho.len())` field operations
/// by decomposing `[0, count)` into at most `rho.len()` aligned dyadic blocks.
pub fn eval_mle_ones_ext<E: ExtField>(count: usize, rho: &[E]) -> E {
    let ell = rho.len();
    assert!(count <= (1usize << ell), "count exceeds 2^rho.len()");
    if count == 0 {
        return E::ZERO;
    }
    if count == (1usize << ell) {
        return E::ONE;
    }
    // Walk bits from MSB down to LSB: whenever bit `b` of `count` is 1, all indices matching the
    // prefix above bit `b` with bit `b == 0` and arbitrary lower bits `0..b` lie inside `[0, count)`.
    // The sum of `eq` over all 2^b lower-bit assignments equals 1 identically.
    let mut prefix = E::ONE;
    let mut total = E::ZERO;
    for b in (0..ell).rev() {
        let rb = rho[b];
        if ((count >> b) & 1) == 1 {
            total = total.add(prefix.mul(E::ONE.sub(rb)));
            prefix = prefix.mul(rb);
        } else {
            prefix = prefix.mul(E::ONE.sub(rb));
        }
    }
    total
}

/// Minimum number of bits `ell` such that `len <= 2^ell` (`len >= 1`).
#[inline]
fn eff_bit_len(len: usize) -> usize {
    debug_assert!(len >= 1);
    len.next_power_of_two().trailing_zeros() as usize
}

/// Product of `(1 - r_b)` over unused upper coordinates `b >= eff_ell_w` of `rho_w` and
/// `b >= eff_ell_v` of `sigma_v`.
#[inline]
fn factor_high_zeros<E: ExtField>(
    rho_w: &[E],
    eff_ell_w: usize,
    sigma_v: &[E],
    eff_ell_v: usize,
) -> E {
    let mut factor = E::ONE;
    for &r in &rho_w[eff_ell_w..] {
        factor = factor.mul(E::ONE.sub(r));
    }
    for &s in &sigma_v[eff_ell_v..] {
        factor = factor.mul(E::ONE.sub(s));
    }
    factor
}

/// Build a flat heap-indexed pyramid of `eq(pt[b..s], lo)` for `b in 0..=s` (`s = pt.len()`).
/// Level `b` (`shift = s - b`, length `1 << shift`) is stored at `[1 << shift .. 2 << shift]`.
fn build_eq_mid_pyramid<E: ExtField>(pt: &[E]) -> Vec<E> {
    let s = pt.len();
    let mut buf = vec![E::ZERO; 2usize << s];
    buf[1] = E::ONE;
    for step in 0..s {
        let b = s - 1 - step;
        let prev_len = 1usize << step;
        let next_len = prev_len << 1;
        let r = pt[b];
        let one_minus_r = E::ONE.sub(r);
        for i in 0..prev_len {
            let t = buf[prev_len + i];
            buf[next_len + 2 * i] = t.mul(one_minus_r);
            buf[next_len + 2 * i + 1] = t.mul(r);
        }
    }
    buf
}

/// Precomputed multi-level `eq` tables and carry-tracked dyadic block sums for evaluating
/// `sum_{k in [L, R)} eq(rho_w, k) * eq(sigma_v, k + delta)` across aligned dyadic blocks
/// `[p * 2^b, (p + 1) * 2^b)` with `0 <= b <= s_a`.
///
/// Memory and precomputation are `O(sqrt(2^{eff_ell_w}) + sqrt(2^{eff_ell_v}))`.
struct DyadicShiftTables<E: ExtField> {
    s_eq_w: usize,
    s_eq_v: usize,
    s_a: usize,
    /// `eq(rho_eff[s_eq_w..], hi)` of length `2^{eff_ell_w - s_eq_w}`.
    eq_w_hi: Vec<E>,
    /// Flat pyramid of `eq(rho_eff[b..s_eq_w], lo)` for `b in 0..=s_eq_w`.
    eq_w_mid: Vec<E>,
    /// `eq(sig_eff[s_eq_v..], hi)` of length `2^{eff_ell_v - s_eq_v}`.
    eq_v_hi: Vec<E>,
    /// Flat pyramid of `eq(sig_eff[b..s_eq_v], lo)` for `b in 0..=s_eq_v`.
    eq_v_mid: Vec<E>,
    /// Flat heap-indexed `(A0(b, r), A1(b, r))` for `b in 0..=s_a`, `r in 0..2^b`:
    /// level `b` lives at `[1 << b .. 2 << b]`.
    /// - `A0(b, r)` sums `eq(rho_eff[..b], u) * eq(sig_eff[..b], u + r)` over `u + r < 2^b`.
    /// - `A1(b, r)` sums `eq(rho_eff[..b], u) * eq(sig_eff[..b], u + r - 2^b)` over `u + r >= 2^b`.
    a_tab: Vec<(E, E)>,
}

impl<E: ExtField> DyadicShiftTables<E> {
    fn new(rho_eff: &[E], sig_eff: &[E], max_block_len: usize) -> Self {
        let ell_w = rho_eff.len();
        let ell_v = sig_eff.len();
        let s_eq_w = ell_w / 2;
        let s_eq_v = ell_v / 2;
        let max_b = if max_block_len > 0 {
            (usize::BITS - 1 - max_block_len.leading_zeros()) as usize
        } else {
            0
        };
        let s_a = s_eq_w.min(s_eq_v).min(max_b);

        let eq_w_hi = eq_table_ext(&rho_eff[s_eq_w..]);
        let eq_w_mid = build_eq_mid_pyramid(&rho_eff[..s_eq_w]);
        let eq_v_hi = eq_table_ext(&sig_eff[s_eq_v..]);
        let eq_v_mid = build_eq_mid_pyramid(&sig_eff[..s_eq_v]);

        let mut a_tab = vec![(E::ZERO, E::ZERO); 2usize << s_a];
        a_tab[1] = (E::ONE, E::ZERO);
        for b in 0..s_a {
            let fw1 = rho_eff[b];
            let fw0 = E::ONE.sub(fw1);
            let fv1 = sig_eff[b];
            let fv0 = E::ONE.sub(fv1);
            let w00 = fw0.mul(fv0);
            let w01 = fw0.mul(fv1);
            let w10 = fw1.mul(fv0);
            let w11 = fw1.mul(fv1);
            let w_diag = w00.add(w11);
            let base = 1usize << b;
            let next_lo = base << 1;
            let next_hi = next_lo + base;
            for r in 0..base {
                let (c0, c1) = a_tab[base + r];
                a_tab[next_lo + r] = (c0.mul(w_diag).add(c1.mul(w01)), c1.mul(w10));
                a_tab[next_hi + r] = (c0.mul(w01), c0.mul(w10).add(c1.mul(w_diag)));
            }
        }

        Self { s_eq_w, s_eq_v, s_a, eq_w_hi, eq_w_mid, eq_v_hi, eq_v_mid, a_tab }
    }

    #[inline(always)]
    fn eval_w_at(&self, b: usize, p: usize) -> E {
        let shift_w = self.s_eq_w - b;
        if shift_w == 0 {
            self.eq_w_hi[p]
        } else {
            let base_w = 1usize << shift_w;
            self.eq_w_hi[p >> shift_w].mul(self.eq_w_mid[base_w + (p & (base_w - 1))])
        }
    }

    #[inline(always)]
    fn eval_v_point(&self, j: usize) -> E {
        if self.s_eq_v == 0 {
            self.eq_v_hi[j]
        } else {
            let base_v = 1usize << self.s_eq_v;
            self.eq_v_hi[j >> self.s_eq_v].mul(self.eq_v_mid[base_v + (j & (base_v - 1))])
        }
    }

    #[inline(always)]
    fn eval_v_pair(&self, b: usize, q: usize, a0: E, a1: E, has_carry: bool) -> E {
        let shift_v = self.s_eq_v - b;
        if shift_v == 0 {
            let t0 = self.eq_v_hi[q].mul(a0);
            if has_carry {
                t0.add(self.eq_v_hi[q + 1].mul(a1))
            } else {
                t0
            }
        } else {
            let base_v = 1usize << shift_v;
            let mask_v = base_v - 1;
            let q_hi = q >> shift_v;
            let q_lo = q & mask_v;
            if !has_carry {
                self.eq_v_hi[q_hi].mul(self.eq_v_mid[base_v + q_lo].mul(a0))
            } else if q_lo < mask_v {
                let inner = self.eq_v_mid[base_v + q_lo]
                    .mul(a0)
                    .add(self.eq_v_mid[base_v + q_lo + 1].mul(a1));
                self.eq_v_hi[q_hi].mul(inner)
            } else {
                let t0 = self.eq_v_hi[q_hi].mul(self.eq_v_mid[base_v + q_lo].mul(a0));
                let t1 = self.eq_v_hi[q_hi + 1].mul(self.eq_v_mid[base_v].mul(a1));
                t0.add(t1)
            }
        }
    }

    /// Evaluate the 3-tap horizontal blur sum
    /// `sum_{dx=0..3} sum_{u=0..2^b} eq(rho_eff[..b], u) * eq(sig_eff, p*2^b + u + delta0 + dx*channels)`.
    #[inline(always)]
    fn eval_blur3_v(&self, b: usize, p: usize, delta0: usize, channels: usize) -> E {
        let c2 = 2 * channels;
        if b == 0 {
            let j0 = p + delta0;
            return self
                .eval_v_point(j0)
                .add(self.eval_v_point(j0 + channels))
                .add(self.eval_v_point(j0 + c2));
        }
        let block_len = 1usize << b;
        let mask_b = block_len - 1;
        let r0 = delta0 & mask_b;
        if c2 < block_len && r0 < block_len - c2 {
            // All three horizontal taps share the same high index `q0` and carry index `q0 + 1`.
            let q0 = p + (delta0 >> b);
            let a_base = block_len + r0;
            let (a0_0, a1_0) = self.a_tab[a_base];
            let (a0_1, a1_1) = self.a_tab[a_base + channels];
            let (a0_2, a1_2) = self.a_tab[a_base + c2];
            let sum_a0 = a0_0.add(a0_1).add(a0_2);
            let sum_a1 = a1_0.add(a1_1).add(a1_2);
            self.eval_v_pair(b, q0, sum_a0, sum_a1, true)
        } else {
            let mut acc = E::ZERO;
            for dx in 0..3 {
                let d = delta0 + dx * channels;
                let r = d & mask_b;
                let q = p + (d >> b);
                let (a0, a1) = self.a_tab[block_len + r];
                acc = acc.add(self.eval_v_pair(b, q, a0, a1, r != 0));
            }
            acc
        }
    }

    /// Evaluate the single-tap shifted sum
    /// `sum_{u=0..2^b} eq(rho_eff[..b], u) * eq(sig_eff, p*2^b + u + delta)`.
    #[inline(always)]
    fn eval_shifted_v(&self, b: usize, p: usize, delta: usize) -> E {
        if b == 0 {
            return self.eval_v_point(p + delta);
        }
        let block_len = 1usize << b;
        let r = delta & (block_len - 1);
        let q = p + (delta >> b);
        let (a0, a1) = self.a_tab[block_len + r];
        self.eval_v_pair(b, q, a0, a1, r != 0)
    }
}

/// Evaluate `sum_{k=0}^{count - 1} eq(rho_eff, k) * eq(sig_eff, k + delta)` in `O(ell)` field
/// operations via a 2-state binary carry DP (`ell = max(rho_eff.len(), sig_eff.len())`).
fn eval_shifted_prefix_ext<E: ExtField>(
    rho_eff: &[E],
    sig_eff: &[E],
    delta: usize,
    count: usize,
) -> E {
    if count == 0 {
        return E::ZERO;
    }
    let ell_w = rho_eff.len();
    let ell_v = sig_eff.len();
    let ell = ell_w.max(ell_v);
    let mut w00 = Vec::with_capacity(ell);
    let mut w01 = Vec::with_capacity(ell);
    let mut w10 = Vec::with_capacity(ell);
    let mut w11 = Vec::with_capacity(ell);
    let mut w_diag = Vec::with_capacity(ell);
    for b in 0..ell {
        let (fw0, fw1) =
            if b < ell_w { (E::ONE.sub(rho_eff[b]), rho_eff[b]) } else { (E::ONE, E::ZERO) };
        let (fv0, fv1) =
            if b < ell_v { (E::ONE.sub(sig_eff[b]), sig_eff[b]) } else { (E::ONE, E::ZERO) };
        let p00 = fw0.mul(fv0);
        let p01 = fw0.mul(fv1);
        let p10 = fw1.mul(fv0);
        let p11 = fw1.mul(fv1);
        w00.push(p00);
        w01.push(p01);
        w10.push(p10);
        w11.push(p11);
        w_diag.push(p00.add(p11));
    }

    let mut a0 = vec![E::ZERO; ell + 1];
    let mut a1 = vec![E::ZERO; ell + 1];
    a0[0] = E::ONE;
    a1[0] = E::ZERO;
    for b in 0..ell {
        let c0 = a0[b];
        let c1 = a1[b];
        if ((delta >> b) & 1) == 0 {
            a0[b + 1] = c0.mul(w_diag[b]).add(c1.mul(w01[b]));
            a1[b + 1] = c1.mul(w10[b]);
        } else {
            a0[b + 1] = c0.mul(w01[b]);
            a1[b + 1] = c0.mul(w10[b]).add(c1.mul(w_diag[b]));
        }
    }

    if count == (1usize << ell) {
        return a0[ell];
    }
    let mut p0 = E::ONE;
    let mut p1 = E::ZERO;
    let mut acc = E::ZERO;
    for b in (0..ell).rev() {
        let db = (delta >> b) & 1;
        if ((count >> b) & 1) == 1 {
            let (up0, up1) = if db == 0 {
                (p0.mul(w00[b]), p0.mul(w01[b]))
            } else {
                (p0.mul(w01[b]), p1.mul(w00[b]))
            };
            acc = acc.add(up0.mul(a0[b])).add(up1.mul(a1[b]));
            let (np0, np1) = if db == 0 {
                (p0.mul(w11[b]), p1.mul(w10[b]))
            } else {
                (p1.mul(w10[b]), p1.mul(w11[b]))
            };
            p0 = np0;
            p1 = np1;
        } else {
            let (np0, np1) = if db == 0 {
                (p0.mul(w00[b]), p0.mul(w01[b]))
            } else {
                (p0.mul(w01[b]), p1.mul(w00[b]))
            };
            p0 = np0;
            p1 = np1;
        }
    }
    acc
}

/// Storage word of a remainder vector (see [`EditDesc::apply_with_threads_as`]).
pub trait RemWord: Copy + Default + Send + Sync + 'static {
    /// Largest storable remainder.
    const MAX: u64;
    /// Narrow a remainder known to be at most [`Self::MAX`].
    fn from_u64(x: u64) -> Self;
    /// Widen to `u64`.
    fn to_u64(self) -> u64;
}

macro_rules! rem_word {
    ($($t:ty),*) => {$(
        impl RemWord for $t {
            const MAX: u64 = <$t>::MAX as u64;
            #[inline(always)]
            fn from_u64(x: u64) -> Self {
                debug_assert!(x <= <Self as RemWord>::MAX);
                x as $t
            }
            #[inline(always)]
            fn to_u64(self) -> u64 {
                self as u64
            }
        }
    )*};
}
rem_word!(u8, u32, u64);

impl EditDesc {
    /// Construct a box-downscale descriptor for `factor in {2, 4, 8}`.
    /// Uses [`EditDesc::Downscale2x`] for `factor == 2` and [`EditDesc::Downscale`] otherwise.
    #[inline]
    pub const fn downscale(w_in: usize, h_in: usize, channels: usize, factor: usize) -> Self {
        if factor == 2 {
            EditDesc::Downscale2x { w_in, h_in, channels }
        } else {
            EditDesc::Downscale { w_in, h_in, channels, factor }
        }
    }

    /// Whether `self` is a tone-curve edit.
    #[inline]
    pub fn is_tone(&self) -> bool {
        matches!(self, EditDesc::Tone { .. })
    }

    /// Integer encoding of a tone edit's curve (`None` for other edits and for curves without
    /// an encoding).
    pub fn tone_enc(&self) -> Option<Arc<ToneEnc>> {
        match self {
            EditDesc::Tone { curve, .. } => tone_encoding(curve),
            _ => None,
        }
    }

    /// Public offset MLE `a~(rho_w) = sum_{k < m_w} a_{w_k} eq(rho_w, k)` of a tone statement
    /// (`E::ZERO` for every other edit, whose offset is [`Self::eval_redact_offset_ext`]).
    pub fn eval_tone_offset_ext<E: ExtField>(&self, w_pub: &[u8], rho_w: &[E], threads: usize) -> E {
        match self.tone_enc() {
            Some(enc) => crate::tone::eval_tone_offset_ext(&enc, w_pub, rho_w, threads),
            None => E::ZERO,
        }
    }

    /// Construct a default-black (`color = 0`) rectangular redaction descriptor.
    #[inline]
    pub const fn redact_black(
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
    ) -> Self {
        EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, color: DEFAULT_REDACT_COLOR }
    }

    /// Construct a default-black (`color = 0`) composed crop-then-redact descriptor.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn crop_redact_black(
        w_in: usize,
        h_in: usize,
        channels: usize,
        crop_x0: usize,
        crop_y0: usize,
        cw: usize,
        ch: usize,
        box_x0: usize,
        box_y0: usize,
        rw: usize,
        rh: usize,
    ) -> Self {
        EditDesc::CropRedact {
            w_in,
            h_in,
            channels,
            crop_x0,
            crop_y0,
            cw,
            ch,
            box_x0,
            box_y0,
            rw,
            rh,
            color: DEFAULT_REDACT_COLOR,
        }
    }

    /// Construct a mid-grey (`color = 128`) rectangular redaction descriptor.
    #[inline]
    pub const fn redact_mid_grey(
        w_in: usize,
        h_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        rw: usize,
        rh: usize,
    ) -> Self {
        EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, color: REDACT_COLOR_MID_GREY }
    }

    /// Construct a mid-grey (`color = 128`) composed crop-then-redact descriptor.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn crop_redact_mid_grey(
        w_in: usize,
        h_in: usize,
        channels: usize,
        crop_x0: usize,
        crop_y0: usize,
        cw: usize,
        ch: usize,
        box_x0: usize,
        box_y0: usize,
        rw: usize,
        rh: usize,
    ) -> Self {
        EditDesc::CropRedact {
            w_in,
            h_in,
            channels,
            crop_x0,
            crop_y0,
            cw,
            ch,
            box_x0,
            box_y0,
            rw,
            rh,
            color: REDACT_COLOR_MID_GREY,
        }
    }

    /// Evaluate the multilinear public affine offset `c~(rho_w) = sum_{k=0}^{m_w - 1} eq(rho_w, k) * c_k`
    /// over `E`.
    ///
    /// Returns `E::ZERO` for `Crop`, `Grayscale`, `BoxBlur`, `Resize`, `Downscale2x`, and black
    /// (`color == 0`) `Redact` / `CropRedact`. For non-black `Redact` or `CropRedact`, evaluates
    /// `color * sum_{k in B} eq(rho_w, k)` in `O(rh * rho_w.len())` field operations via
    /// `eval_mle_ones_ext`.
    pub fn eval_redact_offset_ext<E: ExtField>(&self, rho_w: &[E]) -> E {
        let (row_w, channels, x0, y0, rw, rh, color) = match *self {
            EditDesc::Redact { w_in, channels, x0, y0, rw, rh, color, .. } => {
                (w_in, channels, x0, y0, rw, rh, color)
            }
            EditDesc::CropRedact { cw, channels, box_x0, box_y0, rw, rh, color, .. } => {
                (cw, channels, box_x0, box_y0, rw, rh, color)
            }
            _ => return E::ZERO,
        };
        if color == 0 {
            return E::ZERO;
        }
        assert!(self.is_valid(), "invalid redact descriptor");
        let box_ones = if rw == row_w {
            let row_bytes = row_w * channels;
            let start = y0 * row_bytes;
            let end = (y0 + rh) * row_bytes;
            eval_mle_ones_ext(end, rho_w).sub(eval_mle_ones_ext(start, rho_w))
        } else {
            let box_row_bytes = rw * channels;
            let mut acc = E::ZERO;
            for dy in 0..rh {
                let start = ((y0 + dy) * row_w + x0) * channels;
                let seg = eval_mle_ones_ext(start + box_row_bytes, rho_w)
                    .sub(eval_mle_ones_ext(start, rho_w));
                acc = acc.add(seg);
            }
            acc
        };
        box_ones.mul_f(F(color as u64))
    }

    /// Positive integer divisor `D >= 1`.
    pub fn divisor(&self) -> u64 {
        match *self {
            EditDesc::Crop { .. }
            | EditDesc::Redact { .. }
            | EditDesc::CropRedact { .. }
            | EditDesc::CropRotate { .. } => 1,
            EditDesc::Grayscale { .. } | EditDesc::CropGrayscale { .. } => 100,
            EditDesc::BoxBlur { .. } | EditDesc::CropBoxBlur { .. } => 9,
            EditDesc::Resize { w_out, h_out, .. } | EditDesc::CropResize { w_out, h_out, .. } => {
                ((w_out.saturating_sub(1)) as u64).saturating_mul((h_out.saturating_sub(1)) as u64)
            }
            EditDesc::Downscale2x { .. } => 4,
            EditDesc::Downscale { factor, .. } | EditDesc::CropDownscale { factor, .. } => {
                (factor as u64).saturating_mul(factor as u64)
            }
            EditDesc::Tone { .. } => self.tone_enc().map_or(0, |e| e.r as u64),
        }
    }

    /// Rounding shift `S_shift = floor(D / 2)`.
    #[inline]
    pub fn shift(&self) -> u64 {
        self.divisor() / 2
    }

    /// Input image geometry `(w_in, h_in, channels_in)`.
    pub fn input_dims(&self) -> (usize, usize, usize) {
        match *self {
            EditDesc::Crop { w_in, h_in, channels, .. }
            | EditDesc::BoxBlur { w_in, h_in, channels }
            | EditDesc::Resize { w_in, h_in, channels, .. }
            | EditDesc::Redact { w_in, h_in, channels, .. }
            | EditDesc::CropRedact { w_in, h_in, channels, .. }
            | EditDesc::Downscale2x { w_in, h_in, channels }
            | EditDesc::CropRotate { w_in, h_in, channels, .. }
            | EditDesc::Downscale { w_in, h_in, channels, .. }
            | EditDesc::CropBoxBlur { w_in, h_in, channels, .. }
            | EditDesc::CropResize { w_in, h_in, channels, .. }
            | EditDesc::CropDownscale { w_in, h_in, channels, .. }
            | EditDesc::Tone { w_in, h_in, channels, .. } => (w_in, h_in, channels),
            EditDesc::Grayscale { w_in, h_in } | EditDesc::CropGrayscale { w_in, h_in, .. } => {
                (w_in, h_in, 3)
            }
        }
    }

    /// Output image geometry `(w_out, h_out, channels_out)`.
    pub fn output_dims(&self) -> (usize, usize, usize) {
        match *self {
            EditDesc::Crop { cw, ch, channels, .. }
            | EditDesc::CropRedact { cw, ch, channels, .. }
            | EditDesc::Tone { cw, ch, channels, .. } => (cw, ch, channels),
            EditDesc::Grayscale { w_in, h_in } => (w_in, h_in, 1),
            EditDesc::BoxBlur { w_in, h_in, channels } => {
                (w_in.saturating_sub(2), h_in.saturating_sub(2), channels)
            }
            EditDesc::Resize { w_out, h_out, channels, .. } => (w_out, h_out, channels),
            EditDesc::Redact { w_in, h_in, channels, .. } => (w_in, h_in, channels),
            EditDesc::Downscale2x { w_in, h_in, channels } => (w_in / 2, h_in / 2, channels),
            EditDesc::CropRotate { cw, ch, channels, rot, .. } => match rot {
                90 | 270 => (ch, cw, channels),
                180 => (cw, ch, channels),
                _ => (0, 0, 0),
            },
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                if matches!(factor, 4 | 8) {
                    (w_in / factor, h_in / factor, channels)
                } else {
                    (0, 0, 0)
                }
            }
            EditDesc::CropGrayscale { cw, ch, .. } => (cw, ch, 1),
            EditDesc::CropBoxBlur { cw, ch, channels, .. } => {
                (cw.saturating_sub(2), ch.saturating_sub(2), channels)
            }
            EditDesc::CropResize { w_out, h_out, channels, .. } => (w_out, h_out, channels),
            EditDesc::CropDownscale { cw, ch, channels, factor, .. } => {
                if matches!(factor, 2 | 4 | 8) {
                    (cw / factor, ch / factor, channels)
                } else {
                    (0, 0, 0)
                }
            }
        }
    }

    /// Checked total input byte length `N_v = w_in * h_in * channels_in`.
    pub fn input_len(&self) -> Option<usize> {
        let (w, h, c) = self.input_dims();
        w.checked_mul(h)?.checked_mul(c)
    }

    /// Checked total output byte length `m_w = w_out * h_out * channels_out`.
    pub fn output_len(&self) -> Option<usize> {
        let (w, h, c) = self.output_dims();
        w.checked_mul(h)?.checked_mul(c)
    }

    /// Validate geometry, non-overflowing sizes, and the exact no-wraparound integer lifting bound
    /// `max(255 * D + S_shift, 256 * D - 1 - S_shift) < P / 2`.
    pub fn is_valid(&self) -> bool {
        let geom_ok = match *self {
            EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch }
            | EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, .. } => {
                w_in >= 1
                    && h_in >= 1
                    && channels >= 1
                    && cw >= 1
                    && ch >= 1
                    && x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(ch).is_some_and(|end| end <= h_in)
            }
            EditDesc::Grayscale { w_in, h_in } => w_in >= 1 && h_in >= 1,
            EditDesc::BoxBlur { w_in, h_in, channels } => w_in >= 3 && h_in >= 3 && channels >= 1,
            EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
                if w_in < 1 || h_in < 1 || channels < 1 || w_out < 2 || h_out < 2 {
                    false
                } else {
                    let dx = (w_out - 1) as u128;
                    let dy = (h_out - 1) as u128;
                    dx.checked_mul(dy).is_some_and(|d| d <= u64::MAX as u128)
                }
            }
            EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, .. } => {
                w_in >= 1
                    && h_in >= 1
                    && channels >= 1
                    && rw >= 1
                    && rh >= 1
                    && x0.checked_add(rw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(rh).is_some_and(|end| end <= h_in)
            }
            EditDesc::CropRedact {
                w_in,
                h_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                ..
            } => {
                w_in >= 1
                    && h_in >= 1
                    && channels >= 1
                    && cw >= 1
                    && ch >= 1
                    && rw >= 1
                    && rh >= 1
                    && crop_x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && crop_y0.checked_add(ch).is_some_and(|end| end <= h_in)
                    && box_x0.checked_add(rw).is_some_and(|end| end <= cw)
                    && box_y0.checked_add(rh).is_some_and(|end| end <= ch)
            }
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                w_in >= 2 && h_in >= 2 && (w_in & 1) == 0 && (h_in & 1) == 0 && channels >= 1
            }
            EditDesc::CropRotate { w_in, h_in, channels, x0, y0, cw, ch, rot } => {
                w_in >= 1
                    && h_in >= 1
                    && channels >= 1
                    && cw >= 1
                    && ch >= 1
                    && x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(ch).is_some_and(|end| end <= h_in)
                    && matches!(rot, 90 | 180 | 270)
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                matches!(factor, 4 | 8)
                    && channels >= 1
                    && w_in >= factor
                    && h_in >= factor
                    && (w_in % factor) == 0
                    && (h_in % factor) == 0
            }
            EditDesc::CropGrayscale { w_in, h_in, x0, y0, cw, ch } => {
                w_in >= 1
                    && h_in >= 1
                    && cw >= 1
                    && ch >= 1
                    && x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(ch).is_some_and(|end| end <= h_in)
            }
            EditDesc::CropBoxBlur { w_in, h_in, channels, x0, y0, cw, ch } => {
                w_in >= 3
                    && h_in >= 3
                    && channels >= 1
                    && cw >= 3
                    && ch >= 3
                    && x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(ch).is_some_and(|end| end <= h_in)
            }
            EditDesc::CropResize { w_in, h_in, channels, x0, y0, cw, ch, w_out, h_out } => {
                if w_in < 1
                    || h_in < 1
                    || channels < 1
                    || cw < 1
                    || ch < 1
                    || w_out < 2
                    || h_out < 2
                    || !x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    || !y0.checked_add(ch).is_some_and(|end| end <= h_in)
                {
                    false
                } else {
                    let dx = (w_out - 1) as u128;
                    let dy = (h_out - 1) as u128;
                    dx.checked_mul(dy).is_some_and(|d| d <= u64::MAX as u128)
                }
            }
            EditDesc::CropDownscale { w_in, h_in, channels, x0, y0, cw, ch, factor } => {
                matches!(factor, 2 | 4 | 8)
                    && w_in >= 1
                    && h_in >= 1
                    && channels >= 1
                    && cw >= factor
                    && ch >= factor
                    && (cw % factor) == 0
                    && (ch % factor) == 0
                    && x0.checked_add(cw).is_some_and(|end| end <= w_in)
                    && y0.checked_add(ch).is_some_and(|end| end <= h_in)
            }
        };
        if !geom_ok || self.input_len().is_none() || self.output_len().is_none() {
            return false;
        }
        if self.is_tone() {
            // The tone row has its own exact residual bound (`< 2^17`), far below `P / 2`.
            return self.tone_enc().is_some_and(|e| e.max_abs_residual() < (P / 2) as u128);
        }
        let d = self.divisor();
        d >= 1 && max_abs_residual(d, self.shift()) < (P / 2) as u128
    }

    /// Validate descriptor geometry, exact integer no-wrap bound, output pixel length, and (for
    /// `Redact` / `CropRedact`) that every public pixel inside the redaction box equals the public
    /// constant `color`.
    ///
    /// Note that `w_pixels: &[u8]` structurally guarantees every output value lies in `[0, 255]`.
    pub fn validate_no_wrap(&self, w_pixels: &[u8]) -> bool {
        if !self.is_valid() {
            return false;
        }
        let Some(m_w) = self.output_len() else {
            return false;
        };
        if w_pixels.len() != m_w {
            return false;
        }
        match *self {
            EditDesc::Redact { w_in, channels, x0, y0, rw, rh, color, .. } => {
                let row_bytes = rw * channels;
                for dy in 0..rh {
                    let start = ((y0 + dy) * w_in + x0) * channels;
                    if w_pixels[start..start + row_bytes].iter().any(|&b| b != color) {
                        return false;
                    }
                }
            }
            EditDesc::CropRedact { cw, channels, box_x0, box_y0, rw, rh, color, .. } => {
                let row_bytes = rw * channels;
                for dy in 0..rh {
                    let start = ((box_y0 + dy) * cw + box_x0) * channels;
                    if w_pixels[start..start + row_bytes].iter().any(|&b| b != color) {
                        return false;
                    }
                }
            }
            EditDesc::Tone { .. } => {
                // Output values outside the image of the curve have no encoding: rejecting them
                // here is what makes the derived row sound (no default `(mu, a)` exists).
                let Some(enc) = self.tone_enc() else {
                    return false;
                };
                if w_pixels.iter().any(|&b| !enc.in_image[b as usize]) {
                    return false;
                }
            }
            _ => {}
        }
        true
    }

    /// Compute the exact output pixels `w in [0, 255]^{m_w}` and shifted remainders
    /// `rem in [0, D)^{m_w}` satisfying `D * w_k + rem_k - shift = (T * v)_k` over `Z`.
    pub fn apply(&self, v: &[u8]) -> (Vec<u8>, Vec<u64>) {
        assert!(self.is_valid(), "invalid edit descriptor or no-wrap violation");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        assert_eq!(v.len(), n_v, "input image byte length does not match descriptor");
        let d = self.divisor();
        let shift = self.shift();
        assert!(
            max_abs_residual(d, shift) < (P / 2) as u128,
            "descriptor violates integer no-wrap bound"
        );

        let mut w_out_vec = Vec::with_capacity(m_w);
        let mut rem_vec = Vec::with_capacity(m_w);

        match *self {
            EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } => {
                let row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((y0 + dy) * w_in + x0) * channels;
                    w_out_vec.extend_from_slice(&v[src..src + row_bytes]);
                }
                rem_vec.resize(m_w, 0);
            }
            EditDesc::Grayscale { .. } => {
                for k in 0..m_w {
                    let n = 30u64 * (v[3 * k] as u64)
                        + 59u64 * (v[3 * k + 1] as u64)
                        + 11u64 * (v[3 * k + 2] as u64);
                    let wk = (n + 50) / 100;
                    let rem = (n + 50) - 100 * wk;
                    debug_assert!(wk <= 255 && rem < 100);
                    w_out_vec.push(wk as u8);
                    rem_vec.push(rem);
                }
            }
            EditDesc::BoxBlur { w_in, h_in, channels } => {
                let w_out = w_in - 2;
                let h_out = h_in - 2;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let mut sum = 0u64;
                            for dy in 0..3 {
                                let row_base = (yo + dy) * w_in;
                                for dx in 0..3 {
                                    sum += v[(row_base + xo + dx) * channels + c] as u64;
                                }
                            }
                            let wk = (sum + 4) / 9;
                            let rem = (sum + 4) - 9 * wk;
                            debug_assert!(wk <= 255 && rem < 9);
                            w_out_vec.push(wk as u8);
                            rem_vec.push(rem);
                        }
                    }
                }
            }
            EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                for yp in 0..h_out {
                    let ny = (yp as u64) * ((h_in - 1) as u64);
                    let y0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let y1 = (y0 + 1).min(h_in - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    for xp in 0..w_out {
                        let nx = (xp as u64) * ((w_in - 1) as u64);
                        let x0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let x1 = (x0 + 1).min(w_in - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let w00 = wx0 * wy0;
                        let w10 = wx1 * wy0;
                        let w01 = wx0 * wy1;
                        let w11 = wx1 * wy1;
                        let base00 = (y0 * w_in + x0) * channels;
                        let base10 = (y0 * w_in + x1) * channels;
                        let base01 = (y1 * w_in + x0) * channels;
                        let base11 = (y1 * w_in + x1) * channels;
                        for c in 0..channels {
                            let n = w00 * (v[base00 + c] as u64)
                                + w10 * (v[base10 + c] as u64)
                                + w01 * (v[base01 + c] as u64)
                                + w11 * (v[base11 + c] as u64);
                            let wk = (n + shift) / d;
                            let rem = (n + shift) - d * wk;
                            debug_assert!(wk <= 255 && rem < d);
                            w_out_vec.push(wk as u8);
                            rem_vec.push(rem);
                        }
                    }
                }
            }
            EditDesc::Redact { w_in, channels, x0, y0, rw, rh, color, .. } => {
                w_out_vec.extend_from_slice(v);
                let row_bytes = rw * channels;
                for dy in 0..rh {
                    let dst = ((y0 + dy) * w_in + x0) * channels;
                    w_out_vec[dst..dst + row_bytes].fill(color);
                }
                rem_vec.resize(m_w, 0);
            }
            EditDesc::CropRedact {
                w_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
                ..
            } => {
                let crop_row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    w_out_vec.extend_from_slice(&v[src..src + crop_row_bytes]);
                }
                let box_row_bytes = rw * channels;
                for dy in 0..rh {
                    let dst = ((box_y0 + dy) * cw + box_x0) * channels;
                    w_out_vec[dst..dst + box_row_bytes].fill(color);
                }
                rem_vec.resize(m_w, 0);
            }
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                let w_out = w_in / 2;
                let h_out = h_in / 2;
                let row_in = w_in * channels;
                for yo in 0..h_out {
                    let r0 = (2 * yo) * row_in;
                    let r1 = (2 * yo + 1) * row_in;
                    for xo in 0..w_out {
                        let x0 = (2 * xo) * channels;
                        let x1 = x0 + channels;
                        for c in 0..channels {
                            let sum = (v[r0 + x0 + c] as u64)
                                + (v[r0 + x1 + c] as u64)
                                + (v[r1 + x0 + c] as u64)
                                + (v[r1 + x1 + c] as u64);
                            let wk = (sum + 2) >> 2;
                            let rem = (sum + 2) & 3;
                            debug_assert!(wk <= 255 && rem < 4);
                            w_out_vec.push(wk as u8);
                            rem_vec.push(rem);
                        }
                    }
                }
            }
            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                let (w_out, h_out) = match rot {
                    90 | 270 => (ch, cw),
                    180 => (cw, ch),
                    _ => unreachable!("validated rot"),
                };
                for yp in 0..h_out {
                    for xp in 0..w_out {
                        let (cx, cy) = match rot {
                            90 => (yp, ch - 1 - xp),
                            180 => (cw - 1 - xp, ch - 1 - yp),
                            270 => (cw - 1 - yp, xp),
                            _ => unreachable!("validated rot"),
                        };
                        let src = ((y0 + cy) * w_in + (x0 + cx)) * channels;
                        w_out_vec.extend_from_slice(&v[src..src + channels]);
                    }
                }
                rem_vec.resize(m_w, 0);
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                apply_downscale_window(
                    v,
                    w_in,
                    channels,
                    0,
                    0,
                    w_in,
                    h_in,
                    factor,
                    &mut w_out_vec,
                    &mut rem_vec,
                );
            }
            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                for dy in 0..ch {
                    let row_base = ((y0 + dy) * w_in + x0) * 3;
                    for cx in 0..cw {
                        let base = row_base + 3 * cx;
                        let n = 30u64 * (v[base] as u64)
                            + 59u64 * (v[base + 1] as u64)
                            + 11u64 * (v[base + 2] as u64);
                        let wk = (n + 50) / 100;
                        let rem = (n + 50) - 100 * wk;
                        debug_assert!(wk <= 255 && rem < 100);
                        w_out_vec.push(wk as u8);
                        rem_vec.push(rem);
                    }
                }
            }
            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                let w_out = cw - 2;
                let h_out = ch - 2;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let mut sum = 0u64;
                            for dy in 0..3 {
                                let row_base = (y0 + yo + dy) * w_in;
                                for dx in 0..3 {
                                    sum += v[(row_base + x0 + xo + dx) * channels + c] as u64;
                                }
                            }
                            let wk = (sum + 4) / 9;
                            let rem = (sum + 4) - 9 * wk;
                            debug_assert!(wk <= 255 && rem < 9);
                            w_out_vec.push(wk as u8);
                            rem_vec.push(rem);
                        }
                    }
                }
            }
            EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                for yp in 0..h_out {
                    let ny = (yp as u64) * ((ch - 1) as u64);
                    let sy0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let sy1 = (sy0 + 1).min(ch - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    let iy0 = y0 + sy0;
                    let iy1 = y0 + sy1;
                    for xp in 0..w_out {
                        let nx = (xp as u64) * ((cw - 1) as u64);
                        let sx0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let sx1 = (sx0 + 1).min(cw - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let ix0 = x0 + sx0;
                        let ix1 = x0 + sx1;
                        let w00 = wx0 * wy0;
                        let w10 = wx1 * wy0;
                        let w01 = wx0 * wy1;
                        let w11 = wx1 * wy1;
                        let base00 = (iy0 * w_in + ix0) * channels;
                        let base10 = (iy0 * w_in + ix1) * channels;
                        let base01 = (iy1 * w_in + ix0) * channels;
                        let base11 = (iy1 * w_in + ix1) * channels;
                        for c in 0..channels {
                            let n = w00 * (v[base00 + c] as u64)
                                + w10 * (v[base10 + c] as u64)
                                + w01 * (v[base01 + c] as u64)
                                + w11 * (v[base11 + c] as u64);
                            let wk = (n + shift) / d;
                            let rem = (n + shift) - d * wk;
                            debug_assert!(wk <= 255 && rem < d);
                            w_out_vec.push(wk as u8);
                            rem_vec.push(rem);
                        }
                    }
                }
            }
            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                apply_downscale_window(
                    v,
                    w_in,
                    channels,
                    x0,
                    y0,
                    cw,
                    ch,
                    factor,
                    &mut w_out_vec,
                    &mut rem_vec,
                );
            }
            EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } => {
                let enc = self.tone_enc().expect("valid tone descriptor");
                let row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((y0 + dy) * w_in + x0) * channels;
                    for &px in &v[src..src + row_bytes] {
                        w_out_vec.push(enc.lut[px as usize]);
                        rem_vec.push(enc.rem_of(px) as u64);
                    }
                }
            }
        }

        (w_out_vec, rem_vec)
    }

    /// Parallel version of `apply` using up to `threads` worker threads, producing bit-for-bit
    /// identical `(w, rem)` without intermediate `u64`/`i64` scratch buffers.
    pub fn apply_with_threads(&self, v: &[u8], threads: usize) -> (Vec<u8>, Vec<u64>) {
        self.apply_with_threads_as::<u64>(v, threads)
    }

    /// [`Self::apply_with_threads`] with the remainders stored as `R` (`u8`, `u32` or `u64`),
    /// which must hold `divisor() - 1`; narrower words cut the memory traffic of the remainder
    /// vector. The values are identical.
    ///
    /// # Panics
    /// If `divisor() - 1` does not fit in `R`, or as [`Self::apply_with_threads`].
    pub fn apply_with_threads_as<R: RemWord>(&self, v: &[u8], threads: usize) -> (Vec<u8>, Vec<R>) {
        assert!(
            self.divisor() - 1 <= R::MAX,
            "remainder word too narrow for the divisor"
        );
        assert!(self.is_valid(), "invalid edit descriptor or no-wrap violation");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        assert_eq!(v.len(), n_v, "input image byte length does not match descriptor");
        let d = self.divisor();
        let shift = self.shift();
        assert!(
            max_abs_residual(d, shift) < (P / 2) as u128,
            "descriptor violates integer no-wrap bound"
        );

        let threads = threads.max(1);
        let mut w_out_vec = vec![0u8; m_w];
        let mut rem_vec = vec![R::default(); m_w];

        match *self {
            EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } => {
                let row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((y0 + dy) * w_in + x0) * channels;
                    let dst = dy * row_bytes;
                    w_out_vec[dst..dst + row_bytes].copy_from_slice(&v[src..src + row_bytes]);
                }
            }
            EditDesc::Grayscale { .. } => {
                let workers = threads.min((m_w / 4096).max(1));
                let run_chunk = |k_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    for off in 0..w_sl.len() {
                        let base = 3 * (k_lo + off);
                        let n = 30u64 * (v[base] as u64)
                            + 59u64 * (v[base + 1] as u64)
                            + 11u64 * (v[base + 2] as u64);
                        let wk = (n + 50) / 100;
                        let rem = (n + 50) - 100 * wk;
                        w_sl[off] = wk as u8;
                        r_sl[off] = R::from_u64(rem);
                    }
                };
                if workers <= 1 {
                    run_chunk(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let chunk = m_w.div_ceil(workers);
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_chunk(idx * chunk, w_sl, r_sl);
                    });
                }
            }
            EditDesc::BoxBlur { w_in, h_in, channels } => {
                let w_out = w_in - 2;
                let h_out = h_in - 2;
                let row_in = w_in * channels;
                let row_out = w_out * channels;
                let c2 = 2 * channels;
                let workers = threads.min(h_out.max(1));
                let run_rows = |yo_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yo = yo_lo + off;
                        let r0 = &v[yo * row_in..(yo + 1) * row_in];
                        let r1 = &v[(yo + 1) * row_in..(yo + 2) * row_in];
                        let r2 = &v[(yo + 2) * row_in..(yo + 3) * row_in];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for xb in 0..row_out {
                            let sum = (r0[xb] as u64)
                                + (r0[xb + channels] as u64)
                                + (r0[xb + c2] as u64)
                                + (r1[xb] as u64)
                                + (r1[xb + channels] as u64)
                                + (r1[xb + c2] as u64)
                                + (r2[xb] as u64)
                                + (r2[xb + channels] as u64)
                                + (r2[xb + c2] as u64);
                            let wk = (sum + 4) / 9;
                            let rem = (sum + 4) - 9 * wk;
                            w_row[xb] = wk as u8;
                            r_row[xb] = R::from_u64(rem);
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                let row_in = w_in * channels;
                let row_out = w_out * channels;
                let x_tab: Vec<(usize, usize, u64, u64)> = (0..w_out)
                    .map(|xp| {
                        let nx = (xp as u64) * ((w_in - 1) as u64);
                        let x0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let x1 = (x0 + 1).min(w_in - 1);
                        (x0 * channels, x1 * channels, dx - ax, ax)
                    })
                    .collect();
                let x_ref = x_tab.as_slice();
                let workers = threads.min(h_out.max(1));
                let run_rows = |yp_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yp = yp_lo + off;
                        let ny = (yp as u64) * ((h_in - 1) as u64);
                        let y0 = (ny / dy) as usize;
                        let ay = ny % dy;
                        let y1 = (y0 + 1).min(h_in - 1);
                        let wy0 = dy - ay;
                        let wy1 = ay;
                        let r0 = &v[y0 * row_in..(y0 + 1) * row_in];
                        let r1 = &v[y1 * row_in..(y1 + 1) * row_in];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for (xp, &(x0c, x1c, wx0, wx1)) in x_ref.iter().enumerate() {
                            let w00 = wx0 * wy0;
                            let w10 = wx1 * wy0;
                            let w01 = wx0 * wy1;
                            let w11 = wx1 * wy1;
                            let dst = xp * channels;
                            for c in 0..channels {
                                let n = w00 * (r0[x0c + c] as u64)
                                    + w10 * (r0[x1c + c] as u64)
                                    + w01 * (r1[x0c + c] as u64)
                                    + w11 * (r1[x1c + c] as u64);
                                let wk = (n + shift) / d;
                                let rem = (n + shift) - d * wk;
                                w_row[dst + c] = wk as u8;
                                r_row[dst + c] = R::from_u64(rem);
                            }
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::Redact { w_in, channels, x0, y0, rw, rh, color, .. } => {
                w_out_vec.copy_from_slice(v);
                let row_bytes = rw * channels;
                for dy in 0..rh {
                    let dst = ((y0 + dy) * w_in + x0) * channels;
                    w_out_vec[dst..dst + row_bytes].fill(color);
                }
            }
            EditDesc::CropRedact {
                w_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
                ..
            } => {
                let crop_row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    let dst = dy * crop_row_bytes;
                    w_out_vec[dst..dst + crop_row_bytes]
                        .copy_from_slice(&v[src..src + crop_row_bytes]);
                }
                let box_row_bytes = rw * channels;
                for dy in 0..rh {
                    let dst = ((box_y0 + dy) * cw + box_x0) * channels;
                    w_out_vec[dst..dst + box_row_bytes].fill(color);
                }
            }
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                let w_out = w_in / 2;
                let h_out = h_in / 2;
                let row_in = w_in * channels;
                let row_out = w_out * channels;
                let workers = threads.min(h_out.max(1));
                let run_rows = |yo_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yo = yo_lo + off;
                        let r0 = &v[(2 * yo) * row_in..(2 * yo + 1) * row_in];
                        let r1 = &v[(2 * yo + 1) * row_in..(2 * yo + 2) * row_in];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for xo in 0..w_out {
                            let x0 = (2 * xo) * channels;
                            let x1 = x0 + channels;
                            let dst = xo * channels;
                            for c in 0..channels {
                                let sum = (r0[x0 + c] as u64)
                                    + (r0[x1 + c] as u64)
                                    + (r1[x0 + c] as u64)
                                    + (r1[x1 + c] as u64);
                                let wk = (sum + 2) >> 2;
                                let rem = (sum + 2) & 3;
                                w_row[dst + c] = wk as u8;
                                r_row[dst + c] = R::from_u64(rem);
                            }
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                let (w_out, h_out) = match rot {
                    90 | 270 => (ch, cw),
                    180 => (cw, ch),
                    _ => unreachable!("validated rot"),
                };
                let row_out = w_out * channels;
                let workers = threads.min(h_out.max(1));
                let run_rows = |yp_lo: usize, w_sl: &mut [u8]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yp = yp_lo + off;
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        for xp in 0..w_out {
                            let (cx, cy) = match rot {
                                90 => (yp, ch - 1 - xp),
                                180 => (cw - 1 - xp, ch - 1 - yp),
                                270 => (cw - 1 - yp, xp),
                                _ => unreachable!("validated rot"),
                            };
                            let src = ((y0 + cy) * w_in + (x0 + cx)) * channels;
                            let dst = xp * channels;
                            w_row[dst..dst + channels].copy_from_slice(&v[src..src + channels]);
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<&mut [u8]> = w_out_vec.chunks_mut(chunk).collect();
                    crate::pool::par_for_each(workers, items, |idx, w_sl| {
                        run_rows(idx * rows_per, w_sl);
                    });
                }
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                apply_downscale_window_par(
                    v,
                    w_in,
                    channels,
                    0,
                    0,
                    w_in,
                    h_in,
                    factor,
                    threads,
                    &mut w_out_vec,
                    &mut rem_vec,
                );
            }
            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                let workers = threads.min(ch.max(1));
                let run_rows = |dy_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / cw;
                    for off in 0..rows {
                        let dy = dy_lo + off;
                        let src_row = ((y0 + dy) * w_in + x0) * 3;
                        let w_row = &mut w_sl[off * cw..(off + 1) * cw];
                        let r_row = &mut r_sl[off * cw..(off + 1) * cw];
                        for cx in 0..cw {
                            let base = src_row + 3 * cx;
                            let n = 30u64 * (v[base] as u64)
                                + 59u64 * (v[base + 1] as u64)
                                + 11u64 * (v[base + 2] as u64);
                            let wk = (n + 50) / 100;
                            let rem = (n + 50) - 100 * wk;
                            w_row[cx] = wk as u8;
                            r_row[cx] = R::from_u64(rem);
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = ch.div_ceil(workers);
                    let chunk = rows_per * cw;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                let w_out = cw - 2;
                let h_out = ch - 2;
                let row_in = w_in * channels;
                let row_out = w_out * channels;
                let x_off = x0 * channels;
                let c2 = 2 * channels;
                let workers = threads.min(h_out.max(1));
                let run_rows = |yo_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yo = yo_lo + off;
                        let r0 = &v[(y0 + yo) * row_in + x_off..];
                        let r1 = &v[(y0 + yo + 1) * row_in + x_off..];
                        let r2 = &v[(y0 + yo + 2) * row_in + x_off..];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for xb in 0..row_out {
                            let sum = (r0[xb] as u64)
                                + (r0[xb + channels] as u64)
                                + (r0[xb + c2] as u64)
                                + (r1[xb] as u64)
                                + (r1[xb + channels] as u64)
                                + (r1[xb + c2] as u64)
                                + (r2[xb] as u64)
                                + (r2[xb + channels] as u64)
                                + (r2[xb + c2] as u64);
                            let wk = (sum + 4) / 9;
                            let rem = (sum + 4) - 9 * wk;
                            w_row[xb] = wk as u8;
                            r_row[xb] = R::from_u64(rem);
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                let row_in = w_in * channels;
                let row_out = w_out * channels;
                let x_tab: Vec<(usize, usize, u64, u64)> = (0..w_out)
                    .map(|xp| {
                        let nx = (xp as u64) * ((cw - 1) as u64);
                        let sx0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let sx1 = (sx0 + 1).min(cw - 1);
                        ((x0 + sx0) * channels, (x0 + sx1) * channels, dx - ax, ax)
                    })
                    .collect();
                let x_ref = x_tab.as_slice();
                let workers = threads.min(h_out.max(1));
                let run_rows = |yp_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let yp = yp_lo + off;
                        let ny = (yp as u64) * ((ch - 1) as u64);
                        let sy0 = (ny / dy) as usize;
                        let ay = ny % dy;
                        let sy1 = (sy0 + 1).min(ch - 1);
                        let wy0 = dy - ay;
                        let wy1 = ay;
                        let iy0 = y0 + sy0;
                        let iy1 = y0 + sy1;
                        let r0 = &v[iy0 * row_in..(iy0 + 1) * row_in];
                        let r1 = &v[iy1 * row_in..(iy1 + 1) * row_in];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for (xp, &(x0c, x1c, wx0, wx1)) in x_ref.iter().enumerate() {
                            let w00 = wx0 * wy0;
                            let w10 = wx1 * wy0;
                            let w01 = wx0 * wy1;
                            let w11 = wx1 * wy1;
                            let dst = xp * channels;
                            for c in 0..channels {
                                let n = w00 * (r0[x0c + c] as u64)
                                    + w10 * (r0[x1c + c] as u64)
                                    + w01 * (r1[x0c + c] as u64)
                                    + w11 * (r1[x1c + c] as u64);
                                let wk = (n + shift) / d;
                                let rem = (n + shift) - d * wk;
                                w_row[dst + c] = wk as u8;
                                r_row[dst + c] = R::from_u64(rem);
                            }
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = h_out.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                apply_downscale_window_par(
                    v,
                    w_in,
                    channels,
                    x0,
                    y0,
                    cw,
                    ch,
                    factor,
                    threads,
                    &mut w_out_vec,
                    &mut rem_vec,
                );
            }
            EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } => {
                let enc = self.tone_enc().expect("valid tone descriptor");
                let mut rem_tab = [R::default(); 256];
                for (v_byte, slot) in rem_tab.iter_mut().enumerate() {
                    *slot = R::from_u64(enc.rem_of(v_byte as u8) as u64);
                }
                let (lut, rem_tab) = (&enc.lut, &rem_tab);
                let row_out = cw * channels;
                let workers = threads.min(ch.max(1));
                let run_rows = |dy_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
                    let rows = w_sl.len() / row_out;
                    for off in 0..rows {
                        let src = ((y0 + dy_lo + off) * w_in + x0) * channels;
                        let src_row = &v[src..src + row_out];
                        let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
                        let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
                        for ((&px, wo), ro) in src_row.iter().zip(w_row).zip(r_row) {
                            *wo = lut[px as usize];
                            *ro = rem_tab[px as usize];
                        }
                    }
                };
                if workers <= 1 || m_w < 8192 {
                    run_rows(0, &mut w_out_vec, &mut rem_vec);
                } else {
                    let rows_per = ch.div_ceil(workers);
                    let chunk = rows_per * row_out;
                    let items: Vec<(&mut [u8], &mut [R])> =
                        w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
                    crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
                        run_rows(idx * rows_per, w_sl, r_sl);
                    });
                }
            }
        }

        (w_out_vec, rem_vec)
    }

    /// Evaluate the exact integer linear relation `D * w_k + rem_k - shift == (T * v)_k` and
    /// `0 <= rem_k < D` for every output index `k in 0..m_w`.
    pub fn check_exact_relation(&self, v: &[u8], w: &[u8], rem: &[u64]) -> bool {
        if !self.validate_no_wrap(w) || rem.len() != w.len() {
            return false;
        }
        let Some(n_v) = self.input_len() else {
            return false;
        };
        if v.len() != n_v {
            return false;
        }
        let d = self.divisor() as i128;
        let shift = self.shift() as i128;
        let mut k = 0usize;

        match *self {
            EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } => {
                let row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((y0 + dy) * w_in + x0) * channels;
                    for off in 0..row_bytes {
                        if rem[k] != 0 || w[k] != v[src + off] {
                            return false;
                        }
                        k += 1;
                    }
                }
            }
            EditDesc::Grayscale { .. } => {
                for idx in 0..w.len() {
                    if rem[idx] >= self.divisor() {
                        return false;
                    }
                    let tv = 30i128 * (v[3 * idx] as i128)
                        + 59i128 * (v[3 * idx + 1] as i128)
                        + 11i128 * (v[3 * idx + 2] as i128);
                    let lhs = d * (w[idx] as i128) + (rem[idx] as i128) - shift;
                    if lhs != tv {
                        return false;
                    }
                }
            }
            EditDesc::BoxBlur { w_in, h_in, channels } => {
                for yo in 0..(h_in - 2) {
                    for xo in 0..(w_in - 2) {
                        for c in 0..channels {
                            if rem[k] >= self.divisor() {
                                return false;
                            }
                            let mut tv = 0i128;
                            for dy in 0..3 {
                                let row_base = (yo + dy) * w_in;
                                for dx in 0..3 {
                                    tv += v[(row_base + xo + dx) * channels + c] as i128;
                                }
                            }
                            let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                            if lhs != tv {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
                let dx = (w_out - 1) as i128;
                let dy = (h_out - 1) as i128;
                for yp in 0..h_out {
                    let ny = (yp as i128) * ((h_in - 1) as i128);
                    let y0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let y1 = (y0 + 1).min(h_in - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    for xp in 0..w_out {
                        let nx = (xp as i128) * ((w_in - 1) as i128);
                        let x0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let x1 = (x0 + 1).min(w_in - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let b00 = (y0 * w_in + x0) * channels;
                        let b10 = (y0 * w_in + x1) * channels;
                        let b01 = (y1 * w_in + x0) * channels;
                        let b11 = (y1 * w_in + x1) * channels;
                        for c in 0..channels {
                            if rem[k] >= self.divisor() {
                                return false;
                            }
                            let tv = wx0 * wy0 * (v[b00 + c] as i128)
                                + wx1 * wy0 * (v[b10 + c] as i128)
                                + wx0 * wy1 * (v[b01 + c] as i128)
                                + wx1 * wy1 * (v[b11 + c] as i128);
                            let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                            if lhs != tv {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, color } => {
                let row_in = w_in * channels;
                let box_x0 = x0 * channels;
                let box_x1 = (x0 + rw) * channels;
                let box_y0 = y0;
                let box_y1 = y0 + rh;
                for y in 0..h_in {
                    let base = y * row_in;
                    if y < box_y0 || y >= box_y1 {
                        for off in 0..row_in {
                            let idx = base + off;
                            if rem[idx] != 0 || w[idx] != v[idx] {
                                return false;
                            }
                        }
                    } else {
                        for off in 0..box_x0 {
                            let idx = base + off;
                            if rem[idx] != 0 || w[idx] != v[idx] {
                                return false;
                            }
                        }
                        for off in box_x0..box_x1 {
                            let idx = base + off;
                            if rem[idx] != 0 || w[idx] != color {
                                return false;
                            }
                        }
                        for off in box_x1..row_in {
                            let idx = base + off;
                            if rem[idx] != 0 || w[idx] != v[idx] {
                                return false;
                            }
                        }
                    }
                }
            }
            EditDesc::CropRedact {
                w_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
                ..
            } => {
                let row_out = cw * channels;
                let bx0 = box_x0 * channels;
                let bx1 = (box_x0 + rw) * channels;
                let by0 = box_y0;
                let by1 = box_y0 + rh;
                for dy in 0..ch {
                    let src_base = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    let dst_base = dy * row_out;
                    if dy < by0 || dy >= by1 {
                        for off in 0..row_out {
                            let idx = dst_base + off;
                            if rem[idx] != 0 || w[idx] != v[src_base + off] {
                                return false;
                            }
                        }
                    } else {
                        for off in 0..bx0 {
                            let idx = dst_base + off;
                            if rem[idx] != 0 || w[idx] != v[src_base + off] {
                                return false;
                            }
                        }
                        for off in bx0..bx1 {
                            let idx = dst_base + off;
                            if rem[idx] != 0 || w[idx] != color {
                                return false;
                            }
                        }
                        for off in bx1..row_out {
                            let idx = dst_base + off;
                            if rem[idx] != 0 || w[idx] != v[src_base + off] {
                                return false;
                            }
                        }
                    }
                }
            }
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                let w_out = w_in / 2;
                let h_out = h_in / 2;
                let row_in = w_in * channels;
                for yo in 0..h_out {
                    let r0 = (2 * yo) * row_in;
                    let r1 = (2 * yo + 1) * row_in;
                    for xo in 0..w_out {
                        let x0 = (2 * xo) * channels;
                        let x1 = x0 + channels;
                        for c in 0..channels {
                            if rem[k] >= self.divisor() {
                                return false;
                            }
                            let tv = (v[r0 + x0 + c] as i128)
                                + (v[r0 + x1 + c] as i128)
                                + (v[r1 + x0 + c] as i128)
                                + (v[r1 + x1 + c] as i128);
                            let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                            if lhs != tv {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                let (w_out, h_out) = match rot {
                    90 | 270 => (ch, cw),
                    180 => (cw, ch),
                    _ => unreachable!("validated rot"),
                };
                for yp in 0..h_out {
                    for xp in 0..w_out {
                        let (cx, cy) = match rot {
                            90 => (yp, ch - 1 - xp),
                            180 => (cw - 1 - xp, ch - 1 - yp),
                            270 => (cw - 1 - yp, xp),
                            _ => unreachable!("validated rot"),
                        };
                        let src = ((y0 + cy) * w_in + (x0 + cx)) * channels;
                        for c in 0..channels {
                            if rem[k] != 0 || w[k] != v[src + c] {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                return check_downscale_window(v, w, rem, w_in, channels, 0, 0, w_in, h_in, factor);
            }
            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                for dy in 0..ch {
                    let row_base = ((y0 + dy) * w_in + x0) * 3;
                    for cx in 0..cw {
                        if rem[k] >= self.divisor() {
                            return false;
                        }
                        let base = row_base + 3 * cx;
                        let tv = 30i128 * (v[base] as i128)
                            + 59i128 * (v[base + 1] as i128)
                            + 11i128 * (v[base + 2] as i128);
                        let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                        if lhs != tv {
                            return false;
                        }
                        k += 1;
                    }
                }
            }
            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                for yo in 0..(ch - 2) {
                    for xo in 0..(cw - 2) {
                        for c in 0..channels {
                            if rem[k] >= self.divisor() {
                                return false;
                            }
                            let mut tv = 0i128;
                            for dy in 0..3 {
                                let row_base = (y0 + yo + dy) * w_in;
                                for dx in 0..3 {
                                    tv += v[(row_base + x0 + xo + dx) * channels + c] as i128;
                                }
                            }
                            let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                            if lhs != tv {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
                let dx = (w_out - 1) as i128;
                let dy = (h_out - 1) as i128;
                for yp in 0..h_out {
                    let ny = (yp as i128) * ((ch - 1) as i128);
                    let sy0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let sy1 = (sy0 + 1).min(ch - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    let iy0 = y0 + sy0;
                    let iy1 = y0 + sy1;
                    for xp in 0..w_out {
                        let nx = (xp as i128) * ((cw - 1) as i128);
                        let sx0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let sx1 = (sx0 + 1).min(cw - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let ix0 = x0 + sx0;
                        let ix1 = x0 + sx1;
                        let b00 = (iy0 * w_in + ix0) * channels;
                        let b10 = (iy0 * w_in + ix1) * channels;
                        let b01 = (iy1 * w_in + ix0) * channels;
                        let b11 = (iy1 * w_in + ix1) * channels;
                        for c in 0..channels {
                            if rem[k] >= self.divisor() {
                                return false;
                            }
                            let tv = wx0 * wy0 * (v[b00 + c] as i128)
                                + wx1 * wy0 * (v[b10 + c] as i128)
                                + wx0 * wy1 * (v[b01 + c] as i128)
                                + wx1 * wy1 * (v[b11 + c] as i128);
                            let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                            if lhs != tv {
                                return false;
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                return check_downscale_window(v, w, rem, w_in, channels, x0, y0, cw, ch, factor);
            }
            EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } => {
                let Some(enc) = self.tone_enc() else {
                    return false;
                };
                let row_bytes = cw * channels;
                for dy in 0..ch {
                    let src = ((y0 + dy) * w_in + x0) * channels;
                    for off in 0..row_bytes {
                        let wk = w[k] as usize;
                        if !enc.in_image[wk] || rem[k] >= enc.r as u64 {
                            return false;
                        }
                        let lhs = rem[k] as i128 + enc.a[wk] as i128;
                        let rhs = enc.mu[wk] as i128 * v[src + off] as i128;
                        if lhs != rhs {
                            return false;
                        }
                        k += 1;
                    }
                }
            }
        }
        true
    }

    /// Evaluate the multilinear bilinear form
    /// `T~(rho_w, sigma_v) = sum_{k=0}^{m_w - 1} eq(rho_w, k) * sum_j T_{k,j} * eq(sigma_v, j)`
    /// over extension field `E` without materialising `T`, exploiting each edit's separable and
    /// carry-tracked structure (`O(ell)` for `Grayscale` and full-width `Crop`,
    /// `O(sqrt(n_v) + rows * log(row_len))` for `BoxBlur` and `Crop`, `O(rows * ell)` for
    /// `Redact` and `CropRedact`, and power-of-2 row-stride factorization for `Resize`).
    pub fn eval_q_t_ext<E: ExtField>(&self, rho_w: &[E], sigma_v: &[E], threads: usize) -> E {
        assert!(!self.is_tone(), "tone Q_T depends on the public output: use eval_q_t_ext_w");
        assert!(self.is_valid(), "invalid edit descriptor");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        let ell_w = rho_w.len();
        let ell_v = sigma_v.len();
        assert!(m_w <= (1usize << ell_w), "m_w exceeds 2^ell_w");
        assert!(n_v <= (1usize << ell_v), "n_v exceeds 2^ell_v");

        // Fast exact O(rh * min(ell_w, ell_v)) evaluation for `Redact`: because `k == j` for all
        // outside bytes, `T~(rho_w, sigma_v) = sum_{j in [0, n_v) \ B} eq(rho_w, j) * eq(sigma_v, j)`,
        // evaluated by decomposing `[0, n_v)` and each contiguous box row into dyadic prefix sums.
        if let EditDesc::Redact { w_in, channels, x0, y0, rw, rh, .. } = *self {
            let common = ell_w.min(ell_v);
            let mut hi_factor = E::ONE;
            for &rw_i in &rho_w[common..ell_w] {
                hi_factor = hi_factor.mul(E::ONE.sub(rw_i));
            }
            for &sv_i in &sigma_v[common..ell_v] {
                hi_factor = hi_factor.mul(E::ONE.sub(sv_i));
            }
            let mut z = Vec::with_capacity(common);
            let mut o = Vec::with_capacity(common);
            let mut prod = Vec::with_capacity(common + 1);
            prod.push(E::ONE);
            for b in 0..common {
                let zb = E::ONE.sub(rho_w[b]).mul(E::ONE.sub(sigma_v[b]));
                let ob = rho_w[b].mul(sigma_v[b]);
                z.push(zb);
                o.push(ob);
                prod.push(prod[b].mul(zb.add(ob)));
            }
            let eval_diag_prefix = |count: usize| -> E {
                if count == 0 {
                    return E::ZERO;
                }
                if count == (1usize << common) {
                    return prod[common];
                }
                let mut prefix = E::ONE;
                let mut total = E::ZERO;
                for b in (0..common).rev() {
                    if ((count >> b) & 1) == 1 {
                        total = total.add(prefix.mul(z[b]).mul(prod[b]));
                        prefix = prefix.mul(o[b]);
                    } else {
                        prefix = prefix.mul(z[b]);
                    }
                }
                total
            };
            let full_sum = eval_diag_prefix(n_v);
            let box_sum = if rw == w_in {
                let row_in = w_in * channels;
                let start = y0 * row_in;
                let end = (y0 + rh) * row_in;
                eval_diag_prefix(end).sub(eval_diag_prefix(start))
            } else {
                let row_bytes = rw * channels;
                let mut acc = E::ZERO;
                for dy in 0..rh {
                    let start = ((y0 + dy) * w_in + x0) * channels;
                    acc = acc.add(eval_diag_prefix(start + row_bytes).sub(eval_diag_prefix(start)));
                }
                acc
            };
            return hi_factor.mul(full_sum.sub(box_sum));
        }

        // Fast exact O(ch * max(ell_w, ell_v)) evaluation for `CropRedact`: on each crop row `dy`,
        // output index `k = dy * row_out + off` maps to input index `j = k + delta` with constant
        // row shift `delta = ((crop_y0 + dy) * w_in + crop_x0) * channels - dy * row_out >= 0`.
        // Each row's active segment(s) (full crop row outside box rows, or left + right segments
        // excluding `[box_x0, box_x0 + rw)` inside box rows) are evaluated via carry-tracked
        // dyadic prefix sums `P(delta, N) = sum_{k=0}^{N-1} eq(rho_w, k) * eq(sigma_v, k + delta)`.
        if let EditDesc::CropRedact {
            w_in,
            channels,
            crop_x0,
            crop_y0,
            cw,
            ch,
            box_x0,
            box_y0,
            rw,
            rh,
            ..
        } = *self
        {
            let ell = ell_w.max(ell_v);
            let mut w00 = Vec::with_capacity(ell);
            let mut w01 = Vec::with_capacity(ell);
            let mut w10 = Vec::with_capacity(ell);
            let mut w11 = Vec::with_capacity(ell);
            let mut w_diag = Vec::with_capacity(ell);
            for b in 0..ell {
                let (fw0, fw1) =
                    if b < ell_w { (E::ONE.sub(rho_w[b]), rho_w[b]) } else { (E::ONE, E::ZERO) };
                let (fv0, fv1) =
                    if b < ell_v { (E::ONE.sub(sigma_v[b]), sigma_v[b]) } else { (E::ONE, E::ZERO) };
                let p00 = fw0.mul(fv0);
                let p01 = fw0.mul(fv1);
                let p10 = fw1.mul(fv0);
                let p11 = fw1.mul(fv1);
                w00.push(p00);
                w01.push(p01);
                w10.push(p10);
                w11.push(p11);
                w_diag.push(p00.add(p11));
            }

            let row_out = cw * channels;
            let bx0 = box_x0 * channels;
            let bx1 = (box_x0 + rw) * channels;
            let by0 = box_y0;
            let by1 = box_y0 + rh;
            let full_mask = 1usize << ell;

            let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
                let mut a0 = vec![E::ZERO; ell + 1];
                let mut a1 = vec![E::ZERO; ell + 1];
                let mut total = E::ZERO;
                for dy in dy_lo..dy_hi {
                    let in_box_row = dy >= by0 && dy < by1;
                    if in_box_row && rw == cw {
                        continue;
                    }
                    let k_row = dy * row_out;
                    let j_row = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    let delta = j_row - k_row;

                    a0[0] = E::ONE;
                    a1[0] = E::ZERO;
                    for b in 0..ell {
                        let c0 = a0[b];
                        let c1 = a1[b];
                        if ((delta >> b) & 1) == 0 {
                            a0[b + 1] = c0.mul(w_diag[b]).add(c1.mul(w01[b]));
                            a1[b + 1] = c1.mul(w10[b]);
                        } else {
                            a0[b + 1] = c0.mul(w01[b]);
                            a1[b + 1] = c0.mul(w10[b]).add(c1.mul(w_diag[b]));
                        }
                    }

                    let eval_prefix = |count: usize| -> E {
                        if count == 0 {
                            return E::ZERO;
                        }
                        if count == full_mask {
                            return a0[ell];
                        }
                        let mut p0 = E::ONE;
                        let mut p1 = E::ZERO;
                        let mut acc = E::ZERO;
                        for b in (0..ell).rev() {
                            let db = (delta >> b) & 1;
                            if ((count >> b) & 1) == 1 {
                                let (up0, up1) = if db == 0 {
                                    (p0.mul(w00[b]), p0.mul(w01[b]))
                                } else {
                                    (p0.mul(w01[b]), p1.mul(w00[b]))
                                };
                                acc = acc.add(up0.mul(a0[b])).add(up1.mul(a1[b]));
                                let (np0, np1) = if db == 0 {
                                    (p0.mul(w11[b]), p1.mul(w10[b]))
                                } else {
                                    (p1.mul(w10[b]), p1.mul(w11[b]))
                                };
                                p0 = np0;
                                p1 = np1;
                            } else {
                                let (np0, np1) = if db == 0 {
                                    (p0.mul(w00[b]), p0.mul(w01[b]))
                                } else {
                                    (p0.mul(w01[b]), p1.mul(w00[b]))
                                };
                                p0 = np0;
                                p1 = np1;
                            }
                        }
                        acc
                    };

                    if !in_box_row {
                        total = total.add(eval_prefix(k_row + row_out).sub(eval_prefix(k_row)));
                    } else {
                        if bx0 > 0 {
                            total = total.add(eval_prefix(k_row + bx0).sub(eval_prefix(k_row)));
                        }
                        if bx1 < row_out {
                            total = total
                                .add(eval_prefix(k_row + row_out).sub(eval_prefix(k_row + bx1)));
                        }
                    }
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(ch);
            if workers <= 1 || ch < 64 {
                return eval_rows(0, ch);
            }
            let mut acc = E::ZERO;
            for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                acc = acc.add(part);
            }
            return acc;
        }

        // Fast exact O(sqrt(n_v) + h_out * log(w_out * channels)) evaluation for `BoxBlur`:
        // for output row `yo` and vertical tap `dy in 0..3`, all three horizontal taps `dx in 0..3`
        // have constant linear index shifts `delta = (2 * yo + dy * w_in + dx) * channels >= 0`
        // across `[k_row, k_row + row_out_len)`. Decomposing each row interval into aligned dyadic
        // blocks evaluates all 9 taps per block via precomputed carry-tracked tables.
        if let EditDesc::BoxBlur { w_in, h_in, channels } = *self {
            let w_out = w_in - 2;
            let h_out = h_in - 2;
            let row_out_len = w_out * channels;
            let row_in_len = w_in * channels;

            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let tables =
                DyadicShiftTables::new(&rho_w[..eff_ell_w], &sigma_v[..eff_ell_v], row_out_len);
            let tables_ref = &tables;

            let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
                let mut total = E::ZERO;
                let s_a = tables_ref.s_a;
                for yo in yo_lo..yo_hi {
                    let k_row = yo * row_out_len;
                    let d0 = (2 * yo) * channels;
                    let d1 = d0 + row_in_len;
                    let d2 = d1 + row_in_len;

                    let mut l = k_row;
                    let mut r = k_row + row_out_len;
                    let mut b = 0usize;
                    while l < r && b < s_a {
                        if (l & 1) == 1 {
                            let v_sum = tables_ref
                                .eval_blur3_v(b, l, d0, channels)
                                .add(tables_ref.eval_blur3_v(b, l, d1, channels))
                                .add(tables_ref.eval_blur3_v(b, l, d2, channels));
                            total = total.add(tables_ref.eval_w_at(b, l).mul(v_sum));
                            l += 1;
                        }
                        if (r & 1) == 1 {
                            r -= 1;
                            let v_sum = tables_ref
                                .eval_blur3_v(b, r, d0, channels)
                                .add(tables_ref.eval_blur3_v(b, r, d1, channels))
                                .add(tables_ref.eval_blur3_v(b, r, d2, channels));
                            total = total.add(tables_ref.eval_w_at(b, r).mul(v_sum));
                        }
                        l >>= 1;
                        r >>= 1;
                        b += 1;
                    }
                    for p in l..r {
                        let v_sum = tables_ref
                            .eval_blur3_v(b, p, d0, channels)
                            .add(tables_ref.eval_blur3_v(b, p, d1, channels))
                            .add(tables_ref.eval_blur3_v(b, p, d2, channels));
                        total = total.add(tables_ref.eval_w_at(b, p).mul(v_sum));
                    }
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(h_out);
            let raw = if workers <= 1 || h_out < 64 {
                eval_rows(0, h_out)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(raw);
        }

        // Fast exact O(ell) evaluation for `Grayscale`: each output pixel `k in [0, m_w)` maps to
        // input bytes `3*k + c` (`c in {0, 1, 2}`) with weights `(30, 59, 11)`. Computing `3*k + c`
        // from LSB to MSB keeps the binary carry in `{0, 1, 2}`, so a single 3-state carry
        // automaton with initial vector `(30, 59, 11)` evaluates the full prefix sum in `O(ell)`
        // field operations regardless of image size.
        if let EditDesc::Grayscale { .. } = *self {
            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let ell = eff_ell_w.max(eff_ell_v);

            let mut w00 = Vec::with_capacity(ell);
            let mut w01 = Vec::with_capacity(ell);
            let mut w10 = Vec::with_capacity(ell);
            let mut w11 = Vec::with_capacity(ell);
            for b in 0..ell {
                let (fw0, fw1) = if b < eff_ell_w {
                    (E::ONE.sub(rho_w[b]), rho_w[b])
                } else {
                    (E::ONE, E::ZERO)
                };
                let (fv0, fv1) = if b < eff_ell_v {
                    (E::ONE.sub(sigma_v[b]), sigma_v[b])
                } else {
                    (E::ONE, E::ZERO)
                };
                w00.push(fw0.mul(fv0));
                w01.push(fw0.mul(fv1));
                w10.push(fw1.mul(fv0));
                w11.push(fw1.mul(fv1));
            }

            // Bottom-up DP over full 2^b blocks: `a[b][r]` sums weighted `eq` terms over
            // `u in [0, 2^b)` and `c in {0, 1, 2}` whose carry out of bit `b - 1` is `r`.
            let mut a = vec![[E::ZERO; 3]; ell + 1];
            a[0] = [E::from_u64(30), E::from_u64(59), E::from_u64(11)];
            for b in 0..ell {
                let [c0, c1, c2] = a[b];
                a[b + 1] = [
                    c0.mul(w00[b]).add(c1.mul(w01[b])),
                    c2.mul(w00[b]).add(c0.mul(w11[b])),
                    c1.mul(w10[b]).add(c2.mul(w11[b])),
                ];
            }

            // Top-down prefix walk for `k in [0, m_w)` requiring carry-out 0 at bit `ell`.
            debug_assert!(m_w < (1usize << ell));
            let mut p0 = E::ONE;
            let mut p1 = E::ZERO;
            let mut p2 = E::ZERO;
            let mut total = E::ZERO;
            for b in (0..ell).rev() {
                let u0 = p0.mul(w00[b]);
                let u1 = p0.mul(w01[b]);
                let u2 = p1.mul(w00[b]);
                if ((m_w >> b) & 1) == 1 {
                    total = total
                        .add(u0.mul(a[b][0]))
                        .add(u1.mul(a[b][1]))
                        .add(u2.mul(a[b][2]));
                    let np0 = p1.mul(w11[b]);
                    let np1 = p2.mul(w10[b]);
                    let np2 = p2.mul(w11[b]);
                    p0 = np0;
                    p1 = np1;
                    p2 = np2;
                } else {
                    p0 = u0;
                    p1 = u1;
                    p2 = u2;
                }
            }
            return hi_factor.mul(total);
        }

        // Fast exact evaluation for `Crop`:
        // - Full-width crops (`cw == w_in`) have a single constant shift across the whole output
        //   and evaluate in `O(ell)` field operations via `eval_shifted_prefix_ext`.
        // - General rectangular crops have constant shift per row `delta = j_row - k_row >= 0`
        //   and evaluate in `O(sqrt(n_v) + ch * log(cw * channels))` via `DyadicShiftTables`.
        if let EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } = *self {
            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let rho_eff = &rho_w[..eff_ell_w];
            let sig_eff = &sigma_v[..eff_ell_v];

            if cw == w_in {
                let delta = y0 * w_in * channels;
                return hi_factor.mul(eval_shifted_prefix_ext(rho_eff, sig_eff, delta, m_w));
            }

            let row_bytes = cw * channels;
            let tables = DyadicShiftTables::new(rho_eff, sig_eff, row_bytes);
            let tables_ref = &tables;

            let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
                let mut total = E::ZERO;
                let s_a = tables_ref.s_a;
                for dy in dy_lo..dy_hi {
                    let k_row = dy * row_bytes;
                    let j_row = ((y0 + dy) * w_in + x0) * channels;
                    let delta = j_row - k_row;

                    let mut l = k_row;
                    let mut r = k_row + row_bytes;
                    let mut b = 0usize;
                    while l < r && b < s_a {
                        if (l & 1) == 1 {
                            let v_sum = tables_ref.eval_shifted_v(b, l, delta);
                            total = total.add(tables_ref.eval_w_at(b, l).mul(v_sum));
                            l += 1;
                        }
                        if (r & 1) == 1 {
                            r -= 1;
                            let v_sum = tables_ref.eval_shifted_v(b, r, delta);
                            total = total.add(tables_ref.eval_w_at(b, r).mul(v_sum));
                        }
                        l >>= 1;
                        r >>= 1;
                        b += 1;
                    }
                    for p in l..r {
                        let v_sum = tables_ref.eval_shifted_v(b, p, delta);
                        total = total.add(tables_ref.eval_w_at(b, p).mul(v_sum));
                    }
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(ch);
            let raw = if workers <= 1 || ch < 64 {
                eval_rows(0, ch)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(raw);
        }

        // Fast exact evaluation for `Downscale2x`:
        // - For 3-channel RGB (`channels == 3`), every row `yo >= 1` has `j00(k) = 2*k + (2*k_row - 2)
        //   + (2 - (k mod 3))`, evaluated in `O(sqrt(n_v) + h_out * log(w_out * 3))` via a 3-phase
        //   carry-tracked dyadic table (carry in `{0, 1}` because `2*(2^b - 1) + (2^{b+1} - 1) + 2
        //   < 2 * 2^{b+1}`), with row `yo == 0` evaluated directly.
        // - For non-3-channel images, evaluates directly via split `eq` tables.
        if let EditDesc::Downscale2x { w_in, h_in, channels } = *self {
            let w_out = w_in / 2;
            let h_out = h_in / 2;
            let row_out = w_out * channels;
            let row_in = w_in * channels;

            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let rho_eff = &rho_w[..eff_ell_w];
            let sig_eff = &sigma_v[..eff_ell_v];

            let s_eq_w = eff_ell_w / 2;
            let s_eq_v = eff_ell_v / 2;
            let eq_w_hi = eq_table_ext(&rho_eff[s_eq_w..]);
            let eq_w_mid = build_eq_mid_pyramid(&rho_eff[..s_eq_w]);
            let eq_v_hi = eq_table_ext(&sig_eff[s_eq_v..]);
            let eq_v_mid = build_eq_mid_pyramid(&sig_eff[..s_eq_v]);

            let eval_w_at = |b: usize, p: usize| -> E {
                let shift_w = s_eq_w - b;
                if shift_w == 0 {
                    eq_w_hi[p]
                } else {
                    let base_w = 1usize << shift_w;
                    eq_w_hi[p >> shift_w].mul(eq_w_mid[base_w + (p & (base_w - 1))])
                }
            };
            let eval_v_point = |j: usize| -> E {
                if s_eq_v == 0 {
                    eq_v_hi[j]
                } else {
                    let base_v = 1usize << s_eq_v;
                    eq_v_hi[j >> s_eq_v].mul(eq_v_mid[base_v + (j & (base_v - 1))])
                }
            };

            if channels != 3 {
                let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
                    let mut total = E::ZERO;
                    for yo in yo_lo..yo_hi {
                        let k_row = yo * row_out;
                        let r0 = (2 * yo) * row_in;
                        let r1 = (2 * yo + 1) * row_in;
                        for xo in 0..w_out {
                            let k0 = k_row + xo * channels;
                            let x0 = (2 * xo) * channels;
                            let x1 = x0 + channels;
                            for c in 0..channels {
                                let ew = eval_w_at(0, k0 + c);
                                let ev = eval_v_point(r0 + x0 + c)
                                    .add(eval_v_point(r0 + x1 + c))
                                    .add(eval_v_point(r1 + x0 + c))
                                    .add(eval_v_point(r1 + x1 + c));
                                total = total.add(ew.mul(ev));
                            }
                        }
                    }
                    total
                };
                let threads = threads.max(1);
                let workers = threads.min(h_out);
                let raw = if workers <= 1 || h_out < 64 {
                    eval_rows(0, h_out)
                } else {
                    let mut acc = E::ZERO;
                    for part in crate::pool::par_map_range(workers, h_out, eval_rows) {
                        acc = acc.add(part);
                    }
                    acc
                };
                return hi_factor.mul(raw);
            }

            let max_b = (usize::BITS - 1 - row_out.leading_zeros()) as usize;
            let s_a = s_eq_w.min(s_eq_v.saturating_sub(1)).min(max_b);

            let eval_v_pair_s = |s: usize, q: usize, a0: E, a1: E| -> E {
                let shift_v = s_eq_v - s;
                let has_carry = !a1.is_zero();
                if shift_v == 0 {
                    let t0 = eq_v_hi[q].mul(a0);
                    if has_carry {
                        t0.add(eq_v_hi[q + 1].mul(a1))
                    } else {
                        t0
                    }
                } else {
                    let base_v = 1usize << shift_v;
                    let mask_v = base_v - 1;
                    let q_hi = q >> shift_v;
                    let q_lo = q & mask_v;
                    if !has_carry {
                        eq_v_hi[q_hi].mul(eq_v_mid[base_v + q_lo].mul(a0))
                    } else if q_lo < mask_v {
                        let inner = eq_v_mid[base_v + q_lo]
                            .mul(a0)
                            .add(eq_v_mid[base_v + q_lo + 1].mul(a1));
                        eq_v_hi[q_hi].mul(inner)
                    } else {
                        let t0 = eq_v_hi[q_hi].mul(eq_v_mid[base_v + q_lo].mul(a0));
                        let t1 = eq_v_hi[q_hi + 1].mul(eq_v_mid[base_v].mul(a1));
                        t0.add(t1)
                    }
                }
            };

            let mut tab: Vec<[Vec<(E, E)>; 3]> = Vec::with_capacity(s_a + 1);
            if s_eq_v >= 1 {
                let fv1 = sig_eff[0];
                let fv0 = E::ONE.sub(fv1);
                let mut lvl0: [Vec<(E, E)>; 3] =
                    [vec![(E::ZERO, E::ZERO); 2], vec![(E::ZERO, E::ZERO); 2], vec![(E::ZERO, E::ZERO); 2]];
                for ph in 0..3 {
                    for r in 0..2 {
                        let v = r + (2 - ph);
                        let eb = if (v & 1) == 1 { fv1 } else { fv0 };
                        lvl0[ph][r] = if (v >> 1) == 0 { (eb, E::ZERO) } else { (E::ZERO, eb) };
                    }
                }
                tab.push(lvl0);
                for b in 0..s_a {
                    let fw1 = rho_eff[b];
                    let fw0 = E::ONE.sub(fw1);
                    let fv1 = sig_eff[b + 1];
                    let fv0 = E::ONE.sub(fv1);
                    let w00 = fw0.mul(fv0);
                    let w01 = fw0.mul(fv1);
                    let w10 = fw1.mul(fv0);
                    let w11 = fw1.mul(fv1);
                    let shift_ph = (1usize << b) % 3;
                    let prev = &tab[b];
                    let prev_len = 1usize << (b + 1);
                    let next_len = prev_len << 1;
                    let mut nxt: [Vec<(E, E)>; 3] = [
                        vec![(E::ZERO, E::ZERO); next_len],
                        vec![(E::ZERO, E::ZERO); next_len],
                        vec![(E::ZERO, E::ZERO); next_len],
                    ];
                    for ph in 0..3 {
                        let ph1 = (ph + shift_ph) % 3;
                        for r_lo in 0..prev_len {
                            let (a0_0, a1_0) = prev[ph][r_lo];
                            let (a0_1, a1_1) = prev[ph1][r_lo];
                            nxt[ph][r_lo] = (
                                w00.mul(a0_0).add(w01.mul(a1_0)).add(w11.mul(a0_1)),
                                w10.mul(a1_1),
                            );
                            nxt[ph][r_lo + prev_len] = (
                                w01.mul(a0_0),
                                w00.mul(a1_0).add(w10.mul(a0_1)).add(w11.mul(a1_1)),
                            );
                        }
                    }
                    tab.push(nxt);
                }
            }
            let tab_ref = &tab;

            let eval_tap_v = |b: usize, p: usize, d_prime: usize| -> E {
                if b == 0 {
                    let c = p % 3;
                    return eval_v_point(2 * p + d_prime + (2 - c));
                }
                let s = b + 1;
                let mask_s = (1usize << s) - 1;
                let ph = (p << b) % 3;
                let r = d_prime & mask_s;
                let q = p + (d_prime >> s);
                let (a0, a1) = tab_ref[b][ph][r];
                eval_v_pair_s(s, q, a0, a1)
            };

            let mut row0_sum = E::ZERO;
            for xo in 0..w_out {
                let k0 = xo * 3;
                let x0 = (2 * xo) * 3;
                let x1 = x0 + 3;
                for c in 0..3 {
                    let ew = eval_w_at(0, k0 + c);
                    let ev = eval_v_point(x0 + c)
                        .add(eval_v_point(x1 + c))
                        .add(eval_v_point(row_in + x0 + c))
                        .add(eval_v_point(row_in + x1 + c));
                    row0_sum = row0_sum.add(ew.mul(ev));
                }
            }

            if h_out == 1 {
                return hi_factor.mul(row0_sum);
            }

            let eval_rows = |idx_lo: usize, idx_hi: usize| -> E {
                let mut total = E::ZERO;
                for off_y in idx_lo..idx_hi {
                    let yo = off_y + 1;
                    let k_row = yo * row_out;
                    let d0_l = 2 * k_row - 2;
                    let d0_r = d0_l + 3;
                    let d1_l = d0_l + row_in;
                    let d1_r = d1_l + 3;

                    let mut l = k_row;
                    let mut r = k_row + row_out;
                    let mut b = 0usize;
                    while l < r && b < s_a {
                        if (l & 1) == 1 {
                            let v_sum = eval_tap_v(b, l, d0_l)
                                .add(eval_tap_v(b, l, d0_r))
                                .add(eval_tap_v(b, l, d1_l))
                                .add(eval_tap_v(b, l, d1_r));
                            total = total.add(eval_w_at(b, l).mul(v_sum));
                            l += 1;
                        }
                        if (r & 1) == 1 {
                            r -= 1;
                            let v_sum = eval_tap_v(b, r, d0_l)
                                .add(eval_tap_v(b, r, d0_r))
                                .add(eval_tap_v(b, r, d1_l))
                                .add(eval_tap_v(b, r, d1_r));
                            total = total.add(eval_w_at(b, r).mul(v_sum));
                        }
                        l >>= 1;
                        r >>= 1;
                        b += 1;
                    }
                    for p in l..r {
                        let v_sum = eval_tap_v(b, p, d0_l)
                            .add(eval_tap_v(b, p, d0_r))
                            .add(eval_tap_v(b, p, d1_l))
                            .add(eval_tap_v(b, p, d1_r));
                        total = total.add(eval_w_at(b, p).mul(v_sum));
                    }
                }
                total
            };

            let rem_rows = h_out - 1;
            let threads = threads.max(1);
            let workers = threads.min(rem_rows);
            let rest = if workers <= 1 || rem_rows < 64 {
                eval_rows(0, rem_rows)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, rem_rows, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(row0_sum.add(rest));
        }

        // Fast exact O(m_w) evaluation for `CropRotate` using O(sqrt(m_w) + sqrt(n_v)) factored
        // `eq` tables, factoring `eq_v_hi` across contiguous crop-row runs.
        if let EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } = *self {
            if geom_eval::vqt_rot_fast_enabled() {
                if let Some(v) = geom_eval::eval_q_t_rotate_dtab(
                    w_in, channels, x0, y0, cw, ch, rot, n_v, m_w, rho_w, sigma_v, threads,
                ) {
                    return v;
                }
            }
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
            let eq_v_lo = eq_table_ext(&sig_eff[..lo_v]);
            let eq_v_hi = eq_table_ext(&sig_eff[lo_v..]);

            let eq_w_lo_ref = &eq_w_lo;
            let eq_w_hi_ref = &eq_w_hi;
            let eq_v_lo_ref = &eq_v_lo;
            let eq_v_hi_ref = &eq_v_hi;

            let eval_rows = |cy_lo: usize, cy_hi: usize| -> E {
                let mut total = E::ZERO;
                for cy in cy_lo..cy_hi {
                    let j_row = ((y0 + cy) * w_in + x0) * channels;
                    let mut cur_hi_v = usize::MAX;
                    let mut hi_v_acc = E::ZERO;
                    for cx in 0..cw {
                        let j_pix = j_row + cx * channels;
                        let k_pix = match rot {
                            90 => (cx * ch + (ch - 1 - cy)) * channels,
                            180 => ((ch - 1 - cy) * cw + (cw - 1 - cx)) * channels,
                            270 => ((cw - 1 - cx) * ch + cy) * channels,
                            _ => unreachable!("validated rot"),
                        };
                        for c in 0..channels {
                            let j = j_pix + c;
                            let k = k_pix + c;
                            let hi_v = j >> lo_v;
                            if hi_v != cur_hi_v {
                                if cur_hi_v != usize::MAX {
                                    total = total.add(eq_v_hi_ref[cur_hi_v].mul(hi_v_acc));
                                    hi_v_acc = E::ZERO;
                                }
                                cur_hi_v = hi_v;
                            }
                            let ew = eq_w_hi_ref[k >> lo_w].mul(eq_w_lo_ref[k & mask_w]);
                            hi_v_acc = hi_v_acc.add(ew.mul(eq_v_lo_ref[j & mask_v]));
                        }
                    }
                    if cur_hi_v != usize::MAX {
                        total = total.add(eq_v_hi_ref[cur_hi_v].mul(hi_v_acc));
                    }
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(ch.max(1));
            let raw = if workers <= 1 || m_w < 8192 {
                eval_rows(0, ch)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(raw);
        }

        if let EditDesc::Downscale { w_in, h_in, channels, factor } = *self {
            if geom_eval::vqt_down_fast_enabled() {
                return geom_eval::eval_q_t_downscale_window_comb(
                    w_in, channels, 0, 0, w_in, h_in, factor, n_v, m_w, rho_w, sigma_v, threads,
                );
            }
            return eval_q_t_downscale_window_ext(
                w_in, channels, 0, 0, w_in, h_in, factor, n_v, m_w, rho_w, sigma_v, threads,
            );
        }

        if let EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } = *self {
            if geom_eval::vqt_down_fast_enabled() {
                return geom_eval::eval_q_t_downscale_window_comb(
                    w_in, channels, x0, y0, cw, ch, factor, n_v, m_w, rho_w, sigma_v, threads,
                );
            }
            return eval_q_t_downscale_window_ext(
                w_in, channels, x0, y0, cw, ch, factor, n_v, m_w, rho_w, sigma_v, threads,
            );
        }

        // Fast exact O(ch * ell) (and O(ell) when `cw == w_in`) evaluation for `CropGrayscale`:
        // on each row `dy`, output index `k = dy * cw + cx` maps to `3*k + delta_y + c` (`c in 0..3`)
        // with constant non-negative shift `delta_y = 3 * (y0 * w_in + dy * (w_in - cw) + x0)`.
        // A 4-state binary carry automaton evaluates each row's prefix difference in O(ell).
        if let EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } = *self {
            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let ell = eff_ell_w.max(eff_ell_v);

            let mut w00 = Vec::with_capacity(ell);
            let mut w01 = Vec::with_capacity(ell);
            let mut w10 = Vec::with_capacity(ell);
            let mut w11 = Vec::with_capacity(ell);
            for b in 0..ell {
                let (fw0, fw1) = if b < eff_ell_w {
                    (E::ONE.sub(rho_w[b]), rho_w[b])
                } else {
                    (E::ONE, E::ZERO)
                };
                let (fv0, fv1) = if b < eff_ell_v {
                    (E::ONE.sub(sigma_v[b]), sigma_v[b])
                } else {
                    (E::ONE, E::ZERO)
                };
                w00.push(fw0.mul(fv0));
                w01.push(fw0.mul(fv1));
                w10.push(fw1.mul(fv0));
                w11.push(fw1.mul(fv1));
            }

            let eval_prefix_with_delta = |delta: usize, count: usize, a: &[[E; 4]]| -> E {
                if count == 0 {
                    return E::ZERO;
                }
                debug_assert!(count < (1usize << ell));
                let mut p = [E::ONE, E::ZERO, E::ZERO, E::ZERO];
                let mut total = E::ZERO;
                for b in (0..ell).rev() {
                    let db = (delta >> b) & 1;
                    let mut u0 = [E::ZERO; 4];
                    for r_in in 0..4 {
                        let s0 = db + r_in;
                        let w0 = if (s0 & 1) == 0 { w00[b] } else { w01[b] };
                        u0[r_in] = p[s0 >> 1].mul(w0);
                    }
                    if ((count >> b) & 1) == 1 {
                        for r_in in 0..4 {
                            total = total.add(u0[r_in].mul(a[b][r_in]));
                        }
                        let mut np = [E::ZERO; 4];
                        for r_in in 0..4 {
                            let s1 = 3 + db + r_in;
                            let w1 = if (s1 & 1) == 0 { w10[b] } else { w11[b] };
                            np[r_in] = p[s1 >> 1].mul(w1);
                        }
                        p = np;
                    } else {
                        p = u0;
                    }
                }
                total
            };

            let fill_a = |delta: usize, a: &mut [[E; 4]]| {
                a[0] = [E::from_u64(30), E::from_u64(59), E::from_u64(11), E::ZERO];
                for b in 0..ell {
                    let db = (delta >> b) & 1;
                    let mut next = [E::ZERO; 4];
                    for r_in in 0..4 {
                        let c = a[b][r_in];
                        let s0 = db + r_in;
                        let w0 = if (s0 & 1) == 0 { w00[b] } else { w01[b] };
                        next[s0 >> 1] = next[s0 >> 1].add(c.mul(w0));
                        let s1 = 3 + db + r_in;
                        let w1 = if (s1 & 1) == 0 { w10[b] } else { w11[b] };
                        next[s1 >> 1] = next[s1 >> 1].add(c.mul(w1));
                    }
                    a[b + 1] = next;
                }
            };

            if cw == w_in {
                let delta = y0 * w_in * 3;
                let mut a = vec![[E::ZERO; 4]; ell + 1];
                fill_a(delta, &mut a);
                return hi_factor.mul(eval_prefix_with_delta(delta, m_w, &a));
            }

            let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
                let mut a = vec![[E::ZERO; 4]; ell + 1];
                let mut total = E::ZERO;
                for dy in dy_lo..dy_hi {
                    let k_row = dy * cw;
                    let delta = ((y0 + dy) * w_in + x0) * 3 - 3 * k_row;
                    fill_a(delta, &mut a);
                    let row_val = eval_prefix_with_delta(delta, k_row + cw, &a)
                        .sub(eval_prefix_with_delta(delta, k_row, &a));
                    total = total.add(row_val);
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(ch.max(1));
            let raw = if workers <= 1 || ch < 64 {
                eval_rows(0, ch)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(raw);
        }

        // Fast exact O(sqrt(n_v) + h_out * log(w_out * channels)) evaluation for `CropBoxBlur`
        // via `DyadicShiftTables` with per-row shift `d0 = ((y0 + yo) * w_in + x0) * channels - yo * row_out`.
        if let EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } = *self {
            let w_out = cw - 2;
            let h_out = ch - 2;
            let row_out_len = w_out * channels;
            let row_in_len = w_in * channels;

            let eff_ell_w = eff_bit_len(m_w);
            let eff_ell_v = eff_bit_len(n_v);
            let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
            let tables =
                DyadicShiftTables::new(&rho_w[..eff_ell_w], &sigma_v[..eff_ell_v], row_out_len);
            let tables_ref = &tables;

            let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
                let mut total = E::ZERO;
                let s_a = tables_ref.s_a;
                for yo in yo_lo..yo_hi {
                    let k_row = yo * row_out_len;
                    let d0 = ((y0 + yo) * w_in + x0) * channels - k_row;
                    let d1 = d0 + row_in_len;
                    let d2 = d1 + row_in_len;

                    let mut l = k_row;
                    let mut r = k_row + row_out_len;
                    let mut b = 0usize;
                    while l < r && b < s_a {
                        if (l & 1) == 1 {
                            let v_sum = tables_ref
                                .eval_blur3_v(b, l, d0, channels)
                                .add(tables_ref.eval_blur3_v(b, l, d1, channels))
                                .add(tables_ref.eval_blur3_v(b, l, d2, channels));
                            total = total.add(tables_ref.eval_w_at(b, l).mul(v_sum));
                            l += 1;
                        }
                        if (r & 1) == 1 {
                            r -= 1;
                            let v_sum = tables_ref
                                .eval_blur3_v(b, r, d0, channels)
                                .add(tables_ref.eval_blur3_v(b, r, d1, channels))
                                .add(tables_ref.eval_blur3_v(b, r, d2, channels));
                            total = total.add(tables_ref.eval_w_at(b, r).mul(v_sum));
                        }
                        l >>= 1;
                        r >>= 1;
                        b += 1;
                    }
                    for p in l..r {
                        let v_sum = tables_ref
                            .eval_blur3_v(b, p, d0, channels)
                            .add(tables_ref.eval_blur3_v(b, p, d1, channels))
                            .add(tables_ref.eval_blur3_v(b, p, d2, channels));
                        total = total.add(tables_ref.eval_w_at(b, p).mul(v_sum));
                    }
                }
                total
            };

            let threads = threads.max(1);
            let workers = threads.min(h_out);
            let raw = if workers <= 1 || h_out < 64 {
                eval_rows(0, h_out)
            } else {
                let mut acc = E::ZERO;
                for part in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc = acc.add(part);
                }
                acc
            };
            return hi_factor.mul(raw);
        }

        if let EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } = *self {
            return eval_q_t_resize_window_ext(
                w_in, channels, x0, y0, cw, ch, w_out, h_out, n_v, m_w, rho_w, sigma_v, threads,
            );
        }

        // Exact power-of-2 row-stride factorization for `Resize`:
        // Write `row_out = m_row_w * 2^{p_w}` and `row_in = m_row_v * 2^{p_v}`. Because neither
        // linear row index carries across bits `p_w` / `p_v`, the lower bits separate completely
        // from the row coordinate `yp` / `y_a`, collapsing horizontal taps into a sparse grouped
        // coefficient table `C(u_hi, v_hi)` (at most `O(m_row_w + m_row_v)` entries; `O(1)` when
        // row strides are powers of 2). Vertical evaluation then loops only over `(yp, (u_hi, v_hi))`
        // with `wy0`/`wy1` and high `eq` slabs factored out of inner sums.
        let EditDesc::Resize { w_in, h_in, channels, w_out, h_out } = *self else {
            unreachable!("all non-Resize edits return early above");
        };

        let dx = (w_out - 1) as u64;
        let dy = (h_out - 1) as u64;
        let row_out_len = w_out * channels;
        let row_in_len = w_in * channels;

        let eff_ell_w = eff_bit_len(m_w);
        let eff_ell_v = eff_bit_len(n_v);
        let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
        let rho_eff = &rho_w[..eff_ell_w];
        let sig_eff = &sigma_v[..eff_ell_v];

        let p_w = (row_out_len.trailing_zeros() as usize).min(eff_ell_w).min(16);
        let p_v = (row_in_len.trailing_zeros() as usize).min(eff_ell_v).min(16);
        let block_pw = 1usize << p_w;
        let mask_pv = (1usize << p_v) - 1;
        let m_row_w = row_out_len >> p_w;
        let m_row_v = row_in_len >> p_v;

        let eq_w_pw = eq_table_ext(&rho_eff[..p_w]);
        let eq_v_pv = eq_table_ext(&sig_eff[..p_v]);

        let x_table: Vec<(usize, usize, u64, u64)> = (0..w_out)
            .map(|xp| {
                let nx = (xp as u64) * ((w_in - 1) as u64);
                let x0 = (nx / dx) as usize;
                let ax = nx % dx;
                let x1 = (x0 + 1).min(w_in - 1);
                (x0 * channels, x1 * channels, dx - ax, ax)
            })
            .collect();

        let mut row_offsets = Vec::with_capacity(m_row_w + 1);
        row_offsets.push(0usize);
        let mut pair_v_hi: Vec<usize> = Vec::new();
        let mut pair_coeff: Vec<E> = Vec::new();
        let mut tmp: Vec<(usize, E)> = Vec::new();

        let mut xp = 0usize;
        let mut c = 0usize;
        for _u_hi in 0..m_row_w {
            tmp.clear();
            for &ew in &eq_w_pw[..block_pw] {
                let (x0c, x1c, wx0, wx1) = x_table[xp];
                if wx0 != 0 {
                    let v0 = x0c + c;
                    let term = ew.mul(eq_v_pv[v0 & mask_pv]).mul_f(F::from_u64(wx0));
                    tmp.push((v0 >> p_v, term));
                }
                if wx1 != 0 {
                    let v1 = x1c + c;
                    let term = ew.mul(eq_v_pv[v1 & mask_pv]).mul_f(F::from_u64(wx1));
                    tmp.push((v1 >> p_v, term));
                }
                c += 1;
                if c == channels {
                    c = 0;
                    xp += 1;
                }
            }
            tmp.sort_unstable_by_key(|&(v_hi, _)| v_hi);
            let mut i = 0usize;
            while i < tmp.len() {
                let v_hi = tmp[i].0;
                let mut sum = tmp[i].1;
                i += 1;
                while i < tmp.len() && tmp[i].0 == v_hi {
                    sum = sum.add(tmp[i].1);
                    i += 1;
                }
                pair_v_hi.push(v_hi);
                pair_coeff.push(sum);
            }
            row_offsets.push(pair_v_hi.len());
        }
        debug_assert_eq!(xp, w_out);
        debug_assert_eq!(c, 0);

        let ell_w_hi = eff_ell_w - p_w;
        let lo_wh = ell_w_hi / 2;
        let mask_wh = (1usize << lo_wh) - 1;
        let eq_wh_lo = eq_table_ext(&rho_eff[p_w..p_w + lo_wh]);
        let eq_wh_hi = eq_table_ext(&rho_eff[p_w + lo_wh..]);

        let ell_v_hi = eff_ell_v - p_v;
        let lo_vh = ell_v_hi / 2;
        let mask_vh = (1usize << lo_vh) - 1;
        let eq_vh_lo = eq_table_ext(&sig_eff[p_v..p_v + lo_vh]);
        let eq_vh_hi = eq_table_ext(&sig_eff[p_v + lo_vh..]);

        let row_offsets_ref = &row_offsets;
        let pair_v_hi_ref = &pair_v_hi;
        let pair_coeff_ref = &pair_coeff;
        let eq_wh_lo_ref = &eq_wh_lo;
        let eq_wh_hi_ref = &eq_wh_hi;
        let eq_vh_lo_ref = &eq_vh_lo;
        let eq_vh_hi_ref = &eq_vh_hi;

        let sum_y = |yp: usize, y_idx: usize| -> E {
            let k_base = yp * m_row_w;
            let j_base = y_idx * m_row_v;
            let mut row_sum = E::ZERO;
            let mut cur_hi_k = usize::MAX;
            let mut hi_k_acc = E::ZERO;

            for u_hi in 0..m_row_w {
                let start = row_offsets_ref[u_hi];
                let end = row_offsets_ref[u_hi + 1];
                if start == end {
                    continue;
                }
                let j_first = j_base + pair_v_hi_ref[start];
                let j_last = j_base + pair_v_hi_ref[end - 1];
                let hi_first = j_first >> lo_vh;
                let inner = if hi_first == (j_last >> lo_vh) {
                    let mut acc = E::ZERO;
                    for idx in start..end {
                        let lo_j = (j_base + pair_v_hi_ref[idx]) & mask_vh;
                        acc = acc.add(pair_coeff_ref[idx].mul(eq_vh_lo_ref[lo_j]));
                    }
                    eq_vh_hi_ref[hi_first].mul(acc)
                } else {
                    let mut acc = E::ZERO;
                    let mut cur_hi_j = usize::MAX;
                    let mut hi_j_acc = E::ZERO;
                    for idx in start..end {
                        let j = j_base + pair_v_hi_ref[idx];
                        let hi_j = j >> lo_vh;
                        if hi_j != cur_hi_j {
                            if cur_hi_j != usize::MAX {
                                acc = acc.add(eq_vh_hi_ref[cur_hi_j].mul(hi_j_acc));
                                hi_j_acc = E::ZERO;
                            }
                            cur_hi_j = hi_j;
                        }
                        hi_j_acc = hi_j_acc.add(pair_coeff_ref[idx].mul(eq_vh_lo_ref[j & mask_vh]));
                    }
                    if cur_hi_j != usize::MAX {
                        acc = acc.add(eq_vh_hi_ref[cur_hi_j].mul(hi_j_acc));
                    }
                    acc
                };

                let k = k_base + u_hi;
                let hi_k = k >> lo_wh;
                if hi_k != cur_hi_k {
                    if cur_hi_k != usize::MAX {
                        row_sum = row_sum.add(eq_wh_hi_ref[cur_hi_k].mul(hi_k_acc));
                        hi_k_acc = E::ZERO;
                    }
                    cur_hi_k = hi_k;
                }
                hi_k_acc = hi_k_acc.add(eq_wh_lo_ref[k & mask_wh].mul(inner));
            }
            if cur_hi_k != usize::MAX {
                row_sum = row_sum.add(eq_wh_hi_ref[cur_hi_k].mul(hi_k_acc));
            }
            row_sum
        };

        let eval_rows = |yp_lo: usize, yp_hi: usize| -> E {
            let mut total = E::ZERO;
            for yp in yp_lo..yp_hi {
                let ny = (yp as u64) * ((h_in - 1) as u64);
                let y0 = (ny / dy) as usize;
                let ay = ny % dy;
                let y1 = (y0 + 1).min(h_in - 1);
                let wy0 = dy - ay;
                let wy1 = ay;
                if y0 == y1 {
                    total = total.add(sum_y(yp, y0).mul_f(F::from_u64(dy)));
                } else {
                    if wy0 != 0 {
                        total = total.add(sum_y(yp, y0).mul_f(F::from_u64(wy0)));
                    }
                    if wy1 != 0 {
                        total = total.add(sum_y(yp, y1).mul_f(F::from_u64(wy1)));
                    }
                }
            }
            total
        };

        let threads = threads.max(1);
        let workers = threads.min(h_out);
        let work = h_out.saturating_mul(pair_v_hi.len());
        let raw = if workers <= 1 || h_out < 32 || work < 2_048 {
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

    /// Evaluate `T~(rho_w, sigma_v)` over `F_{q^4}` using up to `threads` worker threads.
    pub fn eval_q_t_fq4(&self, rho_w: &[Fq4], sigma_v: &[Fq4], threads: usize) -> Fq4 {
        self.eval_q_t_ext(rho_w, sigma_v, threads)
    }

    /// Build the prover's sparse-transpose vector `q_T[j] = sum_k T_{k,j} * eq(rho_w, k)` of
    /// length `2^{ell_v}` in a single `O(nnz(T))` pass.
    pub fn build_q_t_table_ext<E: ExtField>(&self, rho_w: &[E], ell_v: usize) -> Vec<E> {
        assert!(!self.is_tone(), "tone T depends on the public output: use build_q_t_table_ext_w");
        assert!(self.is_valid(), "invalid edit descriptor");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        assert!(m_w <= (1usize << rho_w.len()));
        assert!(n_v <= (1usize << ell_v));

        let lo_w = rho_w.len() / 2;
        let mask_w = (1usize << lo_w) - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);
        let eq_w_at = |k: usize| -> E { eq_w_hi[k >> lo_w].mul(eq_w_lo[k & mask_w]) };

        let mut q_t = vec![E::ZERO; 1usize << ell_v];

        match *self {
            EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } => {
                let row_bytes = cw * channels;
                let mut k = 0usize;
                for dy in 0..ch {
                    let j_base = ((y0 + dy) * w_in + x0) * channels;
                    for off in 0..row_bytes {
                        q_t[j_base + off] = eq_w_at(k);
                        k += 1;
                    }
                }
            }
            EditDesc::Grayscale { .. } => {
                let f30 = F(30);
                let f59 = F(59);
                let f11 = F(11);
                for k in 0..m_w {
                    let ew = eq_w_at(k);
                    q_t[3 * k] = ew.mul_f(f30);
                    q_t[3 * k + 1] = ew.mul_f(f59);
                    q_t[3 * k + 2] = ew.mul_f(f11);
                }
            }
            EditDesc::BoxBlur { w_in, h_in, channels } => {
                let w_out = w_in - 2;
                let h_out = h_in - 2;
                let mut k = 0usize;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let ew = eq_w_at(k);
                            for dy in 0..3 {
                                let row_base = (yo + dy) * w_in;
                                for dx in 0..3 {
                                    let j = (row_base + xo + dx) * channels + c;
                                    q_t[j] = q_t[j].add(ew);
                                }
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                let mut k = 0usize;
                for yp in 0..h_out {
                    let ny = (yp as u64) * ((h_in - 1) as u64);
                    let y0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let y1 = (y0 + 1).min(h_in - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    for xp in 0..w_out {
                        let nx = (xp as u64) * ((w_in - 1) as u64);
                        let x0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let x1 = (x0 + 1).min(w_in - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let w00 = wx0 * wy0;
                        let w10 = wx1 * wy0;
                        let w01 = wx0 * wy1;
                        let w11 = wx1 * wy1;
                        let b00 = (y0 * w_in + x0) * channels;
                        let b10 = (y0 * w_in + x1) * channels;
                        let b01 = (y1 * w_in + x0) * channels;
                        let b11 = (y1 * w_in + x1) * channels;
                        for c in 0..channels {
                            let ew = eq_w_at(k);
                            if w00 != 0 {
                                q_t[b00 + c] = q_t[b00 + c].add(ew.mul_f(F::from_u64(w00)));
                            }
                            if w10 != 0 {
                                q_t[b10 + c] = q_t[b10 + c].add(ew.mul_f(F::from_u64(w10)));
                            }
                            if w01 != 0 {
                                q_t[b01 + c] = q_t[b01 + c].add(ew.mul_f(F::from_u64(w01)));
                            }
                            if w11 != 0 {
                                q_t[b11 + c] = q_t[b11 + c].add(ew.mul_f(F::from_u64(w11)));
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, .. } => {
                let row_in = w_in * channels;
                let box_x0 = x0 * channels;
                let box_x1 = (x0 + rw) * channels;
                let box_y0 = y0;
                let box_y1 = y0 + rh;
                for y in 0..h_in {
                    let base = y * row_in;
                    if y < box_y0 || y >= box_y1 {
                        for off in 0..row_in {
                            let j = base + off;
                            q_t[j] = eq_w_at(j);
                        }
                    } else {
                        for off in 0..box_x0 {
                            let j = base + off;
                            q_t[j] = eq_w_at(j);
                        }
                        for off in box_x1..row_in {
                            let j = base + off;
                            q_t[j] = eq_w_at(j);
                        }
                    }
                }
            }
            EditDesc::CropRedact {
                w_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                ..
            } => {
                let row_out = cw * channels;
                let bx0 = box_x0 * channels;
                let bx1 = (box_x0 + rw) * channels;
                let by0 = box_y0;
                let by1 = box_y0 + rh;
                for dy in 0..ch {
                    let j_base = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    let k_base = dy * row_out;
                    if dy < by0 || dy >= by1 {
                        for off in 0..row_out {
                            q_t[j_base + off] = eq_w_at(k_base + off);
                        }
                    } else {
                        for off in 0..bx0 {
                            q_t[j_base + off] = eq_w_at(k_base + off);
                        }
                        for off in bx1..row_out {
                            q_t[j_base + off] = eq_w_at(k_base + off);
                        }
                    }
                }
            }
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                let w_out = w_in / 2;
                let h_out = h_in / 2;
                let row_in = w_in * channels;
                let mut k = 0usize;
                for yo in 0..h_out {
                    let r0 = (2 * yo) * row_in;
                    let r1 = (2 * yo + 1) * row_in;
                    for xo in 0..w_out {
                        let x0 = (2 * xo) * channels;
                        let x1 = x0 + channels;
                        for c in 0..channels {
                            let ew = eq_w_at(k);
                            q_t[r0 + x0 + c] = ew;
                            q_t[r0 + x1 + c] = ew;
                            q_t[r1 + x0 + c] = ew;
                            q_t[r1 + x1 + c] = ew;
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                for cy in 0..ch {
                    let j_row = ((y0 + cy) * w_in + x0) * channels;
                    for cx in 0..cw {
                        let j_pix = j_row + cx * channels;
                        let k_pix = match rot {
                            90 => (cx * ch + (ch - 1 - cy)) * channels,
                            180 => ((ch - 1 - cy) * cw + (cw - 1 - cx)) * channels,
                            270 => ((cw - 1 - cx) * ch + cy) * channels,
                            _ => unreachable!("validated rot"),
                        };
                        for c in 0..channels {
                            q_t[j_pix + c] = eq_w_at(k_pix + c);
                        }
                    }
                }
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                build_q_t_downscale_window_ext(
                    w_in, channels, 0, 0, w_in, h_in, factor, &eq_w_at, &mut q_t,
                );
            }
            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                let f30 = F(30);
                let f59 = F(59);
                let f11 = F(11);
                let mut k = 0usize;
                for dy in 0..ch {
                    let row_base = ((y0 + dy) * w_in + x0) * 3;
                    for cx in 0..cw {
                        let ew = eq_w_at(k);
                        let base = row_base + 3 * cx;
                        q_t[base] = ew.mul_f(f30);
                        q_t[base + 1] = ew.mul_f(f59);
                        q_t[base + 2] = ew.mul_f(f11);
                        k += 1;
                    }
                }
            }
            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                let w_out = cw - 2;
                let h_out = ch - 2;
                let mut k = 0usize;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let ew = eq_w_at(k);
                            for dy in 0..3 {
                                let row_base = (y0 + yo + dy) * w_in;
                                for dx in 0..3 {
                                    let j = (row_base + x0 + xo + dx) * channels + c;
                                    q_t[j] = q_t[j].add(ew);
                                }
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                let mut k = 0usize;
                for yp in 0..h_out {
                    let ny = (yp as u64) * ((ch - 1) as u64);
                    let sy0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let sy1 = (sy0 + 1).min(ch - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    let iy0 = y0 + sy0;
                    let iy1 = y0 + sy1;
                    for xp in 0..w_out {
                        let nx = (xp as u64) * ((cw - 1) as u64);
                        let sx0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let sx1 = (sx0 + 1).min(cw - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let ix0 = x0 + sx0;
                        let ix1 = x0 + sx1;
                        let w00 = wx0 * wy0;
                        let w10 = wx1 * wy0;
                        let w01 = wx0 * wy1;
                        let w11 = wx1 * wy1;
                        let b00 = (iy0 * w_in + ix0) * channels;
                        let b10 = (iy0 * w_in + ix1) * channels;
                        let b01 = (iy1 * w_in + ix0) * channels;
                        let b11 = (iy1 * w_in + ix1) * channels;
                        for c in 0..channels {
                            let ew = eq_w_at(k);
                            if w00 != 0 {
                                q_t[b00 + c] = q_t[b00 + c].add(ew.mul_f(F::from_u64(w00)));
                            }
                            if w10 != 0 {
                                q_t[b10 + c] = q_t[b10 + c].add(ew.mul_f(F::from_u64(w10)));
                            }
                            if w01 != 0 {
                                q_t[b01 + c] = q_t[b01 + c].add(ew.mul_f(F::from_u64(w01)));
                            }
                            if w11 != 0 {
                                q_t[b11 + c] = q_t[b11 + c].add(ew.mul_f(F::from_u64(w11)));
                            }
                            k += 1;
                        }
                    }
                }
            }
            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                build_q_t_downscale_window_ext(
                    w_in, channels, x0, y0, cw, ch, factor, &eq_w_at, &mut q_t,
                );
            }
            EditDesc::Tone { .. } => unreachable!("tone edits are rejected above"),
        }
        q_t
    }

    /// [`Self::eval_q_t_ext`] for statements whose `T` may depend on the public output `w_pub`
    /// (tone curves: `T_{k, j(k)} = mu_{w_k}`); every other edit ignores `w_pub`.
    ///
    /// Tone evaluation of `sum_k mu_{w_k} eq(rho_w, k) eq(sigma_v, j(k))`:
    /// - full frame (`j(k) = k`): `eq(rho_w, k) eq(sigma_v, k)` is the tensor
    ///   `prod_i t_i[k_i]` with `t_i = ((1 - rho_i)(1 - sigma_i), rho_i sigma_i)`, so the sum is one
    ///   weighted pass over `w_pub` against split tensor tables (no extension multiplication per
    ///   byte);
    /// - other windows: per output row, runs on which both high table indices are constant
    ///   accumulate `mu_{w_k} * (eq_lo(rho_w, k) * eq_lo(sigma_v, j))`, one extension
    ///   multiplication per byte, parallel over rows.
    pub fn eval_q_t_ext_w<E: ExtField>(
        &self,
        w_pub: &[u8],
        rho_w: &[E],
        sigma_v: &[E],
        threads: usize,
    ) -> E {
        let EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, .. } = *self else {
            return self.eval_q_t_ext(rho_w, sigma_v, threads);
        };
        assert!(self.is_valid(), "invalid edit descriptor");
        let enc = self.tone_enc().expect("valid tone descriptor");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        assert_eq!(w_pub.len(), m_w, "w_pub length does not match the descriptor");
        assert!(m_w <= (1usize << rho_w.len()), "m_w exceeds 2^ell_w");
        assert!(n_v <= (1usize << sigma_v.len()), "n_v exceeds 2^ell_v");
        let mu_w = enc.mu_weights();
        let eff_ell_w = eff_bit_len(m_w);
        let eff_ell_v = eff_bit_len(n_v);
        let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);

        if x0 == 0 && y0 == 0 && cw == w_in && ch == h_in {
            debug_assert_eq!(eff_ell_w, eff_ell_v);
            let pairs: Vec<(E, E)> = (0..eff_ell_w)
                .map(|i| {
                    let (r, s) = (rho_w[i], sigma_v[i]);
                    (E::ONE.sub(r).mul(E::ONE.sub(s)), r.mul(s))
                })
                .collect();
            let lo_bits = eff_ell_w / 2;
            let lo = crate::tone::tensor_table_ext(&pairs[..lo_bits]);
            let hi = crate::tone::tensor_table_ext(&pairs[lo_bits..]);
            let sum = crate::tone::weighted_split_sum_u8(w_pub, &mu_w, &lo, &hi, lo_bits, threads);
            return hi_factor.mul(sum);
        }

        if eff_ell_w >= TONE_VQT_LO_BITS && eff_ell_v >= TONE_VQT_LO_BITS && vqt_tone_fast_enabled() {
            let raw = eval_q_t_tone_window_offset_tables(
                w_pub,
                &mu_w,
                &rho_w[..eff_ell_w],
                &sigma_v[..eff_ell_v],
                w_in,
                channels,
                x0,
                y0,
                cw,
                ch,
                threads,
            );
            return hi_factor.mul(raw);
        }

        let rho_eff = &rho_w[..eff_ell_w];
        let sig_eff = &sigma_v[..eff_ell_v];
        let lw = eff_ell_w / 2;
        let lv = eff_ell_v / 2;
        let (mask_w, mask_v) = ((1usize << lw) - 1, (1usize << lv) - 1);
        let lo_w = eq_table_ext(&rho_eff[..lw]);
        let hi_w = eq_table_ext(&rho_eff[lw..]);
        let lo_v = eq_table_ext(&sig_eff[..lv]);
        let hi_v = eq_table_ext(&sig_eff[lv..]);
        let row_bytes = cw * channels;
        let (lo_w, hi_w, lo_v, hi_v, mu_w) = (&lo_w, &hi_w, &lo_v, &hi_v, &mu_w);
        let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
            let mut total = E::ZERO;
            for dy in dy_lo..dy_hi {
                let mut k = dy * row_bytes;
                let mut j = ((y0 + dy) * w_in + x0) * channels;
                let k_end = k + row_bytes;
                while k < k_end {
                    let run = (k_end - k)
                        .min(mask_w + 1 - (k & mask_w))
                        .min(mask_v + 1 - (j & mask_v));
                    let mut acc = E::Acc::ZERO;
                    for t in 0..run {
                        let e = lo_w[(k + t) & mask_w].mul(lo_v[(j + t) & mask_v]);
                        acc.mac_small(e, mu_w[w_pub[k + t] as usize]);
                    }
                    let h = hi_w[k >> lw].mul(hi_v[j >> lv]);
                    total = total.add(h.mul(acc.reduce()));
                    k += run;
                    j += run;
                }
            }
            total
        };
        let workers = threads.max(1).min(ch);
        let raw = if workers <= 1 || ch < 64 {
            eval_rows(0, ch)
        } else {
            let mut acc = E::ZERO;
            for part in crate::pool::par_map_range(workers, ch, eval_rows) {
                acc = acc.add(part);
            }
            acc
        };
        hi_factor.mul(raw)
    }

    /// [`Self::eval_q_t_ext_w`] over `F_{q^4}`.
    pub fn eval_q_t_fq4_w(&self, w_pub: &[u8], rho_w: &[Fq4], sigma_v: &[Fq4], threads: usize) -> Fq4 {
        self.eval_q_t_ext_w(w_pub, rho_w, sigma_v, threads)
    }

    /// [`Self::build_q_t_table_ext`] for statements whose `T` may depend on the public output
    /// (tone: `q_T[j(k)] = mu_{w_k} * eq(rho_w, k)`); every other edit ignores `w_pub`.
    pub fn build_q_t_table_ext_w<E: ExtField>(&self, w_pub: &[u8], rho_w: &[E], ell_v: usize) -> Vec<E> {
        let EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } = *self else {
            return self.build_q_t_table_ext(rho_w, ell_v);
        };
        assert!(self.is_valid(), "invalid edit descriptor");
        let enc = self.tone_enc().expect("valid tone descriptor");
        let n_v = self.input_len().unwrap();
        let m_w = self.output_len().unwrap();
        assert_eq!(w_pub.len(), m_w, "w_pub length does not match the descriptor");
        assert!(m_w <= (1usize << rho_w.len()));
        assert!(n_v <= (1usize << ell_v));
        let lo_w = rho_w.len() / 2;
        let mask_w = (1usize << lo_w) - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);
        let mut q_t = vec![E::ZERO; 1usize << ell_v];
        let row_bytes = cw * channels;
        let mut k = 0usize;
        for dy in 0..ch {
            let j_base = ((y0 + dy) * w_in + x0) * channels;
            for off in 0..row_bytes {
                let ew = eq_w_hi[k >> lo_w].mul(eq_w_lo[k & mask_w]);
                q_t[j_base + off] = ew.mul_f(F(enc.mu[w_pub[k] as usize] as u64));
                k += 1;
            }
        }
        q_t
    }
}

/// Low bits shared by the output and input indices in [`eval_q_t_tone_window_offset_tables`].
const TONE_VQT_LO_BITS: usize = 8;

/// Runtime toggle for [`eval_q_t_tone_window_offset_tables`] (`STELE_VQT_TONE_FAST=0` restores
/// one extension product per byte).
fn vqt_tone_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_VQT_TONE_FAST").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// `sum_k mu[w_k] eq(rho, k) eq(sigma, j(k))` for a tone window (`rho`, `sigma` cut to their
/// effective lengths, both at least [`TONE_VQT_LO_BITS`]).
///
/// In row `dy` the input index is `j = k + delta` with `delta` constant. With `c` low bits and
/// `d = delta mod 2^c`, a run of `k` on which both `k >> c` and `j >> c` are constant has
/// `j mod 2^c = (k mod 2^c) + d - carry * 2^c`, so its low factors form the table
/// `p_d[l] = eq(rho_lo, l) eq(sigma_lo, (l + d) mod 2^c)`: the run is one SIMD byte dot product
/// of `p_d` with the multipliers, times the two high factors.
#[allow(clippy::too_many_arguments)]
fn eval_q_t_tone_window_offset_tables<E: ExtField>(
    w_pub: &[u8],
    mu_w: &[u64; 256],
    rho: &[E],
    sigma: &[E],
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    threads: usize,
) -> E {
    const C: usize = TONE_VQT_LO_BITS;
    const LO: usize = 1 << C;
    let row_bytes = cw * channels;
    let eq_rho_lo = eq_table_ext(&rho[..C]);
    let eq_sig_lo = eq_table_ext(&sigma[..C]);
    // High factors through two-level tables: bits `C..C + a` and the rest.
    let split_hi = |v: &[E]| -> (usize, Vec<E>, Vec<E>) {
        let a = (v.len() - C) / 2;
        (a, eq_table_ext(&v[C..C + a]), eq_table_ext(&v[C + a..]))
    };
    let (aw, rho_mid, rho_top) = split_hi(rho);
    let (av, sig_mid, sig_top) = split_hi(sigma);
    let hi_w = |kh: usize| rho_mid[kh & ((1 << aw) - 1)].mul(rho_top[kh >> aw]);
    let hi_v = |jh: usize| sig_mid[jh & ((1 << av) - 1)].mul(sig_top[jh >> av]);
    let delta_of = |dy: usize| ((y0 + dy) * w_in + x0) * channels - dy * row_bytes;
    let mut tabs: Vec<Option<Vec<E>>> = vec![None; LO];
    for dy in 0..ch.min(LO) {
        let d = delta_of(dy) & (LO - 1);
        if tabs[d].is_none() {
            tabs[d] = Some(
                (0..LO).map(|l| eq_rho_lo[l].mul(eq_sig_lo[(l + d) & (LO - 1)])).collect(),
            );
        }
    }
    let mu8: [u8; 256] = core::array::from_fn(|b| mu_w[b] as u8);
    debug_assert!(mu_w.iter().all(|&m| m <= u8::MAX as u64));
    let tabs = &tabs;
    let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
        let mut total = E::ZERO;
        let mut mus = vec![0u8; LO];
        for dy in dy_lo..dy_hi {
            let delta = delta_of(dy);
            let tab = tabs[delta & (LO - 1)].as_deref().expect("offset table");
            let mut k = dy * row_bytes;
            let k_end = k + row_bytes;
            while k < k_end {
                let j = k + delta;
                let run = (k_end - k).min(LO - (k & (LO - 1))).min(LO - (j & (LO - 1)));
                for (m, &wk) in mus[..run].iter_mut().zip(&w_pub[k..k + run]) {
                    *m = mu8[wk as usize];
                }
                let l0 = k & (LO - 1);
                let s = E::dot_u8(&tab[l0..l0 + run], &mus[..run]);
                total = total.add(hi_w(k >> C).mul(hi_v(j >> C)).mul(s));
                k += run;
            }
        }
        total
    };
    let workers = threads.max(1).min(ch);
    if workers <= 1 || ch < 64 {
        return eval_rows(0, ch);
    }
    let mut acc = E::ZERO;
    for part in crate::pool::par_map_range(workers, ch, eval_rows) {
        acc = acc.add(part);
    }
    acc
}

/// Power-of-2 row-stride factored `eval_q_t_ext` for bilinear resize on crop window
/// `[x0, x0 + cw) x [y0, y0 + ch)` inside a `w_in`-wide image.
#[allow(clippy::too_many_arguments)]
fn eval_q_t_resize_window_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    w_out: usize,
    h_out: usize,
    n_v: usize,
    m_w: usize,
    rho_w: &[E],
    sigma_v: &[E],
    threads: usize,
) -> E {
    let dx = (w_out - 1) as u64;
    let dy = (h_out - 1) as u64;
    let row_out_len = w_out * channels;
    let row_in_len = w_in * channels;

    let eff_ell_w = eff_bit_len(m_w);
    let eff_ell_v = eff_bit_len(n_v);
    let hi_factor = factor_high_zeros(rho_w, eff_ell_w, sigma_v, eff_ell_v);
    let rho_eff = &rho_w[..eff_ell_w];
    let sig_eff = &sigma_v[..eff_ell_v];

    let p_w = (row_out_len.trailing_zeros() as usize).min(eff_ell_w).min(16);
    let p_v = (row_in_len.trailing_zeros() as usize).min(eff_ell_v).min(16);
    let block_pw = 1usize << p_w;
    let mask_pv = (1usize << p_v) - 1;
    let m_row_w = row_out_len >> p_w;
    let m_row_v = row_in_len >> p_v;

    let eq_w_pw = eq_table_ext(&rho_eff[..p_w]);
    let eq_v_pv = eq_table_ext(&sig_eff[..p_v]);

    let x_table: Vec<(usize, usize, u64, u64)> = (0..w_out)
        .map(|xp| {
            let nx = (xp as u64) * ((cw - 1) as u64);
            let sx0 = (nx / dx) as usize;
            let ax = nx % dx;
            let sx1 = (sx0 + 1).min(cw - 1);
            ((x0 + sx0) * channels, (x0 + sx1) * channels, dx - ax, ax)
        })
        .collect();

    let mut row_offsets = Vec::with_capacity(m_row_w + 1);
    row_offsets.push(0usize);
    let mut pair_v_hi: Vec<usize> = Vec::new();
    let mut pair_coeff: Vec<E> = Vec::new();
    let mut tmp: Vec<(usize, E)> = Vec::new();

    let mut xp = 0usize;
    let mut c = 0usize;
    for _u_hi in 0..m_row_w {
        tmp.clear();
        for &ew in &eq_w_pw[..block_pw] {
            let (x0c, x1c, wx0, wx1) = x_table[xp];
            if wx0 != 0 {
                let v0 = x0c + c;
                let term = ew.mul(eq_v_pv[v0 & mask_pv]).mul_f(F::from_u64(wx0));
                tmp.push((v0 >> p_v, term));
            }
            if wx1 != 0 {
                let v1 = x1c + c;
                let term = ew.mul(eq_v_pv[v1 & mask_pv]).mul_f(F::from_u64(wx1));
                tmp.push((v1 >> p_v, term));
            }
            c += 1;
            if c == channels {
                c = 0;
                xp += 1;
            }
        }
        tmp.sort_unstable_by_key(|&(v_hi, _)| v_hi);
        let mut i = 0usize;
        while i < tmp.len() {
            let v_hi = tmp[i].0;
            let mut sum = tmp[i].1;
            i += 1;
            while i < tmp.len() && tmp[i].0 == v_hi {
                sum = sum.add(tmp[i].1);
                i += 1;
            }
            pair_v_hi.push(v_hi);
            pair_coeff.push(sum);
        }
        row_offsets.push(pair_v_hi.len());
    }
    debug_assert_eq!(xp, w_out);
    debug_assert_eq!(c, 0);

    let ell_w_hi = eff_ell_w - p_w;
    let lo_wh = ell_w_hi / 2;
    let mask_wh = (1usize << lo_wh) - 1;
    let eq_wh_lo = eq_table_ext(&rho_eff[p_w..p_w + lo_wh]);
    let eq_wh_hi = eq_table_ext(&rho_eff[p_w + lo_wh..]);

    let ell_v_hi = eff_ell_v - p_v;
    let lo_vh = ell_v_hi / 2;
    let mask_vh = (1usize << lo_vh) - 1;
    let eq_vh_lo = eq_table_ext(&sig_eff[p_v..p_v + lo_vh]);
    let eq_vh_hi = eq_table_ext(&sig_eff[p_v + lo_vh..]);

    let row_offsets_ref = &row_offsets;
    let pair_v_hi_ref = &pair_v_hi;
    let pair_coeff_ref = &pair_coeff;
    let eq_wh_lo_ref = &eq_wh_lo;
    let eq_wh_hi_ref = &eq_wh_hi;
    let eq_vh_lo_ref = &eq_vh_lo;
    let eq_vh_hi_ref = &eq_vh_hi;

    let sum_y = |yp: usize, y_idx: usize| -> E {
        let k_base = yp * m_row_w;
        let j_base = y_idx * m_row_v;
        let mut row_sum = E::ZERO;
        let mut cur_hi_k = usize::MAX;
        let mut hi_k_acc = E::ZERO;

        for u_hi in 0..m_row_w {
            let start = row_offsets_ref[u_hi];
            let end = row_offsets_ref[u_hi + 1];
            if start == end {
                continue;
            }
            let j_first = j_base + pair_v_hi_ref[start];
            let j_last = j_base + pair_v_hi_ref[end - 1];
            let hi_first = j_first >> lo_vh;
            let inner = if hi_first == (j_last >> lo_vh) {
                let mut acc = E::ZERO;
                for idx in start..end {
                    let lo_j = (j_base + pair_v_hi_ref[idx]) & mask_vh;
                    acc = acc.add(pair_coeff_ref[idx].mul(eq_vh_lo_ref[lo_j]));
                }
                eq_vh_hi_ref[hi_first].mul(acc)
            } else {
                let mut acc = E::ZERO;
                let mut cur_hi_j = usize::MAX;
                let mut hi_j_acc = E::ZERO;
                for idx in start..end {
                    let j = j_base + pair_v_hi_ref[idx];
                    let hi_j = j >> lo_vh;
                    if hi_j != cur_hi_j {
                        if cur_hi_j != usize::MAX {
                            acc = acc.add(eq_vh_hi_ref[cur_hi_j].mul(hi_j_acc));
                            hi_j_acc = E::ZERO;
                        }
                        cur_hi_j = hi_j;
                    }
                    hi_j_acc = hi_j_acc.add(pair_coeff_ref[idx].mul(eq_vh_lo_ref[j & mask_vh]));
                }
                if cur_hi_j != usize::MAX {
                    acc = acc.add(eq_vh_hi_ref[cur_hi_j].mul(hi_j_acc));
                }
                acc
            };

            let k = k_base + u_hi;
            let hi_k = k >> lo_wh;
            if hi_k != cur_hi_k {
                if cur_hi_k != usize::MAX {
                    row_sum = row_sum.add(eq_wh_hi_ref[cur_hi_k].mul(hi_k_acc));
                    hi_k_acc = E::ZERO;
                }
                cur_hi_k = hi_k;
            }
            hi_k_acc = hi_k_acc.add(eq_wh_lo_ref[k & mask_wh].mul(inner));
        }
        if cur_hi_k != usize::MAX {
            row_sum = row_sum.add(eq_wh_hi_ref[cur_hi_k].mul(hi_k_acc));
        }
        row_sum
    };

    let eval_rows = |yp_lo: usize, yp_hi: usize| -> E {
        let mut total = E::ZERO;
        for yp in yp_lo..yp_hi {
            let ny = (yp as u64) * ((ch - 1) as u64);
            let sy0 = (ny / dy) as usize;
            let ay = ny % dy;
            let sy1 = (sy0 + 1).min(ch - 1);
            let wy0 = dy - ay;
            let wy1 = ay;
            let iy0 = y0 + sy0;
            let iy1 = y0 + sy1;
            if iy0 == iy1 {
                total = total.add(sum_y(yp, iy0).mul_f(F::from_u64(dy)));
            } else {
                if wy0 != 0 {
                    total = total.add(sum_y(yp, iy0).mul_f(F::from_u64(wy0)));
                }
                if wy1 != 0 {
                    total = total.add(sum_y(yp, iy1).mul_f(F::from_u64(wy1)));
                }
            }
        }
        total
    };

    let threads = threads.max(1);
    let workers = threads.min(h_out);
    let work = h_out.saturating_mul(pair_v_hi.len());
    let raw = if workers <= 1 || h_out < 32 || work < 2_048 {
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

#[allow(clippy::too_many_arguments)]
fn apply_downscale_window(
    v: &[u8],
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    w_out_vec: &mut Vec<u8>,
    rem_vec: &mut Vec<u64>,
) {
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_in = w_in * channels;
    let d = (factor as u64) * (factor as u64);
    let shift = d / 2;
    for yo in 0..h_out {
        let iy0 = y0 + yo * factor;
        for xo in 0..w_out {
            let ix0 = x0 + xo * factor;
            for c in 0..channels {
                let mut sum = 0u64;
                for dy in 0..factor {
                    let row_base = (iy0 + dy) * row_in;
                    for dx in 0..factor {
                        sum += v[row_base + (ix0 + dx) * channels + c] as u64;
                    }
                }
                let wk = (sum + shift) / d;
                let rem = (sum + shift) - d * wk;
                debug_assert!(wk <= 255 && rem < d);
                w_out_vec.push(wk as u8);
                rem_vec.push(rem);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_downscale_window_par<R: RemWord>(
    v: &[u8],
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    threads: usize,
    w_out_vec: &mut [u8],
    rem_vec: &mut [R],
) {
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_in = w_in * channels;
    let row_out = w_out * channels;
    let m_w = h_out * row_out;
    let d = (factor as u64) * (factor as u64);
    let shift = d / 2;
    let workers = threads.min(h_out.max(1));
    let run_rows = |yo_lo: usize, w_sl: &mut [u8], r_sl: &mut [R]| {
        let rows = w_sl.len() / row_out;
        for off in 0..rows {
            let yo = yo_lo + off;
            let iy0 = y0 + yo * factor;
            let w_row = &mut w_sl[off * row_out..(off + 1) * row_out];
            let r_row = &mut r_sl[off * row_out..(off + 1) * row_out];
            for xo in 0..w_out {
                let ix0 = x0 + xo * factor;
                let dst = xo * channels;
                for c in 0..channels {
                    let mut sum = 0u64;
                    for dy in 0..factor {
                        let row_base = (iy0 + dy) * row_in;
                        for dx in 0..factor {
                            sum += v[row_base + (ix0 + dx) * channels + c] as u64;
                        }
                    }
                    let wk = (sum + shift) / d;
                    let rem = (sum + shift) - d * wk;
                    w_row[dst + c] = wk as u8;
                    r_row[dst + c] = R::from_u64(rem);
                }
            }
        }
    };
    if workers <= 1 || m_w < 8192 {
        run_rows(0, w_out_vec, rem_vec);
    } else {
        let rows_per = h_out.div_ceil(workers);
        let chunk = rows_per * row_out;
        let items: Vec<(&mut [u8], &mut [R])> =
            w_out_vec.chunks_mut(chunk).zip(rem_vec.chunks_mut(chunk)).collect();
        crate::pool::par_for_each(workers, items, |idx, (w_sl, r_sl)| {
            run_rows(idx * rows_per, w_sl, r_sl);
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn check_downscale_window(
    v: &[u8],
    w: &[u8],
    rem: &[u64],
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
) -> bool {
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_in = w_in * channels;
    let d_u64 = (factor as u64) * (factor as u64);
    let d = d_u64 as i128;
    let shift = (d_u64 / 2) as i128;
    let mut k = 0usize;
    for yo in 0..h_out {
        let iy0 = y0 + yo * factor;
        for xo in 0..w_out {
            let ix0 = x0 + xo * factor;
            for c in 0..channels {
                if rem[k] >= d_u64 {
                    return false;
                }
                let mut tv = 0i128;
                for dy in 0..factor {
                    let row_base = (iy0 + dy) * row_in;
                    for dx in 0..factor {
                        tv += v[row_base + (ix0 + dx) * channels + c] as i128;
                    }
                }
                let lhs = d * (w[k] as i128) + (rem[k] as i128) - shift;
                if lhs != tv {
                    return false;
                }
                k += 1;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_q_t_downscale_window_ext<E: ExtField>(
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
    let block_bytes = factor * channels;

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
    let eq_v_lo = eq_table_ext(&sig_eff[..lo_v]);
    let eq_v_hi = eq_table_ext(&sig_eff[lo_v..]);

    let eq_w_lo_ref = &eq_w_lo;
    let eq_w_hi_ref = &eq_w_hi;
    let eq_v_lo_ref = &eq_v_lo;
    let eq_v_hi_ref = &eq_v_hi;

    let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
        let mut total = E::ZERO;
        let mut ew_row = vec![E::ZERO; row_out];
        for yo in yo_lo..yo_hi {
            let k_row = yo * row_out;
            for off in 0..row_out {
                let k = k_row + off;
                ew_row[off] = eq_w_hi_ref[k >> lo_w].mul(eq_w_lo_ref[k & mask_w]);
            }
            let iy0 = y0 + yo * factor;
            for dy in 0..factor {
                let j_row = ((iy0 + dy) * w_in + x0) * channels;
                let mut cur_hi = usize::MAX;
                let mut hi_acc = E::ZERO;
                for xo in 0..w_out {
                    let j0 = j_row + xo * block_bytes;
                    let hi0 = j0 >> lo_v;
                    let hi1 = (j0 + block_bytes - 1) >> lo_v;
                    let k_off = xo * channels;
                    if hi0 == hi1 {
                        if hi0 != cur_hi {
                            if cur_hi != usize::MAX {
                                total = total.add(eq_v_hi_ref[cur_hi].mul(hi_acc));
                                hi_acc = E::ZERO;
                            }
                            cur_hi = hi0;
                        }
                        let lo0 = j0 & mask_v;
                        for c in 0..channels {
                            let mut s = eq_v_lo_ref[lo0 + c];
                            for dx in 1..factor {
                                s = s.add(eq_v_lo_ref[lo0 + dx * channels + c]);
                            }
                            hi_acc = hi_acc.add(ew_row[k_off + c].mul(s));
                        }
                    } else {
                        for c in 0..channels {
                            let mut s = E::ZERO;
                            for dx in 0..factor {
                                let j = j0 + dx * channels + c;
                                s = s.add(eq_v_hi_ref[j >> lo_v].mul(eq_v_lo_ref[j & mask_v]));
                            }
                            total = total.add(ew_row[k_off + c].mul(s));
                        }
                    }
                }
                if cur_hi != usize::MAX {
                    total = total.add(eq_v_hi_ref[cur_hi].mul(hi_acc));
                }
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

#[allow(clippy::too_many_arguments)]
fn build_q_t_downscale_window_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    eq_w_at: &impl Fn(usize) -> E,
    q_t: &mut [E],
) {
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_in = w_in * channels;
    let mut k = 0usize;
    for yo in 0..h_out {
        let iy0 = y0 + yo * factor;
        for xo in 0..w_out {
            let ix0 = x0 + xo * factor;
            for c in 0..channels {
                let ew = eq_w_at(k);
                for dy in 0..factor {
                    let row_base = (iy0 + dy) * row_in;
                    for dx in 0..factor {
                        q_t[row_base + (ix0 + dx) * channels + c] = ew;
                    }
                }
                k += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fext::{ExtAcc, Fq2};

    #[test]
    fn edit_descriptors_exact_relations_and_bounds() {
        // Verify exact no-wrap bounds for canonical 30 MP parameters.
        assert_eq!(max_abs_residual(1, 0), 255);
        assert_eq!(max_abs_residual(9, 4), 2_299);
        assert_eq!(max_abs_residual(100, 50), 25_550);
        assert_eq!(max_abs_residual(2_070_601, 1_035_300), 529_038_555);
        assert!(max_abs_residual(2_070_601, 1_035_300) < (P / 2) as u128);

        // Resize divisor exceeding no-wrap bound (D ≈ 4e16 => 255.5*D ≈ 1.02e19 > P/2) must fail.
        let nowrap_fail_resize = EditDesc::Resize {
            w_in: 8,
            h_in: 8,
            channels: 1,
            w_out: 200_000_000,
            h_out: 200_000_000,
        };
        assert!(max_abs_residual(nowrap_fail_resize.divisor(), nowrap_fail_resize.shift()) >= (P / 2) as u128);
        assert!(!nowrap_fail_resize.is_valid());
        let overflow_resize = EditDesc::Resize {
            w_in: 8,
            h_in: 8,
            channels: 1,
            w_out: 5_000_000_000,
            h_out: 5_000_000_000,
        };
        assert!(!overflow_resize.is_valid());
        assert!(!EditDesc::BoxBlur { w_in: 2, h_in: 5, channels: 3 }.is_valid());
        assert!(!EditDesc::Resize { w_in: 8, h_in: 8, channels: 3, w_out: 1, h_out: 4 }.is_valid());

        // Test all four edit descriptors on deterministic images, including extreme 0 and 255 inputs.
        let descs = [
            EditDesc::Crop { w_in: 13, h_in: 11, channels: 3, x0: 2, y0: 3, cw: 7, ch: 5 },
            EditDesc::Grayscale { w_in: 13, h_in: 11 },
            EditDesc::BoxBlur { w_in: 13, h_in: 11, channels: 3 },
            EditDesc::BoxBlur { w_in: 13, h_in: 11, channels: 1 },
            EditDesc::Resize { w_in: 13, h_in: 11, channels: 3, w_out: 7, h_out: 6 },
            EditDesc::Resize { w_in: 5, h_in: 4, channels: 1, w_out: 9, h_out: 7 }, // upscaling
            EditDesc::Resize { w_in: 6, h_in: 5, channels: 3, w_out: 2, h_out: 2 }, // D = 1 corner sample
        ];

        for (case_idx, desc) in descs.iter().enumerate() {
            assert!(desc.is_valid(), "desc {case_idx} should be valid");
            let n_v = desc.input_len().unwrap();
            let v_rand: Vec<u8> =
                (0..n_v).map(|i| ((i * 73 + case_idx * 19 + 11) & 0xff) as u8).collect();
            let v_zero = vec![0u8; n_v];
            let v_max = vec![255u8; n_v];

            for v in [&v_rand, &v_zero, &v_max] {
                let (w, rem) = desc.apply(v);
                assert!(desc.validate_no_wrap(&w));
                assert!(desc.check_exact_relation(v, &w, &rem));
                assert!(rem.iter().all(|&r| r < desc.divisor()));
            }
        }
    }

    #[test]
    fn eval_q_t_and_ones_match_dense_brute_force_all_four_edits() {
        use crate::sumcheck_ext::{mle_eval_field, mle_eval_u8_ext};
        use crate::xof::Shake256;

        let mut xof = Shake256::new();
        xof.absorb(b"edit-dense-bf-test");

        let descs = [
            EditDesc::Crop { w_in: 9, h_in: 7, channels: 3, x0: 2, y0: 1, cw: 5, ch: 4 },
            EditDesc::Grayscale { w_in: 9, h_in: 7 },
            EditDesc::BoxBlur { w_in: 9, h_in: 7, channels: 3 },
            EditDesc::Resize { w_in: 9, h_in: 7, channels: 3, w_out: 5, h_out: 4 },
            // Larger-than-threshold output to exercise multithreaded branches too.
            EditDesc::Grayscale { w_in: 72, h_in: 64 },
            EditDesc::BoxBlur { w_in: 40, h_in: 30, channels: 3 },
            EditDesc::Resize { w_in: 50, h_in: 40, channels: 3, w_out: 31, h_out: 25 },
        ];

        for desc in descs {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            // Check over both Fq2 and Fq4.
            let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
            let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
            let q_t2 = desc.build_q_t_table_ext(&rho_w2, ell_v);
            let dense2 = mle_eval_field(&q_t2, &sig_v2);
            assert_eq!(desc.eval_q_t_ext(&rho_w2, &sig_v2, 1), dense2);
            assert_eq!(desc.eval_q_t_ext(&rho_w2, &sig_v2, 4), dense2);

            let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
            let dense4 = mle_eval_field(&q_t4, &sig_v4);
            assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1), dense4);
            assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4), dense4);

            // Check `eval_mle_ones_ext` against brute-force MLE of the all-1s vector of length m_w.
            let ones_bytes = vec![1u8; m_w];
            assert_eq!(eval_mle_ones_ext(m_w, &rho_w2), mle_eval_u8_ext(&ones_bytes, &rho_w2));
            assert_eq!(eval_mle_ones_ext(m_w, &rho_w4), mle_eval_u8_ext(&ones_bytes, &rho_w4));

            // Check algebraic sum-check identity:
            // sum_j q_T[j] * v[j] == D * w~(rho_w) + rem~(rho_w) - shift * ones~(rho_w).
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);
            let (w, rem) = desc.apply(&v);
            let mut lhs = Fq4::ZERO;
            for (j, &vj) in v.iter().enumerate() {
                lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
            }
            let eq_w4 = eq_table_ext(&rho_w4);
            let mut rem_eval = Fq4::ZERO;
            for (k, &rk) in rem.iter().enumerate() {
                rem_eval = rem_eval.add(eq_w4[k].mul_f(F::from_u64(rk)));
            }
            let rhs = mle_eval_u8_ext(&w, &rho_w4)
                .mul_f(F::from_u64(desc.divisor()))
                .add(rem_eval)
                .sub(eval_mle_ones_ext(m_w, &rho_w4).mul_f(F::from_u64(desc.shift())));
            assert_eq!(lhs, rhs, "algebraic edit identity failed for {desc:?}");
        }
    }

    #[test]
    fn apply_with_threads_matches_serial_apply() {
        let mut xof = crate::xof::Shake256::new();
        xof.absorb(b"apply-with-threads-parity");
        let descs = [
            EditDesc::Crop { w_in: 64, h_in: 48, channels: 3, x0: 7, y0: 5, cw: 33, ch: 29 },
            EditDesc::Grayscale { w_in: 97, h_in: 65 },
            EditDesc::BoxBlur { w_in: 80, h_in: 60, channels: 3 },
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 1 },
            EditDesc::Resize { w_in: 80, h_in: 60, channels: 3, w_out: 41, h_out: 31 },
            EditDesc::Resize { w_in: 31, h_in: 23, channels: 3, w_out: 47, h_out: 37 },
            EditDesc::redact_black(64, 48, 3, 16, 12, 32, 24),
            EditDesc::Redact { w_in: 37, h_in: 29, channels: 3, x0: 5, y0: 4, rw: 13, rh: 11, color: 173 },
            EditDesc::Redact { w_in: 25, h_in: 19, channels: 1, x0: 0, y0: 0, rw: 25, rh: 19, color: 255 },
        ];
        for desc in descs {
            let mut v = vec![0u8; desc.input_len().unwrap()];
            xof.squeeze(&mut v);
            let (w_ref, r_ref) = desc.apply(&v);
            for &th in &[1usize, 3, 7] {
                let (w_par, r_par) = desc.apply_with_threads(&v, th);
                assert_eq!(w_par, w_ref, "w mismatch for {desc:?} th={th}");
                assert_eq!(r_par, r_ref, "rem mismatch for {desc:?} th={th}");
                let (w32, r32) = desc.apply_with_threads_as::<u32>(&v, th);
                assert_eq!(w32, w_ref, "w (u32) mismatch for {desc:?} th={th}");
                assert!(r32.iter().map(|&x| x as u64).eq(r_ref.iter().copied()));
                if desc.divisor() <= 256 {
                    let (w8, r8) = desc.apply_with_threads_as::<u8>(&v, th);
                    assert_eq!(w8, w_ref, "w (u8) mismatch for {desc:?} th={th}");
                    assert!(r8.iter().map(|&x| x as u64).eq(r_ref.iter().copied()));
                }
            }
        }
    }

    #[test]
    fn redact_validation_exact_relation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::{mle_eval_field, mle_eval_u8_ext};
        use crate::xof::Shake256;

        // Invalid geometries: empty box, out of bounds, overflow, zero dims.
        assert!(!EditDesc::redact_black(10, 10, 3, 2, 2, 0, 4).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 3, 2, 2, 4, 0).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 3, 7, 2, 4, 4).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 3, 2, 7, 4, 4).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 3, usize::MAX, 0, 1, 1).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 3, 0, usize::MAX, 1, 1).is_valid());
        assert!(!EditDesc::redact_black(0, 10, 3, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::redact_black(10, 0, 3, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::redact_black(10, 10, 0, 0, 0, 1, 1).is_valid());

        let mut xof = Shake256::new();
        xof.absorb(b"redact-unit-test");

        let cases = [
            EditDesc::redact_black(9, 7, 3, 2, 1, 5, 4),
            EditDesc::Redact { w_in: 9, h_in: 7, channels: 3, x0: 2, y0: 1, rw: 5, rh: 4, color: 173 },
            EditDesc::Redact { w_in: 8, h_in: 6, channels: 3, x0: 0, y0: 2, rw: 8, rh: 2, color: 255 }, // full-width band
            EditDesc::Redact { w_in: 5, h_in: 4, channels: 1, x0: 0, y0: 0, rw: 5, rh: 4, color: 42 },  // full image
            EditDesc::Redact { w_in: 1, h_in: 1, channels: 1, x0: 0, y0: 0, rw: 1, rh: 1, color: 99 },  // 1x1x1 (ell = 0)
            EditDesc::redact_black(13, 11, 1, 12, 10, 1, 1), // corner 1x1 pixel
        ];

        for (idx, desc) in cases.into_iter().enumerate() {
            assert!(desc.is_valid(), "redact case {idx} should be valid");
            assert_eq!(desc.divisor(), 1);
            assert_eq!(desc.shift(), 0);
            assert_eq!(desc.input_dims(), desc.output_dims());

            let n_v = desc.input_len().unwrap();
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);
            let (w, rem) = desc.apply(&v);
            assert!(rem.iter().all(|&r| r == 0));
            assert!(desc.validate_no_wrap(&w));
            assert!(desc.check_exact_relation(&v, &w, &rem));

            // Flipping one inside pixel must fail both validate_no_wrap and check_exact_relation.
            if let EditDesc::Redact { w_in, channels, x0, y0, .. } = desc {
                let mut bad_in = w.clone();
                let inside_idx = (y0 * w_in + x0) * channels;
                bad_in[inside_idx] ^= 1;
                assert!(!desc.validate_no_wrap(&bad_in));
                assert!(!desc.check_exact_relation(&v, &bad_in, &rem));
            }

            let base_ell = n_v.next_power_of_two().trailing_zeros() as usize;
            // Test ell_w == ell_v, ell_w < ell_v (padded camera layout), and ell_w > ell_v.
            for (ell_w, ell_v) in [(base_ell, base_ell), (base_ell, base_ell + 2), (base_ell + 1, base_ell)] {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let q_t2 = desc.build_q_t_table_ext(&rho_w2, ell_v);
                assert_eq!(desc.eval_q_t_ext(&rho_w2, &sig_v2, 1), mle_eval_field(&q_t2, &sig_v2));

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1), mle_eval_field(&q_t4, &sig_v4));
                assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4), mle_eval_field(&q_t4, &sig_v4));

                // Algebraic identity: sum_j q_T[j] * v[j] == w~(rho_w) - redact_offset~(rho_w).
                let mut lhs = Fq4::ZERO;
                for (j, &vj) in v.iter().enumerate() {
                    lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                }
                let rhs = mle_eval_u8_ext(&w, &rho_w4).sub(desc.eval_redact_offset_ext(&rho_w4));
                assert_eq!(lhs, rhs, "algebraic redact identity failed for case {idx}");
            }
        }
    }

    #[test]
    fn crop_redact_validation_exact_relation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::{mle_eval_field, mle_eval_u8_ext};
        use crate::xof::Shake256;

        // Invalid geometries: empty crop, crop out of bounds, empty box, box outside crop
        // (even when inside input!), overflow, zero dims.
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 0, 4, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 4, 0, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 7, 2, 4, 4, 0, 0, 2, 2).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 7, 4, 4, 0, 0, 2, 2).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 6, 6, 1, 1, 0, 2).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 6, 6, 1, 1, 2, 0).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 6, 6, 4, 1, 3, 2).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 2, 2, 6, 6, 1, 4, 2, 3).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, usize::MAX, 0, 1, 1, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 3, 0, 0, 4, 4, usize::MAX, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(0, 10, 3, 0, 0, 1, 1, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 0, 3, 0, 0, 1, 1, 0, 0, 1, 1).is_valid());
        assert!(!EditDesc::crop_redact_black(10, 10, 0, 0, 0, 1, 1, 0, 0, 1, 1).is_valid());

        let mut xof = Shake256::new();
        xof.absorb(b"crop-redact-unit-test");

        let cases = [
            // General interior crop + interior black box.
            EditDesc::crop_redact_black(13, 11, 3, 2, 3, 7, 5, 2, 1, 3, 2),
            // Non-zero constant colour.
            EditDesc::CropRedact {
                w_in: 13,
                h_in: 11,
                channels: 3,
                crop_x0: 2,
                crop_y0: 3,
                cw: 7,
                ch: 5,
                box_x0: 2,
                box_y0: 1,
                rw: 3,
                rh: 2,
                color: 173,
            },
            // Full-width band inside crop.
            EditDesc::CropRedact {
                w_in: 12,
                h_in: 9,
                channels: 3,
                crop_x0: 3,
                crop_y0: 1,
                cw: 6,
                ch: 6,
                box_x0: 0,
                box_y0: 2,
                rw: 6,
                rh: 2,
                color: 255,
            },
            // Left-aligned box inside crop.
            EditDesc::crop_redact_black(11, 8, 3, 1, 2, 8, 5, 0, 1, 3, 3),
            // Right-aligned box inside crop.
            EditDesc::crop_redact_black(11, 8, 3, 1, 2, 8, 5, 5, 1, 3, 3),
            // Entire crop redacted.
            EditDesc::CropRedact {
                w_in: 9,
                h_in: 7,
                channels: 1,
                crop_x0: 2,
                crop_y0: 1,
                cw: 4,
                ch: 3,
                box_x0: 0,
                box_y0: 0,
                rw: 4,
                rh: 3,
                color: 42,
            },
            // 1x1x1 crop inside larger image (ell_w = 0).
            EditDesc::CropRedact {
                w_in: 5,
                h_in: 4,
                channels: 1,
                crop_x0: 3,
                crop_y0: 2,
                cw: 1,
                ch: 1,
                box_x0: 0,
                box_y0: 0,
                rw: 1,
                rh: 1,
                color: 99,
            },
            // 1x1x1 input and crop (ell_v = ell_w = 0).
            EditDesc::CropRedact {
                w_in: 1,
                h_in: 1,
                channels: 1,
                crop_x0: 0,
                crop_y0: 0,
                cw: 1,
                ch: 1,
                box_x0: 0,
                box_y0: 0,
                rw: 1,
                rh: 1,
                color: 77,
            },
            // Full-width crop (delta constant across rows) + single-pixel box.
            EditDesc::crop_redact_black(10, 8, 1, 0, 2, 10, 5, 9, 4, 1, 1),
            // Large enough to exercise the multithreaded `eval_q_t_ext` branch (ch >= 64).
            EditDesc::CropRedact {
                w_in: 96,
                h_in: 80,
                channels: 3,
                crop_x0: 13,
                crop_y0: 7,
                cw: 64,
                ch: 68,
                box_x0: 17,
                box_y0: 19,
                rw: 23,
                rh: 29,
                color: 201,
            },
        ];

        for (idx, desc) in cases.into_iter().enumerate() {
            assert!(desc.is_valid(), "crop_redact case {idx} should be valid");
            assert_eq!(desc.divisor(), 1);
            assert_eq!(desc.shift(), 0);

            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);
            let (w, rem) = desc.apply(&v);
            assert_eq!(w.len(), m_w);
            assert!(rem.iter().all(|&r| r == 0));
            assert!(desc.validate_no_wrap(&w));
            assert!(desc.check_exact_relation(&v, &w, &rem));

            let (w_par, r_par) = desc.apply_with_threads(&v, 4);
            assert_eq!(w_par, w);
            assert_eq!(r_par, rem);

            // Composition check: apply(CropRedact) must equal Redact(Crop(v)).
            if let EditDesc::CropRedact {
                w_in,
                h_in,
                channels,
                crop_x0,
                crop_y0,
                cw,
                ch,
                box_x0,
                box_y0,
                rw,
                rh,
                color,
            } = desc
            {
                let crop_desc =
                    EditDesc::Crop { w_in, h_in, channels, x0: crop_x0, y0: crop_y0, cw, ch };
                let redact_desc = EditDesc::Redact {
                    w_in: cw,
                    h_in: ch,
                    channels,
                    x0: box_x0,
                    y0: box_y0,
                    rw,
                    rh,
                    color,
                };
                let (w_crop, _) = crop_desc.apply(&v);
                let (w_composed, _) = redact_desc.apply(&w_crop);
                assert_eq!(w, w_composed, "CropRedact must match Redact(Crop(v)) for case {idx}");

                // Flipping one inside pixel must fail both validate_no_wrap and check_exact_relation.
                let mut bad_in = w.clone();
                let inside_idx = (box_y0 * cw + box_x0) * channels;
                bad_in[inside_idx] ^= 1;
                assert!(!desc.validate_no_wrap(&bad_in));
                assert!(!desc.check_exact_relation(&v, &bad_in, &rem));
            }

            let base_ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            // Test natural (ell_w, ell_v), padded ell_v > ell_w, and ell_w > ell_v.
            let ell_pairs = if idx + 1 == cases.len() {
                vec![(base_ell_w, base_ell_v)]
            } else {
                vec![
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_v + 1, base_ell_v),
                ]
            };
            for (ell_w, ell_v) in ell_pairs {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let q_t2 = desc.build_q_t_table_ext(&rho_w2, ell_v);
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 1),
                    mle_eval_field(&q_t2, &sig_v2),
                    "Fq2 eval_q_t_ext mismatch for case {idx} (ell_w={ell_w}, ell_v={ell_v})"
                );

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                let dense4 = mle_eval_field(&q_t4, &sig_v4);
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    dense4,
                    "Fq4 eval_q_t_fq4 (1T) mismatch for case {idx} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4),
                    dense4,
                    "Fq4 eval_q_t_fq4 (4T) mismatch for case {idx} (ell_w={ell_w}, ell_v={ell_v})"
                );

                // Algebraic identity: sum_j q_T[j] * v[j] == w~(rho_w) - redact_offset~(rho_w).
                let mut lhs = Fq4::ZERO;
                for (j, &vj) in v.iter().enumerate() {
                    lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                }
                let rhs = mle_eval_u8_ext(&w, &rho_w4).sub(desc.eval_redact_offset_ext(&rho_w4));
                assert_eq!(lhs, rhs, "algebraic crop_redact identity failed for case {idx}");
            }
        }
    }

    /// Reference per-pixel evaluator for `BoxBlur` retained for differential testing and timing.
    fn eval_q_t_box_blur_ref<E: ExtField>(
        w_in: usize,
        h_in: usize,
        channels: usize,
        rho_w: &[E],
        sigma_v: &[E],
        threads: usize,
    ) -> E {
        let w_out = w_in - 2;
        let h_out = h_in - 2;
        let m_w = w_out * h_out * channels;
        let ell_w = rho_w.len();
        let ell_v = sigma_v.len();
        let lo_w = ell_w / 2;
        let block_w = 1usize << lo_w;
        let mask_w = block_w - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);

        let lo_v = ell_v / 2;
        let hi_v = ell_v - lo_v;
        let block_v = 1usize << lo_v;
        let mask_v = block_v - 1;
        let split_table_cost = block_v + (1usize << hi_v);
        let direct_cost = m_w.saturating_mul(9).saturating_mul(ell_v.max(1));
        let use_direct_v = direct_cost < split_table_cost;

        let eq_v_lo = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[..lo_v]) };
        let eq_v_hi = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[lo_v..]) };
        let eval_eq_v = |j: usize| -> E {
            if use_direct_v {
                eq_point_single_ext(sigma_v, j)
            } else {
                eq_v_hi[j >> lo_v].mul(eq_v_lo[j & mask_v])
            }
        };

        let row_out_len = w_out * channels;
        let row_in_len = w_in * channels;
        let c2 = 2 * channels;
        let eq_v_lo_blur3: Vec<E> = if !use_direct_v && block_v > c2 {
            (0..(block_v - c2))
                .map(|lo| eq_v_lo[lo].add(eq_v_lo[lo + channels]).add(eq_v_lo[lo + c2]))
                .collect()
        } else {
            Vec::new()
        };
        let blur3_ref = &eq_v_lo_blur3;

        let fill_row3 = |y: usize, dst: &mut [E]| {
            let j_row = y * row_in_len;
            if blur3_ref.is_empty() {
                for p in 0..row_out_len {
                    let j = j_row + p;
                    dst[p] = eval_eq_v(j).add(eval_eq_v(j + channels)).add(eval_eq_v(j + c2));
                }
                return;
            }
            let mut p = 0usize;
            while p < row_out_len {
                let j = j_row + p;
                let hi_j = j >> lo_v;
                let lo_j = j & mask_v;
                if lo_j + c2 >= block_v {
                    dst[p] = eval_eq_v(j).add(eval_eq_v(j + channels)).add(eval_eq_v(j + c2));
                    p += 1;
                    continue;
                }
                let seg = (row_out_len - p).min(block_v - c2 - lo_j);
                let hv = eq_v_hi[hi_j];
                for t in 0..seg {
                    dst[p + t] = hv.mul(blur3_ref[lo_j + t]);
                }
                p += seg;
            }
        };

        let eval_rows = |yo_lo: usize, yo_hi: usize| -> E {
            if yo_lo >= yo_hi {
                return E::ZERO;
            }
            let mut total = E::ZERO;
            let mut ring = [
                vec![E::ZERO; row_out_len],
                vec![E::ZERO; row_out_len],
                vec![E::ZERO; row_out_len],
            ];
            fill_row3(yo_lo, &mut ring[yo_lo % 3]);
            fill_row3(yo_lo + 1, &mut ring[(yo_lo + 1) % 3]);

            for yo in yo_lo..yo_hi {
                fill_row3(yo + 2, &mut ring[(yo + 2) % 3]);
                let r0 = &ring[0];
                let r1 = &ring[1];
                let r2 = &ring[2];
                let k_row = yo * row_out_len;
                let mut off = 0usize;
                while off < row_out_len {
                    let k = k_row + off;
                    let hi_k = k >> lo_w;
                    let lo_k = k & mask_w;
                    let seg = (row_out_len - off).min(block_w - lo_k);
                    let mut seg_sum = E::ZERO;
                    for t in 0..seg {
                        let p = off + t;
                        let sum9 = r0[p].add(r1[p]).add(r2[p]);
                        seg_sum = seg_sum.add(eq_w_lo[lo_k + t].mul(sum9));
                    }
                    total = total.add(eq_w_hi[hi_k].mul(seg_sum));
                    off += seg;
                }
            }
            total
        };

        let threads = threads.max(1);
        let workers = threads.min(h_out);
        if workers <= 1 || m_w < 2_048 {
            eval_rows(0, h_out)
        } else {
            let rows_per = h_out.div_ceil(workers);
            let mut acc = E::ZERO;
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for tid in 0..workers {
                    let lo = tid * rows_per;
                    if lo >= h_out {
                        break;
                    }
                    let hi = (lo + rows_per).min(h_out);
                    handles.push(scope.spawn(move || eval_rows(lo, hi)));
                }
                for h in handles {
                    acc = acc.add(h.join().unwrap());
                }
            });
            acc
        }
    }

    #[test]
    fn box_blur_eval_q_t_matches_reference_and_dense() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::xof::Shake256;

        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-eval-q-t-diff");

        // Cover minimal 3x3 edge blur, odd/prime widths & heights, 1-ch & 3-ch & 4-ch,
        // narrow/wide aspect ratios, power-of-2 boundaries, and multi-thread (h_out >= 64).
        let cases = [
            (3, 3, 1),   // 1x1 output (ell_w = 0), all 9 taps are edge pixels
            (3, 3, 3),   // 1x1 RGB output
            (4, 3, 1),   // 2x1 output
            (3, 4, 1),   // 1x2 output
            (5, 5, 1),   // 3x3 output
            (7, 5, 3),   // odd dims, 3-ch
            (11, 9, 1),  // odd dims, 1-ch
            (13, 17, 3), // tall odd, 3-ch
            (18, 10, 1), // w_out = 16 (power of 2)
            (18, 10, 3), // w_out = 16, 3-ch
            (35, 29, 3), // irregular medium
            (66, 3, 3),  // single-row wide blur (h_out = 1)
            (3, 71, 1),  // single-col tall blur (w_out = 1, h_out = 69 >= 64)
            (4, 70, 3),  // narrow tall RGB (h_out = 68 >= 64)
            (73, 69, 3), // multi-thread irregular RGB (h_out = 67 >= 64)
            (65, 67, 1), // multi-thread irregular 1-ch (h_out = 65 >= 64)
            (19, 13, 4), // 4-channel edge case (2*channels = 8)
        ];

        for (w_in, h_in, channels) in cases {
            let desc = EditDesc::BoxBlur { w_in, h_in, channels };
            assert!(desc.is_valid());
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let base_ell_v = eff_bit_len(n_v);
            let base_ell_w = eff_bit_len(m_w);

            // Check natural ell, padded ell_v > base, and padded ell_w > ell_v.
            let ell_pairs = if m_w > 2_000 {
                vec![(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 2)]
            } else {
                vec![
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_v + 1, base_ell_v),
                ]
            };

            for (ell_w, ell_v) in ell_pairs {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let ref2 = eval_q_t_box_blur_ref(w_in, h_in, channels, &rho_w2, &sig_v2, 1);
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 1),
                    ref2,
                    "Fq2 1T mismatch for {w_in}x{h_in}x{channels} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 4),
                    ref2,
                    "Fq2 4T mismatch for {w_in}x{h_in}x{channels} (ell_w={ell_w}, ell_v={ell_v})"
                );

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let ref4 = eval_q_t_box_blur_ref(w_in, h_in, channels, &rho_w4, &sig_v4, 1);
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    ref4,
                    "Fq4 1T mismatch for {w_in}x{h_in}x{channels} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4),
                    ref4,
                    "Fq4 4T mismatch for {w_in}x{h_in}x{channels} (ell_w={ell_w}, ell_v={ell_v})"
                );

                if n_v <= 2_048 {
                    let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                    assert_eq!(ref4, mle_eval_field(&q_t4, &sig_v4));
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_30mp_box_blur_old_vs_new() {
        use crate::xof::Shake256;
        use std::time::Instant;

        let desc = EditDesc::BoxBlur { w_in: 6000, h_in: 5000, channels: 3 };
        let ell_w = eff_bit_len(desc.output_len().unwrap());
        let ell_v = eff_bit_len(desc.input_len().unwrap());
        let mut xof = Shake256::new();
        xof.absorb(b"bench-30mp-blur");
        let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let sig_v: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();

        let t0 = Instant::now();
        let old_val = eval_q_t_box_blur_ref(6000, 5000, 3, &rho_w, &sig_v, 1);
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let new_val = desc.eval_q_t_fq4(&rho_w, &sig_v, 1);
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(old_val, new_val, "30 MP BoxBlur old vs new mismatch!");
        eprintln!(
            "30MP BoxBlur 1T: old={old_ms:.2} ms, new={new_ms:.2} ms, speedup={:.1}x",
            old_ms / new_ms
        );
    }

    /// Reference per-pixel evaluator for `Grayscale` retained for differential testing and timing.
    fn eval_q_t_grayscale_ref<E: ExtField>(
        w_in: usize,
        h_in: usize,
        rho_w: &[E],
        sigma_v: &[E],
        threads: usize,
    ) -> E {
        let m_w = w_in * h_in;
        let ell_w = rho_w.len();
        let ell_v = sigma_v.len();
        let lo_w = ell_w / 2;
        let block_w = 1usize << lo_w;
        let mask_w = block_w - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);

        let lo_v = ell_v / 2;
        let hi_v = ell_v - lo_v;
        let block_v = 1usize << lo_v;
        let mask_v = block_v - 1;
        let split_table_cost = block_v + (1usize << hi_v);
        let direct_cost = m_w.saturating_mul(3).saturating_mul(ell_v.max(1));
        let use_direct_v = direct_cost < split_table_cost;

        let eq_v_lo = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[..lo_v]) };
        let eq_v_hi = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[lo_v..]) };
        let eval_eq_v = |j: usize| -> E {
            if use_direct_v {
                eq_point_single_ext(sigma_v, j)
            } else {
                eq_v_hi[j >> lo_v].mul(eq_v_lo[j & mask_v])
            }
        };

        let eval_range = |k_lo: usize, k_hi: usize| -> E {
            let mut total = E::ZERO;
            if use_direct_v || block_v < 4 {
                let mut cur_hi = usize::MAX;
                let mut hi_acc = E::ZERO;
                for k in k_lo..k_hi {
                    let hi_k = k >> lo_w;
                    if hi_k != cur_hi {
                        if cur_hi != usize::MAX {
                            total = total.add(eq_w_hi[cur_hi].mul(hi_acc));
                            hi_acc = E::ZERO;
                        }
                        cur_hi = hi_k;
                    }
                    let base = 3 * k;
                    let mut row_acc = E::Acc::ZERO;
                    row_acc.mac_u8(eval_eq_v(base), 30);
                    row_acc.mac_u8(eval_eq_v(base + 1), 59);
                    row_acc.mac_u8(eval_eq_v(base + 2), 11);
                    hi_acc = hi_acc.add(eq_w_lo[k & mask_w].mul(row_acc.reduce()));
                }
                if cur_hi != usize::MAX {
                    total = total.add(eq_w_hi[cur_hi].mul(hi_acc));
                }
                return total;
            }

            let mut k = k_lo;
            while k < k_hi {
                let base = 3 * k;
                let hi_k = k >> lo_w;
                let lo_k = k & mask_w;
                let hi_j = base >> lo_v;
                let lo_j = base & mask_v;
                if lo_j + 2 >= block_v {
                    let mut row_acc = E::Acc::ZERO;
                    row_acc.mac_u8(eval_eq_v(base), 30);
                    row_acc.mac_u8(eval_eq_v(base + 1), 59);
                    row_acc.mac_u8(eval_eq_v(base + 2), 11);
                    let eq_w = eq_w_hi[hi_k].mul(eq_w_lo[lo_k]);
                    total = total.add(eq_w.mul(row_acc.reduce()));
                    k += 1;
                    continue;
                }
                let rem_v = (block_v - lo_j) / 3;
                let seg = (k_hi - k).min(block_w - lo_k).min(rem_v);
                let mut seg_sum = E::ZERO;
                let mut lj = lo_j;
                for t in 0..seg {
                    let mut row_acc = E::Acc::ZERO;
                    row_acc.mac_u8(eq_v_lo[lj], 30);
                    row_acc.mac_u8(eq_v_lo[lj + 1], 59);
                    row_acc.mac_u8(eq_v_lo[lj + 2], 11);
                    seg_sum = seg_sum.add(eq_w_lo[lo_k + t].mul(row_acc.reduce()));
                    lj += 3;
                }
                total = total.add(eq_w_hi[hi_k].mul(eq_v_hi[hi_j]).mul(seg_sum));
                k += seg;
            }
            total
        };

        let threads = threads.max(1);
        let workers = threads.min(m_w);
        if workers <= 1 || m_w < 4_096 {
            eval_range(0, m_w)
        } else {
            let chunk = m_w.div_ceil(workers);
            let mut acc = E::ZERO;
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for tid in 0..workers {
                    let lo = tid * chunk;
                    if lo >= m_w {
                        break;
                    }
                    let hi = (lo + chunk).min(m_w);
                    handles.push(scope.spawn(move || eval_range(lo, hi)));
                }
                for h in handles {
                    acc = acc.add(h.join().unwrap());
                }
            });
            acc
        }
    }

    #[test]
    fn grayscale_eval_q_t_matches_reference_and_dense() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::xof::Shake256;

        let mut xof = Shake256::new();
        xof.absorb(b"grayscale-eval-q-t-diff");

        let cases = [
            (1, 1),    // m_w = 1 (ell_w = 0)
            (2, 1),    // m_w = 2
            (1, 3),    // m_w = 3
            (2, 2),    // m_w = 4 (power of 2)
            (5, 1),    // m_w = 5
            (7, 3),    // odd prime dims
            (8, 8),    // exact power of 2
            (13, 17),  // irregular odd
            (31, 33),  // near 2^10
            (64, 64),  // 4096 (exact 2^12, crosses ref MT threshold)
            (73, 61),  // irregular > 4096
            (127, 97), // large prime pair
        ];

        for (w_in, h_in) in cases {
            let desc = EditDesc::Grayscale { w_in, h_in };
            assert!(desc.is_valid());
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let base_ell_v = eff_bit_len(n_v);
            let base_ell_w = eff_bit_len(m_w);

            let ell_pairs = if m_w > 2_000 {
                vec![(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 2)]
            } else {
                vec![
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_v + 1, base_ell_v),
                ]
            };

            for (ell_w, ell_v) in ell_pairs {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let ref2 = eval_q_t_grayscale_ref(w_in, h_in, &rho_w2, &sig_v2, 1);
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 1),
                    ref2,
                    "Fq2 1T mismatch for {w_in}x{h_in} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 4),
                    ref2,
                    "Fq2 4T mismatch for {w_in}x{h_in} (ell_w={ell_w}, ell_v={ell_v})"
                );

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let ref4 = eval_q_t_grayscale_ref(w_in, h_in, &rho_w4, &sig_v4, 1);
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    ref4,
                    "Fq4 1T mismatch for {w_in}x{h_in} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4),
                    ref4,
                    "Fq4 4T mismatch for {w_in}x{h_in} (ell_w={ell_w}, ell_v={ell_v})"
                );

                if n_v <= 2_048 {
                    let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                    assert_eq!(ref4, mle_eval_field(&q_t4, &sig_v4));
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_30mp_grayscale_old_vs_new() {
        use crate::xof::Shake256;
        use std::time::Instant;

        let desc = EditDesc::Grayscale { w_in: 6000, h_in: 5000 };
        let ell_w = eff_bit_len(desc.output_len().unwrap());
        let ell_v = eff_bit_len(desc.input_len().unwrap());
        let mut xof = Shake256::new();
        xof.absorb(b"bench-30mp-grayscale");
        let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let sig_v: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();

        let t0 = Instant::now();
        let old_val = eval_q_t_grayscale_ref(6000, 5000, &rho_w, &sig_v, 1);
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let new_val = desc.eval_q_t_fq4(&rho_w, &sig_v, 1);
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(old_val, new_val, "30 MP Grayscale old vs new mismatch!");
        eprintln!(
            "30MP Grayscale 1T: old={old_ms:.2} ms, new={new_ms:.4} ms, speedup={:.1}x",
            old_ms / new_ms
        );
    }

    /// Reference per-pixel evaluator for `Crop` retained for differential testing and timing.
    #[allow(clippy::too_many_arguments)]
    fn eval_q_t_crop_ref<E: ExtField>(
        w_in: usize,
        channels: usize,
        x0: usize,
        y0: usize,
        cw: usize,
        ch: usize,
        rho_w: &[E],
        sigma_v: &[E],
        threads: usize,
    ) -> E {
        let row_bytes = cw * channels;
        let m_w = ch * row_bytes;
        let ell_w = rho_w.len();
        let ell_v = sigma_v.len();
        let lo_w = ell_w / 2;
        let block_w = 1usize << lo_w;
        let mask_w = block_w - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);

        let lo_v = ell_v / 2;
        let hi_v = ell_v - lo_v;
        let block_v = 1usize << lo_v;
        let mask_v = block_v - 1;
        let split_table_cost = block_v + (1usize << hi_v);
        let direct_cost = m_w.saturating_mul(ell_v.max(1));
        let use_direct_v = direct_cost < split_table_cost;

        let eq_v_lo = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[..lo_v]) };
        let eq_v_hi = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[lo_v..]) };

        let eval_rows = |dy_lo: usize, dy_hi: usize| -> E {
            let mut total = E::ZERO;
            if use_direct_v {
                for dy in dy_lo..dy_hi {
                    let k_row = dy * row_bytes;
                    let j_row = ((y0 + dy) * w_in + x0) * channels;
                    for off in 0..row_bytes {
                        let k = k_row + off;
                        let eq_w = eq_w_hi[k >> lo_w].mul(eq_w_lo[k & mask_w]);
                        let eq_v = eq_point_single_ext(sigma_v, j_row + off);
                        total = total.add(eq_w.mul(eq_v));
                    }
                }
            } else {
                for dy in dy_lo..dy_hi {
                    let k_row = dy * row_bytes;
                    let j_row = ((y0 + dy) * w_in + x0) * channels;
                    let mut off = 0usize;
                    while off < row_bytes {
                        let k = k_row + off;
                        let j = j_row + off;
                        let hi_k = k >> lo_w;
                        let lo_k = k & mask_w;
                        let hi_j = j >> lo_v;
                        let lo_j = j & mask_v;
                        let seg = (row_bytes - off).min(block_w - lo_k).min(block_v - lo_j);
                        let mut seg_sum = E::ZERO;
                        for (&ew, &ev) in
                            eq_w_lo[lo_k..lo_k + seg].iter().zip(eq_v_lo[lo_j..lo_j + seg].iter())
                        {
                            seg_sum = seg_sum.add(ew.mul(ev));
                        }
                        total = total.add(eq_w_hi[hi_k].mul(eq_v_hi[hi_j]).mul(seg_sum));
                        off += seg;
                    }
                }
            }
            total
        };

        let threads = threads.max(1);
        let workers = threads.min(ch);
        if workers <= 1 || m_w < 8_192 {
            eval_rows(0, ch)
        } else {
            let rows_per = ch.div_ceil(workers);
            let mut acc = E::ZERO;
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for tid in 0..workers {
                    let lo = tid * rows_per;
                    if lo >= ch {
                        break;
                    }
                    let hi = (lo + rows_per).min(ch);
                    handles.push(scope.spawn(move || eval_rows(lo, hi)));
                }
                for h in handles {
                    acc = acc.add(h.join().unwrap());
                }
            });
            acc
        }
    }

    #[test]
    fn crop_eval_q_t_matches_reference_and_dense() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::xof::Shake256;

        let mut xof = Shake256::new();
        xof.absorb(b"crop-eval-q-t-diff");

        let cases = [
            // (w_in, h_in, channels, x0, y0, cw, ch)
            (1, 1, 1, 0, 0, 1, 1),        // 1x1x1 full identity (ell = 0)
            (5, 4, 1, 3, 2, 1, 1),        // 1x1x1 interior pixel (ell_w = 0)
            (8, 8, 1, 0, 0, 8, 8),        // exact power-of-2 full identity (count == 2^ell)
            (13, 11, 3, 0, 3, 13, 5),     // full-width horizontal band (y0 > 0)
            (11, 9, 1, 0, 0, 11, 7),      // full-width top band (1-ch)
            (13, 11, 3, 2, 3, 7, 5),      // odd interior RGB
            (13, 11, 1, 5, 4, 3, 6),      // odd interior 1-ch
            (17, 13, 3, 16, 12, 1, 1),    // bottom-right corner RGB
            (16, 16, 1, 4, 4, 8, 8),      // power-of-2 sub-crop
            (80, 75, 3, 11, 7, 53, 67),   // multi-thread irregular RGB (ch >= 64)
            (73, 71, 1, 9, 3, 41, 65),    // multi-thread irregular 1-ch (ch >= 64)
            (100, 3, 3, 7, 1, 83, 1),     // single-row wide crop
            (3, 80, 1, 1, 5, 1, 70),      // single-col tall crop (ch >= 64)
        ];

        for (w_in, h_in, channels, x0, y0, cw, ch) in cases {
            let desc = EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch };
            assert!(desc.is_valid());
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let base_ell_v = eff_bit_len(n_v);
            let base_ell_w = eff_bit_len(m_w);

            let ell_pairs = if m_w > 2_000 {
                vec![(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 2)]
            } else {
                vec![
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_v + 1, base_ell_v),
                ]
            };

            for (ell_w, ell_v) in ell_pairs {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let ref2 = eval_q_t_crop_ref(w_in, channels, x0, y0, cw, ch, &rho_w2, &sig_v2, 1);
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 1),
                    ref2,
                    "Fq2 1T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 4),
                    ref2,
                    "Fq2 4T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let ref4 = eval_q_t_crop_ref(w_in, channels, x0, y0, cw, ch, &rho_w4, &sig_v4, 1);
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    ref4,
                    "Fq4 1T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4),
                    ref4,
                    "Fq4 4T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );

                if n_v <= 2_048 {
                    let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                    assert_eq!(ref4, mle_eval_field(&q_t4, &sig_v4));
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_30mp_crop_old_vs_new() {
        use crate::xof::Shake256;
        use std::time::Instant;

        let desc = EditDesc::Crop {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            x0: 1488,
            y0: 1248,
            cw: 3008,
            ch: 2512,
        };
        let ell_w = eff_bit_len(desc.output_len().unwrap());
        let ell_v = eff_bit_len(desc.input_len().unwrap());
        let mut xof = Shake256::new();
        xof.absorb(b"bench-30mp-crop");
        let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let sig_v: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();

        let t0 = Instant::now();
        let old_val = eval_q_t_crop_ref(6000, 3, 1488, 1248, 3008, 2512, &rho_w, &sig_v, 1);
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let new_val = desc.eval_q_t_fq4(&rho_w, &sig_v, 1);
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(old_val, new_val, "30 MP Crop old vs new mismatch!");
        eprintln!(
            "30MP Crop 1T: old={old_ms:.2} ms, new={new_ms:.2} ms, speedup={:.1}x",
            old_ms / new_ms
        );
    }

    /// Reference per-pixel evaluator for `Resize` retained for differential testing and timing.
    #[allow(clippy::too_many_arguments)]
    fn eval_q_t_resize_ref<E: ExtField>(
        w_in: usize,
        h_in: usize,
        channels: usize,
        w_out: usize,
        h_out: usize,
        rho_w: &[E],
        sigma_v: &[E],
        threads: usize,
    ) -> E {
        let dx = (w_out - 1) as u64;
        let dy = (h_out - 1) as u64;
        let divisor = dx * dy;
        let row_out_len = w_out * channels;
        let m_w = h_out * row_out_len;
        let ell_w = rho_w.len();
        let ell_v = sigma_v.len();
        let lo_w = ell_w / 2;
        let mask_w = (1usize << lo_w) - 1;
        let eq_w_lo = eq_table_ext(&rho_w[..lo_w]);
        let eq_w_hi = eq_table_ext(&rho_w[lo_w..]);

        let lo_v = ell_v / 2;
        let hi_v = ell_v - lo_v;
        let block_v = 1usize << lo_v;
        let mask_v = block_v - 1;
        let split_table_cost = block_v + (1usize << hi_v);
        let direct_cost = m_w.saturating_mul(4).saturating_mul(ell_v.max(1));
        let use_direct_v = direct_cost < split_table_cost;

        let eq_v_lo = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[..lo_v]) };
        let eq_v_hi = if use_direct_v { Vec::new() } else { eq_table_ext(&sigma_v[lo_v..]) };
        let eval_eq_v = |j: usize| -> E {
            if use_direct_v {
                eq_point_single_ext(sigma_v, j)
            } else {
                eq_v_hi[j >> lo_v].mul(eq_v_lo[j & mask_v])
            }
        };

        let use_acc = divisor < (1u64 << 60);
        let x_table: Vec<(usize, usize, u64, u64)> = (0..w_out)
            .map(|xp| {
                let nx = (xp as u64) * ((w_in - 1) as u64);
                let x0 = (nx / dx) as usize;
                let ax = nx % dx;
                let x1 = (x0 + 1).min(w_in - 1);
                (x0 * channels, x1 * channels, dx - ax, ax)
            })
            .collect();
        let x_ref = &x_table;

        let eval_rows = |yp_lo: usize, yp_hi: usize| -> E {
            let mut total = E::ZERO;
            for yp in yp_lo..yp_hi {
                let ny = (yp as u64) * ((h_in - 1) as u64);
                let y0 = (ny / dy) as usize;
                let ay = ny % dy;
                let y1 = (y0 + 1).min(h_in - 1);
                let wy0 = dy - ay;
                let wy1 = ay;
                let row0_base = y0 * w_in * channels;
                let row1_base = y1 * w_in * channels;

                let mut k = yp * row_out_len;
                let mut cur_hi_k = usize::MAX;
                let mut hi_k_acc = E::ZERO;

                for &(x0c, x1c, wx0, wx1) in x_ref {
                    let w00 = wx0 * wy0;
                    let w10 = wx1 * wy0;
                    let w01 = wx0 * wy1;
                    let w11 = wx1 * wy1;

                    let b00 = row0_base + x0c;
                    let b10 = row0_base + x1c;
                    let b01 = row1_base + x0c;
                    let b11 = row1_base + x1c;

                    for c in 0..channels {
                        let row_val = if !use_direct_v && use_acc {
                            let j00 = b00 + c;
                            let j10 = b10 + c;
                            let top = if w00 == 0 && w10 == 0 {
                                E::ZERO
                            } else if w10 == 0 {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j00 & mask_v], w00);
                                eq_v_hi[j00 >> lo_v].mul(acc.reduce())
                            } else if w00 == 0 {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j10 & mask_v], w10);
                                eq_v_hi[j10 >> lo_v].mul(acc.reduce())
                            } else if (j00 >> lo_v) == (j10 >> lo_v) {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j00 & mask_v], w00);
                                acc.mac_small(eq_v_lo[j10 & mask_v], w10);
                                eq_v_hi[j00 >> lo_v].mul(acc.reduce())
                            } else {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eval_eq_v(j00), w00);
                                acc.mac_small(eval_eq_v(j10), w10);
                                acc.reduce()
                            };

                            let j01 = b01 + c;
                            let j11 = b11 + c;
                            let bot = if w01 == 0 && w11 == 0 {
                                E::ZERO
                            } else if w11 == 0 {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j01 & mask_v], w01);
                                eq_v_hi[j01 >> lo_v].mul(acc.reduce())
                            } else if w01 == 0 {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j11 & mask_v], w11);
                                eq_v_hi[j11 >> lo_v].mul(acc.reduce())
                            } else if (j01 >> lo_v) == (j11 >> lo_v) {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eq_v_lo[j01 & mask_v], w01);
                                acc.mac_small(eq_v_lo[j11 & mask_v], w11);
                                eq_v_hi[j01 >> lo_v].mul(acc.reduce())
                            } else {
                                let mut acc = E::Acc::ZERO;
                                acc.mac_small(eval_eq_v(j01), w01);
                                acc.mac_small(eval_eq_v(j11), w11);
                                acc.reduce()
                            };
                            top.add(bot)
                        } else if use_acc {
                            let mut acc = E::Acc::ZERO;
                            if w00 != 0 {
                                acc.mac_small(eval_eq_v(b00 + c), w00);
                            }
                            if w10 != 0 {
                                acc.mac_small(eval_eq_v(b10 + c), w10);
                            }
                            if w01 != 0 {
                                acc.mac_small(eval_eq_v(b01 + c), w01);
                            }
                            if w11 != 0 {
                                acc.mac_small(eval_eq_v(b11 + c), w11);
                            }
                            acc.reduce()
                        } else {
                            let mut val = E::ZERO;
                            if w00 != 0 {
                                val = val.add(eval_eq_v(b00 + c).mul_f(F::from_u64(w00)));
                            }
                            if w10 != 0 {
                                val = val.add(eval_eq_v(b10 + c).mul_f(F::from_u64(w10)));
                            }
                            if w01 != 0 {
                                val = val.add(eval_eq_v(b01 + c).mul_f(F::from_u64(w01)));
                            }
                            if w11 != 0 {
                                val = val.add(eval_eq_v(b11 + c).mul_f(F::from_u64(w11)));
                            }
                            val
                        };

                        let hi_k = k >> lo_w;
                        if hi_k != cur_hi_k {
                            if cur_hi_k != usize::MAX {
                                total = total.add(eq_w_hi[cur_hi_k].mul(hi_k_acc));
                                hi_k_acc = E::ZERO;
                            }
                            cur_hi_k = hi_k;
                        }
                        hi_k_acc = hi_k_acc.add(eq_w_lo[k & mask_w].mul(row_val));
                        k += 1;
                    }
                }
                if cur_hi_k != usize::MAX {
                    total = total.add(eq_w_hi[cur_hi_k].mul(hi_k_acc));
                }
            }
            total
        };

        let threads = threads.max(1);
        let workers = threads.min(h_out);
        if workers <= 1 || m_w < 2_048 {
            eval_rows(0, h_out)
        } else {
            let rows_per = h_out.div_ceil(workers);
            let mut acc = E::ZERO;
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for tid in 0..workers {
                    let lo = tid * rows_per;
                    if lo >= h_out {
                        break;
                    }
                    let hi = (lo + rows_per).min(h_out);
                    handles.push(scope.spawn(move || eval_rows(lo, hi)));
                }
                for h in handles {
                    acc = acc.add(h.join().unwrap());
                }
            });
            acc
        }
    }

    #[test]
    fn resize_eval_q_t_matches_reference_and_dense() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::xof::Shake256;

        let mut xof = Shake256::new();
        xof.absorb(b"resize-eval-q-t-diff");

        let cases = [
            // (w_in, h_in, channels, w_out, h_out)
            (1, 1, 1, 2, 2),     // degenerate 1x1x1 input (ell_v = 0)
            (1, 1, 3, 2, 2),     // 1x1 RGB upscale
            (6, 5, 3, 2, 2),     // D = 1 corner sample
            (16, 16, 1, 8, 8),   // pure power-of-2 downscale (1 pair)
            (8, 8, 1, 16, 16),   // pure power-of-2 upscale (1 pair)
            (32, 24, 3, 16, 12), // aligned RGB downscale (3x3 pairs)
            (13, 11, 3, 7, 5),   // odd prime downscale (p_w = p_v = 0)
            (7, 5, 1, 13, 11),   // odd prime upscale 1-ch
            (24, 15, 3, 13, 9),  // even in, odd out
            (15, 13, 3, 16, 10), // odd in, even out
            (64, 48, 3, 40, 36), // multi-thread even RGB (h_out >= 32)
            (53, 47, 3, 41, 35), // multi-thread odd RGB (h_out >= 32, p_w = p_v = 0)
            (64, 48, 1, 48, 40), // multi-thread 1-ch
        ];

        for (w_in, h_in, channels, w_out, h_out) in cases {
            let desc = EditDesc::Resize { w_in, h_in, channels, w_out, h_out };
            assert!(desc.is_valid());
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let base_ell_v = eff_bit_len(n_v);
            let base_ell_w = eff_bit_len(m_w);

            let ell_pairs = if m_w > 2_000 {
                vec![(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 2)]
            } else {
                vec![
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_w.max(base_ell_v) + 1, base_ell_v.max(base_ell_w)),
                ]
            };

            for (ell_w, ell_v) in ell_pairs {
                let rho_w2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig_v2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let ref2 = eval_q_t_resize_ref(
                    w_in, h_in, channels, w_out, h_out, &rho_w2, &sig_v2, 1,
                );
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 1),
                    ref2,
                    "Fq2 1T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_ext(&rho_w2, &sig_v2, 4),
                    ref2,
                    "Fq2 4T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );

                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let ref4 = eval_q_t_resize_ref(
                    w_in, h_in, channels, w_out, h_out, &rho_w4, &sig_v4, 1,
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    ref4,
                    "Fq4 1T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4),
                    ref4,
                    "Fq4 4T mismatch for {desc:?} (ell_w={ell_w}, ell_v={ell_v})"
                );

                if n_v <= 2_048 && m_w <= 2_048 {
                    let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                    assert_eq!(ref4, mle_eval_field(&q_t4, &sig_v4));
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_30mp_resize_old_vs_new() {
        use crate::xof::Shake256;
        use std::time::Instant;

        let desc = EditDesc::Resize {
            w_in: 6000,
            h_in: 5000,
            channels: 3,
            w_out: 1920,
            h_out: 1080,
        };
        let ell_w = eff_bit_len(desc.output_len().unwrap());
        let ell_v = eff_bit_len(desc.input_len().unwrap());
        let mut xof = Shake256::new();
        xof.absorb(b"bench-30mp-resize");
        let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        let sig_v: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();

        let t0 = Instant::now();
        let old_val = eval_q_t_resize_ref(6000, 5000, 3, 1920, 1080, &rho_w, &sig_v, 1);
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let new_val = desc.eval_q_t_fq4(&rho_w, &sig_v, 1);
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(old_val, new_val, "30 MP Resize old vs new mismatch!");
        eprintln!(
            "30MP Resize (6000x5000->1920x1080) 1T: old={old_ms:.2} ms, new={new_ms:.2} ms, speedup={:.1}x",
            old_ms / new_ms
        );
    }

    #[test]
    fn downscale2x_reference_output_validation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::{mle_eval_field, mle_eval_u8_ext};
        use crate::xof::Shake256;

        // Invalid geometries: odd dimensions, zero dimensions, zero channels.
        assert!(!EditDesc::Downscale2x { w_in: 0, h_in: 4, channels: 3 }.is_valid());
        assert!(!EditDesc::Downscale2x { w_in: 4, h_in: 0, channels: 3 }.is_valid());
        assert!(!EditDesc::Downscale2x { w_in: 4, h_in: 4, channels: 0 }.is_valid());
        assert!(!EditDesc::Downscale2x { w_in: 3, h_in: 4, channels: 3 }.is_valid());
        assert!(!EditDesc::Downscale2x { w_in: 4, h_in: 5, channels: 3 }.is_valid());
        assert!(!EditDesc::Downscale2x { w_in: 1, h_in: 2, channels: 1 }.is_valid());

        // Direct reference implementation of floor((sum of 2x2 block + 2) / 4).
        let ref_downscale2x = |v: &[u8], w_in: usize, h_in: usize, channels: usize| -> Vec<u8> {
            let w_out = w_in / 2;
            let h_out = h_in / 2;
            let mut out = Vec::with_capacity(w_out * h_out * channels);
            for yo in 0..h_out {
                for xo in 0..w_out {
                    for c in 0..channels {
                        let s = (v[((2 * yo) * w_in + (2 * xo)) * channels + c] as u32)
                            + (v[((2 * yo) * w_in + (2 * xo + 1)) * channels + c] as u32)
                            + (v[((2 * yo + 1) * w_in + (2 * xo)) * channels + c] as u32)
                            + (v[((2 * yo + 1) * w_in + (2 * xo + 1)) * channels + c] as u32);
                        out.push(((s + 2) / 4) as u8);
                    }
                }
            }
            out
        };

        let mut xof = Shake256::new();
        xof.absorb(b"downscale2x-unit-test");

        // Cover minimal 2x2 (1-ch ell_w=0, 3-ch), rectangular, odd-output, power-of-2,
        // 4-channel, and multithreaded (h_out >= 64) geometries.
        let cases = [
            (2, 2, 1),
            (2, 2, 3),
            (4, 2, 3),
            (2, 4, 3),
            (6, 4, 3),
            (10, 8, 1),
            (14, 18, 3),
            (16, 16, 3),
            (18, 12, 4),
            (34, 26, 3),
            (140, 130, 3), // h_out = 65 >= 64 (multithreaded RGB)
            (130, 132, 1), // h_out = 66 >= 64 (multithreaded 1-ch)
        ];

        for (w_in, h_in, channels) in cases {
            let desc = EditDesc::Downscale2x { w_in, h_in, channels };
            assert!(desc.is_valid(), "expected valid {desc:?}");
            assert_eq!(desc.divisor(), 4);
            assert_eq!(desc.shift(), 2);
            assert_eq!(desc.input_dims(), (w_in, h_in, channels));
            assert_eq!(desc.output_dims(), (w_in / 2, h_in / 2, channels));

            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let mut v_rand = vec![0u8; n_v];
            xof.squeeze(&mut v_rand);
            let v_zero = vec![0u8; n_v];
            let v_max = vec![255u8; n_v];

            for v in [&v_rand, &v_zero, &v_max] {
                let (w, rem) = desc.apply(v);
                assert_eq!(w, ref_downscale2x(v, w_in, h_in, channels));
                assert!(rem.iter().all(|&r| r < 4));
                assert!(desc.validate_no_wrap(&w));
                assert!(desc.check_exact_relation(v, &w, &rem));
            }

            // Thread parity on random input.
            let (w_ref, r_ref) = desc.apply(&v_rand);
            for &th in &[1usize, 3, 7] {
                let (w_par, r_par) = desc.apply_with_threads(&v_rand, th);
                assert_eq!(w_par, w_ref);
                assert_eq!(r_par, r_ref);
            }

            // Tampering one output byte must fail exact relation.
            let mut bad_w = w_ref.clone();
            bad_w[0] ^= 1;
            assert!(!desc.check_exact_relation(&v_rand, &bad_w, &r_ref));

            // Check eval_q_t_ext against dense build_q_t_table_ext on smaller sizes and
            // algebraic SC1 identity.
            if n_v <= 4_096 {
                let base_ell_v = eff_bit_len(n_v);
                let base_ell_w = eff_bit_len(m_w);
                for (ell_w, ell_v) in [
                    (base_ell_w, base_ell_v),
                    (base_ell_w, base_ell_v + 2),
                    (base_ell_v + 1, base_ell_v),
                ] {
                    let rho_w2: Vec<Fq2> =
                        (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                    let sig_v2: Vec<Fq2> =
                        (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                    let q_t2 = desc.build_q_t_table_ext(&rho_w2, ell_v);
                    let dense2 = mle_eval_field(&q_t2, &sig_v2);
                    assert_eq!(desc.eval_q_t_ext(&rho_w2, &sig_v2, 1), dense2);
                    assert_eq!(desc.eval_q_t_ext(&rho_w2, &sig_v2, 4), dense2);

                    let rho_w4: Vec<Fq4> =
                        (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                    let sig_v4: Vec<Fq4> =
                        (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                    let q_t4 = desc.build_q_t_table_ext(&rho_w4, ell_v);
                    let dense4 = mle_eval_field(&q_t4, &sig_v4);
                    assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1), dense4);
                    assert_eq!(desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4), dense4);

                    // Algebraic SC1 identity:
                    // sum_j q_T[j] * v[j] == 4 * w~(rho_w) + rem~(rho_w) - 2 * ones~(rho_w).
                    let mut lhs = Fq4::ZERO;
                    for (j, &vj) in v_rand.iter().enumerate() {
                        lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                    }
                    let eq_w4 = eq_table_ext(&rho_w4);
                    let mut rem_eval = Fq4::ZERO;
                    for (k, &rk) in r_ref.iter().enumerate() {
                        rem_eval = rem_eval.add(eq_w4[k].mul_f(F::from_u64(rk)));
                    }
                    let rhs = mle_eval_u8_ext(&w_ref, &rho_w4)
                        .mul_f(F::from_u64(4))
                        .add(rem_eval)
                        .sub(eval_mle_ones_ext(m_w, &rho_w4).mul_f(F::from_u64(2)));
                    assert_eq!(lhs, rhs, "algebraic downscale2x identity failed for {desc:?}");
                }
            } else {
                // Multithreaded large case: verify 1T vs 4T parity.
                let ell_v = eff_bit_len(n_v);
                let ell_w = eff_bit_len(m_w);
                let rho_w4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig_v4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                assert_eq!(
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 1),
                    desc.eval_q_t_fq4(&rho_w4, &sig_v4, 4)
                );
            }
        }

        // Exhaustive rounding boundary check on a 2x2x1 block for sums mod 4 in {0, 1, 2, 3}.
        let d2 = EditDesc::Downscale2x { w_in: 2, h_in: 2, channels: 1 };
        for (block, exp_w, exp_rem) in [
            ([0u8, 0, 0, 0], 0u8, 2u64),
            ([1, 0, 0, 0], 0, 3),
            ([1, 1, 0, 0], 1, 0),
            ([1, 1, 1, 0], 1, 1),
            ([1, 1, 1, 1], 1, 2),
            ([255, 255, 255, 254], 255, 1),
            ([255, 255, 255, 255], 255, 2),
        ] {
            let (w, rem) = d2.apply(&block);
            assert_eq!(w, vec![exp_w]);
            assert_eq!(rem, vec![exp_rem]);
            assert!(d2.check_exact_relation(&block, &w, &rem));
        }
    }

    /// Naive explicit sparse matrix `T` (one row of `(col_j, weight)` entries per output byte `k`),
    /// constructed directly from each new edit's mathematical definition for brute-force testing.
    fn explicit_matrix_t(desc: &EditDesc) -> Vec<Vec<(usize, u64)>> {
        let m_w = desc.output_len().unwrap();
        let mut rows = Vec::with_capacity(m_w);
        match *desc {
            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                let (w_out, h_out) = match rot {
                    90 | 270 => (ch, cw),
                    180 => (cw, ch),
                    _ => panic!("invalid rot"),
                };
                for yp in 0..h_out {
                    for xp in 0..w_out {
                        let (cx, cy) = match rot {
                            90 => (yp, ch - 1 - xp),
                            180 => (cw - 1 - xp, ch - 1 - yp),
                            270 => (cw - 1 - yp, xp),
                            _ => unreachable!(),
                        };
                        let base = ((y0 + cy) * w_in + (x0 + cx)) * channels;
                        for c in 0..channels {
                            rows.push(vec![(base + c, 1)]);
                        }
                    }
                }
            }
            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                let w_out = w_in / factor;
                let h_out = h_in / factor;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let mut r = Vec::with_capacity(factor * factor);
                            for dy in 0..factor {
                                for dx in 0..factor {
                                    let j = ((yo * factor + dy) * w_in + (xo * factor + dx))
                                        * channels
                                        + c;
                                    r.push((j, 1));
                                }
                            }
                            rows.push(r);
                        }
                    }
                }
            }
            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                for dy in 0..ch {
                    for cx in 0..cw {
                        let base = ((y0 + dy) * w_in + (x0 + cx)) * 3;
                        rows.push(vec![(base, 30), (base + 1, 59), (base + 2, 11)]);
                    }
                }
            }
            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                for yo in 0..(ch - 2) {
                    for xo in 0..(cw - 2) {
                        for c in 0..channels {
                            let mut r = Vec::with_capacity(9);
                            for dy in 0..3 {
                                for dx in 0..3 {
                                    let j = ((y0 + yo + dy) * w_in + (x0 + xo + dx)) * channels + c;
                                    r.push((j, 1));
                                }
                            }
                            rows.push(r);
                        }
                    }
                }
            }
            EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
                let dx = (w_out - 1) as u64;
                let dy = (h_out - 1) as u64;
                for yp in 0..h_out {
                    let ny = (yp as u64) * ((ch - 1) as u64);
                    let sy0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let sy1 = (sy0 + 1).min(ch - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    for xp in 0..w_out {
                        let nx = (xp as u64) * ((cw - 1) as u64);
                        let sx0 = (nx / dx) as usize;
                        let ax = nx % dx;
                        let sx1 = (sx0 + 1).min(cw - 1);
                        let wx0 = dx - ax;
                        let wx1 = ax;
                        let b00 = ((y0 + sy0) * w_in + (x0 + sx0)) * channels;
                        let b10 = ((y0 + sy0) * w_in + (x0 + sx1)) * channels;
                        let b01 = ((y0 + sy1) * w_in + (x0 + sx0)) * channels;
                        let b11 = ((y0 + sy1) * w_in + (x0 + sx1)) * channels;
                        for c in 0..channels {
                            let mut r = Vec::with_capacity(4);
                            for (j, w) in [
                                (b00 + c, wx0 * wy0),
                                (b10 + c, wx1 * wy0),
                                (b01 + c, wx0 * wy1),
                                (b11 + c, wx1 * wy1),
                            ] {
                                if w != 0 {
                                    r.push((j, w));
                                }
                            }
                            rows.push(r);
                        }
                    }
                }
            }
            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                let w_out = cw / factor;
                let h_out = ch / factor;
                for yo in 0..h_out {
                    for xo in 0..w_out {
                        for c in 0..channels {
                            let mut r = Vec::with_capacity(factor * factor);
                            for dy in 0..factor {
                                for dx in 0..factor {
                                    let j = ((y0 + yo * factor + dy) * w_in
                                        + (x0 + xo * factor + dx))
                                        * channels
                                        + c;
                                    r.push((j, 1));
                                }
                            }
                            rows.push(r);
                        }
                    }
                }
            }
            _ => panic!("explicit_matrix_t only used for new edits"),
        }
        assert_eq!(rows.len(), m_w);
        rows
    }

    fn assert_explicit_t_matches<E: ExtField>(
        desc: &EditDesc,
        rows: &[Vec<(usize, u64)>],
        rho_w: &[E],
        sigma_v: &[E],
    ) {
        let ell_v = sigma_v.len();
        let eq_w = eq_table_ext(rho_w);
        let eq_v = eq_table_ext(sigma_v);

        let mut expected_q_t = vec![E::ZERO; 1usize << ell_v];
        let mut expected_eval = E::ZERO;
        for (k, row) in rows.iter().enumerate() {
            let ew = eq_w[k];
            let mut row_v = E::ZERO;
            for &(j, wt) in row {
                let fw = F::from_u64(wt);
                expected_q_t[j] = expected_q_t[j].add(ew.mul_f(fw));
                row_v = row_v.add(eq_v[j].mul_f(fw));
            }
            expected_eval = expected_eval.add(ew.mul(row_v));
        }

        let got_q_t = desc.build_q_t_table_ext(rho_w, ell_v);
        assert_eq!(got_q_t, expected_q_t, "build_q_t_table_ext mismatch for {desc:?}");
        assert_eq!(
            desc.eval_q_t_ext(rho_w, sigma_v, 1),
            expected_eval,
            "eval_q_t_ext(1) mismatch for {desc:?}"
        );
        assert_eq!(
            desc.eval_q_t_ext(rho_w, sigma_v, 4),
            expected_eval,
            "eval_q_t_ext(4) mismatch for {desc:?}"
        );
    }

    /// Naive single-step 90° clockwise rotation of a `w x h x channels` image.
    fn naive_rot90_cw(img: &[u8], w: usize, h: usize, channels: usize) -> (Vec<u8>, usize, usize) {
        let w_out = h;
        let h_out = w;
        let mut out = vec![0u8; w_out * h_out * channels];
        for yp in 0..h_out {
            for xp in 0..w_out {
                let src = ((h - 1 - xp) * w + yp) * channels;
                let dst = (yp * w_out + xp) * channels;
                out[dst..dst + channels].copy_from_slice(&img[src..src + channels]);
            }
        }
        (out, w_out, h_out)
    }

    #[test]
    fn crop_rotate_validation_exact_relation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::mle_eval_u8_ext;
        use crate::xof::Shake256;

        // Invalid rotation angles and out-of-bounds geometries.
        for bad_rot in [0u16, 45, 89, 181, 360] {
            assert!(!EditDesc::CropRotate {
                w_in: 10,
                h_in: 10,
                channels: 3,
                x0: 0,
                y0: 0,
                cw: 5,
                ch: 5,
                rot: bad_rot,
            }
            .is_valid());
        }
        assert!(!EditDesc::CropRotate {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 6,
            y0: 0,
            cw: 5,
            ch: 5,
            rot: 90,
        }
        .is_valid());
        assert!(!EditDesc::CropRotate {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 6,
            cw: 5,
            ch: 5,
            rot: 180,
        }
        .is_valid());
        assert!(!EditDesc::CropRotate {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 0,
            ch: 5,
            rot: 270,
        }
        .is_valid());
        assert!(!EditDesc::CropRotate {
            w_in: 10,
            h_in: 10,
            channels: 0,
            x0: 0,
            y0: 0,
            cw: 4,
            ch: 4,
            rot: 90,
        }
        .is_valid());
        assert!(!EditDesc::CropRotate {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: usize::MAX,
            y0: 0,
            cw: 1,
            ch: 1,
            rot: 90,
        }
        .is_valid());

        let mut xof = Shake256::new();
        xof.absorb(b"crop-rotate-unit-test");

        let mut cases = Vec::new();
        for rot in [90u16, 180, 270] {
            // Odd dimensions 37x23 (both interior crop and full frame).
            cases.push(EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 19,
                ch: 13,
                rot,
            });
            cases.push(EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 0,
                y0: 0,
                cw: 37,
                ch: 23,
                rot,
            });
            // 64x48 interior crop and full frame.
            cases.push(EditDesc::CropRotate {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 31,
                ch: 29,
                rot,
            });
            // 1-channel odd and minimal 1x1x1 (ell_w = 0).
            cases.push(EditDesc::CropRotate {
                w_in: 9,
                h_in: 7,
                channels: 1,
                x0: 2,
                y0: 1,
                cw: 5,
                ch: 4,
                rot,
            });
            cases.push(EditDesc::CropRotate {
                w_in: 5,
                h_in: 4,
                channels: 1,
                x0: 3,
                y0: 2,
                cw: 1,
                ch: 1,
                rot,
            });
        }

        for desc in cases {
            assert!(desc.is_valid(), "{desc:?}");
            assert_eq!(desc.divisor(), 1);
            assert_eq!(desc.shift(), 0);
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);

            let (w, rem) = desc.apply(&v);
            assert_eq!(w.len(), m_w);
            assert!(rem.iter().all(|&r| r == 0));
            assert!(desc.validate_no_wrap(&w));
            assert!(desc.check_exact_relation(&v, &w, &rem));

            // Naive reference: Crop then iterated 90° CW rotation.
            let EditDesc::CropRotate { w_in, h_in, channels, x0, y0, cw, ch, rot } = desc else {
                unreachable!()
            };
            let (mut ref_img, _) =
                EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch }.apply(&v);
            let (mut rw, mut rh) = (cw, ch);
            for _ in 0..(rot / 90) {
                let (next_img, nw, nh) = naive_rot90_cw(&ref_img, rw, rh, channels);
                ref_img = next_img;
                rw = nw;
                rh = nh;
            }
            assert_eq!((rw, rh, channels), desc.output_dims());
            assert_eq!(w, ref_img, "naive rot reference mismatch for {desc:?}");

            // Parallel apply parity.
            for &th in &[1usize, 3, 4] {
                let (w_par, r_par) = desc.apply_with_threads(&v, th);
                assert_eq!(w_par, w);
                assert_eq!(r_par, rem);
            }

            // Negative check: flipping one output byte breaks check_exact_relation.
            let mut w_bad = w.clone();
            w_bad[0] ^= 1;
            assert!(!desc.check_exact_relation(&v, &w_bad, &rem));

            // Explicit matrix T dense brute-force comparison (including padded ell_v / ell_w).
            let rows = explicit_matrix_t(&desc);
            let base_ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            for (ell_w, ell_v) in [(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 1)] {
                let rho2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho2, &sig2);

                let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho4, &sig4);

                let q_t4 = desc.build_q_t_table_ext(&rho4, ell_v);
                let mut lhs = Fq4::ZERO;
                for (j, &vj) in v.iter().enumerate() {
                    lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                }
                assert_eq!(lhs, mle_eval_u8_ext(&w, &rho4));
            }
        }
    }

    /// `eval_q_t_ext` of the rotation and downscale-window edits against the dense `q_T`
    /// table on geometries where pixels cross low-table groups of both `eq` splits, crop
    /// windows start at arbitrary byte offsets, and `ell_w`, `ell_v` carry padding bits.
    #[test]
    fn eval_q_t_geom_fast_paths_match_dense() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::xof::Shake256;
        let mut xof = Shake256::new();
        xof.absorb(b"eval-q-t-geom-fast-paths");
        let rot = |w_in, h_in, channels, x0, y0, cw, ch, rot| EditDesc::CropRotate {
            w_in,
            h_in,
            channels,
            x0,
            y0,
            cw,
            ch,
            rot,
        };
        let cdown = |w_in, h_in, channels, x0, y0, cw, ch, factor| EditDesc::CropDownscale {
            w_in,
            h_in,
            channels,
            x0,
            y0,
            cw,
            ch,
            factor,
        };
        let descs = [
            rot(160, 120, 3, 0, 0, 160, 120, 90),
            rot(160, 120, 3, 0, 0, 160, 120, 180),
            rot(160, 120, 3, 0, 0, 160, 120, 270),
            rot(160, 120, 3, 21, 13, 97, 71, 90),
            rot(160, 120, 3, 21, 13, 97, 71, 270),
            rot(64, 40, 1, 0, 0, 64, 40, 90),
            rot(67, 41, 1, 3, 2, 61, 37, 270),
            rot(48, 30, 4, 5, 3, 37, 23, 90),
            rot(48, 30, 4, 5, 3, 37, 23, 180),
            rot(9, 7, 3, 1, 1, 5, 4, 90),
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 4 },
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 1, factor: 4 },
            EditDesc::Downscale { w_in: 136, h_in: 72, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 8, h_in: 8, channels: 3, factor: 8 },
            cdown(160, 120, 3, 21, 13, 96, 72, 2),
            cdown(160, 120, 3, 21, 13, 96, 72, 4),
            cdown(160, 120, 3, 21, 13, 96, 72, 8),
            cdown(160, 120, 1, 3, 9, 128, 104, 4),
            cdown(40, 30, 4, 3, 5, 16, 24, 8),
        ];
        for (idx, desc) in descs.into_iter().enumerate() {
            assert!(desc.is_valid(), "case {idx} invalid: {desc:?}");
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let base_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let base_w = m_w.next_power_of_two().trailing_zeros() as usize;
            for (ell_w, ell_v) in [(base_w, base_v), (base_w + 2, base_v + 1)] {
                let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let want = mle_eval_field(&desc.build_q_t_table_ext(&rho, ell_v), &sig);
                for th in [1usize, 4, 7] {
                    assert_eq!(
                        desc.eval_q_t_ext(&rho, &sig, th),
                        want,
                        "eval_q_t mismatch case={idx} th={th} ell=({ell_w},{ell_v}) desc={desc:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn downscale_k4_k8_validation_exact_relation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::mle_eval_u8_ext;
        use crate::xof::Shake256;

        // Canonical helper maps factor=2 to Downscale2x.
        assert_eq!(
            EditDesc::downscale(64, 48, 3, 2),
            EditDesc::Downscale2x { w_in: 64, h_in: 48, channels: 3 }
        );
        assert_eq!(
            EditDesc::downscale(64, 48, 3, 4),
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 4 }
        );

        // Invalid factors and non-divisible dimensions.
        for bad_f in [0usize, 1, 2, 3, 6, 16] {
            assert!(!EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: bad_f }
                .is_valid());
        }
        assert!(!EditDesc::Downscale { w_in: 37, h_in: 24, channels: 3, factor: 4 }.is_valid());
        assert!(!EditDesc::Downscale { w_in: 36, h_in: 23, channels: 3, factor: 4 }.is_valid());
        assert!(!EditDesc::Downscale { w_in: 60, h_in: 48, channels: 3, factor: 8 }.is_valid());
        assert!(!EditDesc::Downscale { w_in: 64, h_in: 44, channels: 3, factor: 8 }.is_valid());
        assert!(!EditDesc::Downscale { w_in: 64, h_in: 48, channels: 0, factor: 4 }.is_valid());

        let mut xof = Shake256::new();
        xof.absorb(b"downscale-k4-k8-unit-test");

        let cases = [
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 4 },
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 36, h_in: 28, channels: 3, factor: 4 }, // odd w_out=9, h_out=7
            EditDesc::Downscale { w_in: 40, h_in: 24, channels: 3, factor: 8 }, // odd w_out=5, h_out=3
            EditDesc::Downscale { w_in: 12, h_in: 16, channels: 1, factor: 4 },
            EditDesc::Downscale { w_in: 16, h_in: 24, channels: 1, factor: 8 },
            EditDesc::Downscale { w_in: 4, h_in: 4, channels: 1, factor: 4 }, // ell_w = 0
            EditDesc::Downscale { w_in: 8, h_in: 8, channels: 1, factor: 8 }, // ell_w = 0
        ];

        for desc in cases {
            assert!(desc.is_valid(), "{desc:?}");
            let EditDesc::Downscale { w_in, h_in, channels, factor } = desc else {
                unreachable!()
            };
            let d = (factor * factor) as u64;
            let shift = d / 2;
            assert_eq!(desc.divisor(), d);
            assert_eq!(desc.shift(), shift);
            assert_eq!(desc.output_dims(), (w_in / factor, h_in / factor, channels));

            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);

            let (w, rem) = desc.apply(&v);
            assert_eq!(w.len(), m_w);
            assert!(desc.validate_no_wrap(&w));
            assert!(desc.check_exact_relation(&v, &w, &rem));

            // Naive reference.
            let mut ref_w = Vec::with_capacity(m_w);
            let mut ref_rem = Vec::with_capacity(m_w);
            for yo in 0..(h_in / factor) {
                for xo in 0..(w_in / factor) {
                    for c in 0..channels {
                        let mut sum = 0u64;
                        for dy in 0..factor {
                            for dx in 0..factor {
                                let idx =
                                    ((yo * factor + dy) * w_in + (xo * factor + dx)) * channels + c;
                                sum += v[idx] as u64;
                            }
                        }
                        ref_w.push(((sum + shift) / d) as u8);
                        ref_rem.push((sum + shift) % d);
                    }
                }
            }
            assert_eq!(w, ref_w);
            assert_eq!(rem, ref_rem);

            for &th in &[1usize, 3, 4] {
                let (wp, rp) = desc.apply_with_threads(&v, th);
                assert_eq!(wp, w);
                assert_eq!(rp, rem);
                let (w8, r8) = desc.apply_with_threads_as::<u8>(&v, th);
                assert_eq!(w8, w);
                assert!(r8.iter().map(|&x| x as u64).eq(rem.iter().copied()));
            }

            let rows = explicit_matrix_t(&desc);
            let base_ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            for (ell_w, ell_v) in [(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 1)] {
                let rho2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho2, &sig2);

                let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho4, &sig4);

                let q_t4 = desc.build_q_t_table_ext(&rho4, ell_v);
                let mut lhs = Fq4::ZERO;
                for (j, &vj) in v.iter().enumerate() {
                    lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                }
                let eq_w4 = eq_table_ext(&rho4);
                let mut rem_eval = Fq4::ZERO;
                for (k, &rk) in rem.iter().enumerate() {
                    rem_eval = rem_eval.add(eq_w4[k].mul_f(F::from_u64(rk)));
                }
                let rhs = mle_eval_u8_ext(&w, &rho4)
                    .mul_f(F::from_u64(d))
                    .add(rem_eval)
                    .sub(eval_mle_ones_ext(m_w, &rho4).mul_f(F::from_u64(shift)));
                assert_eq!(lhs, rhs);
            }
        }

        // Rounding boundary checks for k=4 (D=16, shift=8) and k=8 (D=64, shift=32).
        for factor in [4usize, 8] {
            let d = (factor * factor) as u64;
            let shift = d / 2;
            let desc = EditDesc::Downscale { w_in: factor, h_in: factor, channels: 1, factor };
            for ones in [0usize, (shift - 1) as usize, shift as usize, (shift + 1) as usize, d as usize] {
                let mut block = vec![0u8; d as usize];
                for slot in &mut block[..ones] {
                    *slot = 1;
                }
                let (w, rem) = desc.apply(&block);
                let exp_w = ((ones as u64 + shift) / d) as u8;
                let exp_rem = (ones as u64 + shift) % d;
                assert_eq!(w, vec![exp_w]);
                assert_eq!(rem, vec![exp_rem]);
                assert!(desc.check_exact_relation(&block, &w, &rem));
            }
        }
    }

    #[test]
    fn crop_composed_edits_validation_exact_relation_and_eval_q_t_match_dense() {
        use crate::sumcheck_ext::mle_eval_u8_ext;
        use crate::xof::Shake256;

        // Invalid geometry checks across all four composed edits.
        assert!(!EditDesc::CropGrayscale { w_in: 10, h_in: 10, x0: 6, y0: 0, cw: 5, ch: 5 }
            .is_valid());
        assert!(!EditDesc::CropGrayscale { w_in: 10, h_in: 10, x0: 0, y0: 0, cw: 0, ch: 5 }
            .is_valid());
        assert!(!EditDesc::CropBoxBlur {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 2,
            ch: 5,
        }
        .is_valid());
        assert!(!EditDesc::CropBoxBlur {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 6,
            cw: 5,
            ch: 5,
        }
        .is_valid());
        assert!(!EditDesc::CropResize {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 5,
            ch: 5,
            w_out: 1,
            h_out: 4,
        }
        .is_valid());
        assert!(!EditDesc::CropResize {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 7,
            y0: 0,
            cw: 4,
            ch: 5,
            w_out: 3,
            h_out: 3,
        }
        .is_valid());
        assert!(!EditDesc::CropDownscale {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 6,
            ch: 4,
            factor: 4,
        }
        .is_valid());
        assert!(!EditDesc::CropDownscale {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 4,
            ch: 4,
            factor: 3,
        }
        .is_valid());
        assert!(!EditDesc::CropDownscale {
            w_in: 10,
            h_in: 10,
            channels: 3,
            x0: 7,
            y0: 0,
            cw: 4,
            ch: 4,
            factor: 2,
        }
        .is_valid());

        let mut xof = Shake256::new();
        xof.absorb(b"crop-composed-unit-test");

        let cases = [
            // CropGrayscale: 37x23 odd interior, full-width slice, 64x48 interior, 1x1 crop.
            EditDesc::CropGrayscale { w_in: 37, h_in: 23, x0: 5, y0: 3, cw: 21, ch: 15 },
            EditDesc::CropGrayscale { w_in: 37, h_in: 23, x0: 0, y0: 4, cw: 37, ch: 13 },
            EditDesc::CropGrayscale { w_in: 64, h_in: 48, x0: 9, y0: 7, cw: 33, ch: 25 },
            EditDesc::CropGrayscale { w_in: 7, h_in: 5, x0: 4, y0: 2, cw: 1, ch: 1 },
            // CropBoxBlur: 37x23 (3ch & 1ch), 64x48, minimal 3x3 crop.
            EditDesc::CropBoxBlur {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 4,
                y0: 3,
                cw: 21,
                ch: 15,
            },
            EditDesc::CropBoxBlur {
                w_in: 37,
                h_in: 23,
                channels: 1,
                x0: 3,
                y0: 2,
                cw: 17,
                ch: 13,
            },
            EditDesc::CropBoxBlur {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 34,
                ch: 26,
            },
            EditDesc::CropBoxBlur { w_in: 7, h_in: 6, channels: 1, x0: 2, y0: 1, cw: 3, ch: 3 },
            // CropResize: downscale & upscale on 37x23 and 64x48, plus 1x1 crop.
            EditDesc::CropResize {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 23,
                ch: 15,
                w_out: 11,
                h_out: 9,
            },
            EditDesc::CropResize {
                w_in: 37,
                h_in: 23,
                channels: 1,
                x0: 2,
                y0: 4,
                cw: 7,
                ch: 5,
                w_out: 13,
                h_out: 9,
            },
            EditDesc::CropResize {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 8,
                y0: 6,
                cw: 40,
                ch: 30,
                w_out: 19,
                h_out: 13,
            },
            EditDesc::CropResize {
                w_in: 9,
                h_in: 7,
                channels: 3,
                x0: 4,
                y0: 3,
                cw: 1,
                ch: 1,
                w_out: 3,
                h_out: 2,
            },
            // CropDownscale: k=2, 4, 8 on 37x23 and 64x48 (1ch and 3ch).
            EditDesc::CropDownscale {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 22,
                ch: 14,
                factor: 2,
            },
            EditDesc::CropDownscale {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 24,
                ch: 16,
                factor: 4,
            },
            EditDesc::CropDownscale {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 24,
                ch: 16,
                factor: 8,
            },
            EditDesc::CropDownscale {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 32,
                ch: 24,
                factor: 4,
            },
            EditDesc::CropDownscale {
                w_in: 64,
                h_in: 48,
                channels: 1,
                x0: 9,
                y0: 7,
                cw: 24,
                ch: 16,
                factor: 8,
            },
        ];

        for desc in cases {
            assert!(desc.is_valid(), "{desc:?}");
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let mut v = vec![0u8; n_v];
            xof.squeeze(&mut v);

            let (w, rem) = desc.apply(&v);
            assert_eq!(w.len(), m_w);
            assert!(desc.validate_no_wrap(&w));
            assert!(desc.check_exact_relation(&v, &w, &rem));

            // Composition reference: apply Crop first, then the uncropped inner edit.
            let (ref_w, ref_rem) = match desc {
                EditDesc::CropGrayscale { w_in, h_in, x0, y0, cw, ch } => {
                    let (cropped, _) =
                        EditDesc::Crop { w_in, h_in, channels: 3, x0, y0, cw, ch }.apply(&v);
                    EditDesc::Grayscale { w_in: cw, h_in: ch }.apply(&cropped)
                }
                EditDesc::CropBoxBlur { w_in, h_in, channels, x0, y0, cw, ch } => {
                    let (cropped, _) =
                        EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch }.apply(&v);
                    EditDesc::BoxBlur { w_in: cw, h_in: ch, channels }.apply(&cropped)
                }
                EditDesc::CropResize { w_in, h_in, channels, x0, y0, cw, ch, w_out, h_out } => {
                    let (cropped, _) =
                        EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch }.apply(&v);
                    EditDesc::Resize { w_in: cw, h_in: ch, channels, w_out, h_out }.apply(&cropped)
                }
                EditDesc::CropDownscale { w_in, h_in, channels, x0, y0, cw, ch, factor } => {
                    let (cropped, _) =
                        EditDesc::Crop { w_in, h_in, channels, x0, y0, cw, ch }.apply(&v);
                    EditDesc::downscale(cw, ch, channels, factor).apply(&cropped)
                }
                _ => unreachable!(),
            };
            assert_eq!(w, ref_w, "composition output mismatch for {desc:?}");
            assert_eq!(rem, ref_rem, "composition remainder mismatch for {desc:?}");

            // Parallel apply parity.
            for &th in &[1usize, 3, 4] {
                let (wp, rp) = desc.apply_with_threads(&v, th);
                assert_eq!(wp, w);
                assert_eq!(rp, rem);
            }

            // Explicit matrix T dense brute-force comparison.
            let rows = explicit_matrix_t(&desc);
            let base_ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let base_ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            for (ell_w, ell_v) in [(base_ell_w, base_ell_v), (base_ell_w + 1, base_ell_v + 1)] {
                let rho2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho2, &sig2);

                let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                assert_explicit_t_matches(&desc, &rows, &rho4, &sig4);

                let q_t4 = desc.build_q_t_table_ext(&rho4, ell_v);
                let mut lhs = Fq4::ZERO;
                for (j, &vj) in v.iter().enumerate() {
                    lhs = lhs.add(q_t4[j].mul_f(F(vj as u64)));
                }
                let eq_w4 = eq_table_ext(&rho4);
                let mut rem_eval = Fq4::ZERO;
                for (k, &rk) in rem.iter().enumerate() {
                    rem_eval = rem_eval.add(eq_w4[k].mul_f(F::from_u64(rk)));
                }
                let rhs = mle_eval_u8_ext(&w, &rho4)
                    .mul_f(F::from_u64(desc.divisor()))
                    .add(rem_eval)
                    .sub(eval_mle_ones_ext(m_w, &rho4).mul_f(F::from_u64(desc.shift())));
                assert_eq!(lhs, rhs, "algebraic identity failed for {desc:?}");
            }
        }
    }

    /// Tone algebra against dense brute force: the `q_T` evaluator (both branches, 1 and 4
    /// threads, `F_{q^2}` and `F_{q^4}`) equals the MLE of the dense table and the direct triple
    /// sum; the offset MLE equals `sum_k a_{w_k} eq(rho_w, k)`; `sum_x Q_T(rho_w, x) v(x) =
    /// rem~(rho_w) + a~(rho_w)`; and `apply` / `check_exact_relation` accept the honest output and
    /// reject neighbouring or out-of-image outputs and shifted remainders.
    #[test]
    fn tone_q_t_offset_and_relation_match_dense_brute_force() {
        use crate::sumcheck_ext::mle_eval_field;
        use crate::tone::{ToneCurve, TONE_OFFSET_BIAS};
        use crate::xof::Shake256;

        // `P > 2^63`, so a negative offset maps to `P - |x|` (not via `i64` arithmetic on `P`).
        fn f_of_i64(x: i64) -> F {
            if x >= 0 {
                F::from_u64(x as u64)
            } else {
                F::from_u64(P - x.unsigned_abs())
            }
        }
        fn check<E: ExtField>(
            desc: &EditDesc,
            v: &[u8],
            w: &[u8],
            rem: &[u64],
            rho_w: &[E],
            sigma_v: &[E],
            ell_v: usize,
        ) {
            let enc = desc.tone_enc().unwrap();
            let EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } = *desc else { unreachable!() };
            let q_t = desc.build_q_t_table_ext_w(w, rho_w, ell_v);
            let dense = mle_eval_field(&q_t, sigma_v);
            let eq_w = eq_table_ext(rho_w);
            let eq_v = eq_table_ext(sigma_v);
            let mut direct = E::ZERO;
            let mut k = 0usize;
            for dy in 0..ch {
                for off in 0..cw * channels {
                    let j = ((y0 + dy) * w_in + x0) * channels + off;
                    let mu = F(enc.mu[w[k] as usize] as u64);
                    direct = direct.add(eq_w[k].mul(eq_v[j]).mul_f(mu));
                    k += 1;
                }
            }
            assert_eq!(dense, direct, "{desc:?}: dense table vs triple sum");
            assert_eq!(desc.eval_q_t_ext_w(w, rho_w, sigma_v, 1), dense, "{desc:?}: 1 thread");
            assert_eq!(desc.eval_q_t_ext_w(w, rho_w, sigma_v, 4), dense, "{desc:?}: 4 threads");

            let mut a_dense = E::ZERO;
            let mut rem_dense = E::ZERO;
            for (k, (&b, &r)) in w.iter().zip(rem).enumerate() {
                a_dense = a_dense.add(eq_w[k].mul_f(f_of_i64(enc.a[b as usize] as i64)));
                rem_dense = rem_dense.add(eq_w[k].mul_f(F::from_u64(r)));
            }
            assert_eq!(desc.eval_tone_offset_ext(w, rho_w, 1), a_dense, "{desc:?}: offset");
            assert_eq!(desc.eval_tone_offset_ext(w, rho_w, 4), a_dense, "{desc:?}: offset 4T");
            let biased = enc.biased_offsets();
            for b in 0..256usize {
                // Values outside the image have no encoding: their entries stay zero and the
                // verifier rejects such outputs before evaluating the offset.
                let want = if enc.in_image[b] { enc.a[b] as i64 + TONE_OFFSET_BIAS } else { 0 };
                assert_eq!(biased[b] as i64, want, "{desc:?}: biased offset at {b}");
            }

            let lhs = q_t.iter().zip(v).fold(E::ZERO, |acc, (q, &x)| acc.add(q.mul_f(F(x as u64))));
            assert_eq!(lhs, rem_dense.add(a_dense), "{desc:?}: MLE identity");
        }

        let mut xof = Shake256::new();
        xof.absorb(b"tone-dense-bf-test");
        let curves = [
            ToneCurve::Brightness { k: 32 },
            ToneCurve::Contrast { num: 3, den: 2 },
            ToneCurve::Gamma { num: 1, den: 2 },
            ToneCurve::Levels { lo: 16, hi: 235 },
            ToneCurve::Brightness { k: -200 },
        ];
        // (w_in, h_in, channels, x0, y0, cw, ch, extra rho_w variables)
        let geoms = [
            (9usize, 7usize, 3usize, 0usize, 0usize, 9usize, 7usize, 0usize), // full, ell_w = ell_v
            (9, 7, 3, 0, 0, 9, 7, 2),                                         // full, ell_w > ell_v
            (9, 7, 3, 2, 1, 5, 4, 0),                                         // window, ell_w < ell_v
            (13, 11, 1, 4, 6, 7, 1, 0),                                       // single row
            (72, 64, 3, 0, 0, 72, 64, 0),                                     // full, threaded
            (72, 64, 3, 5, 3, 61, 59, 0),                                     // window, threaded
            (40, 30, 3, 1, 2, 39, 28, 3),                                     // window, extra vars
        ];
        for &(w_in, h_in, channels, x0, y0, cw, ch, extra) in &geoms {
            for &curve in &curves {
                let desc = EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, curve };
                assert!(desc.is_valid(), "{desc:?}");
                let enc = desc.tone_enc().unwrap();
                let lut = curve.table().unwrap();
                let n_v = desc.input_len().unwrap();
                let m_w = desc.output_len().unwrap();
                let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
                let ell_w = m_w.next_power_of_two().trailing_zeros() as usize + extra;
                let mut v = vec![0u8; n_v];
                xof.squeeze(&mut v);
                v[0] = 0;
                v[n_v - 1] = 255;
                let (w, rem) = desc.apply(&v);
                assert_eq!(w.len(), m_w);
                assert!(desc.check_exact_relation(&v, &w, &rem), "{desc:?}: honest relation");
                let row = cw * channels;
                for (k, &b) in w.iter().enumerate() {
                    let j = ((y0 + k / row) * w_in + x0) * channels + k % row;
                    assert_eq!(b, lut[v[j] as usize]);
                    assert_eq!(rem[k], enc.rem_of(v[j]) as u64);
                    assert!(rem[k] < desc.divisor());
                    // The integer row the verifier enforces: rem_k + a_{w_k} = mu_{w_k} v_{j(k)}.
                    assert_eq!(
                        rem[k] as i64 + enc.a[b as usize] as i64,
                        enc.mu[b as usize] as i64 * v[j] as i64
                    );
                }

                let rho2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let sig2: Vec<Fq2> = (0..ell_v).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                check(&desc, &v, &w, &rem, &rho2, &sig2, ell_v);
                let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let sig4: Vec<Fq4> = (0..ell_v).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                check(&desc, &v, &w, &rem, &rho4, &sig4, ell_v);

                // Neighbouring image value at k = 0: the relation fails for every remainder.
                let next_in = (0..256usize).rev().find(|&b| enc.in_image[b] && b as u8 != w[0]).unwrap();
                let mut w_bad = w.clone();
                w_bad[0] = next_in as u8;
                assert!(desc.validate_no_wrap(&w_bad));
                assert!(!desc.check_exact_relation(&v, &w_bad, &rem), "{desc:?}: neighbour accepted");
                // Out-of-image output: rejected by statement validation.
                if let Some(out) = (0..256usize).find(|&b| !enc.in_image[b]) {
                    let mut w_out = w.clone();
                    w_out[m_w - 1] = out as u8;
                    assert!(!desc.validate_no_wrap(&w_out), "{desc:?}: out-of-image accepted");
                    assert!(!desc.check_exact_relation(&v, &w_out, &rem));
                }
                // Shifted remainder.
                let mut rem_bad = rem.clone();
                rem_bad[0] = (rem_bad[0] + 1) % desc.divisor();
                assert!(!desc.check_exact_relation(&v, &w, &rem_bad), "{desc:?}: remainder accepted");
            }
        }

        // Identity tables and malformed windows are invalid descriptors.
        let id = EditDesc::Tone {
            w_in: 9,
            h_in: 7,
            channels: 3,
            x0: 0,
            y0: 0,
            cw: 9,
            ch: 7,
            curve: ToneCurve::Brightness { k: 0 },
        };
        assert!(!id.is_valid());
        let bad_window = EditDesc::Tone {
            w_in: 9,
            h_in: 7,
            channels: 3,
            x0: 5,
            y0: 0,
            cw: 5,
            ch: 7,
            curve: ToneCurve::Brightness { k: 32 },
        };
        assert!(!bad_window.is_valid());
    }
}
