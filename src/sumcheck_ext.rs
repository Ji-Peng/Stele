//! Multilinear degree-2 and degree-3 sum-check over extension fields (principally `F_{q^4}`).
//!
//! Conventions and security properties:
//! - Canonical little-endian bit ordering everywhere: variable `b` corresponds to
//!   bit `(idx >> b) & 1` (`b = 0` is LSB), so `fold` pairs `(table[2*i], table[2*i + 1])`
//!   and `eq_table_ext(rho)` expands from MSB down to LSB.
//! - Fiat--Shamir via a SHAKE256 transcript (`Transcript`) that stays in absorbing mode by
//!   cloning the sponge on each challenge draw and absorbing the canonical challenge bytes back.
//! - All statement context (absorbed by the caller), protocol domain tags, extension degree,
//!   variable count, and the claimed sum are absorbed before the first challenge is drawn.
//! - Proofs contain no trusted final witness evaluations; the verifier returns
//!   `(expected_final_eval, challenges)` (or checks explicit externally supplied evaluations
//!   to be discharged against polynomial commitment openings and public polynomials).

use crate::edit::EditDesc;
use crate::fext::{EagerProdAcc, ExtAcc, ExtField, ExtProdAcc, Fq4};
use crate::field::{reduce128_pub, F, P};
use crate::ring::D;
use crate::xof::Shake256;
use crate::zk::ZkRng;
use std::thread;

#[path = "sumcheck_geom.rs"]
mod geom;
#[path = "sumcheck_tone.rs"]
mod tone_sc1;

const TRANSCRIPT_PREFIX: &[u8] = b"stele-transcript-v2";
const DOMAIN_SINGLE_EXT: &[u8] = b"stele-sumcheck-ext-single-v3";
const DOMAIN_MASKED_SC1: &[u8] = b"stele-sumcheck-sc1-zk-v1";
const DOMAIN_CUBIC_RANGE: &[u8] = b"stele-sumcheck-cubic-range-v2";
const DOMAIN_MASKED_SC2: &[u8] = b"stele-sumcheck-sc2-zk-v1";
const DOMAIN_EXACT_NORM_CUBIC: &[u8] = b"stele-sumcheck-exact-norm-v1";
const DOMAIN_NORM_SCHNORR: &[u8] = b"stele-schnorr-norm-v1";
const DOMAIN_SIGN_SCHNORR: &[u8] = b"stele-schnorr-sign-v1";
const ROUND_CHALLENGE_LABEL: &[u8] = b"sc-round";
const MASKED_SC1_RHO_LABEL: &[u8] = b"sc1-zk-rho";
const MASKED_SC1_ROUND_LABEL: &[u8] = b"sc1-zk-round";
const SC2_ROUND_LABEL: &[u8] = b"sc2-round";
const MASKED_SC2_RHO_LABEL: &[u8] = b"sc2-zk-rho";
const MASKED_SC2_ROUND_LABEL: &[u8] = b"sc2-zk-round";
const SC_NORM_GAMMA_LABEL: &[u8] = b"sc-norm-gamma";
const SC_NORM_RHO_LABEL: &[u8] = b"sc-norm-rho";
const SC_NORM_ROUND_LABEL: &[u8] = b"sc-norm-round";
const SCHNORR_QUAD_CHI_LABEL: &[u8] = b"schnorr-quad-chi";

/// Minimum pair count before spawning worker threads for a sum-check round or fold.
const PAR_THRESHOLD: usize = 4096;

/// Modular inverse of 2 in F_q: (P + 1) / 2.
const TWO_INV: F = F(P.div_ceil(2));
/// Modular inverse of 6 in F_q: (P + 1) / 6 (exact since P = 5 mod 6).
const SIX_INV: F = F((P + 1) / 6);

/// Fiat--Shamir transcript backed by a SHAKE256 sponge.
///
/// Because `Shake256::absorb` panics once squeezing begins, every challenge squeeze clones the
/// internal sponge, samples uniform canonical field element(s), and absorbs the canonical bytes
/// back into the running sponge so subsequent rounds can continue absorbing.
#[derive(Clone)]
pub struct Transcript(Shake256);

impl Transcript {
    /// Start a domain-separated transcript.
    pub fn new(domain: &[u8]) -> Self {
        let mut xof = Shake256::new();
        xof.absorb(TRANSCRIPT_PREFIX);
        xof.absorb(&(domain.len() as u64).to_le_bytes());
        xof.absorb(domain);
        Transcript(xof)
    }

    /// Access the underlying sponge by cloning (keeps `self` in absorbing mode).
    pub fn clone_xof(&self) -> Shake256 {
        self.0.clone()
    }

    /// Absorb raw bytes directly into the sponge.
    #[inline]
    pub fn absorb_raw(&mut self, data: &[u8]) {
        self.0.absorb(data);
    }

    /// Absorb a labeled, length-delimited byte slice (e.g., statement context or commitments).
    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.0.absorb(&[0x00]);
        self.0.absorb(&(label.len() as u64).to_le_bytes());
        self.0.absorb(label);
        self.0.absorb(&(data.len() as u64).to_le_bytes());
        self.0.absorb(data);
    }

    /// Absorb a labeled 64-bit unsigned integer in little-endian order.
    pub fn absorb_u64(&mut self, label: &[u8], value: u64) {
        self.0.absorb(&[0x02]);
        self.0.absorb(&(label.len() as u64).to_le_bytes());
        self.0.absorb(label);
        self.0.absorb(&value.to_le_bytes());
    }

    /// Absorb a canonical element of any extension field `E` in little-endian byte order.
    #[inline]
    pub fn absorb_ext<E: ExtField>(&mut self, x: E) {
        x.absorb_into(&mut self.0);
    }

    /// Absorb one degree-2 round polynomial `[g(0), g(1), g(2)]` over extension field `E`.
    #[inline]
    pub fn absorb_round_poly_ext<E: ExtField>(&mut self, poly: &[E; 3]) {
        poly[0].absorb_into(&mut self.0);
        poly[1].absorb_into(&mut self.0);
        poly[2].absorb_into(&mut self.0);
    }

    /// Absorb one degree-3 round polynomial `[g(0), g(1), g(2), g(3)]` over extension field `E`.
    #[inline]
    pub fn absorb_cubic_round_poly_ext<E: ExtField>(&mut self, poly: &[E; 4]) {
        poly[0].absorb_into(&mut self.0);
        poly[1].absorb_into(&mut self.0);
        poly[2].absorb_into(&mut self.0);
        poly[3].absorb_into(&mut self.0);
    }

    /// Derive a uniform challenge in extension field `E` under `label`, keeping the sponge absorbing.
    pub fn challenge_ext<E: ExtField>(&mut self, label: &[u8]) -> E {
        self.0.absorb(&[0x01]);
        self.0.absorb(&(label.len() as u64).to_le_bytes());
        self.0.absorb(label);
        let mut squeeze_xof = self.0.clone();
        let r = E::sample_uniform(&mut squeeze_xof);
        r.absorb_into(&mut self.0);
        r
    }

    /// Derive `len` independent uniform challenges in extension field `E` under `label`.
    pub fn challenge_vec_ext<E: ExtField>(&mut self, label: &[u8], len: usize) -> Vec<E> {
        self.0.absorb(&[0x03]);
        self.0.absorb(&(label.len() as u64).to_le_bytes());
        self.0.absorb(label);
        self.0.absorb(&(len as u64).to_le_bytes());
        let mut squeeze_xof = self.0.clone();
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let r = E::sample_uniform(&mut squeeze_xof);
            r.absorb_into(&mut self.0);
            out.push(r);
        }
        out
    }

    /// Derive a uniform `Fq4` challenge under `label`.
    pub fn challenge_fq4(&mut self, label: &[u8]) -> Fq4 {
        self.challenge_ext::<Fq4>(label)
    }

    /// Derive a uniform nonzero `Fq4` challenge (`!= Fq4::ZERO`) under `label` via exact
    /// rejection sampling on the cloned SHAKE256 stream, keeping the sponge in absorbing mode.
    pub fn challenge_fq4_nonzero(&mut self, label: &[u8]) -> Fq4 {
        self.0.absorb(&[0x04]);
        self.0.absorb(&(label.len() as u64).to_le_bytes());
        self.0.absorb(label);
        let mut squeeze_xof = self.0.clone();
        let r = sample_fq4_nonzero_with(|| Fq4::sample_uniform(&mut squeeze_xof));
        r.absorb_into(&mut self.0);
        r
    }

    /// Derive `len` independent uniform `Fq4` challenges under `label`.
    pub fn challenge_vec_fq4(&mut self, label: &[u8], len: usize) -> Vec<Fq4> {
        self.challenge_vec_ext::<Fq4>(label, len)
    }
}

/// Exact rejection sampler returning the first nonzero `Fq4` drawn by `draw`.
#[inline]
fn sample_fq4_nonzero_with<G: FnMut() -> Fq4>(mut draw: G) -> Fq4 {
    loop {
        let r = draw();
        if !r.is_zero() {
            return r;
        }
    }
}

/// Build the little-endian multilinear equality table `eq_table_ext(rho)` of length `2^rho.len()`
/// over extension field `E`.
pub fn eq_table_ext<E: ExtField>(rho: &[E]) -> Vec<E> {
    let mut table = Vec::with_capacity(1usize << rho.len());
    table.push(E::ONE);
    for &r in rho.iter().rev() {
        let one_minus_r = E::ONE.sub(r);
        let mut next = Vec::with_capacity(table.len() * 2);
        for &t in &table {
            next.push(t.mul(one_minus_r));
            next.push(t.mul(r));
        }
        table = next;
    }
    table
}

/// Evaluate the multilinear equality polynomial `eq(a, b) = prod_i ((1 - a_i)(1 - b_i) + a_i b_i)`
/// over extension field `E`.
pub fn eq_eval_ext<E: ExtField>(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len(), "eq_eval point lengths must match");
    let mut acc = E::ONE;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let term = E::ONE.sub(ai).mul(E::ONE.sub(bi)).add(ai.mul(bi));
        acc = acc.mul(term);
    }
    acc
}

/// Evaluate the multilinear extension of an `E` table of length `2^rho.len()` at `rho`
/// (little-endian variable ordering).
pub fn mle_eval_field<E: ExtField>(table: &[E], rho: &[E]) -> E {
    assert_eq!(table.len(), 1usize << rho.len(), "table length must equal 2^rho.len()");
    let eq = eq_table_ext(rho);
    let mut acc = E::ZERO;
    for (&v, &w) in table.iter().zip(eq.iter()) {
        acc = acc.add(v.mul(w));
    }
    acc
}

/// Evaluate the multilinear extension of a base-field `F` table of length `2^rho.len()` at `rho`
/// over extension field `E`.
pub fn mle_eval_base_ext<E: ExtField>(table: &[F], rho: &[E]) -> E {
    assert_eq!(table.len(), 1usize << rho.len(), "table length must equal 2^rho.len()");
    let eq = eq_table_ext(rho);
    let mut acc = E::ZERO;
    for (&v, &w) in table.iter().zip(eq.iter()) {
        acc = acc.add(w.mul_f(v));
    }
    acc
}

/// Evaluate the multilinear extension of a byte vector (implicitly zero-padded to `2^rho.len()`)
/// at `rho` over extension field `E`.
pub fn mle_eval_u8_ext<E: ExtField>(values: &[u8], rho: &[E]) -> E {
    let n = 1usize << rho.len();
    assert!(values.len() <= n, "values length exceeds 2^rho.len()");
    let eq = eq_table_ext(rho);
    let mut acc = E::Acc::ZERO;
    for (&v, &w) in values.iter().zip(eq.iter()) {
        acc.mac_u8(w, v);
    }
    acc.reduce()
}

/// Lagrange interpolation of a degree-2 polynomial from `[g(0), g(1), g(2)]` at `r` over `E`.
#[inline]
pub fn eval_deg2_ext<E: ExtField>(p: &[E; 3], r: E) -> E {
    let two = E::from_u64(2);
    let rm1 = r.sub(E::ONE);
    let rm2 = r.sub(two);
    let t0 = p[0].mul(rm1.mul(rm2)).mul_f(TWO_INV);
    let t1 = p[1].mul(r.mul(rm2));
    let t2 = p[2].mul(r.mul(rm1)).mul_f(TWO_INV);
    t0.sub(t1).add(t2)
}

/// Fold an `E` evaluation table along the least-significant variable.
pub fn fold_field<E: ExtField>(table: &[E], r: E) -> Vec<E> {
    let half = table.len() / 2;
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let a = table[2 * i];
        let b = table[2 * i + 1];
        out.push(a.add(r.mul(b.sub(a))));
    }
    out
}

/// Fold a base-field evaluation table into a half-length `E` table along the LSB variable.
pub fn fold_base_ext<E: ExtField>(table: &[F], r: E) -> Vec<E> {
    let half = table.len() / 2;
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let a = table[2 * i];
        let diff = table[2 * i + 1].sub(a);
        out.push(E::from_base(a).add(r.mul_f(diff)));
    }
    out
}

/// Proof of `S = sum_{x in {0,1}^ell} G(x)` over extension field `E` where `G` has individual
/// degree `<= 2`.
///
/// Each round stores `[g(0), g(2)]`; the verifier reconstructs `g(1) = running - g(0)` and
/// absorbs the full `[g(0), g(1), g(2)]` into the transcript before squeezing the challenge.
///
/// No final witness evaluations are included in the proof; the verifier outputs
/// `(expected_final_eval, rho)` so the caller can discharge `expected_final_eval` against
/// committed openings and public polynomials at `rho`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckProofExt<E> {
    pub claim: E,
    pub round_polys: Vec<[E; 2]>,
}


/// Degree-2 sum-check proof over `F_{q^4}`.
pub type SumcheckProof4 = SumcheckProofExt<Fq4>;


#[inline(always)]
fn byte_at(bytes: &[u8], idx: usize) -> u8 {
    if idx < bytes.len() {
        bytes[idx]
    } else {
        0
    }
}


/// Compact strided-row descriptor for a selection map `T` where each row `dy in 0..num_rows`
/// maps consecutive output indices `[dy * row_len, (dy + 1) * row_len)` to consecutive input
/// indices `[in_start + dy * in_stride, in_start + dy * in_stride + row_len)`.
#[derive(Clone, Copy, Debug)]
pub struct StridedSelection {
    pub in_start: usize,
    pub in_stride: usize,
    pub row_len: usize,
    pub num_rows: usize,
}

/// Number of early streaming/lazy rounds before switching to dense ping-pong buffers.
///
/// With `SELECTION_SWITCH_ROUND = 6`, each dense slot aggregates `2^6 = 64` raw input bytes
/// (matching the ring dimension `D = 64`), reducing dense table length by `64x` relative to the
/// full `2^num_vars` hypercube.
pub const SELECTION_SWITCH_ROUND: usize = 6;


/// Find the half-open range of crop rows `[dy_lo, dy_hi)` whose input byte span intersects
/// `[byte_lo, byte_hi)`.
#[inline]
fn rows_intersecting_bytes(
    sel: StridedSelection,
    byte_lo: usize,
    byte_hi: usize,
) -> (usize, usize) {
    if sel.num_rows == 0 || sel.row_len == 0 || byte_lo >= byte_hi {
        return (0, 0);
    }
    let last_row_start = sel.in_start + (sel.num_rows - 1) * sel.in_stride;
    if byte_hi <= sel.in_start || byte_lo >= last_row_start + sel.row_len {
        return (0, 0);
    }
    let dy_lo = if byte_lo < sel.in_start + sel.row_len {
        0
    } else {
        // Need smallest dy with in_start + dy * in_stride + row_len > byte_lo.
        let numer = byte_lo - (sel.in_start + sel.row_len) + 1;
        numer.div_ceil(sel.in_stride).min(sel.num_rows)
    };
    let dy_hi = if byte_hi <= sel.in_start {
        0
    } else {
        // Need smallest dy with in_start + dy * in_stride >= byte_hi.
        let numer = byte_hi - sel.in_start;
        numer.div_ceil(sel.in_stride).min(sel.num_rows)
    };
    if dy_lo >= dy_hi {
        (0, 0)
    } else {
        (dy_lo, dy_hi)
    }
}


/// Absorb generic single-pass sum-check header (domain, extension degree, variable count, claim).
fn absorb_single_ext_header<E: ExtField>(tr: &mut Transcript, num_vars: usize, claim: E) {
    tr.absorb_bytes(b"domain", DOMAIN_SINGLE_EXT);
    tr.absorb_u64(b"ext_degree", E::DEGREE as u64);
    tr.absorb_u64(b"num_vars", num_vars as u64);
    tr.absorb_ext(claim);
}

fn absorb_masked_sc1_header(tr: &mut Transcript, num_vars: usize, claimed_sum: Fq4) {
    tr.absorb_bytes(b"domain", DOMAIN_MASKED_SC1);
    tr.absorb_u64(b"ext_degree", Fq4::DEGREE as u64);
    tr.absorb_u64(b"num_vars", num_vars as u64);
    tr.absorb_ext(claimed_sum);
}

/// Internal per-round transcript sink shared between unmasked non-ZK `SC1` and Libra-masked ZK `SC1`.
trait Sc1RoundSink<E: ExtField> {
    fn on_zero_vars(&mut self, tr: &mut Transcript, f0: E, g0: F);
    fn on_round0(&mut self, tr: &mut Transcript, num_vars: usize, f_poly0: [E; 3]) -> ([E; 2], E);
    fn on_round(&mut self, tr: &mut Transcript, round: usize, f_poly: [E; 3]) -> ([E; 2], E);
}

/// Zero-overhead unmasked sink preserving bit-identical non-ZK `SC1` transcripts.
struct UnmaskedSc1Sink<E> {
    claim: E,
}

impl<E: ExtField> Sc1RoundSink<E> for UnmaskedSc1Sink<E> {
    #[inline]
    fn on_zero_vars(&mut self, tr: &mut Transcript, f0: E, g0: F) {
        self.claim = f0.mul_f(g0);
        absorb_single_ext_header(tr, 0, self.claim);
    }

    #[inline]
    fn on_round0(&mut self, tr: &mut Transcript, num_vars: usize, f_poly0: [E; 3]) -> ([E; 2], E) {
        self.claim = f_poly0[0].add(f_poly0[1]);
        absorb_single_ext_header(tr, num_vars, self.claim);
        tr.absorb_round_poly_ext(&f_poly0);
        let r0 = tr.challenge_ext::<E>(ROUND_CHALLENGE_LABEL);
        ([f_poly0[0], f_poly0[2]], r0)
    }

    #[inline]
    fn on_round(&mut self, tr: &mut Transcript, _round: usize, f_poly: [E; 3]) -> ([E; 2], E) {
        tr.absorb_round_poly_ext(&f_poly);
        let r = tr.challenge_ext::<E>(ROUND_CHALLENGE_LABEL);
        ([f_poly[0], f_poly[2]], r)
    }
}

/// Libra-masked ZK `SC1` round sink over `F_{q^4}` adding `2^{-(i+1)} * delta_link + rho * g_i(t)`
/// in `O(1)` per round.
struct MaskedSc1Sink<'a> {
    mask: &'a UniSumMask4,
    delta_link: Fq4,
    mask_sum: Fq4,
    rho: Fq4,
    mask_prefix: Fq4,
    mask_suffix: Fq4,
    link_scale: F,
    e_final: Fq4,
}

impl<'a> MaskedSc1Sink<'a> {
    fn new(mask: &'a UniSumMask4, delta_link: Fq4) -> Self {
        Self {
            mask,
            delta_link,
            mask_sum: Fq4::ZERO,
            rho: Fq4::ZERO,
            mask_prefix: mask.c0,
            mask_suffix: Fq4::ZERO,
            link_scale: TWO_INV,
            e_final: Fq4::ZERO,
        }
    }

    fn finish_round(&mut self, tr: &mut Transcript, round: usize, f_poly: [Fq4; 3]) -> ([Fq4; 2], Fq4) {
        let g_ev = self.mask.round_evals(round, self.mask_prefix, self.mask_suffix);
        let link_term = self.delta_link.mul_f(self.link_scale);
        let h_poly = [
            f_poly[0].add(link_term).add(self.rho.mul(g_ev[0])),
            f_poly[1].add(link_term).add(self.rho.mul(g_ev[1])),
            f_poly[2].add(link_term).add(self.rho.mul(g_ev[2])),
        ];
        tr.absorb_round_poly_ext(&h_poly);
        let r = tr.challenge_fq4(MASKED_SC1_ROUND_LABEL);

        let c = self.mask.coeffs[round];
        let r2 = r.square();
        self.mask_prefix = self.mask_prefix.add(c[0].mul(r)).add(c[1].mul(r2));
        if round + 1 < self.mask.coeffs.len() {
            let cn = self.mask.coeffs[round + 1];
            self.mask_suffix = self.mask_suffix.sub(cn[0]).sub(cn[1]);
        }
        self.link_scale = self.link_scale.mul(TWO_INV);
        self.e_final = eval_deg2_ext(&h_poly, r);
        ([h_poly[0], h_poly[2]], r)
    }
}

impl<'a> Sc1RoundSink<Fq4> for MaskedSc1Sink<'a> {
    fn on_zero_vars(&mut self, tr: &mut Transcript, f0: Fq4, g0: F) {
        let claimed_sum = f0.mul_f(g0).add(self.delta_link);
        self.mask_sum = self.mask.total_sum();
        absorb_masked_sc1_header(tr, 0, claimed_sum);
        tr.absorb_ext(self.mask_sum);
        self.rho = tr.challenge_fq4_nonzero(MASKED_SC1_RHO_LABEL);
        self.mask_prefix = self.mask.c0;
        self.e_final = claimed_sum.add(self.rho.mul(self.mask_sum));
    }

    fn on_round0(&mut self, tr: &mut Transcript, num_vars: usize, f_poly0: [Fq4; 3]) -> ([Fq4; 2], Fq4) {
        let claimed_sum = f_poly0[0].add(f_poly0[1]).add(self.delta_link);
        self.mask_sum = self.mask.total_sum();
        absorb_masked_sc1_header(tr, num_vars, claimed_sum);
        tr.absorb_ext(self.mask_sum);
        self.rho = tr.challenge_fq4_nonzero(MASKED_SC1_RHO_LABEL);

        self.mask_prefix = self.mask.c0;
        let mut suffix = Fq4::ZERO;
        for c in self.mask.coeffs.iter().skip(1) {
            suffix = suffix.add(c[0]).add(c[1]);
        }
        self.mask_suffix = suffix;
        self.link_scale = TWO_INV;
        self.finish_round(tr, 0, f_poly0)
    }

    fn on_round(&mut self, tr: &mut Transcript, round: usize, f_poly: [Fq4; 3]) -> ([Fq4; 2], Fq4) {
        self.finish_round(tr, round, f_poly)
    }
}

fn round_poly_mixed_generic<E: ExtField>(f: &[E], g: &[F]) -> [E; 3] {
    let half = f.len() / 2;
    let (mut e0, mut e1, mut e2) = (E::ZERO, E::ZERO, E::ZERO);
    for i in 0..half {
        let f0 = f[2 * i];
        let f1 = f[2 * i + 1];
        let g0 = g[2 * i];
        let g1 = g[2 * i + 1];
        e0 = e0.add(f0.mul_f(g0));
        e1 = e1.add(f1.mul_f(g1));
        let f2 = f1.add(f1).sub(f0);
        let g2 = g1.add(g1).sub(g0);
        e2 = e2.add(f2.mul_f(g2));
    }
    [e0, e1, e2]
}

fn round_poly_field_range<E: ExtField>(f: &[E], g: &[E], lo: usize, hi: usize) -> [E; 3] {
    let (mut e0, mut e1, mut e2) = (E::ZERO, E::ZERO, E::ZERO);
    for i in lo..hi {
        let f0 = f[2 * i];
        let f1 = f[2 * i + 1];
        if f0.is_zero() && f1.is_zero() {
            continue;
        }
        let g0 = g[2 * i];
        let g1 = g[2 * i + 1];
        e0 = e0.add(f0.mul(g0));
        e1 = e1.add(f1.mul(g1));
        let f2 = f1.add(f1).sub(f0);
        let g2 = g1.add(g1).sub(g0);
        e2 = e2.add(f2.mul(g2));
    }
    [e0, e1, e2]
}

fn round_poly_field_par<E: ExtField>(f: &[E], g: &[E], threads: usize) -> [E; 3] {
    let half = f.len() / 2;
    let workers = threads.max(1).min(half / PAR_THRESHOLD).max(1);
    if workers <= 1 {
        return round_poly_field_range(f, g, 0, half);
    }
    let partials =
        crate::pool::par_map_range(workers, half, |lo, hi| round_poly_field_range(f, g, lo, hi));
    let mut acc = [E::ZERO; 3];
    for p in partials {
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
        acc[2] = acc[2].add(p[2]);
    }
    acc
}

fn fold_into_field_par<E: ExtField>(src: &[E], dst: &mut [E], r: E, threads: usize) {
    let half = dst.len();
    debug_assert_eq!(src.len(), half * 2);
    let workers = threads.max(1).min(half / PAR_THRESHOLD).max(1);
    if workers <= 1 {
        for i in 0..half {
            let a = src[2 * i];
            dst[i] = a.add(r.mul(src[2 * i + 1].sub(a)));
        }
        return;
    }
    let chunk = crate::pool::split_len(half, workers);
    crate::pool::par_chunks_mut(workers, dst, chunk, |w, dst_slice| {
        let lo = w * chunk;
        for (off, out) in dst_slice.iter_mut().enumerate() {
            let i = lo + off;
            let a = src[2 * i];
            *out = a.add(r.mul(src[2 * i + 1].sub(a)));
        }
    });
}

/// Reinterpret an initialized mutable slice of `Copy` elements as `&mut [MaybeUninit<E>]` for
/// write-only output passes (sound because callers write only initialized `E` values).
#[inline(always)]
fn slice_as_uninit_mut<E: Copy>(s: &mut [E]) -> &mut [core::mem::MaybeUninit<E>] {
    // SAFETY: `MaybeUninit<E>` has identical layout to `E`, and callers write only valid `E`.
    unsafe {
        core::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut core::mem::MaybeUninit<E>, s.len())
    }
}

/// Zero-initialize an uninitialized tail slice, parallelizing when large.
fn zero_uninit_par<E: ExtField>(dst: &mut [core::mem::MaybeUninit<E>], threads: usize) {
    if dst.is_empty() {
        return;
    }
    let workers = threads.max(1).min(dst.len() / PAR_THRESHOLD).max(1);
    if workers <= 1 {
        for slot in dst {
            slot.write(E::ZERO);
        }
    } else {
        let chunk = crate::pool::split_len(dst.len(), workers);
        crate::pool::par_chunks_mut(workers, dst, chunk, |_w, sl| {
            for slot in sl {
                slot.write(E::ZERO);
            }
        });
    }
}

/// Fused dense degree-2 sum-check pass: folds `(fa_cur, ga_cur)` (length `cur_len`, multiple of 4)
/// with challenge `r` into `(fa_nxt, ga_nxt)` (length `half = cur_len / 2`, even) while
/// simultaneously accumulating the next round's evaluations `[e0, e1, e2]` from the folded values
/// while they remain in registers (one memory pass and one worker-pool barrier per round).
#[allow(clippy::too_many_arguments)]
fn fold_and_round_poly_field_uninit_par<E: ExtField>(
    fa_cur: &[E],
    ga_cur: &[E],
    fa_nxt: &mut [core::mem::MaybeUninit<E>],
    ga_nxt: &mut [core::mem::MaybeUninit<E>],
    r: E,
    threads: usize,
    dense_simd: bool,
    dense_v2: bool,
) -> [E; 3] {
    let half = fa_nxt.len();
    debug_assert_eq!(fa_cur.len(), half * 2);
    debug_assert_eq!(ga_cur.len(), half * 2);
    debug_assert_eq!(ga_nxt.len(), half);
    debug_assert_eq!(half % 2, 0);
    let next_pairs = half >> 1;

    let eval_chunk = |pair_lo: usize,
                      fa_dst: &mut [core::mem::MaybeUninit<E>],
                      ga_dst: &mut [core::mem::MaybeUninit<E>]|
     -> [E; 3] {
        #[cfg(target_arch = "x86_64")]
        if dense_simd && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
            // SAFETY: `TypeId` checked `E == Fq4`.
            let (fa_s, ga_s, r_q, fd_s, gd_s) = unsafe {
                (
                    cast_slice_to_fq4(fa_cur),
                    cast_slice_to_fq4(ga_cur),
                    *cast_ref_to_fq4::<E, Fq4>(&r),
                    cast_uninit_slice_to_fq4(fa_dst),
                    cast_uninit_slice_to_fq4(ga_dst),
                )
            };
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
                let res = unsafe {
                    if dense_v2 {
                        crate::sc2_avx512::sc1_dense_fold_eval_v2_ifma(
                            fa_s, ga_s, fd_s, gd_s, r_q, pair_lo,
                        )
                    } else {
                        crate::sc2_avx512::sc1_dense_fold_eval_ifma(
                            fa_s, ga_s, fd_s, gd_s, r_q, pair_lo,
                        )
                    }
                };
                // SAFETY: `TypeId` checked `E == Fq4`.
                return unsafe { [fq4_into_ext(res[0]), fq4_into_ext(res[1]), fq4_into_ext(res[2])] };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: `avx2_allowed()` verified AVX2.
                let res = unsafe {
                    if dense_v2 {
                        crate::sc2_avx2::sc1_dense_fold_eval_v2_avx2(
                            fa_s, ga_s, fd_s, gd_s, r_q, pair_lo,
                        )
                    } else {
                        crate::sc2_avx2::sc1_dense_fold_eval_avx2(
                            fa_s, ga_s, fd_s, gd_s, r_q, pair_lo,
                        )
                    }
                };
                // SAFETY: `TypeId` checked `E == Fq4`.
                return unsafe { [fq4_into_ext(res[0]), fq4_into_ext(res[1]), fq4_into_ext(res[2])] };
            }
        }
        let _ = (dense_simd, dense_v2);
        let count = fa_dst.len() >> 1;
        let (mut e0, mut e1, mut e2) =
            (E::ProdAcc::default(), E::ProdAcc::default(), E::ProdAcc::default());
        for off in 0..count {
            let src_base = (pair_lo + off) << 2;
            let a0 = fa_cur[src_base];
            let f0 = a0.add(r.mul(fa_cur[src_base + 1].sub(a0)));
            let a1 = fa_cur[src_base + 2];
            let f1 = a1.add(r.mul(fa_cur[src_base + 3].sub(a1)));
            fa_dst[2 * off].write(f0);
            fa_dst[2 * off + 1].write(f1);

            let b0 = ga_cur[src_base];
            let g0 = b0.add(r.mul(ga_cur[src_base + 1].sub(b0)));
            let b1 = ga_cur[src_base + 2];
            let g1 = b1.add(r.mul(ga_cur[src_base + 3].sub(b1)));
            ga_dst[2 * off].write(g0);
            ga_dst[2 * off + 1].write(g1);

            if !(f0.is_zero() && f1.is_zero()) {
                e0.mac(f0, g0);
                e1.mac(f1, g1);
                let f2 = f1.add(f1).sub(f0);
                let g2 = g1.add(g1).sub(g0);
                e2.mac(f2, g2);
            }
        }
        [e0.reduce(), e1.reduce(), e2.reduce()]
    };

    let workers = threads.max(1).min(next_pairs / (PAR_THRESHOLD / 2).max(1)).max(1);
    if workers <= 1 {
        return eval_chunk(0, fa_nxt, ga_nxt);
    }

    let pairs_per = crate::pool::split_len(next_pairs, workers);
    let elem_chunk = pairs_per * 2;
    let items: Vec<(&mut [core::mem::MaybeUninit<E>], &mut [core::mem::MaybeUninit<E>])> =
        fa_nxt.chunks_mut(elem_chunk).zip(ga_nxt.chunks_mut(elem_chunk)).collect();
    let partials = crate::pool::par_map_items(workers, items, |w, (f_sl, g_sl)| {
        eval_chunk(w * pairs_per, f_sl, g_sl)
    });
    let mut acc = [E::ZERO; 3];
    for p in partials {
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
        acc[2] = acc[2].add(p[2]);
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn fold_and_round_poly_field_par<E: ExtField>(
    fa_cur: &[E],
    ga_cur: &[E],
    fa_nxt: &mut [E],
    ga_nxt: &mut [E],
    r: E,
    threads: usize,
    dense_simd: bool,
    dense_v2: bool,
) -> [E; 3] {
    fold_and_round_poly_field_uninit_par(
        fa_cur,
        ga_cur,
        slice_as_uninit_mut(fa_nxt),
        slice_as_uninit_mut(ga_nxt),
        r,
        threads,
        dense_simd,
        dense_v2,
    )
}

/// Fused switchover pass for `SC1`: folds `fa_cur` in place with `fa_1` and `r_sw`, materializes
/// `ga_cur[0..alloc_len]` into uninitialized storage from `g_bytes` using pre-expanded `eq_full`,
/// and simultaneously computes the first dense round's `[e0, e1, e2]` in one parallel pass.
#[allow(clippy::too_many_arguments)]
fn fold_fa_and_materialize_ga_uninit_par<E: ExtField>(
    fa_cur: &mut [E],
    fa_1: &[E],
    r_sw: E,
    ga_cur: &mut [core::mem::MaybeUninit<E>],
    g_bytes: &[u8],
    eq_full: &[E],
    k_switch: usize,
    threads: usize,
    dense_v2: bool,
) -> [E; 3] {
    let alloc_len = fa_cur.len();
    debug_assert_eq!(fa_1.len(), alloc_len);
    debug_assert_eq!(ga_cur.len(), alloc_len);
    debug_assert_eq!(alloc_len % 2, 0);
    let block_span = 1usize << k_switch;
    let active_blocks = ((g_bytes.len() + block_span - 1) >> k_switch).min(alloc_len);
    let active_pairs = active_blocks.div_ceil(2);
    let active_elems = active_pairs * 2;

    #[cfg(target_arch = "x86_64")]
    let eq_exp = expand_eq_r_ext(eq_full);
    #[cfg(target_arch = "x86_64")]
    let eq_exp_ref = eq_exp.as_slice();

    let eval_chunk = |pair_lo: usize,
                      fa0_sl: &mut [E],
                      fa1_sl: &[E],
                      ga_dst: &mut [core::mem::MaybeUninit<E>]|
     -> [E; 3] {
        #[cfg(target_arch = "x86_64")]
        if !eq_exp_ref.is_empty() && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
            // SAFETY: `TypeId` checked `E == Fq4`.
            let (f0_s, f1_s, r_q, gd_s, eq_q) = unsafe {
                (
                    cast_mut_slice_to_fq4(fa0_sl),
                    cast_slice_to_fq4(fa1_sl),
                    *cast_ref_to_fq4::<E, Fq4>(&r_sw),
                    cast_uninit_slice_to_fq4(ga_dst),
                    cast_slice_to_fq4(eq_full),
                )
            };
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
                let res = unsafe {
                    if dense_v2 {
                        crate::sc2_avx512::sc1_fold_fa_and_mat_ga_v2_ifma(
                            f0_s,
                            f1_s,
                            r_q,
                            gd_s,
                            g_bytes,
                            eq_exp_ref,
                            pair_lo,
                            active_blocks,
                            k_switch,
                        )
                    } else {
                        crate::sc2_avx512::sc1_fold_fa_and_mat_ga_ifma(
                            f0_s,
                            f1_s,
                            r_q,
                            gd_s,
                            g_bytes,
                            eq_exp_ref,
                            pair_lo,
                            active_blocks,
                            k_switch,
                        )
                    }
                };
                // SAFETY: `TypeId` checked `E == Fq4`.
                return unsafe { [fq4_into_ext(res[0]), fq4_into_ext(res[1]), fq4_into_ext(res[2])] };
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: `avx2_allowed()` verified AVX2.
                let res = unsafe {
                    if dense_v2 {
                        crate::sc2_avx2::sc1_fold_fa_and_mat_ga_v2_avx2(
                            f0_s,
                            f1_s,
                            r_q,
                            gd_s,
                            g_bytes,
                            eq_q,
                            pair_lo,
                            active_blocks,
                            k_switch,
                        )
                    } else {
                        crate::sc2_avx2::sc1_fold_fa_and_mat_ga_avx2(
                            f0_s,
                            f1_s,
                            r_q,
                            gd_s,
                            g_bytes,
                            eq_exp_ref,
                            pair_lo,
                            active_blocks,
                            k_switch,
                        )
                    }
                };
                // SAFETY: `TypeId` checked `E == Fq4`.
                return unsafe { [fq4_into_ext(res[0]), fq4_into_ext(res[1]), fq4_into_ext(res[2])] };
            }
        }
        let _ = dense_v2;
        let count = ga_dst.len() >> 1;
        let (mut e0, mut e1, mut e2) =
            (E::ProdAcc::default(), E::ProdAcc::default(), E::ProdAcc::default());
        for off in 0..count {
            let idx = 2 * off;
            let a0 = fa0_sl[idx];
            let f0 = a0.add(r_sw.mul(fa1_sl[idx].sub(a0)));
            fa0_sl[idx] = f0;
            let a1 = fa0_sl[idx + 1];
            let f1 = a1.add(r_sw.mul(fa1_sl[idx + 1].sub(a1)));
            fa0_sl[idx + 1] = f1;

            let blk0 = 2 * (pair_lo + off);
            let base0 = blk0 << k_switch;
            let avail0 = (g_bytes.len() - base0).min(block_span);
            let g0 = E::dot_u8(&eq_full[..avail0], &g_bytes[base0..base0 + avail0]);
            ga_dst[idx].write(g0);

            let blk1 = blk0 + 1;
            let g1 = if blk1 < active_blocks {
                let base1 = blk1 << k_switch;
                let avail1 = (g_bytes.len() - base1).min(block_span);
                let v = E::dot_u8(&eq_full[..avail1], &g_bytes[base1..base1 + avail1]);
                ga_dst[idx + 1].write(v);
                v
            } else {
                ga_dst[idx + 1].write(E::ZERO);
                E::ZERO
            };

            if !(f0.is_zero() && f1.is_zero()) {
                e0.mac(f0, g0);
                e1.mac(f1, g1);
                let f2 = f1.add(f1).sub(f0);
                let g2 = g1.add(g1).sub(g0);
                e2.mac(f2, g2);
            }
        }
        [e0.reduce(), e1.reduce(), e2.reduce()]
    };

    let acc = if active_pairs == 0 {
        [E::ZERO; 3]
    } else {
        let workers = threads.max(1).min((active_pairs / 512).max(1));
        if workers <= 1 {
            eval_chunk(
                0,
                &mut fa_cur[..active_elems],
                &fa_1[..active_elems],
                &mut ga_cur[..active_elems],
            )
        } else {
            let pairs_per = crate::pool::split_len(active_pairs, workers);
            let elem_chunk = pairs_per * 2;
            let items: Vec<(&mut [E], &[E], &mut [core::mem::MaybeUninit<E>])> = fa_cur
                [..active_elems]
                .chunks_mut(elem_chunk)
                .zip(fa_1[..active_elems].chunks(elem_chunk))
                .zip(ga_cur[..active_elems].chunks_mut(elem_chunk))
                .map(|((f0, f1), g)| (f0, f1, g))
                .collect();
            let partials = crate::pool::par_map_items(workers, items, |w, (f0, f1, g)| {
                eval_chunk(w * pairs_per, f0, f1, g)
            });
            let mut acc = [E::ZERO; 3];
            for p in partials {
                acc[0] = acc[0].add(p[0]);
                acc[1] = acc[1].add(p[1]);
                acc[2] = acc[2].add(p[2]);
            }
            acc
        }
    };

    // Fold any trailing `fa_cur[active_elems..]` elements and zero-fill `ga_cur[active_elems..]`.
    let tail_len = alloc_len - active_elems;
    if tail_len > 0 {
        let workers = threads.max(1).min(tail_len / PAR_THRESHOLD).max(1);
        let f0_tail = &mut fa_cur[active_elems..];
        let f1_tail = &fa_1[active_elems..];
        if workers <= 1 {
            for (a_ref, &b_val) in f0_tail.iter_mut().zip(f1_tail.iter()) {
                let a = *a_ref;
                *a_ref = a.add(r_sw.mul(b_val.sub(a)));
            }
        } else {
            let chunk = crate::pool::split_len(tail_len, workers);
            crate::pool::par_chunks_mut(workers, f0_tail, chunk, |w, dst_slice| {
                let lo = w * chunk;
                let s1_slice = &f1_tail[lo..lo + dst_slice.len()];
                for (a_ref, &b_val) in dst_slice.iter_mut().zip(s1_slice.iter()) {
                    let a = *a_ref;
                    *a_ref = a.add(r_sw.mul(b_val.sub(a)));
                }
            });
        }
        zero_uninit_par(&mut ga_cur[active_elems..], threads);
    }

    acc
}

/// Fused switchover pass for `SC1`: materializes `ga_cur[0..dense_len]` into uninitialized
/// storage from `g_bytes` via delayed `E::Acc` accumulation (parallel first touch) and
/// simultaneously computes the first dense round's `[e0, e1, e2]` against `fa_cur`.
fn materialize_ga_and_round_poly_uninit_par<E: ExtField>(
    fa_cur: &[E],
    ga_cur: &mut [core::mem::MaybeUninit<E>],
    g_bytes: &[u8],
    eq_full: &[E],
    k_switch: usize,
    threads: usize,
) -> [E; 3] {
    let dense_len = fa_cur.len();
    debug_assert_eq!(ga_cur.len(), dense_len);
    debug_assert_eq!(dense_len % 2, 0);
    let block_span = 1usize << k_switch;
    let active_blocks = ((g_bytes.len() + block_span - 1) >> k_switch).min(dense_len);
    let active_pairs = active_blocks.div_ceil(2);
    let active_elems = active_pairs * 2;
    if active_pairs == 0 {
        zero_uninit_par(ga_cur, threads);
        return [E::ZERO; 3];
    }

    let eval_chunk = |pair_lo: usize, ga_dst: &mut [core::mem::MaybeUninit<E>]| -> [E; 3] {
        let count = ga_dst.len() >> 1;
        let (mut e0, mut e1, mut e2) = (E::ZERO, E::ZERO, E::ZERO);
        for off in 0..count {
            let j = pair_lo + off;
            let blk0 = 2 * j;
            let base0 = blk0 << k_switch;
            let avail0 = (g_bytes.len() - base0).min(block_span);
            let g0 = E::dot_u8(&eq_full[..avail0], &g_bytes[base0..base0 + avail0]);
            ga_dst[2 * off].write(g0);

            let blk1 = blk0 + 1;
            let g1 = if blk1 < active_blocks {
                let base1 = blk1 << k_switch;
                let avail1 = (g_bytes.len() - base1).min(block_span);
                let v = E::dot_u8(&eq_full[..avail1], &g_bytes[base1..base1 + avail1]);
                ga_dst[2 * off + 1].write(v);
                v
            } else {
                ga_dst[2 * off + 1].write(E::ZERO);
                E::ZERO
            };

            let f0 = fa_cur[blk0];
            let f1 = fa_cur[blk1];
            if !(f0.is_zero() && f1.is_zero()) {
                e0 = e0.add(f0.mul(g0));
                e1 = e1.add(f1.mul(g1));
                let f2 = f1.add(f1).sub(f0);
                let g2 = g1.add(g1).sub(g0);
                e2 = e2.add(f2.mul(g2));
            }
        }
        [e0, e1, e2]
    };

    let workers = threads.max(1).min((active_pairs / 512).max(1));
    let acc = if workers <= 1 {
        eval_chunk(0, &mut ga_cur[..active_elems])
    } else {
        let pairs_per = crate::pool::split_len(active_pairs, workers);
        let items: Vec<&mut [core::mem::MaybeUninit<E>]> =
            ga_cur[..active_elems].chunks_mut(pairs_per * 2).collect();
        let partials = crate::pool::par_map_items(workers, items, |w, dst_sl| {
            eval_chunk(w * pairs_per, dst_sl)
        });
        let mut acc = [E::ZERO; 3];
        for p in partials {
            acc[0] = acc[0].add(p[0]);
            acc[1] = acc[1].add(p[1]);
            acc[2] = acc[2].add(p[2]);
        }
        acc
    };
    zero_uninit_par(&mut ga_cur[active_elems..], threads);
    acc
}

/// Fused switchover pass for `SC1`: materializes `ga_cur[0..active_blocks]` from `g_bytes` via
/// delayed `E::Acc` accumulation and simultaneously computes the first dense round's `[e0, e1, e2]`
/// against already-materialized `fa_cur`.
fn materialize_ga_and_round_poly_par<E: ExtField>(
    fa_cur: &[E],
    ga_cur: &mut [E],
    g_bytes: &[u8],
    eq_full: &[E],
    k_switch: usize,
    threads: usize,
) -> [E; 3] {
    materialize_ga_and_round_poly_uninit_par(
        fa_cur,
        slice_as_uninit_mut(ga_cur),
        g_bytes,
        eq_full,
        k_switch,
        threads,
    )
}

/// Runtime toggle for truncating dense SC1 tables to the 4-aligned active prefix
/// (`STELE_SC1_DENSE_TRUNC=0` allocates and streams full power-of-two `dense_len` tables).
#[inline]
fn sc1_dense_trunc_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_DENSE_TRUNC").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// 4-aligned active prefix length bounded by power-of-two `cur_len` (maintains
/// `2 * ((act.div_ceil(2)).next_multiple_of(2)) == act.next_multiple_of(4)` for `cur_len >= 4`).
#[inline]
fn padded_active_len(active_len: usize, cur_len: usize) -> usize {
    let act = active_len.max(1).min(cur_len);
    if cur_len >= 4 {
        act.next_multiple_of(4).min(cur_len)
    } else {
        cur_len
    }
}

/// Run dense degree-2 sum-check rounds `start_round..num_vars` with fused fold+next-eval passes.
///
/// Only the prefix `0..active_len` may be non-zero in `(fa_cur, ga_cur)` (padded with zeros to
/// `padded_active_len(active_len, cur_len)`); trailing indices `active_len..cur_len` are
/// implicitly zero and fold to zero in every subsequent round.
#[allow(clippy::too_many_arguments)]
fn run_fused_dense_product_rounds<E: ExtField, S: Sc1RoundSink<E>>(
    mut fa_cur: Vec<E>,
    mut ga_cur: Vec<E>,
    mut fa_nxt: Vec<E>,
    mut ga_nxt: Vec<E>,
    mut cur_len: usize,
    mut active_len: usize,
    mut poly_raw: [E; 3],
    start_round: usize,
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
    round_polys: &mut Vec<[E; 2]>,
    challenges: &mut Vec<E>,
    mut mask_time: Option<&mut std::time::Duration>,
    dense_simd: bool,
    dense_v2: bool,
) -> (E, E) {
    active_len = active_len.max(1).min(cur_len);
    for round in start_round..num_vars {
        let t_sink = if mask_time.is_some() { Some(std::time::Instant::now()) } else { None };
        let (poly, r) = sink.on_round(tr, round, poly_raw);
        if let (Some(acc), Some(t)) = (mask_time.as_deref_mut(), t_sink) {
            *acc += t.elapsed();
        }
        round_polys.push(poly);
        challenges.push(r);
        let half = cur_len >> 1;
        let next_active = active_len.div_ceil(2);
        if round + 1 < num_vars {
            let cur_padded = padded_active_len(active_len, cur_len);
            let next_even = cur_padded >> 1;
            let next_padded = padded_active_len(next_active, half);
            if fa_nxt.len() < next_padded {
                debug_assert!(fa_nxt.is_empty() && ga_nxt.is_empty());
                debug_assert!(fa_nxt.capacity() >= next_padded && ga_nxt.capacity() >= next_padded);
                poly_raw = fold_and_round_poly_field_uninit_par(
                    &fa_cur[..cur_padded],
                    &ga_cur[..cur_padded],
                    &mut fa_nxt.spare_capacity_mut()[..next_even],
                    &mut ga_nxt.spare_capacity_mut()[..next_even],
                    r,
                    threads,
                    dense_simd,
                    dense_v2,
                );
                for slot in &mut fa_nxt.spare_capacity_mut()[next_even..next_padded] {
                    slot.write(E::ZERO);
                }
                for slot in &mut ga_nxt.spare_capacity_mut()[next_even..next_padded] {
                    slot.write(E::ZERO);
                }
                // SAFETY: `0..next_even` was written by `fold_and_round_poly_field_uninit_par`
                // and `next_even..next_padded` was zero-filled above.
                unsafe {
                    fa_nxt.set_len(next_padded);
                    ga_nxt.set_len(next_padded);
                }
            } else {
                poly_raw = fold_and_round_poly_field_par(
                    &fa_cur[..cur_padded],
                    &ga_cur[..cur_padded],
                    &mut fa_nxt[..next_even],
                    &mut ga_nxt[..next_even],
                    r,
                    threads,
                    dense_simd,
                    dense_v2,
                );
                for slot in &mut fa_nxt[next_even..next_padded] {
                    *slot = E::ZERO;
                }
                for slot in &mut ga_nxt[next_even..next_padded] {
                    *slot = E::ZERO;
                }
            }
        } else {
            let a0 = fa_cur[0];
            let f_fin = a0.add(r.mul(fa_cur[1].sub(a0)));
            let b0 = ga_cur[0];
            let g_fin = b0.add(r.mul(ga_cur[1].sub(b0)));
            if fa_nxt.is_empty() {
                fa_nxt.push(f_fin);
                ga_nxt.push(g_fin);
            } else {
                fa_nxt[0] = f_fin;
                ga_nxt[0] = g_fin;
            }
        }
        core::mem::swap(&mut fa_cur, &mut fa_nxt);
        core::mem::swap(&mut ga_cur, &mut ga_nxt);
        cur_len = half;
        active_len = next_active;
    }
    (fa_cur[0], ga_cur[0])
}

fn fold_field_in_place<E: ExtField>(table: &mut Vec<E>, r: E) {
    let half = table.len() / 2;
    for i in 0..half {
        let a = table[2 * i];
        let b = table[2 * i + 1];
        table[i] = a.add(r.mul(b.sub(a)));
    }
    table.truncate(half);
}

/// Generic single-pass degree-2 sum-check prover for `sum_{x in {0,1}^ell} f(x) * g(x)`
/// over extension field `E` with base-field `g: &[F]`.
pub fn prove_product_mixed_ext<E: ExtField>(
    f: &[E],
    g: &[F],
    tr: &mut Transcript,
) -> (SumcheckProofExt<E>, Vec<E>, E, E) {
    assert_eq!(f.len(), g.len(), "f and g must have equal length");
    assert!(f.len().is_power_of_two(), "table length must be a power of two");
    let num_vars = f.len().trailing_zeros() as usize;

    if num_vars == 0 {
        let claim = f[0].mul_f(g[0]);
        absorb_single_ext_header(tr, 0, claim);
        return (
            SumcheckProofExt { claim, round_polys: Vec::new() },
            Vec::new(),
            f[0],
            E::from_base(g[0]),
        );
    }

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);

    let poly0 = round_poly_mixed_generic(f, g);
    let claim = poly0[0].add(poly0[1]);
    absorb_single_ext_header(tr, num_vars, claim);
    tr.absorb_round_poly_ext(&poly0);
    let r0 = tr.challenge_ext::<E>(ROUND_CHALLENGE_LABEL);
    round_polys.push([poly0[0], poly0[2]]);
    challenges.push(r0);

    let mut fa = fold_field(f, r0);
    let mut ga = fold_base_ext(g, r0);

    for _ in 1..num_vars {
        let poly = round_poly_field_range(&fa, &ga, 0, fa.len() / 2);
        tr.absorb_round_poly_ext(&poly);
        let r = tr.challenge_ext::<E>(ROUND_CHALLENGE_LABEL);
        fold_field_in_place(&mut fa, r);
        fold_field_in_place(&mut ga, r);
        round_polys.push([poly[0], poly[2]]);
        challenges.push(r);
    }

    (SumcheckProofExt { claim, round_polys }, challenges, fa[0], ga[0])
}

/// Generic single-pass degree-2 sum-check verifier over extension field `E`.
///
/// Checks round count and limb canonicality, reconstructs `g_b(1) = expected - g_b(0)` in every
/// round, and absorbs the full `[g_b(0), g_b(1), g_b(2)]` into the transcript before squeezing
/// the round challenge. Returns `Some((expected_final_eval, challenges))` on success.
pub fn verify_sumcheck_ext<E: ExtField>(
    proof: &SumcheckProofExt<E>,
    num_vars: usize,
    tr: &mut Transcript,
) -> Option<(E, Vec<E>)> {
    if proof.round_polys.len() != num_vars || !proof.claim.is_canonical() {
        return None;
    }
    for poly in &proof.round_polys {
        if !poly[0].is_canonical() || !poly[1].is_canonical() {
            return None;
        }
    }

    absorb_single_ext_header(tr, num_vars, proof.claim);

    let mut expected = proof.claim;
    let mut challenges = Vec::with_capacity(num_vars);
    for poly in &proof.round_polys {
        let full = [poly[0], expected.sub(poly[0]), poly[1]];
        tr.absorb_round_poly_ext(&full);
        let r = tr.challenge_ext::<E>(ROUND_CHALLENGE_LABEL);
        expected = eval_deg2_ext(&full, r);
        challenges.push(r);
    }

    Some((expected, challenges))
}

/// Verify a single-pass product sum-check over extension field `E` against explicit externally
/// supplied final evaluations `(claimed_f, claimed_g)`.
pub fn verify_product_with_evals_ext<E: ExtField>(
    proof: &SumcheckProofExt<E>,
    num_vars: usize,
    tr: &mut Transcript,
    claimed_f: E,
    claimed_g: E,
) -> Option<Vec<E>> {
    if !claimed_f.is_canonical() || !claimed_g.is_canonical() {
        return None;
    }
    let (expected, challenges) = verify_sumcheck_ext(proof, num_vars, tr)?;
    if claimed_f.mul(claimed_g) == expected {
        Some(challenges)
    } else {
        None
    }
}

/// Exact upper bound (in bytes) on the peak working-table allocation of
/// `prove_selection_u8_single_ext::<E>` (or `reps` parallel copies over `E`).
pub fn selection_sumcheck_peak_table_bytes_ext<E: ExtField>(
    num_vars: usize,
    ell_w: usize,
    reps: usize,
) -> usize {
    let elem = core::mem::size_of::<E>();
    let lo_w = ell_w / 2;
    let hi_w = ell_w - lo_w;
    let m_eq = reps * ((1usize << lo_w) + (1usize << hi_w)) * elem;
    if num_vars <= 1 {
        return m_eq;
    }
    let k_switch = num_vars.min(SELECTION_SWITCH_ROUND);
    let dense_len = 1usize << (num_vars - k_switch);
    let max_conv_lo = 1usize << lo_w;
    let max_eq_r = 1usize << (k_switch - 1);
    let m_small = reps * (max_conv_lo + max_eq_r) * elem;
    let phase_sw = m_eq + m_small + 2 * reps * dense_len * elem;
    if dense_len == 1 {
        return phase_sw;
    }
    let phase_ga = 2 * reps * dense_len * elem + reps * (1usize << k_switch) * elem;
    let phase_dense = 3 * reps * dense_len * elem;
    let peak = phase_sw.max(phase_ga).max(phase_dense);
    // Streaming rounds `1..k_switch - 1` with pair tables hold two tables of `2^b` elements per
    // entry of the folded low table.
    let b_max = selection_pair_table_max_round_for(true).min(k_switch.saturating_sub(2));
    if b_max >= 1 {
        peak.max(m_eq + m_small + reps * 2 * (max_conv_lo << b_max) * elem)
    } else {
        peak
    }
}

/// Generic two-way little-endian split of `eq_table_ext(tau)` over `E`.
struct SplitEqTableExt<E: ExtField> {
    lo_bits: usize,
    mask: usize,
    lo: Vec<E>,
    hi: Vec<E>,
}

impl<E: ExtField> SplitEqTableExt<E> {
    fn new(tau: &[E]) -> Self {
        Self::new_with_lo_bits(tau, tau.len() / 2)
    }

    fn new_with_lo_bits(tau: &[E], lo_bits: usize) -> Self {
        let lo_bits = lo_bits.min(tau.len());
        let mask = (1usize << lo_bits) - 1;
        let lo = eq_table_ext(&tau[..lo_bits]);
        let hi = eq_table_ext(&tau[lo_bits..]);
        Self { lo_bits, mask, lo, hi }
    }

    #[inline(always)]
    fn eval(&self, k: usize) -> E {
        self.hi[k >> self.lo_bits].mul(self.lo[k & self.mask])
    }

    fn heap_bytes(&self) -> usize {
        (self.lo.len() + self.hi.len()) * core::mem::size_of::<E>()
    }
}

#[inline]
fn eval_g_block_u8_ext<E: ExtField>(g_bytes: &[u8], base: usize, eq_r: &[E]) -> E {
    if base >= g_bytes.len() {
        return E::ZERO;
    }
    let avail = (g_bytes.len() - base).min(eq_r.len());
    E::dot_u8(&eq_r[..avail], &g_bytes[base..base + avail])
}

#[inline]
fn fold_small_slice_ext<E: ExtField>(src: &[E], r_slice: &[E]) -> E {
    let b = r_slice.len();
    debug_assert_eq!(src.len(), 1usize << b);
    debug_assert!((1..=SELECTION_SWITCH_ROUND).contains(&b));
    let r0 = r_slice[0];
    if b == 1 {
        return src[0].add(r0.mul(src[1].sub(src[0])));
    }
    let mut buf = [E::ZERO; 1 << (SELECTION_SWITCH_ROUND - 1)];
    let mut half = src.len() >> 1;
    for i in 0..half {
        let a = src[2 * i];
        buf[i] = a.add(r0.mul(src[2 * i + 1].sub(a)));
    }
    for &r in &r_slice[1..] {
        half >>= 1;
        for i in 0..half {
            let a = buf[2 * i];
            buf[i] = a.add(r.mul(buf[2 * i + 1].sub(a)));
        }
    }
    buf[0]
}

fn build_folded_lo_table_ext<E: ExtField>(split: &SplitEqTableExt<E>, r_slice: &[E]) -> Vec<E> {
    let span = 1usize << r_slice.len();
    if split.lo.len() < span {
        return Vec::new();
    }
    let out_len = split.lo.len() - span + 1;
    let mut out = Vec::with_capacity(out_len);
    for lo in 0..out_len {
        out.push(fold_small_slice_ext(&split.lo[lo..lo + span], r_slice));
    }
    out
}

#[inline]
fn fold_half_block_selection_ext<E: ExtField>(
    split: &SplitEqTableExt<E>,
    conv_lo: &[E],
    eq_r: &[E],
    k_start: usize,
    s_lo: usize,
    s_hi: usize,
) -> E {
    let span = eq_r.len();
    if s_lo >= s_hi {
        return E::ZERO;
    }
    let count = s_hi - s_lo;
    let hi0 = k_start >> split.lo_bits;
    let hi_last = (k_start + count - 1) >> split.lo_bits;
    if count == span && hi0 == hi_last {
        let lo = k_start & split.mask;
        split.hi[hi0].mul(conv_lo[lo])
    } else if hi0 == hi_last {
        let lo0 = k_start & split.mask;
        let mut acc = E::ZERO;
        for t in 0..count {
            acc = acc.add(eq_r[s_lo + t].mul(split.lo[lo0 + t]));
        }
        split.hi[hi0].mul(acc)
    } else {
        let mut acc = E::ZERO;
        for t in 0..count {
            let k = k_start + t;
            acc = acc.add(eq_r[s_lo + t].mul(split.eval(k)));
        }
        acc
    }
}

/// Single-pass Round-0 polynomial `[e0, e1, e2]` over `E` for crop rows `dy_lo..dy_hi`,
/// keeping all delayed-reduction accumulators in scalar stack registers.
fn round0_selection_single_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    g_bytes: &[u8],
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let mut totals = [E::ZERO; 3];
    if sel.row_len == 0 || dy_lo >= dy_hi {
        return totals;
    }

    let lo_bits = split.lo_bits;
    let block_len = 1usize << lo_bits;
    let mask = split.mask;
    let lo_tab = &split.lo;

    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let k_row = dy * sel.row_len;
        let mut off = 0usize;

        while off < sel.row_len {
            let k_seg = k_row + off;
            let hi = k_seg >> lo_bits;
            let lo_start = k_seg & mask;
            let seg_len = (sel.row_len - off).min(block_len - lo_start);
            let j_seg = j_row + off;
            let j_end = j_seg + seg_len;

            let mut acc0 = E::Acc::ZERO;
            let mut acc1 = E::Acc::ZERO;
            let mut acc_s = E::Acc::ZERO;

            let mut cur_j = j_seg;
            let mut cur_lo = lo_start;

            if (cur_j & 1) == 1 && cur_j < j_end {
                let g0 = byte_at(g_bytes, cur_j - 1);
                let g1 = byte_at(g_bytes, cur_j);
                let q1 = lo_tab[cur_lo];
                acc1.mac_u8(q1, g1);
                acc_s.mac_pair_sum_u8(E::ZERO, q1, g0, g1);
                cur_j += 1;
                cur_lo += 1;
            }

            let pair_end = j_end & !1usize;
            if pair_end <= g_bytes.len() {
                if cur_j < pair_end {
                    let n2 = pair_end - cur_j;
                    let [p0, p1, ps] =
                        E::dot_u8_pairs(&lo_tab[cur_lo..cur_lo + n2], &g_bytes[cur_j..pair_end]);
                    acc0.add_ext(p0);
                    acc1.add_ext(p1);
                    acc_s.add_ext(ps);
                    cur_j = pair_end;
                    cur_lo += n2;
                }
            } else {
                while cur_j < pair_end {
                    let g0 = byte_at(g_bytes, cur_j);
                    let g1 = byte_at(g_bytes, cur_j + 1);
                    let q0 = lo_tab[cur_lo];
                    let q1 = lo_tab[cur_lo + 1];
                    acc0.mac_u8(q0, g0);
                    acc1.mac_u8(q1, g1);
                    acc_s.mac_pair_sum_u8(q0, q1, g0, g1);
                    cur_j += 2;
                    cur_lo += 2;
                }
            }

            if cur_j < j_end {
                let g0 = byte_at(g_bytes, cur_j);
                let g1 = byte_at(g_bytes, cur_j + 1);
                let q0 = lo_tab[cur_lo];
                acc0.mac_u8(q0, g0);
                acc_s.mac_pair_sum_u8(q0, E::ZERO, g0, g1);
            }

            let s0 = acc0.reduce();
            let s1 = acc1.reduce();
            let ss = acc_s.reduce();
            let three_s0 = s0.add(s0).add(s0);
            let two_s1 = s1.add(s1);
            let six_s1 = two_s1.add(two_s1).add(two_s1);
            let two_ss = ss.add(ss);
            let s2 = three_s0.add(six_s1).sub(two_ss);
            let h = split.hi[hi];
            totals[0] = totals[0].add(h.mul(s0));
            totals[1] = totals[1].add(h.mul(s1));
            totals[2] = totals[2].add(h.mul(s2));

            off += seg_len;
        }
    }

    totals
}

/// Single-pass streaming Round `b in 1..k_switch - 1` over `E` for crop rows `dy_lo..dy_hi`.
fn round_b_selection_single_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    conv_lo: &[E],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let mut totals = [E::ZERO; 3];
    if sel.row_len == 0 || dy_lo >= dy_hi {
        return totals;
    }

    let span = 1usize << b;
    let pair_span = span << 1;
    let pair_shift = b + 1;
    let lo_bits = split.lo_bits;
    let mask = split.mask;

    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let j_row_end = j_row + sel.row_len;
        let k_row = dy * sel.row_len;

        let pair_lo = j_row >> pair_shift;
        let pair_hi = (j_row_end - 1) >> pair_shift;

        let mut cur_hi = usize::MAX;
        let mut hi_acc = [E::ZERO; 3];

        for pair_idx in pair_lo..=pair_hi {
            let p_base = pair_idx << pair_shift;
            let mid = p_base + span;
            let p_end = p_base + pair_span;

            let is_interior = p_base >= j_row && p_end <= j_row_end;
            if is_interior {
                let k_base = k_row + (p_base - j_row);
                let hi0 = k_base >> lo_bits;
                let hi_last = (k_base + pair_span - 1) >> lo_bits;
                if hi0 == hi_last {
                    if hi0 != cur_hi {
                        if cur_hi != usize::MAX {
                            let h = split.hi[cur_hi];
                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                            hi_acc = [E::ZERO; 3];
                        }
                        cur_hi = hi0;
                    }
                    let lo0 = k_base & mask;
                    let lo1 = lo0 + span;
                    let f0 = conv_lo[lo0];
                    let f1 = conv_lo[lo1];
                    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
                    let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_r);
                    let f2 = f1.add(f1).sub(f0);
                    let g2 = g1.add(g1).sub(g0);
                    hi_acc[0] = hi_acc[0].add(f0.mul(g0));
                    hi_acc[1] = hi_acc[1].add(f1.mul(g1));
                    hi_acc[2] = hi_acc[2].add(f2.mul(g2));
                    continue;
                }
            }

            let l_start = j_row.max(p_base);
            let l_end = j_row_end.min(mid);
            let r_start = j_row.max(mid);
            let r_end = j_row_end.min(p_end);

            let f0 = if l_start < l_end {
                fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (l_start - j_row),
                    l_start - p_base,
                    l_end - p_base,
                )
            } else {
                E::ZERO
            };
            let f1 = if r_start < r_end {
                fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (r_start - j_row),
                    r_start - mid,
                    r_end - mid,
                )
            } else {
                E::ZERO
            };
            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_r);
            let f2 = f1.add(f1).sub(f0);
            let g2 = g1.add(g1).sub(g0);
            totals[0] = totals[0].add(f0.mul(g0));
            totals[1] = totals[1].add(f1.mul(g1));
            totals[2] = totals[2].add(f2.mul(g2));
        }

        if cur_hi != usize::MAX {
            let h = split.hi[cur_hi];
            totals[0] = totals[0].add(h.mul(hi_acc[0]));
            totals[1] = totals[1].add(h.mul(hi_acc[1]));
            totals[2] = totals[2].add(h.mul(hi_acc[2]));
        }
    }

    totals
}

/// Largest streaming round `b` that uses [`round_b_selection_pair_tables_rows`]
/// (`STELE_SC1_PAIR_TABLES`, `0` disables; the tables hold `2^(b+1)` elements per entry of the
/// folded low table, so the gain shrinks as `b` grows).
fn selection_pair_table_max_round() -> usize {
    selection_pair_table_max_round_for(false)
}

/// Whether pair tables of `entries` field elements are used in streaming round `b` of a
/// `num_vars`-variable SC1: rounds up to [`selection_pair_table_max_round_for`]`(true)`, where
/// round 4 and later also need the tables to stay below 1/8 of the hypercube (small images keep
/// the per-pair path, whose working set is smaller).
fn round4_pair_tables_ok(b: usize, entries: usize, num_vars: usize) -> bool {
    b <= selection_pair_table_max_round_for(true)
        && (b < 4 || entries <= (1usize << num_vars) / 8)
}

/// Last streaming round with pair tables. `STELE_SC1_PAIR_TABLES=<b>` sets it for every edit;
/// otherwise it is 4 for the edits whose round-4 tables measured faster (`round4_edit`: crop,
/// grayscale, redaction, crop+redaction, 2x downscale; `STELE_SC1_PT4=0` restores 3) and 3 for
/// the others.
fn selection_pair_table_max_round_for(round4_edit: bool) -> usize {
    static ENV_B: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static PT4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_b = *ENV_B.get_or_init(|| {
        std::env::var("STELE_SC1_PAIR_TABLES").ok().and_then(|v| v.parse::<usize>().ok())
    });
    let pt4 = *PT4.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_PT4").ok().as_deref(), Some("0") | Some("false"))
    });
    env_b
        .unwrap_or(if round4_edit && pt4 { 4 } else { 3 })
        .min(SELECTION_SWITCH_ROUND)
}

/// Weight tables for [`round_b_selection_pair_tables_rows`]: with `span = eq_r.len()`,
/// `w0[lo * span + i] = conv_lo[lo] * eq_r[i]` and
/// `w2[lo * span + i] = (2 * conv_lo[lo + span] - conv_lo[lo]) * eq_r[i]`.
fn build_selection_pair_tables<E: ExtField>(conv_lo: &[E], eq_r: &[E]) -> (Vec<E>, Vec<E>) {
    let span = eq_r.len();
    let mut w0 = Vec::with_capacity(conv_lo.len() * span);
    for &f in conv_lo {
        for &e in eq_r {
            w0.push(f.mul(e));
        }
    }
    let n2 = conv_lo.len().saturating_sub(span);
    let mut w2 = Vec::with_capacity(n2 * span);
    for lo in 0..n2 {
        let f1 = conv_lo[lo + span];
        let f2 = f1.add(f1).sub(conv_lo[lo]);
        for &e in eq_r {
            w2.push(f2.mul(e));
        }
    }
    (w0, w2)
}

/// [`build_grayscale_pair_tables`] with the products computed in parallel by
/// [`outer_product_par`] (identical tables).
fn build_grayscale_pair_tables_fast<E: ExtField>(
    convs: &[Vec<E>; 3],
    eq_r: &[E],
    group: usize,
    threads: usize,
) -> (Vec<E>, Vec<E>) {
    let span = eq_r.len();
    let positions = 3 * group;
    let f = |j: usize| -> Option<E> { convs[j % 3].get(j / 3).copied() };
    let mut f0v = Vec::with_capacity(positions);
    let mut f2v = Vec::with_capacity(positions);
    for j in 0..positions {
        let f0 = f(j);
        f2v.push(match (f0, f(j + span)) {
            (Some(a), Some(c)) => c.add(c).sub(a),
            _ => E::ZERO,
        });
        f0v.push(f0.unwrap_or(E::ZERO));
    }
    (outer_product_par(&f0v, eq_r, threads), outer_product_par(&f2v, eq_r, threads))
}

/// Runtime toggle for [`build_grayscale_pair_tables_fast`] (`STELE_SC1_GRAY_TBL_FAST=0` restores
/// the serial build).
#[inline]
fn sc1_gray_tbl_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_GRAY_TBL_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Weight tables of the grayscale streaming rounds, indexed by the input byte position
/// `j = 3 * lo + phase` inside one high-table group of `group` low-table entries: with
/// `f(j) = convs[j % 3][j / 3]` and `span = eq_r.len()`, `w0[j * span + i] = f(j) * eq_r[i]` and
/// `w2[j * span + i] = (2 * f(j + span) - f(j)) * eq_r[i]`. Positions without a folded entry
/// (half-blocks that leave the group) hold zero and are never read.
fn build_grayscale_pair_tables<E: ExtField>(
    convs: &[Vec<E>; 3],
    eq_r: &[E],
    group: usize,
) -> (Vec<E>, Vec<E>) {
    let span = eq_r.len();
    let positions = 3 * group;
    let f = |j: usize| -> Option<E> { convs[j % 3].get(j / 3).copied() };
    let mut w0 = Vec::with_capacity(positions * span);
    let mut w2 = Vec::with_capacity(positions * span);
    for j in 0..positions {
        let f0 = f(j);
        let f2 = match (f0, f(j + span)) {
            (Some(a), Some(c)) => c.add(c).sub(a),
            _ => E::ZERO,
        };
        let f0 = f0.unwrap_or(E::ZERO);
        for &e in eq_r {
            w0.push(f0.mul(e));
            w2.push(f2.mul(e));
        }
    }
    (w0, w2)
}

/// Streaming round `b` for crop rows `dy_lo..dy_hi` with precomputed weight tables.
///
/// For a pair-block inside a row and inside one high-table group, the three products of
/// [`round_b_selection_single_rows`] are linear in the block's bytes:
/// `f0 g0 = sum_i x_i (f0 e_i)`, `f1 g1 = sum_i y_i (f1 e_i)` and
/// `f2 g2 = sum_i (2 y_i - x_i) (f2 e_i)`, where `x`, `y` are the two byte halves, `e = eq_r`
/// and `f0, f1, f2` depend only on the block's low-table index. Consecutive such blocks are
/// summed as one run of byte-times-table-entry products with a single reduction per run. All
/// other blocks take the same path as `round_b_selection_single_rows`; the totals are equal.
#[allow(clippy::too_many_arguments)]
fn round_b_selection_pair_tables_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    conv_lo: &[E],
    w0: &[E],
    w2: &[E],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let mut totals = [E::ZERO; 3];
    if sel.row_len == 0 || dy_lo >= dy_hi {
        return totals;
    }

    let span = 1usize << b;
    let pair_span = span << 1;
    let pair_shift = b + 1;
    let lo_bits = split.lo_bits;
    let mask = split.mask;

    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let j_row_end = j_row + sel.row_len;
        let k_row = dy * sel.row_len;

        let pair_first = j_row >> pair_shift;
        let pair_last = (j_row_end - 1) >> pair_shift;

        let mut pair_idx = pair_first;
        while pair_idx <= pair_last {
            let p_base = pair_idx << pair_shift;
            let mid = p_base + span;
            let p_end = p_base + pair_span;

            if p_base >= j_row && p_end <= j_row_end {
                let k_base = k_row + (p_base - j_row);
                let lo0 = k_base & mask;
                // Whole pair-blocks left in the row, in the high-table group, and in `g_bytes`.
                let in_row = (j_row_end - p_base) >> pair_shift;
                let in_group = (mask + 1 - lo0) >> pair_shift;
                let in_bytes = g_bytes.len().saturating_sub(p_base) >> pair_shift;
                let run = in_row.min(in_group).min(in_bytes);
                if run >= 1 {
                    let s = E::dot_u8_pair_blocks(
                        &g_bytes[p_base..p_base + run * pair_span],
                        &w0[lo0 * span..],
                        &w2[lo0 * span..],
                        span,
                    );
                    let h = split.hi[k_base >> lo_bits];
                    totals[0] = totals[0].add(h.mul(s[0]));
                    totals[1] = totals[1].add(h.mul(s[1]));
                    totals[2] = totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                    pair_idx += run;
                    continue;
                }
            }

            let l_start = j_row.max(p_base);
            let l_end = j_row_end.min(mid);
            let r_start = j_row.max(mid);
            let r_end = j_row_end.min(p_end);

            let f0 = if l_start < l_end {
                fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (l_start - j_row),
                    l_start - p_base,
                    l_end - p_base,
                )
            } else {
                E::ZERO
            };
            let f1 = if r_start < r_end {
                fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (r_start - j_row),
                    r_start - mid,
                    r_end - mid,
                )
            } else {
                E::ZERO
            };
            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_r);
            let f2 = f1.add(f1).sub(f0);
            let g2 = g1.add(g1).sub(g0);
            totals[0] = totals[0].add(f0.mul(g0));
            totals[1] = totals[1].add(f1.mul(g1));
            totals[2] = totals[2].add(f2.mul(g2));
            pair_idx += 1;
        }
    }

    totals
}

/// Switchover round `b = k_switch - 1` for a single pass over `E` on disjoint block slice
/// `[blk_lo, blk_lo + fa0_slice.len())`.
fn switchover_block_range_single<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    conv_lo: &[E],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    blk_lo: usize,
    fa0_slice: &mut [E],
    fa1_slice: &mut [E],
) -> [E; 3] {
    let count = fa0_slice.len();
    let mut totals = [E::ZERO; 3];
    if count == 0 {
        return totals;
    }

    let span = 1usize << b;
    let pair_span = span << 1;
    let pair_shift = b + 1;
    let blk_hi = blk_lo + count;
    let byte_lo = blk_lo << pair_shift;
    let byte_hi = blk_hi << pair_shift;

    let (dy_lo, dy_hi) = rows_intersecting_bytes(sel, byte_lo, byte_hi);
    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let j_row_end = j_row + sel.row_len;
        let k_row = dy * sel.row_len;

        let active_lo = j_row.max(byte_lo);
        let active_hi = j_row_end.min(byte_hi);
        if active_lo >= active_hi {
            continue;
        }
        let pair_lo = active_lo >> pair_shift;
        let pair_hi = (active_hi - 1) >> pair_shift;

        for pair_idx in pair_lo..=pair_hi {
            let local = pair_idx - blk_lo;
            let p_base = pair_idx << pair_shift;
            let mid = p_base + span;
            let p_end = p_base + pair_span;

            let l_start = j_row.max(p_base);
            let l_end = j_row_end.min(mid);
            let r_start = j_row.max(mid);
            let r_end = j_row_end.min(p_end);

            if l_start < l_end {
                let f0 = fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (l_start - j_row),
                    l_start - p_base,
                    l_end - p_base,
                );
                fa0_slice[local] = fa0_slice[local].add(f0);
            }
            if r_start < r_end {
                let f1 = fold_half_block_selection_ext(
                    split,
                    conv_lo,
                    eq_r,
                    k_row + (r_start - j_row),
                    r_start - mid,
                    r_end - mid,
                );
                fa1_slice[local] = fa1_slice[local].add(f1);
            }
        }
    }

    for local in 0..count {
        let f0 = fa0_slice[local];
        let f1 = fa1_slice[local];
        if f0.is_zero() && f1.is_zero() {
            continue;
        }
        let pair_idx = blk_lo + local;
        let p_base = pair_idx << pair_shift;
        let mid = p_base + span;
        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
        let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_r);
        let f2 = f1.add(f1).sub(f0);
        let g2 = g1.add(g1).sub(g0);
        totals[0] = totals[0].add(f0.mul(g0));
        totals[1] = totals[1].add(f1.mul(g1));
        totals[2] = totals[2].add(f2.mul(g2));
    }

    totals
}

/// Prove a single-pass degree-2 sum-check `sum_{x in {0,1}^{num_vars}} q_T(tau, x) * g_bytes(x)`
/// over extension field `E` (e.g., `Fq4` for >250-bit Fiat--Shamir round-by-round soundness).
///
/// Produces bit-identical proofs, challenges, and final evaluations to `prove_product_mixed_ext`
/// on a materialized dense `q_T` table while never allocating a full `2^{num_vars}` `E` table:
/// - Rounds `0..k_switch` (`k_switch = min(6, num_vars)`) stream over the sparse crop rows,
///   keep `g_bytes` as `u8` with `E::Acc` delayed reduction, and use pre-convolved `conv_lo`
///   tables so interior half-blocks require zero per-pixel multiplications on `q_T`.
/// - Rounds `k_switch..num_vars` operate on pre-allocated ping-pong buffers of lengths
///   `L = 2^{num_vars - k_switch}` and `L / 2` with zero per-round allocations.
///
/// Returns `(proof, challenges, (f_folded, g_folded), peak_table_bytes)`.
pub fn prove_selection_u8_single_ext<E: ExtField>(
    sel: StridedSelection,
    tau: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
) -> (SumcheckProofExt<E>, Vec<E>, (E, E), usize) {
    let mut sink = UnmaskedSc1Sink { claim: E::ZERO };
    let (round_polys, challenges, evals, peak_table_bytes) =
        prove_selection_u8_single_ext_with_sink(sel, tau, g_bytes, num_vars, tr, threads, &mut sink);
    (
        SumcheckProofExt { claim: sink.claim, round_polys },
        challenges,
        evals,
        peak_table_bytes,
    )
}

fn prove_selection_u8_single_ext_with_sink<E: ExtField, S: Sc1RoundSink<E>>(
    sel: StridedSelection,
    tau: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    let n = 1usize << num_vars;
    assert!(g_bytes.len() <= n, "g_bytes length exceeds 2^num_vars");

    let split = SplitEqTableExt::new(tau);
    let eq_tau_bytes = split.heap_bytes();
    let mut peak_table_bytes = eq_tau_bytes;

    if num_vars == 0 {
        let g0 = F(byte_at(g_bytes, 0) as u64);
        let f0 = if sel.num_rows > 0 && sel.row_len > 0 && sel.in_start == 0 {
            split.eval(0)
        } else {
            E::ZERO
        };
        sink.on_zero_vars(tr, f0, g0);
        return (
            Vec::new(),
            Vec::new(),
            (f0, E::from_base(g0)),
            peak_table_bytes,
        );
    }

    let threads = threads.max(1);
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    // `STELE_SC1_PROF=1`: per-round wall times of the crop path (one `SC1_SEL_PROF` line).
    let sel_prof = sc1_prof_enabled();
    let mut sel_t = sel_prof.then(std::time::Instant::now);
    let mut sel_marks: Vec<(String, f64)> = Vec::new();
    let mut sel_mark = |name: &str| {
        if let Some(t) = sel_t.as_mut() {
            sel_marks.push((name.to_string(), t.elapsed().as_secs_f64() * 1e3));
            *t = std::time::Instant::now();
        }
    };

    // Round 0: sparse crop-row streaming with delayed u128 reduction on u8 pixels.
    let poly0_raw = {
        let workers = threads.min(sel.num_rows.max(1));
        if workers <= 1 || sel.num_rows * sel.row_len < PAR_THRESHOLD * 2 {
            round0_selection_single_rows(sel, &split, g_bytes, 0, sel.num_rows)
        } else {
            let split_ref = &split;
            let partials = crate::pool::par_map_range(workers, sel.num_rows, |lo, hi| {
                round0_selection_single_rows(sel, split_ref, g_bytes, lo, hi)
            });
            let mut acc = [E::ZERO; 3];
            for part in partials {
                acc[0] = acc[0].add(part[0]);
                acc[1] = acc[1].add(part[1]);
                acc[2] = acc[2].add(part[2]);
            }
            acc
        }
    };

    let (poly0, r0) = sink.on_round0(tr, num_vars, poly0_raw);
    round_polys.push(poly0);
    challenges.push(r0);
    sel_mark("r0");

    if num_vars == 1 {
        let g0 = E::from_base(F(byte_at(g_bytes, 0) as u64));
        let g1 = E::from_base(F(byte_at(g_bytes, 1) as u64));
        let mut f0 = E::ZERO;
        let mut f1 = E::ZERO;
        for dy in 0..sel.num_rows {
            let j_row = sel.in_start + dy * sel.in_stride;
            let k_row = dy * sel.row_len;
            for off in 0..sel.row_len {
                let j = j_row + off;
                let qv = split.eval(k_row + off);
                if j == 0 {
                    f0 = f0.add(qv);
                } else if j == 1 {
                    f1 = f1.add(qv);
                }
            }
        }
        let ff = f0.add(r0.mul(f1.sub(f0)));
        let gf = g0.add(r0.mul(g1.sub(g0)));
        return (round_polys, challenges, (ff, gf), peak_table_bytes);
    }

    let k_switch = num_vars.min(SELECTION_SWITCH_ROUND);

    // Streaming rounds `1 .. k_switch - 1`.
    let mut prev_conv_lo: Option<Vec<E>> = None;
    for b in 1..(k_switch - 1) {
        let eq_r = eq_table_ext(&challenges);
        let conv_lo = next_sel_conv_lo(&split, &challenges, prev_conv_lo.take(), threads);
        let small_bytes = (eq_r.len() + conv_lo.len()) * core::mem::size_of::<E>();
        peak_table_bytes = peak_table_bytes.max(eq_tau_bytes + small_bytes);

        let pair_tables = if round4_pair_tables_ok(b, 2 * conv_lo.len() * eq_r.len(), num_vars)
            && conv_lo.len() > eq_r.len()
        {
            let tabs = sel_pair_tables(&conv_lo, &eq_r, threads);
            let tab_bytes = (tabs.0.len() + tabs.1.len()) * core::mem::size_of::<E>();
            peak_table_bytes = peak_table_bytes.max(eq_tau_bytes + small_bytes + tab_bytes);
            Some(tabs)
        } else {
            None
        };
        let round_rows = |dy_lo: usize, dy_hi: usize| -> [E; 3] {
            if let Some((w0, w2)) = pair_tables.as_ref() {
                return round_b_selection_pair_tables_rows(
                    sel, &split, &conv_lo, w0, w2, &eq_r, g_bytes, b, dy_lo, dy_hi,
                );
            }
            round_b_selection_single_rows(sel, &split, &conv_lo, &eq_r, g_bytes, b, dy_lo, dy_hi)
        };

        let poly = {
            let workers = threads.min(sel.num_rows.max(1));
            if workers <= 1 || sel.num_rows * sel.row_len < PAR_THRESHOLD * 2 {
                round_rows(0, sel.num_rows)
            } else {
                let partials = crate::pool::par_map_range(workers, sel.num_rows, round_rows);
                let mut acc = [E::ZERO; 3];
                for part in partials {
                    acc[0] = acc[0].add(part[0]);
                    acc[1] = acc[1].add(part[1]);
                    acc[2] = acc[2].add(part[2]);
                }
                acc
            }
        };

        let (poly, r) = sink.on_round(tr, b, poly);
        round_polys.push(poly);
        challenges.push(r);
        drop(pair_tables);
        prev_conv_lo = Some(conv_lo);
        sel_mark(&format!("r{b}"));
    }

    // Switchover round `b = k_switch - 1`: materialize `(fa_cur, fa_1)` over the active prefix.
    let b_sw = k_switch - 1;
    let dense_len = 1usize << (num_vars - k_switch);
    let block_span_sw = 1usize << k_switch;
    let max_f_byte = if sel.num_rows == 0 || sel.row_len == 0 {
        0
    } else {
        sel.in_start + (sel.num_rows - 1) * sel.in_stride + sel.row_len
    };
    let active_len = if sc1_dense_trunc_enabled() {
        max_f_byte
            .div_ceil(block_span_sw)
            .max(g_bytes.len().div_ceil(block_span_sw))
            .max(1)
            .min(dense_len)
    } else {
        dense_len
    };
    let alloc_len = padded_active_len(active_len, dense_len);
    let eq_r_sw = eq_table_ext(&challenges);
    let conv_lo_sw = next_sel_conv_lo(&split, &challenges, prev_conv_lo.take(), threads);

    let mut fa_cur = sc1_zeroed_vec::<E>(alloc_len);
    let mut fa_1 = sc1_zeroed_vec::<E>(alloc_len);
    {
        let small_bytes = (eq_r_sw.len() + conv_lo_sw.len()) * core::mem::size_of::<E>();
        let sw_bytes = eq_tau_bytes + small_bytes + 2 * alloc_len * core::mem::size_of::<E>();
        peak_table_bytes = peak_table_bytes.max(sw_bytes);
    }

    let sw_poly = {
        let workers = threads.min(alloc_len.max(1));
        if workers <= 1 || alloc_len < 256 {
            switchover_block_range_single(
                sel,
                &split,
                &conv_lo_sw,
                &eq_r_sw,
                g_bytes,
                b_sw,
                0,
                &mut fa_cur,
                &mut fa_1,
            )
        } else {
            let chunk = crate::pool::split_len(alloc_len, workers);
            let split_ref = &split;
            let conv_ref = &conv_lo_sw;
            let eq_ref = &eq_r_sw;
            let items: Vec<(&mut [E], &mut [E])> =
                fa_cur.chunks_mut(chunk).zip(fa_1.chunks_mut(chunk)).collect();
            let partials = crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                switchover_block_range_single(
                    sel,
                    split_ref,
                    conv_ref,
                    eq_ref,
                    g_bytes,
                    b_sw,
                    w * chunk,
                    s0,
                    s1,
                )
            });
            let mut acc = [E::ZERO; 3];
            for part in partials {
                acc[0] = acc[0].add(part[0]);
                acc[1] = acc[1].add(part[1]);
                acc[2] = acc[2].add(part[2]);
            }
            acc
        }
    };

    let (sw_poly, r_sw) = sink.on_round(tr, b_sw, sw_poly);
    round_polys.push(sw_poly);
    challenges.push(r_sw);
    sel_mark("sw");

    // Fold `fa_cur` in-place using `fa_1` and drop switchover scratch before allocating `ga_cur`.
    {
        let workers = threads.min(alloc_len / PAR_THRESHOLD).max(1);
        if workers <= 1 {
            for i in 0..alloc_len {
                let a = fa_cur[i];
                fa_cur[i] = a.add(r_sw.mul(fa_1[i].sub(a)));
            }
        } else {
            let chunk = crate::pool::split_len(alloc_len, workers);
            let src1 = &fa_1;
            crate::pool::par_chunks_mut(workers, &mut fa_cur, chunk, |w, dst_slice| {
                let lo = w * chunk;
                let s1_slice = &src1[lo..lo + dst_slice.len()];
                for (a_ref, &b_val) in dst_slice.iter_mut().zip(s1_slice.iter()) {
                    let a = *a_ref;
                    *a_ref = a.add(r_sw.mul(b_val.sub(a)));
                }
            });
        }
    }
    drop(fa_1);
    drop(conv_lo_sw);
    drop(eq_r_sw);
    drop(split);
    sel_mark("fold_fa");

    if dense_len == 1 {
        let eq_full = eq_table_ext(&challenges);
        let gf = eval_g_block_u8_ext(g_bytes, 0, &eq_full);
        return (round_polys, challenges, (fa_cur[0], gf), peak_table_bytes);
    }

    // Materialize `ga_cur` and compute the first dense round polynomial in one fused pass.
    let eq_full = eq_table_ext(&challenges);
    let eq_full_bytes = eq_full.len() * core::mem::size_of::<E>();
    let mut ga_cur = sc1_zeroed_vec::<E>(alloc_len);
    peak_table_bytes =
        peak_table_bytes.max(2 * alloc_len * core::mem::size_of::<E>() + eq_full_bytes);
    let first_poly = materialize_ga_and_round_poly_par(
        &fa_cur,
        &mut ga_cur,
        g_bytes,
        &eq_full,
        k_switch,
        threads,
    );
    drop(eq_full);
    sel_mark("mat_ga");

    // Pre-allocate ping-pong partner buffers once for all remaining rounds.
    let half_alloc = padded_active_len(active_len.div_ceil(2), dense_len >> 1);
    let fa_nxt = sc1_zeroed_vec::<E>(half_alloc);
    let ga_nxt = sc1_zeroed_vec::<E>(half_alloc);
    let dense_bytes = (2 * alloc_len + 2 * half_alloc) * core::mem::size_of::<E>();
    peak_table_bytes = peak_table_bytes.max(dense_bytes);

    let evals = run_fused_dense_product_rounds(
        fa_cur,
        ga_cur,
        fa_nxt,
        ga_nxt,
        dense_len,
        active_len,
        first_poly,
        k_switch,
        num_vars,
        tr,
        threads,
        sink,
        &mut round_polys,
        &mut challenges,
        None,
        sc1_dense_simd_enabled(),
        sc1_dense_v2_enabled(),
    );
    sel_mark("dense");
    if sel_prof {
        let parts: Vec<String> = sel_marks.iter().map(|(k, ms)| format!("{k}={ms:.2}")).collect();
        let total: f64 = sel_marks.iter().map(|(_, ms)| *ms).sum();
        eprintln!("SC1_SEL_PROF {} total={total:.2}", parts.join(" "));
    }

    (round_polys, challenges, evals, peak_table_bytes)
}

// ---------------------------------------------------------------------------------------------
// Weighted strided selection (tone curves): `q_T[j(k)] = wt[k] * eq(tau, k)`.
// ---------------------------------------------------------------------------------------------

/// Runtime toggle forcing the dense tone `SC1` path (`STELE_SC1_TONE_DENSE=1` materializes the
/// full `q_T` table; the default streams the weighted selection). Both give identical proofs.
#[inline]
fn sc1_tone_dense_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(std::env::var("STELE_SC1_TONE_DENSE").ok().as_deref(), Some("1") | Some("true"))
    })
}

/// Round 0 of the weighted selection over crop rows `dy_lo..dy_hi`. For a pair `(2i, 2i + 1)`
/// with table values `q0, q1` and bytes `g0, g1`, the round polynomial at `0, 1, 2` sums
/// `q0 g0`, `q1 g1`, and `(2 q1 - q0)(2 g1 - g0) = q0 g0 + 4 q1 g1 - 2 (q0 g1 + q1 g0)`. Within a
/// run of constant high table index every `q = wt[k] * lo[k_lo]`, so all three sums are
/// small-scalar accumulations of `lo` entries against `wt[k] * byte`.
fn round0_wsel_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    wt: &[u8],
    g_bytes: &[u8],
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let mut totals = [E::ZERO; 3];
    let lo_bits = split.lo_bits;
    let block_len = 1usize << lo_bits;
    let mask = split.mask;
    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let k_row = dy * sel.row_len;
        let mut off = 0usize;
        while off < sel.row_len {
            let k_seg = k_row + off;
            let lo_start = k_seg & mask;
            let seg_len = (sel.row_len - off).min(block_len - lo_start);
            let mut acc0 = E::Acc::ZERO;
            let mut acc1 = E::Acc::ZERO;
            let mut acc_c = E::Acc::ZERO;
            for t in 0..seg_len {
                let j = j_row + off + t;
                let q = split.lo[lo_start + t];
                let m = wt[k_seg + t] as u64;
                let own = m * byte_at(g_bytes, j) as u64;
                let other = m * byte_at(g_bytes, j ^ 1) as u64;
                if j & 1 == 0 {
                    acc0.mac_small(q, own);
                } else {
                    acc1.mac_small(q, own);
                }
                acc_c.mac_small(q, other);
            }
            let s0 = acc0.reduce();
            let s1 = acc1.reduce();
            let c = acc_c.reduce();
            let two_s1 = s1.add(s1);
            let s2 = s0.add(two_s1).add(two_s1).sub(c).sub(c);
            let h = split.hi[k_seg >> lo_bits];
            totals[0] = totals[0].add(h.mul(s0));
            totals[1] = totals[1].add(h.mul(s1));
            totals[2] = totals[2].add(h.mul(s2));
            off += seg_len;
        }
    }
    totals
}

/// Premultiplied table `pt[lo0 * span + u] = eq_r[u] * lo[lo0 + u]` for every `lo0` whose
/// half-block `[lo0, lo0 + span)` stays inside one low table (empty when `lo` is shorter than
/// `span`). A full half-block inside one high group then folds to
/// `hi * sum_u pt[lo0 * span + u] * wt[k + u]`, one byte-weighted accumulation per output byte.
fn build_wsel_pt<E: ExtField>(lo: &[E], eq_r: &[E], threads: usize) -> Vec<E> {
    let span = eq_r.len();
    if lo.len() < span {
        return Vec::new();
    }
    let rows = lo.len() - span + 1;
    let mut pt = vec![E::ZERO; rows * span];
    let fill = |lo0_first: usize, dst: &mut [E]| {
        for (i, row) in dst.chunks_mut(span).enumerate() {
            let lo0 = lo0_first + i;
            for (u, slot) in row.iter_mut().enumerate() {
                *slot = eq_r[u].mul(lo[lo0 + u]);
            }
        }
    };
    let workers = threads.max(1).min(rows / 1024).max(1);
    if workers <= 1 {
        fill(0, &mut pt);
    } else {
        let rows_per = rows.div_ceil(workers);
        crate::pool::par_chunks_mut(workers, &mut pt, rows_per * span, |w, dst| {
            fill(w * rows_per, dst);
        });
    }
    pt
}

/// Folded weighted half-block `sum_{t < s_hi - s_lo} eq_r[s_lo + t] * wt[k_start + t] *
/// eq(tau, k_start + t)`.
#[inline]
fn wsel_half_block<E: ExtField>(
    split: &SplitEqTableExt<E>,
    pt: &[E],
    wt: &[u8],
    eq_r: &[E],
    k_start: usize,
    s_lo: usize,
    s_hi: usize,
) -> E {
    if s_lo >= s_hi {
        return E::ZERO;
    }
    let span = eq_r.len();
    let count = s_hi - s_lo;
    let hi0 = k_start >> split.lo_bits;
    let hi_last = (k_start + count - 1) >> split.lo_bits;
    if hi0 == hi_last {
        let lo0 = k_start & split.mask;
        if count == span && (lo0 + 1) * span <= pt.len() {
            let s = E::dot_u8(&pt[lo0 * span..(lo0 + 1) * span], &wt[k_start..k_start + span]);
            return split.hi[hi0].mul(s);
        }
        let mut acc = E::Acc::ZERO;
        for t in 0..count {
            acc.mac_u8(eq_r[s_lo + t].mul(split.lo[lo0 + t]), wt[k_start + t]);
        }
        split.hi[hi0].mul(acc.reduce())
    } else {
        let mut acc = E::Acc::ZERO;
        for t in 0..count {
            acc.mac_u8(eq_r[s_lo + t].mul(split.eval(k_start + t)), wt[k_start + t]);
        }
        acc.reduce()
    }
}

/// The two weighted half-block folds `(f0, f1)` of row `dy`'s share of pair-block `pair_idx`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn wsel_pair_halves<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    pt: &[E],
    wt: &[u8],
    eq_r: &[E],
    pair_shift: usize,
    dy: usize,
    pair_idx: usize,
) -> (E, E) {
    let span = eq_r.len();
    let j_row = sel.in_start + dy * sel.in_stride;
    let j_row_end = j_row + sel.row_len;
    let k_row = dy * sel.row_len;
    let p_base = pair_idx << pair_shift;
    let mid = p_base + span;
    let p_end = mid + span;
    let (l_start, l_end) = (j_row.max(p_base), j_row_end.min(mid));
    let (r_start, r_end) = (j_row.max(mid), j_row_end.min(p_end));
    let f0 = if l_start < l_end {
        wsel_half_block(split, pt, wt, eq_r, k_row + (l_start - j_row), l_start - p_base, l_end - p_base)
    } else {
        E::ZERO
    };
    let f1 = if r_start < r_end {
        wsel_half_block(split, pt, wt, eq_r, k_row + (r_start - j_row), r_start - mid, r_end - mid)
    } else {
        E::ZERO
    };
    (f0, f1)
}

/// Streaming round `b in 1..k_switch - 1` of the weighted selection over crop rows
/// `dy_lo..dy_hi`. The round polynomial is linear in the table, so a pair-block shared by two
/// rows contributes each row's share separately.
#[allow(clippy::too_many_arguments)]
fn round_b_wsel_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    pt: &[E],
    wt: &[u8],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let mut totals = [E::ZERO; 3];
    let span = 1usize << b;
    let pair_shift = b + 1;
    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let j_row_end = j_row + sel.row_len;
        for pair_idx in (j_row >> pair_shift)..=((j_row_end - 1) >> pair_shift) {
            let (f0, f1) = wsel_pair_halves(sel, split, pt, wt, eq_r, pair_shift, dy, pair_idx);
            let p_base = pair_idx << pair_shift;
            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
            let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_r);
            let f2 = f1.add(f1).sub(f0);
            let g2 = g1.add(g1).sub(g0);
            totals[0] = totals[0].add(f0.mul(g0));
            totals[1] = totals[1].add(f1.mul(g1));
            totals[2] = totals[2].add(f2.mul(g2));
        }
    }
    totals
}

/// Switchover round of the weighted selection on the disjoint pair-block slice
/// `[blk_lo, blk_lo + fa0_slice.len())`: accumulates the folded halves into `(fa0, fa1)` and
/// returns the slice's round-polynomial share.
#[allow(clippy::too_many_arguments)]
fn switchover_wsel_block_range<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    pt: &[E],
    wt: &[u8],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    blk_lo: usize,
    fa0_slice: &mut [E],
    fa1_slice: &mut [E],
) -> [E; 3] {
    let count = fa0_slice.len();
    let mut totals = [E::ZERO; 3];
    if count == 0 {
        return totals;
    }
    let span = 1usize << b;
    let pair_shift = b + 1;
    let blk_hi = blk_lo + count;
    let byte_lo = blk_lo << pair_shift;
    let byte_hi = blk_hi << pair_shift;
    let (dy_lo, dy_hi) = rows_intersecting_bytes(sel, byte_lo, byte_hi);
    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let active_lo = j_row.max(byte_lo);
        let active_hi = (j_row + sel.row_len).min(byte_hi);
        if active_lo >= active_hi {
            continue;
        }
        for pair_idx in (active_lo >> pair_shift)..=((active_hi - 1) >> pair_shift) {
            let (f0, f1) = wsel_pair_halves(sel, split, pt, wt, eq_r, pair_shift, dy, pair_idx);
            let local = pair_idx - blk_lo;
            fa0_slice[local] = fa0_slice[local].add(f0);
            fa1_slice[local] = fa1_slice[local].add(f1);
        }
    }
    for local in 0..count {
        let f0 = fa0_slice[local];
        let f1 = fa1_slice[local];
        if f0.is_zero() && f1.is_zero() {
            continue;
        }
        let p_base = (blk_lo + local) << pair_shift;
        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
        let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_r);
        let f2 = f1.add(f1).sub(f0);
        let g2 = g1.add(g1).sub(g0);
        totals[0] = totals[0].add(f0.mul(g0));
        totals[1] = totals[1].add(f1.mul(g1));
        totals[2] = totals[2].add(f2.mul(g2));
    }
    totals
}

#[inline]
fn add3<E: ExtField>(parts: Vec<[E; 3]>) -> [E; 3] {
    let mut acc = [E::ZERO; 3];
    for p in parts {
        acc[0] = acc[0].add(p[0]);
        acc[1] = acc[1].add(p[1]);
        acc[2] = acc[2].add(p[2]);
    }
    acc
}

/// Streaming degree-2 `SC1` for a weighted strided selection
/// `sum_x q_T(x) g(x)`, `q_T[j(k)] = wt[k] * eq(tau, k)` (`num_vars > SELECTION_SWITCH_ROUND`).
///
/// Rounds `0..k_switch` stream over the selected rows (round 0 with small-scalar products
/// `wt * byte`, later rounds with the premultiplied table of [`build_wsel_pt`]); the switchover
/// round materializes the folded table over `2^{num_vars - k_switch}` pair-blocks, and the
/// remaining rounds run on the shared dense ping-pong kernels. Every round polynomial is an exact
/// field sum, so the proof equals the one from the dense `q_T` table.
fn prove_weighted_selection_u8_single_ext_with_sink<E: ExtField, S: Sc1RoundSink<E>>(
    sel: StridedSelection,
    wt: &[u8],
    tau: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    assert!(num_vars > SELECTION_SWITCH_ROUND, "weighted selection streams only past round 6");
    assert!(g_bytes.len() <= (1usize << num_vars), "g_bytes length exceeds 2^num_vars");
    assert_eq!(wt.len(), sel.row_len * sel.num_rows, "one weight per selected byte");
    let elem = core::mem::size_of::<E>();
    let threads = threads.max(1);
    let split = SplitEqTableExt::new(tau);
    let eq_tau_bytes = split.heap_bytes();
    let mut peak_table_bytes = eq_tau_bytes + wt.len();
    let par_rows = |f: &(dyn Fn(usize, usize) -> [E; 3] + Sync)| -> [E; 3] {
        let workers = threads.min(sel.num_rows.max(1));
        if workers <= 1 || sel.num_rows * sel.row_len < PAR_THRESHOLD * 2 {
            f(0, sel.num_rows)
        } else {
            add3(crate::pool::par_map_range(workers, sel.num_rows, f))
        }
    };

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    // `STELE_SC1_PROF=1`: per-round wall times of the tone path (one `SC1_PROF tone` line).
    let prof = sc1_prof_enabled();
    let mut prof_t = prof.then(std::time::Instant::now);
    let mut prof_marks: Vec<(String, f64)> = Vec::new();
    let mut mark = |name: &str| {
        if let Some(t) = prof_t.as_mut() {
            prof_marks.push((name.to_string(), t.elapsed().as_secs_f64() * 1e3));
            *t = std::time::Instant::now();
        }
    };
    let fast = tone_sc1::sc1_tone_fast_enabled();
    let poly0 = if fast {
        par_rows(&|lo, hi| tone_sc1::round0_tone_rows(sel, &split, wt, g_bytes, lo, hi))
    } else {
        par_rows(&|lo, hi| round0_wsel_rows(sel, &split, wt, g_bytes, lo, hi))
    };
    let (poly0, r0) = sink.on_round0(tr, num_vars, poly0);
    round_polys.push(poly0);
    challenges.push(r0);
    mark("r0");

    let k_switch = SELECTION_SWITCH_ROUND;
    for b in 1..(k_switch - 1) {
        let eq_r = eq_table_ext(&challenges);
        if fast {
            let tabs = tone_sc1::ToneRoundTables::new(sel, &split, &eq_r);
            peak_table_bytes = peak_table_bytes
                .max(eq_tau_bytes + wt.len() + eq_r.len() * elem + tabs.heap_bytes());
            let poly = par_rows(&|lo, hi| {
                tone_sc1::round_b_tone_rows(sel, &split, &tabs, wt, &eq_r, g_bytes, b, lo, hi)
            });
            let (poly, r) = sink.on_round(tr, b, poly);
            round_polys.push(poly);
            challenges.push(r);
            mark(&format!("r{b}"));
            continue;
        }
        let pt = build_wsel_pt(&split.lo, &eq_r, threads);
        peak_table_bytes = peak_table_bytes.max(eq_tau_bytes + wt.len() + (eq_r.len() + pt.len()) * elem);
        let poly =
            par_rows(&|lo, hi| round_b_wsel_rows(sel, &split, &pt, wt, &eq_r, g_bytes, b, lo, hi));
        let (poly, r) = sink.on_round(tr, b, poly);
        round_polys.push(poly);
        challenges.push(r);
        mark(&format!("r{b}"));
    }

    // Switchover round `b = k_switch - 1`: materialize `(fa_cur, fa_1)` over the active prefix.
    let b_sw = k_switch - 1;
    let dense_len = 1usize << (num_vars - k_switch);
    let block_span_sw = 1usize << k_switch;
    let max_f_byte = if sel.num_rows == 0 || sel.row_len == 0 {
        0
    } else {
        sel.in_start + (sel.num_rows - 1) * sel.in_stride + sel.row_len
    };
    let active_len = if sc1_dense_trunc_enabled() {
        max_f_byte
            .div_ceil(block_span_sw)
            .max(g_bytes.len().div_ceil(block_span_sw))
            .max(1)
            .min(dense_len)
    } else {
        dense_len
    };
    let alloc_len = padded_active_len(active_len, dense_len);
    let eq_r_sw = eq_table_ext(&challenges);
    let tabs_sw = fast.then(|| tone_sc1::ToneRoundTables::new(sel, &split, &eq_r_sw));
    let pt_sw = if fast { Vec::new() } else { build_wsel_pt(&split.lo, &eq_r_sw, threads) };
    let mut fa_cur = sc1_zeroed_vec::<E>(alloc_len);
    let mut fa_1 = sc1_zeroed_vec::<E>(alloc_len);
    peak_table_bytes = peak_table_bytes.max(
        eq_tau_bytes
            + wt.len()
            + (eq_r_sw.len() + pt_sw.len() + 2 * alloc_len) * elem
            + tabs_sw.as_ref().map_or(0, |t| t.heap_bytes()),
    );
    let sw_poly = if let Some(tabs) = tabs_sw.as_ref() {
        let workers = threads.min(alloc_len.max(1));
        if workers <= 1 || alloc_len < 256 {
            tone_sc1::switchover_tone_block_range(
                sel, &split, tabs, wt, &eq_r_sw, g_bytes, b_sw, 0, &mut fa_cur, &mut fa_1,
            )
        } else {
            let chunk = crate::pool::split_len(alloc_len, workers);
            let (split_ref, eq_ref) = (&split, &eq_r_sw);
            let items: Vec<(&mut [E], &mut [E])> =
                fa_cur.chunks_mut(chunk).zip(fa_1.chunks_mut(chunk)).collect();
            add3(crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                tone_sc1::switchover_tone_block_range(
                    sel, split_ref, tabs, wt, eq_ref, g_bytes, b_sw, w * chunk, s0, s1,
                )
            }))
        }
    } else {
        let workers = threads.min(alloc_len.max(1));
        if workers <= 1 || alloc_len < 256 {
            switchover_wsel_block_range(
                sel, &split, &pt_sw, wt, &eq_r_sw, g_bytes, b_sw, 0, &mut fa_cur, &mut fa_1,
            )
        } else {
            let chunk = crate::pool::split_len(alloc_len, workers);
            let (split_ref, pt_ref, eq_ref) = (&split, &pt_sw, &eq_r_sw);
            let items: Vec<(&mut [E], &mut [E])> =
                fa_cur.chunks_mut(chunk).zip(fa_1.chunks_mut(chunk)).collect();
            add3(crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                switchover_wsel_block_range(
                    sel, split_ref, pt_ref, wt, eq_ref, g_bytes, b_sw, w * chunk, s0, s1,
                )
            }))
        }
    };
    let (sw_poly, r_sw) = sink.on_round(tr, b_sw, sw_poly);
    round_polys.push(sw_poly);
    challenges.push(r_sw);
    drop(pt_sw);
    drop(tabs_sw);
    drop(eq_r_sw);
    drop(split);
    mark("sw");

    // Fold `fa_cur` in place with `fa_1`, then run the shared dense tail.
    {
        let workers = threads.min(alloc_len / PAR_THRESHOLD).max(1);
        if workers <= 1 {
            for i in 0..alloc_len {
                let a = fa_cur[i];
                fa_cur[i] = a.add(r_sw.mul(fa_1[i].sub(a)));
            }
        } else {
            let chunk = crate::pool::split_len(alloc_len, workers);
            let src1 = &fa_1;
            crate::pool::par_chunks_mut(workers, &mut fa_cur, chunk, |w, dst_slice| {
                let lo = w * chunk;
                let s1_slice = &src1[lo..lo + dst_slice.len()];
                for (a_ref, &b_val) in dst_slice.iter_mut().zip(s1_slice.iter()) {
                    let a = *a_ref;
                    *a_ref = a.add(r_sw.mul(b_val.sub(a)));
                }
            });
        }
    }
    drop(fa_1);
    mark("fold_fa");

    if dense_len == 1 {
        let eq_full = eq_table_ext(&challenges);
        let gf = eval_g_block_u8_ext(g_bytes, 0, &eq_full);
        return (round_polys, challenges, (fa_cur[0], gf), peak_table_bytes);
    }
    let eq_full = eq_table_ext(&challenges);
    let mut ga_cur = sc1_zeroed_vec::<E>(alloc_len);
    peak_table_bytes = peak_table_bytes.max(2 * alloc_len * elem + eq_full.len() * elem);
    let first_poly =
        materialize_ga_and_round_poly_par(&fa_cur, &mut ga_cur, g_bytes, &eq_full, k_switch, threads);
    drop(eq_full);
    mark("mat_ga");
    let half_alloc = padded_active_len(active_len.div_ceil(2), dense_len >> 1);
    let fa_nxt = sc1_zeroed_vec::<E>(half_alloc);
    let ga_nxt = sc1_zeroed_vec::<E>(half_alloc);
    peak_table_bytes = peak_table_bytes.max((2 * alloc_len + 2 * half_alloc) * elem);
    let evals = run_fused_dense_product_rounds(
        fa_cur,
        ga_cur,
        fa_nxt,
        ga_nxt,
        dense_len,
        active_len,
        first_poly,
        k_switch,
        num_vars,
        tr,
        threads,
        sink,
        &mut round_polys,
        &mut challenges,
        None,
        sc1_dense_simd_enabled(),
        sc1_dense_v2_enabled(),
    );
    mark("dense");
    if prof {
        let parts: Vec<String> = prof_marks.iter().map(|(k, ms)| format!("{k}={ms:.2}")).collect();
        let total: f64 = prof_marks.iter().map(|(_, ms)| *ms).sum();
        eprintln!("SC1_PROF tone {} total={total:.2}", parts.join(" "));
    }
    (round_polys, challenges, evals, peak_table_bytes)
}

/// Tone-curve `SC1`: the dense path (full `q_T` table) when `dense` is set or the hypercube is
/// tiny, otherwise the streaming weighted selection. The two give identical proofs.
#[allow(clippy::too_many_arguments)]
fn prove_tone_sc1_with_sink<E: ExtField, S: Sc1RoundSink<E>>(
    desc: &EditDesc,
    w_pub: &[u8],
    rho_w: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
    dense: bool,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    let EditDesc::Tone { w_in, channels, x0, y0, cw, ch, .. } = *desc else {
        unreachable!("tone SC1 called on another edit");
    };
    assert!(desc.validate_no_wrap(w_pub), "tone statement does not validate");
    if dense || num_vars <= SELECTION_SWITCH_ROUND {
        let q_t = desc.build_q_t_table_ext_w(w_pub, rho_w, num_vars);
        return prove_product_u8_single_owned_ext_with_sink(q_t, g_bytes, tr, threads, sink);
    }
    let enc = desc.tone_enc().expect("valid tone descriptor");
    let wt_t0 = std::time::Instant::now();
    let mut wt = vec![0u8; w_pub.len()];
    {
        let mu = &enc.mu;
        let workers = threads.max(1).min(w_pub.len() / (1 << 16)).max(1);
        let chunk = crate::pool::split_len(w_pub.len().max(1), workers);
        crate::pool::par_chunks_mut(workers, &mut wt, chunk, |w, dst| {
            let src = &w_pub[w * chunk..w * chunk + dst.len()];
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = mu[b as usize];
            }
        });
    }
    if sc1_prof_enabled() {
        eprintln!("SC1_PROF tone_wt ms={:.2}", wt_t0.elapsed().as_secs_f64() * 1e3);
    }
    let sel = StridedSelection {
        in_start: (y0 * w_in + x0) * channels,
        in_stride: w_in * channels,
        row_len: cw * channels,
        num_rows: ch,
    };
    prove_weighted_selection_u8_single_ext_with_sink(sel, &wt, rho_w, g_bytes, num_vars, tr, threads, sink)
}

/// Runtime toggle for the Round-0 three-row column-sum path in `EditDesc::BoxBlur`
/// (`STELE_SC1_R0_COLSUMS=0` selects the direct 9-tap fallback).
#[inline]
fn sc1_r0_colsums_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R0_COLSUMS").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the row-straddling output-row sum-swap path in `EditDesc::BoxBlur`
/// when `row_in % pair_span == span` (`STELE_SC1_BLUR_STRADDLE=0` selects the general fallback).
#[inline]
fn sc1_blur_straddle_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_BLUR_STRADDLE").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the `Downscale2x` SC1 fast paths (Round-0 column sums + `dot_u16x3`,
/// pre-convolved `eq_w_lo` tables, `pair_tables`, and half-block-aligned straddling rounds;
/// `STELE_SC1_DOWNSCALE_FAST=0` restores the baseline paths).
#[inline]
fn sc1_downscale_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_DOWNSCALE_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the `Redact` and `CropRedact` SC1 pair-table and unredacted-run fast paths
/// (`STELE_SC1_REDACT_FAST=0` restores the baseline per-pair path).
#[inline]
fn sc1_redact_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_REDACT_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the `Grayscale` Round-0 `u16` pair-fill + `dot_u16x3` fast path
/// (`STELE_SC1_GRAY_R0_FAST=0` restores the scalar `mac_small` loop).
#[inline]
fn sc1_gray_r0_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_GRAY_R0_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the `Resize` SC1 fast paths (Round-0 20-bit `dot_u32x3_20bit`, lazy
/// non-zero-only `g` evaluation, and multi-phase `x_pre` eliminating the `q_tile` fallback when
/// `row_in % pair_span != 0`; `STELE_SC1_RESIZE_FAST=0` restores the baseline paths).
#[inline]
fn sc1_resize_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_RESIZE_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for incremental parallel `conv_lo` folding and parallel/SIMD pair-table builds
/// on the crop, redaction and crop+redaction SC1 rounds (`STELE_SC1_SEL_TBL_FAST=0` restores the
/// serial `build_folded_lo_table_ext` and `build_selection_pair_tables`). Tables are identical.
#[inline]
fn sc1_sel_tbl_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_SEL_TBL_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// The folded low table `conv_lo` for `challenges` (as [`build_folded_lo_table_ext`]). With
/// [`sc1_sel_tbl_fast_enabled`] it folds the previous round's table `prev` (or `split.lo` in
/// round 1) by the newest challenge in one parallel pass.
fn next_sel_conv_lo<E: ExtField>(
    split: &SplitEqTableExt<E>,
    challenges: &[E],
    prev: Option<Vec<E>>,
    threads: usize,
) -> Vec<E> {
    let b = challenges.len();
    if sc1_sel_tbl_fast_enabled() && b >= 1 {
        let r = challenges[b - 1];
        if b == 1 {
            return fold_shift_lo_table_ext(&split.lo, 1, r, threads);
        }
        if let Some(p) = prev {
            return fold_shift_lo_table_ext(&p, 1usize << (b - 1), r, threads);
        }
    }
    build_folded_lo_table_ext(split, challenges)
}

/// Pair tables of [`build_selection_pair_tables`], built in parallel with SIMD products when
/// [`sc1_sel_tbl_fast_enabled`].
fn sel_pair_tables<E: ExtField>(conv_lo: &[E], eq_r: &[E], threads: usize) -> (Vec<E>, Vec<E>) {
    if sc1_sel_tbl_fast_enabled() {
        build_selection_pair_tables_fast(conv_lo, eq_r, threads)
    } else {
        build_selection_pair_tables(conv_lo, eq_r)
    }
}

/// Runtime toggle for zero pages instead of a serial zero fill in the crop-path dense buffers
/// and the non-blur switchover buffers (`STELE_SC1_SW_CALLOC=0` restores `vec![E::ZERO; n]`).
#[inline]
fn sc1_sw_calloc_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_SW_CALLOC").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// `n` copies of `E::ZERO`. With [`sc1_sw_calloc_enabled`] and an all-zero `E::ZERO`, the buffer
/// comes from `alloc_zeroed`: large requests get fresh zero pages, which the parallel pass that
/// writes the buffer faults in, instead of a serial fill on the calling thread.
fn sc1_zeroed_vec<E: ExtField>(n: usize) -> Vec<E> {
    let zero = E::ZERO;
    // SAFETY: reads the bytes of a live `E` value; `ExtField` types are plain arrays of `u64`
    // limbs without padding.
    let zero_bytes = unsafe {
        core::slice::from_raw_parts(&zero as *const E as *const u8, core::mem::size_of::<E>())
    };
    if sc1_sw_calloc_enabled() && core::mem::size_of::<E>() > 0 && zero_bytes.iter().all(|&b| b == 0)
    {
        // SAFETY: the all-zero bit pattern equals `E::ZERO` (checked above) and `E` is not
        // zero-sized.
        unsafe { crate::pool::zeroed_vec::<E>(n) }
    } else {
        vec![E::ZERO; n]
    }
}

fn sc1_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_SC1_PROFILE").is_some_and(|v| v == "1"))
}

/// Runtime toggle for the single-line `SC1_PROF` breakdown on the box-blur path
/// (`STELE_SC1_PROF=1`, cached once).
fn sc1_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_SC1_PROF").is_some_and(|v| v == "1"))
}

/// Runtime toggle for vectorized box-blur streaming rounds R4–R5, straddler/boundary `split.hi`
/// factoring, and pre-expanded `eq_r` dot products (`STELE_SC1_R45_SIMD=0` restores the baseline
/// scalar paths).
#[inline]
fn sc1_r45_simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R45_SIMD").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for uninitialized dense-buffer allocation with parallel first-touch
/// (`STELE_SC1_ALLOC_PAR=0` restores serial zero-filled `vec![E::ZERO; ...]`).
#[inline]
fn sc1_alloc_par_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_ALLOC_PAR").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the Round-0 `blur_lo` pair-dot path on `EditDesc::BoxBlur`
/// (`STELE_SC1_R0_PAIR=0` restores the `even`/`odd`/`both` + `dot_u16x3` path).
#[inline]
fn sc1_r0_pair_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R0_PAIR").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for the Rounds 1–3 phase-packed even-only biased 3-MAC path on `EditDesc::BoxBlur`
/// (`STELE_SC1_R13_FAST=0` restores the strided `(w0, w2)` + `dot_u8x3_pair_blocks` path).
#[inline]
fn sc1_r13_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R13_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for SIMD vectorization of `SC1` dense rounds (R6–R26) and fused `fold_fa + mat_ga`
/// (`STELE_SC1_DENSE_SIMD=0` restores the separate scalar `fold_fa`, `mat_ga`, and dense loops).
#[inline]
fn sc1_dense_simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_DENSE_SIMD").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for incremental 1-step `conv_lo` folding and parallel/SIMD pair-table builds
/// (`STELE_SC1_TBL_FAST=0` restores the serial scalar `build_folded_lo_table_ext` and pair-table builds).
#[inline]
fn sc1_tbl_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_TBL_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for R4/R5 v2 optimizations: batched 4-output `g_ring` fill, phase-packed
/// sequential `bconv`, blocked channel-outer `TripleProdAcc`, persistent R5 worker accumulators,
/// and lazy 3-row R5 constant multiply-sum (`STELE_SC1_R45_V2=0` restores the v1 `R45_SIMD` path).
#[inline]
fn sc1_r45_v2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R45_V2").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for fast R1–R3 packed pair-block kernels (`loadu_si256 + srli_epi64::<32>` and
/// XMM `z` computation without `vpmovzxdq`/`vmovq` on AVX2; specialized `span=2/4/8` unrolling and
/// direct run-jumping `while px < p_row` on both tiers; `STELE_SC1_R13_AVX2_FAST=0` restores v1).
#[inline]
fn sc1_r13_avx2_fast_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_R13_AVX2_FAST").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Runtime toggle for v2 `mat_ga` + `dense` kernels: 4-output register-blocked `u8` dot products
/// in `mat_ga` and blocked channel-outer `TripleProdAcc` in both `mat_ga` and dense R6–R26
/// (off by default because it is slower than v1 on AVX2; `STELE_SC1_DENSE_V2=1` enables it).
#[inline]
fn sc1_dense_v2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("STELE_SC1_DENSE_V2").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
        )
    })
}

/// Internal per-call tuning flags for `SC1` box-blur paths (avoids mutating process env in tests).
#[derive(Clone, Copy)]
struct Sc1Opts {
    r45_simd: bool,
    alloc_par: bool,
    r0_pair: bool,
    r13_fast: bool,
    dense_simd: bool,
    tbl_fast: bool,
    r45_v2: bool,
    r13_avx2_fast: bool,
    dense_v2: bool,
}

impl Sc1Opts {
    #[inline]
    fn from_env() -> Self {
        Self {
            r45_simd: sc1_r45_simd_enabled(),
            alloc_par: sc1_alloc_par_enabled(),
            r0_pair: sc1_r0_pair_enabled(),
            r13_fast: sc1_r13_fast_enabled(),
            dense_simd: sc1_dense_simd_enabled(),
            tbl_fast: sc1_tbl_fast_enabled(),
            r45_v2: sc1_r45_v2_enabled(),
            r13_avx2_fast: sc1_r13_avx2_fast_enabled(),
            dense_v2: sc1_dense_v2_enabled(),
        }
    }
}

/// Phase-packed sequential `(r0, r1)` view of `blur_conv_lo` for R4/R5 interior runs, eliminating
/// power-of-2 L1D-aliasing strided loads (`1 KiB` in R4, `2 KiB` in R5).
struct PackedBconvPairs<E: ExtField> {
    stride: usize,
    pair_shift: usize,
    pair_mask: usize,
    r0: Vec<Vec<E>>,
    r1: Vec<Vec<E>>,
}

impl<E: ExtField> PackedBconvPairs<E> {
    fn build(bconv: &[E], b: usize, even_only: bool) -> Self {
        let span = 1usize << b;
        let pair_shift = b + 1;
        let pair_span = span << 1;
        let stride = if even_only { 2 } else { 1 };
        let n_phases = pair_span / stride;
        let n2 = bconv.len().saturating_sub(span);
        let mut r0 = Vec::with_capacity(n_phases);
        let mut r1 = Vec::with_capacity(n_phases);
        for p_idx in 0..n_phases {
            let ph = p_idx * stride;
            let k_count = if ph < n2 { (n2 - ph).div_ceil(pair_span) } else { 0 };
            let mut v0 = Vec::with_capacity(k_count);
            let mut v1 = Vec::with_capacity(k_count);
            for k in 0..k_count {
                let lo = ph + k * pair_span;
                v0.push(bconv[lo]);
                v1.push(bconv[lo + span]);
            }
            r0.push(v0);
            r1.push(v1);
        }
        Self { stride, pair_shift, pair_mask: pair_span - 1, r0, r1 }
    }

    #[inline(always)]
    fn slices_at(&self, lo0: usize, run: usize) -> (&[E], &[E]) {
        debug_assert_eq!(lo0 % self.stride, 0);
        let p_idx = (lo0 & self.pair_mask) / self.stride;
        let k0 = lo0 >> self.pair_shift;
        (&self.r0[p_idx][k0..k0 + run], &self.r1[p_idx][k0..k0 + run])
    }

    fn heap_bytes(&self) -> usize {
        let elem = core::mem::size_of::<E>();
        let n: usize = self.r0.iter().map(|v| v.len()).sum();
        2 * n * elem
    }
}

/// Fill an entire `g_ring` row in one SIMD dispatch (`sc1_fill_g_ring_row_{ifma,avx2}` or fallback).
#[inline]
fn sc1_fill_g_ring_row_ext<E: ExtField>(
    eq_r: &[E],
    eq_exp: &[[u64; 8]],
    row: &[u8],
    dst: &mut [E],
    span: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let (eq_q, dst_q) = unsafe { (cast_slice_to_fq4(eq_r), cast_mut_slice_to_fq4(dst)) };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if !eq_exp.is_empty() && crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
            unsafe { crate::sc2_avx512::sc1_fill_g_ring_row_ifma(eq_exp, row, dst_q) };
            return;
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            unsafe { crate::sc2_avx2::sc1_fill_g_ring_row_avx2(eq_q, row, dst_q) };
            return;
        }
    }
    let _ = eq_exp;
    for (h, slot) in dst.iter_mut().enumerate() {
        let base = h * span;
        *slot = E::dot_u8(eq_r, &row[base..base + span]);
    }
}

/// Exact product-sum over a phase-packed sequential `(r0_sl, r1_sl)` run paired with 1, 2, or 3
/// `g_ring` rows, dispatching to blocked channel-outer IFMA/AVX2 or portable `E::ProdAcc`.
#[allow(clippy::too_many_arguments)]
fn sc1_blur_run_prod_v2_ext<E: ExtField>(
    r0_sl: &[E],
    r1_sl: &[E],
    ga: &[E],
    gb: Option<&[E]>,
    gc: Option<&[E]>,
    h_base: usize,
    run: usize,
) -> [E; 3] {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let (s0, s1, a, b, c) = unsafe {
            (
                cast_slice_to_fq4(r0_sl),
                cast_slice_to_fq4(r1_sl),
                cast_slice_to_fq4(ga),
                gb.map(|s| cast_slice_to_fq4(s)),
                gc.map(|s| cast_slice_to_fq4(s)),
            )
        };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
            let r = unsafe {
                crate::sc2_avx512::sc1_blur_run_prod_v2_ifma(s0, s1, a, b, c, h_base, run)
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            let r = unsafe {
                crate::sc2_avx2::sc1_blur_run_prod_v2_avx2(s0, s1, a, b, c, h_base, run)
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
    }
    let mut acc0 = E::ProdAcc::default();
    let mut acc1 = E::ProdAcc::default();
    let mut acc2 = E::ProdAcc::default();
    for t in 0..run {
        let r0 = r0_sl[t];
        let r1 = r1_sl[t];
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = ga[h];
        let mut g1 = ga[h + 1];
        if let Some(s) = gb {
            g0 = g0.add(s[h]);
            g1 = g1.add(s[h + 1]);
        }
        if let Some(s) = gc {
            g0 = g0.add(s[h]);
            g1 = g1.add(s[h + 1]);
        }
        let g2 = g1.add(g1).sub(g0);
        acc0.mac(r0, g0);
        acc1.mac(r1, g1);
        acc2.mac(r2, g2);
    }
    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Persistent per-worker accumulator for R5 switchover (`STELE_SC1_R45_V2`), amortizing
/// `ProdAcc` initialization and reduction across all interior runs in a worker chunk. It is
/// created once per worker and round, so the size difference between variants is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Sc1R5WorkerAcc<E: ExtField> {
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    Ifma(Box<crate::sc2_avx512::IfmaTripleProdAcc>, [crate::fext::Fq4KaraProdAcc; 3]),
    #[cfg(target_arch = "x86_64")]
    Avx2(Box<crate::sc2_avx2::Avx2TripleProdAcc>, [crate::fext::Fq4KaraProdAcc; 3]),
    Scalar([E::ProdAcc; 3]),
}

impl<E: ExtField> Sc1R5WorkerAcc<E> {
    fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                return Self::Ifma(
                    Box::new(crate::sc2_avx512::IfmaTripleProdAcc::new()),
                    [
                        crate::fext::Fq4KaraProdAcc::default(),
                        crate::fext::Fq4KaraProdAcc::default(),
                        crate::fext::Fq4KaraProdAcc::default(),
                    ],
                );
            }
            if crate::simd::avx2_allowed() {
                return Self::Avx2(
                    Box::new(crate::sc2_avx2::Avx2TripleProdAcc::new()),
                    [
                        crate::fext::Fq4KaraProdAcc::default(),
                        crate::fext::Fq4KaraProdAcc::default(),
                        crate::fext::Fq4KaraProdAcc::default(),
                    ],
                );
            }
        }
        Self::Scalar([E::ProdAcc::default(), E::ProdAcc::default(), E::ProdAcc::default()])
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn push_interior_run(
        &mut self,
        r0_rows: [&[E]; 3],
        r1_rows: [&[E]; 3],
        hi_vals: &[E],
        span: usize,
        g_bytes: &[u8],
        eq_r: &[E],
        eq_exp: &[[u64; 8]],
        mut out0: Option<&mut [core::mem::MaybeUninit<E>]>,
        mut out1: Option<&mut [core::mem::MaybeUninit<E>]>,
        run: usize,
    ) {
        match self {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            Self::Ifma(acc, tail) => {
                // SAFETY: `Ifma` variant is constructed only when `E == Fq4` and `ifma_allowed()`.
                unsafe {
                    let r0q = [
                        cast_slice_to_fq4(r0_rows[0]),
                        cast_slice_to_fq4(r0_rows[1]),
                        cast_slice_to_fq4(r0_rows[2]),
                    ];
                    let r1q = [
                        cast_slice_to_fq4(r1_rows[0]),
                        cast_slice_to_fq4(r1_rows[1]),
                        cast_slice_to_fq4(r1_rows[2]),
                    ];
                    let hiq = cast_slice_to_fq4(hi_vals);
                    let o0 = out0.map(|s| cast_uninit_slice_to_fq4(s));
                    let o1 = out1.map(|s| cast_uninit_slice_to_fq4(s));
                    crate::sc2_avx512::sc1_r5_interior_run_v2_ifma(
                        acc, tail, r0q, r1q, hiq, span, g_bytes, eq_exp, o0, o1, run,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(acc, tail) => {
                let _ = eq_exp;
                // SAFETY: `Avx2` variant is constructed only when `E == Fq4` and `avx2_allowed()`.
                unsafe {
                    let r0q = [
                        cast_slice_to_fq4(r0_rows[0]),
                        cast_slice_to_fq4(r0_rows[1]),
                        cast_slice_to_fq4(r0_rows[2]),
                    ];
                    let r1q = [
                        cast_slice_to_fq4(r1_rows[0]),
                        cast_slice_to_fq4(r1_rows[1]),
                        cast_slice_to_fq4(r1_rows[2]),
                    ];
                    let hiq = cast_slice_to_fq4(hi_vals);
                    let eqq = cast_slice_to_fq4(eq_r);
                    let o0 = out0.map(|s| cast_uninit_slice_to_fq4(s));
                    let o1 = out1.map(|s| cast_uninit_slice_to_fq4(s));
                    crate::sc2_avx2::sc1_r5_interior_run_v2_avx2(
                        acc, tail, r0q, r1q, hiq, span, g_bytes, eqq, o0, o1, run,
                    );
                }
            }
            Self::Scalar(accs) => {
                let _ = eq_exp;
                let n_rows = hi_vals.len();
                let pair_span = span << 1;
                for t in 0..run {
                    let mut f0 = hi_vals[0].mul(r0_rows[0][t]);
                    let mut f1 = hi_vals[0].mul(r1_rows[0][t]);
                    for row_i in 1..n_rows {
                        f0 = f0.add(hi_vals[row_i].mul(r0_rows[row_i][t]));
                        f1 = f1.add(hi_vals[row_i].mul(r1_rows[row_i][t]));
                    }
                    if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                        s0[t].write(f0);
                        s1[t].write(f1);
                    }
                    let base = t * pair_span;
                    let g0 = E::dot_u8(eq_r, &g_bytes[base..base + span]);
                    let g1 = E::dot_u8(eq_r, &g_bytes[base + span..base + pair_span]);
                    accs[0].mac(f0, g0);
                    accs[1].mac(f1, g1);
                    accs[2].mac(f1.add(f1).sub(f0), g1.add(g1).sub(g0));
                }
            }
        }
    }

    #[inline]
    fn mac_scalar(&mut self, f0: E, f1: E, g0: E, g1: E) {
        let f2 = f1.add(f1).sub(f0);
        let g2 = g1.add(g1).sub(g0);
        match self {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            Self::Ifma(_, tail) => {
                // SAFETY: `Ifma` variant is constructed only when `E == Fq4`.
                unsafe {
                    tail[0].mac(*cast_ref_to_fq4(&f0), *cast_ref_to_fq4(&g0));
                    tail[1].mac(*cast_ref_to_fq4(&f1), *cast_ref_to_fq4(&g1));
                    tail[2].mac(*cast_ref_to_fq4(&f2), *cast_ref_to_fq4(&g2));
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(_, tail) => {
                // SAFETY: `Avx2` variant is constructed only when `E == Fq4`.
                unsafe {
                    tail[0].mac(*cast_ref_to_fq4(&f0), *cast_ref_to_fq4(&g0));
                    tail[1].mac(*cast_ref_to_fq4(&f1), *cast_ref_to_fq4(&g1));
                    tail[2].mac(*cast_ref_to_fq4(&f2), *cast_ref_to_fq4(&g2));
                }
            }
            Self::Scalar(accs) => {
                accs[0].mac(f0, g0);
                accs[1].mac(f1, g1);
                accs[2].mac(f2, g2);
            }
        }
    }

    fn finish(self) -> [E; 3] {
        match self {
            #[cfg(all(
                target_arch = "x86_64",
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            Self::Ifma(acc, [t0, t1, t2]) => {
                // SAFETY: `Ifma` variant is constructed only when `E == Fq4` and `ifma_allowed()`.
                unsafe {
                    let [e0, e1, e2] = (*acc).finish();
                    [
                        fq4_into_ext(e0.add(t0.reduce())),
                        fq4_into_ext(e1.add(t1.reduce())),
                        fq4_into_ext(e2.add(t2.reduce())),
                    ]
                }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(acc, [t0, t1, t2]) => {
                // SAFETY: `Avx2` variant is constructed only when `E == Fq4` and `avx2_allowed()`.
                unsafe {
                    let [e0, e1, e2] = (*acc).finish();
                    [
                        fq4_into_ext(e0.add(t0.reduce())),
                        fq4_into_ext(e1.add(t1.reduce())),
                        fq4_into_ext(e2.add(t2.reduce())),
                    ]
                }
            }
            Self::Scalar([a0, a1, a2]) => [a0.reduce(), a1.reduce(), a2.reduce()],
        }
    }
}

/// Incremental 1-step shifted fold for `conv_lo`: computes
/// `out[lo] = src[lo] + r * (src[lo + half_span] - src[lo])` for `lo in 0..(src.len() - half_span)`
/// in parallel using 8-wide IFMA, 4-wide AVX2, or portable scalar ops.
fn fold_shift_lo_table_ext<E: ExtField>(
    src: &[E],
    half_span: usize,
    r: E,
    threads: usize,
) -> Vec<E> {
    if src.len() <= half_span {
        return Vec::new();
    }
    let out_len = src.len() - half_span;
    let mut out: Vec<E> = Vec::with_capacity(out_len);

    let eval_chunk = |lo_start: usize, dst: &mut [core::mem::MaybeUninit<E>]| {
        let src_sl = &src[lo_start..lo_start + dst.len() + half_span];
        #[cfg(target_arch = "x86_64")]
        if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
            // SAFETY: `TypeId` checked `E == Fq4`.
            let (s_q, d_q, r_q) = unsafe {
                (
                    cast_slice_to_fq4(src_sl),
                    cast_uninit_slice_to_fq4(dst),
                    *cast_ref_to_fq4::<E, Fq4>(&r),
                )
            };
            #[cfg(all(
                not(feature = "no-avx512"),
                not(all(target_feature = "avx2", not(target_feature = "avx512f")))
            ))]
            if crate::simd::ifma_allowed() {
                // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
                unsafe { crate::sc2_avx512::sc1_fold_shift_ifma(s_q, d_q, half_span, r_q) };
                return;
            }
            if crate::simd::avx2_allowed() {
                // SAFETY: `avx2_allowed()` verified AVX2.
                unsafe { crate::sc2_avx2::sc1_fold_shift_avx2(s_q, d_q, half_span, r_q) };
                return;
            }
        }
        for (i, slot) in dst.iter_mut().enumerate() {
            let a = src_sl[i];
            slot.write(a.add(r.mul(src_sl[i + half_span].sub(a))));
        }
    };

    let dst_uninit = &mut out.spare_capacity_mut()[..out_len];
    let workers = threads.max(1).min((out_len / 512).max(1));
    if workers <= 1 {
        eval_chunk(0, dst_uninit);
    } else {
        let chunk = crate::pool::split_len(out_len, workers);
        crate::pool::par_chunks_mut(workers, dst_uninit, chunk, |w, sl| {
            eval_chunk(w * chunk, sl);
        });
    }
    // SAFETY: Every slot in `0..out_len` was written above.
    unsafe {
        out.set_len(out_len);
    }
    out
}

/// Parallel + SIMD version of [`build_packed_blur_pair_tables`]: computes `w0_col[i][m] =
/// blur_conv_lo[2 * m] * eq_r[i]` with 8-wide IFMA / 4-wide AVX2 across all workers, then packs
/// the `span` even phases and `w2_prefix` in parallel.
fn build_packed_blur_pair_tables_fast<E: ExtField>(
    blur_conv_lo: &[E],
    eq_r: &[E],
    threads: usize,
) -> PackedBlurPairTables<E> {
    let span = eq_r.len();
    debug_assert!(span >= 2 && span.is_power_of_two());
    let pair_span = span << 1;
    let n2 = blur_conv_lo.len().saturating_sub(span);
    let n_even = blur_conv_lo.len().div_ceil(2);

    let mut w0_col: Vec<E> = Vec::with_capacity(span * n_even);
    if n_even > 0 {
        let total = span * n_even;
        let workers = threads.max(1).min((total / 256).max(1));
        let chunks_per_row = workers.div_ceil(span).min((n_even / 256).max(1));
        let m_chunk = crate::pool::split_len(n_even, chunks_per_row);

        let eval_stride2 = |i: usize, m_lo: usize, dst: &mut [core::mem::MaybeUninit<E>]| {
            let c_val = eq_r[i];
            let src_sl = &blur_conv_lo[2 * m_lo..];
            #[cfg(target_arch = "x86_64")]
            if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
                // SAFETY: `TypeId` checked `E == Fq4`.
                let (s_q, d_q, c_q) = unsafe {
                    (
                        cast_slice_to_fq4(src_sl),
                        cast_uninit_slice_to_fq4(dst),
                        *cast_ref_to_fq4::<E, Fq4>(&c_val),
                    )
                };
                #[cfg(all(
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::ifma_allowed() {
                    // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
                    unsafe { crate::sc2_avx512::sc1_mul_const_stride2_ifma(s_q, d_q, c_q) };
                    return;
                }
                if crate::simd::avx2_allowed() {
                    // SAFETY: `avx2_allowed()` verified AVX2.
                    unsafe { crate::sc2_avx2::sc1_mul_const_stride2_avx2(s_q, d_q, c_q) };
                    return;
                }
            }
            for (m, slot) in dst.iter_mut().enumerate() {
                slot.write(src_sl[2 * m].mul(c_val));
            }
        };

        let items: Vec<(usize, usize, &mut [core::mem::MaybeUninit<E>])> = w0_col
            .spare_capacity_mut()[..total]
            .chunks_mut(n_even)
            .enumerate()
            .flat_map(|(i, row)| {
                row.chunks_mut(m_chunk)
                    .enumerate()
                    .map(move |(ci, sl)| (i, ci * m_chunk, sl))
            })
            .collect();
        if workers <= 1 || items.len() <= 1 {
            for (i, m_lo, sl) in items {
                eval_stride2(i, m_lo, sl);
            }
        } else {
            crate::pool::par_map_items(workers, items, |_w, (i, m_lo, sl)| {
                eval_stride2(i, m_lo, sl);
            });
        }
        // SAFETY: Every slot in `0..span * n_even` was written above.
        unsafe {
            w0_col.set_len(total);
        }
    }

    let w0_ref = w0_col.as_slice();
    let build_phase = |p_idx: usize| -> (Vec<E>, Vec<E>) {
        let ph = 2 * p_idx;
        let k_count = if ph < n2 { (n2 - ph).div_ceil(pair_span) } else { 0 };
        let mut triples = Vec::with_capacity(k_count * span * 3);
        let mut pref = Vec::with_capacity(k_count + 1);
        let mut acc = E::ZERO;
        pref.push(acc);
        for k in 0..k_count {
            let lo = ph + k * pair_span;
            let m0 = lo >> 1;
            let m1 = (lo + span) >> 1;
            for i in 0..span {
                let row_off = i * n_even;
                let a = w0_ref[row_off + m0];
                let b = w0_ref[row_off + m1];
                let c = b.add(b).sub(a);
                triples.push(a);
                triples.push(b);
                triples.push(c);
            }
            let f0 = blur_conv_lo[lo];
            let f1 = blur_conv_lo[lo + span];
            acc = acc.add(f1.add(f1).sub(f0));
            pref.push(acc);
        }
        (triples, pref)
    };

    let p_workers = threads.max(1).min(span);
    let built = if p_workers <= 1 || n2 < 512 {
        (0..span).map(build_phase).collect::<Vec<_>>()
    } else {
        crate::pool::par_map_items(p_workers, (0..span).collect(), |_w, p_idx| build_phase(p_idx))
    };

    let mut phases = Vec::with_capacity(span);
    let mut w2_prefix = Vec::with_capacity(span);
    for (tr, pr) in built {
        phases.push(tr);
        w2_prefix.push(pr);
    }
    PackedBlurPairTables { phases, w2_prefix }
}

/// `out[lo * span + i] = src[lo] * eq_r[i]` (`span = eq_r.len()`), computed in parallel with
/// 8-wide IFMA / 4-wide AVX2 products where available.
fn outer_product_par<E: ExtField>(src: &[E], eq_r: &[E], threads: usize) -> Vec<E> {
    let span = eq_r.len();
    let n0 = src.len();
    let mut w0: Vec<E> = Vec::with_capacity(n0 * span);
    if n0 > 0 && span > 0 {
        let eval_outer = |lo_start: usize, dst: &mut [core::mem::MaybeUninit<E>]| {
            let cnt = dst.len() / span;
            let src_sl = &src[lo_start..lo_start + cnt];
            #[cfg(target_arch = "x86_64")]
            if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
                // SAFETY: `TypeId` checked `E == Fq4`.
                let (s_q, e_q, d_q) = unsafe {
                    (
                        cast_slice_to_fq4(src_sl),
                        cast_slice_to_fq4(eq_r),
                        cast_uninit_slice_to_fq4(dst),
                    )
                };
                #[cfg(all(
                    not(feature = "no-avx512"),
                    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                ))]
                if crate::simd::ifma_allowed() {
                    // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
                    unsafe { crate::sc2_avx512::sc1_mul_outer_chunk_ifma(s_q, e_q, d_q) };
                    return;
                }
                if crate::simd::avx2_allowed() {
                    // SAFETY: `avx2_allowed()` verified AVX2.
                    unsafe { crate::sc2_avx2::sc1_mul_outer_chunk_avx2(s_q, e_q, d_q) };
                    return;
                }
            }
            for (lo, &f) in src_sl.iter().enumerate() {
                for (i, &e) in eq_r.iter().enumerate() {
                    dst[lo * span + i].write(f.mul(e));
                }
            }
        };

        let workers = threads.max(1).min(((n0 * span) / 512).max(1));
        let dst_uninit = &mut w0.spare_capacity_mut()[..n0 * span];
        if workers <= 1 {
            eval_outer(0, dst_uninit);
        } else {
            let lo_chunk = crate::pool::split_len(n0, workers);
            crate::pool::par_chunks_mut(workers, dst_uninit, lo_chunk * span, |w, sl| {
                eval_outer(w * lo_chunk, sl);
            });
        }
        // SAFETY: Every slot in `0..n0 * span` was written above.
        unsafe {
            w0.set_len(n0 * span);
        }
    }

    w0
}

/// Parallel + SIMD version of [`build_selection_pair_tables`]: computes `w0[lo * span + i] =
/// conv_lo[lo] * eq_r[i]` with 8-wide IFMA / 4-wide AVX2 across workers, then derives
/// `w2[lo * span + i] = 2 * w0[(lo + span) * span + i] - w0[lo * span + i]` with zero muls.
fn build_selection_pair_tables_fast<E: ExtField>(
    conv_lo: &[E],
    eq_r: &[E],
    threads: usize,
) -> (Vec<E>, Vec<E>) {
    let span = eq_r.len();
    let n0 = conv_lo.len();
    let w0 = outer_product_par(conv_lo, eq_r, threads);

    let n2 = n0.saturating_sub(span);
    let mut w2: Vec<E> = Vec::with_capacity(n2 * span);
    if n2 > 0 && span > 0 {
        let w0_ref = w0.as_slice();
        let shift = span * span;
        let eval_w2 = |elem_start: usize, dst: &mut [core::mem::MaybeUninit<E>]| {
            for (off, slot) in dst.iter_mut().enumerate() {
                let idx = elem_start + off;
                let a = w0_ref[idx];
                let b = w0_ref[idx + shift];
                slot.write(b.add(b).sub(a));
            }
        };
        let total2 = n2 * span;
        let workers = threads.max(1).min((total2 / 2048).max(1));
        let dst_uninit = &mut w2.spare_capacity_mut()[..total2];
        if workers <= 1 {
            eval_w2(0, dst_uninit);
        } else {
            let chunk = crate::pool::split_len(total2, workers);
            crate::pool::par_chunks_mut(workers, dst_uninit, chunk, |w, sl| {
                eval_w2(w * chunk, sl);
            });
        }
        // SAFETY: Every slot in `0..total2` was written above.
        unsafe {
            w2.set_len(total2);
        }
    }

    (w0, w2)
}

/// Even-only phase-packed pair weight tables for `EditDesc::BoxBlur` rounds 1–3.
///
/// For `row_in % pair_span == 0`, `row_out = row_in - 2 * channels` and `xb - 2 * channels` are
/// always even, so every interior pair-block starts at an even `lo0 = 2 * p_idx + k * pair_span`.
/// Grouping by `p_idx in 0..span` stores `[w0_a, w0_b, w2]` sequentially (zero stride gaps and
/// zero 4 KiB aliasing), while `w2_prefix[p_idx]` holds prefix sums of `f2(k) = sum_i w2(k, i)`
/// (since `sum_i eq_r[i] = 1`) for exact `O(1)` unbiasing of `2 * y + 765 - x`.
struct PackedBlurPairTables<E: ExtField> {
    phases: Vec<Vec<E>>,
    w2_prefix: Vec<Vec<E>>,
}

impl<E: ExtField> PackedBlurPairTables<E> {
    fn heap_bytes(&self) -> usize {
        let elem = core::mem::size_of::<E>();
        let p_elems: usize = self.phases.iter().map(|v| v.len()).sum();
        let w_elems: usize = self.w2_prefix.iter().map(|v| v.len()).sum();
        (p_elems + w_elems) * elem
    }
}

/// Build even-only phase-packed `[w0_a, w0_b, w2]` tables and `f2` prefix sums from `blur_conv_lo`
/// and `eq_r`. Exploits `w0_b(ph, k) = w0_a(ph + span, k)` and `w2 = 2 * w0_b - w0_a` so each
/// even `blur_conv_lo[2*m]` is multiplied by `eq_r` only once (4x fewer muls than `(w0, w2)`).
fn build_packed_blur_pair_tables<E: ExtField>(
    blur_conv_lo: &[E],
    eq_r: &[E],
) -> PackedBlurPairTables<E> {
    let span = eq_r.len();
    debug_assert!(span >= 2 && span.is_power_of_two());
    let pair_span = span << 1;
    let n2 = blur_conv_lo.len().saturating_sub(span);

    // Precompute `blur_conv_lo[2 * m] * eq_r[i]` once per even index `2 * m`.
    let n_even = blur_conv_lo.len().div_ceil(2);
    let mut w0_even = Vec::with_capacity(n_even * span);
    for m in 0..n_even {
        let f = blur_conv_lo[2 * m];
        for &e in eq_r {
            w0_even.push(f.mul(e));
        }
    }

    let mut phases = Vec::with_capacity(span);
    let mut w2_prefix = Vec::with_capacity(span);
    for p_idx in 0..span {
        let ph = 2 * p_idx;
        let k_count = if ph < n2 { (n2 - ph).div_ceil(pair_span) } else { 0 };
        let mut triples = Vec::with_capacity(k_count * span * 3);
        let mut pref = Vec::with_capacity(k_count + 1);
        let mut acc = E::ZERO;
        pref.push(acc);
        for k in 0..k_count {
            let lo = ph + k * pair_span;
            let m0 = lo >> 1;
            let m1 = (lo + span) >> 1;
            let base0 = m0 * span;
            let base1 = m1 * span;
            for i in 0..span {
                let a = w0_even[base0 + i];
                let b = w0_even[base1 + i];
                let c = b.add(b).sub(a);
                triples.push(a);
                triples.push(b);
                triples.push(c);
            }
            let f0 = blur_conv_lo[lo];
            let f1 = blur_conv_lo[lo + span];
            acc = acc.add(f1.add(f1).sub(f0));
            pref.push(acc);
        }
        phases.push(triples);
        w2_prefix.push(pref);
    }

    PackedBlurPairTables { phases, w2_prefix }
}

/// Whether [`sc1_dot_pair_blocks_packed3_ext`] uses the NEON `umlal` kernel on AArch64
/// (`STELE_SC1_DOT_NEON`, default on; `=0` uses the portable path).
#[cfg(target_arch = "aarch64")]
fn sc1_dot_neon_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STELE_SC1_DOT_NEON").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => true,
    })
}

/// NEON form of the biased 3-MAC pair-block dot product: each `Fq4` coordinate is read as its
/// two 32-bit halves and multiplied by the column sum with `umlal`, so a `u64` lane sums terms
/// below `2^32 * 2295 < 2^44`. At most `2^16` terms enter one lane before the halves are
/// recombined and reduced (longer inputs are split), so the sums are exact and the result
/// equals the portable `E::Acc` path.
#[cfg(target_arch = "aarch64")]
fn sc1_dot_pair_blocks_packed3_neon(col: &[u16], triples: &[Fq4], span: usize) -> [Fq4; 3] {
    use core::arch::aarch64::*;
    let pair_span = span << 1;
    let run = (col.len() / pair_span).min(triples.len() / (3 * span));
    if run == 0 {
        return [Fq4::ZERO; 3];
    }
    let max_run = ((1usize << 16) / span).max(1);
    if run > max_run {
        let mid = run / 2;
        let a = sc1_dot_pair_blocks_packed3_neon(&col[..mid * pair_span], &triples[..mid * 3 * span], span);
        let b = sc1_dot_pair_blocks_packed3_neon(
            &col[mid * pair_span..run * pair_span],
            &triples[mid * 3 * span..run * 3 * span],
            span,
        );
        return [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])];
    }
    // SAFETY: NEON is mandatory on AArch64; `Fq4` is `repr(C)` of four `u64` coordinates, so
    // each element is 32 bytes readable as eight `u32` halves; every index stays below
    // `run * pair_span <= col.len()` and `run * 3 * span <= triples.len()`.
    unsafe {
        let z = vdupq_n_u64(0);
        let mut acc = [[z; 4]; 3];
        let tp = triples.as_ptr() as *const u32;
        for k in 0..run {
            let cb = k * pair_span;
            let tb = k * 3 * span;
            for i in 0..span {
                let x = *col.get_unchecked(cb + i) as u32;
                let y = *col.get_unchecked(cb + span + i) as u32;
                let sc = [x, y, 2 * y + 765 - x];
                for (j, (a, &c)) in acc.iter_mut().zip(sc.iter()).enumerate() {
                    let e = tp.add(8 * (tb + 3 * i + j));
                    let v0 = vld1q_u32(e);
                    let v1 = vld1q_u32(e.add(4));
                    a[0] = vmlal_n_u32(a[0], vget_low_u32(v0), c);
                    a[1] = vmlal_high_n_u32(a[1], v0, c);
                    a[2] = vmlal_n_u32(a[2], vget_low_u32(v1), c);
                    a[3] = vmlal_high_n_u32(a[3], v1, c);
                }
            }
        }
        let fin = |v: &[uint64x2_t; 4]| -> Fq4 {
            let mut c = [F::ZERO; 4];
            for (k, x) in v.iter().enumerate() {
                let lo = vgetq_lane_u64::<0>(*x) as u128;
                let hi = vgetq_lane_u64::<1>(*x) as u128;
                c[k] = F(crate::field::reduce128_pub(lo + (hi << 32)));
            }
            Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
        };
        [fin(&acc[0]), fin(&acc[1]), fin(&acc[2])]
    }
}

/// Exact biased 3-MAC pair-block dot product over phase-packed triples `[w0_a, w0_b, w2]` and
/// pre-summed column sums `col` (`0 <= col[idx] <= 765`), dispatching to AVX-512IFMA, AVX2, or
/// portable `E::Acc`.
#[inline]
fn sc1_dot_pair_blocks_packed3_ext<E: ExtField>(
    col: &[u16],
    triples: &[E],
    span: usize,
    v2: bool,
) -> [E; 3] {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let tr = unsafe { cast_slice_to_fq4(triples) };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
            let r = unsafe {
                if v2 {
                    crate::sc2_avx512::sc1_dot_pair_blocks_packed3_v2_ifma(col, tr, span)
                } else {
                    crate::sc2_avx512::sc1_dot_pair_blocks_packed3_ifma(col, tr, span)
                }
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            let r = unsafe {
                if v2 {
                    crate::sc2_avx2::sc1_dot_pair_blocks_packed3_v2_avx2(col, tr, span)
                } else {
                    crate::sc2_avx2::sc1_dot_pair_blocks_packed3_avx2(col, tr, span)
                }
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
    }
    let _ = v2;
    #[cfg(target_arch = "aarch64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() && sc1_dot_neon_enabled() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let r = sc1_dot_pair_blocks_packed3_neon(col, unsafe { cast_slice_to_fq4(triples) }, span);
        // SAFETY: `TypeId` checked `E == Fq4`.
        return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
    }
    let pair_span = span << 1;
    let run = (col.len() / pair_span).min(triples.len() / (3 * span));
    let mut a0 = E::Acc::ZERO;
    let mut a1 = E::Acc::ZERO;
    let mut a2 = E::Acc::ZERO;
    for k in 0..run {
        let c_base = k * pair_span;
        let t_base = k * 3 * span;
        for i in 0..span {
            let x = col[c_base + i] as u64;
            let y = col[c_base + span + i] as u64;
            let z = 2 * y + 765 - x;
            let t = t_base + 3 * i;
            a0.mac_small(triples[t], x);
            a1.mac_small(triples[t + 1], y);
            a2.mac_small(triples[t + 2], z);
        }
    }
    [a0.reduce(), a1.reduce(), a2.reduce()]
}

/// Exact Round-0 box-blur pair-dot over `npairs` column-sum pairs `(col[2t], col[2t+1])`,
/// dispatching to 3-MAC AVX-512IFMA, 6-`vpmuludq` AVX2, or portable `E::Acc`.
#[inline]
fn sc1_r0_blur_pairs_ext<E: ExtField>(blur_lo: &[E], blur_sum: &[E], col: &[u16]) -> [E; 3] {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let (bl, bs) = unsafe { (cast_slice_to_fq4(blur_lo), cast_slice_to_fq4(blur_sum)) };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA.
            let r = unsafe { crate::sc2_avx512::sc1_r0_blur_pairs_ifma(bl, col) };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            let r = unsafe { crate::sc2_avx2::sc1_r0_blur_pairs_avx2(bl, bs, col) };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
    }
    let npairs = (blur_lo.len() / 2).min(blur_sum.len()).min(col.len() / 2);
    let mut a0 = E::Acc::ZERO;
    let mut a1 = E::Acc::ZERO;
    let mut a_s = E::Acc::ZERO;
    for t in 0..npairs {
        let c0 = col[2 * t] as u64;
        let c1 = col[2 * t + 1] as u64;
        a0.mac_small(blur_lo[2 * t], c0);
        a1.mac_small(blur_lo[2 * t + 1], c1);
        a_s.mac_small(blur_sum[t], c0 + c1);
    }
    [a0.reduce(), a1.reduce(), a_s.reduce()]
}

/// Active SIMD pair-batch width for `SC1` R4–R5 `Fq4` kernels (`8` = IFMA, `4` = AVX2, `0` = scalar).
#[inline]
#[cfg_attr(not(target_arch = "x86_64"), allow(clippy::extra_unused_type_parameters))]
fn sc1_r45_simd_width<E: ExtField>() -> usize {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            return 8;
        }
        if crate::simd::avx2_allowed() {
            return 4;
        }
    }
    0
}

/// Pre-expand `eq_r` into 32-bit-split `[u64; 8]` lanes for zero-extension-free `u8` dot products.
fn expand_eq_r_ext<E: ExtField>(eq_r: &[E]) -> Vec<[u64; 8]> {
    #[cfg(target_arch = "x86_64")]
    if sc1_r45_simd_width::<E>() > 0 {
        // SAFETY: `sc1_r45_simd_width::<E>() > 0` implies `E == Fq4`.
        let s = unsafe { cast_slice_to_fq4(eq_r) };
        return s
            .iter()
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
            .collect();
    }
    let _ = eq_r;
    Vec::new()
}

#[inline]
fn sc1_dot_u8_preexp_ext<E: ExtField>(eq_r: &[E], eq_exp: &[[u64; 8]], bytes: &[u8]) -> E {
    #[cfg(target_arch = "x86_64")]
    if !eq_exp.is_empty() && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and `E == Fq4`.
            return unsafe { fq4_into_ext(crate::sc2_avx512::fq4_dot_u8_preexp_ifma(eq_exp, bytes)) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2 and `E == Fq4`.
            return unsafe { fq4_into_ext(crate::sc2_avx2::fq4_dot_u8_preexp_avx2(eq_exp, bytes)) };
        }
    }
    let _ = eq_exp;
    E::dot_u8(eq_r, bytes)
}

#[inline]
fn eval_g_block_u8_preexp_ext<E: ExtField>(
    g_bytes: &[u8],
    base: usize,
    eq_r: &[E],
    eq_exp: &[[u64; 8]],
) -> E {
    if base >= g_bytes.len() {
        return E::ZERO;
    }
    let avail = (g_bytes.len() - base).min(eq_r.len());
    sc1_dot_u8_preexp_ext(&eq_r[..avail], eq_exp, &g_bytes[base..base + avail])
}

/// Exact product-sum over a constant-`split.hi` run of `run` box-blur pair-blocks paired with
/// 1, 2, or 3 `g_ring` slices, dispatching to 8-wide IFMA, 4-wide AVX2, or portable `E::ProdAcc`.
#[allow(clippy::too_many_arguments)]
fn sc1_blur_run_prod_ext<E: ExtField>(
    bconv: &[E],
    lo0: usize,
    span: usize,
    ga: &[E],
    gb: Option<&[E]>,
    gc: Option<&[E]>,
    h_base: usize,
    run: usize,
) -> [E; 3] {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let (bc, a, b, c) = unsafe {
            (
                cast_slice_to_fq4(bconv),
                cast_slice_to_fq4(ga),
                gb.map(|s| cast_slice_to_fq4(s)),
                gc.map(|s| cast_slice_to_fq4(s)),
            )
        };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA; caller bounded slices.
            let r = unsafe {
                crate::sc2_avx512::sc1_blur_run_prod_ifma(bc, lo0, span, a, b, c, h_base, run)
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2; caller bounded slices.
            let r = unsafe {
                crate::sc2_avx2::sc1_blur_run_prod_avx2(bc, lo0, span, a, b, c, h_base, run)
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
    }
    let pair_span = span << 1;
    let mut acc0 = E::ProdAcc::default();
    let mut acc1 = E::ProdAcc::default();
    let mut acc2 = E::ProdAcc::default();
    for t in 0..run {
        let lo = lo0 + t * pair_span;
        let r0 = bconv[lo];
        let r1 = bconv[lo + span];
        let r2 = r1.add(r1).sub(r0);
        let h = h_base + 2 * t;
        let mut g0 = ga[h];
        let mut g1 = ga[h + 1];
        if let Some(sb) = gb {
            g0 = g0.add(sb[h]);
            g1 = g1.add(sb[h + 1]);
        }
        if let Some(sc) = gc {
            g0 = g0.add(sc[h]);
            g1 = g1.add(sc[h + 1]);
        }
        let g2 = g1.add(g1).sub(g0);
        acc0.mac(r0, g0);
        acc1.mac(r1, g1);
        acc2.mac(r2, g2);
    }
    [acc0.reduce(), acc1.reduce(), acc2.reduce()]
}

/// Vectorized interior run for `eval_pairs` (`b = 5` switchover or non-straddle R4): dispatches to
/// 8-wide IFMA or 4-wide AVX2. Caller guarantees `vec_pairs` is a positive multiple of
/// `sc1_r45_simd_width::<E>()`.
#[allow(clippy::too_many_arguments)]
fn sc1_r5_interior_run_ext<E: ExtField>(
    bconv: &[E],
    hi_vals: &[E],
    lo_starts: &[usize],
    span: usize,
    g_bytes: &[u8],
    eq_exp: &[[u64; 8]],
    out0: Option<&mut [core::mem::MaybeUninit<E>]>,
    out1: Option<&mut [core::mem::MaybeUninit<E>]>,
    vec_pairs: usize,
) -> [E; 3] {
    #[cfg(target_arch = "x86_64")]
    if core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() {
        // SAFETY: `TypeId` checked `E == Fq4`.
        let (bc, hv, o0, o1) = unsafe {
            (
                cast_slice_to_fq4(bconv),
                cast_slice_to_fq4(hi_vals),
                out0.map(|s| cast_uninit_slice_to_fq4(s)),
                out1.map(|s| cast_uninit_slice_to_fq4(s)),
            )
        };
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA; caller checked bounds and
            // `vec_pairs % 8 == 0`.
            let r = unsafe {
                crate::sc2_avx512::sc1_r5_interior_run_ifma(
                    bc, hv, lo_starts, span, g_bytes, eq_exp, o0, o1, vec_pairs,
                )
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2; caller checked bounds and `vec_pairs % 4 == 0`.
            let r = unsafe {
                crate::sc2_avx2::sc1_r5_interior_run_avx2(
                    bc, hv, lo_starts, span, g_bytes, eq_exp, o0, o1, vec_pairs,
                )
            };
            // SAFETY: `TypeId` checked `E == Fq4`.
            return unsafe { [fq4_into_ext(r[0]), fq4_into_ext(r[1]), fq4_into_ext(r[2])] };
        }
        unreachable!("sc1_r5_interior_run_ext called with simd width 0");
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (bconv, hi_vals, lo_starts, span, g_bytes, eq_exp, out0, out1, vec_pairs);
    unreachable!("sc1_r5_interior_run_ext called with simd width 0")
}

/// Round-0 polynomial `[e0, e1, e2]` for `Grayscale`, `BoxBlur`, or `Resize` computed by
/// swapping the summation order (`sum_j q_T[j] v[j] = sum_k eq(rho_w, k) * sum_j T_{k,j} v[j]`),
/// factoring `eq_w_hi` out of every slab and accumulating small-integer row sums in `E::Acc`
/// with zero per-pixel `E::mul` and zero `q_T` allocation.
fn round0_edit_sc1_ext<E: ExtField>(
    desc: &EditDesc,
    split: &SplitEqTableExt<E>,
    g_bytes: &[u8],
    threads: usize,
    r0_pair: bool,
) -> [E; 3] {
    let lo_w = split.lo_bits;
    let block_w = 1usize << lo_w;
    let mask_w = split.mask;
    let eq_lo = &split.lo;
    let eq_hi = &split.hi;
    let m_w = desc.output_len().unwrap();

    let finish_vals = |s0: E, s1: E, ss: E, h: E, totals: &mut [E; 3]| {
        let three_s0 = s0.add(s0).add(s0);
        let two_s1 = s1.add(s1);
        let six_s1 = two_s1.add(two_s1).add(two_s1);
        let two_ss = ss.add(ss);
        let s2 = three_s0.add(six_s1).sub(two_ss);
        totals[0] = totals[0].add(h.mul(s0));
        totals[1] = totals[1].add(h.mul(s1));
        totals[2] = totals[2].add(h.mul(s2));
    };
    let finish_seg = |acc0: E::Acc, acc1: E::Acc, acc_s: E::Acc, h: E, totals: &mut [E; 3]| {
        finish_vals(acc0.reduce(), acc1.reduce(), acc_s.reduce(), h, totals);
    };

    match *desc {
        EditDesc::Grayscale { .. } => {
            let fast_r0 = sc1_gray_r0_fast_enabled();
            let eval_range = |k_lo: usize, k_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                if fast_r0 {
                    let mut even = vec![0u16; block_w];
                    let mut odd = vec![0u16; block_w];
                    let mut both = vec![0u16; block_w];
                    let mut k = k_lo;
                    while k < k_hi {
                        let hi = k >> lo_w;
                        let lo0 = k & mask_w;
                        let seg_end = k_hi.min((hi + 1) << lo_w);
                        let seg = seg_end - k;
                        let mut t = 0usize;
                        if (k & 1) == 1 && t < seg {
                            let base = 3 * k;
                            let r = byte_at(g_bytes, base) as u16;
                            let g = byte_at(g_bytes, base + 1) as u16;
                            let b = byte_at(g_bytes, base + 2) as u16;
                            let sp = byte_at(g_bytes, base - 1) as u16 + r;
                            let s12 = g + b;
                            even[t] = 59 * g;
                            odd[t] = 30 * r + 11 * b;
                            both[t] = 30 * sp + 70 * s12;
                            k += 1;
                            t += 1;
                        }
                        // Fast 2-pixel (6-byte) loop: `k` is even, `3*k + 6 <= g_bytes.len()`.
                        while t + 2 <= seg && 3 * k + 6 <= g_bytes.len() {
                            let s = &g_bytes[3 * k..3 * k + 6];
                            let (r0, g0, b0) = (s[0] as u16, s[1] as u16, s[2] as u16);
                            let (r1, g1, b1) = (s[3] as u16, s[4] as u16, s[5] as u16);
                            let s01 = r0 + g0;
                            let s23 = b0 + r1;
                            let s45 = g1 + b1;
                            even[t] = 30 * r0 + 11 * b0;
                            odd[t] = 59 * g0;
                            both[t] = 89 * s01 + 11 * s23;
                            even[t + 1] = 59 * g1;
                            odd[t + 1] = 30 * r1 + 11 * b1;
                            both[t + 1] = 30 * s23 + 70 * s45;
                            k += 2;
                            t += 2;
                        }
                        while t < seg {
                            let base = 3 * k;
                            let r = byte_at(g_bytes, base) as u16;
                            let g = byte_at(g_bytes, base + 1) as u16;
                            let b = byte_at(g_bytes, base + 2) as u16;
                            if (base & 1) == 0 {
                                let s01 = r + g;
                                let s23 = b + byte_at(g_bytes, base + 3) as u16;
                                even[t] = 30 * r + 11 * b;
                                odd[t] = 59 * g;
                                both[t] = 89 * s01 + 11 * s23;
                            } else {
                                let sp = byte_at(g_bytes, base - 1) as u16 + r;
                                let s12 = g + b;
                                even[t] = 59 * g;
                                odd[t] = 30 * r + 11 * b;
                                both[t] = 30 * sp + 70 * s12;
                            }
                            k += 1;
                            t += 1;
                        }
                        let q = &eq_lo[lo0..lo0 + seg];
                        let [s0, s1, ss] =
                            E::dot_u16x3(q, &even[..seg], &odd[..seg], &both[..seg]);
                        finish_vals(s0, s1, ss, eq_hi[hi], &mut totals);
                    }
                    return totals;
                }
                let mut k = k_lo;
                while k < k_hi {
                    let hi = k >> lo_w;
                    let seg_end = k_hi.min((hi + 1) << lo_w);
                    let mut acc0 = E::Acc::ZERO;
                    let mut acc1 = E::Acc::ZERO;
                    let mut acc_s = E::Acc::ZERO;
                    while k < seg_end {
                        let base = 3 * k;
                        let r = byte_at(g_bytes, base) as u64;
                        let g = byte_at(g_bytes, base + 1) as u64;
                        let b = byte_at(g_bytes, base + 2) as u64;
                        let (ak, bk, ck) = if (base & 1) == 0 {
                            let s01 = r + g;
                            let s23 = b + byte_at(g_bytes, base + 3) as u64;
                            (30 * r + 11 * b, 59 * g, 89 * s01 + 11 * s23)
                        } else {
                            let sp = byte_at(g_bytes, base - 1) as u64 + r;
                            let s12 = g + b;
                            (59 * g, 30 * r + 11 * b, 30 * sp + 70 * s12)
                        };
                        let q = eq_lo[k & mask_w];
                        acc0.mac_small(q, ak);
                        acc1.mac_small(q, bk);
                        acc_s.mac_small(q, ck);
                        k += 1;
                    }
                    finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                }
                totals
            };
            let workers = threads.min(m_w.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_range(0, m_w)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, m_w, eval_range) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::BoxBlur { w_in, h_in, channels } => {
            let w_out = w_in - 2;
            let h_out = h_in - 2;
            let row_out = w_out * channels;
            let row_in = w_in * channels;
            let c2 = 2 * channels;
            // With an even row length the parity of an input index is the parity of its offset
            // in the row, so the three per-output sums come from the column sums of the three
            // input rows, and a segment becomes three small-integer dot products.
            let column_sums = sc1_r0_colsums_enabled()
                && row_in % 2 == 0
                && g_bytes.len() >= h_in * row_in;
            let use_r0_pair = r0_pair && column_sums && block_w > c2 + 1;
            let (blur_lo, blur_sum_even, blur_sum_odd): (Vec<E>, Vec<E>, Vec<E>) = if use_r0_pair {
                let bl: Vec<E> = (0..(block_w - c2))
                    .map(|lo| eq_lo[lo].add(eq_lo[lo + channels]).add(eq_lo[lo + c2]))
                    .collect();
                let bse: Vec<E> =
                    (0..(bl.len() / 2)).map(|k| bl[2 * k].add(bl[2 * k + 1])).collect();
                let bso: Vec<E> = (0..(bl.len().saturating_sub(1) / 2))
                    .map(|k| bl[2 * k + 1].add(bl[2 * k + 2]))
                    .collect();
                (bl, bse, bso)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
            let blur_lo_ref = blur_lo.as_slice();
            let bse_ref = blur_sum_even.as_slice();
            let bso_ref = blur_sum_odd.as_slice();
            let eval_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                if use_r0_pair {
                    let mut col = vec![0u16; row_in];
                    let mut edge0 = E::Acc::ZERO;
                    let mut edge1 = E::Acc::ZERO;
                    let mut edge_s = E::Acc::ZERO;
                    let eval_w = |k_row: usize, x: usize| -> E {
                        let xx = x / channels;
                        let cc = x - xx * channels;
                        let xo_lo = xx.saturating_sub(2);
                        let xo_hi = xx.min(w_out - 1);
                        let mut w = E::ZERO;
                        for xo in xo_lo..=xo_hi {
                            w = w.add(split.eval(k_row + xo * channels + cc));
                        }
                        w
                    };
                    let half_row = row_in >> 1;
                    for yo in yo_lo..yo_hi {
                        let k_row = yo * row_out;
                        let rows = &g_bytes[yo * row_in..(yo + 3) * row_in];
                        let (a, rest) = rows.split_at(row_in);
                        let (b, c) = rest.split_at(row_in);
                        for x in 0..row_in {
                            col[x] = a[x] as u16 + b[x] as u16 + c[x] as u16;
                        }
                        let mut q = 0usize;
                        while q < half_row {
                            let x = q << 1;
                            if x >= c2 && x + 2 <= row_out {
                                let k0 = k_row + (x - c2);
                                let lo0 = k0 & mask_w;
                                if lo0 + 1 + c2 <= mask_w {
                                    let in_row = (row_out - x) >> 1;
                                    let in_grp = (mask_w + 1 - c2 - lo0) >> 1;
                                    let npairs = in_row.min(in_grp);
                                    let bs_sl = if (lo0 & 1) == 0 {
                                        &bse_ref[(lo0 >> 1)..(lo0 >> 1) + npairs]
                                    } else {
                                        &bso_ref[(lo0 >> 1)..(lo0 >> 1) + npairs]
                                    };
                                    let [s0, s1, ss] = sc1_r0_blur_pairs_ext(
                                        &blur_lo_ref[lo0..lo0 + 2 * npairs],
                                        bs_sl,
                                        &col[x..x + 2 * npairs],
                                    );
                                    finish_vals(s0, s1, ss, eq_hi[k0 >> lo_w], &mut totals);
                                    q += npairs;
                                    continue;
                                }
                            }
                            let w0 = eval_w(k_row, x);
                            let w1 = eval_w(k_row, x + 1);
                            let c0 = col[x] as u64;
                            let c1 = col[x + 1] as u64;
                            edge0.mac_small(w0, c0);
                            edge1.mac_small(w1, c1);
                            edge_s.mac_small(w0.add(w1), c0 + c1);
                            q += 1;
                        }
                    }
                    finish_vals(edge0.reduce(), edge1.reduce(), edge_s.reduce(), E::ONE, &mut totals);
                    return totals;
                }
                if column_sums {
                    let mut col = vec![0u16; row_in];
                    let mut pair = if channels == 3 {
                        vec![0u16; row_in / 2]
                    } else {
                        Vec::new()
                    };
                    let mut even = vec![0u16; block_w];
                    let mut odd = vec![0u16; block_w];
                    let mut both = vec![0u16; block_w];
                    for yo in yo_lo..yo_hi {
                        let k_row = yo * row_out;
                        let rows = &g_bytes[yo * row_in..(yo + 3) * row_in];
                        let (a, rest) = rows.split_at(row_in);
                        let (b, c) = rest.split_at(row_in);
                        for x in 0..row_in {
                            col[x] = a[x] as u16 + b[x] as u16 + c[x] as u16;
                        }
                        if channels == 3 {
                            for (q, ch) in pair.iter_mut().zip(col.as_chunks::<2>().0) {
                                *q = ch[0] + ch[1];
                            }
                        }
                        let mut off = 0usize;
                        while off < row_out {
                            let k0 = k_row + off;
                            let hi = k0 >> lo_w;
                            let lo0 = k0 & mask_w;
                            let seg = (row_out - off).min(block_w - lo0);
                            if channels == 3 {
                                let mut t = 0usize;
                                if ((off + t) & 1) == 1 && t < seg {
                                    let p = off + t;
                                    let q = p >> 1;
                                    even[t] = col[p + 3];
                                    odd[t] = col[p] + col[p + 6];
                                    both[t] = pair[q] + pair[q + 2] + pair[q + 3];
                                    t += 1;
                                }
                                while t + 2 <= seg {
                                    let p = off + t;
                                    let q = p >> 1;
                                    let s06 = pair[q] + pair[q + 3];
                                    even[t] = col[p] + col[p + 6];
                                    odd[t] = col[p + 3];
                                    both[t] = s06 + pair[q + 1];
                                    even[t + 1] = col[p + 4];
                                    odd[t + 1] = col[p + 1] + col[p + 7];
                                    both[t + 1] = s06 + pair[q + 2];
                                    t += 2;
                                }
                                if t < seg {
                                    let p = off + t;
                                    let q = p >> 1;
                                    even[t] = col[p] + col[p + 6];
                                    odd[t] = col[p + 3];
                                    both[t] = pair[q] + pair[q + 1] + pair[q + 3];
                                }
                            } else {
                                for t in 0..seg {
                                    let (mut e, mut o, mut s) = (0u16, 0u16, 0u16);
                                    for dx in [0, channels, c2] {
                                        let x = off + t + dx;
                                        let v = col[x];
                                        let is_odd = (x & 1) as u16;
                                        e += v * (1 - is_odd);
                                        o += v * is_odd;
                                        s += v + col[x ^ 1];
                                    }
                                    even[t] = e;
                                    odd[t] = o;
                                    both[t] = s;
                                }
                            }
                            let q = &eq_lo[lo0..lo0 + seg];
                            let [s0, s1, ss] =
                                E::dot_u16x3(q, &even[..seg], &odd[..seg], &both[..seg]);
                            finish_vals(s0, s1, ss, eq_hi[hi], &mut totals);
                            off += seg;
                        }
                    }
                    return totals;
                }
                for yo in yo_lo..yo_hi {
                    let k_row = yo * row_out;
                    let r0 = yo * row_in;
                    let r1 = (yo + 1) * row_in;
                    let r2 = (yo + 2) * row_in;
                    let mut off = 0usize;
                    while off < row_out {
                        let k0 = k_row + off;
                        let hi = k0 >> lo_w;
                        let lo0 = k0 & mask_w;
                        let seg = (row_out - off).min(block_w - lo0);
                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;
                        for t in 0..seg {
                            let p = off + t;
                            let js = [
                                r0 + p,
                                r0 + p + channels,
                                r0 + p + c2,
                                r1 + p,
                                r1 + p + channels,
                                r1 + p + c2,
                                r2 + p,
                                r2 + p + channels,
                                r2 + p + c2,
                            ];
                            let mut ak = 0u64;
                            let mut bk = 0u64;
                            let mut ck = 0u64;
                            for j in js {
                                let v = byte_at(g_bytes, j) as u64;
                                let vp = byte_at(g_bytes, j ^ 1) as u64;
                                if (j & 1) == 0 {
                                    ak += v;
                                } else {
                                    bk += v;
                                }
                                ck += v + vp;
                            }
                            let q = eq_lo[lo0 + t];
                            acc0.mac_small(q, ak);
                            acc1.mac_small(q, bk);
                            acc_s.mac_small(q, ck);
                        }
                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                        off += seg;
                    }
                }
                totals
            };
            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::Resize { w_in, h_in, channels, w_out, h_out } => {
            let dx = (w_out - 1) as u64;
            let dy = (h_out - 1) as u64;
            let row_out = w_out * channels;
            let row_in = w_in * channels;
            let use_acc = desc.divisor() < (1u64 << 40);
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
            let fast_r0 = sc1_resize_fast_enabled()
                && row_in % 2 == 0
                && dx <= 2048
                && g_bytes.len() >= h_in * row_in;

            let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                if fast_r0 {
                    let mut even = vec![0u32; block_w];
                    let mut odd = vec![0u32; block_w];
                    let mut both = vec![0u32; block_w];
                    for yp in yp_lo..yp_hi {
                        let ny = (yp as u64) * ((h_in - 1) as u64);
                        let y0 = (ny / dy) as usize;
                        let ay = ny % dy;
                        let y1 = (y0 + 1).min(h_in - 1);
                        let wy0 = dy - ay;
                        let wy1 = ay;
                        let r0 = &g_bytes[y0 * row_in..(y0 + 1) * row_in];
                        let r1 = &g_bytes[y1 * row_in..(y1 + 1) * row_in];
                        let k_row = yp * row_out;
                        let mut off = 0usize;
                        while off < row_out {
                            let k0 = k_row + off;
                            let hi = k0 >> lo_w;
                            let lo0 = k0 & mask_w;
                            let seg = (row_out - off).min(block_w - lo0);
                            let q = &eq_lo[lo0..lo0 + seg];
                            let h = eq_hi[hi];
                            for (row, wy) in [(r0, wy0), (r1, wy1)] {
                                if wy == 0 {
                                    continue;
                                }
                                let mut xp = off / channels;
                                let mut c = off - xp * channels;
                                for t in 0..seg {
                                    let (x0c, x1c, wx0, wx1) = x_ref[xp];
                                    let j0 = x0c + c;
                                    let j1 = x1c + c;
                                    let v0 = row[j0] as u32;
                                    let v0p = row[j0 ^ 1] as u32;
                                    let v1 = row[j1] as u32;
                                    let v1p = row[j1 ^ 1] as u32;
                                    let o0 = (j0 & 1) as u32;
                                    let o1 = (j1 & 1) as u32;
                                    let w0 = wx0 as u32;
                                    let w1 = wx1 as u32;
                                    even[t] = w0 * v0 * (1 - o0) + w1 * v1 * (1 - o1);
                                    odd[t] = w0 * v0 * o0 + w1 * v1 * o1;
                                    both[t] = w0 * (v0 + v0p) + w1 * (v1 + v1p);
                                    c += 1;
                                    if c == channels {
                                        c = 0;
                                        xp += 1;
                                    }
                                }
                                let [s0, s1, ss] =
                                    E::dot_u32x3_20bit(q, &even[..seg], &odd[..seg], &both[..seg]);
                                finish_vals(s0, s1, ss, h.mul_f(F::from_u64(wy)), &mut totals);
                            }
                            off += seg;
                        }
                    }
                    return totals;
                }
                for yp in yp_lo..yp_hi {
                    let ny = (yp as u64) * ((h_in - 1) as u64);
                    let y0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let y1 = (y0 + 1).min(h_in - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    let r0 = y0 * row_in;
                    let r1 = y1 * row_in;

                    let mut k = yp * row_out;
                    let mut cur_hi = usize::MAX;
                    let mut acc0 = E::Acc::ZERO;
                    let mut acc1 = E::Acc::ZERO;
                    let mut acc_s = E::Acc::ZERO;
                    let mut f_acc0 = E::ZERO;
                    let mut f_acc1 = E::ZERO;
                    let mut f_acc_s = E::ZERO;

                    for &(x0c, x1c, wx0, wx1) in x_ref {
                        let ws = [wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1];
                        let bs = [r0 + x0c, r0 + x1c, r1 + x0c, r1 + x1c];
                        for c in 0..channels {
                            let hi = k >> lo_w;
                            if hi != cur_hi {
                                if cur_hi != usize::MAX {
                                    if use_acc {
                                        finish_seg(acc0, acc1, acc_s, eq_hi[cur_hi], &mut totals);
                                        acc0 = E::Acc::ZERO;
                                        acc1 = E::Acc::ZERO;
                                        acc_s = E::Acc::ZERO;
                                    } else {
                                        let h = eq_hi[cur_hi];
                                        let s0 = f_acc0;
                                        let s1 = f_acc1;
                                        let ss = f_acc_s;
                                        let three_s0 = s0.add(s0).add(s0);
                                        let two_s1 = s1.add(s1);
                                        let six_s1 = two_s1.add(two_s1).add(two_s1);
                                        let two_ss = ss.add(ss);
                                        let s2 = three_s0.add(six_s1).sub(two_ss);
                                        totals[0] = totals[0].add(h.mul(s0));
                                        totals[1] = totals[1].add(h.mul(s1));
                                        totals[2] = totals[2].add(h.mul(s2));
                                        f_acc0 = E::ZERO;
                                        f_acc1 = E::ZERO;
                                        f_acc_s = E::ZERO;
                                    }
                                }
                                cur_hi = hi;
                            }
                            let mut ak = 0u128;
                            let mut bk = 0u128;
                            let mut ck = 0u128;
                            for idx in 0..4 {
                                let w = ws[idx];
                                if w != 0 {
                                    let j = bs[idx] + c;
                                    let v = byte_at(g_bytes, j) as u128;
                                    let vp = byte_at(g_bytes, j ^ 1) as u128;
                                    let wu = w as u128;
                                    if (j & 1) == 0 {
                                        ak += wu * v;
                                    } else {
                                        bk += wu * v;
                                    }
                                    ck += wu * (v + vp);
                                }
                            }
                            let q = eq_lo[k & mask_w];
                            if use_acc {
                                acc0.mac_small(q, ak as u64);
                                acc1.mac_small(q, bk as u64);
                                acc_s.mac_small(q, ck as u64);
                            } else {
                                f_acc0 = f_acc0
                                    .add(q.mul_f(F::from_u64((ak % P as u128) as u64)));
                                f_acc1 = f_acc1
                                    .add(q.mul_f(F::from_u64((bk % P as u128) as u64)));
                                f_acc_s = f_acc_s
                                    .add(q.mul_f(F::from_u64((ck % P as u128) as u64)));
                            }
                            k += 1;
                        }
                    }
                    if cur_hi != usize::MAX {
                        if use_acc {
                            finish_seg(acc0, acc1, acc_s, eq_hi[cur_hi], &mut totals);
                        } else {
                            let h = eq_hi[cur_hi];
                            let s0 = f_acc0;
                            let s1 = f_acc1;
                            let ss = f_acc_s;
                            let three_s0 = s0.add(s0).add(s0);
                            let two_s1 = s1.add(s1);
                            let six_s1 = two_s1.add(two_s1).add(two_s1);
                            let two_ss = ss.add(ss);
                            let s2 = three_s0.add(six_s1).sub(two_ss);
                            totals[0] = totals[0].add(h.mul(s0));
                            totals[1] = totals[1].add(h.mul(s1));
                            totals[2] = totals[2].add(h.mul(s2));
                        }
                    }
                }
                totals
            };

            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, .. } => {
            let row_in = w_in * channels;
            let box_x0 = x0 * channels;
            let box_x1 = (x0 + rw) * channels;
            let box_y0 = y0;
            let box_y1 = y0 + rh;

            let accum_interval = |j_start: usize, j_end: usize, totals: &mut [E; 3]| {
                let mut j = j_start;
                while j < j_end {
                    let hi = j >> lo_w;
                    let lo_start = j & mask_w;
                    let seg_end = j_end.min((hi + 1) << lo_w);
                    let mut acc0 = E::Acc::ZERO;
                    let mut acc1 = E::Acc::ZERO;
                    let mut acc_s = E::Acc::ZERO;

                    let mut cur_j = j;
                    let mut cur_lo = lo_start;

                    if (cur_j & 1) == 1 && cur_j < seg_end {
                        let g0 = byte_at(g_bytes, cur_j - 1);
                        let g1 = byte_at(g_bytes, cur_j);
                        let q1 = eq_lo[cur_lo];
                        acc1.mac_u8(q1, g1);
                        acc_s.mac_pair_sum_u8(E::ZERO, q1, g0, g1);
                        cur_j += 1;
                        cur_lo += 1;
                    }

                    let pair_end = seg_end & !1usize;
                    if pair_end <= g_bytes.len() {
                        if cur_j < pair_end {
                            let n2 = pair_end - cur_j;
                            let [p0, p1, ps] =
                                E::dot_u8_pairs(&eq_lo[cur_lo..cur_lo + n2], &g_bytes[cur_j..pair_end]);
                            acc0.add_ext(p0);
                            acc1.add_ext(p1);
                            acc_s.add_ext(ps);
                            cur_j = pair_end;
                            cur_lo += n2;
                        }
                    } else {
                        while cur_j < pair_end {
                            let g0 = byte_at(g_bytes, cur_j);
                            let g1 = byte_at(g_bytes, cur_j + 1);
                            let q0 = eq_lo[cur_lo];
                            let q1 = eq_lo[cur_lo + 1];
                            acc0.mac_u8(q0, g0);
                            acc1.mac_u8(q1, g1);
                            acc_s.mac_pair_sum_u8(q0, q1, g0, g1);
                            cur_j += 2;
                            cur_lo += 2;
                        }
                    }

                    if cur_j < seg_end {
                        let g0 = byte_at(g_bytes, cur_j);
                        let g1 = byte_at(g_bytes, cur_j + 1);
                        let q0 = eq_lo[cur_lo];
                        acc0.mac_u8(q0, g0);
                        acc_s.mac_pair_sum_u8(q0, E::ZERO, g0, g1);
                    }

                    finish_seg(acc0, acc1, acc_s, eq_hi[hi], totals);
                    j = seg_end;
                }
            };

            let eval_rows = |y_lo: usize, y_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for y in y_lo..y_hi {
                    let row_start = y * row_in;
                    if y < box_y0 || y >= box_y1 {
                        accum_interval(row_start, row_start + row_in, &mut totals);
                    } else {
                        if box_x0 > 0 {
                            accum_interval(row_start, row_start + box_x0, &mut totals);
                        }
                        if box_x1 < row_in {
                            accum_interval(row_start + box_x1, row_start + row_in, &mut totals);
                        }
                    }
                }
                totals
            };

            let workers = threads.min(h_in.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_in)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_in, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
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

            let accum_segment =
                |k_start: usize, j_start: usize, len: usize, totals: &mut [E; 3]| {
                    let mut off = 0usize;
                    while off < len {
                        let k_seg = k_start + off;
                        let hi = k_seg >> lo_w;
                        let lo_start = k_seg & mask_w;
                        let seg_len = (len - off).min(block_w - lo_start);
                        let j_seg = j_start + off;
                        let j_end = j_seg + seg_len;

                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;

                        let mut cur_j = j_seg;
                        let mut cur_lo = lo_start;

                        if (cur_j & 1) == 1 && cur_j < j_end {
                            let g0 = byte_at(g_bytes, cur_j - 1);
                            let g1 = byte_at(g_bytes, cur_j);
                            let q1 = eq_lo[cur_lo];
                            acc1.mac_u8(q1, g1);
                            acc_s.mac_pair_sum_u8(E::ZERO, q1, g0, g1);
                            cur_j += 1;
                            cur_lo += 1;
                        }

                        let pair_end = j_end & !1usize;
                        if pair_end <= g_bytes.len() {
                            if cur_j < pair_end {
                                let n2 = pair_end - cur_j;
                                let [p0, p1, ps] =
                                    E::dot_u8_pairs(&eq_lo[cur_lo..cur_lo + n2], &g_bytes[cur_j..pair_end]);
                                acc0.add_ext(p0);
                                acc1.add_ext(p1);
                                acc_s.add_ext(ps);
                                cur_j = pair_end;
                                cur_lo += n2;
                            }
                        } else {
                            while cur_j < pair_end {
                                let g0 = byte_at(g_bytes, cur_j);
                                let g1 = byte_at(g_bytes, cur_j + 1);
                                let q0 = eq_lo[cur_lo];
                                let q1 = eq_lo[cur_lo + 1];
                                acc0.mac_u8(q0, g0);
                                acc1.mac_u8(q1, g1);
                                acc_s.mac_pair_sum_u8(q0, q1, g0, g1);
                                cur_j += 2;
                                cur_lo += 2;
                            }
                        }

                        if cur_j < j_end {
                            let g0 = byte_at(g_bytes, cur_j);
                            let g1 = byte_at(g_bytes, cur_j + 1);
                            let q0 = eq_lo[cur_lo];
                            acc0.mac_u8(q0, g0);
                            acc_s.mac_pair_sum_u8(q0, E::ZERO, g0, g1);
                        }

                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], totals);
                        off += seg_len;
                    }
                };

            let eval_rows = |dy_lo: usize, dy_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for dy in dy_lo..dy_hi {
                    let k_row = dy * row_out;
                    let j_row = ((crop_y0 + dy) * w_in + crop_x0) * channels;
                    if dy < by0 || dy >= by1 {
                        accum_segment(k_row, j_row, row_out, &mut totals);
                    } else {
                        if bx0 > 0 {
                            accum_segment(k_row, j_row, bx0, &mut totals);
                        }
                        if bx1 < row_out {
                            accum_segment(k_row + bx1, j_row + bx1, row_out - bx1, &mut totals);
                        }
                    }
                }
                totals
            };

            let workers = threads.min(ch.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, ch)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, ch, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::Tone { .. } => unreachable!("tone SC1 is dispatched before the structured rounds"),
        EditDesc::Downscale2x { w_in, h_in, channels } => {
            let w_out = w_in / 2;
            let h_out = h_in / 2;
            let row_out = w_out * channels;
            let row_in = w_in * channels;
            let column_sums = sc1_downscale_fast_enabled()
                && 2 * w_out == w_in
                && 2 * h_out == h_in
                && row_in % 2 == 0
                && g_bytes.len() >= h_in * row_in;
            let eval_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                if column_sums {
                    let mut col = vec![0u16; row_in];
                    let mut pair = if channels == 3 {
                        vec![0u16; row_in / 2]
                    } else {
                        Vec::new()
                    };
                    let mut even = vec![0u16; block_w];
                    let mut odd = vec![0u16; block_w];
                    let mut both = vec![0u16; block_w];
                    for yo in yo_lo..yo_hi {
                        let k_row = yo * row_out;
                        let rows = &g_bytes[(2 * yo) * row_in..(2 * yo + 2) * row_in];
                        let (a, b) = rows.split_at(row_in);
                        for x in 0..row_in {
                            col[x] = a[x] as u16 + b[x] as u16;
                        }
                        if channels == 3 {
                            for (q, ch) in pair.iter_mut().zip(col.as_chunks::<2>().0) {
                                *q = ch[0] + ch[1];
                            }
                        }
                        let mut off = 0usize;
                        while off < row_out {
                            let k0 = k_row + off;
                            let hi = k0 >> lo_w;
                            let lo0 = k0 & mask_w;
                            let seg = (row_out - off).min(block_w - lo0);
                            let mut xo = off / channels;
                            let mut c = off - xo * channels;
                            if channels == 3 {
                                for t in 0..seg {
                                    let base = 6 * xo;
                                    let pbase = 3 * xo;
                                    match c {
                                        0 => {
                                            even[t] = col[base];
                                            odd[t] = col[base + 3];
                                            both[t] = pair[pbase] + pair[pbase + 1];
                                            c = 1;
                                        }
                                        1 => {
                                            even[t] = col[base + 4];
                                            odd[t] = col[base + 1];
                                            both[t] = pair[pbase] + pair[pbase + 2];
                                            c = 2;
                                        }
                                        _ => {
                                            even[t] = col[base + 2];
                                            odd[t] = col[base + 5];
                                            both[t] = pair[pbase + 1] + pair[pbase + 2];
                                            c = 0;
                                            xo += 1;
                                        }
                                    }
                                }
                            } else {
                                for t in 0..seg {
                                    let x0 = (2 * xo) * channels + c;
                                    let x1 = x0 + channels;
                                    let v0 = col[x0];
                                    let v1 = col[x1];
                                    let o0 = (x0 & 1) as u16;
                                    let o1 = (x1 & 1) as u16;
                                    even[t] = v0 * (1 - o0) + v1 * (1 - o1);
                                    odd[t] = v0 * o0 + v1 * o1;
                                    both[t] = v0 + col[x0 ^ 1] + v1 + col[x1 ^ 1];
                                    c += 1;
                                    if c == channels {
                                        c = 0;
                                        xo += 1;
                                    }
                                }
                            }
                            let q = &eq_lo[lo0..lo0 + seg];
                            let [s0, s1, ss] =
                                E::dot_u16x3(q, &even[..seg], &odd[..seg], &both[..seg]);
                            finish_vals(s0, s1, ss, eq_hi[hi], &mut totals);
                            off += seg;
                        }
                    }
                    return totals;
                }
                for yo in yo_lo..yo_hi {
                    let k_row = yo * row_out;
                    let r0 = (2 * yo) * row_in;
                    let r1 = (2 * yo + 1) * row_in;
                    let mut off = 0usize;
                    while off < row_out {
                        let k0 = k_row + off;
                        let hi = k0 >> lo_w;
                        let lo0 = k0 & mask_w;
                        let seg = (row_out - off).min(block_w - lo0);
                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;
                        let mut xo = off / channels;
                        let mut c = off - xo * channels;
                        for t in 0..seg {
                            let x0 = (2 * xo) * channels + c;
                            let x1 = x0 + channels;
                            let js = [r0 + x0, r0 + x1, r1 + x0, r1 + x1];
                            let mut ak = 0u64;
                            let mut bk = 0u64;
                            let mut ck = 0u64;
                            for j in js {
                                let v = byte_at(g_bytes, j) as u64;
                                let vp = byte_at(g_bytes, j ^ 1) as u64;
                                if (j & 1) == 0 {
                                    ak += v;
                                } else {
                                    bk += v;
                                }
                                ck += v + vp;
                            }
                            let q = eq_lo[lo0 + t];
                            acc0.mac_small(q, ak);
                            acc1.mac_small(q, bk);
                            acc_s.mac_small(q, ck);
                            c += 1;
                            if c == channels {
                                c = 0;
                                xo += 1;
                            }
                        }
                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                        off += seg;
                    }
                }
                totals
            };
            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. }
            if geom::sc1_rot_r0_direct_enabled() =>
        {
            let gm = geom::RotGeom { w_in, channels, x0, y0, cw, ch, rot };
            geom::rot_direct_round(&gm, split, &split.lo, &[E::ONE], g_bytes, threads)
        }

        EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
            let (w_out, h_out) = match rot {
                90 | 270 => (ch, cw),
                180 => (cw, ch),
                _ => unreachable!("validated rot"),
            };
            let row_out = w_out * channels;
            let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for yp in yp_lo..yp_hi {
                    let k_row = yp * row_out;
                    let mut off = 0usize;
                    while off < row_out {
                        let k0 = k_row + off;
                        let hi = k0 >> lo_w;
                        let lo0 = k0 & mask_w;
                        let seg = (row_out - off).min(block_w - lo0);
                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;
                        let mut xp = off / channels;
                        let mut c = off - xp * channels;
                        for t in 0..seg {
                            let (cx, cy) = match rot {
                                90 => (yp, ch - 1 - xp),
                                180 => (cw - 1 - xp, ch - 1 - yp),
                                270 => (cw - 1 - yp, xp),
                                _ => unreachable!("validated rot"),
                            };
                            let j = ((y0 + cy) * w_in + (x0 + cx)) * channels + c;
                            let v = byte_at(g_bytes, j);
                            let vp = byte_at(g_bytes, j ^ 1);
                            let q = eq_lo[lo0 + t];
                            if (j & 1) == 0 {
                                acc0.mac_u8(q, v);
                            } else {
                                acc1.mac_u8(q, v);
                            }
                            acc_s.mac_small(q, v as u64 + vp as u64);
                            c += 1;
                            if c == channels {
                                c = 0;
                                xp += 1;
                            }
                        }
                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                        off += seg;
                    }
                }
                totals
            };
            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::Downscale { w_in, h_in, channels, factor } => {
            round0_downscale_window_ext(
                w_in, channels, 0, 0, w_in, h_in, factor, split, g_bytes, threads,
            )
        }

        EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
            round0_downscale_window_ext(
                w_in, channels, x0, y0, cw, ch, factor, split, g_bytes, threads,
            )
        }

        EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
            let eval_rows = |dy_lo: usize, dy_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for dy in dy_lo..dy_hi {
                    let k_row = dy * cw;
                    let j_row = ((y0 + dy) * w_in + x0) * 3;
                    let mut off = 0usize;
                    while off < cw {
                        let k0 = k_row + off;
                        let hi = k0 >> lo_w;
                        let lo0 = k0 & mask_w;
                        let seg = (cw - off).min(block_w - lo0);
                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;
                        for t in 0..seg {
                            let base = j_row + 3 * (off + t);
                            let r = byte_at(g_bytes, base) as u64;
                            let g = byte_at(g_bytes, base + 1) as u64;
                            let b = byte_at(g_bytes, base + 2) as u64;
                            let (ak, bk, ck) = if (base & 1) == 0 {
                                let s01 = r + g;
                                let s23 = b + byte_at(g_bytes, base + 3) as u64;
                                (30 * r + 11 * b, 59 * g, 89 * s01 + 11 * s23)
                            } else {
                                let sp = byte_at(g_bytes, base - 1) as u64 + r;
                                let s12 = g + b;
                                (59 * g, 30 * r + 11 * b, 30 * sp + 70 * s12)
                            };
                            let q = eq_lo[lo0 + t];
                            acc0.mac_small(q, ak);
                            acc1.mac_small(q, bk);
                            acc_s.mac_small(q, ck);
                        }
                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                        off += seg;
                    }
                }
                totals
            };
            let workers = threads.min(ch.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, ch)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, ch, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
            let w_out = cw - 2;
            let h_out = ch - 2;
            let row_out = w_out * channels;
            let row_in = w_in * channels;
            let x_off = x0 * channels;
            let c2 = 2 * channels;
            let eval_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for yo in yo_lo..yo_hi {
                    let k_row = yo * row_out;
                    let r0 = (y0 + yo) * row_in + x_off;
                    let r1 = r0 + row_in;
                    let r2 = r1 + row_in;
                    let mut off = 0usize;
                    while off < row_out {
                        let k0 = k_row + off;
                        let hi = k0 >> lo_w;
                        let lo0 = k0 & mask_w;
                        let seg = (row_out - off).min(block_w - lo0);
                        let mut acc0 = E::Acc::ZERO;
                        let mut acc1 = E::Acc::ZERO;
                        let mut acc_s = E::Acc::ZERO;
                        for t in 0..seg {
                            let xb = off + t;
                            let js = [
                                r0 + xb,
                                r0 + xb + channels,
                                r0 + xb + c2,
                                r1 + xb,
                                r1 + xb + channels,
                                r1 + xb + c2,
                                r2 + xb,
                                r2 + xb + channels,
                                r2 + xb + c2,
                            ];
                            let mut ak = 0u64;
                            let mut bk = 0u64;
                            let mut ck = 0u64;
                            for j in js {
                                let v = byte_at(g_bytes, j) as u64;
                                let vp = byte_at(g_bytes, j ^ 1) as u64;
                                if (j & 1) == 0 {
                                    ak += v;
                                } else {
                                    bk += v;
                                }
                                ck += v + vp;
                            }
                            let q = eq_lo[lo0 + t];
                            acc0.mac_small(q, ak);
                            acc1.mac_small(q, bk);
                            acc_s.mac_small(q, ck);
                        }
                        finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                        off += seg;
                    }
                }
                totals
            };
            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::CropResize { w_in, channels, x0, y0, cw, ch, w_out, h_out, .. } => {
            let dx = (w_out - 1) as u64;
            let dy = (h_out - 1) as u64;
            let row_out = w_out * channels;
            let row_in = w_in * channels;
            let use_acc = desc.divisor() < (1u64 << 40);
            let x_table: Vec<(usize, usize, u64, u64)> = (0..w_out)
                .map(|xp| {
                    let nx = (xp as u64) * ((cw - 1) as u64);
                    let sx0 = (nx / dx) as usize;
                    let ax = nx % dx;
                    let sx1 = (sx0 + 1).min(cw - 1);
                    ((x0 + sx0) * channels, (x0 + sx1) * channels, dx - ax, ax)
                })
                .collect();
            let x_ref = &x_table;

            let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                let mut totals = [E::ZERO; 3];
                for yp in yp_lo..yp_hi {
                    let ny = (yp as u64) * ((ch - 1) as u64);
                    let sy0 = (ny / dy) as usize;
                    let ay = ny % dy;
                    let sy1 = (sy0 + 1).min(ch - 1);
                    let wy0 = dy - ay;
                    let wy1 = ay;
                    let r0 = (y0 + sy0) * row_in;
                    let r1 = (y0 + sy1) * row_in;

                    let mut k = yp * row_out;
                    let mut cur_hi = usize::MAX;
                    let mut acc0 = E::Acc::ZERO;
                    let mut acc1 = E::Acc::ZERO;
                    let mut acc_s = E::Acc::ZERO;
                    let mut f_acc0 = E::ZERO;
                    let mut f_acc1 = E::ZERO;
                    let mut f_acc_s = E::ZERO;

                    for &(x0c, x1c, wx0, wx1) in x_ref {
                        let ws = [wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1];
                        let bs = [r0 + x0c, r0 + x1c, r1 + x0c, r1 + x1c];
                        for c in 0..channels {
                            let hi = k >> lo_w;
                            if hi != cur_hi {
                                if cur_hi != usize::MAX {
                                    if use_acc {
                                        finish_seg(acc0, acc1, acc_s, eq_hi[cur_hi], &mut totals);
                                        acc0 = E::Acc::ZERO;
                                        acc1 = E::Acc::ZERO;
                                        acc_s = E::Acc::ZERO;
                                    } else {
                                        finish_vals(
                                            f_acc0,
                                            f_acc1,
                                            f_acc_s,
                                            eq_hi[cur_hi],
                                            &mut totals,
                                        );
                                        f_acc0 = E::ZERO;
                                        f_acc1 = E::ZERO;
                                        f_acc_s = E::ZERO;
                                    }
                                }
                                cur_hi = hi;
                            }
                            let mut ak = 0u128;
                            let mut bk = 0u128;
                            let mut ck = 0u128;
                            for idx in 0..4 {
                                let w = ws[idx];
                                if w != 0 {
                                    let j = bs[idx] + c;
                                    let v = byte_at(g_bytes, j) as u128;
                                    let vp = byte_at(g_bytes, j ^ 1) as u128;
                                    let wu = w as u128;
                                    if (j & 1) == 0 {
                                        ak += wu * v;
                                    } else {
                                        bk += wu * v;
                                    }
                                    ck += wu * (v + vp);
                                }
                            }
                            let q = eq_lo[k & mask_w];
                            if use_acc {
                                acc0.mac_small(q, ak as u64);
                                acc1.mac_small(q, bk as u64);
                                acc_s.mac_small(q, ck as u64);
                            } else {
                                f_acc0 = f_acc0
                                    .add(q.mul_f(F::from_u64((ak % P as u128) as u64)));
                                f_acc1 = f_acc1
                                    .add(q.mul_f(F::from_u64((bk % P as u128) as u64)));
                                f_acc_s = f_acc_s
                                    .add(q.mul_f(F::from_u64((ck % P as u128) as u64)));
                            }
                            k += 1;
                        }
                    }
                    if cur_hi != usize::MAX {
                        if use_acc {
                            finish_seg(acc0, acc1, acc_s, eq_hi[cur_hi], &mut totals);
                        } else {
                            finish_vals(f_acc0, f_acc1, f_acc_s, eq_hi[cur_hi], &mut totals);
                        }
                    }
                }
                totals
            };

            let workers = threads.min(h_out.max(1));
            if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
                eval_rows(0, h_out)
            } else {
                let mut acc = [E::ZERO; 3];
                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                    acc[0] = acc[0].add(p[0]);
                    acc[1] = acc[1].add(p[1]);
                    acc[2] = acc[2].add(p[2]);
                }
                acc
            }
        }

        EditDesc::Crop { .. } => unreachable!("crop uses prove_selection_u8_single_ext"),
    }
}

/// Build the 3-phase pre-convolved `eq_w_lo` tables for `Grayscale` in streaming round `b >= 1`.
fn build_grayscale_conv_lo_ext<E: ExtField>(
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
) -> ([Vec<E>; 3], [usize; 3]) {
    const W: [u64; 3] = [30, 59, 11];
    let span = eq_r.len();
    let mut k_spans = [0usize; 3];
    let mut convs = [Vec::new(), Vec::new(), Vec::new()];
    for phase in 0..3 {
        let ks = (phase + span).div_ceil(3);
        k_spans[phase] = ks;
        if split.lo.len() < ks {
            continue;
        }
        let mut pw = vec![E::ZERO; ks];
        for s in 0..span {
            let dk = (phase + s) / 3;
            let c = (phase + s) % 3;
            pw[dk] = pw[dk].add(eq_r[s].mul_f(F(W[c])));
        }
        let out_len = split.lo.len() - ks + 1;
        let mut tab = Vec::with_capacity(out_len);
        for lo in 0..out_len {
            let mut acc = E::ZERO;
            for dk in 0..ks {
                acc = acc.add(pw[dk].mul(split.lo[lo + dk]));
            }
            tab.push(acc);
        }
        convs[phase] = tab;
    }
    (convs, k_spans)
}

#[inline]
fn eval_grayscale_half_block_ext<E: ExtField>(
    n_v: usize,
    split: &SplitEqTableExt<E>,
    convs: &[Vec<E>; 3],
    k_spans: &[usize; 3],
    eq_r: &[E],
    j_base: usize,
) -> E {
    const W: [u64; 3] = [30, 59, 11];
    if j_base >= n_v {
        return E::ZERO;
    }
    let span = eq_r.len();
    if j_base + span <= n_v {
        let k0 = j_base / 3;
        let phase = j_base - 3 * k0;
        let ks = k_spans[phase];
        let conv = &convs[phase];
        if !conv.is_empty() && (k0 >> split.lo_bits) == ((k0 + ks - 1) >> split.lo_bits) {
            return split.hi[k0 >> split.lo_bits].mul(conv[k0 & split.mask]);
        }
    }
    let avail = (n_v - j_base).min(span);
    let mut acc = E::ZERO;
    for s in 0..avail {
        let j = j_base + s;
        let k = j / 3;
        let c = j - 3 * k;
        acc = acc.add(eq_r[s].mul_f(F(W[c])).mul(split.eval(k)));
    }
    acc
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_blur_half_block_at_ext<E: ExtField>(
    w_in: usize,
    h_in: usize,
    channels: usize,
    split: &SplitEqTableExt<E>,
    blur_conv_lo: &[E],
    eq_r: &[E],
    j_base: usize,
    y: usize,
    x_byte: usize,
) -> E {
    let row_in = w_in * channels;
    let n_v = h_in * row_in;
    if j_base >= n_v {
        return E::ZERO;
    }
    let w_out = w_in - 2;
    let h_out = h_in - 2;
    let row_out = w_out * channels;
    let c2 = 2 * channels;
    let span = eq_r.len();

    if !blur_conv_lo.is_empty() && y >= 2 && y < h_out && x_byte >= c2 && x_byte + span <= row_out {
        let mut acc = E::ZERO;
        let lo_bits = split.lo_bits;
        let mask = split.mask;
        let base_off = x_byte - c2;
        for yo in (y - 2)..=y {
            let k0 = yo * row_out + base_off;
            let k_last = k0 + span - 1 + c2;
            if (k0 >> lo_bits) == (k_last >> lo_bits) {
                acc = acc.add(split.hi[k0 >> lo_bits].mul(blur_conv_lo[k0 & mask]));
            } else {
                for s in 0..span {
                    let ks = k0 + s;
                    let sum3 =
                        split.eval(ks).add(split.eval(ks + channels)).add(split.eval(ks + c2));
                    acc = acc.add(eq_r[s].mul(sum3));
                }
            }
        }
        return acc;
    }

    let avail = (n_v - j_base).min(span);
    let mut acc = E::ZERO;
    let mut yy = y;
    let mut xb = x_byte;
    for s in 0..avail {
        let xx = xb / channels;
        let cc = xb - xx * channels;
        let yo_lo = yy.saturating_sub(2);
        let yo_hi = yy.min(h_out - 1);
        let xo_lo = xx.saturating_sub(2);
        let xo_hi = xx.min(w_out - 1);
        let mut q = E::ZERO;
        for yo in yo_lo..=yo_hi {
            let kr = yo * row_out;
            for xo in xo_lo..=xo_hi {
                q = q.add(split.eval(kr + xo * channels + cc));
            }
        }
        acc = acc.add(eq_r[s].mul(q));
        xb += 1;
        if xb == row_in {
            xb = 0;
            yy += 1;
        }
    }
    acc
}

/// Box-blur half-block evaluator with `split.hi` factoring across both `split.hi`-boundary
/// straddlers and horizontal/vertical edge half-blocks (identical canonical value to
/// [`eval_blur_half_block_at_ext`], avoiding redundant per-tap `split.eval` multiplications).
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_blur_half_block_at_ext_fast<E: ExtField>(
    w_in: usize,
    h_in: usize,
    channels: usize,
    split: &SplitEqTableExt<E>,
    blur_conv_lo: &[E],
    eq_r: &[E],
    j_base: usize,
    y: usize,
    x_byte: usize,
) -> E {
    let row_in = w_in * channels;
    let n_v = h_in * row_in;
    if j_base >= n_v {
        return E::ZERO;
    }
    let w_out = w_in - 2;
    let h_out = h_in - 2;
    let row_out = w_out * channels;
    let c2 = 2 * channels;
    let span = eq_r.len();
    let lo_bits = split.lo_bits;
    let mask = split.mask;

    if !blur_conv_lo.is_empty() && y < h_in && x_byte >= c2 && x_byte + span <= row_out {
        let mut acc = E::ZERO;
        let yo_lo = y.saturating_sub(2);
        let yo_hi = y.min(h_out - 1);
        let base_off = x_byte - c2;
        for yo in yo_lo..=yo_hi {
            let k0 = yo * row_out + base_off;
            let k_last = k0 + span - 1 + c2;
            let hi0 = k0 >> lo_bits;
            let hi_last = k_last >> lo_bits;
            if hi0 == hi_last {
                acc = acc.add(split.hi[hi0].mul(blur_conv_lo[k0 & mask]));
            } else if hi_last == hi0 + 1 {
                let mut acc0 = E::ProdAcc::default();
                let mut acc1 = E::ProdAcc::default();
                for s in 0..span {
                    let ks = k0 + s;
                    let e = eq_r[s];
                    let h_a = ks >> lo_bits;
                    let h_c = (ks + c2) >> lo_bits;
                    if h_c == hi0 {
                        let lo = ks & mask;
                        let sum_lo =
                            split.lo[lo].add(split.lo[lo + channels]).add(split.lo[lo + c2]);
                        acc0.mac(e, sum_lo);
                    } else if h_a == hi_last {
                        let lo = ks & mask;
                        let sum_lo =
                            split.lo[lo].add(split.lo[lo + channels]).add(split.lo[lo + c2]);
                        acc1.mac(e, sum_lo);
                    } else {
                        let mut lo0 = E::ZERO;
                        let mut lo1 = E::ZERO;
                        for idx in [ks, ks + channels, ks + c2] {
                            if (idx >> lo_bits) == hi0 {
                                lo0 = lo0.add(split.lo[idx & mask]);
                            } else {
                                lo1 = lo1.add(split.lo[idx & mask]);
                            }
                        }
                        acc0.mac(e, lo0);
                        acc1.mac(e, lo1);
                    }
                }
                acc = acc
                    .add(split.hi[hi0].mul(acc0.reduce()))
                    .add(split.hi[hi_last].mul(acc1.reduce()));
            } else {
                for s in 0..span {
                    let ks = k0 + s;
                    let sum3 =
                        split.eval(ks).add(split.eval(ks + channels)).add(split.eval(ks + c2));
                    acc = acc.add(eq_r[s].mul(sum3));
                }
            }
        }
        return acc;
    }

    let avail = (n_v - j_base).min(span);
    let mut acc = E::ZERO;
    let mut hi_keys = [usize::MAX; 8];
    let mut hi_accs = [E::ProdAcc::default(); 8];
    let mut n_hi = 0usize;
    let mut yy = y;
    let mut xb = x_byte;
    for s in 0..avail {
        let e = eq_r[s];
        let xx = xb / channels;
        let cc = xb - xx * channels;
        let yo_lo = yy.saturating_sub(2);
        let yo_hi = yy.min(h_out - 1);
        let xo_lo = xx.saturating_sub(2);
        let xo_hi = xx.min(w_out - 1);
        for yo in yo_lo..=yo_hi {
            let kr = yo * row_out;
            let k_first = kr + xo_lo * channels + cc;
            let k_last = kr + xo_hi * channels + cc;
            let hi = k_first >> lo_bits;
            if hi == (k_last >> lo_bits) {
                let mut lo_sum = E::ZERO;
                for xo in xo_lo..=xo_hi {
                    lo_sum = lo_sum.add(split.lo[(kr + xo * channels + cc) & mask]);
                }
                let mut found = None;
                for (i, &hk) in hi_keys[..n_hi].iter().enumerate() {
                    if hk == hi {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(idx) = found {
                    hi_accs[idx].mac(e, lo_sum);
                } else if n_hi < hi_keys.len() {
                    hi_keys[n_hi] = hi;
                    hi_accs[n_hi].mac(e, lo_sum);
                    n_hi += 1;
                } else {
                    acc = acc.add(e.mul(split.hi[hi].mul(lo_sum)));
                }
            } else {
                let mut q = E::ZERO;
                for xo in xo_lo..=xo_hi {
                    q = q.add(split.eval(kr + xo * channels + cc));
                }
                acc = acc.add(e.mul(q));
            }
        }
        xb += 1;
        if xb == row_in {
            xb = 0;
            yy += 1;
        }
    }
    for i in 0..n_hi {
        acc = acc.add(split.hi[hi_keys[i]].mul(hi_accs[i].reduce()));
    }
    acc
}

/// Build the `2 * channels`-phase pre-convolved `eq_w_lo` tables for `Downscale2x` in streaming
/// round `b >= 1`.
///
/// For an input half-block starting inside a row at byte offset `xb = q * (2 * channels) + phase`
/// (with `phase in 0..2*channels` and `xb + span <= row_in`), byte `xb + s` maps to output index
/// `k_row + q * channels + dk(phase, s)` where `dq = (phase + s) / (2 * channels)`,
/// `rem = (phase + s) % (2 * channels)`, and `dk = dq * channels + (rem % channels)`.
fn build_downscale2x_conv_lo_ext<E: ExtField>(
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
    channels: usize,
    threads: usize,
) -> (Vec<Vec<E>>, Vec<usize>) {
    let period = 2 * channels;
    let span = eq_r.len();
    let build_phase = |phase: usize| -> (Vec<E>, usize) {
        let mut max_dk = 0usize;
        for s in 0..span {
            let u = phase + s;
            let dq = u / period;
            let rem = u - dq * period;
            let c = if rem < channels { rem } else { rem - channels };
            let dk = dq * channels + c;
            if dk > max_dk {
                max_dk = dk;
            }
        }
        let ks = max_dk + 1;
        if split.lo.len() < ks {
            return (Vec::new(), ks);
        }
        let mut pw = vec![E::ZERO; ks];
        for (s, &er) in eq_r.iter().enumerate() {
            let u = phase + s;
            let dq = u / period;
            let rem = u - dq * period;
            let c = if rem < channels { rem } else { rem - channels };
            let dk = dq * channels + c;
            pw[dk] = pw[dk].add(er);
        }
        let nz: Vec<(usize, E)> = pw
            .into_iter()
            .enumerate()
            .filter(|&(_, w)| !w.is_zero())
            .collect();
        let out_len = split.lo.len() - ks + 1;
        let mut tab = Vec::with_capacity(out_len);
        for lo in 0..out_len {
            let mut acc = E::ZERO;
            for &(dk, w) in &nz {
                acc = acc.add(w.mul(split.lo[lo + dk]));
            }
            tab.push(acc);
        }
        (tab, ks)
    };
    let pairs: Vec<(Vec<E>, usize)> = if threads > 1 && period > 1 && split.lo.len() * span >= 4096
    {
        crate::pool::par_map_range(threads.min(period), period, |lo, hi| {
            (lo..hi).map(build_phase).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        (0..period).map(build_phase).collect()
    };
    let mut convs = Vec::with_capacity(period);
    let mut k_spans = Vec::with_capacity(period);
    for (tab, ks) in pairs {
        convs.push(tab);
        k_spans.push(ks);
    }
    (convs, k_spans)
}

/// Per-residue weight tables `(w0, w2)` for `Downscale2x` streaming rounds.
///
/// Within one high-table group of `group = mask + 1` low-table entries, every output block
/// `lo_block = (k_row + q * channels) & mask` has the same residue `r_row = lo_block % channels`.
/// Indexing by `pos = ((lo_block - r_row) / channels) * (2 * channels) + phase` gives a bijection
/// that advances by `+1` per input byte, so consecutive interior pair-blocks become single
/// `dot_u8x2_pair_blocks` / `dot_u8_pair_blocks` runs.
fn build_downscale2x_pair_tables<E: ExtField>(
    convs: &[Vec<E>],
    eq_r: &[E],
    group: usize,
    channels: usize,
    threads: usize,
) -> (Vec<Vec<E>>, Vec<Vec<E>>) {
    let period = 2 * channels;
    let span = eq_r.len();
    let build_res = |r_row: usize| -> (Vec<E>, Vec<E>) {
        if group <= r_row {
            return (Vec::new(), Vec::new());
        }
        let u_max = (group - 1 - r_row) / channels + 1;
        let positions = u_max * period;
        let f_at = |pos: usize| -> Option<E> {
            let u = pos / period;
            let phase = pos - u * period;
            let lo = u * channels + r_row;
            convs[phase].get(lo).copied()
        };
        let mut w0 = Vec::with_capacity(positions * span);
        let mut w2 = Vec::with_capacity(positions * span);
        for pos in 0..positions {
            let f0 = f_at(pos);
            let f2 = match (f0, f_at(pos + span)) {
                (Some(a), Some(c)) => c.add(c).sub(a),
                _ => E::ZERO,
            };
            let f0 = f0.unwrap_or(E::ZERO);
            for &e in eq_r {
                w0.push(f0.mul(e));
                w2.push(f2.mul(e));
            }
        }
        (w0, w2)
    };
    let pairs: Vec<(Vec<E>, Vec<E>)> = if threads > 1 && channels > 1 && group * span >= 4096 {
        crate::pool::par_map_range(threads.min(channels), channels, |lo, hi| {
            (lo..hi).map(build_res).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        (0..channels).map(build_res).collect()
    };
    let mut w0s = Vec::with_capacity(channels);
    let mut w2s = Vec::with_capacity(channels);
    for (a, b) in pairs {
        w0s.push(a);
        w2s.push(b);
    }
    (w0s, w2s)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_downscale2x_half_block_at_ext<E: ExtField>(
    w_in: usize,
    h_in: usize,
    channels: usize,
    split: &SplitEqTableExt<E>,
    convs: &[Vec<E>],
    k_spans: &[usize],
    eq_r: &[E],
    j_base: usize,
    y: usize,
    x_byte: usize,
) -> E {
    let row_in = w_in * channels;
    let n_v = h_in * row_in;
    if j_base >= n_v {
        return E::ZERO;
    }
    let w_out = w_in / 2;
    let h_out = h_in / 2;
    let row_out = w_out * channels;
    let span = eq_r.len();
    if !convs.is_empty() && 2 * w_out == w_in && y < 2 * h_out && x_byte + span <= row_in {
        let period = 2 * channels;
        let q0 = x_byte / period;
        let phase = x_byte - q0 * period;
        let ks = k_spans[phase];
        let conv = &convs[phase];
        let k0 = (y >> 1) * row_out + q0 * channels;
        if !conv.is_empty() && (k0 >> split.lo_bits) == ((k0 + ks - 1) >> split.lo_bits) {
            return split.hi[k0 >> split.lo_bits].mul(conv[k0 & split.mask]);
        }
    }
    let avail = (n_v - j_base).min(span);
    let mut acc = E::ZERO;
    let mut yy = y;
    let mut xb = x_byte;
    for &er in &eq_r[..avail] {
        let xx = xb / channels;
        let cc = xb - xx * channels;
        let k = (yy >> 1) * row_out + (xx >> 1) * channels + cc;
        acc = acc.add(er.mul(split.eval(k)));
        xb += 1;
        if xb == row_in {
            xb = 0;
            yy += 1;
        }
    }
    acc
}

fn eval_crop_rotate_half_block_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    rot: u16,
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
    y_start: usize,
    xb_start: usize,
) -> E {
    let row_in = w_in * channels;
    let x0_b = x0 * channels;
    let x1_b = (x0 + cw) * channels;
    let y1 = y0 + ch;
    let mut rem = eq_r.len();
    let mut s = 0usize;
    let mut y = y_start;
    let mut xb = xb_start;
    let mut acc = E::ZERO;

    while rem > 0 && y < y1 {
        if y < y0 {
            let skip = (y0 - y) * row_in - xb;
            if skip >= rem {
                break;
            }
            s += skip;
            rem -= skip;
            y = y0;
            xb = 0;
        }
        let row_rem = (row_in - xb).min(rem);
        let lo = xb.max(x0_b);
        let hi = (xb + row_rem).min(x1_b);
        if lo < hi {
            let cy = y - y0;
            let rel0 = lo - x0_b;
            let mut cx = rel0 / channels;
            let mut c = rel0 - cx * channels;
            for &er in &eq_r[s + (lo - xb)..s + (hi - xb)] {
                let k = match rot {
                    90 => (cx * ch + (ch - 1 - cy)) * channels + c,
                    180 => ((ch - 1 - cy) * cw + (cw - 1 - cx)) * channels + c,
                    270 => ((cw - 1 - cx) * ch + cy) * channels + c,
                    _ => unreachable!("validated rot"),
                };
                acc = acc.add(er.mul(split.eval(k)));
                c += 1;
                if c == channels {
                    c = 0;
                    cx += 1;
                }
            }
        }
        s += row_rem;
        rem -= row_rem;
        xb += row_rem;
        if xb == row_in {
            xb = 0;
            y += 1;
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn round0_downscale_window_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    split: &SplitEqTableExt<E>,
    g_bytes: &[u8],
    threads: usize,
) -> [E; 3] {
    let lo_w = split.lo_bits;
    let block_w = 1usize << lo_w;
    let mask_w = split.mask;
    let eq_lo = &split.lo;
    let eq_hi = &split.hi;
    let w_out = cw / factor;
    let h_out = ch / factor;
    let row_out = w_out * channels;
    let row_in = w_in * channels;
    let m_w = h_out * row_out;

    let finish_seg = |acc0: E::Acc, acc1: E::Acc, acc_s: E::Acc, h: E, totals: &mut [E; 3]| {
        let s0 = acc0.reduce();
        let s1 = acc1.reduce();
        let ss = acc_s.reduce();
        let three_s0 = s0.add(s0).add(s0);
        let two_s1 = s1.add(s1);
        let six_s1 = two_s1.add(two_s1).add(two_s1);
        let two_ss = ss.add(ss);
        let s2 = three_s0.add(six_s1).sub(two_ss);
        totals[0] = totals[0].add(h.mul(s0));
        totals[1] = totals[1].add(h.mul(s1));
        totals[2] = totals[2].add(h.mul(s2));
    };

    let eval_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
        let mut totals = [E::ZERO; 3];
        for yo in yo_lo..yo_hi {
            let k_row = yo * row_out;
            let iy0 = y0 + yo * factor;
            let mut off = 0usize;
            while off < row_out {
                let k0 = k_row + off;
                let hi = k0 >> lo_w;
                let lo0 = k0 & mask_w;
                let seg = (row_out - off).min(block_w - lo0);
                let mut acc0 = E::Acc::ZERO;
                let mut acc1 = E::Acc::ZERO;
                let mut acc_s = E::Acc::ZERO;
                let mut xo = off / channels;
                let mut c = off - xo * channels;
                for t in 0..seg {
                    let ix0 = x0 + xo * factor;
                    let mut ak = 0u64;
                    let mut bk = 0u64;
                    let mut ck = 0u64;
                    for dy in 0..factor {
                        let r_base = (iy0 + dy) * row_in;
                        for dx in 0..factor {
                            let j = r_base + (ix0 + dx) * channels + c;
                            let v = byte_at(g_bytes, j) as u64;
                            let vp = byte_at(g_bytes, j ^ 1) as u64;
                            if (j & 1) == 0 {
                                ak += v;
                            } else {
                                bk += v;
                            }
                            ck += v + vp;
                        }
                    }
                    let q = eq_lo[lo0 + t];
                    acc0.mac_small(q, ak);
                    acc1.mac_small(q, bk);
                    acc_s.mac_small(q, ck);
                    c += 1;
                    if c == channels {
                        c = 0;
                        xo += 1;
                    }
                }
                finish_seg(acc0, acc1, acc_s, eq_hi[hi], &mut totals);
                off += seg;
            }
        }
        totals
    };

    let workers = threads.min(h_out.max(1));
    if workers <= 1 || m_w < PAR_THRESHOLD * 2 {
        eval_rows(0, h_out)
    } else {
        let mut acc = [E::ZERO; 3];
        for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
            acc[0] = acc[0].add(p[0]);
            acc[1] = acc[1].add(p[1]);
            acc[2] = acc[2].add(p[2]);
        }
        acc
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_downscale_window_half_block_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    factor: usize,
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
    y_start: usize,
    xb_start: usize,
) -> E {
    let factor_shift = factor.trailing_zeros() as usize;
    let w_out = cw >> factor_shift;
    let row_out = w_out * channels;
    let row_in = w_in * channels;
    let x0_b = x0 * channels;
    let x1_b = (x0 + cw) * channels;
    let y1 = y0 + ch;
    let mut rem = eq_r.len();
    let mut s = 0usize;
    let mut y = y_start;
    let mut xb = xb_start;
    let mut acc = E::ZERO;

    while rem > 0 && y < y1 {
        if y < y0 {
            let skip = (y0 - y) * row_in - xb;
            if skip >= rem {
                break;
            }
            s += skip;
            rem -= skip;
            y = y0;
            xb = 0;
        }
        let row_rem = (row_in - xb).min(rem);
        let lo = xb.max(x0_b);
        let hi = (xb + row_rem).min(x1_b);
        if lo < hi {
            let yo = (y - y0) >> factor_shift;
            let k_row = yo * row_out;
            let rel0 = lo - x0_b;
            let mut cx = rel0 / channels;
            let mut c = rel0 - cx * channels;
            for &er in &eq_r[s + (lo - xb)..s + (hi - xb)] {
                let k = k_row + (cx >> factor_shift) * channels + c;
                acc = acc.add(er.mul(split.eval(k)));
                c += 1;
                if c == channels {
                    c = 0;
                    cx += 1;
                }
            }
        }
        s += row_rem;
        rem -= row_rem;
        xb += row_rem;
        if xb == row_in {
            xb = 0;
            y += 1;
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn run_streaming_pair_round_ext<E: ExtField, F: Fn(usize, usize) -> E + Sync>(
    active_pairs: usize,
    span: usize,
    pair_shift: usize,
    row_in: usize,
    g_bytes: &[u8],
    eq_r: &[E],
    threads: usize,
    is_switch: bool,
    fa_cur: &mut [E],
    fa_1: &mut [E],
    eval_half: F,
) -> [E; 3] {
    let eval_pairs = |p_lo: usize,
                      p_hi: usize,
                      mut out0: Option<&mut [E]>,
                      mut out1: Option<&mut [E]>|
     -> [E; 3] {
        let mut totals = [E::ZERO; 3];
        if p_lo >= p_hi {
            return totals;
        }
        let mut j_cur = p_lo << pair_shift;
        let mut y_cur = j_cur / row_in;
        let mut xb_cur = j_cur - y_cur * row_in;
        for p in p_lo..p_hi {
            let p_base = j_cur;
            let f0 = eval_half(y_cur, xb_cur);
            j_cur += span;
            xb_cur += span;
            while xb_cur >= row_in {
                xb_cur -= row_in;
                y_cur += 1;
            }
            let mid = j_cur;
            let f1 = eval_half(y_cur, xb_cur);
            j_cur += span;
            xb_cur += span;
            while xb_cur >= row_in {
                xb_cur -= row_in;
                y_cur += 1;
            }
            if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                s0[p - p_lo] = f0;
                s1[p - p_lo] = f1;
            }
            if !(f0.is_zero() && f1.is_zero()) {
                let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
                let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_r);
                let f2 = f1.add(f1).sub(f0);
                let g2 = g1.add(g1).sub(g0);
                totals[0] = totals[0].add(f0.mul(g0));
                totals[1] = totals[1].add(f1.mul(g1));
                totals[2] = totals[2].add(f2.mul(g2));
            }
        }
        totals
    };

    let workers = threads.min(active_pairs.max(1));
    if !is_switch {
        if workers <= 1 || active_pairs < 1024 {
            eval_pairs(0, active_pairs, None, None)
        } else {
            let mut acc = [E::ZERO; 3];
            for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                eval_pairs(lo, hi, None, None)
            }) {
                acc[0] = acc[0].add(p[0]);
                acc[1] = acc[1].add(p[1]);
                acc[2] = acc[2].add(p[2]);
            }
            acc
        }
    } else if workers <= 1 || active_pairs < 256 {
        eval_pairs(
            0,
            active_pairs,
            Some(&mut fa_cur[..active_pairs]),
            Some(&mut fa_1[..active_pairs]),
        )
    } else {
        let chunk = crate::pool::split_len(active_pairs, workers);
        let mut acc = [E::ZERO; 3];
        let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
            .chunks_mut(chunk)
            .zip(fa_1[..active_pairs].chunks_mut(chunk))
            .collect();
        for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
            let lo = w * chunk;
            let hi = lo + s0.len();
            eval_pairs(lo, hi, Some(s0), Some(s1))
        }) {
            acc[0] = acc[0].add(p[0]);
            acc[1] = acc[1].add(p[1]);
            acc[2] = acc[2].add(p[2]);
        }
        acc
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_crop_grayscale_half_block_ext<E: ExtField>(
    w_in: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
    y_start: usize,
    xb_start: usize,
) -> E {
    const W: [F; 3] = [F(30), F(59), F(11)];
    let row_in = w_in * 3;
    let x0_b = x0 * 3;
    let x1_b = (x0 + cw) * 3;
    let y1 = y0 + ch;
    let mut rem = eq_r.len();
    let mut s = 0usize;
    let mut y = y_start;
    let mut xb = xb_start;
    let mut acc = E::ZERO;

    while rem > 0 && y < y1 {
        if y < y0 {
            let skip = (y0 - y) * row_in - xb;
            if skip >= rem {
                break;
            }
            s += skip;
            rem -= skip;
            y = y0;
            xb = 0;
        }
        let row_rem = (row_in - xb).min(rem);
        let lo = xb.max(x0_b);
        let hi = (xb + row_rem).min(x1_b);
        if lo < hi {
            let k_row = (y - y0) * cw;
            let rel0 = lo - x0_b;
            let mut cx = rel0 / 3;
            let mut c = rel0 - cx * 3;
            let mut pos = lo;
            let mut idx_r = s + (lo - xb);
            while pos < hi {
                if c == 0 && pos + 3 <= hi {
                    let ew = split.eval(k_row + cx);
                    let wsum = eq_r[idx_r]
                        .mul_f(W[0])
                        .add(eq_r[idx_r + 1].mul_f(W[1]))
                        .add(eq_r[idx_r + 2].mul_f(W[2]));
                    acc = acc.add(ew.mul(wsum));
                    pos += 3;
                    idx_r += 3;
                    cx += 1;
                } else {
                    acc = acc.add(eq_r[idx_r].mul(split.eval(k_row + cx)).mul_f(W[c]));
                    pos += 1;
                    idx_r += 1;
                    c += 1;
                    if c == 3 {
                        c = 0;
                        cx += 1;
                    }
                }
            }
        }
        s += row_rem;
        rem -= row_rem;
        xb += row_rem;
        if xb == row_in {
            xb = 0;
            y += 1;
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn eval_crop_box_blur_half_block_ext<E: ExtField>(
    w_in: usize,
    channels: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    split: &SplitEqTableExt<E>,
    eq_r: &[E],
    y_start: usize,
    xb_start: usize,
) -> E {
    let w_out = cw - 2;
    let h_out = ch - 2;
    let row_out = w_out * channels;
    let row_in = w_in * channels;
    let x0_b = x0 * channels;
    let x1_b = (x0 + cw) * channels;
    let y1 = y0 + ch;
    let mut rem = eq_r.len();
    let mut s = 0usize;
    let mut y = y_start;
    let mut xb = xb_start;
    let mut acc = E::ZERO;

    while rem > 0 && y < y1 {
        if y < y0 {
            let skip = (y0 - y) * row_in - xb;
            if skip >= rem {
                break;
            }
            s += skip;
            rem -= skip;
            y = y0;
            xb = 0;
        }
        let row_rem = (row_in - xb).min(rem);
        let lo = xb.max(x0_b);
        let hi = (xb + row_rem).min(x1_b);
        if lo < hi {
            let cy = y - y0;
            let yo_lo = cy.saturating_sub(2);
            let yo_hi = cy.min(h_out - 1);
            let rel0 = lo - x0_b;
            let mut cx = rel0 / channels;
            let mut c = rel0 - cx * channels;
            for &er in &eq_r[s + (lo - xb)..s + (hi - xb)] {
                let xo_lo = cx.saturating_sub(2);
                let xo_hi = cx.min(w_out - 1);
                let mut qsum = E::ZERO;
                for yo in yo_lo..=yo_hi {
                    let k_row = yo * row_out + c;
                    for xo in xo_lo..=xo_hi {
                        qsum = qsum.add(split.eval(k_row + xo * channels));
                    }
                }
                acc = acc.add(er.mul(qsum));
                c += 1;
                if c == channels {
                    c = 0;
                    cx += 1;
                }
            }
        }
        s += row_rem;
        rem -= row_rem;
        xb += row_rem;
        if xb == row_in {
            xb = 0;
            y += 1;
        }
    }
    acc
}

/// Streaming structured degree-2 `SC1` prover over extension field `E` for `Grayscale`, `BoxBlur`,
/// `Resize`, `Redact`, `CropRedact`, and `Downscale2x` (delegating `Crop` to
/// `prove_selection_u8_single_ext`), never materializing a full `2^{num_vars}` `q_T` table.
///
/// Produces bit-identical proofs, challenges, and final evaluations to building dense `q_T` and
/// calling `prove_product_u8_single_owned_ext`, with peak working-table memory bounded by
/// `3 * 2^{num_vars - 6} * sizeof(E)` (`192 MiB` at 30 MP `ell_v = 27`).
pub fn prove_edit_sc1_single_ext<E: ExtField>(
    desc: &EditDesc,
    rho_w: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
) -> (SumcheckProofExt<E>, Vec<E>, (E, E), usize) {
    prove_edit_sc1_single_ext_w(desc, &[], rho_w, g_bytes, num_vars, tr, threads)
}

/// [`prove_edit_sc1_single_ext`] for statements whose `T` depends on the public output
/// `w_pub` (tone curves); every other edit ignores `w_pub`.
pub fn prove_edit_sc1_single_ext_w<E: ExtField>(
    desc: &EditDesc,
    w_pub: &[u8],
    rho_w: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
) -> (SumcheckProofExt<E>, Vec<E>, (E, E), usize) {
    let mut sink = UnmaskedSc1Sink { claim: E::ZERO };
    let (round_polys, challenges, evals, peak_table_bytes) = prove_edit_sc1_single_ext_with_sink(
        desc, w_pub, rho_w, g_bytes, num_vars, tr, threads, &mut sink,
    );
    (
        SumcheckProofExt { claim: sink.claim, round_polys },
        challenges,
        evals,
        peak_table_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_edit_sc1_single_ext_with_sink<E: ExtField, S: Sc1RoundSink<E>>(
    desc: &EditDesc,
    w_pub: &[u8],
    rho_w: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    if desc.is_tone() {
        return prove_tone_sc1_with_sink(
            desc,
            w_pub,
            rho_w,
            g_bytes,
            num_vars,
            tr,
            threads,
            sink,
            sc1_tone_dense_forced(),
        );
    }
    prove_edit_sc1_single_ext_with_sink_opts(
        desc,
        rho_w,
        g_bytes,
        num_vars,
        tr,
        threads,
        sink,
        Sc1Opts::from_env(),
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_edit_sc1_single_ext_with_sink_opts<E: ExtField, S: Sc1RoundSink<E>>(
    desc: &EditDesc,
    rho_w: &[E],
    g_bytes: &[u8],
    num_vars: usize,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
    opts: Sc1Opts,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    if let EditDesc::Crop { w_in, channels, x0, y0, cw, ch, .. } = *desc {
        let sel = StridedSelection {
            in_start: (y0 * w_in + x0) * channels,
            in_stride: w_in * channels,
            row_len: cw * channels,
            num_rows: ch,
        };
        return prove_selection_u8_single_ext_with_sink(
            sel, rho_w, g_bytes, num_vars, tr, threads, sink,
        );
    }

    // Tiny hypercubes (`<= 64` entries = 2 KiB) use the direct dense path without switchover overhead.
    if num_vars <= SELECTION_SWITCH_ROUND {
        let q_t = desc.build_q_t_table_ext(rho_w, num_vars);
        return prove_product_u8_single_owned_ext_with_sink(q_t, g_bytes, tr, threads, sink);
    }

    let n = 1usize << num_vars;
    assert!(g_bytes.len() <= n, "g_bytes length exceeds 2^num_vars");
    let n_v = desc.input_len().unwrap();
    let threads = threads.max(1);
    let elem = core::mem::size_of::<E>();

    let prof_box = matches!(*desc, EditDesc::BoxBlur { .. }) && sc1_prof_enabled();
    let t_total = if prof_box { Some(std::time::Instant::now()) } else { None };
    let mut r_d = [std::time::Duration::ZERO; SELECTION_SWITCH_ROUND];
    let mut tbl_d = std::time::Duration::ZERO;
    let mut alloc_d = std::time::Duration::ZERO;
    let mut mask_d = std::time::Duration::ZERO;

    let t_setup = if prof_box { Some(std::time::Instant::now()) } else { None };
    let split = SplitEqTableExt::new(rho_w);
    let setup_d = t_setup.map_or(std::time::Duration::ZERO, |t| t.elapsed());
    // Rotation streaming rounds (and the direct round 0) use their own `eq_w` split (see `geom::sc1_rot_lo_bits`).
    let rot_split = if matches!(*desc, EditDesc::CropRotate { .. }) && geom::sc1_rot_fast_enabled() {
        let lo_bits = geom::sc1_rot_lo_bits(rho_w.len());
        (lo_bits != split.lo_bits).then(|| SplitEqTableExt::new_with_lo_bits(rho_w, lo_bits))
    } else {
        None
    };

    let eq_w_bytes = split.heap_bytes();
    let mut peak_table_bytes = eq_w_bytes;

    let prof = sc1_profile_enabled();
    let t_r0 = if prof { Some(std::time::Instant::now()) } else { None };
    let t_r0_box = if prof_box { Some(std::time::Instant::now()) } else { None };
    // Round 0: exact sum-swap over output pixels with `E::Acc` delayed reduction and zero per-pixel mul.
    let r0_split = match rot_split.as_ref() {
        Some(rs) if geom::sc1_rot_r0_direct_enabled() => rs,
        _ => &split,
    };
    let poly0_raw = round0_edit_sc1_ext(desc, r0_split, g_bytes, threads, opts.r0_pair);
    if let Some(t) = t_r0_box {
        r_d[0] = t.elapsed();
    }
    let t_mask0 = if prof_box { Some(std::time::Instant::now()) } else { None };
    let (poly0, r0) = sink.on_round0(tr, num_vars, poly0_raw);
    if let Some(t) = t_mask0 {
        mask_d += t.elapsed();
    }
    if let Some(t) = t_r0 {
        eprintln!("SC1_PROFILE round=0 ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
    }

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    round_polys.push(poly0);
    challenges.push(r0);

    // Precompute Resize row/col maps once across all streaming rounds `1..k_switch`.
    let resize_tables = if let EditDesc::Resize { w_in, h_in, channels, w_out, h_out } = *desc {
        let dx = (w_out - 1) as u64;
        let dy = (h_out - 1) as u64;
        let y_tab: Vec<(usize, usize, u64, u64)> = (0..h_out)
            .map(|yp| {
                let ny = (yp as u64) * ((h_in - 1) as u64);
                let y0 = (ny / dy) as usize;
                let ay = ny % dy;
                let y1 = (y0 + 1).min(h_in - 1);
                (y0, y1, dy - ay, ay)
            })
            .collect();
        let x_tab: Vec<(usize, usize, u64, u64)> = (0..w_out)
            .map(|xp| {
                let nx = (xp as u64) * ((w_in - 1) as u64);
                let x0 = (nx / dx) as usize;
                let ax = nx % dx;
                let x1 = (x0 + 1).min(w_in - 1);
                (x0 * channels, x1 * channels, dx - ax, ax)
            })
            .collect();
        Some((w_in * channels, w_out * channels, channels, y_tab, x_tab))
    } else {
        None
    };

    // Precompute CropResize row/col maps once across all streaming rounds `1..k_switch`.
    let crop_resize_tables = if let EditDesc::CropResize {
        w_in,
        channels,
        x0,
        y0,
        cw,
        ch,
        w_out,
        h_out,
        ..
    } = *desc
    {
        let dx = (w_out - 1) as u64;
        let dy = (h_out - 1) as u64;
        let y_tab: Vec<(usize, usize, u64, u64)> = (0..h_out)
            .map(|yp| {
                let ny = (yp as u64) * ((ch - 1) as u64);
                let sy0 = (ny / dy) as usize;
                let ay = ny % dy;
                let sy1 = (sy0 + 1).min(ch - 1);
                (y0 + sy0, y0 + sy1, dy - ay, ay)
            })
            .collect();
        let x_tab: Vec<(usize, usize, u64, u64)> = (0..w_out)
            .map(|xp| {
                let nx = (xp as u64) * ((cw - 1) as u64);
                let sx0 = (nx / dx) as usize;
                let ax = nx % dx;
                let sx1 = (sx0 + 1).min(cw - 1);
                ((x0 + sx0) * channels, (x0 + sx1) * channels, dx - ax, ax)
            })
            .collect();
        Some((w_in * channels, w_out * channels, channels, y_tab, x_tab))
    } else {
        None
    };

    let k_switch = SELECTION_SWITCH_ROUND;
    let dense_len = 1usize << (num_vars - k_switch);
    let block_span_sw = 1usize << k_switch;
    let active_len = if sc1_dense_trunc_enabled() {
        n_v.div_ceil(block_span_sw)
            .max(g_bytes.len().div_ceil(block_span_sw))
            .max(1)
            .min(dense_len)
    } else {
        dense_len
    };
    let alloc_len = padded_active_len(active_len, dense_len);
    let mut fa_cur = Vec::new();
    let mut fa_1 = Vec::new();
    let mut prev_blur_conv_lo: Option<Vec<E>> = None;

    // Streaming rounds `b = 1..k_switch - 1`, plus switchover round `b = k_switch - 1` which
    // simultaneously materializes `(fa_cur, fa_1)` over the active prefix `alloc_len`.
    for b in 1..k_switch {
        let t_rb = if prof { Some(std::time::Instant::now()) } else { None };
        let is_switch = b + 1 == k_switch;
        let span = 1usize << b;
        let pair_shift = b + 1;
        let pair_span = span << 1;
        let active_pairs = ((n_v + pair_span - 1) >> pair_shift).min(1usize << (num_vars - pair_shift));

        let t_eq_r = if prof_box { Some(std::time::Instant::now()) } else { None };
        let eq_r = eq_table_ext(&challenges);
        if let Some(t) = t_eq_r {
            tbl_d += t.elapsed();
        }
        if is_switch {
            let t_alloc_sw = if prof_box { Some(std::time::Instant::now()) } else { None };
            if opts.alloc_par && matches!(*desc, EditDesc::BoxBlur { .. }) {
                fa_cur = Vec::with_capacity(alloc_len);
                fa_1 = Vec::with_capacity(alloc_len);
            } else {
                fa_cur = sc1_zeroed_vec::<E>(alloc_len);
                fa_1 = sc1_zeroed_vec::<E>(alloc_len);
            }
            if let Some(t) = t_alloc_sw {
                alloc_d += t.elapsed();
            }
            peak_table_bytes =
                peak_table_bytes.max(eq_w_bytes + eq_r.len() * elem + 2 * alloc_len * elem);
        }

        let tbl_before_b = tbl_d;
        let t_rb_box = if prof_box { Some(std::time::Instant::now()) } else { None };
        let sel_conv_lo = if matches!(*desc, EditDesc::Redact { .. } | EditDesc::CropRedact { .. }) {
            Some(next_sel_conv_lo(&split, &challenges, prev_blur_conv_lo.take(), threads))
        } else {
            None
        };
        let poly = match *desc {
            EditDesc::Grayscale { .. } => {
                let (convs, k_spans) = build_grayscale_conv_lo_ext(&split, &eq_r);
                let conv_bytes: usize = convs.iter().map(|v| v.len() * elem).sum();
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + eq_r.len() * elem
                        + conv_bytes
                        + if is_switch { 2 * dense_len * elem } else { 0 },
                );
                let split_ref = &split;
                let convs_ref = &convs;
                let ks_ref = &k_spans;
                let eq_ref = &eq_r;
                let lo_bits = split.lo_bits;
                let mask = split.mask;
                let all_convs_ok =
                    !convs[0].is_empty() && !convs[1].is_empty() && !convs[2].is_empty();

                // Same rewrite as `round_b_selection_pair_tables_rows`, with the tables indexed
                // by the input byte position inside a high-table group.
                let pair_tables = if !is_switch
                    && all_convs_ok
                    && round4_pair_tables_ok(b, 6 * (mask + 1) * span, num_vars)
                {
                    let tabs = if sc1_gray_tbl_fast_enabled() {
                        build_grayscale_pair_tables_fast(&convs, &eq_r, mask + 1, threads)
                    } else {
                        build_grayscale_pair_tables(&convs, &eq_r, mask + 1)
                    };
                    peak_table_bytes = peak_table_bytes.max(
                        eq_w_bytes
                            + eq_r.len() * elem
                            + conv_bytes
                            + (tabs.0.len() + tabs.1.len()) * elem,
                    );
                    Some(tabs)
                } else {
                    None
                };

                let eval_pairs = |p_lo: usize,
                                  p_hi: usize,
                                  mut out0: Option<&mut [E]>,
                                  mut out1: Option<&mut [E]>|
                 -> [E; 3] {
                    let mut totals = [E::ZERO; 3];
                    let mut cur_hi = usize::MAX;
                    let mut hi_acc = [E::ZERO; 3];
                    let mut run_end = p_lo;
                    for p in p_lo..p_hi {
                        if p < run_end {
                            continue;
                        }
                        let p_base = p << pair_shift;
                        let mid = p_base + span;
                        let p_end = p_base + pair_span;
                        if !is_switch && all_convs_ok && p_end <= n_v {
                            let k0 = p_base / 3;
                            let k_last = (p_end - 1) / 3;
                            let hi0 = k0 >> lo_bits;
                            if hi0 == (k_last >> lo_bits) {
                                if let Some((w0, w2)) = pair_tables.as_ref() {
                                    // Byte position inside the group, and the pair-blocks left
                                    // in the group, the input, this worker's range and `g_bytes`.
                                    let j0 = p_base - 3 * (hi0 << lo_bits);
                                    let run = ((3 * (mask + 1) - j0) >> pair_shift)
                                        .min((n_v - p_base) >> pair_shift)
                                        .min(p_hi - p)
                                        .min(g_bytes.len().saturating_sub(p_base) >> pair_shift);
                                    if run >= 1 {
                                        let s = E::dot_u8_pair_blocks(
                                            &g_bytes[p_base..p_base + run * pair_span],
                                            &w0[j0 * span..],
                                            &w2[j0 * span..],
                                            span,
                                        );
                                        let h = split_ref.hi[hi0];
                                        totals[0] = totals[0].add(h.mul(s[0]));
                                        totals[1] = totals[1].add(h.mul(s[1]));
                                        totals[2] =
                                            totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                        run_end = p + run;
                                        continue;
                                    }
                                }
                                if hi0 != cur_hi {
                                    if cur_hi != usize::MAX {
                                        let h = split_ref.hi[cur_hi];
                                        totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                        totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                        totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                        hi_acc = [E::ZERO; 3];
                                    }
                                    cur_hi = hi0;
                                }
                                let ph0 = p_base - 3 * k0;
                                let k1 = mid / 3;
                                let ph1 = mid - 3 * k1;
                                let f0 = convs_ref[ph0][k0 & mask];
                                let f1 = convs_ref[ph1][k1 & mask];
                                let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                                let f2 = f1.add(f1).sub(f0);
                                let g2 = g1.add(g1).sub(g0);
                                hi_acc[0] = hi_acc[0].add(f0.mul(g0));
                                hi_acc[1] = hi_acc[1].add(f1.mul(g1));
                                hi_acc[2] = hi_acc[2].add(f2.mul(g2));
                                continue;
                            }
                        }
                        let f0 = eval_grayscale_half_block_ext(
                            n_v, split_ref, convs_ref, ks_ref, eq_ref, p_base,
                        );
                        let f1 = eval_grayscale_half_block_ext(
                            n_v, split_ref, convs_ref, ks_ref, eq_ref, mid,
                        );
                        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                            s0[p - p_lo] = f0;
                            s1[p - p_lo] = f1;
                        }
                        if !(f0.is_zero() && f1.is_zero()) {
                            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                            let f2 = f1.add(f1).sub(f0);
                            let g2 = g1.add(g1).sub(g0);
                            totals[0] = totals[0].add(f0.mul(g0));
                            totals[1] = totals[1].add(f1.mul(g1));
                            totals[2] = totals[2].add(f2.mul(g2));
                        }
                    }
                    if cur_hi != usize::MAX {
                        let h = split_ref.hi[cur_hi];
                        totals[0] = totals[0].add(h.mul(hi_acc[0]));
                        totals[1] = totals[1].add(h.mul(hi_acc[1]));
                        totals[2] = totals[2].add(h.mul(hi_acc[2]));
                    }
                    totals
                };

                let workers = threads.min(active_pairs.max(1));
                if !is_switch {
                    if workers <= 1 || active_pairs < 1024 {
                        eval_pairs(0, active_pairs, None, None)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                            eval_pairs(lo, hi, None, None)
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if workers <= 1 || active_pairs < 256 {
                    eval_pairs(
                        0,
                        active_pairs,
                        Some(&mut fa_cur[..active_pairs]),
                        Some(&mut fa_1[..active_pairs]),
                    )
                } else {
                    let chunk = crate::pool::split_len(active_pairs, workers);
                    let mut acc = [E::ZERO; 3];
                    let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                        .chunks_mut(chunk)
                        .zip(fa_1[..active_pairs].chunks_mut(chunk))
                        .collect();
                    for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                        let lo = w * chunk;
                        let hi = lo + s0.len();
                        eval_pairs(lo, hi, Some(s0), Some(s1))
                    }) {
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                        acc[2] = acc[2].add(p[2]);
                    }
                    acc
                }
            }

            EditDesc::BoxBlur { w_in, h_in, channels } => {
                let t_conv = if prof_box { Some(std::time::Instant::now()) } else { None };
                let conv_lo = if opts.tbl_fast {
                    let half_span = 1usize << (b - 1);
                    let r_prev = challenges[b - 1];
                    if b == 1 {
                        fold_shift_lo_table_ext(&split.lo, half_span, r_prev, threads)
                    } else if let Some(prev) = prev_blur_conv_lo.take() {
                        fold_shift_lo_table_ext(&prev, half_span, r_prev, threads)
                    } else {
                        build_folded_lo_table_ext(&split, &challenges)
                    }
                } else {
                    build_folded_lo_table_ext(&split, &challenges)
                };
                let c2 = 2 * channels;
                let blur_conv_lo: Vec<E> = if conv_lo.len() > c2 {
                    (0..(conv_lo.len() - c2))
                        .map(|lo| {
                            conv_lo[lo]
                                .add(conv_lo[lo + channels])
                                .add(conv_lo[lo + c2])
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let conv_lo_len = conv_lo.len();
                if opts.tbl_fast && !is_switch {
                    prev_blur_conv_lo = Some(conv_lo);
                } else {
                    drop(conv_lo);
                }
                if let Some(t) = t_conv {
                    tbl_d += t.elapsed();
                }
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                        + if is_switch { 2 * dense_len * elem } else { 0 },
                );
                let split_ref = &split;
                let bconv_ref = &blur_conv_lo;
                let eq_ref = &eq_r;

                let row_in = w_in * channels;
                if !is_switch
                    && row_in % pair_span == 0
                    && !blur_conv_lo.is_empty()
                    && g_bytes.len() >= n_v
                {
                    // Output-row sum-swap: every output row `yo` contributes to input rows
                    // `yo, yo + 1, yo + 2`, so summing the three input rows first lets `split.hi`
                    // factor cleanly out of the inner loop (3 muls/pair instead of 9).
                    let w_out = w_in - 2;
                    let h_out = h_in - 2;
                    let row_out = w_out * channels;
                    let p_row = row_in >> pair_shift;
                    let lo_bits = split.lo_bits;
                    let mask = split.mask;

                    // Weight tables over the blurred low table: an interior pair-block's three
                    // products are linear in its column sums, so runs of interior pair-blocks
                    // become table-entry dot products with one reduction per run (the same
                    // rewrite as `round_b_selection_pair_tables_rows`).
                    let use_pair_tables =
                        b <= selection_pair_table_max_round() && blur_conv_lo.len() > span;
                    let (packed_tables, pair_tables) = if use_pair_tables && opts.r13_fast {
                        let t_pt = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let pt = if opts.tbl_fast {
                            build_packed_blur_pair_tables_fast(&blur_conv_lo, &eq_r, threads)
                        } else {
                            build_packed_blur_pair_tables(&blur_conv_lo, &eq_r)
                        };
                        if let Some(t) = t_pt {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + pt.heap_bytes(),
                        );
                        (Some(pt), None)
                    } else if use_pair_tables {
                        let t_pt = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let tabs = if opts.tbl_fast {
                            build_selection_pair_tables_fast(&blur_conv_lo, &eq_r, threads)
                        } else {
                            build_selection_pair_tables(&blur_conv_lo, &eq_r)
                        };
                        if let Some(t) = t_pt {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + (tabs.0.len() + tabs.1.len()) * elem,
                        );
                        (None, Some(tabs))
                    } else {
                        (None, None)
                    };
                    let has_pair_tables = packed_tables.is_some() || pair_tables.is_some();

                    let r45_v2 = opts.r45_simd && opts.r45_v2;
                    let packed_bconv = if r45_v2 && !has_pair_tables && blur_conv_lo.len() > span {
                        let t_pb = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let pb = PackedBconvPairs::build(&blur_conv_lo, b, true);
                        if let Some(t) = t_pb {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + pb.heap_bytes(),
                        );
                        Some(pb)
                    } else {
                        None
                    };
                    let eq_exp = if opts.r45_simd && !has_pair_tables {
                        expand_eq_r_ext(eq_ref)
                    } else {
                        Vec::new()
                    };
                    let eq_exp_ref = eq_exp.as_slice();
                    let r45_simd = opts.r45_simd;

                    let eval_out_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        let mut cur_hi = usize::MAX;
                        let mut hi_acc = [E::ZERO; 3];
                        let h_cnt = row_in >> b;
                        let mut col_buf = if packed_tables.is_some() && yo_lo < yo_hi {
                            vec![0u16; row_in]
                        } else {
                            Vec::new()
                        };
                        let mut g_ring = if !has_pair_tables && yo_lo < yo_hi {
                            let mut ring = [
                                vec![E::ZERO; h_cnt],
                                vec![E::ZERO; h_cnt],
                                vec![E::ZERO; h_cnt],
                            ];
                            for y in [yo_lo, yo_lo + 1] {
                                let row = &g_bytes[y * row_in..(y + 1) * row_in];
                                if r45_v2 {
                                    sc1_fill_g_ring_row_ext(
                                        eq_ref,
                                        eq_exp_ref,
                                        row,
                                        &mut ring[y % 3],
                                        span,
                                    );
                                } else {
                                    for (h, slot) in ring[y % 3].iter_mut().enumerate() {
                                        let base = h << b;
                                        *slot = if r45_simd {
                                            sc1_dot_u8_preexp_ext(
                                                eq_ref,
                                                eq_exp_ref,
                                                &row[base..base + span],
                                            )
                                        } else {
                                            E::dot_u8(eq_ref, &row[base..base + span])
                                        };
                                    }
                                }
                            }
                            Some(ring)
                        } else {
                            None
                        };
                        for yo in yo_lo..yo_hi {
                            let r0 = &g_bytes[yo * row_in..(yo + 1) * row_in];
                            let r1 = &g_bytes[(yo + 1) * row_in..(yo + 2) * row_in];
                            let r2 = &g_bytes[(yo + 2) * row_in..(yo + 3) * row_in];
                            if !col_buf.is_empty() {
                                for ((dst, (&a, &b)), &c) in col_buf
                                    .iter_mut()
                                    .zip(r0.iter().zip(r1.iter()))
                                    .zip(r2.iter())
                                {
                                    *dst = a as u16 + b as u16 + c as u16;
                                }
                            }
                            if let Some(ring) = g_ring.as_mut() {
                                if r45_v2 {
                                    sc1_fill_g_ring_row_ext(
                                        eq_ref,
                                        eq_exp_ref,
                                        r2,
                                        &mut ring[(yo + 2) % 3],
                                        span,
                                    );
                                } else {
                                    for (h, slot) in ring[(yo + 2) % 3].iter_mut().enumerate() {
                                        let base = h << b;
                                        *slot = if r45_simd {
                                            sc1_dot_u8_preexp_ext(
                                                eq_ref,
                                                eq_exp_ref,
                                                &r2[base..base + span],
                                            )
                                        } else {
                                            E::dot_u8(eq_ref, &r2[base..base + span])
                                        };
                                    }
                                }
                            }
                            let k_row = yo * row_out;
                            let r13_v2 = opts.r13_avx2_fast;
                            let mut px = 0usize;
                            while px < p_row {
                                let xb = px << pair_shift;
                                if let Some(packed) = packed_tables.as_ref() {
                                    if xb >= c2 && xb + pair_span <= row_out {
                                        let k0 = k_row + (xb - c2);
                                        let lo0 = k0 & mask;
                                        if lo0 + pair_span - 1 + c2 <= mask {
                                            debug_assert_eq!(lo0 & 1, 0);
                                            let in_row = (row_out - xb) >> pair_shift;
                                            let in_group = (mask + 1 - c2 - lo0) >> pair_shift;
                                            let run = in_row.min(in_group);
                                            let xe = xb + run * pair_span;
                                            let p_idx = (lo0 & (pair_span - 1)) >> 1;
                                            let k0_idx = lo0 >> pair_shift;
                                            let s = sc1_dot_pair_blocks_packed3_ext(
                                                &col_buf[xb..xe],
                                                &packed.phases[p_idx][k0_idx * span * 3..],
                                                span,
                                                r13_v2,
                                            );
                                            let w2_sum = packed.w2_prefix[p_idx][k0_idx + run]
                                                .sub(packed.w2_prefix[p_idx][k0_idx]);
                                            let s2 = s[2].sub(w2_sum.mul_f(F(765)));
                                            let h = split_ref.hi[k0 >> lo_bits];
                                            totals[0] = totals[0].add(h.mul(s[0]));
                                            totals[1] = totals[1].add(h.mul(s[1]));
                                            totals[2] = totals[2].add(h.mul(s2));
                                            px += run;
                                            continue;
                                        }
                                    }
                                } else if let Some((w0, w2)) = pair_tables.as_ref() {
                                    if xb >= c2 && xb + pair_span <= row_out {
                                        let k0 = k_row + (xb - c2);
                                        let lo0 = k0 & mask;
                                        if lo0 + pair_span - 1 + c2 <= mask {
                                            // Pair-blocks left in the output row and in the
                                            // high-table group (the group test includes the
                                            // `2 * channels` reach of the blurred table).
                                            let in_row = (row_out - xb) >> pair_shift;
                                            let in_group = (mask + 1 - c2 - lo0) >> pair_shift;
                                            let run = in_row.min(in_group);
                                            let xe = xb + run * pair_span;
                                            let s = E::dot_u8x3_pair_blocks(
                                                [&r0[xb..xe], &r1[xb..xe], &r2[xb..xe]],
                                                &w0[lo0 * span..],
                                                &w2[lo0 * span..],
                                                span,
                                            );
                                            let h = split_ref.hi[k0 >> lo_bits];
                                            totals[0] = totals[0].add(h.mul(s[0]));
                                            totals[1] = totals[1].add(h.mul(s[1]));
                                            totals[2] =
                                                totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                            px += run;
                                            continue;
                                        }
                                    }
                                } else if r45_simd {
                                    if let Some(ring) = g_ring.as_ref() {
                                        if xb >= c2 && xb + pair_span <= row_out {
                                            let k0 = k_row + (xb - c2);
                                            let lo0 = k0 & mask;
                                            if lo0 + pair_span - 1 + c2 <= mask {
                                                let in_row = (row_out - xb) >> pair_shift;
                                                let in_group = (mask + 1 - c2 - lo0) >> pair_shift;
                                                let run = in_row.min(in_group);
                                                let ga = ring[yo % 3].as_slice();
                                                let gb = ring[(yo + 1) % 3].as_slice();
                                                let gc = ring[(yo + 2) % 3].as_slice();
                                                let s = if let Some(pb) = packed_bconv.as_ref() {
                                                    let (r0_sl, r1_sl) = pb.slices_at(lo0, run);
                                                    sc1_blur_run_prod_v2_ext(
                                                        r0_sl,
                                                        r1_sl,
                                                        ga,
                                                        Some(gb),
                                                        Some(gc),
                                                        2 * px,
                                                        run,
                                                    )
                                                } else {
                                                    sc1_blur_run_prod_ext(
                                                        bconv_ref,
                                                        lo0,
                                                        span,
                                                        ga,
                                                        Some(gb),
                                                        Some(gc),
                                                        2 * px,
                                                        run,
                                                    )
                                                };
                                                let h = split_ref.hi[k0 >> lo_bits];
                                                totals[0] = totals[0].add(h.mul(s[0]));
                                                totals[1] = totals[1].add(h.mul(s[1]));
                                                totals[2] = totals[2].add(h.mul(s[2]));
                                                px += run;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                let (g0, g1) = if let Some(ring) = g_ring.as_ref() {
                                    let ga = &ring[yo % 3];
                                    let gb = &ring[(yo + 1) % 3];
                                    let gc = &ring[(yo + 2) % 3];
                                    let h0 = 2 * px;
                                    (
                                        ga[h0].add(gb[h0]).add(gc[h0]),
                                        ga[h0 + 1].add(gb[h0 + 1]).add(gc[h0 + 1]),
                                    )
                                } else if !col_buf.is_empty() {
                                    (
                                        E::dot_u16(&eq_ref[..span], &col_buf[xb..xb + span]),
                                        E::dot_u16(
                                            &eq_ref[..span],
                                            &col_buf[xb + span..xb + pair_span],
                                        ),
                                    )
                                } else {
                                    let mut v0 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                    let mut v1 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                    for s in 0..span {
                                        v0[s] = r0[xb + s] as u16
                                            + r1[xb + s] as u16
                                            + r2[xb + s] as u16;
                                        v1[s] = r0[xb + span + s] as u16
                                            + r1[xb + span + s] as u16
                                            + r2[xb + span + s] as u16;
                                    }
                                    (
                                        E::dot_u16(&eq_ref[..span], &v0[..span]),
                                        E::dot_u16(&eq_ref[..span], &v1[..span]),
                                    )
                                };
                                let g2 = g1.add(g1).sub(g0);

                                if xb >= c2 && xb + pair_span <= row_out {
                                    let k0 = k_row + (xb - c2);
                                    let k_last = k0 + pair_span - 1 + c2;
                                    let hi0 = k0 >> lo_bits;
                                    if hi0 == (k_last >> lo_bits) {
                                        if hi0 != cur_hi {
                                            if cur_hi != usize::MAX {
                                                let h = split_ref.hi[cur_hi];
                                                totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                                totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                                totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                                hi_acc = [E::ZERO; 3];
                                            }
                                            cur_hi = hi0;
                                        }
                                        let r0_lo = bconv_ref[k0 & mask];
                                        let r1_lo = bconv_ref[(k0 + span) & mask];
                                        let r2_lo = r1_lo.add(r1_lo).sub(r0_lo);
                                        hi_acc[0] = hi_acc[0].add(r0_lo.mul(g0));
                                        hi_acc[1] = hi_acc[1].add(r1_lo.mul(g1));
                                        hi_acc[2] = hi_acc[2].add(r2_lo.mul(g2));
                                        px += 1;
                                        continue;
                                    }
                                    let mut f0 = E::ZERO;
                                    let mut f1 = E::ZERO;
                                    for s in 0..span {
                                        let ks0 = k0 + s;
                                        let s3_0 = split_ref
                                            .eval(ks0)
                                            .add(split_ref.eval(ks0 + channels))
                                            .add(split_ref.eval(ks0 + c2));
                                        f0 = f0.add(eq_ref[s].mul(s3_0));
                                        let ks1 = ks0 + span;
                                        let s3_1 = split_ref
                                            .eval(ks1)
                                            .add(split_ref.eval(ks1 + channels))
                                            .add(split_ref.eval(ks1 + c2));
                                        f1 = f1.add(eq_ref[s].mul(s3_1));
                                    }
                                    let f2 = f1.add(f1).sub(f0);
                                    totals[0] = totals[0].add(f0.mul(g0));
                                    totals[1] = totals[1].add(f1.mul(g1));
                                    totals[2] = totals[2].add(f2.mul(g2));
                                    px += 1;
                                    continue;
                                }

                                let mut f0 = E::ZERO;
                                let mut f1 = E::ZERO;
                                for s in 0..span {
                                    let xb0 = xb + s;
                                    let xx0 = xb0 / channels;
                                    let cc0 = xb0 - xx0 * channels;
                                    let xo0_lo = xx0.saturating_sub(2);
                                    let xo0_hi = xx0.min(w_out - 1);
                                    let mut q0 = E::ZERO;
                                    for xo in xo0_lo..=xo0_hi {
                                        q0 = q0.add(split_ref.eval(k_row + xo * channels + cc0));
                                    }
                                    f0 = f0.add(eq_ref[s].mul(q0));

                                    let xb1 = xb + span + s;
                                    let xx1 = xb1 / channels;
                                    let cc1 = xb1 - xx1 * channels;
                                    let xo1_lo = xx1.saturating_sub(2);
                                    let xo1_hi = xx1.min(w_out - 1);
                                    let mut q1 = E::ZERO;
                                    for xo in xo1_lo..=xo1_hi {
                                        q1 = q1.add(split_ref.eval(k_row + xo * channels + cc1));
                                    }
                                    f1 = f1.add(eq_ref[s].mul(q1));
                                }
                                let f2 = f1.add(f1).sub(f0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                                px += 1;
                            }
                        }
                        if cur_hi != usize::MAX {
                            let h = split_ref.hi[cur_hi];
                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                        }
                        totals
                    };

                    let workers = threads.min(h_out.max(1));
                    if workers <= 1 || active_pairs < 1024 {
                        eval_out_rows(0, h_out)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, h_out, eval_out_rows) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if sc1_blur_straddle_enabled()
                    && !is_switch
                    && row_in % pair_span == span
                    && !blur_conv_lo.is_empty()
                    && g_bytes.len() >= n_v
                {
                    // Half-block-aligned output-row sum-swap (`row_in = (2 * p_even + 1) * span`):
                    // rows `yo` and `yo + 2` share the same pair-block phase (2-row sum), row
                    // `yo + 1` is shifted by `span` (1-row), and each output row has exactly two
                    // row-straddling pair-blocks handled directly.
                    let w_out = w_in - 2;
                    let h_out = h_in - 2;
                    let row_out = w_out * channels;
                    let p_even = (row_in >> b).saturating_sub(1) >> 1;
                    let lo_bits = split.lo_bits;
                    let mask = split.mask;

                    let pair_tables = if b <= selection_pair_table_max_round()
                        && blur_conv_lo.len() > span
                    {
                        let t_pt = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let tabs = if opts.tbl_fast {
                            build_selection_pair_tables_fast(&blur_conv_lo, &eq_r, threads)
                        } else {
                            build_selection_pair_tables(&blur_conv_lo, &eq_r)
                        };
                        if let Some(t) = t_pt {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + (tabs.0.len() + tabs.1.len()) * elem,
                        );
                        Some(tabs)
                    } else {
                        None
                    };

                    let eval_row_half = |k_row: usize, xb: usize| -> E {
                        if xb >= c2 && xb + span <= row_out {
                            let k0 = k_row + (xb - c2);
                            let k_last = k0 + span - 1 + c2;
                            if (k0 >> lo_bits) == (k_last >> lo_bits) {
                                return split_ref.hi[k0 >> lo_bits].mul(bconv_ref[k0 & mask]);
                            }
                            let mut acc = E::ZERO;
                            for s in 0..span {
                                let ks = k0 + s;
                                let s3 = split_ref
                                    .eval(ks)
                                    .add(split_ref.eval(ks + channels))
                                    .add(split_ref.eval(ks + c2));
                                acc = acc.add(eq_ref[s].mul(s3));
                            }
                            return acc;
                        }
                        let mut acc = E::ZERO;
                        for s in 0..span {
                            let x = xb + s;
                            let xx = x / channels;
                            let cc = x - xx * channels;
                            let xo_lo = xx.saturating_sub(2);
                            let xo_hi = xx.min(w_out - 1);
                            let mut q = E::ZERO;
                            for xo in xo_lo..=xo_hi {
                                q = q.add(split_ref.eval(k_row + xo * channels + cc));
                            }
                            acc = acc.add(eq_ref[s].mul(q));
                        }
                        acc
                    };

                    let r45_v2 = opts.r45_simd && opts.r45_v2;
                    let packed_bconv = if r45_v2 && pair_tables.is_none() && blur_conv_lo.len() > span
                    {
                        let t_pb = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let pb = PackedBconvPairs::build(&blur_conv_lo, b, true);
                        if let Some(t) = t_pb {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + pb.heap_bytes(),
                        );
                        Some(pb)
                    } else {
                        None
                    };
                    let eq_exp = if opts.r45_simd && pair_tables.is_none() {
                        expand_eq_r_ext(eq_ref)
                    } else {
                        Vec::new()
                    };
                    let eq_exp_ref = eq_exp.as_slice();
                    let r45_simd = opts.r45_simd;

                    let eval_out_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        let mut cur_hi = usize::MAX;
                        let mut hi_acc = [E::ZERO; 3];
                        let h_cnt = row_in >> b;
                        let mut g_ring = if pair_tables.is_none() && yo_lo < yo_hi {
                            let mut ring = [
                                vec![E::ZERO; h_cnt],
                                vec![E::ZERO; h_cnt],
                                vec![E::ZERO; h_cnt],
                            ];
                            for y in [yo_lo, yo_lo + 1] {
                                let row = &g_bytes[y * row_in..(y + 1) * row_in];
                                if r45_v2 {
                                    sc1_fill_g_ring_row_ext(
                                        eq_ref,
                                        eq_exp_ref,
                                        row,
                                        &mut ring[y % 3],
                                        span,
                                    );
                                } else {
                                    for (h, slot) in ring[y % 3].iter_mut().enumerate() {
                                        let base = h << b;
                                        *slot = if r45_simd {
                                            sc1_dot_u8_preexp_ext(
                                                eq_ref,
                                                eq_exp_ref,
                                                &row[base..base + span],
                                            )
                                        } else {
                                            E::dot_u8(eq_ref, &row[base..base + span])
                                        };
                                    }
                                }
                            }
                            Some(ring)
                        } else {
                            None
                        };

                        let accum_aligned = |k_row: usize,
                                             h_start: usize,
                                             r_a: &[u8],
                                             r_b: Option<&[u8]>,
                                             g_a: Option<&[E]>,
                                             g_b: Option<&[E]>,
                                             totals: &mut [E; 3],
                                             cur_hi: &mut usize,
                                             hi_acc: &mut [E; 3]| {
                            let x_start = h_start << b;
                            let mut run_end = 0usize;
                            for px in 0..p_even {
                                let xb = x_start + (px << pair_shift);
                                if let Some((w0, w2)) = pair_tables.as_ref() {
                                    if px < run_end {
                                        continue;
                                    }
                                    if xb >= c2 && xb + pair_span <= row_out {
                                        let k0 = k_row + (xb - c2);
                                        let lo0 = k0 & mask;
                                        if lo0 + pair_span - 1 + c2 <= mask {
                                            let in_row = (row_out - xb) >> pair_shift;
                                            let in_group = (mask + 1 - c2 - lo0) >> pair_shift;
                                            let run = in_row.min(in_group).min(p_even - px);
                                            let xe = xb + run * pair_span;
                                            let s = if let Some(rb) = r_b {
                                                E::dot_u8x2_pair_blocks(
                                                    [&r_a[xb..xe], &rb[xb..xe]],
                                                    &w0[lo0 * span..],
                                                    &w2[lo0 * span..],
                                                    span,
                                                )
                                            } else {
                                                E::dot_u8_pair_blocks(
                                                    &r_a[xb..xe],
                                                    &w0[lo0 * span..],
                                                    &w2[lo0 * span..],
                                                    span,
                                                )
                                            };
                                            let h = split_ref.hi[k0 >> lo_bits];
                                            totals[0] = totals[0].add(h.mul(s[0]));
                                            totals[1] = totals[1].add(h.mul(s[1]));
                                            totals[2] =
                                                totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                            run_end = px + run;
                                            continue;
                                        }
                                    }
                                } else if r45_simd {
                                    if px < run_end {
                                        continue;
                                    }
                                    if let Some(ga) = g_a {
                                        if xb >= c2 && xb + pair_span <= row_out {
                                            let k0 = k_row + (xb - c2);
                                            let lo0 = k0 & mask;
                                            if lo0 + pair_span - 1 + c2 <= mask {
                                                let in_row = (row_out - xb) >> pair_shift;
                                                let in_group = (mask + 1 - c2 - lo0) >> pair_shift;
                                                let run = in_row.min(in_group).min(p_even - px);
                                                let s = if let Some(pb) = packed_bconv.as_ref() {
                                                    let (r0_sl, r1_sl) = pb.slices_at(lo0, run);
                                                    sc1_blur_run_prod_v2_ext(
                                                        r0_sl,
                                                        r1_sl,
                                                        ga,
                                                        g_b,
                                                        None,
                                                        h_start + 2 * px,
                                                        run,
                                                    )
                                                } else {
                                                    sc1_blur_run_prod_ext(
                                                        bconv_ref,
                                                        lo0,
                                                        span,
                                                        ga,
                                                        g_b,
                                                        None,
                                                        h_start + 2 * px,
                                                        run,
                                                    )
                                                };
                                                let h = split_ref.hi[k0 >> lo_bits];
                                                totals[0] = totals[0].add(h.mul(s[0]));
                                                totals[1] = totals[1].add(h.mul(s[1]));
                                                totals[2] = totals[2].add(h.mul(s[2]));
                                                run_end = px + run;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                let (g0, g1) = if let Some(ga) = g_a {
                                    let h0 = h_start + 2 * px;
                                    if let Some(gb) = g_b {
                                        (ga[h0].add(gb[h0]), ga[h0 + 1].add(gb[h0 + 1]))
                                    } else {
                                        (ga[h0], ga[h0 + 1])
                                    }
                                } else if let Some(rb) = r_b {
                                    let mut v0 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                    let mut v1 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                    for s in 0..span {
                                        v0[s] = r_a[xb + s] as u16 + rb[xb + s] as u16;
                                        v1[s] =
                                            r_a[xb + span + s] as u16 + rb[xb + span + s] as u16;
                                    }
                                    (
                                        E::dot_u16(&eq_ref[..span], &v0[..span]),
                                        E::dot_u16(&eq_ref[..span], &v1[..span]),
                                    )
                                } else {
                                    (
                                        E::dot_u8(&eq_ref[..span], &r_a[xb..xb + span]),
                                        E::dot_u8(
                                            &eq_ref[..span],
                                            &r_a[xb + span..xb + pair_span],
                                        ),
                                    )
                                };
                                let g2 = g1.add(g1).sub(g0);

                                if xb >= c2 && xb + pair_span <= row_out {
                                    let k0 = k_row + (xb - c2);
                                    let k_last = k0 + pair_span - 1 + c2;
                                    let hi0 = k0 >> lo_bits;
                                    if hi0 == (k_last >> lo_bits) {
                                        if hi0 != *cur_hi {
                                            if *cur_hi != usize::MAX {
                                                let h = split_ref.hi[*cur_hi];
                                                totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                                totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                                totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                                *hi_acc = [E::ZERO; 3];
                                            }
                                            *cur_hi = hi0;
                                        }
                                        let r0_lo = bconv_ref[k0 & mask];
                                        let r1_lo = bconv_ref[(k0 + span) & mask];
                                        let r2_lo = r1_lo.add(r1_lo).sub(r0_lo);
                                        hi_acc[0] = hi_acc[0].add(r0_lo.mul(g0));
                                        hi_acc[1] = hi_acc[1].add(r1_lo.mul(g1));
                                        hi_acc[2] = hi_acc[2].add(r2_lo.mul(g2));
                                        continue;
                                    }
                                }
                                let f0 = eval_row_half(k_row, xb);
                                let f1 = eval_row_half(k_row, xb + span);
                                let f2 = f1.add(f1).sub(f0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        };

                        for yo in yo_lo..yo_hi {
                            let r0 = &g_bytes[yo * row_in..(yo + 1) * row_in];
                            let r1 = &g_bytes[(yo + 1) * row_in..(yo + 2) * row_in];
                            let r2 = &g_bytes[(yo + 2) * row_in..(yo + 3) * row_in];
                            if let Some(ring) = g_ring.as_mut() {
                                if r45_v2 {
                                    sc1_fill_g_ring_row_ext(
                                        eq_ref,
                                        eq_exp_ref,
                                        r2,
                                        &mut ring[(yo + 2) % 3],
                                        span,
                                    );
                                } else {
                                    for (h, slot) in ring[(yo + 2) % 3].iter_mut().enumerate() {
                                        let base = h << b;
                                        *slot = if r45_simd {
                                            sc1_dot_u8_preexp_ext(
                                                eq_ref,
                                                eq_exp_ref,
                                                &r2[base..base + span],
                                            )
                                        } else {
                                            E::dot_u8(eq_ref, &r2[base..base + span])
                                        };
                                    }
                                }
                            }
                            let (ga, gb, gc) = match g_ring.as_ref() {
                                Some(ring) => (
                                    Some(ring[yo % 3].as_slice()),
                                    Some(ring[(yo + 1) % 3].as_slice()),
                                    Some(ring[(yo + 2) % 3].as_slice()),
                                ),
                                None => (None, None, None),
                            };
                            let k_row = yo * row_out;
                            let f_first = eval_row_half(k_row, 0);
                            let f_last = eval_row_half(k_row, row_in - span);

                            if (yo & 1) == 0 {
                                accum_aligned(
                                    k_row,
                                    0,
                                    r0,
                                    Some(r2),
                                    ga,
                                    gc,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                accum_aligned(
                                    k_row,
                                    1,
                                    r1,
                                    None,
                                    gb,
                                    None,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                // Pair straddling rows `yo` (tail) and `yo + 1` (head).
                                let g0 = ga.map_or_else(
                                    || E::dot_u8(eq_ref, &r0[row_in - span..row_in]),
                                    |v| v[h_cnt - 1],
                                );
                                let g1 = gb.map_or_else(
                                    || E::dot_u8(eq_ref, &r1[..span]),
                                    |v| v[0],
                                );
                                let f2 = f_first.add(f_first).sub(f_last);
                                let g2 = g1.add(g1).sub(g0);
                                totals[0] = totals[0].add(f_last.mul(g0));
                                totals[1] = totals[1].add(f_first.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));

                                // Pair straddling rows `yo + 2` (tail) and `yo + 3` (head, f1 = 0).
                                let g0b = gc.map_or_else(
                                    || E::dot_u8(eq_ref, &r2[row_in - span..row_in]),
                                    |v| v[h_cnt - 1],
                                );
                                let g1b =
                                    eval_g_block_u8_ext(g_bytes, (yo + 3) * row_in, eq_ref);
                                let g2b = g1b.add(g1b).sub(g0b);
                                totals[0] = totals[0].add(f_last.mul(g0b));
                                totals[2] = totals[2].add(f_last.neg().mul(g2b));
                            } else {
                                accum_aligned(
                                    k_row,
                                    1,
                                    r0,
                                    Some(r2),
                                    ga,
                                    gc,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                accum_aligned(
                                    k_row,
                                    0,
                                    r1,
                                    None,
                                    gb,
                                    None,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                // Pair straddling rows `yo - 1` (tail, f0 = 0) and `yo` (head).
                                let g0a =
                                    eval_g_block_u8_ext(g_bytes, yo * row_in - span, eq_ref);
                                let g1a = ga.map_or_else(
                                    || E::dot_u8(eq_ref, &r0[..span]),
                                    |v| v[0],
                                );
                                let f2a = f_first.add(f_first);
                                let g2a = g1a.add(g1a).sub(g0a);
                                totals[1] = totals[1].add(f_first.mul(g1a));
                                totals[2] = totals[2].add(f2a.mul(g2a));

                                // Pair straddling rows `yo + 1` (tail) and `yo + 2` (head).
                                let g0 = gb.map_or_else(
                                    || E::dot_u8(eq_ref, &r1[row_in - span..row_in]),
                                    |v| v[h_cnt - 1],
                                );
                                let g1 = gc.map_or_else(
                                    || E::dot_u8(eq_ref, &r2[..span]),
                                    |v| v[0],
                                );
                                let f2 = f_first.add(f_first).sub(f_last);
                                let g2 = g1.add(g1).sub(g0);
                                totals[0] = totals[0].add(f_last.mul(g0));
                                totals[1] = totals[1].add(f_first.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        }
                        if cur_hi != usize::MAX {
                            let h = split_ref.hi[cur_hi];
                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                        }
                        totals
                    };

                    let workers = threads.min(h_out.max(1));
                    if workers <= 1 || active_pairs < 1024 {
                        eval_out_rows(0, h_out)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, h_out, eval_out_rows) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else {
                    let r45_simd = opts.r45_simd;
                    let r45_v2 = r45_simd && opts.r45_v2;
                    let eq_exp = if r45_simd { expand_eq_r_ext(eq_ref) } else { Vec::new() };
                    let eq_exp_ref = eq_exp.as_slice();
                    let simd_w = if r45_simd { sc1_r45_simd_width::<E>() } else { 0 };
                    let w_out = w_in - 2;
                    let h_out = h_in - 2;
                    let row_out = w_out * channels;
                    let lo_bits = split.lo_bits;
                    let mask = split.mask;
                    let g_limit = g_bytes.len().min(n_v);
                    let packed_bconv = if r45_v2 && blur_conv_lo.len() > span {
                        let t_pb = if prof_box { Some(std::time::Instant::now()) } else { None };
                        let pb = PackedBconvPairs::build(&blur_conv_lo, b, (row_in & 1) == 0);
                        if let Some(t) = t_pb {
                            tbl_d += t.elapsed();
                        }
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + (eq_r.len() + conv_lo_len + blur_conv_lo.len()) * elem
                                + pb.heap_bytes()
                                + if is_switch { 2 * dense_len * elem } else { 0 },
                        );
                        Some(pb)
                    } else {
                        None
                    };

                    let eval_pairs = |p_lo: usize,
                                      p_hi: usize,
                                      mut out0: Option<&mut [core::mem::MaybeUninit<E>]>,
                                      mut out1: Option<&mut [core::mem::MaybeUninit<E>]>|
                     -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        if p_lo >= p_hi {
                            return totals;
                        }
                        let mut j_cur = p_lo << pair_shift;
                        let mut y_cur = j_cur / row_in;
                        let mut xb_cur = j_cur - y_cur * row_in;
                        if r45_v2 {
                            let mut r5_acc = Sc1R5WorkerAcc::<E>::new();
                            let mut p = p_lo;
                            while p < p_hi {
                                if let Some(pb) = packed_bconv.as_ref() {
                                    if y_cur < h_in
                                        && xb_cur >= c2
                                        && xb_cur + pair_span <= row_out
                                        && j_cur + pair_span <= g_limit
                                    {
                                        let yo_lo = y_cur.saturating_sub(2);
                                        let yo_hi = y_cur.min(h_out - 1);
                                        let n_rows = yo_hi - yo_lo + 1;
                                        let mut run_pairs = ((row_out - xb_cur) >> pair_shift)
                                            .min(p_hi - p)
                                            .min((g_limit - j_cur) >> pair_shift);
                                        let mut hi_vals = [E::ZERO; 3];
                                        let mut lo_starts = [0usize; 3];
                                        for (idx, yo) in (yo_lo..=yo_hi).enumerate() {
                                            let k0 = yo * row_out + (xb_cur - c2);
                                            let lo0 = k0 & mask;
                                            let in_grp = if lo0 + pair_span - 1 + c2 <= mask {
                                                (mask + 1 - c2 - lo0) >> pair_shift
                                            } else {
                                                0
                                            };
                                            run_pairs = run_pairs.min(in_grp);
                                            hi_vals[idx] = split_ref.hi[k0 >> lo_bits];
                                            lo_starts[idx] = lo0;
                                        }
                                        if run_pairs >= 1 {
                                            let (r0_0, r1_0) = pb.slices_at(lo_starts[0], run_pairs);
                                            let (r0_1, r1_1) = if n_rows > 1 {
                                                pb.slices_at(lo_starts[1], run_pairs)
                                            } else {
                                                (r0_0, r1_0)
                                            };
                                            let (r0_2, r1_2) = if n_rows > 2 {
                                                pb.slices_at(lo_starts[2], run_pairs)
                                            } else {
                                                (r0_0, r1_0)
                                            };
                                            match (out0.as_deref_mut(), out1.as_deref_mut()) {
                                                (Some(s0), Some(s1)) => r5_acc.push_interior_run(
                                                    [r0_0, r0_1, r0_2],
                                                    [r1_0, r1_1, r1_2],
                                                    &hi_vals[..n_rows],
                                                    span,
                                                    &g_bytes[j_cur..j_cur + run_pairs * pair_span],
                                                    eq_ref,
                                                    eq_exp_ref,
                                                    Some(&mut s0[p - p_lo..p - p_lo + run_pairs]),
                                                    Some(&mut s1[p - p_lo..p - p_lo + run_pairs]),
                                                    run_pairs,
                                                ),
                                                _ => r5_acc.push_interior_run(
                                                    [r0_0, r0_1, r0_2],
                                                    [r1_0, r1_1, r1_2],
                                                    &hi_vals[..n_rows],
                                                    span,
                                                    &g_bytes[j_cur..j_cur + run_pairs * pair_span],
                                                    eq_ref,
                                                    eq_exp_ref,
                                                    None,
                                                    None,
                                                    run_pairs,
                                                ),
                                            }
                                            p += run_pairs;
                                            j_cur += run_pairs << pair_shift;
                                            xb_cur += run_pairs << pair_shift;
                                            continue;
                                        }
                                    }
                                }
                                let p_base = j_cur;
                                let f0 = eval_blur_half_block_at_ext_fast(
                                    w_in, h_in, channels, split_ref, bconv_ref, eq_ref, p_base,
                                    y_cur, xb_cur,
                                );
                                j_cur += span;
                                xb_cur += span;
                                while xb_cur >= row_in {
                                    xb_cur -= row_in;
                                    y_cur += 1;
                                }
                                let mid = j_cur;
                                let f1 = eval_blur_half_block_at_ext_fast(
                                    w_in, h_in, channels, split_ref, bconv_ref, eq_ref, mid, y_cur,
                                    xb_cur,
                                );
                                j_cur += span;
                                xb_cur += span;
                                while xb_cur >= row_in {
                                    xb_cur -= row_in;
                                    y_cur += 1;
                                }
                                if let (Some(s0), Some(s1)) =
                                    (out0.as_deref_mut(), out1.as_deref_mut())
                                {
                                    s0[p - p_lo].write(f0);
                                    s1[p - p_lo].write(f1);
                                }
                                if !(f0.is_zero() && f1.is_zero()) {
                                    let g0 = eval_g_block_u8_preexp_ext(
                                        g_bytes, p_base, eq_ref, eq_exp_ref,
                                    );
                                    let g1 = eval_g_block_u8_preexp_ext(
                                        g_bytes, mid, eq_ref, eq_exp_ref,
                                    );
                                    r5_acc.mac_scalar(f0, f1, g0, g1);
                                }
                                p += 1;
                            }
                            return r5_acc.finish();
                        }
                        if r45_simd {
                            let mut acc0 = E::ProdAcc::default();
                            let mut acc1 = E::ProdAcc::default();
                            let mut acc2 = E::ProdAcc::default();
                            let mut p = p_lo;
                            while p < p_hi {
                                if simd_w > 0
                                    && !bconv_ref.is_empty()
                                    && y_cur < h_in
                                    && xb_cur >= c2
                                    && xb_cur + simd_w * pair_span <= row_out
                                    && j_cur + simd_w * pair_span <= g_limit
                                    && p + simd_w <= p_hi
                                {
                                    let yo_lo = y_cur.saturating_sub(2);
                                    let yo_hi = y_cur.min(h_out - 1);
                                    let n_rows = yo_hi - yo_lo + 1;
                                    let mut run_pairs = ((row_out - xb_cur) >> pair_shift)
                                        .min(p_hi - p)
                                        .min((g_limit - j_cur) >> pair_shift);
                                    let mut hi_vals = [E::ZERO; 3];
                                    let mut lo_starts = [0usize; 3];
                                    for (idx, yo) in (yo_lo..=yo_hi).enumerate() {
                                        let k0 = yo * row_out + (xb_cur - c2);
                                        let lo0 = k0 & mask;
                                        let in_grp = if lo0 + pair_span - 1 + c2 <= mask {
                                            (mask + 1 - c2 - lo0) >> pair_shift
                                        } else {
                                            0
                                        };
                                        run_pairs = run_pairs.min(in_grp);
                                        hi_vals[idx] = split_ref.hi[k0 >> lo_bits];
                                        lo_starts[idx] = lo0;
                                    }
                                    let vec_pairs = run_pairs & !(simd_w - 1);
                                    if vec_pairs >= simd_w {
                                        let s = match (out0.as_deref_mut(), out1.as_deref_mut()) {
                                            (Some(s0), Some(s1)) => sc1_r5_interior_run_ext(
                                                bconv_ref,
                                                &hi_vals[..n_rows],
                                                &lo_starts[..n_rows],
                                                span,
                                                &g_bytes[j_cur..j_cur + vec_pairs * pair_span],
                                                eq_exp_ref,
                                                Some(&mut s0[p - p_lo..p - p_lo + vec_pairs]),
                                                Some(&mut s1[p - p_lo..p - p_lo + vec_pairs]),
                                                vec_pairs,
                                            ),
                                            _ => sc1_r5_interior_run_ext(
                                                bconv_ref,
                                                &hi_vals[..n_rows],
                                                &lo_starts[..n_rows],
                                                span,
                                                &g_bytes[j_cur..j_cur + vec_pairs * pair_span],
                                                eq_exp_ref,
                                                None,
                                                None,
                                                vec_pairs,
                                            ),
                                        };
                                        totals[0] = totals[0].add(s[0]);
                                        totals[1] = totals[1].add(s[1]);
                                        totals[2] = totals[2].add(s[2]);
                                        p += vec_pairs;
                                        j_cur += vec_pairs << pair_shift;
                                        xb_cur += vec_pairs << pair_shift;
                                        continue;
                                    }
                                }
                                let p_base = j_cur;
                                let f0 = eval_blur_half_block_at_ext_fast(
                                    w_in, h_in, channels, split_ref, bconv_ref, eq_ref, p_base,
                                    y_cur, xb_cur,
                                );
                                j_cur += span;
                                xb_cur += span;
                                while xb_cur >= row_in {
                                    xb_cur -= row_in;
                                    y_cur += 1;
                                }
                                let mid = j_cur;
                                let f1 = eval_blur_half_block_at_ext_fast(
                                    w_in, h_in, channels, split_ref, bconv_ref, eq_ref, mid, y_cur,
                                    xb_cur,
                                );
                                j_cur += span;
                                xb_cur += span;
                                while xb_cur >= row_in {
                                    xb_cur -= row_in;
                                    y_cur += 1;
                                }
                                if let (Some(s0), Some(s1)) =
                                    (out0.as_deref_mut(), out1.as_deref_mut())
                                {
                                    s0[p - p_lo].write(f0);
                                    s1[p - p_lo].write(f1);
                                }
                                if !(f0.is_zero() && f1.is_zero()) {
                                    let g0 = eval_g_block_u8_preexp_ext(
                                        g_bytes, p_base, eq_ref, eq_exp_ref,
                                    );
                                    let g1 = eval_g_block_u8_preexp_ext(
                                        g_bytes, mid, eq_ref, eq_exp_ref,
                                    );
                                    let f2 = f1.add(f1).sub(f0);
                                    let g2 = g1.add(g1).sub(g0);
                                    acc0.mac(f0, g0);
                                    acc1.mac(f1, g1);
                                    acc2.mac(f2, g2);
                                }
                                p += 1;
                            }
                            totals[0] = totals[0].add(acc0.reduce());
                            totals[1] = totals[1].add(acc1.reduce());
                            totals[2] = totals[2].add(acc2.reduce());
                            return totals;
                        }
                        for p in p_lo..p_hi {
                            let p_base = j_cur;
                            let f0 = eval_blur_half_block_at_ext(
                                w_in, h_in, channels, split_ref, bconv_ref, eq_ref, p_base, y_cur,
                                xb_cur,
                            );
                            j_cur += span;
                            xb_cur += span;
                            while xb_cur >= row_in {
                                xb_cur -= row_in;
                                y_cur += 1;
                            }
                            let mid = j_cur;
                            let f1 = eval_blur_half_block_at_ext(
                                w_in, h_in, channels, split_ref, bconv_ref, eq_ref, mid, y_cur,
                                xb_cur,
                            );
                            j_cur += span;
                            xb_cur += span;
                            while xb_cur >= row_in {
                                xb_cur -= row_in;
                                y_cur += 1;
                            }
                            if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut())
                            {
                                s0[p - p_lo].write(f0);
                                s1[p - p_lo].write(f1);
                            }
                            if !(f0.is_zero() && f1.is_zero()) {
                                let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                                let f2 = f1.add(f1).sub(f0);
                                let g2 = g1.add(g1).sub(g0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        }
                        totals
                    };

                    let workers = threads.min(active_pairs.max(1));
                    if !is_switch {
                        if workers <= 1 || active_pairs < 1024 {
                            eval_pairs(0, active_pairs, None, None)
                        } else {
                            let mut acc = [E::ZERO; 3];
                            for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                                eval_pairs(lo, hi, None, None)
                            }) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        }
                    } else {
                        let uninit_sw = opts.alloc_par;
                        let (s0_all, s1_all) = if uninit_sw {
                            (
                                &mut fa_cur.spare_capacity_mut()[..active_pairs],
                                &mut fa_1.spare_capacity_mut()[..active_pairs],
                            )
                        } else {
                            (
                                slice_as_uninit_mut(&mut fa_cur[..active_pairs]),
                                slice_as_uninit_mut(&mut fa_1[..active_pairs]),
                            )
                        };
                        let acc = if workers <= 1 || active_pairs < 256 {
                            eval_pairs(0, active_pairs, Some(s0_all), Some(s1_all))
                        } else {
                            let chunk = crate::pool::split_len(active_pairs, workers);
                            let mut acc = [E::ZERO; 3];
                            let items: Vec<(
                                &mut [core::mem::MaybeUninit<E>],
                                &mut [core::mem::MaybeUninit<E>],
                            )> = s0_all.chunks_mut(chunk).zip(s1_all.chunks_mut(chunk)).collect();
                            for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                                let lo = w * chunk;
                                let hi = lo + s0.len();
                                eval_pairs(lo, hi, Some(s0), Some(s1))
                            }) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        };
                        if uninit_sw {
                            zero_uninit_par(
                                &mut fa_cur.spare_capacity_mut()[active_pairs..alloc_len],
                                threads,
                            );
                            zero_uninit_par(
                                &mut fa_1.spare_capacity_mut()[active_pairs..alloc_len],
                                threads,
                            );
                            // SAFETY: `eval_pairs` wrote every element of `0..active_pairs` and
                            // `zero_uninit_par` initialized `active_pairs..alloc_len`.
                            unsafe {
                                fa_cur.set_len(alloc_len);
                                fa_1.set_len(alloc_len);
                            }
                        }
                        acc
                    }
                }
            }

            EditDesc::CropResize { .. } if !geom::sc1_crop_resize_fast_enabled() => {
                let (row_in, row_out, channels, ref y_tab, ref x_tab) =
                    *crop_resize_tables.as_ref().unwrap();
                let split_ref = &split;
                let eq_ref = &eq_r;
                let y_ref = y_tab.as_slice();
                let x_ref = x_tab.as_slice();
                let r0_round = challenges[0];

                const TILE_BYTES: usize = 8_192;
                let tile_pairs_max = (TILE_BYTES >> pair_shift).max(1);

                let workers = threads.min(active_pairs.max(1));
                let par_threshold = if is_switch { 256 } else { 1024 };
                let (actual_workers, per_worker_pairs) =
                    if workers <= 1 || active_pairs < par_threshold {
                        (1usize, active_pairs.min(tile_pairs_max))
                    } else {
                        let chunk = active_pairs.div_ceil(workers);
                        let used = active_pairs.div_ceil(chunk);
                        (used, chunk.min(tile_pairs_max))
                    };
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + eq_r.len() * elem
                        + actual_workers * (per_worker_pairs << pair_shift) * elem
                        + if is_switch { 2 * dense_len * elem } else { 0 },
                );

                let eval_pairs = |p_lo: usize,
                                  p_hi: usize,
                                  mut out0: Option<&mut [E]>,
                                  mut out1: Option<&mut [E]>|
                 -> [E; 3] {
                    let mut totals = [E::ZERO; 3];
                    if p_lo >= p_hi {
                        return totals;
                    }
                    let tile_len_cap = ((p_hi - p_lo).min(tile_pairs_max)) << pair_shift;
                    let mut q_tile = vec![E::ZERO; tile_len_cap];

                    let mut t_p = p_lo;
                    while t_p < p_hi {
                        let t_end = (t_p + tile_pairs_max).min(p_hi);
                        let t_pairs = t_end - t_p;
                        let t_byte_lo = t_p << pair_shift;
                        let t_byte_hi = (t_end << pair_shift).min(n_v);
                        let t_buf_len = t_pairs << pair_shift;
                        for slot in &mut q_tile[..t_buf_len] {
                            *slot = E::ZERO;
                        }

                        if t_byte_lo < t_byte_hi {
                            let y_lo = t_byte_lo / row_in;
                            let y_hi = (t_byte_hi - 1) / row_in;
                            let yp_lo = y_ref.partition_point(|&(_, y1, _, _)| y1 < y_lo);
                            let yp_hi = y_ref.partition_point(|&(y0, _, _, _)| y0 <= y_hi);

                            for yp in yp_lo..yp_hi {
                                let (y0, y1, wy0, wy1) = y_ref[yp];
                                let use_y0 = wy0 != 0 && y0 >= y_lo && y0 <= y_hi;
                                let use_y1 = wy1 != 0 && y1 >= y_lo && y1 <= y_hi;
                                if !use_y0 && !use_y1 {
                                    continue;
                                }
                                let r0 = y0 * row_in;
                                let r1 = y1 * row_in;
                                let k_row = yp * row_out;

                                let mut xp_lo = x_ref.len();
                                let mut xp_hi = 0usize;
                                if use_y0 {
                                    let lo0 = x_ref.partition_point(|&(_, x1c, _, _)| {
                                        r0 + x1c + channels <= t_byte_lo
                                    });
                                    let hi0 = x_ref.partition_point(|&(x0c, _, _, _)| {
                                        r0 + x0c < t_byte_hi
                                    });
                                    xp_lo = xp_lo.min(lo0);
                                    xp_hi = xp_hi.max(hi0);
                                }
                                if use_y1 {
                                    let lo1 = x_ref.partition_point(|&(_, x1c, _, _)| {
                                        r1 + x1c + channels <= t_byte_lo
                                    });
                                    let hi1 = x_ref.partition_point(|&(x0c, _, _, _)| {
                                        r1 + x0c < t_byte_hi
                                    });
                                    xp_lo = xp_lo.min(lo1);
                                    xp_hi = xp_hi.max(hi1);
                                }
                                if xp_lo >= xp_hi {
                                    continue;
                                }

                                for xp in xp_lo..xp_hi {
                                    let (x0c, x1c, wx0, wx1) = x_ref[xp];
                                    let b00 = r0 + x0c;
                                    let b10 = r0 + x1c;
                                    let b01 = r1 + x0c;
                                    let b11 = r1 + x1c;
                                    let hit0 =
                                        use_y0 && b10 + channels > t_byte_lo && b00 < t_byte_hi;
                                    let hit1 =
                                        use_y1 && b11 + channels > t_byte_lo && b01 < t_byte_hi;
                                    if !hit0 && !hit1 {
                                        continue;
                                    }
                                    let f00 = if hit0 {
                                        F::from_u64(wx0 * wy0)
                                    } else {
                                        F::ZERO
                                    };
                                    let f10 = if hit0 {
                                        F::from_u64(wx1 * wy0)
                                    } else {
                                        F::ZERO
                                    };
                                    let f01 = if hit1 {
                                        F::from_u64(wx0 * wy1)
                                    } else {
                                        F::ZERO
                                    };
                                    let f11 = if hit1 {
                                        F::from_u64(wx1 * wy1)
                                    } else {
                                        F::ZERO
                                    };
                                    let k_base = k_row + xp * channels;
                                    for c in 0..channels {
                                        let ew = split_ref.eval(k_base + c);
                                        if f00.0 != 0 {
                                            let j = b00 + c;
                                            if j >= t_byte_lo && j < t_byte_hi {
                                                let idx = j - t_byte_lo;
                                                q_tile[idx] = q_tile[idx].add(ew.mul_f(f00));
                                            }
                                        }
                                        if f10.0 != 0 {
                                            let j = b10 + c;
                                            if j >= t_byte_lo && j < t_byte_hi {
                                                let idx = j - t_byte_lo;
                                                q_tile[idx] = q_tile[idx].add(ew.mul_f(f10));
                                            }
                                        }
                                        if f01.0 != 0 {
                                            let j = b01 + c;
                                            if j >= t_byte_lo && j < t_byte_hi {
                                                let idx = j - t_byte_lo;
                                                q_tile[idx] = q_tile[idx].add(ew.mul_f(f01));
                                            }
                                        }
                                        if f11.0 != 0 {
                                            let j = b11 + c;
                                            if j >= t_byte_lo && j < t_byte_hi {
                                                let idx = j - t_byte_lo;
                                                q_tile[idx] = q_tile[idx].add(ew.mul_f(f11));
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if b == 1 {
                            for local in 0..t_pairs {
                                let p = t_p + local;
                                let base_local = local << 2;
                                let q0 = q_tile[base_local];
                                let q1 = q_tile[base_local + 1];
                                let q2 = q_tile[base_local + 2];
                                let q3 = q_tile[base_local + 3];
                                let f0 = if q0.is_zero() && q1.is_zero() {
                                    E::ZERO
                                } else {
                                    q0.add(r0_round.mul(q1.sub(q0)))
                                };
                                let f1 = if q2.is_zero() && q3.is_zero() {
                                    E::ZERO
                                } else {
                                    q2.add(r0_round.mul(q3.sub(q2)))
                                };
                                if !(f0.is_zero() && f1.is_zero()) {
                                    let p_base = p << 2;
                                    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                    let g1 = eval_g_block_u8_ext(g_bytes, p_base + 2, eq_ref);
                                    let f2 = f1.add(f1).sub(f0);
                                    let g2 = g1.add(g1).sub(g0);
                                    totals[0] = totals[0].add(f0.mul(g0));
                                    totals[1] = totals[1].add(f1.mul(g1));
                                    totals[2] = totals[2].add(f2.mul(g2));
                                }
                            }
                        } else {
                            for local in 0..t_pairs {
                                let p = t_p + local;
                                let base_local = local << pair_shift;
                                let mut f0 = E::ZERO;
                                let mut f1 = E::ZERO;
                                for s in 0..span {
                                    let q0 = q_tile[base_local + s];
                                    if !q0.is_zero() {
                                        f0 = f0.add(q0.mul(eq_ref[s]));
                                    }
                                    let q1 = q_tile[base_local + span + s];
                                    if !q1.is_zero() {
                                        f1 = f1.add(q1.mul(eq_ref[s]));
                                    }
                                }
                                if let (Some(s0), Some(s1)) =
                                    (out0.as_deref_mut(), out1.as_deref_mut())
                                {
                                    s0[p - p_lo] = f0;
                                    s1[p - p_lo] = f1;
                                }
                                if !(f0.is_zero() && f1.is_zero()) {
                                    let p_base = p << pair_shift;
                                    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                    let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_ref);
                                    let f2 = f1.add(f1).sub(f0);
                                    let g2 = g1.add(g1).sub(g0);
                                    totals[0] = totals[0].add(f0.mul(g0));
                                    totals[1] = totals[1].add(f1.mul(g1));
                                    totals[2] = totals[2].add(f2.mul(g2));
                                }
                            }
                        }

                        t_p = t_end;
                    }
                    totals
                };

                if !is_switch {
                    if workers <= 1 || active_pairs < 1024 {
                        eval_pairs(0, active_pairs, None, None)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                            eval_pairs(lo, hi, None, None)
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if workers <= 1 || active_pairs < 256 {
                    eval_pairs(
                        0,
                        active_pairs,
                        Some(&mut fa_cur[..active_pairs]),
                        Some(&mut fa_1[..active_pairs]),
                    )
                } else {
                    let chunk = crate::pool::split_len(active_pairs, workers);
                    let mut acc = [E::ZERO; 3];
                    let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                        .chunks_mut(chunk)
                        .zip(fa_1[..active_pairs].chunks_mut(chunk))
                        .collect();
                    for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                        let lo = w * chunk;
                        let hi = lo + s0.len();
                        eval_pairs(lo, hi, Some(s0), Some(s1))
                    }) {
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                        acc[2] = acc[2].add(p[2]);
                    }
                    acc
                }
            }

            // `CropResize` tables hold absolute input rows and byte offsets, so the full-frame
            // `Resize` rounds apply unchanged; input rows outside the crop carry no taps.
            EditDesc::Resize { h_in, .. } | EditDesc::CropResize { h_in, .. } => {
                let (row_in, row_out, channels, ref y_tab, ref x_tab) =
                    *resize_tables.as_ref().or(crop_resize_tables.as_ref()).unwrap();
                let split_ref = &split;
                let eq_ref = &eq_r;
                let y_ref = y_tab.as_slice();
                let x_ref = x_tab.as_slice();
                let r0_round = challenges[0];
                let lo_bits = split.lo_bits;
                let mask = split.mask;
                let fast_resize = sc1_resize_fast_enabled();
                let g_span = 1usize << (row_in.trailing_zeros() as usize).min(b);
                let num_phases = span / g_span;
                let dx_max = x_ref.len().saturating_sub(1);

                if fast_resize
                    && g_bytes.len() >= n_v
                    && ((b == 1 && !is_switch && row_in % 4 == 0 && dx_max <= 4096)
                        || (b >= 2 && g_span >= 4 && num_phases <= 4))
                {
                    let h_out = y_ref.len();
                    let dy_small = h_out.saturating_sub(1) <= 2048;

                    if !is_switch && b == 1 {
                        // Round 1 exact bilinear sum-swap: expand `eq_r[s] * eq_r[s']` into the
                        // three symmetric products `(e0^2, e0*e1, e1^2)` so every output pixel
                        // contributes only 19-bit non-negative `u32` weights (`<= dx * 255 < 2^20`)
                        // evaluated via `E::dot_u32x3_20bit` with zero per-pixel `E::mul`.
                        let e0 = eq_ref[0];
                        let e1 = eq_ref[1];
                        let c00 = e0.mul(e0);
                        let c01 = e0.mul(e1);
                        let c11 = e1.mul(e1);
                        let mut x_r1: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(row_out);
                        for &(x0c, x1c, wx0, wx1) in x_ref {
                            for c in 0..channels {
                                x_r1.push((
                                    (x0c + c) as u32,
                                    (x1c + c) as u32,
                                    wx0 as u32,
                                    wx1 as u32,
                                ));
                            }
                        }
                        let x_r1_ref = x_r1.as_slice();
                        let block_w = (mask + 1).min(row_out);
                        let workers = threads.min(h_out.max(1));
                        let actual_workers = if workers <= 1 || active_pairs < 1024 {
                            1
                        } else {
                            let chunk = h_out.div_ceil(workers);
                            h_out.div_ceil(chunk)
                        };
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + eq_r.len() * elem
                                + x_r1.len() * core::mem::size_of::<(u32, u32, u32, u32)>()
                                + actual_workers * 9 * block_w * core::mem::size_of::<u32>(),
                        );

                        let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                            let mut totals = [E::ZERO; 3];
                            let mut a00 = vec![0u32; block_w];
                            let mut a01 = vec![0u32; block_w];
                            let mut a11 = vec![0u32; block_w];
                            let mut b00 = vec![0u32; block_w];
                            let mut b01 = vec![0u32; block_w];
                            let mut b11 = vec![0u32; block_w];
                            let mut c00_b = vec![0u32; block_w];
                            let mut c01_b = vec![0u32; block_w];
                            let mut c11_b = vec![0u32; block_w];

                            for yp in yp_lo..yp_hi {
                                let (y0, y1, wy0, wy1) = y_ref[yp];
                                let r0 = &g_bytes[y0 * row_in..(y0 + 1) * row_in];
                                let r1 = &g_bytes[y1 * row_in..(y1 + 1) * row_in];
                                let k_row = yp * row_out;
                                let mut off = 0usize;
                                while off < row_out {
                                    let k0 = k_row + off;
                                    let hi = k0 >> lo_bits;
                                    let lo0 = k0 & mask;
                                    let seg = (row_out - off).min((mask + 1) - lo0);
                                    let q = &split_ref.lo[lo0..lo0 + seg];
                                    let h = split_ref.hi[hi];
                                    let x_seg = &x_r1_ref[off..off + seg];
                                    for (row, wy) in [(r0, wy0), (r1, wy1)] {
                                        if wy == 0 {
                                            continue;
                                        }
                                        for (t, &(j0u, j1u, w0, w1)) in x_seg.iter().enumerate() {
                                            let (mut va00, mut va01, mut va11) = (0u32, 0u32, 0u32);
                                            let (mut vb00, mut vb01, mut vb11) = (0u32, 0u32, 0u32);
                                            let (mut vc00, mut vc01, mut vc11) = (0u32, 0u32, 0u32);
                                            for (ju, w) in [(j0u, w0), (j1u, w1)] {
                                                let j = ju as usize;
                                                let pb = j & !3;
                                                let v0 = row[pb] as u32;
                                                let v1 = row[pb + 1] as u32;
                                                let v2 = row[pb + 2] as u32;
                                                let v3 = row[pb + 3] as u32;
                                                match j & 3 {
                                                    0 => {
                                                        va00 += w * v0;
                                                        va01 += w * v1;
                                                        vc00 += w * v2;
                                                        vc01 += w * v3;
                                                    }
                                                    1 => {
                                                        va01 += w * v0;
                                                        va11 += w * v1;
                                                        vc01 += w * v2;
                                                        vc11 += w * v3;
                                                    }
                                                    2 => {
                                                        vb00 += w * v2;
                                                        vb01 += w * v3;
                                                        vc00 += w * v0;
                                                        vc01 += w * v1;
                                                    }
                                                    _ => {
                                                        vb01 += w * v2;
                                                        vb11 += w * v3;
                                                        vc01 += w * v0;
                                                        vc11 += w * v1;
                                                    }
                                                }
                                            }
                                            a00[t] = va00;
                                            a01[t] = va01;
                                            a11[t] = va11;
                                            b00[t] = vb00;
                                            b01[t] = vb01;
                                            b11[t] = vb11;
                                            c00_b[t] = vc00;
                                            c01_b[t] = vc01;
                                            c11_b[t] = vc11;
                                        }
                                        let [da00, da01, da11] = E::dot_u32x3_20bit(
                                            q,
                                            &a00[..seg],
                                            &a01[..seg],
                                            &a11[..seg],
                                        );
                                        let [db00, db01, db11] = E::dot_u32x3_20bit(
                                            q,
                                            &b00[..seg],
                                            &b01[..seg],
                                            &b11[..seg],
                                        );
                                        let [dc00, dc01, dc11] = E::dot_u32x3_20bit(
                                            q,
                                            &c00_b[..seg],
                                            &c01_b[..seg],
                                            &c11_b[..seg],
                                        );
                                        let s0 =
                                            da00.mul(c00).add(da01.mul(c01)).add(da11.mul(c11));
                                        let s1 =
                                            db00.mul(c00).add(db01.mul(c01)).add(db11.mul(c11));
                                        let sc =
                                            dc00.mul(c00).add(dc01.mul(c01)).add(dc11.mul(c11));
                                        let s1_2 = s1.add(s1);
                                        let s2 = s1_2.add(s1_2).add(s0).sub(sc.add(sc));
                                        let scale = h.mul_f(F::from_u64(wy));
                                        totals[0] = totals[0].add(scale.mul(s0));
                                        totals[1] = totals[1].add(scale.mul(s1));
                                        totals[2] = totals[2].add(scale.mul(s2));
                                    }
                                    off += seg;
                                }
                            }
                            totals
                        };

                        if workers <= 1 || active_pairs < 1024 {
                            eval_rows(0, h_out)
                        } else {
                            let mut acc = [E::ZERO; 3];
                            for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        }
                    } else {
                        // Rounds `b >= 2` (and switchover `b = k_switch - 1`): factor
                        // `eq_r = eq_r_hi (x) eq_r_lo` at `g_span = gcd(row_in, span)` so every
                        // output row scatters once per `cur_hi` segment into compact non-zero
                        // `g_span`-blocks using lazy `E::ProdAcc` (2-register sliding accumulator
                        // when monotonic, covering all downscales with zero `r_lo` heap array).
                        let g_span_shift = g_span.trailing_zeros() as usize;
                        let g_mask = g_span - 1;
                        let ph_bits = b - g_span_shift;
                        let ph_mask = num_phases - 1;
                        let eq_r_lo = if num_phases == 1 {
                            eq_r.clone()
                        } else {
                            eq_table_ext(&challenges[..g_span_shift])
                        };
                        let eq_r_hi = if num_phases == 1 {
                            vec![E::ONE]
                        } else {
                            eq_table_ext(&challenges[g_span_shift..b])
                        };
                        let eq_r_hi_ref = eq_r_hi.as_slice();
                        let m_row_len = row_in >> g_span_shift;
                        let mut x_pre_g: Vec<(u32, u32, E, E)> = Vec::with_capacity(row_out);
                        for &(x0c, x1c, wx0, wx1) in x_ref {
                            let f_wx0 = F::from_u64(wx0);
                            let f_wx1 = F::from_u64(wx1);
                            for c in 0..channels {
                                let s0 = x0c + c;
                                let m0 = s0 >> g_span_shift;
                                let e0 = eq_r_lo[s0 & g_mask].mul_f(f_wx0);
                                let s1 = x1c + c;
                                let m1 = s1 >> g_span_shift;
                                let e1 = eq_r_lo[s1 & g_mask].mul_f(f_wx1);
                                if m0 == m1 {
                                    x_pre_g.push((m0 as u32, u32::MAX, e0.add(e1), E::ZERO));
                                } else if wx1 == 0 {
                                    x_pre_g.push((m0 as u32, u32::MAX, e0, E::ZERO));
                                } else if wx0 == 0 {
                                    x_pre_g.push((m1 as u32, u32::MAX, e1, E::ZERO));
                                } else {
                                    x_pre_g.push((m0 as u32, m1 as u32, e0, e1));
                                }
                            }
                        }
                        let is_mono = x_pre_g.windows(2).all(|w| w[0].0 <= w[1].0)
                            && x_pre_g
                                .iter()
                                .all(|&(b0, b1, _, _)| b1 == u32::MAX || b1 == b0 + 1);
                        let x_pre_ref = x_pre_g.as_slice();
                        let x_pre_bytes =
                            x_pre_g.len() * core::mem::size_of::<(u32, u32, E, E)>();

                        let scatter_segment = |eq_lo_seg: &[E],
                                               xp_seg: &[(u32, u32, E, E)],
                                               out_buf: &mut Vec<(u32, E)>,
                                               acc_buf: &mut [E]| {
                            out_buf.clear();
                            if is_mono {
                                let mut cur_m = usize::MAX;
                                let mut acc0 = E::ZERO;
                                let mut acc1 = E::ZERO;
                                let mut has1 = false;
                                for (&e_lo, &(b0, b1, e0, e1)) in
                                    eq_lo_seg.iter().zip(xp_seg.iter())
                                {
                                    let m0 = b0 as usize;
                                    if m0 != cur_m {
                                        if cur_m != usize::MAX {
                                            if !acc0.is_zero() {
                                                out_buf.push((cur_m as u32, acc0));
                                            }
                                            if m0 == cur_m + 1 {
                                                acc0 = acc1;
                                                acc1 = E::ZERO;
                                                has1 = false;
                                            } else {
                                                if has1 && !acc1.is_zero() {
                                                    out_buf.push(((cur_m + 1) as u32, acc1));
                                                }
                                                acc0 = E::ZERO;
                                                acc1 = E::ZERO;
                                                has1 = false;
                                            }
                                        }
                                        cur_m = m0;
                                    }
                                    acc0 = acc0.add(e_lo.mul(e0));
                                    if b1 != u32::MAX {
                                        acc1 = acc1.add(e_lo.mul(e1));
                                        has1 = true;
                                    }
                                }
                                if cur_m != usize::MAX {
                                    if !acc0.is_zero() {
                                        out_buf.push((cur_m as u32, acc0));
                                    }
                                    if has1 && !acc1.is_zero() {
                                        out_buf.push(((cur_m + 1) as u32, acc1));
                                    }
                                }
                            } else {
                                let mut d_lo = m_row_len;
                                let mut d_hi = 0usize;
                                for (&e_lo, &(b0, b1, e0, e1)) in
                                    eq_lo_seg.iter().zip(xp_seg.iter())
                                {
                                    let m0 = b0 as usize;
                                    acc_buf[m0] = acc_buf[m0].add(e_lo.mul(e0));
                                    d_lo = d_lo.min(m0);
                                    d_hi = d_hi.max(m0 + 1);
                                    if b1 != u32::MAX {
                                        let m1 = b1 as usize;
                                        acc_buf[m1] = acc_buf[m1].add(e_lo.mul(e1));
                                        d_lo = d_lo.min(m1);
                                        d_hi = d_hi.max(m1 + 1);
                                    }
                                }
                                if d_lo < d_hi {
                                    for (m, slot) in
                                        (d_lo..d_hi).zip(acc_buf[d_lo..d_hi].iter_mut())
                                    {
                                        let v = *slot;
                                        *slot = E::ZERO;
                                        if !v.is_zero() {
                                            out_buf.push((m as u32, v));
                                        }
                                    }
                                }
                            }
                        };

                        let eval_g_2row = |r_g0: &[u8],
                                           r_g1: &[u8],
                                           wy0: u64,
                                           wy1: u64,
                                           f_wy0: F,
                                           f_wy1: F,
                                           xb: usize|
                         -> (E, E) {
                            if wy0 == 0 {
                                (
                                    E::dot_u8(eq_ref, &r_g1[xb..xb + span]).mul_f(f_wy1),
                                    E::dot_u8(eq_ref, &r_g1[xb + span..xb + pair_span])
                                        .mul_f(f_wy1),
                                )
                            } else if wy1 == 0 {
                                (
                                    E::dot_u8(eq_ref, &r_g0[xb..xb + span]).mul_f(f_wy0),
                                    E::dot_u8(eq_ref, &r_g0[xb + span..xb + pair_span])
                                        .mul_f(f_wy0),
                                )
                            } else if span <= 4 {
                                let mut a0 = E::Acc::ZERO;
                                let mut a1 = E::Acc::ZERO;
                                for s in 0..span {
                                    let v0 = wy0 * (r_g0[xb + s] as u64)
                                        + wy1 * (r_g1[xb + s] as u64);
                                    let v1 = wy0 * (r_g0[xb + span + s] as u64)
                                        + wy1 * (r_g1[xb + span + s] as u64);
                                    a0.mac_small(eq_ref[s], v0);
                                    a1.mac_small(eq_ref[s], v1);
                                }
                                (a0.reduce(), a1.reduce())
                            } else if dy_small {
                                let w0 = wy0 as u32;
                                let w1 = wy1 as u32;
                                match span {
                                    8 => {
                                        let mut v0 = [0u32; 8];
                                        let mut v1 = [0u32; 8];
                                        for s in 0..8 {
                                            v0[s] = w0 * (r_g0[xb + s] as u32)
                                                + w1 * (r_g1[xb + s] as u32);
                                            v1[s] = w0 * (r_g0[xb + 8 + s] as u32)
                                                + w1 * (r_g1[xb + 8 + s] as u32);
                                        }
                                        (
                                            E::dot_u32_20bit(eq_ref, &v0),
                                            E::dot_u32_20bit(eq_ref, &v1),
                                        )
                                    }
                                    _ => {
                                        let mut v0 = [0u32; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                        let mut v1 = [0u32; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                        for s in 0..span {
                                            v0[s] = w0 * (r_g0[xb + s] as u32)
                                                + w1 * (r_g1[xb + s] as u32);
                                            v1[s] = w0 * (r_g0[xb + span + s] as u32)
                                                + w1 * (r_g1[xb + span + s] as u32);
                                        }
                                        (
                                            E::dot_u32_20bit(eq_ref, &v0[..span]),
                                            E::dot_u32_20bit(eq_ref, &v1[..span]),
                                        )
                                    }
                                }
                            } else {
                                let g0 = E::dot_u8(eq_ref, &r_g0[xb..xb + span])
                                    .mul_f(f_wy0)
                                    .add(E::dot_u8(eq_ref, &r_g1[xb..xb + span]).mul_f(f_wy1));
                                let g1 = E::dot_u8(eq_ref, &r_g0[xb + span..xb + pair_span])
                                    .mul_f(f_wy0)
                                    .add(
                                        E::dot_u8(eq_ref, &r_g1[xb + span..xb + pair_span])
                                            .mul_f(f_wy1),
                                    );
                                (g0, g1)
                            }
                        };

                        if !is_switch {
                            let workers = threads.min(h_out.max(1));
                            let actual_workers = if workers <= 1 || active_pairs < 1024 {
                                1
                            } else {
                                let chunk = h_out.div_ceil(workers);
                                h_out.div_ceil(chunk)
                            };
                            let worker_scratch = m_row_len * core::mem::size_of::<(u32, E)>()
                                + if is_mono { 0 } else { m_row_len * elem };
                            peak_table_bytes = peak_table_bytes.max(
                                eq_w_bytes
                                    + eq_r.len() * elem
                                    + x_pre_bytes
                                    + actual_workers * worker_scratch,
                            );
                            let pair_aligned = row_in % pair_span == 0;

                            let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                                let mut totals = [E::ZERO; 3];
                                let mut out_buf: Vec<(u32, E)> = Vec::with_capacity(m_row_len);
                                let mut acc_buf: Vec<E> = if is_mono {
                                    Vec::new()
                                } else {
                                    vec![E::ZERO; m_row_len]
                                };

                                if pair_aligned {
                                    for yp in yp_lo..yp_hi {
                                        let (y0, y1, wy0, wy1) = y_ref[yp];
                                        let r_g0 = &g_bytes[y0 * row_in..(y0 + 1) * row_in];
                                        let r_g1 = &g_bytes[y1 * row_in..(y1 + 1) * row_in];
                                        let f_wy0 = F::from_u64(wy0);
                                        let f_wy1 = F::from_u64(wy1);
                                        let k_row = yp * row_out;
                                        let mut off = 0usize;
                                        while off < row_out {
                                            let k0 = k_row + off;
                                            let hi = k0 >> lo_bits;
                                            let lo0 = k0 & mask;
                                            let seg = (row_out - off).min((mask + 1) - lo0);
                                            scatter_segment(
                                                &split_ref.lo[lo0..lo0 + seg],
                                                &x_pre_ref[off..off + seg],
                                                &mut out_buf,
                                                &mut acc_buf,
                                            );
                                            if !out_buf.is_empty() {
                                                let (mut s0, mut s1, mut s2) = (
                                                    E::ProdAcc::default(),
                                                    E::ProdAcc::default(),
                                                    E::ProdAcc::default(),
                                                );
                                                let mut i = 0usize;
                                                while i < out_buf.len() {
                                                    let (h_idx, val) = out_buf[i];
                                                    let px = (h_idx as usize) >> 1;
                                                    let (f0, f1) = if (h_idx & 1) == 0 {
                                                        if i + 1 < out_buf.len()
                                                            && out_buf[i + 1].0 == h_idx + 1
                                                        {
                                                            let v1 = out_buf[i + 1].1;
                                                            i += 2;
                                                            (val, v1)
                                                        } else {
                                                            i += 1;
                                                            (val, E::ZERO)
                                                        }
                                                    } else {
                                                        i += 1;
                                                        (E::ZERO, val)
                                                    };
                                                    let (g0, g1) = eval_g_2row(
                                                        r_g0,
                                                        r_g1,
                                                        wy0,
                                                        wy1,
                                                        f_wy0,
                                                        f_wy1,
                                                        px << pair_shift,
                                                    );
                                                    let f2 = f1.add(f1).sub(f0);
                                                    let g2 = g1.add(g1).sub(g0);
                                                    s0.mac(f0, g0);
                                                    s1.mac(f1, g1);
                                                    s2.mac(f2, g2);
                                                }
                                                let h = split_ref.hi[hi];
                                                totals[0] = totals[0].add(h.mul(s0.reduce()));
                                                totals[1] = totals[1].add(h.mul(s1.reduce()));
                                                totals[2] = totals[2].add(h.mul(s2.reduce()));
                                            }
                                            off += seg;
                                        }
                                    }
                                } else {
                                    let flush_one_row =
                                        |y: usize,
                                         scale: E,
                                         out_buf: &[(u32, E)],
                                         totals: &mut [E; 3]| {
                                            let y_g = (y * row_in) >> g_span_shift;
                                            let (mut s0, mut s1, mut s2) = (
                                                E::ProdAcc::default(),
                                                E::ProdAcc::default(),
                                                E::ProdAcc::default(),
                                            );
                                            let mut cur_gp = usize::MAX;
                                            let mut f0 = E::ZERO;
                                            let mut f1 = E::ZERO;
                                            for &(m, val) in out_buf {
                                                let gm = y_g + (m as usize);
                                                let gh = gm >> ph_bits;
                                                let gp = gh >> 1;
                                                let contrib = if num_phases == 1 {
                                                    val
                                                } else {
                                                    val.mul(eq_r_hi_ref[gm & ph_mask])
                                                };
                                                if gp != cur_gp {
                                                    if cur_gp != usize::MAX
                                                        && !(f0.is_zero() && f1.is_zero())
                                                    {
                                                        let p_base = cur_gp << pair_shift;
                                                        let g0 = eval_g_block_u8_ext(
                                                            g_bytes, p_base, eq_ref,
                                                        );
                                                        let g1 = eval_g_block_u8_ext(
                                                            g_bytes,
                                                            p_base + span,
                                                            eq_ref,
                                                        );
                                                        let f2 = f1.add(f1).sub(f0);
                                                        let g2 = g1.add(g1).sub(g0);
                                                        s0.mac(f0, g0);
                                                        s1.mac(f1, g1);
                                                        s2.mac(f2, g2);
                                                    }
                                                    cur_gp = gp;
                                                    f0 = E::ZERO;
                                                    f1 = E::ZERO;
                                                }
                                                if (gh & 1) == 0 {
                                                    f0 = f0.add(contrib);
                                                } else {
                                                    f1 = f1.add(contrib);
                                                }
                                            }
                                            if cur_gp != usize::MAX
                                                && !(f0.is_zero() && f1.is_zero())
                                            {
                                                let p_base = cur_gp << pair_shift;
                                                let g0 =
                                                    eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                                let g1 = eval_g_block_u8_ext(
                                                    g_bytes,
                                                    p_base + span,
                                                    eq_ref,
                                                );
                                                let f2 = f1.add(f1).sub(f0);
                                                let g2 = g1.add(g1).sub(g0);
                                                s0.mac(f0, g0);
                                                s1.mac(f1, g1);
                                                s2.mac(f2, g2);
                                            }
                                            totals[0] = totals[0].add(scale.mul(s0.reduce()));
                                            totals[1] = totals[1].add(scale.mul(s1.reduce()));
                                            totals[2] = totals[2].add(scale.mul(s2.reduce()));
                                        };

                                    for yp in yp_lo..yp_hi {
                                        let (y0, y1, wy0, wy1) = y_ref[yp];
                                        let f_wy0 = F::from_u64(wy0);
                                        let f_wy1 = F::from_u64(wy1);
                                        let k_row = yp * row_out;
                                        let mut off = 0usize;
                                        while off < row_out {
                                            let k0 = k_row + off;
                                            let hi = k0 >> lo_bits;
                                            let lo0 = k0 & mask;
                                            let seg = (row_out - off).min((mask + 1) - lo0);
                                            scatter_segment(
                                                &split_ref.lo[lo0..lo0 + seg],
                                                &x_pre_ref[off..off + seg],
                                                &mut out_buf,
                                                &mut acc_buf,
                                            );
                                            if !out_buf.is_empty() {
                                                let h = split_ref.hi[hi];
                                                if wy0 != 0 {
                                                    flush_one_row(
                                                        y0,
                                                        h.mul_f(f_wy0),
                                                        &out_buf,
                                                        &mut totals,
                                                    );
                                                }
                                                if wy1 != 0 {
                                                    flush_one_row(
                                                        y1,
                                                        h.mul_f(f_wy1),
                                                        &out_buf,
                                                        &mut totals,
                                                    );
                                                }
                                            }
                                            off += seg;
                                        }
                                    }
                                }
                                totals
                            };

                            if workers <= 1 || active_pairs < 1024 {
                                eval_rows(0, h_out)
                            } else {
                                let mut acc = [E::ZERO; 3];
                                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                                    acc[0] = acc[0].add(p[0]);
                                    acc[1] = acc[1].add(p[1]);
                                    acc[2] = acc[2].add(p[2]);
                                }
                                acc
                            }
                        } else {
                            // Switchover round (`is_switch`): partition input rows on pair-aligned
                            // boundaries (`row_step = pair_span / gcd(row_in, pair_span)`) so each
                            // worker owns disjoint `(fa_cur, fa_1)` slices, scatters once per
                            // `cur_hi` segment at `g_span` granularity, and distributes to `y0`/`y1`.
                            let g_pair =
                                1usize << (row_in.trailing_zeros() as usize).min(pair_shift);
                            let row_step = pair_span / g_pair;
                            let n_groups = h_in.div_ceil(row_step);
                            let workers = threads.min(n_groups.max(1));
                            let actual_workers = if workers <= 1 || active_pairs < 256 {
                                1
                            } else {
                                let g_per = crate::pool::split_len(n_groups, workers);
                                n_groups.div_ceil(g_per)
                            };
                            let worker_scratch = m_row_len * core::mem::size_of::<(u32, E)>()
                                + if is_mono { 0 } else { m_row_len * elem };
                            peak_table_bytes = peak_table_bytes.max(
                                eq_w_bytes
                                    + eq_r.len() * elem
                                    + x_pre_bytes
                                    + 2 * alloc_len * elem
                                    + actual_workers * worker_scratch,
                            );

                            let eval_in_rows = |y_lo: usize,
                                                y_hi: usize,
                                                p_lo: usize,
                                                out0: &mut [E],
                                                out1: &mut [E]|
                             -> [E; 3] {
                                let mut out_buf: Vec<(u32, E)> = Vec::with_capacity(m_row_len);
                                let mut acc_buf: Vec<E> = if is_mono {
                                    Vec::new()
                                } else {
                                    vec![E::ZERO; m_row_len]
                                };
                                let yp_lo = y_ref.partition_point(|&(_, y1, _, _)| y1 < y_lo);
                                let yp_hi = y_ref.partition_point(|&(y0, _, _, _)| y0 < y_hi);

                                let scatter_out_g = |y: usize,
                                                     base_scale: E,
                                                     out_buf: &[(u32, E)],
                                                     out0: &mut [E],
                                                     out1: &mut [E]| {
                                    let y_g = (y * row_in) >> g_span_shift;
                                    let mut scales = [E::ZERO; 4];
                                    for ph in 0..num_phases {
                                        scales[ph] = if num_phases == 1 {
                                            base_scale
                                        } else {
                                            base_scale.mul(eq_r_hi_ref[ph])
                                        };
                                    }
                                    for &(m, val) in out_buf {
                                        let gm = y_g + (m as usize);
                                        let gh = gm >> ph_bits;
                                        let local_p = (gh >> 1) - p_lo;
                                        let prod = val.mul(scales[gm & ph_mask]);
                                        if (gh & 1) == 0 {
                                            out0[local_p] = out0[local_p].add(prod);
                                        } else {
                                            out1[local_p] = out1[local_p].add(prod);
                                        }
                                    }
                                };

                                for yp in yp_lo..yp_hi {
                                    let (y0, y1, wy0, wy1) = y_ref[yp];
                                    let use_y0 = wy0 != 0 && y0 >= y_lo && y0 < y_hi;
                                    let use_y1 = wy1 != 0 && y1 >= y_lo && y1 < y_hi;
                                    if !use_y0 && !use_y1 {
                                        continue;
                                    }
                                    let f_wy0 = F::from_u64(wy0);
                                    let f_wy1 = F::from_u64(wy1);
                                    let k_row = yp * row_out;
                                    let mut off = 0usize;
                                    while off < row_out {
                                        let k0 = k_row + off;
                                        let hi = k0 >> lo_bits;
                                        let lo0 = k0 & mask;
                                        let seg = (row_out - off).min((mask + 1) - lo0);
                                        scatter_segment(
                                            &split_ref.lo[lo0..lo0 + seg],
                                            &x_pre_ref[off..off + seg],
                                            &mut out_buf,
                                            &mut acc_buf,
                                        );
                                        if !out_buf.is_empty() {
                                            let h = split_ref.hi[hi];
                                            if use_y0 {
                                                scatter_out_g(
                                                    y0,
                                                    h.mul_f(f_wy0),
                                                    &out_buf,
                                                    out0,
                                                    out1,
                                                );
                                            }
                                            if use_y1 {
                                                scatter_out_g(
                                                    y1,
                                                    h.mul_f(f_wy1),
                                                    &out_buf,
                                                    out0,
                                                    out1,
                                                );
                                            }
                                        }
                                        off += seg;
                                    }
                                }

                                let (mut s0, mut s1, mut s2) = (
                                    E::ProdAcc::default(),
                                    E::ProdAcc::default(),
                                    E::ProdAcc::default(),
                                );
                                for local_p in 0..out0.len() {
                                    let f0 = out0[local_p];
                                    let f1 = out1[local_p];
                                    if !(f0.is_zero() && f1.is_zero()) {
                                        let p_base = (p_lo + local_p) << pair_shift;
                                        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                        let g1 =
                                            eval_g_block_u8_ext(g_bytes, p_base + span, eq_ref);
                                        let f2 = f1.add(f1).sub(f0);
                                        let g2 = g1.add(g1).sub(g0);
                                        s0.mac(f0, g0);
                                        s1.mac(f1, g1);
                                        s2.mac(f2, g2);
                                    }
                                }
                                [s0.reduce(), s1.reduce(), s2.reduce()]
                            };

                            if workers <= 1 || active_pairs < 256 {
                                eval_in_rows(
                                    0,
                                    h_in,
                                    0,
                                    &mut fa_cur[..active_pairs],
                                    &mut fa_1[..active_pairs],
                                )
                            } else {
                                let g_per = crate::pool::split_len(n_groups, workers);
                                let mut items: Vec<(usize, usize, usize, &mut [E], &mut [E])> =
                                    Vec::with_capacity(workers);
                                let mut rem0 = &mut fa_cur[..active_pairs];
                                let mut rem1 = &mut fa_1[..active_pairs];
                                let mut g_lo = 0usize;
                                while g_lo < n_groups {
                                    let g_hi = (g_lo + g_per).min(n_groups);
                                    let y_lo = g_lo * row_step;
                                    let y_hi = (g_hi * row_step).min(h_in);
                                    let p_lo = (y_lo * row_in) >> pair_shift;
                                    let p_hi = if y_hi < h_in {
                                        (y_hi * row_in) >> pair_shift
                                    } else {
                                        active_pairs
                                    };
                                    let len = p_hi - p_lo;
                                    let (s0, tail0) = rem0.split_at_mut(len);
                                    let (s1, tail1) = rem1.split_at_mut(len);
                                    items.push((y_lo, y_hi, p_lo, s0, s1));
                                    rem0 = tail0;
                                    rem1 = tail1;
                                    g_lo = g_hi;
                                }
                                let mut acc = [E::ZERO; 3];
                                for p in crate::pool::par_map_items(
                                    workers,
                                    items,
                                    |_, (y_lo, y_hi, p_lo, s0, s1)| {
                                        eval_in_rows(y_lo, y_hi, p_lo, s0, s1)
                                    },
                                ) {
                                    acc[0] = acc[0].add(p[0]);
                                    acc[1] = acc[1].add(p[1]);
                                    acc[2] = acc[2].add(p[2]);
                                }
                                acc
                            }
                        }
                    }
                } else if row_in % pair_span == 0 && g_bytes.len() >= n_v {
                    let p_row = row_in >> pair_shift;
                    let h_out = y_ref.len();
                    if !is_switch && b == 1 {
                        // Round 1 row sum-swap: scatter horizontal weights into a single-row
                        // buffer per constant-`hi` segment, fold pairs with one `r0` mul, and
                        // pair with weighted two-row `G` computed via `mac_small`.
                        let workers = threads.min(h_out.max(1));
                        let actual_workers = if workers <= 1 || active_pairs < 1024 {
                            1
                        } else {
                            let chunk = h_out.div_ceil(workers);
                            h_out.div_ceil(chunk)
                        };
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes
                                + eq_r.len() * elem
                                + actual_workers * (row_in + 2 * p_row) * elem,
                        );

                        let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                            let mut totals = [E::ZERO; 3];
                            let mut q_lo_row = vec![E::ZERO; row_in];
                            let mut g_row = vec![(E::ZERO, E::ZERO); p_row];
                            for yp in yp_lo..yp_hi {
                                let (y0, y1, wy0, wy1) = y_ref[yp];
                                let r_g0 = &g_bytes[y0 * row_in..(y0 + 1) * row_in];
                                let r_g1 = &g_bytes[y1 * row_in..(y1 + 1) * row_in];
                                for px in 0..p_row {
                                    let xb = px << 2;
                                    let mut a0 = E::Acc::ZERO;
                                    let mut a1 = E::Acc::ZERO;
                                    for s in 0..2 {
                                        let v0 = wy0 * (r_g0[xb + s] as u64)
                                            + wy1 * (r_g1[xb + s] as u64);
                                        let v1 = wy0 * (r_g0[xb + 2 + s] as u64)
                                            + wy1 * (r_g1[xb + 2 + s] as u64);
                                        a0.mac_small(eq_ref[s], v0);
                                        a1.mac_small(eq_ref[s], v1);
                                    }
                                    g_row[px] = (a0.reduce(), a1.reduce());
                                }

                                let k_row = yp * row_out;
                                let mut cur_hi = usize::MAX;
                                let mut dirty_lo = p_row;
                                let mut dirty_hi = 0usize;

                                let flush = |cur_hi: usize,
                                             dirty_lo: &mut usize,
                                             dirty_hi: &mut usize,
                                             q_lo_row: &mut [E],
                                             g_row: &[(E, E)],
                                             totals: &mut [E; 3]| {
                                    if cur_hi == usize::MAX || *dirty_lo >= *dirty_hi {
                                        return;
                                    }
                                    let mut seg_acc = [E::ZERO; 3];
                                    for px in *dirty_lo..*dirty_hi {
                                        let base = px << 2;
                                        let q0 = q_lo_row[base];
                                        let q1 = q_lo_row[base + 1];
                                        let q2 = q_lo_row[base + 2];
                                        let q3 = q_lo_row[base + 3];
                                        q_lo_row[base] = E::ZERO;
                                        q_lo_row[base + 1] = E::ZERO;
                                        q_lo_row[base + 2] = E::ZERO;
                                        q_lo_row[base + 3] = E::ZERO;
                                        let f0 = if q0.is_zero() && q1.is_zero() {
                                            E::ZERO
                                        } else {
                                            q0.add(r0_round.mul(q1.sub(q0)))
                                        };
                                        let f1 = if q2.is_zero() && q3.is_zero() {
                                            E::ZERO
                                        } else {
                                            q2.add(r0_round.mul(q3.sub(q2)))
                                        };
                                        if !(f0.is_zero() && f1.is_zero()) {
                                            let (g0, g1) = g_row[px];
                                            let f2 = f1.add(f1).sub(f0);
                                            let g2 = g1.add(g1).sub(g0);
                                            seg_acc[0] = seg_acc[0].add(f0.mul(g0));
                                            seg_acc[1] = seg_acc[1].add(f1.mul(g1));
                                            seg_acc[2] = seg_acc[2].add(f2.mul(g2));
                                        }
                                    }
                                    let h = split_ref.hi[cur_hi];
                                    totals[0] = totals[0].add(h.mul(seg_acc[0]));
                                    totals[1] = totals[1].add(h.mul(seg_acc[1]));
                                    totals[2] = totals[2].add(h.mul(seg_acc[2]));
                                    *dirty_lo = p_row;
                                    *dirty_hi = 0;
                                };

                                for (xp, &(x0c, x1c, wx0, wx1)) in x_ref.iter().enumerate() {
                                    let f_wx0 = F::from_u64(wx0);
                                    let f_wx1 = F::from_u64(wx1);
                                    let k_base = k_row + xp * channels;
                                    for c in 0..channels {
                                        let k = k_base + c;
                                        let hi = k >> lo_bits;
                                        if hi != cur_hi {
                                            flush(
                                                cur_hi,
                                                &mut dirty_lo,
                                                &mut dirty_hi,
                                                &mut q_lo_row,
                                                &g_row,
                                                &mut totals,
                                            );
                                            cur_hi = hi;
                                        }
                                        let e_lo = split_ref.lo[k & mask];
                                        if wx0 != 0 {
                                            let j0 = x0c + c;
                                            q_lo_row[j0] = q_lo_row[j0].add(e_lo.mul_f(f_wx0));
                                            let px = j0 >> 2;
                                            dirty_lo = dirty_lo.min(px);
                                            dirty_hi = dirty_hi.max(px + 1);
                                        }
                                        if wx1 != 0 {
                                            let j1 = x1c + c;
                                            q_lo_row[j1] = q_lo_row[j1].add(e_lo.mul_f(f_wx1));
                                            let px = j1 >> 2;
                                            dirty_lo = dirty_lo.min(px);
                                            dirty_hi = dirty_hi.max(px + 1);
                                        }
                                    }
                                }
                                flush(
                                    cur_hi,
                                    &mut dirty_lo,
                                    &mut dirty_hi,
                                    &mut q_lo_row,
                                    &g_row,
                                    &mut totals,
                                );
                            }
                            totals
                        };

                        if workers <= 1 || active_pairs < 1024 {
                            eval_rows(0, h_out)
                        } else {
                            let mut acc = [E::ZERO; 3];
                            for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        }
                    } else {
                        // Rounds `b >= 2` (and switchover `b = k_switch - 1`): precompute the
                        // horizontal `eq_r`-folded weights per output column `(xp, c)`, fusing
                        // `x0` and `x1` whenever they share a half-block.
                        let mut x_pre: Vec<(u32, u32, E, E)> = Vec::with_capacity(row_out);
                        let span_mask = span - 1;
                        for &(x0c, x1c, wx0, wx1) in x_ref {
                            let f_wx0 = F::from_u64(wx0);
                            let f_wx1 = F::from_u64(wx1);
                            for c in 0..channels {
                                let j0 = x0c + c;
                                let h0 = j0 >> b;
                                let e0 = eq_ref[j0 & span_mask].mul_f(f_wx0);
                                let j1 = x1c + c;
                                let h1 = j1 >> b;
                                let e1 = eq_ref[j1 & span_mask].mul_f(f_wx1);
                                if h0 == h1 {
                                    x_pre.push((h0 as u32, u32::MAX, e0.add(e1), E::ZERO));
                                } else if wx1 == 0 {
                                    x_pre.push((h0 as u32, u32::MAX, e0, E::ZERO));
                                } else if wx0 == 0 {
                                    x_pre.push((h1 as u32, u32::MAX, e1, E::ZERO));
                                } else {
                                    x_pre.push((h0 as u32, h1 as u32, e0, e1));
                                }
                            }
                        }
                        let x_pre_ref = x_pre.as_slice();
                        let x_pre_bytes =
                            x_pre.len() * core::mem::size_of::<(u32, u32, E, E)>();

                        if !is_switch {
                            let workers = threads.min(h_out.max(1));
                            let actual_workers = if workers <= 1 || active_pairs < 1024 {
                                1
                            } else {
                                let chunk = h_out.div_ceil(workers);
                                h_out.div_ceil(chunk)
                            };
                            peak_table_bytes = peak_table_bytes.max(
                                eq_w_bytes
                                    + eq_r.len() * elem
                                    + x_pre_bytes
                                    + actual_workers * (4 * p_row) * elem,
                            );

                            let eval_rows = |yp_lo: usize, yp_hi: usize| -> [E; 3] {
                                let mut totals = [E::ZERO; 3];
                                let mut r_lo = vec![E::ZERO; 2 * p_row];
                                let mut g_row = vec![(E::ZERO, E::ZERO); p_row];
                                for yp in yp_lo..yp_hi {
                                    let (y0, y1, wy0, wy1) = y_ref[yp];
                                    let r_g0 = &g_bytes[y0 * row_in..(y0 + 1) * row_in];
                                    let r_g1 = &g_bytes[y1 * row_in..(y1 + 1) * row_in];
                                    for px in 0..p_row {
                                        let xb = px << pair_shift;
                                        let mut a0 = E::Acc::ZERO;
                                        let mut a1 = E::Acc::ZERO;
                                        for s in 0..span {
                                            let v0 = wy0 * (r_g0[xb + s] as u64)
                                                + wy1 * (r_g1[xb + s] as u64);
                                            let v1 = wy0 * (r_g0[xb + span + s] as u64)
                                                + wy1 * (r_g1[xb + span + s] as u64);
                                            a0.mac_small(eq_ref[s], v0);
                                            a1.mac_small(eq_ref[s], v1);
                                        }
                                        g_row[px] = (a0.reduce(), a1.reduce());
                                    }

                                    let k_row = yp * row_out;
                                    let mut cur_hi = usize::MAX;
                                    let mut dirty_lo = p_row;
                                    let mut dirty_hi = 0usize;

                                    let flush = |cur_hi: usize,
                                                 dirty_lo: &mut usize,
                                                 dirty_hi: &mut usize,
                                                 r_lo: &mut [E],
                                                 g_row: &[(E, E)],
                                                 totals: &mut [E; 3]| {
                                        if cur_hi == usize::MAX || *dirty_lo >= *dirty_hi {
                                            return;
                                        }
                                        let mut seg_acc = [E::ZERO; 3];
                                        for px in *dirty_lo..*dirty_hi {
                                            let f0 = r_lo[2 * px];
                                            let f1 = r_lo[2 * px + 1];
                                            r_lo[2 * px] = E::ZERO;
                                            r_lo[2 * px + 1] = E::ZERO;
                                            if !(f0.is_zero() && f1.is_zero()) {
                                                let (g0, g1) = g_row[px];
                                                let f2 = f1.add(f1).sub(f0);
                                                let g2 = g1.add(g1).sub(g0);
                                                seg_acc[0] = seg_acc[0].add(f0.mul(g0));
                                                seg_acc[1] = seg_acc[1].add(f1.mul(g1));
                                                seg_acc[2] = seg_acc[2].add(f2.mul(g2));
                                            }
                                        }
                                        let h = split_ref.hi[cur_hi];
                                        totals[0] = totals[0].add(h.mul(seg_acc[0]));
                                        totals[1] = totals[1].add(h.mul(seg_acc[1]));
                                        totals[2] = totals[2].add(h.mul(seg_acc[2]));
                                        *dirty_lo = p_row;
                                        *dirty_hi = 0;
                                    };

                                    for (idx, &(b0, b1, e0, e1)) in x_pre_ref.iter().enumerate() {
                                        let k = k_row + idx;
                                        let hi = k >> lo_bits;
                                        if hi != cur_hi {
                                            flush(
                                                cur_hi,
                                                &mut dirty_lo,
                                                &mut dirty_hi,
                                                &mut r_lo,
                                                &g_row,
                                                &mut totals,
                                            );
                                            cur_hi = hi;
                                        }
                                        let e_lo = split_ref.lo[k & mask];
                                        let h0 = b0 as usize;
                                        r_lo[h0] = r_lo[h0].add(e_lo.mul(e0));
                                        let px0 = h0 >> 1;
                                        dirty_lo = dirty_lo.min(px0);
                                        dirty_hi = dirty_hi.max(px0 + 1);
                                        if b1 != u32::MAX {
                                            let h1 = b1 as usize;
                                            r_lo[h1] = r_lo[h1].add(e_lo.mul(e1));
                                            let px1 = h1 >> 1;
                                            dirty_lo = dirty_lo.min(px1);
                                            dirty_hi = dirty_hi.max(px1 + 1);
                                        }
                                    }
                                    flush(
                                        cur_hi,
                                        &mut dirty_lo,
                                        &mut dirty_hi,
                                        &mut r_lo,
                                        &g_row,
                                        &mut totals,
                                    );
                                }
                                totals
                            };

                            if workers <= 1 || active_pairs < 1024 {
                                eval_rows(0, h_out)
                            } else {
                                let mut acc = [E::ZERO; 3];
                                for p in crate::pool::par_map_range(workers, h_out, eval_rows) {
                                    acc[0] = acc[0].add(p[0]);
                                    acc[1] = acc[1].add(p[1]);
                                    acc[2] = acc[2].add(p[2]);
                                }
                                acc
                            }
                        } else {
                            // Switchover round (`is_switch`): partition input rows across workers
                            // so each owns disjoint `(fa_cur, fa_1)` slices and scatters directly
                            // from `x_pre` without materializing any `q_tile`.
                            let workers = threads.min(h_in.max(1));
                            let actual_workers = if workers <= 1 || active_pairs < 256 {
                                1
                            } else {
                                let rows_per = h_in.div_ceil(workers);
                                h_in.div_ceil(rows_per)
                            };
                            peak_table_bytes = peak_table_bytes.max(
                                eq_w_bytes
                                    + eq_r.len() * elem
                                    + x_pre_bytes
                                    + 2 * dense_len * elem
                                    + actual_workers * (2 * p_row) * elem,
                            );

                            let eval_in_rows = |y_lo: usize,
                                                y_hi: usize,
                                                out0: &mut [E],
                                                out1: &mut [E]|
                             -> [E; 3] {
                                let mut r_lo = vec![E::ZERO; 2 * p_row];
                                let yp_lo = y_ref.partition_point(|&(_, y1, _, _)| y1 < y_lo);
                                let yp_hi = y_ref.partition_point(|&(y0, _, _, _)| y0 < y_hi);

                                for yp in yp_lo..yp_hi {
                                    let (y0, y1, wy0, wy1) = y_ref[yp];
                                    let use_y0 = wy0 != 0 && y0 >= y_lo && y0 < y_hi;
                                    let use_y1 = wy1 != 0 && y1 >= y_lo && y1 < y_hi;
                                    if !use_y0 && !use_y1 {
                                        continue;
                                    }
                                    let f_wy0 = F::from_u64(wy0);
                                    let f_wy1 = F::from_u64(wy1);
                                    let k_row = yp * row_out;
                                    let mut cur_hi = usize::MAX;
                                    let mut dirty_lo = p_row;
                                    let mut dirty_hi = 0usize;

                                    let flush_sw = |cur_hi: usize,
                                                    dirty_lo: &mut usize,
                                                    dirty_hi: &mut usize,
                                                    r_lo: &mut [E],
                                                    out0: &mut [E],
                                                    out1: &mut [E]| {
                                        if cur_hi == usize::MAX || *dirty_lo >= *dirty_hi {
                                            return;
                                        }
                                        let h = split_ref.hi[cur_hi];
                                        if use_y0 {
                                            let s0 = h.mul_f(f_wy0);
                                            let base0 = (y0 - y_lo) * p_row;
                                            for px in *dirty_lo..*dirty_hi {
                                                let f0 = r_lo[2 * px];
                                                let f1 = r_lo[2 * px + 1];
                                                if !f0.is_zero() {
                                                    out0[base0 + px] =
                                                        out0[base0 + px].add(f0.mul(s0));
                                                }
                                                if !f1.is_zero() {
                                                    out1[base0 + px] =
                                                        out1[base0 + px].add(f1.mul(s0));
                                                }
                                            }
                                        }
                                        if use_y1 {
                                            let s1 = h.mul_f(f_wy1);
                                            let base1 = (y1 - y_lo) * p_row;
                                            for px in *dirty_lo..*dirty_hi {
                                                let f0 = r_lo[2 * px];
                                                let f1 = r_lo[2 * px + 1];
                                                if !f0.is_zero() {
                                                    out0[base1 + px] =
                                                        out0[base1 + px].add(f0.mul(s1));
                                                }
                                                if !f1.is_zero() {
                                                    out1[base1 + px] =
                                                        out1[base1 + px].add(f1.mul(s1));
                                                }
                                            }
                                        }
                                        for px in *dirty_lo..*dirty_hi {
                                            r_lo[2 * px] = E::ZERO;
                                            r_lo[2 * px + 1] = E::ZERO;
                                        }
                                        *dirty_lo = p_row;
                                        *dirty_hi = 0;
                                    };

                                    for (idx, &(b0, b1, e0, e1)) in x_pre_ref.iter().enumerate() {
                                        let k = k_row + idx;
                                        let hi = k >> lo_bits;
                                        if hi != cur_hi {
                                            flush_sw(
                                                cur_hi,
                                                &mut dirty_lo,
                                                &mut dirty_hi,
                                                &mut r_lo,
                                                out0,
                                                out1,
                                            );
                                            cur_hi = hi;
                                        }
                                        let e_lo = split_ref.lo[k & mask];
                                        let h0 = b0 as usize;
                                        r_lo[h0] = r_lo[h0].add(e_lo.mul(e0));
                                        let px0 = h0 >> 1;
                                        dirty_lo = dirty_lo.min(px0);
                                        dirty_hi = dirty_hi.max(px0 + 1);
                                        if b1 != u32::MAX {
                                            let h1 = b1 as usize;
                                            r_lo[h1] = r_lo[h1].add(e_lo.mul(e1));
                                            let px1 = h1 >> 1;
                                            dirty_lo = dirty_lo.min(px1);
                                            dirty_hi = dirty_hi.max(px1 + 1);
                                        }
                                    }
                                    flush_sw(
                                        cur_hi,
                                        &mut dirty_lo,
                                        &mut dirty_hi,
                                        &mut r_lo,
                                        out0,
                                        out1,
                                    );
                                }

                                let mut totals = [E::ZERO; 3];
                                let p_base_lo = y_lo * p_row;
                                for local_p in 0..out0.len() {
                                    let f0 = out0[local_p];
                                    let f1 = out1[local_p];
                                    if !(f0.is_zero() && f1.is_zero()) {
                                        let p_base = (p_base_lo + local_p) << pair_shift;
                                        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                        let g1 =
                                            eval_g_block_u8_ext(g_bytes, p_base + span, eq_ref);
                                        let f2 = f1.add(f1).sub(f0);
                                        let g2 = g1.add(g1).sub(g0);
                                        totals[0] = totals[0].add(f0.mul(g0));
                                        totals[1] = totals[1].add(f1.mul(g1));
                                        totals[2] = totals[2].add(f2.mul(g2));
                                    }
                                }
                                totals
                            };

                            if workers <= 1 || active_pairs < 256 {
                                eval_in_rows(
                                    0,
                                    h_in,
                                    &mut fa_cur[..active_pairs],
                                    &mut fa_1[..active_pairs],
                                )
                            } else {
                                let rows_per = crate::pool::split_len(h_in, workers);
                                let chunk = rows_per * p_row;
                                let mut acc = [E::ZERO; 3];
                                let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                                    .chunks_mut(chunk)
                                    .zip(fa_1[..active_pairs].chunks_mut(chunk))
                                    .collect();
                                for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                                    let y_lo = w * rows_per;
                                    let y_hi = (y_lo + rows_per).min(h_in);
                                    eval_in_rows(y_lo, y_hi, s0, s1)
                                }) {
                                    acc[0] = acc[0].add(p[0]);
                                    acc[1] = acc[1].add(p[1]);
                                    acc[2] = acc[2].add(p[2]);
                                }
                                acc
                            }
                        }
                    }
                } else {
                    const TILE_BYTES: usize = 8_192;
                    let tile_pairs_max = (TILE_BYTES >> pair_shift).max(1);

                    let workers = threads.min(active_pairs.max(1));
                    let par_threshold = if is_switch { 256 } else { 1024 };
                    let (actual_workers, per_worker_pairs) =
                        if workers <= 1 || active_pairs < par_threshold {
                            (1usize, active_pairs.min(tile_pairs_max))
                        } else {
                            let chunk = active_pairs.div_ceil(workers);
                            let used = active_pairs.div_ceil(chunk);
                            (used, chunk.min(tile_pairs_max))
                        };
                    peak_table_bytes = peak_table_bytes.max(
                        eq_w_bytes
                            + eq_r.len() * elem
                            + actual_workers * (per_worker_pairs << pair_shift) * elem
                            + if is_switch { 2 * dense_len * elem } else { 0 },
                    );

                    let eval_pairs = |p_lo: usize,
                                      p_hi: usize,
                                      mut out0: Option<&mut [E]>,
                                      mut out1: Option<&mut [E]>|
                     -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        if p_lo >= p_hi {
                            return totals;
                        }
                        let tile_len_cap = ((p_hi - p_lo).min(tile_pairs_max)) << pair_shift;
                        let mut q_tile = vec![E::ZERO; tile_len_cap];

                        let mut t_p = p_lo;
                        while t_p < p_hi {
                            let t_end = (t_p + tile_pairs_max).min(p_hi);
                            let t_pairs = t_end - t_p;
                            let t_byte_lo = t_p << pair_shift;
                            let t_byte_hi = (t_end << pair_shift).min(n_v);
                            let t_buf_len = t_pairs << pair_shift;
                            for slot in &mut q_tile[..t_buf_len] {
                                *slot = E::ZERO;
                            }

                            if t_byte_lo < t_byte_hi {
                                let y_lo = t_byte_lo / row_in;
                                let y_hi = (t_byte_hi - 1) / row_in;
                                let yp_lo = y_ref.partition_point(|&(_, y1, _, _)| y1 < y_lo);
                                let yp_hi = y_ref.partition_point(|&(y0, _, _, _)| y0 <= y_hi);

                                for yp in yp_lo..yp_hi {
                                    let (y0, y1, wy0, wy1) = y_ref[yp];
                                    let use_y0 = wy0 != 0 && y0 >= y_lo && y0 <= y_hi;
                                    let use_y1 = wy1 != 0 && y1 >= y_lo && y1 <= y_hi;
                                    if !use_y0 && !use_y1 {
                                        continue;
                                    }
                                    let r0 = y0 * row_in;
                                    let r1 = y1 * row_in;
                                    let k_row = yp * row_out;

                                    let mut xp_lo = x_ref.len();
                                    let mut xp_hi = 0usize;
                                    if use_y0 {
                                        let lo0 = x_ref.partition_point(|&(_, x1c, _, _)| {
                                            r0 + x1c + channels <= t_byte_lo
                                        });
                                        let hi0 = x_ref.partition_point(|&(x0c, _, _, _)| {
                                            r0 + x0c < t_byte_hi
                                        });
                                        xp_lo = xp_lo.min(lo0);
                                        xp_hi = xp_hi.max(hi0);
                                    }
                                    if use_y1 {
                                        let lo1 = x_ref.partition_point(|&(_, x1c, _, _)| {
                                            r1 + x1c + channels <= t_byte_lo
                                        });
                                        let hi1 = x_ref.partition_point(|&(x0c, _, _, _)| {
                                            r1 + x0c < t_byte_hi
                                        });
                                        xp_lo = xp_lo.min(lo1);
                                        xp_hi = xp_hi.max(hi1);
                                    }
                                    if xp_lo >= xp_hi {
                                        continue;
                                    }

                                    for xp in xp_lo..xp_hi {
                                        let (x0c, x1c, wx0, wx1) = x_ref[xp];
                                        let b00 = r0 + x0c;
                                        let b10 = r0 + x1c;
                                        let b01 = r1 + x0c;
                                        let b11 = r1 + x1c;
                                        let hit0 =
                                            use_y0 && b10 + channels > t_byte_lo && b00 < t_byte_hi;
                                        let hit1 =
                                            use_y1 && b11 + channels > t_byte_lo && b01 < t_byte_hi;
                                        if !hit0 && !hit1 {
                                            continue;
                                        }
                                        let f00 = if hit0 {
                                            F::from_u64(wx0 * wy0)
                                        } else {
                                            F::ZERO
                                        };
                                        let f10 = if hit0 {
                                            F::from_u64(wx1 * wy0)
                                        } else {
                                            F::ZERO
                                        };
                                        let f01 = if hit1 {
                                            F::from_u64(wx0 * wy1)
                                        } else {
                                            F::ZERO
                                        };
                                        let f11 = if hit1 {
                                            F::from_u64(wx1 * wy1)
                                        } else {
                                            F::ZERO
                                        };
                                        let k_base = k_row + xp * channels;
                                        for c in 0..channels {
                                            let ew = split_ref.eval(k_base + c);
                                            if f00.0 != 0 {
                                                let j = b00 + c;
                                                if j >= t_byte_lo && j < t_byte_hi {
                                                    let idx = j - t_byte_lo;
                                                    q_tile[idx] =
                                                        q_tile[idx].add(ew.mul_f(f00));
                                                }
                                            }
                                            if f10.0 != 0 {
                                                let j = b10 + c;
                                                if j >= t_byte_lo && j < t_byte_hi {
                                                    let idx = j - t_byte_lo;
                                                    q_tile[idx] =
                                                        q_tile[idx].add(ew.mul_f(f10));
                                                }
                                            }
                                            if f01.0 != 0 {
                                                let j = b01 + c;
                                                if j >= t_byte_lo && j < t_byte_hi {
                                                    let idx = j - t_byte_lo;
                                                    q_tile[idx] =
                                                        q_tile[idx].add(ew.mul_f(f01));
                                                }
                                            }
                                            if f11.0 != 0 {
                                                let j = b11 + c;
                                                if j >= t_byte_lo && j < t_byte_hi {
                                                    let idx = j - t_byte_lo;
                                                    q_tile[idx] =
                                                        q_tile[idx].add(ew.mul_f(f11));
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if b == 1 {
                                for local in 0..t_pairs {
                                    let p = t_p + local;
                                    let base_local = local << 2;
                                    let q0 = q_tile[base_local];
                                    let q1 = q_tile[base_local + 1];
                                    let q2 = q_tile[base_local + 2];
                                    let q3 = q_tile[base_local + 3];
                                    let f0 = if q0.is_zero() && q1.is_zero() {
                                        E::ZERO
                                    } else {
                                        q0.add(r0_round.mul(q1.sub(q0)))
                                    };
                                    let f1 = if q2.is_zero() && q3.is_zero() {
                                        E::ZERO
                                    } else {
                                        q2.add(r0_round.mul(q3.sub(q2)))
                                    };
                                    if !(f0.is_zero() && f1.is_zero()) {
                                        let p_base = p << 2;
                                        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                        let g1 = eval_g_block_u8_ext(g_bytes, p_base + 2, eq_ref);
                                        let f2 = f1.add(f1).sub(f0);
                                        let g2 = g1.add(g1).sub(g0);
                                        totals[0] = totals[0].add(f0.mul(g0));
                                        totals[1] = totals[1].add(f1.mul(g1));
                                        totals[2] = totals[2].add(f2.mul(g2));
                                    }
                                }
                            } else {
                                for local in 0..t_pairs {
                                    let p = t_p + local;
                                    let base_local = local << pair_shift;
                                    let mut f0 = E::ZERO;
                                    let mut f1 = E::ZERO;
                                    for s in 0..span {
                                        let q0 = q_tile[base_local + s];
                                        if !q0.is_zero() {
                                            f0 = f0.add(q0.mul(eq_ref[s]));
                                        }
                                        let q1 = q_tile[base_local + span + s];
                                        if !q1.is_zero() {
                                            f1 = f1.add(q1.mul(eq_ref[s]));
                                        }
                                    }
                                    if let (Some(s0), Some(s1)) =
                                        (out0.as_deref_mut(), out1.as_deref_mut())
                                    {
                                        s0[p - p_lo] = f0;
                                        s1[p - p_lo] = f1;
                                    }
                                    if !(f0.is_zero() && f1.is_zero()) {
                                        let p_base = p << pair_shift;
                                        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                        let g1 =
                                            eval_g_block_u8_ext(g_bytes, p_base + span, eq_ref);
                                        let f2 = f1.add(f1).sub(f0);
                                        let g2 = g1.add(g1).sub(g0);
                                        totals[0] = totals[0].add(f0.mul(g0));
                                        totals[1] = totals[1].add(f1.mul(g1));
                                        totals[2] = totals[2].add(f2.mul(g2));
                                    }
                                }
                            }

                            t_p = t_end;
                        }
                        totals
                    };

                    if !is_switch {
                        if workers <= 1 || active_pairs < 1024 {
                            eval_pairs(0, active_pairs, None, None)
                        } else {
                            let mut acc = [E::ZERO; 3];
                            for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                                eval_pairs(lo, hi, None, None)
                            }) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        }
                    } else if workers <= 1 || active_pairs < 256 {
                        eval_pairs(
                            0,
                            active_pairs,
                            Some(&mut fa_cur[..active_pairs]),
                            Some(&mut fa_1[..active_pairs]),
                        )
                    } else {
                        let chunk = crate::pool::split_len(active_pairs, workers);
                        let mut acc = [E::ZERO; 3];
                        let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                            .chunks_mut(chunk)
                            .zip(fa_1[..active_pairs].chunks_mut(chunk))
                            .collect();
                        for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                            let lo = w * chunk;
                            let hi = lo + s0.len();
                            eval_pairs(lo, hi, Some(s0), Some(s1))
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                }
            }

            EditDesc::Redact { w_in, h_in, channels, x0, y0, rw, rh, .. } => {
                let conv_lo = sel_conv_lo.as_ref().expect("redaction conv_lo");
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + (eq_r.len() + conv_lo.len()) * elem
                        + if is_switch { 2 * dense_len * elem } else { 0 },
                );
                let split_ref = &split;
                let conv_ref = &conv_lo;
                let eq_ref = &eq_r;
                let lo_bits = split.lo_bits;
                let mask = split.mask;
                let row_in = w_in * channels;
                let box_x0 = x0 * channels;
                let box_x1 = (x0 + rw) * channels;
                let box_y0 = y0;
                let box_y1 = y0 + rh;
                let box_byte_min = (y0 * w_in + x0) * channels;
                let box_byte_max = ((y0 + rh - 1) * w_in + x0 + rw) * channels;
                let _ = h_in;
                let fast_redact = sc1_redact_fast_enabled();
                let pair_tables = if fast_redact
                    && !is_switch
                    && round4_pair_tables_ok(b, 2 * conv_lo.len() * span, num_vars)
                    && conv_lo.len() > span
                {
                    let tabs = sel_pair_tables(conv_lo, &eq_r, threads);
                    peak_table_bytes = peak_table_bytes.max(
                        eq_w_bytes
                            + (eq_r.len() + conv_lo.len()) * elem
                            + (tabs.0.len() + tabs.1.len()) * elem,
                    );
                    Some(tabs)
                } else {
                    None
                };

                let eval_half_block = |j_base: usize| -> E {
                    if j_base >= n_v {
                        return E::ZERO;
                    }
                    let avail = (n_v - j_base).min(span);
                    let j_end = j_base + avail;
                    if j_end <= box_byte_min || j_base >= box_byte_max {
                        return fold_half_block_selection_ext(
                            split_ref, conv_ref, eq_ref, j_base, 0, avail,
                        );
                    }
                    let y_first = j_base / row_in;
                    let xb_first = j_base - y_first * row_in;
                    if xb_first + avail <= row_in {
                        if y_first < box_y0 || y_first >= box_y1 {
                            return fold_half_block_selection_ext(
                                split_ref, conv_ref, eq_ref, j_base, 0, avail,
                            );
                        }
                        let xb_end = xb_first + avail;
                        if xb_first >= box_x0 && xb_end <= box_x1 {
                            return E::ZERO;
                        }
                        let mut acc = E::ZERO;
                        if xb_first < box_x0 {
                            let s_hi = xb_end.min(box_x0) - xb_first;
                            acc = acc.add(fold_half_block_selection_ext(
                                split_ref, conv_ref, eq_ref, j_base, 0, s_hi,
                            ));
                        }
                        if xb_end > box_x1 {
                            let s_lo = xb_first.max(box_x1) - xb_first;
                            acc = acc.add(fold_half_block_selection_ext(
                                split_ref,
                                conv_ref,
                                eq_ref,
                                j_base + s_lo,
                                s_lo,
                                avail,
                            ));
                        }
                        return acc;
                    }
                    // Half-block crosses a row boundary inside `[box_byte_min, box_byte_max)`.
                    let mut acc = E::ZERO;
                    let mut yy = y_first;
                    let mut xb = xb_first;
                    for s in 0..avail {
                        if !(yy >= box_y0 && yy < box_y1 && xb >= box_x0 && xb < box_x1) {
                            acc = acc.add(eq_ref[s].mul(split_ref.eval(j_base + s)));
                        }
                        xb += 1;
                        if xb == row_in {
                            xb = 0;
                            yy += 1;
                        }
                    }
                    acc
                };

                let eval_pairs = |p_lo: usize,
                                  p_hi: usize,
                                  mut out0: Option<&mut [E]>,
                                  mut out1: Option<&mut [E]>|
                 -> [E; 3] {
                    let mut totals = [E::ZERO; 3];
                    let mut cur_hi = usize::MAX;
                    let mut hi_acc = [E::ZERO; 3];
                    let mut run_end = p_lo;
                    for p in p_lo..p_hi {
                        if p < run_end {
                            continue;
                        }
                        let p_base = p << pair_shift;
                        let mid = p_base + span;
                        let p_end = p_base + pair_span;
                        if !is_switch && !conv_ref.is_empty() && p_end <= n_v {
                            let unredacted_end = if p_end <= box_byte_min {
                                box_byte_min
                            } else if p_base >= box_byte_max {
                                n_v
                            } else if fast_redact {
                                let y = p_base / row_in;
                                let xb = p_base - y * row_in;
                                if y >= box_y0 && y < box_y1 && xb >= box_x0 && xb + pair_span <= box_x1 {
                                    // Pair-blocks strictly inside the redacted box are zero.
                                    let skip = ((box_x1 - xb) >> pair_shift).min(p_hi - p);
                                    run_end = p + skip;
                                    continue;
                                }
                                let seg_x_end = if y < box_y0 || y >= box_y1 {
                                    row_in
                                } else if xb + pair_span <= box_x0 {
                                    box_x0
                                } else if xb >= box_x1 {
                                    row_in
                                } else {
                                    0
                                };
                                if seg_x_end >= xb + pair_span {
                                    y * row_in + seg_x_end
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            if unredacted_end >= p_end {
                                let hi0 = p_base >> lo_bits;
                                let lo0 = p_base & mask;
                                if let Some((w0, w2)) = pair_tables.as_ref() {
                                    let in_reg = (unredacted_end - p_base) >> pair_shift;
                                    let in_group = (mask + 1 - lo0) >> pair_shift;
                                    let in_bytes =
                                        g_bytes.len().saturating_sub(p_base) >> pair_shift;
                                    let run = in_reg.min(in_group).min(p_hi - p).min(in_bytes);
                                    if run >= 1 {
                                        let s = E::dot_u8_pair_blocks(
                                            &g_bytes[p_base..p_base + run * pair_span],
                                            &w0[lo0 * span..],
                                            &w2[lo0 * span..],
                                            span,
                                        );
                                        let h = split_ref.hi[hi0];
                                        totals[0] = totals[0].add(h.mul(s[0]));
                                        totals[1] = totals[1].add(h.mul(s[1]));
                                        totals[2] =
                                            totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                        run_end = p + run;
                                        continue;
                                    }
                                }
                                if hi0 == ((p_end - 1) >> lo_bits) {
                                    if hi0 != cur_hi {
                                        if cur_hi != usize::MAX {
                                            let h = split_ref.hi[cur_hi];
                                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                            hi_acc = [E::ZERO; 3];
                                        }
                                        cur_hi = hi0;
                                    }
                                    let f0 = conv_ref[lo0];
                                    let f1 = conv_ref[lo0 + span];
                                    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                    let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                                    let f2 = f1.add(f1).sub(f0);
                                    let g2 = g1.add(g1).sub(g0);
                                    hi_acc[0] = hi_acc[0].add(f0.mul(g0));
                                    hi_acc[1] = hi_acc[1].add(f1.mul(g1));
                                    hi_acc[2] = hi_acc[2].add(f2.mul(g2));
                                    continue;
                                }
                            }
                        }
                        let f0 = eval_half_block(p_base);
                        let f1 = eval_half_block(mid);
                        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                            s0[p - p_lo] = f0;
                            s1[p - p_lo] = f1;
                        }
                        if !(f0.is_zero() && f1.is_zero()) {
                            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                            let f2 = f1.add(f1).sub(f0);
                            let g2 = g1.add(g1).sub(g0);
                            totals[0] = totals[0].add(f0.mul(g0));
                            totals[1] = totals[1].add(f1.mul(g1));
                            totals[2] = totals[2].add(f2.mul(g2));
                        }
                    }
                    if cur_hi != usize::MAX {
                        let h = split_ref.hi[cur_hi];
                        totals[0] = totals[0].add(h.mul(hi_acc[0]));
                        totals[1] = totals[1].add(h.mul(hi_acc[1]));
                        totals[2] = totals[2].add(h.mul(hi_acc[2]));
                    }
                    totals
                };

                let workers = threads.min(active_pairs.max(1));
                if !is_switch {
                    if workers <= 1 || active_pairs < 1024 {
                        eval_pairs(0, active_pairs, None, None)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                            eval_pairs(lo, hi, None, None)
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if workers <= 1 || active_pairs < 256 {
                    eval_pairs(
                        0,
                        active_pairs,
                        Some(&mut fa_cur[..active_pairs]),
                        Some(&mut fa_1[..active_pairs]),
                    )
                } else {
                    let chunk = crate::pool::split_len(active_pairs, workers);
                    let mut acc = [E::ZERO; 3];
                    let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                        .chunks_mut(chunk)
                        .zip(fa_1[..active_pairs].chunks_mut(chunk))
                        .collect();
                    for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                        let lo = w * chunk;
                        let hi = lo + s0.len();
                        eval_pairs(lo, hi, Some(s0), Some(s1))
                    }) {
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                        acc[2] = acc[2].add(p[2]);
                    }
                    acc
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
                let conv_lo = sel_conv_lo.as_ref().expect("crop+redaction conv_lo");
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + (eq_r.len() + conv_lo.len()) * elem
                        + if is_switch { 2 * dense_len * elem } else { 0 },
                );
                let split_ref = &split;
                let conv_ref = &conv_lo;
                let eq_ref = &eq_r;
                let lo_bits = split.lo_bits;
                let mask = split.mask;
                let row_in = w_in * channels;
                let row_out = cw * channels;
                let cx0 = crop_x0 * channels;
                let cx1 = (crop_x0 + cw) * channels;
                let cy0 = crop_y0;
                let cy1 = crop_y0 + ch;
                let bx0 = (crop_x0 + box_x0) * channels;
                let bx1 = (crop_x0 + box_x0 + rw) * channels;
                let by0 = crop_y0 + box_y0;
                let by1 = crop_y0 + box_y0 + rh;
                let crop_byte_min = cy0 * row_in + cx0;
                let crop_byte_max = (cy1 - 1) * row_in + cx1;
                let fast_redact = sc1_redact_fast_enabled();
                let pair_tables = if fast_redact
                    && !is_switch
                    && round4_pair_tables_ok(b, 2 * conv_lo.len() * span, num_vars)
                    && conv_lo.len() > span
                {
                    let tabs = sel_pair_tables(conv_lo, &eq_r, threads);
                    peak_table_bytes = peak_table_bytes.max(
                        eq_w_bytes
                            + (eq_r.len() + conv_lo.len()) * elem
                            + (tabs.0.len() + tabs.1.len()) * elem,
                    );
                    Some(tabs)
                } else {
                    None
                };

                let eval_half_block = |j_base: usize| -> E {
                    if j_base >= crop_byte_max {
                        return E::ZERO;
                    }
                    let avail = (n_v - j_base).min(span);
                    let j_end = j_base + avail;
                    if j_end <= crop_byte_min {
                        return E::ZERO;
                    }
                    let y_first = j_base / row_in;
                    let xb_first = j_base - y_first * row_in;
                    if xb_first + avail <= row_in {
                        if y_first < cy0 || y_first >= cy1 {
                            return E::ZERO;
                        }
                        let lo = xb_first.max(cx0);
                        let hi = (xb_first + avail).min(cx1);
                        if lo >= hi {
                            return E::ZERO;
                        }
                        let k_row = (y_first - cy0) * row_out;
                        if y_first < by0 || y_first >= by1 {
                            return fold_half_block_selection_ext(
                                split_ref,
                                conv_ref,
                                eq_ref,
                                k_row + (lo - cx0),
                                lo - xb_first,
                                hi - xb_first,
                            );
                        }
                        if lo >= bx0 && hi <= bx1 {
                            return E::ZERO;
                        }
                        let mut acc = E::ZERO;
                        if lo < bx0 {
                            let l_hi = hi.min(bx0);
                            acc = acc.add(fold_half_block_selection_ext(
                                split_ref,
                                conv_ref,
                                eq_ref,
                                k_row + (lo - cx0),
                                lo - xb_first,
                                l_hi - xb_first,
                            ));
                        }
                        if hi > bx1 {
                            let r_lo = lo.max(bx1);
                            acc = acc.add(fold_half_block_selection_ext(
                                split_ref,
                                conv_ref,
                                eq_ref,
                                k_row + (r_lo - cx0),
                                r_lo - xb_first,
                                hi - xb_first,
                            ));
                        }
                        return acc;
                    }
                    // Half-block crosses an input row boundary.
                    let mut acc = E::ZERO;
                    let mut yy = y_first;
                    let mut xb = xb_first;
                    for s in 0..avail {
                        if yy >= cy0
                            && yy < cy1
                            && xb >= cx0
                            && xb < cx1
                            && !(yy >= by0 && yy < by1 && xb >= bx0 && xb < bx1)
                        {
                            let k = (yy - cy0) * row_out + (xb - cx0);
                            acc = acc.add(eq_ref[s].mul(split_ref.eval(k)));
                        }
                        xb += 1;
                        if xb == row_in {
                            xb = 0;
                            yy += 1;
                        }
                    }
                    acc
                };

                let eval_pairs = |p_lo: usize,
                                  p_hi: usize,
                                  mut out0: Option<&mut [E]>,
                                  mut out1: Option<&mut [E]>|
                 -> [E; 3] {
                    let mut totals = [E::ZERO; 3];
                    let mut cur_hi = usize::MAX;
                    let mut hi_acc = [E::ZERO; 3];
                    let mut run_end = p_lo;
                    for p in p_lo..p_hi {
                        if p < run_end {
                            continue;
                        }
                        let p_base = p << pair_shift;
                        let p_end = p_base + pair_span;
                        if p_end <= crop_byte_min || p_base >= crop_byte_max {
                            continue;
                        }
                        let mid = p_base + span;
                        if !is_switch
                            && !conv_ref.is_empty()
                            && p_base >= crop_byte_min
                            && p_end <= crop_byte_max
                        {
                            let y = p_base / row_in;
                            let xb = p_base - y * row_in;
                            if fast_redact && y >= cy0 && y < cy1 {
                                // Skip runs strictly outside `[cx0, cx1)` or strictly inside `[bx0, bx1)`.
                                if xb + pair_span <= cx0 {
                                    run_end = p + ((cx0 - xb) >> pair_shift).min(p_hi - p);
                                    continue;
                                }
                                if xb >= cx1 && xb + pair_span <= row_in {
                                    run_end = p + ((row_in - xb) >> pair_shift).min(p_hi - p);
                                    continue;
                                }
                                if y >= by0 && y < by1 && xb >= bx0 && xb + pair_span <= bx1 {
                                    run_end = p + ((bx1 - xb) >> pair_shift).min(p_hi - p);
                                    continue;
                                }
                            }
                            if y >= cy0
                                && y < cy1
                                && xb >= cx0
                                && xb + pair_span <= cx1
                                && (y < by0 || y >= by1 || xb + pair_span <= bx0 || xb >= bx1)
                            {
                                let k_base = (y - cy0) * row_out + (xb - cx0);
                                let hi0 = k_base >> lo_bits;
                                let lo0 = k_base & mask;
                                if let Some((w0, w2)) = pair_tables.as_ref() {
                                    let end_x = if y < by0 || y >= by1 {
                                        cx1
                                    } else if xb + pair_span <= bx0 {
                                        bx0
                                    } else {
                                        cx1
                                    };
                                    let in_seg = (end_x - xb) >> pair_shift;
                                    let in_group = (mask + 1 - lo0) >> pair_shift;
                                    let in_bytes =
                                        g_bytes.len().saturating_sub(p_base) >> pair_shift;
                                    let run = in_seg.min(in_group).min(p_hi - p).min(in_bytes);
                                    if run >= 1 {
                                        let s = E::dot_u8_pair_blocks(
                                            &g_bytes[p_base..p_base + run * pair_span],
                                            &w0[lo0 * span..],
                                            &w2[lo0 * span..],
                                            span,
                                        );
                                        let h = split_ref.hi[hi0];
                                        totals[0] = totals[0].add(h.mul(s[0]));
                                        totals[1] = totals[1].add(h.mul(s[1]));
                                        totals[2] =
                                            totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                        run_end = p + run;
                                        continue;
                                    }
                                }
                                if hi0 == ((k_base + pair_span - 1) >> lo_bits) {
                                    if hi0 != cur_hi {
                                        if cur_hi != usize::MAX {
                                            let h = split_ref.hi[cur_hi];
                                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                            hi_acc = [E::ZERO; 3];
                                        }
                                        cur_hi = hi0;
                                    }
                                    let f0 = conv_ref[lo0];
                                    let f1 = conv_ref[lo0 + span];
                                    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                    let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                                    let f2 = f1.add(f1).sub(f0);
                                    let g2 = g1.add(g1).sub(g0);
                                    hi_acc[0] = hi_acc[0].add(f0.mul(g0));
                                    hi_acc[1] = hi_acc[1].add(f1.mul(g1));
                                    hi_acc[2] = hi_acc[2].add(f2.mul(g2));
                                    continue;
                                }
                            }
                        }
                        let f0 = eval_half_block(p_base);
                        let f1 = eval_half_block(mid);
                        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                            s0[p - p_lo] = f0;
                            s1[p - p_lo] = f1;
                        }
                        if !(f0.is_zero() && f1.is_zero()) {
                            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                            let f2 = f1.add(f1).sub(f0);
                            let g2 = g1.add(g1).sub(g0);
                            totals[0] = totals[0].add(f0.mul(g0));
                            totals[1] = totals[1].add(f1.mul(g1));
                            totals[2] = totals[2].add(f2.mul(g2));
                        }
                    }
                    if cur_hi != usize::MAX {
                        let h = split_ref.hi[cur_hi];
                        totals[0] = totals[0].add(h.mul(hi_acc[0]));
                        totals[1] = totals[1].add(h.mul(hi_acc[1]));
                        totals[2] = totals[2].add(h.mul(hi_acc[2]));
                    }
                    totals
                };

                let p_crop_lo = crop_byte_min >> pair_shift;
                let p_crop_hi = (((crop_byte_max - 1) >> pair_shift) + 1).min(active_pairs);
                let crop_pairs = p_crop_hi.saturating_sub(p_crop_lo);
                if !is_switch {
                    let workers = threads.min(crop_pairs.max(1));
                    if workers <= 1 || crop_pairs < 1024 {
                        eval_pairs(p_crop_lo, p_crop_hi, None, None)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, crop_pairs, |lo, hi| {
                            eval_pairs(p_crop_lo + lo, p_crop_lo + hi, None, None)
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else {
                    let workers = threads.min(crop_pairs.max(1));
                    if workers <= 1 || crop_pairs < 256 {
                        eval_pairs(
                            p_crop_lo,
                            p_crop_hi,
                            Some(&mut fa_cur[p_crop_lo..p_crop_hi]),
                            Some(&mut fa_1[p_crop_lo..p_crop_hi]),
                        )
                    } else {
                        let chunk = crate::pool::split_len(crop_pairs, workers);
                        let mut acc = [E::ZERO; 3];
                        let items: Vec<(&mut [E], &mut [E])> = fa_cur[p_crop_lo..p_crop_hi]
                            .chunks_mut(chunk)
                            .zip(fa_1[p_crop_lo..p_crop_hi].chunks_mut(chunk))
                            .collect();
                        for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                            let lo = p_crop_lo + w * chunk;
                            let hi = lo + s0.len();
                            eval_pairs(lo, hi, Some(s0), Some(s1))
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                }
            }

            EditDesc::Tone { .. } => unreachable!("tone SC1 is dispatched before the structured rounds"),
            EditDesc::Downscale2x { w_in, h_in, channels } => {
                let split_ref = &split;
                let eq_ref = &eq_r;
                let row_in = w_in * channels;
                let w_out = w_in / 2;
                let h_out = h_in / 2;
                let row_out = w_out * channels;
                let fast_ds = sc1_downscale_fast_enabled() && 2 * w_out == w_in && 2 * h_out == h_in;
                let (convs, k_spans) = if fast_ds {
                    let (c, ks) = build_downscale2x_conv_lo_ext(&split, &eq_r, channels, threads);
                    let conv_bytes: usize = c.iter().map(|v| v.len() * elem).sum();
                    peak_table_bytes = peak_table_bytes.max(
                        eq_w_bytes
                            + eq_r.len() * elem
                            + conv_bytes
                            + if is_switch { 2 * alloc_len * elem } else { 0 },
                    );
                    (c, ks)
                } else {
                    (Vec::new(), Vec::new())
                };
                let convs_ref = &convs;
                let ks_ref = &k_spans;
                let all_convs_ok =
                    !convs.is_empty() && convs.iter().all(|v| !v.is_empty());
                let period = 2 * channels;
                let lo_bits = split.lo_bits;
                let mask = split.mask;
                let group = mask + 1;

                if fast_ds
                    && !is_switch
                    && all_convs_ok
                    && (row_in % pair_span == 0 || row_in % pair_span == span)
                    && g_bytes.len() >= n_v
                {
                    let is_straddle = row_in % pair_span == span;
                    let pair_tables = if round4_pair_tables_ok(b, 4 * (group + channels) * span, num_vars)
                        && group >= channels
                    {
                        let tabs = build_downscale2x_pair_tables(
                            &convs, &eq_r, group, channels, threads,
                        );
                        let tab_bytes: usize =
                            tabs.0.iter().chain(tabs.1.iter()).map(|v| v.len() * elem).sum();
                        let conv_bytes: usize = convs.iter().map(|v| v.len() * elem).sum();
                        peak_table_bytes = peak_table_bytes.max(
                            eq_w_bytes + eq_r.len() * elem + conv_bytes + tab_bytes,
                        );
                        Some(tabs)
                    } else {
                        None
                    };

                    let eval_row_half = |k_row: usize, xb: usize| -> E {
                        let q0 = xb / period;
                        let phase = xb - q0 * period;
                        let ks = ks_ref[phase];
                        let k0 = k_row + q0 * channels;
                        if (k0 >> lo_bits) == ((k0 + ks - 1) >> lo_bits) {
                            return split_ref.hi[k0 >> lo_bits].mul(convs_ref[phase][k0 & mask]);
                        }
                        let mut acc = E::ZERO;
                        let mut xx = xb / channels;
                        let mut cc = xb - xx * channels;
                        for &er in eq_ref {
                            let k = k_row + (xx >> 1) * channels + cc;
                            acc = acc.add(er.mul(split_ref.eval(k)));
                            cc += 1;
                            if cc == channels {
                                cc = 0;
                                xx += 1;
                            }
                        }
                        acc
                    };

                    let accum_aligned = |k_row: usize,
                                         x_start: usize,
                                         p_cnt: usize,
                                         r_a: &[u8],
                                         r_b: Option<&[u8]>,
                                         totals: &mut [E; 3],
                                         cur_hi: &mut usize,
                                         hi_acc: &mut [E; 3]| {
                        let mut run_end = 0usize;
                        for px in 0..p_cnt {
                            let xb = x_start + (px << pair_shift);
                            if let Some((w0s, w2s)) = pair_tables.as_ref() {
                                if px < run_end {
                                    continue;
                                }
                                let q0 = xb / period;
                                let phase0 = xb - q0 * period;
                                let k_block0 = k_row + q0 * channels;
                                let hi0 = k_block0 >> lo_bits;
                                let lo_block0 = k_block0 & mask;
                                let blocks_left = (group - lo_block0) / channels;
                                let bytes_left = (blocks_left * period).saturating_sub(phase0);
                                let in_group = bytes_left >> pair_shift;
                                let run = in_group.min(p_cnt - px);
                                if run >= 1 {
                                    let r_row = lo_block0 % channels;
                                    let u0 = (lo_block0 - r_row) / channels;
                                    let pos0 = u0 * period + phase0;
                                    let xe = xb + run * pair_span;
                                    let s = if let Some(rb) = r_b {
                                        E::dot_u8x2_pair_blocks(
                                            [&r_a[xb..xe], &rb[xb..xe]],
                                            &w0s[r_row][pos0 * span..],
                                            &w2s[r_row][pos0 * span..],
                                            span,
                                        )
                                    } else {
                                        E::dot_u8_pair_blocks(
                                            &r_a[xb..xe],
                                            &w0s[r_row][pos0 * span..],
                                            &w2s[r_row][pos0 * span..],
                                            span,
                                        )
                                    };
                                    let h = split_ref.hi[hi0];
                                    totals[0] = totals[0].add(h.mul(s[0]));
                                    totals[1] = totals[1].add(h.mul(s[1]));
                                    totals[2] =
                                        totals[2].add(h.mul(s[2].add(s[2]).sub(s[3])));
                                    run_end = px + run;
                                    continue;
                                }
                            }
                            let (g0, g1) = if let Some(rb) = r_b {
                                let mut v0 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                let mut v1 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                for s in 0..span {
                                    v0[s] = r_a[xb + s] as u16 + rb[xb + s] as u16;
                                    v1[s] = r_a[xb + span + s] as u16 + rb[xb + span + s] as u16;
                                }
                                (
                                    E::dot_u16(&eq_ref[..span], &v0[..span]),
                                    E::dot_u16(&eq_ref[..span], &v1[..span]),
                                )
                            } else {
                                (
                                    E::dot_u8(&eq_ref[..span], &r_a[xb..xb + span]),
                                    E::dot_u8(&eq_ref[..span], &r_a[xb + span..xb + pair_span]),
                                )
                            };
                            let g2 = g1.add(g1).sub(g0);

                            let q0 = xb / period;
                            let phase0 = xb - q0 * period;
                            let k0 = k_row + q0 * channels;
                            let q1 = (xb + span) / period;
                            let phase1 = (xb + span) - q1 * period;
                            let k1 = k_row + q1 * channels;
                            let hi0 = k0 >> lo_bits;
                            let k_max = (k0 + ks_ref[phase0]).max(k1 + ks_ref[phase1]) - 1;
                            if hi0 == (k_max >> lo_bits) {
                                if hi0 != *cur_hi {
                                    if *cur_hi != usize::MAX {
                                        let h = split_ref.hi[*cur_hi];
                                        totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                        totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                        totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                        *hi_acc = [E::ZERO; 3];
                                    }
                                    *cur_hi = hi0;
                                }
                                let f0_lo = convs_ref[phase0][k0 & mask];
                                let f1_lo = convs_ref[phase1][k1 & mask];
                                let f2_lo = f1_lo.add(f1_lo).sub(f0_lo);
                                hi_acc[0] = hi_acc[0].add(f0_lo.mul(g0));
                                hi_acc[1] = hi_acc[1].add(f1_lo.mul(g1));
                                hi_acc[2] = hi_acc[2].add(f2_lo.mul(g2));
                            } else {
                                let f0 = eval_row_half(k_row, xb);
                                let f1 = eval_row_half(k_row, xb + span);
                                let f2 = f1.add(f1).sub(f0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        }
                    };

                    let eval_out_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        let mut cur_hi = usize::MAX;
                        let mut hi_acc = [E::ZERO; 3];
                        if !is_straddle {
                            let p_row = row_in >> pair_shift;
                            for yo in yo_lo..yo_hi {
                                let r0 = &g_bytes[(2 * yo) * row_in..(2 * yo + 1) * row_in];
                                let r1 = &g_bytes[(2 * yo + 1) * row_in..(2 * yo + 2) * row_in];
                                let k_row = yo * row_out;
                                accum_aligned(
                                    k_row,
                                    0,
                                    p_row,
                                    r0,
                                    Some(r1),
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                            }
                        } else {
                            // `row_in = (2 * p_even + 1) * span`: row `2*yo` is pair-aligned with
                            // a trailing half, row `2*yo + 1` is shifted by `span` with a leading
                            // half, and their boundary forms the single straddling pair per `yo`.
                            let p_even = (row_in >> b).saturating_sub(1) >> 1;
                            for yo in yo_lo..yo_hi {
                                let r0 = &g_bytes[(2 * yo) * row_in..(2 * yo + 1) * row_in];
                                let r1 = &g_bytes[(2 * yo + 1) * row_in..(2 * yo + 2) * row_in];
                                let k_row = yo * row_out;
                                accum_aligned(
                                    k_row,
                                    0,
                                    p_even,
                                    r0,
                                    None,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                accum_aligned(
                                    k_row,
                                    span,
                                    p_even,
                                    r1,
                                    None,
                                    &mut totals,
                                    &mut cur_hi,
                                    &mut hi_acc,
                                );
                                let f0 = eval_row_half(k_row, row_in - span);
                                let f1 = eval_row_half(k_row, 0);
                                let g0 = E::dot_u8(eq_ref, &r0[row_in - span..row_in]);
                                let g1 = E::dot_u8(eq_ref, &r1[..span]);
                                let f2 = f1.add(f1).sub(f0);
                                let g2 = g1.add(g1).sub(g0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        }
                        if cur_hi != usize::MAX {
                            let h = split_ref.hi[cur_hi];
                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                        }
                        totals
                    };

                    let workers = threads.min(h_out.max(1));
                    if workers <= 1 || active_pairs < 1024 {
                        eval_out_rows(0, h_out)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, h_out, eval_out_rows) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if !is_switch && row_in % pair_span == 0 && g_bytes.len() >= n_v {
                    // Output-row sum-swap: input rows `2*yo` and `2*yo + 1` share identical
                    // `q_T` weights, so summing both rows before pairing halves the work and lets
                    // `split.hi` factor cleanly out of each slab.
                    let p_row = row_in >> pair_shift;
                    let lo_bits = split.lo_bits;
                    let mask = split.mask;

                    let eval_out_rows = |yo_lo: usize, yo_hi: usize| -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        let mut cur_hi = usize::MAX;
                        let mut hi_acc = [E::ZERO; 3];
                        for yo in yo_lo..yo_hi {
                            let r0 = &g_bytes[(2 * yo) * row_in..(2 * yo + 1) * row_in];
                            let r1 = &g_bytes[(2 * yo + 1) * row_in..(2 * yo + 2) * row_in];
                            let k_row = yo * row_out;
                            for px in 0..p_row {
                                let xb = px << pair_shift;
                                // Column sums of the two input rows (<= 510) for both halves.
                                let mut v0 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                let mut v1 = [0u16; 1 << (SELECTION_SWITCH_ROUND - 1)];
                                for s in 0..span {
                                    v0[s] = r0[xb + s] as u16 + r1[xb + s] as u16;
                                    v1[s] = r0[xb + span + s] as u16 + r1[xb + span + s] as u16;
                                }
                                let g0 = E::dot_u16(&eq_ref[..span], &v0[..span]);
                                let g1 = E::dot_u16(&eq_ref[..span], &v1[..span]);
                                let g2 = g1.add(g1).sub(g0);

                                let xx_min = xb / channels;
                                let xx_max = (xb + pair_span - 1) / channels;
                                let k_min = k_row + (xx_min >> 1) * channels;
                                let k_max = k_row + (xx_max >> 1) * channels + (channels - 1);
                                let hi0 = k_min >> lo_bits;
                                if hi0 == (k_max >> lo_bits) {
                                    if hi0 != cur_hi {
                                        if cur_hi != usize::MAX {
                                            let h = split_ref.hi[cur_hi];
                                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                                            hi_acc = [E::ZERO; 3];
                                        }
                                        cur_hi = hi0;
                                    }
                                    let mut f0_lo = E::ZERO;
                                    let mut f1_lo = E::ZERO;
                                    let mut xx0 = xx_min;
                                    let mut cc0 = xb - xx0 * channels;
                                    for s in 0..span {
                                        let k = k_row + (xx0 >> 1) * channels + cc0;
                                        f0_lo = f0_lo.add(eq_ref[s].mul(split_ref.lo[k & mask]));
                                        cc0 += 1;
                                        if cc0 == channels {
                                            cc0 = 0;
                                            xx0 += 1;
                                        }
                                    }
                                    for s in 0..span {
                                        let k = k_row + (xx0 >> 1) * channels + cc0;
                                        f1_lo = f1_lo.add(eq_ref[s].mul(split_ref.lo[k & mask]));
                                        cc0 += 1;
                                        if cc0 == channels {
                                            cc0 = 0;
                                            xx0 += 1;
                                        }
                                    }
                                    let f2_lo = f1_lo.add(f1_lo).sub(f0_lo);
                                    hi_acc[0] = hi_acc[0].add(f0_lo.mul(g0));
                                    hi_acc[1] = hi_acc[1].add(f1_lo.mul(g1));
                                    hi_acc[2] = hi_acc[2].add(f2_lo.mul(g2));
                                } else {
                                    let mut f0 = E::ZERO;
                                    let mut f1 = E::ZERO;
                                    let mut xx0 = xx_min;
                                    let mut cc0 = xb - xx0 * channels;
                                    for s in 0..span {
                                        let k = k_row + (xx0 >> 1) * channels + cc0;
                                        f0 = f0.add(eq_ref[s].mul(split_ref.eval(k)));
                                        cc0 += 1;
                                        if cc0 == channels {
                                            cc0 = 0;
                                            xx0 += 1;
                                        }
                                    }
                                    for s in 0..span {
                                        let k = k_row + (xx0 >> 1) * channels + cc0;
                                        f1 = f1.add(eq_ref[s].mul(split_ref.eval(k)));
                                        cc0 += 1;
                                        if cc0 == channels {
                                            cc0 = 0;
                                            xx0 += 1;
                                        }
                                    }
                                    let f2 = f1.add(f1).sub(f0);
                                    totals[0] = totals[0].add(f0.mul(g0));
                                    totals[1] = totals[1].add(f1.mul(g1));
                                    totals[2] = totals[2].add(f2.mul(g2));
                                }
                            }
                        }
                        if cur_hi != usize::MAX {
                            let h = split_ref.hi[cur_hi];
                            totals[0] = totals[0].add(h.mul(hi_acc[0]));
                            totals[1] = totals[1].add(h.mul(hi_acc[1]));
                            totals[2] = totals[2].add(h.mul(hi_acc[2]));
                        }
                        totals
                    };

                    let workers = threads.min(h_out.max(1));
                    if workers <= 1 || active_pairs < 1024 {
                        eval_out_rows(0, h_out)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, h_out, eval_out_rows) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else {
                    let eval_pairs = |p_lo: usize,
                                      p_hi: usize,
                                      mut out0: Option<&mut [E]>,
                                      mut out1: Option<&mut [E]>|
                     -> [E; 3] {
                        let mut totals = [E::ZERO; 3];
                        if p_lo >= p_hi {
                            return totals;
                        }
                        let mut j_cur = p_lo << pair_shift;
                        let mut y_cur = j_cur / row_in;
                        let mut xb_cur = j_cur - y_cur * row_in;
                        for p in p_lo..p_hi {
                            let p_base = j_cur;
                            let f0 = eval_downscale2x_half_block_at_ext(
                                w_in, h_in, channels, split_ref, convs_ref, ks_ref, eq_ref, p_base,
                                y_cur, xb_cur,
                            );
                            j_cur += span;
                            xb_cur += span;
                            while xb_cur >= row_in {
                                xb_cur -= row_in;
                                y_cur += 1;
                            }
                            let mid = j_cur;
                            let f1 = eval_downscale2x_half_block_at_ext(
                                w_in, h_in, channels, split_ref, convs_ref, ks_ref, eq_ref, mid,
                                y_cur, xb_cur,
                            );
                            j_cur += span;
                            xb_cur += span;
                            while xb_cur >= row_in {
                                xb_cur -= row_in;
                                y_cur += 1;
                            }
                            if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut())
                            {
                                s0[p - p_lo] = f0;
                                s1[p - p_lo] = f1;
                            }
                            if !(f0.is_zero() && f1.is_zero()) {
                                let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                                let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                                let f2 = f1.add(f1).sub(f0);
                                let g2 = g1.add(g1).sub(g0);
                                totals[0] = totals[0].add(f0.mul(g0));
                                totals[1] = totals[1].add(f1.mul(g1));
                                totals[2] = totals[2].add(f2.mul(g2));
                            }
                        }
                        totals
                    };

                    let workers = threads.min(active_pairs.max(1));
                    if !is_switch {
                        if workers <= 1 || active_pairs < 1024 {
                            eval_pairs(0, active_pairs, None, None)
                        } else {
                            let mut acc = [E::ZERO; 3];
                            for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                                eval_pairs(lo, hi, None, None)
                            }) {
                                acc[0] = acc[0].add(p[0]);
                                acc[1] = acc[1].add(p[1]);
                                acc[2] = acc[2].add(p[2]);
                            }
                            acc
                        }
                    } else if workers <= 1 || active_pairs < 256 {
                        eval_pairs(
                            0,
                            active_pairs,
                            Some(&mut fa_cur[..active_pairs]),
                            Some(&mut fa_1[..active_pairs]),
                        )
                    } else {
                        let chunk = crate::pool::split_len(active_pairs, workers);
                        let mut acc = [E::ZERO; 3];
                        let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                            .chunks_mut(chunk)
                            .zip(fa_1[..active_pairs].chunks_mut(chunk))
                            .collect();
                        for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                            let lo = w * chunk;
                            let hi = lo + s0.len();
                            eval_pairs(lo, hi, Some(s0), Some(s1))
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                }
            }

            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. }
                if geom::sc1_rot_fast_enabled() =>
            {
                let gm = geom::RotGeom { w_in, channels, x0, y0, cw, ch, rot };
                let split = rot_split.as_ref().unwrap_or(&split);
                if !is_switch && b <= geom::sc1_rot_direct_maxb() {
                    let ptab = geom::build_rot_direct_tables(&split.lo, &eq_r, threads);
                    peak_table_bytes = peak_table_bytes
                        .max(eq_w_bytes + eq_r.len() * elem + ptab.len() * elem);
                    geom::rot_direct_round(&gm, split, &ptab, &eq_r, g_bytes, threads)
                } else {
                let tab = geom::build_channel_tables(&split.lo, &eq_r, channels, threads);
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + eq_r.len() * elem
                        + tab.len() * elem
                        + if is_switch { 2 * alloc_len * elem } else { 0 },
                );
                let (pair_lo, pair_hi) = gm.pair_range(pair_shift);
                let pair_hi = pair_hi.min(active_pairs);
                let switch = if is_switch {
                    Some((&mut fa_cur[..], &mut fa_1[..]))
                } else {
                    None
                };
                let (split_ref, tab_ref, eq_ref) = (&split, &tab, &eq_r);
                geom::fbuf_round(pair_lo, pair_hi, b, g_bytes, &eq_r, threads, switch, |lo, hi, f0, f1| {
                    geom::rot_acc_f(&gm, split_ref, tab_ref, eq_ref, b, lo, hi, f0, f1)
                })
                }
            }

            EditDesc::CropRotate { w_in, channels, x0, y0, cw, ch, rot, .. } => {
                let row_in = w_in * channels;
                let split_ref = &split;
                let eq_ref = &eq_r;
                let eval_pairs = |p_lo: usize,
                                  p_hi: usize,
                                  mut out0: Option<&mut [E]>,
                                  mut out1: Option<&mut [E]>|
                 -> [E; 3] {
                    let mut totals = [E::ZERO; 3];
                    if p_lo >= p_hi {
                        return totals;
                    }
                    let mut j_cur = p_lo << pair_shift;
                    let mut y_cur = j_cur / row_in;
                    let mut xb_cur = j_cur - y_cur * row_in;
                    for p in p_lo..p_hi {
                        let p_base = j_cur;
                        let f0 = eval_crop_rotate_half_block_ext(
                            w_in, channels, x0, y0, cw, ch, rot, split_ref, eq_ref, y_cur, xb_cur,
                        );
                        j_cur += span;
                        xb_cur += span;
                        while xb_cur >= row_in {
                            xb_cur -= row_in;
                            y_cur += 1;
                        }
                        let mid = j_cur;
                        let f1 = eval_crop_rotate_half_block_ext(
                            w_in, channels, x0, y0, cw, ch, rot, split_ref, eq_ref, y_cur, xb_cur,
                        );
                        j_cur += span;
                        xb_cur += span;
                        while xb_cur >= row_in {
                            xb_cur -= row_in;
                            y_cur += 1;
                        }
                        if let (Some(s0), Some(s1)) = (out0.as_deref_mut(), out1.as_deref_mut()) {
                            s0[p - p_lo] = f0;
                            s1[p - p_lo] = f1;
                        }
                        if !(f0.is_zero() && f1.is_zero()) {
                            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_ref);
                            let g1 = eval_g_block_u8_ext(g_bytes, mid, eq_ref);
                            let f2 = f1.add(f1).sub(f0);
                            let g2 = g1.add(g1).sub(g0);
                            totals[0] = totals[0].add(f0.mul(g0));
                            totals[1] = totals[1].add(f1.mul(g1));
                            totals[2] = totals[2].add(f2.mul(g2));
                        }
                    }
                    totals
                };

                let workers = threads.min(active_pairs.max(1));
                if !is_switch {
                    if workers <= 1 || active_pairs < 1024 {
                        eval_pairs(0, active_pairs, None, None)
                    } else {
                        let mut acc = [E::ZERO; 3];
                        for p in crate::pool::par_map_range(workers, active_pairs, |lo, hi| {
                            eval_pairs(lo, hi, None, None)
                        }) {
                            acc[0] = acc[0].add(p[0]);
                            acc[1] = acc[1].add(p[1]);
                            acc[2] = acc[2].add(p[2]);
                        }
                        acc
                    }
                } else if workers <= 1 || active_pairs < 256 {
                    eval_pairs(
                        0,
                        active_pairs,
                        Some(&mut fa_cur[..active_pairs]),
                        Some(&mut fa_1[..active_pairs]),
                    )
                } else {
                    let chunk = crate::pool::split_len(active_pairs, workers);
                    let mut acc = [E::ZERO; 3];
                    let items: Vec<(&mut [E], &mut [E])> = fa_cur[..active_pairs]
                        .chunks_mut(chunk)
                        .zip(fa_1[..active_pairs].chunks_mut(chunk))
                        .collect();
                    for p in crate::pool::par_map_items(workers, items, |w, (s0, s1)| {
                        let lo = w * chunk;
                        let hi = lo + s0.len();
                        eval_pairs(lo, hi, Some(s0), Some(s1))
                    }) {
                        acc[0] = acc[0].add(p[0]);
                        acc[1] = acc[1].add(p[1]);
                        acc[2] = acc[2].add(p[2]);
                    }
                    acc
                }
            }

            EditDesc::Downscale { .. }
            | EditDesc::CropDownscale { .. }
            | EditDesc::CropGrayscale { .. }
            | EditDesc::CropBoxBlur { .. }
                if geom::sc1_periodic_fast_enabled() =>
            {
                let gm = match *desc {
                    EditDesc::Downscale { w_in, h_in, channels, factor } => geom::PerGeom {
                        kind: geom::PerKind::Down(factor),
                        w_in,
                        channels,
                        x0: 0,
                        y0: 0,
                        cw: w_in,
                        ch: h_in,
                    },
                    EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                        geom::PerGeom {
                            kind: geom::PerKind::Down(factor),
                            w_in,
                            channels,
                            x0,
                            y0,
                            cw,
                            ch,
                        }
                    }
                    EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => geom::PerGeom {
                        kind: geom::PerKind::Gray,
                        w_in,
                        channels: 3,
                        x0,
                        y0,
                        cw,
                        ch,
                    },
                    EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => geom::PerGeom {
                        kind: geom::PerKind::Blur,
                        w_in,
                        channels,
                        x0,
                        y0,
                        cw,
                        ch,
                    },
                    _ => unreachable!(),
                };
                let (convs, k_spans) = geom::build_periodic_conv(&gm, &split.lo, &eq_r, threads);
                let conv_bytes: usize = convs.iter().map(|v| v.len() * elem).sum();
                peak_table_bytes = peak_table_bytes.max(
                    eq_w_bytes
                        + eq_r.len() * elem
                        + conv_bytes
                        + if is_switch { 2 * alloc_len * elem } else { 0 },
                );
                let (pair_lo, pair_hi) = gm.pair_range(pair_shift);
                let pair_hi = pair_hi.min(active_pairs);
                if !is_switch && b <= geom::sc1_periodic_direct_maxb() {
                    geom::periodic_round_direct(&gm, &split, &convs, &k_spans, &eq_r, b, g_bytes, threads)
                } else {
                let switch = if is_switch {
                    Some((&mut fa_cur[..], &mut fa_1[..]))
                } else {
                    None
                };
                let (split_ref, convs_ref, ks_ref, eq_ref) = (&split, &convs, &k_spans, &eq_r);
                geom::fbuf_round(pair_lo, pair_hi, b, g_bytes, &eq_r, threads, switch, |lo, hi, f0, f1| {
                    geom::periodic_acc_f(&gm, split_ref, convs_ref, ks_ref, eq_ref, b, lo, hi, f0, f1)
                })
                }
            }

            EditDesc::Downscale { w_in, h_in, channels, factor } => {
                let row_in = w_in * channels;
                let split_ref = &split;
                let eq_ref = &eq_r;
                run_streaming_pair_round_ext(
                    active_pairs,
                    span,
                    pair_shift,
                    row_in,
                    g_bytes,
                    eq_ref,
                    threads,
                    is_switch,
                    &mut fa_cur,
                    &mut fa_1,
                    |y_cur, xb_cur| {
                        eval_downscale_window_half_block_ext(
                            w_in, channels, 0, 0, w_in, h_in, factor, split_ref, eq_ref, y_cur,
                            xb_cur,
                        )
                    },
                )
            }

            EditDesc::CropDownscale { w_in, channels, x0, y0, cw, ch, factor, .. } => {
                let row_in = w_in * channels;
                let split_ref = &split;
                let eq_ref = &eq_r;
                run_streaming_pair_round_ext(
                    active_pairs,
                    span,
                    pair_shift,
                    row_in,
                    g_bytes,
                    eq_ref,
                    threads,
                    is_switch,
                    &mut fa_cur,
                    &mut fa_1,
                    |y_cur, xb_cur| {
                        eval_downscale_window_half_block_ext(
                            w_in, channels, x0, y0, cw, ch, factor, split_ref, eq_ref, y_cur,
                            xb_cur,
                        )
                    },
                )
            }

            EditDesc::CropGrayscale { w_in, x0, y0, cw, ch, .. } => {
                let row_in = w_in * 3;
                let split_ref = &split;
                let eq_ref = &eq_r;
                run_streaming_pair_round_ext(
                    active_pairs,
                    span,
                    pair_shift,
                    row_in,
                    g_bytes,
                    eq_ref,
                    threads,
                    is_switch,
                    &mut fa_cur,
                    &mut fa_1,
                    |y_cur, xb_cur| {
                        eval_crop_grayscale_half_block_ext(
                            w_in, x0, y0, cw, ch, split_ref, eq_ref, y_cur, xb_cur,
                        )
                    },
                )
            }

            EditDesc::CropBoxBlur { w_in, channels, x0, y0, cw, ch, .. } => {
                let row_in = w_in * channels;
                let split_ref = &split;
                let eq_ref = &eq_r;
                run_streaming_pair_round_ext(
                    active_pairs,
                    span,
                    pair_shift,
                    row_in,
                    g_bytes,
                    eq_ref,
                    threads,
                    is_switch,
                    &mut fa_cur,
                    &mut fa_1,
                    |y_cur, xb_cur| {
                        eval_crop_box_blur_half_block_ext(
                            w_in, channels, x0, y0, cw, ch, split_ref, eq_ref, y_cur, xb_cur,
                        )
                    },
                )
            }



            EditDesc::Crop { .. } => unreachable!(),
        };
        if let Some(c) = sel_conv_lo {
            prev_blur_conv_lo = Some(c);
        }

        if let Some(t) = t_rb_box {
            r_d[b] = t.elapsed().saturating_sub(tbl_d.saturating_sub(tbl_before_b));
        }
        let t_mask_b = if prof_box { Some(std::time::Instant::now()) } else { None };
        let (poly, r) = sink.on_round(tr, b, poly);
        if let Some(t) = t_mask_b {
            mask_d += t.elapsed();
        }
        round_polys.push(poly);
        challenges.push(r);
        if let Some(t) = t_rb {
            eprintln!("SC1_PROFILE round={b} ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    let r_sw = challenges[k_switch - 1];
    drop(split);
    drop(rot_split);
    drop(resize_tables);
    drop(crop_resize_tables);

    let (fold_fa_d, ga_cur, first_poly, mat_ga_d) = if opts.dense_simd {
        // Fused SIMD switchover pass: folds `fa_cur` in place with `fa_1` and `r_sw` while
        // materializing `ga_cur` and computing the first dense round polynomial in one pass.
        let t_ga = if prof { Some(std::time::Instant::now()) } else { None };
        let t_eq_full = if prof_box { Some(std::time::Instant::now()) } else { None };
        let eq_full = eq_table_ext(&challenges);
        if let Some(t) = t_eq_full {
            tbl_d += t.elapsed();
        }
        let eq_full_bytes = eq_full.len() * elem;
        let t_alloc_ga = if prof_box { Some(std::time::Instant::now()) } else { None };
        let mut ga_cur = if opts.alloc_par {
            Vec::with_capacity(alloc_len)
        } else {
            vec![E::ZERO; alloc_len]
        };
        if let Some(t) = t_alloc_ga {
            alloc_d += t.elapsed();
        }
        peak_table_bytes = peak_table_bytes.max(3 * alloc_len * elem + eq_full_bytes);
        let t_mat_ga = if prof_box { Some(std::time::Instant::now()) } else { None };
        let first_poly = if opts.alloc_par {
            let p = fold_fa_and_materialize_ga_uninit_par(
                &mut fa_cur,
                &fa_1,
                r_sw,
                &mut ga_cur.spare_capacity_mut()[..alloc_len],
                g_bytes,
                &eq_full,
                k_switch,
                threads,
                opts.dense_v2,
            );
            // SAFETY: `fold_fa_and_materialize_ga_uninit_par` initialized every slot in `0..alloc_len`.
            unsafe {
                ga_cur.set_len(alloc_len);
            }
            p
        } else {
            fold_fa_and_materialize_ga_uninit_par(
                &mut fa_cur,
                &fa_1,
                r_sw,
                slice_as_uninit_mut(&mut ga_cur),
                g_bytes,
                &eq_full,
                k_switch,
                threads,
                opts.dense_v2,
            )
        };
        drop(fa_1);
        drop(eq_full);
        let mat_ga_d = t_mat_ga.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        if let Some(t) = t_ga {
            eprintln!("SC1_PROFILE phase=mat_ga ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
        }
        (std::time::Duration::ZERO, ga_cur, first_poly, mat_ga_d)
    } else {
        let t_fold = if prof || prof_box { Some(std::time::Instant::now()) } else { None };
        // Fold `fa_cur` in-place using `fa_1` and the switchover challenge `r_sw = challenges[k_switch - 1]`.
        {
            let workers = threads.min(alloc_len / PAR_THRESHOLD).max(1);
            if workers <= 1 {
                for i in 0..alloc_len {
                    let a = fa_cur[i];
                    fa_cur[i] = a.add(r_sw.mul(fa_1[i].sub(a)));
                }
            } else {
                let chunk = crate::pool::split_len(alloc_len, workers);
                let src1 = &fa_1;
                crate::pool::par_chunks_mut(workers, &mut fa_cur, chunk, |w, dst_slice| {
                    let lo = w * chunk;
                    let s1_slice = &src1[lo..lo + dst_slice.len()];
                    for (a_ref, &b_val) in dst_slice.iter_mut().zip(s1_slice.iter()) {
                        let a = *a_ref;
                        *a_ref = a.add(r_sw.mul(b_val.sub(a)));
                    }
                });
            }
        }
        drop(fa_1);
        let fold_fa_d = t_fold.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        if prof {
            eprintln!("SC1_PROFILE phase=fold ms={:.2}", fold_fa_d.as_secs_f64() * 1e3);
        }

        let t_ga = if prof { Some(std::time::Instant::now()) } else { None };
        // Materialize `ga_cur` and compute the first dense round polynomial in one fused pass.
        let t_eq_full = if prof_box { Some(std::time::Instant::now()) } else { None };
        let eq_full = eq_table_ext(&challenges);
        if let Some(t) = t_eq_full {
            tbl_d += t.elapsed();
        }
        let eq_full_bytes = eq_full.len() * elem;
        let t_alloc_ga = if prof_box { Some(std::time::Instant::now()) } else { None };
        let mut ga_cur = if opts.alloc_par {
            Vec::with_capacity(alloc_len)
        } else {
            vec![E::ZERO; alloc_len]
        };
        if let Some(t) = t_alloc_ga {
            alloc_d += t.elapsed();
        }
        peak_table_bytes = peak_table_bytes.max(2 * alloc_len * elem + eq_full_bytes);
        let t_mat_ga = if prof_box { Some(std::time::Instant::now()) } else { None };
        let first_poly = if opts.alloc_par {
            let p = materialize_ga_and_round_poly_uninit_par(
                &fa_cur,
                &mut ga_cur.spare_capacity_mut()[..alloc_len],
                g_bytes,
                &eq_full,
                k_switch,
                threads,
            );
            // SAFETY: `materialize_ga_and_round_poly_uninit_par` initialized every slot in `0..alloc_len`.
            unsafe {
                ga_cur.set_len(alloc_len);
            }
            p
        } else {
            materialize_ga_and_round_poly_par(
                &fa_cur, &mut ga_cur, g_bytes, &eq_full, k_switch, threads,
            )
        };
        drop(eq_full);
        let mat_ga_d = t_mat_ga.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        if let Some(t) = t_ga {
            eprintln!("SC1_PROFILE phase=mat_ga ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
        }
        (fold_fa_d, ga_cur, first_poly, mat_ga_d)
    };

    let t_dense = if prof { Some(std::time::Instant::now()) } else { None };
    // Pre-allocate ping-pong partner buffers once for all remaining rounds.
    let half_alloc = padded_active_len(active_len.div_ceil(2), dense_len >> 1);
    let t_alloc_nxt = if prof_box { Some(std::time::Instant::now()) } else { None };
    let (fa_nxt, ga_nxt) = if opts.alloc_par {
        (Vec::with_capacity(half_alloc), Vec::with_capacity(half_alloc))
    } else {
        (vec![E::ZERO; half_alloc], vec![E::ZERO; half_alloc])
    };
    if let Some(t) = t_alloc_nxt {
        alloc_d += t.elapsed();
    }
    let dense_bytes = (2 * alloc_len + 2 * half_alloc) * elem;
    peak_table_bytes = peak_table_bytes.max(dense_bytes);

    let mut dense_mask_d = std::time::Duration::ZERO;
    let t_dense_box = if prof_box { Some(std::time::Instant::now()) } else { None };
    let evals = run_fused_dense_product_rounds(
        fa_cur,
        ga_cur,
        fa_nxt,
        ga_nxt,
        dense_len,
        active_len,
        first_poly,
        k_switch,
        num_vars,
        tr,
        threads,
        sink,
        &mut round_polys,
        &mut challenges,
        if prof_box { Some(&mut dense_mask_d) } else { None },
        opts.dense_simd,
        opts.dense_v2,
    );
    let dense_d = t_dense_box
        .map_or(std::time::Duration::ZERO, |t| t.elapsed().saturating_sub(dense_mask_d));
    mask_d += dense_mask_d;
    if let Some(t) = t_dense {
        eprintln!("SC1_PROFILE phase=dense ms={:.2}", t.elapsed().as_secs_f64() * 1e3);
    }
    if let Some(t0) = t_total {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        eprintln!(
            "SC1_PROF r0={:.2} r1={:.2} r2={:.2} r3={:.2} r4={:.2} r5={:.2} fold_fa={:.2} mat_ga={:.2} dense={:.2} tbl={:.2} alloc={:.2} mask={:.2} setup={:.2} total={:.2}",
            ms(r_d[0]),
            ms(r_d[1]),
            ms(r_d[2]),
            ms(r_d[3]),
            ms(r_d[4]),
            ms(r_d[5]),
            ms(fold_fa_d),
            ms(mat_ga_d),
            ms(dense_d),
            ms(tbl_d),
            ms(alloc_d),
            ms(mask_d),
            ms(setup_d),
            ms(t0.elapsed()),
        );
    }

    (round_polys, challenges, evals, peak_table_bytes)
}

/// Single-pass degree-2 sum-check over extension field `E` for an arbitrary owned `f: Vec<E>`
/// table and 8-bit `g_bytes` (implicitly zero-padded to `f.len()`), streaming `g_bytes` in
/// Round 0 with `E::Acc` delayed reduction, folding `f` in-place after Round 0, and reusing
/// ping-pong buffers across all remaining rounds.
///
/// Produces bit-identical proofs, challenges, and final evaluations to `prove_product_mixed_ext`.
pub fn prove_product_u8_single_owned_ext<E: ExtField>(
    f: Vec<E>,
    g_bytes: &[u8],
    tr: &mut Transcript,
    threads: usize,
) -> (SumcheckProofExt<E>, Vec<E>, (E, E), usize) {
    let mut sink = UnmaskedSc1Sink { claim: E::ZERO };
    let (round_polys, challenges, evals, peak_table_bytes) =
        prove_product_u8_single_owned_ext_with_sink(f, g_bytes, tr, threads, &mut sink);
    (
        SumcheckProofExt { claim: sink.claim, round_polys },
        challenges,
        evals,
        peak_table_bytes,
    )
}

fn prove_product_u8_single_owned_ext_with_sink<E: ExtField, S: Sc1RoundSink<E>>(
    f: Vec<E>,
    g_bytes: &[u8],
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 2]>, Vec<E>, (E, E), usize) {
    let n = f.len();
    assert!(n.is_power_of_two(), "table length must be a power of two");
    assert!(g_bytes.len() <= n, "g_bytes length exceeds table length");
    let num_vars = n.trailing_zeros() as usize;
    let elem = core::mem::size_of::<E>();
    let mut peak_table_bytes = n * elem;

    if num_vars == 0 {
        let g0 = F(byte_at(g_bytes, 0) as u64);
        sink.on_zero_vars(tr, f[0], g0);
        return (
            Vec::new(),
            Vec::new(),
            (f[0], E::from_base(g0)),
            peak_table_bytes,
        );
    }

    let threads = threads.max(1);
    let half0 = n >> 1;
    let round0_range = |f_ref: &[E], lo: usize, hi: usize| -> [E; 3] {
        let mut acc0 = E::Acc::ZERO;
        let mut acc1 = E::Acc::ZERO;
        let mut acc_s = E::Acc::ZERO;
        for i in lo..hi {
            let f0 = f_ref[2 * i];
            let f1 = f_ref[2 * i + 1];
            if f0.is_zero() && f1.is_zero() {
                continue;
            }
            let g0 = byte_at(g_bytes, 2 * i);
            let g1 = byte_at(g_bytes, 2 * i + 1);
            if g0 == 0 && g1 == 0 {
                continue;
            }
            acc0.mac_u8(f0, g0);
            acc1.mac_u8(f1, g1);
            acc_s.mac_pair_sum_u8(f0, f1, g0, g1);
        }
        let s0 = acc0.reduce();
        let s1 = acc1.reduce();
        let ss = acc_s.reduce();
        let three_s0 = s0.add(s0).add(s0);
        let two_s1 = s1.add(s1);
        let six_s1 = two_s1.add(two_s1).add(two_s1);
        let two_ss = ss.add(ss);
        let s2 = three_s0.add(six_s1).sub(two_ss);
        [s0, s1, s2]
    };

    let poly0_raw = {
        let workers = threads.min(half0 / PAR_THRESHOLD).max(1);
        if workers <= 1 {
            round0_range(&f, 0, half0)
        } else {
            let f_ref = &f;
            let mut acc = [E::ZERO; 3];
            for p in crate::pool::par_map_range(workers, half0, |lo, hi| round0_range(f_ref, lo, hi))
            {
                acc[0] = acc[0].add(p[0]);
                acc[1] = acc[1].add(p[1]);
                acc[2] = acc[2].add(p[2]);
            }
            acc
        }
    };

    let (poly0, r0) = sink.on_round0(tr, num_vars, poly0_raw);

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    round_polys.push(poly0);
    challenges.push(r0);

    // Fold `f` into half-length `fa_cur` and drop full-length `f` before allocating `ga_cur`.
    let mut fa_cur = vec![E::ZERO; half0];
    fold_into_field_par(&f, &mut fa_cur, r0, threads);
    peak_table_bytes = peak_table_bytes.max((n + half0) * elem);
    drop(f);

    let mut ga_cur = vec![E::ZERO; half0];
    {
        let workers = threads.min(half0 / PAR_THRESHOLD).max(1);
        let fold_u8_elem = |i: usize| -> E {
            let a = byte_at(g_bytes, 2 * i) as i64;
            let b = byte_at(g_bytes, 2 * i + 1) as i64;
            let diff = b - a;
            if diff == 0 {
                E::from_base(F(a as u64))
            } else if diff > 0 {
                E::from_base(F(a as u64)).add(r0.mul_f(F(diff as u64)))
            } else {
                E::from_base(F(a as u64)).sub(r0.mul_f(F((-diff) as u64)))
            }
        };
        if workers <= 1 {
            for (i, dst) in ga_cur.iter_mut().enumerate() {
                *dst = fold_u8_elem(i);
            }
        } else {
            let chunk = crate::pool::split_len(half0, workers);
            crate::pool::par_chunks_mut(workers, &mut ga_cur, chunk, |w, dst_slice| {
                let lo = w * chunk;
                for (off, dst) in dst_slice.iter_mut().enumerate() {
                    *dst = fold_u8_elem(lo + off);
                }
            });
        }
    }

    if num_vars == 1 {
        peak_table_bytes = peak_table_bytes.max(2 * half0 * elem);
        return (round_polys, challenges, (fa_cur[0], ga_cur[0]), peak_table_bytes);
    }

    let quarter = half0 >> 1;
    let fa_nxt = vec![E::ZERO; quarter];
    let ga_nxt = vec![E::ZERO; quarter];
    peak_table_bytes = peak_table_bytes.max((2 * half0 + 2 * quarter) * elem);

    let first_poly = round_poly_field_par(&fa_cur[..half0], &ga_cur[..half0], threads);
    let evals = run_fused_dense_product_rounds(
        fa_cur,
        ga_cur,
        fa_nxt,
        ga_nxt,
        half0,
        half0,
        first_poly,
        1,
        num_vars,
        tr,
        threads,
        sink,
        &mut round_polys,
        &mut challenges,
        None,
        sc1_dense_simd_enabled(),
        sc1_dense_v2_enabled(),
    );

    (round_polys, challenges, evals, peak_table_bytes)
}

/// Degree-3 sum-check proof over extension field `E` (3 evaluations `[g(0), g(2), g(3)]` per
/// round; `g(1) = running - g(0)` is reconstructed by the verifier before transcript absorption).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicSumcheckProofExt<E> {
    pub claim: E,
    pub round_polys: Vec<[E; 3]>,
}

/// Degree-3 sum-check proof over `F_{q^4}`.
pub type CubicSumcheckProof4 = CubicSumcheckProofExt<Fq4>;

/// 4-node Lagrange interpolation of a degree-3 polynomial from `[g(0), g(1), g(2), g(3)]` at `r`:
/// `g(r) = -(r-1)(r-2)(r-3)/6 * g(0) + r(r-2)(r-3)/2 * g(1) - r(r-1)(r-3)/2 * g(2) + r(r-1)(r-2)/6 * g(3)`.
#[inline]
pub fn eval_deg3_ext<E: ExtField>(p: &[E; 4], r: E) -> E {
    let two = E::from_u64(2);
    let three = E::from_u64(3);
    let rm1 = r.sub(E::ONE);
    let rm2 = r.sub(two);
    let rm3 = r.sub(three);
    let t0 = p[0].mul(rm1.mul(rm2).mul(rm3)).mul_f(SIX_INV).neg();
    let t1 = p[1].mul(r.mul(rm2).mul(rm3)).mul_f(TWO_INV);
    let t2 = p[2].mul(r.mul(rm1).mul(rm3)).mul_f(TWO_INV).neg();
    let t3 = p[3].mul(r.mul(rm1).mul(rm2)).mul_f(SIX_INV);
    t0.add(t1).add(t2).add(t3)
}

fn absorb_cubic_range_header<E: ExtField>(
    tr: &mut Transcript,
    num_vars: usize,
    num_planes: usize,
    claim: E,
) {
    tr.absorb_bytes(b"domain", DOMAIN_CUBIC_RANGE);
    tr.absorb_u64(b"ext_degree", E::DEGREE as u64);
    tr.absorb_u64(b"num_vars", num_vars as u64);
    tr.absorb_u64(b"num_planes", num_planes as u64);
    tr.absorb_ext(claim);
}

fn absorb_masked_sc2_header(
    tr: &mut Transcript,
    num_vars: usize,
    num_planes: usize,
    s_rem_hat: Fq4,
) {
    tr.absorb_bytes(b"domain", DOMAIN_MASKED_SC2);
    tr.absorb_u64(b"ext_degree", Fq4::DEGREE as u64);
    tr.absorb_u64(b"num_vars", num_vars as u64);
    tr.absorb_u64(b"num_planes", num_planes as u64);
    tr.absorb_ext(s_rem_hat);
}

/// Internal per-round transcript sink shared between unmasked non-ZK cubic `SC2` and
/// Libra-masked ZK cubic `SC2`.
trait Sc2RoundSink<E: ExtField> {
    fn on_zero_vars(&mut self, tr: &mut Transcript, num_planes: usize, raw_claim: E);
    fn on_round0(
        &mut self,
        tr: &mut Transcript,
        num_vars: usize,
        num_planes: usize,
        f_poly0: [E; 4],
    ) -> ([E; 3], E);
    fn on_round(&mut self, tr: &mut Transcript, round: usize, f_poly: [E; 4]) -> ([E; 3], E);
}

/// Zero-overhead unmasked sink preserving bit-identical non-ZK `SC2` transcripts.
struct UnmaskedSc2Sink<E> {
    claim: E,
}

impl<E: ExtField> Sc2RoundSink<E> for UnmaskedSc2Sink<E> {
    #[inline]
    fn on_zero_vars(&mut self, tr: &mut Transcript, num_planes: usize, raw_claim: E) {
        self.claim = raw_claim;
        absorb_cubic_range_header(tr, 0, num_planes, self.claim);
    }

    #[inline]
    fn on_round0(
        &mut self,
        tr: &mut Transcript,
        num_vars: usize,
        num_planes: usize,
        f_poly0: [E; 4],
    ) -> ([E; 3], E) {
        self.claim = f_poly0[0].add(f_poly0[1]);
        absorb_cubic_range_header(tr, num_vars, num_planes, self.claim);
        tr.absorb_cubic_round_poly_ext(&f_poly0);
        let r0 = tr.challenge_ext::<E>(SC2_ROUND_LABEL);
        ([f_poly0[0], f_poly0[2], f_poly0[3]], r0)
    }

    #[inline]
    fn on_round(&mut self, tr: &mut Transcript, _round: usize, f_poly: [E; 4]) -> ([E; 3], E) {
        tr.absorb_cubic_round_poly_ext(&f_poly);
        let r = tr.challenge_ext::<E>(SC2_ROUND_LABEL);
        ([f_poly[0], f_poly[2], f_poly[3]], r)
    }
}

/// Libra-masked ZK cubic `SC2` round sink over `F_{q^4}` adding
/// `2^{-(i + 1)} * delta_link + rho_sc2 * g_sc2,i(t)` in `O(1)` per round.
struct MaskedSc2Sink<'a> {
    mask: &'a CubicUniSumMask4,
    delta_link: Fq4,
    s_rem_hat: Fq4,
    mask_sum: Fq4,
    rho: Fq4,
    mask_prefix: Fq4,
    mask_suffix: Fq4,
    link_scale: F,
    e_final: Fq4,
}

impl<'a> MaskedSc2Sink<'a> {
    fn new(mask: &'a CubicUniSumMask4, delta_link: Fq4) -> Self {
        Self {
            mask,
            delta_link,
            s_rem_hat: Fq4::ZERO,
            mask_sum: Fq4::ZERO,
            rho: Fq4::ZERO,
            mask_prefix: mask.c0,
            mask_suffix: Fq4::ZERO,
            link_scale: TWO_INV,
            e_final: Fq4::ZERO,
        }
    }

    fn finish_round(
        &mut self,
        tr: &mut Transcript,
        round: usize,
        f_poly: [Fq4; 4],
    ) -> ([Fq4; 3], Fq4) {
        let g_ev = self.mask.round_evals(round, self.mask_prefix, self.mask_suffix);
        let link_term = self.delta_link.mul_f(self.link_scale);
        let h_poly = [
            f_poly[0].add(link_term).add(self.rho.mul(g_ev[0])),
            f_poly[1].add(link_term).add(self.rho.mul(g_ev[1])),
            f_poly[2].add(link_term).add(self.rho.mul(g_ev[2])),
            f_poly[3].add(link_term).add(self.rho.mul(g_ev[3])),
        ];
        tr.absorb_cubic_round_poly_ext(&h_poly);
        let r = tr.challenge_fq4(MASKED_SC2_ROUND_LABEL);

        let c = self.mask.coeffs[round];
        let r2 = r.square();
        let r3 = r2.mul(r);
        self.mask_prefix = self
            .mask_prefix
            .add(c[0].mul(r))
            .add(c[1].mul(r2))
            .add(c[2].mul(r3));
        if round + 1 < self.mask.coeffs.len() {
            let cn = self.mask.coeffs[round + 1];
            self.mask_suffix = self.mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
        }
        self.link_scale = self.link_scale.mul(TWO_INV);
        self.e_final = eval_deg3_ext(&h_poly, r);
        ([h_poly[0], h_poly[2], h_poly[3]], r)
    }
}

impl<'a> Sc2RoundSink<Fq4> for MaskedSc2Sink<'a> {
    fn on_zero_vars(&mut self, tr: &mut Transcript, num_planes: usize, raw_claim: Fq4) {
        self.s_rem_hat = raw_claim.add(self.delta_link);
        self.mask_sum = self.mask.total_sum();
        absorb_masked_sc2_header(tr, 0, num_planes, self.s_rem_hat);
        tr.absorb_ext(self.mask_sum);
        self.rho = tr.challenge_fq4_nonzero(MASKED_SC2_RHO_LABEL);
        self.mask_prefix = self.mask.c0;
        self.e_final = self.s_rem_hat.add(self.rho.mul(self.mask_sum));
    }

    fn on_round0(
        &mut self,
        tr: &mut Transcript,
        num_vars: usize,
        num_planes: usize,
        f_poly0: [Fq4; 4],
    ) -> ([Fq4; 3], Fq4) {
        self.s_rem_hat = f_poly0[0].add(f_poly0[1]).add(self.delta_link);
        self.mask_sum = self.mask.total_sum();
        absorb_masked_sc2_header(tr, num_vars, num_planes, self.s_rem_hat);
        tr.absorb_ext(self.mask_sum);
        self.rho = tr.challenge_fq4_nonzero(MASKED_SC2_RHO_LABEL);

        self.mask_prefix = self.mask.c0;
        let mut suffix = Fq4::ZERO;
        for c in self.mask.coeffs.iter().skip(1) {
            suffix = suffix.add(c[0]).add(c[1]).add(c[2]);
        }
        self.mask_suffix = suffix;
        self.link_scale = TWO_INV;
        self.finish_round(tr, 0, f_poly0)
    }

    fn on_round(&mut self, tr: &mut Transcript, round: usize, f_poly: [Fq4; 4]) -> ([Fq4; 3], Fq4) {
        self.finish_round(tr, round, f_poly)
    }
}

/// Evaluate the four linear basis weights `[1-r, r, 3r-1, 5r-2]` of `eq_1(r, t) = (1-r)(1-t) + r*t`
/// at `t in {0, 1, 2, 3}`, scaled by a running prefix scalar `c`.
#[inline]
fn eq1_four_nodes<E: ExtField>(r: E, c: E) -> [E; 4] {
    let e0 = E::ONE.sub(r);
    let e1 = r;
    let step = e1.sub(e0);
    let e2 = e1.add(step);
    let e3 = e2.add(step);
    [c.mul(e0), c.mul(e1), c.mul(e2), c.mul(e3)]
}

#[inline(always)]
fn signed_i128_to_f(x: i128) -> F {
    if x >= 0 {
        F(reduce128_pub(x as u128))
    } else {
        F(reduce128_pub(x.unsigned_abs())).neg()
    }
}

#[inline]
fn signed_i128_to_f_legacy(x: i128) -> F {
    if x >= 0 {
        F::from_u64((x as u128 % P as u128) as u64)
    } else {
        let mag = (x.unsigned_abs() % P as u128) as u64;
        F(mag).neg()
    }
}

/// Whether `SC_norm` uses fast modular reduction (`reduce128_pub`) and fused fold+eval rounds
/// (default `true`; set `STELE_SC_NORM_FAST=0` for the legacy unfused path).
fn sc_norm_fast_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("STELE_SC_NORM_FAST").ok().as_deref(), Some("0")))
}

/// Switchover round for the streaming bit-packed cubic range sum-check (`2^6 = 64` bits = 1 `u64` word).
const SC2_SWITCH_ROUND: usize = 6;

/// Precompute the 16-entry subset-sum LUT for up to 4 extension-field basis weights `eq_slice`.
#[inline]
fn build_nibble_lut_ext<E: ExtField>(eq_slice: &[E]) -> [E; 16] {
    let mut lut = [E::ZERO; 16];
    let n = eq_slice.len().min(4);
    for m in 1..(1usize << n) {
        let bit = m.trailing_zeros() as usize;
        lut[m] = lut[m ^ (1usize << bit)].add(eq_slice[bit]);
    }
    lut
}

/// Row offsets for the 120 unordered non-zero nibble pairs `(a, b)` with `1 <= a <= b <= 15`.
const NIBBLE_TRI_OFF: [usize; 16] =
    [0, 0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105];

#[inline(always)]
fn nibble_tri_idx(x: usize, y: usize) -> usize {
    let (a, b) = if x <= y { (x, y) } else { (y, x) };
    NIBBLE_TRI_OFF[b] + a - 1
}

/// Level-1 bucketing mode for `sc2` rounds R3–R5 (`STELE_SC2_BUCKET`):
/// - `0`: legacy path (R3 partial bucketing; R4/R5 direct per-pair multiplication)
/// - `1`: full bucketing in R3 and R4 (`L0/L1/Q0/Q1/C01`) and linear bucketing in R5
///   (default when AVX-512F ZMM or AVX2 YMM buckets are enabled)
/// - `2`: full bucketing in R3, `L0/L1/Q0/Q1` bucketing in R4 (direct `D2`),
///   and linear bucketing in R5 (default on other scalar paths)
///
/// Apple cores also default to `1`: their wide scalar multipliers make the extra `C01` buckets
/// cheaper than the direct `D2` products of mode `2`.
fn sc2_bucket_mode() -> u8 {
    static ENV_MODE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    let explicit = *ENV_MODE.get_or_init(|| match std::env::var("STELE_SC2_BUCKET").ok().as_deref() {
        Some("0") => Some(0),
        Some("1") => Some(1),
        Some("2") => Some(2),
        _ => None,
    });
    explicit.unwrap_or_else(|| {
        if sc2_avx512_buckets_enabled() || sc2_avx2_buckets_enabled() || cfg!(target_os = "macos") {
            1
        } else {
            2
        }
    })
}

/// Precompute the 256-entry subset-sum LUT for up to 8 extension-field basis weights `eq_slice`.
#[inline]
fn build_byte_lut_ext<E: ExtField>(eq_slice: &[E]) -> [E; 256] {
    let mut lut = [E::ZERO; 256];
    let n = eq_slice.len().min(8);
    for m in 1..(1usize << n) {
        let bit = m.trailing_zeros() as usize;
        lut[m] = lut[m ^ (1usize << bit)].add(eq_slice[bit]);
    }
    lut
}

/// Recover all four linear evaluations `[L0, L1, 2*L1 - L0, 3*L1 - 2*L0]` from `(L0, L1)`.
#[inline]
fn finish_cubic_lin<E: ExtField>(l0: E, l1: E) -> [E; 4] {
    let diff = l1.sub(l0);
    let l2 = l1.add(diff);
    let l3 = l2.add(diff);
    [l0, l1, l2, l3]
}

/// Recover all four quadratic Booleanity evaluations `[Q0, Q1, 2*Q1 - Q0 + 2*D2, 3*Q1 - 2*Q0 + 6*D2]`
/// from `(Q0, Q1, D2)` where `D2 = sum et * (b1 - b0)^2`.
#[inline]
fn finish_cubic_bool<E: ExtField>(q0: E, q1: E, d2: E) -> [E; 4] {
    let diff = q1.sub(q0);
    let two_d2 = d2.add(d2);
    let six_d2 = two_d2.add(two_d2).add(two_d2);
    let b2 = q1.add(diff).add(two_d2);
    let b3 = q1.add(diff).add(diff).add(six_d2);
    [q0, q1, b2, b3]
}

/// Build a flat list of balanced `(plane_idx, j_lo, j_hi)` tasks aligned to `align` when
/// `align > 1` and `active_pairs >= 2 * align`, avoiding split segments at task boundaries.
fn build_plane_tasks_aligned(
    l_planes: usize,
    active_pairs: usize,
    threads: usize,
    min_chunk: usize,
    align: usize,
) -> Vec<(usize, usize, usize)> {
    if l_planes == 0 || active_pairs == 0 {
        return Vec::new();
    }
    let target_tasks = (threads * 2).max(l_planes);
    let sub = target_tasks
        .div_ceil(l_planes)
        .max(1)
        .min((active_pairs / min_chunk).max(1));
    let raw_chunk = active_pairs.div_ceil(sub);
    let chunk = if align > 1 && active_pairs >= 2 * align {
        let blocks = (raw_chunk + align / 2) / align;
        blocks.max(1) * align
    } else {
        raw_chunk
    };
    let mut tasks = Vec::with_capacity(l_planes * active_pairs.div_ceil(chunk));
    for l in 0..l_planes {
        let mut lo = 0usize;
        while lo < active_pairs {
            let hi = (lo + chunk).min(active_pairs);
            tasks.push((l, lo, hi));
            lo = hi;
        }
    }
    tasks
}

/// Evaluate the quadratic Booleanity sum `Q = sum et_l * (b^2 - b)` and (when `need_t` is true)
/// the linear `tau`-sum `T = sum et_l * b` over a Round-4 segment `[j_start, seg_end)` for one
/// 16-bit halfword (`half_shift = 0` for `h0`, `16` for `h1`), using byte and cross-nibble buckets.
#[allow(clippy::too_many_arguments)]
fn eval_r4_halfword_quad_bucketed<E: ExtField, P: ExtProdAcc<E>>(
    plane: &[u64],
    tau_lo: &[E],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    half_shift: usize,
    need_t: bool,
    w: &[[E; 16]; 4],
    lut_lo_q: &[E; 256],
    lut_hi_q: &[E; 256],
    prod_off: &[[E; 256]; 6],
    bt_lo: &mut [E::Acc; 256],
    bt_hi: &mut [E::Acc; 256],
    q_cross: &mut [[E::Acc; 256]; 4],
) -> (E, E) {
    for b in 1..256 {
        bt_lo[b] = E::Acc::ZERO;
        bt_hi[b] = E::Acc::ZERO;
    }
    for tbl in q_cross.iter_mut() {
        for x in 1..16 {
            let base = x << 4;
            for y in 1..16 {
                tbl[base | y] = E::Acc::ZERO;
            }
        }
    }

    for j in j_start..seg_end {
        let raw = plane[j >> 1];
        let h = ((raw >> (32 * (j & 1) + half_shift)) & 0xffff) as usize;
        if h != 0 && (need_t || h != 0xffff) {
            let et_l = tau_lo[j & mask];
            let a0 = h & 0xff;
            let a1 = h >> 8;
            if a0 != 0 {
                bt_lo[a0].add_ext(et_l);
            }
            if a1 != 0 {
                bt_hi[a1].add_ext(et_l);
            }
            if a0 != 0 && a1 != 0 {
                let n0 = a0 & 0xf;
                let n1 = a0 >> 4;
                let n2 = a1 & 0xf;
                let n3 = a1 >> 4;
                if n0 != 0 {
                    let b0 = n0 << 4;
                    if n2 != 0 {
                        q_cross[0][b0 | n2].add_ext(et_l);
                    }
                    if n3 != 0 {
                        q_cross[1][b0 | n3].add_ext(et_l);
                    }
                }
                if n1 != 0 {
                    let b1 = n1 << 4;
                    if n2 != 0 {
                        q_cross[2][b1 | n2].add_ext(et_l);
                    }
                    if n3 != 0 {
                        q_cross[3][b1 | n3].add_ext(et_l);
                    }
                }
            }
        }
    }

    let mut seg_q = P::default();
    let mut t_w = [[E::Acc::ZERO; 16]; 4];
    for b in 1..256 {
        if !bt_lo[b].is_zero() {
            let v = bt_lo[b].reduce();
            seg_q.mac(lut_lo_q[b], v);
            if need_t {
                let lo = b & 0xf;
                let hi = b >> 4;
                if lo != 0 {
                    t_w[0][lo].add_ext(v);
                }
                if hi != 0 {
                    t_w[1][hi].add_ext(v);
                }
            }
        }
        if !bt_hi[b].is_zero() {
            let v = bt_hi[b].reduce();
            seg_q.mac(lut_hi_q[b], v);
            if need_t {
                let lo = b & 0xf;
                let hi = b >> 4;
                if lo != 0 {
                    t_w[2][lo].add_ext(v);
                }
                if hi != 0 {
                    t_w[3][hi].add_ext(v);
                }
            }
        }
    }
    let mut seg_cross = P::default();
    // Cross-byte nibble pairs (0,2), (0,3), (1,2), (1,3) correspond to prod_off[1..5].
    for c in 0..4 {
        let tbl = &q_cross[c];
        let prod = &prod_off[c + 1];
        for x in 1..16 {
            let base = x << 4;
            for y in 1..16 {
                let idx = base | y;
                if !tbl[idx].is_zero() {
                    seg_cross.mac(prod[idx], tbl[idx].reduce());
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
                if !t_w[p][n].is_zero() {
                    seg_t.mac(w[p][n], t_w[p][n].reduce());
                }
            }
        }
        seg_t.reduce()
    } else {
        E::ZERO
    };
    (q_val, t_val)
}

/// Evaluate the Round-4 cross product `C01 = sum et_l * b0 * b1` over `[j_start, seg_end)`
/// using 4 symmetric diagonal nibble-pair tables and 6 off-diagonal nibble-pair tables.
#[allow(clippy::too_many_arguments)]
fn eval_r4_c01_bucketed<E: ExtField, P: ExtProdAcc<E>>(
    plane: &[u64],
    tau_lo: &[E],
    mask: usize,
    j_start: usize,
    seg_end: usize,
    prod_diag: &[[E; 120]; 4],
    prod_off: &[[E; 256]; 6],
    c_diag: &mut [[E::Acc; 120]; 4],
    c_off: &mut [[E::Acc; 256]; 6],
) -> E {
    for tbl in c_diag.iter_mut() {
        for slot in tbl.iter_mut() {
            *slot = E::Acc::ZERO;
        }
    }
    for tbl in c_off.iter_mut() {
        for x in 1..16 {
            let base = x << 4;
            for y in 1..16 {
                tbl[base | y] = E::Acc::ZERO;
            }
        }
    }

    for j in j_start..seg_end {
        let raw = plane[j >> 1];
        let pair = ((raw >> (32 * (j & 1))) & 0xffff_ffff) as u32;
        let h0 = (pair & 0xffff) as usize;
        let h1 = (pair >> 16) as usize;
        if h0 != 0 && h1 != 0 {
            let et_l = tau_lo[j & mask];
            let n0 = h0 & 0xf;
            let n1 = (h0 >> 4) & 0xf;
            let n2 = (h0 >> 8) & 0xf;
            let n3 = h0 >> 12;
            let m0 = h1 & 0xf;
            let m1 = (h1 >> 4) & 0xf;
            let m2 = (h1 >> 8) & 0xf;
            let m3 = h1 >> 12;

            if n0 != 0 {
                let b0 = n0 << 4;
                if m0 != 0 {
                    c_diag[0][nibble_tri_idx(n0, m0)].add_ext(et_l);
                }
                if m1 != 0 {
                    c_off[0][b0 | m1].add_ext(et_l);
                }
                if m2 != 0 {
                    c_off[1][b0 | m2].add_ext(et_l);
                }
                if m3 != 0 {
                    c_off[2][b0 | m3].add_ext(et_l);
                }
            }
            if n1 != 0 {
                let b1 = n1 << 4;
                if m0 != 0 {
                    c_off[0][(m0 << 4) | n1].add_ext(et_l);
                }
                if m1 != 0 {
                    c_diag[1][nibble_tri_idx(n1, m1)].add_ext(et_l);
                }
                if m2 != 0 {
                    c_off[3][b1 | m2].add_ext(et_l);
                }
                if m3 != 0 {
                    c_off[4][b1 | m3].add_ext(et_l);
                }
            }
            if n2 != 0 {
                let b2 = n2 << 4;
                if m0 != 0 {
                    c_off[1][(m0 << 4) | n2].add_ext(et_l);
                }
                if m1 != 0 {
                    c_off[3][(m1 << 4) | n2].add_ext(et_l);
                }
                if m2 != 0 {
                    c_diag[2][nibble_tri_idx(n2, m2)].add_ext(et_l);
                }
                if m3 != 0 {
                    c_off[5][b2 | m3].add_ext(et_l);
                }
            }
            if n3 != 0 {
                if m0 != 0 {
                    c_off[2][(m0 << 4) | n3].add_ext(et_l);
                }
                if m1 != 0 {
                    c_off[4][(m1 << 4) | n3].add_ext(et_l);
                }
                if m2 != 0 {
                    c_off[5][(m2 << 4) | n3].add_ext(et_l);
                }
                if m3 != 0 {
                    c_diag[3][nibble_tri_idx(n3, m3)].add_ext(et_l);
                }
            }
        }
    }

    let mut seg_c01 = P::default();
    for p in 0..4 {
        let tbl = &c_diag[p];
        let prod = &prod_diag[p];
        for k in 0..120 {
            if !tbl[k].is_zero() {
                seg_c01.mac(prod[k], tbl[k].reduce());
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
                if !tbl[idx].is_zero() {
                    seg_c01.mac(prod[idx], tbl[idx].reduce());
                }
            }
        }
    }
    seg_c01.reduce()
}

/// Build a flat list of balanced `(plane_idx, j_lo, j_hi)` tasks over `l_planes` planes and
/// `active_pairs` pairs per plane, aiming for `>= 2 * threads` tasks without oversplitting tiny ranges.
fn build_plane_tasks(
    l_planes: usize,
    active_pairs: usize,
    threads: usize,
    min_chunk: usize,
) -> Vec<(usize, usize, usize)> {
    if l_planes == 0 || active_pairs == 0 {
        return Vec::new();
    }
    let target_tasks = (threads * 2).max(l_planes);
    let sub = target_tasks.div_ceil(l_planes)
        .max(1)
        .min((active_pairs / min_chunk).max(1));
    let chunk = active_pairs.div_ceil(sub);
    let mut tasks = Vec::with_capacity(l_planes * sub);
    for l in 0..l_planes {
        let mut lo = 0usize;
        while lo < active_pairs {
            let hi = (lo + chunk).min(active_pairs);
            tasks.push((l, lo, hi));
            lo = hi;
        }
    }
    tasks
}

/// Streaming, bit-packed honest binary prover for the fused cubic range-and-Booleanity sum-check.
///
/// `packed_planes[l]` holds `m_w` bits packed little-endian into `u64` words (trailing bits beyond
/// `m_w` must be zero). Streams Rounds `0..min(6, num_vars)` directly from the `u64` bit-planes
/// using factored split-eq slabs, bucketed `E::Acc` accumulation, and byte-LUTs (zero per-pair
/// `E::mul` in Rounds 0–2), then switches over at Round 6 (`dense_len = ceil(m_w / 64)`, 64x
/// smaller than the hypercube) into ping-pong buffers using 3-square finite-difference Booleanity.
#[allow(clippy::too_many_arguments)]
pub fn prove_fused_range_cubic_packed_ext<E: ExtField>(
    packed_planes: &[Vec<u64>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
) -> (CubicSumcheckProofExt<E>, Vec<E>, Vec<E>, usize) {
    let mut sink = UnmaskedSc2Sink { claim: E::ZERO };
    let (round_polys, challenges, nu_bits, peak_table_bytes) =
        prove_fused_range_cubic_packed_ext_with_sink(
            packed_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            &mut sink,
        );
    (
        CubicSumcheckProofExt { claim: sink.claim, round_polys },
        challenges,
        nu_bits,
        peak_table_bytes,
    )
}

/// Whether AVX-512IFMA 8-wide SoA `Fq4` kernels are enabled for `sc2` rounds R5, R6, and R7+
/// (`STELE_SC2_IFMA=0` forces the scalar/AVX-512F path for same-binary A/B).
fn sc2_ifma_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::simd::ifma_allowed()
        && *ENV_ON.get_or_init(|| std::env::var_os("STELE_SC2_IFMA").is_none_or(|v| v != "0"))
}

/// Whether `sc2` Round 4 uses the single-pass 8-wide AVX-512IFMA evaluator (`r4_seg_ifma`)
/// instead of multi-pass ZMM bucketing (`STELE_SC2_R4_IFMA=0` restores `r4_seg_avx512`).
fn sc2_r4_ifma_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    sc2_ifma_enabled()
        && *ENV_ON.get_or_init(|| {
            !matches!(
                std::env::var("STELE_SC2_R4_IFMA").ok().as_deref(),
                Some("0") | Some("false")
            )
        })
}

/// Master runtime switch for AVX2 `sc2` kernels (`STELE_SC2_AVX2=0` forces the portable scalar
/// path for same-binary A/B).
fn sc2_avx2_master_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::simd::avx2_bmi2_adx_allowed()
        && *ENV_ON.get_or_init(|| std::env::var_os("STELE_SC2_AVX2").is_none_or(|v| v != "0"))
}

/// Whether AVX2 32-bit-split YMM bucket accumulation is enabled for `sc2` rounds R0–R5
/// (`STELE_SC2_AVX2=0` or `STELE_SC2_AVX2_BUCKETS=0` falls back to portable scalar `Fq4Acc`).
fn sc2_avx2_buckets_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    sc2_avx2_master_enabled()
        && *ENV_ON.get_or_init(|| {
            std::env::var_os("STELE_SC2_AVX2_BUCKETS").is_none_or(|v| v != "0")
        })
}

/// Whether AVX2 4-wide SoA `vpmuludq` `F_{q^4}` kernels are enabled for `sc2` rounds R5, R6, and
/// R7+ (`STELE_SC2_AVX2=0` or `STELE_SC2_AVX2_SOA=0` falls back to portable scalar for A/B).
fn sc2_avx2_soa_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    sc2_avx2_master_enabled()
        && *ENV_ON.get_or_init(|| std::env::var_os("STELE_SC2_AVX2_SOA").is_none_or(|v| v != "0"))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_uninit_slice_to_fq4<E: ExtField>(
    s: &mut [core::mem::MaybeUninit<E>],
) -> &mut [core::mem::MaybeUninit<Fq4>] {
    debug_assert_eq!(core::any::TypeId::of::<E>(), core::any::TypeId::of::<Fq4>());
    core::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut core::mem::MaybeUninit<Fq4>, s.len())
}

/// Whether AVX-512F 32-bit-split ZMM bucket accumulation is enabled for `sc2` rounds R0–R5
/// (`STELE_SC2_AVX512_BUCKETS=0` forces the portable scalar `Fq4Acc` path for A/B).
fn sc2_avx512_buckets_enabled() -> bool {
    static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::simd::avx512_allowed()
        && *ENV_ON.get_or_init(|| {
            std::env::var_os("STELE_SC2_AVX512_BUCKETS").is_none_or(|v| v != "0")
        })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn cast_slice_to_fq4<E: ExtField>(s: &[E]) -> &[Fq4] {
    debug_assert_eq!(core::any::TypeId::of::<E>(), core::any::TypeId::of::<Fq4>());
    core::slice::from_raw_parts(s.as_ptr() as *const Fq4, s.len())
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_mut_slice_to_fq4<E: ExtField>(s: &mut [E]) -> &mut [Fq4] {
    debug_assert_eq!(core::any::TypeId::of::<E>(), core::any::TypeId::of::<Fq4>());
    core::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut Fq4, s.len())
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_ref_to_fq4<E: ExtField, T>(r: &E) -> &T {
    debug_assert_eq!(core::mem::size_of::<E>(), core::mem::size_of::<T>());
    &*(r as *const E as *const T)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_arr_ref_to_fq4<E: ExtField, T, const N: usize>(a: &[E; N]) -> &[T; N] {
    debug_assert_eq!(core::mem::size_of::<E>(), core::mem::size_of::<T>());
    &*(a as *const [E; N] as *const [T; N])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_arr_mut_to_fq4<E: ExtField, T, const N: usize>(a: &mut [E; N]) -> &mut [T; N] {
    debug_assert_eq!(core::mem::size_of::<E>(), core::mem::size_of::<T>());
    &mut *(a as *mut [E; N] as *mut [T; N])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast_2d_arr_ref_to_fq4<E: ExtField, T, const M: usize, const N: usize>(
    a: &[[E; N]; M],
) -> &[[T; N]; M] {
    debug_assert_eq!(core::mem::size_of::<E>(), core::mem::size_of::<T>());
    &*(a as *const [[E; N]; M] as *const [[T; N]; M])
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn fq4_into_ext<E: ExtField>(v: Fq4) -> E {
    debug_assert_eq!(core::any::TypeId::of::<E>(), core::any::TypeId::of::<Fq4>());
    core::mem::transmute_copy(&v)
}

/// Whether `sc2` allocates switchover buffers uninitialized for parallel first touch
/// (`STELE_SC2_PAR_ALLOC=0` restores serial zero-fill `vec![E::ZERO; ...]` for A/B).
fn sc2_par_alloc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_SC2_PAR_ALLOC").is_none_or(|v| v != "0"))
}

fn sc2_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_SC2_PROFILE").is_some_and(|v| v == "1"))
}

#[allow(clippy::too_many_arguments)]
fn prove_fused_range_cubic_packed_ext_with_sink<E: ExtField, S: Sc2RoundSink<E>>(
    packed_planes: &[Vec<u64>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, usize) {
    prove_fused_range_cubic_packed_ext_with_sink_mode(
        packed_planes,
        m_w,
        num_vars,
        weights,
        rho_w,
        tau_w,
        gamma,
        beta_bit,
        tr,
        threads,
        sink,
        sc2_bucket_mode(),
    )
}

/// Product-accumulator mode for `sc2` (`STELE_SC2_PROD_ACC`):
/// - `0` / `eager`: eager per-multiply reduction (`EagerProdAcc`)
/// - `1` / `school`: schoolbook lazy reduction (`Fq4ProdAcc`)
/// - `2` / `kara` (default): `E::ProdAcc` (`Fq4KaraProdAcc` on non-AArch64)
fn sc2_prod_acc_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("STELE_SC2_PROD_ACC").ok().as_deref() {
        Some("0") | Some("eager") => 0,
        Some("1") | Some("school") => 1,
        _ => 2,
    })
}

#[allow(clippy::too_many_arguments)]
fn prove_fused_range_cubic_packed_ext_with_sink_mode<E: ExtField, S: Sc2RoundSink<E>>(
    packed_planes: &[Vec<u64>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
    bucket_mode: u8,
) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, usize) {
    match sc2_prod_acc_mode() {
        0 => prove_fused_range_cubic_packed_ext_with_sink_impl::<E, S, EagerProdAcc<E>>(
            packed_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            sink,
            bucket_mode,
        ),
        1 => prove_fused_range_cubic_packed_ext_with_sink_impl::<E, S, E::SchoolProdAcc>(
            packed_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            sink,
            bucket_mode,
        ),
        _ => prove_fused_range_cubic_packed_ext_with_sink_impl::<E, S, E::ProdAcc>(
            packed_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            sink,
            bucket_mode,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_fused_range_cubic_packed_ext_with_sink_impl<
    E: ExtField,
    S: Sc2RoundSink<E>,
    P: ExtProdAcc<E>,
>(
    packed_planes: &[Vec<u64>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
    bucket_mode: u8,
) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, usize) {
    let prof = sc2_profile_enabled();
    let mut prof_rounds: Vec<(&'static str, f64)> = if prof { Vec::with_capacity(32) } else { Vec::new() };
    let l_planes = weights.len();
    assert!(l_planes >= 1, "weights must be non-empty");
    assert_eq!(packed_planes.len(), l_planes, "packed_planes length must equal weights.len()");
    assert_eq!(rho_w.len(), num_vars, "rho_w length must equal num_vars");
    assert_eq!(tau_w.len(), num_vars, "tau_w length must equal num_vars");
    assert!(m_w <= (1usize << num_vars), "m_w exceeds 2^num_vars");
    let n_words = m_w.div_ceil(64);
    for pl in packed_planes {
        assert!(pl.len() >= n_words, "packed plane too short for m_w");
    }

    let mut beta_pows = Vec::with_capacity(l_planes);
    let mut bp = E::ONE;
    for _ in 0..l_planes {
        beta_pows.push(bp);
        bp = bp.mul(beta_bit);
    }
    let weights_f: Vec<F> = weights.iter().map(|&w| F::from_u64(w)).collect();

    if num_vars == 0 {
        let mut lin = E::ZERO;
        let mut nu_bits = Vec::with_capacity(l_planes);
        for l in 0..l_planes {
            let b = if m_w > 0 { packed_planes[l][0] & 1 } else { 0 };
            let bf = E::from_base(F(b));
            nu_bits.push(bf);
            lin = lin.add(bf.mul_f(weights_f[l]));
        }
        sink.on_zero_vars(tr, l_planes, lin);
        return (Vec::new(), Vec::new(), nu_bits, 0);
    }

    let threads = threads.max(1);
    let elem = core::mem::size_of::<E>();
    let packed_bytes = l_planes * n_words * core::mem::size_of::<u64>();
    let mut peak_table_bytes = packed_bytes;

    let eq1 = |a: E, b: E| E::ONE.sub(a).mul(E::ONE.sub(b)).add(a.mul(b));
    let mut c_rho = E::ONE;
    let mut c_tau = E::ONE;
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);

    let k_sw = num_vars.min(SC2_SWITCH_ROUND);
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_avx512_buckets =
        core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() && sc2_avx512_buckets_enabled();
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_ifma =
        core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() && sc2_ifma_enabled();
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    let use_r4_ifma =
        core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>() && sc2_r4_ifma_enabled();
    #[cfg(not(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    )))]
    let use_r4_ifma = {
        let _ = (sc2_avx512_buckets_enabled, sc2_ifma_enabled, sc2_r4_ifma_enabled);
        false
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx2_buckets = {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let blocked_by_avx512 = use_avx512_buckets;
        #[cfg(not(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        )))]
        let blocked_by_avx512 = false;
        !blocked_by_avx512
            && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>()
            && sc2_avx2_buckets_enabled()
    };
    #[cfg(target_arch = "x86_64")]
    let use_avx2_soa = {
        #[cfg(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        let blocked_by_ifma = use_ifma;
        #[cfg(not(all(
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        )))]
        let blocked_by_ifma = false;
        !blocked_by_ifma
            && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>()
            && sc2_avx2_soa_enabled()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (sc2_avx2_buckets_enabled, sc2_avx2_soa_enabled);

    for round in 0..k_sw {
        let rt0 = if prof { Some(std::time::Instant::now()) } else { None };
        let active_pairs = (m_w + (1usize << (round + 1)) - 1) >> (round + 1);
        let rem_vars = num_vars - (round + 1);
        let target_lo = if bucket_mode != 0 {
            if (round == 3 || round == 4) && rem_vars >= 14 {
                13.max(rem_vars / 2)
            } else if (round == 2 || round == 3 || round == 4 || round == 5) && rem_vars >= 12 {
                12.max(rem_vars / 2)
            } else {
                rem_vars / 2
            }
        } else if (round == 2 || round == 3) && rem_vars >= 12 {
            12.max(rem_vars / 2)
        } else {
            rem_vars / 2
        };
        let split_rho = SplitEqTableExt::new_with_lo_bits(&rho_w[round + 1..], target_lo);
        let split_tau = SplitEqTableExt::new_with_lo_bits(&tau_w[round + 1..], target_lo);
        let lo_bits = split_rho.lo_bits;
        let block_len = 1usize << lo_bits;
        let mask = split_rho.mask;
        let rho_lo = &split_rho.lo;
        let rho_hi = &split_rho.hi;
        let tau_lo = &split_tau.lo;
        let tau_hi = &split_tau.hi;
        peak_table_bytes =
            peak_table_bytes.max(packed_bytes + split_rho.heap_bytes() + split_tau.heap_bytes());

        let (lin_r, bool_r): ([E; 4], [E; 4]) = match round {
            0 => {
                // Round 0: 32 pairs per u64 word, pure u128 `E::Acc` accumulation (zero per-pair mul).
                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, E) {
                    let plane = &packed_planes[l];
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    let mut p_tx = E::ZERO;
                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_avx512_buckets {
                            // SAFETY: `use_avx512_buckets` guarantees `E == Fq4` and `avx512f`.
                            let (r0_f, r1_f, tx_f) = unsafe {
                                crate::sc2_avx512::r0_seg_avx512(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                )
                            };
                            if !r0_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_l0 = p_l0.add(rho_hi[hi].mul(unsafe { fq4_into_ext(r0_f) }));
                            }
                            if !r1_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_l1 = p_l1.add(rho_hi[hi].mul(unsafe { fq4_into_ext(r1_f) }));
                            }
                            if !tx_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_tx = p_tx.add(tau_hi[hi].mul(unsafe { fq4_into_ext(tx_f) }));
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2_buckets {
                            // SAFETY: `use_avx2_buckets` guarantees `E == Fq4` and `avx2,bmi2,adx`.
                            let (r0_f, r1_f, tx_f) = unsafe {
                                crate::sc2_avx2::r0_seg_avx2(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                )
                            };
                            if !r0_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_l0 = p_l0.add(rho_hi[hi].mul(unsafe { fq4_into_ext(r0_f) }));
                            }
                            if !r1_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_l1 = p_l1.add(rho_hi[hi].mul(unsafe { fq4_into_ext(r1_f) }));
                            }
                            if !tx_f.is_zero() {
                                // SAFETY: `E == Fq4`.
                                p_tx = p_tx.add(tau_hi[hi].mul(unsafe { fq4_into_ext(tx_f) }));
                            }
                            j = seg_end;
                            continue;
                        }
                        let mut acc_r0 = E::Acc::ZERO;
                        let mut acc_r1 = E::Acc::ZERO;
                        let mut acc_tx = E::Acc::ZERO;
                        while j < seg_end {
                            let wi = j >> 5;
                            let off = j & 31;
                            let take = (seg_end - j).min(32 - off);
                            let raw = plane[wi];
                            if raw != 0 {
                                let shifted = raw >> (2 * off);
                                let w = if take == 32 {
                                    shifted
                                } else {
                                    shifted & ((1u64 << (2 * take)) - 1)
                                };
                                let mut m0 = w & 0x5555_5555_5555_5555;
                                let mut m1 = (w >> 1) & 0x5555_5555_5555_5555;
                                let mut mx = m0 ^ m1;
                                let lo_base = j & mask;
                                while m0 != 0 {
                                    let p = (m0.trailing_zeros() >> 1) as usize;
                                    acc_r0.add_ext(rho_lo[lo_base + p]);
                                    m0 &= m0 - 1;
                                }
                                while m1 != 0 {
                                    let p = (m1.trailing_zeros() >> 1) as usize;
                                    acc_r1.add_ext(rho_lo[lo_base + p]);
                                    m1 &= m1 - 1;
                                }
                                while mx != 0 {
                                    let p = (mx.trailing_zeros() >> 1) as usize;
                                    acc_tx.add_ext(tau_lo[lo_base + p]);
                                    mx &= mx - 1;
                                }
                            }
                            j += take;
                        }
                        if !acc_r0.is_zero() {
                            p_l0 = p_l0.add(rho_hi[hi].mul(acc_r0.reduce()));
                        }
                        if !acc_r1.is_zero() {
                            p_l1 = p_l1.add(rho_hi[hi].mul(acc_r1.reduce()));
                        }
                        if !acc_tx.is_zero() {
                            p_tx = p_tx.add(tau_hi[hi].mul(acc_tx.reduce()));
                        }
                    }
                    (p_l0.mul_f(weights_f[l]), p_l1.mul_f(weights_f[l]), beta_pows[l].mul(p_tx))
                };

                let (l0, l1, tx) = if threads <= 1 || l_planes * active_pairs < 4096 {
                    let mut a = (E::ZERO, E::ZERO, E::ZERO);
                    for l in 0..l_planes {
                        let r = eval_slice(l, 0, active_pairs);
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                    }
                    a
                } else {
                    let tasks = build_plane_tasks(l_planes, active_pairs, threads, 2048);
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut a = (E::ZERO, E::ZERO, E::ZERO);
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for r in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut loc = (E::ZERO, E::ZERO, E::ZERO);
                        for &(l, lo, hi) in chunks[cid] {
                            let r = eval_slice(l, lo, hi);
                            loc.0 = loc.0.add(r.0);
                            loc.1 = loc.1.add(r.1);
                            loc.2 = loc.2.add(r.2);
                        }
                        loc
                    }) {
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                    }
                    a
                };
                let two_tx = tx.add(tx);
                let six_tx = two_tx.add(two_tx).add(two_tx);
                (finish_cubic_lin(l0, l1), [E::ZERO, E::ZERO, two_tx, six_tx])
            }

            1 => {
                // Round 1: 4-bit nibbles (16 patterns), bucketed `E::Acc` accumulation (zero per-pair mul).
                let r0 = challenges[0];
                let val2 = [E::ZERO, E::ONE.sub(r0), r0, E::ONE];
                let mut quad4 = [[E::ZERO; 4]; 16];
                for pat in 1..15usize {
                    let b0 = val2[pat & 3];
                    let b1 = val2[pat >> 2];
                    let diff = b1.sub(b0);
                    let bs = [b0, b1, b1.add(diff), b1.add(diff).add(diff)];
                    for t in 0..4 {
                        quad4[pat][t] = bs[t].mul(bs[t].sub(E::ONE));
                    }
                }

                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, [E; 16]) {
                    let plane = &packed_planes[l];
                    let mut tot_r0 = [E::ZERO; 4];
                    let mut tot_r1 = [E::ZERO; 4];
                    let mut tot_t = [E::ZERO; 16];
                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_avx512_buckets {
                            // SAFETY: `use_avx512_buckets` guarantees `E == Fq4` and `avx512f`.
                            unsafe {
                                crate::sc2_avx512::r1_seg_avx512(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    *cast_ref_to_fq4(&rho_hi[hi]),
                                    *cast_ref_to_fq4(&tau_hi[hi]),
                                    cast_arr_mut_to_fq4(&mut tot_r0),
                                    cast_arr_mut_to_fq4(&mut tot_r1),
                                    cast_arr_mut_to_fq4(&mut tot_t),
                                );
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2_buckets {
                            // SAFETY: `use_avx2_buckets` guarantees `E == Fq4` and `avx2,bmi2,adx`.
                            unsafe {
                                crate::sc2_avx2::r1_seg_avx2(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    *cast_ref_to_fq4(&rho_hi[hi]),
                                    *cast_ref_to_fq4(&tau_hi[hi]),
                                    cast_arr_mut_to_fq4(&mut tot_r0),
                                    cast_arr_mut_to_fq4(&mut tot_r1),
                                    cast_arr_mut_to_fq4(&mut tot_t),
                                );
                            }
                            j = seg_end;
                            continue;
                        }
                        let mut b_r0 = [E::Acc::ZERO; 4];
                        let mut b_r1 = [E::Acc::ZERO; 4];
                        let mut b_t = [E::Acc::ZERO; 16];
                        while j < seg_end {
                            let wi = j >> 4;
                            let off = j & 15;
                            let take = (seg_end - j).min(16 - off);
                            let raw = plane[wi];
                            if raw != 0 {
                                let mut w = raw >> (4 * off);
                                let lo_base = j & mask;
                                for t in 0..take {
                                    let pat = (w & 0xf) as usize;
                                    w >>= 4;
                                    if pat != 0 {
                                        let p0 = pat & 3;
                                        let p1 = pat >> 2;
                                        if p0 != 0 {
                                            b_r0[p0].add_ext(rho_lo[lo_base + t]);
                                        }
                                        if p1 != 0 {
                                            b_r1[p1].add_ext(rho_lo[lo_base + t]);
                                        }
                                        if pat != 15 {
                                            b_t[pat].add_ext(tau_lo[lo_base + t]);
                                        }
                                    }
                                }
                            }
                            j += take;
                        }
                        let hr = rho_hi[hi];
                        let ht = tau_hi[hi];
                        for p in 1..4 {
                            if !b_r0[p].is_zero() {
                                tot_r0[p] = tot_r0[p].add(hr.mul(b_r0[p].reduce()));
                            }
                            if !b_r1[p].is_zero() {
                                tot_r1[p] = tot_r1[p].add(hr.mul(b_r1[p].reduce()));
                            }
                        }
                        for pat in 1..15 {
                            if !b_t[pat].is_zero() {
                                tot_t[pat] = tot_t[pat].add(ht.mul(b_t[pat].reduce()));
                            }
                        }
                    }
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    for p in 1..4 {
                        p_l0 = p_l0.add(val2[p].mul(tot_r0[p]));
                        p_l1 = p_l1.add(val2[p].mul(tot_r1[p]));
                    }
                    let bl = beta_pows[l];
                    let mut scaled_t = [E::ZERO; 16];
                    for pat in 1..15 {
                        if !tot_t[pat].is_zero() {
                            scaled_t[pat] = bl.mul(tot_t[pat]);
                        }
                    }
                    (p_l0.mul_f(weights_f[l]), p_l1.mul_f(weights_f[l]), scaled_t)
                };

                let (l0, l1, grand_t) = if threads <= 1 || l_planes * active_pairs < 4096 {
                    let mut l0 = E::ZERO;
                    let mut l1 = E::ZERO;
                    let mut gt = [E::ZERO; 16];
                    for l in 0..l_planes {
                        let (a0, a1, st) = eval_slice(l, 0, active_pairs);
                        l0 = l0.add(a0);
                        l1 = l1.add(a1);
                        for pat in 1..15 {
                            gt[pat] = gt[pat].add(st[pat]);
                        }
                    }
                    (l0, l1, gt)
                } else {
                    let tasks = build_plane_tasks(l_planes, active_pairs, threads, 2048);
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut l0 = E::ZERO;
                    let mut l1 = E::ZERO;
                    let mut gt = [E::ZERO; 16];
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for (a0, a1, st) in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut ll0 = E::ZERO;
                        let mut ll1 = E::ZERO;
                        let mut lgt = [E::ZERO; 16];
                        for &(l, lo, hi) in chunks[cid] {
                            let (a0, a1, st) = eval_slice(l, lo, hi);
                            ll0 = ll0.add(a0);
                            ll1 = ll1.add(a1);
                            for pat in 1..15 {
                                lgt[pat] = lgt[pat].add(st[pat]);
                            }
                        }
                        (ll0, ll1, lgt)
                    }) {
                        l0 = l0.add(a0);
                        l1 = l1.add(a1);
                        for pat in 1..15 {
                            gt[pat] = gt[pat].add(st[pat]);
                        }
                    }
                    (l0, l1, gt)
                };
                let mut bool_tot = [E::ZERO; 4];
                for pat in 1..15 {
                    let g = grand_t[pat];
                    if !g.is_zero() {
                        for t in 0..4 {
                            bool_tot[t] = bool_tot[t].add(g.mul(quad4[pat][t]));
                        }
                    }
                }
                (finish_cubic_lin(l0, l1), bool_tot)
            }

            2 => {
                // Round 2: 8-bit bytes (256 patterns), bucketed `E::Acc` accumulation (zero per-pair mul).
                let eq2 = eq_table_ext(&challenges[..2]);
                let mut val4 = [E::ZERO; 16];
                for m in 1..16usize {
                    let bit = m.trailing_zeros() as usize;
                    val4[m] = val4[m ^ (1usize << bit)].add(eq2[bit]);
                }
                let mut quad8 = [[E::ZERO; 4]; 256];
                for byte in 1..255usize {
                    let b0 = val4[byte & 0xf];
                    let b1 = val4[byte >> 4];
                    let diff = b1.sub(b0);
                    let bs = [b0, b1, b1.add(diff), b1.add(diff).add(diff)];
                    for t in 0..4 {
                        quad8[byte][t] = bs[t].mul(bs[t].sub(E::ONE));
                    }
                }

                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, Vec<E>) {
                    let plane = &packed_planes[l];
                    let mut tot_r0 = [E::ZERO; 16];
                    let mut tot_r1 = [E::ZERO; 16];
                    let mut tot_t = vec![E::ZERO; 256];
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    let mut z_bt: Option<Box<[crate::sc2_avx512::ZmmBucket; 256]>> =
                        if use_avx512_buckets {
                            Some(
                                vec![crate::sc2_avx512::ZmmBucket::ZERO; 256]
                                    .into_boxed_slice()
                                    .try_into()
                                    .ok()
                                    .unwrap(),
                            )
                        } else {
                            None
                        };
                    #[cfg(target_arch = "x86_64")]
                    let mut y_bt: Option<Box<[crate::sc2_avx2::YmmBucket; 256]>> =
                        if use_avx2_buckets {
                            Some(
                                vec![crate::sc2_avx2::YmmBucket::ZERO; 256]
                                    .into_boxed_slice()
                                    .try_into()
                                    .ok()
                                    .unwrap(),
                            )
                        } else {
                            None
                        };
                    let mut b_t = [E::Acc::ZERO; 256];
                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if let Some(bt_zmm) = z_bt.as_mut() {
                            // SAFETY: `z_bt` is `Some` only when `E == Fq4` and `avx512f`.
                            unsafe {
                                crate::sc2_avx512::r2_seg_avx512(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    *cast_ref_to_fq4(&rho_hi[hi]),
                                    *cast_ref_to_fq4(&tau_hi[hi]),
                                    cast_arr_mut_to_fq4(&mut tot_r0),
                                    cast_arr_mut_to_fq4(&mut tot_r1),
                                    cast_mut_slice_to_fq4(&mut tot_t),
                                    bt_zmm,
                                );
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if let Some(bt_ymm) = y_bt.as_mut() {
                            // SAFETY: `y_bt` is `Some` only when `E == Fq4` and `avx2,bmi2,adx`.
                            unsafe {
                                crate::sc2_avx2::r2_seg_avx2(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    *cast_ref_to_fq4(&rho_hi[hi]),
                                    *cast_ref_to_fq4(&tau_hi[hi]),
                                    cast_arr_mut_to_fq4(&mut tot_r0),
                                    cast_arr_mut_to_fq4(&mut tot_r1),
                                    cast_mut_slice_to_fq4(&mut tot_t),
                                    bt_ymm,
                                );
                            }
                            j = seg_end;
                            continue;
                        }
                        let mut b_r0 = [E::Acc::ZERO; 16];
                        let mut b_r1 = [E::Acc::ZERO; 16];
                        for slot in b_t.iter_mut().take(255).skip(1) {
                            *slot = E::Acc::ZERO;
                        }
                        while j < seg_end {
                            let wi = j >> 3;
                            let off = j & 7;
                            let take = (seg_end - j).min(8 - off);
                            let raw = plane[wi];
                            if raw != 0 {
                                let mut w = raw >> (8 * off);
                                let lo_base = j & mask;
                                for t in 0..take {
                                    let byte = (w & 0xff) as usize;
                                    w >>= 8;
                                    if byte != 0 {
                                        let n0 = byte & 0xf;
                                        let n1 = byte >> 4;
                                        if n0 != 0 {
                                            b_r0[n0].add_ext(rho_lo[lo_base + t]);
                                        }
                                        if n1 != 0 {
                                            b_r1[n1].add_ext(rho_lo[lo_base + t]);
                                        }
                                        if byte != 255 {
                                            b_t[byte].add_ext(tau_lo[lo_base + t]);
                                        }
                                    }
                                }
                            }
                            j += take;
                        }
                        let hr = rho_hi[hi];
                        let ht = tau_hi[hi];
                        for n in 1..16 {
                            if !b_r0[n].is_zero() {
                                tot_r0[n] = tot_r0[n].add(hr.mul(b_r0[n].reduce()));
                            }
                            if !b_r1[n].is_zero() {
                                tot_r1[n] = tot_r1[n].add(hr.mul(b_r1[n].reduce()));
                            }
                        }
                        for byte in 1..255 {
                            if !b_t[byte].is_zero() {
                                tot_t[byte] = tot_t[byte].add(ht.mul(b_t[byte].reduce()));
                            }
                        }
                    }
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    for n in 1..16 {
                        p_l0 = p_l0.add(val4[n].mul(tot_r0[n]));
                        p_l1 = p_l1.add(val4[n].mul(tot_r1[n]));
                    }
                    let bl = beta_pows[l];
                    for byte in 1..255 {
                        if !tot_t[byte].is_zero() {
                            tot_t[byte] = bl.mul(tot_t[byte]);
                        }
                    }
                    (p_l0.mul_f(weights_f[l]), p_l1.mul_f(weights_f[l]), tot_t)
                };

                let (l0, l1, grand_t) = if threads <= 1 || l_planes * active_pairs < 2048 {
                    let mut l0 = E::ZERO;
                    let mut l1 = E::ZERO;
                    let mut gt = vec![E::ZERO; 256];
                    for l in 0..l_planes {
                        let (a0, a1, st) = eval_slice(l, 0, active_pairs);
                        l0 = l0.add(a0);
                        l1 = l1.add(a1);
                        for byte in 1..255 {
                            gt[byte] = gt[byte].add(st[byte]);
                        }
                    }
                    (l0, l1, gt)
                } else {
                    let tasks = build_plane_tasks(l_planes, active_pairs, threads, 1024);
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut l0 = E::ZERO;
                    let mut l1 = E::ZERO;
                    let mut gt = vec![E::ZERO; 256];
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for (a0, a1, st) in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut ll0 = E::ZERO;
                        let mut ll1 = E::ZERO;
                        let mut lgt = vec![E::ZERO; 256];
                        for &(l, lo, hi) in chunks[cid] {
                            let (a0, a1, st) = eval_slice(l, lo, hi);
                            ll0 = ll0.add(a0);
                            ll1 = ll1.add(a1);
                            for byte in 1..255 {
                                lgt[byte] = lgt[byte].add(st[byte]);
                            }
                        }
                        (ll0, ll1, lgt)
                    }) {
                        l0 = l0.add(a0);
                        l1 = l1.add(a1);
                        for byte in 1..255 {
                            gt[byte] = gt[byte].add(st[byte]);
                        }
                    }
                    (l0, l1, gt)
                };
                let mut bool_tot = [E::ZERO; 4];
                for byte in 1..255 {
                    let g = grand_t[byte];
                    if !g.is_zero() {
                        for t in 0..4 {
                            bool_tot[t] = bool_tot[t].add(g.mul(quad8[byte][t]));
                        }
                    }
                }
                (finish_cubic_lin(l0, l1), bool_tot)
            }

            3 => {
                // Round 3: 16-bit pairs `(b0, b1)` via 256-entry byte LUTs `(lut8, lut8_q)` and
                // nibble-pair cross tables so wide segments run with zero per-pair `E::mul`.
                let eq3 = eq_table_ext(&challenges[..3]);
                let v_lo = build_nibble_lut_ext(&eq3[0..4]);
                let v_hi = build_nibble_lut_ext(&eq3[4..8]);
                let lut8 = build_byte_lut_ext(&eq3);
                let mut lut8_q = [E::ZERO; 256];
                for b in 1..255 {
                    lut8_q[b] = lut8[b].mul(lut8[b].sub(E::ONE));
                }
                let mut prod_ll = [E::ZERO; 120];
                let mut prod_hh = [E::ZERO; 120];
                for b in 1..16 {
                    let row = NIBBLE_TRI_OFF[b];
                    for a in 1..=b {
                        prod_ll[row + a - 1] = v_lo[a].mul(v_lo[b]);
                        prod_hh[row + a - 1] = v_hi[a].mul(v_hi[b]);
                    }
                }
                let mut prod_lh = [E::ZERO; 256];
                for lo in 1..16 {
                    for hi_n in 1..16 {
                        prod_lh[(lo << 4) | hi_n] = v_lo[lo].mul(v_hi[hi_n]);
                    }
                }
                let lut8_ref = &lut8;
                let lut8_q_ref = &lut8_q;
                let v_lo_ref = &v_lo;
                let v_hi_ref = &v_hi;
                let prod_ll_ref = &prod_ll;
                let prod_hh_ref = &prod_hh;
                let prod_lh_ref = &prod_lh;

                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, E, E, E) {
                    let plane = &packed_planes[l];
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    let mut p_q0 = E::ZERO;
                    let mut p_q1 = E::ZERO;
                    let mut p_d2 = E::ZERO;

                    let use_buckets = block_len >= 1024;
                    let full_bucket = bucket_mode != 0 && use_buckets;
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    let mut r3_zmm = if full_bucket && use_avx512_buckets {
                        Some(crate::sc2_avx512::R3ZmmScratch::new())
                    } else {
                        None
                    };
                    #[cfg(target_arch = "x86_64")]
                    let mut r3_ymm = if full_bucket && use_avx2_buckets {
                        Some(crate::sc2_avx2::R3YmmScratch::new())
                    } else {
                        None
                    };
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    let alloc_scalar_r3 = use_buckets && r3_zmm.is_none() && r3_ymm.is_none();
                    #[cfg(all(
                        target_arch = "x86_64",
                        any(
                            feature = "no-avx512",
                            all(target_feature = "avx2", not(target_feature = "avx512f"))
                        )
                    ))]
                    let alloc_scalar_r3 = use_buckets && r3_ymm.is_none();
                    #[cfg(not(target_arch = "x86_64"))]
                    let alloc_scalar_r3 = use_buckets;
                    let mut br0 = if alloc_scalar_r3 && !full_bucket {
                        vec![E::Acc::ZERO; 256]
                    } else {
                        Vec::new()
                    };
                    let mut br1 = if alloc_scalar_r3 && !full_bucket {
                        vec![E::Acc::ZERO; 256]
                    } else {
                        Vec::new()
                    };
                    let mut bt0 =
                        if alloc_scalar_r3 { vec![E::Acc::ZERO; 256] } else { Vec::new() };
                    let mut bt1 =
                        if alloc_scalar_r3 { vec![E::Acc::ZERO; 256] } else { Vec::new() };
                    let mut c_ll = if alloc_scalar_r3 && full_bucket {
                        vec![E::Acc::ZERO; 120]
                    } else {
                        Vec::new()
                    };
                    let mut c_hh = if alloc_scalar_r3 && full_bucket {
                        vec![E::Acc::ZERO; 120]
                    } else {
                        Vec::new()
                    };
                    let mut c_lh = if alloc_scalar_r3 && full_bucket {
                        vec![E::Acc::ZERO; 256]
                    } else {
                        Vec::new()
                    };

                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        let seg_len = seg_end - j;
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if seg_len >= 1024 {
                            if let Some(sc) = r3_zmm.as_mut() {
                                // SAFETY: `r3_zmm` is `Some` only when `E == Fq4` and `avx512f`.
                                let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                    crate::sc2_avx512::r3_seg_avx512::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        cast_arr_ref_to_fq4(v_lo_ref),
                                        cast_arr_ref_to_fq4(v_hi_ref),
                                        cast_arr_ref_to_fq4(lut8_q_ref),
                                        cast_arr_ref_to_fq4(prod_ll_ref),
                                        cast_arr_ref_to_fq4(prod_hh_ref),
                                        cast_arr_ref_to_fq4(prod_lh_ref),
                                        sc,
                                    )
                                };
                                let hr = rho_hi[hi];
                                let ht = tau_hi[hi];
                                // SAFETY: `E == Fq4`.
                                unsafe {
                                    p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                    p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                    p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                    p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                    p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                                }
                                j = seg_end;
                                continue;
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if seg_len >= 1024 {
                            if let Some(sc) = r3_ymm.as_mut() {
                                // SAFETY: `r3_ymm` is `Some` only when `E == Fq4` and `avx2,bmi2,adx`.
                                let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                    crate::sc2_avx2::r3_seg_avx2::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        cast_arr_ref_to_fq4(v_lo_ref),
                                        cast_arr_ref_to_fq4(v_hi_ref),
                                        cast_arr_ref_to_fq4(lut8_q_ref),
                                        cast_arr_ref_to_fq4(prod_ll_ref),
                                        cast_arr_ref_to_fq4(prod_hh_ref),
                                        cast_arr_ref_to_fq4(prod_lh_ref),
                                        sc,
                                    )
                                };
                                let hr = rho_hi[hi];
                                let ht = tau_hi[hi];
                                // SAFETY: `E == Fq4`.
                                unsafe {
                                    p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                    p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                    p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                    p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                    p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                                }
                                j = seg_end;
                                continue;
                            }
                        }
                        if full_bucket && seg_len >= 1024 {
                            let mut br0_lo = [E::Acc::ZERO; 16];
                            let mut br0_hi = [E::Acc::ZERO; 16];
                            let mut br1_lo = [E::Acc::ZERO; 16];
                            let mut br1_hi = [E::Acc::ZERO; 16];
                            for b in 1..256 {
                                bt0[b] = E::Acc::ZERO;
                                bt1[b] = E::Acc::ZERO;
                            }
                            for k in 0..120 {
                                c_ll[k] = E::Acc::ZERO;
                                c_hh[k] = E::Acc::ZERO;
                            }
                            for lo_n in 1..16 {
                                let base = lo_n << 4;
                                for hi_n in 1..16 {
                                    c_lh[base | hi_n] = E::Acc::ZERO;
                                }
                            }
                            while j < seg_end {
                                let wi = j >> 2;
                                let off = j & 3;
                                let take = (seg_end - j).min(4 - off);
                                let raw = plane[wi];
                                if raw != 0 {
                                    let mut w = raw >> (16 * off);
                                    let lo_base = j & mask;
                                    for t in 0..take {
                                        let pair = (w & 0xffff) as usize;
                                        w >>= 16;
                                        if pair != 0 {
                                            let b0 = pair & 0xff;
                                            let b1 = pair >> 8;
                                            let er_l = rho_lo[lo_base + t];
                                            let et_l = tau_lo[lo_base + t];
                                            let lo0 = b0 & 0xf;
                                            let hi0 = b0 >> 4;
                                            let lo1 = b1 & 0xf;
                                            let hi1 = b1 >> 4;
                                            if b0 != 0 {
                                                if lo0 != 0 {
                                                    br0_lo[lo0].add_ext(er_l);
                                                }
                                                if hi0 != 0 {
                                                    br0_hi[hi0].add_ext(er_l);
                                                }
                                                bt0[b0].add_ext(et_l);
                                            }
                                            if b1 != 0 {
                                                if lo1 != 0 {
                                                    br1_lo[lo1].add_ext(er_l);
                                                }
                                                if hi1 != 0 {
                                                    br1_hi[hi1].add_ext(er_l);
                                                }
                                                bt1[b1].add_ext(et_l);
                                            }
                                            if b0 != 0 && b1 != 0 {
                                                if lo0 != 0 && lo1 != 0 {
                                                    c_ll[nibble_tri_idx(lo0, lo1)].add_ext(et_l);
                                                }
                                                if hi0 != 0 && hi1 != 0 {
                                                    c_hh[nibble_tri_idx(hi0, hi1)].add_ext(et_l);
                                                }
                                                if lo0 != 0 && hi1 != 0 {
                                                    c_lh[(lo0 << 4) | hi1].add_ext(et_l);
                                                }
                                                if lo1 != 0 && hi0 != 0 {
                                                    c_lh[(lo1 << 4) | hi0].add_ext(et_l);
                                                }
                                            }
                                        }
                                    }
                                }
                                j += take;
                            }
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            for n in 1..16 {
                                if !br0_lo[n].is_zero() {
                                    seg_l0.mac(v_lo_ref[n], br0_lo[n].reduce());
                                }
                                if !br0_hi[n].is_zero() {
                                    seg_l0.mac(v_hi_ref[n], br0_hi[n].reduce());
                                }
                                if !br1_lo[n].is_zero() {
                                    seg_l1.mac(v_lo_ref[n], br1_lo[n].reduce());
                                }
                                if !br1_hi[n].is_zero() {
                                    seg_l1.mac(v_hi_ref[n], br1_hi[n].reduce());
                                }
                            }
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            let mut t_lo = [E::Acc::ZERO; 16];
                            let mut t_hi = [E::Acc::ZERO; 16];
                            for b in 1..255 {
                                let lo_n = b & 0xf;
                                let hi_n = b >> 4;
                                if !bt0[b].is_zero() {
                                    let v = bt0[b].reduce();
                                    seg_q0.mac(lut8_q_ref[b], v);
                                    if lo_n != 0 {
                                        t_lo[lo_n].add_ext(v);
                                    }
                                    if hi_n != 0 {
                                        t_hi[hi_n].add_ext(v);
                                    }
                                }
                                if !bt1[b].is_zero() {
                                    let v = bt1[b].reduce();
                                    seg_q1.mac(lut8_q_ref[b], v);
                                    if lo_n != 0 {
                                        t_lo[lo_n].add_ext(v);
                                    }
                                    if hi_n != 0 {
                                        t_hi[hi_n].add_ext(v);
                                    }
                                }
                            }
                            let mut t_sum = E::ZERO;
                            if !bt0[255].is_zero() {
                                t_sum = t_sum.add(bt0[255].reduce());
                            }
                            if !bt1[255].is_zero() {
                                t_sum = t_sum.add(bt1[255].reduce());
                            }
                            let mut seg_t = P::default();
                            for n in 1..16 {
                                if !t_lo[n].is_zero() {
                                    seg_t.mac(v_lo_ref[n], t_lo[n].reduce());
                                }
                                if !t_hi[n].is_zero() {
                                    seg_t.mac(v_hi_ref[n], t_hi[n].reduce());
                                }
                            }
                            t_sum = t_sum.add(seg_t.reduce());

                            let mut seg_c01 = P::default();
                            for k in 0..120 {
                                if !c_ll[k].is_zero() {
                                    seg_c01.mac(prod_ll_ref[k], c_ll[k].reduce());
                                }
                                if !c_hh[k].is_zero() {
                                    seg_c01.mac(prod_hh_ref[k], c_hh[k].reduce());
                                }
                            }
                            for lo_n in 1..16 {
                                let base = lo_n << 4;
                                for hi_n in 1..16 {
                                    let idx = base | hi_n;
                                    if !c_lh[idx].is_zero() {
                                        seg_c01.mac(prod_lh_ref[idx], c_lh[idx].reduce());
                                    }
                                }
                            }
                            let q0_v = seg_q0.reduce();
                            let q1_v = seg_q1.reduce();
                            let c01_v = seg_c01.reduce();
                            let d2_v = q0_v.add(q1_v).add(t_sum).sub(c01_v.add(c01_v));

                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(q0_v));
                            p_q1 = p_q1.add(ht.mul(q1_v));
                            p_d2 = p_d2.add(ht.mul(d2_v));
                        } else if use_buckets && !full_bucket && seg_len >= 1024 {
                            for b in 1..256 {
                                br0[b] = E::Acc::ZERO;
                                br1[b] = E::Acc::ZERO;
                            }
                            for b in 1..255 {
                                bt0[b] = E::Acc::ZERO;
                                bt1[b] = E::Acc::ZERO;
                            }
                            let mut seg_d2 = P::default();
                            while j < seg_end {
                                let wi = j >> 2;
                                let off = j & 3;
                                let take = (seg_end - j).min(4 - off);
                                let raw = plane[wi];
                                if raw != 0 {
                                    let mut w = raw >> (16 * off);
                                    let lo_base = j & mask;
                                    for t in 0..take {
                                        let pair = (w & 0xffff) as usize;
                                        w >>= 16;
                                        if pair != 0 {
                                            let b0 = pair & 0xff;
                                            let b1 = pair >> 8;
                                            let er_l = rho_lo[lo_base + t];
                                            let et_l = tau_lo[lo_base + t];
                                            if b0 != 0 {
                                                br0[b0].add_ext(er_l);
                                                if b0 != 255 {
                                                    bt0[b0].add_ext(et_l);
                                                }
                                            }
                                            if b1 != 0 {
                                                br1[b1].add_ext(er_l);
                                                if b1 != 255 {
                                                    bt1[b1].add_ext(et_l);
                                                }
                                            }
                                            if b0 != b1 {
                                                let d = lut8_ref[b1].sub(lut8_ref[b0]);
                                                seg_d2.mac(et_l, d.square());
                                            }
                                        }
                                    }
                                }
                                j += take;
                            }
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            for b in 1..256 {
                                if !br0[b].is_zero() {
                                    seg_l0.mac(lut8_ref[b], br0[b].reduce());
                                }
                                if !br1[b].is_zero() {
                                    seg_l1.mac(lut8_ref[b], br1[b].reduce());
                                }
                            }
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            for b in 1..255 {
                                if !bt0[b].is_zero() {
                                    seg_q0.mac(lut8_q_ref[b], bt0[b].reduce());
                                }
                                if !bt1[b].is_zero() {
                                    seg_q1.mac(lut8_q_ref[b], bt1[b].reduce());
                                }
                            }
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                            p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                            p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                        } else {
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            let mut seg_d2 = P::default();
                            while j < seg_end {
                                let wi = j >> 2;
                                let off = j & 3;
                                let take = (seg_end - j).min(4 - off);
                                let raw = plane[wi];
                                if raw != 0 {
                                    let mut w = raw >> (16 * off);
                                    let lo_base = j & mask;
                                    for t in 0..take {
                                        let pair = (w & 0xffff) as usize;
                                        w >>= 16;
                                        if pair != 0 {
                                            let b0 = pair & 0xff;
                                            let b1 = pair >> 8;
                                            let er_l = rho_lo[lo_base + t];
                                            let et_l = tau_lo[lo_base + t];
                                            if b0 != 0 {
                                                seg_l0.mac(er_l, lut8_ref[b0]);
                                                if b0 != 255 {
                                                    seg_q0.mac(et_l, lut8_q_ref[b0]);
                                                }
                                            }
                                            if b1 != 0 {
                                                seg_l1.mac(er_l, lut8_ref[b1]);
                                                if b1 != 255 {
                                                    seg_q1.mac(et_l, lut8_q_ref[b1]);
                                                }
                                            }
                                            if b0 != b1 {
                                                let d = lut8_ref[b1].sub(lut8_ref[b0]);
                                                seg_d2.mac(et_l, d.square());
                                            }
                                        }
                                    }
                                }
                                j += take;
                            }
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                            p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                            p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                        }
                    }
                    let wl = weights_f[l];
                    let bl = beta_pows[l];
                    (p_l0.mul_f(wl), p_l1.mul_f(wl), bl.mul(p_q0), bl.mul(p_q1), bl.mul(p_d2))
                };

                let (l0, l1, q0, q1, d2) = if threads <= 1 || l_planes * active_pairs < 2048 {
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    for l in 0..l_planes {
                        let r = eval_slice(l, 0, active_pairs);
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                } else {
                    let tasks = if bucket_mode != 0 {
                        build_plane_tasks_aligned(l_planes, active_pairs, threads, 512, block_len)
                    } else {
                        build_plane_tasks(l_planes, active_pairs, threads, 512)
                    };
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for r in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut loc = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                        for &(l, lo, hi) in chunks[cid] {
                            let r = eval_slice(l, lo, hi);
                            loc.0 = loc.0.add(r.0);
                            loc.1 = loc.1.add(r.1);
                            loc.2 = loc.2.add(r.2);
                            loc.3 = loc.3.add(r.3);
                            loc.4 = loc.4.add(r.4);
                        }
                        loc
                    }) {
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                };
                (finish_cubic_lin(l0, l1), finish_cubic_bool(q0, q1, d2))
            }

            4 => {
                // Round 4: 32-bit pairs `(h0, h1)` via nibble/byte bucketing on wide segments
                // (`L0/L1/Q0/Q1/C01` with L2-resident multi-pass scratch) and direct fallback.
                let eq4 = eq_table_ext(&challenges[..4]);
                let lut_lo = build_byte_lut_ext(&eq4[0..8]);
                let lut_hi = build_byte_lut_ext(&eq4[8..16]);
                let w_nib: [[E; 16]; 4] = [
                    build_nibble_lut_ext(&eq4[0..4]),
                    build_nibble_lut_ext(&eq4[4..8]),
                    build_nibble_lut_ext(&eq4[8..12]),
                    build_nibble_lut_ext(&eq4[12..16]),
                ];
                let mut lut_lo_q = [E::ZERO; 256];
                let mut lut_hi_q = [E::ZERO; 256];
                let mut prod_diag = [[E::ZERO; 120]; 4];
                let mut prod_off = [[E::ZERO; 256]; 6];
                if !use_r4_ifma {
                    for b in 1..256 {
                        lut_lo_q[b] = lut_lo[b].mul(lut_lo[b].sub(E::ONE));
                        lut_hi_q[b] = lut_hi[b].mul(lut_hi[b].sub(E::ONE));
                    }
                    for p in 0..4 {
                        for b in 1..16 {
                            let row = NIBBLE_TRI_OFF[b];
                            for a in 1..=b {
                                prod_diag[p][row + a - 1] = w_nib[p][a].mul(w_nib[p][b]);
                            }
                        }
                    }
                    let pairs_pq: [(usize, usize); 6] =
                        [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                    for (idx_pq, &(p, q)) in pairs_pq.iter().enumerate() {
                        for x in 1..16 {
                            let base = x << 4;
                            for y in 1..16 {
                                prod_off[idx_pq][base | y] = w_nib[p][x].mul(w_nib[q][y]);
                            }
                        }
                    }
                }
                let l0_ref = &lut_lo;
                let l1_ref = &lut_hi;
                let w_ref = &w_nib;
                let lut_lo_q_ref = &lut_lo_q;
                let lut_hi_q_ref = &lut_hi_q;
                let prod_diag_ref = &prod_diag;
                let prod_off_ref = &prod_off;

                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, E, E, E) {
                    let plane = &packed_planes[l];
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    let mut p_q0 = E::ZERO;
                    let mut p_q1 = E::ZERO;
                    let mut p_d2 = E::ZERO;

                    let use_r4_bucket = !use_r4_ifma && bucket_mode != 0 && block_len >= 2048;
                    let bucket_c01 = !use_r4_ifma && bucket_mode == 1 && block_len >= 2048;
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    let mut r4_zmm = if use_r4_bucket && use_avx512_buckets {
                        Some(crate::sc2_avx512::R4ZmmScratch::new(bucket_c01))
                    } else {
                        None
                    };
                    #[cfg(target_arch = "x86_64")]
                    let mut r4_ymm = if use_r4_bucket && use_avx2_buckets {
                        Some(crate::sc2_avx2::R4YmmScratch::new(bucket_c01))
                    } else {
                        None
                    };
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    let alloc_scalar_r4 = use_r4_bucket && r4_zmm.is_none() && r4_ymm.is_none();
                    #[cfg(all(
                        target_arch = "x86_64",
                        any(
                            feature = "no-avx512",
                            all(target_feature = "avx2", not(target_feature = "avx512f"))
                        )
                    ))]
                    let alloc_scalar_r4 = use_r4_bucket && r4_ymm.is_none();
                    #[cfg(not(target_arch = "x86_64"))]
                    let alloc_scalar_r4 = use_r4_bucket;
                    let mut bt_lo = if alloc_scalar_r4 {
                        vec![E::Acc::ZERO; 256].into_boxed_slice()
                    } else {
                        Vec::new().into_boxed_slice()
                    };
                    let mut bt_hi = if alloc_scalar_r4 {
                        vec![E::Acc::ZERO; 256].into_boxed_slice()
                    } else {
                        Vec::new().into_boxed_slice()
                    };
                    let mut q_cross = if alloc_scalar_r4 {
                        vec![[E::Acc::ZERO; 256]; 4].into_boxed_slice()
                    } else {
                        Vec::new().into_boxed_slice()
                    };
                    let mut c_diag = if alloc_scalar_r4 && bucket_c01 {
                        vec![[E::Acc::ZERO; 120]; 4].into_boxed_slice()
                    } else {
                        Vec::new().into_boxed_slice()
                    };
                    let mut c_off = if alloc_scalar_r4 && bucket_c01 {
                        vec![[E::Acc::ZERO; 256]; 6].into_boxed_slice()
                    } else {
                        Vec::new().into_boxed_slice()
                    };

                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        let seg_len = seg_end - j;
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_r4_ifma && seg_len >= 8 {
                            // SAFETY: `use_r4_ifma` guarantees `E == Fq4` and `avx512f,avx512ifma`.
                            let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                crate::sc2_avx512::r4_seg_ifma::<crate::fext::Fq4KaraProdAcc>(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    cast_arr_ref_to_fq4(l0_ref),
                                    cast_arr_ref_to_fq4(l1_ref),
                                    cast_2d_arr_ref_to_fq4(w_ref),
                                )
                            };
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            // SAFETY: `E == Fq4`.
                            unsafe {
                                p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if seg_len >= 2048 {
                            if let Some(sc) = r4_zmm.as_mut() {
                                // SAFETY: `r4_zmm` is `Some` only when `E == Fq4` and `avx512f`.
                                let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                    crate::sc2_avx512::r4_seg_avx512::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        bucket_c01,
                                        cast_arr_ref_to_fq4(l0_ref),
                                        cast_arr_ref_to_fq4(l1_ref),
                                        cast_2d_arr_ref_to_fq4(w_ref),
                                        cast_arr_ref_to_fq4(lut_lo_q_ref),
                                        cast_arr_ref_to_fq4(lut_hi_q_ref),
                                        cast_2d_arr_ref_to_fq4(prod_diag_ref),
                                        cast_2d_arr_ref_to_fq4(prod_off_ref),
                                        sc,
                                    )
                                };
                                let hr = rho_hi[hi];
                                let ht = tau_hi[hi];
                                // SAFETY: `E == Fq4`.
                                unsafe {
                                    p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                    p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                    p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                    p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                    p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                                }
                                j = seg_end;
                                continue;
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if seg_len >= 2048 {
                            if let Some(sc) = r4_ymm.as_mut() {
                                // SAFETY: `r4_ymm` is `Some` only when `E == Fq4` and `avx2,bmi2,adx`.
                                let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                    crate::sc2_avx2::r4_seg_avx2::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        bucket_c01,
                                        cast_arr_ref_to_fq4(l0_ref),
                                        cast_arr_ref_to_fq4(l1_ref),
                                        cast_2d_arr_ref_to_fq4(w_ref),
                                        cast_arr_ref_to_fq4(lut_lo_q_ref),
                                        cast_arr_ref_to_fq4(lut_hi_q_ref),
                                        cast_2d_arr_ref_to_fq4(prod_diag_ref),
                                        cast_2d_arr_ref_to_fq4(prod_off_ref),
                                        sc,
                                    )
                                };
                                let hr = rho_hi[hi];
                                let ht = tau_hi[hi];
                                // SAFETY: `E == Fq4`.
                                unsafe {
                                    p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                    p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                    p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                    p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                    p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                                }
                                j = seg_end;
                                continue;
                            }
                        }
                        if use_r4_bucket && seg_len >= 2048 {
                            let j_start = j;
                            // Pass 1: L0 and L1 into L1-resident nibble buckets (8 KB total).
                            let mut br0 = [[E::Acc::ZERO; 16]; 4];
                            let mut br1 = [[E::Acc::ZERO; 16]; 4];
                            let mut seg_d2_direct = P::default();
                            for jj in j_start..seg_end {
                                let raw = plane[jj >> 1];
                                let pair = ((raw >> (32 * (jj & 1))) & 0xffff_ffff) as u32;
                                if pair != 0 {
                                    let h0 = (pair & 0xffff) as usize;
                                    let h1 = (pair >> 16) as usize;
                                    let lo_idx = jj & mask;
                                    let er_l = rho_lo[lo_idx];
                                    if h0 != 0 {
                                        let n0 = h0 & 0xf;
                                        let n1 = (h0 >> 4) & 0xf;
                                        let n2 = (h0 >> 8) & 0xf;
                                        let n3 = h0 >> 12;
                                        if n0 != 0 {
                                            br0[0][n0].add_ext(er_l);
                                        }
                                        if n1 != 0 {
                                            br0[1][n1].add_ext(er_l);
                                        }
                                        if n2 != 0 {
                                            br0[2][n2].add_ext(er_l);
                                        }
                                        if n3 != 0 {
                                            br0[3][n3].add_ext(er_l);
                                        }
                                    }
                                    if h1 != 0 {
                                        let m0 = h1 & 0xf;
                                        let m1 = (h1 >> 4) & 0xf;
                                        let m2 = (h1 >> 8) & 0xf;
                                        let m3 = h1 >> 12;
                                        if m0 != 0 {
                                            br1[0][m0].add_ext(er_l);
                                        }
                                        if m1 != 0 {
                                            br1[1][m1].add_ext(er_l);
                                        }
                                        if m2 != 0 {
                                            br1[2][m2].add_ext(er_l);
                                        }
                                        if m3 != 0 {
                                            br1[3][m3].add_ext(er_l);
                                        }
                                    }
                                    if !bucket_c01 && h0 != h1 {
                                        let b0 = if h0 == 0 {
                                            E::ZERO
                                        } else {
                                            l0_ref[h0 & 0xff].add(l1_ref[h0 >> 8])
                                        };
                                        let b1 = if h1 == 0 {
                                            E::ZERO
                                        } else {
                                            l0_ref[h1 & 0xff].add(l1_ref[h1 >> 8])
                                        };
                                        let d = b1.sub(b0);
                                        seg_d2_direct.mac(tau_lo[lo_idx], d.square());
                                    }
                                }
                            }
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            for p in 0..4 {
                                for n in 1..16 {
                                    if !br0[p][n].is_zero() {
                                        seg_l0.mac(w_ref[p][n], br0[p][n].reduce());
                                    }
                                    if !br1[p][n].is_zero() {
                                        seg_l1.mac(w_ref[p][n], br1[p][n].reduce());
                                    }
                                }
                            }

                            // Pass 2 & 3: Q0 and Q1 reusing the same L2-resident 96 KB scratch.
                            let bt_lo_arr: &mut [E::Acc; 256] = (&mut bt_lo[..]).try_into().unwrap();
                            let bt_hi_arr: &mut [E::Acc; 256] = (&mut bt_hi[..]).try_into().unwrap();
                            let q_cross_arr: &mut [[E::Acc; 256]; 4] =
                                (&mut q_cross[..]).try_into().unwrap();
                            let (q0_v, t0_v) = eval_r4_halfword_quad_bucketed::<E, P>(
                                plane,
                                tau_lo,
                                mask,
                                j_start,
                                seg_end,
                                0,
                                bucket_c01,
                                w_ref,
                                lut_lo_q_ref,
                                lut_hi_q_ref,
                                prod_off_ref,
                                bt_lo_arr,
                                bt_hi_arr,
                                q_cross_arr,
                            );
                            let (q1_v, t1_v) = eval_r4_halfword_quad_bucketed::<E, P>(
                                plane,
                                tau_lo,
                                mask,
                                j_start,
                                seg_end,
                                16,
                                bucket_c01,
                                w_ref,
                                lut_lo_q_ref,
                                lut_hi_q_ref,
                                prod_off_ref,
                                bt_lo_arr,
                                bt_hi_arr,
                                q_cross_arr,
                            );
                            let d2_v = if bucket_c01 {
                                let c_diag_arr: &mut [[E::Acc; 120]; 4] =
                                    (&mut c_diag[..]).try_into().unwrap();
                                let c_off_arr: &mut [[E::Acc; 256]; 6] =
                                    (&mut c_off[..]).try_into().unwrap();
                                let c01_v = eval_r4_c01_bucketed::<E, P>(
                                    plane,
                                    tau_lo,
                                    mask,
                                    j_start,
                                    seg_end,
                                    prod_diag_ref,
                                    prod_off_ref,
                                    c_diag_arr,
                                    c_off_arr,
                                );
                                q0_v.add(q1_v).add(t0_v).add(t1_v).sub(c01_v.add(c01_v))
                            } else {
                                seg_d2_direct.reduce()
                            };

                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(q0_v));
                            p_q1 = p_q1.add(ht.mul(q1_v));
                            p_d2 = p_d2.add(ht.mul(d2_v));
                            j = seg_end;
                        } else {
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            let mut seg_d2 = P::default();
                            while j < seg_end {
                                let raw = plane[j >> 1];
                                let pair = ((raw >> (32 * (j & 1))) & 0xffff_ffff) as u32;
                                if pair != 0 {
                                    let h0 = (pair & 0xffff) as usize;
                                    let h1 = (pair >> 16) as usize;
                                    let lo_idx = j & mask;
                                    let er_l = rho_lo[lo_idx];
                                    let et_l = tau_lo[lo_idx];
                                    let b0 = if h0 == 0 {
                                        E::ZERO
                                    } else {
                                        l0_ref[h0 & 0xff].add(l1_ref[h0 >> 8])
                                    };
                                    let b1 = if h1 == 0 {
                                        E::ZERO
                                    } else {
                                        l0_ref[h1 & 0xff].add(l1_ref[h1 >> 8])
                                    };
                                    if h0 != 0 {
                                        seg_l0.mac(er_l, b0);
                                        if h0 != 0xffff {
                                            seg_q0.mac(et_l, b0.square().sub(b0));
                                        }
                                    }
                                    if h1 != 0 {
                                        seg_l1.mac(er_l, b1);
                                        if h1 != 0xffff {
                                            seg_q1.mac(et_l, b1.square().sub(b1));
                                        }
                                    }
                                    if h0 != h1 {
                                        let d = b1.sub(b0);
                                        seg_d2.mac(et_l, d.square());
                                    }
                                }
                                j += 1;
                            }
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                            p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                            p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                        }
                    }
                    let wl = weights_f[l];
                    let bl = beta_pows[l];
                    (p_l0.mul_f(wl), p_l1.mul_f(wl), bl.mul(p_q0), bl.mul(p_q1), bl.mul(p_d2))
                };

                let (l0, l1, q0, q1, d2) = if threads <= 1 || l_planes * active_pairs < 1024 {
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    for l in 0..l_planes {
                        let r = eval_slice(l, 0, active_pairs);
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                } else {
                    let tasks = if bucket_mode != 0 {
                        build_plane_tasks_aligned(l_planes, active_pairs, threads, 512, block_len)
                    } else {
                        build_plane_tasks(l_planes, active_pairs, threads, 512)
                    };
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for r in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut loc = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                        for &(l, lo, hi) in chunks[cid] {
                            let r = eval_slice(l, lo, hi);
                            loc.0 = loc.0.add(r.0);
                            loc.1 = loc.1.add(r.1);
                            loc.2 = loc.2.add(r.2);
                            loc.3 = loc.3.add(r.3);
                            loc.4 = loc.4.add(r.4);
                        }
                        loc
                    }) {
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                };
                (finish_cubic_lin(l0, l1), finish_cubic_bool(q0, q1, d2))
            }

            _ => {
                // Round 5: 64-bit word = 1 pair `(u0, u1)` via four 256-entry byte LUTs,
                // with L1-resident nibble bucketing of `L0/L1` on wide segments.
                let eq5 = eq_table_ext(&challenges[..5]);
                let lut0 = build_byte_lut_ext(&eq5[0..8]);
                let lut1 = build_byte_lut_ext(&eq5[8..16]);
                let lut2 = build_byte_lut_ext(&eq5[16..24]);
                let lut3 = build_byte_lut_ext(&eq5[24..32]);
                let nib5: [[E; 16]; 8] = core::array::from_fn(|k| {
                    build_nibble_lut_ext(&eq5[4 * k..4 * (k + 1)])
                });
                let (l0r, l1r, l2r, l3r) = (&lut0, &lut1, &lut2, &lut3);
                let nib5_ref = &nib5;

                let eval_slice = |l: usize, j_lo: usize, j_hi: usize| -> (E, E, E, E, E) {
                    let plane = &packed_planes[l];
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    let mut p_q0 = E::ZERO;
                    let mut p_q1 = E::ZERO;
                    let mut p_d2 = E::ZERO;
                    let use_r5_lin_bucket = bucket_mode != 0 && block_len >= 512;
                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        let seg_len = seg_end - j;
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_r5_lin_bucket && use_avx512_buckets && seg_len >= 512 {
                            // SAFETY: `use_avx512_buckets`/`use_ifma` guarantee `E == Fq4` and ISA.
                            let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                if use_ifma {
                                    crate::sc2_avx512::r5_seg_ifma::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        cast_arr_ref_to_fq4(l0r),
                                        cast_arr_ref_to_fq4(l1r),
                                        cast_arr_ref_to_fq4(l2r),
                                        cast_arr_ref_to_fq4(l3r),
                                        cast_2d_arr_ref_to_fq4(nib5_ref),
                                    )
                                } else {
                                    crate::sc2_avx512::r5_seg_avx512::<crate::fext::Fq4KaraProdAcc>(
                                        plane,
                                        cast_slice_to_fq4(rho_lo),
                                        cast_slice_to_fq4(tau_lo),
                                        mask,
                                        j,
                                        seg_end,
                                        cast_arr_ref_to_fq4(l0r),
                                        cast_arr_ref_to_fq4(l1r),
                                        cast_arr_ref_to_fq4(l2r),
                                        cast_arr_ref_to_fq4(l3r),
                                        cast_2d_arr_ref_to_fq4(nib5_ref),
                                    )
                                }
                            };
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            // SAFETY: `E == Fq4`.
                            unsafe {
                                p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_r5_lin_bucket && use_avx2_buckets && use_avx2_soa && seg_len >= 512 {
                            // SAFETY: `use_avx2_buckets && use_avx2_soa` guarantees `E == Fq4` and `avx2,bmi2,adx`.
                            let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                crate::sc2_avx2::r5_seg_avx2_soa::<crate::fext::Fq4KaraProdAcc>(
                                    plane,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                    j,
                                    seg_end,
                                    cast_arr_ref_to_fq4(l0r),
                                    cast_arr_ref_to_fq4(l1r),
                                    cast_arr_ref_to_fq4(l2r),
                                    cast_arr_ref_to_fq4(l3r),
                                    cast_2d_arr_ref_to_fq4(nib5_ref),
                                )
                            };
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            // SAFETY: `E == Fq4`.
                            unsafe {
                                p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                            }
                            j = seg_end;
                            continue;
                        }
                        if use_r5_lin_bucket && seg_len >= 512 {
                            let mut br0 = [[E::Acc::ZERO; 16]; 8];
                            let mut br1 = [[E::Acc::ZERO; 16]; 8];
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            let mut seg_d2 = P::default();
                            while j < seg_end {
                                let w = plane[j];
                                if w != 0 {
                                    let u0 = w as u32;
                                    let u1 = (w >> 32) as u32;
                                    let lo_idx = j & mask;
                                    let er_l = rho_lo[lo_idx];
                                    let et_l = tau_lo[lo_idx];
                                    let b0 = if u0 == 0 {
                                        E::ZERO
                                    } else {
                                        let mut t = u0;
                                        for k in 0..8 {
                                            let n = (t & 0xf) as usize;
                                            t >>= 4;
                                            if n != 0 {
                                                br0[k][n].add_ext(er_l);
                                            }
                                        }
                                        l0r[(u0 & 0xff) as usize]
                                            .add(l1r[((u0 >> 8) & 0xff) as usize])
                                            .add(l2r[((u0 >> 16) & 0xff) as usize])
                                            .add(l3r[(u0 >> 24) as usize])
                                    };
                                    let b1 = if u1 == 0 {
                                        E::ZERO
                                    } else {
                                        let mut t = u1;
                                        for k in 0..8 {
                                            let n = (t & 0xf) as usize;
                                            t >>= 4;
                                            if n != 0 {
                                                br1[k][n].add_ext(er_l);
                                            }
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
                                j += 1;
                            }
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            for k in 0..8 {
                                for n in 1..16 {
                                    if !br0[k][n].is_zero() {
                                        seg_l0.mac(nib5_ref[k][n], br0[k][n].reduce());
                                    }
                                    if !br1[k][n].is_zero() {
                                        seg_l1.mac(nib5_ref[k][n], br1[k][n].reduce());
                                    }
                                }
                            }
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                            p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                            p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                        } else {
                            let mut seg_l0 = P::default();
                            let mut seg_l1 = P::default();
                            let mut seg_q0 = P::default();
                            let mut seg_q1 = P::default();
                            let mut seg_d2 = P::default();
                            while j < seg_end {
                                let w = plane[j];
                                if w != 0 {
                                    let u0 = w as u32;
                                    let u1 = (w >> 32) as u32;
                                    let lo_idx = j & mask;
                                    let er_l = rho_lo[lo_idx];
                                    let et_l = tau_lo[lo_idx];
                                    let b0 = if u0 == 0 {
                                        E::ZERO
                                    } else {
                                        l0r[(u0 & 0xff) as usize]
                                            .add(l1r[((u0 >> 8) & 0xff) as usize])
                                            .add(l2r[((u0 >> 16) & 0xff) as usize])
                                            .add(l3r[(u0 >> 24) as usize])
                                    };
                                    let b1 = if u1 == 0 {
                                        E::ZERO
                                    } else {
                                        l0r[(u1 & 0xff) as usize]
                                            .add(l1r[((u1 >> 8) & 0xff) as usize])
                                            .add(l2r[((u1 >> 16) & 0xff) as usize])
                                            .add(l3r[(u1 >> 24) as usize])
                                    };
                                    if u0 != 0 {
                                        seg_l0.mac(er_l, b0);
                                        if u0 != u32::MAX {
                                            seg_q0.mac(et_l, b0.square().sub(b0));
                                        }
                                    }
                                    if u1 != 0 {
                                        seg_l1.mac(er_l, b1);
                                        if u1 != u32::MAX {
                                            seg_q1.mac(et_l, b1.square().sub(b1));
                                        }
                                    }
                                    if u0 != u1 {
                                        let d = b1.sub(b0);
                                        seg_d2.mac(et_l, d.square());
                                    }
                                }
                                j += 1;
                            }
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                            p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                            p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                            p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                            p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                        }
                    }
                    let wl = weights_f[l];
                    let bl = beta_pows[l];
                    (p_l0.mul_f(wl), p_l1.mul_f(wl), bl.mul(p_q0), bl.mul(p_q1), bl.mul(p_d2))
                };

                let (l0, l1, q0, q1, d2) = if threads <= 1 || l_planes * active_pairs < 1024 {
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    for l in 0..l_planes {
                        let r = eval_slice(l, 0, active_pairs);
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                } else {
                    let tasks = if bucket_mode != 0 {
                        build_plane_tasks_aligned(l_planes, active_pairs, threads, 256, block_len)
                    } else {
                        build_plane_tasks(l_planes, active_pairs, threads, 256)
                    };
                    let workers = threads.min(tasks.len());
                    let per_w = crate::pool::split_len(tasks.len(), workers);
                    let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                    let chunks: Vec<&[(usize, usize, usize)]> = tasks.chunks(per_w).collect();
                    for r in crate::pool::par_map(workers, chunks.len(), |cid| {
                        let mut loc = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                        for &(l, lo, hi) in chunks[cid] {
                            let r = eval_slice(l, lo, hi);
                            loc.0 = loc.0.add(r.0);
                            loc.1 = loc.1.add(r.1);
                            loc.2 = loc.2.add(r.2);
                            loc.3 = loc.3.add(r.3);
                            loc.4 = loc.4.add(r.4);
                        }
                        loc
                    }) {
                        a.0 = a.0.add(r.0);
                        a.1 = a.1.add(r.1);
                        a.2 = a.2.add(r.2);
                        a.3 = a.3.add(r.3);
                        a.4 = a.4.add(r.4);
                    }
                    a
                };
                (finish_cubic_lin(l0, l1), finish_cubic_bool(q0, q1, d2))
            }
        };

        let alpha_rho = eq1_four_nodes(rho_w[round], c_rho);
        let alpha_tau = eq1_four_nodes(tau_w[round], gamma.mul(c_tau));
        let mut poly = [E::ZERO; 4];
        for t in 0..4 {
            poly[t] = alpha_rho[t].mul(lin_r[t]).add(alpha_tau[t].mul(bool_r[t]));
        }
        let (emitted_poly, r) = if round == 0 {
            sink.on_round0(tr, num_vars, l_planes, poly)
        } else {
            sink.on_round(tr, round, poly)
        };
        round_polys.push(emitted_poly);
        challenges.push(r);
        c_rho = c_rho.mul(eq1(rho_w[round], r));
        c_tau = c_tau.mul(eq1(tau_w[round], r));
        if let Some(t0) = rt0 {
            let lbl = match round { 0 => "R0", 1 => "R1", 2 => "R2", 3 => "R3", 4 => "R4", _ => "R5" };
            prof_rounds.push((lbl, t0.elapsed().as_secs_f64() * 1e3));
        }
    }

    // Small-dimension fast exit (`num_vars <= SC2_SWITCH_ROUND`): fold single 64-bit word directly.
    if num_vars <= SC2_SWITCH_ROUND {
        let eq_all = eq_table_ext(&challenges);
        let mut nu_bits = Vec::with_capacity(l_planes);
        for l in 0..l_planes {
            let mut w = if n_words > 0 { packed_planes[l][0] } else { 0 };
            let mut acc = E::ZERO;
            while w != 0 {
                let s = w.trailing_zeros() as usize;
                acc = acc.add(eq_all[s]);
                w &= w - 1;
            }
            nu_bits.push(acc);
        }
        return (round_polys, challenges, nu_bits, peak_table_bytes);
    }

    // Switchover at round `k_sw = 6`: materialize compact `b_cur[0..L]` of length `n_words = ceil(m_w / 64)`
    // AND simultaneously evaluate round `SC2_SWITCH_ROUND`'s cubic sums `(l0, l1, q0, q1, d2)` in
    // one fused pass, eliminating the separate read pass of `b_cur` on round 6.
    let eq6 = eq_table_ext(&challenges[..SC2_SWITCH_ROUND]);
    let mut lut6 = vec![[E::ZERO; 256]; 8];
    for byte_idx in 0..8 {
        lut6[byte_idx] = build_byte_lut_ext(&eq6[8 * byte_idx..8 * (byte_idx + 1)]);
    }
    let lut6_ref = &lut6;

    let par_alloc = sc2_par_alloc_enabled();
    let t_alloc0 = if prof { Some(std::time::Instant::now()) } else { None };
    let mut b_cur: Vec<Vec<E>> = if par_alloc {
        (0..l_planes).map(|_| Vec::with_capacity(n_words)).collect()
    } else {
        (0..l_planes).map(|_| vec![E::ZERO; n_words]).collect()
    };
    if let Some(t0) = t_alloc0 {
        prof_rounds.push(("alloc_bcur", t0.elapsed().as_secs_f64() * 1e3));
    }
    let t_r6 = if prof { Some(std::time::Instant::now()) } else { None };
    let pairs_init = n_words.div_ceil(2);
    let mut cur_sums = {
        let split_rho = SplitEqTableExt::new(&rho_w[SC2_SWITCH_ROUND + 1..]);
        let split_tau = SplitEqTableExt::new(&tau_w[SC2_SWITCH_ROUND + 1..]);
        let lo_bits = split_rho.lo_bits;
        let mask = split_rho.mask;
        let rho_lo = &split_rho.lo;
        let rho_hi = &split_rho.hi;
        let tau_lo = &split_tau.lo;
        let tau_hi = &split_tau.hi;
        peak_table_bytes = peak_table_bytes.max(
            packed_bytes
                + l_planes * n_words * elem
                + split_rho.heap_bytes()
                + split_tau.heap_bytes(),
        );

        let decode_word = |w: u64| -> E {
            if w == 0 {
                E::ZERO
            } else {
                lut6_ref[0][(w & 0xff) as usize]
                    .add(lut6_ref[1][((w >> 8) & 0xff) as usize])
                    .add(lut6_ref[2][((w >> 16) & 0xff) as usize])
                    .add(lut6_ref[3][((w >> 24) & 0xff) as usize])
                    .add(lut6_ref[4][((w >> 32) & 0xff) as usize])
                    .add(lut6_ref[5][((w >> 40) & 0xff) as usize])
                    .add(lut6_ref[6][((w >> 48) & 0xff) as usize])
                    .add(lut6_ref[7][(w >> 56) as usize])
            }
        };

        let mat_and_eval =
            |l: usize, j_lo: usize, dst_sl: &mut [core::mem::MaybeUninit<E>]| -> (E, E, E, E, E) {
                let src = &packed_planes[l];
                let sl_len = dst_sl.len();
                let j_hi = j_lo + sl_len.div_ceil(2);
                let mut p_l0 = E::ZERO;
                let mut p_l1 = E::ZERO;
                let mut p_q0 = E::ZERO;
                let mut p_q1 = E::ZERO;
                let mut p_d2 = E::ZERO;
                let mut j = j_lo;
                while j < j_hi {
                    let hi = j >> lo_bits;
                    let seg_end = j_hi.min((hi + 1) << lo_bits);
                    #[cfg(all(
                        target_arch = "x86_64",
                        not(feature = "no-avx512"),
                        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                    ))]
                    if use_ifma && seg_end - j >= 8 {
                        // SAFETY: `use_ifma` guarantees `E == Fq4` and `avx512f,avx512ifma`;
                        // `lut6` has exact length 8.
                        let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                            let lut6_arr: &[[Fq4; 256]; 8] =
                                &*(lut6_ref.as_ptr() as *const [[Fq4; 256]; 8]);
                            crate::sc2_avx512::r6_seg_ifma::<crate::fext::Fq4KaraProdAcc>(
                                src,
                                cast_uninit_slice_to_fq4(dst_sl),
                                j_lo,
                                j,
                                seg_end,
                                cast_slice_to_fq4(rho_lo),
                                cast_slice_to_fq4(tau_lo),
                                mask,
                                lut6_arr,
                            )
                        };
                        let hr = rho_hi[hi];
                        let ht = tau_hi[hi];
                        // SAFETY: `E == Fq4`.
                        unsafe {
                            p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                            p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                            p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                            p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                            p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                        }
                        j = seg_end;
                        continue;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2_soa && seg_end - j >= 4 {
                        // SAFETY: `use_avx2_soa` guarantees `E == Fq4` and `avx2,bmi2,adx`;
                        // `lut6` has exact length 8.
                        let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                            let lut6_arr: &[[Fq4; 256]; 8] =
                                &*(lut6_ref.as_ptr() as *const [[Fq4; 256]; 8]);
                            crate::sc2_avx2::r6_seg_avx2_soa::<crate::fext::Fq4KaraProdAcc>(
                                src,
                                cast_uninit_slice_to_fq4(dst_sl),
                                j_lo,
                                j,
                                seg_end,
                                cast_slice_to_fq4(rho_lo),
                                cast_slice_to_fq4(tau_lo),
                                mask,
                                lut6_arr,
                            )
                        };
                        let hr = rho_hi[hi];
                        let ht = tau_hi[hi];
                        // SAFETY: `E == Fq4`.
                        unsafe {
                            p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                            p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                            p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                            p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                            p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                        }
                        j = seg_end;
                        continue;
                    }
                    let mut seg_l0 = P::default();
                    let mut seg_l1 = P::default();
                    let mut seg_q0 = P::default();
                    let mut seg_q1 = P::default();
                    let mut seg_d2 = P::default();
                    while j < seg_end {
                        let off = j - j_lo;
                        let i0 = 2 * j;
                        let b0 = decode_word(src[i0]);
                        dst_sl[2 * off].write(b0);
                        let b1 = if 2 * off + 1 < sl_len {
                            let v = decode_word(src[i0 + 1]);
                            dst_sl[2 * off + 1].write(v);
                            v
                        } else {
                            E::ZERO
                        };
                        if !(b0.is_zero() && b1.is_zero()) {
                            let lo_idx = j & mask;
                            let er_l = rho_lo[lo_idx];
                            let et_l = tau_lo[lo_idx];
                            if !b0.is_zero() {
                                seg_l0.mac(er_l, b0);
                                seg_q0.mac(et_l, b0.square().sub(b0));
                            }
                            if !b1.is_zero() {
                                seg_l1.mac(er_l, b1);
                                seg_q1.mac(et_l, b1.square().sub(b1));
                            }
                            let d = b1.sub(b0);
                            if !d.is_zero() {
                                seg_d2.mac(et_l, d.square());
                            }
                        }
                        j += 1;
                    }
                    let hr = rho_hi[hi];
                    let ht = tau_hi[hi];
                    p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                    p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                    p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                    p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                    p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                }
                let wl = weights_f[l];
                let bl = beta_pows[l];
                (p_l0.mul_f(wl), p_l1.mul_f(wl), bl.mul(p_q0), bl.mul(p_q1), bl.mul(p_d2))
            };

        if n_words == 0 {
            (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO)
        } else if threads <= 1 || l_planes * pairs_init < 1024 {
            let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
            for (l, dst_plane) in b_cur.iter_mut().enumerate() {
                dst_plane.clear();
                let r = mat_and_eval(l, 0, &mut dst_plane.spare_capacity_mut()[..n_words]);
                // SAFETY: `mat_and_eval` writes every index in `0..n_words` exactly once.
                unsafe {
                    dst_plane.set_len(n_words);
                }
                a.0 = a.0.add(r.0);
                a.1 = a.1.add(r.1);
                a.2 = a.2.add(r.2);
                a.3 = a.3.add(r.3);
                a.4 = a.4.add(r.4);
            }
            a
        } else {
            let sub = threads.div_ceil(l_planes).max(1).min((pairs_init / 256).max(1));
            let pair_chunk = pairs_init.div_ceil(sub);
            let elem_chunk = pair_chunk * 2;
            let mut items: Vec<(usize, usize, &mut [core::mem::MaybeUninit<E>])> = Vec::new();
            for (l, dst_plane) in b_cur.iter_mut().enumerate() {
                dst_plane.clear();
                for (cid, dst_sl) in
                    dst_plane.spare_capacity_mut()[..n_words].chunks_mut(elem_chunk).enumerate()
                {
                    items.push((l, cid * pair_chunk, dst_sl));
                }
            }
            let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
            for r in crate::pool::par_map_items(threads, items, |_, (l, j_lo, dst_sl)| {
                mat_and_eval(l, j_lo, dst_sl)
            }) {
                a.0 = a.0.add(r.0);
                a.1 = a.1.add(r.1);
                a.2 = a.2.add(r.2);
                a.3 = a.3.add(r.3);
                a.4 = a.4.add(r.4);
            }
            for dst_plane in b_cur.iter_mut() {
                // SAFETY: `chunks_mut` partitioned `0..n_words` and `mat_and_eval` wrote every slot.
                unsafe {
                    dst_plane.set_len(n_words);
                }
            }
            a
        }
    };
    drop(lut6);
    if let Some(t0) = t_r6 {
        prof_rounds.push(("R6_sw", t0.elapsed().as_secs_f64() * 1e3));
    }

    // Pre-allocate ping-pong partner buffers of length `(n_words + 1) / 2` once.
    let t_alloc1 = if prof { Some(std::time::Instant::now()) } else { None };
    let nxt_cap = n_words.div_ceil(2);
    let mut b_nxt: Vec<Vec<E>> = if par_alloc {
        (0..l_planes).map(|_| Vec::with_capacity(nxt_cap)).collect()
    } else {
        (0..l_planes).map(|_| vec![E::ZERO; nxt_cap]).collect()
    };
    if let Some(t0) = t_alloc1 {
        prof_rounds.push(("alloc_bnxt", t0.elapsed().as_secs_f64() * 1e3));
    }
    let mut active_len = n_words;
    let t_dense = if prof { Some(std::time::Instant::now()) } else { None };

    for round in SC2_SWITCH_ROUND..num_vars {
        let (l0, l1, q0, q1, d2) = cur_sums;
        let lin_r = finish_cubic_lin(l0, l1);
        let bool_r = finish_cubic_bool(q0, q1, d2);
        let alpha_rho = eq1_four_nodes(rho_w[round], c_rho);
        let alpha_tau = eq1_four_nodes(tau_w[round], gamma.mul(c_tau));
        let mut poly = [E::ZERO; 4];
        for t in 0..4 {
            poly[t] = alpha_rho[t].mul(lin_r[t]).add(alpha_tau[t].mul(bool_r[t]));
        }

        let (emitted_poly, r) = sink.on_round(tr, round, poly);
        round_polys.push(emitted_poly);
        challenges.push(r);
        c_rho = c_rho.mul(eq1(rho_w[round], r));
        c_tau = c_tau.mul(eq1(tau_w[round], r));

        let pairs = active_len.div_ceil(2);
        let one_minus_r = E::ONE.sub(r);

        if round + 1 < num_vars {
            // Fused pass: fold `b_cur[l][..active_len]` into `b_nxt[l][..pairs]` AND accumulate
            // round `round + 1`'s cubic sums while the folded elements are still in registers.
            let next_pairs = pairs.div_ceil(2);
            let split_rho = SplitEqTableExt::new(&rho_w[round + 2..]);
            let split_tau = SplitEqTableExt::new(&tau_w[round + 2..]);
            let lo_bits = split_rho.lo_bits;
            let mask = split_rho.mask;
            let rho_lo = &split_rho.lo;
            let rho_hi = &split_rho.hi;
            let tau_lo = &split_tau.lo;
            let tau_hi = &split_tau.hi;
            let round_bytes = l_planes * (b_cur[0].capacity() + b_nxt[0].capacity()) * elem
                + split_rho.heap_bytes()
                + split_tau.heap_bytes();
            peak_table_bytes = peak_table_bytes.max(round_bytes);

            let b_ref = &b_cur;
            let fold_and_eval =
                |l: usize, j_lo: usize, dst_sl: &mut [core::mem::MaybeUninit<E>]| -> (E, E, E, E, E) {
                    let src = &b_ref[l];
                    let sl_len = dst_sl.len();
                    let j_hi = j_lo + sl_len.div_ceil(2);
                    let mut p_l0 = E::ZERO;
                    let mut p_l1 = E::ZERO;
                    let mut p_q0 = E::ZERO;
                    let mut p_q1 = E::ZERO;
                    let mut p_d2 = E::ZERO;
                    let mut j = j_lo;
                    while j < j_hi {
                        let hi = j >> lo_bits;
                        let seg_end = j_hi.min((hi + 1) << lo_bits);
                        #[cfg(all(
                            target_arch = "x86_64",
                            not(feature = "no-avx512"),
                            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
                        ))]
                        if use_ifma && seg_end - j >= 8 {
                            // SAFETY: `use_ifma` guarantees `E == Fq4` and `avx512f,avx512ifma`.
                            let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                crate::sc2_avx512::r7_seg_ifma::<crate::fext::Fq4KaraProdAcc>(
                                    cast_slice_to_fq4(src),
                                    active_len,
                                    *cast_ref_to_fq4(&r),
                                    *cast_ref_to_fq4(&one_minus_r),
                                    cast_uninit_slice_to_fq4(dst_sl),
                                    j_lo,
                                    j,
                                    seg_end,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                )
                            };
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            // SAFETY: `E == Fq4`.
                            unsafe {
                                p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                            }
                            j = seg_end;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2_soa && seg_end - j >= 4 {
                            // SAFETY: `use_avx2_soa` guarantees `E == Fq4` and `avx2,bmi2,adx`.
                            let (l0_f, l1_f, q0_f, q1_f, d2_f) = unsafe {
                                crate::sc2_avx2::r7_seg_avx2_soa::<crate::fext::Fq4KaraProdAcc>(
                                    cast_slice_to_fq4(src),
                                    active_len,
                                    *cast_ref_to_fq4(&r),
                                    *cast_ref_to_fq4(&one_minus_r),
                                    cast_uninit_slice_to_fq4(dst_sl),
                                    j_lo,
                                    j,
                                    seg_end,
                                    cast_slice_to_fq4(rho_lo),
                                    cast_slice_to_fq4(tau_lo),
                                    mask,
                                )
                            };
                            let hr = rho_hi[hi];
                            let ht = tau_hi[hi];
                            // SAFETY: `E == Fq4`.
                            unsafe {
                                p_l0 = p_l0.add(hr.mul(fq4_into_ext(l0_f)));
                                p_l1 = p_l1.add(hr.mul(fq4_into_ext(l1_f)));
                                p_q0 = p_q0.add(ht.mul(fq4_into_ext(q0_f)));
                                p_q1 = p_q1.add(ht.mul(fq4_into_ext(q1_f)));
                                p_d2 = p_d2.add(ht.mul(fq4_into_ext(d2_f)));
                            }
                            j = seg_end;
                            continue;
                        }
                        let mut seg_l0 = P::default();
                        let mut seg_l1 = P::default();
                        let mut seg_q0 = P::default();
                        let mut seg_q1 = P::default();
                        let mut seg_d2 = P::default();
                        while j < seg_end {
                            let off = j - j_lo;
                            let p0 = 2 * j;
                            let s0 = 2 * p0;
                            let a0 = src[s0];
                            let b0 = if s0 + 1 < active_len {
                                a0.add(r.mul(src[s0 + 1].sub(a0)))
                            } else {
                                a0.mul(one_minus_r)
                            };
                            dst_sl[2 * off].write(b0);

                            let b1 = if 2 * off + 1 < sl_len {
                                let s1 = s0 + 2;
                                let a1 = src[s1];
                                let v = if s1 + 1 < active_len {
                                    a1.add(r.mul(src[s1 + 1].sub(a1)))
                                } else {
                                    a1.mul(one_minus_r)
                                };
                                dst_sl[2 * off + 1].write(v);
                                v
                            } else {
                                E::ZERO
                            };

                            if !(b0.is_zero() && b1.is_zero()) {
                                let lo_idx = j & mask;
                                let er_l = rho_lo[lo_idx];
                                let et_l = tau_lo[lo_idx];
                                if !b0.is_zero() {
                                    seg_l0.mac(er_l, b0);
                                    seg_q0.mac(et_l, b0.square().sub(b0));
                                }
                                if !b1.is_zero() {
                                    seg_l1.mac(er_l, b1);
                                    seg_q1.mac(et_l, b1.square().sub(b1));
                                }
                                let d = b1.sub(b0);
                                if !d.is_zero() {
                                    seg_d2.mac(et_l, d.square());
                                }
                            }
                            j += 1;
                        }
                        let hr = rho_hi[hi];
                        let ht = tau_hi[hi];
                        p_l0 = p_l0.add(hr.mul(seg_l0.reduce()));
                        p_l1 = p_l1.add(hr.mul(seg_l1.reduce()));
                        p_q0 = p_q0.add(ht.mul(seg_q0.reduce()));
                        p_q1 = p_q1.add(ht.mul(seg_q1.reduce()));
                        p_d2 = p_d2.add(ht.mul(seg_d2.reduce()));
                    }
                    let wl = weights_f[l];
                    let bl = beta_pows[l];
                    (p_l0.mul_f(wl), p_l1.mul_f(wl), bl.mul(p_q0), bl.mul(p_q1), bl.mul(p_d2))
                };

            cur_sums = if pairs == 0 {
                (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO)
            } else if threads <= 1 || l_planes * next_pairs < 1024 {
                let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                for (l, dst_plane) in b_nxt.iter_mut().enumerate() {
                    dst_plane.clear();
                    let r = fold_and_eval(l, 0, &mut dst_plane.spare_capacity_mut()[..pairs]);
                    // SAFETY: `fold_and_eval` writes every index in `0..pairs` exactly once.
                    unsafe {
                        dst_plane.set_len(pairs);
                    }
                    a.0 = a.0.add(r.0);
                    a.1 = a.1.add(r.1);
                    a.2 = a.2.add(r.2);
                    a.3 = a.3.add(r.3);
                    a.4 = a.4.add(r.4);
                }
                a
            } else {
                let sub = threads.div_ceil(l_planes).max(1).min((next_pairs / 256).max(1));
                let pair_chunk = next_pairs.div_ceil(sub);
                let elem_chunk = pair_chunk * 2;
                let mut items: Vec<(usize, usize, &mut [core::mem::MaybeUninit<E>])> = Vec::new();
                for (l, dst_plane) in b_nxt.iter_mut().enumerate() {
                    dst_plane.clear();
                    for (cid, dst_sl) in
                        dst_plane.spare_capacity_mut()[..pairs].chunks_mut(elem_chunk).enumerate()
                    {
                        items.push((l, cid * pair_chunk, dst_sl));
                    }
                }
                let mut a = (E::ZERO, E::ZERO, E::ZERO, E::ZERO, E::ZERO);
                for r in crate::pool::par_map_items(threads, items, |_, (l, j_lo, dst_sl)| {
                    fold_and_eval(l, j_lo, dst_sl)
                }) {
                    a.0 = a.0.add(r.0);
                    a.1 = a.1.add(r.1);
                    a.2 = a.2.add(r.2);
                    a.3 = a.3.add(r.3);
                    a.4 = a.4.add(r.4);
                }
                for dst_plane in b_nxt.iter_mut() {
                    // SAFETY: `chunks_mut` partitioned `0..pairs` and `fold_and_eval` wrote every slot.
                    unsafe {
                        dst_plane.set_len(pairs);
                    }
                }
                a
            };
        } else if pairs > 0 {
            for l in 0..l_planes {
                let a = b_cur[l][0];
                let val = if active_len > 1 {
                    a.add(r.mul(b_cur[l][1].sub(a)))
                } else {
                    a.mul(one_minus_r)
                };
                b_nxt[l].clear();
                b_nxt[l].push(val);
            }
        }

        core::mem::swap(&mut b_cur, &mut b_nxt);
        active_len = pairs;
    }

    if let Some(t0) = t_dense {
        prof_rounds.push(("R7+", t0.elapsed().as_secs_f64() * 1e3));
    }
    if prof {
        let total: f64 = prof_rounds.iter().map(|(_, ms)| *ms).sum();
        let parts: Vec<String> = prof_rounds.iter().map(|(k, ms)| format!("{k}={ms:.2}")).collect();
        eprintln!("SC2_PROF m_w={m_w} num_vars={num_vars} L={l_planes} T={threads} total_ms={total:.2} {}", parts.join(" "));
    }

    let nu_bits = (0..l_planes)
        .map(|l| if active_len > 0 { b_cur[l][0] } else { E::ZERO })
        .collect();
    (round_polys, challenges, nu_bits, peak_table_bytes)
}

/// Prove the fused cubic range-and-Booleanity sum-check over extension field `E`:
/// `sum_{y in {0,1}^{num_vars}} [ eq(rho_w, y) * sum_l w_l * b_l~(y)
///                              + gamma * eq(tau_w, y) * sum_l beta_bit^l * b_l~(y) * (b_l~(y) - 1) ]`.
///
/// `compact_planes` holds `L = weights.len()` compact slices of length `m_w` (virtual zeros for
/// indices `[m_w, 2^{num_vars})`). For binary bit-planes, bit-packs into `u64` words and delegates
/// to the streaming switchover prover `prove_fused_range_cubic_packed_ext`; non-binary inputs
/// execute exact general arithmetic for negative soundness tests.
///
/// Returns `(proof, sigma_rem, nu_bits, peak_table_bytes)`.
#[allow(clippy::too_many_arguments)]
pub fn prove_fused_range_cubic_ext<E: ExtField>(
    compact_planes: &[Vec<u8>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
) -> (CubicSumcheckProofExt<E>, Vec<E>, Vec<E>, usize) {
    let mut sink = UnmaskedSc2Sink { claim: E::ZERO };
    let (round_polys, challenges, nu_bits, peak_table_bytes) =
        prove_fused_range_cubic_ext_with_sink(
            compact_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            &mut sink,
        );
    (
        CubicSumcheckProofExt { claim: sink.claim, round_polys },
        challenges,
        nu_bits,
        peak_table_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn prove_fused_range_cubic_ext_with_sink<E: ExtField, S: Sc2RoundSink<E>>(
    compact_planes: &[Vec<u8>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
    threads: usize,
    sink: &mut S,
) -> (Vec<[E; 3]>, Vec<E>, Vec<E>, usize) {
    let l_planes = weights.len();
    assert!(l_planes >= 1, "weights must be non-empty");
    assert_eq!(compact_planes.len(), l_planes, "compact_planes length must equal weights.len()");
    assert_eq!(rho_w.len(), num_vars, "rho_w length must equal num_vars");
    assert_eq!(tau_w.len(), num_vars, "tau_w length must equal num_vars");
    assert!(m_w <= (1usize << num_vars), "m_w exceeds 2^num_vars");
    for plane in compact_planes {
        assert_eq!(plane.len(), m_w, "each compact plane must have length m_w");
    }

    let all_binary = compact_planes.iter().all(|pl| pl.iter().all(|&b| b <= 1));
    if all_binary {
        let n_words = m_w.div_ceil(64);
        let mut packed = vec![vec![0u64; n_words]; l_planes];
        for (l, pl) in compact_planes.iter().enumerate() {
            for (w_idx, chunk) in pl.chunks(64).enumerate() {
                let mut word = 0u64;
                for (bit, &b) in chunk.iter().enumerate() {
                    word |= (b as u64) << bit;
                }
                packed[l][w_idx] = word;
            }
        }
        return prove_fused_range_cubic_packed_ext_with_sink(
            &packed, m_w, num_vars, weights, rho_w, tau_w, gamma, beta_bit, tr, threads, sink,
        );
    }

    let mut beta_pows = Vec::with_capacity(l_planes);
    let mut bp = E::ONE;
    for _ in 0..l_planes {
        beta_pows.push(bp);
        bp = bp.mul(beta_bit);
    }

    if num_vars == 0 {
        let mut lin = E::ZERO;
        let mut bool_sum = E::ZERO;
        let mut nu_bits = Vec::with_capacity(l_planes);
        for l in 0..l_planes {
            let b = if m_w > 0 { compact_planes[l][0] as u64 } else { 0 };
            let bf = E::from_base(F(b));
            nu_bits.push(bf);
            lin = lin.add(bf.mul_f(F::from_u64(weights[l])));
            if b > 1 {
                let bb = F(b).mul(F(b - 1));
                bool_sum = bool_sum.add(beta_pows[l].mul_f(bb));
            }
        }
        let claim = lin.add(gamma.mul(bool_sum));
        sink.on_zero_vars(tr, l_planes, claim);
        return (Vec::new(), Vec::new(), nu_bits, 0);
    }

    let threads = threads.max(1);
    let elem = core::mem::size_of::<E>();
    let mut peak_table_bytes = 0usize;

    let active_pairs0 = m_w.div_ceil(2);
    let split_rho0 = SplitEqTableExt::new(&rho_w[1..]);
    let split_tau0 = SplitEqTableExt::new(&tau_w[1..]);
    peak_table_bytes = peak_table_bytes.max(split_rho0.heap_bytes() + split_tau0.heap_bytes());

    let round0_range = |lo: usize, hi: usize| -> ([E; 4], [E; 4]) {
        let mut lin_acc = [E::ZERO; 4];
        let mut bool_acc = [E::ZERO; 4];
        for j in lo..hi {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let er = split_rho0.eval(j);
            let et = split_tau0.eval(j);

            let mut rem0: i128 = 0;
            let mut rem1: i128 = 0;
            let mut bsum = [E::ZERO; 4];
            for l in 0..l_planes {
                let b0 = compact_planes[l][i0] as i64;
                let b1 = if i1 < m_w { compact_planes[l][i1] as i64 } else { 0 };
                let wl = weights[l] as i128;
                rem0 += wl * (b0 as i128);
                rem1 += wl * (b1 as i128);
                let bvals = [b0, b1, 2 * b1 - b0, 3 * b1 - 2 * b0];
                for t in 0..4 {
                    let bv = bvals[t];
                    let q = (bv as i128) * ((bv - 1) as i128);
                    if q != 0 {
                        bsum[t] = bsum[t].add(beta_pows[l].mul_f(signed_i128_to_f(q)));
                    }
                }
            }
            for t in 0..4 {
                if !bsum[t].is_zero() {
                    bool_acc[t] = bool_acc[t].add(et.mul(bsum[t]));
                }
            }

            let rems = [rem0, rem1, 2 * rem1 - rem0, 3 * rem1 - 2 * rem0];
            for t in 0..4 {
                if rems[t] != 0 {
                    lin_acc[t] = lin_acc[t].add(er.mul_f(signed_i128_to_f(rems[t])));
                }
            }
        }
        (lin_acc, bool_acc)
    };

    let (lin0, bool0) = {
        let workers = threads.min((active_pairs0 / 1024).max(1));
        if workers <= 1 || active_pairs0 < 2048 {
            round0_range(0, active_pairs0)
        } else {
            let mut lin_tot = [E::ZERO; 4];
            let mut bool_tot = [E::ZERO; 4];
            for (lt, bt) in crate::pool::par_map_range(workers, active_pairs0, round0_range) {
                for t in 0..4 {
                    lin_tot[t] = lin_tot[t].add(lt[t]);
                    bool_tot[t] = bool_tot[t].add(bt[t]);
                }
            }
            (lin_tot, bool_tot)
        }
    };
    drop(split_rho0);
    drop(split_tau0);

    let alpha_rho0 = eq1_four_nodes(rho_w[0], E::ONE);
    let alpha_tau0 = eq1_four_nodes(tau_w[0], gamma);
    let mut poly0 = [E::ZERO; 4];
    for t in 0..4 {
        poly0[t] = alpha_rho0[t].mul(lin0[t]).add(alpha_tau0[t].mul(bool0[t]));
    }
    let (emitted_poly0, r0) = sink.on_round0(tr, num_vars, l_planes, poly0);

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    round_polys.push(emitted_poly0);
    challenges.push(r0);

    // Update scalar prefix multipliers `c_rho = eq_1(rho_0, r_0)` and `c_tau = eq_1(tau_0, r_0)`.
    let eq1 = |a: E, b: E| E::ONE.sub(a).mul(E::ONE.sub(b)).add(a.mul(b));
    let mut c_rho = eq1(rho_w[0], r0);
    let mut c_tau = eq1(tau_w[0], r0);

    // Fold compact `u8` bit-planes into active-length `b_cur[0..L]` of length `active_pairs0`.
    let one_minus_r0 = E::ONE.sub(r0);
    let mut b_cur: Vec<Vec<E>> = (0..l_planes).map(|_| vec![E::ZERO; active_pairs0]).collect();
    if active_pairs0 > 0 {
        let workers = threads.min((active_pairs0 / PAR_THRESHOLD).max(1));
        for l in 0..l_planes {
            let src = &compact_planes[l];
            let dst = &mut b_cur[l];
            if workers <= 1 {
                for j in 0..active_pairs0 {
                    let b0 = src[2 * j];
                    let b1 = if 2 * j + 1 < m_w { src[2 * j + 1] } else { 0 };
                    dst[j] = if b0 <= 1 && b1 <= 1 {
                        match (b0, b1) {
                            (0, 0) => E::ZERO,
                            (1, 1) => E::ONE,
                            (0, 1) => r0,
                            _ => one_minus_r0,
                        }
                    } else {
                        let a = E::from_base(F(b0 as u64));
                        let b = E::from_base(F(b1 as u64));
                        a.add(r0.mul(b.sub(a)))
                    };
                }
            } else {
                let chunk = crate::pool::split_len(active_pairs0, workers);
                crate::pool::par_chunks_mut(workers, dst, chunk, |w, dst_slice| {
                    let lo = w * chunk;
                    for (off, out) in dst_slice.iter_mut().enumerate() {
                        let j = lo + off;
                        let b0 = src[2 * j];
                        let b1 = if 2 * j + 1 < m_w { src[2 * j + 1] } else { 0 };
                        *out = if b0 <= 1 && b1 <= 1 {
                            match (b0, b1) {
                                (0, 0) => E::ZERO,
                                (1, 1) => E::ONE,
                                (0, 1) => r0,
                                _ => one_minus_r0,
                            }
                        } else {
                            let a = E::from_base(F(b0 as u64));
                            let b = E::from_base(F(b1 as u64));
                            a.add(r0.mul(b.sub(a)))
                        };
                    }
                });
            }
        }
    }

    if num_vars == 1 {
        let nu_bits = (0..l_planes)
            .map(|l| if active_pairs0 > 0 { b_cur[l][0] } else { E::ZERO })
            .collect();
        peak_table_bytes = peak_table_bytes.max(l_planes * active_pairs0 * elem);
        return (round_polys, challenges, nu_bits, peak_table_bytes);
    }

    // Pre-allocate ping-pong partner buffers of length `(active_pairs0 + 1) / 2` once.
    let nxt_cap = active_pairs0.div_ceil(2);
    let mut b_nxt: Vec<Vec<E>> = (0..l_planes).map(|_| vec![E::ZERO; nxt_cap]).collect();
    let weights_f: Vec<F> = weights.iter().map(|&w| F::from_u64(w)).collect();

    let mut active_len = active_pairs0;
    for round in 1..num_vars {
        let pairs = active_len.div_ceil(2);
        let split_rho = SplitEqTableExt::new(&rho_w[round + 1..]);
        let split_tau = SplitEqTableExt::new(&tau_w[round + 1..]);
        let round_bytes = l_planes * (b_cur[0].capacity() + b_nxt[0].capacity()) * elem
            + split_rho.heap_bytes()
            + split_tau.heap_bytes();
        peak_table_bytes = peak_table_bytes.max(round_bytes);

        let b_ref = &b_cur;
        let w_ref = &weights_f;
        let bp_ref = &beta_pows;
        let sr_ref = &split_rho;
        let st_ref = &split_tau;

        let eval_pairs = |lo: usize, hi: usize| -> ([E; 4], [E; 4]) {
            let mut lin_acc = [E::ZERO; 4];
            let mut bool_acc = [E::ZERO; 4];
            for j in lo..hi {
                let i0 = 2 * j;
                let i1 = i0 + 1;
                let er = sr_ref.eval(j);
                let et = st_ref.eval(j);

                let mut lsum = [E::ZERO; 4];
                let mut bsum = [E::ZERO; 4];
                for l in 0..l_planes {
                    let b0 = b_ref[l][i0];
                    let b1 = if i1 < active_len { b_ref[l][i1] } else { E::ZERO };
                    if b0.is_zero() && b1.is_zero() {
                        continue;
                    }
                    let diff = b1.sub(b0);
                    let b2 = b1.add(diff);
                    let b3 = b2.add(diff);
                    let vals = [b0, b1, b2, b3];
                    let wl = w_ref[l];
                    let bl = bp_ref[l];
                    for t in 0..4 {
                        let vt = vals[t];
                        lsum[t] = lsum[t].add(vt.mul_f(wl));
                        let quad = vt.mul(vt.sub(E::ONE));
                        bsum[t] = bsum[t].add(bl.mul(quad));
                    }
                }
                for t in 0..4 {
                    lin_acc[t] = lin_acc[t].add(er.mul(lsum[t]));
                    bool_acc[t] = bool_acc[t].add(et.mul(bsum[t]));
                }
            }
            (lin_acc, bool_acc)
        };

        let (lin_r, bool_r) = {
            let workers = threads.min((pairs / 512).max(1));
            if workers <= 1 || pairs < 1024 {
                eval_pairs(0, pairs)
            } else {
                let mut lin_tot = [E::ZERO; 4];
                let mut bool_tot = [E::ZERO; 4];
                for (lt, bt) in crate::pool::par_map_range(workers, pairs, eval_pairs) {
                    for t in 0..4 {
                        lin_tot[t] = lin_tot[t].add(lt[t]);
                        bool_tot[t] = bool_tot[t].add(bt[t]);
                    }
                }
                (lin_tot, bool_tot)
            }
        };

        let alpha_rho = eq1_four_nodes(rho_w[round], c_rho);
        let alpha_tau = eq1_four_nodes(tau_w[round], gamma.mul(c_tau));
        let mut poly = [E::ZERO; 4];
        for t in 0..4 {
            poly[t] = alpha_rho[t].mul(lin_r[t]).add(alpha_tau[t].mul(bool_r[t]));
        }

        let (emitted_poly, r) = sink.on_round(tr, round, poly);
        round_polys.push(emitted_poly);
        challenges.push(r);

        c_rho = c_rho.mul(eq1(rho_w[round], r));
        c_tau = c_tau.mul(eq1(tau_w[round], r));

        // Fold each active bit-plane into ping-pong buffer `b_nxt[l][..pairs]`.
        let one_minus_r = E::ONE.sub(r);
        for l in 0..l_planes {
            let src = &b_cur[l];
            let dst = &mut b_nxt[l][..pairs];
            let workers = threads.min((pairs / PAR_THRESHOLD).max(1));
            if workers <= 1 {
                for j in 0..pairs {
                    let a = src[2 * j];
                    if 2 * j + 1 < active_len {
                        let b = src[2 * j + 1];
                        dst[j] = a.add(r.mul(b.sub(a)));
                    } else {
                        dst[j] = a.mul(one_minus_r);
                    }
                }
            } else {
                let chunk = crate::pool::split_len(pairs, workers);
                crate::pool::par_chunks_mut(workers, dst, chunk, |w, dst_slice| {
                    let lo = w * chunk;
                    for (off, out) in dst_slice.iter_mut().enumerate() {
                        let j = lo + off;
                        let a = src[2 * j];
                        if 2 * j + 1 < active_len {
                            let b = src[2 * j + 1];
                            *out = a.add(r.mul(b.sub(a)));
                        } else {
                            *out = a.mul(one_minus_r);
                        }
                    }
                });
            }
        }
        core::mem::swap(&mut b_cur, &mut b_nxt);
        active_len = pairs;
    }

    let nu_bits = (0..l_planes)
        .map(|l| if active_len > 0 { b_cur[l][0] } else { E::ZERO })
        .collect();
    (round_polys, challenges, nu_bits, peak_table_bytes)
}

/// Verify the fused cubic range-and-Booleanity sum-check over extension field `E` against
/// prover-supplied evaluations `nu_bits[0..weights.len()]`.
///
/// Checks round count, limb canonicality, per-round `g(0) + g(1) == running_sum`, and the exact
/// final cubic oracle equation at `sigma_rem`. Returns `Some((proof.claim, sigma_rem))` on success.
#[allow(clippy::too_many_arguments)]
pub fn verify_fused_range_cubic_ext<E: ExtField>(
    proof: &CubicSumcheckProofExt<E>,
    nu_bits: &[E],
    num_vars: usize,
    weights: &[u64],
    rho_w: &[E],
    tau_w: &[E],
    gamma: E,
    beta_bit: E,
    tr: &mut Transcript,
) -> Option<(E, Vec<E>)> {
    let l_planes = weights.len();
    if l_planes == 0
        || nu_bits.len() != l_planes
        || proof.round_polys.len() != num_vars
        || rho_w.len() != num_vars
        || tau_w.len() != num_vars
        || !proof.claim.is_canonical()
    {
        return None;
    }
    if !nu_bits.iter().all(|x| x.is_canonical()) {
        return None;
    }
    for poly in &proof.round_polys {
        if !poly.iter().all(|x| x.is_canonical()) {
            return None;
        }
    }

    absorb_cubic_range_header(tr, num_vars, l_planes, proof.claim);

    let mut running = proof.claim;
    let mut sigma_rem = Vec::with_capacity(num_vars);
    for poly in &proof.round_polys {
        let full = [poly[0], running.sub(poly[0]), poly[1], poly[2]];
        tr.absorb_cubic_round_poly_ext(&full);
        let r = tr.challenge_ext::<E>(SC2_ROUND_LABEL);
        running = eval_deg3_ext(&full, r);
        sigma_rem.push(r);
    }

    // Check final cubic oracle identity at `sigma_rem`:
    // eq(rho_w, sigma_rem) * sum_l w_l * nu_l + gamma * eq(tau_w, sigma_rem) * sum_l beta^l * nu_l * (nu_l - 1).
    let eq_rho = eq_eval_ext(rho_w, &sigma_rem);
    let eq_tau = eq_eval_ext(tau_w, &sigma_rem);
    let mut lin_sum = E::ZERO;
    let mut bool_sum = E::ZERO;
    let mut bp = E::ONE;
    for l in 0..l_planes {
        let nu = nu_bits[l];
        lin_sum = lin_sum.add(nu.mul_f(F::from_u64(weights[l])));
        bool_sum = bool_sum.add(bp.mul(nu.mul(nu.sub(E::ONE))));
        bp = bp.mul(beta_bit);
    }
    let expected_final = eq_rho.mul(lin_sum).add(gamma.mul(eq_tau).mul(bool_sum));
    if running == expected_final {
        Some((proof.claim, sigma_rem))
    } else {
        None
    }
}

// ============================================================================
// Zero-knowledge exact-norm cubic sum-check (SC_norm) & 3-scalar Schnorr
// ============================================================================

/// Number of binary slack bits `x_0..x_55` packed in the final ring element of an exact-norm witness.
///
/// The remaining 8 slots `x_56..x_63` of that ring element are placed inside the squared-norm
/// selector `I_sq` (and set to `0` by the honest prover) so no norm can be hidden outside `I_sq`.
pub const NORM_SLACK_BITS: usize = 56;

const _: () = assert!(NORM_SLACK_BITS < D && D == 64);

/// Maximum `beta` whose squared bound `beta^2` fits strictly below `P = 2^64 - 2^32 - 31`.
pub const MAX_EXACT_NORM_BETA: u64 = u32::MAX as u64;

const _: () = assert!((MAX_EXACT_NORM_BETA as u128) * (MAX_EXACT_NORM_BETA as u128) < P as u128);

/// Rejection-sample a uniform canonical element of `F_q` from a `ZkRng` (zero modular bias).
#[inline]
fn sample_f_from_rng(rng: &mut impl ZkRng) -> F {
    loop {
        let w = rng.next_u64();
        if w < P {
            return F(w);
        }
    }
}

/// Rejection-sample a uniform canonical element of `F_{q^4}` from a `ZkRng` (zero modular bias).
#[inline]
pub fn sample_fq4_from_rng(rng: &mut impl ZkRng) -> Fq4 {
    Fq4::from_base_coeffs(
        sample_f_from_rng(rng),
        sample_f_from_rng(rng),
        sample_f_from_rng(rng),
        sample_f_from_rng(rng),
    )
}

#[inline]
fn signed_i64_to_f(x: i64) -> F {
    if x >= 0 {
        F::from_u64(x as u64)
    } else {
        F::from_u64(x.unsigned_abs()).neg()
    }
}

/// Minimum hypercube dimension `ell_norm = ceil(log2(64 * num_ring_elems))` covering a witness
/// of `num_ring_elems >= 1` ring elements.
#[inline]
pub fn exact_norm_num_vars(num_ring_elems: usize) -> usize {
    assert!(num_ring_elems >= 1, "exact-norm witness must have at least 1 ring element");
    let entries = num_ring_elems
        .checked_mul(D)
        .expect("witness entry count overflow");
    entries.next_power_of_two().trailing_zeros() as usize
}

/// Build the 64-entry binary slack ring element `x_slack` for a body witness with squared norm
/// `body_l2_sq = ||Y_body||_2^2` and public Euclidean norm bound `beta`.
///
/// Sets `x_0..x_55` to the binary expansion of `beta^2 - body_l2_sq` and `x_56..x_63 = 0`.
/// Returns `None` if `beta^2 >= P`, `body_l2_sq > beta^2`, or `beta^2 - body_l2_sq >= 2^56`.
pub fn build_norm_slack_from_l2_sq(body_l2_sq: u128, beta: u64) -> Option<[i16; D]> {
    let beta_sq = (beta as u128) * (beta as u128);
    if beta_sq >= P as u128 || body_l2_sq > beta_sq {
        return None;
    }
    let slack = beta_sq - body_l2_sq;
    if slack >= (1u128 << NORM_SLACK_BITS) {
        return None;
    }
    let mut ring = [0i16; D];
    for k in 0..NORM_SLACK_BITS {
        ring[k] = ((slack >> k) & 1) as i16;
    }
    Some(ring)
}

/// Build the binary slack ring element for an `i16` witness body `Y_body` and public bound `beta`.
pub fn build_norm_slack_ring_i16(body: &[[i16; D]], beta: u64) -> Option<[i16; D]> {
    let mut body_sq = 0u128;
    for poly in body {
        for &v in poly {
            let a = v.unsigned_abs() as u128;
            body_sq = body_sq.checked_add(a * a)?;
        }
    }
    build_norm_slack_from_l2_sq(body_sq, beta)
}

/// Build the binary slack ring element for an `i32` witness body `Y_body` and public bound `beta`.
pub fn build_norm_slack_ring_i32(body: &[[i32; D]], beta: u64) -> Option<[i32; D]> {
    let mut body_sq = 0u128;
    for poly in body {
        for &v in poly {
            let a = v.unsigned_abs() as u128;
            body_sq = body_sq.checked_add(a * a)?;
        }
    }
    let small = build_norm_slack_from_l2_sq(body_sq, beta)?;
    let mut out = [0i32; D];
    for k in 0..D {
        out[k] = small[k] as i32;
    }
    Some(out)
}

/// Append the LNP22 binary slack ring element `x_slack` to an `i16` witness body `Y_body`,
/// returning `Y = (Y_body || x_slack)` satisfying `||Y||_2 <= beta` and exact slack equality.
pub fn append_norm_slack_i16(body: &[[i16; D]], beta: u64) -> Option<Vec<[i16; D]>> {
    let slack = build_norm_slack_ring_i16(body, beta)?;
    let mut out = Vec::with_capacity(body.len() + 1);
    out.extend_from_slice(body);
    out.push(slack);
    Some(out)
}

/// Append the LNP22 binary slack ring element `x_slack` to an `i32` witness body `Y_body`,
/// returning `Y = (Y_body || x_slack)` satisfying `||Y||_2 <= beta` and exact slack equality.
pub fn append_norm_slack_i32(body: &[[i32; D]], beta: u64) -> Option<Vec<[i32; D]>> {
    let slack = build_norm_slack_ring_i32(body, beta)?;
    let mut out = Vec::with_capacity(body.len() + 1);
    out.extend_from_slice(body);
    out.push(slack);
    Some(out)
}

/// Evaluate `sum_{idx = 0}^{count - 1} eq(idx, r)` over `F_{q^4}` in `O(r.len())` operations.
fn prefix_sum_eq_fq4(count: usize, r: &[Fq4]) -> Fq4 {
    let d = r.len();
    if count == 0 {
        return Fq4::ZERO;
    }
    if d < usize::BITS as usize && count == (1usize << d) {
        return Fq4::ONE;
    }
    debug_assert!(d >= usize::BITS as usize || count < (1usize << d));
    let mut acc = Fq4::ZERO;
    let mut pref = Fq4::ONE;
    for b in (0..d).rev() {
        let rb = r[b];
        let one_minus_rb = Fq4::ONE.sub(rb);
        if ((count >> b) & 1) == 1 {
            acc = acc.add(pref.mul(one_minus_rb));
            pref = pref.mul(rb);
        } else {
            pref = pref.mul(one_minus_rb);
        }
    }
    acc
}

/// Evaluate the three public multilinear selector polynomials `(I_sq(sigma), W_pow(sigma), I_bool(sigma))`
/// of the exact-norm sum-check at `sigma in F_{q^4}^{num_vars}` in `O(num_vars)` field operations.
///
/// For `Y = (Y_body || x_slack)` of `num_ring_elems >= 1` ring elements (`64 * num_ring_elems <= 2^num_vars`):
/// - `I_sq` is `1` on body entries `0 .. 64*(num_ring_elems - 1)` and on `x_56..x_63` (`0` elsewhere);
/// - `W_pow` is `2^k` on `x_0..x_55` (`0` elsewhere);
/// - `I_bool` is `1` on `x_0..x_55` (`0` elsewhere).
pub fn eval_norm_selectors_fq4(
    num_ring_elems: usize,
    num_vars: usize,
    sigma: &[Fq4],
) -> (Fq4, Fq4, Fq4) {
    assert!(num_ring_elems >= 1, "num_ring_elems must be >= 1");
    assert!(
        num_vars >= 6 && num_vars < usize::BITS as usize,
        "num_vars must lie in [6, usize::BITS)"
    );
    assert_eq!(sigma.len(), num_vars, "sigma length must equal num_vars");
    assert!(
        num_ring_elems.checked_mul(D).is_some_and(|n| n <= (1usize << num_vars)),
        "64 * num_ring_elems exceeds 2^num_vars"
    );

    let sigma_lo = &sigma[..6];
    let sigma_hi = &sigma[6..];
    let slack_col = num_ring_elems - 1;

    // Upper-variable selector for body ring indices 0..slack_col and for the single slack ring index.
    let body_eq = prefix_sum_eq_fq4(slack_col, sigma_hi);
    let mut e_slack = Fq4::ONE;
    for (b, &r) in sigma_hi.iter().enumerate() {
        let factor = if ((slack_col >> b) & 1) == 1 {
            r
        } else {
            Fq4::ONE.sub(r)
        };
        e_slack = e_slack.mul(factor);
    }

    // Within the 64-entry slack block:
    //   k in 56..64  <=>  bits (3, 4, 5) == (1, 1, 1)  =>  sum eq_6 = s_3 * s_4 * s_5.
    let top8 = sigma_lo[3].mul(sigma_lo[4]).mul(sigma_lo[5]);
    let lo56 = Fq4::ONE.sub(top8);

    let i_sq = body_eq.add(e_slack.mul(top8));
    let i_bool = e_slack.mul(lo56);

    // sum_{k=0}^{55} 2^k eq_6(k, s_lo)
    //   = prod_{b=0..2} ((1 - s_b) + 2^(2^b) s_b) * (prod_{b=3..5} ((1 - s_b) + 2^(2^b) s_b) - 2^56 * s_3 s_4 s_5).
    let pow_factor = |r: Fq4, w: u64| Fq4::ONE.sub(r).add(r.mul_f(F(w)));
    let p012 = pow_factor(sigma_lo[0], 1u64 << 1)
        .mul(pow_factor(sigma_lo[1], 1u64 << 2))
        .mul(pow_factor(sigma_lo[2], 1u64 << 4));
    let p345 = pow_factor(sigma_lo[3], 1u64 << 8)
        .mul(pow_factor(sigma_lo[4], 1u64 << 16))
        .mul(pow_factor(sigma_lo[5], 1u64 << 32));
    let w_pow = e_slack
        .mul(p012)
        .mul(p345.sub(top8.mul_f(F(1u64 << NORM_SLACK_BITS))));

    (i_sq, w_pow, i_bool)
}

/// Evaluate the multilinear extension `Y~(point)` of an `i16` ring-vector witness (implicitly
/// zero-padded to `2^num_vars`) over `F_{q^4}`.
pub fn mle_eval_i16_rings_fq4(y: &[[i16; D]], num_vars: usize, point: &[Fq4]) -> Fq4 {
    assert_eq!(point.len(), num_vars, "point length must equal num_vars");
    assert!(
        y.len().checked_mul(D).is_some_and(|n| n <= (1usize << num_vars)),
        "witness length exceeds 2^num_vars"
    );
    if y.is_empty() {
        return Fq4::ZERO;
    }
    let eq_lo = eq_table_ext(&point[..6]);
    let eq_hi = eq_table_ext(&point[6..]);
    let mut acc = Fq4::ZERO;
    for (col, poly) in y.iter().enumerate() {
        let mut inner = Fq4::ZERO;
        for k in 0..D {
            inner = inner.add(eq_lo[k].mul_f(signed_i64_to_f(poly[k] as i64)));
        }
        acc = acc.add(eq_hi[col].mul(inner));
    }
    acc
}

/// Evaluate the multilinear extension `Y~(point)` of an `i32` ring-vector witness (implicitly
/// zero-padded to `2^num_vars`) over `F_{q^4}`.
pub fn mle_eval_i32_rings_fq4(y: &[[i32; D]], num_vars: usize, point: &[Fq4]) -> Fq4 {
    assert_eq!(point.len(), num_vars, "point length must equal num_vars");
    assert!(
        y.len().checked_mul(D).is_some_and(|n| n <= (1usize << num_vars)),
        "witness length exceeds 2^num_vars"
    );
    if y.is_empty() {
        return Fq4::ZERO;
    }
    let eq_lo = eq_table_ext(&point[..6]);
    let eq_hi = eq_table_ext(&point[6..]);
    let mut acc = Fq4::ZERO;
    for (col, poly) in y.iter().enumerate() {
        let mut inner = Fq4::ZERO;
        for k in 0..D {
            inner = inner.add(eq_lo[k].mul_f(signed_i64_to_f(poly[k] as i64)));
        }
        acc = acc.add(eq_hi[col].mul(inner));
    }
    acc
}

/// Libra univariate-sum quadratic masking polynomial over `F_{q^4}`:
///
/// `g(x_0, ..., x_{ell-1}) = c0 + sum_{i=0}^{ell-1} (c_{i,1} x_i + c_{i,2} x_i^2)`.
///
/// Contains `1 + 2 * ell` independent `F_{q^4}` scalars, supports `O(1)` per-round partial-sum
/// evaluation during masked `SC1`, and exposes `eval_weights(point)` for linear commitment
/// opening checks inside root `ct_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniSumMask4 {
    /// Constant term `c0`.
    pub c0: Fq4,
    /// Per-variable quadratic coefficients `[c_{i,1}, c_{i,2}]` for `i = 0..ell`.
    pub coeffs: Vec<[Fq4; 2]>,
}

impl UniSumMask4 {
    /// Sample a fresh uniform quadratic univariate-sum mask for `num_vars` variables from `rng`.
    pub fn sample_uniform(rng: &mut impl ZkRng, num_vars: usize) -> Self {
        let c0 = sample_fq4_from_rng(rng);
        let mut coeffs = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            coeffs.push([sample_fq4_from_rng(rng), sample_fq4_from_rng(rng)]);
        }
        Self { c0, coeffs }
    }

    /// Number of hypercube variables `ell`.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.coeffs.len()
    }

    /// Total number of `F_{q^4}` scalars (`1 + 2 * ell`).
    #[inline]
    pub fn num_scalars(&self) -> usize {
        1 + 2 * self.coeffs.len()
    }

    /// Check that every backing `F_q` limb lies strictly below `P`.
    pub fn is_canonical(&self) -> bool {
        self.c0.is_canonical()
            && self
                .coeffs
                .iter()
                .all(|c| c[0].is_canonical() && c[1].is_canonical())
    }

    /// Flatten into the `1 + 2 * ell` canonical `F_{q^4}` scalars `[c0, c_{0,1}, c_{0,2}, ...]`.
    pub fn to_scalars(&self) -> Vec<Fq4> {
        let mut out = Vec::with_capacity(self.num_scalars());
        out.push(self.c0);
        for c in &self.coeffs {
            out.extend_from_slice(c);
        }
        out
    }

    /// Reconstruct from `1 + 2 * ell` scalars in the exact order produced by [`Self::to_scalars`].
    pub fn from_scalars(scalars: &[Fq4]) -> Option<Self> {
        if scalars.is_empty() || !(scalars.len() - 1).is_multiple_of(2) {
            return None;
        }
        let c0 = scalars[0];
        let num_vars = (scalars.len() - 1) / 2;
        let mut coeffs = Vec::with_capacity(num_vars);
        for i in 0..num_vars {
            let base = 1 + 2 * i;
            coeffs.push([scalars[base], scalars[base + 1]]);
        }
        Some(Self { c0, coeffs })
    }

    /// Hypercube sum `G = sum_{x in {0,1}^ell} g(x) = 2^ell * c0 + 2^(ell - 1) * sum_{i,m} c_{i,m}`.
    pub fn total_sum(&self) -> Fq4 {
        let ell = self.coeffs.len();
        if ell == 0 {
            return self.c0;
        }
        let scale_c0 = F(2).pow(ell as u64);
        let scale_c = F(2).pow((ell - 1) as u64);
        let mut sum_c = Fq4::ZERO;
        for c in &self.coeffs {
            sum_c = sum_c.add(c[0]).add(c[1]);
        }
        self.c0.mul_f(scale_c0).add(sum_c.mul_f(scale_c))
    }

    /// Evaluate `g(point) = c0 + sum_i (c_{i,1} r_i + c_{i,2} r_i^2)`.
    pub fn eval(&self, point: &[Fq4]) -> Fq4 {
        assert_eq!(point.len(), self.coeffs.len(), "point length must equal num_vars");
        let mut acc = self.c0;
        for (c, &r) in self.coeffs.iter().zip(point.iter()) {
            let r2 = r.square();
            acc = acc.add(c[0].mul(r)).add(c[1].mul(r2));
        }
        acc
    }

    /// Public linear weights `[1, r_0, r_0^2, ..., r_{ell-1}, r_{ell-1}^2]` whose inner product
    /// with [`Self::to_scalars`] equals `self.eval(point)`.
    pub fn eval_weights(point: &[Fq4]) -> Vec<Fq4> {
        let mut out = Vec::with_capacity(1 + 2 * point.len());
        out.push(Fq4::ONE);
        for &r in point {
            out.push(r);
            out.push(r.square());
        }
        out
    }

    /// Stateful round-by-round partial-sum evaluator returning `[g_i(0), g_i(1), g_i(2)]`
    /// in `O(1)` per round.
    fn round_evals(&self, round: usize, prefix_eval: Fq4, suffix_sum: Fq4) -> [Fq4; 3] {
        let ell = self.coeffs.len();
        debug_assert!(round < ell);
        let scale_cur = F(2).pow((ell - 1 - round) as u64);
        let tail = if round + 1 < ell {
            suffix_sum.mul_f(F(2).pow((ell - 2 - round) as u64))
        } else {
            Fq4::ZERO
        };
        let base = prefix_eval.mul_f(scale_cur).add(tail);
        let [c1, c2] = self.coeffs[round];

        let p1 = c1.add(c2);
        let p2 = c1.mul_f(F(2)).add(c2.mul_f(F(4)));

        [
            base,
            base.add(p1.mul_f(scale_cur)),
            base.add(p2.mul_f(scale_cur)),
        ]
    }
}

/// Wire transcript of the Libra-masked degree-2 edit sum-check `SC1` over `F_{q^4}`.
///
/// Omits `sc1.claim` (reconstructed deterministically by both parties from `(w, desc, rho_w)` and
/// optional masked `SC2` claim) and hides the final evaluations `(v~(sigma_v), g_sc1(sigma_v))`,
/// which are discharged linearly in the root relation `ct_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc1Proof4 {
    /// Hypercube sum `G_1 = sum_{x in {0,1}^{ell_v}} g_sc1(x)` of the quadratic mask.
    pub mask_sum: Fq4,
    /// Degree-2 round polynomials `[h_i(0), h_i(2)]` for `i = 0..ell_v` (`h_i(1) = running - h_i(0)`).
    pub round_polys: Vec<[Fq4; 2]>,
}

/// Prover-side outputs of masked `SC1` over `F_{q^4}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc1ProverOutput {
    pub proof: MaskedSc1Proof4,
    /// Nonzero mask-blending challenge `rho_sc1 in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_v in F_{q^4}^{ell_v}`.
    pub sigma: Vec<Fq4>,
    /// Final running evaluation `e_final1` after folding all `ell_v` rounds.
    pub e_final: Fq4,
    /// Public edit-transpose evaluation `Q_T(rho_w, sigma_v)`.
    pub q_t_eval: Fq4,
    /// Secret input image evaluation `v~(sigma_v)`.
    pub v_eval: Fq4,
    /// Secret mask evaluation `g_sc1(sigma_v)`.
    pub mask_eval: Fq4,
    /// Peak working-table memory in bytes.
    pub peak_table_bytes: usize,
}

/// Verifier-side final claim emitted by [`verify_masked_sc1_ext`], requiring the root relation
/// `ct_rows` to enforce:
/// `Q_T(rho_w, sigma_v) * ct(y_v(w_hat_v)) + 1_{D > 1} * 2^{-ell_v} * delta_link + rho * g_sc1(sigma_v) == e_final`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc1VerifierClaim {
    /// Nonzero mask-blending challenge `rho_sc1 in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_v in F_{q^4}^{ell_v}`.
    pub sigma: Vec<Fq4>,
    /// Final running evaluation `e_final1` to discharge via root `ct_rows`.
    pub e_final: Fq4,
}

/// Prove Libra-masked degree-2 `SC1` over `F_{q^4}` for any canonical edit `desc`, hiding the
/// claim (`sc1.claim` omitted from the wire) and final witness/mask evaluations.
///
/// Sums `Q_T(rho_w, x) * v~(x) + 2^{-num_vars} * delta_link + rho_sc1 * g_sc1(x)` over
/// `{0, 1}^{num_vars}` where `delta_link == Fq4::ZERO` when `desc.divisor() == 1`.
/// Reuses the exact streaming sparse/ping-pong `SC1` kernels of [`prove_edit_sc1_single_ext`].
#[allow(clippy::too_many_arguments)]
pub fn prove_masked_sc1_ext(
    desc: &EditDesc,
    rho_w: &[Fq4],
    g_bytes: &[u8],
    num_vars: usize,
    mask: &UniSumMask4,
    delta_link: Fq4,
    tr: &mut Transcript,
    threads: usize,
) -> MaskedSc1ProverOutput {
    prove_masked_sc1_ext_w(desc, &[], rho_w, g_bytes, num_vars, mask, delta_link, tr, threads)
}

/// [`prove_masked_sc1_ext`] for statements whose `T` depends on the public output `w_pub`
/// (tone curves); every other edit ignores `w_pub`.
#[allow(clippy::too_many_arguments)]
pub fn prove_masked_sc1_ext_w(
    desc: &EditDesc,
    w_pub: &[u8],
    rho_w: &[Fq4],
    g_bytes: &[u8],
    num_vars: usize,
    mask: &UniSumMask4,
    delta_link: Fq4,
    tr: &mut Transcript,
    threads: usize,
) -> MaskedSc1ProverOutput {
    assert_eq!(mask.num_vars(), num_vars, "UniSumMask4 num_vars must equal ell_v");
    assert!(mask.is_canonical(), "UniSumMask4 contains non-canonical limbs");
    assert!(delta_link.is_canonical(), "delta_link contains non-canonical limbs");

    let mut sink = MaskedSc1Sink::new(mask, delta_link);
    let (round_polys, sigma, (q_t_eval, v_eval), peak_table_bytes) =
        prove_edit_sc1_single_ext_with_sink(
            desc, w_pub, rho_w, g_bytes, num_vars, tr, threads, &mut sink,
        );
    let mask_eval = sink.mask_prefix;

    debug_assert_eq!(
        q_t_eval
            .mul(v_eval)
            .add(delta_link.mul_f(TWO_INV.pow(num_vars as u64)))
            .add(sink.rho.mul(mask_eval)),
        sink.e_final,
        "masked SC1 final identity mismatch"
    );

    MaskedSc1ProverOutput {
        proof: MaskedSc1Proof4 { mask_sum: sink.mask_sum, round_polys },
        rho: sink.rho,
        sigma,
        e_final: sink.e_final,
        q_t_eval,
        v_eval,
        mask_eval,
        peak_table_bytes,
    }
}

/// Verify Libra-masked degree-2 `SC1` over `F_{q^4}` against the deterministically reconstructed
/// claim `claimed_sum` (`S_hat_sc1`), using `Transcript::challenge_fq4_nonzero` for `rho_sc1`.
///
/// Returns `Some(MaskedSc1VerifierClaim)` whose `e_final` must be discharged in the root relation
/// `ct_rows` against committed `(w_hat_v, m_alg_hat)`, or `None` on any canonicality, round-count,
/// or sum-invariant failure.
pub fn verify_masked_sc1_ext(
    proof: &MaskedSc1Proof4,
    num_vars: usize,
    claimed_sum: Fq4,
    tr: &mut Transcript,
) -> Option<MaskedSc1VerifierClaim> {
    if proof.round_polys.len() != num_vars
        || !proof.mask_sum.is_canonical()
        || !claimed_sum.is_canonical()
    {
        return None;
    }
    for poly in &proof.round_polys {
        if !poly[0].is_canonical() || !poly[1].is_canonical() {
            return None;
        }
    }

    absorb_masked_sc1_header(tr, num_vars, claimed_sum);
    tr.absorb_ext(proof.mask_sum);
    let rho = tr.challenge_fq4_nonzero(MASKED_SC1_RHO_LABEL);

    let mut running = claimed_sum.add(rho.mul(proof.mask_sum));
    let mut sigma = Vec::with_capacity(num_vars);
    for poly in &proof.round_polys {
        let full = [poly[0], running.sub(poly[0]), poly[1]];
        tr.absorb_round_poly_ext(&full);
        let r = tr.challenge_fq4(MASKED_SC1_ROUND_LABEL);
        running = eval_deg2_ext(&full, r);
        sigma.push(r);
    }

    Some(MaskedSc1VerifierClaim { rho, sigma, e_final: running })
}

/// Wire transcript of Libra-masked cubic fused range-and-Booleanity sum-check `SC2` over `F_{q^4}`.
///
/// Transmits the masked claim `s_rem_hat = rem~(rho_w) + delta_link`, cubic mask sum
/// `mask_sum = G_2`, and `ell_w` cubic round polynomials `[h_i(0), h_i(2), h_i(3)]`
/// (`64 + 96 * ell_w` bytes; `h_i(1) = running - h_i(0)` is reconstructed by the verifier).
/// Both `nu_bits[0..L]` and `g_sc2(sigma_rem)` are hidden and discharged via Schnorr
/// linearization + root `ct_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc2Proof4 {
    /// Masked remainder evaluation claim `S_hat_rem = rem~(rho_w) + delta_link`.
    pub s_rem_hat: Fq4,
    /// Hypercube sum `G_2 = sum_{y in {0,1}^{ell_w}} g_sc2(y)` of the cubic mask.
    pub mask_sum: Fq4,
    /// Masked cubic round polynomials `[h_i(0), h_i(2), h_i(3)]` for `i = 0..ell_w`.
    pub round_polys: Vec<[Fq4; 3]>,
}

impl MaskedSc2Proof4 {
    /// Check that every backing `F_q` limb lies strictly below `P`.
    pub fn is_canonical(&self) -> bool {
        self.s_rem_hat.is_canonical()
            && self.mask_sum.is_canonical()
            && self
                .round_polys
                .iter()
                .all(|p| p[0].is_canonical() && p[1].is_canonical() && p[2].is_canonical())
    }

    /// Canonical serialized byte length (`64 + 96 * ell_w`).
    #[inline]
    pub fn serialized_bytes(&self) -> usize {
        64 + self.round_polys.len() * (3 * 32)
    }
}

/// Prover-side output of [`prove_masked_fused_range_cubic_packed_ext`] /
/// [`prove_masked_fused_range_cubic_ext`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc2ProverOutput {
    /// Wire proof `(s_rem_hat, mask_sum, round_polys)`.
    pub proof: MaskedSc2Proof4,
    /// Nonzero mask-blending challenge `rho_sc2 in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_rem in F_{q^4}^{ell_w}`.
    pub sigma: Vec<Fq4>,
    /// Final running evaluation `e_final2` after folding all `ell_w` rounds.
    pub e_final: Fq4,
    /// Secret bit-plane evaluations `nu_l = b_l~(sigma_rem)` (omitted from wire).
    pub nu_bits: Vec<Fq4>,
    /// Secret cubic mask evaluation `g_sc2(sigma_rem)` (omitted from wire).
    pub mask_eval: Fq4,
    /// Peak working-table memory in bytes.
    pub peak_table_bytes: usize,
}

/// Verifier-side final claim emitted by [`verify_masked_fused_range_cubic_ext`].
///
/// The caller uses `s_rem_hat` to reconstruct `S_hat_sc1` (so `delta_link` cancels identically
/// between `SC2` and `SC1`) and discharges `e_final` via `rangeproof::verify_nu_bits_schnorr` +
/// 8 base-field `ct_rows` in `R_0^ZK`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSc2VerifierClaim {
    /// Masked remainder claim `S_hat_rem = rem~(rho_w) + delta_link` echoed from the proof.
    pub s_rem_hat: Fq4,
    /// Nonzero mask-blending challenge `rho_sc2 in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_rem in F_{q^4}^{ell_w}`.
    pub sigma: Vec<Fq4>,
    /// Final running evaluation `e_final2` to discharge via `nu_bits` Schnorr + root `ct_rows`.
    pub e_final: Fq4,
}

/// Streaming, bit-packed honest binary prover for Libra-masked cubic `SC2` over `F_{q^4}`, hiding
/// `rem~(rho_w)` under the shared `delta_link` mask (`S_hat_rem = rem~(rho_w) + delta_link`) and
/// keeping `nu_bits[0..L]` and `g_sc2(sigma_rem)` off the wire.
///
/// Sums `F_sc2(y) + 2^{-num_vars} * delta_link + rho_sc2 * g_sc2(y)` over `{0, 1}^{num_vars}`
/// using the exact streaming switchover kernel of [`prove_fused_range_cubic_packed_ext`].
#[allow(clippy::too_many_arguments)]
pub fn prove_masked_fused_range_cubic_packed_ext(
    packed_planes: &[Vec<u64>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[Fq4],
    tau_w: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
    mask: &CubicUniSumMask4,
    delta_link: Fq4,
    tr: &mut Transcript,
    threads: usize,
) -> MaskedSc2ProverOutput {
    assert_eq!(mask.num_vars(), num_vars, "CubicUniSumMask4 num_vars must equal ell_w");
    assert!(mask.is_canonical(), "CubicUniSumMask4 contains non-canonical limbs");
    assert!(delta_link.is_canonical(), "delta_link contains non-canonical limbs");

    let mut sink = MaskedSc2Sink::new(mask, delta_link);
    let (round_polys, sigma, nu_bits, peak_table_bytes) =
        prove_fused_range_cubic_packed_ext_with_sink(
            packed_planes,
            m_w,
            num_vars,
            weights,
            rho_w,
            tau_w,
            gamma,
            beta_bit,
            tr,
            threads,
            &mut sink,
        );
    let mask_eval = sink.mask_prefix;

    #[cfg(debug_assertions)]
    {
        let (a_c, b_c) =
            crate::rangeproof::nu_bits_quadratic_coeffs(weights, rho_w, tau_w, &sigma, gamma, beta_bit);
        let mut f_eval = Fq4::ZERO;
        for l in 0..weights.len() {
            let nu = nu_bits[l];
            f_eval = f_eval.add(a_c[l].mul(nu.square())).add(b_c[l].mul(nu));
        }
        debug_assert_eq!(
            f_eval
                .add(delta_link.mul_f(TWO_INV.pow(num_vars as u64)))
                .add(sink.rho.mul(mask_eval)),
            sink.e_final,
            "masked packed SC2 final identity mismatch"
        );
    }

    MaskedSc2ProverOutput {
        proof: MaskedSc2Proof4 {
            s_rem_hat: sink.s_rem_hat,
            mask_sum: sink.mask_sum,
            round_polys,
        },
        rho: sink.rho,
        sigma,
        e_final: sink.e_final,
        nu_bits,
        mask_eval,
        peak_table_bytes,
    }
}

/// General prover for Libra-masked cubic `SC2` over `F_{q^4}` accepting compact `u8` bit-planes.
///
/// For honest binary bit-planes, packs into `u64` words and delegates to the streaming switchover
/// prover [`prove_masked_fused_range_cubic_packed_ext`]; for non-binary planes (e.g., negative
/// out-of-range soundness tests), runs exact general arithmetic with the same masked transcript.
#[allow(clippy::too_many_arguments)]
pub fn prove_masked_fused_range_cubic_ext(
    compact_planes: &[Vec<u8>],
    m_w: usize,
    num_vars: usize,
    weights: &[u64],
    rho_w: &[Fq4],
    tau_w: &[Fq4],
    gamma: Fq4,
    beta_bit: Fq4,
    mask: &CubicUniSumMask4,
    delta_link: Fq4,
    tr: &mut Transcript,
    threads: usize,
) -> MaskedSc2ProverOutput {
    assert_eq!(mask.num_vars(), num_vars, "CubicUniSumMask4 num_vars must equal ell_w");
    assert!(mask.is_canonical(), "CubicUniSumMask4 contains non-canonical limbs");
    assert!(delta_link.is_canonical(), "delta_link contains non-canonical limbs");

    let mut sink = MaskedSc2Sink::new(mask, delta_link);
    let (round_polys, sigma, nu_bits, peak_table_bytes) = prove_fused_range_cubic_ext_with_sink(
        compact_planes,
        m_w,
        num_vars,
        weights,
        rho_w,
        tau_w,
        gamma,
        beta_bit,
        tr,
        threads,
        &mut sink,
    );
    let mask_eval = sink.mask_prefix;

    #[cfg(debug_assertions)]
    {
        let (a_c, b_c) =
            crate::rangeproof::nu_bits_quadratic_coeffs(weights, rho_w, tau_w, &sigma, gamma, beta_bit);
        let mut f_eval = Fq4::ZERO;
        for l in 0..weights.len() {
            let nu = nu_bits[l];
            f_eval = f_eval.add(a_c[l].mul(nu.square())).add(b_c[l].mul(nu));
        }
        debug_assert_eq!(
            f_eval
                .add(delta_link.mul_f(TWO_INV.pow(num_vars as u64)))
                .add(sink.rho.mul(mask_eval)),
            sink.e_final,
            "masked general SC2 final identity mismatch"
        );
    }

    MaskedSc2ProverOutput {
        proof: MaskedSc2Proof4 {
            s_rem_hat: sink.s_rem_hat,
            mask_sum: sink.mask_sum,
            round_polys,
        },
        rho: sink.rho,
        sigma,
        e_final: sink.e_final,
        nu_bits,
        mask_eval,
        peak_table_bytes,
    }
}

/// Verify Libra-masked cubic `SC2` over `F_{q^4}` without observing `nu_bits` or `g_sc2(sigma_rem)`.
///
/// Checks round count, limb canonicality, absorbs `(s_rem_hat, mask_sum)`, squeezes nonzero
/// `rho_sc2 in F_{q^4} \ {0}`, checks every round's sum invariant `h_i(0) + h_i(1) == running`,
/// and returns `Some(MaskedSc2VerifierClaim)` whose `e_final` must be discharged by
/// [`crate::rangeproof::verify_nu_bits_schnorr`] + root `ct_rows`.
pub fn verify_masked_fused_range_cubic_ext(
    proof: &MaskedSc2Proof4,
    num_vars: usize,
    l_planes: usize,
    tr: &mut Transcript,
) -> Option<MaskedSc2VerifierClaim> {
    if l_planes == 0 || proof.round_polys.len() != num_vars || !proof.is_canonical() {
        return None;
    }

    absorb_masked_sc2_header(tr, num_vars, l_planes, proof.s_rem_hat);
    tr.absorb_ext(proof.mask_sum);
    let rho = tr.challenge_fq4_nonzero(MASKED_SC2_RHO_LABEL);

    let mut running = proof.s_rem_hat.add(rho.mul(proof.mask_sum));
    let mut sigma = Vec::with_capacity(num_vars);
    for poly in &proof.round_polys {
        let full = [poly[0], running.sub(poly[0]), poly[1], poly[2]];
        tr.absorb_cubic_round_poly_ext(&full);
        let r = tr.challenge_fq4(MASKED_SC2_ROUND_LABEL);
        running = eval_deg3_ext(&full, r);
        sigma.push(r);
    }

    Some(MaskedSc2VerifierClaim {
        s_rem_hat: proof.s_rem_hat,
        rho,
        sigma,
        e_final: running,
    })
}

/// Libra univariate-sum cubic masking polynomial over `F_{q^4}`:
///
/// `g(x_0, ..., x_{ell-1}) = c0 + sum_{i=0}^{ell-1} (c_{i,1} x_i + c_{i,2} x_i^2 + c_{i,3} x_i^3)`.
///
/// Contains `1 + 3 * ell` independent `F_{q^4}` scalars, supports `O(1)` per-round partial-sum
/// evaluation during a cubic sum-check, and exposes `eval_weights(point)` for linear commitment
/// opening checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicUniSumMask4 {
    /// Constant term `c0`.
    pub c0: Fq4,
    /// Per-variable cubic coefficients `[c_{i,1}, c_{i,2}, c_{i,3}]` for `i = 0..ell`.
    pub coeffs: Vec<[Fq4; 3]>,
}

impl CubicUniSumMask4 {
    /// Sample a fresh uniform cubic univariate-sum mask for `num_vars` variables from `rng`.
    pub fn sample_uniform(rng: &mut impl ZkRng, num_vars: usize) -> Self {
        let c0 = sample_fq4_from_rng(rng);
        let mut coeffs = Vec::with_capacity(num_vars);
        for _ in 0..num_vars {
            coeffs.push([
                sample_fq4_from_rng(rng),
                sample_fq4_from_rng(rng),
                sample_fq4_from_rng(rng),
            ]);
        }
        Self { c0, coeffs }
    }

    /// Number of hypercube variables `ell`.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.coeffs.len()
    }

    /// Total number of `F_{q^4}` scalars (`1 + 3 * ell`).
    #[inline]
    pub fn num_scalars(&self) -> usize {
        1 + 3 * self.coeffs.len()
    }

    /// Check that every backing `F_q` limb lies strictly below `P`.
    pub fn is_canonical(&self) -> bool {
        self.c0.is_canonical()
            && self
                .coeffs
                .iter()
                .all(|c| c[0].is_canonical() && c[1].is_canonical() && c[2].is_canonical())
    }

    /// Flatten into the `1 + 3 * ell` canonical `F_{q^4}` scalars `[c0, c_{0,1}, c_{0,2}, c_{0,3}, ...]`.
    pub fn to_scalars(&self) -> Vec<Fq4> {
        let mut out = Vec::with_capacity(self.num_scalars());
        out.push(self.c0);
        for c in &self.coeffs {
            out.extend_from_slice(c);
        }
        out
    }

    /// Reconstruct from `1 + 3 * ell` scalars in the exact order produced by [`Self::to_scalars`].
    pub fn from_scalars(scalars: &[Fq4]) -> Option<Self> {
        if scalars.is_empty() || !(scalars.len() - 1).is_multiple_of(3) {
            return None;
        }
        let c0 = scalars[0];
        let num_vars = (scalars.len() - 1) / 3;
        let mut coeffs = Vec::with_capacity(num_vars);
        for i in 0..num_vars {
            let base = 1 + 3 * i;
            coeffs.push([scalars[base], scalars[base + 1], scalars[base + 2]]);
        }
        Some(Self { c0, coeffs })
    }

    /// Hypercube sum `G = sum_{x in {0,1}^ell} g(x) = 2^ell * c0 + 2^(ell - 1) * sum_{i,m} c_{i,m}`.
    pub fn total_sum(&self) -> Fq4 {
        let ell = self.coeffs.len();
        if ell == 0 {
            return self.c0;
        }
        let scale_c0 = F(2).pow(ell as u64);
        let scale_c = F(2).pow((ell - 1) as u64);
        let mut sum_c = Fq4::ZERO;
        for c in &self.coeffs {
            sum_c = sum_c.add(c[0]).add(c[1]).add(c[2]);
        }
        self.c0.mul_f(scale_c0).add(sum_c.mul_f(scale_c))
    }

    /// Evaluate `g(point) = c0 + sum_i (c_{i,1} r_i + c_{i,2} r_i^2 + c_{i,3} r_i^3)`.
    pub fn eval(&self, point: &[Fq4]) -> Fq4 {
        assert_eq!(point.len(), self.coeffs.len(), "point length must equal num_vars");
        let mut acc = self.c0;
        for (c, &r) in self.coeffs.iter().zip(point.iter()) {
            let r2 = r.square();
            let r3 = r2.mul(r);
            acc = acc.add(c[0].mul(r)).add(c[1].mul(r2)).add(c[2].mul(r3));
        }
        acc
    }

    /// Public linear weights `[1, r_0, r_0^2, r_0^3, ..., r_{ell-1}^3]` whose inner product with
    /// [`Self::to_scalars`] equals `self.eval(point)`.
    pub fn eval_weights(point: &[Fq4]) -> Vec<Fq4> {
        let mut out = Vec::with_capacity(1 + 3 * point.len());
        out.push(Fq4::ONE);
        for &r in point {
            let r2 = r.square();
            let r3 = r2.mul(r);
            out.push(r);
            out.push(r2);
            out.push(r3);
        }
        out
    }

    /// Stateful round-by-round partial-sum evaluator returning `[g_i(0), g_i(1), g_i(2), g_i(3)]`
    /// in `O(1)` per round.
    fn round_evals(&self, round: usize, prefix_eval: Fq4, suffix_sum: Fq4) -> [Fq4; 4] {
        let ell = self.coeffs.len();
        debug_assert!(round < ell);
        let scale_cur = F(2).pow((ell - 1 - round) as u64);
        let tail = if round + 1 < ell {
            suffix_sum.mul_f(F(2).pow((ell - 2 - round) as u64))
        } else {
            Fq4::ZERO
        };
        let base = prefix_eval.mul_f(scale_cur).add(tail);
        let [c1, c2, c3] = self.coeffs[round];

        let p1 = c1.add(c2).add(c3);
        let p2 = c1
            .mul_f(F(2))
            .add(c2.mul_f(F(4)))
            .add(c3.mul_f(F(8)));
        let p3 = c1
            .mul_f(F(3))
            .add(c2.mul_f(F(9)))
            .add(c3.mul_f(F(27)));

        [
            base,
            base.add(p1.mul_f(scale_cur)),
            base.add(p2.mul_f(scale_cur)),
            base.add(p3.mul_f(scale_cur)),
        ]
    }
}

/// Wire transcript of the Libra-masked cubic exact-norm sum-check `SC_norm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactNormSumcheckProof {
    /// Hypercube sum `G_norm = sum_{z in {0,1}^ell} g_norm(z)` of the cubic mask.
    pub mask_sum: Fq4,
    /// Cubic round polynomials `[h_i(0), h_i(2), h_i(3)]` for `i = 0..ell`
    /// (`h_i(1) = running - h_i(0)` is reconstructed by the verifier before transcript absorption).
    pub round_polys: Vec<[Fq4; 3]>,
}

/// Prover-side outputs of `SC_norm` needed to form the final quadratic-evaluation Schnorr proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactNormProverFinal {
    /// Booleanity batching challenge `gamma_norm in F_{q^4}`.
    pub gamma: Fq4,
    /// Nonzero mask-blending challenge `rho_norm in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_norm in F_{q^4}^ell`.
    pub sigma: Vec<Fq4>,
    /// Final running sum `e_norm` after folding all `ell` rounds.
    pub e_final: Fq4,
    /// Public quadratic coefficient `A(sigma) = I_sq(sigma) + gamma * I_bool(sigma)`.
    pub a_coeff: Fq4,
    /// Public linear coefficient `B(sigma) = W_pow(sigma) - gamma * I_bool(sigma)`.
    pub b_coeff: Fq4,
    /// Secret witness evaluation `Y~(sigma_norm)`.
    pub y_eval: Fq4,
    /// Secret mask evaluation `g_norm(sigma_norm)`.
    pub mask_eval: Fq4,
}

/// Verifier-side final claim emitted by `verify_exact_norm_cubic`, requiring
/// `a_coeff * Y~(sigma)^2 + b_coeff * Y~(sigma) + rho * g_norm(sigma) == e_final`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactNormVerifierClaim {
    /// Booleanity batching challenge `gamma_norm in F_{q^4}`.
    pub gamma: Fq4,
    /// Nonzero mask-blending challenge `rho_norm in F_{q^4} \ {0}`.
    pub rho: Fq4,
    /// Sum-check challenge point `sigma_norm in F_{q^4}^ell`.
    pub sigma: Vec<Fq4>,
    /// Final running sum `e_norm` to discharge against `(Y~(sigma), g_norm(sigma))`.
    pub e_final: Fq4,
    /// Public selector `I_sq(sigma)`.
    pub i_sq: Fq4,
    /// Public selector `W_pow(sigma)`.
    pub w_pow: Fq4,
    /// Public selector `I_bool(sigma)`.
    pub i_bool: Fq4,
    /// Public quadratic coefficient `I_sq(sigma) + gamma * I_bool(sigma)`.
    pub a_coeff: Fq4,
    /// Public linear coefficient `W_pow(sigma) - gamma * I_bool(sigma)`.
    pub b_coeff: Fq4,
}

impl ExactNormVerifierClaim {
    /// Directly check the unlinearized final polynomial equation against explicit openings
    /// `(y_eval, mask_eval)` (useful for standalone unit tests and diagnostics).
    pub fn check_direct_evals(&self, y_eval: Fq4, mask_eval: Fq4) -> bool {
        let lhs = self
            .a_coeff
            .mul(y_eval.square())
            .add(self.b_coeff.mul(y_eval))
            .add(self.rho.mul(mask_eval));
        lhs == self.e_final
    }
}

/// Secret masks `(delta, mu0, mu1) in F_{q^4}^3` committed prior to a 3-scalar quadratic-evaluation
/// Schnorr linearization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadSchnorrMask4 {
    pub delta: Fq4,
    pub mu0: Fq4,
    pub mu1: Fq4,
}

impl QuadSchnorrMask4 {
    /// Sample uniform masks `(delta, mu0, mu1)` over `F_{q^4}^3` from `rng`.
    pub fn sample_uniform(rng: &mut impl ZkRng) -> Self {
        Self {
            delta: sample_fq4_from_rng(rng),
            mu0: sample_fq4_from_rng(rng),
            mu1: sample_fq4_from_rng(rng),
        }
    }

    /// Pack as `[delta, mu0, mu1]`.
    #[inline]
    pub const fn to_scalars(self) -> [Fq4; 3] {
        [self.delta, self.mu0, self.mu1]
    }

    /// Unpack from `[delta, mu0, mu1]`.
    #[inline]
    pub const fn from_scalars(s: [Fq4; 3]) -> Self {
        Self { delta: s[0], mu0: s[1], mu1: s[2] }
    }

    /// Check that all backing `F_q` limbs lie strictly below `P`.
    #[inline]
    pub fn is_canonical(self) -> bool {
        self.delta.is_canonical() && self.mu0.is_canonical() && self.mu1.is_canonical()
    }
}

/// Wire transcript `(C_0, C_1, z) in F_{q^4}^3` (96 bytes) of a 3-scalar quadratic-evaluation
/// Schnorr proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadSchnorrProof4 {
    pub c0: Fq4,
    pub c1: Fq4,
    pub z: Fq4,
}

impl QuadSchnorrProof4 {
    /// Check that all backing `F_q` limbs lie strictly below `P`.
    #[inline]
    pub fn is_canonical(self) -> bool {
        self.c0.is_canonical() && self.c1.is_canonical() && self.z.is_canonical()
    }
}

/// Public linear equations produced by verifying a 3-scalar quadratic-evaluation Schnorr proof
/// for `a * nu^2 + b * nu + m_lin == e_final`.
///
/// Commitment-binding layers discharge both equations linearly over `F_q`:
/// 1. `mu0 + chi * mu1 - chi_sq * m_lin == quad_rhs`
/// 2. `delta + chi * nu == bind_rhs`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadSchnorrLinearClaim4 {
    /// Nonzero challenge `chi in F_{q^4} \ {0}`.
    pub chi: Fq4,
    /// `chi^2`, the negated coefficient on `m_lin`.
    pub chi_sq: Fq4,
    /// Public RHS `a * z^2 + chi * b * z - C_0 - chi * C_1 - chi^2 * e_final`.
    pub quad_rhs: Fq4,
    /// Public RHS `z` for the response-binding equation `delta + chi * nu == z`.
    pub bind_rhs: Fq4,
}

impl QuadSchnorrLinearClaim4 {
    /// Check both linearized opening equations directly against secret openings `(nu, m_lin, mask)`.
    pub fn check_openings(&self, nu: Fq4, m_lin: Fq4, mask: &QuadSchnorrMask4) -> bool {
        let lhs_quad = mask
            .mu0
            .add(self.chi.mul(mask.mu1))
            .sub(self.chi_sq.mul(m_lin));
        let lhs_bind = mask.delta.add(self.chi.mul(nu));
        lhs_quad == self.quad_rhs && lhs_bind == self.bind_rhs
    }
}

/// Prove the quadratic relation `a * nu^2 + b * nu + m_lin == e_final` via 3-scalar Schnorr
/// linearization using previously committed masks `mask = (delta, mu0, mu1)`.
///
/// Absorbs `domain`, `C_0`, `C_1`, squeezes nonzero `chi`, computes `z = delta + chi * nu`,
/// absorbs `z`, and returns `(proof, chi)`.
pub fn prove_quad_schnorr(
    a: Fq4,
    b: Fq4,
    nu: Fq4,
    mask: &QuadSchnorrMask4,
    tr: &mut Transcript,
    domain: &[u8],
) -> (QuadSchnorrProof4, Fq4) {
    debug_assert!(a.is_canonical() && b.is_canonical() && nu.is_canonical() && mask.is_canonical());
    let c0 = a.mul(mask.delta.square()).sub(mask.mu0);
    let two_a_nu_plus_b = a.mul(nu).mul_f(F(2)).add(b);
    let c1 = two_a_nu_plus_b.mul(mask.delta).sub(mask.mu1);

    tr.absorb_bytes(b"schnorr-domain", domain);
    tr.absorb_ext(c0);
    tr.absorb_ext(c1);
    let chi = tr.challenge_fq4_nonzero(SCHNORR_QUAD_CHI_LABEL);
    let z = mask.delta.add(chi.mul(nu));
    tr.absorb_ext(z);

    (QuadSchnorrProof4 { c0, c1, z }, chi)
}

/// Verify the transcript of a 3-scalar quadratic-evaluation Schnorr proof for
/// `a * nu^2 + b * nu + m_lin == e_final`, returning the two public linear claims to discharge
/// against committed openings.
pub fn verify_quad_schnorr(
    proof: &QuadSchnorrProof4,
    a: Fq4,
    b: Fq4,
    e_final: Fq4,
    tr: &mut Transcript,
    domain: &[u8],
) -> Option<QuadSchnorrLinearClaim4> {
    if !proof.is_canonical() || !a.is_canonical() || !b.is_canonical() || !e_final.is_canonical() {
        return None;
    }
    tr.absorb_bytes(b"schnorr-domain", domain);
    tr.absorb_ext(proof.c0);
    tr.absorb_ext(proof.c1);
    let chi = tr.challenge_fq4_nonzero(SCHNORR_QUAD_CHI_LABEL);
    tr.absorb_ext(proof.z);

    let chi_sq = chi.square();
    let quad_rhs = a
        .mul(proof.z.square())
        .add(chi.mul(b).mul(proof.z))
        .sub(proof.c0)
        .sub(chi.mul(proof.c1))
        .sub(chi_sq.mul(e_final));

    Some(QuadSchnorrLinearClaim4 {
        chi,
        chi_sq,
        quad_rhs,
        bind_rhs: proof.z,
    })
}

/// Prove `sign^2 == 1 (mod q)` for a bimodal JL sign `sign in {-1, +1}` via 3-scalar Schnorr.
pub fn prove_sign_schnorr(
    sign: i8,
    mask: &QuadSchnorrMask4,
    tr: &mut Transcript,
) -> (QuadSchnorrProof4, Fq4) {
    prove_quad_schnorr(
        Fq4::ONE,
        Fq4::ZERO,
        Fq4::from_i64(sign as i64),
        mask,
        tr,
        DOMAIN_SIGN_SCHNORR,
    )
}

/// Verify the transcript of a bimodal JL sign Schnorr proof (`b^2 == 1 (mod q)`), returning
/// the linear opening claims `(mu0 + chi * mu1 == quad_rhs, delta + chi * b == bind_rhs)`.
pub fn verify_sign_schnorr(
    proof: &QuadSchnorrProof4,
    tr: &mut Transcript,
) -> Option<QuadSchnorrLinearClaim4> {
    verify_quad_schnorr(proof, Fq4::ONE, Fq4::ZERO, Fq4::ONE, tr, DOMAIN_SIGN_SCHNORR)
}

/// Complete zero-knowledge exact-norm proof combining `SC_norm` and its 3-scalar `Y`-Schnorr
/// final-claim linearization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactNormZkProof {
    pub sumcheck: ExactNormSumcheckProof,
    pub schnorr: QuadSchnorrProof4,
}

/// Complete verifier-side claim output from [`verify_exact_norm_zk`], ready to be bound to
/// committed witness and mask openings via linear `ct_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactNormZkFinalClaim {
    pub sumcheck: ExactNormVerifierClaim,
    pub schnorr: QuadSchnorrLinearClaim4,
}

impl ExactNormZkFinalClaim {
    /// Discharge the final linearized claims directly against explicit openings
    /// `(y_eval = Y~(sigma), mask_eval = g_norm(sigma), schnorr_mask)`.
    pub fn check_openings(
        &self,
        y_eval: Fq4,
        mask_eval: Fq4,
        schnorr_mask: &QuadSchnorrMask4,
    ) -> bool {
        let m_lin = self.sumcheck.rho.mul(mask_eval);
        self.schnorr.check_openings(y_eval, m_lin, schnorr_mask)
    }

    /// Discharge the final linearized claims directly against an `i16` witness `y` and masks.
    pub fn check_witness_and_masks_i16(
        &self,
        y: &[[i16; D]],
        mask: &CubicUniSumMask4,
        schnorr_mask: &QuadSchnorrMask4,
    ) -> bool {
        let num_vars = self.sumcheck.sigma.len();
        if mask.num_vars() != num_vars
            || y.len().checked_mul(D).is_none_or(|n| n > (1usize << num_vars))
        {
            return false;
        }
        let y_eval = mle_eval_i16_rings_fq4(y, num_vars, &self.sumcheck.sigma);
        let mask_eval = mask.eval(&self.sumcheck.sigma);
        self.check_openings(y_eval, mask_eval, schnorr_mask)
    }

    /// Discharge the final linearized claims directly against an `i32` witness `y` and masks.
    pub fn check_witness_and_masks_i32(
        &self,
        y: &[[i32; D]],
        mask: &CubicUniSumMask4,
        schnorr_mask: &QuadSchnorrMask4,
    ) -> bool {
        let num_vars = self.sumcheck.sigma.len();
        if mask.num_vars() != num_vars
            || y.len().checked_mul(D).is_none_or(|n| n > (1usize << num_vars))
        {
            return false;
        }
        let y_eval = mle_eval_i32_rings_fq4(y, num_vars, &self.sumcheck.sigma);
        let mask_eval = mask.eval(&self.sumcheck.sigma);
        self.check_openings(y_eval, mask_eval, schnorr_mask)
    }
}

fn absorb_exact_norm_header(tr: &mut Transcript, num_ring_elems: usize, num_vars: usize, beta: u64) {
    tr.absorb_bytes(b"domain", DOMAIN_EXACT_NORM_CUBIC);
    tr.absorb_u64(b"num_ring_elems", num_ring_elems as u64);
    tr.absorb_u64(b"num_vars", num_vars as u64);
    tr.absorb_u64(b"beta", beta);
}

enum NormWitnessSlice<'a> {
    I16(&'a [[i16; D]]),
    I32(&'a [[i32; D]]),
}

impl<'a> NormWitnessSlice<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            NormWitnessSlice::I16(s) => s.len(),
            NormWitnessSlice::I32(s) => s.len(),
        }
    }

    #[inline]
    fn coeff_i64(&self, col: usize, k: usize) -> i64 {
        match self {
            NormWitnessSlice::I16(s) => s[col][k] as i64,
            NormWitnessSlice::I32(s) => s[col][k] as i64,
        }
    }
}

/// Round-0 integer sum for body ring elements `col in col_lo..col_hi` where `A = 1, B = 0`.
fn norm_round0_body_range(y: &NormWitnessSlice<'_>, col_lo: usize, col_hi: usize) -> [u128; 4] {
    let mut s = [0u128; 4];
    for col in col_lo..col_hi {
        for j in 0..(D / 2) {
            let y0 = y.coeff_i64(col, 2 * j);
            let y1 = y.coeff_i64(col, 2 * j + 1);
            let dy = y1 - y0;
            let y2 = y1 + dy;
            let y3 = y2 + dy;
            s[0] += (y0 as i128 * y0 as i128) as u128;
            s[1] += (y1 as i128 * y1 as i128) as u128;
            s[2] += (y2 as i128 * y2 as i128) as u128;
            s[3] += (y3 as i128 * y3 as i128) as u128;
        }
    }
    s
}

/// Evaluate `sum_{j in pair_lo..pair_hi} y_t^2` for body pairs where `A = 1, B = 0` using
/// finite differences `(sum y0^2, sum y1^2, sum (y1 - y0)^2)` (3 squarings per pair, zero muls).
fn norm_body_quad_range(y: &[Fq4], pair_lo: usize, pair_hi: usize) -> [Fq4; 3] {
    let mut q0 = Fq4::ZERO;
    let mut q1 = Fq4::ZERO;
    let mut d2 = Fq4::ZERO;
    for j in pair_lo..pair_hi {
        let y0 = y[2 * j];
        let y1 = y[2 * j + 1];
        let diff = y1.sub(y0);
        q0 = q0.add(y0.square());
        q1 = q1.add(y1.square());
        d2 = d2.add(diff.square());
    }
    [q0, q1, d2]
}

/// Evaluate `sum_{j in pair_lo..pair_hi} y_t * (a_t * y_t + b_t)` over dense tables of length
/// `active_len` (indices `>= active_len` implicitly zero).
fn norm_dense_cubic_range(
    y: &[Fq4],
    a: &[Fq4],
    b: &[Fq4],
    active_len: usize,
    pair_lo: usize,
    pair_hi: usize,
) -> [Fq4; 4] {
    let mut ev = [Fq4::ZERO; 4];
    for j in pair_lo..pair_hi {
        let i0 = 2 * j;
        let i1 = i0 + 1;
        let y0 = y[i0];
        let a0 = a[i0];
        let b0 = b[i0];
        let (y1, a1, b1) = if i1 < active_len {
            (y[i1], a[i1], b[i1])
        } else {
            (Fq4::ZERO, Fq4::ZERO, Fq4::ZERO)
        };

        let dy = y1.sub(y0);
        let da = a1.sub(a0);
        let db = b1.sub(b0);

        let y2 = y1.add(dy);
        let a2 = a1.add(da);
        let b2 = b1.add(db);

        let y3 = y2.add(dy);
        let a3 = a2.add(da);
        let b3 = b2.add(db);

        ev[0] = ev[0].add(y0.mul(a0.mul(y0).add(b0)));
        ev[1] = ev[1].add(y1.mul(a1.mul(y1).add(b1)));
        ev[2] = ev[2].add(y2.mul(a2.mul(y2).add(b2)));
        ev[3] = ev[3].add(y3.mul(a3.mul(y3).add(b3)));
    }
    ev
}

/// Threshold (in pairs) above which `SC_norm` spawns worker threads.
const NORM_PAR_PAIRS: usize = 512;

/// Round-1 integer sums over body ring elements `col in col_lo..col_hi` (16 4-tuples per ring):
/// returns `[sum a0^2, sum a0*b0, sum b0^2, sum a1^2, sum a1*b1, sum b1^2, sum ad^2, sum ad*bd, sum bd^2]`
/// where `u = a0 + b0*r0`, `v = a1 + b1*r0`, `d = ad + bd*r0`.
fn norm_round1_body_range(y: &NormWitnessSlice<'_>, col_lo: usize, col_hi: usize) -> [i128; 9] {
    match y {
        NormWitnessSlice::I16(slice) => {
            // For i16: |bd| <= 2^17, bd^2 <= 2^34; summing <= 2^20 4-tuples stays < 2^54 < i64::MAX.
            let mut s = [0i64; 9];
            for col in col_lo..col_hi {
                let poly = &slice[col];
                for p in 0..(D / 4) {
                    let base = p * 4;
                    let a0 = poly[base] as i64;
                    let b0 = (poly[base + 1] as i64) - a0;
                    let a1 = poly[base + 2] as i64;
                    let b1 = (poly[base + 3] as i64) - a1;
                    let ad = a1 - a0;
                    let bd = b1 - b0;
                    s[0] += a0 * a0;
                    s[1] += a0 * b0;
                    s[2] += b0 * b0;
                    s[3] += a1 * a1;
                    s[4] += a1 * b1;
                    s[5] += b1 * b1;
                    s[6] += ad * ad;
                    s[7] += ad * bd;
                    s[8] += bd * bd;
                }
            }
            s.map(|v| v as i128)
        }
        NormWitnessSlice::I32(slice) => {
            let mut s = [0i128; 9];
            for col in col_lo..col_hi {
                let poly = &slice[col];
                for p in 0..(D / 4) {
                    let base = p * 4;
                    let a0 = poly[base] as i128;
                    let b0 = (poly[base + 1] as i128) - a0;
                    let a1 = poly[base + 2] as i128;
                    let b1 = (poly[base + 3] as i128) - a1;
                    let ad = a1 - a0;
                    let bd = b1 - b0;
                    s[0] += a0 * a0;
                    s[1] += a0 * b0;
                    s[2] += b0 * b0;
                    s[3] += a1 * a1;
                    s[4] += a1 * b1;
                    s[5] += b1 * b1;
                    s[6] += ad * ad;
                    s[7] += ad * bd;
                    s[8] += bd * bd;
                }
            }
            s
        }
    }
}

/// Round-2 integer sums over body ring elements `col in col_lo..col_hi` (8 8-tuples per ring):
/// accumulates the 10 upper-triangular products `c_i * c_j` (`0 <= i <= j < 4`) for `u`, `v`,
/// and `d = v - u` (`30` sums total).
fn norm_round2_body_range(y: &NormWitnessSlice<'_>, col_lo: usize, col_hi: usize) -> [i128; 30] {
    macro_rules! accum_sym4 {
        ($arr:expr, $off:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr) => {{
            $arr[$off] += $x0 * $x0;
            $arr[$off + 1] += $x0 * $x1;
            $arr[$off + 2] += $x0 * $x2;
            $arr[$off + 3] += $x0 * $x3;
            $arr[$off + 4] += $x1 * $x1;
            $arr[$off + 5] += $x1 * $x2;
            $arr[$off + 6] += $x1 * $x3;
            $arr[$off + 7] += $x2 * $x2;
            $arr[$off + 8] += $x2 * $x3;
            $arr[$off + 9] += $x3 * $x3;
        }};
    }

    match y {
        NormWitnessSlice::I16(slice) => {
            let mut s = [0i64; 30];
            for col in col_lo..col_hi {
                let poly = &slice[col];
                for g in 0..(D / 8) {
                    let base = g * 8;
                    let u0 = poly[base] as i64;
                    let u1 = poly[base + 1] as i64;
                    let u2 = poly[base + 2] as i64;
                    let u3 = poly[base + 3] as i64;
                    let v0 = poly[base + 4] as i64;
                    let v1 = poly[base + 5] as i64;
                    let v2 = poly[base + 6] as i64;
                    let v3 = poly[base + 7] as i64;
                    let d0 = v0 - u0;
                    let d1 = v1 - u1;
                    let d2 = v2 - u2;
                    let d3 = v3 - u3;
                    accum_sym4!(s, 0, u0, u1, u2, u3);
                    accum_sym4!(s, 10, v0, v1, v2, v3);
                    accum_sym4!(s, 20, d0, d1, d2, d3);
                }
            }
            s.map(|v| v as i128)
        }
        NormWitnessSlice::I32(slice) => {
            let mut s = [0i128; 30];
            for col in col_lo..col_hi {
                let poly = &slice[col];
                for g in 0..(D / 8) {
                    let base = g * 8;
                    let u0 = poly[base] as i128;
                    let u1 = poly[base + 1] as i128;
                    let u2 = poly[base + 2] as i128;
                    let u3 = poly[base + 3] as i128;
                    let v0 = poly[base + 4] as i128;
                    let v1 = poly[base + 5] as i128;
                    let v2 = poly[base + 6] as i128;
                    let v3 = poly[base + 7] as i128;
                    let d0 = v0 - u0;
                    let d1 = v1 - u1;
                    let d2 = v2 - u2;
                    let d3 = v3 - u3;
                    accum_sym4!(s, 0, u0, u1, u2, u3);
                    accum_sym4!(s, 10, v0, v1, v2, v3);
                    accum_sym4!(s, 20, d0, d1, d2, d3);
                }
            }
            s
        }
    }
}

/// Legacy fold of `y[col_lo..col_lo + dst.len() / 8]` across `(r0, r1, r2)` using `% P`.
fn norm_fold3_body_range_legacy(
    y: &NormWitnessSlice<'_>,
    col_lo: usize,
    wc: &[[i128; 8]; 4],
    dst: &mut [Fq4],
) {
    let cols = dst.len() / (D / 8);
    let w0 = &wc[0];
    let w1 = &wc[1];
    let w2 = &wc[2];
    let w3 = &wc[3];
    for off in 0..cols {
        let col = col_lo + off;
        let out = &mut dst[off * (D / 8)..(off + 1) * (D / 8)];
        for g in 0..(D / 8) {
            let base = g * 8;
            let mut a0 = 0i128;
            let mut a1 = 0i128;
            let mut a2 = 0i128;
            let mut a3 = 0i128;
            for i in 0..8 {
                let yv = y.coeff_i64(col, base + i) as i128;
                a0 += yv * w0[i];
                a1 += yv * w1[i];
                a2 += yv * w2[i];
                a3 += yv * w3[i];
            }
            out[g] = Fq4::from_base_coeffs(
                signed_i128_to_f_legacy(a0),
                signed_i128_to_f_legacy(a1),
                signed_i128_to_f_legacy(a2),
                signed_i128_to_f_legacy(a3),
            );
        }
    }
}

/// Fused 3-round fold of `y[col_lo..col_lo + dst.len() / 8]` into `dst` (using `reduce128_pub`)
/// combined with Round-3 quadratic body evaluation `[sum y0^2, sum y1^2, sum (y1 - y0)^2]`.
fn norm_fold3_and_eval_r3_range(
    y: &NormWitnessSlice<'_>,
    col_lo: usize,
    wc: &[[u64; 8]; 4],
    bias: &[F; 4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
) -> [Fq4; 3] {
    let cols = dst.len() / (D / 8);
    let w0 = &wc[0];
    let w1 = &wc[1];
    let w2 = &wc[2];
    let w3 = &wc[3];
    let mut q0 = Fq4::ZERO;
    let mut q1 = Fq4::ZERO;
    let mut d2 = Fq4::ZERO;

    match y {
        NormWitnessSlice::I16(slice) => {
            let [b0, b1, b2, b3] = *bias;
            for off in 0..cols {
                let poly = &slice[col_lo + off];
                let out = &mut dst[off * (D / 8)..(off + 1) * (D / 8)];
                for p in 0..(D / 16) {
                    let g0 = 2 * p;
                    let base0 = g0 * 8;
                    let mut a0 = 0u128;
                    let mut a1 = 0u128;
                    let mut a2 = 0u128;
                    let mut a3 = 0u128;
                    for i in 0..8 {
                        let u = (poly[base0 + i] as i32 + 32768) as u64 as u128;
                        a0 += u * (w0[i] as u128);
                        a1 += u * (w1[i] as u128);
                        a2 += u * (w2[i] as u128);
                        a3 += u * (w3[i] as u128);
                    }
                    let y0 = Fq4::from_base_coeffs(
                        F(reduce128_pub(a0)).sub(b0),
                        F(reduce128_pub(a1)).sub(b1),
                        F(reduce128_pub(a2)).sub(b2),
                        F(reduce128_pub(a3)).sub(b3),
                    );
                    out[g0].write(y0);

                    let g1 = g0 + 1;
                    let base1 = g1 * 8;
                    let mut c0 = 0u128;
                    let mut c1 = 0u128;
                    let mut c2 = 0u128;
                    let mut c3 = 0u128;
                    for i in 0..8 {
                        let u = (poly[base1 + i] as i32 + 32768) as u64 as u128;
                        c0 += u * (w0[i] as u128);
                        c1 += u * (w1[i] as u128);
                        c2 += u * (w2[i] as u128);
                        c3 += u * (w3[i] as u128);
                    }
                    let y1 = Fq4::from_base_coeffs(
                        F(reduce128_pub(c0)).sub(b0),
                        F(reduce128_pub(c1)).sub(b1),
                        F(reduce128_pub(c2)).sub(b2),
                        F(reduce128_pub(c3)).sub(b3),
                    );
                    out[g1].write(y1);

                    let diff = y1.sub(y0);
                    q0 = q0.add(y0.square());
                    q1 = q1.add(y1.square());
                    d2 = d2.add(diff.square());
                }
            }
        }
        NormWitnessSlice::I32(slice) => {
            for off in 0..cols {
                let poly = &slice[col_lo + off];
                let out = &mut dst[off * (D / 8)..(off + 1) * (D / 8)];
                for p in 0..(D / 16) {
                    let g0 = 2 * p;
                    let base0 = g0 * 8;
                    let mut a0 = 0i128;
                    let mut a1 = 0i128;
                    let mut a2 = 0i128;
                    let mut a3 = 0i128;
                    for i in 0..8 {
                        let yv = poly[base0 + i] as i128;
                        a0 += yv * (w0[i] as i128);
                        a1 += yv * (w1[i] as i128);
                        a2 += yv * (w2[i] as i128);
                        a3 += yv * (w3[i] as i128);
                    }
                    let y0 = Fq4::from_base_coeffs(
                        signed_i128_to_f(a0),
                        signed_i128_to_f(a1),
                        signed_i128_to_f(a2),
                        signed_i128_to_f(a3),
                    );
                    out[g0].write(y0);

                    let g1 = g0 + 1;
                    let base1 = g1 * 8;
                    let mut c0 = 0i128;
                    let mut c1 = 0i128;
                    let mut c2 = 0i128;
                    let mut c3 = 0i128;
                    for i in 0..8 {
                        let yv = poly[base1 + i] as i128;
                        c0 += yv * (w0[i] as i128);
                        c1 += yv * (w1[i] as i128);
                        c2 += yv * (w2[i] as i128);
                        c3 += yv * (w3[i] as i128);
                    }
                    let y1 = Fq4::from_base_coeffs(
                        signed_i128_to_f(c0),
                        signed_i128_to_f(c1),
                        signed_i128_to_f(c2),
                        signed_i128_to_f(c3),
                    );
                    out[g1].write(y1);

                    let diff = y1.sub(y0);
                    q0 = q0.add(y0.square());
                    q1 = q1.add(y1.square());
                    d2 = d2.add(diff.square());
                }
            }
        }
    }
    [q0, q1, d2]
}

/// Uninitialized-destination variant of [`fold_and_eval_body_quad_par`] that writes
/// `dst[0..2 * body_pairs]` in parallel for first-touch page allocation.
fn fold_and_eval_body_quad_uninit_par(
    src: &[Fq4],
    dst: &mut [core::mem::MaybeUninit<Fq4>],
    r: Fq4,
    body_pairs: usize,
    threads: usize,
) -> [Fq4; 3] {
    if body_pairs == 0 {
        return [Fq4::ZERO; 3];
    }
    debug_assert!(src.len() >= 4 * body_pairs);
    debug_assert!(dst.len() >= 2 * body_pairs);

    let eval_chunk = |s: &[Fq4], d: &mut [core::mem::MaybeUninit<Fq4>]| -> [Fq4; 3] {
        let pairs = d.len() / 2;
        let mut q0 = Fq4::ZERO;
        let mut q1 = Fq4::ZERO;
        let mut d2 = Fq4::ZERO;
        for j in 0..pairs {
            let s0 = s[4 * j];
            let s1 = s[4 * j + 1];
            let s2 = s[4 * j + 2];
            let s3 = s[4 * j + 3];
            let y0 = s0.add(r.mul(s1.sub(s0)));
            let y1 = s2.add(r.mul(s3.sub(s2)));
            d[2 * j].write(y0);
            d[2 * j + 1].write(y1);
            let diff = y1.sub(y0);
            q0 = q0.add(y0.square());
            q1 = q1.add(y1.square());
            d2 = d2.add(diff.square());
        }
        [q0, q1, d2]
    };

    let workers = threads.max(1).min((body_pairs / NORM_PAR_PAIRS).max(1));
    if workers <= 1 {
        return eval_chunk(&src[..4 * body_pairs], &mut dst[..2 * body_pairs]);
    }
    let chunk_pairs = crate::pool::split_len(body_pairs, workers);
    let items: Vec<(&[Fq4], &mut [core::mem::MaybeUninit<Fq4>])> = src[..4 * body_pairs]
        .chunks(chunk_pairs * 4)
        .zip(dst[..2 * body_pairs].chunks_mut(chunk_pairs * 2))
        .collect();
    let partials = crate::pool::par_map_items(workers, items, |_, (s, d)| eval_chunk(s, d));
    let mut tot = [Fq4::ZERO; 3];
    for p in partials {
        tot[0] = tot[0].add(p[0]);
        tot[1] = tot[1].add(p[1]);
        tot[2] = tot[2].add(p[2]);
    }
    tot
}

/// Fused fold of `src[0..4*body_pairs]` by `r` into `dst[0..2*body_pairs]` together with
/// evaluating the quadratic body sums `[sum y0^2, sum y1^2, sum (y1 - y0)^2]` on `dst`.
fn fold_and_eval_body_quad_par(
    src: &[Fq4],
    dst: &mut [Fq4],
    r: Fq4,
    body_pairs: usize,
    threads: usize,
) -> [Fq4; 3] {
    if body_pairs == 0 {
        return [Fq4::ZERO; 3];
    }
    debug_assert!(src.len() >= 4 * body_pairs);
    debug_assert!(dst.len() >= 2 * body_pairs);

    let eval_chunk = |s: &[Fq4], d: &mut [Fq4]| -> [Fq4; 3] {
        let pairs = d.len() / 2;
        let mut q0 = Fq4::ZERO;
        let mut q1 = Fq4::ZERO;
        let mut d2 = Fq4::ZERO;
        for j in 0..pairs {
            let s0 = s[4 * j];
            let s1 = s[4 * j + 1];
            let s2 = s[4 * j + 2];
            let s3 = s[4 * j + 3];
            let y0 = s0.add(r.mul(s1.sub(s0)));
            let y1 = s2.add(r.mul(s3.sub(s2)));
            d[2 * j] = y0;
            d[2 * j + 1] = y1;
            let diff = y1.sub(y0);
            q0 = q0.add(y0.square());
            q1 = q1.add(y1.square());
            d2 = d2.add(diff.square());
        }
        [q0, q1, d2]
    };

    let workers = threads.max(1).min((body_pairs / NORM_PAR_PAIRS).max(1));
    if workers <= 1 {
        return eval_chunk(&src[..4 * body_pairs], &mut dst[..2 * body_pairs]);
    }
    let chunk_pairs = crate::pool::split_len(body_pairs, workers);
    let items: Vec<(&[Fq4], &mut [Fq4])> = src[..4 * body_pairs]
        .chunks(chunk_pairs * 4)
        .zip(dst[..2 * body_pairs].chunks_mut(chunk_pairs * 2))
        .collect();
    let partials = crate::pool::par_map_items(workers, items, |_, (s, d)| eval_chunk(s, d));
    let mut tot = [Fq4::ZERO; 3];
    for p in partials {
        tot[0] = tot[0].add(p[0]);
        tot[1] = tot[1].add(p[1]);
        tot[2] = tot[2].add(p[2]);
    }
    tot
}

/// Evaluate the single dense cubic pair `(y0, a0, b0)` and `(y1, a1, b1)`.
#[inline]
fn eval_single_dense_cubic_pair(
    y0: Fq4,
    a0: Fq4,
    b0: Fq4,
    y1: Fq4,
    a1: Fq4,
    b1: Fq4,
) -> [Fq4; 4] {
    let dy = y1.sub(y0);
    let da = a1.sub(a0);
    let db = b1.sub(b0);

    let y2 = y1.add(dy);
    let a2 = a1.add(da);
    let b2 = b1.add(db);

    let y3 = y2.add(dy);
    let a3 = a2.add(da);
    let b3 = b2.add(db);

    [
        y0.mul(a0.mul(y0).add(b0)),
        y1.mul(a1.mul(y1).add(b1)),
        y2.mul(a2.mul(y2).add(b2)),
        y3.mul(a3.mul(y3).add(b3)),
    ]
}

/// Fold a dense `Fq4` table of length `active_len` (treating index `active_len` as `0` if odd)
/// along the LSB variable with challenge `r`, parallelizing when `pairs >= NORM_PAR_PAIRS`.
fn fold_padded_par(table: &mut Vec<Fq4>, r: Fq4, threads: usize) {
    let len = table.len();
    let pairs = len.div_ceil(2);
    let workers = threads.max(1).min(pairs / NORM_PAR_PAIRS);
    if workers <= 1 {
        fold_padded_in_place(table, r);
        return;
    }
    let mut next = vec![Fq4::ZERO; pairs];
    let one_minus_r = Fq4::ONE.sub(r);
    let src = table.as_slice();
    let chunk = crate::pool::split_len(pairs, workers);
    crate::pool::par_chunks_mut(workers, &mut next, chunk, |w, dst_chunk| {
        let j_lo = w * chunk;
        for (off, slot) in dst_chunk.iter_mut().enumerate() {
            let j = j_lo + off;
            let i0 = 2 * j;
            let a = src[i0];
            let i1 = i0 + 1;
            *slot = if i1 < len {
                a.add(r.mul(src[i1].sub(a)))
            } else {
                a.mul(one_minus_r)
            };
        }
    });
    *table = next;
}

/// Fold a dense `Fq4` table of length `active_len` (treating index `active_len` as `0` if odd)
/// in place along the LSB variable with challenge `r`.
fn fold_padded_in_place(table: &mut Vec<Fq4>, r: Fq4) {
    let len = table.len();
    let pairs = len.div_ceil(2);
    let one_minus_r = Fq4::ONE.sub(r);
    for j in 0..pairs {
        let a = table[2 * j];
        let idx1 = 2 * j + 1;
        table[j] = if idx1 < len {
            a.add(r.mul(table[idx1].sub(a)))
        } else {
            a.mul(one_minus_r)
        };
    }
    table.truncate(pairs);
}

fn prove_exact_norm_cubic_inner(
    y: NormWitnessSlice<'_>,
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    tr: &mut Transcript,
    threads: usize,
) -> (ExactNormSumcheckProof, ExactNormProverFinal) {
    prove_exact_norm_cubic_inner_opts(y, num_vars, beta, mask, tr, threads, NormProveOpts::from_env())
}

/// Same-output implementation choices of the `SC_norm` prover, each with a runtime switch.
#[derive(Clone, Copy, Debug)]
struct NormProveOpts {
    /// Fused fold of the first three rounds with Round-3 evaluation (`STELE_SC_NORM_FAST`).
    fast: bool,
    /// Folded tables allocated as zero pages that the folding workers fault in, instead of a
    /// serial zero fill by the calling thread (`STELE_SC_NORM_CALLOC`).
    zeroed: bool,
    /// Folded tables allocated uninitialized and first-touched directly by the parallel folding
    /// workers (`STELE_LIFTS_ALLOC_PAR`).
    par_alloc: bool,
    /// Integer sums of rounds 0, 1 and 2 of an `i16` witness derived from one pass of second
    /// moments over 8-coefficient groups instead of three passes (`STELE_SC_NORM_AVX2`).
    moments: bool,
}

impl NormProveOpts {
    fn from_env() -> Self {
        Self {
            fast: sc_norm_fast_enabled(),
            zeroed: sc_norm_calloc_enabled(),
            par_alloc: crate::pool::lifts_alloc_par_enabled(),
            moments: sc_norm_moments_enabled(),
        }
    }
}

/// Whether the single-pass second-moment kernel replaces the three integer passes of rounds
/// 0, 1 and 2: default on x86-64 hosts with AVX2 (`vpmuldq` kernel); `STELE_SC_NORM_AVX2=0`
/// restores the per-round passes (identical proofs).
fn sc_norm_moments_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    crate::simd::avx2_allowed()
        && *ON.get_or_init(|| !matches!(std::env::var("STELE_SC_NORM_AVX2").ok().as_deref(), Some("0")))
}

/// Number of distinct products `y_a * y_b` (`a <= b < 8`) of one 8-coefficient group.
const NORM_MOMENTS: usize = 36;

/// Index of `(a, b)` (any order, both `< 8`) in the upper-triangular moment array.
#[inline]
const fn norm_moment_idx(a: usize, b: usize) -> usize {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    lo * 8 - lo * (lo + 1) / 2 + hi
}

/// Second moments `sum y[8g + a] * y[8g + b]` over every 8-coefficient group `g` of the rings
/// `y[col_lo..col_hi]`, portable form. Products are below `2^30` in absolute value, so the
/// `i64` sums are exact for fewer than `2^33` groups.
fn norm_moments8_range_scalar(y: &[[i16; D]], col_lo: usize, col_hi: usize) -> [i64; NORM_MOMENTS] {
    let mut m = [0i64; NORM_MOMENTS];
    for poly in &y[col_lo..col_hi] {
        for g in 0..(D / 8) {
            let t: [i64; 8] = std::array::from_fn(|k| poly[g * 8 + k] as i64);
            let mut idx = 0usize;
            for a in 0..8 {
                for b in a..8 {
                    m[idx] += t[a] * t[b];
                    idx += 1;
                }
            }
        }
    }
    m
}

/// AVX2 form of [`norm_moments8_range_scalar`]: each group is widened to eight `i32` lanes and
/// multiplied with its rotations by `0..=4` lanes through `vpmuldq` (even and odd lanes), which
/// covers every unordered pair of the group once (rotation `4` twice, of which half is kept).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn norm_moments8_range_avx2(y: &[[i16; D]], col_lo: usize, col_hi: usize) -> [i64; NORM_MOMENTS] {
    use core::arch::x86_64::*;
    let rot1 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    let rot2 = _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1);
    let rot3 = _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2);
    let rot4 = _mm256_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3);
    let mut ae = [_mm256_setzero_si256(); 5];
    let mut ao = [_mm256_setzero_si256(); 5];
    for poly in &y[col_lo..col_hi] {
        let base = poly.as_ptr();
        for g in 0..(D / 8) {
            // SAFETY: group `g` is 8 contiguous `i16` (16 bytes) inside `poly`.
            let x = _mm256_cvtepi16_epi32(unsafe {
                _mm_loadu_si128(base.add(g * 8) as *const __m128i)
            });
            let xo = _mm256_srli_epi64::<32>(x);
            ae[0] = _mm256_add_epi64(ae[0], _mm256_mul_epi32(x, x));
            ao[0] = _mm256_add_epi64(ao[0], _mm256_mul_epi32(xo, xo));
            let r1 = _mm256_permutevar8x32_epi32(x, rot1);
            ae[1] = _mm256_add_epi64(ae[1], _mm256_mul_epi32(x, r1));
            ao[1] = _mm256_add_epi64(ao[1], _mm256_mul_epi32(xo, _mm256_srli_epi64::<32>(r1)));
            let r2 = _mm256_permutevar8x32_epi32(x, rot2);
            ae[2] = _mm256_add_epi64(ae[2], _mm256_mul_epi32(x, r2));
            ao[2] = _mm256_add_epi64(ao[2], _mm256_mul_epi32(xo, _mm256_srli_epi64::<32>(r2)));
            let r3 = _mm256_permutevar8x32_epi32(x, rot3);
            ae[3] = _mm256_add_epi64(ae[3], _mm256_mul_epi32(x, r3));
            ao[3] = _mm256_add_epi64(ao[3], _mm256_mul_epi32(xo, _mm256_srli_epi64::<32>(r3)));
            let r4 = _mm256_permutevar8x32_epi32(x, rot4);
            ae[4] = _mm256_add_epi64(ae[4], _mm256_mul_epi32(x, r4));
            ao[4] = _mm256_add_epi64(ao[4], _mm256_mul_epi32(xo, _mm256_srli_epi64::<32>(r4)));
        }
    }
    let mut m = [0i64; NORM_MOMENTS];
    for k in 0..5 {
        let mut ev = [0i64; 4];
        let mut od = [0i64; 4];
        // SAFETY: both arrays hold four `i64` (32 bytes).
        unsafe {
            _mm256_storeu_si256(ev.as_mut_ptr() as *mut __m256i, ae[k]);
            _mm256_storeu_si256(od.as_mut_ptr() as *mut __m256i, ao[k]);
        }
        for j in 0..4 {
            for (i, v) in [(2 * j, ev[j]), (2 * j + 1, od[j])] {
                // Rotation 4 pairs lane `i` with lane `i + 4` twice; keep lanes `i < 4`.
                if k == 4 && i >= 4 {
                    continue;
                }
                m[norm_moment_idx(i, (i + k) % 8)] += v;
            }
        }
    }
    m
}

/// Second moments of the rings `y[col_lo..col_hi]` (see [`norm_moments8_range_scalar`]),
/// through the AVX2 kernel when the host has AVX2.
fn norm_moments8_range(y: &[[i16; D]], col_lo: usize, col_hi: usize) -> [i64; NORM_MOMENTS] {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_allowed() {
        // SAFETY: AVX2 support was verified above.
        return unsafe { norm_moments8_range_avx2(y, col_lo, col_hi) };
    }
    norm_moments8_range_scalar(y, col_lo, col_hi)
}

/// Integer body sums of rounds 0, 1 and 2 (exactly as [`norm_round0_body_range`],
/// [`norm_round1_body_range`] and [`norm_round2_body_range`] return them) from the second
/// moments `m` of the same rings.
///
/// With `n(a, b)` the moment of positions `a, b` of a group: round 0 pairs `(2j, 2j + 1)` give
/// `S00 = sum y0^2`, `S11 = sum y1^2`, `S01 = sum y0 y1`, and `(2 y1 - y0)^2`, `(3 y1 - 2 y0)^2`
/// expand into them; round 1 quads at offsets `0` and `4` give `M(i, j) = n(i, j) + n(4+i, 4+j)`;
/// round 2 uses `n` directly, with `d = v - u` expanded bilinearly.
fn norm_round_sums_from_moments(m: &[i64; NORM_MOMENTS]) -> ([u128; 4], [i128; 9], [i128; 30]) {
    let n = |a: usize, b: usize| m[norm_moment_idx(a, b)] as i128;

    let s00 = n(0, 0) + n(2, 2) + n(4, 4) + n(6, 6);
    let s11 = n(1, 1) + n(3, 3) + n(5, 5) + n(7, 7);
    let s01 = n(0, 1) + n(2, 3) + n(4, 5) + n(6, 7);
    let r0 = [
        s00 as u128,
        s11 as u128,
        (s00 - 4 * s01 + 4 * s11) as u128,
        (4 * s00 - 12 * s01 + 9 * s11) as u128,
    ];

    let q = |i: usize, j: usize| n(i, j) + n(4 + i, 4 + j);
    let r1 = [
        q(0, 0),
        q(0, 1) - q(0, 0),
        q(1, 1) - 2 * q(0, 1) + q(0, 0),
        q(2, 2),
        q(2, 3) - q(2, 2),
        q(3, 3) - 2 * q(2, 3) + q(2, 2),
        q(2, 2) - 2 * q(0, 2) + q(0, 0),
        2 * q(0, 2) - q(1, 2) - q(2, 2) + q(2, 3) - q(0, 0) + q(0, 1) - q(0, 3),
        q(0, 0) + q(1, 1) + q(2, 2) + q(3, 3) - 2 * q(0, 1) - 2 * q(0, 2) + 2 * q(0, 3)
            + 2 * q(1, 2)
            - 2 * q(1, 3)
            - 2 * q(2, 3),
    ];

    let mut r2 = [0i128; 30];
    let mut idx = 0usize;
    for i in 0..4 {
        for j in i..4 {
            r2[idx] = n(i, j);
            r2[10 + idx] = n(4 + i, 4 + j);
            r2[20 + idx] = n(4 + i, 4 + j) - n(4 + i, j) - n(i, 4 + j) + n(i, j);
            idx += 1;
        }
    }
    (r0, r1, r2)
}

/// Round 0, 1 and 2 body sums of an `i16` witness from one parallel second-moment pass.
fn norm_round012_body_sums_par(
    y: &[[i16; D]],
    body_rings: usize,
    threads: usize,
) -> ([u128; 4], [i128; 9], [i128; 30]) {
    let workers = threads.min((body_rings / 128).max(1));
    let mut tot = [0i64; NORM_MOMENTS];
    if workers <= 1 {
        tot = norm_moments8_range(y, 0, body_rings);
    } else {
        for p in crate::pool::par_map_range(workers, body_rings, |lo, hi| norm_moments8_range(y, lo, hi)) {
            for t in 0..NORM_MOMENTS {
                tot[t] += p[t];
            }
        }
    }
    norm_round_sums_from_moments(&tot)
}

/// Whether the folded `SC_norm` tables use zero-page allocation (`STELE_SC_NORM_CALLOC=0`
/// restores the serial zero fill; identical proofs).
fn sc_norm_calloc_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("STELE_SC_NORM_CALLOC").ok().as_deref(), Some("0")))
}

/// `n` zero elements of `F_{q^4}` (zero pages when `zeroed`, otherwise a serial fill).
fn zero_fq4_table(n: usize, zeroed: bool) -> Vec<Fq4> {
    if zeroed {
        // SAFETY: `Fq4` is four canonical base-field limbs; all-zero bytes are `Fq4::ZERO`.
        unsafe { crate::pool::zeroed_vec(n) }
    } else {
        vec![Fq4::ZERO; n]
    }
}

/// View an initialized `Vec<Fq4>` as `Vec<MaybeUninit<Fq4>>` with zero copies so the fused
/// writer loop handles uninitialized, zero-page, and serially zeroed buffers identically.
#[inline]
fn fq4_vec_as_uninit(v: Vec<Fq4>) -> Vec<core::mem::MaybeUninit<Fq4>> {
    let mut md = core::mem::ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<Fq4>` is `#[repr(transparent)]` with identical layout to `Fq4`.
    unsafe {
        Vec::from_raw_parts(
            md.as_mut_ptr() as *mut core::mem::MaybeUninit<Fq4>,
            md.len(),
            md.capacity(),
        )
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn prove_exact_norm_cubic_inner_impl(
    y: NormWitnessSlice<'_>,
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    tr: &mut Transcript,
    threads: usize,
    use_fast: bool,
    par_alloc: bool,
) -> (ExactNormSumcheckProof, ExactNormProverFinal) {
    let opts = NormProveOpts { fast: use_fast, par_alloc, ..NormProveOpts::from_env() };
    prove_exact_norm_cubic_inner_opts(y, num_vars, beta, mask, tr, threads, opts)
}

fn prove_exact_norm_cubic_inner_opts(
    y: NormWitnessSlice<'_>,
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    tr: &mut Transcript,
    threads: usize,
    opts: NormProveOpts,
) -> (ExactNormSumcheckProof, ExactNormProverFinal) {
    let use_fast = opts.fast;
    let par_alloc = opts.par_alloc;
    let num_ring_elems = y.len();
    assert!(num_ring_elems >= 1, "exact-norm witness must have at least 1 ring element");
    assert!(
        num_vars >= 6 && num_vars < usize::BITS as usize,
        "num_vars must lie in [6, usize::BITS)"
    );
    assert!(
        num_ring_elems
            .checked_mul(D)
            .is_some_and(|n| n <= (1usize << num_vars)),
        "64 * num_ring_elems exceeds 2^num_vars"
    );
    let beta_sq = (beta as u128) * (beta as u128);
    assert!(
        beta_sq < P as u128,
        "beta^2 must be strictly less than P for exact-norm sum-check"
    );
    assert_eq!(mask.num_vars(), num_vars, "mask.num_vars() must equal num_vars");
    assert!(mask.is_canonical(), "mask contains non-canonical limbs");

    let threads = threads.max(1);
    let body_rings = num_ring_elems - 1;

    // 1. Absorb header, squeeze gamma, send/absorb G_norm, squeeze nonzero rho.
    absorb_exact_norm_header(tr, num_ring_elems, num_vars, beta);
    let gamma = tr.challenge_fq4(SC_NORM_GAMMA_LABEL);
    let mask_sum = mask.total_sum();
    tr.absorb_ext(mask_sum);
    let rho = tr.challenge_fq4_nonzero(SC_NORM_RHO_LABEL);

    // 2. Initialize slack-block selector tables (length 64) and mask running prefix/suffix state.
    let mut a_slack = Vec::with_capacity(D);
    let mut b_slack = Vec::with_capacity(D);
    for k in 0..NORM_SLACK_BITS {
        a_slack.push(gamma);
        b_slack.push(Fq4::from_u64(1u64 << k).sub(gamma));
    }
    for _ in NORM_SLACK_BITS..D {
        a_slack.push(Fq4::ONE);
        b_slack.push(Fq4::ZERO);
    }

    let mut mask_prefix = mask.c0;
    let mut mask_suffix = Fq4::ZERO;
    for i in 1..num_vars {
        let c = mask.coeffs[i];
        mask_suffix = mask_suffix.add(c[0]).add(c[1]).add(c[2]);
    }

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut sigma = Vec::with_capacity(num_vars);

    // ------------------------------------------------------------------------
    // Round 0: integer-domain pass over body rings + 64-entry slack ring.
    // ------------------------------------------------------------------------
    // One second-moment pass yields the integer sums of rounds 0, 1 and 2 at once.
    let moment_sums = match (&y, opts.moments && body_rings > 0) {
        (NormWitnessSlice::I16(slice), true) => Some(norm_round012_body_sums_par(slice, body_rings, threads)),
        _ => None,
    };

    let body_sums_u128 = if body_rings == 0 {
        [0u128; 4]
    } else if let Some((s0, _, _)) = &moment_sums {
        *s0
    } else {
        let workers = threads.min((body_rings / 256).max(1));
        if workers <= 1 {
            norm_round0_body_range(&y, 0, body_rings)
        } else {
            let y_ref = &y;
            let partials = crate::pool::par_map_range(workers, body_rings, |lo, hi| {
                norm_round0_body_range(y_ref, lo, hi)
            });
            let mut tot = [0u128; 4];
            for p in partials {
                for t in 0..4 {
                    tot[t] += p[t];
                }
            }
            tot
        }
    };

    let mut f0 = [
        Fq4::from_base(F(reduce128_pub(body_sums_u128[0]))),
        Fq4::from_base(F(reduce128_pub(body_sums_u128[1]))),
        Fq4::from_base(F(reduce128_pub(body_sums_u128[2]))),
        Fq4::from_base(F(reduce128_pub(body_sums_u128[3]))),
    ];

    // Add single slack ring element (col = body_rings, 32 pairs).
    let mut y_slack = Vec::with_capacity(D);
    for k in 0..D {
        y_slack.push(Fq4::from_base(signed_i64_to_f(y.coeff_i64(body_rings, k))));
    }
    let slack_ev0 = norm_dense_cubic_range(&y_slack, &a_slack, &b_slack, D, 0, D / 2);
    for t in 0..4 {
        f0[t] = f0[t].add(slack_ev0[t]);
    }

    let g0 = mask.round_evals(0, mask_prefix, mask_suffix);
    let h0 = [
        f0[0].add(rho.mul(g0[0])),
        f0[1].add(rho.mul(g0[1])),
        f0[2].add(rho.mul(g0[2])),
        f0[3].add(rho.mul(g0[3])),
    ];
    tr.absorb_cubic_round_poly_ext(&h0);
    let r0 = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
    round_polys.push([h0[0], h0[2], h0[3]]);
    sigma.push(r0);

    // Advance mask prefix/suffix for round 0 -> 1.
    {
        let c = mask.coeffs[0];
        let r2 = r0.square();
        let r3 = r2.mul(r0);
        mask_prefix = mask_prefix
            .add(c[0].mul(r0))
            .add(c[1].mul(r2))
            .add(c[2].mul(r3));
        if num_vars > 1 {
            let cn = mask.coeffs[1];
            mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
        }
    }

    // Fold only the 64-entry slack block; body rings remain in integer domain through rounds 1 & 2.
    fold_field_in_place(&mut y_slack, r0);
    fold_field_in_place(&mut a_slack, r0);
    fold_field_in_place(&mut b_slack, r0);

    // ------------------------------------------------------------------------
    // Round 1: pure-integer body evaluation directly on `y` (no 40 MB Fq4 table).
    // ------------------------------------------------------------------------
    let r1 = {
        let body_s1 = if body_rings == 0 {
            [0i128; 9]
        } else if let Some((_, s1, _)) = &moment_sums {
            *s1
        } else {
            let workers = threads.min((body_rings / 128).max(1));
            if workers <= 1 {
                norm_round1_body_range(&y, 0, body_rings)
            } else {
                let y_ref = &y;
                let partials = crate::pool::par_map_range(workers, body_rings, |lo, hi| {
                    norm_round1_body_range(y_ref, lo, hi)
                });
                let mut tot = [0i128; 9];
                for p in partials {
                    for t in 0..9 {
                        tot[t] += p[t];
                    }
                }
                tot
            }
        };

        let r0_two = r0.add(r0);
        let r0_sq = r0.square();
        let q0 = Fq4::from_base(signed_i128_to_f(body_s1[0]))
            .add(r0_two.mul_f(signed_i128_to_f(body_s1[1])))
            .add(r0_sq.mul_f(signed_i128_to_f(body_s1[2])));
        let q1 = Fq4::from_base(signed_i128_to_f(body_s1[3]))
            .add(r0_two.mul_f(signed_i128_to_f(body_s1[4])))
            .add(r0_sq.mul_f(signed_i128_to_f(body_s1[5])));
        let d2 = Fq4::from_base(signed_i128_to_f(body_s1[6]))
            .add(r0_two.mul_f(signed_i128_to_f(body_s1[7])))
            .add(r0_sq.mul_f(signed_i128_to_f(body_s1[8])));

        let mut f_ev = finish_cubic_bool(q0, q1, d2);
        let slack_ev = norm_dense_cubic_range(&y_slack, &a_slack, &b_slack, 32, 0, 16);
        for t in 0..4 {
            f_ev[t] = f_ev[t].add(slack_ev[t]);
        }

        let g_ev = mask.round_evals(1, mask_prefix, mask_suffix);
        let h_ev = [
            f_ev[0].add(rho.mul(g_ev[0])),
            f_ev[1].add(rho.mul(g_ev[1])),
            f_ev[2].add(rho.mul(g_ev[2])),
            f_ev[3].add(rho.mul(g_ev[3])),
        ];
        tr.absorb_cubic_round_poly_ext(&h_ev);
        let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
        round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
        sigma.push(r);

        let c = mask.coeffs[1];
        let r2 = r.square();
        let r3 = r2.mul(r);
        mask_prefix = mask_prefix
            .add(c[0].mul(r))
            .add(c[1].mul(r2))
            .add(c[2].mul(r3));
        if 2 < num_vars {
            let cn = mask.coeffs[2];
            mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
        }

        fold_field_in_place(&mut y_slack, r);
        fold_field_in_place(&mut a_slack, r);
        fold_field_in_place(&mut b_slack, r);
        r
    };

    // ------------------------------------------------------------------------
    // Round 2: pure-integer body evaluation directly on `y` (no 20 MB Fq4 table).
    // ------------------------------------------------------------------------
    let r2 = {
        let body_s2 = if body_rings == 0 {
            [0i128; 30]
        } else if let Some((_, _, s2)) = &moment_sums {
            *s2
        } else {
            let workers = threads.min((body_rings / 128).max(1));
            if workers <= 1 {
                norm_round2_body_range(&y, 0, body_rings)
            } else {
                let y_ref = &y;
                let partials = crate::pool::par_map_range(workers, body_rings, |lo, hi| {
                    norm_round2_body_range(y_ref, lo, hi)
                });
                let mut tot = [0i128; 30];
                for p in partials {
                    for t in 0..30 {
                        tot[t] += p[t];
                    }
                }
                tot
            }
        };

        let w4 = eq_table_ext(&[r0, r1]);
        let mut ww = [Fq4::ZERO; 10];
        let mut idx = 0usize;
        for i in 0..4 {
            for j in i..4 {
                ww[idx] = if i == j {
                    w4[i].square()
                } else {
                    let p = w4[i].mul(w4[j]);
                    p.add(p)
                };
                idx += 1;
            }
        }
        let mut q0 = Fq4::ZERO;
        let mut q1 = Fq4::ZERO;
        let mut d2 = Fq4::ZERO;
        for t in 0..10 {
            q0 = q0.add(ww[t].mul_f(signed_i128_to_f(body_s2[t])));
            q1 = q1.add(ww[t].mul_f(signed_i128_to_f(body_s2[10 + t])));
            d2 = d2.add(ww[t].mul_f(signed_i128_to_f(body_s2[20 + t])));
        }

        let mut f_ev = finish_cubic_bool(q0, q1, d2);
        let slack_ev = norm_dense_cubic_range(&y_slack, &a_slack, &b_slack, 16, 0, 8);
        for t in 0..4 {
            f_ev[t] = f_ev[t].add(slack_ev[t]);
        }

        let g_ev = mask.round_evals(2, mask_prefix, mask_suffix);
        let h_ev = [
            f_ev[0].add(rho.mul(g_ev[0])),
            f_ev[1].add(rho.mul(g_ev[1])),
            f_ev[2].add(rho.mul(g_ev[2])),
            f_ev[3].add(rho.mul(g_ev[3])),
        ];
        tr.absorb_cubic_round_poly_ext(&h_ev);
        let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
        round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
        sigma.push(r);

        let c = mask.coeffs[2];
        let r2_sq = r.square();
        let r2_cu = r2_sq.mul(r);
        mask_prefix = mask_prefix
            .add(c[0].mul(r))
            .add(c[1].mul(r2_sq))
            .add(c[2].mul(r2_cu));
        if 3 < num_vars {
            let cn = mask.coeffs[3];
            mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
        }

        fold_field_in_place(&mut y_slack, r);
        fold_field_in_place(&mut a_slack, r);
        fold_field_in_place(&mut b_slack, r);
        r
    };

    // Materialize `y_tab` once at 1/8 size (`8 * num_ring_elems` Fq4s) via 8-to-1 delayed-reduction fold.
    let mut last_full_poly = [Fq4::ZERO; 4];
    let (y_eval, a_coeff, b_coeff) = if use_fast {
        let mut y_cur_uninit = if par_alloc {
            crate::pool::alloc_uninit_vec::<Fq4>(num_ring_elems * (D / 8))
        } else {
            fq4_vec_as_uninit(zero_fq4_table(num_ring_elems * (D / 8), opts.zeroed))
        };
        let mut body_q_r3 = [Fq4::ZERO; 3];
        if body_rings > 0 {
            let w8 = eq_table_ext(&[r0, r1, r2]);
            let mut wc = [[0u64; 8]; 4];
            let mut bias = [F::ZERO; 4];
            for i in 0..8 {
                let limbs = w8[i].to_base_coeffs();
                for l in 0..4 {
                    wc[l][i] = limbs[l].0;
                }
            }
            for l in 0..4 {
                let sum_w: u128 = wc[l].iter().map(|&v| v as u128).sum();
                bias[l] = F(reduce128_pub(32768u128 * sum_w));
            }
            let body_dst = &mut y_cur_uninit[..body_rings * (D / 8)];
            let workers = threads.min((body_rings / 128).max(1));
            if workers <= 1 {
                body_q_r3 = norm_fold3_and_eval_r3_range(&y, 0, &wc, &bias, body_dst);
            } else {
                let chunk_cols = crate::pool::split_len(body_rings, workers);
                let y_ref = &y;
                let wc_ref = &wc;
                let bias_ref = &bias;
                let items: Vec<(usize, &mut [core::mem::MaybeUninit<Fq4>])> = body_dst
                    .chunks_mut(chunk_cols * (D / 8))
                    .enumerate()
                    .map(|(w, ch)| (w * chunk_cols, ch))
                    .collect();
                let partials = crate::pool::par_map_items(workers, items, |_, (col_lo, dst_chunk)| {
                    norm_fold3_and_eval_r3_range(y_ref, col_lo, wc_ref, bias_ref, dst_chunk)
                });
                for p in partials {
                    body_q_r3[0] = body_q_r3[0].add(p[0]);
                    body_q_r3[1] = body_q_r3[1].add(p[1]);
                    body_q_r3[2] = body_q_r3[2].add(p[2]);
                }
            }
        }
        for (dst, &val) in y_cur_uninit[body_rings * (D / 8)..].iter_mut().zip(y_slack.iter()) {
            dst.write(val);
        }
        // SAFETY: Both `0..body_rings * 8` and the trailing 8 slack entries were written above.
        let mut y_cur = unsafe { crate::pool::assume_init_vec(y_cur_uninit) };

        // Round 3: body_q already computed during fused fold3; evaluate slack and draw r3.
        let mut prev_r = {
            let mut f_ev = finish_cubic_bool(body_q_r3[0], body_q_r3[1], body_q_r3[2]);
            let slack_slice = &y_cur[body_rings * (D / 8)..];
            let slack_ev =
                norm_dense_cubic_range(slack_slice, &a_slack, &b_slack, D / 8, 0, D / 16);
            for t in 0..4 {
                f_ev[t] = f_ev[t].add(slack_ev[t]);
            }
            let g_ev = mask.round_evals(3, mask_prefix, mask_suffix);
            let h_ev = [
                f_ev[0].add(rho.mul(g_ev[0])),
                f_ev[1].add(rho.mul(g_ev[1])),
                f_ev[2].add(rho.mul(g_ev[2])),
                f_ev[3].add(rho.mul(g_ev[3])),
            ];
            tr.absorb_cubic_round_poly_ext(&h_ev);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
            last_full_poly = h_ev;
            sigma.push(r);

            let c = mask.coeffs[3];
            let r2 = r.square();
            let r3 = r2.mul(r);
            mask_prefix = mask_prefix
                .add(c[0].mul(r))
                .add(c[1].mul(r2))
                .add(c[2].mul(r3));
            if 4 < num_vars {
                let cn = mask.coeffs[4];
                mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
            }
            fold_field_in_place(&mut a_slack, r);
            fold_field_in_place(&mut b_slack, r);
            r
        };

        // Allocate a single reusable ping-pong buffer at half size for rounds 4..num_vars.
        // When `par_alloc` is enabled, Round 4 allocates it uninitialized and first-touches all
        // `num_ring_elems * 4` entries in parallel before converting it into `Vec<Fq4>`.
        let mut y_nxt_init: Option<Vec<Fq4>> = if par_alloc {
            None
        } else {
            Some(zero_fq4_table(num_ring_elems * (D / 16), opts.zeroed))
        };

        // Rounds 4..6: fused fold of previous round + quadratic body evaluation.
        for round in 4..6 {
            let block_len = D >> round; // 4, 2
            let block_pairs = block_len / 2;
            let body_pairs = body_rings * block_pairs;

            let (body_q, mut y_nxt) = if let Some(mut buf) = y_nxt_init.take() {
                let q = fold_and_eval_body_quad_par(&y_cur, &mut buf, prev_r, body_pairs, threads);
                let src_slack = &y_cur[body_rings * (2 * block_len)..];
                let dst_slack = &mut buf[body_rings * block_len..num_ring_elems * block_len];
                for j in 0..block_len {
                    let s0 = src_slack[2 * j];
                    dst_slack[j] = s0.add(prev_r.mul(src_slack[2 * j + 1].sub(s0)));
                }
                (q, buf)
            } else {
                debug_assert_eq!(round, 4);
                debug_assert_eq!(num_ring_elems * block_len, num_ring_elems * (D / 16));
                let mut buf = crate::pool::alloc_uninit_vec::<Fq4>(num_ring_elems * (D / 16));
                let q = fold_and_eval_body_quad_uninit_par(
                    &y_cur,
                    &mut buf,
                    prev_r,
                    body_pairs,
                    threads,
                );
                let src_slack = &y_cur[body_rings * (2 * block_len)..];
                let dst_slack = &mut buf[body_rings * block_len..num_ring_elems * block_len];
                for j in 0..block_len {
                    let s0 = src_slack[2 * j];
                    dst_slack[j].write(s0.add(prev_r.mul(src_slack[2 * j + 1].sub(s0))));
                }
                // SAFETY: Round 4 writes `2 * body_pairs = body_rings * 4` body slots plus
                // `block_len = 4` slack slots, covering all `num_ring_elems * 4` elements of `buf`.
                let buf = unsafe { crate::pool::assume_init_vec(buf) };
                (q, buf)
            };
            let dst_slack = &y_nxt[body_rings * block_len..num_ring_elems * block_len];

            let mut f_ev = finish_cubic_bool(body_q[0], body_q[1], body_q[2]);
            let slack_ev =
                norm_dense_cubic_range(dst_slack, &a_slack, &b_slack, block_len, 0, block_pairs);
            for t in 0..4 {
                f_ev[t] = f_ev[t].add(slack_ev[t]);
            }

            let g_ev = mask.round_evals(round, mask_prefix, mask_suffix);
            let h_ev = [
                f_ev[0].add(rho.mul(g_ev[0])),
                f_ev[1].add(rho.mul(g_ev[1])),
                f_ev[2].add(rho.mul(g_ev[2])),
                f_ev[3].add(rho.mul(g_ev[3])),
            ];
            tr.absorb_cubic_round_poly_ext(&h_ev);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
            last_full_poly = h_ev;
            sigma.push(r);

            let c = mask.coeffs[round];
            let r2 = r.square();
            let r3 = r2.mul(r);
            mask_prefix = mask_prefix
                .add(c[0].mul(r))
                .add(c[1].mul(r2))
                .add(c[2].mul(r3));
            if round + 1 < num_vars {
                let cn = mask.coeffs[round + 1];
                mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
            }

            std::mem::swap(&mut y_cur, &mut y_nxt);
            y_nxt_init = Some(y_nxt);
            fold_field_in_place(&mut a_slack, r);
            fold_field_in_place(&mut b_slack, r);
            prev_r = r;
        }
        let mut y_nxt = y_nxt_init.expect("rounds 4..6 always initialize y_nxt");

        debug_assert_eq!(a_slack.len(), 1);
        debug_assert_eq!(b_slack.len(), 1);
        let mut a_last = a_slack[0];
        let mut b_last = b_slack[0];
        let mut prev_len = num_ring_elems * 2;

        // Rounds 6..num_vars: fused fold of previous round + quadratic body evaluation.
        for round in 6..num_vars {
            let active_len = prev_len.div_ceil(2);
            let pairs = active_len.div_ceil(2);
            let body_pairs = pairs - 1;

            let body_q = fold_and_eval_body_quad_par(&y_cur, &mut y_nxt, prev_r, body_pairs, threads);
            let one_minus_prev = Fq4::ONE.sub(prev_r);
            for j in (2 * body_pairs)..active_len {
                let i0 = 2 * j;
                let a = y_cur[i0];
                let i1 = i0 + 1;
                y_nxt[j] = if i1 < prev_len {
                    a.add(prev_r.mul(y_cur[i1].sub(a)))
                } else {
                    a.mul(one_minus_prev)
                };
            }

            let mut f_ev = finish_cubic_bool(body_q[0], body_q[1], body_q[2]);
            let last_pair_ev = if active_len.is_multiple_of(2) {
                eval_single_dense_cubic_pair(
                    y_nxt[active_len - 2],
                    Fq4::ONE,
                    Fq4::ZERO,
                    y_nxt[active_len - 1],
                    a_last,
                    b_last,
                )
            } else {
                eval_single_dense_cubic_pair(
                    y_nxt[active_len - 1],
                    a_last,
                    b_last,
                    Fq4::ZERO,
                    Fq4::ZERO,
                    Fq4::ZERO,
                )
            };
            for t in 0..4 {
                f_ev[t] = f_ev[t].add(last_pair_ev[t]);
            }

            let g_ev = mask.round_evals(round, mask_prefix, mask_suffix);
            let h_ev = [
                f_ev[0].add(rho.mul(g_ev[0])),
                f_ev[1].add(rho.mul(g_ev[1])),
                f_ev[2].add(rho.mul(g_ev[2])),
                f_ev[3].add(rho.mul(g_ev[3])),
            ];
            tr.absorb_cubic_round_poly_ext(&h_ev);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
            last_full_poly = h_ev;
            sigma.push(r);

            let c = mask.coeffs[round];
            let r2 = r.square();
            let r3 = r2.mul(r);
            mask_prefix = mask_prefix
                .add(c[0].mul(r))
                .add(c[1].mul(r2))
                .add(c[2].mul(r3));
            if round + 1 < num_vars {
                let cn = mask.coeffs[round + 1];
                mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
            }

            std::mem::swap(&mut y_cur, &mut y_nxt);
            prev_len = active_len;
            prev_r = r;
            if active_len.is_multiple_of(2) {
                a_last = Fq4::ONE.add(r.mul(a_last.sub(Fq4::ONE)));
                b_last = r.mul(b_last);
            } else {
                let one_minus_r = Fq4::ONE.sub(r);
                a_last = a_last.mul(one_minus_r);
                b_last = b_last.mul(one_minus_r);
            }
        }

        debug_assert!(prev_len == 1 || prev_len == 2);
        let y_eval = if prev_len >= 2 {
            y_cur[0].add(prev_r.mul(y_cur[1].sub(y_cur[0])))
        } else {
            y_cur[0].mul(Fq4::ONE.sub(prev_r))
        };
        (y_eval, a_last, b_last)
    } else {
        let mut y_tab = zero_fq4_table(num_ring_elems * (D / 8), opts.zeroed);
        if body_rings > 0 {
            let w8 = eq_table_ext(&[r0, r1, r2]);
            let mut wc = [[0i128; 8]; 4];
            for i in 0..8 {
                let limbs = w8[i].to_base_coeffs();
                for l in 0..4 {
                    wc[l][i] = limbs[l].0 as i128;
                }
            }
            let body_dst = &mut y_tab[..body_rings * (D / 8)];
            let workers = threads.min((body_rings / 128).max(1));
            if workers <= 1 {
                norm_fold3_body_range_legacy(&y, 0, &wc, body_dst);
            } else {
                let chunk_cols = crate::pool::split_len(body_rings, workers);
                let y_ref = &y;
                let wc_ref = &wc;
                crate::pool::par_chunks_mut(workers, body_dst, chunk_cols * (D / 8), |w, dst_chunk| {
                    norm_fold3_body_range_legacy(y_ref, w * chunk_cols, wc_ref, dst_chunk);
                });
            }
        }
        y_tab[body_rings * (D / 8)..].copy_from_slice(&y_slack);

        // ------------------------------------------------------------------------
        // Rounds 3..6: body blocks still satisfy A = 1, B = 0 identically;
        // only the single slack block at the end uses (a_slack, b_slack).
        // ------------------------------------------------------------------------
        for round in 3..6 {
            let block_len = D >> round; // 8, 4, 2
            let block_pairs = block_len / 2;
            let body_pairs = body_rings * block_pairs;

            let body_q = if body_pairs == 0 {
                [Fq4::ZERO; 3]
            } else {
                let workers = threads.min((body_pairs / NORM_PAR_PAIRS).max(1));
                if workers <= 1 {
                    norm_body_quad_range(&y_tab, 0, body_pairs)
                } else {
                    let y_ref = &y_tab;
                    let partials = crate::pool::par_map_range(workers, body_pairs, |lo, hi| {
                        norm_body_quad_range(y_ref, lo, hi)
                    });
                    let mut tot = [Fq4::ZERO; 3];
                    for p in partials {
                        tot[0] = tot[0].add(p[0]);
                        tot[1] = tot[1].add(p[1]);
                        tot[2] = tot[2].add(p[2]);
                    }
                    tot
                }
            };

            let mut f_ev = finish_cubic_bool(body_q[0], body_q[1], body_q[2]);
            let slack_slice = &y_tab[body_rings * block_len..];
            let slack_ev =
                norm_dense_cubic_range(slack_slice, &a_slack, &b_slack, block_len, 0, block_pairs);
            for t in 0..4 {
                f_ev[t] = f_ev[t].add(slack_ev[t]);
            }

            let g_ev = mask.round_evals(round, mask_prefix, mask_suffix);
            let h_ev = [
                f_ev[0].add(rho.mul(g_ev[0])),
                f_ev[1].add(rho.mul(g_ev[1])),
                f_ev[2].add(rho.mul(g_ev[2])),
                f_ev[3].add(rho.mul(g_ev[3])),
            ];
            tr.absorb_cubic_round_poly_ext(&h_ev);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
            last_full_poly = h_ev;
            sigma.push(r);

            let c = mask.coeffs[round];
            let r2 = r.square();
            let r3 = r2.mul(r);
            mask_prefix = mask_prefix
                .add(c[0].mul(r))
                .add(c[1].mul(r2))
                .add(c[2].mul(r3));
            if round + 1 < num_vars {
                let cn = mask.coeffs[round + 1];
                mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
            }

            // Fold y_tab (exact even length = num_ring_elems * block_len) and slack selectors.
            fold_padded_par(&mut y_tab, r, threads);
            fold_field_in_place(&mut a_slack, r);
            fold_field_in_place(&mut b_slack, r);
        }

        // ------------------------------------------------------------------------
        // Rounds 6..num_vars: invariant `a[i] == 1, b[i] == 0` for all `i < active_len - 1`,
        // with only the single trailing slack element carrying `(a_last, b_last)`.
        // ------------------------------------------------------------------------
        debug_assert_eq!(y_tab.len(), num_ring_elems);
        debug_assert_eq!(a_slack.len(), 1);
        debug_assert_eq!(b_slack.len(), 1);

        let mut a_last = a_slack[0];
        let mut b_last = b_slack[0];

        for round in 6..num_vars {
            let active_len = y_tab.len();
            let pairs = active_len.div_ceil(2);
            let body_pairs = pairs - 1;

            let body_q = if body_pairs == 0 {
                [Fq4::ZERO; 3]
            } else {
                let workers = threads.min((body_pairs / NORM_PAR_PAIRS).max(1));
                if workers <= 1 {
                    norm_body_quad_range(&y_tab, 0, body_pairs)
                } else {
                    let y_ref = &y_tab;
                    let partials = crate::pool::par_map_range(workers, body_pairs, |lo, hi| {
                        norm_body_quad_range(y_ref, lo, hi)
                    });
                    let mut tot = [Fq4::ZERO; 3];
                    for p in partials {
                        tot[0] = tot[0].add(p[0]);
                        tot[1] = tot[1].add(p[1]);
                        tot[2] = tot[2].add(p[2]);
                    }
                    tot
                }
            };

            let mut f_ev = finish_cubic_bool(body_q[0], body_q[1], body_q[2]);
            let last_pair_ev = if active_len.is_multiple_of(2) {
                eval_single_dense_cubic_pair(
                    y_tab[active_len - 2],
                    Fq4::ONE,
                    Fq4::ZERO,
                    y_tab[active_len - 1],
                    a_last,
                    b_last,
                )
            } else {
                eval_single_dense_cubic_pair(
                    y_tab[active_len - 1],
                    a_last,
                    b_last,
                    Fq4::ZERO,
                    Fq4::ZERO,
                    Fq4::ZERO,
                )
            };
            for t in 0..4 {
                f_ev[t] = f_ev[t].add(last_pair_ev[t]);
            }

            let g_ev = mask.round_evals(round, mask_prefix, mask_suffix);
            let h_ev = [
                f_ev[0].add(rho.mul(g_ev[0])),
                f_ev[1].add(rho.mul(g_ev[1])),
                f_ev[2].add(rho.mul(g_ev[2])),
                f_ev[3].add(rho.mul(g_ev[3])),
            ];
            tr.absorb_cubic_round_poly_ext(&h_ev);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            round_polys.push([h_ev[0], h_ev[2], h_ev[3]]);
            last_full_poly = h_ev;
            sigma.push(r);

            let c = mask.coeffs[round];
            let r2 = r.square();
            let r3 = r2.mul(r);
            mask_prefix = mask_prefix
                .add(c[0].mul(r))
                .add(c[1].mul(r2))
                .add(c[2].mul(r3));
            if round + 1 < num_vars {
                let cn = mask.coeffs[round + 1];
                mask_suffix = mask_suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
            }

            fold_padded_par(&mut y_tab, r, threads);
            if active_len.is_multiple_of(2) {
                a_last = Fq4::ONE.add(r.mul(a_last.sub(Fq4::ONE)));
                b_last = r.mul(b_last);
            } else {
                let one_minus_r = Fq4::ONE.sub(r);
                a_last = a_last.mul(one_minus_r);
                b_last = b_last.mul(one_minus_r);
            }
        }

        debug_assert_eq!(y_tab.len(), 1);
        (y_tab[0], a_last, b_last)
    };

    let mask_eval = mask_prefix;
    let e_final = eval_deg3_ext(&last_full_poly, *sigma.last().unwrap());

    (
        ExactNormSumcheckProof { mask_sum, round_polys },
        ExactNormProverFinal {
            gamma,
            rho,
            sigma,
            e_final,
            a_coeff,
            b_coeff,
            y_eval,
            mask_eval,
        },
    )
}

/// Prove the Libra-masked exact-norm cubic sum-check `SC_norm` for an `i16` witness
/// `Y = (Y_body || x_slack)` using up to `threads` worker threads.
///
/// Proves `||Y_body||_2^2 + sum_{k=56..64} x_k^2 + sum_{k=0..56} 2^k x_k = beta^2` and
/// `x_k * (x_k - 1) = 0` for `k in 0..56` over `F_{q^4}`, returning the sum-check proof and
/// prover-side final evaluations for the subsequent 3-scalar Schnorr linearization.
pub fn prove_exact_norm_cubic_i16_with_threads(
    y: &[[i16; D]],
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    tr: &mut Transcript,
    threads: usize,
) -> (ExactNormSumcheckProof, ExactNormProverFinal) {
    prove_exact_norm_cubic_inner(NormWitnessSlice::I16(y), num_vars, beta, mask, tr, threads)
}

/// Prove the Libra-masked exact-norm cubic sum-check `SC_norm` for an `i32` witness
/// `Y = (Y_body || x_slack)` using up to `threads` worker threads.
pub fn prove_exact_norm_cubic_i32_with_threads(
    y: &[[i32; D]],
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    tr: &mut Transcript,
    threads: usize,
) -> (ExactNormSumcheckProof, ExactNormProverFinal) {
    prove_exact_norm_cubic_inner(NormWitnessSlice::I32(y), num_vars, beta, mask, tr, threads)
}

/// Verify the Libra-masked exact-norm cubic sum-check `SC_norm`.
///
/// Checks parameter validity, canonical limbs, and every round's sum invariant
/// `h_i(0) + h_i(1) == running` starting from `beta^2 + rho * G_norm`, evaluates the public
/// selectors `(I_sq, W_pow, I_bool)` at `sigma_norm` in `O(num_vars)`, and returns the
/// final claim to be discharged by the 3-scalar Schnorr linearization.
pub fn verify_exact_norm_cubic(
    proof: &ExactNormSumcheckProof,
    num_ring_elems: usize,
    num_vars: usize,
    beta: u64,
    tr: &mut Transcript,
) -> Option<ExactNormVerifierClaim> {
    if num_ring_elems == 0
        || num_vars < 6
        || num_vars >= usize::BITS as usize
        || proof.round_polys.len() != num_vars
        || !proof.mask_sum.is_canonical()
    {
        return None;
    }
    if !num_ring_elems
        .checked_mul(D)
        .is_some_and(|n| n <= (1usize << num_vars))
    {
        return None;
    }
    let beta_sq = (beta as u128) * (beta as u128);
    if beta_sq >= P as u128 {
        return None;
    }
    for poly in &proof.round_polys {
        if !poly.iter().all(|x| x.is_canonical()) {
            return None;
        }
    }

    absorb_exact_norm_header(tr, num_ring_elems, num_vars, beta);
    let gamma = tr.challenge_fq4(SC_NORM_GAMMA_LABEL);
    tr.absorb_ext(proof.mask_sum);
    let rho = tr.challenge_fq4_nonzero(SC_NORM_RHO_LABEL);

    let mut running = Fq4::from_u64(beta_sq as u64).add(rho.mul(proof.mask_sum));
    let mut sigma = Vec::with_capacity(num_vars);
    for poly in &proof.round_polys {
        let full = [poly[0], running.sub(poly[0]), poly[1], poly[2]];
        tr.absorb_cubic_round_poly_ext(&full);
        let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
        running = eval_deg3_ext(&full, r);
        sigma.push(r);
    }

    let (i_sq, w_pow, i_bool) = eval_norm_selectors_fq4(num_ring_elems, num_vars, &sigma);
    let a_coeff = i_sq.add(gamma.mul(i_bool));
    let b_coeff = w_pow.sub(gamma.mul(i_bool));

    Some(ExactNormVerifierClaim {
        gamma,
        rho,
        sigma,
        e_final: running,
        i_sq,
        w_pow,
        i_bool,
        a_coeff,
        b_coeff,
    })
}

/// Prove `SC_norm` followed immediately by its 3-scalar `Y`-Schnorr final-claim linearization
/// for an `i16` witness `Y = (Y_body || x_slack)`.
#[allow(clippy::too_many_arguments)]
pub fn prove_exact_norm_zk_i16_with_threads(
    y: &[[i16; D]],
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    schnorr_mask: &QuadSchnorrMask4,
    tr: &mut Transcript,
    threads: usize,
) -> (ExactNormZkProof, ExactNormProverFinal, Fq4) {
    let (sumcheck, final_info) =
        prove_exact_norm_cubic_i16_with_threads(y, num_vars, beta, mask, tr, threads);
    let (schnorr, chi) = prove_quad_schnorr(
        final_info.a_coeff,
        final_info.b_coeff,
        final_info.y_eval,
        schnorr_mask,
        tr,
        DOMAIN_NORM_SCHNORR,
    );
    (ExactNormZkProof { sumcheck, schnorr }, final_info, chi)
}

/// Prove `SC_norm` + 3-scalar `Y`-Schnorr for an `i16` witness using default thread parallelism.
pub fn prove_exact_norm_zk_i16(
    y: &[[i16; D]],
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    schnorr_mask: &QuadSchnorrMask4,
    tr: &mut Transcript,
) -> (ExactNormZkProof, ExactNormProverFinal, Fq4) {
    let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    prove_exact_norm_zk_i16_with_threads(y, num_vars, beta, mask, schnorr_mask, tr, threads)
}

/// Prove `SC_norm` followed immediately by its 3-scalar `Y`-Schnorr final-claim linearization
/// for an `i32` witness `Y = (Y_body || x_slack)`.
#[allow(clippy::too_many_arguments)]
pub fn prove_exact_norm_zk_i32_with_threads(
    y: &[[i32; D]],
    num_vars: usize,
    beta: u64,
    mask: &CubicUniSumMask4,
    schnorr_mask: &QuadSchnorrMask4,
    tr: &mut Transcript,
    threads: usize,
) -> (ExactNormZkProof, ExactNormProverFinal, Fq4) {
    let (sumcheck, final_info) =
        prove_exact_norm_cubic_i32_with_threads(y, num_vars, beta, mask, tr, threads);
    let (schnorr, chi) = prove_quad_schnorr(
        final_info.a_coeff,
        final_info.b_coeff,
        final_info.y_eval,
        schnorr_mask,
        tr,
        DOMAIN_NORM_SCHNORR,
    );
    (ExactNormZkProof { sumcheck, schnorr }, final_info, chi)
}

/// Verify `SC_norm` and its 3-scalar `Y`-Schnorr final-claim linearization, returning the combined
/// linear final claims to discharge against committed witness and mask openings.
pub fn verify_exact_norm_zk(
    proof: &ExactNormZkProof,
    num_ring_elems: usize,
    num_vars: usize,
    beta: u64,
    tr: &mut Transcript,
) -> Option<ExactNormZkFinalClaim> {
    let sumcheck = verify_exact_norm_cubic(&proof.sumcheck, num_ring_elems, num_vars, beta, tr)?;
    let schnorr = verify_quad_schnorr(
        &proof.schnorr,
        sumcheck.a_coeff,
        sumcheck.b_coeff,
        sumcheck.e_final,
        tr,
        DOMAIN_NORM_SCHNORR,
    )?;
    Some(ExactNormZkFinalClaim { sumcheck, schnorr })
}


#[cfg(test)]
mod tests {

    /// The NEON pair-block dot product equals the field-arithmetic definition, including the
    /// split of runs longer than `2^16 / span` and extreme limbs and column sums.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sc1_dot_pair_blocks_packed3_neon_matches_definition() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for &(span, run) in &[(2usize, 1usize), (2, 40000), (4, 33), (8, 9000), (16, 5)] {
            let col: Vec<u16> = (0..run * 2 * span).map(|i| if i % 11 == 0 { 765 } else { (next() % 766) as u16 }).collect();
            let tri: Vec<Fq4> = (0..run * 3 * span)
                .map(|i| {
                    let l = |v: u64| F(if i % 13 == 0 { crate::field::P - 1 } else { v % crate::field::P });
                    Fq4::from_base_coeffs(l(next()), l(next()), l(next()), l(next()))
                })
                .collect();
            let mut want = [Fq4::ZERO; 3];
            for k in 0..run {
                for i in 0..span {
                    let x = col[k * 2 * span + i] as u64;
                    let y = col[k * 2 * span + span + i] as u64;
                    let sc = [x, y, 2 * y + 765 - x];
                    for j in 0..3 {
                        want[j] = want[j].add(tri[k * 3 * span + 3 * i + j].mul_f(F(sc[j])));
                    }
                }
            }
            assert_eq!(sc1_dot_pair_blocks_packed3_neon(&col, &tri, span), want, "span={span} run={run}");
        }
    }
    use super::*;

    fn sample_f_vec(seed: &[u8], len: usize) -> Vec<F> {
        let mut xof = Shake256::new();
        xof.absorb(seed);
        (0..len).map(|_| F::sample_uniform(&mut xof)).collect()
    }

    fn make_statement_transcript(statement: &[u8]) -> Transcript {
        let mut tr = Transcript::new(b"test-statement");
        tr.absorb_bytes(b"statement", statement);
        tr
    }

    #[test]
    fn constants_and_eq_table_ext_identities() {
        assert_eq!(F(2).mul(TWO_INV), F::ONE);
        assert_eq!(F(6).mul(SIX_INV), F::ONE);
        assert_eq!(SIX_INV, F(3_074_457_344_902_430_715));

        for ell in 0..=8usize {
            let rho = sample_fq4_vec(format!("eq4-rho-{ell}").as_bytes(), ell);
            let tbl = eq_table_ext(&rho);
            assert_eq!(tbl.len(), 1 << ell);
            for idx in 0..(1usize << ell) {
                let mut prod = Fq4::ONE;
                for b in 0..ell {
                    let bit = (idx >> b) & 1;
                    let factor = if bit == 1 { rho[b] } else { Fq4::ONE.sub(rho[b]) };
                    prod = prod.mul(factor);
                }
                assert_eq!(tbl[idx], prod, "ell={ell} idx={idx}");
            }
            let g = sample_f_vec(format!("eq4-g-{ell}").as_bytes(), 1 << ell);
            let mut tr_p = make_statement_transcript(b"eq4-check");
            let (proof, challenges, f_folded, g_folded) =
                prove_product_mixed_ext(&tbl, &g, &mut tr_p);
            assert_eq!(f_folded, eq_eval_ext(&rho, &challenges), "ell={ell}");
            assert_eq!(g_folded, mle_eval_base_ext(&g, &challenges), "ell={ell}");
            assert_eq!(proof.claim, mle_eval_base_ext(&g, &rho), "ell={ell}");
            let mut tr_v = make_statement_transcript(b"eq4-check");
            assert_eq!(
                verify_product_with_evals_ext(&proof, ell, &mut tr_v, f_folded, g_folded),
                Some(challenges)
            );
        }
    }

    fn sample_fq4_vec(seed: &[u8], len: usize) -> Vec<Fq4> {
        let mut xof = Shake256::new();
        xof.absorb(seed);
        (0..len).map(|_| Fq4::sample_uniform(&mut xof)).collect()
    }

    #[test]
    fn fq4_sumcheck_completeness_and_tamper_rejection() {
        for ell in [0usize, 1, 4, 8] {
            let n = 1 << ell;
            let f = sample_fq4_vec(format!("fq4-f-{ell}").as_bytes(), n);
            let g = sample_f_vec(format!("fq4-g-{ell}").as_bytes(), n);

            let mut tr_p = make_statement_transcript(b"fq4-mixed");
            let (proof, ch_p, f_eval, g_eval) = prove_product_mixed_ext(&f, &g, &mut tr_p);

            let direct_sum = f
                .iter()
                .zip(g.iter())
                .fold(Fq4::ZERO, |acc, (&fi, &gi)| acc.add(fi.mul_f(gi)));
            assert_eq!(proof.claim, direct_sum);
            assert_eq!(f_eval, mle_eval_field(&f, &ch_p));
            assert_eq!(g_eval, mle_eval_base_ext(&g, &ch_p));

            let mut tr_v = make_statement_transcript(b"fq4-mixed");
            assert_eq!(
                verify_product_with_evals_ext(&proof, ell, &mut tr_v, f_eval, g_eval),
                Some(ch_p.clone())
            );

            // Tampering claim or any round polynomial in any of the 4 F_q components must fail.
            for delta in [Fq4::ONE, Fq4::U, Fq4::V, Fq4::UV] {
                let mut bad_claim = proof.clone();
                bad_claim.claim = bad_claim.claim.add(delta);
                let mut tr_bc = make_statement_transcript(b"fq4-mixed");
                assert!(
                    verify_product_with_evals_ext(&bad_claim, ell, &mut tr_bc, f_eval, g_eval)
                        .is_none()
                );
                if ell >= 1 {
                    let mut tr_bc2 = make_statement_transcript(b"fq4-mixed");
                    let accepted = match verify_sumcheck_ext(&bad_claim, ell, &mut tr_bc2) {
                        None => false,
                        Some((exp, ch)) => {
                            mle_eval_field(&f, &ch).mul(mle_eval_base_ext(&g, &ch)) == exp
                        }
                    };
                    assert!(!accepted, "Fq4 accepted tampered claim ell={ell} delta={delta:?}");
                }

                for round in 0..ell {
                    for t in 0..2 {
                        let mut bad = proof.clone();
                        bad.round_polys[round][t] = bad.round_polys[round][t].add(delta);
                        let mut tr_b = make_statement_transcript(b"fq4-mixed");
                        let accepted = match verify_sumcheck_ext(&bad, ell, &mut tr_b) {
                            None => false,
                            Some((exp, ch)) => {
                                mle_eval_field(&f, &ch).mul(mle_eval_base_ext(&g, &ch)) == exp
                            }
                        };
                        assert!(
                            !accepted,
                            "Fq4 accepted tampered ell={ell} round={round} t={t} delta={delta:?}"
                        );
                    }
                }
            }

            // Reject non-canonical limbs in claim or final evaluations.
            let mut nc_claim = proof.clone();
            nc_claim.claim.c1.c1 = F(P);
            let mut tr_nc = make_statement_transcript(b"fq4-mixed");
            assert!(verify_sumcheck_ext(&nc_claim, ell, &mut tr_nc).is_none());

            let mut tr_nf = make_statement_transcript(b"fq4-mixed");
            let mut bad_f_eval = f_eval;
            bad_f_eval.c1.c0 = F(P);
            assert!(verify_product_with_evals_ext(&proof, ell, &mut tr_nf, bad_f_eval, g_eval)
                .is_none());
        }
    }

    #[test]
    fn fq4_selection_sumcheck_matches_dense_across_edge_cases() {
        let cases: &[(usize, StridedSelection, usize)] = &[
            (0, StridedSelection { in_start: 0, in_stride: 1, row_len: 1, num_rows: 1 }, 1),
            (1, StridedSelection { in_start: 1, in_stride: 1, row_len: 1, num_rows: 1 }, 2),
            (2, StridedSelection { in_start: 1, in_stride: 2, row_len: 1, num_rows: 2 }, 4),
            (5, StridedSelection { in_start: 3, in_stride: 7, row_len: 5, num_rows: 4 }, 31),
            (6, StridedSelection { in_start: 5, in_stride: 11, row_len: 9, num_rows: 5 }, 60),
            (7, StridedSelection { in_start: 7, in_stride: 15, row_len: 13, num_rows: 7 }, 113),
            (12, StridedSelection { in_start: 19, in_stride: 111, row_len: 57, num_rows: 23 }, 3000),
            (11, StridedSelection { in_start: 0, in_stride: 63, row_len: 63, num_rows: 25 }, 1600),
        ];

        for (idx, &(num_vars, sel, g_len)) in cases.iter().enumerate() {
            let n = 1usize << num_vars;
            let m_w = sel.num_rows * sel.row_len;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut xof = Shake256::new();
            xof.absorb(format!("fq4-sel-case-{idx}").as_bytes());
            let mut g_bytes = vec![0u8; g_len];
            xof.squeeze(&mut g_bytes);

            let tau = sample_fq4_vec(format!("fq4-sel-tau-{idx}").as_bytes(), ell_w);

            // Build dense reference q_T and g_f tables.
            let eq = eq_table_ext(&tau);
            let mut q = vec![Fq4::ZERO; n];
            for dy in 0..sel.num_rows {
                let j_row = sel.in_start + dy * sel.in_stride;
                let k_row = dy * sel.row_len;
                q[j_row..j_row + sel.row_len].copy_from_slice(&eq[k_row..k_row + sel.row_len]);
            }
            let mut g_f = vec![F::ZERO; n];
            for (i, &b) in g_bytes.iter().enumerate() {
                g_f[i] = F(b as u64);
            }

            let mut tr_ref = make_statement_transcript(b"fq4-sel-ref");
            let (p_ref, ch_ref, f_ref, g_ref) = prove_product_mixed_ext(&q, &g_f, &mut tr_ref);

            let mut tr_s1 = make_statement_transcript(b"fq4-sel-ref");
            let (p_s1, ch_s1, (f_s1, g_s1), peak1) =
                prove_selection_u8_single_ext(sel, &tau, &g_bytes, num_vars, &mut tr_s1, 1);

            let mut tr_s4 = make_statement_transcript(b"fq4-sel-ref");
            let (p_s4, ch_s4, (f_s4, g_s4), peak4) =
                prove_selection_u8_single_ext(sel, &tau, &g_bytes, num_vars, &mut tr_s4, 4);

            assert_eq!(p_s1, p_ref, "Fq4 case {idx} proof mismatch");
            assert_eq!(ch_s1, ch_ref, "Fq4 case {idx} challenges mismatch");
            assert_eq!((f_s1, g_s1), (f_ref, g_ref), "Fq4 case {idx} evals mismatch");
            assert_eq!(p_s4, p_ref, "Fq4 case {idx} multithreaded proof mismatch");
            assert_eq!(ch_s4, ch_ref);
            assert_eq!((f_s4, g_s4), (f_ref, g_ref));

            let mut tr_v = make_statement_transcript(b"fq4-sel-ref");
            assert_eq!(
                verify_product_with_evals_ext(&p_s1, num_vars, &mut tr_v, f_s1, g_s1),
                Some(ch_s1)
            );

            let bound = selection_sumcheck_peak_table_bytes_ext::<Fq4>(num_vars, ell_w, 1);
            assert!(peak1 <= bound && peak4 <= bound);
            if num_vars > SELECTION_SWITCH_ROUND {
                let dense_full = n * core::mem::size_of::<Fq4>();
                assert!(peak1 < dense_full);
            }
        }

        // Single-pass Fq4 at 30 MP (ell_v = 27, ell_w = 25, reps = 1): exact 192 MiB.
        assert_eq!(
            selection_sumcheck_peak_table_bytes_ext::<Fq4>(27, 25, 1),
            192 * 1024 * 1024
        );
    }

    #[inline(never)]
    fn eq1_ref_fq4(ai: Fq4, bi: Fq4) -> Fq4 {
        let t0 = Fq4::ONE.sub(ai).mul(Fq4::ONE.sub(bi));
        let t1 = ai.mul(bi);
        t0.add(t1)
    }

    #[test]
    fn eq_eval_ext_fq4_matches_reference_across_lengths() {
        // Explicit regression vectors exercising multi-round Fq4 equality evaluation
        // (guards against AVX-512 EVEX-compression miscompilation on vectorized sign-bit masks).
        let a_reg = std::hint::black_box(vec![
            Fq4::from_base_coeffs(
                F(11405033845323949751),
                F(14771692954821123027),
                F(2439542831990823943),
                F(16607186898735309111),
            ),
            Fq4::from_base_coeffs(
                F(10818226283649543799),
                F(12165927755229096735),
                F(5221886017053876487),
                F(7756833818233524774),
            ),
            Fq4::from_base_coeffs(
                F(1362148308075442529),
                F(12161439277468565482),
                F(1512800476258105779),
                F(9077846195814385662),
            ),
        ]);
        let b_reg = std::hint::black_box(vec![
            Fq4::from_base_coeffs(
                F(4244328104661805269),
                F(5029045233947799773),
                F(12146231080261722868),
                F(9911648036330011325),
            ),
            Fq4::from_base_coeffs(
                F(8694768055826058256),
                F(8076771042886321250),
                F(10245901033301634530),
                F(4569462826459501815),
            ),
            Fq4::from_base_coeffs(
                F(7619301014473122334),
                F(3389254679534127383),
                F(13670842056744747255),
                F(10133719118729023850),
            ),
        ]);
        let expected_reg = Fq4::from_base_coeffs(
            F(1405843224827536214),
            F(712466672022496235),
            F(10686219350963147804),
            F(11606425319721292608),
        );
        assert_eq!(eq_eval_ext(&a_reg, &b_reg), expected_reg);

        let mut xof = Shake256::new();
        xof.absorb(b"eq-eval-ext-fq4-regression");
        for &len in &[0usize, 1, 2, 3, 4, 5, 8, 16, 27] {
            for trial in 0..8 {
                let a: Vec<Fq4> = (0..len).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let b: Vec<Fq4> = (0..len).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let a = std::hint::black_box(a);
                let b = std::hint::black_box(b);
                let got = eq_eval_ext(&a, &b);
                let mut ref_acc = Fq4::ONE;
                for i in 0..len {
                    ref_acc = std::hint::black_box(ref_acc).mul(eq1_ref_fq4(a[i], b[i]));
                }
                assert_eq!(got, ref_acc, "eq_eval_ext::<Fq4> mismatch at len={len} trial={trial}");
                if len <= 6 {
                    // Cross-check against full hypercube sum: sum_x eq(a, x) * eq(b, x) == eq(a, b).
                    let ta = eq_table_ext(&a);
                    let tb = eq_table_ext(&b);
                    let mut sum = Fq4::ZERO;
                    for (&xa, &xb) in ta.iter().zip(tb.iter()) {
                        sum = sum.add(xa.mul(xb));
                    }
                    assert_eq!(got, sum, "eq_eval_ext::<Fq4> vs eq_table_ext mismatch at len={len}");
                }
            }
        }
    }

    #[test]
    fn streaming_edit_sc1_matches_dense_all_edits() {
        let mut xof = Shake256::new();
        xof.absorb(b"streaming-edit-sc1-dense-match");

        let descs = [
            // Tiny (ell_v <= 6), irregular streaming, and 64-byte-row-aligned streaming instances.
            EditDesc::Grayscale { w_in: 4, h_in: 4 },
            EditDesc::Grayscale { w_in: 37, h_in: 29 },
            EditDesc::BoxBlur { w_in: 5, h_in: 4, channels: 1 },
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 }, // aligned row_in = 192 (div by 64)
            EditDesc::BoxBlur { w_in: 48, h_in: 18, channels: 3 }, // straddle at b=4 (row_in = 144, % 32 == 16), even h_out
            EditDesc::BoxBlur { w_in: 48, h_in: 17, channels: 3 }, // straddle at b=4, odd h_out
            EditDesc::BoxBlur { w_in: 40, h_in: 20, channels: 3 }, // straddle at b=3 with pair_tables (row_in = 120, % 16 == 8)
            EditDesc::BoxBlur { w_in: 16, h_in: 12, channels: 1 }, // straddle at b=4 with p_even=0 (row_in = 16)
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 },
            EditDesc::Resize { w_in: 5, h_in: 4, channels: 1, w_out: 3, h_out: 3 },
            EditDesc::Resize { w_in: 41, h_in: 31, channels: 3, w_out: 23, h_out: 17 },
            EditDesc::Resize { w_in: 64, h_in: 32, channels: 3, w_out: 32, h_out: 16 }, // aligned downscale
            EditDesc::Resize { w_in: 48, h_in: 18, channels: 3, w_out: 20, h_out: 10 }, // 30MP-like alignment (row_in=144: %32==16, %64==16, row_step=4)
            EditDesc::Resize { w_in: 48, h_in: 17, channels: 3, w_out: 20, h_out: 10 }, // odd h_in not divisible by row_step=4
            EditDesc::Resize { w_in: 32, h_in: 19, channels: 3, w_out: 16, h_out: 10 }, // 12MP-like alignment (row_in=96: %32==0, %64==32, row_step=2)
            EditDesc::Resize { w_in: 64, h_in: 18, channels: 3, w_out: 73, h_out: 25 }, // aligned upscale
            EditDesc::Resize { w_in: 17, h_in: 13, channels: 3, w_out: 25, h_out: 19 }, // irregular upscale
            EditDesc::redact_black(4, 4, 1, 1, 1, 2, 2), // tiny (ell_v <= 6)
            EditDesc::redact_black(37, 29, 3, 7, 5, 17, 13), // irregular RGB streaming
            EditDesc::Redact { w_in: 64, h_in: 24, channels: 3, x0: 16, y0: 6, rw: 32, rh: 12, color: 173 }, // aligned RGB
            EditDesc::redact_black(19, 15, 1, 0, 3, 19, 4), // full-width band
            EditDesc::redact_black(17, 13, 1, 8, 6, 1, 1), // single-pixel box
            EditDesc::Redact { w_in: 16, h_in: 12, channels: 3, x0: 0, y0: 0, rw: 16, rh: 12, color: 255 }, // full-image box
            EditDesc::crop_redact_black(4, 4, 1, 1, 1, 2, 2, 0, 0, 1, 1), // tiny CropRedact (ell_v <= 6)
            EditDesc::crop_redact_black(37, 29, 3, 5, 4, 21, 17, 4, 3, 9, 7), // irregular RGB CropRedact
            EditDesc::CropRedact {
                w_in: 64,
                h_in: 24,
                channels: 3,
                crop_x0: 16,
                crop_y0: 4,
                cw: 32,
                ch: 16,
                box_x0: 8,
                box_y0: 4,
                rw: 16,
                rh: 8,
                color: 173,
            }, // aligned RGB CropRedact
            EditDesc::crop_redact_black(25, 19, 1, 3, 2, 17, 13, 0, 3, 17, 4), // full-width box band
            EditDesc::crop_redact_black(23, 17, 1, 4, 3, 13, 11, 6, 5, 1, 1), // single-pixel 1ch box
            EditDesc::CropRedact {
                w_in: 20,
                h_in: 16,
                channels: 3,
                crop_x0: 2,
                crop_y0: 2,
                cw: 12,
                ch: 10,
                box_x0: 0,
                box_y0: 0,
                rw: 12,
                rh: 10,
                color: 255,
            }, // full-crop box
            EditDesc::Downscale2x { w_in: 4, h_in: 4, channels: 1 }, // tiny (ell_v <= 6)
            EditDesc::Downscale2x { w_in: 34, h_in: 26, channels: 3 }, // irregular RGB streaming
            EditDesc::Downscale2x { w_in: 64, h_in: 24, channels: 3 }, // aligned row_in = 192 (div by 64)
            EditDesc::Downscale2x { w_in: 48, h_in: 18, channels: 3 }, // straddle at b=4 (row_in = 144, % 32 == 16)
            EditDesc::Downscale2x { w_in: 40, h_in: 20, channels: 3 }, // straddle at b=3 with pair_tables (row_in = 120, % 16 == 8)
            EditDesc::Downscale2x { w_in: 16, h_in: 12, channels: 1 }, // straddle at b=4 with p_even=0 (row_in = 16)
            EditDesc::Downscale2x { w_in: 18, h_in: 14, channels: 1 }, // irregular 1-ch streaming
            EditDesc::Downscale2x { w_in: 2, h_in: 2, channels: 1 }, // minimal 2x2x1 (ell_w = 0)
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();

            let q_t = desc.build_q_t_table_ext(&rho_w, ell_v);
            let mut tr_ref = make_statement_transcript(b"edit-sc1-ref");
            let (pf_ref, ch_ref, ev_ref, dense_peak) =
                prove_product_u8_single_owned_ext(q_t, &g_bytes, &mut tr_ref, 1);

            for &th in &[1usize, 3, 7] {
                let mut tr_s = make_statement_transcript(b"edit-sc1-ref");
                let (pf_s, ch_s, ev_s, peak_s) =
                    prove_edit_sc1_single_ext(&desc, &rho_w, &g_bytes, ell_v, &mut tr_s, th);
                assert_eq!(pf_s, pf_ref, "SC1 proof mismatch case={idx} th={th} desc={desc:?}");
                assert_eq!(ch_s, ch_ref, "SC1 challenges mismatch case={idx} th={th}");
                assert_eq!(ev_s, ev_ref, "SC1 final evals mismatch case={idx} th={th}");
                if ell_v >= 11 {
                    assert!(
                        peak_s < dense_peak,
                        "streaming SC1 peak {peak_s} not smaller than dense {dense_peak} for {desc:?}"
                    );
                }
            }
        }
    }

    /// The streaming rounds of the geometric and composed edits against the dense prover on
    /// geometries where pair-blocks straddle rows, pixels straddle half-blocks and low-table
    /// groups, crop windows start at arbitrary byte offsets, and channel counts differ.
    #[test]
    fn prove_edit_sc1_geom_fast_paths_match_dense() {
        let mut xof = Shake256::new();
        xof.absorb(b"prove-edit-sc1-geom-fast-paths");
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
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 4 },
            EditDesc::Downscale { w_in: 160, h_in: 120, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 1, factor: 4 },
            EditDesc::Downscale { w_in: 136, h_in: 72, channels: 3, factor: 8 },
            cdown(160, 120, 3, 21, 13, 96, 72, 2),
            cdown(160, 120, 3, 21, 13, 96, 72, 4),
            cdown(160, 120, 3, 21, 13, 96, 72, 8),
            cdown(160, 120, 1, 3, 9, 128, 104, 4),
            EditDesc::CropGrayscale { w_in: 160, h_in: 120, x0: 21, y0: 13, cw: 97, ch: 71 },
            EditDesc::CropGrayscale { w_in: 160, h_in: 120, x0: 0, y0: 0, cw: 160, ch: 120 },
            EditDesc::CropBoxBlur { w_in: 160, h_in: 120, channels: 3, x0: 21, y0: 13, cw: 97, ch: 71 },
            EditDesc::CropBoxBlur { w_in: 64, h_in: 48, channels: 1, x0: 0, y0: 0, cw: 64, ch: 48 },
            EditDesc::CropResize {
                w_in: 160,
                h_in: 120,
                channels: 3,
                x0: 20,
                y0: 10,
                cw: 100,
                ch: 80,
                w_out: 61,
                h_out: 47,
            },
            EditDesc::CropResize {
                w_in: 96,
                h_in: 64,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 41,
                ch: 29,
                w_out: 70,
                h_out: 50,
            },
        ];
        for (idx, desc) in descs.into_iter().enumerate() {
            assert!(desc.is_valid(), "case {idx} invalid: {desc:?}");
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let q_t = desc.build_q_t_table_ext(&rho_w, ell_v);
            let mut tr_ref = make_statement_transcript(b"geom-sc1-ref");
            let (pf_ref, ch_ref, ev_ref, _) =
                prove_product_u8_single_owned_ext(q_t, &g_bytes, &mut tr_ref, 1);
            for &th in &[1usize, 4, 7] {
                let mut tr_s = make_statement_transcript(b"geom-sc1-ref");
                let (pf_s, ch_s, ev_s, _) =
                    prove_edit_sc1_single_ext(&desc, &rho_w, &g_bytes, ell_v, &mut tr_s, th);
                assert_eq!(pf_s, pf_ref, "SC1 proof mismatch case={idx} th={th} desc={desc:?}");
                assert_eq!(ch_s, ch_ref, "SC1 challenges mismatch case={idx} th={th}");
                assert_eq!(ev_s, ev_ref, "SC1 final evals mismatch case={idx} th={th}");
            }
        }
    }

    #[test]
    fn prove_edit_sc1_new_edits_match_dense() {
        let mut xof = Shake256::new();
        xof.absorb(b"prove-edit-sc1-new-edits-dense");

        let descs = [
            // CropRotate: all three rotations on odd 37x23, 64x48, and tiny ell_v <= 6.
            EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 19,
                ch: 13,
                rot: 90,
            },
            EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 19,
                ch: 13,
                rot: 180,
            },
            EditDesc::CropRotate {
                w_in: 37,
                h_in: 23,
                channels: 3,
                x0: 5,
                y0: 3,
                cw: 19,
                ch: 13,
                rot: 270,
            },
            EditDesc::CropRotate {
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 0,
                y0: 0,
                cw: 64,
                ch: 48,
                rot: 90,
            },
            EditDesc::CropRotate {
                w_in: 4,
                h_in: 3,
                channels: 1,
                x0: 1,
                y0: 1,
                cw: 2,
                ch: 2,
                rot: 270,
            },
            // Downscale k=4 and k=8.
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 4 },
            EditDesc::Downscale { w_in: 64, h_in: 48, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 36, h_in: 28, channels: 3, factor: 4 },
            EditDesc::Downscale { w_in: 40, h_in: 24, channels: 3, factor: 8 },
            EditDesc::Downscale { w_in: 4, h_in: 4, channels: 1, factor: 4 },
            // CropGrayscale on 37x23 and 64x48.
            EditDesc::CropGrayscale { w_in: 37, h_in: 23, x0: 5, y0: 3, cw: 21, ch: 15 },
            EditDesc::CropGrayscale { w_in: 64, h_in: 48, x0: 9, y0: 7, cw: 33, ch: 25 },
            // CropBoxBlur on 37x23 and 64x48.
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
                w_in: 64,
                h_in: 48,
                channels: 3,
                x0: 7,
                y0: 5,
                cw: 34,
                ch: 26,
            },
            // CropResize on 37x23 and 64x48.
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
            // CropDownscale k=2, 4, 8 on 37x23 and 64x48.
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
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();

            let q_t = desc.build_q_t_table_ext(&rho_w, ell_v);
            let mut tr_ref = make_statement_transcript(b"new-edit-sc1-ref");
            let (pf_ref, ch_ref, ev_ref, dense_peak) =
                prove_product_u8_single_owned_ext(q_t, &g_bytes, &mut tr_ref, 1);

            for &th in &[1usize, 4] {
                let mut tr_s = make_statement_transcript(b"new-edit-sc1-ref");
                let (pf_s, ch_s, ev_s, peak_s) =
                    prove_edit_sc1_single_ext(&desc, &rho_w, &g_bytes, ell_v, &mut tr_s, th);
                assert_eq!(pf_s, pf_ref, "SC1 proof mismatch case={idx} th={th} desc={desc:?}");
                assert_eq!(ch_s, ch_ref, "SC1 challenges mismatch case={idx} th={th}");
                assert_eq!(ev_s, ev_ref, "SC1 final evals mismatch case={idx} th={th}");
                if ell_v >= 11 {
                    assert!(
                        peak_s < dense_peak,
                        "streaming SC1 peak {peak_s} not smaller than dense {dense_peak} for {desc:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_sc1_r45_simd_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-r45-simd-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 }, // row_in=192 (%64==0), even h
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 }, // row_in=144 (%32==16), odd h
            EditDesc::BoxBlur { w_in: 112, h_in: 17, channels: 3 }, // row_in=336 (%32==16, %64==16), wide runs
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 }, // row_in=105 (%32!=0 && !=16), odd h
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 }, // 1-ch irregular, odd h
            EditDesc::BoxBlur { w_in: 256, h_in: 13, channels: 3 }, // row_in=768 (%64==0), multi-batch R5
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                let mut tr_off = make_statement_transcript(b"r45-simd-ab");
                let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_off,
                    th,
                    &mut sink_off,
                    Sc1Opts {
                        r45_simd: false,
                        alloc_par: false,
                        r0_pair: false,
                        r13_fast: false,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                let mut tr_on = make_statement_transcript(b"r45-simd-ab");
                let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_on,
                    th,
                    &mut sink_on,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: false,
                        r0_pair: false,
                        r13_fast: false,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                assert_eq!(rp_on, rp_off, "R45_SIMD round polys mismatch case={idx} th={th}");
                assert_eq!(ch_on, ch_off, "R45_SIMD challenges mismatch case={idx} th={th}");
                assert_eq!(ev_on, ev_off, "R45_SIMD evals mismatch case={idx} th={th}");
                assert_eq!(
                    sink_on.e_final, sink_off.e_final,
                    "R45_SIMD e_final mismatch case={idx} th={th}"
                );
            }
        }
    }

    #[test]
    fn box_blur_sc1_alloc_par_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-alloc-par-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 }, // aligned, even active_blocks
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 }, // straddle, odd h
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 }, // irregular, odd active_blocks & non-4-aligned
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 }, // 1-ch small odd
            EditDesc::BoxBlur { w_in: 9, h_in: 9, channels: 1 },   // minimal > 64 bytes (dense_len=2)
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                for &r45 in &[false, true] {
                    let mut tr_off = make_statement_transcript(b"alloc-par-ab");
                    let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_off,
                        th,
                        &mut sink_off,
                        Sc1Opts {
                            r45_simd: r45,
                            alloc_par: false,
                            r0_pair: false,
                            r13_fast: false,
                            dense_simd: false,
                            tbl_fast: false,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    let mut tr_on = make_statement_transcript(b"alloc-par-ab");
                    let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_on,
                        th,
                        &mut sink_on,
                        Sc1Opts {
                            r45_simd: r45,
                            alloc_par: true,
                            r0_pair: false,
                            r13_fast: false,
                            dense_simd: false,
                            tbl_fast: false,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    assert_eq!(
                        rp_on, rp_off,
                        "ALLOC_PAR round polys mismatch case={idx} th={th} r45={r45}"
                    );
                    assert_eq!(
                        ch_on, ch_off,
                        "ALLOC_PAR challenges mismatch case={idx} th={th} r45={r45}"
                    );
                    assert_eq!(
                        ev_on, ev_off,
                        "ALLOC_PAR evals mismatch case={idx} th={th} r45={r45}"
                    );
                    assert_eq!(
                        sink_on.e_final, sink_off.e_final,
                        "ALLOC_PAR e_final mismatch case={idx} th={th} r45={r45}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_sc1_r0_pair_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-r0-pair-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 }, // row_in=192 (%32==0), even h
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 }, // row_in=144 (%32==16), odd h
            EditDesc::BoxBlur { w_in: 112, h_in: 17, channels: 3 }, // wide even row_in, odd h
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 }, // odd row_in=105 (falls back cleanly)
            EditDesc::BoxBlur { w_in: 20, h_in: 15, channels: 1 }, // 1-ch even row_in, odd h
            EditDesc::BoxBlur { w_in: 18, h_in: 13, channels: 3 }, // row_in=54, odd row_out/even check
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                let mut tr_off = make_statement_transcript(b"r0-pair-ab");
                let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_off,
                    th,
                    &mut sink_off,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: false,
                        r13_fast: false,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                let mut tr_on = make_statement_transcript(b"r0-pair-ab");
                let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_on,
                    th,
                    &mut sink_on,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: false,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                assert_eq!(rp_on, rp_off, "R0_PAIR round polys mismatch case={idx} th={th}");
                assert_eq!(ch_on, ch_off, "R0_PAIR challenges mismatch case={idx} th={th}");
                assert_eq!(ev_on, ev_off, "R0_PAIR evals mismatch case={idx} th={th}");
                assert_eq!(
                    sink_on.e_final, sink_off.e_final,
                    "R0_PAIR e_final mismatch case={idx} th={th}"
                );
            }
        }
    }

    #[test]
    fn box_blur_sc1_r13_fast_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-r13-fast-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 },  // row_in=192 (%16==0), R1-R3 active
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 },  // row_in=144 (%16==0, %32==16), odd h
            EditDesc::BoxBlur { w_in: 112, h_in: 17, channels: 3 }, // wide runs across multiple split.hi blocks
            EditDesc::BoxBlur { w_in: 40, h_in: 15, channels: 3 },  // row_in=120 (%8==0, %16==8), R1-R2 active
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // row_in=105 (irregular)
            EditDesc::BoxBlur { w_in: 32, h_in: 17, channels: 1 },  // 1-ch row_in=32 (%16==0), odd h
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                let mut tr_off = make_statement_transcript(b"r13-fast-ab");
                let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_off,
                    th,
                    &mut sink_off,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: false,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                let mut tr_on = make_statement_transcript(b"r13-fast-ab");
                let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_on,
                    th,
                    &mut sink_on,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: true,
                        dense_simd: false,
                        tbl_fast: false,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                assert_eq!(rp_on, rp_off, "R13_FAST round polys mismatch case={idx} th={th}");
                assert_eq!(ch_on, ch_off, "R13_FAST challenges mismatch case={idx} th={th}");
                assert_eq!(ev_on, ev_off, "R13_FAST evals mismatch case={idx} th={th}");
                assert_eq!(
                    sink_on.e_final, sink_off.e_final,
                    "R13_FAST e_final mismatch case={idx} th={th}"
                );
            }
        }
    }

    #[test]
    fn box_blur_sc1_dense_simd_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-dense-simd-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 128, h_in: 64, channels: 3 }, // multi-batch SIMD mat_ga & dense (384 blocks)
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 },  // aligned, even active_blocks (72)
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 },  // straddle, odd h, odd active_blocks (43)
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // irregular, non-4-aligned active_blocks (45)
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 },  // 1-ch small odd (5 active_blocks)
            EditDesc::BoxBlur { w_in: 9, h_in: 9, channels: 1 },    // minimal dense_len=2
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                for &alloc_par in &[false, true] {
                    let mut tr_off = make_statement_transcript(b"dense-simd-ab");
                    let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_off,
                        th,
                        &mut sink_off,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par,
                            r0_pair: true,
                            r13_fast: true,
                            dense_simd: false,
                            tbl_fast: false,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    let mut tr_on = make_statement_transcript(b"dense-simd-ab");
                    let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_on,
                        th,
                        &mut sink_on,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par,
                            r0_pair: true,
                            r13_fast: true,
                            dense_simd: true,
                            tbl_fast: false,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    assert_eq!(
                        rp_on, rp_off,
                        "DENSE_SIMD round polys mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        ch_on, ch_off,
                        "DENSE_SIMD challenges mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        ev_on, ev_off,
                        "DENSE_SIMD evals mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        sink_on.e_final, sink_off.e_final,
                        "DENSE_SIMD e_final mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_sc1_tbl_fast_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-tbl-fast-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 128, h_in: 64, channels: 3 }, // large split.lo -> parallel SIMD conv_lo & pair tables
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 },  // aligned %16==0
            EditDesc::BoxBlur { w_in: 40, h_in: 15, channels: 3 },  // straddle R3 (%16==8)
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // irregular %32!=0, odd h
            EditDesc::BoxBlur { w_in: 9, h_in: 9, channels: 1 },    // tiny split.lo (< span at later rounds)
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                for &r13_fast in &[false, true] {
                    let mut tr_off = make_statement_transcript(b"tbl-fast-ab");
                    let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_off,
                        th,
                        &mut sink_off,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par: true,
                            r0_pair: true,
                            r13_fast,
                            dense_simd: true,
                            tbl_fast: false,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    let mut tr_on = make_statement_transcript(b"tbl-fast-ab");
                    let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_on,
                        th,
                        &mut sink_on,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par: true,
                            r0_pair: true,
                            r13_fast,
                            dense_simd: true,
                            tbl_fast: true,
                            r45_v2: false,
                            r13_avx2_fast: false,
                            dense_v2: false,
                        },
                    );

                    assert_eq!(
                        rp_on, rp_off,
                        "TBL_FAST round polys mismatch case={idx} th={th} r13={r13_fast}"
                    );
                    assert_eq!(
                        ch_on, ch_off,
                        "TBL_FAST challenges mismatch case={idx} th={th} r13={r13_fast}"
                    );
                    assert_eq!(
                        ev_on, ev_off,
                        "TBL_FAST evals mismatch case={idx} th={th} r13={r13_fast}"
                    );
                    assert_eq!(
                        sink_on.e_final, sink_off.e_final,
                        "TBL_FAST e_final mismatch case={idx} th={th} r13={r13_fast}"
                    );
                }
            }
        }
    }

    #[test]
    fn box_blur_sc1_r45_v2_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-r45-v2-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 256, h_in: 32, channels: 3 }, // wide aligned R4 (%32==0) & multi-tile R5
            EditDesc::BoxBlur { w_in: 112, h_in: 35, channels: 3 }, // wide straddle R4 (%32==16) & multi-tile R5, odd h
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 },  // aligned R4/R5
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 },  // straddle R4 (%32==16), odd h
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // odd row_in=105 (stride=1 packed_bconv), odd h
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 },  // 1-ch irregular small
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                let mut tr_off = make_statement_transcript(b"r45-v2-ab");
                let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_off,
                    th,
                    &mut sink_off,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: true,
                        dense_simd: true,
                        tbl_fast: true,
                        r45_v2: false,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                let mut tr_on = make_statement_transcript(b"r45-v2-ab");
                let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_on,
                    th,
                    &mut sink_on,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: true,
                        dense_simd: true,
                        tbl_fast: true,
                        r45_v2: true,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                assert_eq!(rp_on, rp_off, "R45_V2 round polys mismatch case={idx} th={th}");
                assert_eq!(ch_on, ch_off, "R45_V2 challenges mismatch case={idx} th={th}");
                assert_eq!(ev_on, ev_off, "R45_V2 evals mismatch case={idx} th={th}");
                assert_eq!(
                    sink_on.e_final, sink_off.e_final,
                    "R45_V2 e_final mismatch case={idx} th={th}"
                );
            }
        }
    }

    #[test]
    fn box_blur_sc1_r13_avx2_fast_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-r13-avx2-fast-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 256, h_in: 24, channels: 3 }, // wide runs exercising span=2,4,8 + odd/even run counts
            EditDesc::BoxBlur { w_in: 64, h_in: 19, channels: 3 },  // row_in=192 (%16==0), odd h
            EditDesc::BoxBlur { w_in: 48, h_in: 17, channels: 3 },  // row_in=144 (%16==0, %32==16), odd h
            EditDesc::BoxBlur { w_in: 40, h_in: 15, channels: 3 },  // row_in=120 (%8==0, %16==8), R1-R2 active
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // row_in=105 (irregular)
            EditDesc::BoxBlur { w_in: 32, h_in: 17, channels: 1 },  // 1-ch row_in=32 (%16==0), odd h
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                let mut tr_off = make_statement_transcript(b"r13-avx2-fast-ab");
                let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_off,
                    th,
                    &mut sink_off,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: true,
                        dense_simd: true,
                        tbl_fast: true,
                        r45_v2: true,
                        r13_avx2_fast: false,
                        dense_v2: false,
                    },
                );

                let mut tr_on = make_statement_transcript(b"r13-avx2-fast-ab");
                let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                    &desc,
                    &rho_w,
                    &g_bytes,
                    ell_v,
                    &mut tr_on,
                    th,
                    &mut sink_on,
                    Sc1Opts {
                        r45_simd: true,
                        alloc_par: true,
                        r0_pair: true,
                        r13_fast: true,
                        dense_simd: true,
                        tbl_fast: true,
                        r45_v2: true,
                        r13_avx2_fast: true,
                        dense_v2: false,
                    },
                );

                assert_eq!(rp_on, rp_off, "R13_AVX2_FAST round polys mismatch case={idx} th={th}");
                assert_eq!(ch_on, ch_off, "R13_AVX2_FAST challenges mismatch case={idx} th={th}");
                assert_eq!(ev_on, ev_off, "R13_AVX2_FAST evals mismatch case={idx} th={th}");
                assert_eq!(
                    sink_on.e_final, sink_off.e_final,
                    "R13_AVX2_FAST e_final mismatch case={idx} th={th}"
                );
            }
        }
    }

    #[test]
    fn box_blur_sc1_dense_v2_matches_baseline_exact() {
        let mut xof = Shake256::new();
        xof.absorb(b"box-blur-sc1-dense-v2-exact");
        let descs = [
            EditDesc::BoxBlur { w_in: 128, h_in: 64, channels: 3 }, // multi-tile TripleProdAcc mat_ga & dense (384 blocks)
            EditDesc::BoxBlur { w_in: 64, h_in: 24, channels: 3 },  // aligned, even active_blocks (72)
            EditDesc::BoxBlur { w_in: 48, h_in: 19, channels: 3 },  // straddle, odd h, odd active_blocks (43)
            EditDesc::BoxBlur { w_in: 35, h_in: 27, channels: 3 },  // irregular, non-4-aligned active_blocks (45)
            EditDesc::BoxBlur { w_in: 19, h_in: 15, channels: 1 },  // 1-ch small odd (5 active_blocks)
            EditDesc::BoxBlur { w_in: 9, h_in: 9, channels: 1 },    // minimal dense_len=2
        ];

        for (idx, desc) in descs.into_iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let mut g_bytes = vec![0u8; n_v];
            xof.squeeze(&mut g_bytes);
            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            let mask = UniSumMask4 {
                c0: Fq4::sample_uniform(&mut xof),
                coeffs: (0..ell_v)
                    .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                    .collect(),
            };
            let delta_link = Fq4::sample_uniform(&mut xof);

            for &th in &[1usize, 4] {
                for &alloc_par in &[false, true] {
                    let mut tr_off = make_statement_transcript(b"dense-v2-ab");
                    let mut sink_off = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_off, ch_off, ev_off, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_off,
                        th,
                        &mut sink_off,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par,
                            r0_pair: true,
                            r13_fast: true,
                            dense_simd: true,
                            tbl_fast: true,
                            r45_v2: true,
                            r13_avx2_fast: true,
                            dense_v2: false,
                        },
                    );

                    let mut tr_on = make_statement_transcript(b"dense-v2-ab");
                    let mut sink_on = MaskedSc1Sink::new(&mask, delta_link);
                    let (rp_on, ch_on, ev_on, _) = prove_edit_sc1_single_ext_with_sink_opts(
                        &desc,
                        &rho_w,
                        &g_bytes,
                        ell_v,
                        &mut tr_on,
                        th,
                        &mut sink_on,
                        Sc1Opts {
                            r45_simd: true,
                            alloc_par,
                            r0_pair: true,
                            r13_fast: true,
                            dense_simd: true,
                            tbl_fast: true,
                            r45_v2: true,
                            r13_avx2_fast: true,
                            dense_v2: true,
                        },
                    );

                    assert_eq!(
                        rp_on, rp_off,
                        "DENSE_V2 round polys mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        ch_on, ch_off,
                        "DENSE_V2 challenges mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        ev_on, ev_off,
                        "DENSE_V2 evals mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                    assert_eq!(
                        sink_on.e_final, sink_off.e_final,
                        "DENSE_V2 e_final mismatch case={idx} th={th} alloc_par={alloc_par}"
                    );
                }
            }
        }
    }

    #[test]
    fn challenge_fq4_nonzero_rejects_zero_and_domain_separates() {
        // 1. Direct verification of the rejection loop when early draws are zero.
        let expected = Fq4::from_base_coeffs(F(7), F(11), F(13), F(17));
        let draws = [Fq4::ZERO, Fq4::ZERO, Fq4::ZERO, expected, Fq4::ONE];
        let mut idx = 0usize;
        let got = sample_fq4_nonzero_with(|| {
            let v = draws[idx];
            idx += 1;
            v
        });
        assert_eq!(got, expected);
        assert_eq!(idx, 4);

        // 2. Transcript determinism, canonicity, non-zero output, and domain separation from challenge_fq4.
        let mut tr_nz_1 = make_statement_transcript(b"zk-nonzero-test");
        let mut tr_nz_2 = make_statement_transcript(b"zk-nonzero-test");
        let mut tr_reg = make_statement_transcript(b"zk-nonzero-test");

        let c_nz_1 = tr_nz_1.challenge_fq4_nonzero(b"rho_sc1");
        let c_nz_2 = tr_nz_2.challenge_fq4_nonzero(b"rho_sc1");
        let c_reg = tr_reg.challenge_fq4(b"rho_sc1");

        assert_eq!(c_nz_1, c_nz_2);
        assert!(!c_nz_1.is_zero());
        assert!(c_nz_1.is_canonical());
        assert_ne!(c_nz_1, c_reg);

        // 3. Running sponge remains absorbing and consistent after squeezing nonzero challenges.
        tr_nz_1.absorb_u64(b"after", 42);
        tr_nz_2.absorb_u64(b"after", 42);
        let mut seen = Vec::with_capacity(64);
        for i in 0u64..64 {
            let label = [b'r', (i & 0xff) as u8];
            let a = tr_nz_1.challenge_fq4_nonzero(&label);
            let b = tr_nz_2.challenge_fq4_nonzero(&label);
            assert_eq!(a, b);
            assert!(!a.is_zero());
            assert!(a.is_canonical());
            assert!(!seen.contains(&a));
            seen.push(a);
        }
    }

    // ------------------------------------------------------------------------
    // Tests for exact-norm cubic sum-check (SC_norm), 3-scalar Schnorr,
    // and causal Rej_0 JL -> Sign Schnorr -> SC_norm pipeline
    // ------------------------------------------------------------------------

    fn ks_two_sample_f64_sc(a: &[f64], b: &[f64]) -> f64 {
        let mut sa = a.to_vec();
        let mut sb = b.to_vec();
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let na = sa.len() as f64;
        let nb = sb.len() as f64;
        let (mut i, mut j) = (0usize, 0usize);
        let mut max_d = 0.0f64;
        while i < sa.len() && j < sb.len() {
            let x = if sa[i] <= sb[j] { sa[i] } else { sb[j] };
            while i < sa.len() && sa[i] <= x {
                i += 1;
            }
            while j < sb.len() && sb[j] <= x {
                j += 1;
            }
            let diff = ((i as f64) / na - (j as f64) / nb).abs();
            if diff > max_d {
                max_d = diff;
            }
        }
        max_d
    }

    fn chi2_two_sample_sc(ca: &[usize], cb: &[usize]) -> (f64, usize) {
        let na: f64 = ca.iter().sum::<usize>() as f64;
        let nb: f64 = cb.iter().sum::<usize>() as f64;
        let n_tot = na + nb;
        let mut stat = 0.0f64;
        let mut active = 0usize;
        for (&a, &b) in ca.iter().zip(cb.iter()) {
            let col = (a + b) as f64;
            if col == 0.0 {
                continue;
            }
            active += 1;
            let ea = col * na / n_tot;
            let eb = col * nb / n_tot;
            stat += ((a as f64) - ea).powi(2) / ea + ((b as f64) - eb).powi(2) / eb;
        }
        (stat, active.saturating_sub(1))
    }

    fn chi2_crit_001_sc(df: usize) -> f64 {
        if df <= 1 {
            return 10.828;
        }
        let k = df as f64;
        let z = 3.09023;
        let term = 1.0 - 2.0 / (9.0 * k) + z * (2.0 / (9.0 * k)).sqrt();
        k * term * term * term
    }

    /// Forging prover that forces `h_i(1) = running - h_i(0)` on every round so the verifier's
    /// round sum invariants pass even on an invalid witness, testing that the final-claim check
    /// catches every soundness violation.
    fn forge_exact_norm_zk_i16(
        y: &[[i16; D]],
        num_vars: usize,
        beta: u64,
        mask: &CubicUniSumMask4,
        schnorr_mask: &QuadSchnorrMask4,
        tr: &mut Transcript,
    ) -> ExactNormZkProof {
        let num_ring_elems = y.len();
        let beta_sq = (beta as u128) * (beta as u128);
        absorb_exact_norm_header(tr, num_ring_elems, num_vars, beta);
        let gamma = tr.challenge_fq4(SC_NORM_GAMMA_LABEL);
        let mask_sum = mask.total_sum();
        tr.absorb_ext(mask_sum);
        let rho = tr.challenge_fq4_nonzero(SC_NORM_RHO_LABEL);

        let mut running = Fq4::from_u64(beta_sq as u64).add(rho.mul(mask_sum));
        let mut round_polys = Vec::with_capacity(num_vars);
        let mut sigma = Vec::with_capacity(num_vars);

        let mut rng = crate::zk::Shake256Rng::from_seed(b"forger", &crate::zk::test_seed(b"sc-norm"));
        for _ in 0..num_vars {
            let h0 = sample_fq4_from_rng(&mut rng);
            let h1 = running.sub(h0);
            let h2 = sample_fq4_from_rng(&mut rng);
            let h3 = sample_fq4_from_rng(&mut rng);
            let poly = [h0, h1, h2, h3];
            tr.absorb_cubic_round_poly_ext(&poly);
            let r = tr.challenge_fq4(SC_NORM_ROUND_LABEL);
            running = eval_deg3_ext(&poly, r);
            round_polys.push([h0, h2, h3]);
            sigma.push(r);
        }

        let (i_sq, w_pow, i_bool) = eval_norm_selectors_fq4(num_ring_elems, num_vars, &sigma);
        let a_coeff = i_sq.add(gamma.mul(i_bool));
        let b_coeff = w_pow.sub(gamma.mul(i_bool));
        let y_eval = mle_eval_i16_rings_fq4(y, num_vars, &sigma);
        let (schnorr, _) = prove_quad_schnorr(
            a_coeff,
            b_coeff,
            y_eval,
            schnorr_mask,
            tr,
            DOMAIN_NORM_SCHNORR,
        );
        ExactNormZkProof {
            sumcheck: ExactNormSumcheckProof { mask_sum, round_polys },
            schnorr,
        }
    }

    #[test]
    fn exact_norm_selectors_and_cubic_mask_identities() {
        let mut rng = crate::zk::Shake256Rng::from_seed(b"sc-norm-sel", &crate::zk::test_seed(b"v1"));

        // 1. Cross-check closed-form O(ell) eval_norm_selectors_fq4 against brute-force full-table
        //    MLE evaluation across tight and padded hypercube sizes.
        for &(num_ring_elems, pad_vars) in &[
            (1usize, 0usize),
            (1, 2),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (4, 0),
            (5, 0),
            (7, 0),
            (8, 1),
        ] {
            let num_vars = exact_norm_num_vars(num_ring_elems) + pad_vars;
            let n = 1usize << num_vars;
            let sigma: Vec<Fq4> = (0..num_vars).map(|_| sample_fq4_from_rng(&mut rng)).collect();

            let slack_base = (num_ring_elems - 1) * D;
            let mut tbl_sq = vec![F::ZERO; n];
            let mut tbl_pow = vec![F::ZERO; n];
            let mut tbl_bool = vec![F::ZERO; n];
            for idx in 0..slack_base {
                tbl_sq[idx] = F::ONE;
            }
            for k in 0..NORM_SLACK_BITS {
                tbl_pow[slack_base + k] = F(1u64 << k);
                tbl_bool[slack_base + k] = F::ONE;
            }
            for k in NORM_SLACK_BITS..D {
                tbl_sq[slack_base + k] = F::ONE;
            }

            let exp_sq = mle_eval_base_ext::<Fq4>(&tbl_sq, &sigma);
            let exp_pow = mle_eval_base_ext::<Fq4>(&tbl_pow, &sigma);
            let exp_bool = mle_eval_base_ext::<Fq4>(&tbl_bool, &sigma);
            let (got_sq, got_pow, got_bool) =
                eval_norm_selectors_fq4(num_ring_elems, num_vars, &sigma);

            assert_eq!(got_sq, exp_sq, "I_sq mismatch N={num_ring_elems} ell={num_vars}");
            assert_eq!(got_pow, exp_pow, "W_pow mismatch N={num_ring_elems} ell={num_vars}");
            assert_eq!(got_bool, exp_bool, "I_bool mismatch N={num_ring_elems} ell={num_vars}");
        }

        // 2. Verify CubicUniSumMask4 sum, round-by-round folding, eval_weights, and scalar roundtrip.
        for ell in [0usize, 1, 6, 9] {
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, ell);
            assert!(mask.is_canonical());
            assert_eq!(mask.num_vars(), ell);
            assert_eq!(mask.num_scalars(), 1 + 3 * ell);
            let scalars = mask.to_scalars();
            assert_eq!(CubicUniSumMask4::from_scalars(&scalars), Some(mask.clone()));

            // Brute-force hypercube sum check for ell <= 9.
            let mut direct_sum = Fq4::ZERO;
            for idx in 0..(1usize << ell) {
                let pt: Vec<Fq4> = (0..ell)
                    .map(|b| if ((idx >> b) & 1) == 1 { Fq4::ONE } else { Fq4::ZERO })
                    .collect();
                direct_sum = direct_sum.add(mask.eval(&pt));
            }
            assert_eq!(mask.total_sum(), direct_sum, "total_sum mismatch ell={ell}");

            // Eval weights linear form check.
            let pt: Vec<Fq4> = (0..ell).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let weights = CubicUniSumMask4::eval_weights(&pt);
            let dot = scalars
                .iter()
                .zip(weights.iter())
                .fold(Fq4::ZERO, |acc, (&s, &w)| acc.add(s.mul(w)));
            assert_eq!(dot, mask.eval(&pt), "eval_weights mismatch ell={ell}");

            // Round-by-round sum invariant and final evaluation match.
            if ell >= 1 {
                let mut prefix = mask.c0;
                let mut suffix = Fq4::ZERO;
                for i in 1..ell {
                    let c = mask.coeffs[i];
                    suffix = suffix.add(c[0]).add(c[1]).add(c[2]);
                }
                let mut running = mask.total_sum();
                for i in 0..ell {
                    let ev = mask.round_evals(i, prefix, suffix);
                    assert_eq!(ev[0].add(ev[1]), running, "round {i} sum mismatch ell={ell}");
                    let r = pt[i];
                    running = eval_deg3_ext(&ev, r);
                    let c = mask.coeffs[i];
                    let r2 = r.square();
                    let r3 = r2.mul(r);
                    prefix = prefix.add(c[0].mul(r)).add(c[1].mul(r2)).add(c[2].mul(r3));
                    if i + 1 < ell {
                        let cn = mask.coeffs[i + 1];
                        suffix = suffix.sub(cn[0]).sub(cn[1]).sub(cn[2]);
                    }
                }
                assert_eq!(running, mask.eval(&pt), "final eval mismatch ell={ell}");
                assert_eq!(prefix, mask.eval(&pt));
            }
        }

        // 3. Sign Schnorr accepts {-1, +1} and rejects invalid signs {0, 2, -2, 3}.
        for &good_sign in &[1i8, -1i8] {
            let sm = QuadSchnorrMask4::sample_uniform(&mut rng);
            let mut tr_p = make_statement_transcript(b"sign-schnorr-good");
            let (pf, chi_p) = prove_sign_schnorr(good_sign, &sm, &mut tr_p);
            let mut tr_v = make_statement_transcript(b"sign-schnorr-good");
            let claim = verify_sign_schnorr(&pf, &mut tr_v).expect("valid sign proof");
            assert_eq!(claim.chi, chi_p);
            assert!(claim.check_openings(Fq4::from_i64(good_sign as i64), Fq4::ZERO, &sm));
            assert_eq!(tr_p.challenge_fq4(b"after"), tr_v.challenge_fq4(b"after"));
        }
        for &bad_sign in &[0i8, 2i8, -2i8, 3i8] {
            let sm = QuadSchnorrMask4::sample_uniform(&mut rng);
            let mut tr_p = make_statement_transcript(b"sign-schnorr-bad");
            let (pf, _) = prove_sign_schnorr(bad_sign, &sm, &mut tr_p);
            let mut tr_v = make_statement_transcript(b"sign-schnorr-bad");
            let claim = verify_sign_schnorr(&pf, &mut tr_v).expect("transcript parses");
            assert!(
                !claim.check_openings(Fq4::from_i64(bad_sign as i64), Fq4::ZERO, &sm),
                "invalid sign {bad_sign} must fail opening check"
            );
        }
    }

    #[test]
    fn sc_norm_completeness_and_multithread_i16_i32() {
        let mut rng = crate::zk::Shake256Rng::from_seed(b"sc-norm-comp", &crate::zk::test_seed(b"v1"));

        // Test i16 across varied ring counts (including N = 1 slack-only and non-power-of-two N),
        // tight and padded num_vars, zero body, exact-boundary body (||Y_body||_2 == beta),
        // beta^2 - 1 slack, and random intermediate witnesses.
        for &(body_rings, pad_vars, beta, mode) in &[
            (0usize, 0usize, 50u64, 0u8),    // N=1 (slack only), body=0
            (0, 2, 100, 0),                  // N=1 padded to ell=8
            (1, 0, 200, 0),                  // N=2, body=0
            (1, 0, 200, 1),                  // N=2, exact boundary ||body|| == beta
            (2, 0, 300, 2),                  // N=3 (non-pow2), body^2 == beta^2 - 1
            (2, 1, 500, 3),                  // N=3 padded, random body
            (3, 0, 1024, 3),                 // N=4, random body
            (7, 0, 4096, 3),                 // N=8, random body
        ] {
            let mut body = vec![[0i16; D]; body_rings];
            match mode {
                0 => {}
                1 => {
                    body[0][0] = beta as i16;
                }
                2 => {
                    // Build body with exact ||body||^2 = beta^2 - 1 = (beta - 1)(beta + 1).
                    // For beta = 300: 300^2 - 1 = 89_999 = 299^2 + 24^2 + 4^2 + 2^2 + 1^2 + 1^2 + 1^2?
                    // Use simple greedy squares into body entries.
                    let mut rem = (beta as u128) * (beta as u128) - 1;
                    let mut idx = 0usize;
                    while rem > 0 {
                        let r = rem.isqrt().min(30_000);
                        body[idx / D][idx % D] = r as i16;
                        rem -= r * r;
                        idx += 1;
                    }
                }
                _ => {
                    for col in 0..body_rings {
                        for k in 0..D {
                            body[col][k] = ((rng.next_u64() % 121) as i64 - 60) as i16;
                        }
                    }
                }
            }

            let y = append_norm_slack_i16(&body, beta).expect("valid slack must construct");
            assert_eq!(y.len(), body_rings + 1);
            // Verify LNP22 inequality: augmented witness still satisfies ||Y||_2 <= beta.
            assert!(crate::jl::witness_l2_sq(&y) <= (beta as u128) * (beta as u128));

            let num_vars = exact_norm_num_vars(y.len()) + pad_vars;
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
            let sm = QuadSchnorrMask4::sample_uniform(&mut rng);

            let mut tr_p1 = make_statement_transcript(b"sc-norm-i16");
            let (pf1, fin1, chi1) =
                prove_exact_norm_zk_i16_with_threads(&y, num_vars, beta, &mask, &sm, &mut tr_p1, 1);

            let mut tr_p4 = make_statement_transcript(b"sc-norm-i16");
            let (pf4, fin4, chi4) =
                prove_exact_norm_zk_i16_with_threads(&y, num_vars, beta, &mask, &sm, &mut tr_p4, 4);

            assert_eq!(pf1, pf4, "multithread proof mismatch N={} ell={num_vars}", y.len());
            assert_eq!(fin1, fin4);
            assert_eq!(chi1, chi4);

            let mut tr_v = make_statement_transcript(b"sc-norm-i16");
            let claim = verify_exact_norm_zk(&pf1, y.len(), num_vars, beta, &mut tr_v)
                .expect("honest SC_norm proof must verify");
            assert_eq!(claim.sumcheck.sigma, fin1.sigma);
            assert_eq!(claim.sumcheck.e_final, fin1.e_final);
            assert_eq!(claim.sumcheck.a_coeff, fin1.a_coeff);
            assert_eq!(claim.sumcheck.b_coeff, fin1.b_coeff);
            assert_eq!(claim.schnorr.chi, chi1);
            assert!(claim.sumcheck.check_direct_evals(fin1.y_eval, fin1.mask_eval));
            assert!(claim.check_witness_and_masks_i16(&y, &mask, &sm));
            assert_eq!(tr_p1.challenge_fq4(b"post"), tr_v.challenge_fq4(b"post"));
        }

        // Test i32 witness with large Fold-6 scale entries (beta = 10_000_000, beta^2 = 1e14 < 2^56).
        let beta32 = 10_000_000u64;
        let mut body32 = vec![[0i32; D]; 4];
        body32[0][0] = 4_500_000;
        body32[1][13] = -3_200_000;
        body32[2][63] = 2_100_000;
        body32[3][7] = -1_000_000;
        let y32 = append_norm_slack_i32(&body32, beta32).expect("valid i32 slack");
        assert!(crate::jl::witness_l2_sq_i32(&y32) <= (beta32 as u128) * (beta32 as u128));

        let num_vars32 = exact_norm_num_vars(y32.len());
        let mask32 = CubicUniSumMask4::sample_uniform(&mut rng, num_vars32);
        let sm32 = QuadSchnorrMask4::sample_uniform(&mut rng);

        let mut tr_p = make_statement_transcript(b"sc-norm-i32");
        let (pf32, _, _) =
            prove_exact_norm_zk_i32_with_threads(&y32, num_vars32, beta32, &mask32, &sm32, &mut tr_p, 2);
        let mut tr_v = make_statement_transcript(b"sc-norm-i32");
        let claim32 = verify_exact_norm_zk(&pf32, y32.len(), num_vars32, beta32, &mut tr_v)
            .expect("honest i32 SC_norm must verify");
        assert!(claim32.check_witness_and_masks_i32(&y32, &mask32, &sm32));
        assert_eq!(tr_p.challenge_fq4(b"post"), tr_v.challenge_fq4(b"post"));
    }

    #[test]
    fn sc_norm_fast_matches_legacy_exact() {
        // Verify signed_i128_to_f matches legacy % P across boundary and random values.
        let p = P as i128;
        let edges = [
            0i128,
            1,
            -1,
            2,
            -2,
            p - 1,
            -(p - 1),
            p,
            -p,
            p + 1,
            -(p + 1),
            2 * p,
            -2 * p,
            i64::MIN as i128,
            i64::MAX as i128,
            i128::MIN,
            i128::MAX,
            i128::MIN + 1,
            i128::MAX - 1,
        ];
        for x in edges {
            assert_eq!(signed_i128_to_f(x), signed_i128_to_f_legacy(x), "edge x={x}");
        }
        let mut rng =
            crate::zk::Shake256Rng::from_seed(b"sc-norm-fast-eq", &crate::zk::test_seed(b"v1"));
        for _ in 0..4096 {
            let hi = rng.next_u64() as i128;
            let lo = rng.next_u64() as u128;
            let x = (hi << 64) | (lo as i128);
            assert_eq!(signed_i128_to_f(x), signed_i128_to_f_legacy(x), "rand x={x}");
        }

        // Verify fused SC_norm produces bit-identical proofs and finals vs legacy across sizes,
        // padding depths, i16/i32 witnesses, and thread counts.
        for &(body_rings, pad_vars) in &[
            (0usize, 0usize),
            (0, 2),
            (1, 0),
            (2, 1),
            (3, 0),
            (7, 1),
            (16, 0),
            (513, 0),
            (1025, 1),
        ] {
            let mut body = vec![[0i16; D]; body_rings];
            for col in &mut body {
                for c in col.iter_mut() {
                    *c = ((rng.next_u64() % 2001) as i64 - 1000) as i16;
                }
            }
            let beta = 200_000u64;
            let y = append_norm_slack_i16(&body, beta).expect("valid slack");
            let num_vars = exact_norm_num_vars(y.len()) + pad_vars;
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);

            let mut tr_leg = make_statement_transcript(b"sc-norm-ab");
            let (pf_leg, fin_leg) = prove_exact_norm_cubic_inner_impl(
                NormWitnessSlice::I16(&y),
                num_vars,
                beta,
                &mask,
                &mut tr_leg,
                1,
                false,
                false,
            );
            let post_leg = tr_leg.challenge_fq4(b"post");
            for &th in &[1usize, 4, 16] {
                for &par_alloc in &[false, true] {
                    let mut tr_fast = make_statement_transcript(b"sc-norm-ab");
                    let (pf_fast, fin_fast) = prove_exact_norm_cubic_inner_impl(
                        NormWitnessSlice::I16(&y),
                        num_vars,
                        beta,
                        &mask,
                        &mut tr_fast,
                        th,
                        true,
                        par_alloc,
                    );
                    assert_eq!(
                        pf_fast, pf_leg,
                        "proof mismatch body={body_rings} pad={pad_vars} th={th} par_alloc={par_alloc}"
                    );
                    assert_eq!(
                        fin_fast, fin_leg,
                        "final mismatch body={body_rings} pad={pad_vars} th={th} par_alloc={par_alloc}"
                    );
                    assert_eq!(tr_fast.challenge_fq4(b"post"), post_leg);
                }
            }
        }

        // Also check i32 witness path at multi-thread scale.
        let mut body32 = vec![[0i32; D]; 515];
        for col in &mut body32 {
            for c in col.iter_mut() {
                *c = ((rng.next_u64() % 20_001) as i64 - 10_000) as i32;
            }
        }
        let beta32 = 5_000_000u64;
        let y32 = append_norm_slack_i32(&body32, beta32).expect("valid i32 slack");
        let num_vars32 = exact_norm_num_vars(y32.len());
        let mask32 = CubicUniSumMask4::sample_uniform(&mut rng, num_vars32);
        let mut tr_leg = make_statement_transcript(b"sc-norm-ab-i32");
        let (pf_leg, fin_leg) = prove_exact_norm_cubic_inner_impl(
            NormWitnessSlice::I32(&y32),
            num_vars32,
            beta32,
            &mask32,
            &mut tr_leg,
            1,
            false,
            false,
        );
        let post_leg32 = tr_leg.challenge_fq4(b"post");
        for &par_alloc in &[false, true] {
            let mut tr_fast = make_statement_transcript(b"sc-norm-ab-i32");
            let (pf_fast, fin_fast) = prove_exact_norm_cubic_inner_impl(
                NormWitnessSlice::I32(&y32),
                num_vars32,
                beta32,
                &mask32,
                &mut tr_fast,
                8,
                true,
                par_alloc,
            );
            assert_eq!(pf_fast, pf_leg);
            assert_eq!(fin_fast, fin_leg);
            assert_eq!(tr_fast.challenge_fq4(b"post"), post_leg32);
        }
    }

    /// The second-moment sums equal the three per-round integer passes (scalar and AVX2 moment
    /// kernels, random and extreme `i16` witnesses), and the prover gives identical proofs with
    /// the moment pass on and off across sizes, padding depths and thread counts.
    #[test]
    fn sc_norm_moment_sums_match_round_passes() {
        let mut rng =
            crate::zk::Shake256Rng::from_seed(b"sc-norm-moments", &crate::zk::test_seed(b"v1"));
        let extremes = [i16::MIN, i16::MAX, i16::MIN + 1, -1, 0, 1];
        for &(rings, mode) in &[(1usize, 0usize), (3, 1), (40, 2), (300, 0), (257, 3)] {
            let y: Vec<[i16; D]> = (0..rings)
                .map(|c| {
                    std::array::from_fn(|k| match mode {
                        0 => rng.next_u64() as i16,
                        1 => extremes[(c * 7 + k) % extremes.len()],
                        2 => if (c + k) % 2 == 0 { i16::MIN } else { i16::MAX },
                        _ => ((rng.next_u64() % 2049) as i64 - 1024) as i16,
                    })
                })
                .collect();
            let ys = NormWitnessSlice::I16(&y);
            let want = (
                norm_round0_body_range(&ys, 0, rings),
                norm_round1_body_range(&ys, 0, rings),
                norm_round2_body_range(&ys, 0, rings),
            );
            let scalar = norm_round_sums_from_moments(&norm_moments8_range_scalar(&y, 0, rings));
            assert!(scalar == want, "scalar rings={rings} mode={mode}");
            let disp = norm_moments8_range(&y, 0, rings);
            assert!(norm_round_sums_from_moments(&disp) == want, "dispatch rings={rings} mode={mode}");
            for th in [1usize, 4, 16] {
                assert!(norm_round012_body_sums_par(&y, rings, th) == want, "par rings={rings} th={th}");
            }
        }

        for &(body_rings, pad_vars) in &[(0usize, 0usize), (1, 0), (7, 1), (513, 0), (1025, 1)] {
            let mut body = vec![[0i16; D]; body_rings];
            for col in &mut body {
                for c in col.iter_mut() {
                    *c = ((rng.next_u64() % 2001) as i64 - 1000) as i16;
                }
            }
            let beta = 200_000u64;
            let y = append_norm_slack_i16(&body, beta).expect("valid slack");
            let num_vars = exact_norm_num_vars(y.len()) + pad_vars;
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
            let run = |moments: bool, fast: bool, th: usize| {
                let mut tr = make_statement_transcript(b"sc-norm-moments");
                let opts = NormProveOpts { fast, zeroed: true, par_alloc: false, moments };
                let (pf, fin) = prove_exact_norm_cubic_inner_opts(
                    NormWitnessSlice::I16(&y),
                    num_vars,
                    beta,
                    &mask,
                    &mut tr,
                    th,
                    opts,
                );
                (pf, fin, tr.challenge_fq4(b"post"))
            };
            let want = run(false, true, 1);
            for th in [1usize, 4, 16] {
                assert!(run(true, true, th) == want, "body={body_rings} pad={pad_vars} th={th}");
            }
            assert!(run(true, false, 4) == want, "legacy body={body_rings} pad={pad_vars}");
        }
    }

    /// Zero-page and serially filled folded tables give identical `SC_norm` proofs, finals and
    /// transcripts for the fused path across sizes, padding depths and thread counts.
    #[test]
    fn sc_norm_zeroed_tables_match_serial_fill() {
        let mut rng =
            crate::zk::Shake256Rng::from_seed(b"sc-norm-calloc", &crate::zk::test_seed(b"v1"));
        for &(body_rings, pad_vars) in &[(0usize, 0usize), (1, 1), (5, 0), (513, 0), (1300, 2)] {
            let mut body = vec![[0i16; D]; body_rings];
            for col in &mut body {
                for c in col.iter_mut() {
                    *c = ((rng.next_u64() % 4001) as i64 - 2000) as i16;
                }
            }
            let beta = 400_000u64;
            let y = append_norm_slack_i16(&body, beta).expect("valid slack");
            let num_vars = exact_norm_num_vars(y.len()) + pad_vars;
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
            let run = |zeroed: bool, th: usize| {
                let mut tr = make_statement_transcript(b"sc-norm-calloc");
                let opts = NormProveOpts { fast: true, zeroed, par_alloc: false, moments: false };
                let (pf, fin) = prove_exact_norm_cubic_inner_opts(
                    NormWitnessSlice::I16(&y),
                    num_vars,
                    beta,
                    &mask,
                    &mut tr,
                    th,
                    opts,
                );
                (pf, fin, tr.challenge_fq4(b"post"))
            };
            let want = run(false, 1);
            for th in [1usize, 4, 16] {
                assert!(run(true, th) == want, "body={body_rings} pad={pad_vars} th={th}");
            }
        }
    }

    #[test]
    fn sc_norm_soundness_rejects_norm_beta_plus_1_non_boolean_slack_and_x56_overflow() {
        let mut rng = crate::zk::Shake256Rng::from_seed(b"sc-norm-sound", &crate::zk::test_seed(b"v1"));
        let beta = 200u64;
        let num_ring_elems = 3usize; // 2 body rings + 1 slack ring
        let num_vars = exact_norm_num_vars(num_ring_elems);

        let check_rejected_i16 = |bad_y: &[[i16; D]], label: &str, rng: &mut crate::zk::Shake256Rng| {
            let mask = CubicUniSumMask4::sample_uniform(rng, num_vars);
            let sm = QuadSchnorrMask4::sample_uniform(rng);

            // (a) Honest prover transcript on invalid witness fails final-claim opening check.
            let mut tr_p = make_statement_transcript(b"sound-honest");
            let (pf, _, _) =
                prove_exact_norm_zk_i16_with_threads(bad_y, num_vars, beta, &mask, &sm, &mut tr_p, 1);
            let mut tr_v = make_statement_transcript(b"sound-honest");
            let honest_accepted = match verify_exact_norm_zk(&pf, num_ring_elems, num_vars, beta, &mut tr_v) {
                None => false,
                Some(claim) => claim.check_witness_and_masks_i16(bad_y, &mask, &sm),
            };
            assert!(
                !honest_accepted,
                "{label}: honest prover on invalid witness unexpectedly passed exact-norm check"
            );

            // (b) Forging prover forcing all round sum checks fails final-claim opening check.
            let mut tr_fp = make_statement_transcript(b"sound-forge");
            let forged = forge_exact_norm_zk_i16(bad_y, num_vars, beta, &mask, &sm, &mut tr_fp);
            let mut tr_fv = make_statement_transcript(b"sound-forge");
            let claim = verify_exact_norm_zk(&forged, num_ring_elems, num_vars, beta, &mut tr_fv)
                .expect("forged round sums satisfy round invariant");
            assert!(
                !claim.check_witness_and_masks_i16(bad_y, &mask, &sm),
                "{label}: forged proof unexpectedly satisfied final-claim opening check"
            );
            let y_eval = mle_eval_i16_rings_fq4(bad_y, num_vars, &claim.sumcheck.sigma);
            assert!(
                !claim.sumcheck.check_direct_evals(y_eval, mask.eval(&claim.sumcheck.sigma)),
                "{label}: forged proof unexpectedly passed direct final eval check"
            );
        };

        // 1. Witness with norm beta + 1 (= 201) and zero slack (cannot construct honest slack).
        let mut body_over = vec![[0i16; D]; 2];
        body_over[0][0] = (beta + 1) as i16;
        assert!(append_norm_slack_i16(&body_over, beta).is_none());
        let mut y_over = body_over.clone();
        y_over.push([0i16; D]);
        check_rejected_i16(&y_over, "norm beta+1 with zero slack", &mut rng);

        // 2. Witness with norm beta + 1 trying non-boolean negative slack x_0 = -(2*beta + 1)
        //    so ||Y_body||^2 + 2^0 * x_0 == beta^2 holds while x_0(x_0 - 1) != 0!
        let mut y_neg_slack = body_over.clone();
        let mut bad_slack = [0i16; D];
        bad_slack[0] = -((2 * beta + 1) as i16);
        y_neg_slack.push(bad_slack);
        check_rejected_i16(&y_neg_slack, "norm beta+1 with negative non-boolean slack", &mut rng);

        // 3. Valid body norm ||Y_body||^2 = beta^2 - 2 with non-boolean slack x_0 = 2, x_1 = 0
        //    (weighted sum matches beta^2 exactly, but x_0 = 2 is not boolean!).
        let mut body_m2 = vec![[0i16; D]; 2];
        // beta = 200 -> beta^2 - 2 = 39_998 = 199^2 + 19^2 + 6^2 + 0... let's fill greedily.
        let mut rem = (beta as u128) * (beta as u128) - 2;
        let mut idx = 0usize;
        while rem > 0 {
            let r = rem.isqrt();
            body_m2[idx / D][idx % D] = r as i16;
            rem -= r * r;
            idx += 1;
        }
        let mut y_nonbool_pos = body_m2.clone();
        let mut s_two = [0i16; D];
        s_two[0] = 2;
        y_nonbool_pos.push(s_two);
        check_rejected_i16(&y_nonbool_pos, "non-boolean slack x_0 = 2", &mut rng);

        // 4. Non-boolean slack at highest binary bit k = 55 (x_55 = 2 and x_55 = -1).
        let mut y_bit55 = append_norm_slack_i16(&body_m2, beta).unwrap();
        y_bit55[2][55] = 2;
        check_rejected_i16(&y_bit55, "non-boolean slack x_55 = 2", &mut rng);
        y_bit55[2][55] = -1;
        check_rejected_i16(&y_bit55, "non-boolean slack x_55 = -1", &mut rng);

        // 5. Norm smuggling in x_56..x_63: valid body ||Y_body||_2 == beta with x_{0..55} = 0
        //    and x_56 = 1 (or x_63 = -1), rejected because x_{56..63} are in I_sq!
        let mut body_eq = vec![[0i16; D]; 2];
        body_eq[0][0] = beta as i16;
        let mut y_x56 = append_norm_slack_i16(&body_eq, beta).unwrap();
        y_x56[2][56] = 1;
        check_rejected_i16(&y_x56, "x_56 = 1 norm overflow", &mut rng);
        let mut y_x63 = append_norm_slack_i16(&body_eq, beta).unwrap();
        y_x63[2][63] = -1;
        check_rejected_i16(&y_x63, "x_63 = -1 norm overflow", &mut rng);

        // 6. i32 witness with norm beta32 + 1 rejected as well.
        let beta32 = 100_000u64;
        let mut body32_over = vec![[0i32; D]; 2];
        body32_over[0][0] = (beta32 + 1) as i32;
        assert!(append_norm_slack_i32(&body32_over, beta32).is_none());
        let mut y32_over = body32_over;
        y32_over.push([0i32; D]);
        let mask32 = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
        let sm32 = QuadSchnorrMask4::sample_uniform(&mut rng);
        let mut tr_p32 = make_statement_transcript(b"sound-i32");
        let (pf32, _, _) = prove_exact_norm_zk_i32_with_threads(
            &y32_over, num_vars, beta32, &mask32, &sm32, &mut tr_p32, 1,
        );
        let mut tr_v32 = make_statement_transcript(b"sound-i32");
        let ok32 = match verify_exact_norm_zk(&pf32, num_ring_elems, num_vars, beta32, &mut tr_v32) {
            None => false,
            Some(claim) => claim.check_witness_and_masks_i32(&y32_over, &mask32, &sm32),
        };
        assert!(!ok32);

        // 7. Tampering proof fields, non-canonical limbs, or beta^2 >= P must be rejected.
        let y_valid = append_norm_slack_i16(&body_eq, beta).unwrap();
        let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
        let sm = QuadSchnorrMask4::sample_uniform(&mut rng);
        let mut tr_p = make_statement_transcript(b"tamper-base");
        let (pf, _, _) =
            prove_exact_norm_zk_i16_with_threads(&y_valid, num_vars, beta, &mask, &sm, &mut tr_p, 1);

        // Tamper mask_sum -> fails opening check.
        let mut bad_ms = pf.clone();
        bad_ms.sumcheck.mask_sum = bad_ms.sumcheck.mask_sum.add(Fq4::ONE);
        let mut tr_t = make_statement_transcript(b"tamper-base");
        let ok_ms = match verify_exact_norm_zk(&bad_ms, num_ring_elems, num_vars, beta, &mut tr_t) {
            None => false,
            Some(claim) => claim.check_witness_and_masks_i16(&y_valid, &mask, &sm),
        };
        assert!(!ok_ms);

        // Tamper Schnorr z -> fails opening check.
        let mut bad_z = pf.clone();
        bad_z.schnorr.z = bad_z.schnorr.z.add(Fq4::U);
        let mut tr_z = make_statement_transcript(b"tamper-base");
        let claim_z = verify_exact_norm_zk(&bad_z, num_ring_elems, num_vars, beta, &mut tr_z)
            .expect("transcript parses");
        assert!(!claim_z.check_witness_and_masks_i16(&y_valid, &mask, &sm));

        // Non-canonical limb and beta^2 >= P.
        let mut nc = pf.clone();
        nc.sumcheck.mask_sum.c0.c0 = F(P);
        let mut tr_nc = make_statement_transcript(b"tamper-base");
        assert!(verify_exact_norm_zk(&nc, num_ring_elems, num_vars, beta, &mut tr_nc).is_none());

        let mut tr_ov = make_statement_transcript(b"tamper-base");
        assert!(
            verify_exact_norm_zk(&pf, num_ring_elems, num_vars, MAX_EXACT_NORM_BETA + 1, &mut tr_ov)
                .is_none()
        );
    }

    #[test]
    fn sc_norm_transcript_witness_invariance() {
        // Verify that the SC_norm + Y-Schnorr transcript distribution does not depend on the
        // witness: compare Y^(0) (all-zero body, full binary slack) vs Y^(1) (maximal body
        // ||Y_body||_2 == beta, zero slack) sharing the exact same public beta and padding.
        let mut rng = crate::zk::Shake256Rng::from_seed(b"sc-norm-inv", &crate::zk::test_seed(b"v1"));
        let beta = 256u64;
        let body0 = vec![[0i16; D]; 4];
        let mut body1 = vec![[0i16; D]; 4];
        for col in 0..4 {
            for k in 0..D {
                body1[col][k] = if (col + k) % 2 == 0 { 16 } else { -16 };
            }
        }
        let y0 = append_norm_slack_i16(&body0, beta).expect("y0 slack");
        let y1 = append_norm_slack_i16(&body1, beta).expect("y1 slack");
        assert_eq!(y1[4], [0i16; D], "y1 must hit exact beta with zero slack");
        assert_ne!(y0[4], [0i16; D], "y0 must have non-zero slack");

        let num_ring_elems = y0.len(); // 5 rings -> 320 entries -> ell = 9
        let num_vars = exact_norm_num_vars(num_ring_elems);
        let n_runs = 1_200usize;
        let num_bins = 16usize;
        let ks_crit = 1.9495 * (2.0 / (n_runs as f64)).sqrt();
        let inv_p = 1.0 / (P as f64);

        let mut collect = |y: &[[i16; D]]| {
            let mut v_ms = Vec::with_capacity(n_runs);
            let mut v_h0_0 = Vec::with_capacity(n_runs);
            let mut v_h0_2 = Vec::with_capacity(n_runs);
            let mut v_hl_3 = Vec::with_capacity(n_runs);
            let mut v_c0 = Vec::with_capacity(n_runs);
            let mut v_c1 = Vec::with_capacity(n_runs);
            let mut v_z = Vec::with_capacity(n_runs);
            let mut bins_ms = vec![0usize; num_bins];
            let mut bins_h0 = vec![0usize; num_bins];
            let mut bins_z = vec![0usize; num_bins];

            for i in 0..n_runs {
                let mask = CubicUniSumMask4::sample_uniform(&mut rng, num_vars);
                let sm = QuadSchnorrMask4::sample_uniform(&mut rng);
                let mut tr_p = make_statement_transcript(b"inv-sc-norm");
                tr_p.absorb_u64(b"run", i as u64);
                let (pf, _, _) =
                    prove_exact_norm_zk_i16_with_threads(y, num_vars, beta, &mask, &sm, &mut tr_p, 1);

                // Verify every single proof on the spot.
                let mut tr_v = make_statement_transcript(b"inv-sc-norm");
                tr_v.absorb_u64(b"run", i as u64);
                let claim = verify_exact_norm_zk(&pf, num_ring_elems, num_vars, beta, &mut tr_v)
                    .expect("honest proof must verify");
                assert!(claim.check_witness_and_masks_i16(y, &mask, &sm));

                let u_ms = (pf.sumcheck.mask_sum.c0.c0.0 as f64) * inv_p;
                let u_h0_0 = (pf.sumcheck.round_polys[0][0].c0.c1.0 as f64) * inv_p;
                let u_h0_2 = (pf.sumcheck.round_polys[0][1].c1.c0.0 as f64) * inv_p;
                let u_hl_3 = (pf.sumcheck.round_polys[num_vars - 1][2].c1.c1.0 as f64) * inv_p;
                let u_c0 = (pf.schnorr.c0.c0.c0.0 as f64) * inv_p;
                let u_c1 = (pf.schnorr.c1.c1.c0.0 as f64) * inv_p;
                let u_z = (pf.schnorr.z.c1.c1.0 as f64) * inv_p;

                v_ms.push(u_ms);
                v_h0_0.push(u_h0_0);
                v_h0_2.push(u_h0_2);
                v_hl_3.push(u_hl_3);
                v_c0.push(u_c0);
                v_c1.push(u_c1);
                v_z.push(u_z);

                bins_ms[((u_ms * (num_bins as f64)) as usize).min(num_bins - 1)] += 1;
                bins_h0[((u_h0_0 * (num_bins as f64)) as usize).min(num_bins - 1)] += 1;
                bins_z[((u_z * (num_bins as f64)) as usize).min(num_bins - 1)] += 1;
            }
            (v_ms, v_h0_0, v_h0_2, v_hl_3, v_c0, v_c1, v_z, bins_ms, bins_h0, bins_z)
        };

        let a = collect(&y0);
        let b = collect(&y1);

        for (label, sa, sb) in [
            ("mask_sum", &a.0, &b.0),
            ("h_0(0)", &a.1, &b.1),
            ("h_0(2)", &a.2, &b.2),
            ("h_last(3)", &a.3, &b.3),
            ("schnorr_c0", &a.4, &b.4),
            ("schnorr_c1", &a.5, &b.5),
            ("schnorr_z", &a.6, &b.6),
        ] {
            let d = ks_two_sample_f64_sc(sa, sb);
            eprintln!("SC_norm inv {label}: KS D={d:.4} (crit={ks_crit:.4})");
            assert!(d < ks_crit, "SC_norm {label} KS D={d:.4} >= crit={ks_crit:.4}");
        }

        for (label, ca, cb) in [
            ("mask_sum", &a.7, &b.7),
            ("h_0(0)", &a.8, &b.8),
            ("schnorr_z", &a.9, &b.9),
        ] {
            let (chi2, df) = chi2_two_sample_sc(ca, cb);
            let exp = (n_runs as f64) / (num_bins as f64);
            let u_chi2: f64 = ca.iter().map(|&c| ((c as f64) - exp).powi(2) / exp).sum();
            eprintln!(
                "SC_norm inv {label}: 2-sample chi2={chi2:.2}/df={df} unif_chi2={u_chi2:.2}/df={} (crit={:.2})",
                num_bins - 1,
                chi2_crit_001_sc(df)
            );
            assert!(
                chi2 < chi2_crit_001_sc(df),
                "SC_norm {label} 2-sample chi2={chi2:.3} >= crit (df={df})"
            );
            assert!(
                u_chi2 < chi2_crit_001_sc(num_bins - 1),
                "SC_norm {label} uniformity chi2={u_chi2:.3}"
            );
        }
    }

    #[test]
    fn causal_rej0_jl_then_sc_norm_pipeline_i16_and_i32() {
        // End-to-end causal execution order on a shared transcript:
        //   Step A: Bimodal Rej_0 JL (with local u_JL retries) -> Sign Schnorr (b^2 = 1)
        //   Step B: Exact-norm cubic SC_norm -> Y-Schnorr
        // Verify bit-identical prover/verifier transcripts and all openings for i16 and i32.
        use crate::jl::{
            absorb_bimodal_jl_commitment, prove_bimodal_jl_512_i16_with_threads,
            prove_bimodal_jl_512_i32_with_threads, verify_bimodal_jl_512,
            verify_bimodal_jl_commitment_opening, BimodalJlCommitParams, BimodalJlCommitter,
            BimodalJlParams,
        };

        let mut rng = crate::zk::Shake256Rng::from_seed(b"causal-pipeline", &crate::zk::test_seed(b"v1"));
        let commit_params = BimodalJlCommitParams::with_crt_blinding(
            2,
            11,
            6,
            8,
            [0x77u8; 32],
            [0x88u8; 32],
        );
        let committer = BimodalJlCommitter::new(commit_params.clone());

        // --- i16 (level 1, gamma = 0.80) ---
        let beta16 = 512u64;
        let mut body16 = vec![[0i16; D]; 3];
        for col in 0..3 {
            for k in 0..D {
                body16[col][k] = ((rng.next_u64() % 41) as i64 - 20) as i16;
            }
        }
        let y16 = append_norm_slack_i16(&body16, beta16).unwrap();
        let num_vars16 = exact_norm_num_vars(y16.len());
        let jl_params16 = BimodalJlParams::level1(beta16);

        let sign_mask16 = QuadSchnorrMask4::sample_uniform(&mut rng);
        let norm_mask16 = CubicUniSumMask4::sample_uniform(&mut rng, num_vars16);
        let y_mask16 = QuadSchnorrMask4::sample_uniform(&mut rng);

        let mut tr_p = make_statement_transcript(b"causal-i16");
        let jl_out = prove_bimodal_jl_512_i16_with_threads(
            &y16,
            &jl_params16,
            &mut tr_p,
            &mut rng,
            2,
            |ym, b, tr, r| committer.commit_and_absorb(ym, b, tr, r),
        )
        .expect("i16 JL must accept");
        let (sign_pf, _) = prove_sign_schnorr(jl_out.sign, &sign_mask16, &mut tr_p);
        let (norm_pf, _, _) = prove_exact_norm_zk_i16_with_threads(
            &y16, num_vars16, beta16, &norm_mask16, &y_mask16, &mut tr_p, 2,
        );

        let mut tr_v = make_statement_transcript(b"causal-i16");
        absorb_bimodal_jl_commitment(&mut tr_v, &jl_out.commit.u_jl);
        let v_seeds =
            verify_bimodal_jl_512(&mut tr_v, &jl_out.p_jl, &jl_params16).expect("JL verify");
        assert_eq!(v_seeds, jl_out.jl_seeds);
        assert!(verify_bimodal_jl_commitment_opening(
            &commit_params,
            &jl_out.commit,
            &jl_out.y_mask,
            jl_out.sign
        ));
        let sign_claim = verify_sign_schnorr(&sign_pf, &mut tr_v).expect("sign Schnorr verify");
        assert!(sign_claim.check_openings(Fq4::from_i64(jl_out.sign as i64), Fq4::ZERO, &sign_mask16));
        let norm_claim = verify_exact_norm_zk(&norm_pf, y16.len(), num_vars16, beta16, &mut tr_v)
            .expect("SC_norm verify");
        assert!(norm_claim.check_witness_and_masks_i16(&y16, &norm_mask16, &y_mask16));
        assert_eq!(tr_p.challenge_fq4(b"final"), tr_v.challenge_fq4(b"final"));

        // --- i32 (levels 2..7, gamma = 1.25) ---
        let beta32 = 500_000u64;
        let mut body32 = vec![[0i32; D]; 3];
        for col in 0..3 {
            for k in 0..D {
                body32[col][k] = ((rng.next_u64() % 40_001) as i64 - 20_000) as i32;
            }
        }
        let y32 = append_norm_slack_i32(&body32, beta32).unwrap();
        let num_vars32 = exact_norm_num_vars(y32.len());
        let jl_params32 = BimodalJlParams::level2_to_7(beta32);

        let sign_mask32 = QuadSchnorrMask4::sample_uniform(&mut rng);
        let norm_mask32 = CubicUniSumMask4::sample_uniform(&mut rng, num_vars32);
        let y_mask32 = QuadSchnorrMask4::sample_uniform(&mut rng);

        let mut tr_p32 = make_statement_transcript(b"causal-i32");
        let jl_out32 = prove_bimodal_jl_512_i32_with_threads(
            &y32,
            &jl_params32,
            &mut tr_p32,
            &mut rng,
            2,
            |ym, b, tr, r| committer.commit_and_absorb(ym, b, tr, r),
        )
        .expect("i32 JL must accept");
        let (sign_pf32, _) = prove_sign_schnorr(jl_out32.sign, &sign_mask32, &mut tr_p32);
        let (norm_pf32, _, _) = prove_exact_norm_zk_i32_with_threads(
            &y32, num_vars32, beta32, &norm_mask32, &y_mask32, &mut tr_p32, 2,
        );

        let mut tr_v32 = make_statement_transcript(b"causal-i32");
        absorb_bimodal_jl_commitment(&mut tr_v32, &jl_out32.commit.u_jl);
        let v_seeds32 =
            verify_bimodal_jl_512(&mut tr_v32, &jl_out32.p_jl, &jl_params32).expect("i32 JL verify");
        assert_eq!(v_seeds32, jl_out32.jl_seeds);
        let sign_claim32 = verify_sign_schnorr(&sign_pf32, &mut tr_v32).expect("i32 sign verify");
        assert!(sign_claim32.check_openings(
            Fq4::from_i64(jl_out32.sign as i64),
            Fq4::ZERO,
            &sign_mask32
        ));
        let norm_claim32 =
            verify_exact_norm_zk(&norm_pf32, y32.len(), num_vars32, beta32, &mut tr_v32)
                .expect("i32 SC_norm verify");
        assert!(norm_claim32.check_witness_and_masks_i32(&y32, &norm_mask32, &y_mask32));
        assert_eq!(tr_p32.challenge_fq4(b"final"), tr_v32.challenge_fq4(b"final"));
    }

    #[test]
    fn uni_sum_mask4_identities_and_scalar_roundtrip() {
        use crate::zk::Shake256Rng;
        let mut rng = Shake256Rng::from_seed(b"test-uni-sum-mask4", &[0x41u8; crate::zk::SECRET_SEED_BYTES]);

        for ell in [0usize, 1, 2, 5, 8, 24, 27] {
            let mask = UniSumMask4::sample_uniform(&mut rng, ell);
            assert_eq!(mask.num_vars(), ell);
            assert_eq!(mask.num_scalars(), 1 + 2 * ell);
            assert!(mask.is_canonical());

            let scalars = mask.to_scalars();
            assert_eq!(scalars.len(), 1 + 2 * ell);
            let rebuilt = UniSumMask4::from_scalars(&scalars).expect("roundtrip");
            assert_eq!(rebuilt, mask);

            // Check eval == <eval_weights(point), to_scalars()>.
            let point: Vec<Fq4> = (0..ell).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let weights = UniSumMask4::eval_weights(&point);
            assert_eq!(weights.len(), scalars.len());
            let mut dot = Fq4::ZERO;
            for (&w, &s) in weights.iter().zip(scalars.iter()) {
                dot = dot.add(w.mul(s));
            }
            assert_eq!(dot, mask.eval(&point));

            // Check total_sum against brute-force hypercube sum for small ell.
            if ell <= 8 {
                let mut brute = Fq4::ZERO;
                for bits in 0..(1usize << ell) {
                    let mut x = Vec::with_capacity(ell);
                    for i in 0..ell {
                        x.push(if ((bits >> i) & 1) != 0 { Fq4::ONE } else { Fq4::ZERO });
                    }
                    brute = brute.add(mask.eval(&x));
                }
                assert_eq!(mask.total_sum(), brute, "total_sum mismatch for ell={ell}");
            }
        }
        assert!(UniSumMask4::from_scalars(&[]).is_none());
        assert!(UniSumMask4::from_scalars(&[Fq4::ONE, Fq4::ONE]).is_none());
    }

    #[test]
    fn masked_sc1_completeness_tamper_and_hidden_witness_invariance() {
        use crate::zk::Shake256Rng;

        let mut rng = Shake256Rng::from_seed(b"test-masked-sc1", &[0x5Bu8; crate::zk::SECRET_SEED_BYTES]);

        // 1. Completeness across small (ell <= 6) and large (ell > 6) Crop and Redact/Grayscale,
        //    both with delta_link = 0 and nonzero delta_link, across 1 and 4 threads.
        let cases: Vec<(EditDesc, usize, bool)> = vec![
            (EditDesc::Crop { w_in: 1, h_in: 1, channels: 1, x0: 0, y0: 0, cw: 1, ch: 1 }, 0, false),
            (EditDesc::Crop { w_in: 2, h_in: 1, channels: 1, x0: 1, y0: 0, cw: 1, ch: 1 }, 1, false),
            (EditDesc::Crop { w_in: 4, h_in: 4, channels: 3, x0: 1, y0: 1, cw: 2, ch: 2 }, 6, false),
            (EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 5, y0: 3, cw: 16, ch: 12 }, 12, false),
            (EditDesc::Crop { w_in: 32, h_in: 24, channels: 3, x0: 5, y0: 3, cw: 16, ch: 12 }, 12, true),
            (EditDesc::Grayscale { w_in: 16, h_in: 12 }, 10, true),
            (EditDesc::Redact { w_in: 16, h_in: 12, channels: 3, x0: 4, y0: 3, rw: 8, rh: 6, color: 0 }, 10, false),
        ];

        for (case_idx, (desc, ell_v, use_link)) in cases.iter().enumerate() {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let v: Vec<u8> = (0..n_v).map(|i| ((i * 37 + case_idx * 13 + 7) & 0xff) as u8).collect();
            let (w_pub, rem) = desc.apply(&v);

            let mask = UniSumMask4::sample_uniform(&mut rng, *ell_v);
            let delta_link = if *use_link { sample_fq4_from_rng(&mut rng) } else { Fq4::ZERO };

            let mut tr_p1 = Transcript::new(b"test-masked-sc1");
            let rho_w = tr_p1.challenge_vec_fq4(b"rho_w", ell_w);
            let mut tr_p4 = tr_p1.clone();
            let mut tr_v = tr_p1.clone();

            let out1 = prove_masked_sc1_ext(desc, &rho_w, &v, *ell_v, &mask, delta_link, &mut tr_p1, 1);
            let out4 = prove_masked_sc1_ext(desc, &rho_w, &v, *ell_v, &mask, delta_link, &mut tr_p4, 4);
            assert_eq!(out1.proof, out4.proof, "case {case_idx}: 1T vs 4T mismatch");
            assert_eq!(out1.sigma, out4.sigma);
            assert_eq!(out1.e_final, out4.e_final);
            assert!(!out1.rho.is_zero(), "rho_sc1 must be nonzero");

            // Reconstruct S_hat_sc1 deterministically on verifier side.
            let w_eval = mle_eval_u8_ext::<Fq4>(&w_pub, &rho_w);
            let ones_eval = crate::edit::eval_mle_ones_ext(m_w, &rho_w);
            let rem_eval = if desc.divisor() > 1 {
                let rem_f: Vec<F> = rem.iter().map(|&r| F::from_u64(r)).collect();
                let mut rem_pad = vec![F::ZERO; 1usize << ell_w];
                rem_pad[..rem_f.len()].copy_from_slice(&rem_f);
                mle_eval_base_ext::<Fq4>(&rem_pad, &rho_w)
            } else {
                Fq4::ZERO
            };
            let s_hat_sc1 = w_eval
                .mul_f(F::from_u64(desc.divisor()))
                .add(rem_eval)
                .sub(ones_eval.mul_f(F::from_u64(desc.shift())))
                .sub(desc.eval_redact_offset_ext(&rho_w))
                .add(delta_link);

            let claim = verify_masked_sc1_ext(&out1.proof, *ell_v, s_hat_sc1, &mut tr_v)
                .expect("honest masked SC1 must verify");
            assert_eq!(claim.rho, out1.rho);
            assert_eq!(claim.sigma, out1.sigma);
            assert_eq!(claim.e_final, out1.e_final);
            assert_eq!(tr_p1.challenge_fq4(b"post"), tr_v.challenge_fq4(b"post"));

            // Check hidden final identity matches direct public Q_T and MLE evaluations.
            let q_t_ref = desc.eval_q_t_fq4(&rho_w, &claim.sigma, 1);
            let v_ref = mle_eval_u8_ext::<Fq4>(&v, &claim.sigma);
            assert_eq!(out1.q_t_eval, q_t_ref);
            assert_eq!(out1.v_eval, v_ref);
            assert_eq!(out1.mask_eval, mask.eval(&claim.sigma));
            let expected_final = q_t_ref
                .mul(v_ref)
                .add(delta_link.mul_f(TWO_INV.pow(*ell_v as u64)))
                .add(claim.rho.mul(mask.eval(&claim.sigma)));
            assert_eq!(claim.e_final, expected_final);

            // Tamper checks.
            if *ell_v > 0 {
                let check_sc1_final = |pf: &MaskedSc1Proof4, claimed: Fq4| -> bool {
                    let mut tr_bad = Transcript::new(b"test-masked-sc1");
                    let _ = tr_bad.challenge_vec_fq4(b"rho_w", ell_w);
                    let Some(c) = verify_masked_sc1_ext(pf, *ell_v, claimed, &mut tr_bad) else {
                        return false;
                    };
                    let qt = desc.eval_q_t_fq4(&rho_w, &c.sigma, 1);
                    let ve = mle_eval_u8_ext::<Fq4>(&v, &c.sigma);
                    let rhs = qt
                        .mul(ve)
                        .add(delta_link.mul_f(TWO_INV.pow(*ell_v as u64)))
                        .add(c.rho.mul(mask.eval(&c.sigma)));
                    c.e_final == rhs
                };
                assert!(
                    !check_sc1_final(&out1.proof, s_hat_sc1.add(Fq4::ONE)),
                    "wrong claimed_sum must fail"
                );

                let mut bad_sum = out1.proof.clone();
                bad_sum.mask_sum = bad_sum.mask_sum.add(Fq4::ONE);
                assert!(!check_sc1_final(&bad_sum, s_hat_sc1));

                let mut bad_poly = out1.proof.clone();
                bad_poly.round_polys[0][0] = bad_poly.round_polys[0][0].add(Fq4::ONE);
                assert!(!check_sc1_final(&bad_poly, s_hat_sc1));

                let mut bad_len = out1.proof.clone();
                bad_len.round_polys.pop();
                let mut tr_bad = Transcript::new(b"test-masked-sc1");
                let _ = tr_bad.challenge_vec_fq4(b"rho_w", ell_w);
                assert!(verify_masked_sc1_ext(&bad_len, *ell_v, s_hat_sc1, &mut tr_bad).is_none());
            }
        }

        // 2. Witness-invariance sanity check: two completely different backgrounds sharing the
        //    same cropped output produce uniform-looking mask_sum and round_polys (exact Delta=0).
        let desc = EditDesc::Crop { w_in: 16, h_in: 12, channels: 3, x0: 4, y0: 3, cw: 8, ch: 6 };
        let ell_v = 10usize;
        let ell_w = (8 * 6 * 3usize).next_power_of_two().trailing_zeros() as usize;
        let v_a = vec![0u8; 16 * 12 * 3];
        let mut v_b = vec![255u8; 16 * 12 * 3];
        for dy in 0..6 {
            for dx in 0..8 {
                let off = ((3 + dy) * 16 + (4 + dx)) * 3;
                v_b[off..off + 3].copy_from_slice(&v_a[off..off + 3]);
            }
        }
        assert_eq!(desc.apply(&v_a).0, desc.apply(&v_b).0);

        let mut base_tr = Transcript::new(b"test-masked-sc1-inv");
        let rho_w = base_tr.challenge_vec_fq4(b"rho_w", ell_w);
        let w_eval = mle_eval_u8_ext::<Fq4>(&desc.apply(&v_a).0, &rho_w);

        let mut bins_a = [0u64; 16];
        let mut bins_b = [0u64; 16];
        let trials = 256usize;
        for _ in 0..trials {
            let ma = UniSumMask4::sample_uniform(&mut rng, ell_v);
            let mb = UniSumMask4::sample_uniform(&mut rng, ell_v);
            let mut ta = base_tr.clone();
            let mut tb = base_tr.clone();
            let pa = prove_masked_sc1_ext(&desc, &rho_w, &v_a, ell_v, &ma, Fq4::ZERO, &mut ta, 1);
            let pb = prove_masked_sc1_ext(&desc, &rho_w, &v_b, ell_v, &mb, Fq4::ZERO, &mut tb, 1);
            assert!(verify_masked_sc1_ext(&pa.proof, ell_v, w_eval, &mut base_tr.clone()).is_some());
            assert!(verify_masked_sc1_ext(&pb.proof, ell_v, w_eval, &mut base_tr.clone()).is_some());
            // Collect top 4 bits of round 0 h(0) limb 0 and mask_sum limb 0.
            bins_a[(pa.proof.round_polys[0][0].to_base_coeffs()[0].0 >> 60) as usize] += 1;
            bins_b[(pb.proof.round_polys[0][0].to_base_coeffs()[0].0 >> 60) as usize] += 1;
        }
        // Two-sample chi-square across 16 bins (df = 15, p = 0.001 threshold ~ 37.7).
        let mut chi2 = 0.0f64;
        for i in 0..16 {
            let a = bins_a[i] as f64;
            let b = bins_b[i] as f64;
            if a + b > 0.0 {
                chi2 += (a - b) * (a - b) / (a + b);
            }
        }
        assert!(chi2 < 38.0, "masked SC1 two-sample chi2 too large: {chi2}");
    }

    #[test]
    fn masked_sc2_completeness_delta_link_cancellation_tamper_and_hiding() {
        use crate::edit::eval_mle_ones_ext;
        use crate::rangeproof::{
            combine_folded_nu_evals, decompose_remainders_compact, nu_bits_quadratic_coeffs,
            overlap_weights, pack_compact_bit_planes_packed_par, prove_nu_bits_schnorr,
            verify_nu_bits_schnorr, NuBitsSchnorrMask4,
        };
        use crate::zk::Shake256Rng;

        let mut rng = Shake256Rng::from_seed(b"test-masked-sc2", &[0x8Cu8; crate::zk::SECRET_SEED_BYTES]);

        // 1. Standalone completeness across ell_w = 0, small (<= 6), and switchover (> 6),
        //    plus packed vs compact parity and thread invariance (1 vs 4).
        for &(m_w, divisor) in &[(1usize, 9u64), (5, 9), (37, 100), (257, 2_070_601), (9_001, 100)] {
            let weights = overlap_weights(divisor);
            let l_planes = weights.len();
            let rem: Vec<u64> = (0..m_w)
                .map(|i| ((i as u64).wrapping_mul(7919) + 13) % divisor)
                .collect();
            let planes = decompose_remainders_compact(&rem, divisor);
            let (_, packed, _) = pack_compact_bit_planes_packed_par(&rem, divisor, 4, 2);
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;

            let rho_w: Vec<Fq4> = (0..ell_w).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let tau_w: Vec<Fq4> = (0..ell_w).map(|_| sample_fq4_from_rng(&mut rng)).collect();
            let gamma = sample_fq4_from_rng(&mut rng);
            let beta_bit = sample_fq4_from_rng(&mut rng);
            let mask = CubicUniSumMask4::sample_uniform(&mut rng, ell_w);
            let delta_link = sample_fq4_from_rng(&mut rng);

            let mut tr_c1 = Transcript::new(b"test-masked-sc2");
            let out_c1 = prove_masked_fused_range_cubic_ext(
                &planes, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &mask, delta_link,
                &mut tr_c1, 1,
            );
            let mut tr_p4 = Transcript::new(b"test-masked-sc2");
            let out_p4 = prove_masked_fused_range_cubic_packed_ext(
                &packed, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &mask, delta_link,
                &mut tr_p4, 4,
            );
            assert_eq!(out_c1.proof, out_p4.proof);
            assert_eq!(out_c1.sigma, out_p4.sigma);
            assert_eq!(out_c1.nu_bits, out_p4.nu_bits);
            assert_eq!(out_c1.e_final, out_p4.e_final);
            assert_eq!(out_c1.mask_eval, mask.eval(&out_c1.sigma));
            assert_eq!(out_c1.proof.serialized_bytes(), 64 + 96 * ell_w);

            let eq_r = eq_table_ext(&rho_w);
            let expected_rem: Fq4 = rem
                .iter()
                .enumerate()
                .fold(Fq4::ZERO, |acc, (k, &r)| acc.add(eq_r[k].mul_f(F::from_u64(r))));
            assert_eq!(out_c1.proof.s_rem_hat, expected_rem.add(delta_link));

            let mut tr_v = Transcript::new(b"test-masked-sc2");
            let vclaim = verify_masked_fused_range_cubic_ext(&out_c1.proof, ell_w, l_planes, &mut tr_v)
                .expect("honest masked SC2 must verify");
            assert_eq!(vclaim.s_rem_hat, out_c1.proof.s_rem_hat);
            assert_eq!(vclaim.rho, out_c1.rho);
            assert_eq!(vclaim.sigma, out_c1.sigma);
            assert_eq!(vclaim.e_final, out_c1.e_final);

            // Tamper checks.
            let check_sc2_final = |pf: &MaskedSc2Proof4| -> bool {
                let Some(vc) = verify_masked_fused_range_cubic_ext(
                    pf,
                    ell_w,
                    l_planes,
                    &mut Transcript::new(b"test-masked-sc2"),
                ) else {
                    return false;
                };
                let (a_c, b_c) =
                    nu_bits_quadratic_coeffs(&weights, &rho_w, &tau_w, &vc.sigma, gamma, beta_bit);
                let mut f_eval = Fq4::ZERO;
                for l in 0..l_planes {
                    let nu = mle_eval_u8_ext::<Fq4>(&planes[l], &vc.sigma);
                    f_eval = f_eval.add(a_c[l].mul(nu.square())).add(b_c[l].mul(nu));
                }
                let rhs = f_eval
                    .add(delta_link.mul_f(TWO_INV.pow(ell_w as u64)))
                    .add(vc.rho.mul(mask.eval(&vc.sigma)));
                vc.e_final == rhs
            };
            let mut bad_s = out_c1.proof.clone();
            bad_s.s_rem_hat = bad_s.s_rem_hat.add(Fq4::ONE);
            if ell_w > 0 {
                assert!(!check_sc2_final(&bad_s));
            }
            let mut bad_g = out_c1.proof.clone();
            bad_g.mask_sum = bad_g.mask_sum.add(Fq4::ONE);
            if ell_w > 0 {
                assert!(!check_sc2_final(&bad_g));
                let mut bad_poly = out_c1.proof.clone();
                bad_poly.round_polys[0][0] = bad_poly.round_polys[0][0].add(Fq4::ONE);
                assert!(!check_sc2_final(&bad_poly));
                let mut bad_len = out_c1.proof.clone();
                bad_len.round_polys.pop();
                assert!(verify_masked_fused_range_cubic_ext(
                    &bad_len, ell_w, l_planes, &mut Transcript::new(b"test-masked-sc2"),
                )
                .is_none());
            }
            let mut nc = out_c1.proof.clone();
            nc.s_rem_hat.c0.c0 = F(P);
            assert!(verify_masked_fused_range_cubic_ext(
                &nc, ell_w, l_planes, &mut Transcript::new(b"test-masked-sc2"),
            )
            .is_none());
        }

        // 2. End-to-end delta_link cancellation between masked SC2 + nu_bits Schnorr + masked SC1
        //    across Grayscale, BoxBlur, and Resize, plus non-binary out-of-range rejection.
        let edits = [
            EditDesc::Grayscale { w_in: 16, h_in: 12 },
            EditDesc::BoxBlur { w_in: 16, h_in: 12, channels: 3 },
            EditDesc::Resize { w_in: 16, h_in: 12, channels: 3, w_out: 8, h_out: 6 },
        ];
        for desc in &edits {
            let n_v = desc.input_len().unwrap();
            let m_w = desc.output_len().unwrap();
            let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let v: Vec<u8> = (0..n_v).map(|i| ((i * 53 + 17) & 0xff) as u8).collect();
            let (w_pub, rem_vals) = desc.apply(&v);
            let weights = overlap_weights(desc.divisor());
            let l_planes = weights.len();
            let planes = decompose_remainders_compact(&rem_vals, desc.divisor());

            let delta_link = sample_fq4_from_rng(&mut rng);
            let sc2_mask = CubicUniSumMask4::sample_uniform(&mut rng, ell_w);
            let nu_mask = NuBitsSchnorrMask4::sample_uniform(&mut rng, l_planes);
            let sc1_mask = UniSumMask4::sample_uniform(&mut rng, ell_v);

            // Prover side.
            let mut tr_p = Transcript::new(b"test-sc2-sc1-link");
            let rho_w = tr_p.challenge_vec_fq4(b"rho_w", ell_w);
            let tau_w = tr_p.challenge_vec_fq4(b"tau_w", ell_w);
            let gamma = tr_p.challenge_fq4(b"gamma_sc2");
            let beta_bit = tr_p.challenge_fq4(b"beta_bit");

            let sc2_out = prove_masked_fused_range_cubic_ext(
                &planes, m_w, ell_w, &weights, &rho_w, &tau_w, gamma, beta_bit, &sc2_mask,
                delta_link, &mut tr_p, 2,
            );
            let (a_c, b_c) = nu_bits_quadratic_coeffs(
                &weights, &rho_w, &tau_w, &sc2_out.sigma, gamma, beta_bit,
            );
            let (nu_pf, _chi_p, eta_p) =
                prove_nu_bits_schnorr(&a_c, &b_c, &sc2_out.nu_bits, &nu_mask, &mut tr_p);
            let sc1_out = prove_masked_sc1_ext(
                desc, &rho_w, &v, ell_v, &sc1_mask, delta_link, &mut tr_p, 2,
            );

            // Verifier side: reconstruct S_hat_sc1 from public w_pub and sc2.s_rem_hat (delta_link cancels!).
            let mut tr_v = Transcript::new(b"test-sc2-sc1-link");
            let rho_wv = tr_v.challenge_vec_fq4(b"rho_w", ell_w);
            let tau_wv = tr_v.challenge_vec_fq4(b"tau_w", ell_w);
            let gamma_v = tr_v.challenge_fq4(b"gamma_sc2");
            let beta_bit_v = tr_v.challenge_fq4(b"beta_bit");
            let sc2_claim =
                verify_masked_fused_range_cubic_ext(&sc2_out.proof, ell_w, l_planes, &mut tr_v)
                    .expect("masked SC2 verify");
            let (av, bv) = nu_bits_quadratic_coeffs(
                &weights, &rho_wv, &tau_wv, &sc2_claim.sigma, gamma_v, beta_bit_v,
            );
            let nu_claim = verify_nu_bits_schnorr(&nu_pf, &av, &bv, sc2_claim.e_final, &mut tr_v)
                .expect("nu_bits Schnorr verify");
            assert_eq!(nu_claim.eta_fold, eta_p);

            let w_eval = mle_eval_u8_ext::<Fq4>(&w_pub, &rho_wv);
            let ones_eval = eval_mle_ones_ext(m_w, &rho_wv);
            let s_hat_sc1 = w_eval
                .mul_f(F::from_u64(desc.divisor()))
                .add(sc2_claim.s_rem_hat)
                .sub(ones_eval.mul_f(F::from_u64(desc.shift())));
            let sc1_claim = verify_masked_sc1_ext(&sc1_out.proof, ell_v, s_hat_sc1, &mut tr_v)
                .expect("masked SC1 verify with cancelled delta_link");

            // Check both final openings match exact hidden witness values.
            let m_lin2 = delta_link
                .mul_f(TWO_INV.pow(ell_w as u64))
                .add(sc2_claim.rho.mul(sc2_mask.eval(&sc2_claim.sigma)));
            let y_rem_ct = combine_folded_nu_evals(&sc2_out.nu_bits, nu_claim.eta_fold);
            assert!(nu_claim.check_openings(y_rem_ct, m_lin2, &nu_mask));

            let qt = desc.eval_q_t_fq4(&rho_wv, &sc1_claim.sigma, 1);
            let v_eval = mle_eval_u8_ext::<Fq4>(&v, &sc1_claim.sigma);
            assert_eq!(
                qt.mul(v_eval)
                    .add(delta_link.mul_f(TWO_INV.pow(ell_v as u64)))
                    .add(sc1_claim.rho.mul(sc1_mask.eval(&sc1_claim.sigma))),
                sc1_claim.e_final
            );

            // Non-binary out-of-range forgery (decrement w[k] by 1, add D to rem[k]):
            // SC2 Booleanity pollutes s_rem_hat so SC1's cancelled claim fails verification!
            let k_forged = w_pub.iter().position(|&px| px >= 1).unwrap();
            let mut bad_w = w_pub.clone();
            bad_w[k_forged] -= 1;
            let mut bad_planes = planes.clone();
            bad_planes[0][k_forged] += 2;
            for pl in bad_planes.iter_mut().skip(1) {
                pl[k_forged] += 1;
            }
            let mut tr_fp = Transcript::new(b"test-sc2-sc1-forged");
            let rho_f = tr_fp.challenge_vec_fq4(b"rho_w", ell_w);
            let tau_f = tr_fp.challenge_vec_fq4(b"tau_w", ell_w);
            let gamma_f = tr_fp.challenge_fq4(b"gamma_sc2");
            let beta_f = tr_fp.challenge_fq4(b"beta_bit");
            let sc2_f = prove_masked_fused_range_cubic_ext(
                &bad_planes, m_w, ell_w, &weights, &rho_f, &tau_f, gamma_f, beta_f, &sc2_mask,
                delta_link, &mut tr_fp, 1,
            );
            let (af, bf) = nu_bits_quadratic_coeffs(
                &weights, &rho_f, &tau_f, &sc2_f.sigma, gamma_f, beta_f,
            );
            let (nu_f, _, _) =
                prove_nu_bits_schnorr(&af, &bf, &sc2_f.nu_bits, &nu_mask, &mut tr_fp);
            let sc1_f = prove_masked_sc1_ext(
                desc, &rho_f, &v, ell_v, &sc1_mask, delta_link, &mut tr_fp, 1,
            );
            // Replay verifier against `bad_w`: SC2 passes with polluted s_rem_hat, so SC1 fails!
            let mut tr_fv = Transcript::new(b"test-sc2-sc1-forged");
            let rho_fv = tr_fv.challenge_vec_fq4(b"rho_w", ell_w);
            let tau_fv = tr_fv.challenge_vec_fq4(b"tau_w", ell_w);
            let gamma_fv = tr_fv.challenge_fq4(b"gamma_sc2");
            let beta_fv = tr_fv.challenge_fq4(b"beta_bit");
            let sc2_fv =
                verify_masked_fused_range_cubic_ext(&sc2_f.proof, ell_w, l_planes, &mut tr_fv)
                    .expect("forged SC2 internally consistent with polluted claim");
            let (afv, bfv) = nu_bits_quadratic_coeffs(
                &weights, &rho_fv, &tau_fv, &sc2_fv.sigma, gamma_fv, beta_fv,
            );
            assert!(verify_nu_bits_schnorr(&nu_f, &afv, &bfv, sc2_fv.e_final, &mut tr_fv).is_some());
            let bad_w_eval = mle_eval_u8_ext::<Fq4>(&bad_w, &rho_fv);
            let ones_fv = eval_mle_ones_ext(m_w, &rho_fv);
            let bad_s_hat_sc1 = bad_w_eval
                .mul_f(F::from_u64(desc.divisor()))
                .add(sc2_fv.s_rem_hat)
                .sub(ones_fv.mul_f(F::from_u64(desc.shift())));
            let sc1_fv_ok = match verify_masked_sc1_ext(&sc1_f.proof, ell_v, bad_s_hat_sc1, &mut tr_fv) {
                None => false,
                Some(sc1_fv) => {
                    let qt = desc.eval_q_t_fq4(&rho_fv, &sc1_fv.sigma, 1);
                    let ve = mle_eval_u8_ext::<Fq4>(&v, &sc1_fv.sigma);
                    qt.mul(ve)
                        .add(delta_link.mul_f(TWO_INV.pow(ell_v as u64)))
                        .add(sc1_fv.rho.mul(sc1_mask.eval(&sc1_fv.sigma)))
                        == sc1_fv.e_final
                }
            };
            assert!(
                !sc1_fv_ok,
                "non-binary out-of-range remainder forgery must fail cancelled SC1 check"
            );
        }

        // 3. Grayscale hiding test at PIOP level: RGB (0,0,0) (rem = 50) vs (1,0,0) (rem = 80),
        //    both mapping to w = 0, produce indistinguishable masked SC2 transcripts.
        let desc_g = EditDesc::Grayscale { w_in: 4, h_in: 4 };
        let m_w = 16usize;
        let ell_w = 4usize;
        let v_a = vec![0u8; 4 * 4 * 3];
        let mut v_b = vec![0u8; 4 * 4 * 3];
        for px in 0..16 {
            v_b[3 * px] = 1; // RGB (1, 0, 0) -> 30*1 + 50 = 80 -> w = 0, rem = 80
        }
        let (w_a, rem_a) = desc_g.apply(&v_a);
        let (w_b, rem_b) = desc_g.apply(&v_b);
        assert_eq!(w_a, vec![0u8; 16]);
        assert_eq!(w_b, vec![0u8; 16]);
        assert!(rem_a.iter().all(|&r| r == 50));
        assert!(rem_b.iter().all(|&r| r == 80));

        let weights_g = overlap_weights(100);
        let planes_a = decompose_remainders_compact(&rem_a, 100);
        let planes_b = decompose_remainders_compact(&rem_b, 100);
        let mut base_tr = Transcript::new(b"test-sc2-gray-hide");
        let rho_w = base_tr.challenge_vec_fq4(b"rho_w", ell_w);
        let tau_w = base_tr.challenge_vec_fq4(b"tau_w", ell_w);
        let gamma = base_tr.challenge_fq4(b"gamma_sc2");
        let beta_bit = base_tr.challenge_fq4(b"beta_bit");

        let mut bins_a = [0u64; 16];
        let mut bins_b = [0u64; 16];
        for _ in 0..512 {
            let ma = CubicUniSumMask4::sample_uniform(&mut rng, ell_w);
            let mb = CubicUniSumMask4::sample_uniform(&mut rng, ell_w);
            let da = sample_fq4_from_rng(&mut rng);
            let db = sample_fq4_from_rng(&mut rng);
            let pa = prove_masked_fused_range_cubic_ext(
                &planes_a, m_w, ell_w, &weights_g, &rho_w, &tau_w, gamma, beta_bit, &ma, da,
                &mut base_tr.clone(), 1,
            );
            let pb = prove_masked_fused_range_cubic_ext(
                &planes_b, m_w, ell_w, &weights_g, &rho_w, &tau_w, gamma, beta_bit, &mb, db,
                &mut base_tr.clone(), 1,
            );
            bins_a[(pa.proof.s_rem_hat.to_base_coeffs()[0].0 >> 60) as usize] += 1;
            bins_b[(pb.proof.s_rem_hat.to_base_coeffs()[0].0 >> 60) as usize] += 1;
            bins_a[(pa.proof.round_polys[0][0].to_base_coeffs()[0].0 >> 60) as usize] += 1;
            bins_b[(pb.proof.round_polys[0][0].to_base_coeffs()[0].0 >> 60) as usize] += 1;
        }
        let chi2: f64 = bins_a
            .iter()
            .zip(bins_b.iter())
            .map(|(&a, &b)| {
                let s = (a + b) as f64;
                if s > 0.0 { let d = (a as f64) - (b as f64); d * d / s } else { 0.0 }
            })
            .sum();
        assert!(chi2 < 38.0, "masked SC2 gray hiding chi2 too large: {chi2}");
    }

    #[test]
    fn sc2_packed_bucketing_modes_match_legacy_exact() {
        // num_vars = 19, m_w = 300_000 exercises R3/R4/R5 bucketed paths (block_len >= 4096)
        // including all-zero, all-ones, mixed words, and non-power-of-two tail lengths.
        let num_vars = 19usize;
        let m_w = 300_000usize;
        let n_words = m_w.div_ceil(64);
        let weights = [1u64, 2, 4, 1];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut packed_planes: Vec<Vec<u64>> = (0..weights.len())
            .map(|l| {
                let mut v = vec![0u64; n_words];
                for (i, w) in v.iter_mut().enumerate() {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *w = match (i + l) % 13 {
                        0 => 0u64,
                        1 => u64::MAX,
                        2 => 0x00ff_ff00_ffff_00ffu64,
                        3 => 0xffff_0000_0000_ffffu64,
                        _ => s,
                    };
                }
                let rem_bits = m_w % 64;
                if rem_bits != 0 {
                    v[n_words - 1] &= (1u64 << rem_bits) - 1;
                }
                v
            })
            .collect();
        // Ensure at least one plane starts with an all-zero word and an all-one word.
        packed_planes[0][0] = 0;
        packed_planes[0][1] = u64::MAX;

        let mut base_tr = Transcript::new(b"sc2-bucket-mode-diff");
        let rho_w = base_tr.challenge_vec_fq4(b"rho_w", num_vars);
        let tau_w = base_tr.challenge_vec_fq4(b"tau_w", num_vars);
        let gamma = base_tr.challenge_fq4(b"gamma");
        let beta_bit = base_tr.challenge_fq4(b"beta_bit");

        let run = |mode: u8, threads: usize| {
            let mut tr = base_tr.clone();
            let mut sink = UnmaskedSc2Sink { claim: Fq4::ZERO };
            let (polys, chals, nu, _) = prove_fused_range_cubic_packed_ext_with_sink_mode(
                &packed_planes,
                m_w,
                num_vars,
                &weights,
                &rho_w,
                &tau_w,
                gamma,
                beta_bit,
                &mut tr,
                threads,
                &mut sink,
                mode,
            );
            (CubicSumcheckProofExt { claim: sink.claim, round_polys: polys }, chals, nu)
        };

        let (pf0, ch0, nu0) = run(0, 1);
        for mode in [1u8, 2] {
            for threads in [1usize, 4] {
                let (pf, ch, nu) = run(mode, threads);
                assert_eq!(pf.claim, pf0.claim, "claim mismatch mode={mode} T={threads}");
                assert_eq!(pf.round_polys, pf0.round_polys, "polys mismatch mode={mode} T={threads}");
                assert_eq!(ch, ch0, "challenges mismatch mode={mode} T={threads}");
                assert_eq!(nu, nu0, "nu_bits mismatch mode={mode} T={threads}");
                let mut vtr = base_tr.clone();
                let ver = verify_fused_range_cubic_ext(
                    &pf, &nu, num_vars, &weights, &rho_w, &tau_w, gamma, beta_bit, &mut vtr,
                );
                assert!(ver.is_some(), "verifier rejected mode={mode} T={threads}");
            }
        }
    }

    #[test]
    fn sc2_r4_ifma_matches_avx512_buckets_and_scalar() {
        // Test 1: end-to-end SC2 parity with AVX-512/IFMA enabled vs disabled (`STELE_NO_AVX512=1`).
        let num_vars = 19usize;
        let m_w = 300_033usize;
        let n_words = m_w.div_ceil(64);
        let weights = [1u64, 2, 4, 1];
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let packed_planes: Vec<Vec<u64>> = (0..weights.len())
            .map(|l| {
                let mut v = vec![0u64; n_words];
                for (i, w) in v.iter_mut().enumerate() {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *w = match (i + 3 * l) % 11 {
                        0 => 0u64,
                        1 => u64::MAX,
                        2 => 0xffff_0000_ffff_0000u64,
                        3 => 0x0000_ffff_0000_ffffu64,
                        _ => s,
                    };
                }
                let rem_bits = m_w % 64;
                if rem_bits != 0 {
                    v[n_words - 1] &= (1u64 << rem_bits) - 1;
                }
                v
            })
            .collect();

        let mut base_tr = Transcript::new(b"sc2-r4-ifma-parity");
        let rho_w = base_tr.challenge_vec_fq4(b"rho_w", num_vars);
        let tau_w = base_tr.challenge_vec_fq4(b"tau_w", num_vars);
        let gamma = base_tr.challenge_fq4(b"gamma");
        let beta_bit = base_tr.challenge_fq4(b"beta_bit");

        let (pf_ref, ch_ref, nu_ref) = crate::simd::with_no_avx512_env(Some("1"), || {
            let mut tr = base_tr.clone();
            let (pf, ch, nu, _) = prove_fused_range_cubic_packed_ext(
                &packed_planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta_bit, &mut tr, 1,
            );
            (pf, ch, nu)
        });
        for threads in [1usize, 4] {
            let (pf, ch, nu) = crate::simd::with_no_avx512_env(None, || {
                let mut tr = base_tr.clone();
                let (pf, ch, nu, _) = prove_fused_range_cubic_packed_ext(
                    &packed_planes, m_w, num_vars, &weights, &rho_w, &tau_w, gamma, beta_bit,
                    &mut tr, threads,
                );
                (pf, ch, nu)
            });
            assert_eq!(pf.claim, pf_ref.claim);
            assert_eq!(pf.round_polys, pf_ref.round_polys);
            assert_eq!(ch, ch_ref);
            assert_eq!(nu, nu_ref);
        }

        // Test 2: direct segment-level parity against `r4_seg_avx512`, including >4096 pairs
        // (`IFMA_FLUSH_LIMIT` boundary), odd `j_start`, and non-multiple-of-8 `seg_end`.
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if crate::simd::with_no_avx512_env(None, crate::simd::ifma_allowed) {
            let seg_cap = 8192usize;
            let mask = seg_cap - 1;
            let plane = &packed_planes[0];
            let rho_lo = base_tr.challenge_vec_fq4(b"seg_rho", seg_cap);
            let tau_lo = base_tr.challenge_vec_fq4(b"seg_tau", seg_cap);
            let ch4 = base_tr.challenge_vec_fq4(b"seg_ch4", 4);
            let eq4 = eq_table_ext(&ch4);
            let lut_lo = build_byte_lut_ext(&eq4[0..8]);
            let lut_hi = build_byte_lut_ext(&eq4[8..16]);
            let w_nib: [[Fq4; 16]; 4] = [
                build_nibble_lut_ext(&eq4[0..4]),
                build_nibble_lut_ext(&eq4[4..8]),
                build_nibble_lut_ext(&eq4[8..12]),
                build_nibble_lut_ext(&eq4[12..16]),
            ];
            let mut lut_lo_q = [Fq4::ZERO; 256];
            let mut lut_hi_q = [Fq4::ZERO; 256];
            for b in 1..256 {
                lut_lo_q[b] = lut_lo[b].mul(lut_lo[b].sub(Fq4::ONE));
                lut_hi_q[b] = lut_hi[b].mul(lut_hi[b].sub(Fq4::ONE));
            }
            let mut prod_diag = [[Fq4::ZERO; 120]; 4];
            for p in 0..4 {
                for b in 1..16 {
                    let row = NIBBLE_TRI_OFF[b];
                    for a in 1..=b {
                        prod_diag[p][row + a - 1] = w_nib[p][a].mul(w_nib[p][b]);
                    }
                }
            }
            let pairs_pq: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
            let mut prod_off = [[Fq4::ZERO; 256]; 6];
            for (idx_pq, &(p, q)) in pairs_pq.iter().enumerate() {
                for x in 1..16 {
                    let base = x << 4;
                    for y in 1..16 {
                        prod_off[idx_pq][base | y] = w_nib[p][x].mul(w_nib[q][y]);
                    }
                }
            }
            let mut sc = crate::sc2_avx512::R4ZmmScratch::new(true);
            for &(j_start, seg_end) in &[(0usize, 8192usize), (1, 4123), (3, 19), (8, 16)] {
                let got = unsafe {
                    crate::sc2_avx512::r4_seg_ifma::<crate::fext::Fq4KaraProdAcc>(
                        plane, &rho_lo, &tau_lo, mask, j_start, seg_end, &lut_lo, &lut_hi, &w_nib,
                    )
                };
                let exp = unsafe {
                    crate::sc2_avx512::r4_seg_avx512::<crate::fext::Fq4KaraProdAcc>(
                        plane, &rho_lo, &tau_lo, mask, j_start, seg_end, true, &lut_lo, &lut_hi,
                        &w_nib, &lut_lo_q, &lut_hi_q, &prod_diag, &prod_off, &mut sc,
                    )
                };
                assert_eq!(got, exp, "r4_seg_ifma mismatch at [{j_start}..{seg_end})");
            }
        }
    }

    /// Tone `SC1`: the streaming weighted-selection arm equals the dense `q_T` path byte for byte
    /// (round polynomials, challenges, final evaluations), unmasked over `F_{q^2}` and `F_{q^4}`
    /// and masked over `F_{q^4}`, at 1 and 4 threads, on full-frame, unaligned, single-row and
    /// single-channel windows; the unmasked claim equals `sum_x q_T(x) v(x)`.
    #[test]
    fn tone_sc1_streaming_matches_dense_exact() {
        use crate::fext::Fq2;
        use crate::tone::ToneCurve;
        let mut xof = Shake256::new();
        xof.absorb(b"tone-sc1-streaming-vs-dense");
        let curves = [
            ToneCurve::Brightness { k: 32 },
            ToneCurve::Contrast { num: 3, den: 2 },
            ToneCurve::Gamma { num: 1, den: 2 },
            ToneCurve::Levels { lo: 16, hi: 235 },
        ];
        let geoms = [
            (24usize, 16usize, 3usize, 0usize, 0usize, 24usize, 16usize), // full frame, ell = 11
            (40, 30, 3, 3, 5, 17, 11),                                    // unaligned window
            (40, 30, 3, 7, 9, 29, 1),                                     // single row
            (37, 29, 1, 0, 0, 37, 29),                                    // one channel, full frame
            (128, 96, 3, 0, 0, 128, 96),                                  // parallel paths
            (128, 96, 3, 13, 21, 71, 50),                                 // parallel, window
        ];
        for (gi, &(w_in, h_in, channels, x0, y0, cw, ch)) in geoms.iter().enumerate() {
            for (ci, &curve) in curves.iter().enumerate() {
                if gi >= 4 && ci % 2 == 1 {
                    continue;
                }
                let desc = EditDesc::Tone { w_in, h_in, channels, x0, y0, cw, ch, curve };
                assert!(desc.is_valid());
                let n_v = desc.input_len().unwrap();
                let m_w = desc.output_len().unwrap();
                let ell_v = n_v.next_power_of_two().trailing_zeros() as usize;
                let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
                assert!(ell_v > SELECTION_SWITCH_ROUND);
                let mut v = vec![0u8; n_v];
                xof.squeeze(&mut v);
                v[0] = 255;
                v[n_v - 1] = 0;
                let (w_pub, _) = desc.apply(&v);
                let label = format!("tone g{gi} c{ci}");

                let rho2: Vec<Fq2> = (0..ell_w).map(|_| Fq2::sample_uniform(&mut xof)).collect();
                let rho4: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
                let mask = UniSumMask4 {
                    c0: Fq4::sample_uniform(&mut xof),
                    coeffs: (0..ell_v)
                        .map(|_| [Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)])
                        .collect(),
                };
                let delta_link = Fq4::sample_uniform(&mut xof);

                fn run<E: ExtField, S: Sc1RoundSink<E>>(
                    desc: &EditDesc,
                    w_pub: &[u8],
                    rho: &[E],
                    v: &[u8],
                    ell_v: usize,
                    threads: usize,
                    sink: &mut S,
                    dense: bool,
                ) -> (Vec<[E; 2]>, Vec<E>, (E, E)) {
                    let mut tr = Transcript::new(b"test-statement");
                    tr.absorb_bytes(b"statement", b"tone-sc1");
                    let (rp, chs, ev, _) =
                        prove_tone_sc1_with_sink(desc, w_pub, rho, v, ell_v, &mut tr, threads, sink, dense);
                    (rp, chs, ev)
                }

                let q2 = desc.build_q_t_table_ext_w(&w_pub, &rho2, ell_v);
                let want2 = q2.iter().zip(&v).fold(Fq2::ZERO, |a, (q, &b)| a.add(q.mul_f(F(b as u64))));
                let mut s_ref = UnmaskedSc1Sink { claim: Fq2::ZERO };
                let ref2 = run(&desc, &w_pub, &rho2, &v, ell_v, 1, &mut s_ref, true);
                assert_eq!(s_ref.claim, want2, "{label}: dense claim");
                for th in [1usize, 4] {
                    let mut s = UnmaskedSc1Sink { claim: Fq2::ZERO };
                    let got = run(&desc, &w_pub, &rho2, &v, ell_v, th, &mut s, false);
                    assert_eq!(s.claim, want2, "{label} th={th}: streaming claim (Fq2)");
                    assert_eq!(got, ref2, "{label} th={th}: streaming != dense (Fq2)");
                }

                let mut s_ref4 = UnmaskedSc1Sink { claim: Fq4::ZERO };
                let ref4 = run(&desc, &w_pub, &rho4, &v, ell_v, 1, &mut s_ref4, true);
                let mut m_ref = MaskedSc1Sink::new(&mask, delta_link);
                let mref4 = run(&desc, &w_pub, &rho4, &v, ell_v, 1, &mut m_ref, true);
                for th in [1usize, 4] {
                    let mut s = UnmaskedSc1Sink { claim: Fq4::ZERO };
                    let got = run(&desc, &w_pub, &rho4, &v, ell_v, th, &mut s, false);
                    assert_eq!(s.claim, s_ref4.claim, "{label} th={th}: claim (Fq4)");
                    assert_eq!(got, ref4, "{label} th={th}: streaming != dense (Fq4)");
                    let mut m = MaskedSc1Sink::new(&mask, delta_link);
                    let mgot = run(&desc, &w_pub, &rho4, &v, ell_v, th, &mut m, false);
                    assert_eq!(mgot, mref4, "{label} th={th}: masked streaming != dense");
                }
            }
        }
    }
}
