//! Streaming `SC1` rounds for tone curves (weighted strided selection
//! `q_T[j(k)] = wt[k] * eq(tau, k)`).
//!
//! Round 0 forms the small products `wt[k] * g[j]` and `wt[k] * g[j ^ 1]` of every selected
//! byte and evaluates them against the low `eq` table with SIMD 16-bit dot products.
//!
//! A streaming round `b >= 1` splits every selected row into pieces of constant high `eq`
//! index. Inside a piece, input byte `j` has output index `k = j - delta` (`delta` constant per
//! row), so the folded value of a half-block is `hi * sum_t pt_d[k_lo] * wt[k]` with the
//! per-round table `pt_d[l] = eq_r[(l + d) mod 2^b] * lo[l]`, `d = delta mod 2^b`. The pair-blocks
//! that lie entirely inside a piece fill per-pair buffers without the high factor; their three
//! round-polynomial products are linear in `f`, so the buffer totals are scaled by `hi` once per
//! piece. The bytes of pair-blocks cut by a row end or a high-index boundary contribute their
//! exact share separately (the round polynomial is linear in the table). Every value is an
//! exact field sum, so the round polynomials equal those of the per-pair path.

use super::*;

/// Runtime toggle for the tone streaming rounds of this module (`STELE_SC1_TONE_FAST=0` restores
/// the per-pair weighted-selection path).
pub(super) fn sc1_tone_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_TONE_FAST").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Round 0 over crop rows `dy_lo..dy_hi`: per run of constant high table index, the three sums
/// `sum_{j even} lo * wt g_j`, `sum_{j odd} lo * wt g_j` and `sum_j lo * wt g_{j ^ 1}` as one
/// three-way 16-bit dot product (`wt, g <= 255`, so every product fits in `u16`).
pub(super) fn round0_tone_rows<E: ExtField>(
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
    let cap = block_len.min(sel.row_len.max(1));
    let mut own_even = vec![0u16; cap];
    let mut own_odd = vec![0u16; cap];
    let mut cross = vec![0u16; cap];
    for dy in dy_lo..dy_hi {
        let j_row = sel.in_start + dy * sel.in_stride;
        let k_row = dy * sel.row_len;
        let mut off = 0usize;
        while off < sel.row_len {
            let k_seg = k_row + off;
            let lo_start = k_seg & mask;
            let seg_len = (sel.row_len - off).min(block_len - lo_start);
            let j0 = j_row + off;
            let wts = &wt[k_seg..k_seg + seg_len];
            for t in 0..seg_len {
                let j = j0 + t;
                let m = wts[t] as u16;
                let own = m * byte_at(g_bytes, j) as u16;
                let odd = (j & 1) as u16;
                own_even[t] = own * (1 - odd);
                own_odd[t] = own * odd;
                cross[t] = m * byte_at(g_bytes, j ^ 1) as u16;
            }
            let [s0, s1, c] = E::dot_u16x3(
                &split.lo[lo_start..lo_start + seg_len],
                &own_even[..seg_len],
                &own_odd[..seg_len],
                &cross[..seg_len],
            );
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

/// Per-round tables `pt_d[l] = eq_r[(l + d) mod 2^b] * lo[l]` for the offsets `d` that occur.
pub(super) struct ToneRoundTables<E: ExtField> {
    tabs: Vec<Option<Vec<E>>>,
}

impl<E: ExtField> ToneRoundTables<E> {
    pub(super) fn new(sel: StridedSelection, split: &SplitEqTableExt<E>, eq_r: &[E]) -> Self {
        let span = eq_r.len();
        let mut need = vec![false; span];
        let period = sel.in_stride - sel.row_len;
        // `delta(dy) = in_start + dy * period` modulo `span` repeats after `span` rows.
        for dy in 0..sel.num_rows.min(span) {
            need[(sel.in_start + dy * period) & (span - 1)] = true;
        }
        let tabs = need
            .iter()
            .enumerate()
            .map(|(d, &on)| {
                on.then(|| {
                    split
                        .lo
                        .iter()
                        .enumerate()
                        .map(|(l, &x)| eq_r[(l + d) & (span - 1)].mul(x))
                        .collect()
                })
            })
            .collect();
        Self { tabs }
    }

    pub(super) fn heap_bytes(&self) -> usize {
        self.tabs.iter().flatten().map(|t| t.len() * core::mem::size_of::<E>()).sum()
    }

    #[inline]
    fn get(&self, d: usize) -> &[E] {
        self.tabs[d].as_deref().expect("table for a row offset")
    }
}

/// One piece of a row: bytes `[j_lo, j_hi)` with output index `k = j - delta` and one high
/// table index.
#[derive(Clone, Copy)]
struct Piece {
    j_lo: usize,
    j_hi: usize,
    delta: usize,
}

/// Calls `f` on every piece of row `dy` clipped to the input bytes `[clip_lo, clip_hi)`.
#[inline]
fn for_each_piece(
    sel: StridedSelection,
    lo_bits: usize,
    dy: usize,
    clip_lo: usize,
    clip_hi: usize,
    mut f: impl FnMut(Piece),
) {
    let j_row = sel.in_start + dy * sel.in_stride;
    let k_row = dy * sel.row_len;
    let delta = j_row - k_row;
    let j_start = j_row.max(clip_lo);
    let j_end = (j_row + sel.row_len).min(clip_hi);
    let mut j = j_start;
    while j < j_end {
        let k = j - delta;
        let k_next = ((k >> lo_bits) + 1) << lo_bits;
        let j_hi = (k_next + delta).min(j_end);
        f(Piece { j_lo: j, j_hi, delta });
        j = j_hi;
    }
}

/// Exact shares `(f0, f1)` of the bytes `[x, y)` (inside one pair-block and one piece) of the
/// pair-block `p`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn partial_pair_share<E: ExtField>(
    split: &SplitEqTableExt<E>,
    wt: &[u8],
    eq_r: &[E],
    pair_shift: usize,
    p: usize,
    x: usize,
    y: usize,
    delta: usize,
) -> (E, E) {
    let span = eq_r.len();
    let mid = (p << pair_shift) + span;
    let mut acc = [E::Acc::ZERO; 2];
    for j in x..y {
        let k = j - delta;
        let h = usize::from(j >= mid);
        acc[h].mac_u8(eq_r[j & (span - 1)].mul(split.lo[k & split.mask]), wt[k]);
    }
    let hi = split.hi[(x - delta) >> split.lo_bits];
    (hi.mul(acc[0].reduce()), hi.mul(acc[1].reduce()))
}

/// Folded values without the high factor of the pair-blocks `[pa, pb)`, all inside one piece:
/// `f0[i]`, `f1[i]` for pair `pa + i`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_piece_pairs<E: ExtField>(
    tab: &[E],
    mask: usize,
    wt: &[u8],
    b: usize,
    pa: usize,
    pb: usize,
    delta: usize,
    f0: &mut [E],
    f1: &mut [E],
) {
    let span = 1usize << b;
    let pair_shift = b + 1;
    let k0 = (pa << pair_shift) - delta;
    let l0 = k0 & mask;
    let n = pb - pa;
    let tab = &tab[l0..l0 + (n << pair_shift)];
    let wts = &wt[k0..k0 + (n << pair_shift)];
    if span >= 8 {
        for i in 0..n {
            let base = i << pair_shift;
            f0[i] = E::dot_u8(&tab[base..base + span], &wts[base..base + span]);
            f1[i] = E::dot_u8(&tab[base + span..base + 2 * span], &wts[base + span..base + 2 * span]);
        }
        return;
    }
    for i in 0..n {
        let base = i << pair_shift;
        let mut a0 = E::Acc::ZERO;
        let mut a1 = E::Acc::ZERO;
        for t in 0..span {
            a0.mac_u8(tab[base + t], wts[base + t]);
            a1.mac_u8(tab[base + span + t], wts[base + span + t]);
        }
        f0[i] = a0.reduce();
        f1[i] = a1.reduce();
    }
}

/// `[sum f0 g0, sum f1 g1, sum (2 f1 - f0)(2 g1 - g0)]` over pairs `pa + i`.
#[inline]
fn pair_totals<E: ExtField>(
    pa: usize,
    f0: &[E],
    f1: &[E],
    b: usize,
    g_bytes: &[u8],
    eq_r: &[E],
) -> [E; 3] {
    let span = 1usize << b;
    if span <= 4 {
        return geom::chunk_totals_byte_weighted(pa, f0, f1, b, g_bytes, eq_r);
    }
    let pair_shift = b + 1;
    if span <= 16
        && f0.len() <= 1 << 20
        && core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>()
        && sc1_tone_bytew_enabled()
    {
        let n = f0.len();
        // SAFETY: `E == Fq4` (checked above); the two types have the same layout.
        let (f0q, f1q) = unsafe {
            (
                core::slice::from_raw_parts(f0.as_ptr() as *const Fq4, n),
                core::slice::from_raw_parts(f1.as_ptr() as *const Fq4, n),
            )
        };
        let mut sums = [[Fq4::ZERO; 3]; 16];
        let g = &g_bytes[pa << pair_shift..(pa + n) << pair_shift];
        if crate::fext::fq4_bytew_pair_sums(f0q, f1q, g, span, &mut sums[..span]) {
            let mut t = [E::ZERO; 3];
            for (c, out) in t.iter_mut().enumerate() {
                let mut acc = E::ProdAcc::default();
                for u in 0..span {
                    // SAFETY: `E == Fq4`.
                    acc.mac(eq_r[u], unsafe { core::mem::transmute_copy::<Fq4, E>(&sums[u][c]) });
                }
                *out = acc.reduce();
            }
            // `(2 F1 - F0)(2 G1 - G0) = F0 G0 + 4 F1 G1 - 2 (F0 G1 + F1 G0)`.
            let four = t[1].add(t[1]).add(t[1]).add(t[1]);
            return [t[0], t[1], t[0].add(four).sub(t[2]).sub(t[2])];
        }
    }
    let mut a0 = E::ProdAcc::default();
    let mut a1 = E::ProdAcc::default();
    let mut a2 = E::ProdAcc::default();
    for (i, (&x0, &x1)) in f0.iter().zip(f1.iter()).enumerate() {
        let p_base = (pa + i) << pair_shift;
        let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
        let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_r);
        a0.mac(x0, g0);
        a1.mac(x1, g1);
        a2.mac(x1.add(x1).sub(x0), g1.add(g1).sub(g0));
    }
    [a0.reduce(), a1.reduce(), a2.reduce()]
}

#[inline]
fn add_share<E: ExtField>(totals: &mut [E; 3], f0: E, f1: E, g_bytes: &[u8], eq_r: &[E], p_base: usize) {
    let span = eq_r.len();
    let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
    let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_r);
    totals[0] = totals[0].add(f0.mul(g0));
    totals[1] = totals[1].add(f1.mul(g1));
    totals[2] = totals[2].add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
}

/// Calls `whole(pa, pb, delta, hi)` for the runs of whole pair-blocks of a piece and
/// `part(p, x, y, delta)` for the bytes of cut pair-blocks.
#[inline]
fn split_piece(
    pc: Piece,
    pair_shift: usize,
    mut whole: impl FnMut(usize, usize, usize),
    mut part: impl FnMut(usize, usize, usize),
) {
    let pa = pc.j_lo.div_ceil(1 << pair_shift);
    let pb = pc.j_hi >> pair_shift;
    if pa >= pb {
        // No whole pair-block: at most two cut ones.
        let mut x = pc.j_lo;
        while x < pc.j_hi {
            let p = x >> pair_shift;
            let y = (((p + 1) << pair_shift).min(pc.j_hi)).max(x);
            part(p, x, y);
            x = y;
        }
        return;
    }
    if pc.j_lo < pa << pair_shift {
        part(pa - 1, pc.j_lo, pa << pair_shift);
    }
    whole(pa, pb, pc.delta);
    if pb << pair_shift < pc.j_hi {
        part(pb, pb << pair_shift, pc.j_hi);
    }
}

/// Runtime toggle for the SIMD pair-block product sums of rounds with `2^b <= 4`
/// (`STELE_SC1_TONE_PAIRSUM=0` restores per-pair folded values with byte-weighted totals).
pub(super) fn sc1_tone_pairsum_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_TONE_PAIRSUM").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Round totals of the whole pair-blocks `[pa, pb)` of a piece without the high factor, from
/// the SIMD pair-block product sums: with `F_h = sum_t pt[l] wt` and `G_h = sum_u eq_r[u] g`,
/// `sum F0 G0 = sum_u eq_r[u] sum_{first halves} pt wt g0[u]` and likewise for `F1 G1` and the
/// cross sum `F0 G1 + F1 G0`; the third total is `F0 G0 + 4 F1 G1 - 2 (F0 G1 + F1 G0)`.
/// `None` when the kernel is unavailable for `E` or `2^b`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn piece_totals_pairsum<E: ExtField>(
    tab: &[E],
    mask: usize,
    wt: &[u8],
    g_bytes: &[u8],
    eq_r: &[E],
    b: usize,
    pa: usize,
    pb: usize,
    delta: usize,
) -> Option<[E; 3]> {
    let span = 1usize << b;
    if !(span == 2 || span == 4)
        || core::any::TypeId::of::<E>() != core::any::TypeId::of::<Fq4>()
        || !sc1_tone_pairsum_enabled()
    {
        return None;
    }
    let pair_shift = b + 1;
    let j0 = pa << pair_shift;
    let k0 = j0 - delta;
    let l0 = k0 & mask;
    let len = (pb - pa) << pair_shift;
    let tab = &tab[l0..l0 + len];
    // SAFETY: `E == Fq4` (checked above); the two types have the same layout.
    let tab4 = unsafe { core::slice::from_raw_parts(tab.as_ptr() as *const Fq4, tab.len()) };
    let sums = crate::fext::fq4_tone_pair_sums(tab4, &wt[k0..k0 + len], &g_bytes[j0..j0 + len], span, pb - pa)?;
    let mut t = [E::ZERO; 3];
    for (out, row) in t.iter_mut().zip(sums.iter()) {
        let mut acc = E::ProdAcc::default();
        for u in 0..span {
            // SAFETY: `E == Fq4`.
            acc.mac(eq_r[u], unsafe { core::mem::transmute_copy::<Fq4, E>(&row[u]) });
        }
        *out = acc.reduce();
    }
    let (f0g0, f1g1, cross) = (t[0], t[1], t[2]);
    let four = f1g1.add(f1g1).add(f1g1).add(f1g1);
    Some([f0g0, f1g1, f0g0.add(four).sub(cross).sub(cross)])
}

/// Runtime toggle for the SIMD byte-weighted pair sums of rounds with `8 <= 2^b <= 16`
/// (`STELE_SC1_TONE_BYTEW=0` restores two half-block evaluations and three products per pair).
fn sc1_tone_bytew_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_TONE_BYTEW").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Streaming round `b in 1..k_switch - 1` over crop rows `dy_lo..dy_hi`.
#[allow(clippy::too_many_arguments)]
pub(super) fn round_b_tone_rows<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    tabs: &ToneRoundTables<E>,
    wt: &[u8],
    eq_r: &[E],
    g_bytes: &[u8],
    b: usize,
    dy_lo: usize,
    dy_hi: usize,
) -> [E; 3] {
    let span = 1usize << b;
    let pair_shift = b + 1;
    let cap = ((1usize << split.lo_bits) >> pair_shift) + 2;
    let mut f0 = vec![E::ZERO; cap];
    let mut f1 = vec![E::ZERO; cap];
    let mut totals = [E::ZERO; 3];
    for dy in dy_lo..dy_hi {
        for_each_piece(sel, split.lo_bits, dy, 0, usize::MAX, |pc| {
            let hi = split.hi[(pc.j_lo - pc.delta) >> split.lo_bits];
            let tab = tabs.get(pc.delta & (span - 1));
            let mut parts: [(usize, usize, usize); 2] = [(0, 0, 0); 2];
            let mut np = 0usize;
            split_piece(
                pc,
                pair_shift,
                |pa, pb, delta| {
                    let n = pb - pa;
                    let t = match piece_totals_pairsum(tab, split.mask, wt, g_bytes, eq_r, b, pa, pb, delta) {
                        Some(t) => t,
                        None => {
                            fill_piece_pairs(tab, split.mask, wt, b, pa, pb, delta, &mut f0[..n], &mut f1[..n]);
                            pair_totals(pa, &f0[..n], &f1[..n], b, g_bytes, eq_r)
                        }
                    };
                    totals[0] = totals[0].add(hi.mul(t[0]));
                    totals[1] = totals[1].add(hi.mul(t[1]));
                    totals[2] = totals[2].add(hi.mul(t[2]));
                },
                |p, x, y| {
                    parts[np] = (p, x, y);
                    np += 1;
                },
            );
            for &(p, x, y) in &parts[..np] {
                let (s0, s1) = partial_pair_share(split, wt, eq_r, pair_shift, p, x, y, pc.delta);
                add_share(&mut totals, s0, s1, g_bytes, eq_r, p << pair_shift);
            }
        });
    }
    totals
}

/// Switchover round of the tone selection on the disjoint pair-block slice
/// `[blk_lo, blk_lo + fa0_slice.len())`: accumulates the folded halves into `(fa0, fa1)` and
/// returns the slice's round-polynomial share.
#[allow(clippy::too_many_arguments)]
pub(super) fn switchover_tone_block_range<E: ExtField>(
    sel: StridedSelection,
    split: &SplitEqTableExt<E>,
    tabs: &ToneRoundTables<E>,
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
    let cap = (((1usize << split.lo_bits) >> pair_shift) + 2).min(count);
    let mut t0 = vec![E::ZERO; cap];
    let mut t1 = vec![E::ZERO; cap];
    for dy in dy_lo..dy_hi {
        for_each_piece(sel, split.lo_bits, dy, byte_lo, byte_hi, |pc| {
            let hi = split.hi[(pc.j_lo - pc.delta) >> split.lo_bits];
            let tab = tabs.get(pc.delta & (span - 1));
            let mut parts: [(usize, usize, usize); 2] = [(0, 0, 0); 2];
            let mut np = 0usize;
            split_piece(
                pc,
                pair_shift,
                |pa, pb, delta| {
                    let (a, n) = (pa - blk_lo, pb - pa);
                    fill_piece_pairs(tab, split.mask, wt, b, pa, pb, delta, &mut t0[..n], &mut t1[..n]);
                    for i in 0..n {
                        fa0_slice[a + i] = fa0_slice[a + i].add(hi.mul(t0[i]));
                        fa1_slice[a + i] = fa1_slice[a + i].add(hi.mul(t1[i]));
                    }
                },
                |p, x, y| {
                    parts[np] = (p, x, y);
                    np += 1;
                },
            );
            for &(p, x, y) in &parts[..np] {
                let (s0, s1) = partial_pair_share(split, wt, eq_r, pair_shift, p, x, y, pc.delta);
                let local = p - blk_lo;
                fa0_slice[local] = fa0_slice[local].add(s0);
                fa1_slice[local] = fa1_slice[local].add(s1);
            }
        });
    }
    for local in 0..count {
        let f0 = fa0_slice[local];
        let f1 = fa1_slice[local];
        if f0.is_zero() && f1.is_zero() {
            continue;
        }
        add_share(&mut totals, f0, f1, g_bytes, eq_r, (blk_lo + local) << pair_shift);
    }
    totals
}
