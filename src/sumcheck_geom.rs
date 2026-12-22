//! Streaming `SC1` rounds for the geometric and composed edits (rotation, `k x k` downscale and
//! the crop compositions).
//!
//! A streaming round `b` (`1 <= b < SELECTION_SWITCH_ROUND`) needs, for every pair-block `p`
//! (input bytes `[p 2^(b+1), (p+1) 2^(b+1))`), the folded half-block values
//! `f_h(p) = sum_{t < 2^b} eq_r(t) q_T(p 2^(b+1) + h 2^b + t)` (`h = 0, 1`) and the matching
//! folded bytes `g_h(p)`, and returns `[sum f0 g0, sum f1 g1, sum (2 f1 - f0)(2 g1 - g0)]`.
//!
//! [`fbuf_round`] splits the active pairs into chunks, lets an edit-specific kernel add the
//! contribution of every input byte of the chunk into per-pair buffers `(f0, f1)` (in the
//! switchover round these are the materialized `fa_cur`, `fa_1` tables themselves), and then
//! folds the bytes and accumulates the three products with delayed reduction. Every value is
//! an exact field sum, so the round polynomials equal those of the generic per-pair path.

use super::*;

/// Pairs per chunk of [`fbuf_round`] (two buffers of this many field elements per worker).
const FBUF_CHUNK_PAIRS: usize = 2048;

/// Runtime toggle for the rotation streaming rounds of this module (`STELE_SC1_ROT_FAST=0`
/// restores the generic per-pair path).
pub(super) fn sc1_rot_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_ROT_FAST").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Runtime toggle for the byte-weighted chunk totals of [`fbuf_round`] on rounds with
/// `2^b <= 4` (`STELE_SC1_FBUF_BYTEW=0` folds every half-block's bytes and multiplies).
fn sc1_fbuf_bytew_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_FBUF_BYTEW").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Chunk totals `[sum f0 g0, sum f1 g1, sum (2 f1 - f0)(2 g1 - g0)]` with the `eq_r` fold
/// moved outside the pair loop: with `g_h = sum_t eq_r[t] v_h[t]`,
/// `sum_p f0 g0 = sum_t eq_r[t] sum_p f0 v_0[t]`, so every pair costs `3 * 2^b` field-by-byte
/// multiply-accumulates instead of three extension products and two byte folds. The third
/// total uses `2 v_1 - v_0 = u - 255` with `u = 2 v_1 + 255 - v_0 in [0, 765]`.
pub(super) fn chunk_totals_byte_weighted<E: ExtField>(
    c_lo: usize,
    f0: &[E],
    f1: &[E],
    b: usize,
    g_bytes: &[u8],
    eq_r: &[E],
) -> [E; 3] {
    let span = 1usize << b;
    let pair_shift = b + 1;
    let mut a0 = [E::Acc::ZERO; 4];
    let mut a1 = [E::Acc::ZERO; 4];
    let mut a2 = [E::Acc::ZERO; 4];
    let mut w2_sum = E::Acc::ZERO;
    let byte = |j: usize| -> u8 { g_bytes.get(j).copied().unwrap_or(0) };
    for (i, (&x0, &x1)) in f0.iter().zip(f1.iter()).enumerate() {
        if x0.is_zero() && x1.is_zero() {
            continue;
        }
        let p_base = (c_lo + i) << pair_shift;
        let w2 = x1.add(x1).sub(x0);
        w2_sum.mac_small(w2, 1);
        if p_base + 2 * span <= g_bytes.len() {
            let blk = &g_bytes[p_base..p_base + 2 * span];
            for t in 0..span {
                let v0 = blk[t];
                let v1 = blk[span + t];
                a0[t].mac_u8(x0, v0);
                a1[t].mac_u8(x1, v1);
                a2[t].mac_small(w2, 2 * v1 as u64 + 255 - v0 as u64);
            }
        } else {
            for t in 0..span {
                let v0 = byte(p_base + t);
                let v1 = byte(p_base + span + t);
                a0[t].mac_u8(x0, v0);
                a1[t].mac_u8(x1, v1);
                a2[t].mac_small(w2, 2 * v1 as u64 + 255 - v0 as u64);
            }
        }
    }
    let mut out = [E::ZERO; 3];
    let mut eq_sum = E::ZERO;
    for t in 0..span {
        out[0] = out[0].add(eq_r[t].mul(a0[t].reduce()));
        out[1] = out[1].add(eq_r[t].mul(a1[t].reduce()));
        out[2] = out[2].add(eq_r[t].mul(a2[t].reduce()));
        eq_sum = eq_sum.add(eq_r[t]);
    }
    let corr = eq_sum.mul(w2_sum.reduce()).mul_f(crate::field::F(255));
    out[2] = out[2].sub(corr);
    out
}

/// One streaming round over the active pairs `[pair_lo, pair_hi)`.
///
/// `acc_f(byte_lo, byte_hi, f0, f1)` adds `eq_r(t) q_T(j)` for every input byte `j` in the
/// pair-aligned range `[byte_lo, byte_hi)` into `f0[i]` (left half of pair `(byte_lo >> (b+1)) + i`)
/// or `f1[i]` (right half). With `switch = Some((fa_cur, fa_1))` (zero-initialized tables over all
/// pairs) the buffers are those tables and keep the folded values for the dense rounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn fbuf_round<E: ExtField, K>(
    pair_lo: usize,
    pair_hi: usize,
    b: usize,
    g_bytes: &[u8],
    eq_r: &[E],
    threads: usize,
    switch: Option<(&mut [E], &mut [E])>,
    acc_f: K,
) -> [E; 3]
where
    K: Fn(usize, usize, &mut [E], &mut [E]) + Sync,
{
    let pair_hi = pair_hi.max(pair_lo);
    let count = pair_hi - pair_lo;
    if count == 0 {
        return [E::ZERO; 3];
    }
    let pair_shift = b + 1;
    let span = 1usize << b;
    let byte_weighted = span <= 4 && sc1_fbuf_bytew_enabled();

    // Products of one chunk: `(f0, f1)` against the folded bytes of the pair.
    let chunk_totals = |c_lo: usize, f0: &[E], f1: &[E]| -> [E; 3] {
        if byte_weighted {
            return chunk_totals_byte_weighted(c_lo, f0, f1, b, g_bytes, eq_r);
        }
        let mut a0 = E::ProdAcc::default();
        let mut a1 = E::ProdAcc::default();
        let mut a2 = E::ProdAcc::default();
        for (i, (&x0, &x1)) in f0.iter().zip(f1.iter()).enumerate() {
            if x0.is_zero() && x1.is_zero() {
                continue;
            }
            let p_base = (c_lo + i) << pair_shift;
            let g0 = eval_g_block_u8_ext(g_bytes, p_base, eq_r);
            let g1 = eval_g_block_u8_ext(g_bytes, p_base + span, eq_r);
            a0.mac(x0, g0);
            a1.mac(x1, g1);
            a2.mac(x1.add(x1).sub(x0), g1.add(g1).sub(g0));
        }
        [a0.reduce(), a1.reduce(), a2.reduce()]
    };

    let workers = threads.max(1).min(count.div_ceil(256)).max(1);
    let part = crate::pool::split_len(count, workers);
    let mut totals = [E::ZERO; 3];
    let mut add = |t: [E; 3]| {
        totals[0] = totals[0].add(t[0]);
        totals[1] = totals[1].add(t[1]);
        totals[2] = totals[2].add(t[2]);
    };
    match switch {
        Some((fa0, fa1)) => {
            let items: Vec<(usize, &mut [E], &mut [E])> = fa0[pair_lo..pair_hi]
                .chunks_mut(part)
                .zip(fa1[pair_lo..pair_hi].chunks_mut(part))
                .enumerate()
                .map(|(w, (s0, s1))| (pair_lo + w * part, s0, s1))
                .collect();
            let run = |(lo, s0, s1): (usize, &mut [E], &mut [E])| -> [E; 3] {
                let mut t = [E::ZERO; 3];
                let mut off = 0usize;
                while off < s0.len() {
                    let n = (s0.len() - off).min(FBUF_CHUNK_PAIRS);
                    let c_lo = lo + off;
                    let b0 = &mut s0[off..off + n];
                    let b1 = &mut s1[off..off + n];
                    acc_f(c_lo << pair_shift, (c_lo + n) << pair_shift, b0, b1);
                    let r = chunk_totals(c_lo, b0, b1);
                    t[0] = t[0].add(r[0]);
                    t[1] = t[1].add(r[1]);
                    t[2] = t[2].add(r[2]);
                    off += n;
                }
                t
            };
            if items.len() <= 1 {
                for it in items {
                    add(run(it));
                }
            } else {
                for r in crate::pool::par_map_items(workers, items, |_, it| run(it)) {
                    add(r);
                }
            }
        }
        None => {
            let run = |lo: usize, hi: usize| -> [E; 3] {
                let mut t = [E::ZERO; 3];
                let cap = (hi - lo).min(FBUF_CHUNK_PAIRS);
                let mut b0 = vec![E::ZERO; cap];
                let mut b1 = vec![E::ZERO; cap];
                let mut c_lo = lo;
                while c_lo < hi {
                    let n = (hi - c_lo).min(FBUF_CHUNK_PAIRS);
                    for v in b0[..n].iter_mut().chain(b1[..n].iter_mut()) {
                        *v = E::ZERO;
                    }
                    acc_f(c_lo << pair_shift, (c_lo + n) << pair_shift, &mut b0[..n], &mut b1[..n]);
                    let r = chunk_totals(c_lo, &b0[..n], &b1[..n]);
                    t[0] = t[0].add(r[0]);
                    t[1] = t[1].add(r[1]);
                    t[2] = t[2].add(r[2]);
                    c_lo += n;
                }
                t
            };
            if workers <= 1 {
                add(run(pair_lo, pair_hi));
            } else {
                for r in crate::pool::par_map_range(workers, count, |lo, hi| {
                    run(pair_lo + lo, pair_lo + hi)
                }) {
                    add(r);
                }
            }
        }
    }
    totals
}

/// Crop rotation geometry: crop pixel `(cx, cy)` (input byte `((y0 + cy) w_in + x0 + cx) C + c`)
/// lands on output byte `k0(cy) + cx * stride + c`.
#[derive(Clone, Copy)]
pub(super) struct RotGeom {
    pub w_in: usize,
    pub channels: usize,
    pub x0: usize,
    pub y0: usize,
    pub cw: usize,
    pub ch: usize,
    pub rot: u16,
}

impl RotGeom {
    /// Output byte of crop pixel `(0, cy)` and the signed output step per crop column.
    #[inline]
    fn row_map(&self, cy: usize) -> (isize, isize) {
        let c = self.channels as isize;
        let (cw, ch, cy) = (self.cw as isize, self.ch as isize, cy as isize);
        match self.rot {
            90 => ((ch - 1 - cy) * c, ch * c),
            180 => (((ch - 1 - cy) * cw + (cw - 1)) * c, -c),
            270 => (((cw - 1) * ch + cy) * c, -ch * c),
            _ => unreachable!("validated rot"),
        }
    }

    /// First input byte of crop row `cy`.
    #[inline]
    fn row_start(&self, cy: usize) -> usize {
        ((self.y0 + cy) * self.w_in + self.x0) * self.channels
    }

    /// Pair range `[lo, hi)` covering the crop bytes for pair-blocks of `2^pair_shift` bytes.
    pub fn pair_range(&self, pair_shift: usize) -> (usize, usize) {
        let first = self.row_start(0);
        let last = self.row_start(self.ch - 1) + self.cw * self.channels;
        (first >> pair_shift, ((last - 1) >> pair_shift) + 1)
    }
}

/// Channel tables of a streaming round: for a pixel whose channel-0 byte sits at offset `o`
/// (`-(C-1) <= o < span`) of a half-block, and output low index `l` (`l + C - 1 <= mask`),
/// `tab[(o + C - 1) * (mask + 1) + l] = sum_{c < C, 0 <= o + c < span} eq_r(o + c) lo[l + c]`.
pub(super) fn build_channel_tables<E: ExtField>(
    lo: &[E],
    eq_r: &[E],
    channels: usize,
    threads: usize,
) -> Vec<E> {
    let span = eq_r.len();
    let group = lo.len();
    let rows = span + channels - 1;
    let mut tab = vec![E::ZERO; rows * group];
    if group < channels {
        return tab;
    }
    let valid = group - channels + 1;
    let fill = |u: usize, row: &mut [E]| {
        let o = u as isize - (channels as isize - 1);
        let mut ws: [(usize, E); 8] = [(0, E::ZERO); 8];
        let mut nw = 0usize;
        for c in 0..channels {
            let t = o + c as isize;
            if t >= 0 && (t as usize) < span {
                ws[nw] = (c, eq_r[t as usize]);
                nw += 1;
            }
        }
        for (l, slot) in row[..valid].iter_mut().enumerate() {
            let mut acc = E::ProdAcc::default();
            for &(c, w) in &ws[..nw] {
                acc.mac(w, lo[l + c]);
            }
            *slot = acc.reduce();
        }
    };
    let workers = threads.max(1).min(rows);
    if workers <= 1 || rows * group < 1 << 14 {
        for (u, row) in tab.chunks_mut(group).enumerate() {
            fill(u, row);
        }
    } else {
        crate::pool::par_chunks_mut(workers, &mut tab, group, |u, row| fill(u, row));
    }
    tab
}

/// Adds `v` to half-block `r` of a chunk (pair `r >> 1`, half `r & 1`).
#[inline(always)]
fn add_half<E: ExtField>(f0: &mut [E], f1: &mut [E], r: usize, v: E) {
    let slot = if r & 1 == 0 { &mut f0[r >> 1] } else { &mut f1[r >> 1] };
    *slot = slot.add(v);
}

/// [`fbuf_round`] kernel for `CropRotate`: adds the crop bytes of `[byte_lo, byte_hi)`.
///
/// A crop pixel whose `C` channels stay inside one low-table group contributes
/// `hi[K >> L] * tab[o][K & mask]` to every half-block it overlaps (offset `o` of its first
/// byte in that half-block); other pixels and pixels cut by the range ends are added per byte.
#[allow(clippy::too_many_arguments)]
pub(super) fn rot_acc_f<E: ExtField>(
    g: &RotGeom,
    split: &SplitEqTableExt<E>,
    tab: &[E],
    eq_r: &[E],
    b: usize,
    byte_lo: usize,
    byte_hi: usize,
    f0: &mut [E],
    f1: &mut [E],
) {
    let c_n = g.channels;
    let row_in = g.w_in * c_n;
    let row_len = g.cw * c_n;
    let lo_bits = split.lo_bits;
    let mask = split.mask;
    let group = mask + 1;
    let span_mask = (1usize << b) - 1;
    let hb_base = byte_lo >> b;
    let tab_ok = tab.len() >= (eq_r.len() + c_n - 1) * group && group >= c_n;
    // Delayed reduction needs every pixel to touch at most three consecutive half-blocks.
    let lazy = sc1_rot_lazy_enabled() && b >= 3 && c_n <= (1usize << b) + 1;
    let mut roll = Roll::<E>::new();

    let y_first = (byte_lo / row_in).max(g.y0);
    let y_last = ((byte_hi - 1) / row_in).min(g.y0 + g.ch - 1);
    if y_first > y_last {
        return;
    }
    for y in y_first..=y_last {
        let cy = y - g.y0;
        let js = g.row_start(cy);
        let s = js.max(byte_lo);
        let e = (js + row_len).min(byte_hi);
        if s >= e {
            continue;
        }
        let (k0, step) = g.row_map(cy);
        let cx_lo = (s - js) / c_n;
        let cx_hi = (e - js).div_ceil(c_n);
        for cx in cx_lo..cx_hi {
            let j_pix = js + cx * c_n;
            let k_pix = (k0 + cx as isize * step) as usize;
            let l = k_pix & mask;
            if !tab_ok || j_pix < s || j_pix + c_n > e || l + c_n > group {
                for c in 0..c_n {
                    let j = j_pix + c;
                    if j >= s && j < e {
                        let v = eq_r[j & span_mask].mul(split.eval(k_pix + c));
                        add_half(f0, f1, (j >> b) - hb_base, v);
                    }
                }
                continue;
            }
            let h = split.hi[k_pix >> lo_bits];
            let hb_first = j_pix >> b;
            let hb_last = (j_pix + c_n - 1) >> b;
            if lazy {
                roll.advance(hb_first - hb_base, f0, f1);
            }
            for hb in hb_first..=hb_last {
                // Row of `tab` for offset `o = j_pix - hb 2^b`: `o + C - 1`.
                let u = j_pix + c_n - 1 - (hb << b);
                if lazy {
                    roll.mac(hb - hb_base, h, tab[u * group + l]);
                } else {
                    let v = h.mul(tab[u * group + l]);
                    add_half(f0, f1, hb - hb_base, v);
                }
            }
        }
        if lazy {
            roll.flush_all(f0, f1);
        }
    }
}

/// Highest streaming round computed by [`rot_direct_round`] (`STELE_SC1_ROT_DIRECT_MAXB`;
/// `0` keeps the f-buffer rounds). The direct cost doubles per round (`2^b` byte multiply-accumulates
/// per byte) while the f-buffer cost halves, so the direct form wins up to round 3. The default
/// `3` holds where a SIMD byte kernel exists ([`crate::fext::fq4_rot_direct_available`]);
/// elsewhere the default is `0`.
pub(super) fn sc1_rot_direct_maxb() -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("STELE_SC1_ROT_DIRECT_MAXB").ok().and_then(|v| v.parse::<usize>().ok())
    });
    env.unwrap_or(if crate::fext::fq4_rot_direct_available() { 3 } else { 0 })
}

/// Runtime toggle for round 0 of `CropRotate` through [`rot_direct_round`] (one byte
/// multiply-accumulate per byte and neighbour instead of three scalar accumulations;
/// `STELE_SC1_ROT_R0_DIRECT=0` restores the per-byte path). On by default where the SIMD byte
/// kernel exists.
pub(super) fn sc1_rot_r0_direct_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STELE_SC1_ROT_R0_DIRECT").ok().as_deref() {
        Some("0") | Some("false") => false,
        Some("1") | Some("true") => true,
        _ => crate::fext::fq4_rot_direct_available(),
    })
}

/// Per-round tables `ptab[t * 2^L + l] = eq_r[t] * lo[l]` (`t < 2^b`) of [`rot_direct_round`].
pub(super) fn build_rot_direct_tables<E: ExtField>(lo: &[E], eq_r: &[E], threads: usize) -> Vec<E> {
    let group = lo.len();
    let mut tab = vec![E::ZERO; eq_r.len() * group];
    let fill = |t: usize, row: &mut [E]| {
        for (d, &x) in row.iter_mut().zip(lo) {
            *d = eq_r[t].mul(x);
        }
    };
    if threads <= 1 || tab.len() < 1 << 14 {
        for (t, row) in tab.chunks_mut(group.max(1)).enumerate() {
            fill(t, row);
        }
    } else {
        crate::pool::par_chunks_mut(threads.min(eq_r.len()), &mut tab, group, fill);
    }
    tab
}

/// Byte-weighted sums of one run of rotation bytes against the folded bytes of their
/// pair-blocks (the portable form of [`crate::fext::fq4_rot_direct_segment`]).
fn rot_direct_segment_generic<E: ExtField>(
    ptab: &[E],
    group: usize,
    run: crate::fext::RotRun,
    span: usize,
    g_bytes: &[u8],
) -> [[E; 16]; 3] {
    let mut acc = [[E::Acc::ZERO; 16]; 3];
    let mut jp = run.j_pix0 as isize;
    let mut c = run.c0;
    for i in 0..run.n {
        let j = jp as usize + c;
        let pb = j & !(2 * span - 1);
        let e = ptab[(j & (span - 1)) * group + run.l0 + i];
        let h = usize::from(j & span != 0);
        for u in 0..span {
            let v0 = byte_at(g_bytes, pb + u);
            let v1 = byte_at(g_bytes, pb + span + u);
            let (own, other) = if h == 0 { (v0, v1) } else { (v1, v0) };
            acc[h][u].mac_u8(e, own);
            acc[2][u].mac_u8(e, other);
        }
        c += 1;
        if c == run.channels {
            c = 0;
            jp += run.dj;
        }
    }
    let mut out = [[E::ZERO; 16]; 3];
    for (o, a) in out.iter_mut().zip(acc.iter()) {
        for u in 0..span {
            o[u] = a[u].reduce();
        }
    }
    out
}

/// Round totals `[sum f0 g0, sum f1 g1, sum (2 f1 - f0)(2 g1 - g0)]` of a `CropRotate`
/// streaming round with half-blocks of `span = eq_r.len()` bytes (round 0: `eq_r = [1]`,
/// `ptab = lo`), computed in output order instead of through per-pair buffers.
///
/// With `q_T(j) = hi[k >> L] lo[k & mask]` (`k` the output index of crop byte `j`) and
/// `G_h(p) = sum_u eq_r[u] g[p 2^(b+1) + h 2^b + u]`, `sum f_h g_h` is the sum over crop bytes
/// in half `h` of `eq_r[j mod 2^b] q_T(j) G_h(p(j))`, and the cross sum `f0 G1 + f1 G0` the same
/// against the other half. Along an output row `hi` is constant on runs of `2^L` bytes, so
/// every run costs byte multiply-accumulates of `ptab` entries and one high-factor product per
/// sum; `eq_r` is applied once at the end. Every value is an exact field sum, so the totals
/// equal those of the f-buffer rounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn rot_direct_round<E: ExtField>(
    g: &RotGeom,
    split: &SplitEqTableExt<E>,
    ptab: &[E],
    eq_r: &[E],
    g_bytes: &[u8],
    threads: usize,
) -> [E; 3] {
    let span = eq_r.len();
    assert!(span.is_power_of_two() && span <= 16);
    let c_n = g.channels;
    let group = split.mask + 1;
    assert!(ptab.len() >= span * group);
    let (w_out, h_out) = match g.rot {
        90 | 270 => (g.ch, g.cw),
        180 => (g.cw, g.ch),
        _ => unreachable!("validated rot"),
    };
    let row_out = w_out * c_n;
    let row_in = (g.w_in * c_n) as isize;
    let is_fq4 = core::any::TypeId::of::<E>() == core::any::TypeId::of::<Fq4>();
    let eval_rows = |yp_lo: usize, yp_hi: usize| -> [[E; 16]; 3] {
        let mut sums = [[E::ProdAcc::default(); 16]; 3];
        for yp in yp_lo..yp_hi {
            // Input byte of output pixel `(xp, yp)` is `j_pix(0) + xp * dj` plus the channel.
            let (cx0, cy0, dj) = match g.rot {
                90 => (yp, g.ch - 1, -row_in),
                180 => (g.cw - 1, g.ch - 1 - yp, -(c_n as isize)),
                270 => (g.cw - 1 - yp, 0, row_in),
                _ => unreachable!("validated rot"),
            };
            let j_row0 = (((g.y0 + cy0) * g.w_in + g.x0 + cx0) * c_n) as isize;
            let k_row = yp * row_out;
            let mut off = 0usize;
            while off < row_out {
                let k = k_row + off;
                let l0 = k & split.mask;
                let n = (row_out - off).min(group - l0);
                let xp = off / c_n;
                let run = crate::fext::RotRun {
                    l0,
                    n,
                    j_pix0: (j_row0 + xp as isize * dj) as usize,
                    c0: off - xp * c_n,
                    dj,
                    channels: c_n,
                };
                let seg = if is_fq4 {
                    // SAFETY: `E == Fq4` (checked above); the two types have the same layout.
                    let tab4 = unsafe { core::slice::from_raw_parts(ptab.as_ptr() as *const Fq4, ptab.len()) };
                    crate::fext::fq4_rot_direct_segment(tab4, group, run, span, g_bytes)
                        // SAFETY: `E == Fq4`.
                        .map(|v| unsafe { core::mem::transmute_copy::<[[Fq4; 16]; 3], [[E; 16]; 3]>(&v) })
                } else {
                    None
                };
                let seg = seg.unwrap_or_else(|| rot_direct_segment_generic(ptab, group, run, span, g_bytes));
                let h = split.hi[k >> split.lo_bits];
                for (acc, vals) in sums.iter_mut().zip(seg.iter()) {
                    for u in 0..span {
                        acc[u].mac(h, vals[u]);
                    }
                }
                off += n;
            }
        }
        core::array::from_fn(|kind| core::array::from_fn(|u| sums[kind][u].reduce()))
    };
    let workers = threads.max(1).min(h_out);
    let parts = if workers <= 1 || h_out * row_out < 1 << 16 {
        vec![eval_rows(0, h_out)]
    } else {
        crate::pool::par_map_range(workers, h_out, eval_rows)
    };
    let mut t = [E::ZERO; 3];
    for (kind, out) in t.iter_mut().enumerate() {
        let mut acc = E::ProdAcc::default();
        for part in &parts {
            for u in 0..span {
                acc.mac(eq_r[u], part[kind][u]);
            }
        }
        *out = acc.reduce();
    }
    let (t0, t1, x) = (t[0], t[1], t[2]);
    let four_t1 = t1.add(t1).add(t1).add(t1);
    [t0, t1, t0.add(four_t1).sub(x).sub(x)]
}

/// Runtime toggle for delayed-reduction accumulation of the rotation half-block values on
/// rounds `b >= 3` (`STELE_SC1_ROT_LAZY=0` multiplies and reduces every pixel term).
pub(super) fn sc1_rot_lazy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_SC1_ROT_LAZY").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Low-table bits of the rotation `eq_w` split (`STELE_SC1_ROT_LO_BITS`, default 10): the
/// channel tables hold `(2^b + C - 1) 2^L` entries, the high table `2^(ell_w - L)`.
pub(super) fn sc1_rot_lo_bits(ell_w: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| {
        std::env::var("STELE_SC1_ROT_LO_BITS").ok().and_then(|v| v.parse::<usize>().ok())
    });
    env.unwrap_or(10).min(ell_w / 2).max(2)
}

/// Delayed-reduction accumulators for three consecutive half-blocks `base, base + 1, base + 2`
/// of a chunk; a block is reduced and added to its buffer slot when the window moves past it.
struct Roll<E: ExtField> {
    base: usize,
    acc: [E::ProdAcc; 3],
    dirty: [bool; 3],
}

impl<E: ExtField> Roll<E> {
    fn new() -> Self {
        Self { base: 0, acc: [E::ProdAcc::default(); 3], dirty: [false; 3] }
    }

    #[inline(always)]
    fn flush_slot(&mut self, i: usize, f0: &mut [E], f1: &mut [E]) {
        if self.dirty[i] {
            add_half(f0, f1, self.base + i, self.acc[i].reduce());
            self.acc[i] = E::ProdAcc::default();
            self.dirty[i] = false;
        }
    }

    /// Moves the window so that it starts at block `r` (`r >= base` or a fresh start).
    #[inline(always)]
    fn advance(&mut self, r: usize, f0: &mut [E], f1: &mut [E]) {
        if r == self.base {
            return;
        }
        if r < self.base || r >= self.base + 3 {
            self.flush_all(f0, f1);
            self.base = r;
            return;
        }
        while self.base < r {
            self.flush_slot(0, f0, f1);
            self.acc = [self.acc[1], self.acc[2], E::ProdAcc::default()];
            self.dirty = [self.dirty[1], self.dirty[2], false];
            self.base += 1;
        }
    }

    #[inline(always)]
    fn mac(&mut self, r: usize, a: E, b: E) {
        let i = r - self.base;
        self.acc[i].mac(a, b);
        self.dirty[i] = true;
    }

    fn flush_all(&mut self, f0: &mut [E], f1: &mut [E]) {
        for i in 0..3 {
            self.flush_slot(i, f0, f1);
        }
    }
}

/// Runtime toggle for the periodic-row streaming rounds of this module (`Downscale`,
/// `CropDownscale`, `CropGrayscale`, `CropBoxBlur`; `STELE_SC1_PERIODIC_FAST=0` restores the
/// generic per-pair paths).
pub(super) fn sc1_periodic_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_PERIODIC_FAST").ok().as_deref(),
            Some("0") | Some("false")
        )
    })
}

/// Edit families whose input rows map onto output rows by a periodic byte pattern.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PerKind {
    /// `factor x factor` block sums (`Downscale`, `CropDownscale`).
    Down(usize),
    /// Weighted RGB-to-gray (`CropGrayscale`, weights `30, 59, 11`).
    Gray,
    /// Interior `3 x 3` box sums (`CropBoxBlur`).
    Blur,
}

/// Grayscale byte weights.
const GRAY_W: [u64; 3] = [30, 59, 11];

/// A crop window `(x0, y0, cw, ch)` of a `w_in`-wide, `C`-channel input whose crop rows map to
/// output rows by a pattern of period `period` bytes: crop byte `xb = q * period + r` of crop
/// row `cy` adds `wt * eq_w(k_row + q * q_step + dk - base_shift)` for every tap `(dk, wt)` of
/// residue `r` and every output row `k_row` of `cy`.
#[derive(Clone, Copy)]
pub(super) struct PerGeom {
    pub kind: PerKind,
    pub w_in: usize,
    pub channels: usize,
    pub x0: usize,
    pub y0: usize,
    pub cw: usize,
    pub ch: usize,
}

/// Up to three `(dk, weight)` taps.
#[derive(Clone, Copy)]
struct Taps {
    n: usize,
    t: [(usize, u64); 3],
}

impl PerGeom {
    fn period(&self) -> usize {
        match self.kind {
            PerKind::Down(f) => f * self.channels,
            PerKind::Gray => 3,
            PerKind::Blur => self.channels,
        }
    }

    fn q_step(&self) -> usize {
        match self.kind {
            PerKind::Down(_) | PerKind::Blur => self.channels,
            PerKind::Gray => 1,
        }
    }

    fn base_shift(&self) -> usize {
        match self.kind {
            PerKind::Blur => 2 * self.channels,
            _ => 0,
        }
    }

    fn w_out(&self) -> usize {
        match self.kind {
            PerKind::Down(f) => self.cw / f,
            PerKind::Gray => self.cw,
            PerKind::Blur => self.cw - 2,
        }
    }

    fn h_out(&self) -> usize {
        match self.kind {
            PerKind::Down(f) => self.ch / f,
            PerKind::Gray => self.ch,
            PerKind::Blur => self.ch - 2,
        }
    }

    fn row_out(&self) -> usize {
        match self.kind {
            PerKind::Gray => self.cw,
            _ => self.w_out() * self.channels,
        }
    }

    fn row_len(&self) -> usize {
        self.cw * self.channels
    }

    fn row_start(&self, cy: usize) -> usize {
        ((self.y0 + cy) * self.w_in + self.x0) * self.channels
    }

    /// Taps of residue `r` (relative to `q * q_step - base_shift`).
    fn taps(&self, r: usize) -> Taps {
        let c_n = self.channels;
        match self.kind {
            PerKind::Down(_) => Taps { n: 1, t: [(r % c_n, 1), (0, 0), (0, 0)] },
            PerKind::Gray => Taps { n: 1, t: [(0, GRAY_W[r]), (0, 0), (0, 0)] },
            PerKind::Blur => Taps { n: 3, t: [(r, 1), (c_n + r, 1), (2 * c_n + r, 1)] },
        }
    }

    /// Output row bases `k_row` of crop row `cy` (up to three).
    fn out_rows(&self, cy: usize) -> ([usize; 3], usize) {
        let ro = self.row_out();
        match self.kind {
            PerKind::Down(f) => ([(cy / f) * ro, 0, 0], 1),
            PerKind::Gray => ([cy * ro, 0, 0], 1),
            PerKind::Blur => {
                let mut rows = [0usize; 3];
                let mut n = 0usize;
                for yo in cy.saturating_sub(2)..=cy.min(self.h_out() - 1) {
                    if yo + 2 >= cy {
                        rows[n] = yo * ro;
                        n += 1;
                    }
                }
                (rows, n)
            }
        }
    }

    /// Crop-row byte range `[lo, hi)` in which every tap is a valid output of the row.
    fn safe_range(&self) -> (usize, usize) {
        match self.kind {
            PerKind::Blur => (2 * self.channels, self.w_out() * self.channels),
            _ => (0, self.row_len()),
        }
    }

    /// Exact `q_T` contribution of crop byte `xb` of crop row `cy`, scaled by `w`:
    /// calls `emit(k, weight)` for every output byte it feeds.
    #[inline]
    fn exact_taps(&self, cy: usize, xb: usize, mut emit: impl FnMut(usize, u64)) {
        let c_n = self.channels;
        match self.kind {
            PerKind::Down(f) => {
                let cx = xb / c_n;
                let c = xb - cx * c_n;
                emit((cy / f) * self.row_out() + (cx / f) * c_n + c, 1);
            }
            PerKind::Gray => {
                let cx = xb / 3;
                let c = xb - cx * 3;
                emit(cy * self.cw + cx, GRAY_W[c]);
            }
            PerKind::Blur => {
                let cx = xb / c_n;
                let c = xb - cx * c_n;
                let (rows, nr) = self.out_rows(cy);
                let w_out = self.w_out();
                for &k_row in &rows[..nr] {
                    for xo in cx.saturating_sub(2)..=cx.min(w_out - 1) {
                        if xo + 2 >= cx {
                            emit(k_row + xo * c_n + c, 1);
                        }
                    }
                }
            }
        }
    }

    /// Pair range `[lo, hi)` covering the crop bytes for pair-blocks of `2^pair_shift` bytes.
    pub fn pair_range(&self, pair_shift: usize) -> (usize, usize) {
        let first = self.row_start(0);
        let last = self.row_start(self.ch - 1) + self.row_len();
        (first >> pair_shift, ((last - 1) >> pair_shift) + 1)
    }
}

/// Per-phase convolved low tables of a streaming round for a [`PerGeom`] pattern: for a
/// half-block starting at crop byte `q * period + phase`,
/// `conv[phase][l] = sum_{s < span} eq_r(s) sum_taps wt * lo[l + dk(phase + s)]` with
/// `dk(u) = (u / period) q_step + tap_dk(u % period)`, valid for `l + ks[phase] <= group`.
pub(super) fn build_periodic_conv<E: ExtField>(
    g: &PerGeom,
    lo: &[E],
    eq_r: &[E],
    threads: usize,
) -> (Vec<Vec<E>>, Vec<usize>) {
    let period = g.period();
    let group = lo.len();
    // Combined weight of every output offset, per phase.
    let mut weights: Vec<Vec<(usize, E)>> = Vec::with_capacity(period);
    let mut k_spans = Vec::with_capacity(period);
    for phase in 0..period {
        let mut pw: Vec<E> = Vec::new();
        for (s, &er) in eq_r.iter().enumerate() {
            let u = phase + s;
            let q = u / period;
            let taps = g.taps(u - q * period);
            for &(dk_t, wt) in &taps.t[..taps.n] {
                let dk = q * g.q_step() + dk_t;
                if pw.len() <= dk {
                    pw.resize(dk + 1, E::ZERO);
                }
                let v = if wt == 1 { er } else { er.mul_f(F(wt)) };
                pw[dk] = pw[dk].add(v);
            }
        }
        k_spans.push(pw.len());
        weights.push(pw.into_iter().enumerate().filter(|(_, w)| !w.is_zero()).collect());
    }
    let mut convs: Vec<Vec<E>> = k_spans
        .iter()
        .map(|&ks| if group >= ks { vec![E::ZERO; group - ks + 1] } else { Vec::new() })
        .collect();
    // Parallel over (phase, slice of l).
    const SLICE: usize = 1024;
    let mut items: Vec<(usize, usize, &mut [E])> = Vec::new();
    for (phase, tab) in convs.iter_mut().enumerate() {
        for (i, sl) in tab.chunks_mut(SLICE).enumerate() {
            items.push((phase, i * SLICE, sl));
        }
    }
    let fill = |(phase, l0, sl): (usize, usize, &mut [E])| {
        let ws = &weights[phase];
        for (i, slot) in sl.iter_mut().enumerate() {
            let l = l0 + i;
            let mut acc = E::ProdAcc::default();
            for &(dk, w) in ws {
                acc.mac(w, lo[l + dk]);
            }
            *slot = acc.reduce();
        }
    };
    let total: usize = items.iter().map(|it| it.2.len()).sum();
    if threads <= 1 || total < 1 << 13 {
        for it in items {
            fill(it);
        }
    } else {
        crate::pool::par_map_items(threads, items, |_, it| fill(it));
    }
    (convs, k_spans)
}

/// [`fbuf_round`] kernel for a [`PerGeom`] pattern: adds the crop bytes of `[byte_lo, byte_hi)`.
///
/// A half-block inside the safe range of a crop row whose output span stays in one low-table
/// group adds `hi[K >> L] * conv[phase][K & mask]` per output row; all other bytes are added
/// one by one from their exact taps.
#[allow(clippy::too_many_arguments)]
pub(super) fn periodic_acc_f<E: ExtField>(
    g: &PerGeom,
    split: &SplitEqTableExt<E>,
    convs: &[Vec<E>],
    k_spans: &[usize],
    eq_r: &[E],
    b: usize,
    byte_lo: usize,
    byte_hi: usize,
    f0: &mut [E],
    f1: &mut [E],
) {
    let row_in = g.w_in * g.channels;
    let row_len = g.row_len();
    let span = 1usize << b;
    let span_mask = span - 1;
    let lo_bits = split.lo_bits;
    let mask = split.mask;
    let group = mask + 1;
    let hb_base = byte_lo >> b;
    let period = g.period();
    let q_step = g.q_step();
    let shift = g.base_shift();
    let (safe_lo, safe_hi) = g.safe_range();

    let y_first = (byte_lo / row_in).max(g.y0);
    let y_last = ((byte_hi - 1) / row_in).min(g.y0 + g.ch - 1);
    if y_first > y_last {
        return;
    }
    for y in y_first..=y_last {
        let cy = y - g.y0;
        let js = g.row_start(cy);
        let s = js.max(byte_lo);
        let e = (js + row_len).min(byte_hi);
        if s >= e {
            continue;
        }
        let (rows, nr) = g.out_rows(cy);
        let hb_first = s >> b;
        let hb_last = (e - 1) >> b;
        // Crop byte offset of the first half-block start and its (q, phase).
        let mut blk = hb_first << b;
        let (mut q, mut phase) = if blk >= js {
            let xb = blk - js;
            (xb / period, xb % period)
        } else {
            (0, 0)
        };
        for hb in hb_first..=hb_last {
            let r = hb - hb_base;
            let fast = blk >= js + safe_lo && blk + span <= js + safe_hi;
            let mut done = false;
            if fast {
                let ks = k_spans[phase];
                let conv = &convs[phase];
                let mut ok = !conv.is_empty();
                let mut ks_list = [0usize; 3];
                for (i, &k_row) in rows[..nr].iter().enumerate() {
                    let k = k_row + q * q_step - shift;
                    ks_list[i] = k;
                    ok &= (k & mask) + ks <= group;
                }
                if ok {
                    let mut v = E::ZERO;
                    for &k in &ks_list[..nr] {
                        v = v.add(split.hi[k >> lo_bits].mul(conv[k & mask]));
                    }
                    add_half(f0, f1, r, v);
                    done = true;
                }
            }
            if !done {
                let a = blk.max(s);
                let z = (blk + span).min(e);
                let mut v = E::ZERO;
                for j in a..z {
                    let er = eq_r[j & span_mask];
                    g.exact_taps(cy, j - js, |k, wt| {
                        let ew = split.eval(k);
                        let t = er.mul(ew);
                        v = v.add(if wt == 1 { t } else { t.mul_f(F(wt)) });
                    });
                }
                add_half(f0, f1, r, v);
            }
            // Advance to the next half-block.
            if blk >= js {
                phase += span;
                while phase >= period {
                    phase -= period;
                    q += 1;
                }
            } else if blk + span >= js {
                let xb = blk + span - js;
                q = xb / period;
                phase = xb % period;
            }
            blk += span;
        }
    }
}

/// Runtime toggle for running the `CropResize` streaming rounds through the full-frame `Resize`
/// kernels (`STELE_SC1_CROP_RESIZE_FAST=0` restores the tiled per-pair path).
pub(super) fn sc1_crop_resize_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("STELE_SC1_CROP_RESIZE_FAST").ok().as_deref(),
            Some("0") | Some("false")
        )
    })
}

/// Largest round `b` that uses [`periodic_round_direct`] instead of f buffers
/// (`STELE_SC1_PERIODIC_DIRECT_MAXB`, default 3; `0` keeps the f-buffer rounds).
pub(super) fn sc1_periodic_direct_maxb() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("STELE_SC1_PERIODIC_DIRECT_MAXB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3)
            .min(4)
    })
}

/// Round totals `[sum f0 g0, sum f1 g1, sum (2 f1 - f0)(2 g1 - g0)]` of a [`PerGeom`] pattern
/// without f buffers, for a non-switch round `1 <= b <= 4`.
///
/// The totals are linear in `f`, so every crop row adds its own part of each half-block `h`:
/// `f_h g_h` and `f_h g_{h ^ 1}`, from which `sum (2 f1 - f0)(2 g1 - g0) =
/// 4 sum f1 g1 - 2 sum f1 g0 - 2 sum f0 g1 + sum f0 g0`. A fast half-block part is
/// `hi[H] conv[phase][l]` per output row; with `g = sum_t eq_r[t] v[t]` its products become
/// byte multiply-accumulates `conv * v[t]` per `t`, and `eq_r` and `hi[H]` are applied once per
/// run of equal `H`. Other parts use their exact value and folded bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn periodic_round_direct<E: ExtField>(
    g: &PerGeom,
    split: &SplitEqTableExt<E>,
    convs: &[Vec<E>],
    k_spans: &[usize],
    eq_r: &[E],
    b: usize,
    g_bytes: &[u8],
    threads: usize,
) -> [E; 3] {
    match b {
        1 => periodic_direct_span::<E, 2>(g, split, convs, k_spans, eq_r, g_bytes, threads),
        2 => periodic_direct_span::<E, 4>(g, split, convs, k_spans, eq_r, g_bytes, threads),
        3 => periodic_direct_span::<E, 8>(g, split, convs, k_spans, eq_r, g_bytes, threads),
        4 => periodic_direct_span::<E, 16>(g, split, convs, k_spans, eq_r, g_bytes, threads),
        _ => unreachable!("direct periodic rounds cover 1 <= b <= 4"),
    }
}

/// Per output-row slot: byte accumulators `acc[half][own or partner][t]` of the current run of
/// equal high index `key`.
struct DirectSlot<E: ExtField, const SPAN: usize> {
    key: usize,
    acc: [[[E::Acc; SPAN]; 2]; 2],
    dirty: bool,
}

impl<E: ExtField, const SPAN: usize> DirectSlot<E, SPAN> {
    fn new() -> Self {
        Self { key: usize::MAX, acc: [[[E::Acc::ZERO; SPAN]; 2]; 2], dirty: false }
    }

    /// Adds `hi[key] * sum_t eq_r[t] acc[..][..][t]` to `tot` and clears the run.
    fn flush(&mut self, hi: &[E], eq_r: &[E], tot: &mut [[E; 2]; 2]) {
        if !self.dirty {
            return;
        }
        let h = hi[self.key];
        for half in 0..2 {
            for side in 0..2 {
                let mut s = E::ProdAcc::default();
                for t in 0..SPAN {
                    s.mac(eq_r[t], self.acc[half][side][t].reduce());
                    self.acc[half][side][t] = E::Acc::ZERO;
                }
                tot[half][side] = tot[half][side].add(h.mul(s.reduce()));
            }
        }
        self.dirty = false;
    }
}

#[allow(clippy::too_many_arguments)]
fn periodic_direct_span<E: ExtField, const SPAN: usize>(
    g: &PerGeom,
    split: &SplitEqTableExt<E>,
    convs: &[Vec<E>],
    k_spans: &[usize],
    eq_r: &[E],
    g_bytes: &[u8],
    threads: usize,
) -> [E; 3] {
    let b = SPAN.trailing_zeros() as usize;
    let lo_bits = split.lo_bits;
    let mask = split.mask;
    let group = mask + 1;
    let period = g.period();
    let q_step = g.q_step();
    let shift = g.base_shift();
    let row_len = g.row_len();
    let (safe_lo, safe_hi) = g.safe_range();
    let n_g = g_bytes.len();
    let byte = |j: usize| -> u8 { if j < n_g { g_bytes[j] } else { 0 } };
    let fold = |base: usize| -> E {
        let mut a = E::Acc::ZERO;
        for (t, &e) in eq_r.iter().enumerate().take(SPAN) {
            a.mac_u8(e, byte(base + t));
        }
        a.reduce()
    };

    let run_rows = |cy_lo: usize, cy_hi: usize| -> [[E; 2]; 2] {
        // tot[half][side]: side 0 = own bytes, side 1 = partner half-block bytes.
        let mut tot = [[E::ZERO; 2]; 2];
        let mut plain: [[E::ProdAcc; 2]; 2] = Default::default();
        let mut slots: [DirectSlot<E, SPAN>; 3] =
            [DirectSlot::new(), DirectSlot::new(), DirectSlot::new()];
        for cy in cy_lo..cy_hi {
            let js = g.row_start(cy);
            let je = js + row_len;
            let (rows, nr) = g.out_rows(cy);
            let hb_first = js >> b;
            let hb_last = (je - 1) >> b;
            let mut blk = hb_first << b;
            let (mut q, mut phase) = if blk >= js {
                let xb = blk - js;
                (xb / period, xb % period)
            } else {
                (0, 0)
            };
            for hb in hb_first..=hb_last {
                let half = hb & 1;
                let own = hb << b;
                let par = (hb ^ 1) << b;
                let fast = blk >= js + safe_lo && blk + SPAN <= js + safe_hi;
                let mut done = false;
                if fast && own + SPAN <= n_g && par + SPAN <= n_g {
                    let ks = k_spans[phase];
                    let conv = &convs[phase];
                    let mut ok = !conv.is_empty();
                    let mut kk = [0usize; 3];
                    for (i, &k_row) in rows[..nr].iter().enumerate() {
                        let k = k_row + q * q_step - shift;
                        kk[i] = k;
                        ok &= (k & mask) + ks <= group;
                    }
                    if ok {
                        let vo: &[u8; SPAN] = g_bytes[own..own + SPAN].try_into().unwrap();
                        let vp: &[u8; SPAN] = g_bytes[par..par + SPAN].try_into().unwrap();
                        for (i, &k) in kk[..nr].iter().enumerate() {
                            let slot = &mut slots[i];
                            let key = k >> lo_bits;
                            if key != slot.key {
                                slot.flush(&split.hi, eq_r, &mut tot);
                                slot.key = key;
                            }
                            let w = conv[k & mask];
                            let [a_own, a_par] = &mut slot.acc[half];
                            for t in 0..SPAN {
                                a_own[t].mac_u8(w, vo[t]);
                                a_par[t].mac_u8(w, vp[t]);
                            }
                            slot.dirty = true;
                        }
                        done = true;
                    }
                }
                if !done {
                    let a = blk.max(js);
                    let z = (blk + SPAN).min(je);
                    let mut v = E::ZERO;
                    for j in a..z {
                        let er = eq_r[j & (SPAN - 1)];
                        g.exact_taps(cy, j - js, |k, wt| {
                            let t = er.mul(split.eval(k));
                            v = v.add(if wt == 1 { t } else { t.mul_f(F(wt)) });
                        });
                    }
                    if !v.is_zero() {
                        plain[half][0].mac(v, fold(own));
                        plain[half][1].mac(v, fold(par));
                    }
                }
                if blk >= js {
                    phase += SPAN;
                    while phase >= period {
                        phase -= period;
                        q += 1;
                    }
                } else if blk + SPAN >= js {
                    let xb = blk + SPAN - js;
                    q = xb / period;
                    phase = xb % period;
                }
                blk += SPAN;
            }
            for slot in slots.iter_mut() {
                slot.flush(&split.hi, eq_r, &mut tot);
                slot.key = usize::MAX;
            }
        }
        for half in 0..2 {
            for side in 0..2 {
                tot[half][side] = tot[half][side].add(plain[half][side].reduce());
            }
        }
        tot
    };

    let workers = threads.max(1).min(g.ch);
    let tot = if workers <= 1 || g.ch * row_len < 1 << 16 {
        run_rows(0, g.ch)
    } else {
        let mut acc = [[E::ZERO; 2]; 2];
        for part in crate::pool::par_map_range(workers, g.ch, run_rows) {
            for half in 0..2 {
                for side in 0..2 {
                    acc[half][side] = acc[half][side].add(part[half][side]);
                }
            }
        }
        acc
    };
    let s0 = tot[0][0];
    let s1 = tot[1][0];
    let x01 = tot[0][1];
    let x10 = tot[1][1];
    let s2 = s1.add(s1).add(s1.add(s1)).sub(x10.add(x10)).sub(x01.add(x01)).add(s0);
    [s0, s1, s2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake256;

    /// Brute-force round totals from the dense `q_T` and zero-padded bytes.
    fn dense_totals(q: &[Fq4], g: &[u8], eq_r: &[Fq4]) -> [Fq4; 3] {
        let span = eq_r.len();
        let fold = |base: usize, f: &dyn Fn(usize) -> Fq4| -> Fq4 {
            (0..span).fold(Fq4::ZERO, |acc, t| acc.add(eq_r[t].mul(f(base + t))))
        };
        let qv = |j: usize| q.get(j).copied().unwrap_or(Fq4::ZERO);
        let gv = |j: usize| Fq4::from_u64(g.get(j).copied().unwrap_or(0) as u64);
        let mut t = [Fq4::ZERO; 3];
        for p in 0..q.len().div_ceil(2 * span) {
            let base = 2 * span * p;
            let (f0, f1) = (fold(base, &qv), fold(base + span, &qv));
            let (g0, g1) = (fold(base, &gv), fold(base + span, &gv));
            t[0] = t[0].add(f0.mul(g0));
            t[1] = t[1].add(f1.mul(g1));
            t[2] = t[2].add(f1.add(f1).sub(f0).mul(g1.add(g1).sub(g0)));
        }
        t
    }

    /// The output-order rotation rounds (SIMD and portable segment kernels) equal brute-force
    /// round totals for all three rotations, crops with odd sizes and offsets, every half-block
    /// length up to 16 and several low-table splits.
    #[test]
    fn rot_direct_round_matches_dense() {
        let mut xof = Shake256::new();
        xof.absorb(b"rot-direct-round-test");
        let cases = [(37usize, 23usize, 3usize, 0usize, 0usize, 37usize, 23usize), (37, 23, 3, 3, 2, 29, 17), (40, 30, 3, 8, 4, 16, 12), (21, 9, 1, 1, 1, 19, 7)];
        for &(w_in, h_in, c_n, x0, y0, cw, ch) in &cases {
            let n_v = w_in * h_in * c_n;
            let g_bytes: Vec<u8> = (0..n_v - 5).map(|i| if i % 11 == 0 { 255 } else { (i * 131 + 7) as u8 }).collect();
            let m_w = cw * ch * c_n;
            let ell_w = m_w.next_power_of_two().trailing_zeros() as usize;
            let rho: Vec<Fq4> = (0..ell_w).map(|_| Fq4::sample_uniform(&mut xof)).collect();
            for rot in [90u16, 180, 270] {
                let gm = RotGeom { w_in, channels: c_n, x0, y0, cw, ch, rot };
                for lo_bits in [2usize, 4, ell_w / 2] {
                    let split = SplitEqTableExt::new_with_lo_bits(&rho, lo_bits);
                    let mut q = vec![Fq4::ZERO; n_v.next_power_of_two()];
                    for cy in 0..ch {
                        let (k0, step) = gm.row_map(cy);
                        for cx in 0..cw {
                            for c in 0..c_n {
                                let k = (k0 + cx as isize * step) as usize + c;
                                q[gm.row_start(cy) + cx * c_n + c] = split.eval(k);
                            }
                        }
                    }
                    for b in 0..5usize {
                        let eq_r: Vec<Fq4> = if b == 0 {
                            vec![Fq4::ONE]
                        } else {
                            (0..1usize << b).map(|_| Fq4::sample_uniform(&mut xof)).collect()
                        };
                        let want = dense_totals(&q, &g_bytes, &eq_r);
                        let ptab = build_rot_direct_tables(&split.lo, &eq_r, 2);
                        for threads in [1usize, 3] {
                            let got = rot_direct_round(&gm, &split, &ptab, &eq_r, &g_bytes, threads);
                            assert_eq!(got, want, "rot={rot} case={w_in}x{h_in} L={lo_bits} b={b} T={threads}");
                        }
                        // Portable and SIMD segment kernels agree on whole rows.
                        let run = crate::fext::RotRun { l0: 0, n: (split.mask + 1).min(cw * c_n), j_pix0: gm.row_start(1), c0: 0, dj: c_n as isize, channels: c_n };
                        let generic = rot_direct_segment_generic(&ptab, split.mask + 1, run, eq_r.len(), &g_bytes);
                        if let Some(simd) = crate::fext::fq4_rot_direct_segment(&ptab, split.mask + 1, run, eq_r.len(), &g_bytes) {
                            assert_eq!(simd, generic, "segment rot={rot} L={lo_bits} b={b}");
                        }
                    }
                }
            }
        }
    }
}
