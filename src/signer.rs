//! Two-level streaming and frame-resident camera Ajtai commitment signers.
//!
//! Working memory of `StreamSigner` is `O((kappa + kappa2) * D)` regardless of image size:
//! the public matrix columns of `A0` and `B` are regenerated on the fly from AES-128-CTR seeds,
//! and each completed chunk is folded into the outer accumulator before its inner accumulator
//! is reused.
//!
//! In zero-knowledge mode, an additional statistically hiding outer blinding term
//! `B_{v,blind} * r_cam (mod q)` is added with `r_cam in A_4^{64 * (32 * kappa2 + 5)}` expanded
//! from a fresh 64-byte OS-random seed via `crate::zk::sample_cam_blinding` and `B_{v,blind}`
//! expanded from its domain-separated 256-bit PRG seed. Both `StreamSigner` and
//! `commit_frame_fast` execute without pixel-, digit-, or blinding-value branches in both ZK and
//! non-ZK modes.

use crate::field::F;
use crate::greyhound;
use crate::prg::Aes128Key;
use crate::profile::CameraProfile;
use crate::ring::{Rq, D};
use crate::zk;
use std::thread;

const DIGITS_PER_COEFF: usize = 8;
/// Column batch size for CRT2 outer blinding accumulation (`B_{v,blind} * r_cam`).
const BLIND_COL_BLOCK: usize = DIGITS_PER_COEFF;

#[cfg(test)]
mod trace_counter {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[derive(Debug, Default, PartialEq, Eq)]
    pub(super) struct MacSnapshot {
        pub inner_macs: u64,
        pub outer_macs: u64,
        pub blind_macs: u64,
        pub outer_flushes: u64,
    }

    #[derive(Default)]
    pub(super) struct TraceCounters {
        inner_macs: AtomicU64,
        outer_macs: AtomicU64,
        blind_macs: AtomicU64,
        outer_flushes: AtomicU64,
    }

    impl TraceCounters {
        pub(super) fn snapshot(&self) -> MacSnapshot {
            MacSnapshot {
                inner_macs: self.inner_macs.load(Ordering::Relaxed),
                outer_macs: self.outer_macs.load(Ordering::Relaxed),
                blind_macs: self.blind_macs.load(Ordering::Relaxed),
                outer_flushes: self.outer_flushes.load(Ordering::Relaxed),
            }
        }
    }

    thread_local! {
        static ACTIVE_TRACE: RefCell<Option<Arc<TraceCounters>>> = const { RefCell::new(None) };
    }

    pub(super) struct TraceGuard(Option<Arc<TraceCounters>>);

    impl Drop for TraceGuard {
        fn drop(&mut self) {
            ACTIVE_TRACE.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }

    pub(super) fn current() -> Option<Arc<TraceCounters>> {
        ACTIVE_TRACE.with(|cell| cell.borrow().clone())
    }

    pub(super) fn install(trace: Option<Arc<TraceCounters>>) -> TraceGuard {
        let prev = ACTIVE_TRACE.with(|cell| cell.replace(trace));
        TraceGuard(prev)
    }

    pub(super) fn with_counters<R>(f: impl FnOnce() -> R) -> (R, MacSnapshot) {
        let counters = Arc::new(TraceCounters::default());
        let _guard = install(Some(Arc::clone(&counters)));
        let res = f();
        let snap = counters.snapshot();
        (res, snap)
    }

    #[inline]
    pub(super) fn record_inner(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.inner_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_outer(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.outer_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_blind(n: usize) {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.blind_macs.fetch_add(n as u64, Ordering::Relaxed);
            }
        });
    }

    #[inline]
    pub(super) fn record_outer_flush() {
        ACTIVE_TRACE.with(|cell| {
            if let Some(c) = cell.borrow().as_ref() {
                c.outer_flushes.fetch_add(1, Ordering::Relaxed);
            }
        });
    }
}

#[inline(always)]
fn record_inner_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_inner(_n);
}

#[inline(always)]
fn record_outer_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_outer(_n);
}

#[inline(always)]
fn record_blind_macs(_n: usize) {
    #[cfg(test)]
    trace_counter::record_blind(_n);
}

#[inline(always)]
fn record_outer_flush() {
    #[cfg(test)]
    trace_counter::record_outer_flush();
}

fn add_acc(dst: &mut [[F; D]], src: &[[F; D]]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        for k in 0..D {
            d[k] = d[k].add(s[k]);
        }
    }
}

/// Branchlessly verify that every coefficient of `r_cam` lies in `A_4 = {-2, -1, 0, 1}`.
fn validate_a4_blinding_ct(r_cam: &[[i16; D]]) {
    let mut bad = 0u16;
    for poly in r_cam {
        for &c in poly {
            // `c in {-2, -1, 0, 1}` iff `(c + 2) as u16 <= 3`, i.e., upper 14 bits are all zero.
            bad |= (c.wrapping_add(2) as u16) & !3u16;
        }
    }
    assert!(bad == 0, "camera blinding coefficients must lie in A_4 = {{-2, -1, 0, 1}}");
}

/// Accumulate one 64-byte pixel block at column `col` into `inner_acc` using on-the-fly A0.
///
/// Executes unconditionally without zero-block skips so control flow depends only on public
/// image dimensions.
#[inline]
fn accumulate_inner_block(
    key_a: &Aes128Key,
    kappa: usize,
    col: usize,
    pixels_block: &[u8],
    inner_acc: &mut [[F; D]],
) {
    debug_assert_eq!(pixels_block.len(), D);
    let mut block = [0u64; D];
    for k in 0..D {
        block[k] = pixels_block[k] as u64;
    }
    for row in 0..kappa {
        key_a.expand_ring_elt(row, col).mac_small_ct(&block, &mut inner_acc[row]);
    }
    record_inner_macs(kappa);
}

/// Fold a completed chunk's inner commitment `inner_acc` (length `kappa`) at `chunk_idx`
/// into `outer_acc` (length `kappa2`) via unsigned base-256 decomposition and on-the-fly B.
///
/// Executes unconditionally without zero-digit skips so control flow depends only on public
/// dimensions.
fn fold_inner_into_outer(
    key_b: &Aes128Key,
    kappa: usize,
    kappa2: usize,
    chunk_idx: usize,
    inner_acc: &[[F; D]],
    outer_acc: &mut [[F; D]],
) {
    let mut digit_block = [0u64; D];
    for (j, tj) in inner_acc.iter().enumerate() {
        let col_base = (chunk_idx * kappa + j) * DIGITS_PER_COEFF;
        for d in 0..DIGITS_PER_COEFF {
            let shift = 8 * d;
            for k in 0..D {
                digit_block[k] = (tj[k].0 >> shift) & 0xff;
            }
            let col = col_base + d;
            for row in 0..kappa2 {
                key_b
                    .expand_ring_elt(row, col)
                    .mac_small_ct(&digit_block, &mut outer_acc[row]);
            }
            record_outer_macs(kappa2);
        }
    }
}

/// Accumulate the statistically hiding outer blinding term `B_{v,blind} * r_cam (mod q)` into
/// `outer_acc` without coefficient-dependent branches.
///
/// Uses the shift identity `r_j = (r_j + 2) - 2` with `r_j + 2 in {0, 1, 2, 3}` so every column
/// product runs through the unconditional `Rq::mac_small_ct` kernel, followed by one public
/// bias subtraction `2 * (sum_col B_{v,blind}[row][col]) * J` per row.
fn accumulate_blinding_into_outer(
    key_b_blind: &Aes128Key,
    kappa2: usize,
    r_cam: &[[i16; D]],
    outer_acc: &mut [[F; D]],
) {
    debug_assert_eq!(outer_acc.len(), kappa2);
    validate_a4_blinding_ct(r_cam);
    let mut bias_sum = vec![[F::ZERO; D]; kappa2];
    let mut shifted = [0u64; D];
    for (col, r_poly) in r_cam.iter().enumerate() {
        for k in 0..D {
            shifted[k] = (r_poly[k] + 2) as u64;
        }
        for row in 0..kappa2 {
            let b_elt = key_b_blind.expand_ring_elt(row, col);
            b_elt.mac_small_ct(&shifted, &mut outer_acc[row]);
            for k in 0..D {
                bias_sum[row][k] = bias_sum[row][k].add(b_elt.0[k]);
            }
        }
        record_blind_macs(kappa2);
    }
    let twos = [2u64; D];
    for row in 0..kappa2 {
        let mut bias_prod = [F::ZERO; D];
        Rq(bias_sum[row]).mac_small_ct(&twos, &mut bias_prod);
        for k in 0..D {
            outer_acc[row][k] = outer_acc[row][k].sub(bias_prod[k]);
        }
    }
}

/// Streaming single-threaded camera signer for the two-level commitment `u = B * Dig(A0 * f)`.
///
/// A camera capture pipeline feeds raw unsigned 8-bit pixel bytes in arrival order via `absorb`.
/// Internally it retains at most one partial 64-value ring element, one chunk accumulator of
/// `kappa` ring elements (`t_i`), one outer accumulator of `kappa2` ring elements (`u`), small
/// counters, and the two cached AES-128 round-key schedules. Matrix entries of `A0` and `B` are
/// expanded on the fly and never stored; each completed `m`-element chunk is folded into `u` and
/// its inner accumulator is cleared for reuse.
///
/// A resource-constrained camera uses this single-threaded streaming interface; for multi-core
/// capture pipelines and benchmarking, see `commit_two_level_parallel`.
pub struct StreamSigner {
    kappa: usize,
    kappa2: usize,
    m: usize,
    r: usize,
    key_a: Aes128Key,
    key_b: Aes128Key,
    block_buf: [u8; D],
    block_len: usize,
    col_in_chunk: usize,
    chunk_idx: usize,
    inner_acc: Vec<[F; D]>,
    outer_acc: Vec<[F; D]>,
}

impl StreamSigner {
    /// Initialize a streaming two-level signer for the geometry and seeds in `params`.
    pub fn new(params: &greyhound::Params) -> Self {
        Self {
            kappa: params.kappa,
            kappa2: params.kappa2,
            m: params.m,
            r: params.r,
            key_a: Aes128Key::from_seed(params.seed_a),
            key_b: Aes128Key::from_seed(params.seed_b),
            block_buf: [0u8; D],
            block_len: 0,
            col_in_chunk: 0,
            chunk_idx: 0,
            inner_acc: vec![[F::ZERO; D]; params.kappa],
            outer_acc: vec![[F::ZERO; D]; params.kappa2],
        }
    }

    /// Initialize a streaming two-level signer for `camera.params`.
    #[inline]
    pub fn new_for_profile(camera: &CameraProfile) -> Self {
        Self::new(&camera.params)
    }

    /// Persistent working memory in bytes of a `StreamSigner` instance, computed from
    /// `std::mem::size_of` of the struct (pixel block buffer, counters, cached AES round keys,
    /// and vector headers) plus its `kappa` inner and `kappa2` outer ring accumulators.
    /// Independent of image dimensions `m` and `r`.
    pub fn working_memory_bytes(params: &greyhound::Params) -> usize {
        std::mem::size_of::<Self>()
            + (params.kappa + params.kappa2) * std::mem::size_of::<[F; D]>()
    }

    fn flush_chunk(&mut self) {
        fold_inner_into_outer(
            &self.key_b,
            self.kappa,
            self.kappa2,
            self.chunk_idx,
            &self.inner_acc,
            &mut self.outer_acc,
        );
        self.inner_acc.fill([F::ZERO; D]);
        self.col_in_chunk = 0;
        self.chunk_idx += 1;
    }

    #[inline]
    fn process_block(&mut self, block: &[u8]) {
        assert!(
            self.chunk_idx < self.r,
            "StreamSigner input exceeds capacity of m * r * D pixel values"
        );
        accumulate_inner_block(
            &self.key_a,
            self.kappa,
            self.col_in_chunk,
            block,
            &mut self.inner_acc,
        );
        self.col_in_chunk += 1;
        if self.col_in_chunk == self.m {
            self.flush_chunk();
        }
    }

    /// Absorb an arbitrary-length slice of unsigned pixel bytes in arrival order.
    ///
    /// Panics if the cumulative absorbed length exceeds `m * r * D` bytes.
    pub fn absorb(&mut self, mut pixels: &[u8]) {
        if pixels.is_empty() {
            return;
        }
        assert!(
            self.m > 0 && self.chunk_idx < self.r,
            "StreamSigner input exceeds capacity of m * r * D pixel values"
        );

        // Complete a buffered partial ring element if one is open.
        if self.block_len > 0 {
            let take = (D - self.block_len).min(pixels.len());
            self.block_buf[self.block_len..self.block_len + take]
                .copy_from_slice(&pixels[..take]);
            self.block_len += take;
            pixels = &pixels[take..];
            if self.block_len == D {
                let full = self.block_buf;
                self.block_len = 0;
                self.process_block(&full);
            }
        }

        // Consume full 64-byte ring elements directly from the input slice.
        while pixels.len() >= D {
            let (blk, rest) = pixels.split_at(D);
            self.process_block(blk);
            pixels = rest;
        }

        // Buffer any trailing partial ring element (< D bytes).
        if !pixels.is_empty() {
            assert!(
                self.chunk_idx < self.r,
                "StreamSigner input exceeds capacity of m * r * D pixel values"
            );
            self.block_buf[..pixels.len()].copy_from_slice(pixels);
            self.block_len = pixels.len();
        }
    }

    /// Flush any buffered trailing partial block and partial chunk into `self.outer_acc`.
    fn flush_remaining(&mut self) {
        if self.block_len > 0 {
            self.block_buf[self.block_len..D].fill(0);
            let full = self.block_buf;
            self.block_len = 0;
            self.process_block(&full);
        }
        if self.col_in_chunk > 0 {
            self.flush_chunk();
        }
    }

    /// Finalize the stream and return the non-ZK outer commitment `u` (length `kappa2`).
    ///
    /// Zero-pads any trailing partial 64-value ring element and partial chunk; any missing
    /// chunks beyond the absorbed data are implicitly all-zero chunks (whose inner commitments
    /// and base-256 digits are zero and add zero to `u`).
    pub fn finish(mut self) -> Vec<Rq> {
        self.flush_remaining();
        self.outer_acc.into_iter().map(Rq).collect()
    }

    /// Finalize the stream in zero-knowledge mode using caller-supplied outer blinding `r_cam`
    /// (`r_cam.len() == 32 * kappa2 + 5`, entries in `A_4 = {-2, -1, 0, 1}`), returning
    /// `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)`.
    ///
    /// Bit-identical to [`commit_frame_fast_zk_with_blinding`] for the same inputs.
    pub fn finish_zk_with_blinding(
        mut self,
        seed_b_blind: &[u8; 32],
        r_cam: &[[i16; D]],
    ) -> Vec<Rq> {
        let expected_cols = zk::cam_blind_cols(self.kappa2);
        assert_eq!(
            r_cam.len(),
            expected_cols,
            "camera blinding length {} does not match 32 * kappa2 + 5 ({expected_cols})",
            r_cam.len()
        );
        self.flush_remaining();
        let key_b_blind = Aes128Key::from_seed_256(seed_b_blind);
        accumulate_blinding_into_outer(&key_b_blind, self.kappa2, r_cam, &mut self.outer_acc);
        self.outer_acc.into_iter().map(Rq).collect()
    }

    /// Finalize the stream in zero-knowledge mode from a deterministic 64-byte `cam_blind_seed`,
    /// expanding `r_cam` via [`crate::zk::sample_cam_blinding`] and zeroizing `r_cam` after
    /// accumulation.
    ///
    /// Bit-identical to [`commit_frame_fast_zk_with_seed`] for the same inputs.
    pub fn finish_zk_with_seed(
        self,
        seed_b_blind: &[u8; 32],
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    ) -> Vec<Rq> {
        let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, zk::cam_blind_cols(self.kappa2));
        let u_v = self.finish_zk_with_blinding(seed_b_blind, &r_cam);
        zk::zeroize_i16_polys(&mut r_cam);
        u_v
    }

    /// Finalize the non-ZK streaming commitment, construct the canonical [`CameraSignedMsg`], and
    /// sign it with ML-DSA-65 under [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Panics if `camera.zk` is `true` (use [`Self::finish_and_sign_zk`] instead).
    pub fn finish_and_sign(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        sk: &crate::mldsa::SecretKey,
    ) -> (crate::profile::CameraSignedMsg, crate::mldsa::Signature) {
        assert!(
            !camera.zk,
            "StreamSigner::finish_and_sign requires a non-ZK CameraProfile; use finish_and_sign_zk"
        );
        let u_v = self.finish();
        let msg = crate::profile::CameraSignedMsg::from_camera_profile(
            camera, width, height, channels, u_v,
        );
        let sig = msg.sign(sk);
        (msg, sig)
    }

    /// Finalize the ZK streaming commitment from a deterministic 64-byte `cam_blind_seed`,
    /// construct the canonical [`CameraSignedMsg`], and sign it with ML-DSA-65 under
    /// [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Panics if `camera.zk` is `false` or `camera.seed_b_blind` is missing.
    pub fn finish_and_sign_zk_with_seed(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
        sk: &crate::mldsa::SecretKey,
    ) -> (crate::profile::CameraSignedMsg, crate::mldsa::Signature) {
        assert!(
            camera.zk,
            "StreamSigner::finish_and_sign_zk_with_seed requires a ZK CameraProfile (zk = true)"
        );
        assert_eq!(self.kappa, camera.params.kappa, "signer kappa does not match camera profile");
        assert_eq!(self.kappa2, camera.params.kappa2, "signer kappa2 does not match camera profile");
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let u_v = self.finish_zk_with_seed(seed_b_blind, cam_blind_seed);
        let msg = crate::profile::CameraSignedMsg::from_camera_profile(
            camera, width, height, channels, u_v,
        );
        let sig = msg.sign(sk);
        (msg, sig)
    }

    /// Finalize the ZK streaming commitment using a fresh 64-byte OS-random `cam_blind_seed`,
    /// construct the canonical [`CameraSignedMsg`], and sign it with ML-DSA-65 under
    /// [`crate::mldsa::CAMERA_SIG_CTX`].
    ///
    /// Returns `(msg, sig, cam_blind_seed)`. The camera keeps `cam_blind_seed` secret from
    /// verifiers and transfers it privately to the editor alongside the captured frame.
    pub fn finish_and_sign_zk(
        self,
        camera: &CameraProfile,
        width: usize,
        height: usize,
        channels: usize,
        sk: &crate::mldsa::SecretKey,
    ) -> (
        crate::profile::CameraSignedMsg,
        crate::mldsa::Signature,
        [u8; zk::SECRET_SEED_BYTES],
    ) {
        let mut cam_blind_seed = [0u8; zk::SECRET_SEED_BYTES];
        zk::os_random_bytes(&mut cam_blind_seed);
        let (msg, sig) = self.finish_and_sign_zk_with_seed(
            camera,
            width,
            height,
            channels,
            &cam_blind_seed,
            sk,
        );
        (msg, sig, cam_blind_seed)
    }
}

/// Multi-threaded two-level commitment `u` for benchmarking a multi-core capture pipeline.
///
/// A camera would normally use the single-threaded streaming interface `StreamSigner`; this
/// variant splits active chunks across `threads` worker threads (each with `O((kappa + kappa2)*D)`
/// local accumulators) and sums their outer commitments, producing a result bit-identical to
/// `StreamSigner` and to `greyhound::commit(params, f).0` on the zero-padded witness.
pub fn commit_two_level_parallel(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
) -> Vec<Rq> {
    let chunk_bytes = params.m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes
        .checked_mul(params.r)
        .expect("image byte capacity overflow");
    assert!(
        pixels.len() <= max_bytes,
        "pixel count {} exceeds m * r * D ({max_bytes})",
        pixels.len()
    );
    if pixels.is_empty() || params.m == 0 || params.r == 0 {
        return vec![Rq::zero(); params.kappa2];
    }

    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    if workers == 1 {
        let mut s = StreamSigner::new(params);
        s.absorb(pixels);
        return s.finish();
    }

    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let chunks_per_worker = active_chunks.div_ceil(workers);
    let mut total_outer = vec![[F::ZERO; D]; params.kappa2];
    #[cfg(test)]
    let trace = trace_counter::current();

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            let lo = w * chunks_per_worker;
            let hi = ((w + 1) * chunks_per_worker).min(active_chunks);
            if lo >= hi {
                break;
            }
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let mut local_inner = vec![[F::ZERO; D]; params.kappa];
                let mut local_outer = vec![[F::ZERO; D]; params.kappa2];
                for chunk_idx in lo..hi {
                    local_inner.fill([F::ZERO; D]);
                    let start = chunk_idx * chunk_bytes;
                    let end = ((chunk_idx + 1) * chunk_bytes).min(pixels.len());
                    let chunk_px = &pixels[start..end];
                    let full_blocks = chunk_px.len() / D;
                    for col in 0..full_blocks {
                        accumulate_inner_block(
                            &key_a,
                            params.kappa,
                            col,
                            &chunk_px[col * D..(col + 1) * D],
                            &mut local_inner,
                        );
                    }
                    let rem = chunk_px.len() % D;
                    if rem > 0 {
                        let mut tail = [0u8; D];
                        tail[..rem].copy_from_slice(&chunk_px[full_blocks * D..]);
                        accumulate_inner_block(
                            &key_a,
                            params.kappa,
                            full_blocks,
                            &tail,
                            &mut local_inner,
                        );
                    }
                    fold_inner_into_outer(
                        &key_b,
                        params.kappa,
                        params.kappa2,
                        chunk_idx,
                        &local_inner,
                        &mut local_outer,
                    );
                }
                local_outer
            }));
        }
        for h in handles {
            let part = h.join().unwrap();
            add_acc(&mut total_outer, &part);
        }
    });

    total_outer.into_iter().map(Rq).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad_pixels_to_witness(pixels: &[u8], m: usize, r: usize) -> Vec<[u8; D]> {
        let mut f = vec![[0u8; D]; m * r];
        for (idx, &b) in pixels.iter().enumerate() {
            f[idx / D][idx % D] = b;
        }
        f
    }

    fn make_pixels(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            })
            .collect()
    }

    fn make_gh_params(kappa: usize, kappa2: usize, m: usize, r: usize) -> greyhound::Params {
        let (beta_sq, linf_cap) = greyhound::Params::honest_bounds(m, r);
        greyhound::Params {
            kappa,
            kappa2,
            m,
            r,
            seed_a: 0xA0_517E_0001,
            seed_b: 0xB0_517E_0002,
            beta_sq,
            linf_cap,
        }
    }

    #[test]
    fn stream_signer_matches_greyhound_commit_across_sizes_and_splits() {
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            // (kappa, kappa2, m, r, pixel_len)
            (4, 3, 7, 5, 0),            // empty input (all missing chunks)
            (4, 3, 7, 5, 1),            // single byte (< D)
            (4, 3, 7, 5, 37),           // partial single ring element
            (4, 3, 7, 5, 64),           // exact 1 ring element, partial chunk
            (4, 3, 7, 5, 131),          // non-multiple of D, partial first chunk
            (4, 3, 7, 5, 447),          // 1 byte short of chunk 0 boundary (7*64 = 448)
            (4, 3, 7, 5, 448),          // exact chunk 0 boundary, 4 missing chunks
            (4, 3, 7, 5, 449),          // 1 byte into chunk 1
            (4, 3, 7, 5, 896),          // exact 2 chunks of 5
            (4, 3, 7, 5, 1000),         // mid-block inside chunk 2 of 5
            (4, 3, 7, 5, 2239),         // 1 byte short of full capacity (7*5*64 = 2240)
            (4, 3, 7, 5, 2240),         // exact full capacity
            (3, 2, 1, 1, 17),           // minimal m=1, r=1 partial
            (3, 2, 1, 1, 64),           // minimal m=1, r=1 exact
            (5, 4, 13, 6, 3721),        // non-power-of-two geometry and unaligned length
        ];

        let mut split_rng = 0xDEAD_BEEF_1234_5678u64;
        for &(kappa, kappa2, m, r, len) in cases {
            let params = make_gh_params(kappa, kappa2, m, r);
            let pixels = make_pixels(len, 0xCAFE ^ (len as u64));
            let f = pad_pixels_to_witness(&pixels, m, r);
            let (expected_u, _) = greyhound::commit(&params, &f);

            // One-shot absorb
            let mut s_one = StreamSigner::new(&params);
            s_one.absorb(&pixels);
            let u_one = s_one.finish();
            assert!(
                u_one == expected_u,
                "one-shot mismatch for (k={kappa}, k2={kappa2}, m={m}, r={r}, len={len})"
            );

            // Random-boundary absorb splits (including empty slices and cross-boundary slices)
            for trial in 0..4 {
                let mut s_split = StreamSigner::new(&params);
                let mut pos = 0usize;
                while pos < pixels.len() {
                    split_rng = split_rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let max_step = match trial {
                        0 => 1,   // byte-by-byte
                        1 => 19,  // small unaligned pieces
                        2 => 150, // spans multiple blocks
                        _ => 600, // spans chunk boundaries
                    };
                    let step = ((split_rng >> 32) as usize) % (max_step + 1);
                    let end = (pos + step).min(pixels.len());
                    s_split.absorb(&pixels[pos..end]);
                    pos = end;
                }
                s_split.absorb(&[]); // trailing empty slice must be a no-op
                let u_split = s_split.finish();
                assert!(
                    u_split == expected_u,
                    "split trial={trial} mismatch for (m={m}, r={r}, len={len})"
                );
            }
        }
    }

    #[test]
    fn stream_signer_working_memory_under_32kib_and_size_independent() {
        let small = make_gh_params(15, 5, 16, 8);
        let large_30mp = make_gh_params(15, 5, 8192, 172);
        let wm_small = StreamSigner::working_memory_bytes(&small);
        let wm_large = StreamSigner::working_memory_bytes(&large_30mp);
        assert_eq!(wm_small, wm_large, "working memory must not depend on image size");
        assert!(
            wm_large < 32 * 1024,
            "StreamSigner working memory {wm_large} B must be below 32 KiB"
        );
        // Must cover at least the accumulators, block buffer, and both AES round-key schedules.
        let min_expected = (15 + 5) * std::mem::size_of::<[F; D]>()
            + D
            + 2 * std::mem::size_of::<Aes128Key>();
        assert!(wm_large >= min_expected);
    }

    #[test]
    fn commit_two_level_parallel_matches_stream_and_greyhound() {
        let params = make_gh_params(5, 4, 11, 9);
        for &len in &[0usize, 1, 63, 64, 703, 704, 705, 2500, 11 * 9 * D - 1, 11 * 9 * D] {
            let pixels = make_pixels(len, 0x7777 ^ (len as u64));
            let f = pad_pixels_to_witness(&pixels, params.m, params.r);
            let (expected_u, _) = greyhound::commit(&params, &f);

            let mut s = StreamSigner::new(&params);
            s.absorb(&pixels);
            assert!(s.finish() == expected_u, "stream mismatch len={len}");

            for th in [1usize, 2, 3, 5, 16] {
                let u_par = commit_two_level_parallel(&pixels, &params, th);
                assert!(u_par == expected_u, "parallel mismatch len={len}, threads={th}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "exceeds capacity")]
    fn stream_signer_rejects_excess_pixels() {
        let params = make_gh_params(3, 2, 2, 2);
        let pixels = vec![1u8; 2 * 2 * D + 1];
        let mut s = StreamSigner::new(&params);
        s.absorb(&pixels);
    }
}

/// Extract the 8 unsigned base-256 digit byte planes of a 64-coefficient ring element `tj`.
#[inline]
fn extract_u64_digits_64(tj: &[F; D], digits: &mut [[u8; D]; DIGITS_PER_COEFF]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on AArch64; `raw` is 64 bytes and every `digits[d]` is `D = 64` bytes.
        unsafe {
            for g in 0..(D / 8) {
                let off = g * 8;
                let raw: [u64; 8] = [
                    tj[off].0,
                    tj[off + 1].0,
                    tj[off + 2].0,
                    tj[off + 3].0,
                    tj[off + 4].0,
                    tj[off + 5].0,
                    tj[off + 6].0,
                    tj[off + 7].0,
                ];
                let q = vld4q_u8(raw.as_ptr() as *const u8);
                vst1_u8(digits[0].as_mut_ptr().add(off), vget_low_u8(vuzp1q_u8(q.0, q.0)));
                vst1_u8(digits[4].as_mut_ptr().add(off), vget_low_u8(vuzp2q_u8(q.0, q.0)));
                vst1_u8(digits[1].as_mut_ptr().add(off), vget_low_u8(vuzp1q_u8(q.1, q.1)));
                vst1_u8(digits[5].as_mut_ptr().add(off), vget_low_u8(vuzp2q_u8(q.1, q.1)));
                vst1_u8(digits[2].as_mut_ptr().add(off), vget_low_u8(vuzp1q_u8(q.2, q.2)));
                vst1_u8(digits[6].as_mut_ptr().add(off), vget_low_u8(vuzp2q_u8(q.2, q.2)));
                vst1_u8(digits[3].as_mut_ptr().add(off), vget_low_u8(vuzp1q_u8(q.3, q.3)));
                vst1_u8(digits[7].as_mut_ptr().add(off), vget_low_u8(vuzp2q_u8(q.3, q.3)));
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        for k in 0..D {
            let bytes = tj[k].0.to_le_bytes();
            for d in 0..DIGITS_PER_COEFF {
                digits[d][k] = bytes[d];
            }
        }
    }
}

/// Fold a completed chunk's inner commitment `inner_acc` into `outer_acc` using the 2-prime
/// 28-bit complete CRT-NTT kernel (batches all 8 base-256 digits per inner row via 4-block NEON NTT).
///
/// Executes unconditionally without zero-digit skips so both MAC counts and flush intervals
/// depend only on public dimensions.
fn fold_inner_into_outer_crt2(
    key_b: &Aes128Key,
    kappa: usize,
    kappa2: usize,
    chunk_idx: usize,
    inner_acc: &[[F; D]],
    b_blk: &mut crate::mac16::crt2::Crt2BlockA,
    z_buf: &mut crate::mac16::crt2::Crt2Z,
    outer_acc: &mut crate::mac16::crt2::Crt2Acc,
    outer_dst: &mut [[F; D]],
    since_flush: &mut usize,
) {
    use crate::mac16::crt2::{forward_4x_u8_into_crt2, mac_block_crt2_acc, CRT2_FLUSH_COLS};
    let mut digits = [[0u8; D]; DIGITS_PER_COEFF];
    for (j, tj) in inner_acc.iter().enumerate() {
        let col_base = (chunk_idx * kappa + j) * DIGITS_PER_COEFF;
        extract_u64_digits_64(tj, &mut digits);
        forward_4x_u8_into_crt2(&digits[0], &digits[1], &digits[2], &digits[3], z_buf, 0);
        forward_4x_u8_into_crt2(&digits[4], &digits[5], &digits[6], &digits[7], z_buf, 4);
        for row in 0..kappa2 {
            for pair in 0..4 {
                let d0 = pair * 2;
                let b0 = key_b.expand_ring_elt(row, col_base + d0);
                let b1 = key_b.expand_ring_elt(row, col_base + d0 + 1);
                b_blk.set_2cols(row, d0, &b0, &b1);
            }
        }
        mac_block_crt2_acc(b_blk, z_buf, DIGITS_PER_COEFF, outer_acc);
        record_outer_macs(DIGITS_PER_COEFF * kappa2);
        *since_flush += DIGITS_PER_COEFF;
        if *since_flush >= CRT2_FLUSH_COLS {
            outer_acc.flush_into(outer_dst);
            record_outer_flush();
            *since_flush = 0;
        }
    }
}

/// Fold the statistically hiding outer blinding term `B_{v,blind} * r_cam (mod q)` into
/// `outer_dst` using the unconditional 2-prime CRT-NTT kernel.
///
/// Produces a result bit-identical to [`accumulate_blinding_into_outer`].
fn fold_blinding_into_outer_crt2(
    key_b_blind: &Aes128Key,
    kappa2: usize,
    r_cam: &[[i16; D]],
    outer_dst: &mut [[F; D]],
) {
    use crate::mac16::crt2::{
        forward_i16_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2BlockA, Crt2Z, CRT2_FLUSH_COLS,
    };
    debug_assert_eq!(outer_dst.len(), kappa2);
    validate_a4_blinding_ct(r_cam);
    if r_cam.is_empty() {
        return;
    }
    let mut b_blk = Crt2BlockA::new(kappa2, BLIND_COL_BLOCK);
    let mut z_buf = Crt2Z::new(BLIND_COL_BLOCK);
    let mut acc_i64 = Crt2Acc::new(kappa2);
    let mut since_flush = 0usize;

    let mut c0 = 0usize;
    while c0 < r_cam.len() {
        let c1 = (c0 + BLIND_COL_BLOCK).min(r_cam.len());
        let n_cols = c1 - c0;
        for j in 0..n_cols {
            forward_i16_into_crt2(&r_cam[c0 + j], &mut z_buf, j);
        }
        for row in 0..kappa2 {
            let mut j = 0usize;
            while j + 2 <= n_cols {
                let b0 = key_b_blind.expand_ring_elt(row, c0 + j);
                let b1 = key_b_blind.expand_ring_elt(row, c0 + j + 1);
                b_blk.set_2cols(row, j, &b0, &b1);
                j += 2;
            }
            if j < n_cols {
                let b0 = key_b_blind.expand_ring_elt(row, c0 + j);
                b_blk.set(row, j, &b0);
            }
        }
        mac_block_crt2_acc(&b_blk, &z_buf, n_cols, &mut acc_i64);
        record_blind_macs(n_cols * kappa2);
        since_flush += n_cols;
        if since_flush >= CRT2_FLUSH_COLS {
            acc_i64.flush_into(outer_dst);
            since_flush = 0;
        }
        c0 = c1;
    }
    if since_flush > 0 {
        acc_i64.flush_into(outer_dst);
    }
}

/// Number of matrix columns whose 2-prime CRT-NTT entries are held at once by the untiled
/// `commit_frame_fast` path (`64 * 12 * 1024 B = 768 KB` shared across workers).
const COL_BLOCK: usize = 64;

/// Default column tile width for the static slot-major tiled camera path (`CRT2_FLUSH_COLS = 512`).
const DEFAULT_TILED_COLS: usize = crate::mac16::crt2::CRT2_FLUSH_COLS;

/// Default column tile width for the balanced tiled camera path (`STELE_CAM_BAL_A35=1`):
/// `64` columns keep `SharedCrt2BlockA` at `768 KiB` (`192` pages, fitting in Cortex-A35's
/// 512-entry L2 TLB and avoiding the 48 KiB-stride write amplification seen at `512` columns).
const DEFAULT_BAL_TILED_COLS: usize = 64;

/// Default per-worker chunk group size `Tc` for the slot-major tiled camera path.
///
/// With `Tc = 24` and `CRT2_TILED_SUB_COLS = 64`, one slot strip uses `16.5 KiB` per core in L1D
/// (`6 KiB` `A` strip + `4.5 KiB` `acc` + `6 KiB` `z`).
const DEFAULT_TILED_CHUNKS: usize = 24;

/// Default per-worker chunk group size `Tc` for the slabbed L1D-resident camera MAC path
/// (`STELE_CAM_L1MAC_A35=1`).
///
/// Covers all `34..35` chunks/worker at 12 MP (`4` threads) in a single pass over `A_0`, and
/// splits 30 MP (`86` chunks/worker) into two passes (`48 + 38`) while keeping peak RAM near
/// `155 MiB`. Inside each `32`-column slab slot, active L1D state is `~14 KiB` (`3 KiB` `A`
/// + `6.6 KiB` `acc` + `4.4 KiB` `z` at 12 MP).
const DEFAULT_L1MAC_CHUNKS: usize = 48;

/// Staging pixel-NTT batch width (`32 * 512 B = 16 KiB`, fits in a 32 KiB L1D cache) used before
/// copying contiguous cache-line runs into `Crt2ZGroup` or `Crt2ZSlabs`.
const TILED_Z_TMP_COLS: usize = 32;

/// Execution path selection for `commit_frame_fast_acc_with_mode`.
#[derive(Clone, Copy, Debug)]
enum CommitFrameMode {
    Untiled,
    Tiled {
        tile_cols: usize,
        tile_chunks: usize,
        balanced: bool,
    },
    TiledL1 {
        tile_cols: usize,
        tile_chunks: usize,
        balanced: bool,
        zcopy: crate::mac16::crt2::ZCopyA35Mode,
        mpf: crate::mac16::crt2::MpfA35Mode,
    },
}

/// Whether the slot-major tiled camera commitment path is active.
///
/// Defaults to ON on in-order Arm cores (`in_order_arm_core()` via Linux sysfs MIDR) and OFF
/// elsewhere. `STELE_CAM_TILED=0` forces the untiled path and `STELE_CAM_TILED=1` forces the
/// tiled path on any target. Read once per process.
#[inline]
fn cam_tiled_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STELE_CAM_TILED").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => crate::mac16::crt2::in_order_arm_core(),
    })
}

/// Whether the slabbed L1D-resident single-pass MAC path (`STELE_CAM_L1MAC_A35=0|1`) is active
/// inside the tiled camera path.
///
/// Defaults to ON on in-order Arm cores (`in_order_arm_core()`) and OFF elsewhere.
/// `STELE_CAM_L1MAC_A35=0` restores the previous `Crt2BlockA`/`Crt2ZGroup` tiled path. Read once.
#[inline]
fn cam_l1mac_a35_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STELE_CAM_L1MAC_A35").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => crate::mac16::crt2::in_order_arm_core(),
    })
}

/// Whether the double-buffered, dynamically balanced schedule (`STELE_CAM_BAL_A35=0|1`)
/// is active inside the tiled camera path.
///
/// Defaults to ON on in-order Arm cores and OFF elsewhere; `STELE_CAM_BAL_A35=0` restores
/// static column expansion, 2 barriers per block, and static outer fold. Read once per process.
#[inline]
fn cam_bal_a35_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("STELE_CAM_BAL_A35").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => crate::mac16::crt2::in_order_arm_core(),
    })
}

/// Column tile width `Kb` for the tiled camera path (`STELE_CAM_TILE_COLS`, read once, clamped
/// to `1..=CRT2_FLUSH_COLS`, defaulting to `512` for the L1-slabbed or static tiled path and
/// `64` for the legacy balanced path when `STELE_CAM_L1MAC_A35=0`).
#[inline]
fn cam_tile_cols() -> usize {
    static COLS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COLS.get_or_init(|| {
        let default_cols = if !cam_l1mac_a35_enabled() && cam_bal_a35_enabled() {
            DEFAULT_BAL_TILED_COLS
        } else {
            DEFAULT_TILED_COLS
        };
        std::env::var("STELE_CAM_TILE_COLS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(crate::mac16::crt2::CRT2_FLUSH_COLS))
            .unwrap_or(default_cols)
    })
}

/// Per-worker chunk group size `Tc` for the tiled camera path (`STELE_CAM_TILE_CHUNKS`, read
/// once, clamped to `>= 1`, default `DEFAULT_L1MAC_CHUNKS` when `STELE_CAM_L1MAC_A35=1` else
/// `DEFAULT_TILED_CHUNKS`).
#[inline]
fn cam_tile_chunks() -> usize {
    static CHUNKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNKS.get_or_init(|| {
        let default_chunks = if cam_l1mac_a35_enabled() {
            DEFAULT_L1MAC_CHUNKS
        } else {
            DEFAULT_TILED_CHUNKS
        };
        std::env::var("STELE_CAM_TILE_CHUNKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(default_chunks)
    })
}

/// Whether camera-path phase profiling is enabled (`STELE_CAM_PROF=1`, read once per process).
#[inline]
pub fn cam_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STELE_CAM_PROF").ok().as_deref() == Some("1"))
}

/// Per-worker accumulated phase durations (nanoseconds from `CLOCK_MONOTONIC` via `Instant`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CamProfStats {
    pub expand_ns: u64,
    pub ztrans_ns: u64,
    pub mac_ns: u64,
    pub flush_ns: u64,
    pub barrier_ns: u64,
    pub outer_ns: u64,
    pub total_ns: u64,
}

impl CamProfStats {
    fn accumulate_max(&mut self, other: &Self) {
        self.expand_ns = self.expand_ns.max(other.expand_ns);
        self.ztrans_ns = self.ztrans_ns.max(other.ztrans_ns);
        self.mac_ns = self.mac_ns.max(other.mac_ns);
        self.flush_ns = self.flush_ns.max(other.flush_ns);
        self.barrier_ns = self.barrier_ns.max(other.barrier_ns);
        self.outer_ns = self.outer_ns.max(other.outer_ns);
        self.total_ns = self.total_ns.max(other.total_ns);
    }

    fn accumulate_sum(&mut self, other: &Self) {
        self.expand_ns = self.expand_ns.saturating_add(other.expand_ns);
        self.ztrans_ns = self.ztrans_ns.saturating_add(other.ztrans_ns);
        self.mac_ns = self.mac_ns.saturating_add(other.mac_ns);
        self.flush_ns = self.flush_ns.saturating_add(other.flush_ns);
        self.barrier_ns = self.barrier_ns.saturating_add(other.barrier_ns);
        self.outer_ns = self.outer_ns.saturating_add(other.outer_ns);
        self.total_ns = self.total_ns.saturating_add(other.total_ns);
    }
}

/// Aggregated camera-path phase timings across all workers for one `commit_frame_fast_acc` call.
#[derive(Clone, Copy, Debug, Default)]
pub struct CamProfReport {
    pub max: CamProfStats,
    pub sum: CamProfStats,
    pub wall_ns: u64,
    pub workers: usize,
}

impl CamProfReport {
    /// Format the single-line phase profile summary in seconds (`max/sum` over workers;
    /// `wall/sum` for `total`).
    pub fn format_line(&self, stage: &str, threads: usize) -> String {
        let s = |ns: u64| (ns as f64) * 1e-9;
        format!(
            "CAM_PROF expand={:.4}/{:.4} ztrans={:.4}/{:.4} mac={:.4}/{:.4} flush={:.4}/{:.4} barrier={:.4}/{:.4} outer={:.4}/{:.4} total={:.4}/{:.4} (max/sum s; total=wall/sum stage={stage} th={threads})",
            s(self.max.expand_ns),
            s(self.sum.expand_ns),
            s(self.max.ztrans_ns),
            s(self.sum.ztrans_ns),
            s(self.max.mac_ns),
            s(self.sum.mac_ns),
            s(self.max.flush_ns),
            s(self.sum.flush_ns),
            s(self.max.barrier_ns),
            s(self.sum.barrier_ns),
            s(self.max.outer_ns),
            s(self.sum.outer_ns),
            s(self.wall_ns),
            s(self.sum.total_ns),
        )
    }
}

static LAST_CAM_PROF: std::sync::Mutex<Option<CamProfReport>> = std::sync::Mutex::new(None);

fn record_cam_prof(report: CamProfReport) {
    if let Ok(mut guard) = LAST_CAM_PROF.lock() {
        *guard = Some(report);
    }
}

/// Take the most recent camera phase profile report (populated only when `STELE_CAM_PROF=1`).
pub fn take_last_cam_prof() -> Option<CamProfReport> {
    LAST_CAM_PROF.lock().ok().and_then(|mut g| g.take())
}

/// Resolve the runtime camera commitment mode from MIDR detection and env overrides.
#[inline]
fn default_commit_frame_mode() -> CommitFrameMode {
    if !cam_tiled_enabled() {
        CommitFrameMode::Untiled
    } else if cam_l1mac_a35_enabled() {
        CommitFrameMode::TiledL1 {
            tile_cols: cam_tile_cols(),
            tile_chunks: cam_tile_chunks(),
            balanced: cam_bal_a35_enabled(),
            zcopy: crate::mac16::crt2::cam_zcopy_a35_mode(),
            mpf: crate::mac16::crt2::cam_mpf_a35_mode(),
        }
    } else {
        CommitFrameMode::Tiled {
            tile_cols: cam_tile_cols(),
            tile_chunks: cam_tile_chunks(),
            balanced: cam_bal_a35_enabled(),
        }
    }
}

/// Core frame-resident two-level pixel accumulation returning `B_v * Dig_u8(A_0 * f)`.
fn commit_frame_fast_acc(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
) -> Vec<[F; D]> {
    commit_frame_fast_acc_with_mode(pixels, params, threads, default_commit_frame_mode())
}

/// Core frame-resident two-level pixel accumulation with explicit path/tile selection.
fn commit_frame_fast_acc_with_mode(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
    mode: CommitFrameMode,
) -> Vec<[F; D]> {
    match mode {
        CommitFrameMode::Untiled => commit_frame_fast_acc_untiled(pixels, params, threads),
        CommitFrameMode::Tiled {
            tile_cols,
            tile_chunks,
            balanced: false,
        } => commit_frame_fast_acc_tiled(pixels, params, threads, tile_cols, tile_chunks),
        CommitFrameMode::Tiled {
            tile_cols,
            tile_chunks,
            balanced: true,
        } => commit_frame_fast_acc_tiled_balanced(pixels, params, threads, tile_cols, tile_chunks),
        CommitFrameMode::TiledL1 {
            tile_cols,
            tile_chunks,
            balanced,
            zcopy,
            mpf,
        } => commit_frame_fast_acc_tiled_l1(
            pixels,
            params,
            threads,
            tile_cols,
            tile_chunks,
            balanced,
            zcopy,
            mpf,
        ),
    }
}

/// Untiled frame-resident two-level pixel accumulation (chunk-major MAC over `COL_BLOCK = 64`).
fn commit_frame_fast_acc_untiled(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
) -> Vec<[F; D]> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_block_crt2_acc, Crt2Acc, Crt2Z,
        SharedCrt2BlockA, CRT2_FLUSH_COLS,
    };
    use std::sync::Barrier;
    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    let chunk_bytes = m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes.checked_mul(r).expect("image byte capacity overflow");
    assert!(pixels.len() <= max_bytes, "pixel count {} exceeds m * r * D ({max_bytes})", pixels.len());
    if pixels.is_empty() || m == 0 || r == 0 {
        return vec![[F::ZERO; D]; kappa2];
    }
    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    let prof = cam_prof_enabled();
    let call_start = prof.then(std::time::Instant::now);
    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let shared_a = SharedCrt2BlockA::new(kappa, COL_BLOCK);
    let barrier = Barrier::new(workers);
    #[cfg(test)]
    let trace = trace_counter::current();

    let px_slice = |idx: usize| -> &[u8] {
        let start = idx * D;
        if start < pixels.len() {
            &pixels[start..(start + D).min(pixels.len())]
        } else {
            &[]
        }
    };

    let mut total = vec![[F::ZERO; D]; kappa2];
    let mut prof_max = CamProfStats::default();
    let mut prof_sum = CamProfStats::default();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            // Even partition so every worker in 0..workers participates in every barrier.
            let lo = w * active_chunks / workers;
            let hi = (w + 1) * active_chunks / workers;
            let (key_a, key_b, shared_a, barrier, px_slice) =
                (&key_a, &key_b, &shared_a, &barrier, &px_slice);
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let w_start = prof.then(std::time::Instant::now);
                let mut w_prof = CamProfStats::default();
                let n_chunks = hi - lo;
                let mut acc = vec![[F::ZERO; D]; n_chunks * kappa];
                let mut acc_i64 = vec![Crt2Acc::new(kappa); n_chunks];
                let mut z_buf = Crt2Z::new(COL_BLOCK);
                let mut c0 = 0;
                let mut since_flush = 0usize;
                while c0 < m {
                    let c1 = (c0 + COL_BLOCK).min(m);
                    let n_cols = c1 - c0;
                    // Workers expand disjoint columns of the shared CRT-NTT matrix block.
                    let t_exp = prof.then(std::time::Instant::now);
                    let col_lo = w * n_cols / workers;
                    let col_hi = (w + 1) * n_cols / workers;
                    let mut col_rel = col_lo;
                    while col_rel + 2 <= col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a0 = key_a.expand_ring_elt(row, col);
                            let a1 = key_a.expand_ring_elt(row, col + 1);
                            // SAFETY: `col_rel..col_rel+2` is disjoint across workers and
                            // separated from all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                        }
                        col_rel += 2;
                    }
                    while col_rel < col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a_rq = key_a.expand_ring_elt(row, col);
                            // SAFETY: `col_rel` is disjoint across workers and separated from
                            // all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                        }
                        col_rel += 1;
                    }
                    if let Some(t) = t_exp {
                        w_prof.expand_ns += t.elapsed().as_nanos() as u64;
                    }
                    if workers > 1 {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                    // SAFETY: All workers finished populating `shared_a` before the barrier.
                    let a_blk = unsafe { shared_a.as_ref_ro() };
                    let quads = n_cols / 4;
                    for ci in 0..n_chunks {
                        let base = (lo + ci) * m + c0;
                        let t_z = prof.then(std::time::Instant::now);
                        for q in 0..quads {
                            let j = q * 4;
                            forward_4x_u8_into_crt2(
                                px_slice(base + j),
                                px_slice(base + j + 1),
                                px_slice(base + j + 2),
                                px_slice(base + j + 3),
                                &mut z_buf,
                                j,
                            );
                        }
                        for j in (quads * 4)..n_cols {
                            forward_u8_into_crt2(px_slice(base + j), &mut z_buf, j);
                        }
                        if let Some(t) = t_z {
                            w_prof.ztrans_ns += t.elapsed().as_nanos() as u64;
                        }
                        let t_m = prof.then(std::time::Instant::now);
                        mac_block_crt2_acc(a_blk, &z_buf, n_cols, &mut acc_i64[ci]);
                        if let Some(t) = t_m {
                            w_prof.mac_ns += t.elapsed().as_nanos() as u64;
                        }
                        record_inner_macs(n_cols * kappa);
                    }
                    since_flush += n_cols;
                    if since_flush >= CRT2_FLUSH_COLS || c1 == m {
                        let t_fl = prof.then(std::time::Instant::now);
                        for ci in 0..n_chunks {
                            acc_i64[ci].flush_into(&mut acc[ci * kappa..(ci + 1) * kappa]);
                        }
                        if let Some(t) = t_fl {
                            w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                        }
                        since_flush = 0;
                    }
                    if workers > 1 && c1 < m {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                    c0 = c1;
                }
                let t_out = prof.then(std::time::Instant::now);
                let mut outer = vec![[F::ZERO; D]; kappa2];
                let mut outer_acc = Crt2Acc::new(kappa2);
                let mut b_blk = crate::mac16::crt2::Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
                let mut z_outer = Crt2Z::new(DIGITS_PER_COEFF);
                let mut outer_since_flush = 0usize;
                for ci in 0..n_chunks {
                    fold_inner_into_outer_crt2(
                        key_b,
                        kappa,
                        kappa2,
                        lo + ci,
                        &acc[ci * kappa..(ci + 1) * kappa],
                        &mut b_blk,
                        &mut z_outer,
                        &mut outer_acc,
                        &mut outer,
                        &mut outer_since_flush,
                    );
                }
                if outer_since_flush > 0 {
                    outer_acc.flush_into(&mut outer);
                    record_outer_flush();
                }
                if let Some(t) = t_out {
                    w_prof.outer_ns += t.elapsed().as_nanos() as u64;
                }
                if let Some(t) = w_start {
                    w_prof.total_ns = t.elapsed().as_nanos() as u64;
                }
                (outer, w_prof)
            }));
        }
        for h in handles {
            let (o, w_prof) = h.join().expect("signer worker panicked");
            if prof {
                prof_max.accumulate_max(&w_prof);
                prof_sum.accumulate_sum(&w_prof);
            }
            for (t, x) in total.iter_mut().zip(o.iter()) {
                for k in 0..D {
                    t[k] = t[k].add(x[k]);
                }
            }
        }
    });
    if let Some(t) = call_start {
        record_cam_prof(CamProfReport {
            max: prof_max,
            sum: prof_sum,
            wall_ns: t.elapsed().as_nanos() as u64,
            workers,
        });
    }
    total
}

/// Slot-major tiled frame-resident two-level pixel accumulation for small-L2 in-order cores.
///
/// Expands each column tile of `A_0` once into `SharedCrt2BlockA` across all workers, transforms
/// each worker's chunk groups of size `tile_chunks` into slot-major `Crt2ZGroup` buffers via an
/// L1D-resident staging `Crt2Z`, and runs `mac_group_crt2_acc` in `slot -> sub_strip -> chunk`
/// order so every `<= 6 KiB` strip of `A_0` stays resident in L1D across all chunks in the group.
/// Enforces the exact `CRT2_FLUSH_COLS` accumulation budget and constant-trace control flow.
fn commit_frame_fast_acc_tiled(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
    tile_cols: usize,
    tile_chunks: usize,
) -> Vec<[F; D]> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_group_crt2_acc, Crt2Acc, Crt2AccGroup,
        Crt2BlockA, Crt2Z, Crt2ZGroup, SharedCrt2BlockA, CRT2_FLUSH_COLS, CRT2_TILED_SUB_COLS,
    };
    use std::sync::Barrier;

    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    let chunk_bytes = m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes.checked_mul(r).expect("image byte capacity overflow");
    assert!(
        pixels.len() <= max_bytes,
        "pixel count {} exceeds m * r * D ({max_bytes})",
        pixels.len()
    );
    if pixels.is_empty() || m == 0 || r == 0 {
        return vec![[F::ZERO; D]; kappa2];
    }

    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    let prof = cam_prof_enabled();
    let call_start = prof.then(std::time::Instant::now);
    let kb = tile_cols.clamp(1, CRT2_FLUSH_COLS).min(m);
    let tc_cfg = tile_chunks.max(1);
    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let shared_a = SharedCrt2BlockA::new(kappa, kb);
    let barrier = Barrier::new(workers);
    // When each column tile spans a full flush window (`kb == CRT2_FLUSH_COLS`) or the entire
    // row (`m <= kb`), each chunk group flushes immediately into `acc`, bounding `Crt2AccGroup`
    // to `tc_max` chunks per worker instead of all `n_chunks`.
    let flush_every_block = kb == CRT2_FLUSH_COLS || m <= kb;
    #[cfg(test)]
    let trace = trace_counter::current();

    let px_slice = |idx: usize| -> &[u8] {
        let start = idx * D;
        if start < pixels.len() {
            &pixels[start..(start + D).min(pixels.len())]
        } else {
            &[]
        }
    };

    let mut total = vec![[F::ZERO; D]; kappa2];
    let mut prof_max = CamProfStats::default();
    let mut prof_sum = CamProfStats::default();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            // Even partition so every worker in `0..workers` participates in every barrier.
            let lo = w * active_chunks / workers;
            let hi = (w + 1) * active_chunks / workers;
            let (key_a, key_b, shared_a, barrier, px_slice) =
                (&key_a, &key_b, &shared_a, &barrier, &px_slice);
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let w_start = prof.then(std::time::Instant::now);
                let mut w_prof = CamProfStats::default();
                let n_chunks = hi - lo;
                let tc_max = tc_cfg.min(n_chunks);
                let mut acc = vec![[F::ZERO; D]; n_chunks * kappa];
                let mut acc_grp = Crt2AccGroup::new(
                    kappa,
                    if flush_every_block { tc_max } else { n_chunks },
                );
                let mut z_grp = Crt2ZGroup::new(tc_max, kb);
                let tmp_cols = kb.min(TILED_Z_TMP_COLS);
                let mut z_tmp = Crt2Z::new(tmp_cols);

                let mut c0 = 0usize;
                let mut since_flush = 0usize;
                while c0 < m {
                    // Cap the column step so at most `CRT2_FLUSH_COLS` columns accumulate
                    // between flushes for any `tile_cols` value.
                    let n_cols = (m - c0).min(kb).min(CRT2_FLUSH_COLS - since_flush);
                    let c1 = c0 + n_cols;

                    // Workers expand disjoint columns of the shared CRT-NTT matrix tile once.
                    let t_exp = prof.then(std::time::Instant::now);
                    let col_lo = w * n_cols / workers;
                    let col_hi = (w + 1) * n_cols / workers;
                    let mut col_rel = col_lo;
                    while col_rel + 2 <= col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a0 = key_a.expand_ring_elt(row, col);
                            let a1 = key_a.expand_ring_elt(row, col + 1);
                            // SAFETY: `col_rel..col_rel+2` is disjoint across workers and
                            // separated from all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                        }
                        col_rel += 2;
                    }
                    while col_rel < col_hi {
                        let col = c0 + col_rel;
                        for row in 0..kappa {
                            let a_rq = key_a.expand_ring_elt(row, col);
                            // SAFETY: `col_rel` is disjoint across workers and separated from
                            // all readers by the barriers below.
                            unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                        }
                        col_rel += 1;
                    }
                    if let Some(t) = t_exp {
                        w_prof.expand_ns += t.elapsed().as_nanos() as u64;
                    }
                    if workers > 1 {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                    // SAFETY: All workers finished populating `shared_a` before the barrier.
                    let a_blk = unsafe { shared_a.as_ref_ro() };

                    let n_subs = n_cols.div_ceil(CRT2_TILED_SUB_COLS);
                    let mut cg = 0usize;
                    while cg < n_chunks {
                        let tc = (n_chunks - cg).min(tc_max);

                        // Stage each chunk's pixel NTTs in L1D-hot `z_tmp` and copy contiguous
                        // runs into the slot-major `z_grp`.
                        let t_z = prof.then(std::time::Instant::now);
                        for ci in 0..tc {
                            let chunk_base = (lo + cg + ci) * m + c0;
                            for sub in 0..n_subs {
                                let k0 = sub * CRT2_TILED_SUB_COLS;
                                let n_sub = (n_cols - k0).min(CRT2_TILED_SUB_COLS);
                                let mut off = 0usize;
                                while off < n_sub {
                                    let run = (n_sub - off).min(tmp_cols);
                                    let base = chunk_base + k0 + off;
                                    let quads = run / 4;
                                    for q in 0..quads {
                                        let j = q * 4;
                                        forward_4x_u8_into_crt2(
                                            px_slice(base + j),
                                            px_slice(base + j + 1),
                                            px_slice(base + j + 2),
                                            px_slice(base + j + 3),
                                            &mut z_tmp,
                                            j,
                                        );
                                    }
                                    for j in (quads * 4)..run {
                                        forward_u8_into_crt2(px_slice(base + j), &mut z_tmp, j);
                                    }
                                    z_grp.copy_from_tmp(sub, ci, off, run, &z_tmp);
                                    off += run;
                                }
                            }
                        }
                        if let Some(t) = t_z {
                            w_prof.ztrans_ns += t.elapsed().as_nanos() as u64;
                        }

                        let acc_off = if flush_every_block { 0 } else { cg };
                        let t_m = prof.then(std::time::Instant::now);
                        mac_group_crt2_acc(a_blk, &z_grp, n_cols, &mut acc_grp, acc_off, tc);
                        if let Some(t) = t_m {
                            w_prof.mac_ns += t.elapsed().as_nanos() as u64;
                        }
                        record_inner_macs(tc * n_cols * kappa);

                        if flush_every_block {
                            let t_fl = prof.then(std::time::Instant::now);
                            for ci in 0..tc {
                                let chunk_local = cg + ci;
                                acc_grp.flush_chunk_into(
                                    ci,
                                    &mut acc[chunk_local * kappa..(chunk_local + 1) * kappa],
                                );
                            }
                            if let Some(t) = t_fl {
                                w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                        cg += tc;
                    }

                    since_flush += n_cols;
                    if flush_every_block {
                        since_flush = 0;
                    } else if since_flush >= CRT2_FLUSH_COLS || c1 == m {
                        let t_fl = prof.then(std::time::Instant::now);
                        for ci in 0..n_chunks {
                            acc_grp.flush_chunk_into(ci, &mut acc[ci * kappa..(ci + 1) * kappa]);
                        }
                        if let Some(t) = t_fl {
                            w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                        }
                        since_flush = 0;
                    }
                    if workers > 1 && c1 < m {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                    c0 = c1;
                }

                let t_out = prof.then(std::time::Instant::now);
                let mut outer = vec![[F::ZERO; D]; kappa2];
                let mut outer_acc = Crt2Acc::new(kappa2);
                let mut b_blk = Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
                let mut z_outer = Crt2Z::new(DIGITS_PER_COEFF);
                let mut outer_since_flush = 0usize;
                for ci in 0..n_chunks {
                    fold_inner_into_outer_crt2(
                        key_b,
                        kappa,
                        kappa2,
                        lo + ci,
                        &acc[ci * kappa..(ci + 1) * kappa],
                        &mut b_blk,
                        &mut z_outer,
                        &mut outer_acc,
                        &mut outer,
                        &mut outer_since_flush,
                    );
                }
                if outer_since_flush > 0 {
                    outer_acc.flush_into(&mut outer);
                    record_outer_flush();
                }
                if let Some(t) = t_out {
                    w_prof.outer_ns += t.elapsed().as_nanos() as u64;
                }
                if let Some(t) = w_start {
                    w_prof.total_ns = t.elapsed().as_nanos() as u64;
                }
                (outer, w_prof)
            }));
        }
        for h in handles {
            let (o, w_prof) = h.join().expect("signer worker panicked");
            if prof {
                prof_max.accumulate_max(&w_prof);
                prof_sum.accumulate_sum(&w_prof);
            }
            for (t, x) in total.iter_mut().zip(o.iter()) {
                for k in 0..D {
                    t[k] = t[k].add(x[k]);
                }
            }
        }
    });
    if let Some(t) = call_start {
        record_cam_prof(CamProfReport {
            max: prof_max,
            sum: prof_sum,
            wall_ns: t.elapsed().as_nanos() as u64,
            workers,
        });
    }
    total
}

/// Per-group accumulator state owned exclusively by whichever worker claims group `g` in a
/// given column block (synchronized across consecutive blocks by the single per-block barrier).
struct SharedChunkGroup {
    inner: core::cell::UnsafeCell<ChunkGroupState>,
}

struct ChunkGroupState {
    acc_grp: crate::mac16::crt2::Crt2AccGroup,
    acc_f: Vec<[F; D]>,
}

// SAFETY: Within any block `b`, each group index `g` is claimed by at most one worker via atomic
// `fetch_add(1)`; consecutive blocks and the read-only outer fold are separated by thread barriers.
unsafe impl Sync for SharedChunkGroup {}

impl SharedChunkGroup {
    fn new(kappa: usize, tc: usize) -> Self {
        Self {
            inner: core::cell::UnsafeCell::new(ChunkGroupState {
                acc_grp: crate::mac16::crt2::Crt2AccGroup::new(kappa, tc),
                acc_f: vec![[F::ZERO; D]; tc * kappa],
            }),
        }
    }

    /// # Safety
    /// Caller must have exclusive claim to this group for the current block.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut_exclusive(&self) -> &mut ChunkGroupState {
        &mut *self.inner.get()
    }

    /// # Safety
    /// All inner-commitment flushes must have synchronized via barrier before reading.
    #[inline]
    unsafe fn acc_f_ro(&self) -> &[[F; D]] {
        &(*self.inner.get()).acc_f
    }
}

/// Double-buffered, dynamically load-balanced slot-major tiled frame commitment (`STELE_CAM_BAL_A35`).
///
/// Uses two alternating `SharedCrt2BlockA` buffers so each column block requires only a single
/// barrier (overlapping the tail of block `b`'s MAC with block `b + 1`'s `A_0` expansion),
/// dynamically claims 2-column `A_0` expansion pairs, dynamically claims fine-grained chunk
/// groups (`<= 8` chunks, multiple of 4 when `tile_chunks >= 4` for the 4x MAC kernel), and
/// dynamically claims deterministic outer-fold batches across all workers.
fn commit_frame_fast_acc_tiled_balanced(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
    tile_cols: usize,
    tile_chunks: usize,
) -> Vec<[F; D]> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_group_crt2_acc, Crt2Acc, Crt2BlockA,
        Crt2Z, Crt2ZGroup, SharedCrt2BlockA, CRT2_FLUSH_COLS, CRT2_TILED_SUB_COLS,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    let chunk_bytes = m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes.checked_mul(r).expect("image byte capacity overflow");
    assert!(
        pixels.len() <= max_bytes,
        "pixel count {} exceeds m * r * D ({max_bytes})",
        pixels.len()
    );
    if pixels.is_empty() || m == 0 || r == 0 {
        return vec![[F::ZERO; D]; kappa2];
    }

    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    let prof = cam_prof_enabled();
    let call_start = prof.then(std::time::Instant::now);
    let kb = tile_cols.clamp(1, CRT2_FLUSH_COLS).min(m);
    let tc_cfg = tile_chunks.max(1);
    // Keep dynamic chunk groups fine-grained (<= 8 chunks, aligned to 4 when >= 4) so all
    // workers finish each block within a few milliseconds while saturating the 4x MAC kernel.
    let grp_tc = if workers == 1 {
        tc_cfg.min(active_chunks)
    } else if tc_cfg >= 4 {
        (tc_cfg.min(8) & !3).max(4).min(active_chunks)
    } else {
        tc_cfg.min(active_chunks)
    };
    let n_groups = active_chunks.div_ceil(grp_tc);

    // Precompute deterministic column-tile schedule obeying the `CRT2_FLUSH_COLS` budget.
    let mut blocks: Vec<(usize, usize, bool)> = Vec::new();
    let mut c0 = 0usize;
    let mut since_flush = 0usize;
    while c0 < m {
        let n_cols = (m - c0).min(kb).min(CRT2_FLUSH_COLS - since_flush);
        let c1 = c0 + n_cols;
        since_flush += n_cols;
        let do_flush = since_flush >= CRT2_FLUSH_COLS || c1 == m;
        if do_flush {
            since_flush = 0;
        }
        blocks.push((c0, n_cols, do_flush));
        c0 = c1;
    }
    let n_blocks = blocks.len();

    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let shared_a_bufs = [
        SharedCrt2BlockA::new(kappa, kb),
        SharedCrt2BlockA::new(kappa, kb),
    ];
    let groups: Vec<SharedChunkGroup> = (0..n_groups)
        .map(|g| {
            let tc = (active_chunks - g * grp_tc).min(grp_tc);
            SharedChunkGroup::new(kappa, tc)
        })
        .collect();
    let col_cursors: Vec<AtomicUsize> = (0..n_blocks).map(|_| AtomicUsize::new(0)).collect();
    let grp_cursors: Vec<AtomicUsize> = (0..n_blocks).map(|_| AtomicUsize::new(0)).collect();

    // Deterministic outer-fold batches (each <= CRT2_FLUSH_COLS columns when possible) so
    // dynamic outer claiming keeps flush counts and trace identical across runs.
    let outer_batch_chunks = (CRT2_FLUSH_COLS / (kappa * DIGITS_PER_COEFF)).max(1);
    let n_outer_batches = active_chunks.div_ceil(outer_batch_chunks);
    let outer_cursor = AtomicUsize::new(0);

    let barrier = Barrier::new(workers);
    #[cfg(test)]
    let trace = trace_counter::current();

    let px_slice = |idx: usize| -> &[u8] {
        let start = idx * D;
        if start < pixels.len() {
            &pixels[start..(start + D).min(pixels.len())]
        } else {
            &[]
        }
    };

    let mut total = vec![[F::ZERO; D]; kappa2];
    let mut prof_max = CamProfStats::default();
    let mut prof_sum = CamProfStats::default();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _w in 0..workers {
            let (
                key_a,
                key_b,
                shared_a_bufs,
                groups,
                blocks,
                col_cursors,
                grp_cursors,
                outer_cursor,
                barrier,
                px_slice,
            ) = (
                &key_a,
                &key_b,
                &shared_a_bufs,
                &groups,
                &blocks,
                &col_cursors,
                &grp_cursors,
                &outer_cursor,
                &barrier,
                &px_slice,
            );
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let w_start = prof.then(std::time::Instant::now);
                let mut w_prof = CamProfStats::default();
                let mut z_grp = Crt2ZGroup::new(grp_tc, kb);
                let tmp_cols = kb.min(TILED_Z_TMP_COLS);
                let mut z_tmp = Crt2Z::new(tmp_cols);

                for (b, &(c0, n_cols, do_flush)) in blocks.iter().enumerate() {
                    let shared_a = &shared_a_bufs[b & 1];

                    // Step 1: dynamically claim disjoint column pairs to expand `A_0`.
                    // Happens-before: passing barrier `b - 1` guaranteed all readers of
                    // `shared_a_bufs[b & 1]` from block `b - 2` already completed.
                    let t_exp = prof.then(std::time::Instant::now);
                    loop {
                        let col_rel = col_cursors[b].fetch_add(2, Ordering::Relaxed);
                        if col_rel >= n_cols {
                            break;
                        }
                        let col = c0 + col_rel;
                        if col_rel + 2 <= n_cols {
                            for row in 0..kappa {
                                let a0 = key_a.expand_ring_elt(row, col);
                                let a1 = key_a.expand_ring_elt(row, col + 1);
                                // SAFETY: `fetch_add(2)` assigns disjoint `col_rel..col_rel+2`,
                                // and readers wait on the barrier below.
                                unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                            }
                        } else {
                            for row in 0..kappa {
                                let a_rq = key_a.expand_ring_elt(row, col);
                                // SAFETY: `col_rel` is unique across workers and readers wait below.
                                unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                            }
                        }
                    }
                    if let Some(t) = t_exp {
                        w_prof.expand_ns += t.elapsed().as_nanos() as u64;
                    }

                    // Single barrier per block: guarantees both `shared_a` is fully written and
                    // all workers finished accessing `groups` from block `b - 1`.
                    if workers > 1 {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                    // SAFETY: All workers completed populating `shared_a` before the barrier.
                    let a_blk = unsafe { shared_a.as_ref_ro() };

                    // Step 2: dynamically claim chunk groups for pixel NTT, slot-major MAC, and
                    // optional flush. No trailing barrier: early finishers move directly into
                    // expanding `shared_a_bufs[(b + 1) & 1]`.
                    let n_subs = n_cols.div_ceil(CRT2_TILED_SUB_COLS);
                    loop {
                        let g = grp_cursors[b].fetch_add(1, Ordering::Relaxed);
                        if g >= n_groups {
                            break;
                        }
                        let chunk_lo = g * grp_tc;
                        let tc = (active_chunks - chunk_lo).min(grp_tc);
                        // SAFETY: `g` is claimed uniquely in block `b`, and block `b - 1`
                        // completed before the barrier above.
                        let grp_state = unsafe { groups[g].get_mut_exclusive() };

                        let t_z = prof.then(std::time::Instant::now);
                        for ci in 0..tc {
                            let chunk_base = (chunk_lo + ci) * m + c0;
                            for sub in 0..n_subs {
                                let k0 = sub * CRT2_TILED_SUB_COLS;
                                let n_sub = (n_cols - k0).min(CRT2_TILED_SUB_COLS);
                                let mut off = 0usize;
                                while off < n_sub {
                                    let run = (n_sub - off).min(tmp_cols);
                                    let base = chunk_base + k0 + off;
                                    let quads = run / 4;
                                    for q in 0..quads {
                                        let j = q * 4;
                                        forward_4x_u8_into_crt2(
                                            px_slice(base + j),
                                            px_slice(base + j + 1),
                                            px_slice(base + j + 2),
                                            px_slice(base + j + 3),
                                            &mut z_tmp,
                                            j,
                                        );
                                    }
                                    for j in (quads * 4)..run {
                                        forward_u8_into_crt2(px_slice(base + j), &mut z_tmp, j);
                                    }
                                    z_grp.copy_from_tmp(sub, ci, off, run, &z_tmp);
                                    off += run;
                                }
                            }
                        }
                        if let Some(t) = t_z {
                            w_prof.ztrans_ns += t.elapsed().as_nanos() as u64;
                        }

                        let t_m = prof.then(std::time::Instant::now);
                        mac_group_crt2_acc(a_blk, &z_grp, n_cols, &mut grp_state.acc_grp, 0, tc);
                        if let Some(t) = t_m {
                            w_prof.mac_ns += t.elapsed().as_nanos() as u64;
                        }
                        record_inner_macs(tc * n_cols * kappa);

                        if do_flush {
                            let t_fl = prof.then(std::time::Instant::now);
                            for ci in 0..tc {
                                grp_state.acc_grp.flush_chunk_into(
                                    ci,
                                    &mut grp_state.acc_f[ci * kappa..(ci + 1) * kappa],
                                );
                            }
                            if let Some(t) = t_fl {
                                w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                    }
                }

                // Wait for all final inner flushes before reading `groups[g].acc_f` in outer fold.
                if workers > 1 {
                    let t_bar = prof.then(std::time::Instant::now);
                    barrier.wait();
                    if let Some(t) = t_bar {
                        w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                    }
                }

                // Dynamic outer fold across deterministic chunk batches.
                let t_out = prof.then(std::time::Instant::now);
                let mut outer = vec![[F::ZERO; D]; kappa2];
                let mut outer_acc = Crt2Acc::new(kappa2);
                let mut b_blk = Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
                let mut z_outer = Crt2Z::new(DIGITS_PER_COEFF);
                loop {
                    let ob = outer_cursor.fetch_add(1, Ordering::Relaxed);
                    if ob >= n_outer_batches {
                        break;
                    }
                    let c_lo = ob * outer_batch_chunks;
                    let c_hi = (c_lo + outer_batch_chunks).min(active_chunks);
                    let mut outer_since_flush = 0usize;
                    for chunk_idx in c_lo..c_hi {
                        let g = chunk_idx / grp_tc;
                        let ci = chunk_idx % grp_tc;
                        // SAFETY: All inner flushes completed before the barrier above.
                        let acc_f = unsafe { groups[g].acc_f_ro() };
                        fold_inner_into_outer_crt2(
                            key_b,
                            kappa,
                            kappa2,
                            chunk_idx,
                            &acc_f[ci * kappa..(ci + 1) * kappa],
                            &mut b_blk,
                            &mut z_outer,
                            &mut outer_acc,
                            &mut outer,
                            &mut outer_since_flush,
                        );
                    }
                    if outer_since_flush > 0 {
                        outer_acc.flush_into(&mut outer);
                        record_outer_flush();
                    }
                }
                if let Some(t) = t_out {
                    w_prof.outer_ns += t.elapsed().as_nanos() as u64;
                }
                if let Some(t) = w_start {
                    w_prof.total_ns = t.elapsed().as_nanos() as u64;
                }
                (outer, w_prof)
            }));
        }
        for h in handles {
            let (o, w_prof) = h.join().expect("signer worker panicked");
            if prof {
                prof_max.accumulate_max(&w_prof);
                prof_sum.accumulate_sum(&w_prof);
            }
            for (t, x) in total.iter_mut().zip(o.iter()) {
                for k in 0..D {
                    t[k] = t[k].add(x[k]);
                }
            }
        }
    });
    if let Some(t) = call_start {
        record_cam_prof(CamProfReport {
            max: prof_max,
            sum: prof_sum,
            wall_ns: t.elapsed().as_nanos() as u64,
            workers,
        });
    }
    total
}

/// Shared flat buffer of reduced inner commitment elements `[chunk * kappa + row]` written to
/// disjoint chunk ranges during the inner phase and read across all workers during the outer fold.
struct SharedAccF(Vec<core::cell::UnsafeCell<[F; D]>>);

// SAFETY: Inner writers access strictly disjoint chunk slices `lo..hi`; a thread barrier
// synchronizes all writers before any worker reads `as_slice_ro()` in the outer fold.
unsafe impl Sync for SharedAccF {}

impl SharedAccF {
    fn new(len: usize) -> Self {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(core::cell::UnsafeCell::new([F::ZERO; D]));
        }
        Self(v)
    }

    /// # Safety
    /// Caller must have exclusive access to indices `start..end`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn range_mut_disjoint(&self, start: usize, end: usize) -> &mut [[F; D]] {
        debug_assert!(start <= end && end <= self.0.len());
        if start == end {
            return &mut [];
        }
        core::slice::from_raw_parts_mut(self.0[start].get(), end - start)
    }

    /// # Safety
    /// All inner-commitment writers must have synchronized via barrier before reading.
    #[inline]
    unsafe fn as_slice_ro(&self) -> &[[F; D]] {
        if self.0.is_empty() {
            &[]
        } else {
            core::slice::from_raw_parts(self.0.as_ptr() as *const [F; D], self.0.len())
        }
    }
}

/// Slabbed L1D-resident frame-resident commitment (`STELE_CAM_L1MAC_A35`).
///
/// Combines three memory-hierarchy properties for small-L2 in-order cores:
/// 1. `SharedCrt2SlabA` splits each `Kb`-column tile (default `512`) into `32`-column slabs with
///    odd column strides (`33 * 96 B = 3,168 B/slot`, `99` 4-KiB pages per slab), eliminating
///    L1D/L2 set-aliasing and L2 TLB thrashing during parallel `A_0` expansion.
/// 2. Worker-owned chunk partitions (`lo..hi`, default `Tc = 48`) keep `Crt2AccGroup` private to
///    each core and stream `A_0` once per worker per `512`-column block (`acc` written once and
///    flushed immediately at block end), while `Crt2ZSlabs` (`[slot][slab][chunk][col]`) feeds
///    `mac_slab_crt2_acc` as a single linear stream with `~14 KiB` active L1D working set.
/// 3. When `balanced` is enabled, double-buffered `[SharedCrt2SlabA; 2]` requires only one
///    barrier per `512`-column block (`8` barriers at 12 MP), overlapping the 1-chunk worker tail
///    with dynamic 2-column expansion of the next block, followed by a dynamically claimed
///    deterministic-batch outer fold.
#[allow(clippy::too_many_arguments)]
fn commit_frame_fast_acc_tiled_l1(
    pixels: &[u8],
    params: &greyhound::Params,
    threads: usize,
    tile_cols: usize,
    tile_chunks: usize,
    balanced: bool,
    zcopy: crate::mac16::crt2::ZCopyA35Mode,
    mpf: crate::mac16::crt2::MpfA35Mode,
) -> Vec<[F; D]> {
    use crate::mac16::crt2::{
        forward_4x_u8_into_crt2, forward_u8_into_crt2, mac_slab_crt2_acc_with_mpf, Crt2Acc,
        Crt2AccGroup, Crt2BlockA, Crt2Z, Crt2ZPrime1, Crt2ZSlabs, MpfA35Mode, SharedCrt2SlabA,
        ZCopyA35Mode, CRT2_FLUSH_COLS, CRT2_SLAB_COLS, CRT2_SLAB_COLS_PF,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    let (m, r, kappa, kappa2) = (params.m, params.r, params.kappa, params.kappa2);
    let chunk_bytes = m.checked_mul(D).expect("chunk byte length overflow");
    let max_bytes = chunk_bytes.checked_mul(r).expect("image byte capacity overflow");
    assert!(
        pixels.len() <= max_bytes,
        "pixel count {} exceeds m * r * D ({max_bytes})",
        pixels.len()
    );
    if pixels.is_empty() || m == 0 || r == 0 {
        return vec![[F::ZERO; D]; kappa2];
    }

    let active_chunks = pixels.len().div_ceil(chunk_bytes);
    let workers = threads.max(1).min(active_chunks);
    let prof = cam_prof_enabled();
    let call_start = prof.then(std::time::Instant::now);
    let kb = tile_cols.clamp(1, CRT2_FLUSH_COLS).min(m);
    let tc_cfg = tile_chunks.max(1);
    let flush_every_block = kb == CRT2_FLUSH_COLS || m <= kb;

    // Precompute deterministic column-tile schedule obeying the `CRT2_FLUSH_COLS` budget.
    let mut blocks: Vec<(usize, usize, bool)> = Vec::new();
    let mut c0 = 0usize;
    let mut since_flush = 0usize;
    while c0 < m {
        let n_cols = (m - c0).min(kb).min(CRT2_FLUSH_COLS - since_flush);
        let c1 = c0 + n_cols;
        since_flush += n_cols;
        let do_flush = since_flush >= CRT2_FLUSH_COLS || c1 == m;
        if do_flush {
            since_flush = 0;
        }
        blocks.push((c0, n_cols, do_flush));
        c0 = c1;
    }
    let n_blocks = blocks.len();

    let key_a = Aes128Key::from_seed(params.seed_a);
    let key_b = Aes128Key::from_seed(params.seed_b);
    let slab_cols = if mpf != MpfA35Mode::Off {
        CRT2_SLAB_COLS_PF
    } else {
        CRT2_SLAB_COLS
    };

    let shared_a_bufs: Vec<SharedCrt2SlabA> = if balanced {
        vec![
            SharedCrt2SlabA::new(kappa, kb, slab_cols),
            SharedCrt2SlabA::new(kappa, kb, slab_cols),
        ]
    } else {
        vec![SharedCrt2SlabA::new(kappa, kb, slab_cols)]
    };

    let shared_acc_f = SharedAccF::new(active_chunks * kappa);
    let col_cursors: Vec<AtomicUsize> = (0..n_blocks).map(|_| AtomicUsize::new(0)).collect();

    // Deterministic outer-fold batches (each <= CRT2_FLUSH_COLS columns when possible) so
    // dynamic outer claiming keeps flush counts and trace identical across runs.
    let outer_batch_chunks = (CRT2_FLUSH_COLS / (kappa * DIGITS_PER_COEFF)).max(1);
    let n_outer_batches = active_chunks.div_ceil(outer_batch_chunks);
    let outer_cursor = AtomicUsize::new(0);

    let barrier = Barrier::new(workers);
    #[cfg(test)]
    let trace = trace_counter::current();

    let px_slice = |idx: usize| -> &[u8] {
        let start = idx * D;
        if start < pixels.len() {
            &pixels[start..(start + D).min(pixels.len())]
        } else {
            &[]
        }
    };

    let mut total = vec![[F::ZERO; D]; kappa2];
    let mut prof_max = CamProfStats::default();
    let mut prof_sum = CamProfStats::default();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for w in 0..workers {
            let lo = w * active_chunks / workers;
            let hi = (w + 1) * active_chunks / workers;
            let (
                key_a,
                key_b,
                shared_a_bufs,
                shared_acc_f,
                blocks,
                col_cursors,
                outer_cursor,
                barrier,
                px_slice,
            ) = (
                &key_a,
                &key_b,
                &shared_a_bufs,
                &shared_acc_f,
                &blocks,
                &col_cursors,
                &outer_cursor,
                &barrier,
                &px_slice,
            );
            #[cfg(test)]
            let worker_trace = trace.clone();
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _trace_guard = trace_counter::install(worker_trace);
                let w_start = prof.then(std::time::Instant::now);
                let mut w_prof = CamProfStats::default();
                let n_chunks = hi - lo;
                let tc_max = tc_cfg.min(n_chunks);
                let mut acc_grp = Crt2AccGroup::new(
                    kappa,
                    if flush_every_block { tc_max } else { n_chunks },
                );
                let mut z_slabs = Crt2ZSlabs::new(tc_max, kb, slab_cols);
                let tmp_cols = kb.min(TILED_Z_TMP_COLS).min(slab_cols);
                let use_zcopy_1p = zcopy != ZCopyA35Mode::Staged32;
                let mut z_tmp = if use_zcopy_1p {
                    Crt2Z::new(1)
                } else {
                    Crt2Z::new(tmp_cols)
                };
                let mut z_prime1 = if use_zcopy_1p {
                    Crt2ZPrime1::new(2 * slab_cols)
                } else {
                    Crt2ZPrime1::new(16)
                };

                for (b, &(c0, n_cols, do_flush)) in blocks.iter().enumerate() {
                    let shared_a = if balanced {
                        &shared_a_bufs[b & 1]
                    } else {
                        &shared_a_bufs[0]
                    };

                    // Step 1: expand `A_0` into padded slabs (dynamically in balanced mode,
                    // statically otherwise).
                    let t_exp = prof.then(std::time::Instant::now);
                    if balanced {
                        loop {
                            let col_rel = col_cursors[b].fetch_add(2, Ordering::Relaxed);
                            if col_rel >= n_cols {
                                break;
                            }
                            let col = c0 + col_rel;
                            if col_rel + 2 <= n_cols {
                                for row in 0..kappa {
                                    let a0 = key_a.expand_ring_elt(row, col);
                                    let a1 = key_a.expand_ring_elt(row, col + 1);
                                    // SAFETY: `fetch_add(2)` assigns disjoint `col_rel..col_rel+2`,
                                    // and all readers wait on the barrier below before reading.
                                    unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                                }
                            } else {
                                for row in 0..kappa {
                                    let a_rq = key_a.expand_ring_elt(row, col);
                                    // SAFETY: `col_rel` is unique across workers and readers wait.
                                    unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                                }
                            }
                        }
                    } else {
                        let col_lo = w * n_cols / workers;
                        let col_hi = (w + 1) * n_cols / workers;
                        let mut col_rel = col_lo;
                        while col_rel + 2 <= col_hi {
                            let col = c0 + col_rel;
                            for row in 0..kappa {
                                let a0 = key_a.expand_ring_elt(row, col);
                                let a1 = key_a.expand_ring_elt(row, col + 1);
                                // SAFETY: `col_rel..col_rel+2` is disjoint across workers.
                                unsafe { shared_a.set_disjoint_2cols(row, col_rel, &a0, &a1) };
                            }
                            col_rel += 2;
                        }
                        while col_rel < col_hi {
                            let col = c0 + col_rel;
                            for row in 0..kappa {
                                let a_rq = key_a.expand_ring_elt(row, col);
                                // SAFETY: `col_rel` is disjoint across workers.
                                unsafe { shared_a.set_disjoint_col(row, col_rel, &a_rq) };
                            }
                            col_rel += 1;
                        }
                    }
                    if let Some(t) = t_exp {
                        w_prof.expand_ns += t.elapsed().as_nanos() as u64;
                    }

                    if workers > 1 {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }

                    // Step 2: transform pixels slab-outer (`slab -> chunk`) so each slab's 128
                    // slot writes stay inside the L2 TLB, then run the L1D-resident slabbed MAC.
                    let n_slabs = n_cols.div_ceil(slab_cols);
                    let mut cg = 0usize;
                    while cg < n_chunks {
                        let tc = (n_chunks - cg).min(tc_max);

                        let t_z = prof.then(std::time::Instant::now);
                        if use_zcopy_1p {
                            let use_stnp = zcopy == ZCopyA35Mode::Burst1pStnp;
                            for slab in 0..n_slabs {
                                let k0 = slab * slab_cols;
                                let n_slab = (n_cols - k0).min(slab_cols);
                                let mut ci = 0usize;
                                while ci < tc {
                                    let pair = (tc - ci).min(2);
                                    z_prime1.transform_chunks_into_zslabs_1p(
                                        &mut z_slabs,
                                        slab,
                                        ci,
                                        pair,
                                        n_slab,
                                        use_stnp,
                                        |c_loc, col_in_slab| {
                                            px_slice(
                                                (lo + cg + ci + c_loc) * m + c0 + k0 + col_in_slab,
                                            )
                                        },
                                    );
                                    ci += pair;
                                }
                            }
                        } else {
                            for slab in 0..n_slabs {
                                let k0 = slab * slab_cols;
                                let n_slab = (n_cols - k0).min(slab_cols);
                                for ci in 0..tc {
                                    let chunk_slab_base = (lo + cg + ci) * m + c0 + k0;
                                    let mut off = 0usize;
                                    while off < n_slab {
                                        let run = (n_slab - off).min(tmp_cols);
                                        let base = chunk_slab_base + off;
                                        let quads = run / 4;
                                        for q in 0..quads {
                                            let j = q * 4;
                                            forward_4x_u8_into_crt2(
                                                px_slice(base + j),
                                                px_slice(base + j + 1),
                                                px_slice(base + j + 2),
                                                px_slice(base + j + 3),
                                                &mut z_tmp,
                                                j,
                                            );
                                        }
                                        for j in (quads * 4)..run {
                                            forward_u8_into_crt2(px_slice(base + j), &mut z_tmp, j);
                                        }
                                        z_slabs.copy_from_tmp(slab, ci, off, run, &z_tmp);
                                        off += run;
                                    }
                                }
                            }
                        }
                        if let Some(t) = t_z {
                            w_prof.ztrans_ns += t.elapsed().as_nanos() as u64;
                        }

                        // SAFETY: All writers to `shared_a` finished before the barrier.
                        let a_ref = unsafe { shared_a.as_ref_ro() };

                        let acc_off = if flush_every_block { 0 } else { cg };
                        let t_m = prof.then(std::time::Instant::now);
                        mac_slab_crt2_acc_with_mpf(
                            a_ref,
                            &z_slabs,
                            n_cols,
                            &mut acc_grp,
                            acc_off,
                            tc,
                            mpf,
                        );
                        if let Some(t) = t_m {
                            w_prof.mac_ns += t.elapsed().as_nanos() as u64;
                        }
                        record_inner_macs(tc * n_cols * kappa);

                        if flush_every_block {
                            let t_fl = prof.then(std::time::Instant::now);
                            for ci in 0..tc {
                                let chunk_idx = lo + cg + ci;
                                // SAFETY: `chunk_idx` lies in worker `w`'s exclusive `lo..hi`.
                                let dst = unsafe {
                                    shared_acc_f
                                        .range_mut_disjoint(chunk_idx * kappa, (chunk_idx + 1) * kappa)
                                };
                                acc_grp.flush_chunk_into(ci, dst);
                            }
                            if let Some(t) = t_fl {
                                w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                            }
                        }
                        cg += tc;
                    }

                    if !flush_every_block && do_flush {
                        let t_fl = prof.then(std::time::Instant::now);
                        for ci in 0..n_chunks {
                            let chunk_idx = lo + ci;
                            // SAFETY: `chunk_idx` lies in worker `w`'s exclusive `lo..hi`.
                            let dst = unsafe {
                                shared_acc_f
                                    .range_mut_disjoint(chunk_idx * kappa, (chunk_idx + 1) * kappa)
                            };
                            acc_grp.flush_chunk_into(ci, dst);
                        }
                        if let Some(t) = t_fl {
                            w_prof.flush_ns += t.elapsed().as_nanos() as u64;
                        }
                    }

                    if !balanced && workers > 1 && b + 1 < n_blocks {
                        let t_bar = prof.then(std::time::Instant::now);
                        barrier.wait();
                        if let Some(t) = t_bar {
                            w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                    }
                }

                if balanced && workers > 1 {
                    let t_bar = prof.then(std::time::Instant::now);
                    barrier.wait();
                    if let Some(t) = t_bar {
                        w_prof.barrier_ns += t.elapsed().as_nanos() as u64;
                    }
                }

                // Outer fold over completed inner chunks.
                let t_out = prof.then(std::time::Instant::now);
                let mut outer = vec![[F::ZERO; D]; kappa2];
                let mut outer_acc = Crt2Acc::new(kappa2);
                let mut b_blk = Crt2BlockA::new(kappa2, DIGITS_PER_COEFF);
                let mut z_outer = Crt2Z::new(DIGITS_PER_COEFF);

                if balanced {
                    // SAFETY: All inner flushes synchronized at the barrier above.
                    let acc_f = unsafe { shared_acc_f.as_slice_ro() };
                    loop {
                        let ob = outer_cursor.fetch_add(1, Ordering::Relaxed);
                        if ob >= n_outer_batches {
                            break;
                        }
                        let c_lo = ob * outer_batch_chunks;
                        let c_hi = (c_lo + outer_batch_chunks).min(active_chunks);
                        let mut outer_since_flush = 0usize;
                        for chunk_idx in c_lo..c_hi {
                            fold_inner_into_outer_crt2(
                                key_b,
                                kappa,
                                kappa2,
                                chunk_idx,
                                &acc_f[chunk_idx * kappa..(chunk_idx + 1) * kappa],
                                &mut b_blk,
                                &mut z_outer,
                                &mut outer_acc,
                                &mut outer,
                                &mut outer_since_flush,
                            );
                        }
                        if outer_since_flush > 0 {
                            outer_acc.flush_into(&mut outer);
                            record_outer_flush();
                        }
                    }
                } else {
                    let mut outer_since_flush = 0usize;
                    for chunk_idx in lo..hi {
                        // SAFETY: Worker `w` owns `lo..hi` exclusively in non-balanced mode.
                        let acc_chunk = unsafe {
                            shared_acc_f
                                .range_mut_disjoint(chunk_idx * kappa, (chunk_idx + 1) * kappa)
                        };
                        fold_inner_into_outer_crt2(
                            key_b,
                            kappa,
                            kappa2,
                            chunk_idx,
                            acc_chunk,
                            &mut b_blk,
                            &mut z_outer,
                            &mut outer_acc,
                            &mut outer,
                            &mut outer_since_flush,
                        );
                    }
                    if outer_since_flush > 0 {
                        outer_acc.flush_into(&mut outer);
                        record_outer_flush();
                    }
                }
                if let Some(t) = t_out {
                    w_prof.outer_ns += t.elapsed().as_nanos() as u64;
                }
                if let Some(t) = w_start {
                    w_prof.total_ns = t.elapsed().as_nanos() as u64;
                }
                (outer, w_prof)
            }));
        }
        for h in handles {
            let (o, w_prof) = h.join().expect("signer worker panicked");
            if prof {
                prof_max.accumulate_max(&w_prof);
                prof_sum.accumulate_sum(&w_prof);
            }
            for (t, x) in total.iter_mut().zip(o.iter()) {
                for k in 0..D {
                    t[k] = t[k].add(x[k]);
                }
            }
        }
    });
    if let Some(t) = call_start {
        record_cam_prof(CamProfReport {
            max: prof_max,
            sum: prof_sum,
            wall_ns: t.elapsed().as_nanos() as u64,
            workers,
        });
    }
    total
}

/// Frame-resident fast camera signer, bit-identical to `StreamSigner` and
/// `commit_two_level_parallel`.
///
/// The camera holds the captured frame in DRAM, so the signer walks it column-major: each
/// column entry `A0[row][col]` is expanded with AES-CTR once across all workers (shared via
/// barriers) and reused for every chunk. Because pixel bytes lie in `[0, 255]`, each 64-bit
/// matrix entry splits into two balanced 32-bit signed limbs whose negacyclic products over
/// 512 columns are computed exactly via two 28-bit complete 64-point CRT-NTT primes (`128`
/// `smlal`/`smlal2` per ring product, all `2 * kappa = 24` accumulators live in registers).
pub fn commit_frame_fast(pixels: &[u8], params: &greyhound::Params, threads: usize) -> Vec<Rq> {
    commit_frame_fast_acc(pixels, params, threads).into_iter().map(Rq).collect()
}

/// Internal ZK helper with explicit path/tile selection (used by `commit_frame_fast_zk_with_blinding`
/// and differential tests without mutating process-wide environment variables).
fn commit_frame_fast_zk_with_blinding_mode(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    r_cam: &[[i16; D]],
    threads: usize,
    mode: CommitFrameMode,
) -> Vec<Rq> {
    let expected_cols = zk::cam_blind_cols(params.kappa2);
    assert_eq!(
        r_cam.len(),
        expected_cols,
        "camera blinding length {} does not match 32 * kappa2 + 5 ({expected_cols})",
        r_cam.len()
    );
    let mut total = commit_frame_fast_acc_with_mode(pixels, params, threads, mode);
    let key_b_blind = Aes128Key::from_seed_256(seed_b_blind);
    fold_blinding_into_outer_crt2(&key_b_blind, params.kappa2, r_cam, &mut total);
    total.into_iter().map(Rq).collect()
}

/// Frame-resident fast zero-knowledge camera signer with caller-supplied outer blinding `r_cam`
/// (`r_cam.len() == 32 * kappa2 + 5`, coefficients in `A_4 = {-2, -1, 0, 1}`), computing
/// `u_v = B_v * Dig_u8(A_0 * f) + B_{v,blind} * r_cam (mod q)`.
///
/// Bit-identical to [`StreamSigner::finish_zk_with_blinding`] for the same inputs.
pub fn commit_frame_fast_zk_with_blinding(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    r_cam: &[[i16; D]],
    threads: usize,
) -> Vec<Rq> {
    commit_frame_fast_zk_with_blinding_mode(
        pixels,
        params,
        seed_b_blind,
        r_cam,
        threads,
        default_commit_frame_mode(),
    )
}

/// Frame-resident fast zero-knowledge camera signer from a deterministic 64-byte `cam_blind_seed`,
/// expanding `r_cam` via [`crate::zk::sample_cam_blinding`] and zeroizing `r_cam` after
/// accumulation.
///
/// Bit-identical to [`StreamSigner::finish_zk_with_seed`] for the same inputs.
pub fn commit_frame_fast_zk_with_seed(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    cam_blind_seed: &[u8; zk::SECRET_SEED_BYTES],
    threads: usize,
) -> Vec<Rq> {
    let mut r_cam = zk::sample_cam_blinding(cam_blind_seed, zk::cam_blind_cols(params.kappa2));
    let u_v = commit_frame_fast_zk_with_blinding(pixels, params, seed_b_blind, &r_cam, threads);
    zk::zeroize_i16_polys(&mut r_cam);
    u_v
}

/// Frame-resident fast zero-knowledge camera signer sampling a fresh 64-byte OS-random
/// `cam_blind_seed`, returning `(u_v, cam_blind_seed)`.
///
/// The camera keeps `cam_blind_seed` secret from verifiers, passes it privately to the editor
/// together with the frame, and should erase its local copy via [`crate::zk::zeroize_bytes`]
/// immediately after transfer.
pub fn commit_frame_fast_zk(
    pixels: &[u8],
    params: &greyhound::Params,
    seed_b_blind: &[u8; 32],
    threads: usize,
) -> (Vec<Rq>, [u8; zk::SECRET_SEED_BYTES]) {
    let mut cam_blind_seed = [0u8; zk::SECRET_SEED_BYTES];
    zk::os_random_bytes(&mut cam_blind_seed);
    let u_v = commit_frame_fast_zk_with_seed(pixels, params, seed_b_blind, &cam_blind_seed, threads);
    (u_v, cam_blind_seed)
}

/// Profile-dispatched frame-resident camera commitment: runs unblinded [`commit_frame_fast`] when
/// `!camera.zk` (returning `(u_v, None)`) and OS-randomized [`commit_frame_fast_zk`] when
/// `camera.zk` (returning `(u_v, Some(cam_blind_seed))`).
pub fn commit_frame_fast_for_profile(
    pixels: &[u8],
    camera: &CameraProfile,
    threads: usize,
) -> (Vec<Rq>, Option<[u8; zk::SECRET_SEED_BYTES]>) {
    if camera.zk {
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let (u_v, cam_blind_seed) = commit_frame_fast_zk(pixels, &camera.params, seed_b_blind, threads);
        (u_v, Some(cam_blind_seed))
    } else {
        (commit_frame_fast(pixels, &camera.params, threads), None)
    }
}

/// Profile-dispatched frame-resident camera commitment with an explicit optional 64-byte blinding
/// seed.
///
/// Requires `Some(cam_blind_seed)` when `camera.zk == true` and `None` when `camera.zk == false`.
pub fn commit_frame_fast_for_profile_with_seed(
    pixels: &[u8],
    camera: &CameraProfile,
    cam_blind_seed: Option<&[u8; zk::SECRET_SEED_BYTES]>,
    threads: usize,
) -> Vec<Rq> {
    if camera.zk {
        let seed_b_blind = camera
            .seed_b_blind
            .as_ref()
            .expect("ZK CameraProfile must define seed_b_blind");
        let blind_seed = cam_blind_seed.expect("ZK CameraProfile requires a 64-byte cam_blind_seed");
        commit_frame_fast_zk_with_seed(pixels, &camera.params, seed_b_blind, blind_seed, threads)
    } else {
        assert!(
            cam_blind_seed.is_none(),
            "non-ZK CameraProfile does not accept a camera blinding seed"
        );
        commit_frame_fast(pixels, &camera.params, threads)
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;

    fn px(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                if i % 97 < 13 { 0 } else { (s >> 33) as u8 }
            })
            .collect()
    }

    #[test]
    fn commit_frame_fast_matches_stream_signer() {
        for &(m, r, kappa, kappa2, frac) in
            &[(5usize, 3usize, 2usize, 2usize, 1.0f64), (37, 7, 3, 2, 0.83), (16, 9, 4, 3, 0.5), (40, 2, 2, 1, 0.01)]
        {
            let p = greyhound::Params {
                kappa, kappa2, m, r, seed_a: 0xA1, seed_b: 0xB2, beta_sq: 0, linf_cap: 0,
            };
            let n = ((m * r * D) as f64 * frac) as usize + 3;
            let n = n.min(m * r * D);
            let pix = px(n, m as u64 * 31 + r as u64);
            let mut s = StreamSigner::new(&p);
            s.absorb(&pix);
            let want = s.finish();
            for th in [1usize, 3, 4] {
                assert!(commit_frame_fast(&pix, &p, th) == want, "m={m} r={r} th={th}");
            }
        }
    }

    #[test]
    fn commit_frame_fast_zk_matches_stream_signer_and_reference() {
        use crate::decomp;
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let cases: &[(usize, usize, usize, usize, usize)] = &[
            // (m, r, kappa, kappa2, len)
            (5, 3, 2, 2, 0),            // empty input still accumulates B_{v,blind} * r_cam
            (5, 3, 2, 2, 1),            // single byte (< D)
            (5, 3, 2, 2, 5 * 3 * D),    // full capacity
            (37, 7, 3, 2, 37 * 7 * D * 83 / 100 + 3),
            (16, 9, 4, 3, 16 * 9 * D / 2 + 17),
            (40, 2, 2, 1, 55),
            (8, 4, 12, 5, 8 * 3 * D + 19), // production (12, 5) ranks, m_cam_blind = 165
        ];

        for (case_idx, &(m, r, kappa, kappa2, len)) in cases.iter().enumerate() {
            let cam_seed = [0x30u8.wrapping_add(case_idx as u8); 32];
            let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
            let cam_blind_seed = [0x90u8.wrapping_add(case_idx as u8); zk::SECRET_SEED_BYTES];
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0xA100 + case_idx as u64,
                seed_b: 0xB200 + case_idx as u64,
                beta_sq: 0,
                linf_cap: 0,
            };
            let pix = px(len, (m as u64) * 37 + (r as u64) * 13 + case_idx as u64);

            // Reference: greyhound::commit + exact schoolbook B_{v,blind} * r_cam.
            let mut f = vec![[0u8; D]; m * r];
            for (idx, &b) in pix.iter().enumerate() {
                f[idx / D][idx % D] = b;
            }
            let (u_nonzk, _) = greyhound::commit(&p, &f);
            let m_blind = zk::cam_blind_cols(kappa2);
            let r_cam = zk::sample_cam_blinding(&cam_blind_seed, m_blind);
            let key_b_blind = Aes128Key::from_seed_256(&seed_b_blind);
            let mut ref_acc: Vec<[F; D]> = u_nonzk.iter().map(|elt| elt.0).collect();
            for (col, r_poly) in r_cam.iter().enumerate() {
                let r_rq = decomp::i16_poly_to_rq(r_poly);
                for row in 0..kappa2 {
                    key_b_blind.expand_ring_elt(row, col).mac_into(&r_rq, &mut ref_acc[row]);
                }
            }
            let expected: Vec<Rq> = ref_acc.into_iter().map(Rq).collect();
            assert!(expected != u_nonzk, "blinding must alter commitment (case {case_idx})");

            // StreamSigner one-shot and split-absorb ZK paths.
            let mut s_one = StreamSigner::new(&p);
            s_one.absorb(&pix);
            let u_stream_one = s_one.finish_zk_with_seed(&seed_b_blind, &cam_blind_seed);
            assert!(u_stream_one == expected, "stream one-shot ZK mismatch (case {case_idx})");

            let mut s_split = StreamSigner::new(&p);
            let mut pos = 0usize;
            while pos < pix.len() {
                let step = ((pos * 7 + 19) % 131 + 1).min(pix.len() - pos);
                s_split.absorb(&pix[pos..pos + step]);
                pos += step;
            }
            let u_stream_split = s_split.finish_zk_with_blinding(&seed_b_blind, &r_cam);
            assert!(u_stream_split == expected, "stream split ZK mismatch (case {case_idx})");

            // commit_frame_fast ZK path across threads 1, 3, 4.
            for th in [1usize, 3, 4] {
                let u_fast = commit_frame_fast_zk_with_seed(
                    &pix,
                    &p,
                    &seed_b_blind,
                    &cam_blind_seed,
                    th,
                );
                assert!(u_fast == expected, "fast ZK mismatch case={case_idx} th={th}");
            }
        }

        // OS-randomness roundtrip & profile-dispatched wrapper on a small (12, 5) test profile.
        let cam_seed = [0x55u8; 32];
        let p = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 4,
            r: 2,
            seed_a: 0xAA55,
            seed_b: 0xBB66,
            beta_sq: 0,
            linf_cap: 0,
        };
        let cam_zk = CameraProfile::insecure_test_zk(cam_seed, p.clone());
        let cam_plain = CameraProfile::insecure_test(cam_seed, p);
        let pix = px(4 * 2 * D, 0x1234);

        let (u_a, seed_a) = commit_frame_fast_for_profile(&pix, &cam_zk, 3);
        let seed_a = seed_a.expect("ZK profile must return cam_blind_seed");
        let (u_b, seed_b) = commit_frame_fast_for_profile(&pix, &cam_zk, 3);
        let seed_b = seed_b.expect("ZK profile must return cam_blind_seed");
        assert_ne!(seed_a, seed_b, "OS-random blinding seeds must be fresh");
        assert!(u_a != u_b, "fresh OS-random blinding must yield distinct commitments");

        // Replaying seed_a through StreamSigner produces the exact same u_v.
        let mut s = StreamSigner::new_for_profile(&cam_zk);
        s.absorb(&pix);
        let u_replay = s.finish_zk_with_seed(cam_zk.seed_b_blind.as_ref().unwrap(), &seed_a);
        assert!(u_replay == u_a);
        assert!(
            commit_frame_fast_for_profile_with_seed(&pix, &cam_zk, Some(&seed_a), 1) == u_a
        );

        // Non-ZK profile returns None seed and matches unblinded commit_frame_fast.
        let (u_plain, seed_plain) = commit_frame_fast_for_profile(&pix, &cam_plain, 3);
        assert!(seed_plain.is_none());
        assert!(u_plain == commit_frame_fast(&pix, &cam_plain.params, 1));
    }

    #[test]
    fn stream_signer_finish_and_sign_zk_and_cross_mode_rejection() {
        use crate::mldsa;
        use crate::profile::CameraSignedMsg;

        let (pk, sk) = mldsa::keypair_from_seed(&[0x61u8; mldsa::SEED_BYTES]);
        let cam_zk = CameraProfile::hc_cam_3mp_zk();
        let cam_plain = CameraProfile::hc_3mp();
        let (w, h, ch) = (16usize, 12usize, 3usize);
        let pix = px(w * h * ch, 0x7777);

        let mut s = StreamSigner::new_for_profile(&cam_zk);
        s.absorb(&pix);
        let (msg_zk, sig_zk, cam_blind_seed) = s.finish_and_sign_zk(&cam_zk, w, h, ch, &sk);
        assert_eq!(msg_zk.commitment_bytes(), 2_560);
        assert_eq!(msg_zk.camera_profile_id, cam_zk.id);
        assert_eq!(msg_zk.camera_digest, cam_zk.camera_digest);
        assert!(msg_zk.verify(&pk, &sig_zk));

        // Replaying cam_blind_seed via commit_frame_fast produces the exact signed u_v.
        let u_fast = commit_frame_fast_for_profile_with_seed(&pix, &cam_zk, Some(&cam_blind_seed), 3);
        assert!(msg_zk.u_v == u_fast);

        // Attempting to relabel a signed ZK capture as non-ZK fails ML-DSA-65 verification.
        let forged_plain = CameraSignedMsg::from_camera_profile(&cam_plain, w, h, ch, msg_zk.u_v.clone());
        assert_eq!(forged_plain.to_bytes().len(), msg_zk.to_bytes().len());
        assert!(!forged_plain.verify(&pk, &sig_zk));
    }

    #[test]
    fn camera_blinding_statistical_indistinguishability_black_vs_one_pixel() {
        use crate::field::P;
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;
        use crate::xof::Shake256;

        // Small parameters: kappa = 2, kappa2 = 1 => m_cam_blind = 32 * 1 + 5 = 37 A_4 cols.
        let p = greyhound::Params {
            kappa: 2,
            kappa2: 1,
            m: 2,
            r: 1,
            seed_a: 0x51A0_0001,
            seed_b: 0x51B0_0002,
            beta_sq: 0,
            linf_cap: 0,
        };
        let cam_seed = [0xC3u8; 32];
        let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);

        let frame_black = vec![0u8; 2 * D];
        let mut frame_one_px = vec![0u8; 2 * D];
        frame_one_px[17] = 1; // Differs from all-black in a single pixel byte.

        // Confirm unblinded commitments strictly distinguish the 1-pixel difference.
        let u_plain_black = commit_frame_fast(&frame_black, &p, 1);
        let u_plain_one = commit_frame_fast(&frame_one_px, &p, 1);
        assert!(u_plain_black != u_plain_one);

        const SAMPLES: usize = 2_000;
        const BINS: usize = 16;
        let test_coeffs = [0usize, 17, 63];
        let mut counts_black = [[0u64; BINS]; 3];
        let mut counts_one = [[0u64; BINS]; 3];
        let mut vals_black: [Vec<u64>; 3] = [
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
        ];
        let mut vals_one: [Vec<u64>; 3] = [
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
            Vec::with_capacity(SAMPLES),
        ];

        // Deterministic independent 64-byte per-capture seeds from SHAKE256 (zero test flakiness).
        let mut xof = Shake256::new();
        xof.absorb(b"stele-test-cam-indist-seeds-v1");
        let mut seed_buf = [0u8; zk::SECRET_SEED_BYTES];

        for _ in 0..SAMPLES {
            xof.squeeze(&mut seed_buf);
            let u_b = commit_frame_fast_zk_with_seed(&frame_black, &p, &seed_b_blind, &seed_buf, 1);
            xof.squeeze(&mut seed_buf);
            let u_o = commit_frame_fast_zk_with_seed(&frame_one_px, &p, &seed_b_blind, &seed_buf, 1);
            for (ci, &k) in test_coeffs.iter().enumerate() {
                let vb = u_b[0].0[k].0;
                let vo = u_o[0].0[k].0;
                assert!(vb < P && vo < P);
                counts_black[ci][(vb & 0x0f) as usize] += 1;
                counts_one[ci][(vo & 0x0f) as usize] += 1;
                vals_black[ci].push(vb);
                vals_one[ci].push(vo);
            }
        }

        // Critical values at alpha = 0.01 (df = 15: chi2_0.99 = 30.58; KS_0.99 = 1.628).
        // Also check alpha = 0.05 on the primary coefficient k = 0 (chi2_0.95 = 24.996, KS_0.95 = 1.358).
        let expected = (SAMPLES as f64) / (BINS as f64);
        for ci in 0..test_coeffs.len() {
            let mut chi2_b = 0.0f64;
            let mut chi2_o = 0.0f64;
            let mut chi2_two = 0.0f64;
            for b in 0..BINS {
                let nb = counts_black[ci][b] as f64;
                let no = counts_one[ci][b] as f64;
                chi2_b += (nb - expected).powi(2) / expected;
                chi2_o += (no - expected).powi(2) / expected;
                chi2_two += (nb - no).powi(2) / (nb + no);
            }

            // Two-sample Kolmogorov-Smirnov statistic on the full 64-bit residues in [0, P).
            vals_black[ci].sort_unstable();
            vals_one[ci].sort_unstable();
            let (mut ib, mut io) = (0usize, 0usize);
            let mut max_diff = 0usize;
            while ib < SAMPLES && io < SAMPLES {
                if vals_black[ci][ib] <= vals_one[ci][io] {
                    ib += 1;
                } else {
                    io += 1;
                }
                let diff = ib.abs_diff(io);
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            let d_stat = (max_diff as f64) / (SAMPLES as f64);
            let ks_scaled = d_stat * ((SAMPLES as f64) / 2.0).sqrt();

            let chi2_limit = if ci == 0 { 24.996 } else { 30.58 };
            let ks_limit = if ci == 0 { 1.358 } else { 1.628 };
            assert!(
                chi2_b < chi2_limit,
                "black frame mod-16 uniformity chi2={chi2_b:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                chi2_o < chi2_limit,
                "one-pixel frame mod-16 uniformity chi2={chi2_o:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                chi2_two < chi2_limit,
                "two-sample black vs 1-pixel chi2={chi2_two:.3} >= {chi2_limit} (coeff {})",
                test_coeffs[ci]
            );
            assert!(
                ks_scaled < ks_limit,
                "two-sample KS scaled={ks_scaled:.3} >= {ks_limit} (coeff {})",
                test_coeffs[ci]
            );
        }
    }

    #[test]
    fn camera_path_constant_trace_mac_counts_zero_vs_random() {
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let geometries: &[(usize, usize, usize, usize, usize)] = &[
            // (m, r, kappa, kappa2, len)
            (7, 5, 4, 3, 1_000),      // partial block & partial chunk
            (8, 3, 12, 5, 8 * 3 * D), // full production (12, 5) ranks
        ];

        for &(m, r, kappa, kappa2, len) in geometries {
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0x00C0_01A0,
                seed_b: 0x00C0_01B0,
                beta_sq: 0,
                linf_cap: 0,
            };
            let cam_seed = [0x7Au8; 32];
            let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
            let m_blind = zk::cam_blind_cols(kappa2);
            let r_zero = vec![[0i16; D]; m_blind];
            let r_rand = zk::sample_cam_blinding(&[0x5Cu8; zk::SECRET_SEED_BYTES], m_blind);

            let frame_zero = vec![0u8; len];
            let mut frame_one = vec![0u8; len];
            frame_one[0] = 1;
            let frame_rand = px(len, 0xFACE_B00C ^ (len as u64));

            let n_blocks = len.div_ceil(D);
            let active_chunks = len.div_ceil(m * D);
            let exp_stream_inner = (n_blocks * kappa) as u64;
            let exp_fast_inner = (active_chunks * m * kappa) as u64;
            let exp_outer = (active_chunks * kappa * DIGITS_PER_COEFF * kappa2) as u64;
            let exp_blind = (m_blind * kappa2) as u64;

            // 1. StreamSigner non-ZK: all-zero vs 1-pixel vs random execute identical MAC counts.
            let (_, s_zero) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_zero);
                s.finish()
            });
            let (_, s_one) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_one);
                s.finish()
            });
            let (_, s_rand) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_rand);
                s.finish()
            });
            assert_eq!(s_zero, s_one);
            assert_eq!(s_zero, s_rand);
            assert_eq!(s_zero.inner_macs, exp_stream_inner);
            assert_eq!(s_zero.outer_macs, exp_outer);
            assert_eq!(s_zero.blind_macs, 0);

            // 2. StreamSigner ZK: all-zero frame + all-zero r_cam vs random frame + random r_cam.
            let (_, szk_zero) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_zero);
                s.finish_zk_with_blinding(&seed_b_blind, &r_zero)
            });
            let (_, szk_rand) = trace_counter::with_counters(|| {
                let mut s = StreamSigner::new(&p);
                s.absorb(&frame_rand);
                s.finish_zk_with_blinding(&seed_b_blind, &r_rand)
            });
            assert_eq!(szk_zero, szk_rand);
            assert_eq!(szk_zero.inner_macs, exp_stream_inner);
            assert_eq!(szk_zero.outer_macs, exp_outer);
            assert_eq!(szk_zero.blind_macs, exp_blind);

            // 3. commit_two_level_parallel (threads = 3): all-zero vs random.
            let (_, par_zero) =
                trace_counter::with_counters(|| commit_two_level_parallel(&frame_zero, &p, 3));
            let (_, par_rand) =
                trace_counter::with_counters(|| commit_two_level_parallel(&frame_rand, &p, 3));
            assert_eq!(par_zero, par_rand);
            assert_eq!(par_zero.inner_macs, exp_stream_inner);
            assert_eq!(par_zero.outer_macs, exp_outer);

            // 4. commit_frame_fast non-ZK & ZK across threads 1 and 3:
            //    inner MACs, outer MACs, blinding MACs, and CRT2 outer flush counts all match.
            for th in [1usize, 3] {
                let (_, f_zero) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_zero, &p, th));
                let (_, f_one) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_one, &p, th));
                let (_, f_rand) =
                    trace_counter::with_counters(|| commit_frame_fast(&frame_rand, &p, th));
                assert_eq!(f_zero, f_one, "fast non-ZK zero vs 1-px trace mismatch (th={th})");
                assert_eq!(f_zero, f_rand, "fast non-ZK zero vs rand trace mismatch (th={th})");
                assert_eq!(f_zero.inner_macs, exp_fast_inner);
                assert_eq!(f_zero.outer_macs, exp_outer);
                assert_eq!(f_zero.blind_macs, 0);
                assert!(f_zero.outer_flushes > 0);

                let (_, fzk_zero) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding(&frame_zero, &p, &seed_b_blind, &r_zero, th)
                });
                let (_, fzk_rand) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding(&frame_rand, &p, &seed_b_blind, &r_rand, th)
                });
                assert_eq!(fzk_zero, fzk_rand, "fast ZK zero vs rand trace mismatch (th={th})");
                assert_eq!(fzk_zero.inner_macs, exp_fast_inner);
                assert_eq!(fzk_zero.outer_macs, exp_outer);
                assert_eq!(fzk_zero.blind_macs, exp_blind);
                assert_eq!(fzk_zero.outer_flushes, f_zero.outer_flushes);
            }
        }
    }

    #[test]
    fn commit_frame_fast_tiled_matches_untiled_and_stream() {
        // Cover empty, single-byte, partial last block/chunk, non-multiple-of-4 columns,
        // pan12+pan4+tail kappa = 17, and m > CRT2_FLUSH_COLS (512) crossing flush boundaries.
        let geometries: &[(usize, usize, usize, usize, usize)] = &[
            // (m, r, kappa, kappa2, pixel_len)
            (5, 3, 2, 2, 0),
            (5, 3, 2, 2, 1),
            (5, 3, 2, 2, 5 * 3 * D),
            (37, 7, 12, 5, 37 * 6 * D + 11 * D + 19),
            (70, 6, 17, 4, 70 * 5 * D + 29 * D + 7),
            (530, 5, 12, 5, 530 * 4 * D + 17 * D + 23),
        ];

        let tile_configs: &[(usize, usize)] = &[
            (1, 1),
            (7, 2),
            (16, 3),
            (64, 2),
            (100, 4),
            (512, 2),
            (DEFAULT_TILED_COLS, DEFAULT_TILED_CHUNKS),
        ];

        for (idx, &(m, r, kappa, kappa2, len)) in geometries.iter().enumerate() {
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0xA200 + idx as u64,
                seed_b: 0xB300 + idx as u64,
                beta_sq: 0,
                linf_cap: 0,
            };
            let pix = px(len, 0x517E_0001 ^ ((m as u64) << 16) ^ (len as u64));

            let mut s = StreamSigner::new(&p);
            s.absorb(&pix);
            let want_stream = s.finish();

            let want_untiled: Vec<Rq> =
                commit_frame_fast_acc_with_mode(&pix, &p, 4, CommitFrameMode::Untiled)
                    .into_iter()
                    .map(Rq)
                    .collect();
            assert!(
                want_untiled == want_stream,
                "untiled vs stream mismatch case={idx}"
            );

            for &(tile_cols, tile_chunks) in tile_configs {
                // Skip degenerate 1-column tiles on the 530-col geometry to keep test runtime short.
                if m > 100 && tile_cols < 16 {
                    continue;
                }
                for balanced in [false, true] {
                    for mode in [
                        CommitFrameMode::Tiled {
                            tile_cols,
                            tile_chunks,
                            balanced,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                            mpf: crate::mac16::crt2::MpfA35Mode::Off,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Burst1pStnp,
                            mpf: crate::mac16::crt2::MpfA35Mode::ColdHot,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                            mpf: crate::mac16::crt2::MpfA35Mode::AllCold,
                        },
                    ] {
                        for th in 1..=4 {
                            let got: Vec<Rq> = commit_frame_fast_acc_with_mode(&pix, &p, th, mode)
                                .into_iter()
                                .map(Rq)
                                .collect();
                            assert!(
                                got == want_untiled,
                                "tiled mismatch case={idx} m={m} r={r} k={kappa} len={len} mode={mode:?} th={th}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn commit_frame_fast_zk_tiled_matches_untiled_and_stream() {
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let geometries: &[(usize, usize, usize, usize, usize)] = &[
            (5, 3, 2, 2, 0),
            (5, 3, 2, 2, 1),
            (37, 7, 12, 5, 37 * 6 * D + 9 * D + 13),
            (70, 5, 17, 3, 70 * 4 * D + 21 * D + 5),
            (525, 4, 12, 5, 525 * 3 * D + 40 * D + 11),
        ];
        let tile_configs: &[(usize, usize)] = &[
            (7, 2),
            (64, 3),
            (100, 2),
            (DEFAULT_TILED_COLS, DEFAULT_TILED_CHUNKS),
        ];

        for (idx, &(m, r, kappa, kappa2, len)) in geometries.iter().enumerate() {
            let p = greyhound::Params {
                kappa,
                kappa2,
                m,
                r,
                seed_a: 0xC100 + idx as u64,
                seed_b: 0xD200 + idx as u64,
                beta_sq: 0,
                linf_cap: 0,
            };
            let cam_seed = [0x42u8.wrapping_add(idx as u8); 32];
            let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
            let cam_blind_seed = [0x84u8.wrapping_add(idx as u8); zk::SECRET_SEED_BYTES];
            let r_cam = zk::sample_cam_blinding(&cam_blind_seed, zk::cam_blind_cols(kappa2));
            let pix = px(len, 0xFACE_0100 ^ (idx as u64) ^ (len as u64));

            let mut s = StreamSigner::new(&p);
            s.absorb(&pix);
            let want_stream = s.finish_zk_with_blinding(&seed_b_blind, &r_cam);
            let want_untiled = commit_frame_fast_zk_with_blinding_mode(
                &pix,
                &p,
                &seed_b_blind,
                &r_cam,
                4,
                CommitFrameMode::Untiled,
            );
            assert!(
                want_untiled == want_stream,
                "untiled ZK vs stream mismatch case={idx}"
            );

            for &(tile_cols, tile_chunks) in tile_configs {
                if m > 100 && tile_cols < 16 {
                    continue;
                }
                for balanced in [false, true] {
                    for mode in [
                        CommitFrameMode::Tiled {
                            tile_cols,
                            tile_chunks,
                            balanced,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                            mpf: crate::mac16::crt2::MpfA35Mode::Off,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Burst1pStnp,
                            mpf: crate::mac16::crt2::MpfA35Mode::ColdHot,
                        },
                        CommitFrameMode::TiledL1 {
                            tile_cols,
                            tile_chunks,
                            balanced,
                            zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                            mpf: crate::mac16::crt2::MpfA35Mode::AllCold,
                        },
                    ] {
                        for th in 1..=4 {
                            let got = commit_frame_fast_zk_with_blinding_mode(
                                &pix,
                                &p,
                                &seed_b_blind,
                                &r_cam,
                                th,
                                mode,
                            );
                            assert!(
                                got == want_untiled,
                                "tiled ZK mismatch case={idx} m={m} r={r} k={kappa} mode={mode:?} th={th}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn commit_frame_fast_tiled_constant_trace_mac_counts() {
        use crate::profile::CAM_BV_BLIND_ROLE;
        use crate::rel::derive_matrix_seed_256;

        let p = greyhound::Params {
            kappa: 12,
            kappa2: 5,
            m: 70,
            r: 5,
            seed_a: 0x00C0_02A0,
            seed_b: 0x00C0_02B0,
            beta_sq: 0,
            linf_cap: 0,
        };
        let len = 70 * 4 * D + 13 * D + 7;
        let cam_seed = [0x6Bu8; 32];
        let seed_b_blind = derive_matrix_seed_256(&cam_seed, 0, CAM_BV_BLIND_ROLE);
        let m_blind = zk::cam_blind_cols(p.kappa2);
        let r_zero = vec![[0i16; D]; m_blind];
        let r_rand = zk::sample_cam_blinding(&[0x3Eu8; zk::SECRET_SEED_BYTES], m_blind);

        let frame_zero = vec![0u8; len];
        let mut frame_one = vec![0u8; len];
        frame_one[0] = 1;
        let frame_rand = px(len, 0xBEEF_CAFE);

        let active_chunks = len.div_ceil(p.m * D);
        let exp_inner = (active_chunks * p.m * p.kappa) as u64;
        let exp_outer = (active_chunks * p.kappa * DIGITS_PER_COEFF * p.kappa2) as u64;
        let exp_blind = (m_blind * p.kappa2) as u64;

        for mode in [
            CommitFrameMode::Tiled {
                tile_cols: 17,
                tile_chunks: 2,
                balanced: false,
            },
            CommitFrameMode::Tiled {
                tile_cols: DEFAULT_TILED_COLS,
                tile_chunks: DEFAULT_TILED_CHUNKS,
                balanced: false,
            },
            CommitFrameMode::Tiled {
                tile_cols: 17,
                tile_chunks: 2,
                balanced: true,
            },
            CommitFrameMode::Tiled {
                tile_cols: DEFAULT_BAL_TILED_COLS,
                tile_chunks: DEFAULT_TILED_CHUNKS,
                balanced: true,
            },
            CommitFrameMode::TiledL1 {
                tile_cols: 17,
                tile_chunks: 2,
                balanced: false,
                zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                mpf: crate::mac16::crt2::MpfA35Mode::Off,
            },
            CommitFrameMode::TiledL1 {
                tile_cols: DEFAULT_TILED_COLS,
                tile_chunks: DEFAULT_L1MAC_CHUNKS,
                balanced: false,
                zcopy: crate::mac16::crt2::ZCopyA35Mode::Burst1pStnp,
                mpf: crate::mac16::crt2::MpfA35Mode::ColdHot,
            },
            CommitFrameMode::TiledL1 {
                tile_cols: 17,
                tile_chunks: 2,
                balanced: true,
                zcopy: crate::mac16::crt2::ZCopyA35Mode::Burst1pStp,
                mpf: crate::mac16::crt2::MpfA35Mode::ColdHot,
            },
            CommitFrameMode::TiledL1 {
                tile_cols: DEFAULT_TILED_COLS,
                tile_chunks: DEFAULT_L1MAC_CHUNKS,
                balanced: true,
                zcopy: crate::mac16::crt2::ZCopyA35Mode::Burst1pStnp,
                mpf: crate::mac16::crt2::MpfA35Mode::ColdHot,
            },
            CommitFrameMode::TiledL1 {
                tile_cols: DEFAULT_TILED_COLS,
                tile_chunks: DEFAULT_L1MAC_CHUNKS,
                balanced: true,
                zcopy: crate::mac16::crt2::ZCopyA35Mode::Staged32,
                mpf: crate::mac16::crt2::MpfA35Mode::AllCold,
            },
        ] {
            for th in [1usize, 3, 4] {
                let (_, t_zero) = trace_counter::with_counters(|| {
                    commit_frame_fast_acc_with_mode(&frame_zero, &p, th, mode)
                });
                let (_, t_one) = trace_counter::with_counters(|| {
                    commit_frame_fast_acc_with_mode(&frame_one, &p, th, mode)
                });
                let (_, t_rand) = trace_counter::with_counters(|| {
                    commit_frame_fast_acc_with_mode(&frame_rand, &p, th, mode)
                });
                assert_eq!(t_zero, t_one);
                assert_eq!(t_zero, t_rand);
                assert_eq!(t_zero.inner_macs, exp_inner);
                assert_eq!(t_zero.outer_macs, exp_outer);
                assert_eq!(t_zero.blind_macs, 0);

                let (_, tzk_zero) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding_mode(
                        &frame_zero,
                        &p,
                        &seed_b_blind,
                        &r_zero,
                        th,
                        mode,
                    )
                });
                let (_, tzk_rand) = trace_counter::with_counters(|| {
                    commit_frame_fast_zk_with_blinding_mode(
                        &frame_rand,
                        &p,
                        &seed_b_blind,
                        &r_rand,
                        th,
                        mode,
                    )
                });
                assert_eq!(tzk_zero, tzk_rand);
                assert_eq!(tzk_zero.inner_macs, exp_inner);
                assert_eq!(tzk_zero.outer_macs, exp_outer);
                assert_eq!(tzk_zero.blind_macs, exp_blind);
            }
        }
    }
}
