//! Dependency-free SHAKE256 extendable-output function and parallel tree hash (FIPS 202, Keccak-f[1600]).
//!
//! Sponge parameters over the 1600-bit state (25 little-endian 64-bit lanes):
//! - **SHAKE256**: capacity c = 512 bits, rate r = 1088 bits (136 bytes = 17 lanes), domain suffix
//!   0x1F with pad10*1 final bit 0x80 at the end of the rate block.
//! - **SHAKE128** (`#[cfg(test)]` only, retained for FIPS 202 and NIST ACVP ML-DSA KATs):
//!   capacity c = 256 bits, rate r = 1344 bits (168 bytes = 21 lanes), domain suffix 0x1F with
//!   pad10*1 final bit 0x80 at the end of the rate block.

#[cfg(test)]
const SHAKE128_RATE: usize = 168;
const SHAKE256_RATE: usize = 136;

/// Keccak-f[1600] iota round constants for the 24 rounds.
const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotation offsets for the rho step, indexed by x + 5 * y.
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, // y = 0
    36, 44, 6, 55, 20, // y = 1
    3, 10, 43, 25, 39, // y = 2
    41, 45, 15, 21, 8, // y = 3
    18, 2, 61, 56, 14, // y = 4
];

/// Destination lane index for the pi permutation: (x, y) -> (y, (2*x + 3*y) mod 5).
const PI: [usize; 25] = [
    0, 10, 20, 5, 15, // y = 0
    16, 1, 11, 21, 6, // y = 1
    7, 17, 2, 12, 22, // y = 2
    23, 8, 18, 3, 13, // y = 3
    14, 24, 9, 19, 4, // y = 4
];

#[cfg(all(target_arch = "aarch64", mldsa_neon, target_os = "macos"))]
extern "C" {
    /// FEAT_SHA3 (`eor3`/`rax1`/`xar`/`bcax`) Keccak-f[1600] of the vendored mldsa-native
    /// backend. On Apple targets mldsa-native compiles this routine instead of the scalar one
    /// (Apple cores run the SHA3 instructions on every SIMD pipe). Branch-free, no
    /// data-dependent memory indices; takes and returns the standard lane order.
    fn stele_mldsa65_neon_keccak_f1600_x1_v84a_aarch64_asm(state: *mut u64, rc: *const u64);
}

#[cfg(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))]
extern "C" {
    /// Scalar AArch64 Keccak-f[1600] of the vendored mldsa-native FIPS 202 backend (lazy
    /// rotations folded into shifted `eor`/`bic` operands; no data-dependent branches or
    /// memory indices). `rc` points to the 24 round constants.
    fn stele_mldsa65_neon_keccak_f1600_x1_scalar_aarch64_asm(state: *mut u64, rc: *const u64);
}

/// In-place 24-round Keccak-f[1600] permutation.
///
/// On AArch64 builds that link the mldsa-native backend, the permutation is its assembly
/// routine (scalar lazy-rotation on Linux, FEAT_SHA3 NEON on macOS) unless
/// `STELE_PORTABLE_KECCAK=1`; all give the same state.
#[inline]
fn keccak_f1600(a: &mut [u64; 25]) {
    #[cfg(all(target_arch = "aarch64", mldsa_neon, target_os = "macos"))]
    if !force_portable_keccak() {
        // SAFETY: `a` is a valid 25-word state, `RC` holds the 24 round constants, and every
        // Apple arm64 core implements FEAT_SHA3 (the backend is only compiled with it).
        unsafe { stele_mldsa65_neon_keccak_f1600_x1_v84a_aarch64_asm(a.as_mut_ptr(), RC.as_ptr()) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", mldsa_neon, not(target_os = "macos")))]
    if !force_portable_keccak() {
        // SAFETY: `a` is a valid 25-word state and `RC` holds the 24 round constants.
        unsafe { stele_mldsa65_neon_keccak_f1600_x1_scalar_aarch64_asm(a.as_mut_ptr(), RC.as_ptr()) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if keccak_vl_enabled() {
        // SAFETY: `keccak_vl_enabled` checked AVX-512F and AVX-512VL.
        unsafe { keccak_avx512::f1600_x1(a) };
        return;
    }
    keccak_f1600_portable(a)
}

/// Whether the single-state permutation runs on 128-bit AVX-512VL registers (`STELE_KECCAK_VL`,
/// default on where AVX-512 dispatch is allowed and the CPU has AVX-512VL; `=0` uses the
/// portable permutation). Both give the same state.
#[cfg(target_arch = "x86_64")]
#[inline]
fn keccak_vl_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // `avx512_allowed()` outside the cache, as in `keccak_x8_enabled`.
    crate::simd::avx512_allowed()
        && *ON.get_or_init(|| {
            std::is_x86_feature_detected!("avx512vl")
                && !matches!(std::env::var("STELE_KECCAK_VL").ok().as_deref(), Some("0"))
        })
}

/// Portable Keccak-f[1600] (reference for every accelerated path).
fn keccak_f1600_portable(a: &mut [u64; 25]) {
    let mut b = [0u64; 25];
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            a[x] ^= d;
            a[x + 5] ^= d;
            a[x + 10] ^= d;
            a[x + 15] ^= d;
            a[x + 20] ^= d;
        }

        // Rho and Pi
        for i in 0..25 {
            b[PI[i]] = a[i].rotate_left(RHO[i]);
        }

        // Chi
        for y in 0..5 {
            let row = 5 * y;
            let b0 = b[row];
            let b1 = b[row + 1];
            let b2 = b[row + 2];
            let b3 = b[row + 3];
            let b4 = b[row + 4];
            a[row] = b0 ^ (!b1 & b2);
            a[row + 1] = b1 ^ (!b2 & b3);
            a[row + 2] = b2 ^ (!b3 & b4);
            a[row + 3] = b3 ^ (!b4 & b0);
            a[row + 4] = b4 ^ (!b0 & b1);
        }

        // Iota
        a[0] ^= rc;
    }
}

/// Two-way Keccak-f[1600] on AArch64 with the FEAT_SHA3 instructions (EOR3, RAX1, XAR, BCAX).
///
/// The two states are interleaved lane by lane: lane `i` of state `s` lives at `st[2 * i + s]`,
/// so each 128-bit vector register holds the same lane of both states.
#[cfg(target_arch = "aarch64")]
mod keccak_sha3 {
    use super::RC;
    use core::arch::aarch64::*;

    /// Whether the CPU implements FEAT_SHA3 (cached runtime detection).
    #[inline]
    pub(super) fn available() -> bool {
        use std::sync::OnceLock;
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_aarch64_feature_detected!("sha3"))
    }

    /// Apply Keccak-f[1600] to two interleaved states.
    ///
    /// # Safety
    /// The CPU must implement FEAT_SHA3 (see [`available`]).
    #[target_feature(enable = "neon,sha3")]
    pub(super) unsafe fn f1600_x2(st: &mut [u64; 50]) {
        let p = st.as_mut_ptr();
        let mut a: [uint64x2_t; 25] = [vdupq_n_u64(0); 25];
        for (i, v) in a.iter_mut().enumerate() {
            *v = vld1q_u64(p.add(2 * i));
        }
        for &rc in RC.iter() {
            // Theta: column parities and the D values.
            let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);
            let d0 = vrax1q_u64(c4, c1);
            let d1 = vrax1q_u64(c0, c2);
            let d2 = vrax1q_u64(c1, c3);
            let d3 = vrax1q_u64(c2, c4);
            let d4 = vrax1q_u64(c3, c0);
            // Theta application fused with rho (XAR rotates right, so the immediate is
            // 64 - rho) and pi (b[PI[i]] = rotl(a[i] ^ d[i % 5], RHO[i])).
            let b0 = veorq_u64(a[0], d0);
            let b10 = vxarq_u64::<63>(a[1], d1);
            let b20 = vxarq_u64::<2>(a[2], d2);
            let b5 = vxarq_u64::<36>(a[3], d3);
            let b15 = vxarq_u64::<37>(a[4], d4);
            let b16 = vxarq_u64::<28>(a[5], d0);
            let b1 = vxarq_u64::<20>(a[6], d1);
            let b11 = vxarq_u64::<58>(a[7], d2);
            let b21 = vxarq_u64::<9>(a[8], d3);
            let b6 = vxarq_u64::<44>(a[9], d4);
            let b7 = vxarq_u64::<61>(a[10], d0);
            let b17 = vxarq_u64::<54>(a[11], d1);
            let b2 = vxarq_u64::<21>(a[12], d2);
            let b12 = vxarq_u64::<39>(a[13], d3);
            let b22 = vxarq_u64::<25>(a[14], d4);
            let b23 = vxarq_u64::<23>(a[15], d0);
            let b8 = vxarq_u64::<19>(a[16], d1);
            let b18 = vxarq_u64::<49>(a[17], d2);
            let b3 = vxarq_u64::<43>(a[18], d3);
            let b13 = vxarq_u64::<56>(a[19], d4);
            let b14 = vxarq_u64::<46>(a[20], d0);
            let b24 = vxarq_u64::<62>(a[21], d1);
            let b9 = vxarq_u64::<3>(a[22], d2);
            let b19 = vxarq_u64::<8>(a[23], d3);
            let b4 = vxarq_u64::<50>(a[24], d4);
            // Chi: a[x] = b[x] ^ (!b[x + 1] & b[x + 2]) = BCAX(b[x], b[x + 2], b[x + 1]).
            a[0] = vbcaxq_u64(b0, b2, b1);
            a[1] = vbcaxq_u64(b1, b3, b2);
            a[2] = vbcaxq_u64(b2, b4, b3);
            a[3] = vbcaxq_u64(b3, b0, b4);
            a[4] = vbcaxq_u64(b4, b1, b0);
            a[5] = vbcaxq_u64(b5, b7, b6);
            a[6] = vbcaxq_u64(b6, b8, b7);
            a[7] = vbcaxq_u64(b7, b9, b8);
            a[8] = vbcaxq_u64(b8, b5, b9);
            a[9] = vbcaxq_u64(b9, b6, b5);
            a[10] = vbcaxq_u64(b10, b12, b11);
            a[11] = vbcaxq_u64(b11, b13, b12);
            a[12] = vbcaxq_u64(b12, b14, b13);
            a[13] = vbcaxq_u64(b13, b10, b14);
            a[14] = vbcaxq_u64(b14, b11, b10);
            a[15] = vbcaxq_u64(b15, b17, b16);
            a[16] = vbcaxq_u64(b16, b18, b17);
            a[17] = vbcaxq_u64(b17, b19, b18);
            a[18] = vbcaxq_u64(b18, b15, b19);
            a[19] = vbcaxq_u64(b19, b16, b15);
            a[20] = vbcaxq_u64(b20, b22, b21);
            a[21] = vbcaxq_u64(b21, b23, b22);
            a[22] = vbcaxq_u64(b22, b24, b23);
            a[23] = vbcaxq_u64(b23, b20, b24);
            a[24] = vbcaxq_u64(b24, b21, b20);
            // Iota.
            a[0] = veorq_u64(a[0], vdupq_n_u64(rc));
        }
        for (i, v) in a.iter().enumerate() {
            vst1q_u64(p.add(2 * i), *v);
        }
    }
}

/// Two SHAKE256 sponges advanced in lockstep over equal-length inputs, using the two-way
/// FEAT_SHA3 permutation. Produces exactly the bytes of two independent [`Shake256`] instances.
#[cfg(target_arch = "aarch64")]
struct Shake256X2 {
    st: [u64; 50],
    pos: usize,
}

#[cfg(target_arch = "aarch64")]
impl Shake256X2 {
    const RATE: usize = SHAKE256_RATE;

    fn new() -> Self {
        Self { st: [0u64; 50], pos: 0 }
    }

    #[inline]
    fn permute(&mut self) {
        // SAFETY: instances are only created after `keccak_sha3::available()` returned true.
        unsafe { keccak_sha3::f1600_x2(&mut self.st) }
    }

    #[inline]
    fn xor_byte(&mut self, s: usize, pos: usize, byte: u8) {
        self.st[2 * (pos / 8) + s] ^= (byte as u64) << ((pos % 8) * 8);
    }

    /// Absorb `d0` into the first sponge and `d1` into the second (equal lengths).
    fn absorb(&mut self, d0: &[u8], d1: &[u8]) {
        assert_eq!(d0.len(), d1.len(), "Shake256X2 inputs must have equal length");
        let mut off = 0usize;
        let n = d0.len();
        while off < n && !self.pos.is_multiple_of(8) {
            self.xor_byte(0, self.pos, d0[off]);
            self.xor_byte(1, self.pos, d1[off]);
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while n - off >= 8 {
            let lane = self.pos / 8;
            let w0 = u64::from_le_bytes(d0[off..off + 8].try_into().unwrap());
            let w1 = u64::from_le_bytes(d1[off..off + 8].try_into().unwrap());
            self.st[2 * lane] ^= w0;
            self.st[2 * lane + 1] ^= w1;
            self.pos += 8;
            off += 8;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
        while off < n {
            self.xor_byte(0, self.pos, d0[off]);
            self.xor_byte(1, self.pos, d1[off]);
            self.pos += 1;
            off += 1;
            if self.pos == Self::RATE {
                self.permute();
                self.pos = 0;
            }
        }
    }

    /// Pad, permute, and return the first `N <= RATE` output bytes of both sponges.
    fn finalize<const N: usize>(mut self) -> ([u8; N], [u8; N]) {
        const { assert!(N <= SHAKE256_RATE) };
        let pos = self.pos;
        for s in 0..2 {
            self.xor_byte(s, pos, 0x1f);
            self.xor_byte(s, Self::RATE - 1, 0x80);
        }
        self.permute();
        let mut o0 = [0u8; N];
        let mut o1 = [0u8; N];
        for i in 0..N {
            o0[i] = (self.st[2 * (i / 8)] >> ((i % 8) * 8)) as u8;
            o1[i] = (self.st[2 * (i / 8) + 1] >> ((i % 8) * 8)) as u8;
        }
        (o0, o1)
    }
}

/// Shared Keccak-f[1600] sponge core parameterized by byte rate `RATE` (must be a multiple of 8).
#[derive(Clone)]
struct ShakeSponge<const RATE: usize> {
    state: [u64; 25],
    pos: usize,
    squeezing: bool,
}

impl<const RATE: usize> ShakeSponge<RATE> {
    const RATE_LANES: usize = RATE / 8;

    #[inline]
    fn new() -> Self {
        ShakeSponge { state: [0u64; 25], pos: 0, squeezing: false }
    }

    fn absorb(&mut self, mut data: &[u8], name: &str) {
        assert!(!self.squeezing, "cannot absorb into {name} after squeezing");

        // Align to a block boundary if we already hold partial bytes in the current block.
        if self.pos > 0 {
            let take = (RATE - self.pos).min(data.len());
            for &byte in &data[..take] {
                self.state[self.pos / 8] ^= (byte as u64) << ((self.pos % 8) * 8);
                self.pos += 1;
            }
            data = &data[take..];
            if self.pos == RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }

        // Absorb full rate blocks directly by 64-bit lanes.
        while data.len() >= RATE {
            let (block, rest) = data.split_at(RATE);
            for lane in 0..Self::RATE_LANES {
                let off = lane * 8;
                let word = u64::from_le_bytes(block[off..off + 8].try_into().unwrap());
                self.state[lane] ^= word;
            }
            keccak_f1600(&mut self.state);
            data = rest;
        }

        // Absorb any trailing bytes (< RATE).
        for &byte in data {
            self.state[self.pos / 8] ^= (byte as u64) << ((self.pos % 8) * 8);
            self.pos += 1;
        }
    }

    /// Transition from absorbing to squeezing by applying SHAKE domain separation and pad10*1.
    fn finalize(&mut self) {
        self.state[self.pos / 8] ^= 0x1fu64 << ((self.pos % 8) * 8);
        self.state[(RATE - 1) / 8] ^= 0x80u64 << (((RATE - 1) % 8) * 8);
        keccak_f1600(&mut self.state);
        self.pos = 0;
        self.squeezing = true;
    }

    fn squeeze(&mut self, mut out: &mut [u8]) {
        if !self.squeezing {
            self.finalize();
        }

        // Drain any remaining bytes in the current rate block.
        if self.pos > 0 {
            let take = (RATE - self.pos).min(out.len());
            for byte in &mut out[..take] {
                *byte = (self.state[self.pos / 8] >> ((self.pos % 8) * 8)) as u8;
                self.pos += 1;
            }
            out = &mut out[take..];
            if self.pos == RATE {
                keccak_f1600(&mut self.state);
                self.pos = 0;
            }
        }

        // Emit full rate blocks directly by 64-bit lanes.
        while out.len() >= RATE {
            let (block, rest) = out.split_at_mut(RATE);
            for lane in 0..Self::RATE_LANES {
                let off = lane * 8;
                block[off..off + 8].copy_from_slice(&self.state[lane].to_le_bytes());
            }
            keccak_f1600(&mut self.state);
            out = rest;
        }

        // Emit any trailing bytes (< RATE).
        for byte in out {
            *byte = (self.state[self.pos / 8] >> ((self.pos % 8) * 8)) as u8;
            self.pos += 1;
        }
    }
}

/// Streaming SHAKE128 sponge instance (rate 168 bytes, capacity 256 bits).
///
/// Compiled only under `#[cfg(test)]` for FIPS 202 and NIST ACVP ML-DSA KAT verification.
#[cfg(test)]
#[derive(Clone)]
pub struct Shake128(ShakeSponge<SHAKE128_RATE>);

#[cfg(test)]
impl Default for Shake128 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl Shake128 {
    /// Initialize a fresh SHAKE128 state.
    pub fn new() -> Self {
        Shake128(ShakeSponge::new())
    }

    /// Absorb an arbitrary byte slice into the sponge.
    ///
    /// Panics if called after `squeeze` has started.
    pub fn absorb(&mut self, data: &[u8]) {
        self.0.absorb(data, "Shake128");
    }

    /// Squeeze `out.len()` bytes from the sponge. May be called repeatedly.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.0.squeeze(out);
    }

    /// Overwrite the 1600-bit Keccak sponge state and reset indices using volatile writes.
    pub fn zeroize(&mut self) {
        for lane in &mut self.0.state {
            unsafe {
                core::ptr::write_volatile(lane, 0);
            }
        }
        unsafe {
            core::ptr::write_volatile(&mut self.0.pos, 0);
            core::ptr::write_volatile(&mut self.0.squeezing, false);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Streaming SHAKE256 sponge instance (rate 136 bytes, capacity 512 bits).
#[derive(Clone)]
pub struct Shake256(ShakeSponge<SHAKE256_RATE>);

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake256 {
    /// Initialize a fresh SHAKE256 state.
    pub fn new() -> Self {
        Shake256(ShakeSponge::new())
    }

    /// Absorb an arbitrary byte slice into the sponge.
    ///
    /// Panics if called after `squeeze` has started.
    pub fn absorb(&mut self, data: &[u8]) {
        self.0.absorb(data, "Shake256");
    }

    /// Squeeze `out.len()` bytes from the sponge. May be called repeatedly.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.0.squeeze(out);
    }

    /// Overwrite the 1600-bit Keccak sponge state and reset indices using volatile writes.
    pub fn zeroize(&mut self) {
        for lane in &mut self.0.state {
            unsafe {
                core::ptr::write_volatile(lane, 0);
            }
        }
        unsafe {
            core::ptr::write_volatile(&mut self.0.pos, 0);
            core::ptr::write_volatile(&mut self.0.squeezing, false);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Fixed leaf size (1 MiB) for parallel SHAKE256 tree hashing.
pub const TREE_LEAF_BYTES: usize = 1 << 20;

/// Per-leaf SHAKE256 digest length in bytes (512 bits, matching SHAKE256 capacity).
const TREE_LEAF_DIGEST_BYTES: usize = 64;

/// Domain-separation prefix for tree-hash leaf evaluations.
const TREE_LEAF_TAG: &[u8] = b"stele-tree-leaf-v1";

/// Domain-separation prefix for tree-hash root evaluation.
const TREE_ROOT_TAG: &[u8] = b"stele-tree-root-v1";

#[inline]
fn hash_tree_leaf(domain: &[u8], leaf_idx: u64, leaf: &[u8]) -> [u8; TREE_LEAF_DIGEST_BYTES] {
    let mut xof = Shake256::new();
    xof.absorb(TREE_LEAF_TAG);
    xof.absorb(&(domain.len() as u64).to_le_bytes());
    xof.absorb(domain);
    xof.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
    xof.absorb(&leaf_idx.to_le_bytes());
    xof.absorb(&(leaf.len() as u64).to_le_bytes());
    xof.absorb(leaf);
    let mut out = [0u8; TREE_LEAF_DIGEST_BYTES];
    xof.squeeze(&mut out);
    out
}

/// Leaf byte range `[lo, hi)` of leaf `idx` in a tree hash over `len` bytes.
#[inline]
fn tree_leaf_range(idx: usize, len: usize) -> (usize, usize) {
    let lo = idx * TREE_LEAF_BYTES;
    (lo, (lo + TREE_LEAF_BYTES).min(len))
}

/// Hash the consecutive leaves `first .. first + dst.len()` of `data` into `dst`.
///
/// On AArch64 CPUs with FEAT_SHA3, pairs of equal-length leaves are hashed together with the
/// two-way permutation; the digests are identical to [`hash_tree_leaf`].
fn hash_tree_leaves(domain: &[u8], data: &[u8], first: usize, dst: &mut [[u8; TREE_LEAF_DIGEST_BYTES]]) {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut done = 0usize;
    #[cfg(target_arch = "aarch64")]
    if keccak_sha3::available() && !force_portable_keccak() {
        while done + 2 <= dst.len() {
            let (i0, i1) = (first + done, first + done + 1);
            let (lo0, hi0) = tree_leaf_range(i0, data.len());
            let (lo1, hi1) = tree_leaf_range(i1, data.len());
            if hi0 - lo0 != hi1 - lo1 {
                break;
            }
            let (h0, h1) = hash_tree_leaf_x2(domain, i0 as u64, &data[lo0..hi0], i1 as u64, &data[lo1..hi1]);
            dst[done] = h0;
            dst[done + 1] = h1;
            done += 2;
        }
    }
    for (off, d) in dst.iter_mut().enumerate().skip(done) {
        let idx = first + off;
        let (lo, hi) = tree_leaf_range(idx, data.len());
        *d = hash_tree_leaf(domain, idx as u64, &data[lo..hi]);
    }
}

/// `STELE_PORTABLE_KECCAK=1` disables the FEAT_SHA3 tree-hash path and the assembly
/// permutation (for A/B comparisons).
#[cfg(target_arch = "aarch64")]
fn force_portable_keccak() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var_os("STELE_PORTABLE_KECCAK").is_some_and(|v| v == "1"))
}

/// Two leaf digests in lockstep; equals `(hash_tree_leaf(.., idx0, leaf0), hash_tree_leaf(.., idx1, leaf1))`.
#[cfg(target_arch = "aarch64")]
fn hash_tree_leaf_x2(
    domain: &[u8],
    idx0: u64,
    leaf0: &[u8],
    idx1: u64,
    leaf1: &[u8],
) -> ([u8; TREE_LEAF_DIGEST_BYTES], [u8; TREE_LEAF_DIGEST_BYTES]) {
    let mut x = Shake256X2::new();
    x.absorb(TREE_LEAF_TAG, TREE_LEAF_TAG);
    let dl = (domain.len() as u64).to_le_bytes();
    x.absorb(&dl, &dl);
    x.absorb(domain, domain);
    let lb = (TREE_LEAF_BYTES as u64).to_le_bytes();
    x.absorb(&lb, &lb);
    x.absorb(&idx0.to_le_bytes(), &idx1.to_le_bytes());
    x.absorb(&(leaf0.len() as u64).to_le_bytes(), &(leaf1.len() as u64).to_le_bytes());
    x.absorb(leaf0, leaf1);
    x.finalize::<TREE_LEAF_DIGEST_BYTES>()
}

/// Eight-way Keccak-f[1600] and SHAKE256 tree leaves on x86-64 with AVX-512F.
///
/// State lane `i` of all eight instances lives in one 512-bit register (instance `k` in 64-bit
/// element `k`). Theta uses three-input XOR (`vpternlogq 0x96`), chi uses `a ^ (!b & c)`
/// (`vpternlogq 0xD2`), and rho uses `vprolq`. No data-dependent branches or memory indices.
#[cfg(target_arch = "x86_64")]
mod keccak_avx512 {
    use super::{RC, SHAKE256_RATE, TREE_LEAF_DIGEST_BYTES};
    use core::arch::x86_64::*;

    /// One Keccak-f[1600] round sequence over 25 vector lanes `$a` with the intrinsics of one
    /// vector width: `$xor` (2-input XOR), `$rol` (rotate by immediate), `$tern` (ternary logic)
    /// and `$set1` (broadcast a 64-bit constant).
    macro_rules! keccak_rounds {
        ($a:ident, $xor:ident, $rol:ident, $tern:ident, $set1:ident) => {
            for &rc in RC.iter() {
                // Theta.
                let c0 = $tern::<0x96>($tern::<0x96>($a[0], $a[5], $a[10]), $a[15], $a[20]);
                let c1 = $tern::<0x96>($tern::<0x96>($a[1], $a[6], $a[11]), $a[16], $a[21]);
                let c2 = $tern::<0x96>($tern::<0x96>($a[2], $a[7], $a[12]), $a[17], $a[22]);
                let c3 = $tern::<0x96>($tern::<0x96>($a[3], $a[8], $a[13]), $a[18], $a[23]);
                let c4 = $tern::<0x96>($tern::<0x96>($a[4], $a[9], $a[14]), $a[19], $a[24]);
                let d0 = $xor(c4, $rol::<1>(c1));
                let d1 = $xor(c0, $rol::<1>(c2));
                let d2 = $xor(c1, $rol::<1>(c3));
                let d3 = $xor(c2, $rol::<1>(c4));
                let d4 = $xor(c3, $rol::<1>(c0));
                // Rho and pi: b[PI[i]] = rotl(a[i] ^ d[i % 5], RHO[i]).
                let b0 = $xor($a[0], d0);
                let b10 = $rol::<1>($xor($a[1], d1));
                let b20 = $rol::<62>($xor($a[2], d2));
                let b5 = $rol::<28>($xor($a[3], d3));
                let b15 = $rol::<27>($xor($a[4], d4));
                let b16 = $rol::<36>($xor($a[5], d0));
                let b1 = $rol::<44>($xor($a[6], d1));
                let b11 = $rol::<6>($xor($a[7], d2));
                let b21 = $rol::<55>($xor($a[8], d3));
                let b6 = $rol::<20>($xor($a[9], d4));
                let b7 = $rol::<3>($xor($a[10], d0));
                let b17 = $rol::<10>($xor($a[11], d1));
                let b2 = $rol::<43>($xor($a[12], d2));
                let b12 = $rol::<25>($xor($a[13], d3));
                let b22 = $rol::<39>($xor($a[14], d4));
                let b23 = $rol::<41>($xor($a[15], d0));
                let b8 = $rol::<45>($xor($a[16], d1));
                let b18 = $rol::<15>($xor($a[17], d2));
                let b3 = $rol::<21>($xor($a[18], d3));
                let b13 = $rol::<8>($xor($a[19], d4));
                let b14 = $rol::<18>($xor($a[20], d0));
                let b24 = $rol::<2>($xor($a[21], d1));
                let b9 = $rol::<61>($xor($a[22], d2));
                let b19 = $rol::<56>($xor($a[23], d3));
                let b4 = $rol::<14>($xor($a[24], d4));
                // Chi: a ^ (!b & c) is ternary-logic function 0xD2.
                $a[0] = $tern::<0xD2>(b0, b1, b2);
                $a[1] = $tern::<0xD2>(b1, b2, b3);
                $a[2] = $tern::<0xD2>(b2, b3, b4);
                $a[3] = $tern::<0xD2>(b3, b4, b0);
                $a[4] = $tern::<0xD2>(b4, b0, b1);
                $a[5] = $tern::<0xD2>(b5, b6, b7);
                $a[6] = $tern::<0xD2>(b6, b7, b8);
                $a[7] = $tern::<0xD2>(b7, b8, b9);
                $a[8] = $tern::<0xD2>(b8, b9, b5);
                $a[9] = $tern::<0xD2>(b9, b5, b6);
                $a[10] = $tern::<0xD2>(b10, b11, b12);
                $a[11] = $tern::<0xD2>(b11, b12, b13);
                $a[12] = $tern::<0xD2>(b12, b13, b14);
                $a[13] = $tern::<0xD2>(b13, b14, b10);
                $a[14] = $tern::<0xD2>(b14, b10, b11);
                $a[15] = $tern::<0xD2>(b15, b16, b17);
                $a[16] = $tern::<0xD2>(b16, b17, b18);
                $a[17] = $tern::<0xD2>(b17, b18, b19);
                $a[18] = $tern::<0xD2>(b18, b19, b15);
                $a[19] = $tern::<0xD2>(b19, b15, b16);
                $a[20] = $tern::<0xD2>(b20, b21, b22);
                $a[21] = $tern::<0xD2>(b21, b22, b23);
                $a[22] = $tern::<0xD2>(b22, b23, b24);
                $a[23] = $tern::<0xD2>(b23, b24, b20);
                $a[24] = $tern::<0xD2>(b24, b20, b21);
                // Iota.
                $a[0] = $xor($a[0], $set1(rc as i64));
            }
        };
    }

    /// Apply Keccak-f[1600] to eight states held lane-sliced in `s`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f1600_x8(s: &mut [__m512i; 25]) {
        let mut a = *s;
        keccak_rounds!(a, _mm512_xor_si512, _mm512_rol_epi64, _mm512_ternarylogic_epi64, _mm512_set1_epi64);
        *s = a;
    }

    /// Apply Keccak-f[1600] to one state with each lane in the low half of a 128-bit register
    /// (AVX-512VL ternary logic and rotates on the short vector form).
    #[target_feature(enable = "avx512f,avx512vl")]
    pub(super) unsafe fn f1600_x1(s: &mut [u64; 25]) {
        let mut a: [__m128i; 25] = core::array::from_fn(|i| _mm_cvtsi64_si128(s[i] as i64));
        keccak_rounds!(a, _mm_xor_si128, _mm_rol_epi64, _mm_ternarylogic_epi64, _mm_set1_epi64x);
        for (dst, v) in s.iter_mut().zip(a.iter()) {
            *dst = _mm_cvtsi128_si64(*v) as u64;
        }
    }

    const RATE_LANES: usize = SHAKE256_RATE / 8;

    /// XOR one rate block per instance, taken from `blocks[k][0..SHAKE256_RATE]`, into `st`.
    #[target_feature(enable = "avx512f")]
    unsafe fn xor_blocks(st: &mut [__m512i; 25], blocks: &[[u8; SHAKE256_RATE]; 8]) {
        let mut w = [[0u64; 8]; RATE_LANES];
        for (k, blk) in blocks.iter().enumerate() {
            for (lane, row) in w.iter_mut().enumerate() {
                row[k] = u64::from_le_bytes(blk[8 * lane..8 * lane + 8].try_into().unwrap());
            }
        }
        for (lane, row) in w.iter().enumerate() {
            let v = _mm512_loadu_si512(row.as_ptr() as *const _);
            st[lane] = _mm512_xor_si512(st[lane], v);
        }
    }

    /// SHAKE256 of `prefix[k] || data[lo[k] .. lo[k] + len]` for eight instances whose prefixes
    /// have the same length, truncated to `TREE_LEAF_DIGEST_BYTES` bytes each.
    ///
    /// Requires `prefix_len + len >= 2 * SHAKE256_RATE` and `lo[k] + len <= data.len()`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn shake256_prefixed_x8(
        prefixes: &[Vec<u8>; 8],
        data: &[u8],
        lo: [usize; 8],
        len: usize,
    ) -> [[u8; TREE_LEAF_DIGEST_BYTES]; 8] {
        const R: usize = SHAKE256_RATE;
        let p = prefixes[0].len();
        debug_assert!(prefixes.iter().all(|x| x.len() == p));
        let total = p + len;
        assert!(total >= 2 * R, "shake256_prefixed_x8 needs at least two rate blocks");
        for &l in &lo {
            assert!(l + len <= data.len(), "leaf range out of bounds");
        }
        // Stream byte `o` of instance `k`.
        let byte_at = |k: usize, o: usize| -> u8 {
            if o < p {
                prefixes[k][o]
            } else {
                data[lo[k] + o - p]
            }
        };
        let mut st = [_mm512_setzero_si512(); 25];
        let mut blocks = [[0u8; R]; 8];
        let full = total / R;
        // Blocks that touch the prefix are assembled byte by byte.
        let head = p.div_ceil(R).min(full);
        for j in 0..head {
            for (k, blk) in blocks.iter_mut().enumerate() {
                for (i, b) in blk.iter_mut().enumerate() {
                    *b = byte_at(k, j * R + i);
                }
            }
            xor_blocks(&mut st, &blocks);
            f1600_x8(&mut st);
        }
        // Blocks entirely inside the leaf data: gather lane words of the eight leaves.
        let base = data.as_ptr() as *const i64;
        let lo_v = _mm512_set_epi64(
            lo[7] as i64,
            lo[6] as i64,
            lo[5] as i64,
            lo[4] as i64,
            lo[3] as i64,
            lo[2] as i64,
            lo[1] as i64,
            lo[0] as i64,
        );
        for j in head..full {
            let off0 = (j * R - p) as i64;
            for (lane, sl) in st.iter_mut().enumerate().take(RATE_LANES) {
                let idx = _mm512_add_epi64(lo_v, _mm512_set1_epi64(off0 + 8 * lane as i64));
                // SAFETY: every gathered 8-byte word lies inside `data` (the block ends at or
                // before stream byte `total`, i.e. leaf byte `len`).
                let v = _mm512_i64gather_epi64::<1>(idx, base);
                *sl = _mm512_xor_si512(*sl, v);
            }
            f1600_x8(&mut st);
        }
        // Final partial block with SHAKE padding (0x1F ... 0x80).
        let tail = total - full * R;
        for (k, blk) in blocks.iter_mut().enumerate() {
            for (i, b) in blk.iter_mut().enumerate() {
                *b = if i < tail { byte_at(k, full * R + i) } else { 0 };
            }
            blk[tail] ^= 0x1f;
            blk[R - 1] ^= 0x80;
        }
        xor_blocks(&mut st, &blocks);
        f1600_x8(&mut st);
        let mut out = [[0u8; TREE_LEAF_DIGEST_BYTES]; 8];
        for lane in 0..TREE_LEAF_DIGEST_BYTES / 8 {
            let mut w = [0u64; 8];
            _mm512_storeu_si512(w.as_mut_ptr() as *mut _, st[lane]);
            for (k, o) in out.iter_mut().enumerate() {
                o[8 * lane..8 * lane + 8].copy_from_slice(&w[k].to_le_bytes());
            }
        }
        out
    }
}

/// Whether tree leaves are hashed eight at a time with the AVX-512 Keccak (`STELE_KECCAK_X8`,
/// default on where AVX-512F dispatch is allowed; `=0` uses one leaf at a time). Digests are
/// identical either way.
#[cfg(target_arch = "x86_64")]
fn keccak_x8_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    // `avx512_allowed()` first and outside the cache: it is a compile-time `false` on AVX2-tier
    // builds, so the AVX-512 kernels are dropped from those binaries.
    crate::simd::avx512_allowed()
        && *ON.get_or_init(|| !matches!(std::env::var("STELE_KECCAK_X8").ok().as_deref(), Some("0")))
}

/// Domain-separated prefix of leaf `leaf_idx` (everything absorbed before the leaf bytes).
#[cfg(target_arch = "x86_64")]
fn tree_leaf_prefix(domain: &[u8], leaf_idx: u64, leaf_len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(TREE_LEAF_TAG.len() + domain.len() + 32);
    v.extend_from_slice(TREE_LEAF_TAG);
    v.extend_from_slice(&(domain.len() as u64).to_le_bytes());
    v.extend_from_slice(domain);
    v.extend_from_slice(&(TREE_LEAF_BYTES as u64).to_le_bytes());
    v.extend_from_slice(&leaf_idx.to_le_bytes());
    v.extend_from_slice(&(leaf_len as u64).to_le_bytes());
    v
}

/// Hash leaves `first .. first + dst.len()` (`dst.len() <= 8`, equal leaf lengths) with the
/// eight-way AVX-512 Keccak; unused instances repeat the first leaf and are discarded.
#[cfg(target_arch = "x86_64")]
fn hash_tree_leaves_x8(domain: &[u8], data: &[u8], first: usize, dst: &mut [[u8; TREE_LEAF_DIGEST_BYTES]]) {
    debug_assert!(!dst.is_empty() && dst.len() <= 8);
    let (lo0, hi0) = tree_leaf_range(first, data.len());
    let len = hi0 - lo0;
    let n = dst.len();
    let prefixes: [Vec<u8>; 8] =
        std::array::from_fn(|k| tree_leaf_prefix(domain, (first + k.min(n - 1)) as u64, len));
    let lo: [usize; 8] = std::array::from_fn(|k| tree_leaf_range(first + k.min(n - 1), data.len()).0);
    // SAFETY: callers check `keccak_x8_enabled()` (AVX-512F available and allowed).
    let out = unsafe { keccak_avx512::shake256_prefixed_x8(&prefixes, data, lo, len) };
    dst.copy_from_slice(&out[..n]);
}

/// Four-way SHAKE256 tree leaves on x86-64 with AVX2, through the vendored AVX2 four-way
/// Keccak-f[1600] permutation (state lane `i` of the four instances in one 256-bit register).
#[cfg(all(target_arch = "x86_64", mldsa_avx2))]
mod keccak_avx2x4 {
    use super::{RC, SHAKE256_RATE, TREE_LEAF_DIGEST_BYTES};
    use core::arch::x86_64::*;

    extern "C" {
        /// `s`: 25 32-byte-aligned 256-bit lanes (instance `k` in 64-bit element `k`).
        fn pqcrystals_dilithium_fips202x4_avx2_f1600x4(s: *mut u64, rc: *const u64);
    }

    const RATE_LANES: usize = SHAKE256_RATE / 8;

    /// Four-way Keccak-f[1600] on the 25 state lanes `st`.
    #[inline]
    pub(super) unsafe fn f1600_x4(st: &mut [__m256i; 25]) {
        // SAFETY: `st` holds 25 lanes and `RC` the 24 round constants the routine reads.
        unsafe { pqcrystals_dilithium_fips202x4_avx2_f1600x4(st.as_mut_ptr() as *mut u64, RC.as_ptr()) }
    }

    /// XOR one rate block per instance, taken from `blocks[k][0..SHAKE256_RATE]`, into `st`.
    #[target_feature(enable = "avx2")]
    unsafe fn xor_blocks(st: &mut [__m256i; 25], blocks: &[[u8; SHAKE256_RATE]; 4]) {
        let w = |k: usize, lane: usize| -> i64 {
            i64::from_le_bytes(blocks[k][8 * lane..8 * lane + 8].try_into().unwrap())
        };
        for (lane, sl) in st.iter_mut().enumerate().take(RATE_LANES) {
            let v = _mm256_set_epi64x(w(3, lane), w(2, lane), w(1, lane), w(0, lane));
            *sl = _mm256_xor_si256(*sl, v);
        }
    }

    /// SHAKE256 of `prefix[k] || data[lo[k] .. lo[k] + len]` for four instances whose prefixes
    /// have the same length, truncated to `TREE_LEAF_DIGEST_BYTES` bytes each.
    ///
    /// Requires `prefix_len + len >= 2 * SHAKE256_RATE` and `lo[k] + len <= data.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn shake256_prefixed_x4(
        prefixes: &[Vec<u8>; 4],
        data: &[u8],
        lo: [usize; 4],
        len: usize,
    ) -> [[u8; TREE_LEAF_DIGEST_BYTES]; 4] {
        const R: usize = SHAKE256_RATE;
        let p = prefixes[0].len();
        debug_assert!(prefixes.iter().all(|x| x.len() == p));
        let total = p + len;
        assert!(total >= 2 * R, "shake256_prefixed_x4 needs at least two rate blocks");
        for &l in &lo {
            assert!(l + len <= data.len(), "leaf range out of bounds");
        }
        let byte_at = |k: usize, o: usize| -> u8 {
            if o < p {
                prefixes[k][o]
            } else {
                data[lo[k] + o - p]
            }
        };
        let mut st = [_mm256_setzero_si256(); 25];
        let mut blocks = [[0u8; R]; 4];
        let full = total / R;
        // Blocks that touch the prefix are assembled byte by byte.
        let head = p.div_ceil(R).min(full);
        for j in 0..head {
            for (k, blk) in blocks.iter_mut().enumerate() {
                for (i, b) in blk.iter_mut().enumerate() {
                    *b = byte_at(k, j * R + i);
                }
            }
            xor_blocks(&mut st, &blocks);
            f1600_x4(&mut st);
        }
        // Blocks entirely inside the leaf data: one 64-bit word per leaf and lane.
        let base = data.as_ptr();
        for j in head..full {
            let off0 = j * R - p;
            for (lane, sl) in st.iter_mut().enumerate().take(RATE_LANES) {
                let o = off0 + 8 * lane;
                // SAFETY: every word lies inside `data` (the block ends at or before stream byte
                // `total`, i.e. leaf byte `len`, and `lo[k] + len <= data.len()`).
                let rd = |k: usize| unsafe {
                    i64::from_le(core::ptr::read_unaligned(base.add(lo[k] + o) as *const i64))
                };
                let v = _mm256_set_epi64x(rd(3), rd(2), rd(1), rd(0));
                *sl = _mm256_xor_si256(*sl, v);
            }
            f1600_x4(&mut st);
        }
        // Final partial block with SHAKE padding (0x1F ... 0x80).
        let tail = total - full * R;
        for (k, blk) in blocks.iter_mut().enumerate() {
            for (i, b) in blk.iter_mut().enumerate() {
                *b = if i < tail { byte_at(k, full * R + i) } else { 0 };
            }
            blk[tail] ^= 0x1f;
            blk[R - 1] ^= 0x80;
        }
        xor_blocks(&mut st, &blocks);
        f1600_x4(&mut st);
        let mut out = [[0u8; TREE_LEAF_DIGEST_BYTES]; 4];
        for lane in 0..TREE_LEAF_DIGEST_BYTES / 8 {
            let mut w = [0u64; 4];
            _mm256_storeu_si256(w.as_mut_ptr() as *mut _, st[lane]);
            for (k, o) in out.iter_mut().enumerate() {
                o[8 * lane..8 * lane + 8].copy_from_slice(&w[k].to_le_bytes());
            }
        }
        out
    }
}

/// Whether the four-way AVX2 Keccak hashes tree leaves where the eight-way AVX-512 form is
/// not used (`STELE_KECCAK_X4=0` keeps one leaf at a time).
#[cfg(target_arch = "x86_64")]
fn keccak_x4_enabled() -> bool {
    #[cfg(mldsa_avx2)]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        crate::simd::avx2_allowed()
            && *ON.get_or_init(|| !matches!(std::env::var("STELE_KECCAK_X4").ok().as_deref(), Some("0")))
    }
    #[cfg(not(mldsa_avx2))]
    {
        false
    }
}

/// Hash leaves `first .. first + dst.len()` (`dst.len() <= 4`, equal leaf lengths) with the
/// four-way AVX2 Keccak; unused instances repeat the first leaf and are discarded.
#[cfg(all(target_arch = "x86_64", mldsa_avx2))]
fn hash_tree_leaves_x4(domain: &[u8], data: &[u8], first: usize, dst: &mut [[u8; TREE_LEAF_DIGEST_BYTES]]) {
    debug_assert!(!dst.is_empty() && dst.len() <= 4);
    let (lo0, hi0) = tree_leaf_range(first, data.len());
    let len = hi0 - lo0;
    let n = dst.len();
    let prefixes: [Vec<u8>; 4] =
        std::array::from_fn(|k| tree_leaf_prefix(domain, (first + k.min(n - 1)) as u64, len));
    let lo: [usize; 4] = std::array::from_fn(|k| tree_leaf_range(first + k.min(n - 1), data.len()).0);
    // SAFETY: callers check `keccak_x4_enabled()` (AVX2 available and allowed).
    let out = unsafe { keccak_avx2x4::shake256_prefixed_x4(&prefixes, data, lo, len) };
    dst.copy_from_slice(&out[..n]);
}

/// Deterministic parallel SHAKE256 tree hash of `data` into `OUT` bytes.
///
/// Splits `data` into fixed 1 MiB (`TREE_LEAF_BYTES`) leaves, hashes each leaf independently
/// with SHAKE256 under `TREE_LEAF_TAG` binding `domain`, `TREE_LEAF_BYTES`, the 0-based leaf
/// index, and the leaf byte length, then hashes the concatenated 64-byte leaf digests under
/// `TREE_ROOT_TAG` binding `domain`, total byte length, `TREE_LEAF_BYTES`, leaf count, and
/// output digest length `OUT`.
///
/// The output is strictly deterministic and independent of `threads`.
pub fn shake256_tree_hash<const OUT: usize>(
    domain: &[u8],
    data: &[u8],
    threads: usize,
) -> [u8; OUT] {
    let num_leaves = data.len().div_ceil(TREE_LEAF_BYTES);
    let mut leaf_digests = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; num_leaves];

    let workers = threads.max(1).min(num_leaves);
    #[cfg(target_arch = "x86_64")]
    let x8 = keccak_x8_enabled() && data.len() >= 2 * SHAKE256_RATE;
    #[cfg(not(target_arch = "x86_64"))]
    let x8 = false;
    #[cfg(target_arch = "x86_64")]
    let x4 = !x8 && keccak_x4_enabled() && data.len() >= 2 * SHAKE256_RATE;
    #[cfg(not(target_arch = "x86_64"))]
    let x4 = false;
    if x4 {
        // Jobs of up to four full leaves for the four-way AVX2 Keccak, as for the eight-way form.
        #[cfg(all(target_arch = "x86_64", mldsa_avx2))]
        {
            let full = data.len() / TREE_LEAF_BYTES;
            let mut items = Vec::with_capacity(full.div_ceil(4) + 1);
            let mut rest = leaf_digests.as_mut_slice();
            let mut start = 0usize;
            while start < num_leaves {
                let count = if start < full { (full - start).min(4) } else { 1 };
                let (job, tail) = rest.split_at_mut(count);
                rest = tail;
                items.push((start, job));
                start += count;
            }
            crate::pool::par_for_each(threads.max(1), items, |_, (lo, job)| {
                let (a, b) = tree_leaf_range(lo, data.len());
                if b - a >= 2 * SHAKE256_RATE {
                    hash_tree_leaves_x4(domain, data, lo, job);
                } else {
                    hash_tree_leaves(domain, data, lo, job);
                }
            });
        }
    } else if x8 {
        // Jobs of up to eight full leaves (equal lengths) for the eight-way Keccak; a shorter
        // last leaf is its own job. Each job writes its own digests, so the result does not
        // depend on the thread count.
        #[cfg(target_arch = "x86_64")]
        {
            let full = data.len() / TREE_LEAF_BYTES;
            let mut items = Vec::with_capacity(full.div_ceil(8) + 1);
            let mut rest = leaf_digests.as_mut_slice();
            let mut start = 0usize;
            while start < num_leaves {
                let count = if start < full { (full - start).min(8) } else { 1 };
                let (job, tail) = rest.split_at_mut(count);
                rest = tail;
                items.push((start, job));
                start += count;
            }
            crate::pool::par_for_each(threads.max(1), items, |_, (lo, job)| {
                let (a, b) = tree_leaf_range(lo, data.len());
                if b - a >= 2 * SHAKE256_RATE {
                    hash_tree_leaves_x8(domain, data, lo, job);
                } else {
                    hash_tree_leaves(domain, data, lo, job);
                }
            });
        }
    } else if workers <= 1 {
        hash_tree_leaves(domain, data, 0, &mut leaf_digests);
    } else {
        let base = num_leaves / workers;
        let rem = num_leaves % workers;
        let mut items = Vec::with_capacity(workers);
        let mut rest = leaf_digests.as_mut_slice();
        let mut start_leaf = 0usize;
        for tid in 0..workers {
            let count = base + usize::from(tid < rem);
            let (dst_slice, tail) = rest.split_at_mut(count);
            rest = tail;
            items.push((start_leaf, dst_slice));
            start_leaf += count;
        }
        debug_assert!(rest.is_empty());
        debug_assert_eq!(start_leaf, num_leaves);
        crate::pool::par_for_each(workers, items, |_, (lo, dst_slice)| {
            hash_tree_leaves(domain, data, lo, dst_slice);
        });
    }

    let mut root = Shake256::new();
    root.absorb(TREE_ROOT_TAG);
    root.absorb(&(domain.len() as u64).to_le_bytes());
    root.absorb(domain);
    root.absorb(&(data.len() as u64).to_le_bytes());
    root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
    root.absorb(&(num_leaves as u64).to_le_bytes());
    root.absorb(&(OUT as u64).to_le_bytes());
    for d in &leaf_digests {
        root.absorb(d);
    }
    let mut out = [0u8; OUT];
    root.squeeze(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn shake128(data: &[u8], out_len: usize) -> Vec<u8> {
        let mut xof = Shake128::new();
        xof.absorb(data);
        let mut out = vec![0u8; out_len];
        xof.squeeze(&mut out);
        out
    }

    fn shake256(data: &[u8], out_len: usize) -> Vec<u8> {
        let mut xof = Shake256::new();
        xof.absorb(data);
        let mut out = vec![0u8; out_len];
        xof.squeeze(&mut out);
        out
    }

    #[test]
    fn shake128_kats_and_streaming() {
        // Official NIST FIPS 202 SHAKE128("") 256-bit and multi-block (200 B > 168 B rate) outputs
        let expected_32 = "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26";
        assert_eq!(to_hex(&shake128(b"", 32)), expected_32);
        let expected_200 = concat!(
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26",
            "3cb1eea988004b93103cfb0aeefd2a686e01fa4a58e8a3639ca8a1e3f9ae57e2",
            "35b8cc873c23dc62b8d260169afa2f75ab916a58d974918835d25e6a435085b2",
            "badfd6dfaac359a5efbb7bcc4b59d538df9a04302e10c8bc1cbf1a0b3a5120ea",
            "17cda7cfad765f5623474d368ccca8af0007cd9f5e4c849f167a580b14aabdef",
            "aee7eef47cb0fca9767be1fda69419dfb927e9df07348b196691abaeb580b32d",
            "ef58538b8d23f877"
        );
        assert_eq!(to_hex(&shake128(b"", 200)), expected_200);

        // Official NIST FIPS 202 SHAKE128("abc") 256-bit and 512-bit outputs
        let expected_abc_32 = "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8";
        assert_eq!(to_hex(&shake128(b"abc", 32)), expected_abc_32);
        let expected_abc_64 = concat!(
            "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8",
            "44c50af32acd3f2cdd066568706f509bc1bdde58295dae3f891a9a0fca578378"
        );
        assert_eq!(to_hex(&shake128(b"abc", 64)), expected_abc_64);

        // Rate-boundary and multi-block KATs
        let cases: &[(usize, &str)] = &[
            (167, "10d74e38fa638413b01be4294d87406e81e520f0df799c984c8b1c2d3caf8a45"),
            (168, "9b14a44a55e8e77e913a7fe24b54d70b42673b92e06487abd1e009a50a96ddf9"),
            (169, "039f02a25fb688999885c0aa908d4e4374e406ecedeb1038ac6c9765eb2dafc7"),
        ];
        for &(len, expected) in cases {
            let input: Vec<u8> = (0..len).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
            assert_eq!(to_hex(&shake128(&input, 32)), expected, "len={len}");
        }
        let long_in: Vec<u8> = (0..200u8).collect();
        let expected_long = concat!(
            "0c4234ca1e31801ae606f8b8d8e0665c66f42a21d601c2681858a92c79ad5d69",
            "e143c3b1393dd894e7abd5621b0d877f3573a34245e6b911f671081664a5fa53",
            "f778886cb56bdba60b2e8d21bd5b68b2f03f7db45fab8bec05d5869227359673",
            "93f6c99991150acb1dcbfe12e54793975742408b347feedeabfeb77f9bbc70f3",
            "b14024309f530cc8919ed69e58b9b8ece0cf40db1b7a33d1329885e9ca4004b1",
            "fba4bad349b3f98d635b9775fc9cb1027c1e431756302e109614ff269d8415f4",
            "3b504fbdff98605f"
        );
        assert_eq!(to_hex(&shake128(&long_in, 200)), expected_long);

        // Streaming absorb/squeeze equivalence
        let input: Vec<u8> = (0..520).map(|i| ((i * 31 + 3) & 0xff) as u8).collect();
        let full = shake128(&input, 400);
        for absorb_step in [1usize, 7, 16, 167, 168, 169] {
            for squeeze_step in [1usize, 5, 16, 167, 168, 169] {
                let mut xof = Shake128::new();
                for chunk in input.chunks(absorb_step) {
                    xof.absorb(chunk);
                }
                let mut out = vec![0u8; 400];
                for chunk in out.chunks_mut(squeeze_step) {
                    xof.squeeze(chunk);
                }
                assert_eq!(out, full, "absorb_step={absorb_step}, squeeze_step={squeeze_step}");
            }
        }
    }

    #[test]
    fn shake256_kats_and_streaming() {
        // Official NIST FIPS 202 SHAKE256("") 256-bit, 512-bit, and multi-block outputs
        let expected_32 = "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f";
        assert_eq!(to_hex(&shake256(b"", 32)), expected_32);
        let expected_64 = concat!(
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f",
            "d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
        );
        assert_eq!(to_hex(&shake256(b"", 64)), expected_64);
        let expected_200 = concat!(
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f",
            "d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be",
            "141e96616fb13957692cc7edd0b45ae3dc07223c8e92937bef84bc0eab862853",
            "349ec75546f58fb7c2775c38462c5010d846c185c15111e595522a6bcd16cf86",
            "f3d122109e3b1fdd943b6aec468a2d621a7c06c6a957c62b54dafc3be87567d6",
            "77231395f6147293b68ceab7a9e0c58d864e8efde4e1b9a46cbe854713672f5c",
            "aaae314ed9083dab"
        );
        assert_eq!(to_hex(&shake256(b"", 200)), expected_200);

        // Official NIST FIPS 202 SHAKE256("abc") 256-bit and 512-bit outputs
        let expected_abc_32 = "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739";
        assert_eq!(to_hex(&shake256(b"abc", 32)), expected_abc_32);
        let expected_abc_64 = concat!(
            "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739",
            "d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4"
        );
        assert_eq!(to_hex(&shake256(b"abc", 64)), expected_abc_64);

        // Rate-boundary and multi-block KATs
        let cases: &[(usize, &str)] = &[
            (135, "704e04707207ff2dcd53b4501db0052406f89d0399e2464808a62376574c56b2"),
            (136, "f3235707d7230cb99d7ba88ff6aeebbff25bfe6e58586f09ea94c316cf86cb09"),
            (137, "b67b79acf69c41dc5fb1e4638a88550ee9c27ab1f2b6dc48e3ca9def6e6fc971"),
        ];
        for &(len, expected) in cases {
            let input: Vec<u8> = (0..len).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
            assert_eq!(to_hex(&shake256(&input, 32)), expected, "len={len}");
        }
        let long_in: Vec<u8> = (0..200u8).collect();
        let expected_long = concat!(
            "4ee1ca03272b05d3bfb1e1c79a967f823b9fc5e4bb3987b1ba9e9cb5afb07a5e",
            "e3a07fbd457a94364964a841e7f466e5a022e21ab7f673c18ba98cdb1d5aecfa",
            "e62268b068f1e4bf9ee9853bcce08dcd491c629aa218b60d3d453e83a554eb17",
            "6cfef9729e99ff3a8127c49e3c3cf19ad26018ed796fedce98c5f867ec2bacbd",
            "b8012cc52b76e6d24a80fa3692d02a03634b34b2fb336232e4c027dca0cc4bd0",
            "3a01f1cec8c35ad0e51687fad4e18ebc23a75851d466979d59db7391b61702a7",
            "fc85a1162bdbaaea"
        );
        assert_eq!(to_hex(&shake256(&long_in, 200)), expected_long);

        // Streaming absorb/squeeze equivalence
        let input: Vec<u8> = (0..520).map(|i| ((i * 31 + 3) & 0xff) as u8).collect();
        let full = shake256(&input, 400);
        for absorb_step in [1usize, 7, 16, 135, 136, 137] {
            for squeeze_step in [1usize, 5, 16, 135, 136, 137] {
                let mut xof = Shake256::new();
                for chunk in input.chunks(absorb_step) {
                    xof.absorb(chunk);
                }
                let mut out = vec![0u8; 400];
                for chunk in out.chunks_mut(squeeze_step) {
                    xof.squeeze(chunk);
                }
                assert_eq!(out, full, "absorb_step={absorb_step}, squeeze_step={squeeze_step}");
            }
        }
    }

    /// The dispatched single-state permutation (assembly on AArch64) must match the portable
    /// Keccak bit for bit on random states.
    #[test]
    fn keccak_f1600_matches_portable() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..256 {
            let mut a = [0u64; 25];
            for w in a.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *w = seed;
            }
            let mut b = a;
            keccak_f1600(&mut a);
            keccak_f1600_portable(&mut b);
            assert_eq!(a, b);
        }
    }

    /// The eight-way AVX-512 permutation, prefixed SHAKE256 and tree leaves match the portable
    /// Keccak bit for bit (random states; prefix lengths around block boundaries; leaf counts that
    /// are not multiples of eight; a short last leaf).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn keccak_avx512_x8_matches_portable() {
        use core::arch::x86_64::*;
        if !crate::simd::avx512_allowed() {
            eprintln!("keccak_avx512_x8_matches_portable: AVX-512F not allowed, skipped");
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..32 {
            let mut lanes = [[0u64; 8]; 25];
            for l in lanes.iter_mut() {
                for w in l.iter_mut() {
                    *w = next();
                }
            }
            // SAFETY: AVX-512F availability checked above.
            let got = unsafe {
                let mut st: [__m512i; 25] =
                    std::array::from_fn(|i| _mm512_loadu_si512(lanes[i].as_ptr() as *const _));
                keccak_avx512::f1600_x8(&mut st);
                let mut o = [[0u64; 8]; 25];
                for i in 0..25 {
                    _mm512_storeu_si512(o[i].as_mut_ptr() as *mut _, st[i]);
                }
                o
            };
            for k in 0..8 {
                let mut a: [u64; 25] = std::array::from_fn(|i| lanes[i][k]);
                keccak_f1600_portable(&mut a);
                for i in 0..25 {
                    assert_eq!(got[i][k], a[i], "lane {i} instance {k}");
                }
            }
        }
        let data: Vec<u8> = (0..4096).map(|_| next() as u8).collect();
        for &p in &[0usize, 1, 7, 8, 63, 70, 135, 136, 137, 271, 272, 300] {
            for &len in &[272usize, 273, 400, 407, 408, 544, 1000, 1231] {
                if p + len < 2 * SHAKE256_RATE {
                    continue;
                }
                let prefixes: [Vec<u8>; 8] =
                    std::array::from_fn(|k| (0..p).map(|i| (i * 31 + k * 7 + p) as u8).collect());
                let lo: [usize; 8] = std::array::from_fn(|k| 13 * k + (k % 3));
                // SAFETY: AVX-512F availability checked above.
                let got = unsafe { keccak_avx512::shake256_prefixed_x8(&prefixes, &data, lo, len) };
                for k in 0..8 {
                    let mut x = Shake256::new();
                    x.absorb(&prefixes[k]);
                    x.absorb(&data[lo[k]..lo[k] + len]);
                    let mut want = [0u8; TREE_LEAF_DIGEST_BYTES];
                    x.squeeze(&mut want);
                    assert_eq!(got[k], want, "p={p} len={len} k={k}");
                }
            }
        }
        // Whole tree hash: x8 jobs against the one-leaf-at-a-time reference.
        let big: Vec<u8> = (0..(11 * TREE_LEAF_BYTES + 777)).map(|i| (i as u64 * 0x9e37) as u8).collect();
        for &n in &[TREE_LEAF_BYTES / 2, 3 * TREE_LEAF_BYTES, 9 * TREE_LEAF_BYTES + 5, big.len()] {
            let d = &big[..n];
            let leaves = n.div_ceil(TREE_LEAF_BYTES);
            let mut want = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; leaves];
            for (i, w) in want.iter_mut().enumerate() {
                let (a, b) = tree_leaf_range(i, n);
                *w = hash_tree_leaf(b"x8-test", i as u64, &d[a..b]);
            }
            let mut got = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; leaves];
            let mut start = 0;
            while start < leaves {
                let cnt = (leaves - start).min(8);
                let (a, b) = tree_leaf_range(start + cnt - 1, n);
                let (a0, b0) = tree_leaf_range(start, n);
                let cnt = if b - a == b0 - a0 { cnt } else { cnt - 1 };
                if cnt == 0 || b0 - a0 < 2 * SHAKE256_RATE {
                    hash_tree_leaves(b"x8-test", d, start, &mut got[start..start + 1]);
                    start += 1;
                    continue;
                }
                hash_tree_leaves_x8(b"x8-test", d, start, &mut got[start..start + cnt]);
                start += cnt;
            }
            assert_eq!(got, want, "n={n}");
        }
    }

    /// The four-way AVX2 prefixed SHAKE256 and tree leaves match the portable Keccak bit for bit
    /// (prefix lengths around block boundaries; leaf counts that are not multiples of four; a
    /// short last leaf).
    #[cfg(all(target_arch = "x86_64", mldsa_avx2))]
    #[test]
    fn keccak_avx2_x4_matches_portable() {
        if !crate::simd::avx2_allowed() {
            eprintln!("keccak_avx2_x4_matches_portable: AVX2 not allowed, skipped");
            return;
        }
        let data: Vec<u8> = (0..4096u64).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 7) as u8).collect();
        for &p in &[0usize, 1, 7, 8, 63, 70, 135, 136, 137, 271, 272, 300] {
            for &len in &[272usize, 273, 400, 407, 408, 544, 1000, 1231] {
                if p + len < 2 * SHAKE256_RATE {
                    continue;
                }
                let prefixes: [Vec<u8>; 4] =
                    std::array::from_fn(|k| (0..p).map(|i| (i * 31 + k * 7 + p) as u8).collect());
                let lo: [usize; 4] = std::array::from_fn(|k| 13 * k + (k % 3));
                // SAFETY: AVX2 availability checked above.
                let got = unsafe { keccak_avx2x4::shake256_prefixed_x4(&prefixes, &data, lo, len) };
                for k in 0..4 {
                    let mut x = Shake256::new();
                    x.absorb(&prefixes[k]);
                    x.absorb(&data[lo[k]..lo[k] + len]);
                    let mut want = [0u8; TREE_LEAF_DIGEST_BYTES];
                    x.squeeze(&mut want);
                    assert_eq!(got[k], want, "p={p} len={len} k={k}");
                }
            }
        }
        let big: Vec<u8> = (0..(6 * TREE_LEAF_BYTES + 777)).map(|i| (i as u64 * 0x9e37) as u8).collect();
        for &n in &[TREE_LEAF_BYTES / 2, 3 * TREE_LEAF_BYTES, 5 * TREE_LEAF_BYTES + 5, big.len()] {
            let d = &big[..n];
            let leaves = n.div_ceil(TREE_LEAF_BYTES);
            let mut want = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; leaves];
            for (i, w) in want.iter_mut().enumerate() {
                let (a, b) = tree_leaf_range(i, n);
                *w = hash_tree_leaf(b"x4-test", i as u64, &d[a..b]);
            }
            let mut got = vec![[0u8; TREE_LEAF_DIGEST_BYTES]; leaves];
            let mut start = 0;
            while start < leaves {
                let cnt = (leaves - start).min(4);
                let (a, b) = tree_leaf_range(start + cnt - 1, n);
                let (a0, b0) = tree_leaf_range(start, n);
                let cnt = if b - a == b0 - a0 { cnt } else { cnt - 1 };
                if cnt == 0 || b0 - a0 < 2 * SHAKE256_RATE {
                    hash_tree_leaves(b"x4-test", d, start, &mut got[start..start + 1]);
                    start += 1;
                    continue;
                }
                hash_tree_leaves_x4(b"x4-test", d, start, &mut got[start..start + cnt]);
                start += cnt;
            }
            assert_eq!(got, want, "n={n}");
            // The public entry point at several thread counts against the reference root.
            let mut root = Shake256::new();
            root.absorb(TREE_ROOT_TAG);
            root.absorb(&7u64.to_le_bytes());
            root.absorb(b"x4-test");
            root.absorb(&(n as u64).to_le_bytes());
            root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
            root.absorb(&(leaves as u64).to_le_bytes());
            root.absorb(&32u64.to_le_bytes());
            for w in &want {
                root.absorb(w);
            }
            let mut want_root = [0u8; 32];
            root.squeeze(&mut want_root);
            for th in [1usize, 3] {
                assert_eq!(shake256_tree_hash::<32>(b"x4-test", d, th), want_root, "n={n} th={th}");
            }
        }
    }

    /// The FEAT_SHA3 two-way permutation and sponge must match the portable Keccak bit for bit.
    /// Skipped on CPUs without FEAT_SHA3 (e.g. Neoverse-N1); exercised on Apple Silicon.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn keccak_sha3_x2_matches_portable() {
        if !keccak_sha3::available() {
            eprintln!("keccak_sha3_x2_matches_portable: FEAT_SHA3 not available, skipped");
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..64 {
            let mut s0 = [0u64; 25];
            let mut s1 = [0u64; 25];
            s0.iter_mut().chain(s1.iter_mut()).for_each(|w| *w = next());
            let mut st = [0u64; 50];
            for i in 0..25 {
                st[2 * i] = s0[i];
                st[2 * i + 1] = s1[i];
            }
            unsafe { keccak_sha3::f1600_x2(&mut st) };
            keccak_f1600(&mut s0);
            keccak_f1600(&mut s1);
            for i in 0..25 {
                assert_eq!(st[2 * i], s0[i], "state 0 lane {i}");
                assert_eq!(st[2 * i + 1], s1[i], "state 1 lane {i}");
            }
        }
        // Leaf hashing at every alignment of the prefix and several leaf lengths.
        for dom_len in 0..20usize {
            let domain: Vec<u8> = (0..dom_len).map(|i| (next() as u8) ^ i as u8).collect();
            for &len in &[0usize, 1, 7, 8, 135, 136, 137, 1000, 4099] {
                let l0: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let l1: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let (h0, h1) = hash_tree_leaf_x2(&domain, 5, &l0, 6, &l1);
                assert_eq!(h0, hash_tree_leaf(&domain, 5, &l0), "dom_len={dom_len} len={len}");
                assert_eq!(h1, hash_tree_leaf(&domain, 6, &l1), "dom_len={dom_len} len={len}");
            }
        }
    }

    #[test]
    fn shake256_tree_hash_deterministic_across_threads() {
        let domain = b"stele-tree-test-v1";
        let lengths = [
            0usize,
            1,
            137,
            TREE_LEAF_BYTES - 1,
            TREE_LEAF_BYTES,
            TREE_LEAF_BYTES + 1,
            3 * TREE_LEAF_BYTES + 777,
        ];
        for &len in &lengths {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
                .collect();

            let ref32: [u8; 32] = shake256_tree_hash(domain, &data, 1);
            let ref64: [u8; 64] = shake256_tree_hash(domain, &data, 1);

            for &th in &[0usize, 2, 3, 4, 8, 16] {
                let got32: [u8; 32] = shake256_tree_hash(domain, &data, th);
                let got64: [u8; 64] = shake256_tree_hash(domain, &data, th);
                assert_eq!(got32, ref32, "32B digest mismatch at len={len}, threads={th}");
                assert_eq!(got64, ref64, "64B digest mismatch at len={len}, threads={th}");
            }

            // Output-length binding: 32-byte digest must not be a prefix of the 64-byte digest.
            assert_ne!(&ref32[..], &ref64[..32], "32B and 64B digests must be domain-separated");

            // Manual single-threaded reference check of leaf/root framing.
            let num_leaves = len.div_ceil(TREE_LEAF_BYTES);
            let mut root = Shake256::new();
            root.absorb(TREE_ROOT_TAG);
            root.absorb(&(domain.len() as u64).to_le_bytes());
            root.absorb(domain);
            root.absorb(&(len as u64).to_le_bytes());
            root.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
            root.absorb(&(num_leaves as u64).to_le_bytes());
            root.absorb(&32u64.to_le_bytes());
            for (idx, chunk) in data.chunks(TREE_LEAF_BYTES).enumerate() {
                let mut leaf = Shake256::new();
                leaf.absorb(TREE_LEAF_TAG);
                leaf.absorb(&(domain.len() as u64).to_le_bytes());
                leaf.absorb(domain);
                leaf.absorb(&(TREE_LEAF_BYTES as u64).to_le_bytes());
                leaf.absorb(&(idx as u64).to_le_bytes());
                leaf.absorb(&(chunk.len() as u64).to_le_bytes());
                leaf.absorb(chunk);
                let mut ld = [0u8; TREE_LEAF_DIGEST_BYTES];
                leaf.squeeze(&mut ld);
                root.absorb(&ld);
            }
            let mut expected = [0u8; 32];
            root.squeeze(&mut expected);
            assert_eq!(ref32, expected, "manual framing mismatch at len={len}");
        }

        // Domain separation, bit-flip sensitivity, and leaf-index binding (swapping two 1 MiB leaves).
        let mut two_leaves = vec![0x11u8; 2 * TREE_LEAF_BYTES];
        two_leaves[TREE_LEAF_BYTES..].fill(0x22u8);
        let d_base: [u8; 32] = shake256_tree_hash(domain, &two_leaves, 4);
        let d_other_dom: [u8; 32] = shake256_tree_hash(b"stele-tree-test-v2", &two_leaves, 4);
        assert_ne!(d_base, d_other_dom);

        let mut flipped = two_leaves.clone();
        flipped[TREE_LEAF_BYTES + 42] ^= 1;
        assert_ne!(d_base, shake256_tree_hash::<32>(domain, &flipped, 4));

        let mut swapped = vec![0x22u8; 2 * TREE_LEAF_BYTES];
        swapped[TREE_LEAF_BYTES..].fill(0x11u8);
        assert_ne!(d_base, shake256_tree_hash::<32>(domain, &swapped, 4));
    }
}
