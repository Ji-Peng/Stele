//! Cryptographic PRG (AES-128-CTR and AES-256-CTR) for expanding public Ajtai commitment
//! matrices and Fiat-Shamir Johnson--Lindenstrauss projection maps on the fly.
//!
//! Each public commitment matrix seed is mapped once to a 128-bit AES key via
//! `SHAKE256("stele-matrix-key" || seed.to_le_bytes())[..16]` (or `"stele-matrix-key-256-v1"` for
//! 256-bit matrix seeds) and its expanded round keys are cached in a small thread-local table.
//! Fiat-Shamir Johnson--Lindenstrauss projection maps expand via 14-round AES-256-CTR keyed by a
//! 256-bit key derived from SHAKE256 (`Aes256Key`).
//!
//! Counter block layout (128-bit little-endian, 16 bytes):
//! - bytes  0..4 : `row` as `u32` (little-endian)
//! - bytes  4..8 : `col` as `u32` (little-endian)
//! - bytes  8..12: low 32 bits of `block_idx` as `u32` (little-endian)
//! - bytes 12..16: high 32 bits of `block_idx` as `u32` (little-endian, `0` for `block_idx < 2^32`)
//!
//! Each AES-128 block yields two 64-bit little-endian candidates (`bytes[0..8]` and
//! `bytes[8..16]`). The common path generates blocks `0..32` (64 candidates) with interleaved
//! AES rounds (VAES-512 32-way, VAES-256 16-way, AES-NI 8-way on x86_64, ARMv8 AES 4-way on
//! aarch64) and checks that every candidate lies strictly below `q = field::P = 2^64 - 2^32 - 31`.
//! Any rejected slot (`>= q`) is replaced in ascending slot order from subsequent blocks
//! `32, 33, ...`, yielding an exact uniform distribution over `[0, q)^D`.

use crate::field::{F, P};
use crate::ring::{Rq, D};
use crate::xof::Shake256;
use core::mem::MaybeUninit;
use std::cell::RefCell;

const _: () = assert!(D == 64);

const INITIAL_BLOCKS: usize = D / 2;
const KEY_CACHE_CAP: usize = 8;
const KEY_DOMAIN: &[u8] = b"stele-matrix-key";
const KEY_DOMAIN_256: &[u8] = b"stele-matrix-key-256-v1";

/// FIPS-197 forward AES S-box.
const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// AES-128 round constants.
const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// Multiply by `x` in GF(2^8) modulo `x^8 + x^4 + x^3 + x + 1`.
const fn xtime(a: u8) -> u8 {
    let shifted = a << 1;
    if (a & 0x80) != 0 {
        shifted ^ 0x1b
    } else {
        shifted
    }
}

/// Build one AES encryption T-table (SubBytes + MixColumns) rotated by `rot` bits.
const fn make_te(rot: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let s = SBOX[i];
        let s2 = xtime(s);
        let s3 = s2 ^ s;
        table[i] = u32::from_be_bytes([s2, s, s, s3]).rotate_right(rot);
        i += 1;
    }
    table
}

const TE0: [u32; 256] = make_te(0);
const TE1: [u32; 256] = make_te(8);
const TE2: [u32; 256] = make_te(16);
const TE3: [u32; 256] = make_te(24);

#[inline(always)]
fn sub_word(w: u32) -> u32 {
    let b = w.to_be_bytes();
    u32::from_be_bytes([
        SBOX[b[0] as usize],
        SBOX[b[1] as usize],
        SBOX[b[2] as usize],
        SBOX[b[3] as usize],
    ])
}

/// Derive the 128-bit AES key for a matrix seed:
/// `SHAKE256("stele-matrix-key" || seed.to_le_bytes())[..16]`.
// Matrix entries are public, so AES-128 with a public key is a PRG for public randomness.
pub fn derive_key(seed: u64) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN);
    xof.absorb(&seed.to_le_bytes());
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Derive a 128-bit AES key from a 256-bit public matrix seed via SHAKE256:
/// `SHAKE256("stele-matrix-key-256-v1" || seed)[..16]`.
pub fn derive_key_256(seed: &[u8; 32]) -> [u8; 16] {
    let mut xof = Shake256::new();
    xof.absorb(KEY_DOMAIN_256);
    xof.absorb(seed);
    let mut key = [0u8; 16];
    xof.squeeze(&mut key);
    key
}

/// Build the 128-bit little-endian counter block for `(row, col, block_idx)`.
///
/// Layout: `row (u32 LE) || col (u32 LE) || block_idx_lo (u32 LE) || block_idx_hi (u32 LE)`.
#[inline(always)]
pub fn counter_block(row: u32, col: u32, block_idx: u64) -> [u8; 16] {
    let mut block = [0u8; 16];
    block[0..4].copy_from_slice(&row.to_le_bytes());
    block[4..8].copy_from_slice(&col.to_le_bytes());
    block[8..16].copy_from_slice(&block_idx.to_le_bytes());
    block
}

/// Whether the hardware AES back end (AES-NI or ARMv8 AES) is used. Setting the environment
/// variable `STELE_NO_AES_CE=1` forces the portable path, which models a camera CPU without
/// the ARMv8 Cryptography Extension.
#[inline]
fn aes_hw() -> bool {
    static HW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HW.get_or_init(|| {
        if std::env::var_os("STELE_NO_AES_CE").is_some_and(|v| v == "1") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("aes")
        }
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("aes")
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    })
}

/// Whether 512-bit AVX-512 VAES is available and allowed (not disabled by `STELE_NO_AES_CE=1`,
/// `STELE_NO_AVX512=1`, or an AVX2-tier/no-AVX-512 build).
#[cfg(target_arch = "x86_64")]
#[inline]
fn vaes512_hw() -> bool {
    aes_hw() && crate::simd::vaes512_allowed()
}

/// Whether 256-bit YMM VAES is available and allowed (honoring `STELE_NO_AES_CE=1`,
/// independent of the AVX-512 gate so AVX2-tier CPUs with VAES remain enabled).
#[cfg(target_arch = "x86_64")]
#[inline]
fn vaes256_hw() -> bool {
    aes_hw() && crate::simd::vaes256_allowed()
}

/// Expanded AES-128 round keys for hardware and portable back ends.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Aes128Key {
    rk: [[u8; 16]; 11],
    rk_words: [[u32; 4]; 11],
}

impl Aes128Key {
    const ZERO: Self = Self {
        rk: [[0u8; 16]; 11],
        rk_words: [[0u32; 4]; 11],
    };

    /// Expand a 128-bit AES key into 11 round keys (FIPS-197 Section 5.2).
    pub fn new(key: [u8; 16]) -> Self {
        let mut w = [0u32; 44];
        for (i, word) in w.iter_mut().enumerate().take(4) {
            let off = i * 4;
            *word = u32::from_be_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        }
        for i in 4..44 {
            let mut temp = w[i - 1];
            if i % 4 == 0 {
                temp = sub_word(temp.rotate_left(8)) ^ (u32::from(RCON[i / 4 - 1]) << 24);
            }
            w[i] = w[i - 4] ^ temp;
        }

        let mut rk = [[0u8; 16]; 11];
        let mut rk_words = [[0u32; 4]; 11];
        for r in 0..11 {
            let base = r * 4;
            let words = [w[base], w[base + 1], w[base + 2], w[base + 3]];
            rk_words[r] = words;
            for j in 0..4 {
                rk[r][j * 4..j * 4 + 4].copy_from_slice(&words[j].to_be_bytes());
            }
        }
        Self { rk, rk_words }
    }

    /// Derive the key for `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed(seed: u64) -> Self {
        Self::new(derive_key(seed))
    }

    /// Derive the key for a 256-bit `seed` via SHAKE256 and expand its AES-128 round keys.
    pub fn from_seed_256(seed: &[u8; 32]) -> Self {
        Self::new(derive_key_256(seed))
    }

    /// Encrypt one 128-bit block using the fastest available back end.
    #[inline]
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        #[cfg(target_arch = "x86_64")]
        if aes_hw() {
            // SAFETY: AES-NI support was detected above.
            return unsafe { encrypt_block_aesni(&self.rk, block) };
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above.
            return unsafe { encrypt_block_aarch64(&self.rk, block) };
        }
        self.encrypt_block_portable(block)
    }

    /// Portable constant-table (T-table) AES-128 single-block encryption.
    #[inline]
    pub fn encrypt_block_portable(&self, block: [u8; 16]) -> [u8; 16] {
        let rk = &self.rk_words;
        let mut s0 = u32::from_be_bytes([block[0], block[1], block[2], block[3]]) ^ rk[0][0];
        let mut s1 = u32::from_be_bytes([block[4], block[5], block[6], block[7]]) ^ rk[0][1];
        let mut s2 = u32::from_be_bytes([block[8], block[9], block[10], block[11]]) ^ rk[0][2];
        let mut s3 = u32::from_be_bytes([block[12], block[13], block[14], block[15]]) ^ rk[0][3];

        for round in &rk[1..10] {
            let t0 = TE0[(s0 >> 24) as usize]
                ^ TE1[((s1 >> 16) & 0xff) as usize]
                ^ TE2[((s2 >> 8) & 0xff) as usize]
                ^ TE3[(s3 & 0xff) as usize]
                ^ round[0];
            let t1 = TE0[(s1 >> 24) as usize]
                ^ TE1[((s2 >> 16) & 0xff) as usize]
                ^ TE2[((s3 >> 8) & 0xff) as usize]
                ^ TE3[(s0 & 0xff) as usize]
                ^ round[1];
            let t2 = TE0[(s2 >> 24) as usize]
                ^ TE1[((s3 >> 16) & 0xff) as usize]
                ^ TE2[((s0 >> 8) & 0xff) as usize]
                ^ TE3[(s1 & 0xff) as usize]
                ^ round[2];
            let t3 = TE0[(s3 >> 24) as usize]
                ^ TE1[((s0 >> 16) & 0xff) as usize]
                ^ TE2[((s1 >> 8) & 0xff) as usize]
                ^ TE3[(s2 & 0xff) as usize]
                ^ round[3];
            s0 = t0;
            s1 = t1;
            s2 = t2;
            s3 = t3;
        }

        let r10 = &rk[10];
        let t0 = ((SBOX[(s0 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s3 & 0xff) as usize] as u32);
        let t1 = ((SBOX[(s1 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s0 & 0xff) as usize] as u32);
        let t2 = ((SBOX[(s2 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s1 & 0xff) as usize] as u32);
        let t3 = ((SBOX[(s3 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s2 & 0xff) as usize] as u32);

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(t0 ^ r10[0]).to_be_bytes());
        out[4..8].copy_from_slice(&(t1 ^ r10[1]).to_be_bytes());
        out[8..12].copy_from_slice(&(t2 ^ r10[2]).to_be_bytes());
        out[12..16].copy_from_slice(&(t3 ^ r10[3]).to_be_bytes());
        out
    }

    /// Generate the initial 64 little-endian `u64` candidates from blocks `0..32` using the
    /// fastest available back end.
    #[inline]
    fn ctr_32(&self, row: u32, col: u32) -> [u64; D] {
        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                // SAFETY: AVX-512F + VAES support was verified above.
                return unsafe { ctr_32_vaes(&self.rk, row, col) };
            }
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES + AES-NI support was verified above.
                return unsafe { ctr_32_vaes256(&self.rk, row, col) };
            }
            if aes_hw() {
                // SAFETY: AES-NI support was detected above.
                return unsafe { ctr_32_aesni(&self.rk, row, col) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above.
            return unsafe { ctr_32_aarch64(&self.rk, row, col) };
        }
        self.ctr_32_portable(row, col)
    }

    /// Portable constant-table generator for blocks `0..32`.
    fn ctr_32_portable(&self, row: u32, col: u32) -> [u64; D] {
        let mut out = [0u64; D];
        for b in 0..INITIAL_BLOCKS {
            let ct = self.encrypt_block_portable(counter_block(row, col, b as u64));
            out[2 * b] = u64::from_le_bytes(ct[0..8].try_into().unwrap());
            out[2 * b + 1] = u64::from_le_bytes(ct[8..16].try_into().unwrap());
        }
        out
    }

    /// Fill `out` with consecutive AES-128-CTR blocks for `(row_start + i, col, 0)` using the
    /// fastest available back end (AES-NI 8-way, ARMv8 AES 4-way, or portable T-table).
    ///
    /// Panics if `out.len()` is not a multiple of 16 or if the row range overflows `u32`.
    #[inline]
    pub fn ctr_rows_bytes(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        let num_blocks = out.len() / 16;
        if num_blocks == 0 {
            return;
        }
        let last_offset = u32::try_from(num_blocks - 1)
            .expect("ctr_rows_bytes block count exceeds u32::MAX");
        assert!(
            row_start.checked_add(last_offset).is_some(),
            "ctr_rows_bytes row index overflows u32"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                // SAFETY: AVX-512F + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes(&self.rk, row_start, col, out) };
                return;
            }
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes256(&self.rk, row_start, col, out) };
                return;
            }
            if aes_hw() {
                // SAFETY: AES-NI support was detected above, `out.len()` is a multiple of 16,
                // and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_aesni(&self.rk, row_start, col, out) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above, `out.len()` is a multiple of 16,
            // and `row_start + num_blocks - 1 <= u32::MAX`.
            unsafe { ctr_rows_bytes_aarch64(&self.rk, row_start, col, out) };
            return;
        }
        self.ctr_rows_bytes_portable(row_start, col, out);
    }

    /// Portable constant-table generator for consecutive row counter blocks `(row_start + i, col, 0)`.
    pub fn ctr_rows_bytes_portable(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        for (i, chunk) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let offset = u32::try_from(i).expect("ctr_rows_bytes block count exceeds u32::MAX");
            let row = row_start
                .checked_add(offset)
                .expect("ctr_rows_bytes row index overflows u32");
            let ct = self.encrypt_block_portable(counter_block(row, col, 0));
            chunk.copy_from_slice(&ct);
        }
    }

    /// Expand one uniform ring element in `R_q` for matrix coordinates `(row, col)`.
    #[inline]
    pub fn expand_ring_elt(&self, row: usize, col: usize) -> Rq {
        let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
        let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
        let initial = self.ctr_32(row_u32, col_u32);
        let mut extra = ExtraCandidates::new(self, row_u32, col_u32);
        candidates_to_rq(initial, || extra.next())
    }

    /// Expand one uniform ring element in `R_q` for matrix coordinates `(row, col)` directly into
    /// canonical 4-layer incomplete NTT form `RqNtt`.
    ///
    /// Produces bit-identical output to `RqNtt::forward(&self.expand_ring_elt(row, col))`, fusing
    /// the vectorized `< P` check (`1 - 1.5e-8` pass rate) into the SIMD forward NTT kernel
    /// without an intermediate `Rq` copy or per-lane scalar branch.
    #[inline]
    pub fn expand_ring_elt_ntt(&self, row: usize, col: usize) -> crate::mac16::RqNtt {
        #[cfg(target_arch = "x86_64")]
        let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
        #[cfg(target_arch = "x86_64")]
        let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
        #[cfg(all(
            target_arch = "x86_64",
            not(feature = "no-avx512"),
            not(all(target_feature = "avx2", not(target_feature = "avx512f")))
        ))]
        if vaes512_hw() && crate::simd::avx512_allowed() {
            // SAFETY: AVX-512F + VAES support was verified above.
            return unsafe { expand_ring_elt_ntt_vaes512(self, row_u32, col_u32) };
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES support was verified above.
                return unsafe { expand_ring_elt_ntt_avx2_vaes256(self, row_u32, col_u32) };
            }
            if aes_hw() {
                // SAFETY: AVX2 + AES-NI support was verified above.
                return unsafe { expand_ring_elt_ntt_avx2_aesni(self, row_u32, col_u32) };
            }
        }
        crate::mac16::RqNtt::forward(&self.expand_ring_elt(row, col))
    }
}

/// Vectorized check that all 64 `u64` lanes in `x` are strictly below `P` (AVX2 only).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn all_lt_p_avx2(x: &[u64; D]) -> bool {
    use core::arch::x86_64::*;

    let v_sign = _mm256_set1_epi64x(i64::MIN);
    let v_pm1_sign = _mm256_set1_epi64x(((P - 1) ^ (1u64 << 63)) as i64);
    let xp = x.as_ptr();
    let mut any_ge = _mm256_setzero_si256();
    for off in (0..D).step_by(4) {
        let v = _mm256_loadu_si256(xp.add(off) as *const __m256i);
        let ge = _mm256_cmpgt_epi64(_mm256_xor_si256(v, v_sign), v_pm1_sign);
        any_ge = _mm256_or_si256(any_ge, ge);
    }
    _mm256_testz_si256(any_ge, any_ge) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline]
unsafe fn expand_ring_elt_ntt_avx2_vaes256(
    key: &Aes128Key,
    row: u32,
    col: u32,
) -> crate::mac16::RqNtt {
    let mut x = ctr_32_vaes256(&key.rk, row, col);
    if all_lt_p_avx2(&x) {
        return crate::mac16::forward_from_u64_avx2(&mut x);
    }
    let mut extra = ExtraCandidates::new(key, row, col);
    crate::mac16::RqNtt::forward(&candidates_to_rq(x, || extra.next()))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,aes")]
#[inline]
unsafe fn expand_ring_elt_ntt_avx2_aesni(
    key: &Aes128Key,
    row: u32,
    col: u32,
) -> crate::mac16::RqNtt {
    let mut x = ctr_32_aesni(&key.rk, row, col);
    if all_lt_p_avx2(&x) {
        return crate::mac16::forward_from_u64_avx2(&mut x);
    }
    let mut extra = ExtraCandidates::new(key, row, col);
    crate::mac16::RqNtt::forward(&candidates_to_rq(x, || extra.next()))
}

/// Fused 8-ZMM VAES-512 + register-resident AVX-512F forward NTT: keeps all 64 `u64` lanes in
/// `zmm0..zmm7` from AES-128-CTR directly through the `< P` mask test into `forward_regs_avx512f`.
#[cfg(all(
    target_arch = "x86_64",
    not(feature = "no-avx512"),
    not(all(target_feature = "avx2", not(target_feature = "avx512f")))
))]
#[target_feature(enable = "avx512f,vaes")]
#[inline]
unsafe fn expand_ring_elt_ntt_vaes512(
    key: &Aes128Key,
    row: u32,
    col: u32,
) -> crate::mac16::RqNtt {
    use core::arch::x86_64::*;

    let rk = &key.rk;
    let r = row as i32;
    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 3, c, r,
        0, 2, c, r,
        0, 1, c, r,
        0, 0, c, r,
    );
    let step4 = _mm512_set_epi32(0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0);
    let step8 = _mm512_set_epi32(0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0);
    let step16 = _mm512_set_epi32(0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k10 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k10);
    s1 = _mm512_aesenclast_epi128(s1, k10);
    s2 = _mm512_aesenclast_epi128(s2, k10);
    s3 = _mm512_aesenclast_epi128(s3, k10);
    s4 = _mm512_aesenclast_epi128(s4, k10);
    s5 = _mm512_aesenclast_epi128(s5, k10);
    s6 = _mm512_aesenclast_epi128(s6, k10);
    s7 = _mm512_aesenclast_epi128(s7, k10);

    let v_p = _mm512_set1_epi64(P as i64);
    let any_ge = _mm512_cmpge_epu64_mask(s0, v_p)
        | _mm512_cmpge_epu64_mask(s1, v_p)
        | _mm512_cmpge_epu64_mask(s2, v_p)
        | _mm512_cmpge_epu64_mask(s3, v_p)
        | _mm512_cmpge_epu64_mask(s4, v_p)
        | _mm512_cmpge_epu64_mask(s5, v_p)
        | _mm512_cmpge_epu64_mask(s6, v_p)
        | _mm512_cmpge_epu64_mask(s7, v_p);
    if any_ge == 0 {
        return crate::mac16::forward_regs_avx512f([s0, s1, s2, s3, s4, s5, s6, s7]);
    }
    crate::mac16::RqNtt::forward(&key.expand_ring_elt(row as usize, col as usize))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aesni(rk: &[[u8; 16]; 11], block: [u8; 16]) -> [u8; 16] {
    use core::arch::x86_64::*;

    let mut s = _mm_xor_si128(
        _mm_loadu_si128(block.as_ptr() as *const __m128i),
        _mm_loadu_si128(rk[0].as_ptr() as *const __m128i),
    );
    for round_key in &rk[1..10] {
        s = _mm_aesenc_si128(s, _mm_loadu_si128(round_key.as_ptr() as *const __m128i));
    }
    s = _mm_aesenclast_si128(s, _mm_loadu_si128(rk[10].as_ptr() as *const __m128i));

    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, s);
    out
}

/// Encrypt 8 independent counter blocks starting at `base_block` with interleaved AES-NI rounds
/// and store the 16 resulting little-endian `u64` candidates into `dst`.
///
/// Kept out of line so register allocation sees exactly 8 live AES states (`xmm0..xmm7`) with
/// zero spills and emits 8-way interleaved `aesenc` rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_aesni(
    rk: &[[u8; 16]; 11],
    row: u32,
    col: u32,
    base_block: u32,
    dst: *mut u64,
) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, base_block as i32, col as i32, row as i32);
    let step1 = _mm_set_epi32(0, 1, 0, 0);
    let step2 = _mm_set_epi32(0, 2, 0, 0);
    let step4 = _mm_set_epi32(0, 4, 0, 0);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k10 = _mm_loadu_si128(rk[10].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k10);
    s1 = _mm_aesenclast_si128(s1, k10);
    s2 = _mm_aesenclast_si128(s2, k10);
    s3 = _mm_aesenclast_si128(s3, k10);
    s4 = _mm_aesenclast_si128(s4, k10);
    s5 = _mm_aesenclast_si128(s5, k10);
    s6 = _mm_aesenclast_si128(s6, k10);
    s7 = _mm_aesenclast_si128(s7, k10);

    // x86_64 is little-endian, so storing each 128-bit ciphertext block into two u64 slots
    // yields the exact two little-endian 64-bit candidates.
    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(2) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(4) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(6) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(8) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(10) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(12) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(14) as *mut __m128i, s7);
}

/// Generate 32 AES-128-CTR blocks (64 little-endian `u64` candidates) on x86_64 AES-NI,
/// interleaving 8 independent blocks per batch to keep the AES pipeline saturated.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_32_aesni(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    ctr_8_aesni(rk, row, col, 0, dst);
    ctr_8_aesni(rk, row, col, 8, dst.add(16));
    ctr_8_aesni(rk, row, col, 16, dst.add(32));
    ctr_8_aesni(rk, row, col, 24, dst.add(48));
    // SAFETY: All 64 u64 slots (4 batches of 16 u64s) were written above.
    out.assume_init()
}

/// Encrypt 8 independent counter blocks `(row_base + 0..8, col, 0)` with interleaved AES-NI
/// rounds and store the 128 raw ciphertext bytes into `dst`.
///
/// Kept out of line so register allocation sees exactly 8 live AES states (`xmm0..xmm7`) with
/// zero spills and emits 8-way interleaved `aesenc` rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_rows_aesni(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, 0, col as i32, row_base as i32);
    let step1 = _mm_set_epi32(0, 0, 0, 1);
    let step2 = _mm_set_epi32(0, 0, 0, 2);
    let step4 = _mm_set_epi32(0, 0, 0, 4);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k10 = _mm_loadu_si128(rk[10].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k10);
    s1 = _mm_aesenclast_si128(s1, k10);
    s2 = _mm_aesenclast_si128(s2, k10);
    s3 = _mm_aesenclast_si128(s3, k10);
    s4 = _mm_aesenclast_si128(s4, k10);
    s5 = _mm_aesenclast_si128(s5, k10);
    s6 = _mm_aesenclast_si128(s6, k10);
    s7 = _mm_aesenclast_si128(s7, k10);

    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(16) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(32) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(48) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(64) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(80) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(96) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(112) as *mut __m128i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` on x86_64 AES-NI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aesni(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 128 <= out.len() {
        ctr_8_rows_aesni(rk, row, col, ptr.add(off));
        off += 128;
        row = row.wrapping_add(8);
    }
    while off < out.len() {
        let ct = encrypt_block_aesni(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Encrypt 16 independent counter blocks starting at `base_block` with 8-YMM interleaved 256-bit
/// VAES rounds and store the 32 resulting little-endian `u64` candidates into `dst`.
///
/// Kept out of line so register allocation holds all 8 YMM AES states (`ymm0..ymm7`) without
/// spilling and emits VEX-encoded 256-bit `vaesenc` instructions without any AVX-512 state.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_vaes256(
    rk: &[[u8; 16]; 11],
    row: u32,
    col: u32,
    base_block: u32,
    dst: *mut u64,
) {
    use core::arch::x86_64::*;

    let r = row as i32;
    let c = col as i32;
    let b0 = base_block as i32;
    let b1 = base_block.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, b1, c, r, 0, b0, c, r);
    let step2 = _mm256_set_epi32(0, 2, 0, 0, 0, 2, 0, 0);
    let step4 = _mm256_set_epi32(0, 4, 0, 0, 0, 4, 0, 0);
    let step8 = _mm256_set_epi32(0, 8, 0, 0, 0, 8, 0, 0);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..10] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k10 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k10);
    s1 = _mm256_aesenclast_epi128(s1, k10);
    s2 = _mm256_aesenclast_epi128(s2, k10);
    s3 = _mm256_aesenclast_epi128(s3, k10);
    s4 = _mm256_aesenclast_epi128(s4, k10);
    s5 = _mm256_aesenclast_epi128(s5, k10);
    s6 = _mm256_aesenclast_epi128(s6, k10);
    s7 = _mm256_aesenclast_epi128(s7, k10);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(4) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(8) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(12) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(16) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(20) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(24) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(28) as *mut __m256i, s7);
}

/// Generate all 32 AES-128-CTR blocks (`64` little-endian `u64` candidates) using two 8-YMM
/// (16-block) interleaved 256-bit VAES passes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
unsafe fn ctr_32_vaes256(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    ctr_16_vaes256(rk, row, col, 0, dst);
    ctr_16_vaes256(rk, row, col, 16, dst.add(32));
    // SAFETY: All 64 u64 slots (two 16-block batches) were written above.
    out.assume_init()
}

/// Encrypt 16 consecutive row counter blocks `(row_base + 0..16, col, 0)` with 8-YMM interleaved
/// 256-bit VAES rounds and store the 256 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_rows_vaes256(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let r0 = row_base as i32;
    let r1 = row_base.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, 0, c, r1, 0, 0, c, r0);
    let step2 = _mm256_set_epi32(0, 0, 0, 2, 0, 0, 0, 2);
    let step4 = _mm256_set_epi32(0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm256_set_epi32(0, 0, 0, 8, 0, 0, 0, 8);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..10] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k10 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k10);
    s1 = _mm256_aesenclast_epi128(s1, k10);
    s2 = _mm256_aesenclast_epi128(s2, k10);
    s3 = _mm256_aesenclast_epi128(s3, k10);
    s4 = _mm256_aesenclast_epi128(s4, k10);
    s5 = _mm256_aesenclast_epi128(s5, k10);
    s6 = _mm256_aesenclast_epi128(s6, k10);
    s7 = _mm256_aesenclast_epi128(s7, k10);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(32) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(64) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(96) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(128) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(160) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(192) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(224) as *mut __m256i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` using 256-bit VAES
/// (16 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes256(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 256 <= out.len() {
        ctr_16_rows_vaes256(rk, row, col, ptr.add(off));
        off += 256;
        row = row.wrapping_add(16);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni(rk, row, col, &mut out[off..]);
    }
}

/// Generate all 32 AES-128-CTR blocks (`64` little-endian `u64` candidates) in a single
/// 8-ZMM (32-block) interleaved AVX-512 VAES pass.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_vaes(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    use core::arch::x86_64::*;

    let r = row as i32;
    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 3, c, r,
        0, 2, c, r,
        0, 1, c, r,
        0, 0, c, r,
    );
    let step4 = _mm512_set_epi32(0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0);
    let step8 = _mm512_set_epi32(0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0);
    let step16 = _mm512_set_epi32(0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k10 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k10);
    s1 = _mm512_aesenclast_epi128(s1, k10);
    s2 = _mm512_aesenclast_epi128(s2, k10);
    s3 = _mm512_aesenclast_epi128(s3, k10);
    s4 = _mm512_aesenclast_epi128(s4, k10);
    s5 = _mm512_aesenclast_epi128(s5, k10);
    s6 = _mm512_aesenclast_epi128(s6, k10);
    s7 = _mm512_aesenclast_epi128(s7, k10);

    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(8) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(16) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(24) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(32) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(40) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(48) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(56) as *mut __m512i, s7);
    out.assume_init()
}

/// Encrypt 32 consecutive row counter blocks `(row_base + 0..32, col, 0)` with 8-ZMM interleaved
/// AVX-512 VAES rounds and store the 512 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_rows_vaes(rk: &[[u8; 16]; 11], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 0, c, row_base.wrapping_add(3) as i32,
        0, 0, c, row_base.wrapping_add(2) as i32,
        0, 0, c, row_base.wrapping_add(1) as i32,
        0, 0, c, row_base as i32,
    );
    let step4 = _mm512_set_epi32(0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm512_set_epi32(0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8);
    let step16 = _mm512_set_epi32(0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..10] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k10 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[10].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k10);
    s1 = _mm512_aesenclast_epi128(s1, k10);
    s2 = _mm512_aesenclast_epi128(s2, k10);
    s3 = _mm512_aesenclast_epi128(s3, k10);
    s4 = _mm512_aesenclast_epi128(s4, k10);
    s5 = _mm512_aesenclast_epi128(s5, k10);
    s6 = _mm512_aesenclast_epi128(s6, k10);
    s7 = _mm512_aesenclast_epi128(s7, k10);

    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(64) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(128) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(192) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(256) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(320) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(384) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(448) as *mut __m512i, s7);
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` using AVX-512 VAES
/// (32 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 512 <= out.len() {
        ctr_32_rows_vaes(rk, row, col, ptr.add(off));
        off += 512;
        row = row.wrapping_add(32);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni(rk, row, col, &mut out[off..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aarch64(rk: &[[u8; 16]; 11], block: [u8; 16]) -> [u8; 16] {
    use core::arch::aarch64::*;

    // ARMv8 AESE performs AddRoundKey before ShiftRows and SubBytes, so rounds 0..9 apply
    // AESE(s, k[r]) followed by AESMC, round 9 applies AESE(s, k[9]), and the final step XORs k[10].
    let mut s = vld1q_u8(block.as_ptr());
    for round_key in &rk[..9] {
        let kr = vld1q_u8(round_key.as_ptr());
        s = vaesmcq_u8(vaeseq_u8(s, kr));
    }
    s = vaeseq_u8(s, vld1q_u8(rk[9].as_ptr()));
    s = veorq_u8(s, vld1q_u8(rk[10].as_ptr()));

    let mut out = [0u8; 16];
    vst1q_u8(out.as_mut_ptr(), s);
    out
}

/// Generate 32 AES-128-CTR blocks (64 little-endian `u64` candidates) on aarch64 AES,
/// interleaving 4 independent blocks per batch while keeping AESE+AESMC pairs adjacent for
/// macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_32_aarch64(rk: &[[u8; 16]; 11], row: u32, col: u32) -> [u64; D] {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
    ];

    let mut out = MaybeUninit::<[u64; D]>::uninit();
    let dst = out.as_mut_ptr() as *mut u64;
    for batch in 0..8 {
        let base = (batch * 4) as u64;
        let b0 = counter_block(row, col, base);
        let b1 = counter_block(row, col, base + 1);
        let b2 = counter_block(row, col, base + 2);
        let b3 = counter_block(row, col, base + 3);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..9] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[9]);
        s1 = vaeseq_u8(s1, k[9]);
        s2 = vaeseq_u8(s2, k[9]);
        s3 = vaeseq_u8(s3, k[9]);

        s0 = veorq_u8(s0, k[10]);
        s1 = veorq_u8(s1, k[10]);
        s2 = veorq_u8(s2, k[10]);
        s3 = veorq_u8(s3, k[10]);

        let mut ct = [[0u8; 16]; 4];
        vst1q_u8(ct[0].as_mut_ptr(), s0);
        vst1q_u8(ct[1].as_mut_ptr(), s1);
        vst1q_u8(ct[2].as_mut_ptr(), s2);
        vst1q_u8(ct[3].as_mut_ptr(), s3);

        let off = batch * 8;
        for (j, block) in ct.iter().enumerate() {
            dst.add(off + 2 * j)
                .write(u64::from_le_bytes(block[0..8].try_into().unwrap()));
            dst.add(off + 2 * j + 1)
                .write(u64::from_le_bytes(block[8..16].try_into().unwrap()));
        }
    }

    // SAFETY: All 64 u64 slots (8 batches of 8 u64s) were written above.
    out.assume_init()
}

/// Fill `out` with consecutive AES-128-CTR blocks `(row_start + i, col, 0)` on aarch64 AES,
/// interleaving 4 independent blocks per batch while keeping AESE+AESMC pairs adjacent for
/// macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aarch64(rk: &[[u8; 16]; 11], row_start: u32, col: u32, out: &mut [u8]) {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
    ];

    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 64 <= out.len() {
        let b0 = counter_block(row, col, 0);
        let b1 = counter_block(row + 1, col, 0);
        let b2 = counter_block(row + 2, col, 0);
        let b3 = counter_block(row + 3, col, 0);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..9] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[9]);
        s1 = vaeseq_u8(s1, k[9]);
        s2 = vaeseq_u8(s2, k[9]);
        s3 = vaeseq_u8(s3, k[9]);

        s0 = veorq_u8(s0, k[10]);
        s1 = veorq_u8(s1, k[10]);
        s2 = veorq_u8(s2, k[10]);
        s3 = veorq_u8(s3, k[10]);

        vst1q_u8(ptr.add(off), s0);
        vst1q_u8(ptr.add(off + 16), s1);
        vst1q_u8(ptr.add(off + 32), s2);
        vst1q_u8(ptr.add(off + 48), s3);

        off += 64;
        row = row.wrapping_add(4);
    }

    while off < out.len() {
        let ct = encrypt_block_aarch64(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Expanded AES-256 round keys (14 rounds, 15 round keys) for hardware and portable back ends.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Aes256Key {
    rk: [[u8; 16]; 15],
    rk_words: [[u32; 4]; 15],
}

impl Aes256Key {
    /// The 15 expanded round keys in byte form (for kernels that inline the AES rounds).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn round_keys(&self) -> &[[u8; 16]; 15] {
        &self.rk
    }

    /// Whether [`Aes256Key::ctr_rows_bytes`] runs on 256-bit VAES on this host, so a caller may
    /// inline the same rounds (honours `STELE_NO_AES_CE=1` and never implies AVX-512).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn vaes256_ctr_available() -> bool {
        vaes256_hw()
    }

    /// Whether [`Aes256Key::ctr_rows_bytes`] runs on 512-bit AVX-512 VAES on this host (honours
    /// `STELE_NO_AES_CE=1`, `STELE_NO_AVX512=1`, and AVX2-tier compile-time opt-out).
    #[cfg(all(
        target_arch = "x86_64",
        not(feature = "no-avx512"),
        not(all(target_feature = "avx2", not(target_feature = "avx512f")))
    ))]
    #[inline]
    pub(crate) fn vaes512_ctr_available() -> bool {
        vaes512_hw()
    }

    /// Expand a 256-bit AES key into 15 round keys (FIPS-197 Section 5.2, `Nk = 8, Nr = 14`).
    pub fn new(key: [u8; 32]) -> Self {
        let mut w = [0u32; 60];
        for (i, word) in w.iter_mut().enumerate().take(8) {
            let off = i * 4;
            *word = u32::from_be_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        }
        for i in 8..60 {
            let mut temp = w[i - 1];
            if i % 8 == 0 {
                temp = sub_word(temp.rotate_left(8)) ^ (u32::from(RCON[i / 8 - 1]) << 24);
            } else if i % 8 == 4 {
                temp = sub_word(temp);
            }
            w[i] = w[i - 8] ^ temp;
        }

        let mut rk = [[0u8; 16]; 15];
        let mut rk_words = [[0u32; 4]; 15];
        for r in 0..15 {
            let base = r * 4;
            let words = [w[base], w[base + 1], w[base + 2], w[base + 3]];
            rk_words[r] = words;
            for j in 0..4 {
                rk[r][j * 4..j * 4 + 4].copy_from_slice(&words[j].to_be_bytes());
            }
        }
        Self { rk, rk_words }
    }

    /// Encrypt one 128-bit block with AES-256 using the fastest available back end.
    #[inline]
    pub fn encrypt_block(&self, block: [u8; 16]) -> [u8; 16] {
        #[cfg(target_arch = "x86_64")]
        if aes_hw() {
            // SAFETY: AES-NI support was detected above.
            return unsafe { encrypt_block_aesni_256(&self.rk, block) };
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above.
            return unsafe { encrypt_block_aarch64_256(&self.rk, block) };
        }
        self.encrypt_block_portable(block)
    }

    /// Portable constant-table (T-table) AES-256 single-block encryption (14 rounds).
    #[inline]
    pub fn encrypt_block_portable(&self, block: [u8; 16]) -> [u8; 16] {
        let rk = &self.rk_words;
        let mut s0 = u32::from_be_bytes([block[0], block[1], block[2], block[3]]) ^ rk[0][0];
        let mut s1 = u32::from_be_bytes([block[4], block[5], block[6], block[7]]) ^ rk[0][1];
        let mut s2 = u32::from_be_bytes([block[8], block[9], block[10], block[11]]) ^ rk[0][2];
        let mut s3 = u32::from_be_bytes([block[12], block[13], block[14], block[15]]) ^ rk[0][3];

        for round in &rk[1..14] {
            let t0 = TE0[(s0 >> 24) as usize]
                ^ TE1[((s1 >> 16) & 0xff) as usize]
                ^ TE2[((s2 >> 8) & 0xff) as usize]
                ^ TE3[(s3 & 0xff) as usize]
                ^ round[0];
            let t1 = TE0[(s1 >> 24) as usize]
                ^ TE1[((s2 >> 16) & 0xff) as usize]
                ^ TE2[((s3 >> 8) & 0xff) as usize]
                ^ TE3[(s0 & 0xff) as usize]
                ^ round[1];
            let t2 = TE0[(s2 >> 24) as usize]
                ^ TE1[((s3 >> 16) & 0xff) as usize]
                ^ TE2[((s0 >> 8) & 0xff) as usize]
                ^ TE3[(s1 & 0xff) as usize]
                ^ round[2];
            let t3 = TE0[(s3 >> 24) as usize]
                ^ TE1[((s0 >> 16) & 0xff) as usize]
                ^ TE2[((s1 >> 8) & 0xff) as usize]
                ^ TE3[(s2 & 0xff) as usize]
                ^ round[3];
            s0 = t0;
            s1 = t1;
            s2 = t2;
            s3 = t3;
        }

        let r14 = &rk[14];
        let t0 = ((SBOX[(s0 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s1 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s2 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s3 & 0xff) as usize] as u32);
        let t1 = ((SBOX[(s1 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s2 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s3 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s0 & 0xff) as usize] as u32);
        let t2 = ((SBOX[(s2 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s3 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s0 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s1 & 0xff) as usize] as u32);
        let t3 = ((SBOX[(s3 >> 24) as usize] as u32) << 24)
            | ((SBOX[((s0 >> 16) & 0xff) as usize] as u32) << 16)
            | ((SBOX[((s1 >> 8) & 0xff) as usize] as u32) << 8)
            | (SBOX[(s2 & 0xff) as usize] as u32);

        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&(t0 ^ r14[0]).to_be_bytes());
        out[4..8].copy_from_slice(&(t1 ^ r14[1]).to_be_bytes());
        out[8..12].copy_from_slice(&(t2 ^ r14[2]).to_be_bytes());
        out[12..16].copy_from_slice(&(t3 ^ r14[3]).to_be_bytes());
        out
    }

    /// Fill `out` with consecutive AES-256-CTR blocks for `(row_start + i, col, 0)` using the
    /// fastest available back end (AVX-512 VAES 32-way, VAES-256 16-way, AES-NI 8-way, ARMv8 AES
    /// 4-way, or portable T-table).
    ///
    /// Panics if `out.len()` is not a multiple of 16 or if the row range overflows `u32`.
    #[inline]
    pub fn ctr_rows_bytes(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        let num_blocks = out.len() / 16;
        if num_blocks == 0 {
            return;
        }
        let last_offset = u32::try_from(num_blocks - 1)
            .expect("ctr_rows_bytes block count exceeds u32::MAX");
        assert!(
            row_start.checked_add(last_offset).is_some(),
            "ctr_rows_bytes row index overflows u32"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if vaes512_hw() {
                // SAFETY: AVX-512F + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes_256(&self.rk, row_start, col, out) };
                return;
            }
            if vaes256_hw() {
                // SAFETY: AVX2 + VAES + AES-NI support was verified above, `out.len()` is a
                // multiple of 16, and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_vaes256_256(&self.rk, row_start, col, out) };
                return;
            }
            if aes_hw() {
                // SAFETY: AES-NI support was detected above, `out.len()` is a multiple of 16,
                // and `row_start + num_blocks - 1 <= u32::MAX`.
                unsafe { ctr_rows_bytes_aesni_256(&self.rk, row_start, col, out) };
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if aes_hw() {
            // SAFETY: ARMv8 AES support was detected above, `out.len()` is a multiple of 16,
            // and `row_start + num_blocks - 1 <= u32::MAX`.
            unsafe { ctr_rows_bytes_aarch64_256(&self.rk, row_start, col, out) };
            return;
        }
        self.ctr_rows_bytes_portable(row_start, col, out);
    }

    /// Portable constant-table AES-256-CTR generator for consecutive row counter blocks
    /// `(row_start + i, col, 0)`.
    pub fn ctr_rows_bytes_portable(&self, row_start: u32, col: u32, out: &mut [u8]) {
        assert!(
            out.len().is_multiple_of(16),
            "ctr_rows_bytes output length must be a multiple of 16"
        );
        for (i, chunk) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let offset = u32::try_from(i).expect("ctr_rows_bytes block count exceeds u32::MAX");
            let row = row_start
                .checked_add(offset)
                .expect("ctr_rows_bytes row index overflows u32");
            let ct = self.encrypt_block_portable(counter_block(row, col, 0));
            chunk.copy_from_slice(&ct);
        }
    }

    /// Apply standard NIST SP 800-38A big-endian 128-bit incrementing AES-256-CTR keystream XOR
    /// in place over `data`, starting from `initial_counter`.
    pub fn ctr_xor_be(&self, initial_counter: [u8; 16], data: &mut [u8]) {
        let mut ctr = u128::from_be_bytes(initial_counter);
        for chunk in data.chunks_mut(16) {
            let ks = self.encrypt_block(ctr.to_be_bytes());
            for (d, &k) in chunk.iter_mut().zip(ks.iter()) {
                *d ^= k;
            }
            ctr = ctr.wrapping_add(1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aesni_256(rk: &[[u8; 16]; 15], block: [u8; 16]) -> [u8; 16] {
    use core::arch::x86_64::*;

    let mut s = _mm_xor_si128(
        _mm_loadu_si128(block.as_ptr() as *const __m128i),
        _mm_loadu_si128(rk[0].as_ptr() as *const __m128i),
    );
    for round_key in &rk[1..14] {
        s = _mm_aesenc_si128(s, _mm_loadu_si128(round_key.as_ptr() as *const __m128i));
    }
    s = _mm_aesenclast_si128(s, _mm_loadu_si128(rk[14].as_ptr() as *const __m128i));

    let mut out = [0u8; 16];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, s);
    out
}

/// Encrypt 8 independent counter blocks `(row_base + 0..8, col, 0)` with 14-round interleaved
/// AES-NI rounds and store the 128 raw ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
#[inline(never)]
unsafe fn ctr_8_rows_aesni_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c0 = _mm_set_epi32(0, 0, col as i32, row_base as i32);
    let step1 = _mm_set_epi32(0, 0, 0, 1);
    let step2 = _mm_set_epi32(0, 0, 0, 2);
    let step4 = _mm_set_epi32(0, 0, 0, 4);
    let c1 = _mm_add_epi32(c0, step1);
    let c2 = _mm_add_epi32(c0, step2);
    let c3 = _mm_add_epi32(c1, step2);
    let c4 = _mm_add_epi32(c0, step4);
    let c5 = _mm_add_epi32(c1, step4);
    let c6 = _mm_add_epi32(c2, step4);
    let c7 = _mm_add_epi32(c3, step4);

    let k0 = _mm_loadu_si128(rk[0].as_ptr() as *const __m128i);
    let mut s0 = _mm_xor_si128(c0, k0);
    let mut s1 = _mm_xor_si128(c1, k0);
    let mut s2 = _mm_xor_si128(c2, k0);
    let mut s3 = _mm_xor_si128(c3, k0);
    let mut s4 = _mm_xor_si128(c4, k0);
    let mut s5 = _mm_xor_si128(c5, k0);
    let mut s6 = _mm_xor_si128(c6, k0);
    let mut s7 = _mm_xor_si128(c7, k0);

    for round_key in &rk[1..14] {
        let kr = _mm_loadu_si128(round_key.as_ptr() as *const __m128i);
        s0 = _mm_aesenc_si128(s0, kr);
        s1 = _mm_aesenc_si128(s1, kr);
        s2 = _mm_aesenc_si128(s2, kr);
        s3 = _mm_aesenc_si128(s3, kr);
        s4 = _mm_aesenc_si128(s4, kr);
        s5 = _mm_aesenc_si128(s5, kr);
        s6 = _mm_aesenc_si128(s6, kr);
        s7 = _mm_aesenc_si128(s7, kr);
    }

    let k14 = _mm_loadu_si128(rk[14].as_ptr() as *const __m128i);
    s0 = _mm_aesenclast_si128(s0, k14);
    s1 = _mm_aesenclast_si128(s1, k14);
    s2 = _mm_aesenclast_si128(s2, k14);
    s3 = _mm_aesenclast_si128(s3, k14);
    s4 = _mm_aesenclast_si128(s4, k14);
    s5 = _mm_aesenclast_si128(s5, k14);
    s6 = _mm_aesenclast_si128(s6, k14);
    s7 = _mm_aesenclast_si128(s7, k14);

    _mm_storeu_si128(dst as *mut __m128i, s0);
    _mm_storeu_si128(dst.add(16) as *mut __m128i, s1);
    _mm_storeu_si128(dst.add(32) as *mut __m128i, s2);
    _mm_storeu_si128(dst.add(48) as *mut __m128i, s3);
    _mm_storeu_si128(dst.add(64) as *mut __m128i, s4);
    _mm_storeu_si128(dst.add(80) as *mut __m128i, s5);
    _mm_storeu_si128(dst.add(96) as *mut __m128i, s6);
    _mm_storeu_si128(dst.add(112) as *mut __m128i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` on x86_64 AES-NI.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aesni_256(rk: &[[u8; 16]; 15], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 128 <= out.len() {
        ctr_8_rows_aesni_256(rk, row, col, ptr.add(off));
        off += 128;
        row = row.wrapping_add(8);
    }
    while off < out.len() {
        let ct = encrypt_block_aesni_256(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// Encrypt 16 consecutive row counter blocks `(row_base + 0..16, col, 0)` with 14-round 8-YMM
/// interleaved 256-bit VAES rounds (no AVX-512 state) and store 256 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline(never)]
unsafe fn ctr_16_rows_vaes256_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let r0 = row_base as i32;
    let r1 = row_base.wrapping_add(1) as i32;
    let c0 = _mm256_set_epi32(0, 0, c, r1, 0, 0, c, r0);
    let step2 = _mm256_set_epi32(0, 0, 0, 2, 0, 0, 0, 2);
    let step4 = _mm256_set_epi32(0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm256_set_epi32(0, 0, 0, 8, 0, 0, 0, 8);

    let c1 = _mm256_add_epi32(c0, step2);
    let c2 = _mm256_add_epi32(c0, step4);
    let c3 = _mm256_add_epi32(c1, step4);
    let c4 = _mm256_add_epi32(c0, step8);
    let c5 = _mm256_add_epi32(c1, step8);
    let c6 = _mm256_add_epi32(c2, step8);
    let c7 = _mm256_add_epi32(c3, step8);

    let k0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm256_xor_si256(c0, k0);
    let mut s1 = _mm256_xor_si256(c1, k0);
    let mut s2 = _mm256_xor_si256(c2, k0);
    let mut s3 = _mm256_xor_si256(c3, k0);
    let mut s4 = _mm256_xor_si256(c4, k0);
    let mut s5 = _mm256_xor_si256(c5, k0);
    let mut s6 = _mm256_xor_si256(c6, k0);
    let mut s7 = _mm256_xor_si256(c7, k0);

    for round_key in &rk[1..14] {
        let kr =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm256_aesenc_epi128(s0, kr);
        s1 = _mm256_aesenc_epi128(s1, kr);
        s2 = _mm256_aesenc_epi128(s2, kr);
        s3 = _mm256_aesenc_epi128(s3, kr);
        s4 = _mm256_aesenc_epi128(s4, kr);
        s5 = _mm256_aesenc_epi128(s5, kr);
        s6 = _mm256_aesenc_epi128(s6, kr);
        s7 = _mm256_aesenc_epi128(s7, kr);
    }

    let k14 = _mm256_broadcastsi128_si256(_mm_loadu_si128(rk[14].as_ptr() as *const __m128i));
    s0 = _mm256_aesenclast_epi128(s0, k14);
    s1 = _mm256_aesenclast_epi128(s1, k14);
    s2 = _mm256_aesenclast_epi128(s2, k14);
    s3 = _mm256_aesenclast_epi128(s3, k14);
    s4 = _mm256_aesenclast_epi128(s4, k14);
    s5 = _mm256_aesenclast_epi128(s5, k14);
    s6 = _mm256_aesenclast_epi128(s6, k14);
    s7 = _mm256_aesenclast_epi128(s7, k14);

    _mm256_storeu_si256(dst as *mut __m256i, s0);
    _mm256_storeu_si256(dst.add(32) as *mut __m256i, s1);
    _mm256_storeu_si256(dst.add(64) as *mut __m256i, s2);
    _mm256_storeu_si256(dst.add(96) as *mut __m256i, s3);
    _mm256_storeu_si256(dst.add(128) as *mut __m256i, s4);
    _mm256_storeu_si256(dst.add(160) as *mut __m256i, s5);
    _mm256_storeu_si256(dst.add(192) as *mut __m256i, s6);
    _mm256_storeu_si256(dst.add(224) as *mut __m256i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` using 256-bit VAES
/// (16 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes256_256(
    rk: &[[u8; 16]; 15],
    row_start: u32,
    col: u32,
    out: &mut [u8],
) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 256 <= out.len() {
        ctr_16_rows_vaes256_256(rk, row, col, ptr.add(off));
        off += 256;
        row = row.wrapping_add(16);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni_256(rk, row, col, &mut out[off..]);
    }
}

/// Encrypt 32 consecutive row counter blocks `(row_base + 0..32, col, 0)` with 14-round 8-ZMM
/// interleaved AVX-512 VAES rounds and store the 512 ciphertext bytes into `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes")]
#[inline(never)]
unsafe fn ctr_32_rows_vaes_256(rk: &[[u8; 16]; 15], row_base: u32, col: u32, dst: *mut u8) {
    use core::arch::x86_64::*;

    let c = col as i32;
    let c0 = _mm512_set_epi32(
        0, 0, c, row_base.wrapping_add(3) as i32,
        0, 0, c, row_base.wrapping_add(2) as i32,
        0, 0, c, row_base.wrapping_add(1) as i32,
        0, 0, c, row_base as i32,
    );
    let step4 = _mm512_set_epi32(0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4);
    let step8 = _mm512_set_epi32(0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0, 8);
    let step16 = _mm512_set_epi32(0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16);

    let c1 = _mm512_add_epi32(c0, step4);
    let c2 = _mm512_add_epi32(c0, step8);
    let c3 = _mm512_add_epi32(c1, step8);
    let c4 = _mm512_add_epi32(c0, step16);
    let c5 = _mm512_add_epi32(c1, step16);
    let c6 = _mm512_add_epi32(c2, step16);
    let c7 = _mm512_add_epi32(c3, step16);

    let k0 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[0].as_ptr() as *const __m128i));
    let mut s0 = _mm512_xor_si512(c0, k0);
    let mut s1 = _mm512_xor_si512(c1, k0);
    let mut s2 = _mm512_xor_si512(c2, k0);
    let mut s3 = _mm512_xor_si512(c3, k0);
    let mut s4 = _mm512_xor_si512(c4, k0);
    let mut s5 = _mm512_xor_si512(c5, k0);
    let mut s6 = _mm512_xor_si512(c6, k0);
    let mut s7 = _mm512_xor_si512(c7, k0);

    for round_key in &rk[1..14] {
        let kr = _mm512_broadcast_i32x4(_mm_loadu_si128(round_key.as_ptr() as *const __m128i));
        s0 = _mm512_aesenc_epi128(s0, kr);
        s1 = _mm512_aesenc_epi128(s1, kr);
        s2 = _mm512_aesenc_epi128(s2, kr);
        s3 = _mm512_aesenc_epi128(s3, kr);
        s4 = _mm512_aesenc_epi128(s4, kr);
        s5 = _mm512_aesenc_epi128(s5, kr);
        s6 = _mm512_aesenc_epi128(s6, kr);
        s7 = _mm512_aesenc_epi128(s7, kr);
    }

    let k14 = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[14].as_ptr() as *const __m128i));
    s0 = _mm512_aesenclast_epi128(s0, k14);
    s1 = _mm512_aesenclast_epi128(s1, k14);
    s2 = _mm512_aesenclast_epi128(s2, k14);
    s3 = _mm512_aesenclast_epi128(s3, k14);
    s4 = _mm512_aesenclast_epi128(s4, k14);
    s5 = _mm512_aesenclast_epi128(s5, k14);
    s6 = _mm512_aesenclast_epi128(s6, k14);
    s7 = _mm512_aesenclast_epi128(s7, k14);

    _mm512_storeu_si512(dst as *mut __m512i, s0);
    _mm512_storeu_si512(dst.add(64) as *mut __m512i, s1);
    _mm512_storeu_si512(dst.add(128) as *mut __m512i, s2);
    _mm512_storeu_si512(dst.add(192) as *mut __m512i, s3);
    _mm512_storeu_si512(dst.add(256) as *mut __m512i, s4);
    _mm512_storeu_si512(dst.add(320) as *mut __m512i, s5);
    _mm512_storeu_si512(dst.add(384) as *mut __m512i, s6);
    _mm512_storeu_si512(dst.add(448) as *mut __m512i, s7);
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` using AVX-512 VAES
/// (32 blocks/pass) with AES-NI tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vaes,aes")]
unsafe fn ctr_rows_bytes_vaes_256(rk: &[[u8; 16]; 15], row_start: u32, col: u32, out: &mut [u8]) {
    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();
    while off + 512 <= out.len() {
        ctr_32_rows_vaes_256(rk, row, col, ptr.add(off));
        off += 512;
        row = row.wrapping_add(32);
    }
    if off < out.len() {
        ctr_rows_bytes_aesni_256(rk, row, col, &mut out[off..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn encrypt_block_aarch64_256(rk: &[[u8; 16]; 15], block: [u8; 16]) -> [u8; 16] {
    use core::arch::aarch64::*;

    // ARMv8 AESE performs AddRoundKey before ShiftRows and SubBytes, so rounds 0..13 apply
    // AESE(s, k[r]) followed by AESMC, round 13 applies AESE(s, k[13]), and the final step XORs
    // k[14].
    let mut s = vld1q_u8(block.as_ptr());
    for round_key in &rk[..13] {
        let kr = vld1q_u8(round_key.as_ptr());
        s = vaesmcq_u8(vaeseq_u8(s, kr));
    }
    s = vaeseq_u8(s, vld1q_u8(rk[13].as_ptr()));
    s = veorq_u8(s, vld1q_u8(rk[14].as_ptr()));

    let mut out = [0u8; 16];
    vst1q_u8(out.as_mut_ptr(), s);
    out
}

/// Fill `out` with consecutive AES-256-CTR blocks `(row_start + i, col, 0)` on aarch64 AES,
/// interleaving 8 (then 4) independent blocks per batch while keeping AESE+AESMC pairs adjacent
/// for macro-op fusion.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn ctr_rows_bytes_aarch64_256(
    rk: &[[u8; 16]; 15],
    row_start: u32,
    col: u32,
    out: &mut [u8],
) {
    use core::arch::aarch64::*;

    let k = [
        vld1q_u8(rk[0].as_ptr()),
        vld1q_u8(rk[1].as_ptr()),
        vld1q_u8(rk[2].as_ptr()),
        vld1q_u8(rk[3].as_ptr()),
        vld1q_u8(rk[4].as_ptr()),
        vld1q_u8(rk[5].as_ptr()),
        vld1q_u8(rk[6].as_ptr()),
        vld1q_u8(rk[7].as_ptr()),
        vld1q_u8(rk[8].as_ptr()),
        vld1q_u8(rk[9].as_ptr()),
        vld1q_u8(rk[10].as_ptr()),
        vld1q_u8(rk[11].as_ptr()),
        vld1q_u8(rk[12].as_ptr()),
        vld1q_u8(rk[13].as_ptr()),
        vld1q_u8(rk[14].as_ptr()),
    ];

    let mut off = 0usize;
    let mut row = row_start;
    let ptr = out.as_mut_ptr();

    // Eight blocks per batch with the counters built in registers: cores with several AES
    // pipes (Apple performance cores) need more than four blocks in flight to keep them busy.
    let base = vreinterpretq_u32_u8(vld1q_u8(counter_block(0, col, 0).as_ptr()));
    while off + 128 <= out.len() {
        let mut s: [uint8x16_t; 8] = core::array::from_fn(|i| {
            vreinterpretq_u8_u32(vsetq_lane_u32::<0>(row.wrapping_add(i as u32), base))
        });
        for &kr in &k[..13] {
            s[0] = vaesmcq_u8(vaeseq_u8(s[0], kr));
            s[1] = vaesmcq_u8(vaeseq_u8(s[1], kr));
            s[2] = vaesmcq_u8(vaeseq_u8(s[2], kr));
            s[3] = vaesmcq_u8(vaeseq_u8(s[3], kr));
            s[4] = vaesmcq_u8(vaeseq_u8(s[4], kr));
            s[5] = vaesmcq_u8(vaeseq_u8(s[5], kr));
            s[6] = vaesmcq_u8(vaeseq_u8(s[6], kr));
            s[7] = vaesmcq_u8(vaeseq_u8(s[7], kr));
        }
        for (i, si) in s.iter().enumerate() {
            vst1q_u8(ptr.add(off + 16 * i), veorq_u8(vaeseq_u8(*si, k[13]), k[14]));
        }
        off += 128;
        row = row.wrapping_add(8);
    }

    while off + 64 <= out.len() {
        let b0 = counter_block(row, col, 0);
        let b1 = counter_block(row + 1, col, 0);
        let b2 = counter_block(row + 2, col, 0);
        let b3 = counter_block(row + 3, col, 0);

        let mut s0 = vld1q_u8(b0.as_ptr());
        let mut s1 = vld1q_u8(b1.as_ptr());
        let mut s2 = vld1q_u8(b2.as_ptr());
        let mut s3 = vld1q_u8(b3.as_ptr());

        for &kr in &k[..13] {
            s0 = vaesmcq_u8(vaeseq_u8(s0, kr));
            s1 = vaesmcq_u8(vaeseq_u8(s1, kr));
            s2 = vaesmcq_u8(vaeseq_u8(s2, kr));
            s3 = vaesmcq_u8(vaeseq_u8(s3, kr));
        }

        s0 = vaeseq_u8(s0, k[13]);
        s1 = vaeseq_u8(s1, k[13]);
        s2 = vaeseq_u8(s2, k[13]);
        s3 = vaeseq_u8(s3, k[13]);

        s0 = veorq_u8(s0, k[14]);
        s1 = veorq_u8(s1, k[14]);
        s2 = veorq_u8(s2, k[14]);
        s3 = veorq_u8(s3, k[14]);

        vst1q_u8(ptr.add(off), s0);
        vst1q_u8(ptr.add(off + 16), s1);
        vst1q_u8(ptr.add(off + 32), s2);
        vst1q_u8(ptr.add(off + 48), s3);

        off += 64;
        row = row.wrapping_add(4);
    }

    while off < out.len() {
        let ct = encrypt_block_aarch64_256(rk, counter_block(row, col, 0));
        out[off..off + 16].copy_from_slice(&ct);
        off += 16;
        row = row.wrapping_add(1);
    }
}

/// On-demand AES-128-CTR candidate stream starting at block 32 for the rare rejection path.
struct ExtraCandidates<'a> {
    key: &'a Aes128Key,
    row: u32,
    col: u32,
    next_block: u64,
    pending: Option<u64>,
}

impl<'a> ExtraCandidates<'a> {
    #[inline(always)]
    fn new(key: &'a Aes128Key, row: u32, col: u32) -> Self {
        Self {
            key,
            row,
            col,
            next_block: INITIAL_BLOCKS as u64,
            pending: None,
        }
    }

    fn next(&mut self) -> u64 {
        if let Some(hi) = self.pending.take() {
            return hi;
        }
        let ct = self
            .key
            .encrypt_block(counter_block(self.row, self.col, self.next_block));
        self.next_block += 1;
        let lo = u64::from_le_bytes(ct[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(ct[8..16].try_into().unwrap());
        self.pending = Some(hi);
        lo
    }
}

/// Convert 64 initial 64-bit candidates plus an overflow stream into an `Rq` element with every
/// coefficient strictly below `field::P` (exact rejection sampling).
///
/// When all 64 initial candidates are `< P`, `extra_candidates` is never called. Otherwise, each
/// rejected slot (`>= P`) is replaced in ascending index order by the next candidate `< P` pulled
/// from `extra_candidates`.
#[inline]
pub(crate) fn candidates_to_rq<I>(mut initial: [u64; D], mut extra_candidates: I) -> Rq
where
    I: FnMut() -> u64,
{
    let mut any_rejected = false;
    for &v in &initial {
        any_rejected |= v >= P;
    }
    if any_rejected {
        replace_rejected(&mut initial, &mut extra_candidates);
    }
    let mut out = [F::ZERO; D];
    for i in 0..D {
        out[i] = F(initial[i]);
    }
    Rq(out)
}

#[cold]
#[inline(never)]
fn replace_rejected<I>(buf: &mut [u64; D], extra_candidates: &mut I)
where
    I: FnMut() -> u64,
{
    for slot in buf.iter_mut() {
        if *slot >= P {
            loop {
                let v = extra_candidates();
                if v < P {
                    *slot = v;
                    break;
                }
            }
        }
    }
}

/// Small per-thread cache mapping matrix seeds to expanded AES-128 round keys.
struct KeyCache {
    len: usize,
    next_evict: usize,
    seeds: [u64; KEY_CACHE_CAP],
    keys: [Aes128Key; KEY_CACHE_CAP],
}

impl KeyCache {
    const fn new() -> Self {
        Self {
            len: 0,
            next_evict: 0,
            seeds: [0u64; KEY_CACHE_CAP],
            keys: [Aes128Key::ZERO; KEY_CACHE_CAP],
        }
    }

    #[inline]
    fn get_or_insert(&mut self, seed: u64) -> &Aes128Key {
        for i in 0..self.len {
            if self.seeds[i] == seed {
                return &self.keys[i];
            }
        }
        let slot = if self.len < KEY_CACHE_CAP {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.next_evict;
            self.next_evict = (self.next_evict + 1) % KEY_CACHE_CAP;
            s
        };
        self.seeds[slot] = seed;
        self.keys[slot] = Aes128Key::from_seed(seed);
        &self.keys[slot]
    }
}

thread_local! {
    static KEY_CACHE: RefCell<KeyCache> = const { RefCell::new(KeyCache::new()) };
}

/// Deterministically expand one public ring element for `(seed, row, col)` using AES-128-CTR
/// with a thread-local round-key cache.
#[inline]
pub fn public_ring_elt(seed: u64, row: usize, col: usize) -> Rq {
    let row_u32 = u32::try_from(row).expect("matrix row index exceeds u32::MAX");
    let col_u32 = u32::try_from(col).expect("matrix col index exceeds u32::MAX");
    KEY_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let key = cache.get_or_insert(seed);
        let initial = key.ctr_32(row_u32, col_u32);
        let mut extra = ExtraCandidates::new(key, row_u32, col_u32);
        candidates_to_rq(initial, || extra.next())
    })
}

/// Deterministically expand one public ring element for a 256-bit SHAKE256-keyed matrix seed.
#[inline]
pub fn public_ring_elt_256(seed: &[u8; 32], row: usize, col: usize) -> Rq {
    Aes128Key::from_seed_256(seed).expand_ring_elt(row, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    // FIPS-197 Appendix C.1 (AES-128) test vector.
    const FIPS_C1_KEY: [u8; 16] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
    ];
    const FIPS_C1_PT: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    const FIPS_C1_CT: [u8; 16] = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];

    // FIPS-197 Appendix B (AES-128) test vector.
    const FIPS_B_KEY: [u8; 16] = [
        0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6,
        0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c,
    ];
    const FIPS_B_PT: [u8; 16] = [
        0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d,
        0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34,
    ];
    const FIPS_B_CT: [u8; 16] = [
        0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb,
        0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32,
    ];

    #[test]
    fn fips197_kats_all_backends() {
        let k_c1 = Aes128Key::new(FIPS_C1_KEY);
        assert_eq!(k_c1.encrypt_block_portable(FIPS_C1_PT), FIPS_C1_CT);
        assert_eq!(k_c1.encrypt_block(FIPS_C1_PT), FIPS_C1_CT);

        let k_b = Aes128Key::new(FIPS_B_KEY);
        assert_eq!(k_b.encrypt_block_portable(FIPS_B_PT), FIPS_B_CT);
        assert_eq!(k_b.encrypt_block(FIPS_B_PT), FIPS_B_CT);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            // SAFETY: AES-NI support was detected above.
            unsafe {
                assert_eq!(encrypt_block_aesni(&k_c1.rk, FIPS_C1_PT), FIPS_C1_CT);
                assert_eq!(encrypt_block_aesni(&k_b.rk, FIPS_B_PT), FIPS_B_CT);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: ARMv8 AES support was detected above.
            unsafe {
                assert_eq!(encrypt_block_aarch64(&k_c1.rk, FIPS_C1_PT), FIPS_C1_CT);
                assert_eq!(encrypt_block_aarch64(&k_b.rk, FIPS_B_PT), FIPS_B_CT);
            }
        }
    }

    #[test]
    fn backends_agree_on_blocks_and_ctr32() {
        let seeds = [0u64, 1, 42, 0xC0FFEE, u64::MAX];
        let coords = [
            (0u32, 0u32),
            (0, 1),
            (1, 0),
            (17, 123_456),
            (u32::MAX, 0),
            (0, u32::MAX),
            (u32::MAX, u32::MAX),
        ];

        for &seed in &seeds {
            let key = Aes128Key::from_seed(seed);
            for &(row, col) in &coords {
                for blk in [0u64, 1, 7, 31, 32, 33, (1u64 << 32) + 5] {
                    let pt = counter_block(row, col, blk);
                    let expected = key.encrypt_block_portable(pt);
                    assert_eq!(key.encrypt_block(pt), expected);

                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("aes") {
                        // SAFETY: AES-NI support was detected above.
                        let got = unsafe { encrypt_block_aesni(&key.rk, pt) };
                        assert_eq!(got, expected);
                    }

                    #[cfg(target_arch = "aarch64")]
                    if std::arch::is_aarch64_feature_detected!("aes") {
                        // SAFETY: ARMv8 AES support was detected above.
                        let got = unsafe { encrypt_block_aarch64(&key.rk, pt) };
                        assert_eq!(got, expected);
                    }
                }

                let expected_32 = key.ctr_32_portable(row, col);
                assert_eq!(key.ctr_32(row, col), expected_32);

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("aes") {
                    // SAFETY: AES-NI support was detected above.
                    let got_32 = unsafe { ctr_32_aesni(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes256_allowed() {
                    // SAFETY: AVX2 + VAES + AES-NI support was verified above.
                    let got_32 = unsafe { ctr_32_vaes256(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }

                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("aes") {
                    // SAFETY: ARMv8 AES support was detected above.
                    let got_32 = unsafe { ctr_32_aarch64(&key.rk, row, col) };
                    assert_eq!(got_32, expected_32);
                }
            }
        }
    }

    #[test]
    fn ctr_rows_bytes_agrees_across_backends_and_lengths() {
        let key = Aes128Key::from_seed(0x51E1_E001);
        let cases: &[(u32, u32, usize)] = &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 7, 3),
            (0, 7, 4),
            (0, 7, 7),
            (0, 7, 8),
            (0, 7, 9),
            (0, 7, 15),
            (0, 7, 16),
            (0, 7, 17),
            (0, 7, 31),
            (0, 7, 32),
            (0, 7, 33),
            (0, 123_456, 256),
            (u32::MAX, u32::MAX, 1),
            (u32::MAX - 7, 42, 8),
            (u32::MAX - 8, u32::MAX, 9),
            (u32::MAX - 15, 42, 16),
            (u32::MAX - 16, u32::MAX, 17),
        ];

        for &(row_start, col, num_blocks) in cases {
            let len = num_blocks * 16;
            let mut expected = vec![0u8; len];
            for i in 0..num_blocks {
                let ct = key.encrypt_block_portable(counter_block(row_start + i as u32, col, 0));
                expected[i * 16..(i + 1) * 16].copy_from_slice(&ct);
            }

            let mut got_port = vec![0u8; len];
            key.ctr_rows_bytes_portable(row_start, col, &mut got_port);
            assert_eq!(got_port, expected);

            let mut got_disp = vec![0u8; len];
            key.ctr_rows_bytes(row_start, col, &mut got_disp);
            assert_eq!(got_disp, expected);

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("aes") {
                let mut got_hw = vec![0u8; len];
                // SAFETY: AES-NI support was detected above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_aesni(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }

            #[cfg(target_arch = "x86_64")]
            if crate::simd::vaes256_allowed() {
                let mut got_hw = vec![0u8; len];
                // SAFETY: AVX2 + VAES + AES-NI support was verified above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_vaes256(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("aes") {
                let mut got_hw = vec![0u8; len];
                // SAFETY: ARMv8 AES support was detected above and len is a multiple of 16.
                unsafe { ctr_rows_bytes_aarch64(&key.rk, row_start, col, &mut got_hw) };
                assert_eq!(got_hw, expected);
            }
        }
    }

    #[test]
    fn key_derivation_layout_cache_and_distinctness() {
        for seed in [0u64, 1, 0xC0FFEE, 0x0123_4567_89ab_cdef, u64::MAX] {
            let mut input = Vec::with_capacity(24);
            input.extend_from_slice(b"stele-matrix-key");
            input.extend_from_slice(&seed.to_le_bytes());
            let mut xof = Shake256::new();
            xof.absorb(&input);
            let mut expected = [0u8; 16];
            xof.squeeze(&mut expected);
            assert_eq!(derive_key(seed), expected);
        }
        assert_ne!(derive_key(0), derive_key(1));

        let blk = counter_block(0x0102_0304, 0x0506_0708, 0x090a_0b0c_0d0e_0f10);
        assert_eq!(
            blk,
            [
                0x04, 0x03, 0x02, 0x01,
                0x08, 0x07, 0x06, 0x05,
                0x10, 0x0f, 0x0e, 0x0d,
                0x0c, 0x0b, 0x0a, 0x09,
            ]
        );

        // Test seed 0 first on a fresh thread so an empty cache slot cannot alias seed 0.
        let from_fresh_thread = std::thread::spawn(|| public_ring_elt(0, 3, 7))
            .join()
            .unwrap();
        let uncached_zero = Aes128Key::from_seed(0).expand_ring_elt(3, 7);
        assert_eq!(from_fresh_thread.0, uncached_zero.0);
        assert_eq!(public_ring_elt(0, 3, 7).0, uncached_zero.0);
        assert_eq!(crate::ring::public_ring_elt(0, 3, 7).0, uncached_zero.0);

        // Touch more than KEY_CACHE_CAP distinct seeds to exercise eviction, then re-query.
        let baseline: Vec<Rq> = (0..(KEY_CACHE_CAP as u64 + 6))
            .map(|s| public_ring_elt(s, 5, 11))
            .collect();
        for (i, &expected) in baseline.iter().enumerate() {
            let s = i as u64;
            assert_eq!(public_ring_elt(s, 5, 11).0, expected.0);
            assert_eq!(Aes128Key::from_seed(s).expand_ring_elt(5, 11).0, expected.0);
        }

        // Coefficients strictly < P and pairwise distinct across (seed, row, col).
        let mut seen = Vec::new();
        for seed in [0u64, 42, 0xC0FFEE] {
            for row in 0..8usize {
                for col in 0..8usize {
                    let elt = public_ring_elt(seed, row, col);
                    for c in elt.0 {
                        assert!(c.0 < P, "coefficient {} >= P", c.0);
                    }
                    seen.push(elt);
                }
            }
        }
        for i in 0..seen.len() {
            for j in (i + 1)..seen.len() {
                assert_ne!(seen[i].0, seen[j].0, "collision between entries {i} and {j}");
            }
        }
    }

    #[test]
    fn rejection_sampling_and_extra_candidates() {
        // 1. Common path: all 64 candidates strictly below P; overflow stream must not be called.
        let mut all_valid = [0u64; D];
        for (i, slot) in all_valid.iter_mut().enumerate() {
            *slot = if i == D - 1 { P - 1 } else { i as u64 * 17 };
        }
        let rq = candidates_to_rq(all_valid, || panic!("overflow should not be called"));
        for (got, &expected) in rq.0.iter().zip(all_valid.iter()) {
            assert_eq!(*got, F(expected));
        }

        // 2. Selective rejections at slots 0, 31, and 63, with rejected values in the overflow too.
        let mut mixed = all_valid;
        mixed[0] = P;
        mixed[31] = P + 1;
        mixed[63] = u64::MAX;
        let overflow = [P, u64::MAX, 111, P + 42, 222, P, P + 7, 333, 999];
        let mut idx = 0usize;
        let rq_mixed = candidates_to_rq(mixed, || {
            let v = overflow[idx];
            idx += 1;
            v
        });
        assert_eq!(idx, 8);
        for (i, (&got, &orig)) in rq_mixed.0.iter().zip(all_valid.iter()).enumerate() {
            assert!(got.0 < P);
            match i {
                0 => assert_eq!(got, F(111)),
                31 => assert_eq!(got, F(222)),
                63 => assert_eq!(got, F(333)),
                _ => assert_eq!(got, F(orig)),
            }
        }

        // 3. Every initial candidate rejected.
        let all_bad = [u64::MAX; D];
        let mut step = 0u64;
        let rq_all_bad = candidates_to_rq(all_bad, || {
            let cur = step;
            step += 1;
            if cur.is_multiple_of(2) {
                P + (cur / 2)
            } else {
                (cur / 2) * 3 + 1
            }
        });
        assert_eq!(step, (D as u64) * 2);
        for i in 0..D {
            assert_eq!(rq_all_bad.0[i], F((i as u64) * 3 + 1));
            assert!(rq_all_bad.0[i].0 < P);
        }

        // 4. ExtraCandidates stream matches blocks 32 onward and integrates with candidates_to_rq.
        let key = Aes128Key::from_seed(0xBEEF);
        let (row, col) = (4u32, 9u32);
        let mut extra = ExtraCandidates::new(&key, row, col);
        for blk in 32u64..36 {
            let ct = key.encrypt_block(counter_block(row, col, blk));
            let lo = u64::from_le_bytes(ct[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(ct[8..16].try_into().unwrap());
            assert_eq!(extra.next(), lo);
            assert_eq!(extra.next(), hi);
        }
        let mut initial = key.ctr_32(row, col);
        for v in &mut initial {
            if *v >= P {
                *v = 0;
            }
        }
        initial[2] = P;
        initial[59] = u64::MAX;
        let mut extra_e2e = ExtraCandidates::new(&key, row, col);
        let rq = candidates_to_rq(initial, || extra_e2e.next());
        let b32 = key.encrypt_block(counter_block(row, col, 32));
        let b32_lo = u64::from_le_bytes(b32[0..8].try_into().unwrap());
        let b32_hi = u64::from_le_bytes(b32[8..16].try_into().unwrap());
        if b32_lo < P && b32_hi < P {
            assert_eq!(rq.0[2], F(b32_lo));
            assert_eq!(rq.0[59], F(b32_hi));
        }
        for c in rq.0 {
            assert!(c.0 < P);
        }
    }

    #[test]
    fn derive_key_256_and_ring_expansion_match_shake256() {
        let seed_a = [0x11u8; 32];
        let mut seed_b = seed_a;
        seed_b[31] ^= 1;

        let mut xof = Shake256::new();
        xof.absorb(KEY_DOMAIN_256);
        xof.absorb(&seed_a);
        let mut expected_key = [0u8; 16];
        xof.squeeze(&mut expected_key);

        assert_eq!(derive_key_256(&seed_a), expected_key);
        assert_ne!(derive_key_256(&seed_a), derive_key_256(&seed_b));

        let key = Aes128Key::from_seed_256(&seed_a);
        let elt = public_ring_elt_256(&seed_a, 2, 7);
        assert_eq!(elt.0, key.expand_ring_elt(2, 7).0);
        assert_ne!(elt.0, public_ring_elt_256(&seed_b, 2, 7).0);
        assert!(elt.0.iter().all(|c| c.0 < P));
    }

    #[test]
    fn vaes512_and_fallback_dispatch_match() {
        let has_vaes512 = crate::simd::with_no_avx512_env(None, crate::simd::vaes512_allowed);
        if !has_vaes512 {
            return;
        }
        let key = Aes128Key::from_seed(0x51E1_E512);
        for &(row, col) in &[(0u32, 0u32), (7, 42), (u32::MAX, 11)] {
            let v_ctr = crate::simd::with_no_avx512_env(None, || key.ctr_32(row, col));
            let fb_ctr = crate::simd::with_no_avx512_env(Some("1"), || key.ctr_32(row, col));
            assert_eq!(v_ctr, fb_ctr);
            assert_eq!(v_ctr, key.ctr_32_portable(row, col));

            let v_elt =
                crate::simd::with_no_avx512_env(None, || key.expand_ring_elt(row as usize, col as usize));
            let fb_elt = crate::simd::with_no_avx512_env(Some("1"), || {
                key.expand_ring_elt(row as usize, col as usize)
            });
            assert_eq!(v_elt.0, fb_elt.0);
        }
        // Cover below, at, and above the 16-block (VAES-256) and 32-block (VAES-512) strides.
        for &num_blocks in &[0usize, 1, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let mut v_out = vec![0u8; num_blocks * 16];
            let mut fb_out = vec![0u8; num_blocks * 16];
            crate::simd::with_no_avx512_env(None, || key.ctr_rows_bytes(13, 99, &mut v_out));
            crate::simd::with_no_avx512_env(Some("1"), || key.ctr_rows_bytes(13, 99, &mut fb_out));
            assert_eq!(v_out, fb_out, "VAES-512 vs fallback mismatch at blocks={num_blocks}");
        }

        let key256 = Aes256Key::new([0x5Au8; 32]);
        for &num_blocks in &[0usize, 1, 8, 15, 16, 17, 31, 32, 33, 64, 65] {
            let mut v_out = vec![0u8; num_blocks * 16];
            let mut fb_out = vec![0u8; num_blocks * 16];
            crate::simd::with_no_avx512_env(None, || key256.ctr_rows_bytes(13, 99, &mut v_out));
            crate::simd::with_no_avx512_env(Some("1"), || key256.ctr_rows_bytes(13, 99, &mut fb_out));
            assert_eq!(
                v_out, fb_out,
                "AES-256 VAES-512 vs fallback mismatch at blocks={num_blocks}"
            );
        }
    }

    // FIPS-197 Appendix C.3 (AES-256) test vector.
    const FIPS_C3_KEY: [u8; 32] = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
    ];
    const FIPS_C3_PT: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    const FIPS_C3_CT: [u8; 16] = [
        0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf,
        0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
    ];

    // NIST SP 800-38A Appendix F.5.5 (CTR-AES256.Encrypt) test vector.
    const SP800_38A_F55_KEY: [u8; 32] = [
        0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe,
        0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d, 0x77, 0x81,
        0x1f, 0x35, 0x2c, 0x07, 0x3b, 0x61, 0x08, 0xd7,
        0x2d, 0x98, 0x10, 0xa3, 0x09, 0x14, 0xdf, 0xf4,
    ];
    const SP800_38A_F55_IV: [u8; 16] = [
        0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7,
        0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
    ];
    const SP800_38A_F55_PT: [u8; 64] = [
        0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96,
        0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93, 0x17, 0x2a,
        0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c,
        0x9e, 0xb7, 0x6f, 0xac, 0x45, 0xaf, 0x8e, 0x51,
        0x30, 0xc8, 0x1c, 0x46, 0xa3, 0x5c, 0xe4, 0x11,
        0xe5, 0xfb, 0xc1, 0x19, 0x1a, 0x0a, 0x52, 0xef,
        0xf6, 0x9f, 0x24, 0x45, 0xdf, 0x4f, 0x9b, 0x17,
        0xad, 0x2b, 0x41, 0x7b, 0xe6, 0x6c, 0x37, 0x10,
    ];
    const SP800_38A_F55_CT: [u8; 64] = [
        0x60, 0x1e, 0xc3, 0x13, 0x77, 0x57, 0x89, 0xa5,
        0xb7, 0xa7, 0xf5, 0x04, 0xbb, 0xf3, 0xd2, 0x28,
        0xf4, 0x43, 0xe3, 0xca, 0x4d, 0x62, 0xb5, 0x9a,
        0xca, 0x84, 0xe9, 0x90, 0xca, 0xca, 0xf5, 0xc5,
        0x2b, 0x09, 0x30, 0xda, 0xa2, 0x3d, 0xe9, 0x4c,
        0xe8, 0x70, 0x17, 0xba, 0x2d, 0x84, 0x98, 0x8d,
        0xdf, 0xc9, 0xc5, 0x8d, 0xb6, 0x7a, 0xad, 0xa6,
        0x13, 0xc2, 0xdd, 0x08, 0x45, 0x79, 0x41, 0xa6,
    ];

    #[test]
    fn aes256_fips197_c3_and_sp800_38a_f55_all_backends() {
        // 1. FIPS-197 Appendix C.3 single-block AES-256 vector.
        let k_c3 = Aes256Key::new(FIPS_C3_KEY);
        assert_eq!(k_c3.encrypt_block_portable(FIPS_C3_PT), FIPS_C3_CT);
        assert_eq!(k_c3.encrypt_block(FIPS_C3_PT), FIPS_C3_CT);

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            // SAFETY: AES-NI support was detected above.
            let got = unsafe { encrypt_block_aesni_256(&k_c3.rk, FIPS_C3_PT) };
            assert_eq!(got, FIPS_C3_CT);
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: ARMv8 AES support was detected above.
            let got = unsafe { encrypt_block_aarch64_256(&k_c3.rk, FIPS_C3_PT) };
            assert_eq!(got, FIPS_C3_CT);
        }

        // 2. NIST SP 800-38A Appendix F.5.5 4-block AES-256-CTR vector.
        let k_ctr = Aes256Key::new(SP800_38A_F55_KEY);
        let mut buf = SP800_38A_F55_PT;
        k_ctr.ctr_xor_be(SP800_38A_F55_IV, &mut buf);
        assert_eq!(buf, SP800_38A_F55_CT);

        // Verify each SP 800-38A counter block independently across portable and hardware paths.
        let base_ctr = u128::from_be_bytes(SP800_38A_F55_IV);
        for blk_idx in 0..4usize {
            let ctr_blk = base_ctr.wrapping_add(blk_idx as u128).to_be_bytes();
            let ks_port = k_ctr.encrypt_block_portable(ctr_blk);
            let ks_disp = k_ctr.encrypt_block(ctr_blk);
            assert_eq!(ks_disp, ks_port);

            let mut expected_ks = [0u8; 16];
            for j in 0..16 {
                expected_ks[j] =
                    SP800_38A_F55_PT[blk_idx * 16 + j] ^ SP800_38A_F55_CT[blk_idx * 16 + j];
            }
            assert_eq!(ks_port, expected_ks, "SP 800-38A F.5.5 keystream mismatch at blk {blk_idx}");

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("aes") {
                // SAFETY: AES-NI support was detected above.
                let ks_hw = unsafe { encrypt_block_aesni_256(&k_ctr.rk, ctr_blk) };
                assert_eq!(ks_hw, expected_ks);
            }

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: ARMv8 AES support was detected above.
                let ks_hw = unsafe { encrypt_block_aarch64_256(&k_ctr.rk, ctr_blk) };
                assert_eq!(ks_hw, expected_ks);
            }
        }
    }

    #[test]
    fn aes256_ctr_rows_bytes_agrees_across_backends_and_lengths() {
        let keys = [Aes256Key::new(FIPS_C3_KEY), Aes256Key::new(SP800_38A_F55_KEY)];
        let cases: &[(u32, u32, usize)] = &[
            (0, 0, 0),
            (0, 0, 1),
            (0, 7, 3),
            (0, 7, 4),
            (0, 7, 7),
            (0, 7, 8),
            (0, 7, 9),
            (0, 7, 15),
            (0, 7, 16),
            (0, 7, 17),
            (0, 7, 31),
            (0, 7, 32),
            (0, 7, 33),
            (0, 123_456, 256),
            (u32::MAX, u32::MAX, 1),
            (u32::MAX - 7, 42, 8),
            (u32::MAX - 8, u32::MAX, 9),
            (u32::MAX - 15, 42, 16),
            (u32::MAX - 16, u32::MAX, 17),
            (u32::MAX - 31, 42, 32),
            (u32::MAX - 32, u32::MAX, 33),
        ];

        for key in &keys {
            for &(row_start, col, num_blocks) in cases {
                let len = num_blocks * 16;
                let mut expected = vec![0u8; len];
                for i in 0..num_blocks {
                    let ct = key.encrypt_block_portable(counter_block(row_start + i as u32, col, 0));
                    expected[i * 16..(i + 1) * 16].copy_from_slice(&ct);
                }

                let mut got_port = vec![0u8; len];
                key.ctr_rows_bytes_portable(row_start, col, &mut got_port);
                assert_eq!(got_port, expected);

                let mut got_disp = vec![0u8; len];
                key.ctr_rows_bytes(row_start, col, &mut got_disp);
                assert_eq!(got_disp, expected);

                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("aes") {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AES-NI support was detected above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_aesni_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes256_allowed() {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AVX2 + VAES + AES-NI support was verified above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_vaes256_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "x86_64")]
                if crate::simd::vaes512_allowed() {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: AVX-512F + VAES + AES-NI support was verified above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_vaes_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }

                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("aes") {
                    let mut got_hw = vec![0u8; len];
                    // SAFETY: ARMv8 AES support was detected above and len is a multiple of 16.
                    unsafe { ctr_rows_bytes_aarch64_256(&key.rk, row_start, col, &mut got_hw) };
                    assert_eq!(got_hw, expected);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_prg_ctr_local() {
        use std::hint::black_box;
        use std::time::Instant;

        let key = Aes128Key::from_seed(0x51E1_EBEC);
        let key256 = Aes256Key::new(FIPS_C3_KEY);
        let n_ctr32 = 200_000usize;
        let n_cols = 40_000usize; // 4096 B each = 163.84 MB
        let mut buf = [0u8; 4096];

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("aes") {
            let mut acc = 0u64;
            let t0 = Instant::now();
            for i in 0..n_ctr32 {
                let r = unsafe { ctr_32_aesni(&key.rk, (i & 15) as u32, i as u32) };
                acc ^= r[0];
            }
            let dt_aesni = t0.elapsed().as_secs_f64();
            black_box(acc);

            let t0 = Instant::now();
            for i in 0..n_cols {
                unsafe { ctr_rows_bytes_aesni(&key.rk, 0, i as u32, &mut buf) };
                black_box(buf[0]);
            }
            let dt_rows_aesni = t0.elapsed().as_secs_f64();

            let t0 = Instant::now();
            for i in 0..n_cols {
                unsafe { ctr_rows_bytes_aesni_256(&key256.rk, 0, i as u32, &mut buf) };
                black_box(buf[0]);
            }
            let dt_rows_aesni_256 = t0.elapsed().as_secs_f64();

            eprintln!(
                "prg ctr_32       aes128 aesni  : {:.2} ms ({:.1} ns/elt, {:.2} GB/s)",
                dt_aesni * 1e3,
                dt_aesni * 1e9 / n_ctr32 as f64,
                (n_ctr32 as f64 * 512.0) / dt_aesni / 1e9,
            );
            eprintln!(
                "prg ctr_rows     aes128 aesni  : {:.2} ms ({:.1} ns/4KB, {:.2} GB/s)",
                dt_rows_aesni * 1e3,
                dt_rows_aesni * 1e9 / n_cols as f64,
                (n_cols as f64 * 4096.0) / dt_rows_aesni / 1e9,
            );
            eprintln!(
                "prg ctr_rows     aes256 aesni  : {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                dt_rows_aesni_256 * 1e3,
                dt_rows_aesni_256 * 1e9 / n_cols as f64,
                (n_cols as f64 * 4096.0) / dt_rows_aesni_256 / 1e9,
                dt_rows_aesni_256 / dt_rows_aesni,
            );

            if crate::simd::vaes256_allowed() {
                let mut acc = 0u64;
                let t0 = Instant::now();
                for i in 0..n_ctr32 {
                    let r = unsafe { ctr_32_vaes256(&key.rk, (i & 15) as u32, i as u32) };
                    acc ^= r[0];
                }
                let dt_v256 = t0.elapsed().as_secs_f64();
                black_box(acc);

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes256(&key.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v256 = t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes256_256(&key256.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v256_256 = t0.elapsed().as_secs_f64();

                eprintln!(
                    "prg ctr_32       aes128 vaes256: {:.2} ms ({:.1} ns/elt, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_v256 * 1e3,
                    dt_v256 * 1e9 / n_ctr32 as f64,
                    (n_ctr32 as f64 * 512.0) / dt_v256 / 1e9,
                    dt_aesni / dt_v256,
                );
                eprintln!(
                    "prg ctr_rows     aes128 vaes256: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_rows_v256 * 1e3,
                    dt_rows_v256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v256 / 1e9,
                    dt_rows_aesni / dt_rows_v256,
                );
                eprintln!(
                    "prg ctr_rows     aes256 vaes256: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                    dt_rows_v256_256 * 1e3,
                    dt_rows_v256_256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v256_256 / 1e9,
                    dt_rows_v256_256 / dt_rows_v256,
                );
            }

            if crate::simd::vaes512_allowed() {
                let mut acc = 0u64;
                let t0 = Instant::now();
                for i in 0..n_ctr32 {
                    let r = unsafe { ctr_32_vaes(&key.rk, (i & 15) as u32, i as u32) };
                    acc ^= r[0];
                }
                let dt_v512 = t0.elapsed().as_secs_f64();
                black_box(acc);

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes(&key.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v512 = t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for i in 0..n_cols {
                    unsafe { ctr_rows_bytes_vaes_256(&key256.rk, 0, i as u32, &mut buf) };
                    black_box(buf[0]);
                }
                let dt_rows_v512_256 = t0.elapsed().as_secs_f64();

                eprintln!(
                    "prg ctr_32       aes128 vaes512: {:.2} ms ({:.1} ns/elt, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_v512 * 1e3,
                    dt_v512 * 1e9 / n_ctr32 as f64,
                    (n_ctr32 as f64 * 512.0) / dt_v512 / 1e9,
                    dt_aesni / dt_v512,
                );
                eprintln!(
                    "prg ctr_rows     aes128 vaes512: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aesni)",
                    dt_rows_v512 * 1e3,
                    dt_rows_v512 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v512 / 1e9,
                    dt_rows_aesni / dt_rows_v512,
                );
                eprintln!(
                    "prg ctr_rows     aes256 vaes512: {:.2} ms ({:.1} ns/4KB, {:.2} GB/s, {:.2}x vs aes128)",
                    dt_rows_v512_256 * 1e3,
                    dt_rows_v512_256 * 1e9 / n_cols as f64,
                    (n_cols as f64 * 4096.0) / dt_rows_v512_256 / 1e9,
                    dt_rows_v512_256 / dt_rows_v512,
                );
            }
        }
    }

    #[test]
    fn expand_ring_elt_ntt_matches_expand_and_forward() {
        let key64 = Aes128Key::from_seed(0x000A_11CE_0001_u64);
        let key256 = Aes128Key::from_seed_256(&[0x5Au8; 32]);
        for key in [&key64, &key256] {
            for row in [0usize, 1, 7, 19] {
                for col in [0usize, 1, 2, 13, 63, 128, 1025] {
                    let expected = crate::mac16::RqNtt::forward(&key.expand_ring_elt(row, col));
                    let got = key.expand_ring_elt_ntt(row, col);
                    assert_eq!(got.0, expected.0, "mismatch row={row} col={col}");
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2_allowed() {
            // Verify the AVX2 vectorized `< P` predicate on exact boundary values.
            let mut x = [P - 1; D];
            x[0] = 0;
            x[17] = 1;
            x[63] = P - 1;
            // SAFETY: `avx2_allowed()` verified AVX2 support.
            assert!(unsafe { all_lt_p_avx2(&x) });
            for bad_pos in [0usize, 3, 4, 31, 63] {
                for bad_val in [P, P + 1, u64::MAX] {
                    let mut bad = x;
                    bad[bad_pos] = bad_val;
                    assert!(
                        !unsafe { all_lt_p_avx2(&bad) },
                        "failed to reject pos={bad_pos} val={bad_val:#x}"
                    );
                }
            }
        }
    }
}
