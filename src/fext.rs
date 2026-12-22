//! Quadratic extension field F_{q^2} = F_q[u] / (u^2 - 3) over F_q (q = 2^64 - 2^32 - 31).
//!
//! Because q = 1 (mod 4) and q = 2 (mod 3), quadratic reciprocity gives (3 / q) = (q / 3) = -1,
//! so u^2 - 3 is irreducible over F_q. Multiplication by the non-residue eta = 3 costs two
//! base-field additions.

use crate::field::{F, P};
use crate::xof::Shake256;
use core::ops::{Add, Mul, Neg, Sub};

/// Quadratic non-residue defining F_{q^2} = F_q[u] / (u^2 - ETA).
pub const ETA: u64 = 3;

/// Base-field constant `3^((q - 1) / 4) mod q` governing the Frobenius image of `v` in
/// `F_{q^4} = F_{q^2}[v] / (v^2 - u)`: `v^q = FROB_V_COEFF * v`, with `FROB_V_COEFF^2 = -1 (mod q)`.
pub const FROB_V_COEFF: F = F(0xAA83_12B7_D1A1_F52F);

impl F {
    /// Strict canonical constructor: returns `None` if `raw >= P`.
    #[inline(always)]
    pub fn from_canonical(raw: u64) -> Option<F> {
        if raw < P {
            Some(F(raw))
        } else {
            None
        }
    }

    /// Returns `true` iff this element's backing word is in canonical range `[0, P)`.
    #[inline(always)]
    pub fn is_canonical(self) -> bool {
        self.0 < P
    }

    /// Additive inverse in F_q for a canonical element.
    #[inline(always)]
    pub fn neg(self) -> F {
        if self.0 == 0 {
            F::ZERO
        } else {
            F(P - self.0)
        }
    }

    /// Multiply by the non-residue `ETA = 3` modulo `P` using a single 128-bit fold
    /// (`3 * x < 3 * 2^64`, so the high limb lies in `{0, 1, 2}` and one reduction step suffices).
    #[inline(always)]
    pub fn mul_eta(self) -> F {
        const EPSILON: u64 = (1u64 << 32) + 31;
        let prod = (self.0 as u128) * (ETA as u128);
        let lo = prod as u64;
        let hi = (prod >> 64) as u64;
        let (s, carry) = lo.overflowing_add(hi * EPSILON);
        if carry {
            F(s + EPSILON)
        } else if s >= P {
            F(s - P)
        } else {
            F(s)
        }
    }

    /// Rejection-sample a uniform element in `[0, P)` from a SHAKE256 stream.
    ///
    /// Rejection probability is `(2^64 - P) / 2^64 ≈ 2^-32`, yielding zero modular bias.
    pub fn sample_uniform(xof: &mut Shake256) -> F {
        let mut buf = [0u8; 8];
        loop {
            xof.squeeze(&mut buf);
            let w = u64::from_le_bytes(buf);
            if w < P {
                return F(w);
            }
        }
    }
}

/// Element `c0 + c1 * u` in `F_{q^2} = F_q[u] / (u^2 - 3)`, serialized as 16 little-endian
/// bytes (`c0 || c1`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Fq2 {
    pub c0: F,
    pub c1: F,
}

impl Fq2 {
    pub const ZERO: Fq2 = Fq2 { c0: F::ZERO, c1: F::ZERO };
    pub const ONE: Fq2 = Fq2 { c0: F::ONE, c1: F::ZERO };
    pub const U: Fq2 = Fq2 { c0: F::ZERO, c1: F::ONE };

    #[inline(always)]
    pub const fn new(c0: F, c1: F) -> Fq2 {
        Fq2 { c0, c1 }
    }

    /// Embed a base-field element `x` as `x + 0 * u`.
    #[inline(always)]
    pub const fn from_base(x: F) -> Fq2 {
        Fq2 { c0: x, c1: F::ZERO }
    }

    /// Embed an unsigned integer modulo `P` into the base component.
    #[inline(always)]
    pub fn from_u64(x: u64) -> Fq2 {
        Fq2::from_base(F::from_u64(x))
    }

    /// Embed a signed integer modulo `P` into the base component (`-x -> P - (x mod P)`).
    #[inline(always)]
    pub fn from_i64(x: i64) -> Fq2 {
        let f = if x >= 0 {
            F::from_u64(x as u64)
        } else {
            F::from_u64(x.unsigned_abs()).neg()
        };
        Fq2::from_base(f)
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.c0.0 == 0 && self.c1.0 == 0
    }

    /// Returns `true` iff both limbs lie strictly below `P`.
    #[inline(always)]
    pub fn is_canonical(self) -> bool {
        self.c0.is_canonical() && self.c1.is_canonical()
    }

    #[inline(always)]
    pub fn add(self, o: Fq2) -> Fq2 {
        Fq2 { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1) }
    }

    #[inline(always)]
    pub fn sub(self, o: Fq2) -> Fq2 {
        Fq2 { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1) }
    }

    #[inline(always)]
    pub fn neg(self) -> Fq2 {
        Fq2 { c0: self.c0.neg(), c1: self.c1.neg() }
    }

    /// Conjugate `c0 - c1 * u`, which coincides with the Frobenius endomorphism `a -> a^q`.
    #[inline(always)]
    pub fn conj(self) -> Fq2 {
        Fq2 { c0: self.c0, c1: self.c1.neg() }
    }

    /// Frobenius automorphism `a -> a^q = c0 - c1 * u` in `F_{q^2} / F_q`.
    #[inline(always)]
    pub fn frobenius(self) -> Fq2 {
        self.conj()
    }

    /// Multiply by a base-field scalar `s` (2 base-field multiplications).
    #[inline(always)]
    pub fn mul_f(self, s: F) -> Fq2 {
        Fq2 { c0: self.c0.mul(s), c1: self.c1.mul(s) }
    }

    /// Multiply by the quadratic non-residue `xi = u` in `F_{q^2}`:
    /// `u * (c0 + c1 * u) = 3 * c1 + c0 * u` (two base additions, zero multiplications).
    #[inline(always)]
    pub fn mul_u(self) -> Fq2 {
        Fq2 { c0: self.c1.mul_eta(), c1: self.c0 }
    }

    /// Field multiplication using Karatsuba (3 base-field multiplications):
    /// `m0 = a0 * b0`, `m1 = a1 * b1`, `m2 = (a0 + a1) * (b0 + b1)`,
    /// `c0 = m0 + 3 * m1`, `c1 = m2 - m0 - m1`.
    #[inline(always)]
    pub fn mul(self, o: Fq2) -> Fq2 {
        let m0 = self.c0.mul(o.c0);
        let m1 = self.c1.mul(o.c1);
        let m2 = self.c0.add(self.c1).mul(o.c0.add(o.c1));
        Fq2 { c0: m0.add(m1.mul_eta()), c1: m2.sub(m0).sub(m1) }
    }

    /// Field squaring using 2 base-field multiplications:
    /// `p = (a0 + a1) * (a0 + 3 * a1)`, `m = a0 * a1`,
    /// `c0 = p - 4 * m`, `c1 = 2 * m`.
    #[inline(always)]
    pub fn square(self) -> Fq2 {
        let p = self.c0.add(self.c1).mul(self.c0.add(self.c1.mul_eta()));
        let m = self.c0.mul(self.c1);
        let two_m = m.add(m);
        let four_m = two_m.add(two_m);
        Fq2 { c0: p.sub(four_m), c1: two_m }
    }

    /// Relative norm `N(a) = a * conj(a) = c0^2 - 3 * c1^2` in `F_q`.
    #[inline(always)]
    pub fn norm(self) -> F {
        self.c0.mul(self.c0).sub(self.c1.mul(self.c1).mul_eta())
    }

    /// Multiplicative inverse in `F_{q^2}` (1 base-field inversion + 4 base-field multiplications).
    ///
    /// Panics if `self == Fq2::ZERO`.
    pub fn inv(self) -> Fq2 {
        assert!(!self.is_zero(), "inverse of zero in Fq2");
        let n_inv = self.norm().inv();
        Fq2 { c0: self.c0.mul(n_inv), c1: self.c1.neg().mul(n_inv) }
    }

    /// Exponentiation `self^e` by binary square-and-multiply.
    pub fn pow(self, mut e: u64) -> Fq2 {
        let mut base = self;
        let mut acc = Fq2::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.square();
            e >>= 1;
        }
        acc
    }

    /// Exponentiation `self^e` for 128-bit exponents (e.g. group order `q^2 - 1`).
    pub fn pow_u128(self, mut e: u128) -> Fq2 {
        let mut base = self;
        let mut acc = Fq2::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.square();
            e >>= 1;
        }
        acc
    }

    /// Serialize as 16 little-endian bytes (`c0 || c1`).
    #[inline]
    pub fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.c0.0.to_le_bytes());
        out[8..16].copy_from_slice(&self.c1.0.to_le_bytes());
        out
    }

    /// Deserialize 16 little-endian bytes, rejecting any limb `>= P`.
    #[inline]
    pub fn from_bytes_canonical(b: &[u8; 16]) -> Option<Fq2> {
        let raw0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let raw1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        Some(Fq2 { c0: F::from_canonical(raw0)?, c1: F::from_canonical(raw1)? })
    }

    /// Sample a uniform element of `F_{q^2}` from a SHAKE256 stream.
    pub fn sample_uniform(xof: &mut Shake256) -> Fq2 {
        Fq2 { c0: F::sample_uniform(xof), c1: F::sample_uniform(xof) }
    }
}

impl From<F> for Fq2 {
    #[inline(always)]
    fn from(x: F) -> Fq2 {
        Fq2::from_base(x)
    }
}

impl From<u64> for Fq2 {
    #[inline(always)]
    fn from(x: u64) -> Fq2 {
        Fq2::from_u64(x)
    }
}

impl Add for Fq2 {
    type Output = Fq2;
    #[inline(always)]
    fn add(self, rhs: Fq2) -> Fq2 {
        Fq2::add(self, rhs)
    }
}

impl Sub for Fq2 {
    type Output = Fq2;
    #[inline(always)]
    fn sub(self, rhs: Fq2) -> Fq2 {
        Fq2::sub(self, rhs)
    }
}

impl Mul for Fq2 {
    type Output = Fq2;
    #[inline(always)]
    fn mul(self, rhs: Fq2) -> Fq2 {
        Fq2::mul(self, rhs)
    }
}

impl Neg for Fq2 {
    type Output = Fq2;
    #[inline(always)]
    fn neg(self) -> Fq2 {
        Fq2::neg(self)
    }
}

/// Delayed-reduction accumulator for dot products `sum_i a_i * s_i` where `a_i in F_{q^2}` and
/// `s_i` are small non-negative integers (such as 8-bit pixel values).
///
/// Each `mac_u8` adds at most `(P - 1) * 255 < 2^72` per lane, so up to `2^56` byte-scaled
/// terms accumulate without `u128` overflow before a single modular reduction per component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fq2Acc {
    pub c0: u128,
    pub c1: u128,
}

impl Fq2Acc {
    pub const ZERO: Fq2Acc = Fq2Acc { c0: 0, c1: 0 };

    /// Accumulate `self += a * (s as u128)` without modular reduction.
    #[inline(always)]
    pub fn mac_u8(&mut self, a: Fq2, s: u8) {
        let su = s as u128;
        self.c0 += (a.c0.0 as u128) * su;
        self.c1 += (a.c1.0 as u128) * su;
    }

    /// Accumulate `self += (a + b) * ((s0 + s1) as u128)` without modular reduction.
    ///
    /// Each term adds at most `2 * (P - 1) * 510 < 2^74` per lane (`<= 2^54` terms safe).
    #[inline(always)]
    pub fn mac_pair_sum_u8(&mut self, a: Fq2, b: Fq2, s0: u8, s1: u8) {
        let su = (s0 as u128) + (s1 as u128);
        self.c0 += ((a.c0.0 as u128) + (b.c0.0 as u128)) * su;
        self.c1 += ((a.c1.0 as u128) + (b.c1.0 as u128)) * su;
    }

    /// Accumulate `self += a * (s as u128)` for a small non-negative scalar `s`.
    #[inline(always)]
    pub fn mac_small(&mut self, a: Fq2, s: u64) {
        let su = s as u128;
        self.c0 += (a.c0.0 as u128) * su;
        self.c1 += (a.c1.0 as u128) * su;
    }

    /// Accumulate `self += a` without modular reduction (up to `2^64` terms safe).
    #[inline(always)]
    pub fn add_ext(&mut self, a: Fq2) {
        self.c0 += a.c0.0 as u128;
        self.c1 += a.c1.0 as u128;
    }

    /// Returns `true` iff all accumulator lanes are zero.
    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.c0 == 0 && self.c1 == 0
    }

    /// Reduce both 128-bit lanes modulo `P` into a canonical `Fq2`.
    #[inline(always)]
    pub fn reduce(self) -> Fq2 {
        Fq2 {
            c0: F(crate::field::reduce128_pub(self.c0)),
            c1: F(crate::field::reduce128_pub(self.c1)),
        }
    }
}

/// `sum_i a_i * b_i mod P` for four products of canonical operands (each below `2^128`): the sum
/// is held as a 128-bit value plus a carry count `c <= 3`, folded with `2^128 = 63 * 2^32 + 992`
/// (mod `P`) before one 128-bit reduction.
#[inline(always)]
fn sum4_products_mod_p(a: [u64; 4], b: [u64; 4]) -> F {
    sum_products_mod_p(&[(a[0], b[0]), (a[1], b[1]), (a[2], b[2]), (a[3], b[3])])
}

/// `sum_i x_i * y_i mod P` for at most four products of canonical operands.
#[inline(always)]
fn sum_products_mod_p<const N: usize>(terms: &[(u64, u64); N]) -> F {
    const { assert!(N >= 1 && N <= 4) };
    /// `2^128 mod P = (2^32 + 31)^2 mod P`.
    const TWO128_MOD_P: u128 = 63 * (1u128 << 32) + 992;
    let mut lo = (terms[0].0 as u128) * (terms[0].1 as u128);
    let mut carries = 0u64;
    for &(x, y) in &terms[1..] {
        let (s, c) = lo.overflowing_add((x as u128) * (y as u128));
        lo = s;
        carries += c as u64;
    }
    // carries <= 3, so carries * 2^128 contributes below 2^40; a wrap of the 128-bit add leaves
    // a value below 2^40, to which one more 2^128 residue is added without overflow.
    let (s, c) = lo.overflowing_add((carries as u128) * TWO128_MOD_P);
    let lo = if c { s + TWO128_MOD_P } else { s };
    F(crate::field::reduce128_pub(lo))
}

/// Element `c0 + c1 * v` in the quartic extension `F_{q^4} = F_{q^2}[v] / (v^2 - u)`,
/// built as a quadratic tower over `F_{q^2} = F_q[u] / (u^2 - 3)` (equivalently
/// `F_q[v] / (v^4 - 3)`). Serialized as 32 little-endian bytes (`c0.c0 || c0.c1 || c1.c0 || c1.c1`).
///
/// Since `N_{F_{q^2}/F_q}(u) = -3` and `q = 1 (mod 4)`, `q = 2 (mod 3)`, Euler's criterion gives
/// `u^((q^2 - 1) / 2) = (-3)^((q - 1) / 2) = -1` in `F_{q^2}`, so `xi = u` is a quadratic
/// non-residue in `F_{q^2}` and `v^2 - u` is irreducible.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Fq4 {
    pub c0: Fq2,
    pub c1: Fq2,
}

/// Whether lazy-reduction `Fq4::mul` and `Fq4::square` are enabled on non-AArch64 targets
/// (`STELE_FQ4_LAZY=0` selects the legacy eager Karatsuba routines for same-binary A/B).
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn fq4_lazy_ops_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STELE_FQ4_LAZY").is_none_or(|v| v != "0"))
}

impl Fq4 {
    pub const ZERO: Fq4 = Fq4 { c0: Fq2::ZERO, c1: Fq2::ZERO };
    pub const ONE: Fq4 = Fq4 { c0: Fq2::ONE, c1: Fq2::ZERO };
    pub const U: Fq4 = Fq4 { c0: Fq2::U, c1: Fq2::ZERO };
    pub const V: Fq4 = Fq4 { c0: Fq2::ZERO, c1: Fq2::ONE };
    pub const UV: Fq4 = Fq4 { c0: Fq2::ZERO, c1: Fq2::U };

    #[inline(always)]
    pub const fn new(c0: Fq2, c1: Fq2) -> Fq4 {
        Fq4 { c0, c1 }
    }

    /// Construct `a0 + a1 * u + a2 * v + a3 * u * v` from its four `F_q` coordinates.
    #[inline(always)]
    pub const fn from_base_coeffs(a0: F, a1: F, a2: F, a3: F) -> Fq4 {
        Fq4 { c0: Fq2::new(a0, a1), c1: Fq2::new(a2, a3) }
    }

    /// Extract the four base-field coordinates `[c0.c0, c0.c1, c1.c0, c1.c1]`.
    #[inline(always)]
    pub const fn to_base_coeffs(self) -> [F; 4] {
        [self.c0.c0, self.c0.c1, self.c1.c0, self.c1.c1]
    }

    /// Embed a base-field element `x` into `F_{q^4}`.
    #[inline(always)]
    pub const fn from_base(x: F) -> Fq4 {
        Fq4 { c0: Fq2::from_base(x), c1: Fq2::ZERO }
    }

    /// Embed a quadratic-extension element `x` into `F_{q^4}` as `x + 0 * v`.
    #[inline(always)]
    pub const fn from_fq2(x: Fq2) -> Fq4 {
        Fq4 { c0: x, c1: Fq2::ZERO }
    }

    /// Embed an unsigned integer modulo `P` into the base component.
    #[inline(always)]
    pub fn from_u64(x: u64) -> Fq4 {
        Fq4::from_base(F::from_u64(x))
    }

    /// Embed a signed integer modulo `P` into the base component.
    #[inline(always)]
    pub fn from_i64(x: i64) -> Fq4 {
        Fq4::from_fq2(Fq2::from_i64(x))
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    /// Returns `true` iff all four base-field limbs lie strictly below `P`.
    #[inline(always)]
    pub fn is_canonical(self) -> bool {
        self.c0.is_canonical() && self.c1.is_canonical()
    }

    #[inline(always)]
    pub fn add(self, o: Fq4) -> Fq4 {
        Fq4 { c0: self.c0.add(o.c0), c1: self.c1.add(o.c1) }
    }

    #[inline(always)]
    pub fn sub(self, o: Fq4) -> Fq4 {
        Fq4 { c0: self.c0.sub(o.c0), c1: self.c1.sub(o.c1) }
    }

    #[inline(always)]
    pub fn neg(self) -> Fq4 {
        Fq4 { c0: self.c0.neg(), c1: self.c1.neg() }
    }

    /// Conjugate over `F_{q^2}`: `c0 - c1 * v`, which equals the squared Frobenius `a^(q^2)`.
    #[inline(always)]
    pub fn conj_fq2(self) -> Fq4 {
        Fq4 { c0: self.c0, c1: self.c1.neg() }
    }

    /// Frobenius automorphism `a -> a^q` over `F_q`:
    /// `(c0 + c1 * v)^q = conj(c0) + (FROB_V_COEFF * conj(c1)) * v`.
    #[inline(always)]
    pub fn frobenius(self) -> Fq4 {
        Fq4 { c0: self.c0.conj(), c1: self.c1.conj().mul_f(FROB_V_COEFF) }
    }

    /// Apply Frobenius `k` times (`a -> a^(q^k)`), reduced modulo 4.
    #[inline]
    pub fn frobenius_pow(self, k: usize) -> Fq4 {
        match k & 3 {
            0 => self,
            1 => self.frobenius(),
            2 => self.conj_fq2(),
            _ => self.frobenius().conj_fq2(),
        }
    }

    /// Multiply by a base-field scalar `s` (4 base-field multiplications).
    #[inline(always)]
    pub fn mul_f(self, s: F) -> Fq4 {
        Fq4 { c0: self.c0.mul_f(s), c1: self.c1.mul_f(s) }
    }

    /// Multiply by an `F_{q^2}` scalar `s` (2 `Fq2` multiplications = 6 base-field muls).
    #[inline(always)]
    pub fn mul_fq2(self, s: Fq2) -> Fq4 {
        Fq4 { c0: self.c0.mul(s), c1: self.c1.mul(s) }
    }

    /// Field multiplication.
    ///
    /// Uses lazy-reduction multiplication ([`Fq4::mul_kara_lazy`] on AArch64 cores with an
    /// iterative 64-bit multiplier, [`Fq4::mul_lazy`] otherwise); `STELE_FQ4_LAZY=0` falls back
    /// to [`Fq4::mul_karatsuba`] on non-AArch64 targets. All return the same canonical element.
    #[inline]
    pub fn mul(self, o: Fq4) -> Fq4 {
        #[cfg(all(target_arch = "aarch64", stele_slow_mul64))]
        {
            self.mul_kara_lazy(o)
        }
        #[cfg(all(target_arch = "aarch64", not(stele_slow_mul64)))]
        {
            self.mul_lazy(o)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if fq4_lazy_ops_enabled() {
                self.mul_lazy(o)
            } else {
                self.mul_karatsuba(o)
            }
        }
    }

    /// Field multiplication using Karatsuba over `F_{q^2}` (3 `Fq2` muls = 9 base-field muls):
    /// `m0 = a0 * b0`, `m1 = a1 * b1`, `m2 = (a0 + a1) * (b0 + b1)`,
    /// `c0 = m0 + u * m1`, `c1 = m2 - m0 - m1`.
    #[inline]
    pub fn mul_karatsuba(self, o: Fq4) -> Fq4 {
        let m0 = self.c0.mul(o.c0);
        let m1 = self.c1.mul(o.c1);
        let m2 = self.c0.add(self.c1).mul(o.c0.add(o.c1));
        Fq4 { c0: m0.add(m1.mul_u()), c1: m2.sub(m0).sub(m1) }
    }

    /// Lazy-reduction field multiplication: 16 integer products and one modular reduction per
    /// output coordinate (instead of nine reduced base-field products).
    ///
    /// In the power basis of `v` (`u = v^2`, `v^4 = 3`) the operands are
    /// `p = (a0, a2, a1, a3)` and `q = (b0, b2, b1, b3)`. Pre-scaling `q1, q2, q3` by 3 makes every
    /// output coordinate a sum of exactly four products below `2^128`:
    /// `r0 = p0 q0 + p1 3q3 + p2 3q2 + p3 3q1`, `r1 = p0 q1 + p1 q0 + p2 3q3 + p3 3q2`,
    /// `r2 = p0 q2 + p1 q1 + p2 q0 + p3 3q3`, `r3 = p0 q3 + p1 q2 + p2 q1 + p3 q0`,
    /// with `(r0, r2, r1, r3)` the coordinates `(1, u, v, u v)` of the product.
    #[inline(always)]
    pub fn mul_lazy(self, o: Fq4) -> Fq4 {
        let p = [self.c0.c0.0, self.c1.c0.0, self.c0.c1.0, self.c1.c1.0];
        let q = [o.c0.c0.0, o.c1.c0.0, o.c0.c1.0, o.c1.c1.0];
        let q1x3 = F(q[1]).mul_eta().0;
        let q2x3 = F(q[2]).mul_eta().0;
        let q3x3 = F(q[3]).mul_eta().0;
        let r0 = sum4_products_mod_p([p[0], p[1], p[2], p[3]], [q[0], q3x3, q2x3, q1x3]);
        let r1 = sum4_products_mod_p([p[0], p[1], p[2], p[3]], [q[1], q[0], q3x3, q2x3]);
        let r2 = sum4_products_mod_p([p[0], p[1], p[2], p[3]], [q[2], q[1], q[0], q3x3]);
        let r3 = sum4_products_mod_p([p[0], p[1], p[2], p[3]], [q[3], q[2], q[1], q[0]]);
        Fq4::from_base_coeffs(r0, r2, r1, r3)
    }

    /// Lazy-reduction field multiplication with nine integer products: the two-level
    /// Karatsuba products of the power-basis coefficients (see [`kara9_products`]) are
    /// recombined as 192-bit integers ([`kara9_fold_eta`]) and each output coordinate is
    /// reduced once. Seven multiplications fewer than [`Fq4::mul_lazy`], for cores with an
    /// iterative 64-bit multiplier.
    #[inline(always)]
    pub fn mul_kara_lazy(self, o: Fq4) -> Fq4 {
        let mut c = [(0u128, 0u64); 9];
        kara9_products(self, o, |k, x, y| c[k] = ((x as u128) * (y as u128), 0));
        let r = kara9_fold_eta(&c, KARA9_BIAS_ONE);
        Fq4::from_base_coeffs(reduce_w3(r[0]), reduce_w3(r[2]), reduce_w3(r[1]), reduce_w3(r[3]))
    }

    /// Field squaring.
    ///
    /// Uses the lazy-reduction [`Fq4::square_lazy`] by default (`STELE_FQ4_LAZY=0` selects
    /// [`Fq4::square_karatsuba`] on non-AArch64 targets). Both return the same canonical element.
    #[inline]
    pub fn square(self) -> Fq4 {
        #[cfg(target_arch = "aarch64")]
        {
            self.square_lazy()
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if fq4_lazy_ops_enabled() {
                self.square_lazy()
            } else {
                self.square_karatsuba()
            }
        }
    }

    /// Field squaring using 2 `Fq2` multiplications (= 6 base-field muls):
    /// `p = (a0 + a1) * (a0 + u * a1)`, `m = a0 * a1`,
    /// `c0 = p - m - u * m`, `c1 = 2 * m`.
    #[inline]
    pub fn square_karatsuba(self) -> Fq4 {
        let p = self.c0.add(self.c1).mul(self.c0.add(self.c1.mul_u()));
        let m = self.c0.mul(self.c1);
        Fq4 { c0: p.sub(m).sub(m.mul_u()), c1: m.add(m) }
    }

    /// Lazy-reduction squaring (10 integer products, one reduction per coordinate): with
    /// `p` as in [`Fq4::mul_lazy`] and `d_i = 2 p_i`, `t_i = 3 p_i`,
    /// `r0 = p0 p0 + d1 t3 + p2 t2`, `r1 = d0 p1 + d2 t3`, `r2 = d0 p2 + p1 p1 + p3 t3`,
    /// `r3 = d0 p3 + d1 p2`.
    #[inline(always)]
    pub fn square_lazy(self) -> Fq4 {
        let p = [self.c0.c0.0, self.c1.c0.0, self.c0.c1.0, self.c1.c1.0];
        let d0 = F(p[0]).add(F(p[0])).0;
        let d1 = F(p[1]).add(F(p[1])).0;
        let d2 = F(p[2]).add(F(p[2])).0;
        let t2 = F(p[2]).mul_eta().0;
        let t3 = F(p[3]).mul_eta().0;
        let r0 = sum_products_mod_p(&[(p[0], p[0]), (d1, t3), (p[2], t2)]);
        let r1 = sum_products_mod_p(&[(d0, p[1]), (d2, t3)]);
        let r2 = sum_products_mod_p(&[(d0, p[2]), (p[1], p[1]), (p[3], t3)]);
        let r3 = sum_products_mod_p(&[(d0, p[3]), (d1, p[2])]);
        Fq4::from_base_coeffs(r0, r2, r1, r3)
    }

    /// Relative norm `N_{F_{q^4}/F_{q^2}}(a) = a * conj_fq2(a) = c0^2 - u * c1^2` in `F_{q^2}`.
    #[inline(always)]
    pub fn norm_fq2(self) -> Fq2 {
        self.c0.square().sub(self.c1.square().mul_u())
    }

    /// Multiplicative inverse in `F_{q^4}`.
    ///
    /// Panics if `self == Fq4::ZERO`.
    pub fn inv(self) -> Fq4 {
        assert!(!self.is_zero(), "inverse of zero in Fq4");
        let n_inv = self.norm_fq2().inv();
        Fq4 { c0: self.c0.mul(n_inv), c1: self.c1.neg().mul(n_inv) }
    }

    /// Exponentiation `self^e` by binary square-and-multiply.
    pub fn pow(self, mut e: u64) -> Fq4 {
        let mut base = self;
        let mut acc = Fq4::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.square();
            e >>= 1;
        }
        acc
    }

    /// Exponentiation `self^e` for 128-bit exponents.
    pub fn pow_u128(self, mut e: u128) -> Fq4 {
        let mut base = self;
        let mut acc = Fq4::ONE;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.square();
            e >>= 1;
        }
        acc
    }

    /// Exponentiation `self^e` for an arbitrary multi-limb little-endian unsigned exponent.
    pub fn pow_limbs(self, limbs: &[u64]) -> Fq4 {
        let mut acc = Fq4::ONE;
        for &limb in limbs.iter().rev() {
            for bit in (0..64).rev() {
                acc = acc.square();
                if ((limb >> bit) & 1) == 1 {
                    acc = acc.mul(self);
                }
            }
        }
        acc
    }

    /// Serialize as 32 little-endian bytes (`c0.c0 || c0.c1 || c1.c0 || c1.c1`).
    #[inline]
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..16].copy_from_slice(&self.c0.to_bytes());
        out[16..32].copy_from_slice(&self.c1.to_bytes());
        out
    }

    /// Deserialize 32 little-endian bytes, rejecting any limb `>= P`.
    #[inline]
    pub fn from_bytes_canonical(b: &[u8; 32]) -> Option<Fq4> {
        let b0: &[u8; 16] = b[0..16].try_into().unwrap();
        let b1: &[u8; 16] = b[16..32].try_into().unwrap();
        Some(Fq4 { c0: Fq2::from_bytes_canonical(b0)?, c1: Fq2::from_bytes_canonical(b1)? })
    }

    /// Sample a uniform element of `F_{q^4}` from a SHAKE256 stream.
    pub fn sample_uniform(xof: &mut Shake256) -> Fq4 {
        Fq4 { c0: Fq2::sample_uniform(xof), c1: Fq2::sample_uniform(xof) }
    }
}

impl From<F> for Fq4 {
    #[inline(always)]
    fn from(x: F) -> Fq4 {
        Fq4::from_base(x)
    }
}

impl From<Fq2> for Fq4 {
    #[inline(always)]
    fn from(x: Fq2) -> Fq4 {
        Fq4::from_fq2(x)
    }
}

impl From<u64> for Fq4 {
    #[inline(always)]
    fn from(x: u64) -> Fq4 {
        Fq4::from_u64(x)
    }
}

impl Add for Fq4 {
    type Output = Fq4;
    #[inline(always)]
    fn add(self, rhs: Fq4) -> Fq4 {
        Fq4::add(self, rhs)
    }
}

impl Sub for Fq4 {
    type Output = Fq4;
    #[inline(always)]
    fn sub(self, rhs: Fq4) -> Fq4 {
        Fq4::sub(self, rhs)
    }
}

impl Mul for Fq4 {
    type Output = Fq4;
    #[inline(always)]
    fn mul(self, rhs: Fq4) -> Fq4 {
        Fq4::mul(self, rhs)
    }
}

impl Neg for Fq4 {
    type Output = Fq4;
    #[inline(always)]
    fn neg(self) -> Fq4 {
        Fq4::neg(self)
    }
}

/// Delayed-reduction accumulator for dot products `sum_i a_i * s_i` where `a_i in F_{q^4}` and
/// `s_i` are small non-negative integers (such as 8-bit pixel values).
///
/// Holds four independent 128-bit lanes (`c0.c0, c0.c1, c1.c0, c1.c1`), accumulating up to `2^56`
/// byte-scaled terms before reducing each lane once via `reduce128_pub`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fq4Acc {
    pub c0: Fq2Acc,
    pub c1: Fq2Acc,
}

impl Fq4Acc {
    pub const ZERO: Fq4Acc = Fq4Acc { c0: Fq2Acc::ZERO, c1: Fq2Acc::ZERO };

    /// Accumulate `self += a * (s as u128)` without modular reduction.
    #[inline(always)]
    pub fn mac_u8(&mut self, a: Fq4, s: u8) {
        self.c0.mac_u8(a.c0, s);
        self.c1.mac_u8(a.c1, s);
    }

    /// Accumulate `self += (a + b) * ((s0 + s1) as u128)` without modular reduction.
    #[inline(always)]
    pub fn mac_pair_sum_u8(&mut self, a: Fq4, b: Fq4, s0: u8, s1: u8) {
        self.c0.mac_pair_sum_u8(a.c0, b.c0, s0, s1);
        self.c1.mac_pair_sum_u8(a.c1, b.c1, s0, s1);
    }

    /// Accumulate `self += a * (s as u128)` for a small non-negative scalar `s`.
    #[inline(always)]
    pub fn mac_small(&mut self, a: Fq4, s: u64) {
        self.c0.mac_small(a.c0, s);
        self.c1.mac_small(a.c1, s);
    }

    /// Accumulate `self += a` without modular reduction (up to `2^64` terms safe).
    #[inline(always)]
    pub fn add_ext(&mut self, a: Fq4) {
        self.c0.add_ext(a.c0);
        self.c1.add_ext(a.c1);
    }

    /// Returns `true` iff all four accumulator lanes are zero.
    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    /// Reduce all four 128-bit lanes modulo `P` into a canonical `Fq4`.
    #[inline(always)]
    pub fn reduce(self) -> Fq4 {
        Fq4 { c0: self.c0.reduce(), c1: self.c1.reduce() }
    }
}

/// Accumulator for sums of products `sum_i a_i * b_i` of extension-field elements.
pub trait ExtProdAcc<E>: Copy + Default {
    /// `self += a * b`.
    fn mac(&mut self, a: E, b: E);
    /// The canonical sum.
    fn reduce(self) -> E;
}

/// [`ExtProdAcc`] that multiplies and adds in the field at every step.
#[derive(Clone, Copy, Default)]
pub struct EagerProdAcc<E>(E);

impl<E: ExtField> ExtProdAcc<E> for EagerProdAcc<E> {
    #[inline(always)]
    fn mac(&mut self, a: E, b: E) {
        self.0 = self.0.add(a.mul(b));
    }
    #[inline(always)]
    fn reduce(self) -> E {
        self.0
    }
}

/// Delayed-reduction [`ExtProdAcc`] for `F_{q^4}`: the sixteen base-field products of every
/// term (arranged as in [`Fq4::mul_lazy`]) are added into four 192-bit coordinate sums, and
/// each coordinate is reduced once at the end. Exact for up to `2^24` terms.
#[derive(Clone, Copy, Default)]
pub struct Fq4ProdAcc {
    lo: [u128; 4],
    hi: [u64; 4],
}

impl ExtProdAcc<Fq4> for Fq4ProdAcc {
    #[inline(always)]
    fn mac(&mut self, a: Fq4, b: Fq4) {
        let p = [a.c0.c0.0, a.c1.c0.0, a.c0.c1.0, a.c1.c1.0];
        let q = [b.c0.c0.0, b.c1.c0.0, b.c0.c1.0, b.c1.c1.0];
        let q1x3 = F(q[1]).mul_eta().0;
        let q2x3 = F(q[2]).mul_eta().0;
        let q3x3 = F(q[3]).mul_eta().0;
        let rows: [[u64; 4]; 4] = [
            [q[0], q3x3, q2x3, q1x3],
            [q[1], q[0], q3x3, q2x3],
            [q[2], q[1], q[0], q3x3],
            [q[3], q[2], q[1], q[0]],
        ];
        for k in 0..4 {
            let mut lo = self.lo[k];
            let mut hi = self.hi[k];
            for i in 0..4 {
                let (s, c) = lo.overflowing_add((p[i] as u128) * (rows[k][i] as u128));
                lo = s;
                hi += c as u64;
            }
            self.lo[k] = lo;
            self.hi[k] = hi;
        }
    }

    #[inline(always)]
    fn reduce(self) -> Fq4 {
        /// `2^128 mod P`.
        const TWO128_MOD_P: u128 = 63 * (1u128 << 32) + 992;
        let coord = |k: usize| -> F {
            // `hi < 2^26`, so the folded carries stay below `2^64`; a wrap of the 128-bit sum
            // leaves a small value to which one more `2^128` residue is added without overflow.
            let (s, c) = self.lo[k].overflowing_add((self.hi[k] as u128) * TWO128_MOD_P);
            let s = if c { s + TWO128_MOD_P } else { s };
            F(crate::field::reduce128_pub(s))
        };
        Fq4::from_base_coeffs(coord(0), coord(2), coord(1), coord(3))
    }
}

/// A 192-bit unsigned integer: low 128 bits and top word.
type W3 = (u128, u64);

#[inline(always)]
fn add_w3(a: W3, b: W3) -> W3 {
    let (lo, c) = a.0.overflowing_add(b.0);
    (lo, a.1.wrapping_add(b.1).wrapping_add(c as u64))
}

#[inline(always)]
fn sub_w3(a: W3, b: W3) -> W3 {
    let (lo, br) = a.0.overflowing_sub(b.0);
    (lo, a.1.wrapping_sub(b.1).wrapping_sub(br as u64))
}

#[inline(always)]
fn triple_w3(a: W3) -> W3 {
    add_w3(add_w3(a, a), a)
}

/// Canonical residue of a 192-bit integer whose top word is below `2^32`.
#[inline(always)]
fn reduce_w3(x: W3) -> F {
    /// `2^128 mod P`.
    const TWO128_MOD_P: u128 = 63 * (1u128 << 32) + 992;
    debug_assert!(x.1 < (1 << 32));
    // The fold of the top word stays below 2^71; a wrap of the 128-bit sum leaves a small
    // value to which one more 2^128 residue is added without overflow.
    let (s, carry) = x.0.overflowing_add((x.1 as u128) * TWO128_MOD_P);
    let s = if carry { s + TWO128_MOD_P } else { s };
    F(crate::field::reduce128_pub(s))
}

/// `P * 2^68` and `P * 2^92`: multiples of `P` that exceed every subtracted total in
/// [`kara9_fold_eta`] for one term (`8 * 2^128`) and for up to `2^24` terms.
const KARA9_BIAS_ONE: W3 = ((P as u128) << 68, P >> 60);
const KARA9_BIAS_ACC: W3 = ((P as u128) << 92, P >> 36);

/// The nine operand pairs of a two-level Karatsuba product of `a` and `b` in the power basis
/// of `v` (`v^4 = 3`), passed to `emit(k, x, y)` for
/// `k = 0..9`: `p0 q0, p1 q1, (p0+p1)(q0+q1), p2 q2, p3 q3, (p2+p3)(q2+q3), (p0+p2)(q0+q2),
/// (p1+p3)(q1+q3), (p0+p1+p2+p3)(q0+q1+q2+q3)`. The sums are folded lazily modulo `P`: they
/// stay below `2^64` and are congruent to the true sums.
#[inline(always)]
fn kara9_products(a: Fq4, b: Fq4, mut emit: impl FnMut(usize, u64, u64)) {
    /// `u + t (mod P)` below `2^64` for any `u` and canonical `t`.
    #[inline(always)]
    fn add_lazy(u: u64, t: u64) -> u64 {
        let (s, c) = u.overflowing_add(t);
        if c {
            s.wrapping_add((1u64 << 32) + 31)
        } else {
            s
        }
    }
    let (p0, p1, p2, p3) = (a.c0.c0.0, a.c1.c0.0, a.c0.c1.0, a.c1.c1.0);
    let (q0, q1, q2, q3) = (b.c0.c0.0, b.c1.c0.0, b.c0.c1.0, b.c1.c1.0);
    let p01 = add_lazy(p0, p1);
    let p23 = add_lazy(p2, p3);
    let q01 = add_lazy(q0, q1);
    let q23 = add_lazy(q2, q3);
    emit(0, p0, q0);
    emit(1, p1, q1);
    emit(2, p01, q01);
    emit(3, p2, q2);
    emit(4, p3, q3);
    emit(5, p23, q23);
    emit(6, add_lazy(p0, p2), add_lazy(q0, q2));
    emit(7, add_lazy(p1, p3), add_lazy(q1, q3));
    emit(8, add_lazy(add_lazy(p01, p2), p3), add_lazy(add_lazy(q01, q2), q3));
}

/// Coefficients `(r0, r1, r2, r3)` of the product in the power basis of `v` from the nine
/// Karatsuba sums `c` of [`kara9_products`], as 192-bit integers congruent to them modulo `P`.
///
/// With `d1 = c2 - c0 - c1`, `d5 = c5 - c3 - c4`, `d2 = c1 + c6 - c0 - c3`,
/// `d4 = c3 + c7 - c1 - c4`, `d3 = c8 - c6 - c7 - d1 - d5` (the middle coefficients of the
/// degree-6 product) and `v^4 = 3`: `r0 = c0 + 3 d4`, `r1 = d1 + 3 d5`, `r2 = d2 + 3 c4`,
/// `r3 = d3`. The products of the lazily folded sums are only congruent to the true
/// products, so a difference can be negative as an integer; `bias`, a multiple of `P` above
/// every subtracted total, keeps each result non-negative.
#[inline(always)]
fn kara9_fold_eta(c: &[W3; 9], bias: W3) -> [W3; 4] {
    let c34 = add_w3(c[3], c[4]);
    let c01 = add_w3(c[0], c[1]);
    let r0 = sub_w3(
        add_w3(add_w3(c[0], triple_w3(add_w3(c[3], c[7]))), bias),
        triple_w3(add_w3(c[1], c[4])),
    );
    let r1 = sub_w3(add_w3(add_w3(c[2], triple_w3(c[5])), bias), add_w3(c01, triple_w3(c34)));
    let r2 = sub_w3(add_w3(add_w3(add_w3(c[1], c[6]), triple_w3(c[4])), bias), add_w3(c[0], c[3]));
    let r3 = sub_w3(
        add_w3(add_w3(add_w3(c[8], c01), c34), bias),
        add_w3(add_w3(c[2], c[5]), add_w3(c[6], c[7])),
    );
    [r0, r1, r2, r3]
}

/// Delayed-reduction [`ExtProdAcc`] for `F_{q^4}` with nine base-field products per term.
///
/// In the power basis of `v` (`v^4 = 3`) a product is a degree-3 by degree-3 polynomial
/// product. Two levels of Karatsuba need the nine products
/// `p0 q0, p1 q1, (p0+p1)(q0+q1), p2 q2, p3 q3, (p2+p3)(q2+q3), (p0+p2)(q0+q2),
/// (p1+p3)(q1+q3), (p0+p1+p2+p3)(q0+q1+q2+q3)`; the operand sums are folded lazily modulo `P`
/// (they stay below `2^64` and are congruent to the true sums). Each product goes into its
/// own 192-bit sum. `reduce` recombines the nine sums as integers ([`kara9_fold_eta`]) and
/// reduces the four coordinates. Exact for up to `2^24` terms; the result equals
/// [`Fq4ProdAcc`].
#[derive(Clone, Copy, Default)]
pub struct Fq4KaraProdAcc {
    #[cfg(target_arch = "aarch64")]
    w: [[u64; 3]; 9],
    #[cfg(not(target_arch = "aarch64"))]
    lo: [u128; 9],
    #[cfg(not(target_arch = "aarch64"))]
    hi: [u64; 9],
}

impl ExtProdAcc<Fq4> for Fq4KaraProdAcc {
    #[inline(always)]
    fn mac(&mut self, a: Fq4, b: Fq4) {
        #[cfg(target_arch = "aarch64")]
        {
            let w = &mut self.w;
            kara9_products(a, b, |k, x, y| {
                let p = (x as u128) * (y as u128);
                let (s0, c0) = w[k][0].overflowing_add(p as u64);
                let (s1, c1a) = w[k][1].overflowing_add((p >> 64) as u64);
                let (s1, c1b) = s1.overflowing_add(c0 as u64);
                w[k][0] = s0;
                w[k][1] = s1;
                w[k][2] += c1a as u64 + c1b as u64;
            });
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let lo = &mut self.lo;
            let hi = &mut self.hi;
            kara9_products(a, b, |k, x, y| {
                let (s, c) = lo[k].overflowing_add((x as u128) * (y as u128));
                lo[k] = s;
                hi[k] += c as u64;
            });
        }
    }

    #[inline(always)]
    fn reduce(self) -> Fq4 {
        #[cfg(target_arch = "aarch64")]
        let c: [W3; 9] = core::array::from_fn(|k| {
            ((self.w[k][0] as u128) | ((self.w[k][1] as u128) << 64), self.w[k][2])
        });
        #[cfg(not(target_arch = "aarch64"))]
        let c: [W3; 9] = core::array::from_fn(|k| (self.lo[k], self.hi[k]));
        let r = kara9_fold_eta(&c, KARA9_BIAS_ACC);
        Fq4::from_base_coeffs(reduce_w3(r[0]), reduce_w3(r[2]), reduce_w3(r[1]), reduce_w3(r[3]))
    }
}

/// Delayed-reduction small-scalar accumulator for an extension field `E`.
pub trait ExtAcc<E>: Copy + Default {
    const ZERO: Self;
    fn add_ext(&mut self, a: E);
    fn is_zero(&self) -> bool;
    fn mac_u8(&mut self, a: E, s: u8);
    fn mac_pair_sum_u8(&mut self, a: E, b: E, s0: u8, s1: u8);
    fn mac_small(&mut self, a: E, s: u64);
    fn reduce(self) -> E;
}

impl ExtAcc<Fq2> for Fq2Acc {
    const ZERO: Self = Fq2Acc::ZERO;
    #[inline(always)]
    fn add_ext(&mut self, a: Fq2) {
        Fq2Acc::add_ext(self, a);
    }
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Fq2Acc::is_zero(self)
    }
    #[inline(always)]
    fn mac_u8(&mut self, a: Fq2, s: u8) {
        Fq2Acc::mac_u8(self, a, s);
    }
    #[inline(always)]
    fn mac_pair_sum_u8(&mut self, a: Fq2, b: Fq2, s0: u8, s1: u8) {
        Fq2Acc::mac_pair_sum_u8(self, a, b, s0, s1);
    }
    #[inline(always)]
    fn mac_small(&mut self, a: Fq2, s: u64) {
        Fq2Acc::mac_small(self, a, s);
    }
    #[inline(always)]
    fn reduce(self) -> Fq2 {
        Fq2Acc::reduce(self)
    }
}

impl ExtAcc<Fq4> for Fq4Acc {
    const ZERO: Self = Fq4Acc::ZERO;
    #[inline(always)]
    fn add_ext(&mut self, a: Fq4) {
        Fq4Acc::add_ext(self, a);
    }
    #[inline(always)]
    fn is_zero(&self) -> bool {
        Fq4Acc::is_zero(self)
    }
    #[inline(always)]
    fn mac_u8(&mut self, a: Fq4, s: u8) {
        Fq4Acc::mac_u8(self, a, s);
    }
    #[inline(always)]
    fn mac_pair_sum_u8(&mut self, a: Fq4, b: Fq4, s0: u8, s1: u8) {
        Fq4Acc::mac_pair_sum_u8(self, a, b, s0, s1);
    }
    #[inline(always)]
    fn mac_small(&mut self, a: Fq4, s: u64) {
        Fq4Acc::mac_small(self, a, s);
    }
    #[inline(always)]
    fn reduce(self) -> Fq4 {
        Fq4Acc::reduce(self)
    }
}

/// Extension field over `F_q` supporting monomorphized sum-check and multilinear operations.
pub trait ExtField: Copy + Eq + Default + Send + Sync + core::fmt::Debug + 'static {
    /// Extension degree over `F_q` (2 for `Fq2`, 4 for `Fq4`).
    const DEGREE: usize;
    /// Canonical little-endian serialization size in bytes (`8 * DEGREE`).
    const BYTE_LEN: usize;
    const ZERO: Self;
    const ONE: Self;

    type Acc: ExtAcc<Self>;
    /// Accumulator for sums of products of field elements.
    type ProdAcc: ExtProdAcc<Self>;
    /// Alternate schoolbook lazy accumulator for same-binary A/B benchmarking.
    type SchoolProdAcc: ExtProdAcc<Self>;

    fn from_base(x: F) -> Self;
    fn from_u64(x: u64) -> Self;
    fn is_zero(self) -> bool;
    fn is_canonical(self) -> bool;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn mul_f(self, s: F) -> Self;
    fn square(self) -> Self;
    fn inv(self) -> Self;
    fn absorb_into(&self, xof: &mut Shake256);
    fn sample_uniform(xof: &mut Shake256) -> Self;

    /// `sum_s eq[s] * bytes[s]` over `min(eq.len(), bytes.len())` terms (exact, one reduction).
    #[inline]
    fn dot_u8(eq: &[Self], bytes: &[u8]) -> Self {
        let mut acc = Self::Acc::ZERO;
        for (&e, &b) in eq.iter().zip(bytes.iter()) {
            acc.mac_u8(e, b);
        }
        acc.reduce()
    }

    /// `sum_s eq[s] * vals[s]` over `min(eq.len(), vals.len())` terms (exact, one reduction).
    #[inline]
    fn dot_u16(eq: &[Self], vals: &[u16]) -> Self {
        let mut acc = Self::Acc::ZERO;
        for (&e, &v) in eq.iter().zip(vals.iter()) {
            acc.mac_small(e, v as u64);
        }
        acc.reduce()
    }

    /// Three exact `u16` dot products sharing the same `eq` slice.
    #[inline]
    fn dot_u16x3(eq: &[Self], a: &[u16], b: &[u16], c: &[u16]) -> [Self; 3] {
        [Self::dot_u16(eq, a), Self::dot_u16(eq, b), Self::dot_u16(eq, c)]
    }

    /// `sum_s eq[s] * vals[s]` for 20-bit unsigned scalars (`vals[s] < 2^20`, exact, one reduction
    /// per chunk).
    #[inline]
    fn dot_u32_20bit(eq: &[Self], vals: &[u32]) -> Self {
        let mut acc = Self::Acc::ZERO;
        for (&e, &v) in eq.iter().zip(vals.iter()) {
            acc.mac_small(e, v as u64);
        }
        acc.reduce()
    }

    /// Three exact 20-bit `u32` (`< 2^20`) dot products sharing the same `eq` slice.
    #[inline]
    fn dot_u32x3_20bit(eq: &[Self], a: &[u32], b: &[u32], c: &[u32]) -> [Self; 3] {
        [
            Self::dot_u32_20bit(eq, a),
            Self::dot_u32_20bit(eq, b),
            Self::dot_u32_20bit(eq, c),
        ]
    }

    /// Four exact dot products of a run of byte pair-blocks with strided weight tables.
    ///
    /// `bytes` holds `n` pair-blocks of `2 * span` bytes. With `base = 2 * span * span * k` for
    /// pair-block `k` and `i in 0..span`, the first-half byte `x = bytes[2 span k + i]` and the
    /// second-half byte `y = bytes[2 span k + span + i]` contribute
    /// `out[0] += x * w0[base + i]`, `out[1] += y * w0[base + span * span + i]`,
    /// `out[2] += y * w2[base + i]`, `out[3] += x * w2[base + i]`.
    /// At most `2^20` bytes per call.
    #[inline]
    fn dot_u8_pair_blocks(bytes: &[u8], w0: &[Self], w2: &[Self], span: usize) -> [Self; 4] {
        dot_pair_blocks_generic::<Self, 1>([bytes, &[], &[]], w0, w2, span)
    }

    /// [`ExtField::dot_u8_pair_blocks`] with every byte replaced by the sum of the bytes at the
    /// same position of two equally long rows.
    #[inline]
    fn dot_u8x2_pair_blocks(
        rows: [&[u8]; 2],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        dot_pair_blocks_generic::<Self, 2>([rows[0], rows[1], &[]], w0, w2, span)
    }

    /// [`ExtField::dot_u8_pair_blocks`] with every byte replaced by the sum of the bytes at the
    /// same position of three equally long rows.
    #[inline]
    fn dot_u8x3_pair_blocks(
        rows: [&[u8]; 3],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        dot_pair_blocks_generic::<Self, 3>(rows, w0, w2, span)
    }

    /// Pairwise sums over `t` pairs (`eq.len() == bytes.len() == 2 t`):
    /// `[sum eq[2i] bytes[2i], sum eq[2i+1] bytes[2i+1], sum (eq[2i] + eq[2i+1]) (bytes[2i] + bytes[2i+1])]`.
    #[inline]
    fn dot_u8_pairs(eq: &[Self], bytes: &[u8]) -> [Self; 3] {
        debug_assert_eq!(eq.len(), bytes.len());
        debug_assert_eq!(eq.len() % 2, 0);
        let (mut a0, mut a1, mut a_s) = (Self::Acc::ZERO, Self::Acc::ZERO, Self::Acc::ZERO);
        for (e, b) in eq.as_chunks::<2>().0.iter().zip(bytes.as_chunks::<2>().0) {
            a0.mac_u8(e[0], b[0]);
            a1.mac_u8(e[1], b[1]);
            a_s.mac_pair_sum_u8(e[0], e[1], b[0], b[1]);
        }
        [a0.reduce(), a1.reduce(), a_s.reduce()]
    }
}

/// NEON [`ExtField::dot_u16`] for `F_{q^4}`: terms below `2^48`, so each `u64` lane is exact for
/// `2^15` terms; longer inputs are split.
#[cfg(target_arch = "aarch64")]
#[inline]
fn fq4_dot_u16_neon(eq: &[Fq4], vals: &[u16]) -> Fq4 {
    use core::arch::aarch64::*;
    let n = eq.len().min(vals.len());
    if n > (1 << 15) {
        let mid = n / 2;
        return fq4_dot_u16_neon(&eq[..mid], &vals[..mid])
            .add(fq4_dot_u16_neon(&eq[mid..n], &vals[mid..n]));
    }
    // SAFETY: NEON is mandatory on AArch64; `Fq4` is four `u64` coordinates (eight `u32`
    // halves); reads stay within the first `n` elements of both slices.
    unsafe {
        let ep = eq.as_ptr() as *const u32;
        let z = vdupq_n_u64(0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        for s in 0..n {
            let x0 = vld1q_u32(ep.add(8 * s));
            let x1 = vld1q_u32(ep.add(8 * s + 4));
            let c = *vals.get_unchecked(s) as u32;
            a0 = vmlal_n_u32(a0, vget_low_u32(x0), c);
            a1 = vmlal_high_n_u32(a1, x0, c);
            a2 = vmlal_n_u32(a2, vget_low_u32(x1), c);
            a3 = vmlal_high_n_u32(a3, x1, c);
        }
        let mut out = [F::ZERO; 4];
        for (k, v) in [a0, a1, a2, a3].iter().enumerate() {
            let lo = vgetq_lane_u64::<0>(*v) as u128;
            let hi = vgetq_lane_u64::<1>(*v) as u128;
            out[k] = F(crate::field::reduce128_pub(lo + (hi << 32)));
        }
        Fq4::from_base_coeffs(out[0], out[1], out[2], out[3])
    }
}

/// NEON [`ExtField::dot_u8_pairs`] for `F_{q^4}` (32-bit halves, `umlal`): the pair-sum product
/// is formed as `eq[2i] * s + eq[2i+1] * s` with `s = bytes[2i] + bytes[2i+1] <= 510`, so every
/// `u64` lane term is below `2^41` (exact for up to `2^22` pairs per call).
#[cfg(target_arch = "aarch64")]
#[inline]
fn fq4_dot_u8_pairs_neon(eq: &[Fq4], bytes: &[u8]) -> [Fq4; 3] {
    use core::arch::aarch64::*;
    let pairs = eq.len().min(bytes.len()) / 2;
    if pairs > (1 << 22) {
        let mid = 2 * (pairs / 2);
        let x = fq4_dot_u8_pairs_neon(&eq[..mid], &bytes[..mid]);
        let y = fq4_dot_u8_pairs_neon(&eq[mid..2 * pairs], &bytes[mid..2 * pairs]);
        return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
    }
    // SAFETY: NEON is mandatory on AArch64; `Fq4` is four `u64` coordinates (eight `u32`
    // halves); reads stay within the first `2 * pairs` elements of both slices.
    unsafe {
        let ep = eq.as_ptr() as *const u32;
        let z = vdupq_n_u64(0);
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
        for i in 0..pairs {
            let x0 = vld1q_u32(ep.add(16 * i));
            let x1 = vld1q_u32(ep.add(16 * i + 4));
            let y0 = vld1q_u32(ep.add(16 * i + 8));
            let y1 = vld1q_u32(ep.add(16 * i + 12));
            let g0 = *bytes.get_unchecked(2 * i) as u32;
            let g1 = *bytes.get_unchecked(2 * i + 1) as u32;
            let gs = g0 + g1;
            a0 = vmlal_n_u32(a0, vget_low_u32(x0), g0);
            a1 = vmlal_high_n_u32(a1, x0, g0);
            a2 = vmlal_n_u32(a2, vget_low_u32(x1), g0);
            a3 = vmlal_high_n_u32(a3, x1, g0);
            b0 = vmlal_n_u32(b0, vget_low_u32(y0), g1);
            b1 = vmlal_high_n_u32(b1, y0, g1);
            b2 = vmlal_n_u32(b2, vget_low_u32(y1), g1);
            b3 = vmlal_high_n_u32(b3, y1, g1);
            s0 = vmlal_n_u32(vmlal_n_u32(s0, vget_low_u32(x0), gs), vget_low_u32(y0), gs);
            s1 = vmlal_high_n_u32(vmlal_high_n_u32(s1, x0, gs), y0, gs);
            s2 = vmlal_n_u32(vmlal_n_u32(s2, vget_low_u32(x1), gs), vget_low_u32(y1), gs);
            s3 = vmlal_high_n_u32(vmlal_high_n_u32(s3, x1, gs), y1, gs);
        }
        let fin = |v: [uint64x2_t; 4]| -> Fq4 {
            let mut c = [F::ZERO; 4];
            for (k, x) in v.iter().enumerate() {
                let lo = vgetq_lane_u64::<0>(*x) as u128;
                let hi = vgetq_lane_u64::<1>(*x) as u128;
                c[k] = F(crate::field::reduce128_pub(lo + (hi << 32)));
            }
            Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
        };
        [fin([a0, a1, a2, a3]), fin([b0, b1, b2, b3]), fin([s0, s1, s2, s3])]
    }
}

/// NEON `sum_s eq[s] * bytes[s]` for `F_{q^4}`: every coordinate is loaded as its two 32-bit
/// halves (the in-memory layout of `Fq4`) and multiplied by the byte with `umlal`, so each
/// `u64` lane sums terms below `255 * 2^32 < 2^40` (exact for up to `2^23` terms per call).
#[cfg(target_arch = "aarch64")]
#[inline]
fn fq4_dot_u8_neon(eq: &[Fq4], bytes: &[u8]) -> Fq4 {
    use core::arch::aarch64::*;
    let n = eq.len().min(bytes.len());
    if n > (1 << 23) {
        let mid = n / 2;
        return fq4_dot_u8_neon(&eq[..mid], &bytes[..mid])
            .add(fq4_dot_u8_neon(&eq[mid..n], &bytes[mid..n]));
    }
    // SAFETY: NEON is mandatory on AArch64; `Fq4` is `repr(C)` of four `u64` coordinates, so
    // each element is 32 bytes readable as eight `u32` halves; all reads are within `0..n`.
    unsafe {
        let ep = eq.as_ptr() as *const u32;
        let (mut a0, mut a1, mut a2, mut a3) =
            (vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0));
        let (mut b0, mut b1, mut b2, mut b3) =
            (vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0));
        let mut s = 0usize;
        while s + 2 <= n {
            let x0 = vld1q_u32(ep.add(8 * s));
            let x1 = vld1q_u32(ep.add(8 * s + 4));
            let y0 = vld1q_u32(ep.add(8 * s + 8));
            let y1 = vld1q_u32(ep.add(8 * s + 12));
            let c0 = *bytes.get_unchecked(s) as u32;
            let c1 = *bytes.get_unchecked(s + 1) as u32;
            a0 = vmlal_n_u32(a0, vget_low_u32(x0), c0);
            a1 = vmlal_high_n_u32(a1, x0, c0);
            a2 = vmlal_n_u32(a2, vget_low_u32(x1), c0);
            a3 = vmlal_high_n_u32(a3, x1, c0);
            b0 = vmlal_n_u32(b0, vget_low_u32(y0), c1);
            b1 = vmlal_high_n_u32(b1, y0, c1);
            b2 = vmlal_n_u32(b2, vget_low_u32(y1), c1);
            b3 = vmlal_high_n_u32(b3, y1, c1);
            s += 2;
        }
        if s < n {
            let x0 = vld1q_u32(ep.add(8 * s));
            let x1 = vld1q_u32(ep.add(8 * s + 4));
            let c0 = *bytes.get_unchecked(s) as u32;
            a0 = vmlal_n_u32(a0, vget_low_u32(x0), c0);
            a1 = vmlal_high_n_u32(a1, x0, c0);
            a2 = vmlal_n_u32(a2, vget_low_u32(x1), c0);
            a3 = vmlal_high_n_u32(a3, x1, c0);
        }
        let lanes = [
            vaddq_u64(a0, b0),
            vaddq_u64(a1, b1),
            vaddq_u64(a2, b2),
            vaddq_u64(a3, b3),
        ];
        let mut c = [F::ZERO; 4];
        for (k, v) in lanes.iter().enumerate() {
            let lo = vgetq_lane_u64::<0>(*v) as u128;
            let hi = vgetq_lane_u64::<1>(*v) as u128;
            c[k] = F(crate::field::reduce128_pub(lo + (hi << 32)));
        }
        Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
    }
}

/// Shape checks shared by the pair-block dot products; returns the number of pair-blocks.
/// `NROWS` in `{1, 2, 3}` selects how many of `rows[0..NROWS]` are summed per position.
#[inline(always)]
fn pair_blocks_shape<const NROWS: usize>(
    rows: &[&[u8]; 3],
    w0_len: usize,
    w2_len: usize,
    span: usize,
) -> usize {
    const { assert!(NROWS >= 1 && NROWS <= 3) };
    let ps = 2 * span;
    let len = rows[0].len();
    let n = len / ps;
    assert!(span >= 1 && n >= 1 && len == n * ps && len <= 1 << 20);
    if NROWS >= 2 {
        assert_eq!(rows[1].len(), len);
    }
    if NROWS >= 3 {
        assert_eq!(rows[2].len(), len);
    }
    assert!(w0_len >= ((n - 1) * ps + span) * span + span);
    assert!(w2_len >= (n - 1) * ps * span + span);
    n
}

/// Portable pair-block dot products with delayed reduction (see
/// [`ExtField::dot_u8_pair_blocks`]); values are sums of `NROWS` bytes (`1`, `2`, or `3`).
#[inline]
fn dot_pair_blocks_generic<E: ExtField, const NROWS: usize>(
    rows: [&[u8]; 3],
    w0: &[E],
    w2: &[E],
    span: usize,
) -> [E; 4] {
    let n = pair_blocks_shape::<NROWS>(&rows, w0.len(), w2.len(), span);
    let ps = 2 * span;
    let val = |j: usize| -> u64 {
        match NROWS {
            1 => rows[0][j] as u64,
            2 => rows[0][j] as u64 + rows[1][j] as u64,
            3 => rows[0][j] as u64 + rows[1][j] as u64 + rows[2][j] as u64,
            _ => unreachable!(),
        }
    };
    let mut acc = [E::Acc::ZERO; 4];
    for k in 0..n {
        let base = k * ps * span;
        for i in 0..span {
            let (x, y) = (val(k * ps + i), val(k * ps + span + i));
            let z = w2[base + i];
            acc[0].mac_small(w0[base + i], x);
            acc[1].mac_small(w0[base + span * span + i], y);
            acc[2].mac_small(z, y);
            acc[3].mac_small(z, x);
        }
    }
    [acc[0].reduce(), acc[1].reduce(), acc[2].reduce(), acc[3].reduce()]
}

/// NEON pair-block dot products for `F_{q^4}` (see [`ExtField::dot_u8_pair_blocks`]): like
/// [`fq4_dot_u8_neon`], every coordinate is multiplied as two 32-bit halves, so a `u64` lane
/// sums terms below `765 * 2^32 < 2^42` and is exact for the at most `2^19` terms per lane of
/// one call.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fq4_dot_pair_blocks_neon<const NROWS: usize>(
    rows: [&[u8]; 3],
    w0: &[Fq4],
    w2: &[Fq4],
    span: usize,
) -> [Fq4; 4] {
    use core::arch::aarch64::*;
    let n = pair_blocks_shape::<NROWS>(&rows, w0.len(), w2.len(), span);
    let ps = 2 * span;
    // SAFETY: NEON is mandatory on AArch64; `Fq4` is `repr(C)` of four `u64` coordinates (eight
    // `u32` halves); `pair_blocks_shape` bounds every table and byte access below.
    unsafe {
        let r0 = rows[0].as_ptr();
        let r1 = rows[1].as_ptr();
        let r2 = rows[2].as_ptr();
        let val = |j: usize| -> u32 {
            match NROWS {
                1 => *r0.add(j) as u32,
                2 => *r0.add(j) as u32 + *r1.add(j) as u32,
                3 => *r0.add(j) as u32 + *r1.add(j) as u32 + *r2.add(j) as u32,
                _ => unreachable!(),
            }
        };
        let p0 = w0.as_ptr() as *const u32;
        let p2 = w2.as_ptr() as *const u32;
        let zero = vdupq_n_u64(0);
        let mut s0 = [zero; 4];
        let mut s1 = [zero; 4];
        let mut sa = [zero; 4];
        let mut sb = [zero; 4];
        for k in 0..n {
            let base = k * ps * span;
            for i in 0..span {
                let x = val(k * ps + i);
                let y = val(k * ps + span + i);
                let a = p0.add(8 * (base + i));
                let b = p0.add(8 * (base + span * span + i));
                let c = p2.add(8 * (base + i));
                let (a0, a1) = (vld1q_u32(a), vld1q_u32(a.add(4)));
                let (b0, b1) = (vld1q_u32(b), vld1q_u32(b.add(4)));
                let (c0, c1) = (vld1q_u32(c), vld1q_u32(c.add(4)));
                s0[0] = vmlal_n_u32(s0[0], vget_low_u32(a0), x);
                s0[1] = vmlal_high_n_u32(s0[1], a0, x);
                s0[2] = vmlal_n_u32(s0[2], vget_low_u32(a1), x);
                s0[3] = vmlal_high_n_u32(s0[3], a1, x);
                s1[0] = vmlal_n_u32(s1[0], vget_low_u32(b0), y);
                s1[1] = vmlal_high_n_u32(s1[1], b0, y);
                s1[2] = vmlal_n_u32(s1[2], vget_low_u32(b1), y);
                s1[3] = vmlal_high_n_u32(s1[3], b1, y);
                sa[0] = vmlal_n_u32(sa[0], vget_low_u32(c0), y);
                sa[1] = vmlal_high_n_u32(sa[1], c0, y);
                sa[2] = vmlal_n_u32(sa[2], vget_low_u32(c1), y);
                sa[3] = vmlal_high_n_u32(sa[3], c1, y);
                sb[0] = vmlal_n_u32(sb[0], vget_low_u32(c0), x);
                sb[1] = vmlal_high_n_u32(sb[1], c0, x);
                sb[2] = vmlal_n_u32(sb[2], vget_low_u32(c1), x);
                sb[3] = vmlal_high_n_u32(sb[3], c1, x);
            }
        }
        let fin = |v: [uint64x2_t; 4]| -> Fq4 {
            let mut c = [F::ZERO; 4];
            for (k, lane) in v.iter().enumerate() {
                let lo = vgetq_lane_u64::<0>(*lane) as u128;
                let hi = vgetq_lane_u64::<1>(*lane) as u128;
                c[k] = F(crate::field::reduce128_pub(lo + (hi << 32)));
            }
            Fq4::from_base_coeffs(c[0], c[1], c[2], c[3])
        };
        [fin(s0), fin(s1), fin(sa), fin(sb)]
    }
}

/// Runtime toggle for the x86-64 SIMD small-integer `Fq4` dot-product kernels
/// (`STELE_FQ4_DOT_SIMD=0` falls back to scalar `Fq4Acc`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_simd_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("STELE_FQ4_DOT_SIMD").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        )
    })
}

/// Reduce a 512-bit accumulator holding the eight 32-bit-half sums `[lo0, hi0, ..., lo3, hi3]`
/// of an `Fq4` element into canonical coordinates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn reduce_fq4_zmm(v: core::arch::x86_64::__m512i) -> Fq4 {
    let mut lanes = [0u64; 8];
    core::arch::x86_64::_mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, v);
    let c0 = F(crate::field::reduce128_pub((lanes[0] as u128) + ((lanes[1] as u128) << 32)));
    let c1 = F(crate::field::reduce128_pub((lanes[2] as u128) + ((lanes[3] as u128) << 32)));
    let c2 = F(crate::field::reduce128_pub((lanes[4] as u128) + ((lanes[5] as u128) << 32)));
    let c3 = F(crate::field::reduce128_pub((lanes[6] as u128) + ((lanes[7] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Reduce two 256-bit accumulators holding the four low-half/high-half sums of `c0` and `c1`
/// into a canonical `Fq4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn reduce_fq4_ymm2(
    lo: core::arch::x86_64::__m256i,
    hi: core::arch::x86_64::__m256i,
) -> Fq4 {
    let mut a = [0u64; 4];
    let mut b = [0u64; 4];
    core::arch::x86_64::_mm256_storeu_si256(a.as_mut_ptr() as *mut _, lo);
    core::arch::x86_64::_mm256_storeu_si256(b.as_mut_ptr() as *mut _, hi);
    let c0 = F(crate::field::reduce128_pub((a[0] as u128) + ((a[1] as u128) << 32)));
    let c1 = F(crate::field::reduce128_pub((a[2] as u128) + ((a[3] as u128) << 32)));
    let c2 = F(crate::field::reduce128_pub((b[0] as u128) + ((b[1] as u128) << 32)));
    let c3 = F(crate::field::reduce128_pub((b[2] as u128) + ((b[3] as u128) << 32)));
    Fq4::from_base_coeffs(c0, c1, c2, c3)
}

/// Accumulate `acc += v * c` across all eight `u64` lanes, where every lane of `v` is `< 2^32`
/// and every lane of `c` is `<= 65535` (so each exact product fits in 48 bits `< 2^52` for IFMA).
#[cfg(target_arch = "x86_64")]
macro_rules! zmm_mac_u32_small {
    (true, $acc:expr, $v:expr, $c:expr) => {
        core::arch::x86_64::_mm512_madd52lo_epu64($acc, $v, $c)
    };
    (false, $acc:expr, $v:expr, $c:expr) => {
        core::arch::x86_64::_mm512_add_epi64($acc, core::arch::x86_64::_mm512_mul_epu32($v, $c))
    };
}

/// Define AVX-512F and AVX-512IFMA versions of the `Fq4` small-integer dot-product kernels.
#[cfg(target_arch = "x86_64")]
macro_rules! define_fq4_dot_avx512 {
    ($use_ifma:tt, $feat:literal, $dot_u8:ident, $dot_u16:ident, $dot_u16x3:ident, $dot_u32_20bit:ident, $dot_u32x3_20bit:ident, $dot_u8_pairs:ident, $dot_pair_blocks:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn $dot_u8(eq: &[Fq4], bytes: &[u8]) -> Fq4 {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = eq.len().min(bytes.len());
            if n > (1 << 23) {
                let mid = n / 2;
                return $dot_u8(&eq[..mid], &bytes[..mid])
                    .add($dot_u8(&eq[mid..n], &bytes[mid..n]));
            }
            let ep = eq.as_ptr() as *const __m256i;
            let bp = bytes.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let mut s = 0usize;
            while s + 4 <= n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 1)));
                let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 2)));
                let v3 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 3)));
                let c0 = _mm512_set1_epi64(*bp.add(s) as i64);
                let c1 = _mm512_set1_epi64(*bp.add(s + 1) as i64);
                let c2 = _mm512_set1_epi64(*bp.add(s + 2) as i64);
                let c3 = _mm512_set1_epi64(*bp.add(s + 3) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v0, c0);
                a1 = zmm_mac_u32_small!($use_ifma, a1, v1, c1);
                a2 = zmm_mac_u32_small!($use_ifma, a2, v2, c2);
                a3 = zmm_mac_u32_small!($use_ifma, a3, v3, c3);
                s += 4;
            }
            while s < n {
                let v = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let c = _mm512_set1_epi64(*bp.add(s) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v, c);
                s += 1;
            }
            let sum = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
            reduce_fq4_zmm(sum)
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_u16(eq: &[Fq4], vals: &[u16]) -> Fq4 {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = eq.len().min(vals.len());
            if n > (1 << 15) {
                let mid = n / 2;
                return $dot_u16(&eq[..mid], &vals[..mid])
                    .add($dot_u16(&eq[mid..n], &vals[mid..n]));
            }
            let ep = eq.as_ptr() as *const __m256i;
            let vp = vals.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let mut s = 0usize;
            while s + 4 <= n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 1)));
                let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 2)));
                let v3 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 3)));
                let c0 = _mm512_set1_epi64(*vp.add(s) as i64);
                let c1 = _mm512_set1_epi64(*vp.add(s + 1) as i64);
                let c2 = _mm512_set1_epi64(*vp.add(s + 2) as i64);
                let c3 = _mm512_set1_epi64(*vp.add(s + 3) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v0, c0);
                a1 = zmm_mac_u32_small!($use_ifma, a1, v1, c1);
                a2 = zmm_mac_u32_small!($use_ifma, a2, v2, c2);
                a3 = zmm_mac_u32_small!($use_ifma, a3, v3, c3);
                s += 4;
            }
            while s < n {
                let v = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let c = _mm512_set1_epi64(*vp.add(s) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v, c);
                s += 1;
            }
            let sum = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
            reduce_fq4_zmm(sum)
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_u16x3(eq: &[Fq4], a: &[u16], b: &[u16], c: &[u16]) -> [Fq4; 3] {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = eq.len().min(a.len()).min(b.len()).min(c.len());
            if n > (1 << 15) {
                let mid = n / 2;
                let x = $dot_u16x3(&eq[..mid], &a[..mid], &b[..mid], &c[..mid]);
                let y = $dot_u16x3(&eq[mid..n], &a[mid..n], &b[mid..n], &c[mid..n]);
                return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
            }
            let ep = eq.as_ptr() as *const __m256i;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let cp = c.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut s0a, mut s0b) = (z, z);
            let (mut s1a, mut s1b) = (z, z);
            let (mut s2a, mut s2b) = (z, z);
            let mut s = 0usize;
            while s + 2 <= n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 1)));
                s0a = zmm_mac_u32_small!($use_ifma, s0a, v0, _mm512_set1_epi64(*ap.add(s) as i64));
                s1a = zmm_mac_u32_small!($use_ifma, s1a, v0, _mm512_set1_epi64(*bp.add(s) as i64));
                s2a = zmm_mac_u32_small!($use_ifma, s2a, v0, _mm512_set1_epi64(*cp.add(s) as i64));
                s0b = zmm_mac_u32_small!(
                    $use_ifma,
                    s0b,
                    v1,
                    _mm512_set1_epi64(*ap.add(s + 1) as i64)
                );
                s1b = zmm_mac_u32_small!(
                    $use_ifma,
                    s1b,
                    v1,
                    _mm512_set1_epi64(*bp.add(s + 1) as i64)
                );
                s2b = zmm_mac_u32_small!(
                    $use_ifma,
                    s2b,
                    v1,
                    _mm512_set1_epi64(*cp.add(s + 1) as i64)
                );
                s += 2;
            }
            if s < n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                s0a = zmm_mac_u32_small!($use_ifma, s0a, v0, _mm512_set1_epi64(*ap.add(s) as i64));
                s1a = zmm_mac_u32_small!($use_ifma, s1a, v0, _mm512_set1_epi64(*bp.add(s) as i64));
                s2a = zmm_mac_u32_small!($use_ifma, s2a, v0, _mm512_set1_epi64(*cp.add(s) as i64));
            }
            [
                reduce_fq4_zmm(_mm512_add_epi64(s0a, s0b)),
                reduce_fq4_zmm(_mm512_add_epi64(s1a, s1b)),
                reduce_fq4_zmm(_mm512_add_epi64(s2a, s2b)),
            ]
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_u32_20bit(eq: &[Fq4], vals: &[u32]) -> Fq4 {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = eq.len().min(vals.len());
            if n > (1 << 11) {
                let mid = n / 2;
                return $dot_u32_20bit(&eq[..mid], &vals[..mid])
                    .add($dot_u32_20bit(&eq[mid..n], &vals[mid..n]));
            }
            let ep = eq.as_ptr() as *const __m256i;
            let vp = vals.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let mut s = 0usize;
            while s + 4 <= n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 1)));
                let v2 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 2)));
                let v3 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 3)));
                let c0 = _mm512_set1_epi64(*vp.add(s) as i64);
                let c1 = _mm512_set1_epi64(*vp.add(s + 1) as i64);
                let c2 = _mm512_set1_epi64(*vp.add(s + 2) as i64);
                let c3 = _mm512_set1_epi64(*vp.add(s + 3) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v0, c0);
                a1 = zmm_mac_u32_small!($use_ifma, a1, v1, c1);
                a2 = zmm_mac_u32_small!($use_ifma, a2, v2, c2);
                a3 = zmm_mac_u32_small!($use_ifma, a3, v3, c3);
                s += 4;
            }
            while s < n {
                let v = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let c = _mm512_set1_epi64(*vp.add(s) as i64);
                a0 = zmm_mac_u32_small!($use_ifma, a0, v, c);
                s += 1;
            }
            let sum = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
            reduce_fq4_zmm(sum)
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_u32x3_20bit(eq: &[Fq4], a: &[u32], b: &[u32], c: &[u32]) -> [Fq4; 3] {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = eq.len().min(a.len()).min(b.len()).min(c.len());
            if n > (1 << 11) {
                let mid = n / 2;
                let x = $dot_u32x3_20bit(&eq[..mid], &a[..mid], &b[..mid], &c[..mid]);
                let y = $dot_u32x3_20bit(&eq[mid..n], &a[mid..n], &b[mid..n], &c[mid..n]);
                return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
            }
            let ep = eq.as_ptr() as *const __m256i;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            let cp = c.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut s0a, mut s0b) = (z, z);
            let (mut s1a, mut s1b) = (z, z);
            let (mut s2a, mut s2b) = (z, z);
            let mut s = 0usize;
            while s + 2 <= n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                let v1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s + 1)));
                s0a = zmm_mac_u32_small!($use_ifma, s0a, v0, _mm512_set1_epi64(*ap.add(s) as i64));
                s1a = zmm_mac_u32_small!($use_ifma, s1a, v0, _mm512_set1_epi64(*bp.add(s) as i64));
                s2a = zmm_mac_u32_small!($use_ifma, s2a, v0, _mm512_set1_epi64(*cp.add(s) as i64));
                s0b = zmm_mac_u32_small!(
                    $use_ifma,
                    s0b,
                    v1,
                    _mm512_set1_epi64(*ap.add(s + 1) as i64)
                );
                s1b = zmm_mac_u32_small!(
                    $use_ifma,
                    s1b,
                    v1,
                    _mm512_set1_epi64(*bp.add(s + 1) as i64)
                );
                s2b = zmm_mac_u32_small!(
                    $use_ifma,
                    s2b,
                    v1,
                    _mm512_set1_epi64(*cp.add(s + 1) as i64)
                );
                s += 2;
            }
            if s < n {
                let v0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(s)));
                s0a = zmm_mac_u32_small!($use_ifma, s0a, v0, _mm512_set1_epi64(*ap.add(s) as i64));
                s1a = zmm_mac_u32_small!($use_ifma, s1a, v0, _mm512_set1_epi64(*bp.add(s) as i64));
                s2a = zmm_mac_u32_small!($use_ifma, s2a, v0, _mm512_set1_epi64(*cp.add(s) as i64));
            }
            [
                reduce_fq4_zmm(_mm512_add_epi64(s0a, s0b)),
                reduce_fq4_zmm(_mm512_add_epi64(s1a, s1b)),
                reduce_fq4_zmm(_mm512_add_epi64(s2a, s2b)),
            ]
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_u8_pairs(eq: &[Fq4], bytes: &[u8]) -> [Fq4; 3] {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let pairs = eq.len().min(bytes.len()) / 2;
            if pairs > (1 << 22) {
                let mid = 2 * (pairs / 2);
                let x = $dot_u8_pairs(&eq[..mid], &bytes[..mid]);
                let y = $dot_u8_pairs(&eq[mid..2 * pairs], &bytes[mid..2 * pairs]);
                return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
            }
            let ep = eq.as_ptr() as *const __m256i;
            let bp = bytes.as_ptr();
            let z = _mm512_setzero_si512();
            let (mut a0, mut a1, mut as0, mut as1) = (z, z, z, z);
            for i in 0..pairs {
                let x = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(2 * i)));
                let y = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(2 * i + 1)));
                let g0 = *bp.add(2 * i) as i64;
                let g1 = *bp.add(2 * i + 1) as i64;
                let gs = _mm512_set1_epi64(g0 + g1);
                a0 = zmm_mac_u32_small!($use_ifma, a0, x, _mm512_set1_epi64(g0));
                a1 = zmm_mac_u32_small!($use_ifma, a1, y, _mm512_set1_epi64(g1));
                as0 = zmm_mac_u32_small!($use_ifma, as0, x, gs);
                as1 = zmm_mac_u32_small!($use_ifma, as1, y, gs);
            }
            [
                reduce_fq4_zmm(a0),
                reduce_fq4_zmm(a1),
                reduce_fq4_zmm(_mm512_add_epi64(as0, as1)),
            ]
        }

        #[target_feature(enable = $feat)]
        unsafe fn $dot_pair_blocks<const NROWS: usize>(
            rows: [&[u8]; 3],
            w0: &[Fq4],
            w2: &[Fq4],
            span: usize,
        ) -> [Fq4; 4] {
            use core::arch::x86_64::*;
            const { assert!(core::mem::size_of::<Fq4>() == 32) };
            let n = pair_blocks_shape::<NROWS>(&rows, w0.len(), w2.len(), span);
            let ps = 2 * span;
            let r0 = rows[0].as_ptr();
            let r1 = rows[1].as_ptr();
            let r2 = rows[2].as_ptr();
            let val = |j: usize| -> i64 {
                match NROWS {
                    1 => *r0.add(j) as i64,
                    2 => *r0.add(j) as i64 + *r1.add(j) as i64,
                    3 => *r0.add(j) as i64 + *r1.add(j) as i64 + *r2.add(j) as i64,
                    _ => unreachable!(),
                }
            };
            let p0 = w0.as_ptr() as *const __m256i;
            let p2 = w2.as_ptr() as *const __m256i;
            let z = _mm512_setzero_si512();
            let (mut s0a, mut s1a, mut saa, mut sba) = (z, z, z, z);
            let (mut s0b, mut s1b, mut sab, mut sbb) = (z, z, z, z);
            let span2 = span * span;
            for k in 0..n {
                let base = k * ps * span;
                let jbase = k * ps;
                let mut i = 0usize;
                while i + 2 <= span {
                    let x0 = _mm512_set1_epi64(val(jbase + i));
                    let y0 = _mm512_set1_epi64(val(jbase + span + i));
                    let x1 = _mm512_set1_epi64(val(jbase + i + 1));
                    let y1 = _mm512_set1_epi64(val(jbase + span + i + 1));
                    let a0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + i)));
                    let b0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + span2 + i)));
                    let c0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p2.add(base + i)));
                    s0a = zmm_mac_u32_small!($use_ifma, s0a, a0, x0);
                    s1a = zmm_mac_u32_small!($use_ifma, s1a, b0, y0);
                    saa = zmm_mac_u32_small!($use_ifma, saa, c0, y0);
                    sba = zmm_mac_u32_small!($use_ifma, sba, c0, x0);
                    let a1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + i + 1)));
                    let b1 =
                        _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + span2 + i + 1)));
                    let c1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p2.add(base + i + 1)));
                    s0b = zmm_mac_u32_small!($use_ifma, s0b, a1, x1);
                    s1b = zmm_mac_u32_small!($use_ifma, s1b, b1, y1);
                    sab = zmm_mac_u32_small!($use_ifma, sab, c1, y1);
                    sbb = zmm_mac_u32_small!($use_ifma, sbb, c1, x1);
                    i += 2;
                }
                if i < span {
                    let x0 = _mm512_set1_epi64(val(jbase + i));
                    let y0 = _mm512_set1_epi64(val(jbase + span + i));
                    let a0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + i)));
                    let b0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(base + span2 + i)));
                    let c0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p2.add(base + i)));
                    s0a = zmm_mac_u32_small!($use_ifma, s0a, a0, x0);
                    s1a = zmm_mac_u32_small!($use_ifma, s1a, b0, y0);
                    saa = zmm_mac_u32_small!($use_ifma, saa, c0, y0);
                    sba = zmm_mac_u32_small!($use_ifma, sba, c0, x0);
                }
            }
            [
                reduce_fq4_zmm(_mm512_add_epi64(s0a, s0b)),
                reduce_fq4_zmm(_mm512_add_epi64(s1a, s1b)),
                reduce_fq4_zmm(_mm512_add_epi64(saa, sab)),
                reduce_fq4_zmm(_mm512_add_epi64(sba, sbb)),
            ]
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_fq4_dot_avx512!(
    true,
    "avx512f,avx512ifma",
    fq4_dot_u8_ifma,
    fq4_dot_u16_ifma,
    fq4_dot_u16x3_ifma,
    fq4_dot_u32_20bit_ifma,
    fq4_dot_u32x3_20bit_ifma,
    fq4_dot_u8_pairs_ifma,
    fq4_dot_pair_blocks_ifma
);

#[cfg(target_arch = "x86_64")]
define_fq4_dot_avx512!(
    false,
    "avx512f",
    fq4_dot_u8_avx512,
    fq4_dot_u16_avx512,
    fq4_dot_u16x3_avx512,
    fq4_dot_u32_20bit_avx512,
    fq4_dot_u32x3_20bit_avx512,
    fq4_dot_u8_pairs_avx512,
    fq4_dot_pair_blocks_avx512
);

/// Define AVX-512F and AVX-512IFMA versions of the tone pair-block product sums
/// ([`fq4_tone_pair_sums`]) for one compile-time half-block length.
#[cfg(target_arch = "x86_64")]
macro_rules! define_fq4_tone_pair_sums {
    ($use_ifma:tt, $feat:literal, $name:ident, $span:literal) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(tab: &[Fq4], wt: &[u8], g: &[u8], n_pairs: usize) -> [[Fq4; 8]; 3] {
            use core::arch::x86_64::*;
            const SPAN: usize = $span;
            let len = n_pairs * 2 * SPAN;
            assert!(tab.len() >= len && wt.len() >= len && g.len() >= len);
            let ep = tab.as_ptr() as *const __m256i;
            let z = _mm512_setzero_si512();
            let mut a0 = [z; SPAN];
            let mut a1 = [z; SPAN];
            let mut ax = [z; SPAN];
            for p in 0..n_pairs {
                let base = p * 2 * SPAN;
                for t in 0..SPAN {
                    let i0 = base + t;
                    let i1 = base + SPAN + t;
                    let e0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(i0)));
                    let e1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ep.add(i1)));
                    let m0 = *wt.get_unchecked(i0) as i64;
                    let m1 = *wt.get_unchecked(i1) as i64;
                    for u in 0..SPAN {
                        let g0 = *g.get_unchecked(base + u) as i64;
                        let g1 = *g.get_unchecked(base + SPAN + u) as i64;
                        a0[u] = zmm_mac_u32_small!($use_ifma, a0[u], e0, _mm512_set1_epi64(m0 * g0));
                        a1[u] = zmm_mac_u32_small!($use_ifma, a1[u], e1, _mm512_set1_epi64(m1 * g1));
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], e0, _mm512_set1_epi64(m0 * g1));
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], e1, _mm512_set1_epi64(m1 * g0));
                    }
                }
            }
            let mut out = [[Fq4::ZERO; 8]; 3];
            for u in 0..SPAN {
                out[0][u] = reduce_fq4_zmm(a0[u]);
                out[1][u] = reduce_fq4_zmm(a1[u]);
                out[2][u] = reduce_fq4_zmm(ax[u]);
            }
            out
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_fq4_tone_pair_sums!(true, "avx512f,avx512ifma", fq4_tone_pair_sums_ifma_2, 2);
#[cfg(target_arch = "x86_64")]
define_fq4_tone_pair_sums!(true, "avx512f,avx512ifma", fq4_tone_pair_sums_ifma_4, 4);
#[cfg(target_arch = "x86_64")]
define_fq4_tone_pair_sums!(false, "avx512f", fq4_tone_pair_sums_avx512_2, 2);
#[cfg(target_arch = "x86_64")]
define_fq4_tone_pair_sums!(false, "avx512f", fq4_tone_pair_sums_avx512_4, 4);

/// Canonical `Fq4` from the 64-bit lane sums of the two 128-bit halves of an AVX2 kernel
/// (`lo`: the 32-bit halves of `c0, c1`; `hi`: those of `c2, c3`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_from_half_lanes(lo: &[u64; 4], hi: &[u64; 4]) -> Fq4 {
    let r = |a: u64, b: u64| F(crate::field::reduce128_pub((a as u128) + ((b as u128) << 32)));
    Fq4::from_base_coeffs(r(lo[0], lo[1]), r(lo[2], lo[3]), r(hi[0], hi[1]), r(hi[2], hi[3]))
}

/// One 128-bit half of [`fq4_tone_pair_sums`] on AVX2 (`half = 0`: the 32-bit halves of the
/// coordinates `c0, c1`; `half = 1`: those of `c2, c3`). A whole `Fq4` would need `2 x 3 x SPAN`
/// 256-bit accumulators, more than the 16 AVX2 registers, so the two halves run as two passes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_tone_pair_sums_avx2_half<const SPAN: usize>(
    tab: &[Fq4],
    wt: &[u8],
    g: &[u8],
    n_pairs: usize,
    half: usize,
    out: &mut [[[u64; 4]; SPAN]; 3],
) {
    use core::arch::x86_64::*;
    let len = n_pairs * 2 * SPAN;
    assert!(tab.len() >= len && wt.len() >= len && g.len() >= len && half < 2);
    let ep = (tab.as_ptr() as *const __m128i).add(half);
    let z = _mm256_setzero_si256();
    let mut a0 = [z; SPAN];
    let mut a1 = [z; SPAN];
    let mut ax = [z; SPAN];
    for p in 0..n_pairs {
        let base = p * 2 * SPAN;
        for t in 0..SPAN {
            let i0 = base + t;
            let i1 = base + SPAN + t;
            let e0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * i0)));
            let e1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * i1)));
            let m0 = *wt.get_unchecked(i0) as i64;
            let m1 = *wt.get_unchecked(i1) as i64;
            for u in 0..SPAN {
                let g0 = *g.get_unchecked(base + u) as i64;
                let g1 = *g.get_unchecked(base + SPAN + u) as i64;
                a0[u] = _mm256_add_epi64(a0[u], _mm256_mul_epu32(e0, _mm256_set1_epi64x(m0 * g0)));
                a1[u] = _mm256_add_epi64(a1[u], _mm256_mul_epu32(e1, _mm256_set1_epi64x(m1 * g1)));
                ax[u] = _mm256_add_epi64(ax[u], _mm256_mul_epu32(e0, _mm256_set1_epi64x(m0 * g1)));
                ax[u] = _mm256_add_epi64(ax[u], _mm256_mul_epu32(e1, _mm256_set1_epi64x(m1 * g0)));
            }
        }
    }
    for u in 0..SPAN {
        _mm256_storeu_si256(out[0][u].as_mut_ptr() as *mut __m256i, a0[u]);
        _mm256_storeu_si256(out[1][u].as_mut_ptr() as *mut __m256i, a1[u]);
        _mm256_storeu_si256(out[2][u].as_mut_ptr() as *mut __m256i, ax[u]);
    }
}

/// AVX2 form of [`fq4_tone_pair_sums`] for a compile-time `SPAN` (two half passes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_tone_pair_sums_avx2<const SPAN: usize>(
    tab: &[Fq4],
    wt: &[u8],
    g: &[u8],
    n_pairs: usize,
) -> [[Fq4; 8]; 3] {
    let mut lo = [[[0u64; 4]; SPAN]; 3];
    let mut hi = [[[0u64; 4]; SPAN]; 3];
    fq4_tone_pair_sums_avx2_half::<SPAN>(tab, wt, g, n_pairs, 0, &mut lo);
    fq4_tone_pair_sums_avx2_half::<SPAN>(tab, wt, g, n_pairs, 1, &mut hi);
    let mut out = [[Fq4::ZERO; 8]; 3];
    for c in 0..3 {
        for u in 0..SPAN {
            out[c][u] = fq4_from_half_lanes(&lo[c][u], &hi[c][u]);
        }
    }
    out
}

/// Runtime toggle for the AVX2 forms of the tone pair-block kernels [`fq4_tone_pair_sums`] and
/// [`fq4_bytew_pair_sums`] (`STELE_TONE_PAIR_AVX2=0` reports them unavailable on AVX2-only
/// hosts, which restores the portable piece path).
#[cfg(target_arch = "x86_64")]
fn tone_pair_avx2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_TONE_PAIR_AVX2").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Tone pair-block product sums over `n_pairs` pair-blocks of `2 * span` bytes (`span` 2 or 4):
/// with `x_i = wt[i] * tab[i]` and, for pair `p` and `u < span`, `g0 = g[2 span p + u]`,
/// `g1 = g[2 span p + span + u]`, returns `out[0][u] = sum x_i g0` over the first halves,
/// `out[1][u] = sum x_i g1` over the second halves, and `out[2][u]` the sum of `x_i g1` over the
/// first halves plus `x_i g0` over the second halves. Exact for `2 * n_pairs * span <= 2^16`.
/// `None` without AVX2 or AVX-512 or with `STELE_FQ4_DOT_SIMD=0`.
pub(crate) fn fq4_tone_pair_sums(
    tab: &[Fq4],
    wt: &[u8],
    g: &[u8],
    span: usize,
    n_pairs: usize,
) -> Option<[[Fq4; 8]; 3]> {
    #[cfg(target_arch = "x86_64")]
    {
        assert!(2 * n_pairs * span <= 1 << 16, "tone pair sums: too many terms per lane");
        if !fq4_dot_simd_enabled() {
            return None;
        }
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA; the kernel checks lengths.
            return match span {
                2 => Some(unsafe { fq4_tone_pair_sums_ifma_2(tab, wt, g, n_pairs) }),
                4 => Some(unsafe { fq4_tone_pair_sums_ifma_4(tab, wt, g, n_pairs) }),
                _ => None,
            };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F; the kernel checks lengths.
            return match span {
                2 => Some(unsafe { fq4_tone_pair_sums_avx512_2(tab, wt, g, n_pairs) }),
                4 => Some(unsafe { fq4_tone_pair_sums_avx512_4(tab, wt, g, n_pairs) }),
                _ => None,
            };
        }
        if crate::simd::avx2_allowed() && tone_pair_avx2_enabled() {
            // SAFETY: `avx2_allowed()` verified AVX2; the kernel checks lengths.
            return match span {
                2 => Some(unsafe { fq4_tone_pair_sums_avx2::<2>(tab, wt, g, n_pairs) }),
                4 => Some(unsafe { fq4_tone_pair_sums_avx2::<4>(tab, wt, g, n_pairs) }),
                _ => None,
            };
        }
    }
    let _ = (tab, wt, g, span, n_pairs);
    None
}

/// Define AVX-512F and AVX-512IFMA versions of [`fq4_bytew_pair_sums`].
#[cfg(target_arch = "x86_64")]
macro_rules! define_fq4_bytew_pair_sums {
    ($use_ifma:tt, $feat:literal, $name:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name(f0: &[Fq4], f1: &[Fq4], g: &[u8], span: usize, out: &mut [[Fq4; 3]]) {
            use core::arch::x86_64::*;
            let n = f0.len();
            assert!(f1.len() == n && g.len() >= 2 * span * n && out.len() >= span);
            assert!(span.is_multiple_of(8));
            let p0 = f0.as_ptr() as *const __m256i;
            let p1 = f1.as_ptr() as *const __m256i;
            let z = _mm512_setzero_si512();
            for u0 in (0..span).step_by(8) {
                let mut a0 = [z; 8];
                let mut a1 = [z; 8];
                let mut ax = [z; 8];
                for i in 0..n {
                    let x0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p0.add(i)));
                    let x1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(p1.add(i)));
                    let base = i * 2 * span + u0;
                    for u in 0..8 {
                        let v0 = _mm512_set1_epi64(*g.get_unchecked(base + u) as i64);
                        let v1 = _mm512_set1_epi64(*g.get_unchecked(base + span + u) as i64);
                        a0[u] = zmm_mac_u32_small!($use_ifma, a0[u], x0, v0);
                        a1[u] = zmm_mac_u32_small!($use_ifma, a1[u], x1, v1);
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], x0, v1);
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], x1, v0);
                    }
                }
                for u in 0..8 {
                    out[u0 + u] = [reduce_fq4_zmm(a0[u]), reduce_fq4_zmm(a1[u]), reduce_fq4_zmm(ax[u])];
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_fq4_bytew_pair_sums!(true, "avx512f,avx512ifma", fq4_bytew_pair_sums_ifma);
#[cfg(target_arch = "x86_64")]
define_fq4_bytew_pair_sums!(false, "avx512f", fq4_bytew_pair_sums_avx512);

/// AVX2 form of [`fq4_bytew_pair_sums`]: one pass per 128-bit half of `Fq4` and per group of
/// four `u`, so that the twelve accumulators of a pass stay in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_bytew_pair_sums_avx2(f0: &[Fq4], f1: &[Fq4], g: &[u8], span: usize, out: &mut [[Fq4; 3]]) {
    use core::arch::x86_64::*;
    let n = f0.len();
    assert!(f1.len() == n && g.len() >= 2 * span * n && out.len() >= span);
    assert!(span.is_multiple_of(4));
    let z = _mm256_setzero_si256();
    for u0 in (0..span).step_by(4) {
        let mut lanes = [[[0u64; 4]; 3]; 8];
        for half in 0..2 {
            let p0 = (f0.as_ptr() as *const __m128i).add(half);
            let p1 = (f1.as_ptr() as *const __m128i).add(half);
            let mut a0 = [z; 4];
            let mut a1 = [z; 4];
            let mut ax = [z; 4];
            for i in 0..n {
                let x0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p0.add(2 * i)));
                let x1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(p1.add(2 * i)));
                let base = i * 2 * span + u0;
                for u in 0..4 {
                    let v0 = _mm256_set1_epi64x(*g.get_unchecked(base + u) as i64);
                    let v1 = _mm256_set1_epi64x(*g.get_unchecked(base + span + u) as i64);
                    a0[u] = _mm256_add_epi64(a0[u], _mm256_mul_epu32(x0, v0));
                    a1[u] = _mm256_add_epi64(a1[u], _mm256_mul_epu32(x1, v1));
                    ax[u] = _mm256_add_epi64(ax[u], _mm256_mul_epu32(x0, v1));
                    ax[u] = _mm256_add_epi64(ax[u], _mm256_mul_epu32(x1, v0));
                }
            }
            for u in 0..4 {
                let slot = &mut lanes[4 * half + u];
                _mm256_storeu_si256(slot[0].as_mut_ptr() as *mut __m256i, a0[u]);
                _mm256_storeu_si256(slot[1].as_mut_ptr() as *mut __m256i, a1[u]);
                _mm256_storeu_si256(slot[2].as_mut_ptr() as *mut __m256i, ax[u]);
            }
        }
        for u in 0..4 {
            out[u0 + u] = [0, 1, 2].map(|c| fq4_from_half_lanes(&lanes[u][c], &lanes[4 + u][c]));
        }
    }
}

/// Geometry of one run of rotation bytes for [`fq4_rot_direct_segment`]: byte `i < n` has table
/// column `l0 + i` and input index `j_pix + c` for the pixel `q = (c0 + i) / channels` of the
/// run (`j_pix = j_pix0 + q * dj`) and channel `c = (c0 + i) % channels`.
#[derive(Clone, Copy)]
pub(crate) struct RotRun {
    pub l0: usize,
    pub n: usize,
    pub j_pix0: usize,
    pub c0: usize,
    pub dj: isize,
    pub channels: usize,
}

/// The `2 * span` input bytes of the pair-block starting at `pb`, zero past the end of `g`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rot_pair_bytes(g: &[u8], pb: usize, span: usize, tmp: &mut [u8; 32]) -> *const u8 {
    if pb + 2 * span <= g.len() {
        // SAFETY: the pair-block lies inside `g`.
        unsafe { g.as_ptr().add(pb) }
    } else {
        for (u, d) in tmp[..2 * span].iter_mut().enumerate() {
            *d = g.get(pb + u).copied().unwrap_or(0);
        }
        tmp.as_ptr()
    }
}

/// Define the AVX-512F/IFMA forms of [`fq4_rot_direct_segment`] for one compile-time `SPAN`.
#[cfg(target_arch = "x86_64")]
macro_rules! define_fq4_rot_direct_avx512 {
    ($use_ifma:tt, $feat:literal, $name:ident) => {
        #[target_feature(enable = $feat)]
        unsafe fn $name<const SPAN: usize>(ptab: &[Fq4], group: usize, run: RotRun, g: &[u8]) -> [[Fq4; 16]; 3] {
            use core::arch::x86_64::*;
            let z = _mm512_setzero_si512();
            let mut a0 = [z; SPAN];
            let mut a1 = [z; SPAN];
            let mut ax = [z; SPAN];
            let tp = ptab.as_ptr() as *const __m256i;
            let mut tmp = [0u8; 32];
            let mut jp = run.j_pix0 as isize;
            let mut c = run.c0;
            for i in 0..run.n {
                let j = jp as usize + c;
                let t = j & (SPAN - 1);
                let pb = j & !(2 * SPAN - 1);
                let idx = t * group + run.l0 + i;
                assert!(idx < ptab.len());
                let e = _mm512_cvtepu32_epi64(_mm256_loadu_si256(tp.add(idx)));
                let gp = rot_pair_bytes(g, pb, SPAN, &mut tmp);
                if j & SPAN == 0 {
                    for u in 0..SPAN {
                        let v0 = _mm512_set1_epi64(*gp.add(u) as i64);
                        let v1 = _mm512_set1_epi64(*gp.add(SPAN + u) as i64);
                        a0[u] = zmm_mac_u32_small!($use_ifma, a0[u], e, v0);
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], e, v1);
                    }
                } else {
                    for u in 0..SPAN {
                        let v0 = _mm512_set1_epi64(*gp.add(u) as i64);
                        let v1 = _mm512_set1_epi64(*gp.add(SPAN + u) as i64);
                        a1[u] = zmm_mac_u32_small!($use_ifma, a1[u], e, v1);
                        ax[u] = zmm_mac_u32_small!($use_ifma, ax[u], e, v0);
                    }
                }
                c += 1;
                if c == run.channels {
                    c = 0;
                    jp += run.dj;
                }
            }
            let mut out = [[Fq4::ZERO; 16]; 3];
            for u in 0..SPAN {
                out[0][u] = reduce_fq4_zmm(a0[u]);
                out[1][u] = reduce_fq4_zmm(a1[u]);
                out[2][u] = reduce_fq4_zmm(ax[u]);
            }
            out
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_fq4_rot_direct_avx512!(true, "avx512f,avx512ifma", fq4_rot_direct_ifma);
#[cfg(target_arch = "x86_64")]
define_fq4_rot_direct_avx512!(false, "avx512f", fq4_rot_direct_avx512);

/// AVX2 form of [`fq4_rot_direct_segment`]: every `Fq4` is two 256-bit halves.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_rot_direct_avx2<const SPAN: usize>(ptab: &[Fq4], group: usize, run: RotRun, g: &[u8]) -> [[Fq4; 16]; 3] {
    use core::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let (mut a0l, mut a0h) = ([z; SPAN], [z; SPAN]);
    let (mut a1l, mut a1h) = ([z; SPAN], [z; SPAN]);
    let (mut axl, mut axh) = ([z; SPAN], [z; SPAN]);
    let tp = ptab.as_ptr() as *const __m128i;
    let mut tmp = [0u8; 32];
    let mut jp = run.j_pix0 as isize;
    let mut c = run.c0;
    // A macro rather than a closure: closures do not inherit the `avx2` target feature.
    macro_rules! mac {
        ($acc:expr, $e:expr, $v:expr) => {
            _mm256_add_epi64($acc, _mm256_mul_epu32($e, $v))
        };
    }
    for i in 0..run.n {
        let j = jp as usize + c;
        let t = j & (SPAN - 1);
        let pb = j & !(2 * SPAN - 1);
        let idx = t * group + run.l0 + i;
        assert!(idx < ptab.len());
        let el = _mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(2 * idx)));
        let eh = _mm256_cvtepu32_epi64(_mm_loadu_si128(tp.add(2 * idx + 1)));
        let gp = rot_pair_bytes(g, pb, SPAN, &mut tmp);
        if j & SPAN == 0 {
            for u in 0..SPAN {
                let v0 = _mm256_set1_epi64x(*gp.add(u) as i64);
                let v1 = _mm256_set1_epi64x(*gp.add(SPAN + u) as i64);
                a0l[u] = mac!(a0l[u], el, v0);
                a0h[u] = mac!(a0h[u], eh, v0);
                axl[u] = mac!(axl[u], el, v1);
                axh[u] = mac!(axh[u], eh, v1);
            }
        } else {
            for u in 0..SPAN {
                let v0 = _mm256_set1_epi64x(*gp.add(u) as i64);
                let v1 = _mm256_set1_epi64x(*gp.add(SPAN + u) as i64);
                a1l[u] = mac!(a1l[u], el, v1);
                a1h[u] = mac!(a1h[u], eh, v1);
                axl[u] = mac!(axl[u], el, v0);
                axh[u] = mac!(axh[u], eh, v0);
            }
        }
        c += 1;
        if c == run.channels {
            c = 0;
            jp += run.dj;
        }
    }
    let mut out = [[Fq4::ZERO; 16]; 3];
    for u in 0..SPAN {
        out[0][u] = reduce_fq4_ymm2(a0l[u], a0h[u]);
        out[1][u] = reduce_fq4_ymm2(a1l[u], a1h[u]);
        out[2][u] = reduce_fq4_ymm2(axl[u], axh[u]);
    }
    out
}

/// Runtime toggle for the AVX2 form of [`fq4_rot_direct_segment`] (`STELE_ROT_DIRECT_AVX2=0`
/// reports it unavailable on AVX2-only hosts).
#[cfg(target_arch = "x86_64")]
fn rot_direct_avx2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("STELE_ROT_DIRECT_AVX2").ok().as_deref(), Some("0") | Some("false"))
    })
}

/// Whether [`fq4_rot_direct_segment`] has a SIMD form on this host.
pub(crate) fn fq4_rot_direct_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        fq4_dot_simd_enabled()
            && (crate::simd::avx512_allowed() || (crate::simd::avx2_allowed() && rot_direct_avx2_enabled()))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Byte-weighted sums of one run of rotation bytes (see [`RotRun`]) for a streaming round with
/// half-blocks of `span` bytes (`span` a power of two up to 16): for byte `j` with table entry
/// `e = ptab[(j mod span) * group + l]` in the pair-block `pb = j - (j mod 2 span)`, and
/// `u < span`, `out[h][u]` sums `e * g[pb + h span + u]` over the bytes in half `h` of their
/// pair-block, and `out[2][u]` sums `e * g[pb + (1 - h) span + u]` over all bytes (`g` is zero
/// past its end). Exact for runs of at most `2^20` bytes. `None` without a SIMD form.
pub(crate) fn fq4_rot_direct_segment(
    ptab: &[Fq4],
    group: usize,
    run: RotRun,
    span: usize,
    g: &[u8],
) -> Option<[[Fq4; 16]; 3]> {
    #[cfg(target_arch = "x86_64")]
    {
        // Each term is below `2^32 * 255 < 2^40`, so `2^20` terms per lane stay below `2^64`.
        assert!(run.n <= 1 << 20 && run.channels >= 1, "rotation direct run too long");
        if !fq4_rot_direct_available() {
            return None;
        }
        macro_rules! by_span {
            ($f:ident) => {
                match span {
                    1 => Some(unsafe { $f::<1>(ptab, group, run, g) }),
                    2 => Some(unsafe { $f::<2>(ptab, group, run, g) }),
                    4 => Some(unsafe { $f::<4>(ptab, group, run, g) }),
                    8 => Some(unsafe { $f::<8>(ptab, group, run, g) }),
                    16 => Some(unsafe { $f::<16>(ptab, group, run, g) }),
                    _ => None,
                }
            };
        }
        // SAFETY (all arms): the dispatch checks the required CPU features; the kernels check
        // every table index and read `g` only inside bounds.
        if crate::simd::ifma_allowed() {
            return by_span!(fq4_rot_direct_ifma);
        }
        if crate::simd::avx512_allowed() {
            return by_span!(fq4_rot_direct_avx512);
        }
        by_span!(fq4_rot_direct_avx2)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ptab, group, run, span, g);
        None
    }
}

/// Byte-weighted pair sums over `n = f0.len()` pair-blocks of `2 * span` bytes (`span` a multiple
/// of 8): for pair `i` and `u < span` with `v0 = g[2 span i + u]`, `v1 = g[2 span i + span + u]`,
/// `out[u] = [sum_i f0[i] v0, sum_i f1[i] v1, sum_i (f0[i] v1 + f1[i] v0)]`. Exact for
/// `n <= 2^20`. Returns `false` (and leaves `out` untouched) without AVX2 or AVX-512 or with
/// `STELE_FQ4_DOT_SIMD=0`.
pub(crate) fn fq4_bytew_pair_sums(
    f0: &[Fq4],
    f1: &[Fq4],
    g: &[u8],
    span: usize,
    out: &mut [[Fq4; 3]],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // Each term is below `2^32 * 255 < 2^40` and a lane gets at most `2^21` of them.
        assert!(f0.len() <= 1 << 20, "byte-weighted pair sums: too many terms per lane");
        if !span.is_multiple_of(8) || !fq4_dot_simd_enabled() {
            return false;
        }
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA; the kernel checks lengths.
            unsafe { fq4_bytew_pair_sums_ifma(f0, f1, g, span, out) };
            return true;
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F; the kernel checks lengths.
            unsafe { fq4_bytew_pair_sums_avx512(f0, f1, g, span, out) };
            return true;
        }
        if crate::simd::avx2_allowed() && tone_pair_avx2_enabled() {
            // SAFETY: `avx2_allowed()` verified AVX2; the kernel checks lengths.
            unsafe { fq4_bytew_pair_sums_avx2(f0, f1, g, span, out) };
            return true;
        }
    }
    let _ = (f0, f1, g, span, out);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u8_avx2(eq: &[Fq4], bytes: &[u8]) -> Fq4 {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = eq.len().min(bytes.len());
    if n > (1 << 23) {
        let mid = n / 2;
        return fq4_dot_u8_avx2(&eq[..mid], &bytes[..mid])
            .add(fq4_dot_u8_avx2(&eq[mid..n], &bytes[mid..n]));
    }
    let ep = eq.as_ptr() as *const __m128i;
    let bp = bytes.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let b_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 2)));
        let b_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 3)));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        let c1 = _mm256_set1_epi64x(*bp.add(s + 1) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, c1));
        s += 2;
    }
    if s < n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let c0 = _mm256_set1_epi64x(*bp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
    }
    reduce_fq4_ymm2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u16_avx2(eq: &[Fq4], vals: &[u16]) -> Fq4 {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = eq.len().min(vals.len());
    if n > (1 << 15) {
        let mid = n / 2;
        return fq4_dot_u16_avx2(&eq[..mid], &vals[..mid])
            .add(fq4_dot_u16_avx2(&eq[mid..n], &vals[mid..n]));
    }
    let ep = eq.as_ptr() as *const __m128i;
    let vp = vals.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let b_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 2)));
        let b_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 3)));
        let c0 = _mm256_set1_epi64x(*vp.add(s) as i64);
        let c1 = _mm256_set1_epi64x(*vp.add(s + 1) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, c1));
        s += 2;
    }
    if s < n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let c0 = _mm256_set1_epi64x(*vp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
    }
    reduce_fq4_ymm2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u16x3_avx2(eq: &[Fq4], a: &[u16], b: &[u16], c: &[u16]) -> [Fq4; 3] {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = eq.len().min(a.len()).min(b.len()).min(c.len());
    if n > (1 << 15) {
        let mid = n / 2;
        let x = fq4_dot_u16x3_avx2(&eq[..mid], &a[..mid], &b[..mid], &c[..mid]);
        let y = fq4_dot_u16x3_avx2(&eq[mid..n], &a[mid..n], &b[mid..n], &c[mid..n]);
        return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
    }
    let ep = eq.as_ptr() as *const __m128i;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut l2, mut h2) = (z, z, z, z, z, z);
    for s in 0..n {
        let vlo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let vhi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let ca = _mm256_set1_epi64x(*ap.add(s) as i64);
        let cb = _mm256_set1_epi64x(*bp.add(s) as i64);
        let cc = _mm256_set1_epi64x(*cp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(vlo, ca));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(vhi, ca));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(vlo, cb));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(vhi, cb));
        l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(vlo, cc));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(vhi, cc));
    }
    [reduce_fq4_ymm2(l0, h0), reduce_fq4_ymm2(l1, h1), reduce_fq4_ymm2(l2, h2)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u8_pairs_avx2(eq: &[Fq4], bytes: &[u8]) -> [Fq4; 3] {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let pairs = eq.len().min(bytes.len()) / 2;
    if pairs > (1 << 22) {
        let mid = 2 * (pairs / 2);
        let x = fq4_dot_u8_pairs_avx2(&eq[..mid], &bytes[..mid]);
        let y = fq4_dot_u8_pairs_avx2(&eq[mid..2 * pairs], &bytes[mid..2 * pairs]);
        return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
    }
    let ep = eq.as_ptr() as *const __m128i;
    let bp = bytes.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut ls, mut hs) = (z, z, z, z, z, z);
    for i in 0..pairs {
        let x_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(4 * i)));
        let x_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(4 * i + 1)));
        let y_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(4 * i + 2)));
        let y_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(4 * i + 3)));
        let g0 = *bp.add(2 * i) as i64;
        let g1 = *bp.add(2 * i + 1) as i64;
        let c0 = _mm256_set1_epi64x(g0);
        let c1 = _mm256_set1_epi64x(g1);
        let cs = _mm256_set1_epi64x(g0 + g1);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(x_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(x_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(y_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(y_hi, c1));
        ls = _mm256_add_epi64(
            ls,
            _mm256_add_epi64(_mm256_mul_epu32(x_lo, cs), _mm256_mul_epu32(y_lo, cs)),
        );
        hs = _mm256_add_epi64(
            hs,
            _mm256_add_epi64(_mm256_mul_epu32(x_hi, cs), _mm256_mul_epu32(y_hi, cs)),
        );
    }
    [reduce_fq4_ymm2(l0, h0), reduce_fq4_ymm2(l1, h1), reduce_fq4_ymm2(ls, hs)]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_pair_blocks_avx2<const NROWS: usize>(
    rows: [&[u8]; 3],
    w0: &[Fq4],
    w2: &[Fq4],
    span: usize,
) -> [Fq4; 4] {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = pair_blocks_shape::<NROWS>(&rows, w0.len(), w2.len(), span);
    let ps = 2 * span;
    let r0 = rows[0].as_ptr();
    let r1 = rows[1].as_ptr();
    let r2 = rows[2].as_ptr();
    let val = |j: usize| -> i64 {
        match NROWS {
            1 => *r0.add(j) as i64,
            2 => *r0.add(j) as i64 + *r1.add(j) as i64,
            3 => *r0.add(j) as i64 + *r1.add(j) as i64 + *r2.add(j) as i64,
            _ => unreachable!(),
        }
    };
    let p0 = w0.as_ptr() as *const __m128i;
    let p2 = w2.as_ptr() as *const __m128i;
    let z = _mm256_setzero_si256();
    let (mut s0l, mut s0h) = (z, z);
    let (mut s1l, mut s1h) = (z, z);
    let (mut sal, mut sah) = (z, z);
    let (mut sbl, mut sbh) = (z, z);
    let span2 = span * span;
    for k in 0..n {
        let base = k * ps * span;
        let jbase = k * ps;
        for i in 0..span {
            let vx = _mm256_set1_epi64x(val(jbase + i));
            let vy = _mm256_set1_epi64x(val(jbase + span + i));
            let al = _mm256_cvtepu32_epi64(_mm_loadu_si128(p0.add(2 * (base + i))));
            let ah = _mm256_cvtepu32_epi64(_mm_loadu_si128(p0.add(2 * (base + i) + 1)));
            s0l = _mm256_add_epi64(s0l, _mm256_mul_epu32(al, vx));
            s0h = _mm256_add_epi64(s0h, _mm256_mul_epu32(ah, vx));
            let bl = _mm256_cvtepu32_epi64(_mm_loadu_si128(p0.add(2 * (base + span2 + i))));
            let bh = _mm256_cvtepu32_epi64(_mm_loadu_si128(p0.add(2 * (base + span2 + i) + 1)));
            s1l = _mm256_add_epi64(s1l, _mm256_mul_epu32(bl, vy));
            s1h = _mm256_add_epi64(s1h, _mm256_mul_epu32(bh, vy));
            let cl = _mm256_cvtepu32_epi64(_mm_loadu_si128(p2.add(2 * (base + i))));
            let ch = _mm256_cvtepu32_epi64(_mm_loadu_si128(p2.add(2 * (base + i) + 1)));
            sal = _mm256_add_epi64(sal, _mm256_mul_epu32(cl, vy));
            sah = _mm256_add_epi64(sah, _mm256_mul_epu32(ch, vy));
            sbl = _mm256_add_epi64(sbl, _mm256_mul_epu32(cl, vx));
            sbh = _mm256_add_epi64(sbh, _mm256_mul_epu32(ch, vx));
        }
    }
    [
        reduce_fq4_ymm2(s0l, s0h),
        reduce_fq4_ymm2(s1l, s1h),
        reduce_fq4_ymm2(sal, sah),
        reduce_fq4_ymm2(sbl, sbh),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u32_20bit_avx2(eq: &[Fq4], vals: &[u32]) -> Fq4 {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = eq.len().min(vals.len());
    if n > (1 << 11) {
        let mid = n / 2;
        return fq4_dot_u32_20bit_avx2(&eq[..mid], &vals[..mid])
            .add(fq4_dot_u32_20bit_avx2(&eq[mid..n], &vals[mid..n]));
    }
    let ep = eq.as_ptr() as *const __m128i;
    let vp = vals.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1) = (z, z, z, z);
    let mut s = 0usize;
    while s + 2 <= n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let b_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 2)));
        let b_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 3)));
        let c0 = _mm256_set1_epi64x(*vp.add(s) as i64);
        let c1 = _mm256_set1_epi64x(*vp.add(s + 1) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(b_lo, c1));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(b_hi, c1));
        s += 2;
    }
    if s < n {
        let a_lo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let a_hi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let c0 = _mm256_set1_epi64x(*vp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(a_lo, c0));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(a_hi, c0));
    }
    reduce_fq4_ymm2(_mm256_add_epi64(l0, l1), _mm256_add_epi64(h0, h1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fq4_dot_u32x3_20bit_avx2(eq: &[Fq4], a: &[u32], b: &[u32], c: &[u32]) -> [Fq4; 3] {
    use core::arch::x86_64::*;
    const { assert!(core::mem::size_of::<Fq4>() == 32) };
    let n = eq.len().min(a.len()).min(b.len()).min(c.len());
    if n > (1 << 11) {
        let mid = n / 2;
        let x = fq4_dot_u32x3_20bit_avx2(&eq[..mid], &a[..mid], &b[..mid], &c[..mid]);
        let y = fq4_dot_u32x3_20bit_avx2(&eq[mid..n], &a[mid..n], &b[mid..n], &c[mid..n]);
        return [x[0].add(y[0]), x[1].add(y[1]), x[2].add(y[2])];
    }
    let ep = eq.as_ptr() as *const __m128i;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_ptr();
    let z = _mm256_setzero_si256();
    let (mut l0, mut h0, mut l1, mut h1, mut l2, mut h2) = (z, z, z, z, z, z);
    for s in 0..n {
        let vlo = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s)));
        let vhi = _mm256_cvtepu32_epi64(_mm_loadu_si128(ep.add(2 * s + 1)));
        let ca = _mm256_set1_epi64x(*ap.add(s) as i64);
        let cb = _mm256_set1_epi64x(*bp.add(s) as i64);
        let cc = _mm256_set1_epi64x(*cp.add(s) as i64);
        l0 = _mm256_add_epi64(l0, _mm256_mul_epu32(vlo, ca));
        h0 = _mm256_add_epi64(h0, _mm256_mul_epu32(vhi, ca));
        l1 = _mm256_add_epi64(l1, _mm256_mul_epu32(vlo, cb));
        h1 = _mm256_add_epi64(h1, _mm256_mul_epu32(vhi, cb));
        l2 = _mm256_add_epi64(l2, _mm256_mul_epu32(vlo, cc));
        h2 = _mm256_add_epi64(h2, _mm256_mul_epu32(vhi, cc));
    }
    [reduce_fq4_ymm2(l0, h0), reduce_fq4_ymm2(l1, h1), reduce_fq4_ymm2(l2, h2)]
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u32_20bit_x86(eq: &[Fq4], vals: &[u32]) -> Fq4 {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u32_20bit_ifma(eq, vals) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u32_20bit_avx512(eq, vals) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u32_20bit_avx2(eq, vals) };
        }
    }
    let mut acc = Fq4Acc::ZERO;
    for (&e, &v) in eq.iter().zip(vals.iter()) {
        acc.mac_small(e, v as u64);
    }
    acc.reduce()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u32x3_20bit_x86(eq: &[Fq4], a: &[u32], b: &[u32], c: &[u32]) -> [Fq4; 3] {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u32x3_20bit_ifma(eq, a, b, c) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u32x3_20bit_avx512(eq, a, b, c) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u32x3_20bit_avx2(eq, a, b, c) };
        }
    }
    [
        fq4_dot_u32_20bit_x86(eq, a),
        fq4_dot_u32_20bit_x86(eq, b),
        fq4_dot_u32_20bit_x86(eq, c),
    ]
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u8_x86(eq: &[Fq4], bytes: &[u8]) -> Fq4 {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u8_ifma(eq, bytes) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u8_avx512(eq, bytes) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u8_avx2(eq, bytes) };
        }
    }
    let mut acc = Fq4Acc::ZERO;
    for (&e, &b) in eq.iter().zip(bytes.iter()) {
        acc.mac_u8(e, b);
    }
    acc.reduce()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u16_x86(eq: &[Fq4], vals: &[u16]) -> Fq4 {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u16_ifma(eq, vals) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u16_avx512(eq, vals) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u16_avx2(eq, vals) };
        }
    }
    let mut acc = Fq4Acc::ZERO;
    for (&e, &v) in eq.iter().zip(vals.iter()) {
        acc.mac_small(e, v as u64);
    }
    acc.reduce()
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u16x3_x86(eq: &[Fq4], a: &[u16], b: &[u16], c: &[u16]) -> [Fq4; 3] {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u16x3_ifma(eq, a, b, c) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u16x3_avx512(eq, a, b, c) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u16x3_avx2(eq, a, b, c) };
        }
    }
    [fq4_dot_u16_x86(eq, a), fq4_dot_u16_x86(eq, b), fq4_dot_u16_x86(eq, c)]
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_u8_pairs_x86(eq: &[Fq4], bytes: &[u8]) -> [Fq4; 3] {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_u8_pairs_ifma(eq, bytes) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_u8_pairs_avx512(eq, bytes) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_u8_pairs_avx2(eq, bytes) };
        }
    }
    let (mut a0, mut a1, mut a_s) = (Fq4Acc::ZERO, Fq4Acc::ZERO, Fq4Acc::ZERO);
    for (e, b) in eq.as_chunks::<2>().0.iter().zip(bytes.as_chunks::<2>().0) {
        a0.mac_u8(e[0], b[0]);
        a1.mac_u8(e[1], b[1]);
        a_s.mac_pair_sum_u8(e[0], e[1], b[0], b[1]);
    }
    [a0.reduce(), a1.reduce(), a_s.reduce()]
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fq4_dot_pair_blocks_x86<const NROWS: usize>(
    rows: [&[u8]; 3],
    w0: &[Fq4],
    w2: &[Fq4],
    span: usize,
) -> [Fq4; 4] {
    if fq4_dot_simd_enabled() {
        if crate::simd::ifma_allowed() {
            // SAFETY: `ifma_allowed()` verified AVX-512F + AVX-512IFMA and policy gate.
            return unsafe { fq4_dot_pair_blocks_ifma::<NROWS>(rows, w0, w2, span) };
        }
        if crate::simd::avx512_allowed() {
            // SAFETY: `avx512_allowed()` verified AVX-512F and policy gate.
            return unsafe { fq4_dot_pair_blocks_avx512::<NROWS>(rows, w0, w2, span) };
        }
        if crate::simd::avx2_allowed() {
            // SAFETY: `avx2_allowed()` verified AVX2.
            return unsafe { fq4_dot_pair_blocks_avx2::<NROWS>(rows, w0, w2, span) };
        }
    }
    dot_pair_blocks_generic::<Fq4, NROWS>(rows, w0, w2, span)
}

impl ExtField for Fq2 {
    const DEGREE: usize = 2;
    const BYTE_LEN: usize = 16;
    const ZERO: Self = Fq2::ZERO;
    const ONE: Self = Fq2::ONE;

    type Acc = Fq2Acc;
    type ProdAcc = EagerProdAcc<Fq2>;
    type SchoolProdAcc = EagerProdAcc<Fq2>;

    #[inline(always)]
    fn from_base(x: F) -> Self {
        Fq2::from_base(x)
    }
    #[inline(always)]
    fn from_u64(x: u64) -> Self {
        Fq2::from_u64(x)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        Fq2::is_zero(self)
    }
    #[inline(always)]
    fn is_canonical(self) -> bool {
        Fq2::is_canonical(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Fq2::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Fq2::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Fq2::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Fq2::mul(self, o)
    }
    #[inline(always)]
    fn mul_f(self, s: F) -> Self {
        Fq2::mul_f(self, s)
    }
    #[inline(always)]
    fn square(self) -> Self {
        Fq2::square(self)
    }
    #[inline(always)]
    fn inv(self) -> Self {
        Fq2::inv(self)
    }
    #[inline(always)]
    fn absorb_into(&self, xof: &mut Shake256) {
        xof.absorb(&self.to_bytes());
    }
    #[inline]
    fn sample_uniform(xof: &mut Shake256) -> Self {
        Fq2::sample_uniform(xof)
    }
}

impl ExtField for Fq4 {
    const DEGREE: usize = 4;
    const BYTE_LEN: usize = 32;
    const ZERO: Self = Fq4::ZERO;
    const ONE: Self = Fq4::ONE;

    type Acc = Fq4Acc;
    #[cfg(all(target_arch = "aarch64", stele_slow_mul64))]
    type ProdAcc = Fq4KaraProdAcc;
    #[cfg(all(target_arch = "aarch64", not(stele_slow_mul64)))]
    type ProdAcc = Fq4ProdAcc;
    #[cfg(not(target_arch = "aarch64"))]
    type ProdAcc = Fq4KaraProdAcc;
    type SchoolProdAcc = Fq4ProdAcc;

    #[inline(always)]
    fn from_base(x: F) -> Self {
        Fq4::from_base(x)
    }
    #[inline(always)]
    fn from_u64(x: u64) -> Self {
        Fq4::from_u64(x)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        Fq4::is_zero(self)
    }
    #[inline(always)]
    fn is_canonical(self) -> bool {
        Fq4::is_canonical(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Fq4::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Fq4::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Fq4::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Fq4::mul(self, o)
    }
    #[inline(always)]
    fn mul_f(self, s: F) -> Self {
        Fq4::mul_f(self, s)
    }
    #[inline(always)]
    fn square(self) -> Self {
        Fq4::square(self)
    }
    #[inline(always)]
    fn inv(self) -> Self {
        Fq4::inv(self)
    }
    #[inline(always)]
    fn absorb_into(&self, xof: &mut Shake256) {
        xof.absorb(&self.to_bytes());
    }
    #[inline]
    fn sample_uniform(xof: &mut Shake256) -> Self {
        Fq4::sample_uniform(xof)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u8(eq: &[Self], bytes: &[u8]) -> Self {
        fq4_dot_u8_neon(eq, bytes)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u8_pairs(eq: &[Self], bytes: &[u8]) -> [Self; 3] {
        fq4_dot_u8_pairs_neon(eq, bytes)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u8_pair_blocks(bytes: &[u8], w0: &[Self], w2: &[Self], span: usize) -> [Self; 4] {
        fq4_dot_pair_blocks_neon::<1>([bytes, &[], &[]], w0, w2, span)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u8x2_pair_blocks(
        rows: [&[u8]; 2],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        fq4_dot_pair_blocks_neon::<2>([rows[0], rows[1], &[]], w0, w2, span)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u8x3_pair_blocks(
        rows: [&[u8]; 3],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        fq4_dot_pair_blocks_neon::<3>(rows, w0, w2, span)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot_u16(eq: &[Self], vals: &[u16]) -> Self {
        fq4_dot_u16_neon(eq, vals)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u8(eq: &[Self], bytes: &[u8]) -> Self {
        fq4_dot_u8_x86(eq, bytes)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u8_pairs(eq: &[Self], bytes: &[u8]) -> [Self; 3] {
        fq4_dot_u8_pairs_x86(eq, bytes)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u8_pair_blocks(bytes: &[u8], w0: &[Self], w2: &[Self], span: usize) -> [Self; 4] {
        fq4_dot_pair_blocks_x86::<1>([bytes, &[], &[]], w0, w2, span)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u8x2_pair_blocks(
        rows: [&[u8]; 2],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        fq4_dot_pair_blocks_x86::<2>([rows[0], rows[1], &[]], w0, w2, span)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u8x3_pair_blocks(
        rows: [&[u8]; 3],
        w0: &[Self],
        w2: &[Self],
        span: usize,
    ) -> [Self; 4] {
        fq4_dot_pair_blocks_x86::<3>(rows, w0, w2, span)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u16(eq: &[Self], vals: &[u16]) -> Self {
        fq4_dot_u16_x86(eq, vals)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u16x3(eq: &[Self], a: &[u16], b: &[u16], c: &[u16]) -> [Self; 3] {
        fq4_dot_u16x3_x86(eq, a, b, c)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u32_20bit(eq: &[Self], vals: &[u32]) -> Self {
        fq4_dot_u32_20bit_x86(eq, vals)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_u32x3_20bit(eq: &[Self], a: &[u32], b: &[u32], c: &[u32]) -> [Self; 3] {
        fq4_dot_u32x3_20bit_x86(eq, a, b, c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schoolbook_mul(a: Fq2, b: Fq2) -> Fq2 {
        let c0 = a.c0.mul(b.c0).add(a.c1.mul(b.c1).mul(F(ETA)));
        let c1 = a.c0.mul(b.c1).add(a.c1.mul(b.c0));
        Fq2 { c0, c1 }
    }

    /// The lazy-reduction product and square equal the Karatsuba versions on random and extreme
    /// (`P - 1`, `0`, `1`, `2^32`) coordinates.
    #[test]
    fn fq4_lazy_mul_and_square_match_karatsuba() {
        let mut xof = Shake256::new();
        xof.absorb(b"fq4-lazy-mul-test");
        let edge = [0u64, 1, 2, 3, P - 1, P - 2, (P - 1) / 2, 1 << 32, (1 << 32) - 1];
        let mut vals: Vec<Fq4> = (0..2000).map(|_| Fq4::sample_uniform(&mut xof)).collect();
        for &x in &edge {
            for &y in &edge {
                vals.push(Fq4::from_base_coeffs(F(x), F(y), F(x), F(y)));
                vals.push(Fq4::from_base_coeffs(F(y), F(x), F(P - 1), F(x)));
            }
        }
        for (i, &a) in vals.iter().enumerate() {
            let b = vals[(i * 7 + 3) % vals.len()];
            let (ac, bc) = (a, b);
            assert_eq!(a.mul_lazy(b), ac.mul_karatsuba(bc), "mul {a:?} {b:?}");
            assert_eq!(a.square_lazy(), ac.square_karatsuba(), "square {a:?}");
            assert_eq!(a.mul(b), ac.mul_karatsuba(bc));
            assert_eq!(a.square(), ac.square_karatsuba());
            assert!(a.mul_lazy(b).is_canonical() && a.square_lazy().is_canonical());
        }
    }

    /// The product accumulator of `F_{q^4}` equals multiply-and-add in the field for random and
    /// extreme terms and for long sums (carry counting).
    #[test]
    fn fq4_prod_acc_matches_eager_sum() {
        let mut xof = Shake256::new();
        xof.absorb(b"fq4-prod-acc-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        for n in [0usize, 1, 2, 7, 5000] {
            let mut acc = <Fq4 as ExtField>::ProdAcc::default();
            let mut want = Fq4::ZERO;
            for i in 0..n {
                let (a, b) = match i % 7 {
                    0 => (top, top),
                    1 => (top, Fq4::sample_uniform(&mut xof)),
                    2 => (Fq4::ZERO, top),
                    _ => (Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)),
                };
                acc.mac(a, b);
                want = want.add(a.mul_karatsuba(b));
            }
            assert_eq!(acc.reduce(), want, "n={n}");
        }
        // Both lazy accumulators, whichever is the default.
        for n in [0usize, 1, 2, 7, 5000] {
            let mut school = Fq4ProdAcc::default();
            let mut kara = Fq4KaraProdAcc::default();
            let mut want = Fq4::ZERO;
            for i in 0..n {
                let (a, b) = match i % 7 {
                    0 => (top, top),
                    1 => (top, Fq4::sample_uniform(&mut xof)),
                    2 => (Fq4::ZERO, top),
                    3 => (Fq4::from_base_coeffs(F(P - 1), F(0), F(P - 1), F(1)), top),
                    _ => (Fq4::sample_uniform(&mut xof), Fq4::sample_uniform(&mut xof)),
                };
                school.mac(a, b);
                kara.mac(a, b);
                want = want.add(a.mul_karatsuba(b));
                assert_eq!(a.mul_kara_lazy(b), a.mul_karatsuba(b));
                assert_eq!(b.mul_kara_lazy(a), a.mul_karatsuba(b));
            }
            assert_eq!(school.reduce(), want, "schoolbook n={n}");
            assert_eq!(kara.reduce(), want, "karatsuba n={n}");
        }
        let mut acc = <Fq4 as ExtField>::ProdAcc::default();
        for _ in 0..70_000 {
            acc.mac(top, top);
        }
        let mut want = Fq4::ZERO;
        let sq = top.mul_karatsuba(top);
        for _ in 0..70_000 {
            want = want.add(sq);
        }
        assert_eq!(acc.reduce(), want);
    }

    /// The pair-block dot products (NEON on AArch64) equal a direct evaluation of their
    /// definition for every span and run length, one and three byte rows, and extreme operands
    /// (all coordinates `P - 1`, all bytes 255).
    #[test]
    fn fq4_dot_pair_blocks_match_definition() {
        let mut xof = Shake256::new();
        xof.absorb(b"fq4-dot-pair-blocks-test");
        let table = |len: usize, xof: &mut Shake256| -> Vec<Fq4> {
            (0..len)
                .map(|i| {
                    if i % 11 == 0 {
                        Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1))
                    } else {
                        Fq4::sample_uniform(xof)
                    }
                })
                .collect()
        };
        for span in [1usize, 2, 4, 8, 16] {
            let ps = 2 * span;
            for n in [1usize, 2, 3, 7] {
                let len = n * ps;
                let w0 = table(((n - 1) * ps + span) * span + span + 3, &mut xof);
                let w2 = table((n - 1) * ps * span + span + 3, &mut xof);
                let rows: [Vec<u8>; 3] = core::array::from_fn(|r| {
                    (0..len)
                        .map(|i| if (i + r) % 4 == 0 { 255 } else { ((i * 29 + r * 101) % 256) as u8 })
                        .collect()
                });
                for nrows in [1usize, 2, 3] {
                    let val = |j: usize| -> u64 {
                        match nrows {
                            1 => rows[0][j] as u64,
                            2 => rows[0][j] as u64 + rows[1][j] as u64,
                            3 => rows[0][j] as u64 + rows[1][j] as u64 + rows[2][j] as u64,
                            _ => unreachable!(),
                        }
                    };
                    let mut want = [Fq4::ZERO; 4];
                    for k in 0..n {
                        let base = k * ps * span;
                        for i in 0..span {
                            let x = Fq4::from_u64(val(k * ps + i));
                            let y = Fq4::from_u64(val(k * ps + span + i));
                            want[0] = want[0].add(w0[base + i].mul(x));
                            want[1] = want[1].add(w0[base + span * span + i].mul(y));
                            want[2] = want[2].add(w2[base + i].mul(y));
                            want[3] = want[3].add(w2[base + i].mul(x));
                        }
                    }
                    let got = match nrows {
                        1 => <Fq4 as ExtField>::dot_u8_pair_blocks(&rows[0], &w0, &w2, span),
                        2 => <Fq4 as ExtField>::dot_u8x2_pair_blocks(
                            [&rows[0], &rows[1]],
                            &w0,
                            &w2,
                            span,
                        ),
                        3 => <Fq4 as ExtField>::dot_u8x3_pair_blocks(
                            [&rows[0], &rows[1], &rows[2]],
                            &w0,
                            &w2,
                            span,
                        ),
                        _ => unreachable!(),
                    };
                    assert_eq!(got, want, "span={span} n={n} nrows={nrows}");
                    let empty: &[u8] = &[];
                    let generic = match nrows {
                        1 => dot_pair_blocks_generic::<Fq4, 1>(
                            [&rows[0], empty, empty],
                            &w0,
                            &w2,
                            span,
                        ),
                        2 => dot_pair_blocks_generic::<Fq4, 2>(
                            [&rows[0], &rows[1], empty],
                            &w0,
                            &w2,
                            span,
                        ),
                        3 => dot_pair_blocks_generic::<Fq4, 3>(
                            [&rows[0], &rows[1], &rows[2]],
                            &w0,
                            &w2,
                            span,
                        ),
                        _ => unreachable!(),
                    };
                    assert_eq!(generic, want, "generic span={span} n={n} nrows={nrows}");
                    #[cfg(target_arch = "x86_64")]
                    {
                        let r3 = match nrows {
                            1 => [&rows[0][..], empty, empty],
                            2 => [&rows[0][..], &rows[1][..], empty],
                            3 => [&rows[0][..], &rows[1][..], &rows[2][..]],
                            _ => unreachable!(),
                        };
                        if crate::simd::ifma_allowed() {
                            let res = match nrows {
                                1 => unsafe { fq4_dot_pair_blocks_ifma::<1>(r3, &w0, &w2, span) },
                                2 => unsafe { fq4_dot_pair_blocks_ifma::<2>(r3, &w0, &w2, span) },
                                3 => unsafe { fq4_dot_pair_blocks_ifma::<3>(r3, &w0, &w2, span) },
                                _ => unreachable!(),
                            };
                            assert_eq!(res, want, "ifma span={span} n={n} nrows={nrows}");
                        }
                        if crate::simd::avx512_allowed() {
                            let res = match nrows {
                                1 => unsafe { fq4_dot_pair_blocks_avx512::<1>(r3, &w0, &w2, span) },
                                2 => unsafe { fq4_dot_pair_blocks_avx512::<2>(r3, &w0, &w2, span) },
                                3 => unsafe { fq4_dot_pair_blocks_avx512::<3>(r3, &w0, &w2, span) },
                                _ => unreachable!(),
                            };
                            assert_eq!(res, want, "avx512 span={span} n={n} nrows={nrows}");
                        }
                        if crate::simd::avx2_allowed() {
                            let res = match nrows {
                                1 => unsafe { fq4_dot_pair_blocks_avx2::<1>(r3, &w0, &w2, span) },
                                2 => unsafe { fq4_dot_pair_blocks_avx2::<2>(r3, &w0, &w2, span) },
                                3 => unsafe { fq4_dot_pair_blocks_avx2::<3>(r3, &w0, &w2, span) },
                                _ => unreachable!(),
                            };
                            assert_eq!(res, want, "avx2 span={span} n={n} nrows={nrows}");
                        }
                    }
                }
            }
        }
    }

    /// The tone pair-block kernels (every x86 form the host supports, including the AVX2 forms)
    /// equal scalar accumulator sums on random and extreme (`P - 1`, byte 255) operands.
    #[test]
    fn fq4_tone_pair_kernels_match_scalar() {
        let mut xof = Shake256::new();
        xof.absorb(b"fq4-tone-pair-kernels-test");
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let elems: Vec<Fq4> =
            (0..1024).map(|i| if i % 13 == 0 { top } else { Fq4::sample_uniform(&mut xof) }).collect();
        let bytes_a: Vec<u8> = (0..1024u32).map(|i| if i % 7 == 0 { 255 } else { (i * 37 % 256) as u8 }).collect();
        let bytes_b: Vec<u8> = (0..1024u32).map(|i| if i % 5 == 0 { 255 } else { (i * 91 + 3) as u8 }).collect();
        for span in [2usize, 4] {
            for n_pairs in [0usize, 1, 3, 17, 1024 / (2 * span)] {
                let mut want = [[Fq4::ZERO; 8]; 3];
                for u in 0..span {
                    let mut acc = [Fq4Acc::ZERO; 3];
                    for p in 0..n_pairs {
                        let base = 2 * span * p;
                        let (g0, g1) = (bytes_b[base + u] as u64, bytes_b[base + span + u] as u64);
                        for t in 0..span {
                            let (i0, i1) = (base + t, base + span + t);
                            let (m0, m1) = (bytes_a[i0] as u64, bytes_a[i1] as u64);
                            acc[0].mac_small(elems[i0], m0 * g0);
                            acc[1].mac_small(elems[i1], m1 * g1);
                            acc[2].mac_small(elems[i0], m0 * g1);
                            acc[2].mac_small(elems[i1], m1 * g0);
                        }
                    }
                    for c in 0..3 {
                        want[c][u] = acc[c].reduce();
                    }
                }
                if let Some(got) = fq4_tone_pair_sums(&elems, &bytes_a, &bytes_b, span, n_pairs) {
                    assert_eq!(got, want, "dispatch span={span} n={n_pairs}");
                }
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_allowed() {
                    let got = match span {
                        2 => unsafe { fq4_tone_pair_sums_avx2::<2>(&elems, &bytes_a, &bytes_b, n_pairs) },
                        _ => unsafe { fq4_tone_pair_sums_avx2::<4>(&elems, &bytes_a, &bytes_b, n_pairs) },
                    };
                    assert_eq!(got, want, "avx2 span={span} n={n_pairs}");
                }
            }
        }
        for span in [8usize, 16] {
            for n in [0usize, 1, 5, 1024 / (2 * span)] {
                let (f0, f1) = (&elems[..n], &elems[512..512 + n]);
                let mut want = vec![[Fq4::ZERO; 3]; span];
                for (u, w) in want.iter_mut().enumerate() {
                    let mut acc = [Fq4Acc::ZERO; 3];
                    for i in 0..n {
                        let (v0, v1) = (bytes_b[2 * span * i + u], bytes_b[2 * span * i + span + u]);
                        acc[0].mac_u8(f0[i], v0);
                        acc[1].mac_u8(f1[i], v1);
                        acc[2].mac_u8(f0[i], v1);
                        acc[2].mac_u8(f1[i], v0);
                    }
                    *w = [acc[0].reduce(), acc[1].reduce(), acc[2].reduce()];
                }
                let mut got = vec![[Fq4::ZERO; 3]; span];
                if fq4_bytew_pair_sums(f0, f1, &bytes_b, span, &mut got) {
                    assert_eq!(got, want, "dispatch span={span} n={n}");
                }
                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_allowed() {
                    let mut got = vec![[Fq4::ZERO; 3]; span];
                    unsafe { fq4_bytew_pair_sums_avx2(f0, f1, &bytes_b, span, &mut got) };
                    assert_eq!(got, want, "avx2 span={span} n={n}");
                }
            }
        }
    }

    /// `ExtField::dot_u8` (NEON on AArch64) equals the generic accumulator for all lengths
    /// around the 2-way unroll and for extreme operands.
    #[test]
    fn fq4_dot_u8_matches_accumulator() {
        let mut xof = Shake256::new();
        xof.absorb(b"fq4-dot-u8-test");
        let eq: Vec<Fq4> = (0..300)
            .map(|i| {
                if i % 17 == 0 {
                    Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1))
                } else {
                    Fq4::sample_uniform(&mut xof)
                }
            })
            .collect();
        let bytes: Vec<u8> = (0..300u32).map(|i| if i % 5 == 0 { 255 } else { (i * 37 % 256) as u8 }).collect();
        for n in [0usize, 1, 2, 3, 63, 64, 65, 299, 300] {
            let mut acc = Fq4Acc::ZERO;
            for s in 0..n {
                acc.mac_u8(eq[s], bytes[s]);
            }
            assert_eq!(<Fq4 as ExtField>::dot_u8(&eq[..n], &bytes[..n]), acc.reduce(), "n={n}");
        }
        for n in [0usize, 2, 4, 64, 298] {
            let (mut a0, mut a1, mut a_s) = (Fq4Acc::ZERO, Fq4Acc::ZERO, Fq4Acc::ZERO);
            for i in 0..n / 2 {
                a0.mac_u8(eq[2 * i], bytes[2 * i]);
                a1.mac_u8(eq[2 * i + 1], bytes[2 * i + 1]);
                a_s.mac_pair_sum_u8(eq[2 * i], eq[2 * i + 1], bytes[2 * i], bytes[2 * i + 1]);
            }
            assert_eq!(
                <Fq4 as ExtField>::dot_u8_pairs(&eq[..n], &bytes[..n]),
                [a0.reduce(), a1.reduce(), a_s.reduce()],
                "pairs n={n}"
            );
        }
        let vals: Vec<u16> = (0..300u32).map(|i| if i % 7 == 0 { 65535 } else { (i * 2654) as u16 }).collect();
        let vals_b: Vec<u16> = (0..300u32).map(|i| if i % 11 == 0 { 65535 } else { (i * 1997 + 13) as u16 }).collect();
        let vals_c: Vec<u16> = (0..300u32).map(|i| if i % 13 == 0 { 65535 } else { (i * 3133 + 7) as u16 }).collect();
        for n in [0usize, 1, 2, 3, 4, 31, 32, 300] {
            let (mut a0, mut a1, mut a2) = (Fq4Acc::ZERO, Fq4Acc::ZERO, Fq4Acc::ZERO);
            for s in 0..n {
                a0.mac_small(eq[s], vals[s] as u64);
                a1.mac_small(eq[s], vals_b[s] as u64);
                a2.mac_small(eq[s], vals_c[s] as u64);
            }
            let want = [a0.reduce(), a1.reduce(), a2.reduce()];
            assert_eq!(<Fq4 as ExtField>::dot_u16(&eq[..n], &vals[..n]), want[0], "u16 n={n}");
            assert_eq!(
                <Fq4 as ExtField>::dot_u16x3(&eq[..n], &vals[..n], &vals_b[..n], &vals_c[..n]),
                want,
                "u16x3 n={n}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if crate::simd::ifma_allowed() {
                    assert_eq!(unsafe { fq4_dot_u16_ifma(&eq[..n], &vals[..n]) }, want[0]);
                    assert_eq!(
                        unsafe { fq4_dot_u16x3_ifma(&eq[..n], &vals[..n], &vals_b[..n], &vals_c[..n]) },
                        want
                    );
                }
                if crate::simd::avx512_allowed() {
                    assert_eq!(unsafe { fq4_dot_u16_avx512(&eq[..n], &vals[..n]) }, want[0]);
                    assert_eq!(
                        unsafe { fq4_dot_u16x3_avx512(&eq[..n], &vals[..n], &vals_b[..n], &vals_c[..n]) },
                        want
                    );
                }
                if crate::simd::avx2_allowed() {
                    assert_eq!(unsafe { fq4_dot_u16_avx2(&eq[..n], &vals[..n]) }, want[0]);
                    assert_eq!(
                        unsafe { fq4_dot_u16x3_avx2(&eq[..n], &vals[..n], &vals_b[..n], &vals_c[..n]) },
                        want
                    );
                }
            }
        }
        // Exercise the u16 overflow-split path (> 2^15 terms of max u16 * (P - 1)).
        let n_big = (1usize << 15) + 17;
        let top = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        let big_eq = vec![top; n_big];
        let big_vals = vec![u16::MAX; n_big];
        let mut big_acc = Fq4Acc::ZERO;
        for s in 0..n_big {
            big_acc.mac_small(big_eq[s], big_vals[s] as u64);
        }
        let big_want = big_acc.reduce();
        assert_eq!(<Fq4 as ExtField>::dot_u16(&big_eq, &big_vals), big_want);
        assert_eq!(
            <Fq4 as ExtField>::dot_u16x3(&big_eq, &big_vals, &big_vals, &big_vals),
            [big_want, big_want, big_want]
        );
        // Exercise 20-bit u32 dot products including the overflow-split path (> 2^11 terms).
        let n_u32 = (1usize << 11) + 19;
        let u32_vals: Vec<u32> = (0..n_u32 as u32)
            .map(|i| if i % 5 == 0 { (1u32 << 20) - 1 } else { (i * 1999) & ((1u32 << 20) - 1) })
            .collect();
        let mut u32_acc = Fq4Acc::ZERO;
        for s in 0..n_u32 {
            u32_acc.mac_small(big_eq[s], u32_vals[s] as u64);
        }
        let u32_want = u32_acc.reduce();
        assert_eq!(<Fq4 as ExtField>::dot_u32_20bit(&big_eq[..n_u32], &u32_vals), u32_want);
        assert_eq!(
            <Fq4 as ExtField>::dot_u32x3_20bit(&big_eq[..n_u32], &u32_vals, &u32_vals, &u32_vals),
            [u32_want, u32_want, u32_want]
        );
        // Mismatched lengths use the shorter one.
        let mut acc = Fq4Acc::ZERO;
        for s in 0..10 {
            acc.mac_u8(eq[s], bytes[s]);
        }
        assert_eq!(<Fq4 as ExtField>::dot_u8(&eq[..10], &bytes[..20]), acc.reduce());
    }

    #[test]
    fn fq2_field_axioms_inverse_and_frobenius() {
        // Quadratic reciprocity preconditions, Euler's criterion, and u^2 = 3.
        assert_eq!(P % 4, 1);
        assert_eq!(P % 3, 2);
        assert_eq!(F(ETA).pow((P - 1) / 2), F(P - 1));
        assert_eq!(Fq2::U.square(), Fq2::from_u64(ETA));
        assert_eq!(Fq2::U.mul(Fq2::U), Fq2::from_u64(ETA));

        let mut xof = Shake256::new();
        xof.absorb(b"fq2-field-axioms-seed");
        for _ in 0..1_000 {
            let a = Fq2::sample_uniform(&mut xof);
            let b = Fq2::sample_uniform(&mut xof);
            let c = Fq2::sample_uniform(&mut xof);
            assert!(a.is_canonical() && b.is_canonical() && c.is_canonical());
            assert_eq!(a.add(b).add(c), a.add(b.add(c)));
            assert_eq!(a.add(b), b.add(a));
            assert_eq!(a.add(Fq2::ZERO), a);
            assert_eq!(a.add(a.neg()), Fq2::ZERO);
            assert_eq!(a.sub(b), a.add(b.neg()));
            assert_eq!(a.mul(b), schoolbook_mul(a, b));
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
            assert_eq!(a.mul(b), b.mul(a));
            assert_eq!(a.mul(Fq2::ONE), a);
            assert_eq!(a.mul(Fq2::ZERO), Fq2::ZERO);
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            assert_eq!(a.add(b).mul(c), a.mul(c).add(b.mul(c)));
            assert_eq!(a.square(), a.mul(a));
            assert_eq!(a.mul_f(b.c0), a.mul(Fq2::from_base(b.c0)));
            assert_eq!(a + b, a.add(b));
            assert_eq!(a - b, a.sub(b));
            assert_eq!(a * b, a.mul(b));
            assert_eq!(-a, a.neg());
            if !a.is_zero() {
                let inv = a.inv();
                assert_eq!(a.mul(inv), Fq2::ONE);
                assert_eq!(inv.inv(), a);
            }
        }

        let edges = [
            Fq2::ONE,
            Fq2::U,
            Fq2::new(F(P - 1), F::ZERO),
            Fq2::new(F::ZERO, F(P - 1)),
            Fq2::new(F::ONE, F::ONE),
            Fq2::new(F::ONE, F(P - 1)),
            Fq2::new(F(P - 1), F::ONE),
            Fq2::new(F(P - 1), F(P - 1)),
            Fq2::new(F(123_456_789), F::ZERO),
            Fq2::new(F::ZERO, F(987_654_321)),
        ];
        for &a in &edges {
            let inv = a.inv();
            assert_eq!(a.mul(inv), Fq2::ONE);
            assert_eq!(inv.mul(a), Fq2::ONE);
            assert_eq!(inv.inv(), a);
        }

        let group_order: u128 = (P as u128) * (P as u128) - 1;
        let mut samples = vec![
            Fq2::ZERO,
            Fq2::ONE,
            Fq2::U,
            Fq2::new(F(P - 1), F::ZERO),
            Fq2::new(F::ZERO, F(P - 1)),
            Fq2::new(F(42), F(17)),
        ];
        for _ in 0..32 {
            samples.push(Fq2::sample_uniform(&mut xof));
        }
        for i in 0..samples.len() {
            let a = samples[i];
            let b = samples[(i + 1) % samples.len()];
            assert_eq!(a.pow(P), a.conj());
            assert_eq!(a.pow(P), a.frobenius());
            assert_eq!(a.pow_u128(P as u128), a.frobenius());
            assert_eq!(a.add(b).frobenius(), a.frobenius().add(b.frobenius()));
            assert_eq!(a.mul(b).frobenius(), a.frobenius().mul(b.frobenius()));
            assert_eq!(a.frobenius().frobenius(), a);
            assert_eq!(a.mul(a.frobenius()), Fq2::from_base(a.norm()));
            let base = Fq2::from_base(a.c0);
            assert_eq!(base.pow(P), base);
            assert_eq!(a.pow(0), Fq2::ONE);
            assert_eq!(a.pow(1), a);
            assert_eq!(a.pow(2), a.square());
            assert_eq!(a.pow(3), a.square().mul(a));
            assert_eq!(a.pow(5), a.square().square().mul(a));
            if !a.is_zero() {
                assert_eq!(a.pow_u128(group_order), Fq2::ONE);
            }
        }
    }

    #[test]
    #[should_panic(expected = "inverse of zero in Fq2")]
    fn fq2_inv_zero_panics() {
        let _ = Fq2::ZERO.inv();
    }

    #[test]
    fn fq2_canonical_bytes_sampling_and_acc() {
        assert_eq!(F::from_canonical(0), Some(F::ZERO));
        assert_eq!(F::from_canonical(P - 1), Some(F(P - 1)));
        assert_eq!(F::from_canonical(P), None);
        assert_eq!(F::from_canonical(P + 1), None);
        assert_eq!(F::from_canonical(u64::MAX), None);

        let mut xof1 = Shake256::new();
        xof1.absorb(b"fq2-bytes-seed");
        let mut xof2 = Shake256::new();
        xof2.absorb(b"fq2-bytes-seed");
        let mut xof3 = Shake256::new();
        xof3.absorb(b"fq2-bytes-other");
        for _ in 0..256 {
            let a = Fq2::sample_uniform(&mut xof1);
            let b = Fq2::sample_uniform(&mut xof2);
            let c = Fq2::sample_uniform(&mut xof3);
            assert_eq!(a, b);
            assert_ne!(a, c);
            assert_eq!(Fq2::from_bytes_canonical(&a.to_bytes()), Some(a));
        }
        for bad in [P, P + 1, u64::MAX] {
            let mut b0 = [0u8; 16];
            b0[0..8].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(Fq2::from_bytes_canonical(&b0), None);
            let mut b1 = [0u8; 16];
            b1[8..16].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(Fq2::from_bytes_canonical(&b1), None);
            let mut b_both = [0u8; 16];
            b_both[0..8].copy_from_slice(&bad.to_le_bytes());
            b_both[8..16].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(Fq2::from_bytes_canonical(&b_both), None);
        }

        let (mut acc_u8, mut ref_u8) = (Fq2Acc::ZERO, Fq2::ZERO);
        let (mut acc_pair, mut ref_pair) = (Fq2Acc::ZERO, Fq2::ZERO);
        let (mut acc_small, mut ref_small) = (Fq2Acc::ZERO, Fq2::ZERO);
        let max_fq2 = Fq2::new(F(P - 1), F(P - 1));
        for _ in 0..256 {
            acc_u8.mac_u8(max_fq2, 255);
            ref_u8 = ref_u8.add(max_fq2.mul_f(F(255)));
            acc_pair.mac_pair_sum_u8(max_fq2, max_fq2, 255, 255);
            ref_pair = ref_pair.add(max_fq2.add(max_fq2).mul_f(F(510)));
            acc_small.mac_small(max_fq2, 65_535);
            ref_small = ref_small.add(max_fq2.mul_f(F(65_535)));
        }
        for i in 0..512usize {
            let a = Fq2::sample_uniform(&mut xof1);
            let b = Fq2::sample_uniform(&mut xof1);
            let s0 = (i * 73 + 19) as u8;
            let s1 = (i * 41 + 211) as u8;
            let sm = ((i * 997 + 13) & 0xFFFF) as u64;
            acc_u8.mac_u8(a, s0);
            ref_u8 = ref_u8.add(a.mul_f(F(s0 as u64)));
            acc_pair.mac_pair_sum_u8(a, b, s0, s1);
            ref_pair = ref_pair.add(a.add(b).mul_f(F((s0 as u64) + (s1 as u64))));
            acc_small.mac_small(a, sm);
            ref_small = ref_small.add(a.mul_f(F(sm)));
        }
        assert_eq!(acc_u8.reduce(), ref_u8);
        assert_eq!(acc_pair.reduce(), ref_pair);
        assert_eq!(acc_small.reduce(), ref_small);
    }

    fn schoolbook_mul_fq4(a: Fq4, b: Fq4) -> Fq4 {
        let c0 = a.c0.mul(b.c0).add(a.c1.mul(b.c1).mul_u());
        let c1 = a.c0.mul(b.c1).add(a.c1.mul(b.c0));
        Fq4 { c0, c1 }
    }

    #[test]
    fn fq4_field_axioms_inverse_and_frobenius() {
        // Non-residue check and defining tower relations: v^2 = u, v^4 = 3.
        let exp: u128 = ((P as u128) * (P as u128) - 1) / 2;
        assert_eq!(Fq2::U.pow_u128(exp), Fq2::ONE.neg());
        assert_eq!(Fq2::U.norm(), F(ETA).neg());
        assert_eq!(F(ETA).neg().pow((P - 1) / 2), F(P - 1));
        assert_eq!(Fq4::V.square(), Fq4::U);
        assert_eq!(Fq4::V.mul(Fq4::V), Fq4::U);
        assert_eq!(Fq4::V.pow(4), Fq4::from_u64(ETA));

        let mut xof = Shake256::new();
        xof.absorb(b"fq4-field-axioms-seed");
        for _ in 0..1_000 {
            let a = Fq4::sample_uniform(&mut xof);
            let b = Fq4::sample_uniform(&mut xof);
            let c = Fq4::sample_uniform(&mut xof);
            assert!(a.is_canonical() && b.is_canonical() && c.is_canonical());
            assert_eq!(a.add(b).add(c), a.add(b.add(c)));
            assert_eq!(a.add(b), b.add(a));
            assert_eq!(a.add(Fq4::ZERO), a);
            assert_eq!(a.add(a.neg()), Fq4::ZERO);
            assert_eq!(a.sub(b), a.add(b.neg()));
            assert_eq!(a.mul(b), schoolbook_mul_fq4(a, b));
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)));
            assert_eq!(a.mul(b), b.mul(a));
            assert_eq!(a.mul(Fq4::ONE), a);
            assert_eq!(a.mul(Fq4::ZERO), Fq4::ZERO);
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            assert_eq!(a.add(b).mul(c), a.mul(c).add(b.mul(c)));
            assert_eq!(a.square(), a.mul(a));
            assert_eq!(a.mul_f(b.c0.c0), a.mul(Fq4::from_base(b.c0.c0)));
            assert_eq!(a.mul_fq2(b.c0), a.mul(Fq4::from_fq2(b.c0)));
            assert_eq!(a + b, a.add(b));
            assert_eq!(a - b, a.sub(b));
            assert_eq!(a * b, a.mul(b));
            assert_eq!(-a, a.neg());
            assert_eq!(a.mul(b).norm_fq2(), a.norm_fq2().mul(b.norm_fq2()));
            assert_eq!(a.mul(a.conj_fq2()), Fq4::from_fq2(a.norm_fq2()));
            assert_eq!(a.norm_fq2().is_zero(), a.is_zero());
            if !a.is_zero() {
                let inv = a.inv();
                assert_eq!(a.mul(inv), Fq4::ONE);
                assert_eq!(inv.inv(), a);
            }
            if !a.is_zero() && !b.is_zero() {
                assert!(!a.mul(b).is_zero(), "F_{{q^4}} must have no zero divisors");
            }
        }

        let edges = [
            Fq4::ONE,
            Fq4::U,
            Fq4::V,
            Fq4::UV,
            Fq4::from_base_coeffs(F(P - 1), F::ZERO, F::ZERO, F::ZERO),
            Fq4::from_base_coeffs(F::ZERO, F(P - 1), F::ZERO, F::ZERO),
            Fq4::from_base_coeffs(F::ZERO, F::ZERO, F(P - 1), F::ZERO),
            Fq4::from_base_coeffs(F::ZERO, F::ZERO, F::ZERO, F(P - 1)),
            Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1)),
            Fq4::from_base_coeffs(F::ONE, F::ONE, F::ONE, F::ONE),
            Fq4::from_base_coeffs(F(12), F(34), F::ZERO, F::ZERO),
            Fq4::from_base_coeffs(F::ZERO, F::ZERO, F(56), F(78)),
        ];
        for &a in &edges {
            let inv = a.inv();
            assert_eq!(a.mul(inv), Fq4::ONE);
            assert_eq!(inv.mul(a), Fq4::ONE);
            assert_eq!(inv.inv(), a);
            assert!(!a.norm_fq2().is_zero());
        }

        // Frobenius constant and full group order a^(q^4 - 1) == 1.
        assert_eq!(F(ETA).pow((P - 1) / 4), FROB_V_COEFF);
        assert_eq!(FROB_V_COEFF.mul(FROB_V_COEFF), F(P - 1));
        let q2: u128 = (P as u128) * (P as u128);
        let q2_lo = q2 as u64 as u128;
        let q2_hi = q2 >> 64;
        let p0 = q2_lo * q2_lo;
        let p1 = q2_lo * q2_hi;
        let p2 = q2_hi * q2_hi;
        let l0 = p0 as u64;
        let mid = (p0 >> 64) + 2 * (p1 as u64 as u128);
        let l1 = mid as u64;
        let hi_mid = (mid >> 64) + 2 * (p1 >> 64) + (p2 as u64 as u128);
        let l2 = hi_mid as u64;
        let l3 = ((hi_mid >> 64) + (p2 >> 64)) as u64;
        assert!(l0 >= 1);
        let q4_minus_1 = [l0 - 1, l1, l2, l3];

        let mut samples = vec![Fq4::ZERO, Fq4::ONE, Fq4::U, Fq4::V, Fq4::UV];
        for _ in 0..24 {
            samples.push(Fq4::sample_uniform(&mut xof));
        }
        for i in 0..samples.len() {
            let a = samples[i];
            let b = samples[(i + 1) % samples.len()];
            assert_eq!(a.pow(P), a.frobenius());
            assert_eq!(a.pow_u128(q2), a.conj_fq2());
            assert_eq!(a.frobenius().frobenius(), a.conj_fq2());
            assert_eq!(a.frobenius_pow(0), a);
            assert_eq!(a.frobenius_pow(1), a.frobenius());
            assert_eq!(a.frobenius_pow(2), a.conj_fq2());
            assert_eq!(a.frobenius_pow(3), a.frobenius().conj_fq2());
            assert_eq!(a.frobenius_pow(4), a);
            assert_eq!(a.add(b).frobenius(), a.frobenius().add(b.frobenius()));
            assert_eq!(a.mul(b).frobenius(), a.frobenius().mul(b.frobenius()));
            assert_eq!(Fq4::from_base(a.c0.c0).frobenius(), Fq4::from_base(a.c0.c0));
            assert_eq!(Fq4::from_fq2(a.c0).conj_fq2(), Fq4::from_fq2(a.c0));
            assert_eq!(a.pow(0), Fq4::ONE);
            assert_eq!(a.pow(1), a);
            assert_eq!(a.pow(2), a.square());
            assert_eq!(a.pow(3), a.square().mul(a));
            if !a.is_zero() {
                assert_eq!(a.pow_limbs(&q4_minus_1), Fq4::ONE);
            }
        }
    }

    #[test]
    #[should_panic(expected = "inverse of zero in Fq4")]
    fn fq4_inv_zero_panics() {
        let _ = Fq4::ZERO.inv();
    }

    #[test]
    fn fq4_canonical_bytes_sampling_and_acc() {
        let mut xof1 = Shake256::new();
        xof1.absorb(b"fq4-bytes-seed");
        let mut xof2 = Shake256::new();
        xof2.absorb(b"fq4-bytes-seed");
        let mut xof3 = Shake256::new();
        xof3.absorb(b"fq4-bytes-other");

        for _ in 0..256 {
            let a = Fq4::sample_uniform(&mut xof1);
            let b = Fq4::sample_uniform(&mut xof2);
            let c = Fq4::sample_uniform(&mut xof3);
            assert_eq!(a, b);
            assert_ne!(a, c);
            let bytes = a.to_bytes();
            assert_eq!(Fq4::from_bytes_canonical(&bytes), Some(a));
            let c4 = a.to_base_coeffs();
            assert_eq!(Fq4::from_base_coeffs(c4[0], c4[1], c4[2], c4[3]), a);
        }

        for slot in 0..4 {
            for bad in [P, P + 1, u64::MAX] {
                let mut buf = [0u8; 32];
                buf[slot * 8..(slot + 1) * 8].copy_from_slice(&bad.to_le_bytes());
                assert_eq!(Fq4::from_bytes_canonical(&buf), None);
            }
        }

        let (mut acc_u8, mut ref_u8) = (Fq4Acc::ZERO, Fq4::ZERO);
        let (mut acc_pair, mut ref_pair) = (Fq4Acc::ZERO, Fq4::ZERO);
        let (mut acc_small, mut ref_small) = (Fq4Acc::ZERO, Fq4::ZERO);
        let max_fq4 = Fq4::from_base_coeffs(F(P - 1), F(P - 1), F(P - 1), F(P - 1));
        for _ in 0..256 {
            acc_u8.mac_u8(max_fq4, 255);
            ref_u8 = ref_u8.add(max_fq4.mul_f(F(255)));
            acc_pair.mac_pair_sum_u8(max_fq4, max_fq4, 255, 255);
            ref_pair = ref_pair.add(max_fq4.add(max_fq4).mul_f(F(510)));
            acc_small.mac_small(max_fq4, 65_535);
            ref_small = ref_small.add(max_fq4.mul_f(F(65_535)));
        }
        for i in 0..512usize {
            let a = Fq4::sample_uniform(&mut xof1);
            let b = Fq4::sample_uniform(&mut xof1);
            let s0 = (i * 53 + 7) as u8;
            let s1 = (i * 97 + 149) as u8;
            let sm = ((i * 613 + 29) & 0xFFFF) as u64;
            acc_u8.mac_u8(a, s0);
            ref_u8 = ref_u8.add(a.mul_f(F(s0 as u64)));
            acc_pair.mac_pair_sum_u8(a, b, s0, s1);
            ref_pair = ref_pair.add(a.add(b).mul_f(F((s0 as u64) + (s1 as u64))));
            acc_small.mac_small(a, sm);
            ref_small = ref_small.add(a.mul_f(F(sm)));
        }
        assert_eq!(acc_u8.reduce(), ref_u8);
        assert_eq!(acc_pair.reduce(), ref_pair);
        assert_eq!(acc_small.reduce(), ref_small);
    }

    #[test]
    fn mul_eta_matches_reference_and_boundaries() {
        const EPSILON: u64 = (1u64 << 32) + 31;
        let boundaries = [
            0u64,
            1,
            2,
            3,
            EPSILON - 1,
            EPSILON,
            EPSILON + 1,
            P / 3 - 1,
            P / 3,
            P / 3 + 1,
            (2 * (P as u128) / 3) as u64 - 1,
            (2 * (P as u128) / 3) as u64,
            (2 * (P as u128) / 3) as u64 + 1,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            P - EPSILON - 1,
            P - EPSILON,
            P - EPSILON + 1,
            P - 3,
            P - 2,
            P - 1,
        ];
        for &raw in &boundaries {
            let x = F(raw);
            let expected = F((((raw as u128) * (ETA as u128)) % (P as u128)) as u64);
            assert_eq!(x.mul_eta(), expected, "mul_eta boundary mismatch for raw={raw}");
            assert_eq!(x.mul_eta(), x.add(x).add(x), "mul_eta add-chain mismatch for raw={raw}");
            assert!(x.mul_eta().is_canonical());
        }

        let mut xof = Shake256::new();
        xof.absorb(b"mul-eta-random-check");
        for _ in 0..5_000 {
            let x = F::sample_uniform(&mut xof);
            let expected = F((((x.0 as u128) * (ETA as u128)) % (P as u128)) as u64);
            let got = x.mul_eta();
            assert_eq!(got, expected);
            assert!(got.is_canonical());
        }
    }
}
