//! Goldilocks base field F_p (p = 2^64 - 2^32 + 1), cubic extension
//! E = F_p[X] / (X^3 - 2), batch inversion, and multilinear / product-form helpers.
//!
//! Bit-for-bit aligned with `FlashProve/blocks/field/{gl64.h,field.h,mle.h}` and
//! `FlashProve/lean/OnBytes/Field/{Word.lean,Ext.lean}`.

use alloc::vec::Vec;

/// Goldilocks prime p = 2^64 - 2^32 + 1.
pub const P_W: u64 = 0xFFFF_FFFF_0000_0001;

/// e = 2^32 - 1 = 2^64 mod p (also low 32-bit mask).
pub const EPS_W: u64 = 0xFFFF_FFFF;

/// Cubic non-residue NR = 2 in F_p (E = F_p[X] / (X^3 - 2)).
pub const NR_W: u64 = 2;

/// Canonical byte widths and extension degree.
pub const F_BYTES: usize = 8;
pub const E_BYTES: usize = 24;
pub const E_DEGREE: usize = 3;

/// Smallest `a` with `2^a >= v`; `0` for `v <= 1` (matches `blk::ceil_log2`).
#[inline(always)]
pub fn ceil_log2(v: u64) -> u32 {
    let mut a: u32 = 0;
    while a < 64 && (1u64 << a) < v {
        a += 1;
    }
    a
}

// ---- Raw u64 Goldilocks arithmetic (matches OnBytes/Field/Word.lean & gl64.h) ----

/// True iff `a` is already a canonical least residue (`< P_W`).
#[inline(always)]
pub fn ok_f(a: u64) -> bool {
    a < P_W
}

/// Canonical residue of any machine word modulo `P_W`.
#[inline(always)]
pub fn norm_f(a: u64) -> u64 {
    if a < P_W {
        a
    } else {
        a.wrapping_sub(P_W)
    }
}

/// Addition in F_p, matching `OnBytes.addF` and `GL64::add`.
#[inline(always)]
pub fn add_f(a: u64, b: u64) -> u64 {
    let x = norm_f(a);
    let y = norm_f(b);
    let z = P_W.wrapping_sub(y);
    if x < z {
        x.wrapping_add(y)
    } else {
        x.wrapping_sub(z)
    }
}

/// Subtraction in F_p, matching `OnBytes.subF` and `GL64::sub`.
#[inline(always)]
pub fn sub_f(a: u64, b: u64) -> u64 {
    let x = norm_f(a);
    let y = norm_f(b);
    if x < y {
        x.wrapping_add(P_W.wrapping_sub(y))
    } else {
        x.wrapping_sub(y)
    }
}

/// Negation in F_p, matching `OnBytes.negF` and `GL64::neg`.
#[inline(always)]
pub fn neg_f(a: u64) -> u64 {
    let x = norm_f(a);
    if x == 0 {
        0
    } else {
        P_W.wrapping_sub(x)
    }
}

/// Double in F_p (`NR * a` for `NR = 2`), matching `GL64::times_nr`.
#[inline(always)]
pub fn twice_f(a: u64) -> u64 {
    add_f(a, a)
}

/// High 64-bit word of `a * b` via four 32-bit half-products, matching `OnBytes.mulHi`.
/// Compiles to a single `umulh` instruction on ARM64 while lifting cleanly in Aeneas.
#[inline(always)]
pub fn mul_hi(a: u64, b: u64) -> u64 {
    let a0 = a & EPS_W;
    let a1 = a >> 32;
    let b0 = b & EPS_W;
    let b1 = b >> 32;
    let m1 = a0.wrapping_mul(b1).wrapping_add(a0.wrapping_mul(b0) >> 32);
    let m2 = a1.wrapping_mul(b0).wrapping_add(m1 & EPS_W);
    a1.wrapping_mul(b1)
        .wrapping_add(m1 >> 32)
        .wrapping_add(m2 >> 32)
}

/// Subtract `b < 2^32` modulo p with borrow correction, matching `OnBytes.subMend`.
#[inline(always)]
pub fn sub_mend(a: u64, b: u64) -> u64 {
    if a < b {
        a.wrapping_sub(b).wrapping_sub(EPS_W)
    } else {
        a.wrapping_sub(b)
    }
}

/// Add `b <= e^2` modulo p with carry correction, matching `OnBytes.addMend`.
#[inline(always)]
pub fn add_mend(a: u64, b: u64) -> u64 {
    let s = a.wrapping_add(b);
    if s < b {
        s.wrapping_add(EPS_W)
    } else {
        s
    }
}

/// Reduce `hi * 2^64 + lo` modulo `P_W`, matching `OnBytes.reduceWide` and `GL64::reduce128`.
#[inline(always)]
pub fn reduce_wide(hi: u64, lo: u64) -> u64 {
    let hi_lo = hi & EPS_W;
    let t1 = sub_mend(lo, hi >> 32);
    let t2 = (hi_lo << 32).wrapping_sub(hi_lo);
    norm_f(add_mend(t1, t2))
}

/// Multiplication in F_p using pure `u64` 4-half `mul_hi`, matching `OnBytes.mulF`.
#[inline(always)]
pub fn mul_f(a: u64, b: u64) -> u64 {
    reduce_wide(mul_hi(a, b), a.wrapping_mul(b))
}

/// Exponentiation in F_p by binary squaring (`a^e mod p`), with `0^0 = 1`.
pub fn pow_f(a: u64, mut e: u64) -> u64 {
    let mut x = norm_f(a);
    let mut r: u64 = 1;
    while e != 0 {
        if (e & 1) == 1 {
            r = mul_f(r, x);
        }
        x = mul_f(x, x);
        e >>= 1;
    }
    r
}

/// Multiplicative inverse in F_p (`a^(p - 2)`), returning `0` at `0`.
pub fn inv_f(a: u64) -> u64 {
    pow_f(a, P_W - 2)
}

/// Embed a signed 64-bit integer into canonical F_p, matching `blk::from_i64`.
#[inline(always)]
pub fn int_to_f(x: i64) -> u64 {
    if x >= 0 {
        norm_f(x as u64)
    } else {
        let mag = 0u64.wrapping_sub(x as u64);
        neg_f(mag)
    }
}

// ---- Concrete newtypes GoldilocksF (F) and GoldilocksE (E) ----

/// Canonical element of the Goldilocks prime field F_p.
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct GoldilocksF(pub u64);

/// Cubic extension field element E = F_p[X] / (X^3 - 2), storing `[c0, c1, c2]`.
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct GoldilocksE(pub [u64; 3]);

pub type F = GoldilocksF;
pub type E = GoldilocksE;

impl GoldilocksF {
    #[inline(always)]
    pub fn zero() -> Self {
        GoldilocksF(0)
    }

    #[inline(always)]
    pub fn one() -> Self {
        GoldilocksF(1)
    }

    #[inline(always)]
    pub fn from_u64(v: u64) -> Self {
        GoldilocksF(norm_f(v))
    }

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        GoldilocksF(int_to_f(v))
    }

    /// One step of rejection sampling (matches `blk::F_from_word`).
    #[inline(always)]
    pub fn from_word(w: u64) -> Option<Self> {
        if w < P_W {
            Some(GoldilocksF(w))
        } else {
            None
        }
    }

    /// Canonical 8-byte little-endian decode (matches `blk::F_from_bytes`).
    #[inline(always)]
    pub fn from_bytes(b: &[u8; 8]) -> Option<Self> {
        let w = (b[0] as u64)
            | ((b[1] as u64) << 8)
            | ((b[2] as u64) << 16)
            | ((b[3] as u64) << 24)
            | ((b[4] as u64) << 32)
            | ((b[5] as u64) << 40)
            | ((b[6] as u64) << 48)
            | ((b[7] as u64) << 56);
        Self::from_word(w)
    }

    /// Canonical 8-byte little-endian encode (matches `blk::F_to_bytes`).
    #[inline(always)]
    pub fn to_bytes(self) -> [u8; 8] {
        let w = self.0;
        [
            (w & 0xFF) as u8,
            ((w >> 8) & 0xFF) as u8,
            ((w >> 16) & 0xFF) as u8,
            ((w >> 24) & 0xFF) as u8,
            ((w >> 32) & 0xFF) as u8,
            ((w >> 40) & 0xFF) as u8,
            ((w >> 48) & 0xFF) as u8,
            ((w >> 56) & 0xFF) as u8,
        ]
    }

    #[inline(always)]
    pub fn is_canonical(self) -> bool {
        ok_f(self.0)
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        GoldilocksF(add_f(self.0, rhs.0))
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        GoldilocksF(sub_f(self.0, rhs.0))
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        GoldilocksF(neg_f(self.0))
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        GoldilocksF(mul_f(self.0, rhs.0))
    }

    #[inline(always)]
    pub fn pow(self, e: u64) -> Self {
        GoldilocksF(pow_f(self.0, e))
    }

    #[inline(always)]
    pub fn inv(self) -> Self {
        GoldilocksF(inv_f(self.0))
    }
}

impl GoldilocksE {
    #[inline(always)]
    pub fn zero() -> Self {
        GoldilocksE([0, 0, 0])
    }

    #[inline(always)]
    pub fn one() -> Self {
        GoldilocksE([1, 0, 0])
    }

    #[inline(always)]
    pub fn from_f(a: GoldilocksF) -> Self {
        GoldilocksE([a.0, 0, 0])
    }

    #[inline(always)]
    pub fn from_f3(c0: GoldilocksF, c1: GoldilocksF, c2: GoldilocksF) -> Self {
        GoldilocksE([c0.0, c1.0, c2.0])
    }

    #[inline(always)]
    pub fn from_i64(x: i64) -> Self {
        GoldilocksE([int_to_f(x), 0, 0])
    }

    /// Basis element `X^i` for `i = 0, 1, 2`; zero for larger `i` (matches `E::theta`).
    #[inline(always)]
    pub fn theta(i: u32) -> Self {
        if i == 0 {
            GoldilocksE([1, 0, 0])
        } else if i == 1 {
            GoldilocksE([0, 1, 0])
        } else if i == 2 {
            GoldilocksE([0, 0, 1])
        } else {
            GoldilocksE([0, 0, 0])
        }
    }

    #[inline(always)]
    pub fn is_canonical(self) -> bool {
        ok_f(self.0[0]) && ok_f(self.0[1]) && ok_f(self.0[2])
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2]) == 0
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        add_e(self, rhs)
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        sub_e(self, rhs)
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        neg_e(self)
    }

    #[inline(always)]
    pub fn add_f(self, rhs: GoldilocksF) -> Self {
        GoldilocksE([add_f(self.0[0], rhs.0), self.0[1], self.0[2]])
    }

    #[inline(always)]
    pub fn sub_f(self, rhs: GoldilocksF) -> Self {
        GoldilocksE([sub_f(self.0[0], rhs.0), self.0[1], self.0[2]])
    }

    #[inline(always)]
    pub fn scale(self, s: GoldilocksF) -> Self {
        scale_e(s.0, self)
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        mul_e(self, rhs)
    }

    #[inline(always)]
    pub fn pow(self, e: u64) -> Self {
        pow_e(self, e)
    }

    #[inline(always)]
    pub fn inv(self) -> Self {
        inv_e(self)
    }

    /// Canonical 24-byte little-endian decode (matches `blk::E_from_bytes`).
    pub fn from_bytes(b: &[u8; 24]) -> Option<Self> {
        let b0: [u8; 8] = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        let b1: [u8; 8] = [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]];
        let b2: [u8; 8] = [b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]];
        let c0 = try_opt!(GoldilocksF::from_bytes(&b0));
        let c1 = try_opt!(GoldilocksF::from_bytes(&b1));
        let c2 = try_opt!(GoldilocksF::from_bytes(&b2));
        Some(GoldilocksE([c0.0, c1.0, c2.0]))
    }

    /// Canonical 24-byte little-endian encode (matches `blk::E_to_bytes`).
    pub fn to_bytes(self) -> [u8; 24] {
        let b0 = GoldilocksF(self.0[0]).to_bytes();
        let b1 = GoldilocksF(self.0[1]).to_bytes();
        let b2 = GoldilocksF(self.0[2]).to_bytes();
        [
            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7],
            b1[0], b1[1], b1[2], b1[3], b1[4], b1[5], b1[6], b1[7],
            b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7],
        ]
    }
}

// ---- Free functions on GoldilocksE (matching OnBytes/Field/Ext.lean) ----

#[inline(always)]
pub fn zero_e() -> GoldilocksE {
    GoldilocksE([0, 0, 0])
}

#[inline(always)]
pub fn one_e() -> GoldilocksE {
    GoldilocksE([1, 0, 0])
}

#[inline(always)]
pub fn of_f(a: u64) -> GoldilocksE {
    GoldilocksE([a, 0, 0])
}

#[inline(always)]
pub fn ok_e(a: GoldilocksE) -> bool {
    ok_f(a.0[0]) && ok_f(a.0[1]) && ok_f(a.0[2])
}

/// Normalize all three coordinates of `a` modulo `P_W`.
#[inline(always)]
pub fn norm_e_val(a: GoldilocksE) -> GoldilocksE {
    GoldilocksE([norm_f(a.0[0]), norm_f(a.0[1]), norm_f(a.0[2])])
}

#[inline(always)]
pub fn add_e(a: GoldilocksE, b: GoldilocksE) -> GoldilocksE {
    GoldilocksE([
        add_f(a.0[0], b.0[0]),
        add_f(a.0[1], b.0[1]),
        add_f(a.0[2], b.0[2]),
    ])
}

#[inline(always)]
pub fn sub_e(a: GoldilocksE, b: GoldilocksE) -> GoldilocksE {
    GoldilocksE([
        sub_f(a.0[0], b.0[0]),
        sub_f(a.0[1], b.0[1]),
        sub_f(a.0[2], b.0[2]),
    ])
}

#[inline(always)]
pub fn neg_e(a: GoldilocksE) -> GoldilocksE {
    GoldilocksE([neg_f(a.0[0]), neg_f(a.0[1]), neg_f(a.0[2])])
}

#[inline(always)]
pub fn scale_e(s: u64, a: GoldilocksE) -> GoldilocksE {
    GoldilocksE([
        mul_f(s, a.0[0]),
        mul_f(s, a.0[1]),
        mul_f(s, a.0[2]),
    ])
}

/// Multiplication in E = F_p[X] / (X^3 - 2), matching `OnBytes.mulE` and `blk::operator*(E, E)`.
#[inline(always)]
pub fn mul_e(a: GoldilocksE, b: GoldilocksE) -> GoldilocksE {
    let a0 = a.0[0];
    let a1 = a.0[1];
    let a2 = a.0[2];
    let b0 = b.0[0];
    let b1 = b.0[1];
    let b2 = b.0[2];
    let c0 = add_f(
        mul_f(a0, b0),
        twice_f(add_f(mul_f(a1, b2), mul_f(a2, b1))),
    );
    let c1 = add_f(
        add_f(mul_f(a0, b1), mul_f(a1, b0)),
        twice_f(mul_f(a2, b2)),
    );
    let c2 = add_f(add_f(mul_f(a0, b2), mul_f(a1, b1)), mul_f(a2, b0));
    GoldilocksE([c0, c1, c2])
}

/// Cofactors of `a` in E, matching `OnBytes.adjE`.
pub fn adj_e(a: GoldilocksE) -> GoldilocksE {
    let a0 = a.0[0];
    let a1 = a.0[1];
    let a2 = a.0[2];
    GoldilocksE([
        sub_f(mul_f(a0, a0), twice_f(mul_f(a1, a2))),
        sub_f(twice_f(mul_f(a2, a2)), mul_f(a0, a1)),
        sub_f(mul_f(a1, a1), mul_f(a0, a2)),
    ])
}

/// Norm of `a` in E, matching `OnBytes.normE`.
pub fn norm_e(a: GoldilocksE) -> u64 {
    let c = adj_e(a);
    add_f(
        mul_f(a.0[0], c.0[0]),
        twice_f(add_f(mul_f(a.0[2], c.0[1]), mul_f(a.0[1], c.0[2]))),
    )
}

/// Inverse in E (returns zero at zero), matching `OnBytes.invE` and `blk::inv(E)`.
pub fn inv_e(a: GoldilocksE) -> GoldilocksE {
    scale_e(inv_f(norm_e(a)), adj_e(a))
}

/// Exponentiation in E (`x^e` with `0^0 = 1`), matching `blk::pow(E, u64)`.
pub fn pow_e(mut x: GoldilocksE, mut e: u64) -> GoldilocksE {
    let mut r = one_e();
    while e != 0 {
        if (e & 1) == 1 {
            r = mul_e(r, x);
        }
        x = mul_e(x, x);
        e >>= 1;
    }
    r
}

/// `(1 - g) * a + g * b = g * (b - a) + a` for `a, b in F` (matches `blk::fold_pair(F, F, E)`).
#[inline(always)]
pub fn fold_pair_f(a: GoldilocksF, b: GoldilocksF, g: GoldilocksE) -> GoldilocksE {
    let diff = sub_f(b.0, a.0);
    scale_e(diff, g).add_f(a)
}

/// `(1 - g) * a + g * b = a + g * (b - a)` in E (matches `blk::fold_pair(E, E, E)` & `OnBytes.foldPairE`).
#[inline(always)]
pub fn fold_pair_e(a: GoldilocksE, b: GoldilocksE, g: GoldilocksE) -> GoldilocksE {
    let d = sub_e(b, a);
    add_e(a, mul_e(g, d))
}

// ---- Batch inversion (Montgomery's trick; zero entries map to zero) ----

/// Batch multiplicative inverse in F_p (`inv(0) = 0`).
pub fn batch_inv_f(xs: &[GoldilocksF]) -> Vec<GoldilocksF> {
    let n = xs.len();
    let mut prefix: Vec<u64> = Vec::new();
    let mut acc: u64 = 1;
    let mut i: usize = 0;
    while i < n {
        prefix.push(acc);
        let v = norm_f(xs[i].0);
        if v != 0 {
            acc = mul_f(acc, v);
        }
        i += 1;
    }
    let mut out: Vec<GoldilocksF> = Vec::new();
    let mut k: usize = 0;
    while k < n {
        out.push(GoldilocksF::zero());
        k += 1;
    }
    let mut inv_acc = inv_f(acc);
    let mut j = n;
    while j > 0 {
        j -= 1;
        let v = norm_f(xs[j].0);
        if v != 0 {
            out[j] = GoldilocksF(mul_f(inv_acc, prefix[j]));
            inv_acc = mul_f(inv_acc, v);
        }
    }
    out
}

/// Batch multiplicative inverse in E (`inv(0) = 0`), normalizing limbs before zero checks.
pub fn batch_inv_e(xs: &[GoldilocksE]) -> Vec<GoldilocksE> {
    let n = xs.len();
    let mut prefix: Vec<GoldilocksE> = Vec::new();
    let mut acc = one_e();
    let mut i: usize = 0;
    while i < n {
        prefix.push(acc);
        let v = norm_e_val(xs[i]);
        if !v.is_zero() {
            acc = mul_e(acc, v);
        }
        i += 1;
    }
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut k: usize = 0;
    while k < n {
        out.push(zero_e());
        k += 1;
    }
    let mut inv_acc = inv_e(acc);
    let mut j = n;
    while j > 0 {
        j -= 1;
        let v = norm_e_val(xs[j]);
        if !v.is_zero() {
            out[j] = mul_e(inv_acc, prefix[j]);
            inv_acc = mul_e(inv_acc, v);
        }
    }
    out
}

// ---- Multilinear equality polynomials & product forms (blocks/field/mle.h) ----

/// Maximum `k` for allocating a full `2^k` `eq_table` (prevents OOM / shift overflow).
pub const MAX_EQ_TABLE_K: usize = 28;

/// Maximum length allowed for `product_table` materialization (prevents OOM & 32-bit shift overflow).
pub const MAX_PRODUCT_TABLE_LEN: usize = 1usize << MAX_EQ_TABLE_K;

/// `out[j] = eq(j, z)` for all `j < 2^k` where `k = z.len()` (matches `blk::eq_table`).
pub fn eq_table(z: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    let k = z.len();
    if k > MAX_EQ_TABLE_K {
        return None;
    }
    let total: usize = 1usize << k;
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < total {
        out.push(zero_e());
        i += 1;
    }
    out[0] = one_e();
    let mut t: usize = 0;
    while t < k {
        let half: usize = 1usize << t;
        let zt = z[t];
        let mut j: usize = 0;
        while j < half {
            let cur = out[j];
            let hi = mul_e(cur, zt);
            out[j + half] = hi;
            out[j] = sub_e(cur, hi);
            j += 1;
        }
        t += 1;
    }
    Some(out)
}

/// `eq(j, z)` for a single index `j` (matches `blk::eq_index`).
pub fn eq_index(j: u64, z: &[GoldilocksE]) -> GoldilocksE {
    let mut r = one_e();
    let mut t: usize = 0;
    while t < z.len() {
        let bit = if t < 64 { (j >> (t as u32)) & 1 } else { 0 };
        let factor = if bit == 1 {
            z[t]
        } else {
            sub_e(one_e(), z[t])
        };
        r = mul_e(r, factor);
        t += 1;
    }
    r
}

/// `prod_t (a[t]*b[t] + (1 - a[t])*(1 - b[t]))` (matches `blk::eq_eval`).
pub fn eq_eval(a: &[GoldilocksE], b: &[GoldilocksE]) -> Option<GoldilocksE> {
    if a.len() != b.len() {
        return None;
    }
    let mut r = one_e();
    let mut t: usize = 0;
    while t < a.len() {
        let ab = mul_e(a[t], b[t]);
        let term = sub_e(sub_e(add_e(add_e(ab, ab), one_e()), a[t]), b[t]);
        r = mul_e(r, term);
        t += 1;
    }
    Some(r)
}

/// Horner evaluation `coeff[0] + coeff[1]*x + ... + coeff[d-1]*x^(d-1)`; `0` for empty slice.
pub fn poly_eval(coeff: &[GoldilocksE], x: GoldilocksE) -> GoldilocksE {
    let mut r = zero_e();
    let mut i = coeff.len();
    while i > 0 {
        i -= 1;
        r = add_e(mul_e(r, x), coeff[i]);
    }
    r
}

/// Multilinear extension evaluation `sum_{j < v.len()} eq(j, z) * v[j]` over `F`
/// (matches `blk::mle_eval<F>`).
pub fn eval_mle_f(v: &[GoldilocksF], z: &[GoldilocksE]) -> Option<GoldilocksE> {
    let k = z.len();
    if k >= 64 {
        return None;
    }
    if (v.len() as u64) > (1u64 << (k as u32)) {
        return None;
    }
    let len = v.len();
    if len == 0 {
        return Some(zero_e());
    }
    if k == 0 {
        return Some(GoldilocksE::from_f(v[0]));
    }
    let half0 = (len / 2) + (len % 2);
    let one_minus_z0 = sub_e(one_e(), z[0]);
    let mut a: Vec<GoldilocksE> = Vec::new();
    let mut j: usize = 0;
    while j < half0 {
        let idx = 2 * j;
        let val = if idx + 1 < len {
            fold_pair_f(v[idx], v[idx + 1], z[0])
        } else {
            scale_e(v[idx].0, one_minus_z0)
        };
        a.push(val);
        j += 1;
    }
    let mut m = a.len();
    let mut t: usize = 1;
    while t < k {
        let h = (m / 2) + (m % 2);
        let one_minus_zt = sub_e(one_e(), z[t]);
        let mut jj: usize = 0;
        while jj < h {
            let idx = 2 * jj;
            if idx + 1 < m {
                a[jj] = fold_pair_e(a[idx], a[idx + 1], z[t]);
            } else {
                a[jj] = mul_e(one_minus_zt, a[idx]);
            }
            jj += 1;
        }
        m = h;
        t += 1;
    }
    Some(a[0])
}

/// Multilinear extension evaluation `sum_{j < v.len()} eq(j, z) * v[j]` over `E`
/// (matches `blk::mle_eval<E>`).
pub fn eval_mle_e(v: &[GoldilocksE], z: &[GoldilocksE]) -> Option<GoldilocksE> {
    let k = z.len();
    if k >= 64 {
        return None;
    }
    if (v.len() as u64) > (1u64 << (k as u32)) {
        return None;
    }
    let len = v.len();
    if len == 0 {
        return Some(zero_e());
    }
    if k == 0 {
        return Some(v[0]);
    }
    let half0 = (len / 2) + (len % 2);
    let one_minus_z0 = sub_e(one_e(), z[0]);
    let mut a: Vec<GoldilocksE> = Vec::new();
    let mut j: usize = 0;
    while j < half0 {
        let idx = 2 * j;
        let val = if idx + 1 < len {
            fold_pair_e(v[idx], v[idx + 1], z[0])
        } else {
            mul_e(one_minus_z0, v[idx])
        };
        a.push(val);
        j += 1;
    }
    let mut m = a.len();
    let mut t: usize = 1;
    while t < k {
        let h = (m / 2) + (m % 2);
        let one_minus_zt = sub_e(one_e(), z[t]);
        let mut jj: usize = 0;
        while jj < h {
            let idx = 2 * jj;
            if idx + 1 < m {
                a[jj] = fold_pair_e(a[idx], a[idx + 1], z[t]);
            } else {
                a[jj] = mul_e(one_minus_zt, a[idx]);
            }
            jj += 1;
        }
        m = h;
        t += 1;
    }
    Some(a[0])
}

/// First `len` entries of the product form defined by `f[0..k)` (matches `blk::product_table`),
/// capped at `MAX_PRODUCT_TABLE_LEN` to prevent OOM and 32-bit shift overflow.
pub fn product_table(f: &[GoldilocksF], len: usize) -> Option<Vec<GoldilocksF>> {
    let k = f.len();
    if k >= 64 || len > MAX_PRODUCT_TABLE_LEN {
        return None;
    }
    if (len as u64) > (1u64 << (k as u32)) {
        return None;
    }
    let mut out: Vec<GoldilocksF> = Vec::new();
    if len == 0 {
        return Some(out);
    }
    let mut i: usize = 0;
    while i < len {
        out.push(GoldilocksF::zero());
        i += 1;
    }
    out[0] = GoldilocksF::one();
    let mut t: usize = 0;
    while t < k && t < MAX_EQ_TABLE_K && (1u64 << (t as u32)) < (len as u64) {
        let half: usize = 1usize << t;
        let ft = f[t];
        let mut j: usize = 0;
        while j < half && j + half < len {
            out[j + half] = out[j].mul(ft);
            j += 1;
        }
        t += 1;
    }
    Some(out)
}

/// Entry `j` of the product form `prod_{bit t of j == 1} f[t]` (matches `blk::product_index`).
pub fn product_index(f: &[GoldilocksF], j: u64) -> GoldilocksF {
    let mut r = GoldilocksF::one();
    let mut t: usize = 0;
    while t < f.len() {
        let bit = if t < 64 { (j >> (t as u32)) & 1 } else { 0 };
        if bit == 1 {
            r = r.mul(f[t]);
        }
        t += 1;
    }
    r
}

/// Inner product of a product form with `eq(., z)` (matches `blk::product_mle`).
pub fn product_mle(f: &[GoldilocksF], z: &[GoldilocksE]) -> Option<GoldilocksE> {
    if f.len() != z.len() {
        return None;
    }
    let mut r = one_e();
    let mut t: usize = 0;
    while t < f.len() {
        let fm1 = sub_f(f[t].0, 1);
        let term = scale_e(fm1, z[t]).add_f(GoldilocksF::one());
        r = mul_e(r, term);
        t += 1;
    }
    Some(r)
}

/// `sum_{j < v.len()} v[j] * product_index(f, j)` over `F` (matches `blk::product_dot<F>`).
pub fn product_dot_f(v: &[GoldilocksF], f: &[GoldilocksF]) -> Option<GoldilocksF> {
    let k = f.len();
    if k >= 64 {
        return None;
    }
    if (v.len() as u64) > (1u64 << (k as u32)) {
        return None;
    }
    if v.is_empty() {
        return Some(GoldilocksF::zero());
    }
    let mut a: Vec<GoldilocksF> = Vec::new();
    let mut i: usize = 0;
    while i < v.len() {
        a.push(v[i]);
        i += 1;
    }
    let mut m = a.len();
    let mut t: usize = 0;
    while t < k && m > 1 {
        let h = (m / 2) + (m % 2);
        let ft = f[t];
        let mut j: usize = 0;
        while j < h {
            let idx = 2 * j;
            if idx + 1 < m {
                a[j] = a[idx].add(a[idx + 1].mul(ft));
            } else {
                a[j] = a[idx];
            }
            j += 1;
        }
        m = h;
        t += 1;
    }
    Some(a[0])
}

/// `sum_{j < v.len()} v[j] * product_index(f, j)` over `E` (matches `blk::product_dot<E>`).
pub fn product_dot_e(v: &[GoldilocksE], f: &[GoldilocksF]) -> Option<GoldilocksE> {
    let k = f.len();
    if k >= 64 {
        return None;
    }
    if (v.len() as u64) > (1u64 << (k as u32)) {
        return None;
    }
    if v.is_empty() {
        return Some(zero_e());
    }
    let mut a: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < v.len() {
        a.push(v[i]);
        i += 1;
    }
    let mut m = a.len();
    let mut t: usize = 0;
    while t < k && m > 1 {
        let h = (m / 2) + (m % 2);
        let ft = f[t].0;
        let mut j: usize = 0;
        while j < h {
            let idx = 2 * j;
            if idx + 1 < m {
                a[j] = add_e(a[idx], scale_e(ft, a[idx + 1]));
            } else {
                a[j] = a[idx];
            }
            j += 1;
        }
        m = h;
        t += 1;
    }
    Some(a[0])
}
