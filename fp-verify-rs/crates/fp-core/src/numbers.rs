//! Exact integer soundness arithmetic (`Big`, `Real`, `Bound`), Reed-Solomon proximity sizing
//! (`CodeSize`, `GroupSize`, `TableSize`, `solve_group`, `solve_stages`, `size_recorded_table`),
//! and protocol round planning (`Plan`, `Planned`, `plan_*`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/numbers/real.h`
//! - `FlashProve/blocks/numbers/codes.h`
//! - `FlashProve/blocks/numbers/plan.h`
//! - `FlashProve/blocks/numbers/blocks.h`
//! - `FlashProve/blocks/numbers/round_names.h`
//!
//! 100% pure-safe `#![no_std]` + `alloc`, zero floating-point, zero external deps,
//! and strictly Aeneas-liftable with zero external axioms.

use alloc::vec::Vec;

fn repeat_u32(val: u32, n: usize) -> Vec<u32> {
    let mut v: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        v.push(val);
        i += 1;
    }
    v
}
use crate::chain::PublicWriter;
use crate::field::{ceil_log2, P_W};
use crate::params::{Setting, StageChoice};
use crate::plan::{work_bits_for, CountSource, ErrorKind, RoundKind, Scope};

// ---- Constants matching blocks/numbers/real.h & base.h ----

pub const REAL_BITS: usize = 192;
pub const BLK_FIELD_GOLDILOCKS: u64 = 2;
pub const BLK_HASH_BLAKE2B: u64 = 1;
pub const DRAW_TRIES_U64: u64 = 6;
pub const NONZERO_TRIES_U64: u64 = 2;
pub const MAX_PLAN_ROUNDS: usize = 512_000;
pub const MAX_BIG_LIMBS: usize = 256;

#[inline(always)]
pub fn sat_mul_u64(a: u64, b: u64) -> u64 {
    match a.checked_mul(b) {
        Some(v) => v,
        None => u64::MAX,
    }
}

// ---- Big: exact arbitrary-precision non-negative integer (32-bit LE limbs) ----

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Big {
    pub w: Vec<u32>,
    pub overflow: bool,
}

impl Big {
    pub fn zero() -> Self {
        Big {
            w: Vec::new(),
            overflow: false,
        }
    }

    pub fn overflowed() -> Self {
        Big {
            w: Vec::new(),
            overflow: true,
        }
    }

    pub fn from_u64(mut x: u64) -> Self {
        let mut w: Vec<u32> = Vec::new();
        while x != 0 {
            w.push(x as u32);
            x >>= 32;
        }
        Big { w, overflow: false }
    }

    pub fn is_zero(&self) -> bool {
        if self.overflow {
            return false;
        }
        let mut n = self.w.len();
        while n > 0 && self.w[n - 1] == 0 {
            n -= 1;
        }
        n == 0
    }

    fn trim(&mut self) {
        let mut n = self.w.len();
        while n > 0 && self.w[n - 1] == 0 {
            n -= 1;
        }
        if n < self.w.len() {
            let mut next: Vec<u32> = Vec::new();
            let mut i: usize = 0;
            while i < n {
                next.push(self.w[i]);
                i += 1;
            }
            self.w = next;
        }
    }

    fn trimmed_clone(&self) -> Big {
        let mut c = self.clone();
        c.trim();
        c
    }

    pub fn bits(&self) -> usize {
        if self.overflow {
            return 0;
        }
        let mut n = self.w.len();
        while n > 0 && self.w[n - 1] == 0 {
            n -= 1;
        }
        if n == 0 {
            return 0;
        }
        let mut b = 32 * (n - 1);
        let mut t = self.w[n - 1];
        while t != 0 {
            b += 1;
            t >>= 1;
        }
        b
    }

    pub fn any_below(&self, n: usize) -> bool {
        if self.overflow {
            return false;
        }
        let mut i: usize = 0;
        let mut found = false;
        while i < self.w.len() && 32 * i < n && !found {
            let mut x = self.w[i];
            let rem = n - 32 * i;
            if rem < 32 {
                x &= (1u32 << (rem as u32)) - 1;
            }
            if x != 0 {
                found = true;
            }
            i += 1;
        }
        found
    }

    pub fn fits_u64(&self) -> bool {
        if self.overflow {
            return false;
        }
        let mut n = self.w.len();
        while n > 0 && self.w[n - 1] == 0 {
            n -= 1;
        }
        n <= 2
    }

    pub fn to_u64(&self) -> u64 {
        let lo = if self.w.len() > 0 { self.w[0] as u64 } else { 0 };
        let hi = if self.w.len() > 1 {
            (self.w[1] as u64) << 32
        } else {
            0
        };
        lo | hi
    }

    /// Returns -1 if a < b, 0 if a == b, 1 if a > b.
    pub fn cmp_big(a: &Big, b: &Big) -> i32 {
        let mut na = a.w.len();
        while na > 0 && a.w[na - 1] == 0 {
            na -= 1;
        }
        let mut nb = b.w.len();
        while nb > 0 && b.w[nb - 1] == 0 {
            nb -= 1;
        }
        if na != nb {
            if na < nb {
                return -1;
            } else {
                return 1;
            }
        }
        let mut i = na;
        let mut res: i32 = 0;
        while i > 0 && res == 0 {
            i -= 1;
            if a.w[i] != b.w[i] {
                res = if a.w[i] < b.w[i] { -1 } else { 1 };
            }
        }
        res
    }

    pub fn lt(a: &Big, b: &Big) -> bool {
        !a.overflow && !b.overflow && Big::cmp_big(a, b) < 0
    }

    pub fn le(a: &Big, b: &Big) -> bool {
        !a.overflow && !b.overflow && Big::cmp_big(a, b) <= 0
    }

    pub fn eq_big(a: &Big, b: &Big) -> bool {
        !a.overflow && !b.overflow && Big::cmp_big(a, b) == 0
    }

    pub fn two_to(n: usize) -> Big {
        Big::from_u64(1).shl(n)
    }

    pub fn shl(&self, n: usize) -> Big {
        if self.overflow {
            return Big::overflowed();
        }
        let src = self.trimmed_clone();
        if src.w.len() == 0 || n == 0 {
            return src;
        }
        let q = n / 32;
        let s = (n % 32) as u32;
        let top = src.w[src.w.len() - 1];
        let extra: usize = if s > 0 && (top >> (32 - s)) != 0 {
            1
        } else {
            0
        };
        let out_len = src.w.len().saturating_add(q).saturating_add(extra);
        if out_len > MAX_BIG_LIMBS {
            return Big::overflowed();
        }
        let mut r = Big {
            w: repeat_u32(0, out_len),
            overflow: false,
        };
        let mut i: usize = 0;
        while i < src.w.len() {
            let x = (src.w[i] as u64) << s;
            r.w[i + q] |= x as u32;
            if i + q + 1 < out_len {
                r.w[i + q + 1] |= (x >> 32) as u32;
            }
            i += 1;
        }
        r.trim();
        r
    }

    pub fn shr(&self, n: usize) -> Big {
        if self.overflow {
            return Big::overflowed();
        }
        let src = self.trimmed_clone();
        let q = n / 32;
        let s = (n % 32) as u32;
        if q >= src.w.len() {
            return Big::zero();
        }
        let out_len = src.w.len() - q;
        let mut r = Big {
            w: repeat_u32(0, out_len),
            overflow: false,
        };
        let mut i = q;
        while i < src.w.len() {
            let mut x = src.w[i] as u64;
            if i + 1 < src.w.len() {
                let hi = (src.w[i + 1] as u64) << 32;
                x |= hi;
            }
            r.w[i - q] = (x >> s) as u32;
            i += 1;
        }
        r.trim();
        r
    }

    pub fn add(a: &Big, b: &Big) -> Big {
        if a.overflow || b.overflow {
            return Big::overflowed();
        }
        let ac = a.trimmed_clone();
        let bc = b.trimmed_clone();
        let max_len = if ac.w.len() >= bc.w.len() {
            ac.w.len()
        } else {
            bc.w.len()
        };
        if max_len > MAX_BIG_LIMBS {
            return Big::overflowed();
        }
        let mut r = Big {
            w: repeat_u32(0, max_len),
            overflow: false,
        };
        let mut c: u64 = 0;
        let mut i: usize = 0;
        while i < max_len {
            let av = if i < ac.w.len() { ac.w[i] as u64 } else { 0 };
            let bv = if i < bc.w.len() { bc.w[i] as u64 } else { 0 };
            c = c + av + bv;
            r.w[i] = c as u32;
            c >>= 32;
            i += 1;
        }
        if c != 0 {
            if max_len >= MAX_BIG_LIMBS {
                return Big::overflowed();
            }
            r.w.push(c as u32);
        }
        r.trim();
        r
    }

    /// Requires a >= b; returns 0 if a < b.
    pub fn sub(a: &Big, b: &Big) -> Big {
        if a.overflow || b.overflow {
            return Big::overflowed();
        }
        let ac = a.trimmed_clone();
        let bc = b.trimmed_clone();
        if Big::cmp_big(&ac, &bc) < 0 {
            return Big::zero();
        }
        let mut r = Big {
            w: repeat_u32(0, ac.w.len()),
            overflow: false,
        };
        let mut borrow: i64 = 0;
        let mut i: usize = 0;
        while i < ac.w.len() {
            let av = ac.w[i] as i64;
            let bv = if i < bc.w.len() { bc.w[i] as i64 } else { 0 };
            let diff = av - bv + borrow;
            r.w[i] = (diff & 0xFFFF_FFFF) as u32;
            borrow = diff >> 32;
            i += 1;
        }
        r.trim();
        r
    }

    pub fn mul(a: &Big, b: &Big) -> Big {
        if a.overflow || b.overflow {
            return Big::overflowed();
        }
        let ac = a.trimmed_clone();
        let bc = b.trimmed_clone();
        if ac.w.len() == 0 || bc.w.len() == 0 {
            return Big::zero();
        }
        let out_len = ac.w.len().saturating_add(bc.w.len());
        if out_len > MAX_BIG_LIMBS {
            return Big::overflowed();
        }
        let mut r = Big {
            w: repeat_u32(0, out_len),
            overflow: false,
        };
        let mut i: usize = 0;
        while i < ac.w.len() {
            let mut c: u64 = 0;
            let mut j: usize = 0;
            while j < bc.w.len() {
                c = c + (ac.w[i] as u64) * (bc.w[j] as u64) + (r.w[i + j] as u64);
                r.w[i + j] = c as u32;
                c >>= 32;
                j += 1;
            }
            r.w[i + bc.w.len()] = c as u32;
            i += 1;
        }
        r.trim();
        r
    }

    fn divmod_single(a: &Big, d: u32) -> (Big, Big) {
        if d == 0 {
            return (Big::overflowed(), Big::overflowed());
        }
        let mut q = Big {
            w: repeat_u32(0, a.w.len()),
            overflow: false,
        };
        let mut c: u64 = 0;
        let d64 = d as u64;
        let mut i = a.w.len();
        while i > 0 {
            i -= 1;
            let shifted = c << 32;
            c = shifted | (a.w[i] as u64);
            q.w[i] = (c / d64) as u32;
            c %= d64;
        }
        q.trim();
        (q, Big::from_u64(c))
    }

    fn shl_small_limbs(src: &[u32], s: u32, extra_zero: bool) -> Vec<u32> {
        let n = src.len();
        let out_len = n + (if extra_zero { 1 } else { 0 });
        let mut out = repeat_u32(0, out_len);
        let mut i: usize = 0;
        while i < n {
            let x = (src[i] as u64) << s;
            out[i] |= x as u32;
            if i + 1 < out_len {
                out[i + 1] |= (x >> 32) as u32;
            }
            i += 1;
        }
        out
    }

    /// Knuth Algorithm D: returns `(floor(a / b), a % b)`. Caller guarantees `!b.is_zero()`.
    pub fn divmod(a: &Big, b: &Big) -> (Big, Big) {
        if a.overflow || b.overflow {
            return (Big::overflowed(), Big::overflowed());
        }
        let ac = a.trimmed_clone();
        let bc = b.trimmed_clone();
        if bc.w.len() == 0 {
            return (Big::zero(), Big::zero());
        }
        if Big::cmp_big(&ac, &bc) < 0 {
            return (Big::zero(), ac);
        }
        if bc.w.len() == 1 {
            return Big::divmod_single(&ac, bc.w[0]);
        }
        let mut s: u32 = 0;
        let mut top = bc.w[bc.w.len() - 1];
        while (top & 0x8000_0000u32) == 0 {
            top <<= 1;
            s += 1;
        }
        let v_w = Big::shl_small_limbs(&bc.w, s, false);
        let mut u_w = Big::shl_small_limbs(&ac.w, s, true);
        let n = v_w.len();
        if n < 2 || u_w.len() <= n {
            return (Big::overflowed(), Big::overflowed());
        }
        let m = u_w.len() - n - 1;
        let mut q = Big {
            w: repeat_u32(0, m + 1),
            overflow: false,
        };
        let vn1 = v_w[n - 1] as u64;
        let vn2 = v_w[n - 2] as u64;
        let mut j = m + 1;
        while j > 0 {
            j -= 1;
            let num_hi = (u_w[j + n] as u64) << 32;
            let num = num_hi | (u_w[j + n - 1] as u64);
            let mut qh = num / vn1;
            let mut rh = num % vn1;
            let mut refine = true;
            while refine {
                let rh_sh = rh << 32;
                let rhs = rh_sh | (u_w[j + n - 2] as u64);
                let qh_too_big = (qh >> 32) != 0;
                let mut need_dec = qh_too_big;
                if !need_dec {
                    if qh * vn2 > rhs {
                        need_dec = true;
                    }
                }
                if need_dec {
                    qh -= 1;
                    rh += vn1;
                    if (rh >> 32) != 0 {
                        refine = false;
                    }
                } else {
                    refine = false;
                }
            }
            let mut borrow: i64 = 0;
            let mut carry: u64 = 0;
            let mut i: usize = 0;
            while i < n {
                carry += qh * (v_w[i] as u64);
                let d_val = (u_w[i + j] as i64) - ((carry & 0xFFFF_FFFF) as i64) + borrow;
                u_w[i + j] = (d_val & 0xFFFF_FFFF) as u32;
                borrow = d_val >> 32;
                carry >>= 32;
                i += 1;
            }
            let d_top = (u_w[j + n] as i64) - (carry as i64) + borrow;
            u_w[j + n] = (d_top & 0xFFFF_FFFF) as u32;
            if d_top < 0 {
                qh -= 1;
                let mut c_add: u64 = 0;
                let mut k: usize = 0;
                while k < n {
                    c_add += (u_w[k + j] as u64) + (v_w[k] as u64);
                    u_w[k + j] = c_add as u32;
                    c_add >>= 32;
                    k += 1;
                }
                u_w[j + n] = u_w[j + n].wrapping_add(c_add as u32);
            }
            q.w[j] = qh as u32;
        }
        q.trim();
        let mut u = Big {
            w: u_w,
            overflow: false,
        };
        u.trim();
        (q, u.shr(s as usize))
    }

    /// Floor of integer square root via Newton's iteration from above.
    pub fn isqrt(a: &Big) -> Big {
        if a.overflow {
            return Big::overflowed();
        }
        let ac = a.trimmed_clone();
        if ac.w.len() == 0 {
            return Big::zero();
        }
        let mut x = Big::two_to((ac.bits() + 1) / 2);
        if x.overflow {
            return Big::overflowed();
        }
        let mut done = false;
        let mut overflow = false;
        let mut iter: usize = 0;
        while !done && !overflow && iter < 1024 {
            let (q, _r) = Big::divmod(&ac, &x);
            if q.overflow {
                overflow = true;
            } else {
                let y = Big::add(&x, &q).shr(1);
                if y.overflow {
                    overflow = true;
                } else if Big::cmp_big(&y, &x) >= 0 {
                    done = true;
                } else {
                    x = y;
                }
            }
            iter += 1;
        }
        if overflow {
            return Big::overflowed();
        }
        x
    }

    pub fn pow(mut a: Big, mut n: u64) -> Big {
        if a.overflow {
            return Big::overflowed();
        }
        let mut r = Big::from_u64(1);
        while n != 0 && !r.overflow {
            if (n & 1) != 0 {
                r = Big::mul(&r, &a);
            }
            n >>= 1;
            if n != 0 && !r.overflow {
                a = Big::mul(&a, &a);
            }
        }
        r
    }
}

// ---- Real: m * 2^e with directional rounding to REAL_BITS ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Dir {
    Down,
    Up,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Real {
    pub m: Big,
    pub e: i64,
}

impl Real {
    pub fn zero() -> Self {
        Real {
            m: Big::zero(),
            e: 0,
        }
    }

    pub fn from_u64(x: u64) -> Self {
        Real {
            m: Big::from_u64(x),
            e: 0,
        }
    }

    pub fn from_big(m: Big) -> Self {
        Real { m, e: 0 }
    }

    pub fn new(m: Big, e: i64) -> Self {
        Real { m, e }
    }

    pub fn two_to(n: i64) -> Self {
        Real {
            m: Big::from_u64(1),
            e: n,
        }
    }

    pub fn overflowed() -> Self {
        Real {
            m: Big::overflowed(),
            e: 0,
        }
    }

    pub fn is_overflow(&self) -> bool {
        self.m.overflow
    }

    pub fn is_zero(&self) -> bool {
        self.m.is_zero()
    }

    pub fn top(&self) -> i64 {
        (self.m.bits() as i64) + self.e
    }

    pub fn cut(&self, d: Dir) -> Real {
        if self.m.overflow {
            return Real::overflowed();
        }
        let b = self.m.bits();
        if b <= REAL_BITS {
            return self.clone();
        }
        let s = b - REAL_BITS;
        let mut m = self.m.shr(s);
        let is_up = match d {
            Dir::Up => true,
            Dir::Down => false,
        };
        if is_up && self.m.any_below(s) {
            m = Big::add(&m, &Big::from_u64(1));
        }
        Real {
            m,
            e: self.e + (s as i64),
        }
    }

    pub fn cmp_real(a: &Real, b: &Real) -> i32 {
        if a.is_zero() || b.is_zero() {
            if a.is_zero() {
                if b.is_zero() {
                    return 0;
                } else {
                    return -1;
                }
            } else {
                return 1;
            }
        }
        let ta = a.top();
        let tb = b.top();
        if ta != tb {
            if ta < tb {
                return -1;
            } else {
                return 1;
            }
        }
        if a.e >= b.e {
            Big::cmp_big(&a.m.shl((a.e - b.e) as usize), &b.m)
        } else {
            Big::cmp_big(&a.m, &b.m.shl((b.e - a.e) as usize))
        }
    }

    pub fn le(a: &Real, b: &Real) -> bool {
        !a.m.overflow && !b.m.overflow && Real::cmp_real(a, b) <= 0
    }

    pub fn lt(a: &Real, b: &Real) -> bool {
        !a.m.overflow && !b.m.overflow && Real::cmp_real(a, b) < 0
    }

    fn add_far(big: &Real, d: Dir) -> Real {
        let is_up = match d {
            Dir::Up => true,
            Dir::Down => false,
        };
        if !is_up {
            return big.cut(Dir::Down);
        }
        let c = big.cut(Dir::Up);
        if c.m.overflow {
            return Real::overflowed();
        }
        let b = c.m.bits();
        if b < REAL_BITS {
            let sh = REAL_BITS - b;
            let shifted = c.m.shl(sh);
            let bumped = Big::add(&shifted, &Big::from_u64(1));
            Real::new(bumped, c.e - (sh as i64)).cut(Dir::Up)
        } else {
            let bumped = Big::add(&c.m, &Big::from_u64(1));
            Real::new(bumped, c.e).cut(Dir::Up)
        }
    }

    fn sub_far(big: &Real, d: Dir) -> Real {
        let is_up = match d {
            Dir::Up => true,
            Dir::Down => false,
        };
        if is_up {
            return big.cut(Dir::Up);
        }
        let c = big.cut(Dir::Down);
        if c.m.overflow {
            return Real::overflowed();
        }
        let b = c.m.bits();
        let target = REAL_BITS + 1;
        if b < target {
            let sh = target - b;
            let shifted = c.m.shl(sh);
            let dec = Big::sub(&shifted, &Big::from_u64(1));
            Real::new(dec, c.e - (sh as i64)).cut(Dir::Down)
        } else {
            let dec = Big::sub(&c.m, &Big::from_u64(1));
            Real::new(dec, c.e).cut(Dir::Down)
        }
    }

    pub fn add(a: &Real, b: &Real, d: Dir) -> Real {
        if a.m.overflow || b.m.overflow {
            return Real::overflowed();
        }
        if a.is_zero() {
            return b.clone();
        }
        if b.is_zero() {
            return a.clone();
        }
        let e = if a.e <= b.e { a.e } else { b.e };
        let da = a.e - e;
        let db = b.e - e;
        if da > 4096 {
            if a.top() > b.top() + (REAL_BITS as i64) + 2 {
                return Real::add_far(a, d);
            }
            return Real::overflowed();
        }
        if db > 4096 {
            if b.top() > a.top() + (REAL_BITS as i64) + 2 {
                return Real::add_far(b, d);
            }
            return Real::overflowed();
        }
        let sa = a.m.shl(da as usize);
        let sb = b.m.shl(db as usize);
        Real::new(Big::add(&sa, &sb), e).cut(d)
    }

    /// Requires a >= b.
    pub fn sub(a: &Real, b: &Real, d: Dir) -> Real {
        if a.m.overflow || b.m.overflow {
            return Real::overflowed();
        }
        if b.is_zero() {
            return a.clone();
        }
        let e = if a.e <= b.e { a.e } else { b.e };
        let da = a.e - e;
        let db = b.e - e;
        if da > 4096 {
            if a.top() > b.top() + (REAL_BITS as i64) + 2 {
                return Real::sub_far(a, d);
            }
            return Real::overflowed();
        }
        if db > 4096 {
            return Real::overflowed();
        }
        let sa = a.m.shl(da as usize);
        let sb = b.m.shl(db as usize);
        Real::new(Big::sub(&sa, &sb), e).cut(d)
    }

    pub fn mul(a: &Real, b: &Real, d: Dir) -> Real {
        if a.m.overflow || b.m.overflow {
            return Real::overflowed();
        }
        Real::new(Big::mul(&a.m, &b.m), a.e + b.e).cut(d)
    }

    pub fn div(a: &Real, b: &Real, d: Dir) -> Real {
        if a.m.overflow || b.m.overflow {
            return Real::overflowed();
        }
        if b.is_zero() || a.is_zero() {
            return Real::zero();
        }
        let s = REAL_BITS + 2 + b.m.bits();
        let (mut q, r) = Big::divmod(&a.m.shl(s), &b.m);
        if q.overflow || r.overflow {
            return Real::overflowed();
        }
        let is_up = match d {
            Dir::Up => true,
            Dir::Down => false,
        };
        if is_up && !r.is_zero() {
            q = Big::add(&q, &Big::from_u64(1));
        }
        Real::new(q, a.e - (s as i64) - b.e).cut(d)
    }

    pub fn sqrt(a: &Real, d: Dir) -> Real {
        if a.m.overflow {
            return Real::overflowed();
        }
        if a.is_zero() {
            return Real::zero();
        }
        let top = a.top();
        let mut root_top = top / 2;
        if 2 * root_top < top {
            root_top += 1;
        }
        let unit = root_top - (REAL_BITS as i64);
        let shift = a.e - 2 * unit;
        let whole = if shift >= 0 {
            a.m.shl(shift as usize)
        } else {
            a.m.shr((-shift) as usize)
        };
        if whole.overflow {
            return Real::overflowed();
        }
        let fraction = shift < 0 && a.m.any_below((-shift) as usize);
        let mut root = Big::isqrt(&whole);
        if root.overflow {
            return Real::overflowed();
        }
        let is_up = match d {
            Dir::Up => true,
            Dir::Down => false,
        };
        if is_up {
            let sq = Big::mul(&root, &root);
            if sq.overflow {
                return Real::overflowed();
            }
            if fraction || !Big::eq_big(&sq, &whole) {
                root = Big::add(&root, &Big::from_u64(1));
            }
        }
        Real::new(root, unit)
    }

    pub fn pow(mut a: Real, mut n: u64, d: Dir) -> Real {
        let mut r = Real::from_u64(1);
        while n != 0 {
            if (n & 1) != 0 {
                r = Real::mul(&r, &a, d);
            }
            n >>= 1;
            if n != 0 {
                a = Real::mul(&a, &a, d);
            }
        }
        r
    }

    pub fn floor(&self) -> Big {
        if self.e >= 0 {
            self.m.shl(self.e as usize)
        } else {
            self.m.shr((-self.e) as usize)
        }
    }

    pub fn ceil(&self) -> Big {
        if self.e >= 0 {
            return self.m.shl(self.e as usize);
        }
        let shift = (-self.e) as usize;
        let r = self.m.shr(shift);
        if self.m.any_below(shift) {
            Big::add(&r, &Big::from_u64(1))
        } else {
            r
        }
    }
}

// ---- Bound: [lo, hi] interval with sticky `bad` ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Bound {
    pub lo: Real,
    pub hi: Real,
    pub bad: bool,
}

impl Bound {
    pub fn from_u64(x: u64) -> Self {
        Bound {
            lo: Real::from_u64(x),
            hi: Real::from_u64(x),
            bad: false,
        }
    }

    pub fn from_big(x: &Big) -> Self {
        if x.overflow {
            return Bound::failed();
        }
        let r = Real::from_big(x.clone());
        Bound::interval(r.cut(Dir::Down), r.cut(Dir::Up))
    }

    pub fn from_real(x: Real) -> Self {
        if x.m.overflow {
            return Bound::failed();
        }
        Bound {
            lo: x.clone(),
            hi: x,
            bad: false,
        }
    }

    pub fn interval(lo: Real, hi: Real) -> Self {
        let mut bad = false;
        if lo.m.overflow || hi.m.overflow {
            bad = true;
        } else if Real::lt(&hi, &lo) {
            bad = true;
        }
        Bound { lo, hi, bad }
    }

    pub fn failed() -> Self {
        Bound {
            lo: Real::from_u64(1),
            hi: Real::from_u64(1),
            bad: true,
        }
    }

    pub fn ratio(a: &Big, b: &Big) -> Self {
        Bound::div(&Bound::from_big(a), &Bound::from_big(b))
    }

    pub fn add(a: &Bound, b: &Bound) -> Self {
        let mut r = Bound::interval(
            Real::add(&a.lo, &b.lo, Dir::Down),
            Real::add(&a.hi, &b.hi, Dir::Up),
        );
        r.bad = r.bad || a.bad || b.bad;
        r
    }

    pub fn sub(a: &Bound, b: &Bound) -> Self {
        if a.bad || b.bad || !Real::lt(&b.hi, &a.lo) {
            return Bound::failed();
        }
        Bound::interval(
            Real::sub(&a.lo, &b.hi, Dir::Down),
            Real::sub(&a.hi, &b.lo, Dir::Up),
        )
    }

    pub fn mul(a: &Bound, b: &Bound) -> Self {
        let mut r = Bound::interval(
            Real::mul(&a.lo, &b.lo, Dir::Down),
            Real::mul(&a.hi, &b.hi, Dir::Up),
        );
        r.bad = r.bad || a.bad || b.bad;
        r
    }

    pub fn div(a: &Bound, b: &Bound) -> Self {
        if a.bad || b.bad || b.lo.is_zero() {
            return Bound::failed();
        }
        Bound::interval(
            Real::div(&a.lo, &b.hi, Dir::Down),
            Real::div(&a.hi, &b.lo, Dir::Up),
        )
    }

    pub fn sqrt(a: &Bound) -> Self {
        let mut r = Bound::interval(
            Real::sqrt(&a.lo, Dir::Down),
            Real::sqrt(&a.hi, Dir::Up),
        );
        r.bad = r.bad || a.bad;
        r
    }

    pub fn pow(a: &Bound, n: u64) -> Self {
        let mut r = Bound::interval(
            Real::pow(a.lo.clone(), n, Dir::Down),
            Real::pow(a.hi.clone(), n, Dir::Up),
        );
        r.bad = r.bad || a.bad;
        r
    }

    pub fn error(&self) -> Real {
        if self.bad {
            Real::from_u64(1)
        } else {
            self.hi.clone()
        }
    }
}

pub fn surely_le(a: &Bound, b: &Bound) -> bool {
    !a.bad && !b.bad && Real::le(&a.hi, &b.lo)
}

pub fn surely_lt(a: &Bound, b: &Bound) -> bool {
    !a.bad && !b.bad && Real::lt(&a.hi, &b.lo)
}

// ---- Goldilocks field constants as Big ----

pub fn goldilocks_p_big() -> Big {
    Big::from_u64(P_W)
}

pub fn goldilocks_card_e() -> Big {
    Big::pow(goldilocks_p_big(), 3)
}

// ---- CodeSize, Proximity, Word, GroupSize, TableSize (blocks/numbers/{codes,blocks}.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct CodeSize {
    pub log_n: u32,
    pub ell: u64,
    pub r: u64,
    pub over_e: bool,
}

impl CodeSize {
    pub fn empty() -> Self {
        CodeSize {
            log_n: 0,
            ell: 0,
            r: 0,
            over_e: false,
        }
    }

    pub fn n(&self) -> u64 {
        if self.log_n < 64 {
            1u64 << self.log_n
        } else {
            0
        }
    }

    pub fn coordinates(&self) -> u64 {
        self.ell.saturating_add(self.r)
    }

    /// Plain Reed-Solomon dimension (circle == false for Goldilocks).
    pub fn dim(&self) -> u64 {
        self.ell.saturating_add(self.r)
    }

    /// Plain Reed-Solomon reduced degree k = dim - 1 (u64::MAX if dim == 0, matching C++ wrap).
    pub fn k_deg(&self) -> u64 {
        let d = self.dim();
        if d == 0 {
            u64::MAX
        } else {
            d - 1
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Radius {
    Johnson,
    At,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Proximity {
    pub agree: Bound,
    pub delta: Bound,
    pub eta: Bound,
    pub m: u64,
    pub from_m: bool,
    pub source: CountSource,
    pub count: Bound,
    pub list: Big,
}

impl Proximity {
    pub fn failed() -> Self {
        Proximity {
            agree: Bound::failed(),
            delta: Bound::failed(),
            eta: Bound::from_u64(0),
            m: 0,
            from_m: false,
            source: CountSource::Johnson,
            count: Bound::failed(),
            list: Big::from_u64(1),
        }
    }

    pub fn is_bad(&self) -> bool {
        self.agree.bad || self.delta.bad || self.count.bad
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Word {
    pub log_n: u32,
    pub k: u64,
}

impl Word {
    pub fn n(&self) -> u64 {
        if self.log_n < 64 {
            1u64 << self.log_n
        } else {
            0
        }
    }

    pub fn of_code(c: &CodeSize) -> Self {
        Word {
            log_n: c.log_n,
            k: c.k_deg(),
        }
    }

    pub fn repeated(c: &CodeSize, log_n: u32) -> Self {
        if log_n <= c.log_n {
            Word::of_code(c)
        } else if log_n >= 64 {
            Word {
                log_n: 63,
                k: u64::MAX,
            }
        } else {
            let sh = log_n - c.log_n;
            let k0 = c.k_deg();
            let k_rep = if sh >= 64 || k0 > (u64::MAX >> sh) {
                u64::MAX
            } else {
                k0 << sh
            };
            Word { log_n, k: k_rep }
        }
    }
}

pub fn rho_of_word(c: &Word) -> Bound {
    Bound::ratio(&Big::from_u64(c.k), &Big::from_u64(c.n()))
}

pub fn johnson_list(agree: &Bound, lambda: &Bound, bad: &mut bool) -> Big {
    let num = Bound::sub(agree, lambda);
    let sq = Bound::mul(agree, agree);
    let den = Bound::sub(&sq, lambda);
    let l = Bound::div(&num, &den);
    if l.bad {
        *bad = true;
        Big::from_u64(1)
    } else {
        let fl = l.hi.floor();
        if fl.overflow {
            *bad = true;
            Big::from_u64(1)
        } else {
            fl
        }
    }
}

pub fn johnson_count(c: &Word, rho: &Bound, delta: &Bound, m: u64) -> Bound {
    let two_m_plus_1 = Big::add(&Big::mul(&Big::from_u64(2), &Big::from_u64(m)), &Big::from_u64(1));
    let m_half = Bound::ratio(&two_m_plus_1, &Big::from_u64(2));
    let root = Bound::sqrt(rho);
    let t1 = Bound::mul(&Bound::from_u64(2), &Bound::pow(&m_half, 5));
    // Exact C++ left-associative parenthesization: (((3 * M) * delta) * rho) and ((3 * rho) * root)
    let t2 = Bound::mul(
        &Bound::mul(&Bound::mul(&Bound::from_u64(3), &m_half), delta),
        rho,
    );
    let num = Bound::add(&t1, &t2);
    let den = Bound::mul(&Bound::mul(&Bound::from_u64(3), rho), &root);
    let frac = Bound::div(&num, &den);
    let main_term = Bound::mul(&frac, &Bound::from_big(&Big::from_u64(c.n())));
    let tail = Bound::div(&m_half, &root);
    Bound::add(&main_term, &tail)
}

pub fn johnson_word(c: &Word, m: u64) -> Proximity {
    let rho = rho_of_word(c);
    let root = Bound::sqrt(&rho);
    let eta = Bound::div(&root, &Bound::from_big(&Big::from_u64(m)));
    let agree = Bound::add(&root, &eta);
    let delta = Bound::sub(&Bound::from_u64(1), &agree);
    let mut count = johnson_count(c, &rho, &delta, m);
    let mut bad = false;
    if m < 3 {
        bad = true;
    } else if c.k >= c.n() {
        bad = true;
    }
    let list = johnson_list(&agree, &rho, &mut bad);
    if bad {
        count = Bound::failed();
    }
    Proximity {
        agree,
        delta,
        eta,
        m,
        from_m: true,
        source: CountSource::Johnson,
        count,
        list,
    }
}

pub fn at_distance_word(c: &Word, agree: &Bound) -> Proximity {
    if agree.bad || c.k >= c.n() {
        return Proximity::failed();
    }
    let n_big = Big::from_u64(c.n());
    let d_big = Big::from_u64(c.n() - c.k);
    let n_b = Bound::from_big(&n_big);
    let d_b = Bound::from_big(&d_big);
    let rho = rho_of_word(c);
    let delta = Bound::sub(&Bound::from_u64(1), agree);
    if delta.bad {
        return Proximity::failed();
    }
    let errors = Bound::mul(&delta, &n_b).hi.floor();
    let three_err = Big::mul(&Big::from_u64(3), &errors);
    if Big::lt(&three_err, &d_big) {
        let count = Bound::from_big(&Big::add(&errors, &Big::from_u64(1)));
        Proximity {
            agree: agree.clone(),
            delta,
            eta: Bound::from_u64(0),
            m: 0,
            from_m: false,
            source: CountSource::Third,
            count,
            list: Big::from_u64(1),
        }
    } else {
        let root = Bound::sqrt(&rho);
        let eta = Bound::sub(agree, &root);
        let q = Bound::div(&root, &eta);
        if q.bad {
            return Proximity::failed();
        }
        let q_ceil = q.hi.ceil();
        if !q_ceil.fits_u64() {
            return Proximity::failed();
        }
        let q_u64 = q_ceil.to_u64();
        let m = if q_u64 >= 3 { q_u64 } else { 3 };
        let mut count = johnson_count(c, &rho, &delta, m);
        let mut bad = false;
        let two_delta_n = Bound::mul(&Bound::from_u64(2), &Bound::mul(&delta, &n_b));
        let list = if !surely_lt(&two_delta_n, &d_b) {
            johnson_list(agree, &rho, &mut bad)
        } else {
            Big::from_u64(1)
        };
        if bad {
            count = Bound::failed();
        }
        Proximity {
            agree: agree.clone(),
            delta,
            eta,
            m,
            from_m: false,
            source: CountSource::Johnson,
            count,
            list,
        }
    }
}

pub fn mca_error(x: &Proximity) -> Bound {
    Bound::div(&x.count, &Bound::from_big(&goldilocks_card_e()))
}

pub fn powers_error(rows: u64) -> Bound {
    let num = if rows > 0 { rows - 1 } else { 0 };
    Bound::ratio(&Big::from_u64(num), &goldilocks_card_e())
}

pub fn field_error(degree: u64) -> Bound {
    Bound::ratio(&Big::from_u64(degree), &goldilocks_card_e())
}

pub fn field_error_nonzero(degree: u64) -> Bound {
    let den = Big::sub(&goldilocks_card_e(), &Big::from_u64(1));
    Bound::ratio(&Big::from_u64(degree), &den)
}

pub fn sample_error(list: &Big, cube_bits: u32, answers: u32) -> Bound {
    let l2 = Big::mul(list, list);
    let half = Bound::div(&Bound::from_big(&l2), &Bound::from_u64(2));
    let base = if cube_bits >= 2 {
        field_error(cube_bits as u64)
    } else {
        field_error_nonzero(1)
    };
    Bound::mul(&half, &Bound::pow(&base, answers as u64))
}

pub fn positions_for(agree: &Bound, bits: u32, extra: &Bound, factor: u64) -> u64 {
    if factor == 0 {
        return 0;
    }
    let goal = Real::div(
        &Real::two_to(-(bits as i64)),
        &Real::from_u64(factor),
        Dir::Down,
    );
    if agree.bad
        || extra.bad
        || !Real::lt(&agree.hi, &Real::from_u64(1))
        || !Real::lt(&extra.hi, &goal)
    {
        return 0;
    }
    let mut hi: u64 = 1;
    let mut found = false;
    let mut overflowed = false;
    while !found && !overflowed {
        let lhs = Real::add(&Real::pow(agree.hi.clone(), hi, Dir::Up), &extra.hi, Dir::Up);
        if Real::le(&lhs, &goal) {
            found = true;
        } else {
            hi = sat_mul_u64(hi, 2);
            if hi > (1u64 << 32) {
                overflowed = true;
            }
        }
    }
    if overflowed {
        return 0;
    }
    let mut lo = hi / 2;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let lhs = Real::add(&Real::pow(agree.hi.clone(), mid, Dir::Up), &extra.hi, Dir::Up);
        if Real::le(&lhs, &goal) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

pub fn scope_positions(s: &Setting, scope: Scope, agree: &Bound, extra: &Bound) -> u64 {
    let w = work_bits_for(s, ErrorKind::Query, scope);
    let bits = if s.target > w { s.target - w } else { 0 };
    positions_for(agree, bits, extra, 1)
}

// ---- Groups & Analysis ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct GroupSize {
    pub main: CodeSize,
    pub mask: CodeSize,
    pub k: u32,
    pub h: u32,
    pub slots: u64,
    pub rule: Radius,
    pub m: u64,
}

impl GroupSize {
    pub fn empty() -> Self {
        GroupSize {
            main: CodeSize::empty(),
            mask: CodeSize::empty(),
            k: 0,
            h: 0,
            slots: 1,
            rule: Radius::Johnson,
            m: 0,
        }
    }

    pub fn has_mask(&self) -> bool {
        self.mask.ell != 0
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Analysis {
    pub at: Proximity,
    pub mask_at: Proximity,
    pub list: Big,
    pub has_fault: bool,
    pub with_mask: bool,
}

impl Analysis {
    pub fn is_bad(&self) -> bool {
        self.at.is_bad() || (self.with_mask && self.mask_at.is_bad())
    }
}

pub fn mask_rules(g: &GroupSize) -> bool {
    g.has_mask()
        && ((g.mask.k_deg() as u128) * (g.main.n() as u128)
            > (g.main.k_deg() as u128) * (g.mask.n() as u128))
}

pub fn shape_has_fault(g: &GroupSize) -> bool {
    if !g.has_mask() {
        return g.h != 0;
    }
    if g.mask.log_n > g.main.log_n {
        return true;
    }
    if g.h > g.k {
        return true;
    }
    if g.k > 0 && g.h == 0 && mask_rules(g) {
        return true;
    }
    false
}

pub fn analysis_at(g: &GroupSize, at_in: Proximity) -> Analysis {
    let mut at = at_in;
    let mut list = at.list.clone();
    let has_fault = shape_has_fault(g);
    if has_fault {
        at.count = Bound::failed();
    }
    let with_mask = g.has_mask();
    let mut mask_at = Proximity::failed();
    if with_mask {
        mask_at = at_distance_word(&Word::repeated(&g.mask, g.main.log_n), &at.agree);
        if Big::lt(&list, &mask_at.list) {
            list = mask_at.list.clone();
        }
        let is_third = match mask_at.source {
            CountSource::Third => true,
            CountSource::Johnson => false,
        };
        if !is_third {
            mask_at.count = Bound::add(&mask_at.count, &Bound::from_big(&mask_at.list));
        }
    }
    Analysis {
        at,
        mask_at,
        list,
        has_fault,
        with_mask,
    }
}

pub fn analysis_of_m(g: &GroupSize) -> Analysis {
    if !mask_rules(g) {
        return analysis_at(g, johnson_word(&Word::of_code(&g.main), g.m));
    }
    let mut z = johnson_word(&Word::repeated(&g.mask, g.main.log_n), g.m);
    let mut a = analysis_at(g, at_distance_word(&Word::of_code(&g.main), &z.agree));
    z.count = Bound::add(&z.count, &Bound::from_big(&z.list));
    a.mask_at = z;
    a
}

pub fn analysis_group(g: &GroupSize) -> Analysis {
    match g.rule {
        Radius::Johnson => analysis_of_m(g),
        Radius::At => {
            let agree = Bound::sub(
                &Bound::from_u64(1),
                &Bound::ratio(&Big::from_u64(g.m), &Big::from_u64(g.main.n())),
            );
            analysis_at(g, at_distance_word(&Word::of_code(&g.main), &agree))
        }
    }
}

pub fn fold_round_error(g: &GroupSize, a: &Analysis, j: u32) -> Bound {
    let mut e = Bound::add(&mca_error(&a.at), &Bound::mul(&Bound::from_big(&a.list), &field_error(2)));
    if g.has_mask() && j <= g.h {
        let m_term = Bound::mul(&Bound::from_u64(2), &mca_error(&a.mask_at));
        e = Bound::add(&e, &m_term);
    }
    e
}

pub fn base_error(g: &GroupSize, a: &Analysis) -> Bound {
    let mut e = Bound::add(&mca_error(&a.at), &Bound::mul(&Bound::from_big(&a.list), &field_error(1)));
    if g.has_mask() {
        e = Bound::add(&e, &mca_error(&a.mask_at));
    }
    e
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct GroupLoad {
    pub cube_bits: u32,
    pub messages: u64,
    pub batched_rows: u64,
}

pub fn goal_of(s: &Setting, kind: ErrorKind, scope: Scope) -> Real {
    let w = work_bits_for(s, kind, scope);
    Real::two_to((w as i64) - (s.target as i64))
}

pub fn group_holds(s: &Setting, scope: Scope, g: &GroupSize, load: &GroupLoad) -> bool {
    let a = analysis_group(g);
    if a.is_bad() {
        return false;
    }
    let worst = if g.k != 0 {
        fold_round_error(g, &a, 1)
    } else {
        base_error(g, &a)
    };
    if !Real::le(&worst.error(), &goal_of(s, ErrorKind::Closeness, scope)) {
        return false;
    }
    let samp = Bound::mul(
        &Bound::from_big(&Big::from_u64(load.messages)),
        &sample_error(&a.list, load.cube_bits, s.samples),
    );
    if !Real::le(&samp.error(), &goal_of(s, ErrorKind::Sample, scope)) {
        return false;
    }
    let fld = Bound::mul(
        &Bound::from_big(&a.list),
        &Bound::add(&powers_error(load.batched_rows), &field_error(1)),
    );
    Real::le(&fld.error(), &goal_of(s, ErrorKind::Field, scope))
}

pub fn group_of_m(shape: &GroupSize, m: u64) -> GroupSize {
    let mut g = *shape;
    g.m = m;
    g.rule = Radius::Johnson;
    g
}

/// Concrete `largest_m` for `size_group` (zero closures -> Aeneas-clean).
pub fn size_group(s: &Setting, scope: Scope, shape: &GroupSize, load: &GroupLoad) -> GroupSize {
    let limit: u64 = 1u64 << 40;
    let mut lo: u64 = 3;
    while lo < 67 && !group_holds(s, scope, &group_of_m(shape, lo), load) {
        lo += 1;
    }
    if lo == 67 {
        return group_of_m(shape, 0);
    }
    let mut hi = lo + 1;
    while hi < limit && group_holds(s, scope, &group_of_m(shape, hi), load) {
        lo = hi;
        hi = sat_mul_u64(hi, 2);
    }
    if hi >= limit {
        if group_holds(s, scope, &group_of_m(shape, limit), load) {
            return group_of_m(shape, limit);
        }
        hi = limit;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if group_holds(s, scope, &group_of_m(shape, mid), load) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    group_of_m(shape, lo)
}

pub fn positions_from_below(
    s: &Setting,
    scope: Scope,
    mut shape: GroupSize,
    load: &GroupLoad,
    extra: &Bound,
) -> u64 {
    shape.mask = CodeSize::empty();
    shape.h = 0;
    let g = size_group(s, scope, &shape, load);
    if group_holds(s, scope, &g, load) {
        scope_positions(s, scope, &analysis_group(&g).at.agree, extra)
    } else {
        0
    }
}

pub fn count_source_rank(c: CountSource) -> u32 {
    match c {
        CountSource::Third => 0,
        CountSource::Johnson => 1,
    }
}

pub fn weakest_source(a: &Analysis) -> CountSource {
    if a.with_mask && count_source_rank(a.mask_at.source) > count_source_rank(a.at.source) {
        a.mask_at.source
    } else {
        a.at.source
    }
}

pub fn pow2_at_least(x: u64) -> u64 {
    let b = ceil_log2(x);
    if b < 64 {
        1u64 << b
    } else {
        u64::MAX
    }
}

pub fn stage_cube_bits(g: &GroupSize) -> u32 {
    let a = g.k + ceil_log2(g.main.ell);
    let b = if g.has_mask() {
        g.h + ceil_log2(g.mask.ell)
    } else {
        0
    };
    if g.has_mask() {
        let mx = if a >= b { a } else { b };
        mx + 1
    } else {
        a
    }
}

// ---- Priced shapes & Round names (blocks/numbers/{plan,round_names}.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PricedCode {
    pub log_n: u32,
    pub ell: u64,
    pub r: u64,
}

impl PricedCode {
    pub fn zero() -> Self {
        PricedCode {
            log_n: 0,
            ell: 0,
            r: 0,
        }
    }

    pub fn from_code_size(c: &CodeSize) -> Self {
        PricedCode {
            log_n: c.log_n,
            ell: c.ell,
            r: c.r,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PricedGroup {
    pub main: PricedCode,
    pub mask: PricedCode,
    pub k: u32,
    pub h: u32,
    pub slots: u64,
    pub said: bool,
    pub rule: u32,
    pub m: u64,
}

impl PricedGroup {
    pub fn none() -> Self {
        PricedGroup {
            main: PricedCode::zero(),
            mask: PricedCode::zero(),
            k: 0,
            h: 0,
            slots: 1,
            said: false,
            rule: 0,
            m: 0,
        }
    }

    pub fn from_group(g: &GroupSize) -> Self {
        let rule = match g.rule {
            Radius::Johnson => 0,
            Radius::At => 1,
        };
        PricedGroup {
            main: PricedCode::from_code_size(&g.main),
            mask: if g.has_mask() {
                PricedCode::from_code_size(&g.mask)
            } else {
                PricedCode::zero()
            },
            k: g.k,
            h: g.h,
            slots: g.slots,
            said: true,
            rule,
            m: g.m,
        }
    }

    pub fn from_group_codes(g: &GroupSize) -> Self {
        let mut x = PricedGroup::from_group(g);
        x.k = 0;
        x.h = 0;
        x.slots = 1;
        x
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TableDistances {
    pub radius: u64,
    pub later_radius: u64,
    pub m_once: u64,
    pub m_later: u64,
}

impl TableDistances {
    pub fn zero() -> Self {
        TableDistances {
            radius: 0,
            later_radius: 0,
            m_once: 0,
            m_later: 0,
        }
    }

    pub fn eq_dist(&self, o: &TableDistances) -> bool {
        (self.radius == o.radius)
            & (self.later_radius == o.later_radius)
            & (self.m_once == o.m_once)
            & (self.m_later == o.m_later)
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum TableTest {
    Later,
    OneTime,
    Link,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PricedTable {
    pub code: PricedCode,
    pub v: u32,
    pub answers: u32,
    pub distances: TableDistances,
    pub said: bool,
    pub test: TableTest,
}

impl PricedTable {
    pub fn none() -> Self {
        PricedTable {
            code: PricedCode::zero(),
            v: 0,
            answers: 0,
            distances: TableDistances::zero(),
            said: false,
            test: TableTest::Later,
        }
    }

    pub fn from_table(t: &TableSize, test: TableTest) -> Self {
        PricedTable {
            code: PricedCode::from_code_size(&t.code),
            v: t.v,
            answers: t.answers,
            distances: t.distances,
            said: true,
            test,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TableSize {
    pub code: CodeSize,
    pub v: u32,
    pub answers: u32,
    pub distances: TableDistances,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct TableAnalysis {
    pub once: Proximity,
    pub later: Proximity,
}

pub fn analysis_table(t: &TableSize) -> TableAnalysis {
    if t.distances.m_once != 0 {
        let w = Word::of_code(&t.code);
        return TableAnalysis {
            once: johnson_word(&w, t.distances.m_once),
            later: johnson_word(&w, t.distances.m_later),
        };
    }
    let w = Word::of_code(&t.code);
    let share_once = Bound::ratio(&Big::from_u64(t.distances.radius), &Big::from_u64(t.code.n()));
    let share_later = Bound::ratio(
        &Big::from_u64(t.distances.later_radius),
        &Big::from_u64(t.code.n()),
    );
    TableAnalysis {
        once: at_distance_word(&w, &Bound::sub(&Bound::from_u64(1), &share_once)),
        later: at_distance_word(&w, &Bound::sub(&Bound::from_u64(1), &share_later)),
    }
}

pub fn table_admitted(t: &TableSize, a: &TableAnalysis) -> bool {
    if a.once.is_bad() || a.later.is_bad() || t.answers == 0 {
        return false;
    }
    if a.once.from_m && a.later.from_m {
        a.later.m <= a.once.m
    } else {
        surely_le(&a.later.delta, &a.once.delta)
    }
}

pub fn table_fold_error(t: &TableSize, at: &Proximity) -> Bound {
    let mut e = Bound::from_u64(0);
    let mut j: u32 = 0;
    while j < t.v {
        e = Bound::add(&e, &mca_error(at));
        j += 1;
    }
    Bound::add(&e, &Bound::mul(&Bound::from_big(&at.list), &field_error(t.v as u64)))
}

fn table_m_good(
    s: &Setting,
    t: &TableSize,
    scope: Scope,
    sharing: u64,
    point_variables: u32,
    with_record: bool,
    m: u64,
) -> bool {
    let x = johnson_word(&Word::of_code(&t.code), m);
    if x.is_bad() {
        return false;
    }
    let pt_base = Bound::mul(
        &Bound::from_big(&Big::from_u64(sharing)),
        &field_error(point_variables as u64),
    );
    let pt = Bound::add(&pt_base, &Bound::mul(&Bound::from_u64(2), &table_fold_error(t, &x)));
    if !Real::le(&pt.error(), &goal_of(s, ErrorKind::Closeness, scope)) {
        return false;
    }
    if with_record {
        let rec = sample_error(&x.list, ceil_log2(t.code.ell), t.answers);
        Real::le(&rec.error(), &Real::two_to(-(s.target as i64)))
    } else {
        true
    }
}

fn largest_m_table(
    s: &Setting,
    t: &TableSize,
    scope: Scope,
    sharing: u64,
    point_variables: u32,
    with_record: bool,
) -> u64 {
    let limit: u64 = 1u64 << 40;
    let mut lo: u64 = 3;
    while lo < 67 && !table_m_good(s, t, scope, sharing, point_variables, with_record, lo) {
        lo += 1;
    }
    if lo == 67 {
        return 0;
    }
    let mut hi = lo + 1;
    while hi < limit && table_m_good(s, t, scope, sharing, point_variables, with_record, hi) {
        lo = hi;
        hi = sat_mul_u64(hi, 2);
    }
    if hi >= limit {
        if table_m_good(s, t, scope, sharing, point_variables, with_record, limit) {
            return limit;
        }
        hi = limit;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if table_m_good(s, t, scope, sharing, point_variables, with_record, mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

pub fn size_recorded_table(
    s: &Setting,
    t: &mut TableSize,
    requests: u64,
    point_variables: u32,
) -> bool {
    let m_once = largest_m_table(s, t, Scope::Once, 1, point_variables, true);
    let m_shared = largest_m_table(s, t, Scope::Shared, requests, point_variables, false);
    let m_later = if m_once <= m_shared { m_once } else { m_shared };
    if m_later == 0 {
        return false;
    }
    t.distances.m_once = m_once;
    t.distances.m_later = m_later;
    true
}

// ---- RoundName (30 protocol round names from round_names.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum RoundName {
    SendSeed,
    SendAnswer,
    Bat,
    BatSigma,
    Split,
    PscEpsilon,
    PscRound,
    PscY,
    PscValues,
    Zero,
    Line,
    LkpShift,
    Join,
    Lkp,
    Rng,
    FoldEpsilon,
    FoldRound,
    Loc,
    Cs,
    BaseLambda,
    Base,
    Seal,
    Last,
    Reply,
    Record,
    LinPoint,
    LinZeta,
    LinkPoint,
    Link,
    LinkPhi,
}

const ROUND_NAMES_BLOB: [u8; 229] = *b"SEND seed\nSEND answer\nBAT\nBAT-sigma\nSPLIT\nPSC epsilon\nPSC round\nPSC Y\nPSC values\nZERO\nLINE\nLKP shift\nJOIN\nLKP\nRNG\nFOLD epsilon\nFOLD round\nLOC\nCS\nBASE lambda\nBASE\nSEAL\nLAST\nREPLY\nRECORD\nLIN point\nLIN zeta\nLINK point\nLINK\nLINK phi\n";

pub fn round_name_index(name: RoundName) -> usize {
    match name {
        RoundName::SendSeed => 0,
        RoundName::SendAnswer => 1,
        RoundName::Bat => 2,
        RoundName::BatSigma => 3,
        RoundName::Split => 4,
        RoundName::PscEpsilon => 5,
        RoundName::PscRound => 6,
        RoundName::PscY => 7,
        RoundName::PscValues => 8,
        RoundName::Zero => 9,
        RoundName::Line => 10,
        RoundName::LkpShift => 11,
        RoundName::Join => 12,
        RoundName::Lkp => 13,
        RoundName::Rng => 14,
        RoundName::FoldEpsilon => 15,
        RoundName::FoldRound => 16,
        RoundName::Loc => 17,
        RoundName::Cs => 18,
        RoundName::BaseLambda => 19,
        RoundName::Base => 20,
        RoundName::Seal => 21,
        RoundName::Last => 22,
        RoundName::Reply => 23,
        RoundName::Record => 24,
        RoundName::LinPoint => 25,
        RoundName::LinZeta => 26,
        RoundName::LinkPoint => 27,
        RoundName::Link => 28,
        RoundName::LinkPhi => 29,
    }
}

pub fn write_round_name(w: &mut PublicWriter, name: RoundName) {
    let idx = round_name_index(name);
    let mut cur: usize = 0;
    let mut pos: usize = 0;
    let total = ROUND_NAMES_BLOB.len();
    while cur < idx && pos < total {
        if ROUND_NAMES_BLOB[pos] == b'\n' {
            cur += 1;
        }
        pos += 1;
    }
    let start = pos;
    let mut len: usize = 0;
    let mut done = false;
    while !done && start + len < total {
        if ROUND_NAMES_BLOB[start + len] == b'\n' {
            done = true;
        } else {
            len += 1;
        }
    }
    w.put_u64(len as u64);
    let mut k: usize = 0;
    while k < len {
        w.buf.push(ROUND_NAMES_BLOB[start + k]);
        k += 1;
    }
}

pub fn round_kind_of_name(name: RoundName) -> RoundKind {
    match name {
        RoundName::SendSeed => RoundKind::Seed,
        RoundName::SendAnswer => RoundKind::Empty,
        RoundName::Bat => RoundKind::Algebraic,
        RoundName::BatSigma => RoundKind::Algebraic,
        RoundName::Split => RoundKind::Empty,
        RoundName::PscEpsilon => RoundKind::Epsilon,
        RoundName::PscRound => RoundKind::Algebraic,
        RoundName::PscY => RoundKind::Algebraic,
        RoundName::PscValues => RoundKind::Empty,
        RoundName::Zero => RoundKind::Algebraic,
        RoundName::Line => RoundKind::Algebraic,
        RoundName::LkpShift => RoundKind::Algebraic,
        RoundName::Join => RoundKind::Algebraic,
        RoundName::Lkp => RoundKind::Algebraic,
        RoundName::Rng => RoundKind::Bits,
        RoundName::FoldEpsilon => RoundKind::Epsilon,
        RoundName::FoldRound => RoundKind::Algebraic,
        RoundName::Loc => RoundKind::Positions,
        RoundName::Cs => RoundKind::Positions,
        RoundName::BaseLambda => RoundKind::Algebraic,
        RoundName::Base => RoundKind::Positions,
        RoundName::Seal => RoundKind::Seal,
        RoundName::Last => RoundKind::Empty,
        RoundName::Reply => RoundKind::Empty,
        RoundName::Record => RoundKind::Record,
        RoundName::LinPoint => RoundKind::Algebraic,
        RoundName::LinZeta => RoundKind::Algebraic,
        RoundName::LinkPoint => RoundKind::Algebraic,
        RoundName::Link => RoundKind::Positions,
        RoundName::LinkPhi => RoundKind::Algebraic,
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Priced {
    Nothing,
    SettingAlone,
    TheRoundItself,
    AsSaid,
    OnTheCallersWord,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct PlanRound {
    pub name: RoundName,
    pub kind: RoundKind,
    pub why: ErrorKind,
    pub scope: Scope,
    pub error: Real,
    pub rests: CountSource,
    pub work_bits: u32,
    pub count: u64,
    pub message_bytes: u64,
    pub roots: u32,
    pub answers: u32,
    pub draw_e: u64,
    pub draw_nonzero: u64,
    pub draw_positions: u64,
    pub log_n: u32,
    pub draw_trits: u64,
    pub rows: u64,
    pub first_list: u64,
    pub group: PricedGroup,
    pub table: PricedTable,
    pub combinations: u64,
    pub sharing: u64,
    pub priced: Priced,
    pub scalar_count: u64,
}

impl PlanRound {
    pub fn empty(name: RoundName) -> Self {
        PlanRound {
            name,
            kind: RoundKind::Empty,
            why: ErrorKind::Zero,
            scope: Scope::Request,
            error: Real::zero(),
            rests: CountSource::Johnson,
            work_bits: 0,
            count: 1,
            message_bytes: 0,
            roots: 0,
            answers: 0,
            draw_e: 0,
            draw_nonzero: 0,
            draw_positions: 0,
            log_n: 0,
            draw_trits: 0,
            rows: 0,
            first_list: 0,
            group: PricedGroup::none(),
            table: PricedTable::none(),
            combinations: 0,
            sharing: 0,
            priced: Priced::Nothing,
            scalar_count: 0,
        }
    }

    pub fn says(&self) -> bool {
        (self.rows != 0)
            | (self.first_list != 0)
            | self.group.said
            | self.table.said
            | (self.combinations != 0)
            | (self.sharing != 0)
    }

    pub fn word_fault(&self) -> bool {
        let on_word = match self.priced {
            Priced::OnTheCallersWord => true,
            _ => false,
        };
        if (self.draw_positions != 0 || self.draw_trits != 0) && self.error.is_zero() && !on_word {
            return true;
        }
        let is_nothing = match self.priced {
            Priced::Nothing => true,
            _ => false,
        };
        if is_nothing && !self.error.is_zero() {
            return true;
        }
        let is_self = match self.priced {
            Priced::SettingAlone | Priced::TheRoundItself => true,
            _ => false,
        };
        if is_self && self.says() {
            return true;
        }
        let is_as_said = match self.priced {
            Priced::AsSaid => true,
            _ => false,
        };
        if is_as_said && !self.says() {
            return true;
        }
        false
    }
}

// ---- Plan & Planned (blocks/numbers/plan.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum PlanError {
    None,
    Refused,
    AboveTarget,
    WordFault,
    TwoDistances,
    TooManyRounds,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct TreeSize {
    pub log_n: u32,
    pub leaf_bytes: u64,
    pub one_list: bool,
    pub one_list_id: u64,
    pub from_another_chain: bool,
}

impl TreeSize {
    pub fn plain(log_n: u32, leaf_bytes: u64) -> Self {
        TreeSize {
            log_n,
            leaf_bytes,
            one_list: false,
            one_list_id: 0,
            from_another_chain: false,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Plan {
    pub set: Setting,
    pub rounds: Vec<PlanRound>,
    pub one_list_opened: Vec<u64>,
    pub next_one_list_id: u64,
    pub refused: bool,
    pub scope: Scope,
    pub open_bytes: u64,
    pub open_roots: u32,
    pub open_answers: u32,
    pub open_scalars: u64,
}

impl Plan {
    pub fn new(set: Setting, scope: Scope) -> Self {
        Plan {
            set,
            rounds: Vec::new(),
            one_list_opened: Vec::new(),
            next_one_list_id: 1,
            refused: false,
            scope,
            open_bytes: 0,
            open_roots: 0,
            open_answers: 0,
            open_scalars: 0,
        }
    }

    pub fn refuse(&mut self) {
        self.refused = true;
    }

    pub fn alloc_one_list_id(&mut self) -> u64 {
        let id = self.next_one_list_id;
        self.next_one_list_id = self.next_one_list_id.saturating_add(1);
        id
    }

    pub fn mark_one_list_opened(&mut self, id: u64) -> bool {
        let mut i: usize = 0;
        let mut seen = false;
        while i < self.one_list_opened.len() && !seen {
            if self.one_list_opened[i] == id {
                seen = true;
            }
            i += 1;
        }
        if seen {
            false
        } else {
            self.one_list_opened.push(id);
            true
        }
    }

    pub fn send_scalars(&mut self, n: u64) {
        if n != 0 {
            let bytes = sat_mul_u64(n, self.set.e_bytes as u64);
            self.open_bytes = self.open_bytes.saturating_add(bytes);
            self.open_scalars = self.open_scalars.saturating_add(n);
        }
    }

    pub fn send_answers(&mut self, n: u64) {
        if n != 0 {
            let bytes = sat_mul_u64(n, self.set.e_bytes as u64);
            self.open_bytes = self.open_bytes.saturating_add(bytes);
            self.open_answers = self.open_answers.saturating_add(n as u32);
        }
    }

    pub fn send_roots(&mut self, count: u32) {
        if count != 0 {
            let bytes = sat_mul_u64(count as u64, self.set.digest_bytes as u64);
            self.open_bytes = self.open_bytes.saturating_add(bytes);
            self.open_roots = self.open_roots.saturating_add(count);
        }
    }

    pub fn close_none(&mut self, name: RoundName) {
        if self.open_roots != 0 {
            self.refuse();
        }
        if self.rounds.len() >= MAX_PLAN_ROUNDS {
            self.refuse();
            return;
        }
        let mut r = PlanRound::empty(name);
        r.kind = RoundKind::Empty;
        r.scope = self.scope;
        r.message_bytes = self.open_bytes;
        r.answers = self.open_answers;
        r.scalar_count = self.open_scalars;
        self.open_bytes = 0;
        self.open_answers = 0;
        self.open_scalars = 0;
        if !(round_kind_of_name(name) == r.kind) {
            self.refuse();
        }
        self.rounds.push(r);
    }

    pub fn close(
        &mut self,
        name: RoundName,
        kind: RoundKind,
        why: ErrorKind,
        error: &Bound,
        priced: Priced,
        mut r: PlanRound,
    ) -> u32 {
        if error.bad {
            self.refuse();
        }
        r.name = name;
        r.kind = kind;
        r.why = why;
        r.scope = self.scope;
        r.error = error.error();
        r.priced = priced;
        r.work_bits = work_bits_for(&self.set, why, self.scope);
        let is_seal = match kind {
            RoundKind::Seal => true,
            _ => false,
        };
        if is_seal && r.work_bits != 0 {
            self.refuse();
        }
        if r.work_bits >= self.set.target
            || (r.work_bits != 0 && r.work_bits + 6 > 8 * self.set.nonce_bytes)
        {
            self.refuse();
        }
        r.message_bytes = self.open_bytes;
        r.roots = self.open_roots;
        r.answers = self.open_answers;
        r.scalar_count = self.open_scalars;
        self.open_bytes = 0;
        self.open_roots = 0;
        self.open_answers = 0;
        self.open_scalars = 0;
        if !(round_kind_of_name(name) == kind) {
            self.refuse();
        }
        let wb = r.work_bits;
        if self.rounds.len() >= MAX_PLAN_ROUNDS {
            self.refuse();
        } else {
            self.rounds.push(r);
        }
        wb
    }

    pub fn enter_round(&mut self, r: PlanRound) {
        if !(round_kind_of_name(r.name) == r.kind) {
            self.refuse();
        }
        if self.rounds.len() >= MAX_PLAN_ROUNDS {
            self.refuse();
        } else {
            self.rounds.push(r);
        }
    }

    pub fn finish(self) -> Planned {
        let mut refused = self.refused;
        if self.open_bytes != 0 || self.open_roots != 0 || self.open_answers != 0 {
            refused = true;
        }
        Planned::from_data(self.set, self.rounds, refused)
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Planned {
    pub set: Setting,
    pub rounds: Vec<PlanRound>,
    pub err: PlanError,
    pub needs_work: bool,
}

pub fn capped_draw_unit() -> Real {
    let p = goldilocks_p_big();
    let two64 = Big::two_to(64);
    let diff = Big::sub(&two64, &p);
    let ratio = Bound::ratio(&diff, &two64);
    Bound::mul(&Bound::from_u64(3), &Bound::pow(&ratio, DRAW_TRIES_U64)).error()
}

pub fn whole_round_error(r: &PlanRound, unit: &Real) -> Real {
    if r.draw_e == 0 {
        return r.error.clone();
    }
    let extra_e = r
        .draw_e
        .saturating_add(sat_mul_u64(NONZERO_TRIES_U64 - 1, r.draw_nonzero));
    let mut e = Real::add(&r.error, &Real::mul(unit, &Real::from_u64(extra_e), Dir::Up), Dir::Up);
    if r.draw_nonzero != 0 {
        let inv_e2 = Bound::div(
            &Bound::from_u64(1),
            &Bound::pow(&Bound::from_big(&goldilocks_card_e()), NONZERO_TRIES_U64),
        )
        .error();
        e = Real::add(
            &e,
            &Real::mul(&inv_e2, &Real::from_u64(r.draw_nonzero), Dir::Up),
            Dir::Up,
        );
    }
    e
}

fn check_two_distances(rounds: &[PlanRound]) -> bool {
    let mut seen: Vec<([u64; 6], u32, u64)> = Vec::new();
    let mut i: usize = 0;
    let mut ok_flag = true;
    while i < rounds.len() && ok_flag {
        let g = &rounds[i].group;
        if g.said {
            let key: [u64; 6] = [
                g.main.log_n as u64,
                g.main.ell,
                g.main.r,
                g.mask.log_n as u64,
                g.mask.ell,
                g.mask.r,
            ];
            let mut j: usize = 0;
            let mut found = false;
            while j < seen.len() && !found {
                let k = &seen[j].0;
                if k[0] == key[0]
                    && k[1] == key[1]
                    && k[2] == key[2]
                    && k[3] == key[3]
                    && k[4] == key[4]
                    && k[5] == key[5]
                {
                    found = true;
                    if seen[j].1 != g.rule || seen[j].2 != g.m {
                        ok_flag = false;
                    }
                }
                j += 1;
            }
            if !found {
                seen.push((key, g.rule, g.m));
            }
        }
        i += 1;
    }
    ok_flag
}

impl Planned {
    pub fn from_data(set: Setting, rounds: Vec<PlanRound>, refused: bool) -> Self {
        if refused {
            return Planned {
                set,
                rounds,
                err: PlanError::Refused,
                needs_work: false,
            };
        }
        let unit = capped_draw_unit();
        let bare_target = Real::two_to(-(set.target as i64));
        let mut needs_work = false;
        let mut err = PlanError::None;
        let mut i: usize = 0;
        while i < rounds.len() && err == PlanError::None {
            let r = &rounds[i];
            let we = whole_round_error(r, &unit);
            let limit = Real::two_to((r.work_bits as i64) - (set.target as i64));
            if !Real::le(&we, &limit) {
                err = PlanError::AboveTarget;
            } else if r.word_fault() {
                err = PlanError::WordFault;
            } else if r.work_bits > 0 && !Real::le(&we, &bare_target) {
                needs_work = true;
            }
            i += 1;
        }
        if err == PlanError::None && !check_two_distances(&rounds) {
            err = PlanError::TwoDistances;
        }
        Planned {
            set,
            rounds,
            err,
            needs_work,
        }
    }

    pub fn holds(&self) -> bool {
        self.err == PlanError::None
    }

    pub fn lists_of(&self) -> Vec<u64> {
        let mut t: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < self.rounds.len() {
            let is_pos = match self.rounds[i].kind {
                RoundKind::Positions => true,
                _ => false,
            };
            if is_pos {
                t.push(self.rounds[i].draw_positions);
            }
            i += 1;
        }
        t
    }

    pub fn total_scalars(&self) -> u64 {
        let mut total: u64 = 0;
        let mut i: usize = 0;
        while i < self.rounds.len() {
            total = total.saturating_add(self.rounds[i].scalar_count);
            i += 1;
        }
        total
    }

    /// Serialize `Plan` into `PublicWriter` bit-for-bit identically to `Binder::write_plan`
    /// (`blocks/chain/public.h:279-290`).
    pub fn write_to_binder(&self, w: &mut PublicWriter) {
        w.put_u64(BLK_FIELD_GOLDILOCKS);
        w.put_u64(BLK_HASH_BLAKE2B);
        w.put_u64(self.set.salt_bytes);
        w.put_u64(self.set.nonce_bytes as u64);
        w.put_u64(0); // position_bytes
        w.put_u64(self.set.samples as u64);
        w.put_u64(1); // saved_coefficient = true
        w.put_u64(self.rounds.len() as u64);
        let mut i: usize = 0;
        while i < self.rounds.len() {
            let r = &self.rounds[i];
            write_round_name(w, r.name);
            w.put_u64(r.count);
            w.put_u64(r.work_bits as u64);
            w.put_u64(r.message_bytes);
            w.put_u64(r.roots as u64);
            w.put_u64(r.answers as u64);
            w.put_u64(r.draw_e);
            w.put_u64(r.draw_nonzero);
            w.put_u64(r.draw_positions);
            w.put_u64(r.log_n as u64);
            w.put_u64(r.draw_trits);
            w.put_u64(r.rows);
            i += 1;
        }
    }
}

// ---- Stage solving (blocks/numbers/blocks.h & frame/derive.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Stage {
    pub g: GroupSize,
    pub t: u64,
    pub r_ood: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct TestSizes {
    pub group: GroupSize,
    pub t: u64,
    pub stages: Vec<Stage>,
}

impl TestSizes {
    pub fn empty() -> Self {
        TestSizes {
            group: GroupSize::empty(),
            t: 0,
            stages: Vec::new(),
        }
    }
}

/// Solve `x.group` and `x.t` where `draws(t) = t` (`solve_group` with `once`).
pub fn solve_group_once(
    s: &Setting,
    scope: Scope,
    load: &GroupLoad,
    x: &mut TestSizes,
) -> bool {
    let shape = x.group;
    let margin = Bound::from_real(Real::two_to(-(s.target as i64) - 30));
    let mut turn: u32 = 0;
    let mut settled = false;
    let mut failed = false;
    while turn < 32 && !settled && !failed {
        let mut g = shape;
        g.main.r = s.tail_for(x.t);
        g.mask.r = s.tail_for(x.t);
        if g.main.dim() > g.main.n() || g.mask.dim() > g.mask.n() {
            failed = true;
        } else {
            x.group = size_group(s, scope, &g, load);
            let serves = group_holds(s, scope, &x.group, load);
            let a = analysis_group(&x.group);
            let t = if serves {
                scope_positions(s, scope, &a.at.agree, &margin)
            } else if a.has_fault {
                positions_from_below(s, scope, g, load, &margin)
            } else {
                0
            };
            if (!serves && t <= x.t) || t == 0 {
                failed = true;
            } else if t <= x.t {
                settled = true;
            } else {
                x.t = t;
            }
        }
        turn += 1;
    }
    settled && !failed
}

pub fn solve_stages(
    s: &Setting,
    scope: Scope,
    first: &GroupSize,
    first_t: u64,
    choices: &[StageChoice],
) -> Option<Vec<Stage>> {
    if choices.len() == 0 || first.k == 0 {
        return None;
    }
    let mut st: Vec<Stage> = Vec::new();
    st.push(Stage {
        g: *first,
        t: first_t,
        r_ood: 0,
    });
    let margin = Bound::from_real(Real::two_to(-(s.target as i64) - 30));
    let mut i: usize = 0;
    let mut ok_flag = true;
    while i < choices.len() && ok_flag {
        let o = st[st.len() - 1].g;
        let c = choices[i];
        let is_last = i + 1 == choices.len();
        let mut bad_kh = false;
        if c.h > c.k {
            bad_kh = true;
        } else if c.k > 32 {
            bad_kh = true;
        } else if is_last {
            if c.k != 0 {
                bad_kh = true;
            }
        } else if c.k == 0 {
            bad_kh = true;
        }
        if bad_kh {
            ok_flag = false;
        } else {
            let step = 1u64 << c.k;
            let o_total = sat_mul_u64(o.main.ell, o.slots);
            if (o_total % step) != 0 {
                ok_flag = false;
            } else {
                let mut n = Stage {
                    g: GroupSize::empty(),
                    t: 0,
                    r_ood: 0,
                };
                n.g.k = c.k;
                n.g.h = c.h;
                n.g.main.log_n = c.log_n;
                n.g.main.over_e = true;
                n.g.main.ell = o_total >> c.k;
                n.g.mask.log_n = c.mask_log_n;
                n.g.mask.over_e = true;
                let carried = sat_mul_u64(2, o.mask.ell)
                    .saturating_add(sat_mul_u64(o.main.r, o.slots))
                    .saturating_add(sat_mul_u64(2, o.mask.r));
                let own_fold = if c.k != 0 {
                    (2 * c.k + 1 - c.h) as u64
                } else {
                    1
                };
                let h_pow = 1u64 << c.h;
                let needed = (carried
                    .saturating_add(s.samples as u64)
                    .saturating_add(h_pow - 1))
                    >> c.h;
                let m1 = pow2_at_least(needed);
                let m2 = pow2_at_least(own_fold);
                n.g.mask.ell = if m1 >= m2 { m1 } else { m2 };
                n.r_ood = (n.g.mask.ell << c.h).saturating_sub(carried);

                let mut t: u64 = 0;
                let mut turn: u32 = 0;
                let mut settled = false;
                while turn < 32 && !settled && ok_flag {
                    n.g.main.r = s.tail_for(t);
                    n.g.mask.r = s.tail_for(t);
                    if n.g.main.dim() > n.g.main.n() || n.g.mask.dim() > n.g.mask.n() {
                        ok_flag = false;
                    } else {
                        let o_r_max = if o.main.r >= 1024 { o.main.r } else { 1024 };
                        let load = GroupLoad {
                            cube_bits: stage_cube_bits(&n.g),
                            messages: 1,
                            batched_rows: 4u64.saturating_add(sat_mul_u64(3, o_r_max)),
                        };
                        let shape = n.g;
                        n.g = size_group(s, scope, &shape, &load);
                        let serves = group_holds(s, scope, &n.g, &load);
                        let a = analysis_group(&n.g);
                        let t2 = if serves {
                            scope_positions(s, scope, &a.at.agree, &margin)
                        } else if a.has_fault {
                            positions_from_below(s, scope, shape, &load, &margin)
                        } else {
                            0
                        };
                        if !serves && t2 <= t {
                            ok_flag = false;
                        } else if t2 <= t {
                            settled = true;
                        } else {
                            t = t2;
                        }
                    }
                    turn += 1;
                }
                if !settled {
                    ok_flag = false;
                } else {
                    n.t = t;
                    st.push(n);
                }
            }
        }
        i += 1;
    }
    if ok_flag {
        Some(st)
    } else {
        None
    }
}

// ---- Protocol round planners (blocks/numbers/blocks.h) ----

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct SampleSize {
    pub cube_bits: u32,
    pub g1: GroupSize,
    pub has_g2: bool,
    pub g2: GroupSize,
}

impl SampleSize {
    pub fn one(cube_bits: u32, g: GroupSize) -> Self {
        SampleSize {
            cube_bits,
            g1: g,
            has_g2: false,
            g2: GroupSize::empty(),
        }
    }

    pub fn two(cube_bits: u32, g1: GroupSize, g2: GroupSize) -> Self {
        SampleSize {
            cube_bits,
            g1,
            has_g2: true,
            g2,
        }
    }
}

fn analysis_in_plan(p: &mut Plan, g: &GroupSize) -> Analysis {
    let a = analysis_group(g);
    if a.is_bad() {
        p.refuse();
    }
    a
}

fn list_of_sample(p: &mut Plan, ss: &SampleSize) -> Big {
    let mut list = analysis_in_plan(p, &ss.g1).list;
    if ss.has_g2 {
        let l2 = analysis_in_plan(p, &ss.g2).list;
        if Big::lt(&list, &l2) {
            list = l2;
        }
    }
    list
}

pub fn plan_open(p: &mut Plan, tr: &TreeSize) {
    if tr.one_list {
        if tr.from_another_chain {
            p.refuse();
        }
        if !p.mark_one_list_opened(tr.one_list_id) {
            p.refuse();
        }
    }
}

pub fn plan_send(p: &mut Plan, o: &[SampleSize], roots: u32, answer_round: bool) {
    p.send_roots(roots);
    let mut e = Bound::from_u64(0);
    let mut cube: u32 = 0;
    let mut i: usize = 0;
    while i < o.len() {
        let l = list_of_sample(p, &o[i]);
        let se = sample_error(&l, o[i].cube_bits, p.set.samples);
        e = Bound::add(&e, &se);
        if o[i].cube_bits > cube {
            cube = o[i].cube_bits;
        }
        i += 1;
    }
    let mut r = PlanRound::empty(RoundName::SendSeed);
    r.draw_e = sat_mul_u64(p.set.samples as u64, (cube as u64) + 1);
    r.draw_nonzero = p.set.samples as u64;
    p.close(
        RoundName::SendSeed,
        RoundKind::Seed,
        ErrorKind::Sample,
        &e,
        Priced::OnTheCallersWord,
        r,
    );
    p.send_answers(sat_mul_u64(p.set.samples as u64, o.len() as u64));
    if answer_round {
        p.close_none(RoundName::SendAnswer);
    }
}

pub fn plan_bat(p: &mut Plan, g: &GroupSize, rows: u64) {
    let a = analysis_in_plan(p, g);
    let e = Bound::mul(&Bound::from_big(&a.list), &powers_error(rows));
    let mut r = PlanRound::empty(RoundName::Bat);
    r.draw_e = 1;
    r.rows = rows;
    p.close(
        RoundName::Bat,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &e,
        Priced::OnTheCallersWord,
        r,
    );
}

pub fn plan_bat_sigma(p: &mut Plan, rows: u64) {
    let e = powers_error(rows);
    let mut r = PlanRound::empty(RoundName::BatSigma);
    r.draw_e = 1;
    r.rows = rows;
    p.close(
        RoundName::BatSigma,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &e,
        Priced::AsSaid,
        r,
    );
}

pub fn plan_split(p: &mut Plan) {
    p.send_scalars(1);
    p.close_none(RoundName::Split);
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct PscSize {
    pub degree: Vec<u32>,
    pub degree_y: u32,
    pub values: u32,
    pub with_y: bool,
}

impl PscSize {
    pub fn product_step(vars: usize) -> Self {
        PscSize {
            degree: repeat_u32(3, vars),
            degree_y: 2,
            values: 2,
            with_y: true,
        }
    }
}

pub fn plan_psc(p: &mut Plan, x: &PscSize) {
    p.send_scalars(1);
    let mut r_eps = PlanRound::empty(RoundName::PscEpsilon);
    r_eps.draw_e = 1;
    p.close(
        RoundName::PscEpsilon,
        RoundKind::Epsilon,
        ErrorKind::Field,
        &field_error(1),
        Priced::SettingAlone,
        r_eps,
    );
    let mut j: usize = 0;
    while j < x.degree.len() {
        let deg = x.degree[j];
        let coeff_count = deg.saturating_sub(1) as u64;
        p.send_scalars(coeff_count);
        let mut rr = PlanRound::empty(RoundName::PscRound);
        rr.draw_e = 1;
        p.close(
            RoundName::PscRound,
            RoundKind::Algebraic,
            ErrorKind::Field,
            &field_error(deg.saturating_sub(1) as u64),
            Priced::TheRoundItself,
            rr,
        );
        j += 1;
    }
    if !x.with_y {
        return;
    }
    p.send_scalars(x.degree_y as u64);
    let mut ry = PlanRound::empty(RoundName::PscY);
    ry.draw_e = 1;
    ry.draw_nonzero = 1;
    p.close(
        RoundName::PscY,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error_nonzero(x.degree_y as u64),
        Priced::TheRoundItself,
        ry,
    );
    p.send_scalars(x.values as u64);
    p.close_none(RoundName::PscValues);
}

pub fn plan_zero(p: &mut Plan, variables: u32) {
    let mut r = PlanRound::empty(RoundName::Zero);
    r.draw_e = variables as u64;
    p.close(
        RoundName::Zero,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(variables as u64),
        Priced::TheRoundItself,
        r,
    );
}

pub fn plan_line(p: &mut Plan) {
    let mut r = PlanRound::empty(RoundName::Line);
    r.draw_e = 1;
    p.close(
        RoundName::Line,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(1),
        Priced::SettingAlone,
        r,
    );
}

pub fn plan_shift(p: &mut Plan, union_entries: u64) {
    let mut r = PlanRound::empty(RoundName::LkpShift);
    r.draw_e = 1;
    p.close(
        RoundName::LkpShift,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(union_entries),
        Priced::OnTheCallersWord,
        r,
    );
}

pub fn plan_join(p: &mut Plan, variables: u32) {
    let mut r = PlanRound::empty(RoundName::Join);
    r.draw_e = variables as u64;
    p.close(
        RoundName::Join,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(variables as u64),
        Priced::TheRoundItself,
        r,
    );
}

pub fn plan_lkp(p: &mut Plan, keys_log: u32) {
    let p2 = Big::two_to(keys_log as usize);
    let num = Big::sub(&p2, &Big::from_u64(1));
    let e = if num.overflow {
        Bound::failed()
    } else {
        Bound::ratio(&num, &goldilocks_card_e())
    };
    let mut r = PlanRound::empty(RoundName::Lkp);
    r.draw_e = 1;
    p.close(
        RoundName::Lkp,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &e,
        Priced::OnTheCallersWord,
        r,
    );
}

pub fn plan_product_tree(p: &mut Plan, levels: u32, more: u32) {
    let mut l: u32 = 0;
    while l < levels {
        let x = PscSize::product_step((l + more) as usize);
        plan_psc(p, &x);
        plan_line(p);
        l += 1;
    }
}

pub fn plan_batt(p: &mut Plan, rows: u64, k_col: u32) {
    plan_bat_sigma(p, rows);
    let x = PscSize {
        degree: repeat_u32(3, k_col as usize),
        degree_y: 2,
        values: 2,
        with_y: false,
    };
    plan_psc(p, &x);
}

pub fn plan_member_rows(p: &mut Plan, rows: u64, k_col: u32) {
    if rows > 1 {
        plan_batt(p, rows, k_col);
    }
}

pub fn plan_lookup_wf(p: &mut Plan, d: u32, mu: u32, live: u32, parts: &[u32]) {
    let slots = 1u64 << (if mu < 6 { mu } else { 6 });
    let w = if live != 0 { live as u64 } else { slots };
    let mut keys = Big::zero();
    let mut i: usize = 0;
    while i < parts.len() {
        keys = Big::add(&keys, &Big::two_to(parts[i] as usize));
        i += 1;
    }
    let w_pow = Big::two_to(w as usize);
    let max_sum = Big::mul(
        &Big::two_to(d as usize),
        &Big::sub(&w_pow, &Big::from_u64(1)),
    );
    if mu < 1
        || mu > 6
        || w < 2
        || w > slots
        || keys.overflow
        || w_pow.overflow
        || max_sum.overflow
        || !Big::lt(&keys, &w_pow)
        || !Big::lt(&max_sum, &goldilocks_p_big())
    {
        p.refuse();
        return;
    }
    let lkp_e = Bound::ratio(&Big::sub(&keys, &Big::from_u64(1)), &goldilocks_card_e());
    let mut rl = PlanRound::empty(RoundName::Lkp);
    rl.draw_e = 1;
    p.close(
        RoundName::Lkp,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &lkp_e,
        Priced::OnTheCallersWord,
        rl,
    );
    let mut j: u64 = 0;
    while j + 1 < w {
        let step = PscSize {
            degree: Vec::new(),
            degree_y: 3,
            values: if j != 0 { 2 } else { 3 },
            with_y: true,
        };
        plan_psc(p, &step);
        j += 1;
    }
    let mut pi: usize = 0;
    while pi + 1 < parts.len() {
        let step = PscSize {
            degree: Vec::new(),
            degree_y: 2,
            values: 2,
            with_y: true,
        };
        plan_psc(p, &step);
        pi += 1;
    }
    plan_join(p, mu);
    let mut vi: usize = 0;
    while vi < parts.len() {
        plan_product_tree(p, parts[vi], 0);
        vi += 1;
    }
    plan_product_tree(p, d, mu);
    let mut leaves_deg: Vec<u32> = repeat_u32(3, d as usize);
    let mut mi: u32 = 0;
    while mi < mu {
        leaves_deg.push(2);
        mi += 1;
    }
    let leaves = PscSize {
        degree: leaves_deg,
        degree_y: 2,
        values: 2,
        with_y: false,
    };
    plan_psc(p, &leaves);
    plan_zero(p, mu + d);
    let bits = PscSize {
        degree: repeat_u32(3, (mu + d) as usize),
        degree_y: 2,
        values: 1,
        with_y: true,
    };
    plan_psc(p, &bits);
}

pub fn rng_combinations(s: &Setting, scope: Scope) -> u32 {
    let w = work_bits_for(s, ErrorKind::Small, scope);
    if s.target > w {
        s.target - w
    } else {
        0
    }
}

pub fn plan_rng(p: &mut Plan, columns: u64) {
    let n = rng_combinations(&p.set, p.scope) as u64;
    if n != 0 && columns > (u64::MAX - 31) / n {
        p.refuse();
        return;
    }
    let mut r = PlanRound::empty(RoundName::Rng);
    r.draw_trits = sat_mul_u64(columns, n);
    r.combinations = n;
    let e = Bound::from_real(Real::two_to(-(n as i64)));
    p.close(
        RoundName::Rng,
        RoundKind::Bits,
        ErrorKind::Small,
        &e,
        Priced::AsSaid,
        r,
    );
}

pub fn plan_fold_rounds(p: &mut Plan, g: &GroupSize) {
    let a = analysis_in_plan(p, g);
    let mut j: u32 = 1;
    while j <= g.k {
        p.send_scalars(2); // saved_coefficient == true
        let mut r = PlanRound::empty(RoundName::FoldRound);
        r.draw_e = 1;
        r.rests = if g.has_mask() && j <= g.h {
            weakest_source(&a)
        } else {
            a.at.source
        };
        r.group = PricedGroup::from_group(g);
        let e = fold_round_error(g, &a, j);
        p.close(
            RoundName::FoldRound,
            RoundKind::Algebraic,
            ErrorKind::Closeness,
            &e,
            Priced::AsSaid,
            r,
        );
        j += 1;
    }
}

pub fn plan_fold(p: &mut Plan, g: &GroupSize, roots: u32) {
    let a = analysis_in_plan(p, g);
    p.send_roots(roots);
    p.send_scalars(1);
    let mut r = PlanRound::empty(RoundName::FoldEpsilon);
    r.draw_e = 1;
    r.group = PricedGroup::from_group(g);
    let e = Bound::mul(&Bound::from_big(&a.list), &field_error(1));
    p.close(
        RoundName::FoldEpsilon,
        RoundKind::Epsilon,
        ErrorKind::Field,
        &e,
        Priced::AsSaid,
        r,
    );
    plan_fold_rounds(p, g);
}

pub fn plan_loc(p: &mut Plan, g: &GroupSize, trees: &[TreeSize]) -> u64 {
    let a = analysis_in_plan(p, g);
    let t = scope_positions(&p.set, p.scope, &a.at.agree, &Bound::from_u64(0));
    if t == 0 {
        p.refuse();
    }
    let mut r = PlanRound::empty(RoundName::Loc);
    r.draw_positions = t;
    r.log_n = g.main.log_n;
    r.group = PricedGroup::from_group_codes(g);
    let e = Bound::pow(&a.at.agree, t);
    p.close(
        RoundName::Loc,
        RoundKind::Positions,
        ErrorKind::Query,
        &e,
        Priced::AsSaid,
        r,
    );
    let mut i: usize = 0;
    while i < trees.len() {
        plan_open(p, &trees[i]);
        i += 1;
    }
    t
}

pub fn plan_cs(
    p: &mut Plan,
    from: &GroupSize,
    to: &GroupSize,
    cube_bits: u32,
    old_rows: u64,
    symbols: u32,
    trees: &[TreeSize],
    roots: u32,
) -> u64 {
    let a = analysis_in_plan(p, from);
    let next_stage = analysis_in_plan(p, to);
    let ss = [SampleSize::one(cube_bits, *to)];
    plan_send(p, &ss, roots, false);
    let mut t: u64 = 0;
    let mut done = false;
    let mut iter: u32 = 0;
    while !done && iter < 64 {
        let rows_now = old_rows
            .saturating_add(p.set.samples as u64)
            .saturating_add(sat_mul_u64(symbols as u64, t));
        let extra = Bound::mul(&Bound::from_big(&next_stage.list), &powers_error(rows_now));
        let next = scope_positions(&p.set, p.scope, &a.at.agree, &extra);
        if next == t || next == 0 {
            t = next;
            done = true;
        } else {
            t = next;
        }
        iter += 1;
    }
    if t == 0 {
        p.refuse();
    }
    let total_rows = old_rows
        .saturating_add(p.set.samples as u64)
        .saturating_add(sat_mul_u64(symbols as u64, t));
    let mut r = PlanRound::empty(RoundName::Cs);
    r.draw_positions = t;
    r.log_n = from.main.log_n;
    r.draw_e = 1;
    r.rows = total_rows;
    r.group = PricedGroup::from_group_codes(from);
    let e = Bound::add(
        &Bound::pow(&a.at.agree, t),
        &Bound::mul(&Bound::from_big(&next_stage.list), &powers_error(total_rows)),
    );
    p.close(
        RoundName::Cs,
        RoundKind::Positions,
        ErrorKind::Query,
        &e,
        Priced::OnTheCallersWord,
        r,
    );
    let mut i: usize = 0;
    while i < trees.len() {
        plan_open(p, &trees[i]);
        i += 1;
    }
    t
}

pub fn plan_base(p: &mut Plan, g: &GroupSize, trees: &[TreeSize], roots: u32) -> u64 {
    let a = analysis_in_plan(p, g);
    p.send_roots(roots);
    p.send_scalars(1);
    let mut rl = PlanRound::empty(RoundName::BaseLambda);
    rl.draw_e = 1;
    rl.rests = weakest_source(&a);
    rl.group = PricedGroup::from_group(g);
    let el = base_error(g, &a);
    p.close(
        RoundName::BaseLambda,
        RoundKind::Algebraic,
        ErrorKind::Closeness,
        &el,
        Priced::AsSaid,
        rl,
    );
    let mask_coords = if g.has_mask() {
        g.mask.coordinates()
    } else {
        0
    };
    let coords = sat_mul_u64(g.main.coordinates(), g.slots).saturating_add(mask_coords);
    p.send_scalars(coords);
    let t = scope_positions(&p.set, p.scope, &a.at.agree, &Bound::from_u64(0));
    if t == 0 {
        p.refuse();
    }
    let mut rb = PlanRound::empty(RoundName::Base);
    rb.draw_positions = t;
    rb.log_n = g.main.log_n;
    rb.group = PricedGroup::from_group_codes(g);
    let eb = Bound::pow(&a.at.agree, t);
    p.close(
        RoundName::Base,
        RoundKind::Positions,
        ErrorKind::Query,
        &eb,
        Priced::AsSaid,
        rb,
    );
    let mut i: usize = 0;
    while i < trees.len() {
        plan_open(p, &trees[i]);
        i += 1;
    }
    t
}

fn iopp_fold_roots(i: usize, masks_ride: bool, first_mask_roots: u32) -> u32 {
    if i != 0 {
        if masks_ride { 0 } else { 1 }
    } else {
        first_mask_roots
    }
}

fn shl_sat_u64(v: u64, sh: u32) -> u64 {
    if sh >= 64 || v > (u64::MAX >> sh) {
        u64::MAX
    } else {
        v << sh
    }
}

fn iopp_maybe_push_mask(
    p: &mut Plan,
    trees: &mut Vec<TreeSize>,
    g: &GroupSize,
    i: usize,
    masks_ride: bool,
    first_mask_roots: u32,
) {
    let want = if i != 0 { !masks_ride } else { first_mask_roots != 0 };
    if g.has_mask() && want {
        let id = p.alloc_one_list_id();
        trees.push(TreeSize {
            log_n: g.mask.log_n,
            leaf_bytes: shl_sat_u64(p.set.e_bytes as u64, g.h),
            one_list: true,
            one_list_id: id,
            from_another_chain: false,
        });
    }
}

fn iopp_next_tree(
    p: &mut Plan,
    n: &GroupSize,
    masks_ride: bool,
    is_penultimate: bool,
) -> TreeSize {
    let mult: u64 = if masks_ride { 2 } else { 1 };
    let eb = p.set.e_bytes as u64;
    let mut sw_leaf = shl_sat_u64(eb, n.k)
        .saturating_add(sat_mul_u64(shl_sat_u64(eb, n.h), mult));
    if masks_ride && is_penultimate {
        sw_leaf = sw_leaf.saturating_add(eb);
    }
    let sw_id = if masks_ride { p.alloc_one_list_id() } else { 0 };
    TreeSize {
        log_n: n.main.log_n,
        leaf_bytes: sw_leaf,
        one_list: masks_ride,
        one_list_id: sw_id,
        from_another_chain: false,
    }
}

pub fn plan_iopp(
    p: &mut Plan,
    st: &[Stage],
    first_trees: &[TreeSize],
    rows: u64,
    first_mask_roots: u32,
    masks_ride: bool,
) {
    if st.len() < 2 {
        p.refuse();
        return;
    }
    plan_bat(p, &st[0].g, rows);
    let mut trees: Vec<TreeSize> = first_trees.to_vec();
    let mut i: usize = 0;
    while i + 1 < st.len() {
        let g = &st[i].g;
        let n = &st[i + 1].g;
        let fold_roots = iopp_fold_roots(i, masks_ride, first_mask_roots);
        plan_fold(p, g, fold_roots);
        iopp_maybe_push_mask(p, &mut trees, g, i, masks_ride, first_mask_roots);
        let mask_add: u32 = if g.has_mask() { 2 } else { 0 };
        let syms = (g.slots as u32) + mask_add;
        let t_cs = plan_cs(p, g, n, stage_cube_bits(n), 1, syms, &trees, 1);
        if t_cs > st[i].t {
            p.refuse();
        }
        let next_t = iopp_next_tree(p, n, masks_ride, i + 2 == st.len());
        trees = Vec::new();
        trees.push(next_t);
        i += 1;
    }
    let last = &st[st.len() - 1];
    if !masks_ride {
        let id = p.alloc_one_list_id();
        trees.push(TreeSize {
            log_n: last.g.main.log_n,
            leaf_bytes: 2 * (p.set.e_bytes as u64),
            one_list: true,
            one_list_id: id,
            from_another_chain: false,
        });
    }
    let base_roots: u32 = if masks_ride { 0 } else { 1 };
    let t_base = plan_base(p, &last.g, &trees, base_roots);
    if t_base > last.t {
        p.refuse();
    }
}

pub fn plan_seal(p: &mut Plan) {
    let r = PlanRound::empty(RoundName::Seal);
    p.close(
        RoundName::Seal,
        RoundKind::Seal,
        ErrorKind::Zero,
        &Bound::from_u64(0),
        Priced::Nothing,
        r,
    );
}

pub fn plan_record(p: &mut Plan, t: &TableSize) {
    let a = analysis_table(t);
    if !table_admitted(t, &a) {
        p.refuse();
        return;
    }
    if t.answers == 0 {
        return;
    }
    let cube = ceil_log2(t.code.ell);
    let mut r = PlanRound::empty(RoundName::Record);
    r.kind = RoundKind::Record;
    r.why = ErrorKind::Sample;
    r.scope = p.scope;
    r.error = sample_error(&a.once.list, cube, t.answers).error();
    r.priced = Priced::OnTheCallersWord;
    r.draw_e = sat_mul_u64(t.answers as u64, (cube as u64) + 1);
    r.draw_nonzero = t.answers as u64;
    p.enter_round(r);
}

pub struct LinPlanSpec {
    pub w: SampleSize,
    pub u: SampleSize,
    pub omega: SampleSize,
    pub beside_omega: Option<SampleSize>,
    pub instances: u64,
    pub k_lo: u32,
    pub rows_log: u32,
    pub one_time: bool,
    pub roots_w: u32,
    pub roots_u: u32,
    pub roots_omega: u32,
}

pub fn plan_lin_first(p: &mut Plan, x: &LinPlanSpec) {
    let samples = [x.w];
    plan_send(p, &samples, x.roots_w, true);
}

pub fn plan_lin_shared(
    p: &mut Plan,
    t: &TableSize,
    x: &LinPlanSpec,
    table_tree: &TreeSize,
) -> u64 {
    let a = analysis_table(t);
    if !table_admitted(t, &a) {
        p.refuse();
    }
    let at = if x.one_time { &a.once } else { &a.later };
    let test_kind = if x.one_time {
        TableTest::OneTime
    } else {
        TableTest::Later
    };
    let pt_vars = t.v + x.k_lo;
    let point_err = Bound::add(
        &Bound::mul(&Bound::from_big(&Big::from_u64(x.instances)), &field_error(pt_vars as u64)),
        &table_fold_error(t, at),
    );
    let mut r_pt = PlanRound::empty(RoundName::LinPoint);
    r_pt.draw_e = pt_vars as u64;
    r_pt.rests = at.source;
    r_pt.table = PricedTable::from_table(t, test_kind);
    r_pt.sharing = x.instances;
    p.close(
        RoundName::LinPoint,
        RoundKind::Algebraic,
        ErrorKind::Closeness,
        &point_err,
        Priced::OnTheCallersWord,
        r_pt,
    );
    let u_arr = [x.u];
    plan_send(p, &u_arr, x.roots_u, true);
    let nu = scope_positions(&p.set, p.scope, &at.agree, &Bound::from_u64(0));
    if nu == 0 {
        p.refuse();
    }
    let mut r_loc = PlanRound::empty(RoundName::Loc);
    r_loc.draw_positions = nu;
    r_loc.log_n = t.code.log_n;
    r_loc.table = PricedTable::from_table(t, test_kind);
    p.close(
        RoundName::Loc,
        RoundKind::Positions,
        ErrorKind::Query,
        &Bound::pow(&at.agree, nu),
        Priced::OnTheCallersWord,
        r_loc,
    );
    plan_open(p, table_tree);
    let mut omega_samples: Vec<SampleSize> = Vec::new();
    omega_samples.push(x.omega);
    if let Some(bo) = x.beside_omega {
        omega_samples.push(bo);
    }
    plan_send(p, &omega_samples, x.roots_omega, true);
    let mut r_z = PlanRound::empty(RoundName::LinZeta);
    r_z.draw_e = x.rows_log as u64;
    p.close(
        RoundName::LinZeta,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(x.rows_log as u64),
        Priced::TheRoundItself,
        r_z,
    );
    nu
}

pub fn plan_link(
    p: &mut Plan,
    t: &TableSize,
    u: &SampleSize,
    table_tree: &TreeSize,
) -> (u64, u64) {
    let a = analysis_table(t);
    if !table_admitted(t, &a) {
        p.refuse();
    }
    let first = &a.later;
    let e = Bound::add(
        &Bound::add(&field_error(t.v as u64), &table_fold_error(t, &a.once)),
        &table_fold_error(t, first),
    );
    let mut r_pt = PlanRound::empty(RoundName::LinkPoint);
    r_pt.draw_e = t.v as u64;
    r_pt.rests = if count_source_rank(first.source) > count_source_rank(a.once.source) {
        first.source
    } else {
        a.once.source
    };
    r_pt.table = PricedTable::from_table(t, TableTest::Link);
    p.close(
        RoundName::LinkPoint,
        RoundKind::Algebraic,
        ErrorKind::Closeness,
        &e,
        Priced::OnTheCallersWord,
        r_pt,
    );
    p.send_roots(1);
    let list_u = list_of_sample(p, u);
    let se = Bound::mul(
        &Bound::from_u64(2),
        &sample_error(&list_u, u.cube_bits, p.set.samples),
    );
    let mut r_seed = PlanRound::empty(RoundName::SendSeed);
    r_seed.draw_e = sat_mul_u64(p.set.samples as u64, (u.cube_bits as u64) + 1);
    r_seed.draw_nonzero = p.set.samples as u64;
    p.close(
        RoundName::SendSeed,
        RoundKind::Seed,
        ErrorKind::Sample,
        &se,
        Priced::OnTheCallersWord,
        r_seed,
    );
    p.send_answers(sat_mul_u64(2, p.set.samples as u64));
    p.close_none(RoundName::SendAnswer);
    let nu_first = scope_positions(&p.set, p.scope, &first.agree, &Bound::from_u64(0));
    let nu_further = scope_positions(&p.set, p.scope, &a.once.agree, &Bound::from_u64(0));
    if nu_first == 0 || nu_further == 0 {
        p.refuse();
    }
    let e0 = Bound::pow(&first.agree, nu_first);
    let ej = Bound::pow(&a.once.agree, nu_further);
    let worst = if Real::lt(&e0.hi, &ej.hi) { ej } else { e0 };
    let mut r_lk = PlanRound::empty(RoundName::Link);
    r_lk.draw_positions = nu_first.saturating_add(nu_further);
    r_lk.log_n = t.code.log_n;
    r_lk.first_list = nu_first;
    r_lk.table = PricedTable::from_table(t, TableTest::Link);
    p.close(
        RoundName::Link,
        RoundKind::Positions,
        ErrorKind::Query,
        &worst,
        Priced::OnTheCallersWord,
        r_lk,
    );
    plan_open(p, table_tree);
    plan_open(p, table_tree);
    let cube = ceil_log2(t.code.ell);
    let mut r_phi = PlanRound::empty(RoundName::LinkPhi);
    r_phi.draw_e = cube as u64;
    p.close(
        RoundName::LinkPhi,
        RoundKind::Algebraic,
        ErrorKind::Field,
        &field_error(cube as u64),
        Priced::TheRoundItself,
        r_phi,
    );
    (nu_first, nu_further)
}
