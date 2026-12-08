//! Reed-Solomon evaluation domains on Goldilocks cosets, short positions,
//! generator rows, coset FFT encoding, and FRI/IOPP pair-folding helpers.
//!
//! Bit-for-bit aligned with `FlashProve/blocks/code/{short_position.h,cosets.h,code.h}`.
//! Supports both ZK (`r > 0`) and `non_zk` (`r == 0`) codes.

use alloc::vec::Vec;
use crate::field::{
    add_e, add_f, ceil_log2, inv_f, mul_e, mul_f, norm_f, pow_f, product_dot_e, product_dot_f,
    product_index, product_table, scale_e, sub_e, sub_f, zero_e, GoldilocksE, GoldilocksF,
};

/// Multiplicative generator of F_p^x (`7`).
pub const GL64_GENERATOR: u64 = 7;

/// Primitive `2^32`-th root of unity in F_p (`7^(5 * (2^32 - 1))`).
pub const GL64_ROOT_32: u64 = 0xE2AF_7063_5744_FD26;

/// Maximum two-power subgroup log order in Goldilocks (`32`).
pub const GL64_SUBGROUP_LOG: u32 = 32;

/// Maximum code length log (`60`, up to `2^28` cosets of `2^32` points).
pub const GL64_MOST_LOG_N: u32 = 60;
pub const CODE_MOST_LOG_N: u32 = GL64_MOST_LOG_N;

/// Maximum `log_n` for materializing an entire transform table or codeword on heap.
pub const MAX_MATERIALIZE_LOG_N: u32 = 28;

// ---- Short position & coset evaluation points (short_position.h, cosets.h) ----

/// Position in a shorter codeword of length `2^log_short` corresponding to `x` (`x mod 2^log_short`).
#[inline(always)]
pub fn short_position(_log_n: u32, log_short: u32, x: u64) -> Option<u64> {
    if log_short >= 64 {
        return None;
    }
    Some(x & ((1u64 << log_short) - 1))
}

#[inline(always)]
pub fn gl64_subgroup_log(log_n: u32) -> u32 {
    if log_n < GL64_SUBGROUP_LOG {
        log_n
    } else {
        GL64_SUBGROUP_LOG
    }
}

/// Evaluation point `z_I` at codeword position `pos` in a domain of size `2^log_n` (matches `blk::gl64_point`).
pub fn gl64_point(log_n: u32, pos: u64) -> u64 {
    let s = gl64_subgroup_log(log_n);
    let coset_exp = 1u64.wrapping_add(pos >> s);
    let mut z = pow_f(GL64_GENERATOR, coset_exp);
    let mut root = GL64_ROOT_32;
    let mut i: u32 = 32;
    while i > 0 {
        i -= 1;
        if i < s && ((pos >> i) & 1) == 1 {
            z = mul_f(z, root);
        }
        root = mul_f(root, root);
    }
    z
}

/// Product-form basis factors `f[i] = z_pos^(2^i)` for `i < min(count, 64)` (matches `blk::gl64_factors`).
pub fn gl64_factors(log_n: u32, pos: u64, count: usize) -> [GoldilocksF; 64] {
    let mut f: [GoldilocksF; 64] = [GoldilocksF::zero(); 64];
    let n = if count > 64 { 64 } else { count };
    if n > 0 {
        f[0] = GoldilocksF(gl64_point(log_n, pos));
    }
    let mut i: usize = 1;
    while i < n {
        let prev = f[i - 1].0;
        f[i] = GoldilocksF(mul_f(prev, prev));
        i += 1;
    }
    f
}

/// Fast-transform twiddle table of size `2^log_n` (matches `blk::gl64_table`).
pub fn gl64_table(log_n: u32, layers: u32) -> Option<Vec<GoldilocksF>> {
    if log_n < 1 || log_n > MAX_MATERIALIZE_LOG_N {
        return None;
    }
    let s = gl64_subgroup_log(log_n);
    if layers > s {
        return None;
    }
    let n: usize = 1usize << (log_n as usize);
    let mut tw: Vec<GoldilocksF> = Vec::new();
    let mut init_i: usize = 0;
    while init_i < n {
        tw.push(GoldilocksF::zero());
        init_i += 1;
    }
    if layers == 0 {
        return Some(tw);
    }
    let half_n = n / 2;
    tw[half_n] = GoldilocksF(GL64_GENERATOR);
    let mut b: u32 = 0;
    while b + 1 < log_n {
        let i = b + 1;
        let step = if i < s {
            pow_f(GL64_ROOT_32, 1u64 << (31 - i))
        } else {
            pow_f(GL64_GENERATOR, 1u64 << (i - s))
        };
        let span: usize = 1usize << (b as usize);
        let mut m: usize = 0;
        while m < span {
            tw[half_n + m + span] = GoldilocksF(mul_f(tw[half_n + m].0, step));
            m += 1;
        }
        b += 1;
    }
    let mut layer: u32 = 1;
    while layer < layers {
        let at = n >> ((layer + 1) as usize);
        let mut h: usize = 0;
        while h < at {
            let v = tw[2 * at + 2 * h].0;
            tw[at + h] = GoldilocksF(mul_f(v, v));
            h += 1;
        }
        layer += 1;
    }
    Some(tw)
}

// ---- Code specification (blocks/code/code.h) ----

/// Reed-Solomon code parameters: codeword length `2^log_n`, `ell` message entries, `r` random tail entries (`r = 0` for `non_zk`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Code {
    pub log_n: u32,
    pub ell: u64,
    pub r: u64,
}

impl Code {
    #[inline(always)]
    pub fn n(&self) -> u64 {
        if self.log_n < 64 {
            1u64 << self.log_n
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn message_at(&self) -> u64 {
        self.r
    }

    #[inline(always)]
    pub fn tail_at(&self) -> u64 {
        0
    }

    #[inline(always)]
    pub fn dim(&self) -> u64 {
        self.ell.wrapping_add(self.r)
    }

    #[inline(always)]
    pub fn log_dim(&self) -> u32 {
        ceil_log2(self.dim())
    }

    #[inline(always)]
    pub fn log_ell(&self) -> u32 {
        ceil_log2(self.ell)
    }

    #[inline(always)]
    pub fn log_r(&self) -> u32 {
        ceil_log2(self.r)
    }

    /// True iff parameters define a valid Goldilocks coset RS code (matches `blk::code_ok`).
    pub fn is_valid(&self) -> bool {
        if self.log_n < 1 || self.log_n > CODE_MOST_LOG_N || self.ell < 1 {
            return false;
        }
        let n = 1u64 << self.log_n;
        if self.ell > n || self.r > n {
            return false;
        }
        if self.ell > n - self.r {
            return false;
        }
        let dim = self.ell + self.r;
        let sub_max = 1u64 << gl64_subgroup_log(self.log_n);
        dim <= sub_max
    }

    /// Minimum Hamming distance `n - dim + 1` (matches `blk::min_distance`).
    pub fn min_distance(&self) -> u64 {
        self.n().wrapping_sub(self.dim()).wrapping_add(1)
    }

    /// Number of hiding positions `r` (`0` for `non_zk`).
    #[inline(always)]
    pub fn hiding_positions(&self) -> u64 {
        self.r
    }
}

#[inline(always)]
pub fn code_ok(c: Code) -> bool {
    c.is_valid()
}

#[inline(always)]
pub fn mask_fits(main: Code, mask: Code) -> bool {
    mask.log_n <= main.log_n
}

#[inline(always)]
pub fn mask_position(main: Code, mask: Code, x: u64) -> Option<u64> {
    if !mask_fits(main, mask) {
        return None;
    }
    short_position(main.log_n, mask.log_n, x)
}

/// Generator row data at position `x` (matches `blk::GeneratorRow`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct GeneratorRow {
    pub message_scale: GoldilocksF,
    pub tail_scale: GoldilocksF,
    pub f: [GoldilocksF; 64],
}

/// Compute `GeneratorRow` at position `x` (matches `blk::generator_at`).
pub fn generator_at(c: Code, x: u64) -> GeneratorRow {
    let ld = c.log_dim() as usize;
    let f = gl64_factors(c.log_n, x, ld);
    let m_scale = product_index(&f[..ld], c.message_at());
    let t_scale = product_index(&f[..ld], c.tail_at());
    GeneratorRow {
        message_scale: m_scale,
        tail_scale: t_scale,
        f,
    }
}

/// Message-part coefficients of generator row `x` (`on_message` in `blk::generator_row`).
pub fn generator_row_message(c: Code, x: u64) -> Option<Vec<GoldilocksF>> {
    if !c.is_valid() || c.ell > (1u64 << MAX_MATERIALIZE_LOG_N) {
        return None;
    }
    let g = generator_at(c, x);
    let le = c.log_ell() as usize;
    let mut row = try_opt!(product_table(&g.f[..le], c.ell as usize));
    let mut j: usize = 0;
    while j < row.len() {
        row[j] = row[j].mul(g.message_scale);
        j += 1;
    }
    Some(row)
}

/// Tail-part coefficients of generator row `x` (`on_tail` in `blk::generator_row`).
pub fn generator_row_tail(c: Code, x: u64) -> Option<Vec<GoldilocksF>> {
    if !c.is_valid() || c.r > (1u64 << MAX_MATERIALIZE_LOG_N) {
        return None;
    }
    let g = generator_at(c, x);
    let lr = c.log_r() as usize;
    let mut row = try_opt!(product_table(&g.f[..lr], c.r as usize));
    let mut j: usize = 0;
    while j < row.len() {
        row[j] = row[j].mul(g.tail_scale);
        j += 1;
    }
    Some(row)
}

/// Single-position symbol evaluation over `F` (matches `blk::symbol_at<F>`).
pub fn symbol_at_f(
    c: Code,
    x: u64,
    message: &[GoldilocksF],
    tail: &[GoldilocksF],
) -> Option<GoldilocksF> {
    if !c.is_valid() || (message.len() as u64) != c.ell || (tail.len() as u64) != c.r {
        return None;
    }
    let g = generator_at(c, x);
    let le = c.log_ell() as usize;
    let lr = c.log_r() as usize;
    let m_dot = try_opt!(product_dot_f(message, &g.f[..le]));
    let t_dot = try_opt!(product_dot_f(tail, &g.f[..lr]));
    Some(m_dot.mul(g.message_scale).add(t_dot.mul(g.tail_scale)))
}

/// Single-position symbol evaluation over `E` (matches `blk::symbol_at<E>`).
pub fn symbol_at_e(
    c: Code,
    x: u64,
    message: &[GoldilocksE],
    tail: &[GoldilocksE],
) -> Option<GoldilocksE> {
    if !c.is_valid() || (message.len() as u64) != c.ell || (tail.len() as u64) != c.r {
        return None;
    }
    let g = generator_at(c, x);
    let le = c.log_ell() as usize;
    let lr = c.log_r() as usize;
    let m_dot = try_opt!(product_dot_e(message, &g.f[..le]));
    let t_dot = try_opt!(product_dot_e(tail, &g.f[..lr]));
    Some(add_e(
        scale_e(g.message_scale.0, m_dot),
        scale_e(g.tail_scale.0, t_dot),
    ))
}

// ---- Fast coset evaluation / encoding (matches blk::Encoder) ----

/// In-place coset evaluation over `F` (matches `Encoder::evaluate<F>`).
pub fn evaluate_f(c: Code, tw: &[GoldilocksF], word: &mut [GoldilocksF]) -> bool {
    if !c.is_valid() || c.log_n > MAX_MATERIALIZE_LOG_N {
        return false;
    }
    let n = 1usize << (c.log_n as usize);
    if word.len() != n || tw.len() != n {
        return false;
    }
    let ld = c.log_dim() as usize;
    let mut at = 1usize << ld;
    while at < n {
        let mut j: usize = 0;
        while j < at {
            word[at + j] = word[j];
            j += 1;
        }
        at <<= 1;
    }
    let mut layer = ld;
    while layer > 0 {
        layer -= 1;
        let st = 1usize << layer;
        let groups = n >> (layer + 1);
        let tw_base = groups;
        let mut h: usize = 0;
        while h < groups {
            let t_h = tw[tw_base + h].0;
            let a_base = 2 * st * h;
            let b_base = a_base + st;
            let mut j: usize = 0;
            while j < st {
                let u = word[a_base + j].0;
                let v = mul_f(word[b_base + j].0, t_h);
                word[a_base + j] = GoldilocksF(add_f(u, v));
                word[b_base + j] = GoldilocksF(sub_f(u, v));
                j += 1;
            }
            h += 1;
        }
    }
    true
}

/// In-place coset evaluation over `E` (matches `Encoder::evaluate<E>`).
pub fn evaluate_e(c: Code, tw: &[GoldilocksF], word: &mut [GoldilocksE]) -> bool {
    if !c.is_valid() || c.log_n > MAX_MATERIALIZE_LOG_N {
        return false;
    }
    let n = 1usize << (c.log_n as usize);
    if word.len() != n || tw.len() != n {
        return false;
    }
    let ld = c.log_dim() as usize;
    let mut at = 1usize << ld;
    while at < n {
        let mut j: usize = 0;
        while j < at {
            word[at + j] = word[j];
            j += 1;
        }
        at <<= 1;
    }
    let mut layer = ld;
    while layer > 0 {
        layer -= 1;
        let st = 1usize << layer;
        let groups = n >> (layer + 1);
        let tw_base = groups;
        let mut h: usize = 0;
        while h < groups {
            let t_h = tw[tw_base + h].0;
            let a_base = 2 * st * h;
            let b_base = a_base + st;
            let mut j: usize = 0;
            while j < st {
                let u = word[a_base + j];
                let v = scale_e(t_h, word[b_base + j]);
                word[a_base + j] = add_e(u, v);
                word[b_base + j] = sub_e(u, v);
                j += 1;
            }
            h += 1;
        }
    }
    true
}

/// Encode a row over `F` into a codeword of length `2^c.log_n` (matches `blk::encode<F>`).
pub fn encode_f(
    c: Code,
    tw: &[GoldilocksF],
    message: &[GoldilocksF],
    tail: &[GoldilocksF],
) -> Option<Vec<GoldilocksF>> {
    if !c.is_valid()
        || c.log_n > MAX_MATERIALIZE_LOG_N
        || (message.len() as u64) != c.ell
        || (tail.len() as u64) != c.r
    {
        return None;
    }
    let n = 1usize << (c.log_n as usize);
    let mut word: Vec<GoldilocksF> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        word.push(GoldilocksF::zero());
        i += 1;
    }
    let msg_at = c.message_at() as usize;
    let mut j: usize = 0;
    while j < message.len() {
        word[msg_at + j] = message[j];
        j += 1;
    }
    let tail_at = c.tail_at() as usize;
    let mut k: usize = 0;
    while k < tail.len() {
        word[tail_at + k] = tail[k];
        k += 1;
    }
    if !evaluate_f(c, tw, &mut word) {
        return None;
    }
    Some(word)
}

/// Encode a row over `E` into a codeword of length `2^c.log_n` (matches `blk::encode<E>`).
pub fn encode_e(
    c: Code,
    tw: &[GoldilocksF],
    message: &[GoldilocksE],
    tail: &[GoldilocksE],
) -> Option<Vec<GoldilocksE>> {
    if !c.is_valid()
        || c.log_n > MAX_MATERIALIZE_LOG_N
        || (message.len() as u64) != c.ell
        || (tail.len() as u64) != c.r
    {
        return None;
    }
    let n = 1usize << (c.log_n as usize);
    let mut word: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        word.push(zero_e());
        i += 1;
    }
    let msg_at = c.message_at() as usize;
    let mut j: usize = 0;
    while j < message.len() {
        word[msg_at + j] = message[j];
        j += 1;
    }
    let tail_at = c.tail_at() as usize;
    let mut k: usize = 0;
    while k < tail.len() {
        word[tail_at + k] = tail[k];
        k += 1;
    }
    if !evaluate_e(c, tw, &mut word) {
        return None;
    }
    Some(word)
}

// ---- Barycentric / RS folding helper ----

/// Pairwise RS fold of paired evaluations `y0 = P(z)` and `y1 = P(-z)` at challenge `alpha`:
/// `P_even(z^2) + alpha * P_odd(z^2) = (y0 + y1)/2 + alpha * (y0 - y1)/(2z)`.
/// Returns `None` if `norm_f(z) == 0`.
pub fn rs_fold_pair(y0: GoldilocksE, y1: GoldilocksE, z: GoldilocksF, alpha: GoldilocksE) -> Option<GoldilocksE> {
    let zn = norm_f(z.0);
    if zn == 0 {
        return None;
    }
    let half = inv_f(2);
    let inv_2z = mul_f(half, inv_f(zn));
    let even = scale_e(half, add_e(y0, y1));
    let odd = scale_e(inv_2z, sub_e(y0, y1));
    Some(add_e(even, mul_e(alpha, odd)))
}
