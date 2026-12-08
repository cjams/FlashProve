//! Constrained Interleaved-Code Reed-Solomon IOPP verifier (`SEND`, `FOLD`, `CS`, `BASE`)
//! supporting BOTH ZK (`r > 0`, salted Merkle leaves) and `non_zk` (`r == 0`, `salt_bytes == 0`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/send.h` (`SampleCube`, `PadPlace`, `Send::cube/pad/free_mask_entries/form`)
//! - `FlashProve/blocks/iop/fold_algebra.h` (`fold_low_once`, `fold_low`, `pair_products`, `inner`,
//!   `fold_mask_columns`, `fold_mask_table`, `fold_mask_weights`)
//! - `FlashProve/blocks/iop/fold_rounds.h` (`FoldVerifierRounds`, `fold_mask_form`, `fold_kept_factor`)
//! - `FlashProve/blocks/iop/base_case.h` (`base_verify`)
//! - `FlashProve/blocks/iop/iopp.h` (`IoppStage`, `IoppChoice`, `iopp_fault`)

use alloc::vec::Vec;
use crate::chain::{ChainKind, SampleSeed, VerifierSession, VerifierTranscript};
use crate::code::{mask_fits, mask_position, symbol_at_e, Code, CODE_MOST_LOG_N};
use crate::field::{
    add_e, ceil_log2, eq_index, eq_table, fold_pair_e, mul_e, one_e, sub_e, zero_e, GoldilocksE,
    E_DEGREE,
};
use crate::hash::{salt_length_valid, Digest};
use crate::iop::sumcheck::{hp_entries, hp_place, poly_at, Weight};
use crate::iop::IopError;
use crate::reader::SliceReader;
use crate::tree::{
    check_opening, check_opening_recorded, read_opening, Opening, OracleTreeShape, PositionList,
};

pub const MAX_IOPP_STAGES: usize = 16;
pub const MAX_IOPP_K: u32 = 24;
pub const MAX_CS_FOLD_K: u32 = 16;
pub const MAX_IOPP_BASE_ELL: usize = 65_536;
pub const MAX_IOPP_BASE_R: usize = 4096;
pub const MAX_IOPP_QUERIES: usize = 4096;
pub const MAX_SEND_ANSWERS: usize = 16;
pub const MAX_SEND_SEED_BITS: usize = 60;

// ---- SEND: Out-of-domain sample cube, pad placement & form evaluation (blocks/iop/send.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum OraclePart {
    Main,
    Mask,
}

/// Oracle message shape (matches `blk::OracleShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct OracleShape {
    pub main_code: Code,
    pub main_rows: usize,
    pub main_deg: usize, // 1 (over F) or 3 (over E)
    pub mask_code: Code,
    pub mask_rows: usize,
    pub answers: usize,
}

/// Hypercube indexing of an oracle message for OOD sampling (matches `blk::SampleCube`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SampleCube {
    pub has_main: bool,
    pub has_mask: bool,
    pub main_row_bits: u32,
    pub main_bits: u32,
    pub mask_row_bits: u32,
    pub mask_bits: u32,
    pub bits: u32,
}

/// One pad entry location and basis factor for an OOD sample answer (matches `blk::PadPlace`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PadPlace {
    pub part: OraclePart,
    pub index: u64,
    pub answer: usize,
    pub basis: GoldilocksE,
}

/// Compute `SampleCube` for an `OracleShape` (matches `blk::Send::cube`).
pub fn send_cube(s: &OracleShape) -> SampleCube {
    let has_main = s.main_rows > 0;
    let has_mask = s.mask_rows > 0;
    let main_row_bits = if has_main {
        ceil_log2(s.main_rows as u64)
    } else {
        0
    };
    let main_bits = if has_main {
        main_row_bits.saturating_add(s.main_code.log_ell())
    } else {
        0
    };
    let mask_row_bits = if has_mask {
        ceil_log2(s.mask_rows as u64)
    } else {
        0
    };
    let mask_bits = if has_mask {
        mask_row_bits.saturating_add(s.mask_code.log_ell())
    } else {
        0
    };
    let bits = if has_main && has_mask {
        let max_b = if main_bits > mask_bits {
            main_bits
        } else {
            mask_bits
        };
        max_b.saturating_add(1)
    } else {
        main_bits.saturating_add(mask_bits)
    };
    SampleCube {
        has_main,
        has_mask,
        main_row_bits,
        main_bits,
        mask_row_bits,
        mask_bits,
        bits,
    }
}

/// Compute the pad positions of an `OracleShape` in increasing index order (matches `blk::Send::pad`).
pub fn send_pad(s: &OracleShape) -> Option<Vec<PadPlace>> {
    if s.answers > MAX_SEND_ANSWERS {
        return None;
    }
    let c = send_cube(s);
    if !c.has_main && !c.has_mask {
        return None;
    }
    let part = if c.has_mask {
        OraclePart::Mask
    } else {
        OraclePart::Main
    };
    let rows = if c.has_mask { s.mask_rows } else { s.main_rows };
    let row_bits = if c.has_mask {
        c.mask_row_bits
    } else {
        c.main_row_bits
    };
    let len = if c.has_mask {
        s.mask_code.ell
    } else {
        s.main_code.ell
    };
    let each: u64 = if c.has_mask || s.main_deg == E_DEGREE {
        1
    } else {
        E_DEGREE as u64
    };
    let total_pad = try_opt!(each.checked_mul(s.answers as u64));
    if len < total_pad || row_bits >= 64 {
        return None;
    }
    let mut places: Vec<PadPlace> = Vec::new();
    let mut i: usize = 0;
    let mut pad_ok = true;
    while i < s.answers && pad_ok {
        let mut t: u64 = 0;
        while t < each && pad_ok {
            let p0 = match each.checked_mul(i as u64) {
                Some(v) => v,
                None => {
                    pad_ok = false;
                    0
                }
            };
            let place = if pad_ok {
                match (len - total_pad).checked_add(p0) {
                    Some(v) => match v.checked_add(t) {
                        Some(v2) => v2,
                        None => {
                            pad_ok = false;
                            0
                        }
                    },
                    None => {
                        pad_ok = false;
                        0
                    }
                }
            } else {
                0
            };
            let shifted = if pad_ok {
                match checked_shl_u64(place, row_bits) {
                    Some(v) => v,
                    None => {
                        pad_ok = false;
                        0
                    }
                }
            } else {
                0
            };
            let idx = if pad_ok {
                match ((rows - 1) as u64).checked_add(shifted) {
                    Some(v) => v,
                    None => {
                        pad_ok = false;
                        0
                    }
                }
            } else {
                0
            };
            if pad_ok {
                places.push(PadPlace {
                    part,
                    index: idx,
                    answer: i,
                    basis: GoldilocksE::theta(t as u32),
                });
            }
            t += 1;
        }
        i += 1;
    }
    if pad_ok {
        Some(places)
    } else {
        None
    }
}

#[inline(always)]
fn sat_mul_u64(a: u64, b: u64) -> u64 {
    match a.checked_mul(b) {
        Some(v) => v,
        None => u64::MAX,
    }
}

#[inline(always)]
fn checked_shl_u64(x: u64, shift: u32) -> Option<u64> {
    if shift >= 64 {
        return None;
    }
    let y = x << shift;
    if (y >> shift) == x {
        Some(y)
    } else {
        None
    }
}

/// Free mask entries available before the first OOD pad (matches `blk::Send::free_mask_entries`).
#[inline(always)]
pub fn free_mask_entries(mask_rows: u64, ell_zk: u64, answers: u64) -> u64 {
    if mask_rows == 0 || ell_zk < answers {
        0
    } else {
        sat_mul_u64(mask_rows, ell_zk - answers).saturating_add(mask_rows - 1)
    }
}

/// Top-bit selection factor for main vs mask table inside `SampleCube` (matches `blk::Send::front`).
pub fn send_sample_front(
    z: &[GoldilocksE],
    c: &SampleCube,
    table_bits: u32,
    is_mask: bool,
) -> Option<GoldilocksE> {
    if !(c.has_main && c.has_mask) {
        return Some(one_e());
    }
    let bits = c.bits as usize;
    if bits == 0 || z.len() < bits || (table_bits as usize) >= bits {
        return None;
    }
    let mut f = if is_mask {
        z[bits - 1]
    } else {
        sub_e(one_e(), z[bits - 1])
    };
    let mut t = table_bits as usize;
    while t + 1 < bits {
        f = mul_e(f, sub_e(one_e(), z[t]));
        t += 1;
    }
    Some(f)
}

/// Evaluate the exact OOD sample linear form for `answer` on `(main_entries, mask_entries)`
/// stored in row-low layout `entry(row, col) = table[row + (col << row_bits)]`
/// (matches `blk::Send::form` evaluated on the prover's messages).
pub fn send_eval_sample_form(
    s: &OracleShape,
    main_entries: &[GoldilocksE],
    mask_entries: &[GoldilocksE],
    seed: &SampleSeed,
    answer: usize,
) -> Option<GoldilocksE> {
    let c = send_cube(s);
    if seed.z.len() < (c.bits as usize) || seed.beta.is_zero() || answer >= s.answers {
        return None;
    }
    let pads = try_opt!(send_pad(s));
    let mut acc = zero_e();
    if c.has_main {
        let mb = c.main_bits as usize;
        let front = try_opt!(send_sample_front(&seed.z, &c, c.main_bits, false));
        let mut idx: usize = 0;
        while idx < main_entries.len() {
            let eq_v = mul_e(front, eq_index(idx as u64, &seed.z[..mb]));
            acc = add_e(acc, mul_e(eq_v, main_entries[idx]));
            idx += 1;
        }
    }
    if c.has_mask {
        let zb = c.mask_bits as usize;
        let front = try_opt!(send_sample_front(&seed.z, &c, c.mask_bits, true));
        let mut idx: usize = 0;
        while idx < mask_entries.len() {
            let eq_v = mul_e(front, eq_index(idx as u64, &seed.z[..zb]));
            acc = add_e(acc, mul_e(eq_v, mask_entries[idx]));
            idx += 1;
        }
    }
    // Adjust each pad position: subtract eq(., z), add beta*basis if matching answer
    let mut pi: usize = 0;
    let mut pad_ok = true;
    while pi < pads.len() && pad_ok {
        let p = pads[pi];
        let is_mask = match p.part {
            OraclePart::Mask => true,
            OraclePart::Main => false,
        };
        let tb = if is_mask { c.mask_bits } else { c.main_bits };
        let front_opt = send_sample_front(&seed.z, &c, tb, is_mask);
        let entry_opt = if is_mask {
            if (p.index as usize) < mask_entries.len() {
                Some(mask_entries[p.index as usize])
            } else {
                None
            }
        } else if (p.index as usize) < main_entries.len() {
            Some(main_entries[p.index as usize])
        } else {
            None
        };
        match (front_opt, entry_opt) {
            (Some(front), Some(val)) => {
                let under_z = mul_e(front, eq_index(p.index, &seed.z[..(tb as usize)]));
                let target_w = if p.answer == answer {
                    mul_e(seed.beta, p.basis)
                } else {
                    zero_e()
                };
                let delta_w = sub_e(target_w, under_z);
                acc = add_e(acc, mul_e(delta_w, val));
            }
            _ => pad_ok = false,
        }
        pi += 1;
    }
    if pad_ok {
        Some(acc)
    } else {
        None
    }
}

fn draw_one_send_seed(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    seed_bits: usize,
) -> Option<SampleSeed> {
    if !tr.is_ok_with(r) {
        return None;
    }
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut b: usize = 0;
    while b < seed_bits {
        z.push(tr.draw_e(r));
        b += 1;
    }
    let beta = tr.draw_e_nonzero(r);
    if !tr.is_ok_with(r) {
        None
    } else {
        Some(SampleSeed { z, beta })
    }
}

/// Verify the SEND transcript interaction for `n_oracles` oracle roots, drawing `answers`
/// shared OOD `SampleSeed`s of `seed_bits` coordinates and reading `n_oracles * answers` answers.
pub fn verify_send_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    n_oracles: usize,
    seed_bits: usize,
    answers: usize,
    close_own_answer_round: bool,
    work_seed: u32,
) -> Result<(Vec<Digest>, Vec<SampleSeed>, Vec<GoldilocksE>), IopError> {
    if n_oracles == 0
        || n_oracles > 256
        || seed_bits > MAX_SEND_SEED_BITS
        || answers == 0
        || answers > MAX_SEND_ANSWERS
    {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let mut roots: Vec<Digest> = Vec::new();
    let mut i: usize = 0;
    let mut read_ok = true;
    while i < n_oracles && read_ok {
        match tr.recv_digest(r) {
            Some(d) => roots.push(d),
            None => read_ok = false,
        }
        i += 1;
    }
    if !read_ok {
        return Err(IopError::TranscriptRefused);
    }
    if !tr.close_round(r, ChainKind::Seed, work_seed) {
        return Err(IopError::TranscriptRefused);
    }
    let mut seeds: Vec<SampleSeed> = Vec::new();
    let mut a: usize = 0;
    let mut seed_ok = true;
    while a < answers && seed_ok {
        match draw_one_send_seed(tr, r, seed_bits) {
            Some(s) => seeds.push(s),
            None => seed_ok = false,
        }
        a += 1;
    }
    if !seed_ok {
        return Err(IopError::TranscriptRefused);
    }
    let total_answers = n_oracles * answers;
    let ans_vals = try_res!(read_e_vec(tr, r, total_answers));
    if close_own_answer_round {
        if !tr.close_round(r, ChainKind::Empty, 0) {
            return Err(IopError::TranscriptRefused);
        }
    }
    Ok((roots, seeds, ans_vals))
}

// ---- FOLD algebra & rounds (blocks/iop/fold_algebra.h & fold_rounds.h) ----

/// Fold the lowest variable once: `out[i] = (1 - g)*v[2i] + g*v[2i+1]` (matches `blk::fold_low_once`).
pub fn fold_low_once(v: &[GoldilocksE], g: GoldilocksE) -> Option<Vec<GoldilocksE>> {
    if (v.len() & 1) != 0 {
        return None;
    }
    let half = v.len() / 2;
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < half {
        out.push(fold_pair_e(v[2 * i], v[2 * i + 1], g));
        i += 1;
    }
    Some(out)
}

/// Fold the lowest `g.len()` variables sequentially (matches `blk::fold_low`).
pub fn fold_low(v: &[GoldilocksE], g: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    let mut cur: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < v.len() {
        cur.push(v[i]);
        i += 1;
    }
    let mut j: usize = 0;
    let mut valid = true;
    while j < g.len() && valid {
        match fold_low_once(&cur, g[j]) {
            Some(next) => cur = next,
            None => valid = false,
        }
        j += 1;
    }
    if valid {
        Some(cur)
    } else {
        None
    }
}

/// Three coefficients `[q0, q1, q2]` of `<a folded at X, m folded at X>` (matches `blk::pair_products`).
pub fn pair_products(a: &[GoldilocksE], m: &[GoldilocksE]) -> Option<[GoldilocksE; 3]> {
    if a.len() != m.len() || (a.len() & 1) != 0 {
        return None;
    }
    let mut q0 = zero_e();
    let mut q1 = zero_e();
    let mut q2 = zero_e();
    let mut i: usize = 0;
    while i < a.len() {
        let a0 = a[i];
        let a1 = sub_e(a[i + 1], a0);
        let m0 = m[i];
        let m1 = sub_e(m[i + 1], m0);
        q0 = add_e(q0, mul_e(a0, m0));
        q1 = add_e(q1, add_e(mul_e(a0, m1), mul_e(a1, m0)));
        q2 = add_e(q2, mul_e(a1, m1));
        i += 2;
    }
    Some([q0, q1, q2])
}

/// Inner product `<a, b>` in `GoldilocksE` (matches `blk::inner`).
pub fn inner_e(a: &[GoldilocksE], b: &[GoldilocksE]) -> Option<GoldilocksE> {
    if a.len() != b.len() {
        return None;
    }
    let mut s = zero_e();
    let mut i: usize = 0;
    while i < a.len() {
        s = add_e(s, mul_e(a[i], b[i]));
        i += 1;
    }
    Some(s)
}

/// Minimum mask-row length needed for FOLD's hiding polynomial (matches `blk::fold_mask_columns`).
#[inline(always)]
pub fn fold_mask_columns(k: u32, h: u32) -> Option<u64> {
    if h > k {
        return None;
    }
    Some(sat_mul_u64(2, k as u64).saturating_add(1).saturating_sub(h as u64))
}

/// Pack FOLD's `2k + 1` hiding polynomial coefficients `w` into `2^h` rows of length `len`
/// (matches `blk::fold_mask_table`).
pub fn fold_mask_table(
    k: u32,
    h: u32,
    len: usize,
    w: &[GoldilocksE],
) -> Option<Vec<GoldilocksE>> {
    if k < 1 || h > k || h > 16 || len > MAX_IOPP_BASE_ELL {
        return None;
    }
    let min_cols = try_opt!(fold_mask_columns(k, h)) as usize;
    if len < min_cols {
        return None;
    }
    let w_plain = try_opt!(Weight::plain(3));
    let mut vars: Vec<Weight> = Vec::new();
    let mut vi: u32 = 0;
    while vi < k {
        vars.push(w_plain.clone());
        vi += 1;
    }
    let need = try_opt!(hp_entries(&vars));
    if w.len() != need {
        return None;
    }
    let rows = 1usize << (h as usize);
    let total = try_opt!(rows.checked_mul(len));
    let mut table: Vec<GoldilocksE> = Vec::new();
    let mut init_i: usize = 0;
    while init_i < total {
        table.push(zero_e());
        init_i += 1;
    }
    let mut b: usize = 0;
    let mut valid = true;
    while b < rows && valid {
        let base_idx = if h < k {
            hp_place(&vars, h as usize, 1)
        } else {
            hp_place(&vars, (k - 1) as usize, 0)
        };
        match base_idx {
            Some(idx0) => {
                table[b] = w[idx0];
            }
            None => valid = false,
        }
        let mut l = h;
        let mut keep_l = true;
        while l >= 1 && keep_l && valid {
            if ((b >> ((l - 1) as usize)) & 1) == 0 {
                keep_l = false;
            } else {
                match (
                    hp_place(&vars, (l - 1) as usize, 1),
                    hp_place(&vars, (l - 1) as usize, 2),
                ) {
                    (Some(i1), Some(i2)) => {
                        table[b] = add_e(table[b], w[i1]);
                        table[b + rows * (l as usize)] = w[i2];
                    }
                    _ => valid = false,
                }
            }
            l -= 1;
        }
        let mut col = (h as usize) + 1;
        let mut ll = h + 1;
        while ll <= k && valid {
            let t_start: usize = if ll == h + 1 { 2 } else { 1 };
            let mut t = t_start;
            while t <= 2 && valid {
                match hp_place(&vars, (ll - 1) as usize, t) {
                    Some(idx) => {
                        table[b + rows * col] = w[idx];
                        col += 1;
                    }
                    None => valid = false,
                }
                t += 1;
            }
            ll += 1;
        }
        if h < k && valid {
            match hp_place(&vars, (k - 1) as usize, 0) {
                Some(idx) => {
                    table[b + rows * col] = w[idx];
                }
                None => valid = false,
            }
        }
        b += 1;
    }
    if valid {
        Some(table)
    } else {
        None
    }
}

/// Public column weights `u(g)` such that `U(g) = <u(g), fold_mask_table folded at g[..h]>`
/// (matches `blk::fold_mask_weights`).
pub fn fold_mask_weights(
    k: u32,
    h: u32,
    len: usize,
    g: &[GoldilocksE],
) -> Option<Vec<GoldilocksE>> {
    let ku = k as usize;
    let hu = h as usize;
    if k < 1 || h > k || g.len() != ku || len > MAX_IOPP_BASE_ELL {
        return None;
    }
    let min_cols = try_opt!(fold_mask_columns(k, h)) as usize;
    if len < min_cols {
        return None;
    }
    let mut after: Vec<GoldilocksE> = Vec::new();
    let mut init_a: usize = 0;
    while init_a <= ku {
        after.push(one_e());
        init_a += 1;
    }
    let mut l = ku;
    while l > 0 {
        l -= 1;
        after[l] = mul_e(after[l + 1], g[l]);
    }
    let mut u: Vec<GoldilocksE> = Vec::new();
    let mut init_u: usize = 0;
    while init_u < len {
        u.push(zero_e());
        init_u += 1;
    }
    u[0] = after[hu];
    let mut li: usize = 1;
    while li <= hu {
        u[li] = mul_e(g[li - 1], after[hu]);
        li += 1;
    }
    let mut col = hu + 1;
    let mut ll = hu + 1;
    while ll <= ku {
        let t_start: usize = if ll == hu + 1 { 2 } else { 1 };
        let mut t = t_start;
        while t <= 2 {
            let pow_g = if t == 1 {
                g[ll - 1]
            } else {
                mul_e(g[ll - 1], g[ll - 1])
            };
            u[col] = mul_e(pow_g, after[ll]);
            col += 1;
            t += 1;
        }
        ll += 1;
    }
    if hu < ku {
        u[col] = one_e();
    }
    Some(u)
}

/// Running-claim state for FOLD's verifier rounds (matches `blk::FoldVerifierRounds<E>`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FoldVerifierRounds {
    pub claim: GoldilocksE,
}

impl FoldVerifierRounds {
    #[inline(always)]
    pub fn new(mask_sum: GoldilocksE, eps: GoldilocksE, target: GoldilocksE) -> Self {
        FoldVerifierRounds {
            claim: add_e(mask_sum, mul_e(eps, target)),
        }
    }

    /// Advance one FOLD round from `(c0, c2)` and challenge `g`: solves `c1 = claim - 2*c0 - c2`,
    /// updates `claim = c0 + c1*g + c2*g^2` (matches `FoldVerifierRounds::round`).
    pub fn step(&mut self, c0: GoldilocksE, c2: GoldilocksE, g: GoldilocksE) {
        let two_c0 = add_e(c0, c0);
        let c1 = sub_e(self.claim, add_e(two_c0, c2));
        let q: [GoldilocksE; 3] = [c0, c1, c2];
        self.claim = poly_at(&q, g);
    }
}

/// Fold old mask coefficients `d` across `h` variables and scale by `eps * prod_{t=h..k} g[t]`
/// (matches `blk::fold_mask_form`).
pub fn fold_mask_form(
    k: u32,
    h: u32,
    d: &[GoldilocksE],
    eps: GoldilocksE,
    g: &[GoldilocksE],
) -> Option<Vec<GoldilocksE>> {
    if h > k || g.len() != (k as usize) {
        return None;
    }
    let mut folded = try_opt!(fold_low(d, &g[..(h as usize)]));
    let mut s = eps;
    let mut t = h as usize;
    while t < (k as usize) {
        s = mul_e(s, g[t]);
        t += 1;
    }
    let mut i: usize = 0;
    while i < folded.len() {
        folded[i] = mul_e(folded[i], s);
        i += 1;
    }
    Some(folded)
}

/// Scale factor `eps * prod_j (1 - g[j])` on kept rows after FOLD (matches `blk::fold_kept_factor`).
pub fn fold_kept_factor(eps: GoldilocksE, g: &[GoldilocksE]) -> GoldilocksE {
    let mut s = eps;
    let mut i: usize = 0;
    while i < g.len() {
        s = mul_e(s, sub_e(one_e(), g[i]));
        i += 1;
    }
    s
}

/// Output of verifying FOLD's transcript rounds (`fold_start_verify` + `fold_epsilon` + `fold_rounds_verify`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FoldTranscriptOut {
    pub mask_sum: GoldilocksE,
    pub eps: GoldilocksE,
    pub gamma: Vec<GoldilocksE>,
    pub new_target: GoldilocksE,
}

/// Verify the FOLD transcript rounds for `k` row variables on `VerifierTranscript`.
pub fn verify_fold_transcript(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    k: u32,
    target: GoldilocksE,
    work_eps: u32,
    work_round: u32,
) -> Result<FoldTranscriptOut, IopError> {
    if k < 1 || k > MAX_IOPP_K {
        tr.refuse(r);
        return Err(IopError::InvalidRounds);
    }
    let mask_sum = match tr.recv_e(r) {
        Some(v) => v,
        None => return Err(IopError::TranscriptRefused),
    };
    if !tr.close_round(r, ChainKind::Epsilon, work_eps) {
        return Err(IopError::TranscriptRefused);
    }
    let eps = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let mut rounds = FoldVerifierRounds::new(mask_sum, eps, target);
    let mut gamma: Vec<GoldilocksE> = Vec::new();
    let mut j: u32 = 0;
    let mut err: Option<IopError> = None;
    while j < k && err.is_none() {
        let c0_opt = tr.recv_e(r);
        let c2_opt = tr.recv_e(r);
        match (c0_opt, c2_opt) {
            (Some(c0), Some(c2)) => {
                if !tr.close_round(r, ChainKind::Algebraic, work_round) {
                    err = Some(IopError::TranscriptRefused);
                } else {
                    let g = tr.draw_e(r);
                    if !tr.is_ok_with(r) {
                        err = Some(IopError::TranscriptRefused);
                    } else {
                        rounds.step(c0, c2, g);
                        gamma.push(g);
                    }
                }
            }
            _ => err = Some(IopError::TranscriptRefused),
        }
        j += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(FoldTranscriptOut {
            mask_sum,
            eps,
            gamma,
            new_target: rounds.claim,
        }),
    }
}

// ---- IOPP stage validation (blocks/iop/iopp.h::iopp_fault) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct IoppStage {
    pub code_idx: usize,
    pub mask_code_idx: usize,
    pub k: u32,
    pub h: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct IoppChoice {
    pub masks_ride: bool,
}

#[inline(always)]
fn is_pow2_u64(x: u64) -> bool {
    x != 0 && (x & (x - 1)) == 0
}

/// Validate a sequence of IOPP stages against `(base_codes, mask_codes)` and `answers`
/// (matches `blk::iopp_fault` in `blocks/iop/iopp.h`). Supports BOTH ZK (`r > 0`) and `non_zk` (`r == 0`)!
pub fn iopp_check_stages(
    base_codes: &[Code],
    mask_codes: &[Code],
    stages: &[IoppStage],
    answers: u64,
) -> Result<(), IopError> {
    if stages.len() < 2 || stages.len() > MAX_IOPP_STAGES {
        return Err(IopError::StageCountInvalid);
    }
    if answers < 1 {
        return Err(IopError::InvalidShape);
    }
    let mut i: usize = 0;
    let mut err: Option<IopError> = None;
    while i < stages.len() && err.is_none() {
        let s = stages[i];
        if s.code_idx >= base_codes.len() || s.mask_code_idx >= mask_codes.len() {
            err = Some(IopError::InvalidCode);
        } else {
            let c = base_codes[s.code_idx];
            let zk = mask_codes[s.mask_code_idx];
            let codes_ok = c.is_valid()
                && zk.is_valid()
                && is_pow2_u64(c.ell)
                && is_pow2_u64(zk.ell)
                && mask_fits(c, zk);
            if !codes_ok {
                err = Some(IopError::InvalidCode);
            } else if s.k > CODE_MOST_LOG_N || s.h > s.k {
                err = Some(IopError::StageMismatch);
            } else if i + 1 < stages.len() {
                if s.k < 1 {
                    err = Some(IopError::StageMismatch);
                } else {
                    match fold_mask_columns(s.k, s.h) {
                        Some(min_cols) => {
                            if zk.ell < min_cols {
                                err = Some(IopError::StageMismatch);
                            }
                        }
                        None => err = Some(IopError::StageMismatch),
                    }
                }
            } else if s.k != 0 {
                err = Some(IopError::StageMismatch);
            }
            if err.is_none() && i > 0 {
                let pc = base_codes[stages[i - 1].code_idx];
                let pzk = mask_codes[stages[i - 1].mask_code_idx];
                let shifted_ell = checked_shl_u64(c.ell, s.k);
                let room = checked_shl_u64(zk.ell, s.h);
                let carried = sat_mul_u64(2, pzk.ell)
                    .saturating_add(pc.r)
                    .saturating_add(sat_mul_u64(2, pzk.r));
                match (shifted_ell, room) {
                    (Some(se), Some(rm)) => {
                        if se != pc.ell
                            || rm < carried.saturating_add(answers)
                            || answers > zk.ell
                        {
                            err = Some(IopError::StageMismatch);
                        }
                    }
                    _ => err = Some(IopError::StageMismatch),
                }
            }
        }
        i += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

// ---- BASE case verifier (blocks/iop/base_case.h::base_verify) ----

/// Extract the `row_idx`-th `GoldilocksE` symbol (3 consecutive base-field symbols) from an
/// opened column `i` in `Opening` (matches `Opened::Column` decoding in `context.h`).
pub fn opening_e_symbol(
    o: &Opening,
    pos_idx: usize,
    row_offset_f: usize,
) -> Option<GoldilocksE> {
    let width = try_opt!(o.main_width.checked_add(o.mask_width));
    let row_end = try_opt!(row_offset_f.checked_add(E_DEGREE));
    if row_end > width {
        return None;
    }
    let base = try_opt!(pos_idx.checked_mul(width));
    let off = try_opt!(base.checked_add(row_offset_f));
    let end = try_opt!(off.checked_add(E_DEGREE));
    if end > o.columns.len() {
        return None;
    }
    Some(GoldilocksE([
        o.columns[off].0,
        o.columns[off + 1].0,
        o.columns[off + 2].0,
    ]))
}

/// Extract a single base-field symbol from `Opening` lifted into `GoldilocksE`.
pub fn opening_f_as_e_symbol(
    o: &Opening,
    pos_idx: usize,
    row_offset_f: usize,
) -> Option<GoldilocksE> {
    let width = try_opt!(o.main_width.checked_add(o.mask_width));
    if row_offset_f >= width {
        return None;
    }
    let base = try_opt!(pos_idx.checked_mul(width));
    let off = try_opt!(base.checked_add(row_offset_f));
    if off >= o.columns.len() {
        return None;
    }
    Some(GoldilocksE::from_f(o.columns[off]))
}

fn read_e_vec(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    count: usize,
) -> Result<Vec<GoldilocksE>, IopError> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    let mut ok_r = true;
    while i < count && ok_r {
        match tr.recv_e(r) {
            Some(v) => out.push(v),
            None => ok_r = false,
        }
        i += 1;
    }
    if ok_r {
        Ok(out)
    } else {
        Err(IopError::TranscriptRefused)
    }
}

fn check_opening_stateless(
    root: Digest,
    shape: &OracleTreeShape,
    list: &PositionList,
    o: &Opening,
) -> Result<(), IopError> {
    if check_opening(root, shape, list, o) {
        Ok(())
    } else {
        Err(IopError::OpeningFailed)
    }
}

fn check_opening_with_session(
    root: Digest,
    shape: &OracleTreeShape,
    list: &PositionList,
    o: &Opening,
    session: &mut VerifierSession,
) -> Result<(), IopError> {
    let r_idx = session.record_index(root);
    let res = check_opening_recorded(root, shape, list, o, &mut session.records[r_idx].values);
    if res.clashed {
        Err(IopError::OpeningClashed)
    } else if !res.passed {
        Err(IopError::OpeningFailed)
    } else {
        Ok(())
    }
}

/// Verified output of `verify_base_case`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct BaseVerifyOutput {
    pub lambda: GoldilocksE,
    pub positions: PositionList,
    pub main_m: Vec<GoldilocksE>,
    pub main_r: Vec<GoldilocksE>,
}

struct BaseReadState {
    lambda: GoldilocksE,
    positions: PositionList,
    main_m: Vec<GoldilocksE>,
    mask_m: Vec<Vec<GoldilocksE>>,
    main_r: Vec<GoldilocksE>,
    mask_r: Vec<Vec<GoldilocksE>>,
    in_open: Opening,
    star_open: Opening,
}

fn base_check_params(
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    main_form: &[GoldilocksE],
    mask_forms: &[Vec<GoldilocksE>],
    n_queries: usize,
) -> Result<(), IopError> {
    if !main_code.is_valid()
        || n_masks > 2
        || mask_forms.len() != n_masks
        || (main_form.len() as u64) != main_code.ell
        || (main_code.ell as usize) > MAX_IOPP_BASE_ELL
        || (main_code.r as usize) > MAX_IOPP_BASE_R
        || n_queries == 0
        || n_queries > MAX_IOPP_QUERIES
    {
        return Err(IopError::InvalidShape);
    }
    if n_masks > 0 {
        if !mask_code.is_valid()
            || !mask_fits(main_code, mask_code)
            || (mask_code.ell as usize) > MAX_IOPP_BASE_ELL
            || (mask_code.r as usize) > MAX_IOPP_BASE_R
        {
            return Err(IopError::MaskCodeTooLong);
        }
    }
    Ok(())
}

fn base_read_rows_and_check_linear(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    main_form: &[GoldilocksE],
    mask_forms: &[Vec<GoldilocksE>],
    target: GoldilocksE,
    work_lambda: u32,
) -> Result<
    (
        GoldilocksE,
        Vec<GoldilocksE>,
        Vec<Vec<GoldilocksE>>,
        Vec<GoldilocksE>,
        Vec<Vec<GoldilocksE>>,
    ),
    IopError,
> {
    let target_star = match tr.recv_e(r) {
        Some(v) => v,
        None => return Err(IopError::TranscriptRefused),
    };
    if !tr.close_round(r, ChainKind::Algebraic, work_lambda) {
        return Err(IopError::TranscriptRefused);
    }
    let lambda = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let main_m = try_res!(read_e_vec(tr, r, main_code.ell as usize));
    let mut mask_m: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut mj: usize = 0;
    let mut read_err: Option<IopError> = None;
    while mj < n_masks && read_err.is_none() {
        match read_e_vec(tr, r, mask_code.ell as usize) {
            Ok(v) => mask_m.push(v),
            Err(e) => read_err = Some(e),
        }
        mj += 1;
    }
    if let Some(e) = read_err {
        return Err(e);
    }
    let main_r = try_res!(read_e_vec(tr, r, main_code.r as usize));
    let mut mask_r: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut rj: usize = 0;
    while rj < n_masks && read_err.is_none() {
        match read_e_vec(tr, r, mask_code.r as usize) {
            Ok(v) => mask_r.push(v),
            Err(e) => read_err = Some(e),
        }
        rj += 1;
    }
    if let Some(e) = read_err {
        return Err(e);
    }
    let mut lhs = match inner_e(main_form, &main_m) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let mut lj: usize = 0;
    let mut lin_ok = true;
    while lj < n_masks && lin_ok {
        match inner_e(&mask_forms[lj], &mask_m[lj]) {
            Some(v) => lhs = add_e(lhs, v),
            None => lin_ok = false,
        }
        lj += 1;
    }
    let rhs = add_e(target_star, mul_e(lambda, target));
    if !lin_ok || !(lhs == rhs) {
        tr.refuse(r);
        return Err(IopError::LinearCheckFailed);
    }
    Ok((lambda, main_m, mask_m, main_r, mask_r))
}

fn base_read_openings(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    main_form: &[GoldilocksE],
    mask_forms: &[Vec<GoldilocksE>],
    target: GoldilocksE,
    input_shape: &OracleTreeShape,
    star_shape: &OracleTreeShape,
    n_queries: usize,
    work_lambda: u32,
    work_pos: u32,
) -> Result<BaseReadState, IopError> {
    if let Err(e) = base_check_params(main_code, mask_code, n_masks, main_form, mask_forms, n_queries)
    {
        tr.refuse(r);
        return Err(e);
    }
    let (lambda, main_m, mask_m, main_r, mask_r) = try_res!(base_read_rows_and_check_linear(
        tr,
        r,
        main_code,
        mask_code,
        n_masks,
        main_form,
        mask_forms,
        target,
        work_lambda,
    ));
    if !tr.close_round(r, ChainKind::Positions, work_pos) {
        return Err(IopError::TranscriptRefused);
    }
    let at = match tr.chain.draw_positions(n_queries, main_code.log_n) {
        Some(pl) => pl,
        None => {
            tr.refuse(r);
            return Err(IopError::TranscriptRefused);
        }
    };
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let in_open = match read_opening(r, input_shape, &at) {
        Some(o) => o,
        None => {
            tr.refuse(r);
            return Err(IopError::OpeningFailed);
        }
    };
    let star_open = match read_opening(r, star_shape, &at) {
        Some(o) => o,
        None => {
            tr.refuse(r);
            return Err(IopError::OpeningFailed);
        }
    };
    Ok(BaseReadState {
        lambda,
        positions: at,
        main_m,
        mask_m,
        main_r,
        mask_r,
        in_open,
        star_open,
    })
}

fn base_check_symbols(
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    st: &BaseReadState,
) -> Result<(), IopError> {
    let mut qi: usize = 0;
    let mut sym_err: Option<IopError> = None;
    while qi < st.positions.len() && sym_err.is_none() {
        let x = st.positions.x[qi];
        let enc_main = symbol_at_e(main_code, x, &st.main_m, &st.main_r);
        let in_sym = opening_e_symbol(&st.in_open, qi, 0);
        let st_sym = opening_e_symbol(&st.star_open, qi, 0);
        match (enc_main, in_sym, st_sym) {
            (Some(ev), Some(iv), Some(sv)) => {
                if !(ev == add_e(sv, mul_e(st.lambda, iv))) {
                    sym_err = Some(IopError::SymbolMismatch);
                }
            }
            _ => sym_err = Some(IopError::SymbolMismatch),
        }
        let mut mi: usize = 0;
        while mi < n_masks && sym_err.is_none() {
            let mx_opt = mask_position(main_code, mask_code, x);
            let f_off = st.in_open.main_width + mi * E_DEGREE;
            let st_f_off = st.star_open.main_width + mi * E_DEGREE;
            let in_msym = opening_e_symbol(&st.in_open, qi, f_off);
            let st_msym = opening_e_symbol(&st.star_open, qi, st_f_off);
            match (mx_opt, in_msym, st_msym) {
                (Some(mx), Some(iv), Some(sv)) => {
                    match symbol_at_e(mask_code, mx, &st.mask_m[mi], &st.mask_r[mi]) {
                        Some(ev) => {
                            if !(ev == add_e(sv, mul_e(st.lambda, iv))) {
                                sym_err = Some(IopError::SymbolMismatch);
                            }
                        }
                        None => sym_err = Some(IopError::SymbolMismatch),
                    }
                }
                _ => sym_err = Some(IopError::SymbolMismatch),
            }
            mi += 1;
        }
        qi += 1;
    }
    match sym_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn base_check_one_tree_shape(
    main_code: Code,
    n_masks: usize,
    shape: &OracleTreeShape,
) -> bool {
    if shape.log_n != main_code.log_n {
        return false;
    }
    if shape.main_width() != E_DEGREE {
        return false;
    }
    let exp_mask_w = match n_masks.checked_mul(E_DEGREE) {
        Some(v) => v,
        None => return false,
    };
    if shape.mask_width() != exp_mask_w {
        return false;
    }
    if main_code.r > 0 {
        if shape.allow_zero_salt || !salt_length_valid(shape.salt_bytes, false) {
            return false;
        }
    } else if !salt_length_valid(shape.salt_bytes, shape.allow_zero_salt) {
        return false;
    }
    true
}

fn base_check_tree_shapes(
    main_code: Code,
    n_masks: usize,
    input_root: Digest,
    input_shape: &OracleTreeShape,
    star_root: Digest,
    star_shape: &OracleTreeShape,
) -> Result<(), IopError> {
    if input_root == star_root {
        return Err(IopError::InvalidShape);
    }
    if !base_check_one_tree_shape(main_code, n_masks, input_shape) {
        return Err(IopError::InvalidShape);
    }
    if !base_check_one_tree_shape(main_code, n_masks, star_shape) {
        return Err(IopError::InvalidShape);
    }
    Ok(())
}

/// Stateless verification of the BASE step of a constrained interleaved-code RS-IOPP (`blocks/iop/base_case.h`).
/// Supports BOTH ZK (`r > 0`, salted Merkle leaves) and `non_zk` (`r == 0`, `salt_bytes == 0`)!
pub fn verify_base_case(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    main_form: &[GoldilocksE],
    mask_forms: &[Vec<GoldilocksE>],
    target: GoldilocksE,
    input_root: Digest,
    input_shape: &OracleTreeShape,
    star_root: Digest,
    star_shape: &OracleTreeShape,
    n_queries: usize,
    work_lambda: u32,
    work_pos: u32,
) -> Result<BaseVerifyOutput, IopError> {
    if let Err(e) =
        base_check_tree_shapes(main_code, n_masks, input_root, input_shape, star_root, star_shape)
    {
        tr.refuse(r);
        return Err(e);
    }
    let st = try_res!(base_read_openings(
        tr,
        r,
        main_code,
        mask_code,
        n_masks,
        main_form,
        mask_forms,
        target,
        input_shape,
        star_shape,
        n_queries,
        work_lambda,
        work_pos,
    ));
    if let Err(e) = check_opening_stateless(input_root, input_shape, &st.positions, &st.in_open) {
        tr.refuse(r);
        return Err(e);
    }
    if let Err(e) = check_opening_stateless(star_root, star_shape, &st.positions, &st.star_open) {
        tr.refuse(r);
        return Err(e);
    }
    if let Err(e) = base_check_symbols(main_code, mask_code, n_masks, &st) {
        tr.refuse(r);
        return Err(e);
    }
    Ok(BaseVerifyOutput {
        lambda: st.lambda,
        positions: st.positions,
        main_m: st.main_m,
        main_r: st.main_r,
    })
}

/// Stateful verification of the BASE step against `VerifierSession` (enforcing cross-opening vertex consistency).
pub fn verify_base_case_recorded(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    main_code: Code,
    mask_code: Code,
    n_masks: usize,
    main_form: &[GoldilocksE],
    mask_forms: &[Vec<GoldilocksE>],
    target: GoldilocksE,
    input_root: Digest,
    input_shape: &OracleTreeShape,
    star_root: Digest,
    star_shape: &OracleTreeShape,
    n_queries: usize,
    work_lambda: u32,
    work_pos: u32,
    session: &mut VerifierSession,
) -> Result<BaseVerifyOutput, IopError> {
    if let Err(e) =
        base_check_tree_shapes(main_code, n_masks, input_root, input_shape, star_root, star_shape)
    {
        tr.refuse(r);
        return Err(e);
    }
    let st = try_res!(base_read_openings(
        tr,
        r,
        main_code,
        mask_code,
        n_masks,
        main_form,
        mask_forms,
        target,
        input_shape,
        star_shape,
        n_queries,
        work_lambda,
        work_pos,
    ));
    if let Err(e) =
        check_opening_with_session(input_root, input_shape, &st.positions, &st.in_open, session)
    {
        tr.refuse(r);
        return Err(e);
    }
    if let Err(e) =
        check_opening_with_session(star_root, star_shape, &st.positions, &st.star_open, session)
    {
        tr.refuse(r);
        return Err(e);
    }
    if let Err(e) = base_check_symbols(main_code, mask_code, n_masks, &st) {
        tr.refuse(r);
        return Err(e);
    }
    Ok(BaseVerifyOutput {
        lambda: st.lambda,
        positions: st.positions,
        main_m: st.main_m,
        main_r: st.main_r,
    })
}

/// Output of verifying a CS (`R_CS` / `R_LOC`) query round: opened positions, optional batching
/// challenge `theta`, and folded single-row symbols `y` at every queried position.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct CsRoundOut {
    pub positions: PositionList,
    pub theta: GoldilocksE,
    pub folded_main_symbols: Vec<GoldilocksE>,
}

fn cs_fold_opened_main(
    open: &Opening,
    n_pos: usize,
    k: u32,
    gamma: &[GoldilocksE],
) -> Result<Vec<GoldilocksE>, IopError> {
    if k > MAX_CS_FOLD_K || gamma.len() != (k as usize) {
        return Err(IopError::InvalidShape);
    }
    if open.main_width == 0 || (open.main_width % E_DEGREE) != 0 {
        return Err(IopError::InvalidShape);
    }
    let n_rows = 1usize << (k as usize);
    let actual_rows = open.main_width / E_DEGREE;
    if actual_rows > n_rows {
        return Err(IopError::InvalidShape);
    }
    let eq_g = match eq_table(gamma) {
        Some(v) => v,
        None => return Err(IopError::InvalidShape),
    };
    if eq_g.len() != n_rows {
        return Err(IopError::InvalidShape);
    }
    let mut folded_main_symbols: Vec<GoldilocksE> = Vec::new();
    let mut qi: usize = 0;
    let mut fold_ok = true;
    while qi < n_pos && fold_ok {
        let mut acc = zero_e();
        let mut b: usize = 0;
        while b < actual_rows && fold_ok {
            let row_off = b * E_DEGREE;
            if row_off + E_DEGREE <= open.main_width {
                match opening_e_symbol(open, qi, row_off) {
                    Some(v) => acc = add_e(acc, mul_e(eq_g[b], v)),
                    None => fold_ok = false,
                }
            } else {
                fold_ok = false;
            }
            b += 1;
        }
        if fold_ok {
            folded_main_symbols.push(acc);
        }
        qi += 1;
    }
    if fold_ok {
        Ok(folded_main_symbols)
    } else {
        Err(IopError::SymbolMismatch)
    }
}

fn cs_check_old_shape(old_code: Code, old_shape: &OracleTreeShape, k: u32) -> bool {
    if !old_code.is_valid() || k > MAX_CS_FOLD_K {
        return false;
    }
    if old_shape.log_n != old_code.log_n {
        return false;
    }
    let mw = old_shape.main_width();
    if mw == 0 || (mw % E_DEGREE) != 0 {
        return false;
    }
    let max_rows = 1usize << (k as usize);
    (mw / E_DEGREE) <= max_rows
}

fn cs_read_and_draw(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    old_code: Code,
    old_shape: &OracleTreeShape,
    k: u32,
    gamma: &[GoldilocksE],
    n_queries: usize,
    draw_theta: bool,
    work_pos: u32,
) -> Result<(PositionList, GoldilocksE, Opening), IopError> {
    if !cs_check_old_shape(old_code, old_shape, k)
        || gamma.len() != (k as usize)
        || n_queries == 0
        || n_queries > MAX_IOPP_QUERIES
    {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    if !tr.close_round(r, ChainKind::Positions, work_pos) {
        return Err(IopError::TranscriptRefused);
    }
    let at = match tr.chain.draw_positions(n_queries, old_code.log_n) {
        Some(pl) => pl,
        None => {
            tr.refuse(r);
            return Err(IopError::TranscriptRefused);
        }
    };
    let theta = if draw_theta { tr.draw_e(r) } else { zero_e() };
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let open = match read_opening(r, old_shape, &at) {
        Some(o) => o,
        None => {
            tr.refuse(r);
            return Err(IopError::OpeningFailed);
        }
    };
    Ok((at, theta, open))
}

/// Stateless verification of a Code-Switch (`CS` / `CS^sigma`) positions + opening + row-folding round.
pub fn verify_cs_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    old_code: Code,
    old_root: Digest,
    old_shape: &OracleTreeShape,
    k: u32,
    gamma: &[GoldilocksE],
    n_queries: usize,
    draw_theta: bool,
    work_pos: u32,
) -> Result<CsRoundOut, IopError> {
    let (at, theta, open) = try_res!(cs_read_and_draw(
        tr, r, old_code, old_shape, k, gamma, n_queries, draw_theta, work_pos
    ));
    if let Err(e) = check_opening_stateless(old_root, old_shape, &at, &open) {
        tr.refuse(r);
        return Err(e);
    }
    let folded_main_symbols = match cs_fold_opened_main(&open, at.len(), k, gamma) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    Ok(CsRoundOut {
        positions: at,
        theta,
        folded_main_symbols,
    })
}

/// Stateful verification of a Code-Switch (`CS` / `CS^sigma`) round against `VerifierSession`.
pub fn verify_cs_round_recorded(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    old_code: Code,
    old_root: Digest,
    old_shape: &OracleTreeShape,
    k: u32,
    gamma: &[GoldilocksE],
    n_queries: usize,
    draw_theta: bool,
    work_pos: u32,
    session: &mut VerifierSession,
) -> Result<CsRoundOut, IopError> {
    let (at, theta, open) = try_res!(cs_read_and_draw(
        tr, r, old_code, old_shape, k, gamma, n_queries, draw_theta, work_pos
    ));
    if let Err(e) = check_opening_with_session(old_root, old_shape, &at, &open, session) {
        tr.refuse(r);
        return Err(e);
    }
    let folded_main_symbols = match cs_fold_opened_main(&open, at.len(), k, gamma) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    Ok(CsRoundOut {
        positions: at,
        theta,
        folded_main_symbols,
    })
}
