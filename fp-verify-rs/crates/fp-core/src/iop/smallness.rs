//! Approximate range check / smallness test verifier primitives (`tail` / `HTailF2` / `RNG`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/vf_smallness_test.h` (`T2D0`, `T2D1`, `t2BL`, `t2fKappaByText`)
//! - `FlashProve/verifier/src/vf_lookup_helpers.h` (`HPiece`, `placeZ`)
//! - `FlashProve/blocks/iop/rng.h` (trit random combinations `{-1, 0, 1}`)

use alloc::vec::Vec;
use crate::chain::{ChainKind, VerifierTranscript};
use crate::field::{
    add_e, ceil_log2, mul_e, neg_e, one_e, sub_e, zero_e, GoldilocksE, GoldilocksF,
};
use crate::iop::IopError;
use crate::reader::SliceReader;

/// Digit widths of `Z + 2^LBZ` (`LBZ = 17`, `|Z| < 2^17`, `Z + 2^17 in [0, 2^18)`).
pub const SMALLNESS_LBZ: u32 = 17;
pub const SMALLNESS_D0: u32 = 10;
pub const SMALLNESS_D1: u32 = 8;
pub const SMALLNESS_MAX_TRITS: usize = 1_048_576;
pub const SMALLNESS_MAX_PIECES: usize = 4096;

/// Power-of-two block split of `0 .. r` into aligned `(first_row, length)` blocks
/// (matches `t2BL` in `vf_smallness_test.h`, e.g. `160 -> [(0, 128), (128, 32)]`).
pub fn t2_block_split(r: u64) -> Option<Vec<(u64, u64)>> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut r0: u64 = 0;
    let mut valid = true;
    while r0 < r && valid {
        let mut rp: u64 = 1;
        let rem = r - r0;
        while rp <= (rem / 2) {
            rp <<= 1;
        }
        if (r0 & (rp - 1)) != 0 {
            valid = false;
        } else {
            out.push((r0, rp));
            r0 += rp;
        }
    }
    if valid {
        Some(out)
    } else {
        None
    }
}

/// Smallness lookup piece descriptor (matches `HPiece` in `vf_lookup_helpers.h`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SmallnessPiece {
    pub tree: u32,
    pub row: u32,
    pub r0: u64,
    pub r_p: u64,
    pub c0: u64,
    pub c_p: u64,
    pub cp_pow2: u64,
    pub off: u64,
    pub a: u32,
    pub b: u32,
}

fn pow2_at_least(v: u64) -> Option<u64> {
    if v > (1u64 << 63) {
        return None;
    }
    let mut p: u64 = 1;
    while p < v {
        p <<= 1;
    }
    Some(p)
}

/// Lay out `pieces` largest-first so every piece offset `off` is aligned to `2^b`,
/// returning `(laid_pieces, call_n)` (matches `placeZ` in `vf_lookup_helpers.h`).
pub fn place_z_pieces(pieces: &[SmallnessPiece]) -> Result<(Vec<SmallnessPiece>, u32), IopError> {
    let n = pieces.len();
    if n > SMALLNESS_MAX_PIECES {
        return Err(IopError::AllocationCapExceeded);
    }
    let mut out: Vec<SmallnessPiece> = Vec::new();
    let mut i: usize = 0;
    let mut valid = true;
    while i < n && valid {
        let mut p = pieces[i];
        if p.r_p == 0 || (p.r_p & (p.r_p - 1)) != 0 || p.c_p == 0 {
            valid = false;
        } else {
            p.a = ceil_log2(p.r_p);
            match pow2_at_least(p.c_p) {
                Some(cp) => {
                    p.cp_pow2 = cp;
                    p.b = p.a.saturating_add(ceil_log2(cp));
                    if p.b >= 62 {
                        valid = false;
                    } else {
                        out.push(p);
                    }
                }
                None => valid = false,
            }
        }
        i += 1;
    }
    if !valid {
        return Err(IopError::SmallnessBoundsInvalid);
    }
    // Stable descending insertion sort by `b`
    let mut ord: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    while k < n {
        ord.push(k);
        let mut j = k;
        while j > 0 && out[ord[j - 1]].b < out[ord[j]].b {
            let a = ord[j - 1];
            let b = ord[j];
            ord[j - 1] = b;
            ord[j] = a;
            j -= 1;
        }
        k += 1;
    }
    let mut off: u64 = 0;
    let mut oi: usize = 0;
    while oi < n && valid {
        let idx = ord[oi];
        let span = 1u64 << out[idx].b;
        if (off & (span - 1)) != 0 {
            valid = false;
        } else {
            out[idx].off = off;
            match off.checked_add(span) {
                Some(next) => off = next,
                None => valid = false,
            }
        }
        oi += 1;
    }
    if !valid {
        return Err(IopError::SmallnessBoundsInvalid);
    }
    let c_n_raw = ceil_log2(off);
    let call_n = if c_n_raw < 10 { 10 } else { c_n_raw };
    Ok((out, call_n))
}

/// Draw `count` random trits in `{-1, 0, 1}` (`Pr[0]=1/2, Pr[+1]=Pr[-1]=1/4`) from `tr`
/// after closing a `ChainKind::Bits` round (matches `drawMatrixF` / `BitsDraw::trits`).
pub fn draw_smallness_trits(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    count: usize,
    work_bits: u32,
) -> Result<Vec<i8>, IopError> {
    if count > SMALLNESS_MAX_TRITS {
        tr.refuse(r);
        return Err(IopError::AllocationCapExceeded);
    }
    if !tr.close_round(r, ChainKind::Bits, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    match tr.chain.draw_trits(count) {
        Some(v) => Ok(v),
        None => {
            tr.refuse(r);
            Err(IopError::TranscriptRefused)
        }
    }
}

/// Recompose `Z = d0 + 2^10 * d1 - 2^17` in `GoldilocksE` and verify `Z == d0 + 1024*d1 - 131072`.
#[inline(always)]
pub fn smallness_recompose_z_e(d0: GoldilocksE, d1: GoldilocksE) -> GoldilocksE {
    let shift10 = GoldilocksF::from_u64(1u64 << SMALLNESS_D0);
    let off = GoldilocksE::from_f(GoldilocksF::from_u64(1u64 << SMALLNESS_LBZ));
    sub_e(add_e(d0, d1.scale(shift10)), off)
}

/// Verify integer digit decomposition `z_val + 2^17 == d0 + 2^10 * d1` with `d0 < 2^10, d1 < 2^8`.
pub fn verify_smallness_digit_decomp(z_val: i64, d0: u32, d1: u32) -> Result<(), IopError> {
    if d0 >= (1u32 << SMALLNESS_D0) || d1 >= (1u32 << SMALLNESS_D1) {
        return Err(IopError::SmallnessDigitMismatch);
    }
    let off = 1i64 << SMALLNESS_LBZ;
    let lhs = match z_val.checked_add(off) {
        Some(v) => v,
        None => return Err(IopError::SmallnessDigitMismatch),
    };
    let rhs = (d0 as i64) + ((d1 as i64) << SMALLNESS_D0);
    if lhs != rhs {
        return Err(IopError::SmallnessDigitMismatch);
    }
    Ok(())
}

/// Compute `theta^c` sequentially (`t2fKappaByText` in `vf_smallness_test.h`).
pub fn t2_kappa_by_text(theta: GoldilocksE, c: u32) -> GoldilocksE {
    let mut power = one_e();
    let mut i: u32 = 0;
    while i < c {
        power = mul_e(power, theta);
        i += 1;
    }
    power
}

/// Verify a single smallness tie equation `sum_j trit[j] * cell[j] == z_expected` over `GoldilocksE`.
pub fn verify_smallness_tie_e(
    cells: &[GoldilocksE],
    trits: &[i8],
    z_expected: GoldilocksE,
) -> Result<(), IopError> {
    if cells.len() != trits.len() {
        return Err(IopError::SmallnessBoundsInvalid);
    }
    let mut acc = zero_e();
    let mut j: usize = 0;
    let mut valid = true;
    while j < cells.len() && valid {
        let t = trits[j];
        if t == 1 {
            acc = add_e(acc, cells[j]);
        } else if t == -1 {
            acc = add_e(acc, neg_e(cells[j]));
        } else if t != 0 {
            valid = false;
        }
        j += 1;
    }
    if !valid {
        return Err(IopError::SmallnessBoundsInvalid);
    }
    if !(acc == z_expected) {
        return Err(IopError::SmallnessTieMismatch);
    }
    Ok(())
}
