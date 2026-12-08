//! `BAT`, `SPLIT`, `FOLDEQ`, `LIN`, and `LINK` batching & cross-segment verification primitives.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/bat.h` (`Bat::combine`, `Bat::run`, `Bat::sigma`)
//! - `FlashProve/blocks/iop/split.h` (`Split::verify`)
//! - `FlashProve/blocks/iop/foldeq.h` (`VectorLay`, `IndexShape`, `FoldeqShape`, `foldeq_fault`)
//! - `FlashProve/blocks/iop/lin.h` (`LIN_LABEL_SHARED`, `LIN_LABEL_SECOND`, `LinBindingShape`, `lin_binding_root`)
//! - `FlashProve/blocks/iop/link.h` (`LINK_LABEL`, `LinkShape`, `link_lists`, `link_fault`)

use alloc::vec::Vec;
use crate::chain::{ChainKind, VerifierSession, VerifierTranscript};
use crate::code::Code;
use crate::field::{
    add_e, ceil_log2, eq_table, eval_mle_e, mul_e, one_e, scale_e, sub_e, zero_e, GoldilocksE,
    E_DEGREE,
};
use crate::hash::{salt_length_valid, Digest};
use crate::iop::iopp::{iopp_check_stages, IoppStage, OracleShape};
use crate::iop::IopError;
use crate::reader::SliceReader;
use crate::tree::{
    check_opening, check_opening_recorded, read_opening, OracleTreeShape, PositionList,
};

// Re-export LinBinding primitives from `crate::tree` for a unified `iop::lin` surface.
pub use crate::tree::{
    lin_binding_leaf, lin_binding_root, lin_binding_vertex, LinBindingRoot, LinBindingShape,
};

/// Chain labels for LIN and LINK (blocks/iop/lin.h & link.h).
pub const LIN_LABEL_SHARED: u64 = 0x4c49_4e01;
pub const LIN_LABEL_SECOND: u64 = 0x4c49_4e02;
pub const LINK_LABEL: u64 = 0x4c4e_4b01;

pub const MAX_BAT_ROWS: usize = 8192;
pub const MAX_FOLDEQ_V: u32 = 24;

// ---- BAT: Linear claim batching (blocks/iop/bat.h) ----

/// Combine `targets[0..J]` under powers of `x`: `sum_{i=0}^{J-1} x^i * targets[i]`
/// (matches `Bat::combine` target accumulation).
pub fn bat_combine_targets(targets: &[GoldilocksE], x: GoldilocksE) -> GoldilocksE {
    let mut acc = zero_e();
    let mut pow = one_e();
    let mut i: usize = 0;
    while i < targets.len() {
        acc = add_e(acc, mul_e(pow, targets[i]));
        pow = mul_e(pow, x);
        i += 1;
    }
    acc
}

/// Combine `vectors[0..J]` (all of equal length `len`) under powers of `x`:
/// `out[c] = sum_{i=0}^{J-1} x^i * vectors[i][c]`.
pub fn bat_combine_vectors(
    vectors: &[Vec<GoldilocksE>],
    x: GoldilocksE,
) -> Option<Vec<GoldilocksE>> {
    if vectors.len() == 0 || vectors.len() > MAX_BAT_ROWS {
        return None;
    }
    let len = vectors[0].len();
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut z: usize = 0;
    while z < len {
        out.push(zero_e());
        z += 1;
    }
    let mut pow = one_e();
    let mut i: usize = 0;
    let mut valid = true;
    while i < vectors.len() && valid {
        if vectors[i].len() != len {
            valid = false;
        } else {
            let mut c: usize = 0;
            while c < len {
                out[c] = add_e(out[c], mul_e(pow, vectors[i][c]));
                c += 1;
            }
            pow = mul_e(pow, x);
        }
        i += 1;
    }
    if valid {
        Some(out)
    } else {
        None
    }
}

/// Execute a `BAT` / `BAT-sigma` verifier round on `tr`: closes `ChainKind::Algebraic`,
/// draws batching challenge `x`, and returns `(x, combined_target)`.
pub fn verify_bat_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    targets: &[GoldilocksE],
    work_bits: u32,
) -> Result<(GoldilocksE, GoldilocksE), IopError> {
    if targets.len() == 0 || targets.len() > MAX_BAT_ROWS {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    if !tr.close_round(r, ChainKind::Algebraic, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let x = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let combined = bat_combine_targets(targets, x);
    Ok((x, combined))
}

// ---- SPLIT: Cross-group linear claim splitting (blocks/iop/split.h) ----

/// Output of verifying one `SPLIT` step (`first_target = share`, `second_target = target - share`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SplitOut {
    pub share: GoldilocksE,
    pub first_target: GoldilocksE,
    pub second_target: GoldilocksE,
}

/// Verify a `SPLIT` step on `tr`: reads `share in E`, closes `ChainKind::Empty`, and returns
/// `(share, target - share)` (matches `blk::Split::verify`).
pub fn verify_split_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    target: GoldilocksE,
) -> Result<SplitOut, IopError> {
    let share = match tr.recv_e(r) {
        Some(v) => v,
        None => return Err(IopError::TranscriptRefused),
    };
    if !tr.close_round(r, ChainKind::Empty, 0) {
        return Err(IopError::TranscriptRefused);
    }
    Ok(SplitOut {
        share,
        first_target: share,
        second_target: sub_e(target, share),
    })
}

// ---- VectorLay, IndexShape & FOLDEQ (blocks/iop/foldeq.h) ----

/// Placement of a vector in an oracle message's main table (matches `blk::VectorLay`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct VectorLay {
    pub row_bits: u32,
    pub place_bits: u32,
    pub rows_high: bool,
}

impl VectorLay {
    #[inline(always)]
    pub fn bits(&self) -> u32 {
        self.row_bits.saturating_add(self.place_bits)
    }

    pub fn index(&self, j: u64) -> Option<u64> {
        let b = self.bits();
        if b >= 64 || (j >> b) != 0 {
            return None;
        }
        if self.rows_high {
            let mask = (1u64 << self.place_bits) - 1;
            Some((j >> self.place_bits) | ((j & mask) << self.row_bits))
        } else {
            Some(j)
        }
    }

    pub fn entry_at(&self, index: u64) -> Option<u64> {
        let b = self.bits();
        if b >= 64 || (index >> b) != 0 {
            return None;
        }
        if self.rows_high {
            let mask = (1u64 << self.row_bits) - 1;
            Some((index >> self.row_bits) | ((index & mask) << self.place_bits))
        } else {
            Some(index)
        }
    }
}

/// Committed table shape (matches `blk::IndexShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct IndexShape {
    pub code: Code,
    pub v: u32,
    pub answers: u32,
    pub salt_bytes: u64,
    pub non_zk: bool,
}

impl IndexShape {
    #[inline(always)]
    pub fn rows(&self) -> Option<u64> {
        if self.v >= 64 {
            None
        } else {
            Some(1u64 << self.v)
        }
    }

    /// Number of plain (non-pad) entries per row: `ell - 3 * answers` (matches `IndexShape::plain`).
    pub fn plain(&self) -> Option<u64> {
        let pad_syms = (E_DEGREE as u64).checked_mul(self.answers as u64);
        match pad_syms {
            Some(ps) => {
                if self.code.ell >= ps {
                    Some(self.code.ell - ps)
                } else {
                    None
                }
            }
            None => None,
        }
    }

    #[inline(always)]
    pub fn cube_bits(&self) -> u32 {
        self.code.log_ell()
    }

    pub fn is_valid(&self) -> bool {
        if !self.code.is_valid() || self.v > MAX_FOLDEQ_V || self.answers < 1 {
            return false;
        }
        if !salt_length_valid(self.salt_bytes, self.non_zk) {
            return false;
        }
        match self.plain() {
            Some(p) => p > 0,
            None => false,
        }
    }
}

fn validate_foldeq_table_shape(
    table_shape: &OracleTreeShape,
    index_shape: &IndexShape,
    n_rows: usize,
    at: &PositionList,
) -> bool {
    if table_shape.log_n != index_shape.code.log_n {
        return false;
    }
    if table_shape.salt_bytes != index_shape.salt_bytes {
        return false;
    }
    if table_shape.allow_zero_salt != index_shape.non_zk {
        return false;
    }
    if table_shape.mask_width() != 0 || table_shape.main_width() != n_rows {
        return false;
    }
    at.log_n == index_shape.code.log_n
}

fn check_foldeq_opening_stateless(
    table_root: Digest,
    table_shape: &OracleTreeShape,
    at: &PositionList,
    open: &crate::tree::Opening,
) -> Result<(), IopError> {
    if check_opening(table_root, table_shape, at, open) {
        Ok(())
    } else {
        Err(IopError::OpeningFailed)
    }
}

fn check_foldeq_opening_recorded(
    table_root: Digest,
    table_shape: &OracleTreeShape,
    at: &PositionList,
    open: &crate::tree::Opening,
    session: &mut VerifierSession,
) -> Result<(), IopError> {
    let r_idx = session.record_index(table_root);
    let res = check_opening_recorded(
        table_root,
        table_shape,
        at,
        open,
        &mut session.records[r_idx].values,
    );
    if res.clashed {
        Err(IopError::OpeningClashed)
    } else if !res.passed {
        Err(IopError::OpeningFailed)
    } else {
        Ok(())
    }
}

fn fold_foldeq_opened_columns(
    open: &crate::tree::Opening,
    eq_g: &[GoldilocksE],
    n_pos: usize,
    n_rows: usize,
) -> Vec<GoldilocksE> {
    let width = open.main_width.saturating_add(open.mask_width);
    let mut folded: Vec<GoldilocksE> = Vec::new();
    let mut qi: usize = 0;
    while qi < n_pos {
        let base = qi * width;
        let mut acc = zero_e();
        let mut row: usize = 0;
        while row < n_rows {
            let sym = open.columns[base + row];
            if !sym.is_zero() {
                acc = add_e(acc, scale_e(sym.0, eq_g[row]));
            }
            row += 1;
        }
        folded.push(acc);
        qi += 1;
    }
    folded
}

/// Stateless verification of a `FOLDEQ` committed-table column opening at positions `at`
/// (matches `foldeq_columns_verify`).
pub fn verify_foldeq_columns(
    r: &mut SliceReader<'_>,
    table_root: Digest,
    table_shape: &OracleTreeShape,
    index_shape: &IndexShape,
    gamma: &[GoldilocksE],
    at: &PositionList,
) -> Result<Vec<GoldilocksE>, IopError> {
    if !index_shape.is_valid() || gamma.len() != (index_shape.v as usize) {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let n_rows = match index_shape.rows() {
        Some(v) => v as usize,
        None => {
            r.refuse();
            return Err(IopError::InvalidShape);
        }
    };
    if !validate_foldeq_table_shape(table_shape, index_shape, n_rows, at) {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let eq_g = match eq_table(gamma) {
        Some(v) => v,
        None => {
            r.refuse();
            return Err(IopError::InvalidShape);
        }
    };
    if eq_g.len() != n_rows {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let open = match read_opening(r, table_shape, at) {
        Some(o) => o,
        None => {
            r.refuse();
            return Err(IopError::OpeningFailed);
        }
    };
    if open.main_width != n_rows || open.mask_width != 0 {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    match check_foldeq_opening_stateless(table_root, table_shape, at, &open) {
        Ok(()) => Ok(fold_foldeq_opened_columns(&open, &eq_g, at.len(), n_rows)),
        Err(e) => {
            r.refuse();
            Err(e)
        }
    }
}

/// Stateful verification of a `FOLDEQ` committed-table column opening against `VerifierSession`.
pub fn verify_foldeq_columns_recorded(
    r: &mut SliceReader<'_>,
    table_root: Digest,
    table_shape: &OracleTreeShape,
    index_shape: &IndexShape,
    gamma: &[GoldilocksE],
    at: &PositionList,
    session: &mut VerifierSession,
) -> Result<Vec<GoldilocksE>, IopError> {
    if !index_shape.is_valid() || gamma.len() != (index_shape.v as usize) {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let n_rows = match index_shape.rows() {
        Some(v) => v as usize,
        None => {
            r.refuse();
            return Err(IopError::InvalidShape);
        }
    };
    if !validate_foldeq_table_shape(table_shape, index_shape, n_rows, at) {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let eq_g = match eq_table(gamma) {
        Some(v) => v,
        None => {
            r.refuse();
            return Err(IopError::InvalidShape);
        }
    };
    if eq_g.len() != n_rows {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    let open = match read_opening(r, table_shape, at) {
        Some(o) => o,
        None => {
            r.refuse();
            return Err(IopError::OpeningFailed);
        }
    };
    if open.main_width != n_rows || open.mask_width != 0 {
        r.refuse();
        return Err(IopError::InvalidShape);
    }
    match check_foldeq_opening_recorded(table_root, table_shape, at, &open, session) {
        Ok(()) => Ok(fold_foldeq_opened_columns(&open, &eq_g, at.len(), n_rows)),
        Err(e) => {
            r.refuse();
            Err(e)
        }
    }
}

// ---- LIN claim checks (blocks/iop/lin.h) ----

/// Linear-evaluation claim accumulator mirroring `LinClaim` and `(Eval)/(Fold)/(Dot)` in `lin.h`.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinClaimAcc {
    pub k_lo: u32,
    pub v: u32,
    pub matrix_rows: u64,
    pub psi: Vec<GoldilocksE>,
    pub target: GoldilocksE,
}

impl LinClaimAcc {
    #[inline(always)]
    pub fn k_col(&self) -> u32 {
        self.k_lo.saturating_add(self.v)
    }

    #[inline(always)]
    pub fn k_row(&self) -> u32 {
        ceil_log2(self.matrix_rows)
    }

    pub fn is_valid(&self) -> bool {
        self.matrix_rows >= 1
            && self.k_lo <= 30
            && self.k_row() <= 30
            && self.k_col() <= 60
            && self.psi.len() == (self.k_col() as usize)
    }
}

/// Check `(Eval)`: `MLE(w_vec, psi) + mask_contrib == target` (matches `lin_eval_row`).
pub fn lin_check_eval(
    w_vec: &[GoldilocksE],
    psi: &[GoldilocksE],
    mask_contrib: GoldilocksE,
    target: GoldilocksE,
) -> Result<(), IopError> {
    let val = match eval_mle_e(w_vec, psi) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    if !(add_e(val, mask_contrib) == target) {
        return Err(IopError::LinearCheckFailed);
    }
    Ok(())
}

/// Check `(Dot)`: `<g_weights, omega[..matrix_rows]> == MLE(w_vec, psi_star)` (matches `lin_dot_row`).
pub fn lin_check_dot(
    g_weights: &[GoldilocksE],
    omega: &[GoldilocksE],
    w_vec: &[GoldilocksE],
    psi_star: &[GoldilocksE],
) -> Result<(), IopError> {
    if g_weights.len() != omega.len() {
        return Err(IopError::LinShapeInvalid);
    }
    let mut lhs = zero_e();
    let mut i: usize = 0;
    while i < g_weights.len() {
        lhs = add_e(lhs, mul_e(g_weights[i], omega[i]));
        i += 1;
    }
    let rhs = match eval_mle_e(w_vec, psi_star) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    if !(lhs == rhs) {
        return Err(IopError::LinearCheckFailed);
    }
    Ok(())
}

/// Check `(Fold)`: `MLE(omega, zeta) == sum_{y < matrix_rows} eq(zeta, y) * sum_{j < 2^k_lo} eq(psi_lo, j) * u[j + 2^k_lo * y]`
/// (matches `lin_fold_row`).
pub fn lin_check_fold(
    omega: &[GoldilocksE],
    u_folded: &[GoldilocksE],
    psi_lo: &[GoldilocksE],
    zeta: &[GoldilocksE],
    k_lo: u32,
) -> Result<(), IopError> {
    if psi_lo.len() != (k_lo as usize) || k_lo > 20 {
        return Err(IopError::LinShapeInvalid);
    }
    let lhs = match eval_mle_e(omega, zeta) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    let eq_p = match eq_table(psi_lo) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    let eq_z = match eq_table(zeta) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    let cols_per_row = 1usize << (k_lo as usize);
    let m_rows = omega.len();
    let need_u = match m_rows.checked_mul(cols_per_row) {
        Some(v) => v,
        None => return Err(IopError::LinShapeInvalid),
    };
    if m_rows > eq_z.len() || need_u > u_folded.len() {
        return Err(IopError::LinShapeInvalid);
    }
    let mut rhs = zero_e();
    let mut y: usize = 0;
    while y < m_rows {
        let mut row_dot = zero_e();
        let base = y * cols_per_row;
        let mut j: usize = 0;
        while j < cols_per_row {
            row_dot = add_e(row_dot, mul_e(eq_p[j], u_folded[base + j]));
            j += 1;
        }
        rhs = add_e(rhs, mul_e(eq_z[y], row_dot));
        y += 1;
    }
    if !(lhs == rhs) {
        return Err(IopError::LinearCheckFailed);
    }
    Ok(())
}

// ---- LINK: Cross-table equality verification (blocks/iop/link.h) ----

/// Shape of a LINK proof tying a further committed table to the first (anchor) table
/// (matches `blk::LinkShape`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinkShape {
    pub table: IndexShape,
    pub columns_first: usize,
    pub columns_further: usize,
    pub code_idx: usize,
    pub mask_code_idx: usize,
    pub rows: usize,
    pub rows_high: bool,
    pub later: Vec<IoppStage>,
}

impl LinkShape {
    pub fn cut(&self) -> Option<u64> {
        self.table.plain()
    }

    pub fn entry_bits(&self) -> u32 {
        self.table.cube_bits()
    }

    /// Construct full IOPP stage list (first stage = group of the two folded rows, followed by `later`).
    pub fn stages(&self) -> Vec<IoppStage> {
        let mut st: Vec<IoppStage> = Vec::new();
        st.push(IoppStage {
            code_idx: self.code_idx,
            mask_code_idx: self.mask_code_idx,
            k: 1u32.saturating_add(ceil_log2(self.rows as u64)),
            h: 0,
        });
        let mut i: usize = 0;
        while i < self.later.len() {
            st.push(self.later[i]);
            i += 1;
        }
        st
    }
}

fn foldeq_tail_first(c: Code) -> Option<u64> {
    let lr = c.log_r();
    if lr >= 64 {
        return None;
    }
    let step = 1u64 << lr;
    let num = try_opt!(c.ell.checked_add(step - 1));
    let q = num / step;
    q.checked_mul(step)
}

fn foldeq_entries(c: Code) -> Option<u64> {
    let tf = try_opt!(foldeq_tail_first(c));
    tf.checked_add(c.r)
}

/// Number of leading entries of a folded row that fit in `G_u` before any main-table pad
/// (matches `blk::vector_room` in `blocks/iop/foldeq.h`).
pub fn foldeq_vector_room(u: &OracleShape, rows_high: bool) -> u64 {
    if u.main_rows == 0 || !u.main_code.is_valid() {
        return 0;
    }
    let row_bits = ceil_log2(u.main_rows as u64);
    let place_bits = u.main_code.log_ell();
    let lay = VectorLay {
        row_bits,
        place_bits,
        rows_high,
    };
    if !rows_high {
        if row_bits >= 64 || (u.main_rows as u64) != (1u64 << row_bits) {
            return 0;
        }
    }
    if lay.bits() > 60 {
        return 0;
    }
    let mut room = (u.main_rows as u64) << place_bits;
    if u.answers > 0 {
        match crate::iop::iopp::send_pad(u) {
            Some(pads) => {
                let mut i: usize = 0;
                while i < pads.len() {
                    if pads[i].part == crate::iop::iopp::OraclePart::Main {
                        if let Some(e) = lay.entry_at(pads[i].index) {
                            if e < room {
                                room = e;
                            }
                        }
                    }
                    i += 1;
                }
            }
            None => return 0,
        }
    }
    room
}

/// Validate `LinkShape` against `(base_codes, mask_codes)` and `samples`
/// (matches `blk::link_fault` + `blk::foldeq_fault` in `link.h` / `foldeq.h`).
pub fn link_check_shape(
    base_codes: &[Code],
    mask_codes: &[Code],
    s: &LinkShape,
    samples: u64,
) -> Result<(), IopError> {
    if !s.table.is_valid()
        || s.columns_first == 0
        || s.columns_further == 0
        || s.rows == 0
        || s.later.len() == 0
        || samples < 1
    {
        return Err(IopError::LinkShapeInvalid);
    }
    if s.code_idx >= base_codes.len() || s.mask_code_idx >= mask_codes.len() {
        return Err(IopError::InvalidCode);
    }
    let u_shape = OracleShape {
        main_code: base_codes[s.code_idx],
        main_rows: s.rows,
        main_deg: E_DEGREE,
        mask_code: mask_codes[s.mask_code_idx],
        mask_rows: 0,
        answers: samples as usize,
    };
    let need_entries = match foldeq_entries(s.table.code) {
        Some(v) => v,
        None => return Err(IopError::LinkShapeInvalid),
    };
    if need_entries > foldeq_vector_room(&u_shape, s.rows_high) {
        return Err(IopError::LinkShapeInvalid);
    }
    let st = s.stages();
    iopp_check_stages(base_codes, mask_codes, &st, samples)
}

/// Split LINK's single drawn `PositionList` into `(first_list, further_list)`
/// (matches `blk::link_lists` in `blocks/iop/link.h`).
pub fn link_split_positions(
    s: &LinkShape,
    drawn: &PositionList,
) -> Result<(PositionList, PositionList), IopError> {
    let total = match s.columns_first.checked_add(s.columns_further) {
        Some(v) => v,
        None => return Err(IopError::LinkPositionsInvalid),
    };
    if drawn.draws.len() != total || drawn.log_n != s.table.code.log_n {
        return Err(IopError::LinkPositionsInvalid);
    }
    let first = match drawn.part(0, s.columns_first) {
        Some(p) => p,
        None => return Err(IopError::LinkPositionsInvalid),
    };
    let further = match drawn.part(s.columns_first, s.columns_further) {
        Some(p) => p,
        None => return Err(IopError::LinkPositionsInvalid),
    };
    Ok((first, further))
}

/// Check LINK's before-the-cut equality claim at point `phi`:
/// `<eq(phi, .) before cut, first_folded - further_folded> == 0`
/// (matches `blk::link_equality_row` evaluated on folded rows).
pub fn verify_link_equality_before_cut(
    first_folded: &[GoldilocksE],
    further_folded: &[GoldilocksE],
    phi: &[GoldilocksE],
    cut: usize,
) -> Result<(), IopError> {
    if cut == 0 || cut > first_folded.len() || cut > further_folded.len() {
        return Err(IopError::LinkShapeInvalid);
    }
    let mut diff: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < cut {
        diff.push(sub_e(first_folded[i], further_folded[i]));
        i += 1;
    }
    let val = match eval_mle_e(&diff, phi) {
        Some(v) => v,
        None => return Err(IopError::LinkShapeInvalid),
    };
    if !val.is_zero() {
        return Err(IopError::LinearCheckFailed);
    }
    Ok(())
}

/// Verify two `OracleShape`s share identical code, rows, and answer counts (helper for cross-chain checks).
pub fn oracle_shapes_match(a: &OracleShape, b: &OracleShape) -> bool {
    a.main_code == b.main_code
        && a.main_rows == b.main_rows
        && a.main_deg == b.main_deg
        && a.mask_code == b.mask_code
        && a.mask_rows == b.mask_rows
        && a.answers == b.answers
}
