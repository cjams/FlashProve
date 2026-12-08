//! `MI_STEER` (`SLST` `.steer` parser/validator, strict causal partial order, all 5 deterministic
//! integer gate modes with `i128` symmetric rounding, `SLSTEER` transcript binding, and factored
//! rank-1 `GoldilocksE` residual delta evaluation).
//!
//! Bit-for-bit aligned with `FlashProve/prover/mi/plan_rounds.h` and `StarkLens/Steer.lean`.

use alloc::vec::Vec;
use crate::field::{add_e, mul_e, scale_e, zero_e, GoldilocksE, GoldilocksF};
use crate::hash::{Digest, Domain, Hasher, Tag, DIGEST_BYTES};
use crate::mi::tap::{
    eq_table_msb, MiError, TapBasis, TapSlot, MI_SITE_ATTN_OUT, MI_SITE_RESID_ATTN_IN,
    MI_SITE_RESID_MLP_IN, MI_TAP_MAX_T,
};
use crate::reader::SliceReader;

// ---- Protocol constants & hard allocation caps (Rule 7) ----

pub const MI_STEER_MAX_SLOTS: u32 = 256;
pub const MI_STEER_MAX_DIM: u32 = 32768;
pub const MI_STEER_MAX_SPARSE: u32 = 1024;
pub const MI_STEER_MAX_ABS_W: u32 = 65536;
pub const MI_STEER_MAX_ABS_U: u32 = 32767;
pub const MI_STEER_MAX_DELTA: u64 = 1u64 << 28;
pub const MI_STEER_MAX_SHIFT: u32 = 48;
pub const MI_STEER_FLAG_REPLY_SPAN: u32 = 1;
pub const MI_STEER_HEADER_BYTES: usize = 76;
pub const MI_STEER_MAX_SLST_BYTES: u64 =
    (MI_STEER_HEADER_BYTES as u64) + 2u64 * (MI_STEER_MAX_DIM as u64);

/// Domain-separated BLAKE2b hash index under `Domain::Statement` (`"SLST\0\1"`).
pub const MI_STEER_HASH_SPEC: u64 = 0x534c_5354_0001;

pub const MI_STEER_SITE_POST_ATTN: u32 = 0; // "O"
pub const MI_STEER_SITE_POST_FFN: u32 = 1; // "D"
pub const MI_STEER_SITE_COUNT: u32 = 2;

pub const MI_STEER_REPR_DENSE: u32 = 0;
pub const MI_STEER_REPR_SPARSE: u32 = 1;

pub const MI_STEER_GATE_CONST: u32 = 0;
pub const MI_STEER_GATE_COND_GT: u32 = 1;
pub const MI_STEER_GATE_COND_LT: u32 = 2;
pub const MI_STEER_GATE_COND_SPAN_MAX: u32 = 3;
pub const MI_STEER_GATE_PROPORTIONAL: u32 = 4;
pub const MI_STEER_GATE_COUNT: u32 = 5;

// ---- Enums & structs ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum SteerWriteSite {
    PostAttn,
    PostFfn,
}

impl SteerWriteSite {
    pub fn from_u32(v: u32) -> Option<Self> {
        if v == MI_STEER_SITE_POST_ATTN {
            Some(SteerWriteSite::PostAttn)
        } else if v == MI_STEER_SITE_POST_FFN {
            Some(SteerWriteSite::PostFfn)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn to_u32(self) -> u32 {
        match self {
            SteerWriteSite::PostAttn => MI_STEER_SITE_POST_ATTN,
            SteerWriteSite::PostFfn => MI_STEER_SITE_POST_FFN,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum SteerGateMode {
    Const,
    CondGt,
    CondLt,
    CondSpanMax,
    Proportional,
}

impl SteerGateMode {
    pub fn from_u32(v: u32) -> Option<Self> {
        if v == MI_STEER_GATE_CONST {
            Some(SteerGateMode::Const)
        } else if v == MI_STEER_GATE_COND_GT {
            Some(SteerGateMode::CondGt)
        } else if v == MI_STEER_GATE_COND_LT {
            Some(SteerGateMode::CondLt)
        } else if v == MI_STEER_GATE_COND_SPAN_MAX {
            Some(SteerGateMode::CondSpanMax)
        } else if v == MI_STEER_GATE_PROPORTIONAL {
            Some(SteerGateMode::Proportional)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn to_u32(self) -> u32 {
        match self {
            SteerGateMode::Const => MI_STEER_GATE_CONST,
            SteerGateMode::CondGt => MI_STEER_GATE_COND_GT,
            SteerGateMode::CondLt => MI_STEER_GATE_COND_LT,
            SteerGateMode::CondSpanMax => MI_STEER_GATE_COND_SPAN_MAX,
            SteerGateMode::Proportional => MI_STEER_GATE_PROPORTIONAL,
        }
    }
}

/// Parsed & validated `SLST` (`.steer`) specification (matches `mi::MISteerSpec`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SteerSpec {
    pub layer: u32,
    pub write_site_id: u32,
    pub dim: u32,
    pub repr_kind: u32,
    pub nnz: u32,
    pub gate_mode: u32,
    pub flags: u32,
    pub src_tap_slot: u32,
    pub src_row_idx: u32,
    pub t_start: u32,
    pub t_end: u32,
    pub alpha: i32,
    pub shift: u32,
    pub max_abs_w: u32,
    pub max_abs_u: u32,
    pub threshold: i64,
    pub u_dense: Vec<i16>,
    pub indices: Vec<u32>,
    pub values: Vec<i16>,
    pub digest: Digest,
}

impl SteerSpec {
    pub fn empty() -> Self {
        SteerSpec {
            layer: 0,
            write_site_id: 0,
            dim: 0,
            repr_kind: 0,
            nnz: 0,
            gate_mode: 0,
            flags: 0,
            src_tap_slot: 0,
            src_row_idx: 0,
            t_start: 0,
            t_end: 0,
            alpha: 0,
            shift: 0,
            max_abs_w: 0,
            max_abs_u: 0,
            threshold: 0,
            u_dense: Vec::new(),
            indices: Vec::new(),
            values: Vec::new(),
            digest: Digest::zero(),
        }
    }
}

/// Slot entry in the `MI_STEER` configuration table (matches `mi::MISteerSlot`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SteerSlot {
    pub active: bool,
    pub spec: SteerSpec,
}

impl SteerSlot {
    pub fn inactive() -> Self {
        SteerSlot {
            active: false,
            spec: SteerSpec::empty(),
        }
    }
}

#[inline(always)]
pub fn is_valid_steer_slots(w: u32) -> bool {
    w >= 1 && w <= MI_STEER_MAX_SLOTS
}

/// `Steer Spec ID` = `Hasher(Domain::Statement, MI_STEER_HASH_SPEC)` over exact canonical `SLST` bytes.
pub fn steer_spec_digest(raw: &[u8]) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Statement, 0));
    let mut h = try_opt!(Hasher::new(tag, MI_STEER_HASH_SPEC));
    if raw.len() > 0 {
        if !h.push_bytes(raw) {
            return None;
        }
    }
    h.finish()
}

// ---- SLST (.steer) parser & validator ----

fn steer_check_caps(s: &SteerSpec) -> Result<(), MiError> {
    if s.dim < 1 || s.dim > MI_STEER_MAX_DIM {
        return Err(MiError::SiteDimMismatch);
    }
    if s.repr_kind != MI_STEER_REPR_DENSE && s.repr_kind != MI_STEER_REPR_SPARSE {
        return Err(MiError::InvalidReprKind);
    }
    if s.repr_kind == MI_STEER_REPR_DENSE {
        if s.nnz != s.dim {
            return Err(MiError::InvalidNnz);
        }
    } else if s.nnz < 1 || s.nnz > MI_STEER_MAX_SPARSE || s.nnz > s.dim {
        return Err(MiError::InvalidNnz);
    }
    if s.gate_mode >= MI_STEER_GATE_COUNT {
        return Err(MiError::InvalidGateMode);
    }
    if s.max_abs_w < 1 || s.max_abs_w > MI_STEER_MAX_ABS_W {
        return Err(MiError::InvalidMaxAbsW);
    }
    if s.max_abs_u < 1 || s.max_abs_u > MI_STEER_MAX_ABS_U {
        return Err(MiError::InvalidMaxAbsU);
    }
    if (s.max_abs_w as u64) * (s.max_abs_u as u64) > MI_STEER_MAX_DELTA {
        return Err(MiError::DeltaExceedsMax);
    }
    let alpha64 = s.alpha as i64;
    let mw64 = s.max_abs_w as i64;
    if alpha64 < -mw64 || alpha64 > mw64 {
        return Err(MiError::AlphaExceedsMaxAbsW);
    }
    if s.gate_mode == MI_STEER_GATE_PROPORTIONAL {
        if s.shift > MI_STEER_MAX_SHIFT {
            return Err(MiError::InvalidShift);
        }
    } else if s.shift != 0 {
        return Err(MiError::InvalidShift);
    }
    Ok(())
}

fn steer_check_header_gates(s: &SteerSpec, expected_t: u32) -> Result<(), MiError> {
    if s.gate_mode == MI_STEER_GATE_CONST {
        if s.src_tap_slot != 0 || s.src_row_idx != 0 {
            return Err(MiError::ConstGateNonZeroSrc);
        }
    }
    if s.threshold != 0 {
        if s.gate_mode != MI_STEER_GATE_COND_GT
            && s.gate_mode != MI_STEER_GATE_COND_LT
            && s.gate_mode != MI_STEER_GATE_COND_SPAN_MAX
        {
            return Err(MiError::UnusedThresholdNonZero);
        }
    }
    if (s.flags & MI_STEER_FLAG_REPLY_SPAN) != 0 {
        if s.t_start != 0 || s.t_end != 0 {
            return Err(MiError::ReplySpanNonZeroBounds);
        }
    } else {
        if s.t_start > s.t_end {
            return Err(MiError::InvalidExplicitSpan);
        }
        if expected_t > 0 && s.t_end > expected_t {
            return Err(MiError::InvalidExplicitSpan);
        }
    }
    Ok(())
}

pub fn steer_check_header(
    s: &SteerSpec,
    num_layers: u32,
    expected_dim: u32,
    expected_t: u32,
) -> Result<(), MiError> {
    if num_layers > 0 && s.layer >= num_layers {
        return Err(MiError::LayerOutOfRange);
    }
    if s.write_site_id >= MI_STEER_SITE_COUNT {
        return Err(MiError::InvalidWriteSiteId);
    }
    if expected_dim > 0 && s.dim != expected_dim {
        return Err(MiError::SiteDimMismatch);
    }
    if (s.flags & !MI_STEER_FLAG_REPLY_SPAN) != 0 {
        return Err(MiError::ReservedFlagBits);
    }
    try_res!(steer_check_caps(s));
    steer_check_header_gates(s, expected_t)
}

fn read_slst_header_part1(r: &mut SliceReader<'_>, s: &mut SteerSpec) -> Result<(), MiError> {
    if r.remaining() < MI_STEER_HEADER_BYTES {
        r.refuse();
        return Err(MiError::TruncatedHeader);
    }
    if !r.expect_magic4(b'S', b'L', b'S', b'T') {
        return Err(MiError::BadMagic);
    }
    let ver = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    if ver != 1 {
        r.refuse();
        return Err(MiError::UnsupportedVersion);
    }
    s.layer = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.write_site_id = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.dim = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.repr_kind = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.nnz = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.gate_mode = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.flags = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    Ok(())
}

fn read_slst_header_part2(r: &mut SliceReader<'_>, s: &mut SteerSpec) -> Result<(), MiError> {
    s.src_tap_slot = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.src_row_idx = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.t_start = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.t_end = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.alpha = match r.read_i32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.shift = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.max_abs_w = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.max_abs_u = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    s.threshold = match r.read_i64_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    Ok(())
}

fn parse_slst_dense_payload(
    r: &mut SliceReader<'_>,
    dim: u32,
    max_abs_u: u32,
) -> Result<Vec<i16>, MiError> {
    let n = dim as usize;
    let hi = max_abs_u as i32;
    let lo = -hi;
    let mut u_dense: Vec<i16> = Vec::new();
    let mut j: usize = 0;
    let mut err: Option<MiError> = None;
    while j < n && err.is_none() {
        match r.read_i16_le() {
            Some(v) => {
                let v32 = v as i32;
                if v32 < lo || v32 > hi {
                    r.refuse();
                    err = Some(MiError::EntryOutOfBounds);
                } else {
                    u_dense.push(v);
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        j += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(u_dense),
    }
}

fn parse_slst_sparse_payload(
    r: &mut SliceReader<'_>,
    dim: u32,
    nnz: u32,
    max_abs_u: u32,
) -> Result<(Vec<u32>, Vec<i16>), MiError> {
    let n = nnz as usize;
    let mut indices: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    let mut prev: u32 = 0;
    let mut err: Option<MiError> = None;
    while i < n && err.is_none() {
        match r.read_u32_le() {
            Some(idx) => {
                if idx >= dim {
                    r.refuse();
                    err = Some(MiError::SparseIndexOutOfRange);
                } else if i > 0 && idx <= prev {
                    r.refuse();
                    err = Some(MiError::SparseIndexNotIncreasing);
                } else {
                    indices.push(idx);
                    prev = idx;
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let hi = max_abs_u as i32;
    let lo = -hi;
    let mut values: Vec<i16> = Vec::new();
    let mut k: usize = 0;
    while k < n && err.is_none() {
        match r.read_i16_le() {
            Some(v) => {
                let v32 = v as i32;
                if v32 < lo || v32 > hi {
                    r.refuse();
                    err = Some(MiError::EntryOutOfBounds);
                } else {
                    values.push(v);
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        k += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok((indices, values)),
    }
}

/// Parse & validate an `SLST` (`.steer`) file (matches `mi::mi_steer_spec_parse`).
pub fn parse_steer_spec(
    raw: &[u8],
    num_layers: u32,
    expected_dim: u32,
    expected_t: u32,
) -> Result<SteerSpec, MiError> {
    if (raw.len() as u64) > MI_STEER_MAX_SLST_BYTES {
        return Err(MiError::FileSizeMismatch);
    }
    let mut r = SliceReader::new(raw);
    let mut s = SteerSpec::empty();
    try_res!(read_slst_header_part1(&mut r, &mut s));
    try_res!(read_slst_header_part2(&mut r, &mut s));
    try_res!(steer_check_header(&s, num_layers, expected_dim, expected_t));
    let payload_bytes: u64 = if s.repr_kind == MI_STEER_REPR_DENSE {
        2u64 * (s.dim as u64)
    } else {
        6u64 * (s.nnz as u64)
    };
    let expected_bytes = (MI_STEER_HEADER_BYTES as u64) + payload_bytes;
    if (raw.len() as u64) != expected_bytes {
        r.refuse();
        return Err(MiError::FileSizeMismatch);
    }
    if s.repr_kind == MI_STEER_REPR_DENSE {
        s.u_dense = try_res!(parse_slst_dense_payload(&mut r, s.dim, s.max_abs_u));
    } else {
        let (indices, values) =
            try_res!(parse_slst_sparse_payload(&mut r, s.dim, s.nnz, s.max_abs_u));
        s.indices = indices;
        s.values = values;
    }
    if !r.at_end() {
        r.refuse();
        return Err(MiError::TrailingBytes);
    }
    s.digest = match steer_spec_digest(raw) {
        Some(d) => d,
        None => return Err(MiError::HashFailed),
    };
    Ok(s)
}

// ---- Strict causal ordering (Theorem W1 in StarkLens/Steer.lean) ----

/// Strict causal partial order between a wired `MI_TAP` site (`0=a, 1=m, 2=o`)
/// and an `MI_STEER` write site (`0=post_attn/"O", 1=post_ffn/"D"`).
/// Matches `mi::mi_steer_is_causal_stage` and `StarkLens.isCausal` 1-to-1.
#[inline(always)]
pub fn is_causal(tap_layer: u32, tap_site_id: u32, steer_layer: u32, write_site_id: u32) -> bool {
    if tap_site_id > MI_SITE_ATTN_OUT || write_site_id >= MI_STEER_SITE_COUNT {
        return false;
    }
    if tap_layer < steer_layer {
        return true;
    }
    if tap_layer == steer_layer {
        if tap_site_id == MI_SITE_RESID_ATTN_IN || tap_site_id == MI_SITE_ATTN_OUT {
            return true;
        }
        if tap_site_id == MI_SITE_RESID_MLP_IN && write_site_id == MI_STEER_SITE_POST_FFN {
            return true;
        }
    }
    false
}

/// Validate causality of a `SteerSpec` against loaded `TapSlot`s (matches `mi_steer_check_causal`).
pub fn steer_check_causal_slots(steer: &SteerSpec, tap_slots: &[TapSlot]) -> Result<(), MiError> {
    if steer.gate_mode == MI_STEER_GATE_CONST {
        return Ok(());
    }
    let idx = steer.src_tap_slot as usize;
    if idx >= tap_slots.len() || !tap_slots[idx].active {
        return Err(MiError::NonCausalTapReference);
    }
    let tap = &tap_slots[idx].basis;
    if steer.src_row_idx >= tap.rows {
        return Err(MiError::NonCausalTapReference);
    }
    if !is_causal(tap.layer, tap.site_id, steer.layer, steer.write_site_id) {
        return Err(MiError::NonCausalTapReference);
    }
    Ok(())
}

/// Validate causality of a `SteerSpec` against loaded `TapBasis` specs (matches `mi_steer_check_causal`).
pub fn steer_check_causal_bases(steer: &SteerSpec, tap_bases: &[TapBasis]) -> Result<(), MiError> {
    if steer.gate_mode == MI_STEER_GATE_CONST {
        return Ok(());
    }
    let idx = steer.src_tap_slot as usize;
    if idx >= tap_bases.len() {
        return Err(MiError::NonCausalTapReference);
    }
    let tap = &tap_bases[idx];
    if steer.src_row_idx >= tap.rows {
        return Err(MiError::NonCausalTapReference);
    }
    if !is_causal(tap.layer, tap.site_id, steer.layer, steer.write_site_id) {
        return Err(MiError::NonCausalTapReference);
    }
    Ok(())
}

// ---- Exact deterministic integer gate evaluation (all 5 modes) ----

/// Exact symmetric round-half-away-from-zero of `raw / 2^shift` for `shift in [0, 48]`
/// (matches `mi::mi_steer_round_half_away_from_zero` and `StarkLens.steerSymRoundDiv` 1-to-1).
/// Overflow-free on ALL `i128` inputs including `i64::MIN * alpha` and `i128::MIN`.
pub fn steer_round_half_away_from_zero(raw: i128, shift: u32) -> Option<i128> {
    if shift > MI_STEER_MAX_SHIFT {
        return None;
    }
    if shift == 0 {
        return Some(raw);
    }
    let half: u128 = 1u128 << (shift - 1);
    if raw >= 0 {
        let q = (raw as u128).wrapping_add(half) >> shift;
        return Some(q as i128);
    }
    // Avoids overflow at raw == i128::MIN: -(raw + 1) <= i128::MAX
    let mag: u128 = (-(raw + 1) as u128).wrapping_add(1u128);
    let qmag: u128 = mag.wrapping_add(half) >> shift;
    Some(-(qmag as i128))
}

fn steer_active_span(
    spec: &SteerSpec,
    seq_len: u32,
    req_r: u32,
    req_e: u32,
) -> Result<(u32, u32), MiError> {
    if seq_len < 2 || seq_len > MI_TAP_MAX_T {
        return Err(MiError::InvalidSeqLen);
    }
    if (spec.flags & MI_STEER_FLAG_REPLY_SPAN) != 0 {
        if req_r > req_e || req_e > seq_len {
            return Err(MiError::InvalidRequestSpan);
        }
        Ok((req_r, req_e))
    } else {
        if spec.t_start > spec.t_end || spec.t_end > seq_len {
            return Err(MiError::InvalidExplicitSpan);
        }
        Ok((spec.t_start, spec.t_end))
    }
}

/// Deterministic exact integer gate evaluation `w[0..seq_len]` across all 5 gate modes:
/// `CONST`, `COND_GT`, `COND_LT`, `COND_SPAN_MAX`, `PROPORTIONAL`
/// (matches `mi::mi_steer_eval_gates` and `StarkLens.steerEvalGate` 1-to-1).
pub fn steer_eval_gates(
    spec: &SteerSpec,
    tap_coords: Option<&[i64]>,
    tap_rows: u32,
    seq_len: u32,
    req_r: u32,
    req_e: u32,
) -> Result<Vec<i64>, MiError> {
    let (t_lo, t_hi) = try_res!(steer_active_span(spec, seq_len, req_r, req_e));
    let mut w: Vec<i64> = Vec::new();
    let mut init_t: u32 = 0;
    while init_t < seq_len {
        w.push(0);
        init_t += 1;
    }
    if spec.gate_mode == MI_STEER_GATE_CONST {
        let mut t = t_lo;
        while t < t_hi {
            w[t as usize] = spec.alpha as i64;
            t += 1;
        }
        return Ok(w);
    }
    let coords = match tap_coords {
        Some(c) => c,
        None => return Err(MiError::MissingTapCoords),
    };
    if tap_rows == 0 || tap_rows > crate::mi::tap::MI_TAP_MAX_ROWS || spec.src_row_idx >= tap_rows {
        return Err(MiError::MissingTapCoords);
    }
    let need_elems = match (seq_len as usize).checked_mul(tap_rows as usize) {
        Some(v) => v,
        None => return Err(MiError::MissingTapCoords),
    };
    if coords.len() < need_elems {
        return Err(MiError::MissingTapCoords);
    }
    let row = spec.src_row_idx as usize;
    let stride = tap_rows as usize;
    if spec.gate_mode == MI_STEER_GATE_COND_GT {
        let mut t = t_lo;
        while t < t_hi {
            let c = coords[(t as usize) * stride + row];
            if c > spec.threshold {
                w[t as usize] = spec.alpha as i64;
            }
            t += 1;
        }
        Ok(w)
    } else if spec.gate_mode == MI_STEER_GATE_COND_LT {
        let mut t = t_lo;
        while t < t_hi {
            let c = coords[(t as usize) * stride + row];
            if c < spec.threshold {
                w[t as usize] = spec.alpha as i64;
            }
            t += 1;
        }
        Ok(w)
    } else if spec.gate_mode == MI_STEER_GATE_COND_SPAN_MAX {
        let mut trig = false;
        let mut t: u32 = 0;
        while t < seq_len {
            let c = coords[(t as usize) * stride + row];
            if c > spec.threshold {
                trig = true;
            }
            if t >= t_lo && t < t_hi && trig {
                w[t as usize] = spec.alpha as i64;
            }
            t += 1;
        }
        Ok(w)
    } else if spec.gate_mode == MI_STEER_GATE_PROPORTIONAL {
        if spec.shift > MI_STEER_MAX_SHIFT {
            return Err(MiError::InvalidShift);
        }
        let lo = -(spec.max_abs_w as i128);
        let hi = spec.max_abs_w as i128;
        let mut t = t_lo;
        while t < t_hi {
            let c = coords[(t as usize) * stride + row];
            let raw = (spec.alpha as i128) * (c as i128);
            let q0 = match steer_round_half_away_from_zero(raw, spec.shift) {
                Some(v) => v,
                None => return Err(MiError::InvalidShift),
            };
            let q = if q0 < lo {
                lo
            } else if q0 > hi {
                hi
            } else {
                q0
            };
            w[t as usize] = q as i64;
            t += 1;
        }
        Ok(w)
    } else {
        Err(MiError::InvalidGateMode)
    }
}

/// Evaluate gates by looking up the source `TapSlot` (matches `mi_steer_eval_gates` overload).
pub fn steer_eval_gates_from_slots(
    spec: &SteerSpec,
    tap_slots: &[TapSlot],
    seq_len: u32,
    req_r: u32,
    req_e: u32,
) -> Result<Vec<i64>, MiError> {
    if spec.gate_mode == MI_STEER_GATE_CONST {
        return steer_eval_gates(spec, None, 0, seq_len, req_r, req_e);
    }
    let idx = spec.src_tap_slot as usize;
    if idx >= tap_slots.len() || !tap_slots[idx].active {
        return Err(MiError::MissingTapCoords);
    }
    let ts = &tap_slots[idx];
    if ts.seq_len != seq_len || ts.basis.rows > crate::mi::tap::MI_TAP_MAX_ROWS {
        return Err(MiError::ShapeMismatch);
    }
    let exp_len = match (seq_len as usize).checked_mul(ts.basis.rows as usize) {
        Some(v) => v,
        None => return Err(MiError::ShapeMismatch),
    };
    if ts.coords.len() != exp_len {
        return Err(MiError::ShapeMismatch);
    }
    steer_eval_gates(spec, Some(&ts.coords), ts.basis.rows, seq_len, req_r, req_e)
}

// ---- SLSTEER transcript binding block (`11 + 48 * K_steer` bytes) ----

fn push_u32_le(out: &mut Vec<u8>, x: u32) {
    out.push((x & 0xFF) as u8);
    out.push(((x >> 8) & 0xFF) as u8);
    out.push(((x >> 16) & 0xFF) as u8);
    out.push(((x >> 24) & 0xFF) as u8);
}

fn push_zeros(out: &mut Vec<u8>, count: usize) {
    let mut i: usize = 0;
    while i < count {
        out.push(0);
        i += 1;
    }
}

fn push_digest_bytes(out: &mut Vec<u8>, d: Digest) {
    let b = d.to_bytes();
    let mut i: usize = 0;
    while i < DIGEST_BYTES {
        out.push(b[i]);
        i += 1;
    }
}

/// Encode the canonical `SLSTEER` transcript binding block (`11 + 48 * policy_slots` bytes)
/// appended into `requestH` before Fiat-Shamir first query (matches `mi::mi_binding_bytes`).
pub fn encode_slsteer_binding(slots: &[SteerSlot], policy_slots: u32) -> Option<Vec<u8>> {
    if !is_valid_steer_slots(policy_slots) {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    out.push(b'S');
    out.push(b'L');
    out.push(b'S');
    out.push(b'T');
    out.push(b'E');
    out.push(b'E');
    out.push(b'R');
    push_u32_le(&mut out, policy_slots);
    let mut s: usize = 0;
    while s < (policy_slots as usize) {
        if s < slots.len() && slots[s].active {
            let sp = &slots[s].spec;
            push_u32_le(&mut out, 1);
            push_u32_le(&mut out, sp.layer);
            push_u32_le(&mut out, sp.write_site_id);
            push_u32_le(&mut out, sp.gate_mode);
            push_digest_bytes(&mut out, sp.digest);
        } else {
            push_zeros(&mut out, 48);
        }
        s += 1;
    }
    Some(out)
}

// ---- Factored rank-1 MLE evaluation over GoldilocksE ----

/// Factored rank-1 steering delta evaluation over `GoldilocksE` (matches `mi::mi_steer_eval_delta_E`):
/// `Delta_eval = (sum_{t < T} eq_msb(zt_msb, t) * w[t]) * (sum_j ew[j] * u[j])`.
/// Supports both `DENSE` and `SPARSE` steer vectors.
pub fn steer_eval_delta_e(
    spec: &SteerSpec,
    w: &[i64],
    zt_msb: &[GoldilocksE],
    ew: &[GoldilocksE],
) -> Result<GoldilocksE, MiError> {
    let eq_t = match eq_table_msb(zt_msb) {
        Some(v) => v,
        None => return Err(MiError::ShapeMismatch),
    };
    let dim = spec.dim as usize;
    if eq_t.len() != w.len() || ew.len() != dim {
        return Err(MiError::ShapeMismatch);
    }
    let mut w_time = zero_e();
    let mut t: usize = 0;
    while t < w.len() {
        if w[t] != 0 {
            let wf = GoldilocksF::from_i64(w[t]);
            w_time = add_e(w_time, scale_e(wf.0, eq_t[t]));
        }
        t += 1;
    }
    if w_time.is_zero() {
        return Ok(zero_e());
    }
    let mut u_feat = zero_e();
    if spec.repr_kind == MI_STEER_REPR_DENSE {
        if spec.u_dense.len() != dim {
            return Err(MiError::ShapeMismatch);
        }
        let mut j: usize = 0;
        while j < dim {
            let uv = spec.u_dense[j];
            if uv != 0 {
                let uf = GoldilocksF::from_i64(uv as i64);
                u_feat = add_e(u_feat, scale_e(uf.0, ew[j]));
            }
            j += 1;
        }
    } else if spec.repr_kind == MI_STEER_REPR_SPARSE {
        let n = spec.nnz as usize;
        if spec.indices.len() != n || spec.values.len() != n {
            return Err(MiError::ShapeMismatch);
        }
        let mut i: usize = 0;
        let mut bad_idx = false;
        while i < n && !bad_idx {
            let idx = spec.indices[i] as usize;
            if idx >= dim {
                bad_idx = true;
            } else {
                let uv = spec.values[i];
                if uv != 0 {
                    let uf = GoldilocksF::from_i64(uv as i64);
                    u_feat = add_e(u_feat, scale_e(uf.0, ew[idx]));
                }
            }
            i += 1;
        }
        if bad_idx {
            return Err(MiError::SparseIndexOutOfRange);
        }
    } else {
        return Err(MiError::InvalidReprKind);
    }
    Ok(mul_e(w_time, u_feat))
}

fn steer_eval_one_slot_if_matching(
    slot: &SteerSlot,
    tap_slots: &[TapSlot],
    layer: u32,
    write_site_id: u32,
    seq_len: u32,
    req_r: u32,
    req_e: u32,
    zt_msb: &[GoldilocksE],
    ew: &[GoldilocksE],
) -> Result<GoldilocksE, MiError> {
    if !slot.active {
        return Ok(zero_e());
    }
    let sp = &slot.spec;
    if sp.layer != layer || sp.write_site_id != write_site_id {
        return Ok(zero_e());
    }
    let w = try_res!(steer_eval_gates_from_slots(sp, tap_slots, seq_len, req_r, req_e));
    steer_eval_delta_e(sp, &w, zt_msb, ew)
}

/// Superposition of all active `MI_STEER` slots targeting `(layer, write_site_id)`
/// (matches `mi::mi_steer_eval_site_delta_E`).
pub fn steer_eval_site_delta_e(
    steer_slots: &[SteerSlot],
    tap_slots: &[TapSlot],
    layer: u32,
    write_site_id: u32,
    seq_len: u32,
    req_r: u32,
    req_e: u32,
    zt_msb: &[GoldilocksE],
    ew: &[GoldilocksE],
) -> Result<GoldilocksE, MiError> {
    let mut total = zero_e();
    let mut s: usize = 0;
    let mut err: Option<MiError> = None;
    while s < steer_slots.len() && err.is_none() {
        match steer_eval_one_slot_if_matching(
            &steer_slots[s],
            tap_slots,
            layer,
            write_site_id,
            seq_len,
            req_r,
            req_e,
            zt_msb,
            ew,
        ) {
            Ok(delta) => {
                total = add_e(total, delta);
            }
            Err(e) => {
                err = Some(e);
            }
        }
        s += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(total),
    }
}
