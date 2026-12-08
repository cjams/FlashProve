//! `MI_TAP` (`SLTP` `.tapbasis`, `SLTC` `.tap`, `SLTAP` transcript binding, `SLTGAMMA` challenge
//! derivation, and `GoldilocksE` basis/coordinate folding & slot verification).
//!
//! Bit-for-bit aligned with `FlashProve/prover/mi/plan_rounds.h` and `StarkLens/Tap.lean`.

use alloc::vec::Vec;
use crate::field::{add_e, mul_e, one_e, scale_e, sub_e, zero_e, GoldilocksE, GoldilocksF, P_W};
use crate::hash::{Digest, Domain, Hasher, Tag, DIGEST_BYTES};
use crate::reader::SliceReader;

// ---- Protocol constants & hard allocation caps (Rule 7) ----

pub const MI_TAP_MAX_SLOTS: u32 = 256;
pub const MI_TAP_MAX_ROWS: u32 = 1024;
pub const MI_TAP_MAX_LT: u32 = 12;
pub const MI_TAP_MAX_T: u32 = 4096;
pub const MI_TAP_MAX_DIM: u32 = 32768;
pub const MI_TAP_MAX_ABS_V: u32 = 32767;
pub const MI_TAP_MAX_ABS_WIRE: u32 = 32767;
pub const MI_TAP_MAX_BMAX: u64 = 1u64 << 48;

pub const MI_SITE_COUNT: u32 = 5;
pub const MI_SITE_RESID_ATTN_IN: u32 = 0;
pub const MI_SITE_RESID_MLP_IN: u32 = 1;
pub const MI_SITE_ATTN_OUT: u32 = 2;
pub const MI_SITE_MLP_GATE_SILU: u32 = 3;
pub const MI_SITE_MLP_UP: u32 = 4;

pub const MI_TAP_REPR_DENSE: u32 = 0;
pub const MI_TAP_REPR_SPARSE: u32 = 1;

pub const MI_TAP_ROW_PROBE: u8 = 0;
pub const MI_TAP_ROW_JPP_SVD: u8 = 1;
pub const MI_TAP_ROW_NEURON: u8 = 2;
pub const MI_TAP_ROW_CUSTOM: u8 = 3;

pub const MI_TAP_BASIS_HEADER_BYTES: usize = 36;
pub const MI_TAP_COORDS_HEADER_BYTES: usize = 12;
pub const MI_TAP_COORDS_SLOT_HEADER_BYTES: usize = 76;

pub const MI_TAP_MAX_SLTP_BYTES: u64 =
    36u64 + 5u64 * (MI_TAP_MAX_ROWS as u64) + 4u64 * (MI_TAP_MAX_ROWS as u64) * (MI_TAP_MAX_DIM as u64);
pub const MI_TAP_MAX_SLTC_BYTES: u64 =
    12u64 + (MI_TAP_MAX_SLOTS as u64) * (76u64 + 8u64 * (MI_TAP_MAX_T as u64) * (MI_TAP_MAX_ROWS as u64));

/// Domain-separated BLAKE2b hash indices under `Domain::Statement` (all `< 2^63`).
pub const MI_TAP_BASIS_HASH_IDX: u64 = 0x534c_5450_0001; // "SLTP\0\1"
pub const MI_TAP_COORDS_HASH_IDX: u64 = 0x534c_5443_0001; // "SLTC\0\1"
pub const MI_REQ_HASH_IDX: u64 = 0x534c_5251_0001; // "SLRQ\0\1"
pub const MI_TAP_GAMMA_HASH_IDX: u64 = 0x534c_5447_0001; // "SLTG\0\1"

/// Bounded rejection-sampling counter cap for `SLTGAMMA` derivation (prevents unbounded loops).
pub const MI_TAP_GAMMA_MAX_CTR: u32 = 64;

/// Maximum `lt` for `eq_table_msb` materialization (`2^16 = 65536` entries).
pub const MI_MAX_EQ_MSB_BITS: usize = 16;

// ---- Unified MI Error enum (Copy, zero String allocs) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum MiError {
    TruncatedHeader,
    BadMagic,
    UnsupportedVersion,
    LayerOutOfRange,
    InvalidSiteId,
    InvalidWriteSiteId,
    InvalidReprKind,
    SparseRequiresUnitMaxAbsV,
    SiteDimMismatch,
    OverflowGuardFailed,
    FileSizeMismatch,
    TrailingBytes,
    InvalidRowKind,
    EntryOutOfBounds,
    SparseIndexOutOfRange,
    SparseIndexNotIncreasing,
    InvalidSlotCount,
    DirtyInactiveSlot,
    InvalidActiveFlag,
    SeqLenMismatch,
    SpanMismatch,
    PayloadTruncated,
    CoordExceedsBMax,
    SlotBasisMismatch,
    SlotInactive,
    SlotActiveWithoutBasis,
    TooManyBases,
    ReservedFlagBits,
    InvalidGateMode,
    InvalidNnz,
    InvalidMaxAbsW,
    InvalidMaxAbsU,
    DeltaExceedsMax,
    AlphaExceedsMaxAbsW,
    InvalidShift,
    ConstGateNonZeroSrc,
    UnusedThresholdNonZero,
    ReplySpanNonZeroBounds,
    InvalidExplicitSpan,
    NonCausalTapReference,
    InvalidSeqLen,
    InvalidRequestSpan,
    MissingTapCoords,
    ShapeMismatch,
    HashFailed,
}

// ---- Site / Repr / RowKind enums ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum TapSite {
    ResidAttnIn,
    ResidMlpIn,
    AttnOut,
    MlpGateSilu,
    MlpUp,
}

impl TapSite {
    pub fn from_u32(v: u32) -> Option<Self> {
        if v == MI_SITE_RESID_ATTN_IN {
            Some(TapSite::ResidAttnIn)
        } else if v == MI_SITE_RESID_MLP_IN {
            Some(TapSite::ResidMlpIn)
        } else if v == MI_SITE_ATTN_OUT {
            Some(TapSite::AttnOut)
        } else if v == MI_SITE_MLP_GATE_SILU {
            Some(TapSite::MlpGateSilu)
        } else if v == MI_SITE_MLP_UP {
            Some(TapSite::MlpUp)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn to_u32(self) -> u32 {
        match self {
            TapSite::ResidAttnIn => MI_SITE_RESID_ATTN_IN,
            TapSite::ResidMlpIn => MI_SITE_RESID_MLP_IN,
            TapSite::AttnOut => MI_SITE_ATTN_OUT,
            TapSite::MlpGateSilu => MI_SITE_MLP_GATE_SILU,
            TapSite::MlpUp => MI_SITE_MLP_UP,
        }
    }

    #[inline(always)]
    pub fn default_max_abs_wire(self) -> u32 {
        match self {
            TapSite::ResidAttnIn | TapSite::ResidMlpIn | TapSite::AttnOut => 2047,
            TapSite::MlpGateSilu | TapSite::MlpUp => 4095,
        }
    }

    #[inline(always)]
    pub fn wired_in_g(self, has_qa_short: bool) -> bool {
        match self {
            TapSite::ResidAttnIn | TapSite::ResidMlpIn => true,
            TapSite::AttnOut => has_qa_short,
            TapSite::MlpGateSilu | TapSite::MlpUp => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TapSiteInfo {
    pub site_id: u32,
    pub site_dim: u32,
    pub default_max_abs_wire: u32,
    pub wired_in_g: bool,
}

/// Resolve a logical `site_id` against model dimensions `(model_d, model_f, model_dq)`
/// matching `mi::mi_resolve_site`.
pub fn resolve_tap_site(
    site_id: u32,
    model_d: u32,
    model_f: u32,
    has_qa_short: bool,
    model_dq: u32,
) -> Result<TapSiteInfo, MiError> {
    let site = match TapSite::from_u32(site_id) {
        Some(s) => s,
        None => return Err(MiError::InvalidSiteId),
    };
    let site_dim = match site {
        TapSite::ResidAttnIn | TapSite::ResidMlpIn => model_d,
        TapSite::AttnOut => {
            if model_dq != 0 {
                model_dq
            } else {
                model_d
            }
        }
        TapSite::MlpGateSilu | TapSite::MlpUp => model_f,
    };
    Ok(TapSiteInfo {
        site_id,
        site_dim,
        default_max_abs_wire: site.default_max_abs_wire(),
        wired_in_g: site.wired_in_g(has_qa_short),
    })
}

// ---- Overflow & no-wrap guards ----

#[inline(always)]
pub fn is_valid_tap_slots(s: u32) -> bool {
    s >= 1 && s <= MI_TAP_MAX_SLOTS
}

/// Overflow-safe runtime no-wrap guard for `MI_TAP` (matches `mi::mi_tap_check_no_overflow`).
/// Returns `Ok(B_max)` on success.
pub fn tap_check_no_overflow(
    site_dim: u32,
    seq_len: u32,
    rows: u32,
    max_abs_v: u32,
    max_abs_wire: u32,
) -> Result<u64, MiError> {
    if site_dim < 1 || site_dim > MI_TAP_MAX_DIM {
        return Err(MiError::OverflowGuardFailed);
    }
    if seq_len < 2 || seq_len > MI_TAP_MAX_T {
        return Err(MiError::OverflowGuardFailed);
    }
    if rows < 1 || rows > MI_TAP_MAX_ROWS {
        return Err(MiError::OverflowGuardFailed);
    }
    if max_abs_v < 1 || max_abs_v > MI_TAP_MAX_ABS_V {
        return Err(MiError::OverflowGuardFailed);
    }
    if max_abs_wire < 1 || max_abs_wire > MI_TAP_MAX_ABS_WIRE {
        return Err(MiError::OverflowGuardFailed);
    }
    let bmax_128 = (site_dim as u128) * (max_abs_v as u128) * (max_abs_wire as u128);
    if bmax_128 > (MI_TAP_MAX_BMAX as u128) {
        return Err(MiError::OverflowGuardFailed);
    }
    Ok(bmax_128 as u64)
}

#[inline(always)]
pub fn tap_bmax(site_dim: u32, max_abs_v: u32, max_abs_wire: u32) -> Option<u64> {
    let b = (site_dim as u128) * (max_abs_v as u128) * (max_abs_wire as u128);
    if b <= (MI_TAP_MAX_BMAX as u128) {
        Some(b as u64)
    } else {
        None
    }
}

// ---- Digests ----

/// `Tap Spec ID` = `Hasher(Domain::Statement, MI_TAP_BASIS_HASH_IDX)` over exact canonical `SLTP` bytes.
pub fn tap_basis_digest(raw: &[u8]) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Statement, 0));
    let mut h = try_opt!(Hasher::new(tag, MI_TAP_BASIS_HASH_IDX));
    if raw.len() > 0 {
        if !h.push_bytes(raw) {
            return None;
        }
    }
    h.finish()
}

/// `Tap Readout Digest` = `Hasher(Domain::Statement, MI_TAP_COORDS_HASH_IDX)` over `i64` LE coords.
/// Empty coordinate vector maps to `Digest::zero()` (matching `mi_compute_tap_coords_digest`).
pub fn tap_coords_digest(coords: &[i64]) -> Option<Digest> {
    if coords.len() == 0 {
        return Some(Digest::zero());
    }
    let tag = try_opt!(Tag::plain(Domain::Statement, 0));
    let mut h = try_opt!(Hasher::new(tag, MI_TAP_COORDS_HASH_IDX));
    let mut i: usize = 0;
    let mut keep_going = true;
    while i < coords.len() && keep_going {
        if !h.push_u64(coords[i] as u64) {
            keep_going = false;
        }
        i += 1;
    }
    if !keep_going {
        return None;
    }
    h.finish()
}

/// Request statement digest `Hasher(Domain::Statement, MI_REQ_HASH_IDX)` over finalized `requestH`.
pub fn mi_request_digest(request_bytes: &[u8]) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Statement, 0));
    let mut h = try_opt!(Hasher::new(tag, MI_REQ_HASH_IDX));
    if request_bytes.len() > 0 {
        if !h.push_bytes(request_bytes) {
            return None;
        }
    }
    h.finish()
}

// ---- Data structs ----

/// Parsed & validated `SLTP` (`.tapbasis`) specification (matches `mi::MITapBasis`).
/// Note: `row_scale_bits` stores the exact IEEE-754 `f32` bit pattern as `u32` for Aeneas cleanliness.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TapBasis {
    pub layer: u32,
    pub site_id: u32,
    pub repr_kind: u32,
    pub site_dim: u32,
    pub rows: u32,
    pub max_abs_v: u32,
    pub max_abs_wire: u32,
    pub row_kinds: Vec<u8>,
    pub row_scale_bits: Vec<u32>,
    pub v_tilde: Vec<i32>,
    pub indices: Vec<u32>,
    pub digest: Digest,
}

impl TapBasis {
    pub fn empty() -> Self {
        TapBasis {
            layer: 0,
            site_id: 0,
            repr_kind: 0,
            site_dim: 0,
            rows: 0,
            max_abs_v: 0,
            max_abs_wire: 0,
            row_kinds: Vec::new(),
            row_scale_bits: Vec::new(),
            v_tilde: Vec::new(),
            indices: Vec::new(),
            digest: Digest::zero(),
        }
    }
}

/// Parsed & validated single slot of an `SLTC` (`.tap`) readout file (matches `mi::MITapCoordsSlot`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TapCoordsSlot {
    pub active: bool,
    pub layer: u32,
    pub site_id: u32,
    pub repr_kind: u32,
    pub site_dim: u32,
    pub rows: u32,
    pub seq_len: u32,
    pub t_start: u32,
    pub t_end: u32,
    pub max_abs_v: u32,
    pub max_abs_wire: u32,
    pub basis_digest: Digest,
    pub coords: Vec<i64>,
    pub coords_digest: Digest,
}

impl TapCoordsSlot {
    pub fn inactive() -> Self {
        TapCoordsSlot {
            active: false,
            layer: 0,
            site_id: 0,
            repr_kind: 0,
            site_dim: 0,
            rows: 0,
            seq_len: 0,
            t_start: 0,
            t_end: 0,
            max_abs_v: 0,
            max_abs_wire: 0,
            basis_digest: Digest::zero(),
            coords: Vec::new(),
            coords_digest: Digest::zero(),
        }
    }
}

/// Cross-checked `MI_TAP` slot combining a validated `TapBasis` and its bound `SLTC` coordinates.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TapSlot {
    pub active: bool,
    pub seq_len: u32,
    pub t_start: u32,
    pub t_end: u32,
    pub basis: TapBasis,
    pub coords: Vec<i64>,
    pub coords_digest: Digest,
}

impl TapSlot {
    pub fn inactive() -> Self {
        TapSlot {
            active: false,
            seq_len: 0,
            t_start: 0,
            t_end: 0,
            basis: TapBasis::empty(),
            coords: Vec::new(),
            coords_digest: Digest::zero(),
        }
    }
}

// ---- SLTP (.tapbasis) parser & validator ----

#[derive(Clone, Copy)]
struct TapBasisHeader {
    layer: u32,
    site_id: u32,
    repr_kind: u32,
    site_dim: u32,
    rows: u32,
    max_abs_v: u32,
    max_abs_wire: u32,
}

fn read_sltp_header(r: &mut SliceReader<'_>) -> Result<TapBasisHeader, MiError> {
    if r.remaining() < MI_TAP_BASIS_HEADER_BYTES {
        r.refuse();
        return Err(MiError::TruncatedHeader);
    }
    if !r.expect_magic4(b'S', b'L', b'T', b'P') {
        return Err(MiError::BadMagic);
    }
    let ver = match r.read_u32_le() {
        Some(v) => v,
        None => return Err(MiError::TruncatedHeader),
    };
    if ver != 1 {
        r.refuse();
        return Err(MiError::UnsupportedVersion);
    }
    let layer = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let site_id = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let repr_kind = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let site_dim = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let rows = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let max_abs_v = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let max_abs_wire = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    Ok(TapBasisHeader {
        layer,
        site_id,
        repr_kind,
        site_dim,
        rows,
        max_abs_v,
        max_abs_wire,
    })
}

fn validate_sltp_header(
    h: TapBasisHeader,
    total_len: usize,
    num_layers: u32,
    expected_site_dim: u32,
) -> Result<(), MiError> {
    if num_layers > 0 && h.layer >= num_layers {
        return Err(MiError::LayerOutOfRange);
    }
    if h.site_id >= MI_SITE_COUNT {
        return Err(MiError::InvalidSiteId);
    }
    if h.repr_kind != MI_TAP_REPR_DENSE && h.repr_kind != MI_TAP_REPR_SPARSE {
        return Err(MiError::InvalidReprKind);
    }
    if h.repr_kind == MI_TAP_REPR_SPARSE && h.max_abs_v != 1 {
        return Err(MiError::SparseRequiresUnitMaxAbsV);
    }
    if expected_site_dim > 0 && h.site_dim != expected_site_dim {
        return Err(MiError::SiteDimMismatch);
    }
    let _bmax = try_res!(tap_check_no_overflow(
        h.site_dim,
        2,
        h.rows,
        h.max_abs_v,
        h.max_abs_wire
    ));
    let payload_bytes: u64 = if h.repr_kind == MI_TAP_REPR_DENSE {
        4u64 * (h.rows as u64) * (h.site_dim as u64)
    } else {
        4u64 * (h.rows as u64)
    };
    let expected_bytes = 36u64 + 5u64 * (h.rows as u64) + payload_bytes;
    if (total_len as u64) != expected_bytes {
        return Err(MiError::FileSizeMismatch);
    }
    Ok(())
}

fn parse_sltp_row_meta(
    r: &mut SliceReader<'_>,
    rows: u32,
) -> Result<(Vec<u8>, Vec<u32>), MiError> {
    let n = rows as usize;
    let mut row_kinds: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    let mut err: Option<MiError> = None;
    while i < n && err.is_none() {
        match r.read_u8() {
            Some(rk) => {
                if rk > MI_TAP_ROW_CUSTOM {
                    r.refuse();
                    err = Some(MiError::InvalidRowKind);
                } else {
                    row_kinds.push(rk);
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let mut row_scale_bits: Vec<u32> = Vec::new();
    let mut j: usize = 0;
    while j < n && err.is_none() {
        match r.read_u32_le() {
            Some(bits) => row_scale_bits.push(bits),
            None => err = Some(MiError::PayloadTruncated),
        }
        j += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok((row_kinds, row_scale_bits))
}

fn parse_sltp_dense_payload(
    r: &mut SliceReader<'_>,
    rows: u32,
    site_dim: u32,
    max_abs_v: u32,
) -> Result<Vec<i32>, MiError> {
    let n_v = (rows as usize) * (site_dim as usize);
    let max_i64 = max_abs_v as i64;
    let min_i64 = -max_i64;
    let mut v_tilde: Vec<i32> = Vec::new();
    let mut k: usize = 0;
    let mut err: Option<MiError> = None;
    while k < n_v && err.is_none() {
        match r.read_i32_le() {
            Some(x) => {
                let x64 = x as i64;
                if x64 < min_i64 || x64 > max_i64 {
                    r.refuse();
                    err = Some(MiError::EntryOutOfBounds);
                } else {
                    v_tilde.push(x);
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        k += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(v_tilde),
    }
}

fn parse_sltp_sparse_payload(
    r: &mut SliceReader<'_>,
    rows: u32,
    site_dim: u32,
) -> Result<Vec<u32>, MiError> {
    let n = rows as usize;
    let mut indices: Vec<u32> = Vec::new();
    let mut m: usize = 0;
    let mut prev: u32 = 0;
    let mut err: Option<MiError> = None;
    while m < n && err.is_none() {
        match r.read_u32_le() {
            Some(idx) => {
                if idx >= site_dim {
                    r.refuse();
                    err = Some(MiError::SparseIndexOutOfRange);
                } else if m > 0 && idx <= prev {
                    r.refuse();
                    err = Some(MiError::SparseIndexNotIncreasing);
                } else {
                    indices.push(idx);
                    prev = idx;
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        m += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(indices),
    }
}

/// Parse & validate an `SLTP` (`.tapbasis`) file (matches `mi::mi_tap_basis_parse`).
/// If `num_layers > 0`, enforces `layer < num_layers`.
/// If `expected_site_dim > 0`, enforces `site_dim == expected_site_dim`.
pub fn parse_tap_basis(
    raw: &[u8],
    num_layers: u32,
    expected_site_dim: u32,
) -> Result<TapBasis, MiError> {
    if (raw.len() as u64) > MI_TAP_MAX_SLTP_BYTES {
        return Err(MiError::FileSizeMismatch);
    }
    let mut r = SliceReader::new(raw);
    let h = try_res!(read_sltp_header(&mut r));
    try_res!(validate_sltp_header(h, raw.len(), num_layers, expected_site_dim));
    let (row_kinds, row_scale_bits) = try_res!(parse_sltp_row_meta(&mut r, h.rows));
    let mut v_tilde: Vec<i32> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    if h.repr_kind == MI_TAP_REPR_DENSE {
        v_tilde = try_res!(parse_sltp_dense_payload(&mut r, h.rows, h.site_dim, h.max_abs_v));
    } else {
        indices = try_res!(parse_sltp_sparse_payload(&mut r, h.rows, h.site_dim));
    }
    if !r.at_end() {
        r.refuse();
        return Err(MiError::TrailingBytes);
    }
    let digest = match tap_basis_digest(raw) {
        Some(d) => d,
        None => return Err(MiError::HashFailed),
    };
    Ok(TapBasis {
        layer: h.layer,
        site_id: h.site_id,
        repr_kind: h.repr_kind,
        site_dim: h.site_dim,
        rows: h.rows,
        max_abs_v: h.max_abs_v,
        max_abs_wire: h.max_abs_wire,
        row_kinds,
        row_scale_bits,
        v_tilde,
        indices,
        digest,
    })
}

// ---- SLTC (.tap) readout parser & validator ----

#[derive(Clone, Copy)]
struct SltcSlotHeader {
    active_u: u32,
    layer: u32,
    site_id: u32,
    repr_kind: u32,
    site_dim: u32,
    rows: u32,
    seq_len: u32,
    t_start: u32,
    t_end: u32,
    max_abs_v: u32,
    max_abs_wire: u32,
    basis_digest: Digest,
}

fn read_sltc_slot_header_u32s(r: &mut SliceReader<'_>) -> Result<[u32; 11], MiError> {
    if r.remaining() < MI_TAP_COORDS_SLOT_HEADER_BYTES {
        r.refuse();
        return Err(MiError::TruncatedHeader);
    }
    let mut vals: [u32; 11] = [0u32; 11];
    let mut i: usize = 0;
    let mut keep_going = true;
    while i < 11 && keep_going {
        match r.read_u32_le() {
            Some(v) => {
                vals[i] = v;
            }
            None => {
                keep_going = false;
            }
        }
        i += 1;
    }
    if !keep_going {
        return Err(MiError::TruncatedHeader);
    }
    Ok(vals)
}

fn read_sltc_slot_header(r: &mut SliceReader<'_>) -> Result<SltcSlotHeader, MiError> {
    let vals = try_res!(read_sltc_slot_header_u32s(r));
    let dw = match r.read_digest_words() {
        Some(w) => w,
        None => return Err(MiError::TruncatedHeader),
    };
    Ok(SltcSlotHeader {
        active_u: vals[0],
        layer: vals[1],
        site_id: vals[2],
        repr_kind: vals[3],
        site_dim: vals[4],
        rows: vals[5],
        seq_len: vals[6],
        t_start: vals[7],
        t_end: vals[8],
        max_abs_v: vals[9],
        max_abs_wire: vals[10],
        basis_digest: Digest { w: dw },
    })
}

fn sltc_inactive_is_clean(h: &SltcSlotHeader) -> bool {
    h.layer == 0
        && h.site_id == 0
        && h.repr_kind == 0
        && h.site_dim == 0
        && h.rows == 0
        && h.seq_len == 0
        && h.t_start == 0
        && h.t_end == 0
        && h.max_abs_v == 0
        && h.max_abs_wire == 0
        && h.basis_digest.is_zero()
}

fn validate_sltc_active_header(
    h: &SltcSlotHeader,
    num_layers: u32,
    expected_t: u32,
) -> Result<u64, MiError> {
    if num_layers > 0 && h.layer >= num_layers {
        return Err(MiError::LayerOutOfRange);
    }
    if h.site_id >= MI_SITE_COUNT {
        return Err(MiError::InvalidSiteId);
    }
    if h.repr_kind != MI_TAP_REPR_DENSE && h.repr_kind != MI_TAP_REPR_SPARSE {
        return Err(MiError::InvalidReprKind);
    }
    if h.repr_kind == MI_TAP_REPR_SPARSE && h.max_abs_v != 1 {
        return Err(MiError::SparseRequiresUnitMaxAbsV);
    }
    if h.seq_len != expected_t {
        return Err(MiError::SeqLenMismatch);
    }
    if h.t_start != 0 || h.t_end != h.seq_len {
        return Err(MiError::SpanMismatch);
    }
    tap_check_no_overflow(h.site_dim, h.seq_len, h.rows, h.max_abs_v, h.max_abs_wire)
}

fn parse_sltc_slot(
    r: &mut SliceReader<'_>,
    num_layers: u32,
    expected_t: u32,
) -> Result<TapCoordsSlot, MiError> {
    let h = try_res!(read_sltc_slot_header(r));
    if h.active_u == 0 {
        if !sltc_inactive_is_clean(&h) {
            r.refuse();
            return Err(MiError::DirtyInactiveSlot);
        }
        return Ok(TapCoordsSlot::inactive());
    }
    if h.active_u != 1 {
        r.refuse();
        return Err(MiError::InvalidActiveFlag);
    }
    let bmax = try_res!(validate_sltc_active_header(&h, num_layers, expected_t));
    let n_elems = (h.seq_len as usize) * (h.rows as usize);
    let payload_bytes = match n_elems.checked_mul(8) {
        Some(v) => v,
        None => {
            r.refuse();
            return Err(MiError::OverflowGuardFailed);
        }
    };
    if payload_bytes > r.remaining() {
        r.refuse();
        return Err(MiError::PayloadTruncated);
    }
    let bmax_i64 = bmax as i64;
    let neg_bmax = -bmax_i64;
    let mut coords: Vec<i64> = Vec::new();
    let mut k: usize = 0;
    let mut err: Option<MiError> = None;
    while k < n_elems && err.is_none() {
        match r.read_i64_le() {
            Some(c) => {
                if c < neg_bmax || c > bmax_i64 {
                    r.refuse();
                    err = Some(MiError::CoordExceedsBMax);
                } else {
                    coords.push(c);
                }
            }
            None => err = Some(MiError::PayloadTruncated),
        }
        k += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let coords_digest = match tap_coords_digest(&coords) {
        Some(d) => d,
        None => return Err(MiError::HashFailed),
    };
    Ok(TapCoordsSlot {
        active: true,
        layer: h.layer,
        site_id: h.site_id,
        repr_kind: h.repr_kind,
        site_dim: h.site_dim,
        rows: h.rows,
        seq_len: h.seq_len,
        t_start: h.t_start,
        t_end: h.t_end,
        max_abs_v: h.max_abs_v,
        max_abs_wire: h.max_abs_wire,
        basis_digest: h.basis_digest,
        coords,
        coords_digest,
    })
}

/// Parse & validate an `SLTC` (`.tap`) readout file (matches `mi::mi_tap_coords_parse`).
pub fn parse_tap_coords(
    raw: &[u8],
    expected_n_slots: u32,
    num_layers: u32,
    expected_t: u32,
) -> Result<Vec<TapCoordsSlot>, MiError> {
    if !is_valid_tap_slots(expected_n_slots) {
        return Err(MiError::InvalidSlotCount);
    }
    if (raw.len() as u64) > MI_TAP_MAX_SLTC_BYTES {
        return Err(MiError::FileSizeMismatch);
    }
    let mut r = SliceReader::new(raw);
    if r.remaining() < MI_TAP_COORDS_HEADER_BYTES {
        r.refuse();
        return Err(MiError::TruncatedHeader);
    }
    if !r.expect_magic4(b'S', b'L', b'T', b'C') {
        return Err(MiError::BadMagic);
    }
    let ver = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    let n_slots = match r.read_u32_le() { Some(v) => v, None => return Err(MiError::TruncatedHeader) };
    if ver != 1 {
        r.refuse();
        return Err(MiError::UnsupportedVersion);
    }
    if n_slots != expected_n_slots {
        r.refuse();
        return Err(MiError::InvalidSlotCount);
    }
    let mut out: Vec<TapCoordsSlot> = Vec::new();
    let mut s: u32 = 0;
    let mut err: Option<MiError> = None;
    while s < n_slots && err.is_none() {
        match parse_sltc_slot(&mut r, num_layers, expected_t) {
            Ok(slot) => out.push(slot),
            Err(e) => err = Some(e),
        }
        s += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if !r.at_end() {
        r.refuse();
        return Err(MiError::TrailingBytes);
    }
    Ok(out)
}

fn sltc_matches_basis(cs: &TapCoordsSlot, b: &TapBasis, expected_t: u32) -> bool {
    cs.layer == b.layer
        && cs.site_id == b.site_id
        && cs.repr_kind == b.repr_kind
        && cs.site_dim == b.site_dim
        && cs.rows == b.rows
        && cs.seq_len == expected_t
        && cs.t_start == 0
        && cs.t_end == expected_t
        && cs.max_abs_v == b.max_abs_v
        && cs.max_abs_wire == b.max_abs_wire
        && cs.basis_digest.eq_digest(&b.digest)
}

/// Cross-check loaded `SLTP` bases against parsed `SLTC` coordinate slots (matches `mi::mi_tap_attach_coords`).
pub fn tap_attach_coords(
    bases: &[TapBasis],
    coords: &[TapCoordsSlot],
    policy_slots: u32,
    expected_t: u32,
) -> Result<Vec<TapSlot>, MiError> {
    if !is_valid_tap_slots(policy_slots) {
        return Err(MiError::InvalidSlotCount);
    }
    if bases.len() > (policy_slots as usize) {
        return Err(MiError::TooManyBases);
    }
    if coords.len() != (policy_slots as usize) {
        return Err(MiError::InvalidSlotCount);
    }
    let mut out: Vec<TapSlot> = Vec::new();
    let mut s: usize = 0;
    let mut err: Option<MiError> = None;
    while s < (policy_slots as usize) && err.is_none() {
        let cs = &coords[s];
        if s < bases.len() {
            let b = &bases[s];
            if !cs.active {
                err = Some(MiError::SlotInactive);
            } else if !sltc_matches_basis(cs, b, expected_t) {
                err = Some(MiError::SlotBasisMismatch);
            } else {
                out.push(TapSlot {
                    active: true,
                    seq_len: expected_t,
                    t_start: 0,
                    t_end: expected_t,
                    basis: b.clone(),
                    coords: cs.coords.clone(),
                    coords_digest: cs.coords_digest,
                });
            }
        } else if cs.active {
            err = Some(MiError::SlotActiveWithoutBasis);
        } else {
            out.push(TapSlot::inactive());
        }
        s += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

// ---- SLTAP transcript binding block (`9 + 108 * K_tap` bytes) ----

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

/// Encode the canonical `SLTAP` transcript binding block (`9 + 108 * policy_slots` bytes)
/// appended into `requestH` before Fiat-Shamir first query (matches `mi::mi_binding_bytes`).
pub fn encode_sltap_binding(slots: &[TapSlot], policy_slots: u32) -> Option<Vec<u8>> {
    if !is_valid_tap_slots(policy_slots) {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    out.push(b'S');
    out.push(b'L');
    out.push(b'T');
    out.push(b'A');
    out.push(b'P');
    push_u32_le(&mut out, policy_slots);
    let mut s: usize = 0;
    while s < (policy_slots as usize) {
        if s < slots.len() && slots[s].active {
            let ts = &slots[s];
            push_u32_le(&mut out, 1);
            push_u32_le(&mut out, ts.basis.layer);
            push_u32_le(&mut out, ts.basis.site_id);
            push_u32_le(&mut out, ts.basis.repr_kind);
            push_u32_le(&mut out, ts.basis.site_dim);
            push_u32_le(&mut out, ts.basis.rows);
            push_u32_le(&mut out, ts.seq_len);
            push_u32_le(&mut out, ts.t_start);
            push_u32_le(&mut out, ts.t_end);
            push_u32_le(&mut out, ts.basis.max_abs_v);
            push_u32_le(&mut out, ts.basis.max_abs_wire);
            push_digest_bytes(&mut out, ts.basis.digest);
            push_digest_bytes(&mut out, ts.coords_digest);
        } else {
            push_zeros(&mut out, 108);
        }
        s += 1;
    }
    Some(out)
}

// ---- SLTGAMMA Fiat-Shamir challenge derivation ----

/// Derive `gamma_s in GoldilocksE` from finalized `req_digest` and `slot_s`
/// (matches `mi::mi_derive_tap_gamma`).
pub fn derive_tap_gamma(req_digest: Digest, slot_s: u32) -> Option<GoldilocksE> {
    let domain_tag: [u8; 8] = [b'S', b'L', b'T', b'G', b'A', b'M', b'M', b'A'];
    let req_bytes = req_digest.to_bytes();
    let tag = try_opt!(Tag::plain(Domain::Statement, 0));
    let mut limbs: [u64; 3] = [0u64; 3];
    let mut got: usize = 0;
    let mut ctr: u32 = 0;
    let mut failed = false;
    while got < 3 && ctr < MI_TAP_GAMMA_MAX_CTR && !failed {
        let h_opt = Hasher::new(tag, MI_TAP_GAMMA_HASH_IDX);
        match h_opt {
            Some(mut h) => {
                let p_ok = h.push_bytes(&domain_tag)
                    && h.push_bytes(&req_bytes)
                    && h.push_u32(slot_s)
                    && h.push_u32(ctr);
                if !p_ok {
                    failed = true;
                } else {
                    match h.finish() {
                        Some(d) => {
                            let mut k: usize = 0;
                            while k < 4 && got < 3 {
                                let lo = d.w[2 * k] as u64;
                                let hi = d.w[2 * k + 1] as u64;
                                let cand = lo | (hi << 32);
                                if cand < P_W {
                                    limbs[got] = cand;
                                    got += 1;
                                }
                                k += 1;
                            }
                        }
                        None => failed = true,
                    }
                }
            }
            None => failed = true,
        }
        ctr += 1;
    }
    if failed || got < 3 {
        None
    } else {
        Some(GoldilocksE([limbs[0], limbs[1], limbs[2]]))
    }
}

// ---- MSB-first equality table & GoldilocksE folding / verification ----

/// MSB-first equality table `eq_table_msb(point_msb)` of length `2^point_msb.len()`
/// where `point_msb[0]` is the MSB (matches `mi::mi_eq_table_msb` and `vf_common.h::eqTab`).
pub fn eq_table_msb(point_msb: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    if point_msb.len() > MI_MAX_EQ_MSB_BITS {
        return None;
    }
    let mut t: Vec<GoldilocksE> = Vec::new();
    t.push(one_e());
    let mut idx: usize = 0;
    while idx < point_msb.len() {
        let z = point_msb[idx];
        let mut next: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < t.len() {
            let cur = t[i];
            let hi = mul_e(cur, z);
            let lo = sub_e(cur, hi);
            next.push(lo);
            next.push(hi);
            i += 1;
        }
        t = next;
        idx += 1;
    }
    Some(t)
}

fn gamma_powers(gamma: GoldilocksE, count: usize) -> Vec<GoldilocksE> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    if count == 0 {
        return out;
    }
    let mut cur = one_e();
    out.push(cur);
    let mut m: usize = 1;
    while m < count {
        cur = mul_e(cur, gamma);
        out.push(cur);
        m += 1;
    }
    out
}

/// Fold `TapBasis` into `w[0..site_dim]` over `GoldilocksE` (matches `mi::mi_tap_fold_weights`).
/// - `DENSE`: `w[j] = sum_{m < R} gamma^m * from_i64(V_tilde[m * D + j])`
/// - `SPARSE`: `w[indices[m]] = gamma^m` (0 elsewhere)
pub fn tap_fold_basis(basis: &TapBasis, gamma: GoldilocksE) -> Option<Vec<GoldilocksE>> {
    let d = basis.site_dim as usize;
    let r = basis.rows as usize;
    if d < 1 || d > (MI_TAP_MAX_DIM as usize) || r < 1 || r > (MI_TAP_MAX_ROWS as usize) {
        return None;
    }
    let gp = gamma_powers(gamma, r);
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut init_j: usize = 0;
    while init_j < d {
        w.push(zero_e());
        init_j += 1;
    }
    if basis.repr_kind == MI_TAP_REPR_DENSE {
        if basis.v_tilde.len() != r * d {
            return None;
        }
        let mut m: usize = 0;
        while m < r {
            let gm = gp[m];
            let row_base = m * d;
            let mut j: usize = 0;
            while j < d {
                let v = basis.v_tilde[row_base + j];
                if v != 0 {
                    let vf = GoldilocksF::from_i64(v as i64);
                    w[j] = add_e(w[j], scale_e(vf.0, gm));
                }
                j += 1;
            }
            m += 1;
        }
        Some(w)
    } else if basis.repr_kind == MI_TAP_REPR_SPARSE {
        if basis.indices.len() != r {
            return None;
        }
        let mut m: usize = 0;
        let mut prev: u32 = 0;
        let mut valid = true;
        while m < r && valid {
            let idx = basis.indices[m];
            if (idx as usize) >= d || (m > 0 && idx <= prev) {
                valid = false;
            } else {
                w[idx as usize] = gp[m];
                prev = idx;
            }
            m += 1;
        }
        if valid {
            Some(w)
        } else {
            None
        }
    } else {
        None
    }
}

/// Fold public `SLTC` coordinates into `y_pub in GoldilocksE` at `zt_msb`
/// (matches `mi::mi_tap_fold_rhs`):
/// `y_pub = sum_{m < R} gamma^m * sum_{t < T} eq_msb(zt_msb, t) * from_i64(C[t * R + m])`.
pub fn tap_fold_coords(
    slot: &TapSlot,
    gamma: GoldilocksE,
    zt_msb: &[GoldilocksE],
) -> Option<GoldilocksE> {
    if !slot.active {
        return None;
    }
    let seq_len = slot.seq_len as usize;
    let r = slot.basis.rows as usize;
    if seq_len < 2 || seq_len > (MI_TAP_MAX_T as usize) || r < 1 || r > (MI_TAP_MAX_ROWS as usize) {
        return None;
    }
    if slot.coords.len() != seq_len * r {
        return None;
    }
    let eq_t = try_opt!(eq_table_msb(zt_msb));
    if eq_t.len() != seq_len {
        return None;
    }
    let gp = gamma_powers(gamma, r);
    let mut y_pub = zero_e();
    let mut m: usize = 0;
    while m < r {
        let mut c_at_zt = zero_e();
        let mut t: usize = 0;
        while t < seq_len {
            let c = slot.coords[t * r + m];
            if c != 0 {
                let cf = GoldilocksF::from_i64(c);
                c_at_zt = add_e(c_at_zt, scale_e(cf.0, eq_t[t]));
            }
            t += 1;
        }
        y_pub = add_e(y_pub, mul_e(gp[m], c_at_zt));
        m += 1;
    }
    Some(y_pub)
}

/// Verify a single `MI_TAP` slot equation at `(gamma, zt_msb)` against the wire MLE vector
/// `wire_at_zt[0..site_dim]` (`sum_j w[j] * wire_at_zt[j] == y_pub`), matching `StarkLens.tapVerifySlot`.
pub fn tap_verify_slot(
    slot: &TapSlot,
    wire_at_zt: &[GoldilocksE],
    gamma: GoldilocksE,
    zt_msb: &[GoldilocksE],
) -> Result<bool, MiError> {
    if !slot.active {
        return Err(MiError::SlotInactive);
    }
    let d = slot.basis.site_dim as usize;
    if wire_at_zt.len() != d {
        return Err(MiError::ShapeMismatch);
    }
    let w = match tap_fold_basis(&slot.basis, gamma) {
        Some(v) => v,
        None => return Err(MiError::ShapeMismatch),
    };
    let y_pub = match tap_fold_coords(slot, gamma, zt_msb) {
        Some(v) => v,
        None => return Err(MiError::ShapeMismatch),
    };
    let mut lhs = zero_e();
    let mut j: usize = 0;
    while j < d {
        lhs = add_e(lhs, mul_e(w[j], wire_at_zt[j]));
        j += 1;
    }
    Ok(lhs == y_pub)
}

/// Exact integer tap coordinate projection `C[t * R + m]` from `wire_td[t * D + j]`
/// (matches `mi::mi_tap_compute_coords`, useful for differential verification & witness checking).
pub fn tap_compute_coords(basis: &TapBasis, wire_td: &[i32], seq_len: u32) -> Option<Vec<i64>> {
    let d = basis.site_dim as usize;
    let r = basis.rows as usize;
    let t_len = seq_len as usize;
    if d < 1 || d > (MI_TAP_MAX_DIM as usize) || t_len < 2 || t_len > (MI_TAP_MAX_T as usize) {
        return None;
    }
    if r < 1 || r > (MI_TAP_MAX_ROWS as usize) || wire_td.len() != t_len * d {
        return None;
    }
    let mut out: Vec<i64> = Vec::new();
    if basis.repr_kind == MI_TAP_REPR_DENSE {
        if basis.v_tilde.len() != r * d {
            return None;
        }
        let mut t: usize = 0;
        while t < t_len {
            let w_base = t * d;
            let mut m: usize = 0;
            while m < r {
                let v_base = m * d;
                let mut acc: i64 = 0;
                let mut j: usize = 0;
                while j < d {
                    acc = acc.wrapping_add((basis.v_tilde[v_base + j] as i64).wrapping_mul(wire_td[w_base + j] as i64));
                    j += 1;
                }
                out.push(acc);
                m += 1;
            }
            t += 1;
        }
        Some(out)
    } else if basis.repr_kind == MI_TAP_REPR_SPARSE {
        if basis.indices.len() != r {
            return None;
        }
        let mut t: usize = 0;
        let mut valid = true;
        while t < t_len && valid {
            let w_base = t * d;
            let mut m: usize = 0;
            while m < r && valid {
                let idx = basis.indices[m] as usize;
                if idx >= d {
                    valid = false;
                } else {
                    out.push(wire_td[w_base + idx] as i64);
                }
                m += 1;
            }
            t += 1;
        }
        if valid {
            Some(out)
        } else {
            None
        }
    } else {
        None
    }
}
