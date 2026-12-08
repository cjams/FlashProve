//! Strict parsers for FlashProve & StarkLens configuration files (`policy.txt`, `KL.bin`,
//! `layout.txt`), derived `Setting` / `Configured` shapes, and canonical `h_par` /
//! `configuration_digest` computation.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/frame/parameters.h` (`StrictLines`, `Parameters`, `read_parameters`)
//! - `FlashProve/blocks/frame/heads.h` (`parameter_file_digest`, `configuration_digest`)
//! - `FlashProve/blocks/frame/req_frame.h` (`layout_read`, `LayoutGroup`, `LayoutBlock`)
//! - `FlashProve/verifier/src/cp_verify.cpp` (`polScan`, `KL.bin` validation, `hParOf`)
//! - `FlashProve/prover/mi/plan_rounds.h` (MI slot bounds for `mi_bank`, `mi_jspace`, `mi_tap`, `mi_steer`)
//!
//! Pure-safe `#![no_std]` + `alloc`, zero external dependencies, zero panics on arbitrary bytes,
//! and strictly Aeneas-liftable with zero external axioms.

use alloc::vec::Vec;
use crate::chain::SERVED_VERSION;
use crate::code::Code;
use crate::field::ceil_log2;
use crate::hash::{
    earlier_tree_hash, salt_length_valid, Digest, Domain, Hasher, Tag, DIGEST_BYTES,
};
use crate::reader::SliceReader;
use crate::tree::LinBindingShape;

// ---- Hard caps and protocol constants (Rule 7: cap untrusted allocations) ----

pub const MOST_GROUP_LOG_N: u32 = 32;
pub const MAX_STAGE_CHOICES: usize = 8;
pub const MAX_POLICY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum content bytes before `'\n'` on one `policy.txt` line (`<= 1023` bytes including `'\n'`,
/// matching C++ `char line[1024]` + `LineIterator::next(line, 1024)`).
pub const MAX_POLICY_LINE_BYTES: usize = 1022;
pub const MAX_LAYOUT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_LAYOUT_GROUPS: usize = 65_536;
pub const MAX_LAYOUT_BLOCKS: usize = 262_144;
pub const MAX_KL_LAYERS: usize = 4096;
pub const MAX_KL_BYTES: usize = 4 * (13 * MAX_KL_LAYERS + 3 * (MAX_KL_LAYERS / 2));
pub const MAX_CALL_LINES: usize = 64;
pub const MAX_CALL_TOKENS: usize = 64;

pub const WORK_BITS_MAX_FRAME: u32 = 58;
pub const WORK_BITS_MOST: u32 = 32;
pub const LEAF_DEPTH_MOST: u32 = 8;

pub const LIDB_SEALED: u32 = 22;
pub const LIDB_MAX: u32 = 30;
pub const NMINH_MAX: u32 = 28;

pub const MI_MAX_LAYER: u32 = 4095;
pub const MI_MAX_BANK: u32 = 16;
pub const MI_JSPACE_MAX_SLOTS: u32 = 8;
pub const MI_TAP_MAX_SLOTS: u32 = 256;
pub const MI_STEER_MAX_SLOTS: u32 = 256;

/// Number of fixed model-parameter lines in `policy.txt` from `prof` through `F`.
pub const MODEL_FIXED_LINES: usize = 97;

// ---- Error codes (plain Copy enum -> zero String allocations in fp-core) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ParamsError {
    EmptyInput,
    FileTooLarge,
    LineTooLong,
    ZeroByte,
    MissingLine,
    BadLineOrder,
    BadBlanks,
    BadValueCount,
    BadNumberSpelling,
    VersionUnknown,
    RangeViolation,
    SlotsNotPow2,
    SaltRangeViolation,
    GroupShapeInvalid,
    StagesCountInvalid,
    StagesShapeInvalid,
    OwnCodeMismatch,
    OneMaskCodeMismatch,
    TableShapeInvalid,
    MiSteerRequiresNonZk,
    WorkExceedsCap,
    LeafDepthExceeded,
    ModelLineOrder,
    ModelLineForm,
    ModelDuplicateKey,
    ModelUnknownKey,
    ModelRangeViolation,
    TableDigestInvalid,
    CallLineInvalid,
    KlLengthInvalid,
    KlShiftRange,
    KlKqKkMismatch,
    KlNormRange,
    KlRopeFlag,
    LayoutSyntaxError,
    LayoutRangeError,
    LayoutTooLarge,
    HashFailed,
    InvalidConfiguration,
}

// ---- Low-level byte-slice helpers (no str/String, Aeneas-clean) ----

#[inline(always)]
fn err_or(e: Option<ParamsError>, fallback: ParamsError) -> ParamsError {
    match e {
        Some(x) => x,
        None => fallback,
    }
}

fn subslice_eq(buf: &[u8], start: usize, end: usize, expected: &[u8]) -> bool {
    if end < start || end > buf.len() || (end - start) != expected.len() {
        return false;
    }
    let mut i: usize = 0;
    let mut eq = true;
    while i < expected.len() && eq {
        if buf[start + i] != expected[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn subslice_starts_with(buf: &[u8], start: usize, end: usize, prefix: &[u8]) -> bool {
    if end < start || end > buf.len() || (end - start) < prefix.len() {
        return false;
    }
    let mut i: usize = 0;
    let mut eq = true;
    while i < prefix.len() && eq {
        if buf[start + i] != prefix[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn find_byte(buf: &[u8], start: usize, end: usize, needle: u8) -> Option<usize> {
    let limit = if end <= buf.len() { end } else { buf.len() };
    let mut i = start;
    let mut found: Option<usize> = None;
    while i < limit && found.is_none() {
        if buf[i] == needle {
            found = Some(i);
        }
        i += 1;
    }
    found
}

fn has_zero_byte(buf: &[u8], start: usize, end: usize) -> bool {
    find_byte(buf, start, end, 0).is_some()
}

/// Parse an unsigned decimal number in `buf[start..end]` with `1..=max_digits` digits,
/// no sign, and no leading zero (except `"0"` itself).
fn parse_strict_u64(buf: &[u8], start: usize, end: usize, max_digits: usize) -> Option<u64> {
    if end <= start || end > buf.len() {
        return None;
    }
    let len = end - start;
    if len == 0 || len > max_digits {
        return None;
    }
    if len > 1 && buf[start] == b'0' {
        return None;
    }
    let mut val: u64 = 0;
    let mut i = start;
    let mut valid = true;
    while i < end && valid {
        let b = buf[i];
        if b < b'0' || b > b'9' {
            valid = false;
        } else {
            val = val.wrapping_mul(10).wrapping_add((b - b'0') as u64);
        }
        i += 1;
    }
    if valid {
        Some(val)
    } else {
        None
    }
}

/// Parse a permissive unsigned decimal (used in `layout_read`, where `%llu` skips whitespace
/// and allows leading zeros, though we reject negative signs and overflow > u64::MAX).
fn parse_layout_u64(buf: &[u8], start: usize, end: usize) -> Option<u64> {
    if end <= start || end > buf.len() {
        return None;
    }
    let len = end - start;
    if len == 0 || len > 20 {
        return None;
    }
    let mut val: u64 = 0;
    let mut i = start;
    let mut valid = true;
    while i < end && valid {
        let b = buf[i];
        if b < b'0' || b > b'9' {
            valid = false;
        } else {
            let d = (b - b'0') as u64;
            match val.checked_mul(10) {
                Some(m) => match m.checked_add(d) {
                    Some(s) => val = s,
                    None => valid = false,
                },
                None => valid = false,
            }
        }
        i += 1;
    }
    if valid {
        Some(val)
    } else {
        None
    }
}

fn is_call_token_byte(b: u8) -> bool {
    (b >= b'A' && b <= b'Z')
        || (b >= b'a' && b <= b'z')
        || (b >= b'0' && b <= b'9')
        || b == b'.'
        || b == b'_'
        || b == b'-'
}

fn is_printable_nonspace(b: u8) -> bool {
    b > b' ' && b < 127
}

fn hex_nibble(n: u8) -> u8 {
    let v = n & 0x0F;
    if v < 10 {
        b'0' + v
    } else {
        b'a' + (v - 10)
    }
}

/// Format a 32-byte `Digest` word-by-word (`%08x` per `u32` word) matching `cp_verify`'s `hex64(hParDigest.w)`.
pub fn h_par_hex_words(d: Digest) -> [u8; 64] {
    let mut out: [u8; 64] = [b'0'; 64];
    let mut i: usize = 0;
    while i < 8 {
        let w = d.w[i];
        let base = 8 * i;
        out[base] = hex_nibble(((w >> 28) & 0xF) as u8);
        out[base + 1] = hex_nibble(((w >> 24) & 0xF) as u8);
        out[base + 2] = hex_nibble(((w >> 20) & 0xF) as u8);
        out[base + 3] = hex_nibble(((w >> 16) & 0xF) as u8);
        out[base + 4] = hex_nibble(((w >> 12) & 0xF) as u8);
        out[base + 5] = hex_nibble(((w >> 8) & 0xF) as u8);
        out[base + 6] = hex_nibble(((w >> 4) & 0xF) as u8);
        out[base + 7] = hex_nibble((w & 0xF) as u8);
        i += 1;
    }
    out
}

/// Format a 32-byte `Digest` byte-by-byte (`%02x` per LE byte) matching `cp_verify`'s `configuration=` and `commitment ID:`.
pub fn digest_hex_bytes(d: Digest) -> [u8; 64] {
    let by = d.to_bytes();
    let mut out: [u8; 64] = [b'0'; 64];
    let mut i: usize = 0;
    while i < DIGEST_BYTES {
        out[2 * i] = hex_nibble((by[i] >> 4) & 0xF);
        out[2 * i + 1] = hex_nibble(by[i] & 0xF);
        i += 1;
    }
    out
}

/// Parse a 64-char ASCII hex string (lowercase or uppercase, matching `cp_verify -id`) into a `Digest`.
pub fn digest_from_hex_bytes(hex: &[u8]) -> Option<Digest> {
    if hex.len() != 64 {
        return None;
    }
    let mut by: [u8; 32] = [0u8; 32];
    let mut i: usize = 0;
    let mut valid = true;
    while i < 32 && valid {
        let hi = parse_hex_nibble(hex[2 * i]);
        let lo = parse_hex_nibble(hex[2 * i + 1]);
        match (hi, lo) {
            (Some(h), Some(l)) => {
                by[i] = (h << 4) | l;
            }
            _ => {
                valid = false;
            }
        }
        i += 1;
    }
    if valid {
        Some(Digest::from_bytes(&by))
    } else {
        None
    }
}

fn parse_hex_nibble(b: u8) -> Option<u8> {
    if b >= b'0' && b <= b'9' {
        Some(b - b'0')
    } else if b >= b'a' && b <= b'f' {
        Some(10 + (b - b'a'))
    } else if b >= b'A' && b <= b'F' {
        Some(10 + (b - b'A'))
    } else {
        None
    }
}

/// Convert 4 ASCII bytes into a LE version word (`blk::version_from_text`).
pub fn version_from_bytes(b: &[u8]) -> u32 {
    if b.len() != 4 {
        return 0;
    }
    (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16) | ((b[3] as u32) << 24)
}

// ---- StrictLines byte-slice parser (blocks/frame/parameters.h) ----

/// Span `(start, end)` inside the input slice.
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ByteSpan {
    pub start: usize,
    pub end: usize,
}

/// Strict line-by-line parser mirroring `blk::StrictLines` in `blocks/frame/parameters.h`.
#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct StrictLines<'a> {
    text: &'a [u8],
    at: usize,
    line: u32,
    error: Option<ParamsError>,
}

impl<'a> StrictLines<'a> {
    pub fn new(text: &'a [u8]) -> Self {
        let error = if text.len() == 0 {
            Some(ParamsError::EmptyInput)
        } else if text.len() > MAX_POLICY_BYTES {
            Some(ParamsError::FileTooLarge)
        } else {
            None
        };
        StrictLines {
            text,
            at: 0,
            line: 0,
            error,
        }
    }

    #[inline(always)]
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }

    #[inline(always)]
    pub fn line(&self) -> u32 {
        self.line
    }

    #[inline(always)]
    pub fn error(&self) -> Option<ParamsError> {
        self.error
    }

    pub fn refuse(&mut self, err: ParamsError) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    /// True iff the next unread line begins with `head` followed by a single space (`' '`).
    pub fn peek_head(&self, head: &[u8]) -> bool {
        if !self.is_ok() || self.at > self.text.len() {
            return false;
        }
        let end = match find_byte(self.text, self.at, self.text.len(), b'\n') {
            Some(e) => e,
            None => return false,
        };
        if end < self.at || end - self.at <= head.len() {
            return false;
        }
        if !subslice_starts_with(self.text, self.at, end, head) {
            return false;
        }
        self.text[self.at + head.len()] == b' '
    }

    /// Read the next line expecting prefix `head` + `' '` followed by space-separated words.
    /// `expected_count >= 0` requires exact count; `expected_count < 0` requires `>= 1` and `<= 64`.
    pub fn words(&mut self, head: &[u8], expected_count: i32) -> Option<Vec<ByteSpan>> {
        self.line = self.line.saturating_add(1);
        if !self.is_ok() {
            return None;
        }
        let end = match find_byte(self.text, self.at, self.text.len(), b'\n') {
            Some(e) => e,
            None => {
                self.refuse(ParamsError::MissingLine);
                return None;
            }
        };
        let line_start = self.at;
        self.at = end + 1;
        if end - line_start > MAX_POLICY_LINE_BYTES {
            self.refuse(ParamsError::LineTooLong);
            return None;
        }
        if has_zero_byte(self.text, line_start, end) {
            self.refuse(ParamsError::ZeroByte);
            return None;
        }
        if end - line_start < head.len() + 1
            || !subslice_starts_with(self.text, line_start, end, head)
            || self.text[line_start + head.len()] != b' '
        {
            self.refuse(ParamsError::BadLineOrder);
            return None;
        }
        let mut out: Vec<ByteSpan> = Vec::new();
        let mut i = line_start + head.len() + 1;
        let mut keep_going = true;
        while keep_going {
            let next_sp = find_byte(self.text, i, end, b' ');
            let word_end = match next_sp {
                Some(p) => p,
                None => end,
            };
            if word_end == i {
                self.refuse(ParamsError::BadBlanks);
                keep_going = false;
            } else if out.len() >= MAX_CALL_TOKENS {
                self.refuse(ParamsError::BadValueCount);
                keep_going = false;
            } else {
                out.push(ByteSpan {
                    start: i,
                    end: word_end,
                });
                match next_sp {
                    Some(p) => {
                        i = p + 1;
                    }
                    None => {
                        keep_going = false;
                    }
                }
            }
        }
        if !self.is_ok() {
            return None;
        }
        if expected_count >= 0 && out.len() != (expected_count as usize) {
            self.refuse(ParamsError::BadValueCount);
            return None;
        }
        if expected_count < 0 && out.len() == 0 {
            self.refuse(ParamsError::BadValueCount);
            return None;
        }
        Some(out)
    }

    /// Read `expected_count` strict decimal numbers (`<= 15` digits, no sign, no leading zeros).
    pub fn numbers(&mut self, head: &[u8], expected_count: i32) -> Option<Vec<u64>> {
        let spans = try_opt!(self.words(head, expected_count));
        let mut out: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        let mut valid = true;
        while i < spans.len() && valid {
            match parse_strict_u64(self.text, spans[i].start, spans[i].end, 15) {
                Some(v) => out.push(v),
                None => {
                    self.refuse(ParamsError::BadNumberSpelling);
                    valid = false;
                }
            }
            i += 1;
        }
        if valid {
            Some(out)
        } else {
            None
        }
    }

    /// Read one strict decimal number in `[lo, hi]`.
    pub fn one_in_range(&mut self, head: &[u8], lo: u64, hi: u64) -> Option<u64> {
        let nums = try_opt!(self.numbers(head, 1));
        let x = nums[0];
        if x < lo || x > hi {
            self.refuse(ParamsError::RangeViolation);
            return None;
        }
        Some(x)
    }

    /// Byte offset where unread `rest` begins.
    #[inline(always)]
    pub fn rest_offset(&self) -> usize {
        self.at
    }
}

// ---- Frame Parameters (blocks/frame/parameters.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct StageChoice {
    pub k: u32,
    pub h: u32,
    pub log_n: u32,
    pub mask_log_n: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct GroupLine {
    pub log_n: u32,
    pub log_ell: u32,
    pub mask_log_n: u32,
    pub mask_log_ell: u32,
    pub stages: Vec<StageChoice>,
}

impl GroupLine {
    pub fn empty() -> Self {
        GroupLine {
            log_n: 0,
            log_ell: 0,
            mask_log_n: 0,
            mask_log_ell: 0,
            stages: Vec::new(),
        }
    }
}

/// Parsed leading section of `policy.txt` (`version` through `table` + optional `non_zk`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Parameters {
    pub version: u32,
    pub sec: u32,
    pub slots: u64,
    pub answers: u32,
    /// `[ErrorKind (0..5)][Scope (0..3)]`: field, sample, closeness, positions, smallness.
    pub work: [[u32; 3]; 5],
    pub salt: u32,
    pub link: GroupLine,
    pub folded: GroupLine,
    pub omega: GroupLine,
    pub own: GroupLine,
    pub once_folded: GroupLine,
    pub once_omega: GroupLine,
    pub once_own: GroupLine,
    pub once_ranges: GroupLine,
    pub ranges_part: u32,
    pub table_rows_log: u32,
    pub table_log_n: u32,
    pub table_data: u64,
    pub table_random: u64,
    pub block_log: u32,
    pub non_zk: bool,
    pub rest_offset: usize,
}

fn is_bad_stage(k: u64, h: u64, log_n: u64, mask_log_n: u64, is_last: bool) -> bool {
    if (k > 8) | (h > k) | (log_n > (MOST_GROUP_LOG_N as u64)) | (mask_log_n > log_n) {
        return true;
    }
    if is_last {
        k != 0
    } else {
        k == 0
    }
}

fn read_group_line_part(
    in_lines: &mut StrictLines<'_>,
    group_head: &[u8],
    stages_head: &[u8],
) -> Result<GroupLine, ParamsError> {
    let a = match in_lines.numbers(group_head, 5) {
        Some(v) => v,
        None => return Err(err_or(in_lines.error, ParamsError::BadLineOrder)),
    };
    let bad_group = (a[0] != 1)
        | (a[1] > (MOST_GROUP_LOG_N as u64))
        | (a[2] >= a[1])
        | (a[3] > a[1])
        | (a[4] >= a[3]);
    if bad_group {
        in_lines.refuse(ParamsError::GroupShapeInvalid);
        return Err(ParamsError::GroupShapeInvalid);
    }
    let s = match in_lines.numbers(stages_head, -1) {
        Some(v) => v,
        None => return Err(err_or(in_lines.error, ParamsError::BadLineOrder)),
    };
    if (s.len() % 4) != 0 || s.len() > 4 * MAX_STAGE_CHOICES {
        in_lines.refuse(ParamsError::StagesCountInvalid);
        return Err(ParamsError::StagesCountInvalid);
    }
    let mut stages: Vec<StageChoice> = Vec::new();
    let mut i: usize = 0;
    let mut valid = true;
    while i < s.len() && valid {
        let is_last = i + 4 == s.len();
        if is_bad_stage(s[i], s[i + 1], s[i + 2], s[i + 3], is_last) {
            valid = false;
        } else {
            stages.push(StageChoice {
                k: s[i] as u32,
                h: s[i + 1] as u32,
                log_n: s[i + 2] as u32,
                mask_log_n: s[i + 3] as u32,
            });
        }
        i += 4;
    }
    if !valid {
        in_lines.refuse(ParamsError::StagesShapeInvalid);
        return Err(ParamsError::StagesShapeInvalid);
    }
    Ok(GroupLine {
        log_n: a[1] as u32,
        log_ell: a[2] as u32,
        mask_log_n: a[3] as u32,
        mask_log_ell: a[4] as u32,
        stages,
    })
}

fn read_group_line(
    in_lines: &mut StrictLines<'_>,
    group_head: &[u8],
    stages_head: &[u8],
) -> Result<GroupLine, ParamsError> {
    read_group_line_part(in_lines, group_head, stages_head)
}

fn read_one_work_row(
    in_lines: &mut StrictLines<'_>,
    head: &[u8],
    sec: u32,
) -> Result<[u32; 3], ParamsError> {
    let w = match in_lines.numbers(head, 3) {
        Some(v) => v,
        None => return Err(err_or(in_lines.error, ParamsError::BadLineOrder)),
    };
    let cap = WORK_BITS_MAX_FRAME as u64;
    let sec64 = sec as u64;
    let bad = (w[0] > cap)
        | (w[0] >= sec64)
        | (w[1] > cap)
        | (w[1] >= sec64)
        | (w[2] > cap)
        | (w[2] >= sec64);
    if bad {
        in_lines.refuse(ParamsError::RangeViolation);
        return Err(ParamsError::RangeViolation);
    }
    Ok([w[0] as u32, w[1] as u32, w[2] as u32])
}

fn read_work_matrix(
    in_lines: &mut StrictLines<'_>,
    sec: u32,
) -> Result<[[u32; 3]; 5], ParamsError> {
    let r0 = try_res!(read_one_work_row(in_lines, b"work field", sec));
    let r1 = try_res!(read_one_work_row(in_lines, b"work sample", sec));
    let r2 = try_res!(read_one_work_row(in_lines, b"work closeness", sec));
    let r3 = try_res!(read_one_work_row(in_lines, b"work positions", sec));
    let r4 = try_res!(read_one_work_row(in_lines, b"work smallness", sec));
    Ok([r0, r1, r2, r3, r4])
}

fn rest_contains_mi_steer(buf: &[u8], start: usize) -> bool {
    let mut pos = start;
    let mut found = false;
    while pos < buf.len() && !found {
        let eol = find_byte(buf, pos, buf.len(), b'\n');
        let end = match eol {
            Some(e) => e,
            None => buf.len(),
        };
        let len = end - pos;
        if (len > 9 && subslice_starts_with(buf, pos, end, b"mi_steer "))
            || (len == 8 && subslice_eq(buf, pos, end, b"mi_steer"))
        {
            found = true;
        }
        match eol {
            Some(e) => {
                pos = e + 1;
            }
            None => {
                pos = buf.len();
            }
        }
    }
    found
}

fn parse_header_part1(
    in_lines: &mut StrictLines<'_>,
) -> Result<(u32, u32, u64, u32), ParamsError> {
    let v_spans = match in_lines.words(b"version", 1) {
        Some(s) => s,
        None => return Err(err_or(in_lines.error, ParamsError::BadLineOrder)),
    };
    let vs = v_spans[0];
    let version = if vs.end >= vs.start && vs.end - vs.start == 4 {
        version_from_bytes(&in_lines.text[vs.start..vs.end])
    } else {
        0
    };
    if version != SERVED_VERSION {
        in_lines.refuse(ParamsError::VersionUnknown);
        return Err(ParamsError::VersionUnknown);
    }
    let sec = match in_lines.one_in_range(b"sec", 1, 256) {
        Some(x) => x as u32,
        None => return Err(err_or(in_lines.error, ParamsError::RangeViolation)),
    };
    if in_lines.one_in_range(b"reading", 1, 1).is_none()
        || in_lines.one_in_range(b"rowcost", 1, 1).is_none()
    {
        return Err(err_or(in_lines.error, ParamsError::RangeViolation));
    }
    let slots = match in_lines.one_in_range(b"slots", 1, 1u64 << 20) {
        Some(x) => x,
        None => return Err(err_or(in_lines.error, ParamsError::RangeViolation)),
    };
    if (slots & (slots - 1)) != 0 {
        in_lines.refuse(ParamsError::SlotsNotPow2);
        return Err(ParamsError::SlotsNotPow2);
    }
    let answers = match in_lines.one_in_range(b"answers", 1, 1) {
        Some(x) => x as u32,
        None => return Err(err_or(in_lines.error, ParamsError::RangeViolation)),
    };
    if in_lines.one_in_range(b"record", 1, 1).is_none() {
        return Err(err_or(in_lines.error, ParamsError::RangeViolation));
    }
    Ok((version, sec, slots, answers))
}

fn parse_header_scalars(
    in_lines: &mut StrictLines<'_>,
) -> Result<(u32, u32, u64, u32, [[u32; 3]; 5], u32), ParamsError> {
    let (version, sec, slots, answers) = try_res!(parse_header_part1(in_lines));
    let work = try_res!(read_work_matrix(in_lines, sec));
    let salt = match in_lines.one_in_range(b"salt", 0, 64) {
        Some(x) => x as u32,
        None => return Err(err_or(in_lines.error, ParamsError::SaltRangeViolation)),
    };
    if (salt % 8) != 0 || (salt != 0 && salt < 40) {
        in_lines.refuse(ParamsError::SaltRangeViolation);
        return Err(ParamsError::SaltRangeViolation);
    }
    if in_lines.one_in_range(b"listed", 0, 0).is_none() {
        return Err(err_or(in_lines.error, ParamsError::RangeViolation));
    }
    Ok((version, sec, slots, answers, work, salt))
}

struct ParsedGroups {
    link: GroupLine,
    folded: GroupLine,
    omega: GroupLine,
    own: GroupLine,
    once_folded: GroupLine,
    once_omega: GroupLine,
    once_own: GroupLine,
    once_ranges: GroupLine,
}

fn parse_batch_groups(
    in_lines: &mut StrictLines<'_>,
) -> Result<(GroupLine, GroupLine, GroupLine, GroupLine), ParamsError> {
    let link = try_res!(read_group_line(in_lines, b"group link", b"stages link"));
    let folded = try_res!(read_group_line(in_lines, b"group folded", b"stages folded"));
    let omega = try_res!(read_group_line(in_lines, b"group omega", b"stages omega"));
    let own = try_res!(read_group_line(in_lines, b"group own", b"stages own"));
    if (own.log_n != omega.log_n) | (own.log_ell != omega.log_ell) {
        in_lines.refuse(ParamsError::OwnCodeMismatch);
        return Err(ParamsError::OwnCodeMismatch);
    }
    if (folded.mask_log_n != omega.mask_log_n) | (folded.mask_log_ell != omega.mask_log_ell) {
        in_lines.refuse(ParamsError::OneMaskCodeMismatch);
        return Err(ParamsError::OneMaskCodeMismatch);
    }
    Ok((link, folded, omega, own))
}

fn parse_once_groups(
    in_lines: &mut StrictLines<'_>,
) -> Result<(GroupLine, GroupLine, GroupLine, GroupLine), ParamsError> {
    let once_folded = try_res!(read_group_line(
        in_lines,
        b"group once-folded",
        b"stages once-folded"
    ));
    let once_omega = try_res!(read_group_line(
        in_lines,
        b"group once-omega",
        b"stages once-omega"
    ));
    let once_own = try_res!(read_group_line(
        in_lines,
        b"group once-own",
        b"stages once-own"
    ));
    let once_ranges = try_res!(read_group_line(
        in_lines,
        b"group once-ranges",
        b"stages once-ranges"
    ));
    if (once_own.log_n != once_omega.log_n) | (once_own.log_ell != once_omega.log_ell) {
        in_lines.refuse(ParamsError::OwnCodeMismatch);
        return Err(ParamsError::OwnCodeMismatch);
    }
    if (once_folded.mask_log_n != once_omega.mask_log_n)
        | (once_folded.mask_log_ell != once_omega.mask_log_ell)
    {
        in_lines.refuse(ParamsError::OneMaskCodeMismatch);
        return Err(ParamsError::OneMaskCodeMismatch);
    }
    Ok((once_folded, once_omega, once_own, once_ranges))
}

fn parse_all_groups(in_lines: &mut StrictLines<'_>) -> Result<ParsedGroups, ParamsError> {
    let (link, folded, omega, own) = try_res!(parse_batch_groups(in_lines));
    let (once_folded, once_omega, once_own, once_ranges) = try_res!(parse_once_groups(in_lines));
    Ok(ParsedGroups {
        link,
        folded,
        omega,
        own,
        once_folded,
        once_omega,
        once_own,
        once_ranges,
    })
}

fn is_valid_table_numbers(t: &[u64]) -> bool {
    if t.len() != 6 {
        return false;
    }
    let bad_dims = (t[0] > 20) | (t[1] > 32) | (t[2] == 0) | (t[4] != 0);
    if bad_dims {
        return false;
    }
    let bad_rest = (t[2].saturating_add(t[3]) >= (1u64 << (t[1] as u32)))
        | (t[5] > 40)
        | (t[5] < t[0]);
    !bad_rest
}

/// Strictly parse the leading frame parameters of `policy.txt` (`blk::read_parameters`).
pub fn parse_parameters(policy_bytes: &[u8]) -> Result<Parameters, ParamsError> {
    let mut in_lines = StrictLines::new(policy_bytes);
    if !in_lines.is_ok() {
        return Err(err_or(in_lines.error, ParamsError::EmptyInput));
    }
    let (version, sec, slots, answers, work, salt) = try_res!(parse_header_scalars(&mut in_lines));
    let g = try_res!(parse_all_groups(&mut in_lines));
    let ranges_part = match in_lines.one_in_range(b"ranges-part", 1, 40) {
        Some(x) => x as u32,
        None => return Err(err_or(in_lines.error, ParamsError::RangeViolation)),
    };
    let t = match in_lines.numbers(b"table", 6) {
        Some(v) => v,
        None => return Err(err_or(in_lines.error, ParamsError::BadLineOrder)),
    };
    if !is_valid_table_numbers(&t) {
        in_lines.refuse(ParamsError::TableShapeInvalid);
        return Err(ParamsError::TableShapeInvalid);
    }
    let non_zk = if in_lines.peek_head(b"non_zk") {
        let nz = match in_lines.one_in_range(b"non_zk", 0, 1) {
            Some(x) => x,
            None => return Err(err_or(in_lines.error, ParamsError::RangeViolation)),
        };
        nz != 0
    } else {
        false
    };
    if !non_zk && salt < 40 {
        in_lines.refuse(ParamsError::SaltRangeViolation);
        return Err(ParamsError::SaltRangeViolation);
    }
    let rest_offset = in_lines.rest_offset();
    if !non_zk && rest_contains_mi_steer(policy_bytes, rest_offset) {
        return Err(ParamsError::MiSteerRequiresNonZk);
    }
    Ok(Parameters {
        version,
        sec,
        slots,
        answers,
        work,
        salt,
        link: g.link,
        folded: g.folded,
        omega: g.omega,
        own: g.own,
        once_folded: g.once_folded,
        once_omega: g.once_omega,
        once_own: g.once_own,
        once_ranges: g.once_ranges,
        ranges_part,
        table_rows_log: t[0] as u32,
        table_log_n: t[1] as u32,
        table_data: t[2],
        table_random: t[3],
        block_log: t[5] as u32,
        non_zk,
        rest_offset,
    })
}

// ---- Full Model Policy tail parser (`cp_verify.cpp::polScan`) ----

/// Parsed model, optional-flag, MI-extension, and call-list section of `policy.txt`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct ModelPolicy {
    pub fixed_words: [u32; MODEL_FIXED_LINES],
    // Key decoded model dimensions for convenience
    pub prof: u32,
    pub lt: u32,
    pub num_layers: u32,
    pub ll: u32,
    pub d: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub dh: u32,
    pub f: u32,
    pub fe: u32,
    pub num_experts: u32,
    pub vocab: u32,
    pub nmin: u32,
    pub tau: u32,
    pub toksrc: u32,
    /// Digit forms `[fQK, fV, fO, fG, fU, fD, fR]` (matching `cp_verify.cpp`).
    pub digit_forms: [u32; 7],
    // Optional lines
    pub lidb: u32,
    pub lidb_seen: bool,
    pub nmin_h: u32,
    pub nmin_h_seen: bool,
    pub eg: u32,
    pub eg_seen: bool,
    pub smax: u32,
    pub smax_seen: bool,
    pub rcl: bool,
    pub gcl: bool,
    pub residual_stream_limbs: u32,
    pub xl_seen: bool,
    // StarkLens / MI extension lines
    pub mi_layer_seen: bool,
    pub mi_layer: u32,
    pub mi_bank_seen: bool,
    pub mi_bank: u32,
    pub mi_jspace_seen: bool,
    pub mi_jspace: u32,
    pub mi_tap_seen: bool,
    pub mi_tap: u32,
    pub mi_steer_seen: bool,
    pub mi_steer: u32,
    // Optional public-table digests (MoE configs only)
    pub table_digests_present: bool,
    pub table_digests: [[u32; 8]; 4],
    // Call counts
    pub call_count: u32,
    pub call_a_count: u32,
    pub call_h_count: u32,
}

/// Flat `\n`-delimited table of the 97 fixed model-parameter line names (`prof`..`F`).
/// Plain fixed-size byte array: zero global borrow, zero 97-arm `match`, Aeneas-clean.
const MODEL_FIXED_NAMES_BYTES: [u8; 486] = *b"prof\nlt\nL\nll\nd\nH\nG\ndh\nf\nfe\nNE\nV\n\
eps1_lo\neps1_hi\neps2_lo\neps2_hi\ncs\ntheta0_lo\ntheta0_hi\n\
hq\nhv\nho\nhgD\nhuD\nhdD\nhr\nut\n\
la\nnmin\nD\ntau\nlmaf\nNAf\nlmad\nNAd\nlmar\nlmb\nlmq\nlmx\n\
wb_qk\nwb_v\nwb_o\nwb_g\nwb_u\nwb_gs\nwb_us\nwb_gr\nwb_ur\nwb_dn\nwb_dnr\nwb_r\n\
iota_0\niota_1\niota_2\niota_3\niota_4\niota_5\niota_6\niota_7\n\
seed_lo\nseed_hi\n\
lB\nS\nrx\nkFM\nkFD\nlmS\nNAs\nlmh\nlmo\nlmbA\niotaA_0\n\
MF\nKF\nepsF_lo\nepsF_hi\ntoksrc\nlmhf\nNHf\nlmhd\nlmhr\nlmbH\n\
wb_emb\nwb_head\niotaH_0\niotaH_1\niotaH_2\niotaH_3\niotaH_4\niotaH_5\n\
C\ntheta\ncap\ns\nsh\nsT\nF\n";

fn match_nth_nl_name(blob: &[u8], buf: &[u8], start: usize, end: usize, idx: usize) -> bool {
    let mut cur_idx: usize = 0;
    let mut pos: usize = 0;
    while cur_idx < idx && pos < blob.len() {
        if blob[pos] == b'\n' {
            cur_idx += 1;
        }
        pos += 1;
    }
    if cur_idx != idx || pos >= blob.len() {
        return false;
    }
    let name_start = pos;
    while pos < blob.len() && blob[pos] != b'\n' {
        pos += 1;
    }
    let name_len = pos - name_start;
    if end < start || (end - start) != name_len {
        return false;
    }
    let mut i: usize = 0;
    let mut eq = true;
    while i < name_len && eq {
        if buf[start + i] != blob[name_start + i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn matches_fixed_model_name(buf: &[u8], start: usize, end: usize, idx: usize) -> bool {
    match_nth_nl_name(&MODEL_FIXED_NAMES_BYTES, buf, start, end, idx)
}

/// Parse one strict `name value` line (mirroring `wordLineForm` in `vf_common.h`).
/// `line_end` points at `\n` (not included). Returns `(name_span, u32_value)`.
fn parse_word_line_form(
    buf: &[u8],
    line_start: usize,
    line_end: usize,
) -> Option<(ByteSpan, u32)> {
    let mut i = line_start;
    while i < line_end && is_printable_nonspace(buf[i]) {
        i += 1;
    }
    if i == line_start || i >= line_end || buf[i] != b' ' {
        return None;
    }
    let name_end = i;
    let val_start = i + 1;
    let v = try_opt!(parse_strict_u64(buf, val_start, line_end, 10));
    if v > (u32::MAX as u64) {
        return None;
    }
    Some((
        ByteSpan {
            start: line_start,
            end: name_end,
        },
        v as u32,
    ))
}

/// Validate `tauServed` (`cp_verify.cpp` / `vf_common.h` line 471):
/// multiple of 32 in `[32, 256]`, and `tau = 2^a` or `2^a + 2^b`.
pub fn is_valid_tau(tau: u32) -> bool {
    if tau < 32 || tau > 256 || (tau % 32) != 0 {
        return false;
    }
    let mut first: u32 = 32;
    while first * 2 <= tau {
        first *= 2;
    }
    let rem = tau - first;
    rem == 0 || (rem & (rem - 1)) == 0
}

pub fn is_valid_mi_bank(p: u32) -> bool {
    p >= 1 && p <= MI_MAX_BANK && (p & (p - 1)) == 0
}

pub fn is_valid_mi_jspace(j: u32) -> bool {
    j >= 1 && j <= MI_JSPACE_MAX_SLOTS
}

pub fn is_valid_mi_tap(s: u32) -> bool {
    s >= 1 && s <= MI_TAP_MAX_SLOTS
}

pub fn is_valid_mi_steer(w: u32) -> bool {
    w >= 1 && w <= MI_STEER_MAX_SLOTS
}

fn check_frame_limits_for_model(par: &Parameters) -> Result<(), ParamsError> {
    if (par.table_data >> 32) != 0 || (par.table_random >> 32) != 0 {
        return Err(ParamsError::TableShapeInvalid);
    }
    let mut k: usize = 0;
    let mut exceeded = false;
    while k < 5 && !exceeded {
        let mut s: usize = 0;
        while s < 3 && !exceeded {
            if par.work[k][s] > WORK_BITS_MOST {
                exceeded = true;
            }
            s += 1;
        }
        k += 1;
    }
    if exceeded {
        return Err(ParamsError::WorkExceedsCap);
    }
    if ceil_log2(par.slots) > LEAF_DEPTH_MOST {
        return Err(ParamsError::LeafDepthExceeded);
    }
    Ok(())
}

fn parse_fixed_model_words(
    buf: &[u8],
    start: usize,
) -> Result<([u32; MODEL_FIXED_LINES], usize), ParamsError> {
    let mut words: [u32; MODEL_FIXED_LINES] = [0u32; MODEL_FIXED_LINES];
    let mut pos = start;
    let mut idx: usize = 0;
    let mut err: Option<ParamsError> = None;
    while idx < MODEL_FIXED_LINES && err.is_none() {
        match find_byte(buf, pos, buf.len(), b'\n') {
            None => {
                err = Some(ParamsError::MissingLine);
            }
            Some(eol) => {
                if eol - pos > MAX_POLICY_LINE_BYTES {
                    err = Some(ParamsError::LineTooLong);
                } else if has_zero_byte(buf, pos, eol) {
                    err = Some(ParamsError::ZeroByte);
                } else {
                    match parse_word_line_form(buf, pos, eol) {
                        None => {
                            err = Some(ParamsError::ModelLineForm);
                        }
                        Some((name_span, val)) => {
                            if !matches_fixed_model_name(buf, name_span.start, name_span.end, idx) {
                                err = Some(ParamsError::ModelLineOrder);
                            } else {
                                words[idx] = val;
                                pos = eol + 1;
                            }
                        }
                    }
                }
            }
        }
        idx += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok((words, pos)),
    }
}

struct OptScanState {
    /// Monotonic optional-line stage (1=lidb, 2=nminH, 3=eg, 4=smax, 5=rcl, 6=gcl, 7=xl,
    /// 8=mi_layer/mi_bank, 9=mi_jspace, 10=mi_tap, 11=mi_steer, 12=table_digests,
    /// 13=call, 14=callA, 15=callH). Keeps Aeneas branching O(1) instead of 2^10.
    stage: u32,
    lidb: u32,
    lidb_seen: bool,
    nmin_h: u32,
    nmin_h_seen: bool,
    eg: u32,
    eg_seen: bool,
    smax: u32,
    smax_seen: bool,
    rcl: bool,
    gcl: bool,
    xl_seen: bool,
    mi_layer_seen: bool,
    mi_layer: u32,
    mi_bank_seen: bool,
    mi_bank: u32,
    mi_jspace_seen: bool,
    mi_jspace: u32,
    mi_tap_seen: bool,
    mi_tap: u32,
    mi_steer_seen: bool,
    mi_steer: u32,
    tbl_at: usize,
    tbl_prev: bool,
    table_digests: [[u32; 8]; 4],
    call_count: u32,
    call_a_count: u32,
    call_h_count: u32,
}

impl OptScanState {
    fn new() -> Self {
        OptScanState {
            stage: 0,
            lidb: LIDB_SEALED,
            lidb_seen: false,
            nmin_h: 0,
            nmin_h_seen: false,
            eg: 8,
            eg_seen: false,
            smax: 4095,
            smax_seen: false,
            rcl: false,
            gcl: false,
            xl_seen: false,
            mi_layer_seen: false,
            mi_layer: 0,
            mi_bank_seen: false,
            mi_bank: 0,
            mi_jspace_seen: false,
            mi_jspace: 0,
            mi_tap_seen: false,
            mi_tap: 0,
            mi_steer_seen: false,
            mi_steer: 0,
            tbl_at: 0,
            tbl_prev: false,
            table_digests: [[0u32; 8]; 4],
            call_count: 0,
            call_a_count: 0,
            call_h_count: 0,
        }
    }
}

fn expected_table_digest_name(tbl_at: usize, out: &mut [u8; 8]) -> usize {
    let group = tbl_at / 8;
    let idx = (tbl_at % 8) as u8;
    let prefix: &[u8] = if group == 0 {
        b"tsilu"
    } else if group == 1 {
        b"tsig"
    } else if group == 2 {
        b"trope"
    } else {
        b"texp"
    };
    let mut i: usize = 0;
    while i < prefix.len() {
        out[i] = prefix[i];
        i += 1;
    }
    out[prefix.len()] = b'0' + idx;
    prefix.len() + 1
}

fn process_call_line(
    st: &mut OptScanState,
    buf: &[u8],
    line_start: usize,
    line_end: usize,
) -> Result<(), ParamsError> {
    let mut tok_count: usize = 0;
    let mut first_span = ByteSpan { start: 0, end: 0 };
    let mut second_span = ByteSpan { start: 0, end: 0 };
    let mut pos = line_start;
    let mut keep_going = true;
    let mut err: Option<ParamsError> = None;
    while keep_going && err.is_none() {
        let sp = find_byte(buf, pos, line_end, b' ');
        let t_end = match sp {
            Some(p) => p,
            None => line_end,
        };
        if t_end == pos || tok_count >= MAX_CALL_TOKENS {
            err = Some(ParamsError::CallLineInvalid);
        } else {
            let mut j = pos;
            while j < t_end && err.is_none() {
                if !is_call_token_byte(buf[j]) {
                    err = Some(ParamsError::CallLineInvalid);
                }
                j += 1;
            }
            if err.is_none() {
                if tok_count == 0 {
                    first_span = ByteSpan {
                        start: pos,
                        end: t_end,
                    };
                } else if tok_count == 1 {
                    second_span = ByteSpan {
                        start: pos,
                        end: t_end,
                    };
                }
                tok_count += 1;
                match sp {
                    Some(p) => pos = p + 1,
                    None => keep_going = false,
                }
            }
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    if tok_count < 4 || (second_span.end - second_span.start) > 8 {
        return Err(ParamsError::CallLineInvalid);
    }
    let is_call = subslice_eq(buf, first_span.start, first_span.end, b"call");
    let is_call_a = subslice_eq(buf, first_span.start, first_span.end, b"callA");
    let is_call_h = subslice_eq(buf, first_span.start, first_span.end, b"callH");
    if is_call {
        if (st.stage > 13) | ((st.call_count as usize) >= MAX_CALL_LINES) {
            return Err(ParamsError::CallLineInvalid);
        }
        st.stage = 13;
        st.call_count += 1;
        Ok(())
    } else if is_call_a {
        if (st.stage > 14) | ((st.call_a_count as usize) >= MAX_CALL_LINES) {
            return Err(ParamsError::CallLineInvalid);
        }
        st.stage = 14;
        st.call_a_count += 1;
        Ok(())
    } else if is_call_h {
        if (st.call_h_count as usize) >= MAX_CALL_LINES {
            return Err(ParamsError::CallLineInvalid);
        }
        st.stage = 15;
        st.call_h_count += 1;
        Ok(())
    } else {
        Err(ParamsError::ModelUnknownKey)
    }
}

fn process_opt_core_part1(
    st: &mut OptScanState,
    buf: &[u8],
    name: ByteSpan,
    val: u32,
) -> Result<bool, ParamsError> {
    if subslice_eq(buf, name.start, name.end, b"lidb") {
        if st.stage >= 1 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if (val <= LIDB_SEALED) | (val > LIDB_MAX) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 1;
        st.lidb = val;
        st.lidb_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"nminH") {
        if (!st.lidb_seen) | (st.stage >= 2) {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if (val < 2) | (val > NMINH_MAX) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 2;
        st.nmin_h = val;
        st.nmin_h_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"eg") {
        if st.stage >= 3 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if (val < 4) | (val > 7) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 3;
        st.eg = val;
        st.eg_seen = true;
        return Ok(true);
    }
    Ok(false)
}

fn process_opt_core_part2(
    st: &mut OptScanState,
    buf: &[u8],
    name: ByteSpan,
    val: u32,
) -> Result<bool, ParamsError> {
    if subslice_eq(buf, name.start, name.end, b"smax") {
        if st.stage >= 4 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        let ok_smax = (val == 2047) | (val == 1023) | (val == 511) | (val == 255);
        if !ok_smax {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 4;
        st.smax = val;
        st.smax_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"rcl") {
        if (st.stage >= 5) | (val != 1) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 5;
        st.rcl = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"gcl") {
        if (st.stage >= 6) | (val != 1) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 6;
        st.gcl = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"xl") {
        if (st.stage >= 7) | (val != 5) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 7;
        st.xl_seen = true;
        return Ok(true);
    }
    Ok(false)
}

fn process_opt_mi_part1(
    st: &mut OptScanState,
    buf: &[u8],
    name: ByteSpan,
    val: u32,
) -> Result<bool, ParamsError> {
    if subslice_eq(buf, name.start, name.end, b"mi_layer") {
        if st.stage >= 8 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if val > MI_MAX_LAYER {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 8;
        st.mi_layer = val;
        st.mi_layer_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"mi_bank") {
        if st.stage >= 8 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if !is_valid_mi_bank(val) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 8;
        st.mi_bank = val;
        st.mi_bank_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"mi_jspace") {
        if st.stage >= 9 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if !is_valid_mi_jspace(val) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 9;
        st.mi_jspace = val;
        st.mi_jspace_seen = true;
        return Ok(true);
    }
    Ok(false)
}

fn process_opt_mi_part2(
    st: &mut OptScanState,
    buf: &[u8],
    name: ByteSpan,
    val: u32,
    non_zk: bool,
) -> Result<bool, ParamsError> {
    if subslice_eq(buf, name.start, name.end, b"mi_tap") {
        if st.stage >= 10 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if !is_valid_mi_tap(val) {
            return Err(ParamsError::ModelRangeViolation);
        }
        st.stage = 10;
        st.mi_tap = val;
        st.mi_tap_seen = true;
        return Ok(true);
    }
    if subslice_eq(buf, name.start, name.end, b"mi_steer") {
        if st.stage >= 11 {
            return Err(ParamsError::ModelDuplicateKey);
        }
        if !is_valid_mi_steer(val) {
            return Err(ParamsError::ModelRangeViolation);
        }
        if !non_zk {
            return Err(ParamsError::MiSteerRequiresNonZk);
        }
        st.stage = 11;
        st.mi_steer = val;
        st.mi_steer_seen = true;
        return Ok(true);
    }
    Ok(false)
}

fn process_opt_table_digest(
    st: &mut OptScanState,
    buf: &[u8],
    name: ByteSpan,
    val: u32,
    after_tbl: bool,
) -> Result<bool, ParamsError> {
    let is_tbl = subslice_starts_with(buf, name.start, name.end, b"tsilu")
        || subslice_starts_with(buf, name.start, name.end, b"tsig")
        || subslice_starts_with(buf, name.start, name.end, b"trope")
        || subslice_starts_with(buf, name.start, name.end, b"texp");
    if !is_tbl {
        return Ok(false);
    }
    if (st.tbl_at >= 32) | ((st.tbl_at > 0) & !after_tbl) | (st.stage > 12) {
        return Err(ParamsError::TableDigestInvalid);
    }
    let mut expected_buf: [u8; 8] = [0u8; 8];
    let expected_len = expected_table_digest_name(st.tbl_at, &mut expected_buf);
    if !subslice_eq(buf, name.start, name.end, &expected_buf[..expected_len]) {
        return Err(ParamsError::TableDigestInvalid);
    }
    st.stage = 12;
    st.table_digests[st.tbl_at / 8][st.tbl_at % 8] = val;
    st.tbl_at += 1;
    st.tbl_prev = true;
    Ok(true)
}

fn process_opt_tail_line(
    st: &mut OptScanState,
    buf: &[u8],
    line_start: usize,
    line_end: usize,
    non_zk: bool,
) -> Result<(), ParamsError> {
    let after_tbl = st.tbl_prev;
    st.tbl_prev = false;
    let is_call_prefix = subslice_starts_with(buf, line_start, line_end, b"call ")
        || subslice_starts_with(buf, line_start, line_end, b"callA ")
        || subslice_starts_with(buf, line_start, line_end, b"callH ");
    if is_call_prefix {
        return process_call_line(st, buf, line_start, line_end);
    }
    let (name, val) = match parse_word_line_form(buf, line_start, line_end) {
        Some(pair) => pair,
        None => return Err(ParamsError::CallLineInvalid),
    };
    let is_cert = subslice_eq(buf, name.start, name.end, b"clt")
        || subslice_eq(buf, name.start, name.end, b"clns")
        || subslice_eq(buf, name.start, name.end, b"cms");
    if is_cert {
        return Err(ParamsError::ModelUnknownKey);
    }
    if try_res!(process_opt_core_part1(st, buf, name, val)) {
        return Ok(());
    }
    if try_res!(process_opt_core_part2(st, buf, name, val)) {
        return Ok(());
    }
    if try_res!(process_opt_mi_part1(st, buf, name, val)) {
        return Ok(());
    }
    if try_res!(process_opt_mi_part2(st, buf, name, val, non_zk)) {
        return Ok(());
    }
    if try_res!(process_opt_table_digest(st, buf, name, val, after_tbl)) {
        return Ok(());
    }
    Err(ParamsError::ModelUnknownKey)
}

fn validate_model_forms_and_moe(
    words: &[u32; MODEL_FIXED_LINES],
    st: &OptScanState,
) -> Result<(), ParamsError> {
    let ll = words[3];
    let f = words[8];
    let fe = words[9];
    let num_experts = words[10];
    // Digit forms hq..hdD (indices 19..=24) must be <= 2; hr (index 25) must be 0 when NE == 0 else <= 2.
    let forms_bad = (words[19] > 2)
        | (words[20] > 2)
        | (words[21] > 2)
        | (words[22] > 2)
        | (words[23] > 2)
        | (words[24] > 2);
    if forms_bad {
        return Err(ParamsError::ModelRangeViolation);
    }
    let hr = words[25];
    if num_experts == 0 {
        if hr != 0 {
            return Err(ParamsError::ModelRangeViolation);
        }
    } else if hr > 2 {
        return Err(ParamsError::ModelRangeViolation);
    }
    // rcl 1 and gcl 1 require MoE (NE > 0) (cp_verify.cpp:563, 595).
    if (st.rcl | st.gcl) & (num_experts == 0) {
        return Err(ParamsError::ModelRangeViolation);
    }
    if num_experts > 0 {
        let fe_not_pow2 = (fe == 0) | ((fe & fe.saturating_sub(1)) != 0);
        let fe_bad = fe_not_pow2 | (fe.saturating_add(fe) != f) | ((ll == 1) & (fe == 1));
        if fe_bad {
            return Err(ParamsError::ModelRangeViolation);
        }
    }
    Ok(())
}

fn validate_model_policy_semantics(
    par: &Parameters,
    words: &[u32; MODEL_FIXED_LINES],
    st: &OptScanState,
) -> Result<(), ParamsError> {
    let prof_raw = words[0];
    let lt = words[1];
    let num_layers = words[2];
    let ll = words[3];
    let d = words[4];
    let num_heads = words[5];
    let num_kv_heads = words[6];
    let dh = words[7];
    let f = words[8];
    let num_experts = words[10];
    let nmin = words[28];
    let tau = words[30];
    let toksrc = words[76];
    let max_dim: u32 = 1u32 << 20;
    let bad_basic = ((prof_raw >> 4) != 1)
        | ((prof_raw & 15) != 4)
        | (toksrc != 1)
        | (lt < 4)
        | (lt > 16)
        | (ll < 1)
        | (ll > 6)
        | (d == 0)
        | (d > max_dim)
        | (f == 0)
        | (f > max_dim);
    if bad_basic {
        return Err(ParamsError::ModelRangeViolation);
    }
    let dh_not_pow2 = (dh < 2) | (dh > max_dim) | ((dh & dh.saturating_sub(1)) != 0);
    let num_heads_bad = (num_heads == 0) | (num_heads > max_dim);
    let num_kv_bad = (num_kv_heads == 0) | (num_kv_heads > max_dim);
    if num_heads_bad | num_kv_bad | dh_not_pow2 {
        return Err(ParamsError::ModelRangeViolation);
    }
    let head_prod = (num_heads as u64) * (dh as u64);
    let bad_heads = (head_prod != (d as u64))
        | ((num_heads as u64).saturating_add(num_kv_heads as u64) > 64);
    if bad_heads {
        return Err(ParamsError::ModelRangeViolation);
    }
    // groupsBaseHeld (cp_verify.cpp:483): 2 + 2 * NGr <= 59 <=> NGr <= 28.
    let ngr = num_layers >> ll;
    let bad_layers = (num_layers == 0)
        | ((num_layers as usize) > MAX_KL_LAYERS)
        | ((num_layers % (1u32 << ll)) != 0)
        | (ngr > 28);
    if bad_layers {
        return Err(ParamsError::ModelRangeViolation);
    }
    let bad_opt = (st.nmin_h_seen & (st.nmin_h <= nmin))
        | (st.mi_layer_seen & (st.mi_layer >= num_layers))
        | (!is_valid_tau(tau))
        | (tau < par.sec);
    if bad_opt {
        return Err(ParamsError::ModelRangeViolation);
    }
    let bad_tbl = ((st.tbl_at != 0) & (st.tbl_at != 32)) | ((st.tbl_at > 0) & (num_experts == 0));
    if bad_tbl {
        return Err(ParamsError::TableDigestInvalid);
    }
    validate_model_forms_and_moe(words, st)
}

/// Parse the complete tail (`prof`..`F`, optional flags, StarkLens MI extensions, call lines)
/// of `policy.txt`, enforcing exact C++ `polScan` + `polLayout` validation.
pub fn parse_model_policy(
    policy_bytes: &[u8],
    par: &Parameters,
) -> Result<ModelPolicy, ParamsError> {
    try_res!(check_frame_limits_for_model(par));
    if par.rest_offset > policy_bytes.len() {
        return Err(ParamsError::MissingLine);
    }
    let (words, mut pos) = try_res!(parse_fixed_model_words(policy_bytes, par.rest_offset));
    let mut st = OptScanState::new();
    let mut err: Option<ParamsError> = None;
    while pos < policy_bytes.len() && err.is_none() {
        match find_byte(policy_bytes, pos, policy_bytes.len(), b'\n') {
            None => {
                // Every line in policy.txt must terminate with '\n'
                err = Some(ParamsError::CallLineInvalid);
            }
            Some(eol) => {
                if eol - pos > MAX_POLICY_LINE_BYTES {
                    err = Some(ParamsError::LineTooLong);
                } else if has_zero_byte(policy_bytes, pos, eol) {
                    err = Some(ParamsError::ZeroByte);
                } else {
                    match process_opt_tail_line(&mut st, policy_bytes, pos, eol, par.non_zk) {
                        Ok(()) => {
                            pos = eol + 1;
                        }
                        Err(e) => {
                            err = Some(e);
                        }
                    }
                }
            }
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    try_res!(validate_model_policy_semantics(par, &words, &st));
    Ok(ModelPolicy {
        fixed_words: words,
        prof: words[0] & 15,
        lt: words[1],
        num_layers: words[2],
        ll: words[3],
        d: words[4],
        num_heads: words[5],
        num_kv_heads: words[6],
        dh: words[7],
        f: words[8],
        fe: words[9],
        num_experts: words[10],
        vocab: words[11],
        nmin: words[28],
        tau: words[30],
        toksrc: words[76],
        digit_forms: [
            words[19], // hq (fQK)
            words[20], // hv (fV)
            words[21], // ho (fO)
            words[22], // hgD (fG)
            words[23], // huD (fU)
            words[24], // hdD (fD)
            words[25], // hr (fR)
        ],
        lidb: st.lidb,
        lidb_seen: st.lidb_seen,
        nmin_h: st.nmin_h,
        nmin_h_seen: st.nmin_h_seen,
        eg: st.eg,
        eg_seen: st.eg_seen,
        smax: st.smax,
        smax_seen: st.smax_seen,
        rcl: st.rcl,
        gcl: st.gcl,
        residual_stream_limbs: if st.xl_seen { 5 } else { 4 },
        xl_seen: st.xl_seen,
        mi_layer_seen: st.mi_layer_seen,
        mi_layer: st.mi_layer,
        mi_bank_seen: st.mi_bank_seen,
        mi_bank: st.mi_bank,
        mi_jspace_seen: st.mi_jspace_seen,
        mi_jspace: st.mi_jspace,
        mi_tap_seen: st.mi_tap_seen,
        mi_tap: st.mi_tap,
        mi_steer_seen: st.mi_steer_seen,
        mi_steer: st.mi_steer,
        table_digests_present: st.tbl_at == 32,
        table_digests: st.table_digests,
        call_count: st.call_count,
        call_a_count: st.call_a_count,
        call_h_count: st.call_h_count,
    })
}

// ---- KL.bin binary scales parser (`cp_verify.cpp` lines 1433-1483) ----

pub const KL_WORDS_PER_LAYER: usize = 13;

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct KlLayerRecord {
    pub kq: u32,
    pub kk: u32,
    pub kv: u32,
    pub ko: u32,
    pub kg: u32,
    pub ku: u32,
    pub kd: u32,
    pub m1: u32,
    pub k1: u32,
    pub m2: u32,
    pub k2: u32,
    pub sh: u32,
    pub rp: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct KlMoeRecord {
    pub kr: u32,
    pub kg_r: u32,
    pub ku_r: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct KlScales {
    pub layers: Vec<KlLayerRecord>,
    pub moe: Vec<KlMoeRecord>,
    pub h_kv: Digest,
}

fn shift_in_range(k: u32, form: u32) -> bool {
    let hi: u32 = if form == 0 {
        16
    } else if form == 1 {
        24
    } else if form == 2 {
        32
    } else {
        return false;
    };
    k >= 1 && k <= hi
}

fn validate_kl_layer(rec: &KlLayerRecord, forms: &[u32; 7]) -> Result<(), ParamsError> {
    let shifts_ok = shift_in_range(rec.kg, forms[3])
        & shift_in_range(rec.ku, forms[4])
        & shift_in_range(rec.kd, forms[5])
        & shift_in_range(rec.kq, forms[0])
        & shift_in_range(rec.kk, forms[0])
        & shift_in_range(rec.kv, forms[1])
        & shift_in_range(rec.ko, forms[2]);
    if !shifts_ok {
        return Err(ParamsError::KlShiftRange);
    }
    if (rec.kq != rec.kk) & ((rec.kq < 16) | (rec.kk < 16)) {
        return Err(ParamsError::KlKqKkMismatch);
    }
    let n1_bad = (rec.m1 < 24)
        | (rec.m1 > 47)
        | (rec.k1 < 17)
        | (rec.k1 > 32)
        | (rec.k1.saturating_add(14) < rec.m1);
    let n2_bad = (rec.m2 < 24)
        | (rec.m2 > 47)
        | (rec.k2 < 17)
        | (rec.k2 > 32)
        | (rec.k2.saturating_add(14) < rec.m2);
    if n1_bad | n2_bad {
        return Err(ParamsError::KlNormRange);
    }
    if rec.rp > 1 {
        return Err(ParamsError::KlRopeFlag);
    }
    Ok(())
}

/// Strictly parse and validate `KL.bin` against the model's layer count, MoE flag, and digit forms.
pub fn parse_kl_scales(
    kl_bytes: &[u8],
    num_layers: u32,
    has_moe: bool,
    digit_forms: &[u32; 7],
) -> Result<KlScales, ParamsError> {
    if num_layers == 0 || (num_layers as usize) > MAX_KL_LAYERS {
        return Err(ParamsError::KlLengthInvalid);
    }
    if (kl_bytes.len() % 4) != 0 {
        return Err(ParamsError::KlLengthInvalid);
    }
    let n_moe = if has_moe { (num_layers as usize) / 2 } else { 0 };
    let expected_words = KL_WORDS_PER_LAYER * (num_layers as usize) + 3 * n_moe;
    if expected_words < 8 || kl_bytes.len() != 4 * expected_words {
        return Err(ParamsError::KlLengthInvalid);
    }
    let mut r = SliceReader::new(kl_bytes);
    let mut raw_words: Vec<u32> = Vec::new();
    let mut wi: usize = 0;
    let mut read_ok = true;
    while wi < expected_words && read_ok {
        match r.read_u32_le() {
            Some(w) => raw_words.push(w),
            None => read_ok = false,
        }
        wi += 1;
    }
    if !read_ok || !r.at_end() {
        return Err(ParamsError::KlLengthInvalid);
    }
    let mut layers: Vec<KlLayerRecord> = Vec::new();
    let mut l: usize = 0;
    let mut err: Option<ParamsError> = None;
    while l < (num_layers as usize) && err.is_none() {
        let base = KL_WORDS_PER_LAYER * l;
        let rec = KlLayerRecord {
            kq: raw_words[base],
            kk: raw_words[base + 1],
            kv: raw_words[base + 2],
            ko: raw_words[base + 3],
            kg: raw_words[base + 4],
            ku: raw_words[base + 5],
            kd: raw_words[base + 6],
            m1: raw_words[base + 7],
            k1: raw_words[base + 8],
            m2: raw_words[base + 9],
            k2: raw_words[base + 10],
            sh: raw_words[base + 11],
            rp: raw_words[base + 12],
        };
        match validate_kl_layer(&rec, digit_forms) {
            Ok(()) => layers.push(rec),
            Err(e) => err = Some(e),
        }
        l += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let mut moe: Vec<KlMoeRecord> = Vec::new();
    let moe_base = KL_WORDS_PER_LAYER * (num_layers as usize);
    let mut m: usize = 0;
    while m < n_moe && err.is_none() {
        let base = moe_base + 3 * m;
        let mr = KlMoeRecord {
            kr: raw_words[base],
            kg_r: raw_words[base + 1],
            ku_r: raw_words[base + 2],
        };
        if !shift_in_range(mr.kr, digit_forms[6])
            || !shift_in_range(mr.kg_r, digit_forms[3])
            || !shift_in_range(mr.ku_r, digit_forms[4])
        {
            err = Some(ParamsError::KlShiftRange);
        } else {
            moe.push(mr);
        }
        m += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let h_kv = match earlier_tree_hash(&raw_words) {
        Some(d) => d,
        None => return Err(ParamsError::HashFailed),
    };
    Ok(KlScales { layers, moe, h_kv })
}

// ---- layout.txt parser (`blocks/frame/req_frame.h::layout_read`) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LayoutGroup {
    pub link: u32,
    pub moment: u32,
    pub group: u32,
    pub cls: u8,
    pub rows: u64,
    pub life: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LaidBlock {
    pub first_i: u64,
    pub bits_i: u32,
    pub first_c: u64,
    pub bits_c: u32,
    pub i_is_low: bool,
    pub first_row: u64,
    pub first_place: u64,
    pub row_bits: u32,
    pub place_bits: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LayoutBlock {
    pub link: u32,
    pub moment: u32,
    pub group: u32,
    pub array: u32,
    pub at: LaidBlock,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct LayoutLines {
    pub groups: Vec<LayoutGroup>,
    pub blocks: Vec<LayoutBlock>,
}

fn is_layout_ws(b: u8) -> bool {
    b == b' ' || b == b'\t' || b == b'\r'
}

fn tokenize_layout_line(
    buf: &[u8],
    start: usize,
    end: usize,
    out: &mut [ByteSpan; 16],
) -> Option<usize> {
    let mut count: usize = 0;
    let mut i = start;
    let mut valid = true;
    while i < end && valid {
        while i < end && is_layout_ws(buf[i]) {
            i += 1;
        }
        if i < end {
            let t_start = i;
            while i < end && !is_layout_ws(buf[i]) {
                i += 1;
            }
            if count >= 16 {
                valid = false;
            } else {
                out[count] = ByteSpan {
                    start: t_start,
                    end: i,
                };
                count += 1;
            }
        }
    }
    if valid {
        Some(count)
    } else {
        None
    }
}

fn parse_layout_group_tokens(
    buf: &[u8],
    toks: &[ByteSpan; 16],
) -> Result<LayoutGroup, ParamsError> {
    let link = match parse_layout_u64(buf, toks[0].start, toks[0].end) {
        Some(v) => v,
        None => return Err(ParamsError::LayoutSyntaxError),
    };
    let moment = match parse_layout_u64(buf, toks[1].start, toks[1].end) {
        Some(v) => v,
        None => return Err(ParamsError::LayoutSyntaxError),
    };
    let group = match parse_layout_u64(buf, toks[2].start, toks[2].end) {
        Some(v) => v,
        None => return Err(ParamsError::LayoutSyntaxError),
    };
    if toks[3].end - toks[3].start != 1 {
        return Err(ParamsError::LayoutSyntaxError);
    }
    let cls = buf[toks[3].start];
    let rows = match parse_layout_u64(buf, toks[4].start, toks[4].end) {
        Some(v) => v,
        None => return Err(ParamsError::LayoutSyntaxError),
    };
    let life = match parse_layout_u64(buf, toks[5].start, toks[5].end) {
        Some(v) => v,
        None => return Err(ParamsError::LayoutSyntaxError),
    };
    let bad_ids = (link == 0)
        | (moment == 0)
        | (group == 0)
        | ((link >> 20) != 0)
        | ((moment >> 20) != 0)
        | ((group >> 20) != 0);
    if bad_ids {
        return Err(ParamsError::LayoutRangeError);
    }
    let bad_cls = (cls != b'N') & (cls != b'B') & (cls != b'W');
    let bad_body = bad_cls
        | (rows == 0)
        | ((rows >> 32) != 0)
        | ((life >> 20) != 0)
        | ((life != 0) != (cls == b'B'));
    if bad_body {
        return Err(ParamsError::LayoutRangeError);
    }
    Ok(LayoutGroup {
        link: (link - 1) as u32,
        moment: (moment - 1) as u32,
        group: (group - 1) as u32,
        cls,
        rows,
        life: life as u32,
    })
}

fn parse_layout_block_nums(buf: &[u8], toks: &[ByteSpan; 16]) -> Result<[u64; 13], ParamsError> {
    let mut n: [u64; 13] = [0u64; 13];
    let mut k: usize = 0;
    let mut ok_flag = true;
    while k < 14 && ok_flag {
        if k != 8 {
            let dst = if k < 8 { k } else { k - 1 };
            match parse_layout_u64(buf, toks[k].start, toks[k].end) {
                Some(v) => n[dst] = v,
                None => ok_flag = false,
            }
        }
        k += 1;
    }
    if ok_flag {
        Ok(n)
    } else {
        Err(ParamsError::LayoutSyntaxError)
    }
}

fn parse_layout_block_tokens(
    buf: &[u8],
    toks: &[ByteSpan; 16],
) -> Result<LayoutBlock, ParamsError> {
    if toks[8].end - toks[8].start != 1 {
        return Err(ParamsError::LayoutSyntaxError);
    }
    let c = buf[toks[8].start];
    let n = try_res!(parse_layout_block_nums(buf, toks));
    // n = [link, moment, group, array, R, a, K, e, row, place, br, bj, sj]
    let bad_ids = (n[0] == 0)
        | (n[1] == 0)
        | (n[2] == 0)
        | ((n[0] >> 20) != 0)
        | ((n[1] >> 20) != 0)
        | ((n[2] >> 20) != 0)
        | ((n[3] >> 20) != 0);
    if bad_ids {
        return Err(ParamsError::LayoutRangeError);
    }
    let bad_body = ((c != b'r') & (c != b'c'))
        | (n[12] != 0)
        | (n[5] >= 48)
        | (n[7] >= 48)
        | (n[10] >= 48)
        | (n[11] >= 48);
    if bad_body {
        return Err(ParamsError::LayoutRangeError);
    }
    Ok(LayoutBlock {
        link: (n[0] - 1) as u32,
        moment: (n[1] - 1) as u32,
        group: (n[2] - 1) as u32,
        array: n[3] as u32,
        at: LaidBlock {
            first_i: n[4],
            bits_i: n[5] as u32,
            first_c: n[6],
            bits_c: n[7] as u32,
            i_is_low: c == b'r',
            first_row: n[8],
            first_place: n[9],
            row_bits: n[10] as u32,
            place_bits: n[11] as u32,
        },
    })
}

/// Strictly parse `layout.txt` (matching `blk::layout_read` with bounded allocations).
pub fn parse_layout(layout_bytes: &[u8]) -> Result<LayoutLines, ParamsError> {
    if layout_bytes.len() > MAX_LAYOUT_BYTES {
        return Err(ParamsError::LayoutTooLarge);
    }
    let mut groups: Vec<LayoutGroup> = Vec::new();
    let mut blocks: Vec<LayoutBlock> = Vec::new();
    let mut pos: usize = 0;
    let mut err: Option<ParamsError> = None;
    let mut toks: [ByteSpan; 16] = [ByteSpan { start: 0, end: 0 }; 16];
    while pos < layout_bytes.len() && err.is_none() {
        let eol = find_byte(layout_bytes, pos, layout_bytes.len(), b'\n');
        let end = match eol {
            Some(e) => e,
            None => layout_bytes.len(),
        };
        if has_zero_byte(layout_bytes, pos, end) {
            err = Some(ParamsError::ZeroByte);
        } else if end > pos && layout_bytes[pos] == b'#' {
            // Comment line skipped
        } else {
            match tokenize_layout_line(layout_bytes, pos, end, &mut toks) {
                None => err = Some(ParamsError::LayoutSyntaxError),
                Some(0) => {
                    // Blank/whitespace-only line skipped
                }
                Some(6) => {
                    if groups.len() >= MAX_LAYOUT_GROUPS {
                        err = Some(ParamsError::LayoutTooLarge);
                    } else {
                        match parse_layout_group_tokens(layout_bytes, &toks) {
                            Ok(g) => groups.push(g),
                            Err(e) => err = Some(e),
                        }
                    }
                }
                Some(14) => {
                    if blocks.len() >= MAX_LAYOUT_BLOCKS {
                        err = Some(ParamsError::LayoutTooLarge);
                    } else {
                        match parse_layout_block_tokens(layout_bytes, &toks) {
                            Ok(b) => blocks.push(b),
                            Err(e) => err = Some(e),
                        }
                    }
                }
                Some(_) => {
                    err = Some(ParamsError::LayoutSyntaxError);
                }
            }
        }
        match eol {
            Some(e) => pos = e + 1,
            None => pos = layout_bytes.len(),
        }
    }
    match err {
        Some(e) => Err(e),
        None => Ok(LayoutLines { groups, blocks }),
    }
}

// ---- Canonical Policy & Configuration Digests (`blocks/frame/heads.h`) ----

/// Digest of `policy.txt` alone: `H(Domain::Parameters, 0; policy_bytes)`.
pub fn parameter_file_digest(policy_bytes: &[u8]) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Parameters, 0));
    let mut h = try_opt!(Hasher::new(tag, 0));
    if !h.push_bytes(policy_bytes) {
        return None;
    }
    h.finish()
}

fn push_len_and_bytes(h: &mut Hasher, data: &[u8]) -> bool {
    if !h.push_u64(data.len() as u64) {
        return false;
    }
    h.push_bytes(data)
}

/// Canonical `h_par` / `configuration` digest for `(policy.txt, layout.txt, KL.bin)`
/// matching `cp_verify.cpp::hParOf` (`{polB, layoutB, KL_bytes}`):
/// `H(Domain::Parameters, 2; u64(3), len(pol)||pol, len(lay)||lay, len(kl)||kl)`.
pub fn configuration_digest(
    policy_bytes: &[u8],
    layout_bytes: &[u8],
    kl_bytes: &[u8],
) -> Option<Digest> {
    let tag = try_opt!(Tag::plain(Domain::Parameters, 0));
    let mut h = try_opt!(Hasher::new(tag, 2));
    if !h.push_u64(3) {
        return None;
    }
    if !push_len_and_bytes(&mut h, policy_bytes) {
        return None;
    }
    if !push_len_and_bytes(&mut h, layout_bytes) {
        return None;
    }
    if !push_len_and_bytes(&mut h, kl_bytes) {
        return None;
    }
    h.finish()
}

// ---- Setting & Configured (derived shapes, zero-salt & zero-tail in non_zk) ----

/// Protocol setting derived from `Parameters` (mirrors `blk::Setting` for Goldilocks plain RS).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Setting {
    pub degree: u32,
    pub f_bytes: u32,
    pub e_bytes: u32,
    pub digest_bytes: u32,
    pub salt_bytes: u64,
    pub nonce_bytes: u32,
    pub hash_block_bytes: u32,
    pub label_bytes: u32,
    pub chain_extra_bytes: u32,
    pub chain_free_words: u32,
    pub target: u32,
    pub samples: u32,
    pub work: [[u32; 3]; 5],
    pub non_zk: bool,
}

impl Setting {
    pub fn from_parameters(p: &Parameters) -> Self {
        Setting {
            degree: 3,
            f_bytes: 8,
            e_bytes: 24,
            digest_bytes: 32,
            salt_bytes: p.salt as u64,
            nonce_bytes: 8,
            hash_block_bytes: 128,
            label_bytes: 16,
            chain_extra_bytes: 32,
            chain_free_words: 4,
            target: p.sec,
            samples: p.answers,
            work: p.work,
            non_zk: p.non_zk,
        }
    }

    /// RS random tail length `r` needed to hide `t` opened positions (`0` in `non_zk` mode).
    #[inline(always)]
    pub fn tail_for(&self, t: u64) -> u64 {
        if self.non_zk {
            0
        } else {
            t
        }
    }

    /// True iff any round kind/scope has nonzero proof-of-work bits.
    pub fn any_work(&self) -> bool {
        let mut k: usize = 0;
        let mut any = false;
        while k < 5 {
            let mut s: usize = 0;
            while s < 3 {
                if self.work[k][s] > 0 {
                    any = true;
                }
                s += 1;
            }
            k += 1;
        }
        any
    }
}

/// Public shape of the committed weight table (mirrors `blk::IndexShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TableShape {
    pub code: Code,
    pub v: u32,
    pub answers: u32,
    pub salt_bytes: u64,
    pub non_zk: bool,
}

impl TableShape {
    pub fn from_parameters(p: &Parameters) -> Result<Self, ParamsError> {
        let shape = TableShape {
            code: Code {
                log_n: p.table_log_n,
                ell: p.table_data,
                r: p.table_random,
            },
            v: p.table_rows_log,
            answers: p.answers,
            salt_bytes: p.salt as u64,
            non_zk: p.non_zk,
        };
        try_res!(shape.validate());
        Ok(shape)
    }

    #[inline(always)]
    pub fn rows(&self) -> u64 {
        if self.v < 64 {
            1u64 << self.v
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn pads(&self) -> u64 {
        3u64.wrapping_mul(self.answers as u64)
    }

    #[inline(always)]
    pub fn plain(&self) -> u64 {
        self.code.ell.saturating_sub(self.pads())
    }

    #[inline(always)]
    pub fn cube_bits(&self) -> u32 {
        self.code.log_ell()
    }

    /// Explicit structural equality avoiding `PartialEq::ne` in Aeneas.
    pub fn eq_shape(&self, other: &TableShape) -> bool {
        (self.code.log_n == other.code.log_n)
            & (self.code.ell == other.code.ell)
            & (self.code.r == other.code.r)
            & (self.v == other.v)
            & (self.answers == other.answers)
            & (self.salt_bytes == other.salt_bytes)
            & (self.non_zk == other.non_zk)
    }

    /// Exact counterpart of `blk::index_fault`.
    pub fn validate(&self) -> Result<(), ParamsError> {
        if !self.code.is_valid() {
            return Err(ParamsError::TableShapeInvalid);
        }
        if self.v > 40 {
            return Err(ParamsError::TableShapeInvalid);
        }
        if self.pads() >= self.code.ell {
            return Err(ParamsError::TableShapeInvalid);
        }
        if !salt_length_valid(self.salt_bytes, self.non_zk) {
            return Err(ParamsError::SaltRangeViolation);
        }
        if self.answers < 1 {
            return Err(ParamsError::TableShapeInvalid);
        }
        Ok(())
    }
}

/// Validated configuration derived purely from `(policy.txt, layout.txt, KL.bin)`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(PartialEq, Eq, Debug))]
pub struct Configured {
    pub parameters: Parameters,
    pub model: ModelPolicy,
    pub setting: Setting,
    pub table: TableShape,
    pub key_binding: LinBindingShape,
    pub request_binding: LinBindingShape,
    pub configuration_digest: Digest,
    pub h_kv: Digest,
    pub has_layout: bool,
    pub layout_groups: u32,
    pub layout_blocks: u32,
    pub two_codes_split: bool,
}

impl Configured {
    /// Parse and validate all three configuration files and compute canonical `h_par` / `configuration_digest`.
    /// When `layout_bytes` is empty, `has_layout = false` (matches `cp_verify`'s optional layout check).
    pub fn from_files(
        policy_bytes: &[u8],
        layout_bytes: &[u8],
        kl_bytes: &[u8],
    ) -> Result<Self, ParamsError> {
        let parameters = try_res!(parse_parameters(policy_bytes));
        let model = try_res!(parse_model_policy(policy_bytes, &parameters));
        let kl = try_res!(parse_kl_scales(
            kl_bytes,
            model.num_layers,
            model.num_experts > 0,
            &model.digit_forms,
        ));
        let has_layout = layout_bytes.len() > 0;
        let (layout_groups, layout_blocks) = if has_layout {
            let lay = try_res!(parse_layout(layout_bytes));
            (lay.groups.len() as u32, lay.blocks.len() as u32)
        } else {
            (0u32, 0u32)
        };
        let setting = Setting::from_parameters(&parameters);
        let table = try_res!(TableShape::from_parameters(&parameters));
        let key_binding = LinBindingShape {
            log_leaves: 0,
            salt_bytes: setting.salt_bytes,
            non_zk: setting.non_zk,
        };
        let request_binding = LinBindingShape {
            log_leaves: ceil_log2(parameters.slots),
            salt_bytes: setting.salt_bytes,
            non_zk: setting.non_zk,
        };
        if !key_binding.valid() || !request_binding.valid() {
            return Err(ParamsError::InvalidConfiguration);
        }
        let cfg_digest = match configuration_digest(policy_bytes, layout_bytes, kl_bytes) {
            Some(d) => d,
            None => return Err(ParamsError::HashFailed),
        };
        let batch_split = parameters.folded.log_n != parameters.omega.log_n
            || parameters.folded.log_ell != parameters.omega.log_ell;
        let once_split = parameters.once_folded.log_n != parameters.once_omega.log_n
            || parameters.once_folded.log_ell != parameters.once_omega.log_ell;
        Ok(Configured {
            parameters,
            model,
            setting,
            table,
            key_binding,
            request_binding,
            configuration_digest: cfg_digest,
            h_kv: kl.h_kv,
            has_layout,
            layout_groups,
            layout_blocks,
            two_codes_split: batch_split && once_split,
        })
    }

    /// `h_par=...` hex representation (word-by-word `%08x`, matching `cp_verify -plan id`).
    pub fn h_par_hex(&self) -> [u8; 64] {
        h_par_hex_words(self.configuration_digest)
    }

    /// `configuration=...` hex representation (byte-by-byte `%02x`, matching `cp_verify -plan request`).
    pub fn configuration_hex(&self) -> [u8; 64] {
        digest_hex_bytes(self.configuration_digest)
    }
}
