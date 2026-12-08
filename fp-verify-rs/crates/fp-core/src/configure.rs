//! Frame configuration, canonical `Binder` first-query serialization, and exact code/stage/plan
//! derivation for `key.bin`, `leaf/<k>.bin`, and `.proof` files.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/chain/public.h` (`Binder`, `public_bytes`)
//! - `FlashProve/blocks/frame/{derive,lin_frame,link_frame,wf_units,wf_frame,req_frame,files,key_fixed,configure}.h`
//! - `FlashProve/blocks/iop/{context,iopp,foldeq,lin,link,wf,req,req_rows,laid,member}.h`
//!
//! Pure-safe `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::{FirstQuery, PublicWriter, SERVED_VERSION};
use crate::code::{mask_fits, Code, CODE_MOST_LOG_N};
use crate::field::{ceil_log2, GoldilocksF, E_DEGREE, F_BYTES};
use crate::hash::{Digest, Domain, Hasher, Tag};
use crate::iop::iopp::{free_mask_entries, send_cube, send_pad, OraclePart, OracleShape};
use crate::key_stage::{
    IndexKey, LABEL_FIRST_CHAIN, LABEL_ONE_TIME_CHAIN, LABEL_PROOF_SECOND_CHAIN,
    LABEL_PROOF_SHARED_CHAIN, LINK_LABEL, LIN_LABEL_SECOND, LIN_LABEL_SHARED,
};
use crate::numbers::{
    analysis_group, analysis_table, group_holds, plan_bat, plan_fold, plan_iopp, plan_lin_first,
    plan_lin_shared, plan_link, plan_loc, plan_lookup_wf, plan_member_rows, plan_record, plan_seal,
    plan_send, plan_split, positions_from_below, pow2_at_least, sat_mul_u64, scope_positions,
    size_group,
    size_recorded_table, solve_group_once, solve_stages, stage_cube_bits, table_admitted, Bound,
    CodeSize, GroupLoad, GroupSize, LinPlanSpec, Plan, Planned, Real, RoundName, SampleSize, Stage,
    TableDistances, TableSize, TestSizes, TreeSize,
};
use crate::params::{
    GroupLine, LaidBlock, LayoutLines, Parameters, Setting, TableShape,
};
use crate::plan::Scope;
use crate::tree::{LinBindingShape, OracleTreeShape};

pub const NONE_ID: u32 = u32::MAX;
pub const WF_BYTE_BITS: u32 = 8;
pub const WF_WEIGHT_BITS: u32 = 13;
pub const WF_SECOND_DIGIT: u64 = 1u64 << WF_BYTE_BITS;
pub const WF_MOST_PARTS: u64 = 256;
pub const REQ_MOST_ROWS: usize = 1usize << 20;

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ConfigureError {
    InvalidTable,
    DeriveFailed,
    LinFailed,
    LinkFailed,
    WfFailed,
    ReqFrameFailed,
    ReqFault,
    ReqLayoutFault,
    PlanDoesNotHold,
    KeyFault,
    InvalidUnits,
}

// ---- Fixed-capacity Copy ASCII array name (no String allocations) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ArrayName {
    pub buf: [u8; 8],
    pub len: u8,
}

impl ArrayName {
    pub fn from_bytes(b: &[u8]) -> Self {
        let mut buf: [u8; 8] = [0u8; 8];
        let n = if b.len() <= 8 { b.len() } else { 8 };
        let mut i: usize = 0;
        while i < n {
            buf[i] = b[i];
            i += 1;
        }
        ArrayName { buf, len: n as u8 }
    }

    /// Format prefix byte (`b'M'` or `b'U'`) followed by decimal index (`0..9999`).
    pub fn prefixed_num(prefix: u8, num: usize) -> Self {
        let mut buf: [u8; 8] = [0u8; 8];
        buf[0] = prefix;
        if num == 0 {
            buf[1] = b'0';
            return ArrayName { buf, len: 2 };
        }
        let mut digits: [u8; 7] = [0u8; 7];
        let mut cnt: usize = 0;
        let mut v = num;
        while v > 0 && cnt < 7 {
            digits[cnt] = b'0' + ((v % 10) as u8);
            v /= 10;
            cnt += 1;
        }
        let mut i: usize = 0;
        while i < cnt {
            buf[1 + i] = digits[cnt - 1 - i];
            i += 1;
        }
        ArrayName {
            buf,
            len: (1 + cnt) as u8,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        let n = if self.len <= 8 { self.len as usize } else { 8 };
        &self.buf[..n]
    }

    pub fn eq_name(&self, other: &ArrayName) -> bool {
        if self.len != other.len {
            return false;
        }
        let n = self.len as usize;
        let mut i: usize = 0;
        let mut eq = true;
        while i < n && eq {
            if self.buf[i] != other.buf[i] {
                eq = false;
            }
            i += 1;
        }
        eq
    }
}

// ---- Core Protocol Shapes ----

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Codes {
    pub base: Vec<Code>,
    pub mask: Vec<Code>,
}

impl Codes {
    pub fn empty() -> Self {
        Codes {
            base: Vec::new(),
            mask: Vec::new(),
        }
    }

    pub fn place_base(&mut self, c: Code) -> u32 {
        let mut i: usize = 0;
        let mut found: Option<u32> = None;
        while i < self.base.len() && found.is_none() {
            if self.base[i].log_n == c.log_n
                && self.base[i].ell == c.ell
                && self.base[i].r == c.r
            {
                found = Some(i as u32);
            }
            i += 1;
        }
        match found {
            Some(id) => id,
            None => {
                let id = self.base.len() as u32;
                self.base.push(c);
                id
            }
        }
    }

    pub fn place_mask(&mut self, c: Code) -> u32 {
        let mut i: usize = 0;
        let mut found: Option<u32> = None;
        while i < self.mask.len() && found.is_none() {
            if self.mask[i].log_n == c.log_n
                && self.mask[i].ell == c.ell
                && self.mask[i].r == c.r
            {
                found = Some(i as u32);
            }
            i += 1;
        }
        match found {
            Some(id) => id,
            None => {
                let id = self.mask.len() as u32;
                self.mask.push(c);
                id
            }
        }
    }
}

/// Oracle shape referencing `Codes` by index (matches `blk::OracleShape`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct OracleSpec {
    pub code: u32,
    pub mask_code: u32,
    pub main_rows: usize,
    pub main_deg: usize,
    pub mask_rows: usize,
    pub answers: u32,
}

impl OracleSpec {
    pub fn empty() -> Self {
        OracleSpec {
            code: NONE_ID,
            mask_code: NONE_ID,
            main_rows: 0,
            main_deg: 1,
            mask_rows: 0,
            answers: 1,
        }
    }

    pub fn to_oracle_shape(&self, codes: &Codes) -> Option<OracleShape> {
        let main_code = if self.main_rows > 0 {
            if (self.code as usize) >= codes.base.len() {
                return None;
            }
            codes.base[self.code as usize]
        } else {
            Code {
                log_n: 0,
                ell: 0,
                r: 0,
            }
        };
        let mask_code = if self.mask_rows > 0 {
            if (self.mask_code as usize) >= codes.mask.len() {
                return None;
            }
            codes.mask[self.mask_code as usize]
        } else {
            Code {
                log_n: 0,
                ell: 0,
                r: 0,
            }
        };
        Some(OracleShape {
            main_code,
            main_rows: self.main_rows,
            main_deg: self.main_deg,
            mask_code,
            mask_rows: self.mask_rows,
            answers: self.answers as usize,
        })
    }

    pub fn cube_bits(&self, codes: &Codes) -> u32 {
        match self.to_oracle_shape(codes) {
            Some(s) => send_cube(&s).bits,
            None => 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct OracleNotice {
    pub shape: OracleSpec,
    pub leaf_class: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct IoppStageSpec {
    pub code: u32,
    pub mask_code: u32,
    pub k: u32,
    pub h: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct IoppChoice {
    pub masks_ride: bool,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FoldeqShape {
    pub index: TableShape,
    pub distances: TableDistances,
    pub u: OracleSpec,
    pub rows_high: bool,
    pub leaf_class: u32,
    pub columns: u64,
}

impl FoldeqShape {
    pub fn tail_first(&self) -> u64 {
        let log_r = self.index.code.log_r();
        let step = 1u64 << log_r;
        sat_mul_u64((self.index.code.ell.saturating_add(step - 1)) / step, step)
    }

    pub fn entries(&self) -> u64 {
        self.tail_first().saturating_add(self.index.code.r)
    }
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinShape {
    pub fold: FoldeqShape,
    pub k_lo: u32,
    pub matrix_rows: u64,
    pub omega: OracleSpec,
    pub w: OracleSpec,
    pub omega_rows_high: bool,
    pub w_rows_high: bool,
    pub shared_split: OracleSpec,
    pub own_split: OracleSpec,
    pub omega_leaf_class: u32,
    pub shared_split_leaf_class: u32,
    pub w_leaf_class: u32,
    pub own_split_leaf_class: u32,
    pub shared_mask_code: u32,
    pub own_mask_code: u32,
    pub masks_ahead: bool,
    pub test_u: Vec<IoppStageSpec>,
    pub test_omega: Vec<IoppStageSpec>,
    pub test_own: Vec<IoppStageSpec>,
    pub test_own_omega: Vec<IoppStageSpec>,
    pub choice: IoppChoice,
}

impl LinShape {
    pub fn k_col(&self) -> u32 {
        self.fold.index.v + self.k_lo
    }

    pub fn k_row(&self) -> u32 {
        ceil_log2(self.matrix_rows)
    }

    pub fn shared_split_needed(&self) -> bool {
        self.fold.u.code != self.omega.code
    }

    pub fn own_split_needed(&self) -> bool {
        self.w.code != self.omega.code
    }
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LinkShape {
    pub table: TableShape,
    pub distances: TableDistances,
    pub columns_first: u64,
    pub columns_further: u64,
    pub code: u32,
    pub mask_code: u32,
    pub rows: usize,
    pub rows_high: bool,
    pub leaf_class: u32,
    pub masks_ahead: bool,
    pub later: Vec<IoppStageSpec>,
    pub choice: IoppChoice,
}

impl LinkShape {
    pub fn side(&self, of_further: bool, samples: u32) -> FoldeqShape {
        FoldeqShape {
            index: self.table,
            distances: self.distances,
            u: OracleSpec {
                code: self.code,
                mask_code: NONE_ID,
                main_rows: self.rows,
                main_deg: E_DEGREE,
                mask_rows: 0,
                answers: samples,
            },
            rows_high: self.rows_high,
            leaf_class: self.leaf_class,
            columns: if of_further {
                self.columns_further
            } else {
                self.columns_first
            },
        }
    }

    pub fn test(&self) -> Vec<IoppStageSpec> {
        let mut st: Vec<IoppStageSpec> = Vec::new();
        st.push(IoppStageSpec {
            code: self.code,
            mask_code: self.mask_code,
            k: 1 + ceil_log2(self.rows as u64),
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

// ---- WF (Weight Range Proof) Shapes ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfRun {
    pub first_place: u64,
    pub first_row: u64,
    pub places: u64,
    pub stride: u64,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfPart {
    pub log_places: u32,
    pub runs: Vec<WfRun>,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfLookup {
    pub d: u32,
    pub mu: u32,
    pub live: u32,
    pub digit_weight: Vec<GoldilocksF>,
    pub offset: GoldilocksF,
    pub padding_key: GoldilocksF,
    pub parts: Vec<WfPart>,
    pub first_bound: Vec<u32>,
}

impl WfLookup {
    pub fn planes(&self) -> u32 {
        if self.live != 0 {
            self.live
        } else {
            1u32 << self.mu
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfMatrix {
    pub k_col: u32,
    pub rows: u64,
}

impl WfMatrix {
    pub fn k_row(&self) -> u32 {
        ceil_log2(self.rows)
    }
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfPublic {
    pub lookups: Vec<WfLookup>,
    pub message: OracleNotice,
    pub message_id: u32,
    pub stages: Vec<IoppStageSpec>,
    pub choice: IoppChoice,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfUnit {
    pub first_row: u64,
    pub rows: u64,
    pub digits: u32,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfShapeLookup {
    pub lookup: WfLookup,
    pub entries: Vec<WfRun>,
    pub log_rows_apart: u32,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfShape {
    pub k_col: u32,
    pub matrix_rows: u64,
    pub lookups: Vec<WfShapeLookup>,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct WfBlock {
    pub lookup: usize,
    pub first_plane: u32,
    pub log_planes: u32,
    pub bits: u32,
    pub row: u64,
    pub first_place: u64,
}

// ---- Request Frame Shapes (ReqShape, ReqLayout) ----

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LaidMatrix {
    pub size_i: u64,
    pub size_c: u64,
    pub blocks: Vec<LaidBlock>,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqMessage {
    pub shape: OracleSpec,
    pub leaf_class: u32,
    pub moment: u32,
    pub life: u32,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqLink {
    pub messages: Vec<ReqMessage>,
    pub plain: u32,
}

impl ReqLink {
    pub fn moments(&self) -> u32 {
        if self.messages.len() == 0 {
            0
        } else {
            self.messages[self.messages.len() - 1].moment + 1
        }
    }
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqShape {
    pub code: u32,
    pub mask_code: u32,
    pub link: Vec<ReqLink>,
    pub at_start: Vec<OracleNotice>,
    pub answers: u32,
    pub last: Vec<IoppStageSpec>,
    pub choice: IoppChoice,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqArray {
    pub name: ArrayName,
    pub message: usize,
    pub laid: LaidMatrix,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqLayout {
    pub link: Vec<Vec<ReqArray>>,
}

impl ReqLayout {
    pub fn find(&self, l: usize, name: ArrayName) -> Option<usize> {
        if l >= self.link.len() {
            return None;
        }
        let arrs = &self.link[l];
        let mut i: usize = 0;
        let mut found: Option<usize> = None;
        while i < arrs.len() && found.is_none() {
            if arrs[i].name.eq_name(&name) {
                found = Some(i);
            }
            i += 1;
        }
        found
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FrameArray {
    pub name: ArrayName,
    pub rows: u64,
    pub columns: u64,
    pub over_e: bool,
    pub life: u32,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FrameLink {
    pub moment: Vec<Vec<FrameArray>>,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct KeptTarget {
    pub shape: OracleSpec,
    pub leaf_class: u32,
    pub kept_again: bool,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SwitchTarget {
    pub shape: OracleSpec,
    pub leaf_class: u32,
    pub kept: Vec<KeptTarget>,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct BornPlace {
    pub link: usize,
    pub msg: usize,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ReqGroup {
    pub k: u32,
    pub h: u32,
    pub target: SwitchTarget,
    pub born: Vec<BornPlace>,
}

// ---- Canonical `public_bytes` serialization (bit-exact with C++ `blocks/chain/public.h`) ----

pub fn write_code(w: &mut PublicWriter, c: &Code) {
    w.put_u64(c.log_n as u64);
    w.put_u64(c.ell);
    w.put_u64(c.r);
}

pub fn write_codes(w: &mut PublicWriter, c: &Codes) {
    w.put_u64(c.base.len() as u64);
    let mut i: usize = 0;
    while i < c.base.len() {
        write_code(w, &c.base[i]);
        i += 1;
    }
    w.put_u64(c.mask.len() as u64);
    let mut j: usize = 0;
    while j < c.mask.len() {
        write_code(w, &c.mask[j]);
        j += 1;
    }
}

pub fn write_oracle_spec(w: &mut PublicWriter, s: &OracleSpec) {
    let c_id = if s.main_rows != 0 { s.code } else { NONE_ID };
    let m_id = if s.mask_rows != 0 { s.mask_code } else { NONE_ID };
    let deg = if s.main_rows != 0 { s.main_deg } else { 1 };
    w.put_u64(c_id as u64);
    w.put_u64(m_id as u64);
    w.put_u64(s.main_rows as u64);
    w.put_u64(deg as u64);
    w.put_u64(s.mask_rows as u64);
    w.put_u64(s.answers as u64);
}

pub fn write_oracle_notice(w: &mut PublicWriter, n: &OracleNotice) {
    write_oracle_spec(w, &n.shape);
    w.put_u64(n.leaf_class as u64);
}

pub fn write_iopp_stage(w: &mut PublicWriter, s: &IoppStageSpec) {
    w.put_u64(s.code as u64);
    w.put_u64(s.mask_code as u64);
    w.put_u64(s.k as u64);
    w.put_u64(s.h as u64);
}

pub fn write_iopp_stages(w: &mut PublicWriter, st: &[IoppStageSpec]) {
    w.put_u64(st.len() as u64);
    let mut i: usize = 0;
    while i < st.len() {
        write_iopp_stage(w, &st[i]);
        i += 1;
    }
}

pub fn write_iopp_choice(w: &mut PublicWriter, c: &IoppChoice) {
    w.put_u64(if c.masks_ride { 1 } else { 0 });
}

pub fn write_table_shape(w: &mut PublicWriter, s: &TableShape) {
    write_code(w, &s.code);
    w.put_u64(s.v as u64);
    w.put_u64(s.answers as u64);
    w.put_u64(s.salt_bytes);
}

pub fn write_index_name(w: &mut PublicWriter, key: &IndexKey) {
    let comm = key.root.to_bytes();
    w.put_len_prefixed_bytes(&comm);
    w.put_u64(key.record.len() as u64);
    let mut i: usize = 0;
    while i < key.record.len() {
        w.put_e(key.record[i]);
        i += 1;
    }
}

pub fn write_foldeq_shape(w: &mut PublicWriter, s: &FoldeqShape) {
    write_table_shape(w, &s.index);
    write_oracle_spec(w, &s.u);
    w.put_u64(if s.rows_high { 1 } else { 0 });
    w.put_u64(s.leaf_class as u64);
    w.put_u64(s.columns);
}

pub fn write_lin_shape(w: &mut PublicWriter, s: &LinShape) {
    write_foldeq_shape(w, &s.fold);
    w.put_u64(s.k_lo as u64);
    w.put_u64(s.matrix_rows);
    write_oracle_spec(w, &s.omega);
    write_oracle_spec(w, &s.w);
    w.put_u64(if s.omega_rows_high { 1 } else { 0 });
    w.put_u64(if s.w_rows_high { 1 } else { 0 });
    write_oracle_spec(w, &s.shared_split);
    write_oracle_spec(w, &s.own_split);
    w.put_u64(s.omega_leaf_class as u64);
    w.put_u64(s.shared_split_leaf_class as u64);
    w.put_u64(s.w_leaf_class as u64);
    w.put_u64(s.own_split_leaf_class as u64);
    w.put_u64(s.shared_mask_code as u64);
    w.put_u64(s.own_mask_code as u64);
    w.put_u64(if s.masks_ahead { 1 } else { 0 });
    write_iopp_stages(w, &s.test_u);
    write_iopp_stages(w, &s.test_omega);
    write_iopp_stages(w, &s.test_own);
    write_iopp_stages(w, &s.test_own_omega);
    write_iopp_choice(w, &s.choice);
}

pub fn write_link_shape(w: &mut PublicWriter, s: &LinkShape) {
    write_table_shape(w, &s.table);
    w.put_u64(s.columns_first);
    w.put_u64(s.columns_further);
    w.put_u64(s.code as u64);
    w.put_u64(s.mask_code as u64);
    w.put_u64(s.rows as u64);
    w.put_u64(if s.rows_high { 1 } else { 0 });
    w.put_u64(s.leaf_class as u64);
    w.put_u64(if s.masks_ahead { 1 } else { 0 });
    write_iopp_stages(w, &s.later);
    write_iopp_choice(w, &s.choice);
}

pub fn write_lin_binding_shape(w: &mut PublicWriter, s: &LinBindingShape) {
    w.put_u64(s.log_leaves as u64);
    w.put_u64(s.salt_bytes);
}

pub fn write_wf_run(w: &mut PublicWriter, r: &WfRun) {
    w.put_u64(r.first_place);
    w.put_u64(r.first_row);
    w.put_u64(r.places);
    w.put_u64(r.stride);
}

pub fn write_wf_part(w: &mut PublicWriter, p: &WfPart) {
    w.put_u64(p.log_places as u64);
    w.put_u64(p.runs.len() as u64);
    let mut i: usize = 0;
    while i < p.runs.len() {
        write_wf_run(w, &p.runs[i]);
        i += 1;
    }
}

pub fn write_wf_lookup(w: &mut PublicWriter, l: &WfLookup) {
    w.put_u64(l.d as u64);
    w.put_u64(l.mu as u64);
    w.put_u64(l.live as u64);
    w.put_u64(l.digit_weight.len() as u64);
    let mut i: usize = 0;
    while i < l.digit_weight.len() {
        w.put_f(l.digit_weight[i]);
        i += 1;
    }
    w.put_f(l.offset);
    w.put_f(l.padding_key);
    w.put_u64(l.parts.len() as u64);
    let mut j: usize = 0;
    while j < l.parts.len() {
        write_wf_part(w, &l.parts[j]);
        j += 1;
    }
    w.put_u64(l.first_bound.len() as u64);
    let mut k: usize = 0;
    while k < l.first_bound.len() {
        w.put_u64(l.first_bound[k] as u64);
        k += 1;
    }
}

pub fn write_wf_public(w: &mut PublicWriter, x: &WfPublic) {
    w.put_u64(x.lookups.len() as u64);
    let mut i: usize = 0;
    while i < x.lookups.len() {
        write_wf_lookup(w, &x.lookups[i]);
        i += 1;
    }
    write_oracle_notice(w, &x.message);
    w.put_u64(x.message_id as u64);
    write_iopp_stages(w, &x.stages);
    write_iopp_choice(w, &x.choice);
}

pub fn write_laid_block(w: &mut PublicWriter, b: &LaidBlock) {
    w.put_u64(b.first_i);
    w.put_u64(b.first_c);
    w.put_u64(b.first_row);
    w.put_u64(b.first_place);
    w.put_u64(b.bits_i as u64);
    w.put_u64(b.bits_c as u64);
    w.put_u64(b.row_bits as u64);
    w.put_u64(b.place_bits as u64);
    w.put_u64(if b.i_is_low { 1 } else { 0 });
}

pub fn write_req_message(w: &mut PublicWriter, m: &ReqMessage) {
    w.put_u64(m.shape.main_rows as u64);
    w.put_u64(if m.shape.main_rows != 0 {
        m.shape.main_deg as u64
    } else {
        1
    });
    w.put_u64(m.shape.mask_rows as u64);
    w.put_u64(m.leaf_class as u64);
    w.put_u64(m.moment as u64);
    w.put_u64(m.life as u64);
}

pub fn write_req_link(w: &mut PublicWriter, l: &ReqLink) {
    w.put_u64(l.plain as u64);
    w.put_u64(l.messages.len() as u64);
    let mut i: usize = 0;
    while i < l.messages.len() {
        write_req_message(w, &l.messages[i]);
        i += 1;
    }
}

pub fn write_req_shape(w: &mut PublicWriter, s: &ReqShape) {
    w.put_u64(s.code as u64);
    w.put_u64(s.mask_code as u64);
    w.put_u64(s.link.len() as u64);
    let mut i: usize = 0;
    while i < s.link.len() {
        write_req_link(w, &s.link[i]);
        i += 1;
    }
    w.put_u64(s.at_start.len() as u64);
    let mut j: usize = 0;
    while j < s.at_start.len() {
        write_oracle_notice(w, &s.at_start[j]);
        j += 1;
    }
    w.put_u64(s.answers as u64);
    if s.last.len() > 1 {
        write_iopp_stages(w, &s.last[1..]);
    } else {
        w.put_u64(0);
    }
    write_iopp_choice(w, &s.choice);
}

pub fn write_req_array(w: &mut PublicWriter, a: &ReqArray) {
    w.put_len_prefixed_bytes(a.name.as_bytes());
    w.put_u64(a.message as u64);
    w.put_u64(a.laid.size_i);
    w.put_u64(a.laid.size_c);
    w.put_u64(a.laid.blocks.len() as u64);
    let mut i: usize = 0;
    while i < a.laid.blocks.len() {
        write_laid_block(w, &a.laid.blocks[i]);
        i += 1;
    }
}

pub fn write_req_layout(w: &mut PublicWriter, l: &ReqLayout) {
    w.put_u64(l.link.len() as u64);
    let mut i: usize = 0;
    while i < l.link.len() {
        w.put_u64(l.link[i].len() as u64);
        let mut j: usize = 0;
        while j < l.link[i].len() {
            write_req_array(w, &l.link[i][j]);
            j += 1;
        }
        i += 1;
    }
}

pub fn write_u64_vec(w: &mut PublicWriter, v: &[u64]) {
    w.put_u64(v.len() as u64);
    let mut i: usize = 0;
    while i < v.len() {
        w.put_u64(v[i]);
        i += 1;
    }
}

// ---- Binder: builds bit-exact FirstQuery for every chain (`blocks/chain/public.h`) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Binder {
    pub label: u64,
    pub parameters: PublicWriter,
    pub statement: PublicWriter,
    pub salted: bool,
    pub salt_in_proof: bool,
    pub salt: Digest,
    pub configuration: Digest,
}

impl Binder {
    pub fn new(label: u64, plan: &Planned) -> Self {
        let mut parameters = PublicWriter::new();
        let mut ver_w = PublicWriter::new();
        ver_w.put_u64(SERVED_VERSION as u64);
        parameters.put_named_item(b"the format's version", &ver_w.buf);
        plan.write_to_binder(&mut parameters);
        Binder {
            label,
            parameters,
            statement: PublicWriter::new(),
            salted: true,
            salt_in_proof: true,
            salt: Digest::zero(),
            configuration: Digest::zero(),
        }
    }

    pub fn configuration(&mut self, d: Digest) {
        self.configuration = d;
        let mut bw = PublicWriter::new();
        bw.put_digest(d);
        self.parameters.put_named_item(b"configuration", &bw.buf);
    }

    pub fn parameter_bytes(&mut self, name: &[u8], val_bytes: &[u8]) {
        self.parameters.put_named_item(name, val_bytes);
    }

    pub fn statement_bytes(&mut self, name: &[u8], val_bytes: &[u8]) {
        self.statement.put_named_item(name, val_bytes);
    }

    pub fn statement_u64(&mut self, name: &[u8], val: u64) {
        let mut bw = PublicWriter::new();
        bw.put_u64(val);
        self.statement.put_named_item(name, &bw.buf);
    }

    pub fn statement_byte_vec(&mut self, name: &[u8], bytes: &[u8]) {
        let mut bw = PublicWriter::new();
        bw.put_len_prefixed_bytes(bytes);
        self.statement.put_named_item(name, &bw.buf);
    }

    pub fn statement_digest(&mut self, name: &[u8], d: Digest) {
        let mut bw = PublicWriter::new();
        bw.put_digest(d);
        self.statement.put_named_item(name, &bw.buf);
    }

    pub fn follows(&mut self, seal: Digest) {
        self.statement_digest(b"the seal of an earlier chain", seal);
    }

    pub fn random_bytes_are(&mut self, d: Digest) {
        self.salt_in_proof = false;
        self.salt = d;
    }

    pub fn parameters_digest(&self) -> Option<Digest> {
        let tag = try_opt!(Tag::plain(Domain::Parameters, 0));
        let mut h = try_opt!(Hasher::new(tag, 1));
        if !h.push_bytes(&self.parameters.buf) {
            return None;
        }
        h.finish()
    }

    pub fn to_first_query(&self) -> Option<FirstQuery> {
        let params_digest = try_opt!(self.parameters_digest());
        Some(FirstQuery {
            label: self.label,
            parameters: params_digest,
            statement: self.statement.buf.clone(),
            record: Vec::new(),
            salted: self.salted,
            salt_in_proof: self.salt_in_proof,
            salt: self.salt,
        })
    }
}

// ---- Tree layout helpers (`lay_trees`, `tree_sizes` in blocks/iop/context.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TreeLay {
    pub tree_of: Vec<u32>,
    pub part: Vec<u32>,
    pub shapes: Vec<OracleTreeShape>,
}

pub fn lay_trees(
    codes: &Codes,
    sent: &[OracleNotice],
    salt_bytes: u64,
    allow_zero_salt: bool,
) -> Option<TreeLay> {
    let mut tree_idx: Vec<u32> = Vec::new();
    let mut part: Vec<u32> = Vec::new();
    let mut zi: usize = 0;
    while zi < sent.len() {
        tree_idx.push(0);
        part.push(0);
        zi += 1;
    }
    let mut shapes: Vec<OracleTreeShape> = Vec::new();
    let mut leaf_classes: Vec<u32> = Vec::new();
    let mut pass: usize = 0;
    let mut ok_flag = true;
    while pass < 2 && ok_flag {
        let mask_only = pass == 1;
        let mut i: usize = 0;
        while i < sent.len() && ok_flag {
            let s = &sent[i].shape;
            if (s.main_rows == 0) == mask_only {
                let main_log_n = if !mask_only {
                    if (s.code as usize) >= codes.base.len() {
                        ok_flag = false;
                        0
                    } else {
                        codes.base[s.code as usize].log_n
                    }
                } else {
                    0
                };
                if ok_flag {
                    let mut t: usize = 0;
                    let mut found = false;
                    while t < shapes.len() && !found {
                        if leaf_classes[t] == sent[i].leaf_class
                            && (mask_only || shapes[t].log_n == main_log_n)
                        {
                            found = true;
                        } else {
                            t += 1;
                        }
                    }
                    if !found {
                        shapes.push(OracleTreeShape {
                            log_n: main_log_n,
                            log_n_zk: 0,
                            main_symbols: Vec::new(),
                            mask_symbols: Vec::new(),
                            tree_number: 0,
                            salt_bytes,
                            stored: false,
                            allow_zero_salt,
                            run: Digest::zero(),
                            parameters: Digest::zero(),
                        });
                        leaf_classes.push(sent[i].leaf_class);
                    }
                    tree_idx[i] = t as u32;
                }
            }
            i += 1;
        }
        pass += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut i: usize = 0;
    while i < sent.len() && ok_flag {
        let s = &sent[i].shape;
        let ti = tree_idx[i] as usize;
        if s.mask_rows > 0 {
            if (s.mask_code as usize) >= codes.mask.len() {
                ok_flag = false;
            } else {
                let log_n_zk = codes.mask[s.mask_code as usize].log_n;
                if shapes[ti].has_mask() && shapes[ti].log_n_zk != log_n_zk {
                    ok_flag = false;
                } else {
                    shapes[ti].log_n_zk = log_n_zk;
                }
            }
        }
        if ok_flag {
            part[i] = shapes[ti].main_symbols.len() as u32;
            shapes[ti].main_symbols.push(s.main_rows * s.main_deg);
            shapes[ti].mask_symbols.push(s.mask_rows * E_DEGREE);
        }
        i += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut ti: usize = 0;
    while ti < shapes.len() && ok_flag {
        if !shapes[ti].has_main() {
            shapes[ti].log_n = shapes[ti].log_n_zk;
        }
        if shapes[ti].has_mask() && shapes[ti].log_n_zk > shapes[ti].log_n {
            ok_flag = false;
        }
        ti += 1;
    }
    if ok_flag {
        Some(TreeLay {
            tree_of: tree_idx,
            part,
            shapes,
        })
    } else {
        None
    }
}

pub fn tree_sizes(p: &mut Plan, codes: &Codes, sent: &[OracleNotice]) -> Option<Vec<TreeSize>> {
    let lay = try_opt!(lay_trees(codes, sent, 0, true));
    let mut out: Vec<TreeSize> = Vec::new();
    let mut i: usize = 0;
    while i < lay.shapes.len() {
        let t = &lay.shapes[i];
        let mut is_one_list = false;
        let mut o: usize = 0;
        while o < sent.len() {
            if (lay.tree_of[o] as usize) == i && sent[o].shape.answers == 0 {
                is_one_list = true;
            }
            o += 1;
        }
        let id = if is_one_list { p.alloc_one_list_id() } else { 0 };
        let width = t.main_width().saturating_add(t.mask_width()) as u64;
        out.push(TreeSize {
            log_n: t.log_n,
            leaf_bytes: sat_mul_u64(width, F_BYTES as u64),
            one_list: is_one_list,
            one_list_id: id,
            from_another_chain: false,
        });
        i += 1;
    }
    Some(out)
}

pub fn fold_mask_notice(mask_code: u32, h: u32, leaf_class: u32) -> OracleNotice {
    OracleNotice {
        shape: OracleSpec {
            code: NONE_ID,
            mask_code,
            main_rows: 0,
            main_deg: 1,
            mask_rows: 1usize << h,
            answers: 0,
        },
        leaf_class,
    }
}

pub fn iopp_stages_into_codes(solved: &[Stage], codes: &mut Codes) -> Vec<IoppStageSpec> {
    let mut st: Vec<IoppStageSpec> = Vec::new();
    let mut i: usize = 0;
    while i < solved.len() {
        let g = &solved[i].g;
        let c_id = codes.place_base(Code {
            log_n: g.main.log_n,
            ell: g.main.ell,
            r: g.main.r,
        });
        let m_id = codes.place_mask(Code {
            log_n: g.mask.log_n,
            ell: g.mask.ell,
            r: g.mask.r,
        });
        st.push(IoppStageSpec {
            code: c_id,
            mask_code: m_id,
            k: g.k,
            h: g.h,
        });
        i += 1;
    }
    st
}

// ---- Frame Derivation & Sizing (`derive`, `lin_sized`, `link_sized`, `wf_sized`, `req_frame`) ----

pub fn shape_of_group_line(l: &GroupLine, k: u32, over_e: bool) -> GroupSize {
    GroupSize {
        main: CodeSize {
            log_n: l.log_n,
            ell: 1u64 << l.log_ell,
            r: 0,
            over_e,
        },
        mask: CodeSize {
            log_n: l.mask_log_n,
            ell: 1u64 << l.mask_log_ell,
            r: 0,
            over_e: true,
        },
        k,
        h: 0,
        slots: 1,
        rule: crate::numbers::Radius::Johnson,
        m: 0,
    }
}

pub fn mask_rows_for(entries: u64, ell_zk: u64, answers: u32) -> usize {
    let mut rows: usize = 1;
    let mut found: usize = 0;
    while rows <= 4096 && found == 0 {
        if free_mask_entries(rows as u64, ell_zk, answers as u64) >= entries {
            found = rows;
        }
        rows += 1;
    }
    found
}

pub fn batt_masks(k_col: u32) -> u64 {
    1u64.saturating_add(sat_mul_u64(2, k_col as u64))
}

pub fn lin_rows_of(entries: u64, ell: u64, rows_high: bool) -> usize {
    if ell == 0 {
        return 0;
    }
    let rows = (entries.saturating_add(ell - 1)) / ell;
    if rows_high {
        rows as usize
    } else {
        pow2_at_least(rows) as usize
    }
}

pub fn lin_group_bits(members: &[OracleSpec]) -> (u32, u32) {
    let mut main: u64 = 0;
    let mut mask: u64 = 0;
    let mut i: usize = 0;
    while i < members.len() {
        let m = members[i];
        if m.main_rows > 0 {
            main = main.saturating_add(pow2_at_least(m.main_rows as u64));
        }
        if m.mask_rows > 0 {
            mask = mask.saturating_add(pow2_at_least(m.mask_rows as u64));
        }
        i += 1;
    }
    let h = ceil_log2(mask);
    let cm = ceil_log2(main);
    let mut k = if cm >= h { cm } else { h };
    if k < 1 {
        k = 1;
    }
    (k, h)
}

pub fn derive_table(par: &Parameters, s: &Setting) -> Option<TableSize> {
    let mut t = TableSize {
        code: CodeSize {
            log_n: par.table_log_n,
            ell: par.table_data,
            r: par.table_random,
            over_e: false,
        },
        v: par.table_rows_log,
        answers: par.answers,
        distances: TableDistances::zero(),
    };
    if t.code.dim() > t.code.n() {
        return None;
    }
    if !size_recorded_table(s, &mut t, par.slots, par.block_log) {
        return None;
    }
    Some(t)
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FrameShape {
    pub link_rows_log: u32,
    pub last_rows_log: u32,
    pub link_cube_bits: u32,
    pub link_slots: u64,
    pub link_messages: u32,
    pub link_batched_rows: u64,
    pub index_rows: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Derived {
    pub set: Setting,
    pub link: TestSizes,
    pub last: TestSizes,
    pub table: TableSize,
}

pub fn derive_frame(par: &Parameters, f: &FrameShape) -> Option<Derived> {
    let s = Setting::from_parameters(par);
    let mut link = TestSizes::empty();
    link.group = shape_of_group_line(&par.link, f.link_rows_log, false);
    link.group.slots = f.link_slots;
    let scb = stage_cube_bits(&link.group);
    let load = GroupLoad {
        cube_bits: if scb >= f.link_cube_bits {
            scb
        } else {
            f.link_cube_bits
        },
        messages: f.link_messages as u64,
        batched_rows: f.link_batched_rows,
    };
    if !solve_group_once(&s, Scope::Request, &load, &mut link) {
        return None;
    }
    let mut last = link.clone();
    last.group.k = f.last_rows_log;
    last.group.slots = 1;
    last.group.main.over_e = true;
    last.stages = try_opt!(solve_stages(
        &s,
        Scope::Request,
        &last.group,
        last.t,
        &par.link.stages
    ));
    let table = try_opt!(derive_table(par, &s));
    Some(Derived {
        set: s,
        link,
        last,
        table,
    })
}

// ---- LIN Sizing & Planning (`blocks/frame/lin_frame.h`) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinLines {
    pub k_lo: u32,
    pub matrix_rows: u64,
    pub folded: GroupLine,
    pub omega: GroupLine,
    pub own: GroupLine,
    pub requests: u64,
    pub input_mask_rows: usize,
    pub rows_high: bool,
    pub masks_ahead: bool,
    pub masks_ride: bool,
    pub one_time: bool,
}

pub fn lin_lines(par: &Parameters, index_rows: u64, one_time: bool) -> LinLines {
    LinLines {
        k_lo: par.block_log - par.table_rows_log,
        matrix_rows: index_rows,
        folded: if one_time {
            par.once_folded.clone()
        } else {
            par.folded.clone()
        },
        omega: if one_time {
            par.once_omega.clone()
        } else {
            par.omega.clone()
        },
        own: if one_time {
            par.once_own.clone()
        } else {
            par.own.clone()
        },
        requests: if one_time { 1 } else { par.slots },
        input_mask_rows: 1,
        rows_high: true,
        masks_ahead: true,
        masks_ride: true,
        one_time,
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinSized {
    pub lines: LinLines,
    pub shape: LinShape,
    pub input: OracleNotice,
    pub table: TableSize,
    pub folded: TestSizes,
    pub omega: TestSizes,
    pub own: TestSizes,
}

fn lin_size_one_group(
    s: &Setting,
    shape: &GroupSize,
    scope: Scope,
    main_draws: u64,
    mask_draws: u64,
    rows: u64,
    margin: &Bound,
    t: &mut TestSizes,
) -> Option<bool> {
    let mut g = *shape;
    g.main.r = s.tail_for(main_draws);
    g.mask.r = s.tail_for(mask_draws);
    if g.main.dim() > g.main.n() || g.mask.dim() > g.mask.n() {
        return None;
    }
    let load = GroupLoad {
        cube_bits: stage_cube_bits(&g),
        messages: 2,
        batched_rows: rows,
    };
    t.group = size_group(s, scope, &g, &load);
    let serves = group_holds(s, scope, &t.group, &load);
    let more = if !serves {
        positions_from_below(s, scope, g, &load, margin)
    } else {
        scope_positions(s, scope, &analysis_group(&t.group).at.agree, margin)
    };
    if more == 0 {
        return None;
    }
    if more > t.t {
        t.t = more;
    }
    Some(serves)
}

struct LinInitSpecs {
    split: bool,
    shared: Scope,
    request: Scope,
    fold: FoldeqShape,
    omega_spec: OracleSpec,
    w_spec: OracleSpec,
    shared_split_spec: OracleSpec,
    input: OracleNotice,
    folded_shape: GroupSize,
    omega_shape: GroupSize,
    own_shape: GroupSize,
}

fn lin_validate_inputs(
    s: &Setting,
    l: &LinLines,
    table: &TableSize,
    split: bool,
    shared: Scope,
) -> Option<(TableShape, u64)> {
    if l.own.log_n != l.omega.log_n || l.own.log_ell != l.omega.log_ell {
        return None;
    }
    if split
        && (l.folded.mask_log_n != l.omega.mask_log_n
            || l.folded.mask_log_ell != l.omega.mask_log_ell)
    {
        return None;
    }
    if table.code.dim() > table.code.n() {
        return None;
    }
    let ta = analysis_table(table);
    if !table_admitted(table, &ta) {
        return None;
    }
    let fold_columns = if l.one_time {
        scope_positions(s, shared, &ta.once.agree, &Bound::from_u64(0))
    } else {
        scope_positions(s, shared, &ta.later.agree, &Bound::from_u64(0))
    };
    if fold_columns == 0 {
        return None;
    }
    let index_shape = TableShape {
        code: Code {
            log_n: table.code.log_n,
            ell: table.code.ell,
            r: table.code.r,
        },
        v: table.v,
        answers: s.samples,
        salt_bytes: s.salt_bytes,
        non_zk: s.non_zk,
    };
    match index_shape.validate() {
        Ok(()) => Some((index_shape, fold_columns)),
        Err(_) => None,
    }
}

fn lin_group_bits_2(a: OracleSpec, b: OracleSpec) -> (u32, u32) {
    let arr = [a, b];
    lin_group_bits(&arr)
}

fn lin_group_bits_3(a: OracleSpec, b: OracleSpec, c: OracleSpec) -> (u32, u32) {
    let arr = [a, b, c];
    lin_group_bits(&arr)
}

fn lin_init_specs(s: &Setting, l: &LinLines, table: &TableSize) -> Option<LinInitSpecs> {
    let shared = if l.one_time { Scope::Once } else { Scope::Shared };
    let request = if l.one_time {
        Scope::Once
    } else {
        Scope::Request
    };
    let split = l.folded.log_n != l.omega.log_n || l.folded.log_ell != l.omega.log_ell;
    let (index_shape, fold_columns) = try_opt!(lin_validate_inputs(s, l, table, split, shared));
    let mut fold = FoldeqShape {
        index: index_shape,
        distances: table.distances,
        u: OracleSpec::empty(),
        rows_high: l.rows_high,
        leaf_class: 0,
        columns: fold_columns,
    };
    let ell_u = 1u64 << l.folded.log_ell;
    let ell_o = 1u64 << l.omega.log_ell;
    let k_col = index_shape.v + l.k_lo;
    let columns = 1u64 << k_col;
    fold.u = OracleSpec {
        code: NONE_ID,
        mask_code: NONE_ID,
        main_rows: lin_rows_of(fold.entries() + (s.samples as u64), ell_u, l.rows_high),
        main_deg: E_DEGREE,
        mask_rows: 0,
        answers: s.samples,
    };
    let omega_spec = OracleSpec {
        code: NONE_ID,
        mask_code: NONE_ID,
        main_rows: lin_rows_of(l.matrix_rows + (s.samples as u64), ell_o, l.rows_high),
        main_deg: E_DEGREE,
        mask_rows: 0,
        answers: s.samples,
    };
    let w_main_rows = lin_rows_of(columns, ell_o, l.rows_high);
    let mut w_mask_rows: usize = 0;
    if ((w_main_rows as u64) * ell_o).saturating_sub(columns) < (s.samples as u64) {
        w_mask_rows = 1;
    } else if !l.rows_high && s.samples > 1 {
        w_mask_rows = 1;
    }
    let w_spec = OracleSpec {
        code: NONE_ID,
        mask_code: NONE_ID,
        main_rows: w_main_rows,
        main_deg: E_DEGREE,
        mask_rows: w_mask_rows,
        answers: s.samples,
    };
    let shared_split_spec = OracleSpec {
        code: NONE_ID,
        mask_code: NONE_ID,
        main_rows: 0,
        main_deg: 1,
        mask_rows: 1,
        answers: s.samples,
    };
    let input = OracleNotice {
        shape: OracleSpec {
            code: NONE_ID,
            mask_code: NONE_ID,
            main_rows: 0,
            main_deg: 1,
            mask_rows: l.input_mask_rows,
            answers: s.samples,
        },
        leaf_class: 0,
    };
    let second_for_fold = if split { shared_split_spec } else { omega_spec };
    let (kf, hf) = lin_group_bits_2(fold.u, second_for_fold);
    let mut folded_shape = shape_of_group_line(&l.folded, kf, true);
    folded_shape.h = hf;
    let (ko, ho) = lin_group_bits_2(omega_spec, shared_split_spec);
    let mut omega_shape = shape_of_group_line(&l.omega, ko, true);
    omega_shape.h = ho;
    let (kw, hw) = lin_group_bits_3(input.shape, w_spec, omega_spec);
    let mut own_shape = shape_of_group_line(&l.own, kw, true);
    own_shape.h = hw;
    Some(LinInitSpecs {
        split,
        shared,
        request,
        fold,
        omega_spec,
        w_spec,
        shared_split_spec,
        input,
        folded_shape,
        omega_shape,
        own_shape,
    })
}

fn lin_size_turn(
    s: &Setting,
    l: &LinLines,
    init: &LinInitSpecs,
    margin: &Bound,
    folded_ts: &mut TestSizes,
    omega_ts: &mut TestSizes,
    own_ts: &mut TestSizes,
) -> Option<(bool, bool, bool, bool)> {
    let a = folded_ts.t;
    let b = omega_ts.t;
    let c = own_ts.t;
    let omega_draws = (if init.split { b } else { a }).saturating_add(sat_mul_u64(l.requests, c));
    let f_rows = (init.fold.index.answers as u64)
        .saturating_add(init.fold.columns)
        .saturating_add(1)
        .saturating_add(2 * (s.samples as u64));
    let folded_serves = try_opt!(lin_size_one_group(
        s,
        &init.folded_shape,
        init.shared,
        if init.split { a } else { omega_draws },
        if init.split { a + b } else { a },
        f_rows,
        margin,
        folded_ts,
    ));
    let omega_serves = if init.split {
        try_opt!(lin_size_one_group(
            s,
            &init.omega_shape,
            init.shared,
            omega_draws,
            a + b,
            1 + 2 * (s.samples as u64),
            margin,
            omega_ts,
        ))
    } else {
        true
    };
    let own_serves = try_opt!(lin_size_one_group(
        s,
        &init.own_shape,
        init.request,
        omega_draws,
        c,
        2 + 3 * (s.samples as u64),
        margin,
        own_ts,
    ));
    let settled = folded_ts.t == a && omega_ts.t == b && own_ts.t == c;
    Some((settled, folded_serves, omega_serves, own_serves))
}

fn lin_iterate_sizes(
    s: &Setting,
    l: &LinLines,
    init: &LinInitSpecs,
) -> Option<(TestSizes, TestSizes, TestSizes)> {
    let margin = Bound::from_real(Real::two_to(-(s.target as i64) - 30));
    let mut folded_ts = TestSizes::empty();
    let mut omega_ts = TestSizes::empty();
    let mut own_ts = TestSizes::empty();
    let mut folded_serves = false;
    let mut omega_serves = false;
    let mut own_serves = false;
    let mut settled = false;
    let mut ok_flag = true;
    let mut turn: u32 = 0;
    while turn <= 32 && !settled && ok_flag {
        match lin_size_turn(s, l, init, &margin, &mut folded_ts, &mut omega_ts, &mut own_ts) {
            Some((st, fs, os, ws)) => {
                settled = st;
                folded_serves = fs;
                omega_serves = os;
                own_serves = ws;
            }
            None => ok_flag = false,
        }
        turn += 1;
    }
    if !ok_flag || !settled || !folded_serves || (init.split && !omega_serves) || !own_serves {
        return None;
    }
    Some((folded_ts, omega_ts, own_ts))
}

fn lin_solve_stages(
    s: &Setting,
    l: &LinLines,
    init: &LinInitSpecs,
    folded_ts: &mut TestSizes,
    omega_ts: &mut TestSizes,
    own_ts: &mut TestSizes,
) -> Option<()> {
    folded_ts.stages = try_opt!(solve_stages(
        s,
        init.shared,
        &folded_ts.group,
        folded_ts.t,
        &l.folded.stages
    ));
    if init.split {
        omega_ts.stages = try_opt!(solve_stages(
            s,
            init.shared,
            &omega_ts.group,
            omega_ts.t,
            &l.omega.stages
        ));
    }
    own_ts.stages = try_opt!(solve_stages(
        s,
        init.request,
        &own_ts.group,
        own_ts.t,
        &l.own.stages
    ));
    Some(())
}

pub fn lin_sized(
    s: &Setting,
    l: &LinLines,
    table: &TableSize,
    codes: &mut Codes,
) -> Option<LinSized> {
    let init = try_opt!(lin_init_specs(s, l, table));
    let (mut folded_ts, mut omega_ts, mut own_ts) = try_opt!(lin_iterate_sizes(s, l, &init));
    try_opt!(lin_solve_stages(s, l, &init, &mut folded_ts, &mut omega_ts, &mut own_ts));

    let test_u = iopp_stages_into_codes(&folded_ts.stages, codes);
    let test_omega = if init.split {
        iopp_stages_into_codes(&omega_ts.stages, codes)
    } else {
        Vec::new()
    };
    let test_own = iopp_stages_into_codes(&own_ts.stages, codes);

    let mut fold = init.fold;
    fold.u.code = test_u[0].code;
    let mut omega_final = init.omega_spec;
    omega_final.code = test_own[0].code;
    let mut w_final = init.w_spec;
    w_final.code = test_own[0].code;
    w_final.mask_code = test_own[0].mask_code;
    let mut shared_split_final = init.shared_split_spec;
    shared_split_final.mask_code = test_u[0].mask_code;
    let mut input_final = init.input;
    input_final.shape.mask_code = test_own[0].mask_code;

    let shape = LinShape {
        fold,
        k_lo: l.k_lo,
        matrix_rows: l.matrix_rows,
        omega: omega_final,
        w: w_final,
        omega_rows_high: l.rows_high,
        w_rows_high: l.rows_high,
        shared_split: shared_split_final,
        own_split: OracleSpec::empty(),
        omega_leaf_class: 1,
        shared_split_leaf_class: 2,
        w_leaf_class: 0,
        own_split_leaf_class: 3,
        shared_mask_code: test_u[0].mask_code,
        own_mask_code: test_own[0].mask_code,
        masks_ahead: l.masks_ahead,
        test_u,
        test_omega,
        test_own,
        test_own_omega: Vec::new(),
        choice: IoppChoice {
            masks_ride: l.masks_ride,
        },
    };
    if lin_fault(codes, &shape) {
        return None;
    }
    Some(LinSized {
        lines: l.clone(),
        shape,
        input: input_final,
        table: *table,
        folded: folded_ts,
        omega: omega_ts,
        own: own_ts,
    })
}

pub fn lin_message_w(s: &LinShape) -> Vec<OracleNotice> {
    let mut m: Vec<OracleNotice> = Vec::new();
    m.push(OracleNotice {
        shape: s.w,
        leaf_class: s.w_leaf_class,
    });
    if s.own_split_needed() {
        m.push(OracleNotice {
            shape: s.own_split,
            leaf_class: s.own_split_leaf_class,
        });
    }
    if s.masks_ahead && s.test_own.len() > 0 {
        m.push(fold_mask_notice(
            s.test_own[0].mask_code,
            s.test_own[0].h,
            s.w_leaf_class,
        ));
    }
    m
}

pub fn lin_message_u(s: &LinShape) -> Vec<OracleNotice> {
    let mut m: Vec<OracleNotice> = Vec::new();
    m.push(OracleNotice {
        shape: s.fold.u,
        leaf_class: s.fold.leaf_class,
    });
    if s.masks_ahead && s.test_u.len() > 0 {
        m.push(fold_mask_notice(
            s.test_u[0].mask_code,
            s.test_u[0].h,
            s.fold.leaf_class,
        ));
    }
    m
}

pub fn lin_message_omega(s: &LinShape) -> Vec<OracleNotice> {
    let mut m: Vec<OracleNotice> = Vec::new();
    m.push(OracleNotice {
        shape: s.omega,
        leaf_class: s.omega_leaf_class,
    });
    if s.shared_split_needed() {
        m.push(OracleNotice {
            shape: s.shared_split,
            leaf_class: s.shared_split_leaf_class,
        });
    }
    m
}

pub fn lin_plan_spec(codes: &Codes, x: &LinSized) -> Option<LinPlanSpec> {
    let s = &x.shape;
    let around_omega = if s.shared_split_needed() {
        x.omega.stages[0].g
    } else {
        x.folded.stages[0].g
    };
    let mw = lin_message_w(s);
    let mu = lin_message_u(s);
    let mo = lin_message_omega(s);
    let lw = try_opt!(lay_trees(codes, &mw, 0, true));
    let lu = try_opt!(lay_trees(codes, &mu, 0, true));
    let lo = try_opt!(lay_trees(codes, &mo, 0, true));
    let beside_omega = if s.shared_split_needed() {
        Some(SampleSize::two(
            s.shared_split.cube_bits(codes),
            x.folded.stages[0].g,
            x.omega.stages[0].g,
        ))
    } else {
        None
    };
    Some(LinPlanSpec {
        w: SampleSize::one(s.w.cube_bits(codes), x.own.stages[0].g),
        u: SampleSize::one(s.fold.u.cube_bits(codes), x.folded.stages[0].g),
        omega: SampleSize::two(s.omega.cube_bits(codes), around_omega, x.own.stages[0].g),
        beside_omega,
        instances: x.lines.requests,
        k_lo: s.k_lo,
        rows_log: s.k_row(),
        one_time: x.lines.one_time,
        roots_w: lw.shapes.len() as u32,
        roots_u: lu.shapes.len() as u32,
        roots_omega: lo.shapes.len() as u32,
    })
}

pub fn lin_plan_first(p: &mut Plan, codes: &Codes, x: &LinSized) {
    match lin_plan_spec(codes, x) {
        Some(spec) => plan_lin_first(p, &spec),
        None => p.refuse(),
    }
}

pub fn lin_plan_shared(p: &mut Plan, codes: &Codes, x: &LinSized, table_tree: &TreeSize) {
    let spec = match lin_plan_spec(codes, x) {
        Some(sp) => sp,
        None => {
            p.refuse();
            return;
        }
    };
    let expected_cols = x.shape.fold.columns;
    let nu = plan_lin_shared(p, &x.table, &spec, table_tree);
    if !p.refused {
        if nu != expected_cols {
            p.refuse();
        }
    }
    let mut trees = match tree_sizes(p, codes, &lin_message_u(&x.shape)) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    let with_omega = match tree_sizes(p, codes, &lin_message_omega(&x.shape)) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    let samples = p.set.samples as u64;
    let u_rows = (x.shape.fold.index.answers as u64)
        .saturating_add(nu)
        .saturating_add(1)
        .saturating_add(2 * samples);
    let mask_roots = if x.shape.masks_ahead { 0 } else { 1 };
    let masks_ride = x.shape.choice.masks_ride;
    if x.shape.shared_split_needed() {
        plan_split(p);
        if with_omega.len() < 2
            || iopp_sized_fault(codes, &x.shape.test_u, &x.folded.stages)
            || iopp_sized_fault(codes, &x.shape.test_omega, &x.omega.stages)
        {
            p.refuse();
            return;
        }
        trees.push(with_omega[1].clone());
        plan_iopp(p, &x.folded.stages, &trees, u_rows, mask_roots, masks_ride);
        plan_iopp(
            p,
            &x.omega.stages,
            &with_omega,
            1 + 2 * samples,
            1,
            masks_ride,
        );
    } else {
        if with_omega.len() < 1 || iopp_sized_fault(codes, &x.shape.test_u, &x.folded.stages) {
            p.refuse();
            return;
        }
        trees.push(with_omega[0].clone());
        plan_iopp(p, &x.folded.stages, &trees, u_rows, mask_roots, masks_ride);
    }
}

pub fn lin_plan_second(p: &mut Plan, codes: &Codes, x: &LinSized, input_trees: &[TreeSize]) {
    let s = &x.shape;
    let mut trees: Vec<TreeSize> = input_trees.to_vec();
    let w_trees = match tree_sizes(p, codes, &lin_message_w(s)) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    let mut i: usize = 0;
    while i < w_trees.len() {
        trees.push(w_trees[i].clone());
        i += 1;
    }
    let o_trees = match tree_sizes(p, codes, &lin_message_omega(s)) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    if o_trees.len() == 0 {
        p.refuse();
        return;
    }
    let mut omega_t = o_trees[0].clone();
    omega_t.from_another_chain = true;
    trees.push(omega_t);
    if iopp_sized_fault(codes, &s.test_own, &x.own.stages) {
        p.refuse();
        return;
    }
    let samples = p.set.samples as u64;
    let mask_roots = if s.masks_ahead { 0 } else { 1 };
    plan_iopp(
        p,
        &x.own.stages,
        &trees,
        2 + 3 * samples,
        mask_roots,
        s.choice.masks_ride,
    );
}

// ---- LINK Sizing & Planning (`blocks/frame/link_frame.h`) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinkSized {
    pub shape: LinkShape,
    pub table: TableSize,
    pub linked: TestSizes,
}

pub fn link_message(s: &LinkShape, samples: u32) -> Vec<OracleNotice> {
    let mut m: Vec<OracleNotice> = Vec::new();
    let f1 = s.side(false, samples);
    let f2 = s.side(true, samples);
    m.push(OracleNotice {
        shape: f1.u,
        leaf_class: f1.leaf_class,
    });
    m.push(OracleNotice {
        shape: f2.u,
        leaf_class: f2.leaf_class,
    });
    if s.masks_ahead {
        let st = s.test();
        m.push(fold_mask_notice(st[0].mask_code, st[0].h, s.leaf_class));
    }
    m
}

pub fn link_sized(
    s: &Setting,
    par: &Parameters,
    table: &TableSize,
    codes: &mut Codes,
) -> Option<LinkSized> {
    if table.code.log_n != par.table_log_n
        || table.code.ell != par.table_data
        || table.code.r != par.table_random
        || table.v != par.table_rows_log
    {
        return None;
    }
    let ta = analysis_table(table);
    if !table_admitted(table, &ta) {
        return None;
    }
    let cols_first = scope_positions(s, Scope::Once, &ta.later.agree, &Bound::from_u64(0));
    let cols_further = scope_positions(s, Scope::Once, &ta.once.agree, &Bound::from_u64(0));
    if cols_first == 0 || cols_further == 0 {
        return None;
    }
    let tbl_shape = TableShape {
        code: Code {
            log_n: par.table_log_n,
            ell: par.table_data,
            r: par.table_random,
        },
        v: par.table_rows_log,
        answers: s.samples,
        salt_bytes: s.salt_bytes,
        non_zk: s.non_zk,
    };
    match tbl_shape.validate() {
        Ok(()) => {}
        Err(_) => return None,
    }
    let mut ls = LinkShape {
        table: tbl_shape,
        distances: table.distances,
        columns_first: cols_first,
        columns_further: cols_further,
        code: 0,
        mask_code: 0,
        rows: 0,
        rows_high: true,
        leaf_class: 0,
        masks_ahead: true,
        later: Vec::new(),
        choice: IoppChoice { masks_ride: true },
    };
    let entries = ls.side(false, s.samples).entries();
    ls.rows = lin_rows_of(
        entries + (s.samples as u64),
        1u64 << par.once_folded.log_ell,
        true,
    );
    let group_k = 1 + ceil_log2(ls.rows as u64);
    let mut linked = TestSizes::empty();
    linked.group = shape_of_group_line(&par.once_folded, group_k, true);
    linked.group.h = 0;
    let load = GroupLoad {
        cube_bits: stage_cube_bits(&linked.group),
        messages: 2,
        batched_rows: 2 * (tbl_shape.answers as u64)
            + cols_first
            + cols_further
            + 1
            + 2 * (s.samples as u64),
    };
    if !solve_group_once(s, Scope::Once, &load, &mut linked) {
        return None;
    }
    linked.stages = try_opt!(solve_stages(
        s,
        Scope::Once,
        &linked.group,
        linked.t,
        &par.once_folded.stages
    ));
    let test = iopp_stages_into_codes(&linked.stages, codes);
    if test.len() < 2 {
        return None;
    }
    ls.code = test[0].code;
    ls.mask_code = test[0].mask_code;
    let mut later: Vec<IoppStageSpec> = Vec::new();
    let mut i: usize = 1;
    while i < test.len() {
        later.push(test[i]);
        i += 1;
    }
    ls.later = later;
    if link_fault(codes, &ls, s.samples) {
        return None;
    }
    Some(LinkSized {
        shape: ls,
        table: *table,
        linked,
    })
}

pub fn link_plan(p: &mut Plan, codes: &Codes, x: &LinkSized, table_tree: &TreeSize) {
    let s = &x.shape;
    let u_cube = s.side(false, p.set.samples).u.cube_bits(codes);
    let u_sample = SampleSize::one(u_cube, x.linked.stages[0].g);
    let (first, further) = plan_link(p, &x.table, &u_sample, table_tree);
    if !p.refused && (first != s.columns_first || further != s.columns_further) {
        p.refuse();
    }
    let msg = link_message(s, p.set.samples);
    let trees = match tree_sizes(p, codes, &msg) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    let link_test = s.test();
    if iopp_sized_fault(codes, &link_test, &x.linked.stages) {
        p.refuse();
        return;
    }
    let rows = 2 * (s.table.answers as u64) + first + further + 1 + 2 * (p.set.samples as u64);
    plan_iopp(
        p,
        &x.linked.stages,
        &trees,
        rows,
        if s.masks_ahead { 0 } else { 1 },
        s.choice.masks_ride,
    );
}

// ---- WF Sizing & Planning (`blocks/frame/{wf_units,wf_frame}.h`) ----

pub fn lkp_live_blocks(live: u32) -> Vec<(u32, u32)> {
    let capped = if live > (1u32 << 30) {
        1u32 << 30
    } else {
        live
    };
    let mut blocks: Vec<(u32, u32)> = Vec::new();
    let mut first: u32 = 0;
    while first < capped {
        let mut bits: u32 = 0;
        while bits < 29
            && (2u32 << bits) <= capped - first
            && (first & ((2u32 << bits) - 1)) == 0
        {
            bits += 1;
        }
        blocks.push((first, bits));
        first += 1u32 << bits;
    }
    blocks
}

pub fn wf_layout(x: &WfPublic, ell: u64) -> Vec<WfBlock> {
    let mut blocks: Vec<WfBlock> = Vec::new();
    let mut i: usize = 0;
    while i < x.lookups.len() {
        let live = x.lookups[i].planes();
        let lb = lkp_live_blocks(live);
        let mut j: usize = 0;
        while j < lb.len() {
            blocks.push(WfBlock {
                lookup: i,
                first_plane: lb[j].0,
                log_planes: lb[j].1,
                bits: lb[j].1 + x.lookups[i].d,
                row: 0,
                first_place: 0,
            });
            j += 1;
        }
        i += 1;
    }
    // Stable sort descending by `bits` (insertion sort; small count <= 32).
    let mut idx: usize = 1;
    while idx < blocks.len() {
        let cur = blocks[idx];
        let mut pos = idx;
        while pos > 0 && blocks[pos - 1].bits < cur.bits {
            blocks[pos] = blocks[pos - 1];
            pos -= 1;
        }
        blocks[pos] = cur;
        idx += 1;
    }
    let mut row: u64 = 0;
    let mut place: u64 = 0;
    let mut b_idx: usize = 0;
    while b_idx < blocks.len() {
        let sz = 1u64 << blocks[b_idx].bits;
        if place + sz > ell {
            row += 1;
            place = 0;
        }
        blocks[b_idx].row = row;
        blocks[b_idx].first_place = place;
        place += sz;
        b_idx += 1;
    }
    blocks
}

pub fn wf_lkp_key_masks(l: &WfLookup) -> u64 {
    sat_mul_u64(2, l.parts.len() as u64)
}

pub fn wf_lkp_total_masks(l: &WfLookup, k_col: u32) -> u64 {
    let planes = l.planes() as u64;
    let mut n: u64 = 7 + 6 * planes.saturating_sub(2);
    n += 5 * (l.parts.len() as u64).saturating_sub(1);
    let mut pi: usize = 0;
    while pi < l.parts.len() {
        let v = (l.parts[pi].log_places + k_col) as u64;
        let mut k: u64 = 0;
        while k < v {
            n += 2 * k + 5;
            k += 1;
        }
        pi += 1;
    }
    let mu = l.mu as u64;
    let d = l.d as u64;
    let mut lv: u64 = 0;
    while lv < d {
        n += 2 * (mu + lv) + 5;
        lv += 1;
    }
    n += 1 + mu + 2 * d;
    n += 1 + 2 * (mu + d) + 2 + 1;
    n
}

pub fn wf_own_masks(lookups: &[WfLookup], k_col: u32) -> u64 {
    let mut n: u64 = 0;
    let mut i: usize = 0;
    while i < lookups.len() {
        n += wf_lkp_total_masks(&lookups[i], k_col).saturating_sub(wf_lkp_key_masks(&lookups[i]));
        i += 1;
    }
    n
}

pub fn wf_index_mask_entries(lookups: &[WfLookup], k_col: u32) -> u64 {
    let mut parts: u64 = 0;
    let mut key_masks: u64 = 0;
    let mut i: usize = 0;
    while i < lookups.len() {
        parts += lookups[i].parts.len() as u64;
        key_masks += wf_lkp_key_masks(&lookups[i]);
        i += 1;
    }
    key_masks + if parts > 1 { batt_masks(k_col) } else { 0 }
}

pub fn wf_rows_batched(x: &WfPublic, k_col: u32) -> u64 {
    let mut n = x.message.shape.answers as u64;
    let mut i: usize = 0;
    while i < x.lookups.len() {
        let l = &x.lookups[i];
        n += (l.planes() as u64 - 1)
            + (l.parts.len() as u64 - 1)
            + (l.d as u64)
            + 1
            + 2
            + 1;
        let mut pi: usize = 0;
        while pi < l.parts.len() {
            n += (l.parts[pi].log_places + k_col) as u64;
            pi += 1;
        }
        i += 1;
    }
    n
}

pub fn wf_shape_of_units(
    k_col: u32,
    matrix_rows: u64,
    ranged_rows: u64,
    units: &[WfUnit],
) -> Option<WfShape> {
    if units.len() == 0
        || ranged_rows > matrix_rows
        || (ranged_rows % 2) != 0
        || (matrix_rows >> 40) != 0
    {
        return None;
    }
    let mut end: u64 = 0;
    let mut ui: usize = 0;
    let mut valid = true;
    while ui < units.len() && valid {
        let u = units[ui];
        if (u.digits != 2 && u.digits != 4)
            || u.rows == 0
            || (u.rows % (u.digits as u64)) != 0
            || u.first_row != end
            || u.rows > ranged_rows
            || u.first_row > ranged_rows - u.rows
        {
            valid = false;
        } else {
            end = u.first_row + u.rows;
        }
        ui += 1;
    }
    if !valid || ranged_rows.saturating_sub(end) > 2_000_000 {
        return None;
    }
    let mut first_bound: Vec<u32> = Vec::new();
    if k_col >= 9 {
        first_bound.push(2);
        first_bound.push(1);
        first_bound.push(0);
        first_bound.push(5);
        first_bound.push(4);
        first_bound.push(3);
        first_bound.push(8);
        first_bound.push(7);
        first_bound.push(6);
    }
    let mut w_entries: Vec<WfRun> = Vec::new();
    let mut i: usize = 0;
    while i < units.len() {
        let u = units[i];
        if u.digits == 2 {
            w_entries.push(WfRun {
                first_place: 0,
                first_row: u.first_row,
                places: u.rows / 2,
                stride: u.rows / 2,
            });
        }
        i += 1;
    }
    let mut b_entries: Vec<WfRun> = w_entries.clone();
    let mut j: usize = 0;
    while j < units.len() {
        let u = units[j];
        if u.digits == 4 {
            let h = u.rows / 4;
            b_entries.push(WfRun {
                first_place: 0,
                first_row: u.first_row,
                places: h,
                stride: h,
            });
            b_entries.push(WfRun {
                first_place: 0,
                first_row: u.first_row + 2 * h,
                places: h,
                stride: h,
            });
        }
        j += 1;
    }
    let mut y = end;
    while y + 1 < ranged_rows {
        b_entries.push(WfRun {
            first_place: 0,
            first_row: y,
            places: 1,
            stride: 1,
        });
        y += 2;
    }
    let mut dw1: Vec<GoldilocksF> = Vec::new();
    dw1.push(GoldilocksF::one());
    let bytes_lkp = WfShapeLookup {
        lookup: WfLookup {
            d: WF_BYTE_BITS,
            mu: 0,
            live: 0,
            digit_weight: dw1,
            offset: GoldilocksF::from_u64(1u64 << (WF_BYTE_BITS - 1)),
            padding_key: GoldilocksF::zero(),
            parts: Vec::new(),
            first_bound: first_bound.clone(),
        },
        entries: b_entries,
        log_rows_apart: 1,
    };
    let mut dw2: Vec<GoldilocksF> = Vec::new();
    dw2.push(GoldilocksF::one());
    dw2.push(GoldilocksF::from_u64(WF_SECOND_DIGIT));
    let weights_lkp = WfShapeLookup {
        lookup: WfLookup {
            d: WF_WEIGHT_BITS,
            mu: 0,
            live: 0,
            digit_weight: dw2,
            offset: GoldilocksF::from_u64(1u64 << (WF_WEIGHT_BITS - 1)),
            padding_key: GoldilocksF::zero(),
            parts: Vec::new(),
            first_bound,
        },
        entries: w_entries,
        log_rows_apart: 0,
    };
    let mut lookups: Vec<WfShapeLookup> = Vec::new();
    lookups.push(bytes_lkp);
    lookups.push(weights_lkp);
    Some(WfShape {
        k_col,
        matrix_rows,
        lookups,
    })
}

fn wf_parts_of(entries: &[WfRun], log_places: u32, log_rows_apart: u32) -> u64 {
    let most = 1u64 << (log_places - log_rows_apart);
    let mut whole: u64 = 0;
    let mut left: u64 = 0;
    let mut i: usize = 0;
    while i < entries.len() {
        whole += entries[i].places / most;
        left += entries[i].places % most;
        whole += left / most;
        left %= most;
        i += 1;
    }
    whole + if left != 0 { 1 } else { 0 }
}

fn wf_cut(entries: &[WfRun], log_places: u32, log_rows_apart: u32) -> Vec<WfPart> {
    if log_places < log_rows_apart || log_places - log_rows_apart >= 63 || log_rows_apart > 20 {
        return Vec::new();
    }
    let most = 1u64 << (log_places - log_rows_apart);
    let mut cut: Vec<Vec<WfRun>> = Vec::new();
    let mut room: u64 = 0;
    let mut i: usize = 0;
    let mut cap_ok = true;
    while i < entries.len() && cap_ok {
        let mut r = entries[i];
        while r.places > 0 && cap_ok {
            if room == 0 {
                if cut.len() >= (WF_MOST_PARTS as usize) {
                    cap_ok = false;
                } else {
                    cut.push(Vec::new());
                    room = most;
                }
            }
            if cap_ok {
                let take = if room <= r.places { room } else { r.places };
                let last_idx = cut.len() - 1;
                cut[last_idx].push(WfRun {
                    first_place: most - room,
                    first_row: r.first_row,
                    places: take,
                    stride: r.stride,
                });
                r.first_row += take;
                r.places -= take;
                room -= take;
            }
        }
        i += 1;
    }
    if !cap_ok {
        return Vec::new();
    }
    let mut parts: Vec<WfPart> = Vec::new();
    let q_count = 1u64 << log_rows_apart;
    let mut ci: usize = 0;
    while ci < cut.len() {
        let mut runs: Vec<WfRun> = Vec::new();
        let mut q: u64 = 0;
        while q < q_count {
            let mut ri: usize = 0;
            while ri < cut[ci].len() {
                let r = cut[ci][ri];
                runs.push(WfRun {
                    first_place: q * most + r.first_place,
                    first_row: r.first_row + q * r.stride,
                    places: r.places,
                    stride: if log_rows_apart != 0 { 0 } else { r.stride },
                });
                ri += 1;
            }
            q += 1;
        }
        parts.push(WfPart { log_places, runs });
        ci += 1;
    }
    parts
}

fn wf_planes_of(parts: &[WfPart], k_col: u32) -> u32 {
    let mut planes: u32 = 2;
    let mut keys: u64 = 0;
    let mut i: usize = 0;
    while i < parts.len() {
        let s = parts[i].log_places + k_col;
        if s + 1 > planes {
            planes = s + 1;
        }
        let sh = if s < 62 { s } else { 62 };
        keys = keys.saturating_add(1u64 << sh);
        i += 1;
    }
    while planes < 63 && (keys >> planes) != 0 {
        planes += 1;
    }
    planes
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WfLines {
    pub k_col: u32,
    pub matrix_rows: u64,
    pub lookups: Vec<WfLookup>,
    pub group: GroupLine,
    pub masks_ride: bool,
    pub message_id: u32,
}

fn wf_lines_one(s: &WfShapeLookup, k_col: u32, part_log: u32) -> Option<WfLookup> {
    let mut l = s.lookup.clone();
    let raw_dw = s.lookup.digit_weight.len();
    let dw_len: u64 = if raw_dw >= 1 { raw_dw as u64 } else { 1 };
    let digits = ceil_log2(dw_len);
    if part_log < digits || part_log - digits < s.log_rows_apart {
        return None;
    }
    let lp = part_log - digits;
    if wf_parts_of(&s.entries, lp, s.log_rows_apart) > WF_MOST_PARTS {
        return None;
    }
    l.parts = wf_cut(&s.entries, lp, s.log_rows_apart);
    let planes = wf_planes_of(&l.parts, k_col);
    let cl = ceil_log2(planes as u64);
    l.mu = if cl >= 1 { cl } else { 1 };
    l.live = if planes == (1u32 << l.mu) { 0 } else { planes };
    Some(l)
}

pub fn wf_lines(shape: &WfShape, group: &GroupLine, part_log: u32) -> Option<WfLines> {
    let m_rows = if shape.matrix_rows >= 1 {
        shape.matrix_rows
    } else {
        1
    };
    if part_log > ceil_log2(m_rows) || part_log >= 63 {
        return None;
    }
    let mut lookups: Vec<WfLookup> = Vec::new();
    let mut i: usize = 0;
    let mut ok_flag = true;
    while i < shape.lookups.len() && ok_flag {
        match wf_lines_one(&shape.lookups[i], shape.k_col, part_log) {
            Some(l) => lookups.push(l),
            None => ok_flag = false,
        }
        i += 1;
    }
    if !ok_flag {
        return None;
    }
    Some(WfLines {
        k_col: shape.k_col,
        matrix_rows: shape.matrix_rows,
        lookups,
        group: group.clone(),
        masks_ride: true,
        message_id: 1,
    })
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WfSized {
    pub matrix: WfMatrix,
    pub x: WfPublic,
    pub test: TestSizes,
    pub pending: usize,
}

pub fn wf_message(x: &WfPublic) -> Vec<OracleNotice> {
    let mut m: Vec<OracleNotice> = Vec::new();
    m.push(x.message);
    if x.choice.masks_ride && x.stages.len() > 0 {
        m.push(fold_mask_notice(
            x.stages[0].mask_code,
            x.stages[0].h,
            x.message.leaf_class,
        ));
    }
    m
}

fn wf_lookup_basic_ok(lk: &WfLookup) -> bool {
    if lk.mu < 1 || lk.mu > 6 {
        return false;
    }
    if lk.live >= (1u32 << lk.mu) || lk.d < 1 || lk.d > 40 || lk.parts.len() == 0 {
        return false;
    }
    true
}

pub fn wf_sized(s: &Setting, l: &WfLines, codes: &mut Codes) -> Option<WfSized> {
    if l.lookups.len() == 0 {
        return None;
    }
    let mut pending: usize = 0;
    let mut i: usize = 0;
    let mut ok_lkp = true;
    while i < l.lookups.len() && ok_lkp {
        if !wf_lookup_basic_ok(&l.lookups[i]) {
            ok_lkp = false;
        } else {
            pending = pending.saturating_add(l.lookups[i].parts.len());
        }
        i += 1;
    }
    if !ok_lkp {
        return None;
    }
    let ell = 1u64 << l.group.log_ell;
    let ell_zk = 1u64 << l.group.mask_log_ell;
    if ell_zk <= (s.samples as u64) {
        return None;
    }
    let mut x = WfPublic {
        lookups: l.lookups.clone(),
        message: OracleNotice {
            shape: OracleSpec {
                code: NONE_ID,
                mask_code: NONE_ID,
                main_rows: 0,
                main_deg: 1,
                mask_rows: 0,
                answers: s.samples,
            },
            leaf_class: 0,
        },
        message_id: l.message_id,
        stages: Vec::new(),
        choice: IoppChoice {
            masks_ride: l.masks_ride,
        },
    };
    let blocks = wf_layout(&x, ell);
    if blocks.len() == 0 || (1u64 << blocks[0].bits) > ell {
        return None;
    }
    x.message.shape.main_rows = (blocks[blocks.len() - 1].row + 1) as usize;
    let own_m = wf_own_masks(&x.lookups, l.k_col);
    let m_rows = mask_rows_for(own_m, ell_zk, s.samples);
    if m_rows == 0 {
        return None;
    }
    x.message.shape.mask_rows = m_rows;
    let (k, h) = lin_group_bits(&[x.message.shape]);
    let mut test = TestSizes::empty();
    test.group = shape_of_group_line(&l.group, k, false);
    test.group.h = h;
    let load = GroupLoad {
        cube_bits: stage_cube_bits(&test.group),
        messages: 1,
        batched_rows: wf_rows_batched(&x, l.k_col),
    };
    if !solve_group_once(s, Scope::Once, &load, &mut test) {
        return None;
    }
    test.stages = try_opt!(solve_stages(
        s,
        Scope::Once,
        &test.group,
        test.t,
        &l.group.stages
    ));
    x.stages = iopp_stages_into_codes(&test.stages, codes);
    if x.stages.len() == 0 {
        return None;
    }
    x.message.shape.code = x.stages[0].code;
    x.message.shape.mask_code = x.stages[0].mask_code;
    let matrix = WfMatrix {
        k_col: l.k_col,
        rows: l.matrix_rows,
    };
    if wf_fault(codes, &x, &matrix) {
        return None;
    }
    Some(WfSized {
        matrix,
        x,
        test,
        pending,
    })
}

pub fn wf_plan(p: &mut Plan, codes: &Codes, z: &WfSized) {
    let msg = wf_message(&z.x);
    let trees = match tree_sizes(p, codes, &msg) {
        Some(t) => t,
        None => {
            p.refuse();
            return;
        }
    };
    let ss = [SampleSize::one(
        z.x.message.shape.cube_bits(codes),
        z.test.stages[0].g,
    )];
    plan_send(p, &ss, trees.len() as u32, true);
    let mut i: usize = 0;
    while i < z.x.lookups.len() {
        let lk = &z.x.lookups[i];
        let mut pbits: Vec<u32> = Vec::new();
        let mut pi: usize = 0;
        while pi < lk.parts.len() {
            pbits.push(lk.parts[pi].log_places + z.matrix.k_col);
            pi += 1;
        }
        plan_lookup_wf(p, lk.d, lk.mu, lk.live, &pbits);
        i += 1;
    }
    if iopp_sized_fault(codes, &z.x.stages, &z.test.stages) {
        p.refuse();
        return;
    }
    let rows = wf_rows_batched(&z.x, z.matrix.k_col);
    plan_iopp(
        p,
        &z.test.stages,
        &trees,
        rows,
        if z.x.choice.masks_ride { 0 } else { 1 },
        z.x.choice.masks_ride,
    );
    plan_member_rows(p, z.pending as u64, z.matrix.k_col);
}

// ---- Request Frame (`req_frame`, `req_groups`, `req_load`, `req_plan`, `req_layout_fault`) ----

#[derive(Clone, Copy)]
struct AliveMsg {
    shape: OracleSpec,
    leaf_class: u32,
    left: u32,
    born: BornPlace,
}

pub fn req_groups(s: &ReqShape) -> Vec<ReqGroup> {
    let mut alive: Vec<AliveMsg> = Vec::new();
    let total = s.link.len() + 1;
    let mut groups: Vec<ReqGroup> = Vec::new();
    let mut l: usize = 0;
    while l < total {
        let mut main: u64 = 0;
        let mut mask: u64 = 0;
        let mut target_shape = OracleSpec::empty();
        if l > 0 {
            target_shape = OracleSpec {
                code: s.code,
                mask_code: NONE_ID,
                main_rows: 2,
                main_deg: E_DEGREE,
                mask_rows: 0,
                answers: s.answers,
            };
            main += 2;
        }
        let mut kept: Vec<KeptTarget> = Vec::new();
        let mut born: Vec<BornPlace> = Vec::new();
        let mut still: Vec<AliveMsg> = Vec::new();
        let mut ai: usize = 0;
        while ai < alive.len() {
            let a = alive[ai];
            let kept_again = a.left > 1;
            kept.push(KeptTarget {
                shape: a.shape,
                leaf_class: a.leaf_class,
                kept_again,
            });
            born.push(a.born);
            if kept_again {
                still.push(AliveMsg {
                    shape: a.shape,
                    leaf_class: a.leaf_class,
                    left: a.left - 1,
                    born: a.born,
                });
            } else if a.shape.main_rows > 0 {
                main += pow2_at_least(a.shape.main_rows as u64);
            }
            ai += 1;
        }
        alive = still;
        if l < s.link.len() {
            let mut mi: usize = 0;
            while mi < s.link[l].messages.len() {
                let m = &s.link[l].messages[mi];
                if m.life > 0 {
                    alive.push(AliveMsg {
                        shape: m.shape,
                        leaf_class: m.leaf_class,
                        left: m.life,
                        born: BornPlace { link: l, msg: mi },
                    });
                } else if m.shape.main_rows > 0 {
                    main += pow2_at_least(m.shape.main_rows as u64);
                }
                if m.shape.mask_rows > 0 {
                    mask += pow2_at_least(m.shape.mask_rows as u64);
                }
                mi += 1;
            }
        }
        let h = ceil_log2(mask);
        let cm = ceil_log2(main);
        let mut k = if cm >= h { cm } else { h };
        if k < 1 {
            k = 1;
        }
        groups.push(ReqGroup {
            k,
            h,
            target: SwitchTarget {
                shape: target_shape,
                leaf_class: 0,
                kept,
            },
            born,
        });
        l += 1;
    }
    groups
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ReqLoad {
    pub k: u32,
    pub slots: u64,
    pub cube_bits: u32,
    pub rows: u64,
    pub rows_a_draw: u64,
}

fn oracle_cube_from_logs(o: &OracleSpec, log_ell: u32, log_ell_zk: u32) -> u32 {
    let main = if o.main_rows > 0 {
        ceil_log2(o.main_rows as u64) + log_ell
    } else {
        0
    };
    let mask = if o.mask_rows > 0 {
        ceil_log2(o.mask_rows as u64) + log_ell_zk
    } else {
        0
    };
    if o.main_rows > 0 && o.mask_rows > 0 {
        let mx = if main >= mask { main } else { mask };
        mx + 1
    } else {
        main + mask
    }
}

fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

fn max_u32(a: u32, b: u32) -> u32 {
    if a > b { a } else { b }
}

pub fn req_load(
    s: &ReqShape,
    log_ell: u32,
    log_ell_zk: u32,
    open_rows: &[u64],
) -> ReqLoad {
    let groups = req_groups(s);
    let mut load = ReqLoad {
        k: 0,
        slots: 1,
        cube_bits: 0,
        rows: 0,
        rows_a_draw: 0,
    };
    let mut ai: usize = 0;
    while ai < s.at_start.len() {
        let cb = oracle_cube_from_logs(&s.at_start[ai].shape, log_ell, log_ell_zk);
        load.cube_bits = max_u32(load.cube_bits, cb);
        ai += 1;
    }
    let mut l: usize = 0;
    while l < groups.len() {
        let mut rows = if l < s.link.len() { open_rows[l] } else { 0 };
        let mut kept_before: u64 = 0;
        let mut kept_here: u64 = 0;
        if l > 0 {
            rows += 1 + (s.answers as u64);
            let cb = oracle_cube_from_logs(&groups[l].target.shape, log_ell, log_ell_zk);
            load.cube_bits = max_u32(load.cube_bits, cb);
        }
        let mut ki: usize = 0;
        while ki < groups[l].target.kept.len() {
            let kt = &groups[l].target.kept[ki];
            rows += 2 * (kt.shape.answers as u64);
            kept_before += kt.shape.main_rows as u64;
            ki += 1;
        }
        if l < s.link.len() {
            let mut max_cb = load.cube_bits;
            let mut mi: usize = 0;
            while mi < s.link[l].messages.len() {
                let m_shape = s.link[l].messages[mi].shape;
                rows += m_shape.answers as u64;
                let cb = oracle_cube_from_logs(&m_shape, log_ell, log_ell_zk);
                max_cb = max_u32(max_cb, cb);
                mi += 1;
            }
            load.cube_bits = max_cb;
        }
        if l + 1 < groups.len() {
            let mut kj: usize = 0;
            while kj < groups[l + 1].target.kept.len() {
                kept_here += groups[l + 1].target.kept[kj].shape.main_rows as u64;
                kj += 1;
            }
        }
        load.k = max_u32(load.k, groups[l].k);
        let sl = pow2_at_least(1 + kept_here);
        load.slots = max_u64(load.slots, sl);
        load.rows = max_u64(load.rows, rows);
        if l > 0 {
            let rad = 3 + kept_before;
            load.rows_a_draw = max_u64(load.rows_a_draw, rad);
        }
        l += 1;
    }
    load
}

fn deg_for_cls(cls: u8) -> usize {
    if cls == b'W' {
        E_DEGREE
    } else {
        1
    }
}

fn mask_rows_for_first(sent_len: usize) -> usize {
    if sent_len == 0 {
        1
    } else {
        0
    }
}

fn req_frame_group_checks(
    g: crate::params::LayoutGroup,
    links: &[FrameLink],
    msg_idx: &[Vec<Vec<usize>>],
    shape: &ReqShape,
) -> Option<usize> {
    let gl = g.link as usize;
    let gm = g.moment as usize;
    let gg = g.group as usize;
    if gl >= links.len() || gm >= links[gl].moment.len() {
        return None;
    }
    if gg != msg_idx[gl][gm].len() {
        return None;
    }
    let sent_len = shape.link[gl].messages.len();
    if sent_len > 0 && shape.link[gl].messages[sent_len - 1].moment > g.moment {
        return None;
    }
    if gl + 1 < links.len() && shape.link[gl + 1].messages.len() > 0 {
        return None;
    }
    if sent_len == 0 && g.life > 0 {
        return None;
    }
    if g.rows == 0 || (g.rows as usize) > REQ_MOST_ROWS {
        return None;
    }
    if g.life > 0 && (g.moment != 0 || (gl as u64).saturating_add(g.life as u64) >= (links.len() as u64)) {
        return None;
    }
    Some(sent_len)
}

fn req_frame_add_group(
    g: crate::params::LayoutGroup,
    links: &[FrameLink],
    answers: u32,
    msg_idx: &mut Vec<Vec<Vec<usize>>>,
    shape: &mut ReqShape,
) -> bool {
    let sent_len = match req_frame_group_checks(g, links, msg_idx, shape) {
        Some(n) => n,
        None => return false,
    };
    let gl = g.link as usize;
    let gm = g.moment as usize;
    let m = ReqMessage {
        shape: OracleSpec {
            code: 0,
            mask_code: 0,
            main_rows: g.rows as usize,
            main_deg: deg_for_cls(g.cls),
            mask_rows: mask_rows_for_first(sent_len),
            answers,
        },
        leaf_class: 0,
        moment: g.moment,
        life: g.life,
    };
    msg_idx[gl][gm].push(sent_len);
    shape.link[gl].messages.push(m);
    true
}

fn req_frame_check_block_bounds(
    b: crate::params::LayoutBlock,
    links: &[FrameLink],
    msg_idx: &[Vec<Vec<usize>>],
) -> Option<usize> {
    let bl = b.link as usize;
    let bm = b.moment as usize;
    let bg = b.group as usize;
    let ba = b.array as usize;
    if bl >= links.len() || bm >= links[bl].moment.len() {
        return None;
    }
    if bg >= msg_idx[bl][bm].len() || ba >= links[bl].moment[bm].len() {
        return None;
    }
    Some(msg_idx[bl][bm][bg])
}

fn req_frame_ensure_array(
    bl: usize,
    bm: usize,
    ba: usize,
    m_id: usize,
    links: &[FrameLink],
    shape: &ReqShape,
    arr_idx: &mut Vec<Vec<Vec<usize>>>,
    layout: &mut ReqLayout,
) -> Option<usize> {
    let cur = arr_idx[bl][bm][ba];
    if cur != usize::MAX {
        return Some(cur);
    }
    let fa = links[bl].moment[bm][ba];
    let rm = shape.link[bl].messages[m_id];
    let deg_is_e = rm.shape.main_deg == E_DEGREE;
    if deg_is_e != fa.over_e || rm.life < fa.life {
        return None;
    }
    let at = layout.link[bl].len();
    arr_idx[bl][bm][ba] = at;
    layout.link[bl].push(ReqArray {
        name: fa.name,
        message: m_id,
        laid: LaidMatrix {
            size_i: fa.rows,
            size_c: fa.columns,
            blocks: Vec::new(),
        },
    });
    Some(at)
}

fn req_frame_add_block(
    b: crate::params::LayoutBlock,
    links: &[FrameLink],
    msg_idx: &[Vec<Vec<usize>>],
    shape: &ReqShape,
    arr_idx: &mut Vec<Vec<Vec<usize>>>,
    layout: &mut ReqLayout,
) -> bool {
    let m_id = match req_frame_check_block_bounds(b, links, msg_idx) {
        Some(v) => v,
        None => return false,
    };
    let bl = b.link as usize;
    let bm = b.moment as usize;
    let ba = b.array as usize;
    let at = match req_frame_ensure_array(bl, bm, ba, m_id, links, shape, arr_idx, layout) {
        Some(v) => v,
        None => return false,
    };
    if layout.link[bl][at].message != m_id {
        return false;
    }
    layout.link[bl][at].laid.blocks.push(b.at);
    true
}

fn make_usize_vec(val: usize, n: usize) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        v.push(val);
        i += 1;
    }
    v
}

pub fn req_frame(
    links: &[FrameLink],
    file: &LayoutLines,
    answers: u32,
) -> Option<(ReqShape, ReqLayout)> {
    let mut shape = ReqShape {
        code: 0,
        mask_code: 0,
        link: Vec::new(),
        at_start: Vec::new(),
        answers,
        last: Vec::new(),
        choice: IoppChoice { masks_ride: true },
    };
    let mut layout = ReqLayout { link: Vec::new() };
    let mut msg_idx: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut arr_idx: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut li: usize = 0;
    while li < links.len() {
        shape.link.push(ReqLink {
            messages: Vec::new(),
            plain: 0,
        });
        layout.link.push(Vec::new());
        let nm = links[li].moment.len();
        let mut m_vec: Vec<Vec<usize>> = Vec::new();
        let mut a_vec: Vec<Vec<usize>> = Vec::new();
        let mut mi: usize = 0;
        while mi < nm {
            m_vec.push(Vec::new());
            a_vec.push(make_usize_vec(usize::MAX, links[li].moment[mi].len()));
            mi += 1;
        }
        msg_idx.push(m_vec);
        arr_idx.push(a_vec);
        li += 1;
    }

    let mut gi: usize = 0;
    let mut ok_flag = true;
    while gi < file.groups.len() && ok_flag {
        ok_flag = req_frame_add_group(
            file.groups[gi],
            links,
            answers,
            &mut msg_idx,
            &mut shape,
        );
        gi += 1;
    }
    if !ok_flag {
        return None;
    }

    let mut bi: usize = 0;
    while bi < file.blocks.len() && ok_flag {
        ok_flag = req_frame_add_block(
            file.blocks[bi],
            links,
            &msg_idx,
            &shape,
            &mut arr_idx,
            &mut layout,
        );
        bi += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut l_chk: usize = 0;
    while l_chk < links.len() && ok_flag {
        let mut m_chk: usize = 0;
        while m_chk < arr_idx[l_chk].len() && ok_flag {
            let mut a_chk: usize = 0;
            while a_chk < arr_idx[l_chk][m_chk].len() && ok_flag {
                if arr_idx[l_chk][m_chk][a_chk] == usize::MAX {
                    ok_flag = false;
                }
                a_chk += 1;
            }
            m_chk += 1;
        }
        l_chk += 1;
    }
    if ok_flag {
        Some((shape, layout))
    } else {
        None
    }
}

fn aligned_ok(first: u64, bits: u32) -> bool {
    bits < 48 && (first >> 48) == 0 && ((first >> bits) << bits) == first
}

fn ranges_meet(a: u64, a_bits: u32, b: u64, b_bits: u32) -> bool {
    if a_bits >= 64 || b_bits >= 64 {
        return true;
    }
    a < b.saturating_add(1u64 << b_bits) && b < a.saturating_add(1u64 << a_bits)
}

pub fn laid_block_ok(b: &LaidBlock, table_row_bits: u32, table_place_bits: u32) -> bool {
    if table_row_bits >= 48 || table_place_bits >= 48 {
        return false;
    }
    b.row_bits.saturating_add(b.place_bits) == b.bits_i.saturating_add(b.bits_c)
        && b.row_bits <= table_row_bits
        && b.place_bits <= table_place_bits
        && aligned_ok(b.first_i, b.bits_i)
        && aligned_ok(b.first_c, b.bits_c)
        && aligned_ok(b.first_row, b.row_bits)
        && aligned_ok(b.first_place, b.place_bits)
        && (b.first_row >> table_row_bits) == 0
        && (b.first_place >> table_place_bits) == 0
}

fn check_one_laid_matrix(
    m: &LaidMatrix,
    row_bits: u32,
    place_bits: u32,
    main_rows: u64,
    pads: &[crate::iop::iopp::PadPlace],
    all: &mut Vec<LaidBlock>,
) -> bool {
    if m.size_i == 0 || m.size_c == 0 || m.blocks.len() == 0 || row_bits >= 48 || place_bits >= 48 {
        return false;
    }
    let mut covered: u128 = 0;
    let mut x: usize = 0;
    let mut ok_flag = true;
    while x < m.blocks.len() && ok_flag {
        let b = m.blocks[x];
        if !laid_block_ok(&b, row_bits, place_bits) {
            ok_flag = false;
        } else if b.first_i.saturating_add(1u64 << b.bits_i) > m.size_i
            || b.first_c.saturating_add(1u64 << b.bits_c) > m.size_c
            || b.first_row.saturating_add(1u64 << b.row_bits) > main_rows
        {
            ok_flag = false;
        }
        if ok_flag {
            let mut y: usize = 0;
            while y < x && ok_flag {
                let by = m.blocks[y];
                if ranges_meet(b.first_i, b.bits_i, by.first_i, by.bits_i)
                    && ranges_meet(b.first_c, b.bits_c, by.first_c, by.bits_c)
                {
                    ok_flag = false;
                }
                y += 1;
            }
        }
        if ok_flag {
            let mut pi: usize = 0;
            while pi < pads.len() && ok_flag {
                let p = pads[pi];
                let is_main = match p.part {
                    OraclePart::Main => true,
                    OraclePart::Mask => false,
                };
                if is_main {
                    let row = p.index & ((1u64 << row_bits) - 1);
                    let place = p.index >> row_bits;
                    if row >= b.first_row
                        && row < b.first_row.saturating_add(1u64 << b.row_bits)
                        && place >= b.first_place
                        && place < b.first_place.saturating_add(1u64 << b.place_bits)
                    {
                        ok_flag = false;
                    }
                }
                pi += 1;
            }
        }
        if ok_flag {
            let area_bits = b.bits_i + b.bits_c;
            if area_bits >= 127 {
                ok_flag = false;
            } else {
                covered = covered.saturating_add(1u128 << area_bits);
                all.push(b);
            }
        }
        x += 1;
    }
    ok_flag && covered == (m.size_i as u128) * (m.size_c as u128)
}

fn check_one_laid_if_match(
    arr: &ReqArray,
    msg_idx: usize,
    row_bits: u32,
    place_bits: u32,
    main_rows: u64,
    pads: &[crate::iop::iopp::PadPlace],
    all: &mut Vec<LaidBlock>,
) -> bool {
    if arr.message != msg_idx {
        return true;
    }
    check_one_laid_matrix(&arr.laid, row_bits, place_bits, main_rows, pads, all)
}

fn laid_matrices_ok(
    arrs: &[ReqArray],
    msg_idx: usize,
    row_bits: u32,
    place_bits: u32,
    main_rows: u64,
    pads: &[crate::iop::iopp::PadPlace],
) -> bool {
    let mut all: Vec<LaidBlock> = Vec::new();
    let mut mi: usize = 0;
    let mut ok_flag = true;
    while mi < arrs.len() && ok_flag {
        ok_flag = check_one_laid_if_match(
            &arrs[mi],
            msg_idx,
            row_bits,
            place_bits,
            main_rows,
            pads,
            &mut all,
        );
        mi += 1;
    }
    let mut x: usize = 0;
    while x < all.len() && ok_flag {
        let mut y: usize = 0;
        while y < x && ok_flag {
            if ranges_meet(all[x].first_row, all[x].row_bits, all[y].first_row, all[y].row_bits)
                && ranges_meet(
                    all[x].first_place,
                    all[x].place_bits,
                    all[y].first_place,
                    all[y].place_bits,
                )
            {
                ok_flag = false;
            }
            y += 1;
        }
        x += 1;
    }
    ok_flag
}

pub fn req_layout_valid(codes: &Codes, s: &ReqShape, layout: &ReqLayout) -> bool {
    if layout.link.len() != s.link.len() {
        return false;
    }
    let mut l: usize = 0;
    let mut ok_flag = true;
    while l < s.link.len() && ok_flag {
        let messages = &s.link[l].messages;
        let arrs = &layout.link[l];
        let mut a: usize = 0;
        while a < arrs.len() && ok_flag {
            if arrs[a].message >= messages.len() {
                ok_flag = false;
            }
            let mut b: usize = 0;
            while b < a && ok_flag {
                if arrs[a].name.eq_name(&arrs[b].name) {
                    ok_flag = false;
                }
                b += 1;
            }
            a += 1;
        }
        let mut m: usize = 0;
        while m < messages.len() && ok_flag {
            let mut has_any = false;
            let mut ai: usize = 0;
            while ai < arrs.len() {
                if arrs[ai].message == m {
                    has_any = true;
                }
                ai += 1;
            }
            if has_any {
                let o = &messages[m].shape;
                if o.main_rows == 0 || (o.code as usize) >= codes.base.len() {
                    ok_flag = false;
                } else {
                    let row_bits = ceil_log2(o.main_rows as u64);
                    let place_bits = codes.base[o.code as usize].log_ell();
                    let os_opt = o.to_oracle_shape(codes);
                    match os_opt {
                        Some(os) => {
                            let pads_opt = send_pad(&os);
                            match pads_opt {
                                Some(pads) => {
                                    if !laid_matrices_ok(
                                        arrs,
                                        m,
                                        row_bits,
                                        place_bits,
                                        o.main_rows as u64,
                                        &pads,
                                    ) {
                                        ok_flag = false;
                                    }
                                }
                                None => {
                                    ok_flag = false;
                                }
                            }
                        }
                        None => {
                            ok_flag = false;
                        }
                    }
                }
            }
            m += 1;
        }
        l += 1;
    }
    ok_flag
}

// ---- Protocol Shape Fault Checkers (bit-faithful to C++ blocks/iop/{iopp,foldeq,lin,link,wf,req}.h,
//      blocks/frame/{key_fixed,hiding_conditions}.h) ----

pub fn fold_mask_columns(k: u32, h: u32) -> u64 {
    sat_mul_u64(2, k as u64)
        .saturating_add(1)
        .saturating_sub(h as u64)
}

fn is_pow2_u64(x: u64) -> bool {
    x != 0 && (x & (x - 1)) == 0
}

fn shl_u64_checked(x: u64, shift: u32) -> Option<u64> {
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

pub fn oracle_spec_public_fault(s: &OracleSpec) -> bool {
    if s.main_rows == 0 && s.mask_rows == 0 {
        return true;
    }
    if s.main_rows > 0 && s.main_deg != 1 && s.main_deg != E_DEGREE {
        return true;
    }
    if (s.answers as usize) > crate::iop::iopp::MAX_SEND_ANSWERS {
        return true;
    }
    false
}

pub fn vector_room(codes: &Codes, s: &OracleSpec, rows_high: bool) -> u64 {
    if s.main_rows == 0 || (s.code as usize) >= codes.base.len() {
        return 0;
    }
    let row_bits = ceil_log2(s.main_rows as u64);
    let place_bits = codes.base[s.code as usize].log_ell();
    if !rows_high {
        if row_bits >= 63 || (s.main_rows as u64) != (1u64 << row_bits) {
            return 0;
        }
    }
    let total_bits = row_bits.saturating_add(place_bits);
    if total_bits > 60 {
        return 0;
    }
    let mut room = match shl_u64_checked(s.main_rows as u64, place_bits) {
        Some(v) => v,
        None => return 0,
    };
    if s.answers > 0 {
        let os = match s.to_oracle_shape(codes) {
            Some(v) => v,
            None => return 0,
        };
        let pads = match send_pad(&os) {
            Some(v) => v,
            None => return 0,
        };
        let row_mask = (1u64 << row_bits) - 1;
        let mut i: usize = 0;
        while i < pads.len() {
            let is_main = match pads[i].part {
                OraclePart::Main => true,
                OraclePart::Mask => false,
            };
            if is_main {
                let idx = pads[i].index;
                let entry = if rows_high {
                    let hi = (idx & row_mask) << place_bits;
                    (idx >> row_bits) | hi
                } else {
                    idx
                };
                if entry < room {
                    room = entry;
                }
            }
            i += 1;
        }
    }
    room
}

fn iopp_stage_pair_fault(
    codes: &Codes,
    prev: IoppStageSpec,
    cur: IoppStageSpec,
    answers: u32,
) -> bool {
    let c = codes.base[cur.code as usize];
    let zk = codes.mask[cur.mask_code as usize];
    let pc = codes.base[prev.code as usize];
    let pzk = codes.mask[prev.mask_code as usize];
    let lhs = match shl_u64_checked(c.ell, cur.k) {
        Some(v) => v,
        None => return true,
    };
    if lhs != pc.ell {
        return true;
    }
    let room = match shl_u64_checked(zk.ell, cur.h) {
        Some(v) => v,
        None => return true,
    };
    let carried = sat_mul_u64(2, pzk.ell)
        .saturating_add(pc.r)
        .saturating_add(sat_mul_u64(2, pzk.r));
    if room < carried.saturating_add(answers as u64) {
        return true;
    }
    (answers as u64) > zk.ell
}

fn iopp_one_stage_fault(
    codes: &Codes,
    st: &[IoppStageSpec],
    i: usize,
    answers: u32,
) -> bool {
    let s = st[i];
    if (s.code as usize) >= codes.base.len() || (s.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    let c = codes.base[s.code as usize];
    let zk = codes.mask[s.mask_code as usize];
    if !c.is_valid() || !zk.is_valid() || !is_pow2_u64(c.ell) || !is_pow2_u64(zk.ell) {
        return true;
    }
    if !mask_fits(c, zk) || s.k > CODE_MOST_LOG_N || s.h > s.k {
        return true;
    }
    if i + 1 < st.len() {
        if s.k < 1 || zk.ell < fold_mask_columns(s.k, s.h) {
            return true;
        }
    } else if s.k != 0 {
        return true;
    }
    if i > 0 {
        return iopp_stage_pair_fault(codes, st[i - 1], s, answers);
    }
    false
}

/// Exact counterpart of `blk::iopp_fault` (`blocks/iop/iopp.h:84-116`).
pub fn iopp_fault(codes: &Codes, st: &[IoppStageSpec], answers: u32) -> bool {
    if st.len() < 2 || answers < 1 {
        return true;
    }
    let mut i: usize = 0;
    let mut fault = false;
    while i < st.len() && !fault {
        if iopp_one_stage_fault(codes, st, i, answers) {
            fault = true;
        }
        i += 1;
    }
    fault
}

fn same_code_as_size(run: &Code, priced: &CodeSize) -> bool {
    run.log_n == priced.log_n && run.ell == priced.ell && run.r == priced.r
}

fn iopp_one_sized_fault(codes: &Codes, s: IoppStageSpec, g: GroupSize) -> bool {
    if (s.code as usize) >= codes.base.len() || (s.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    if s.k != g.k || s.h != g.h {
        return true;
    }
    !same_code_as_size(&codes.base[s.code as usize], &g.main)
        || !same_code_as_size(&codes.mask[s.mask_code as usize], &g.mask)
}

/// Exact counterpart of `blk::iopp_sized_fault` (`blocks/iop/iopp.h:140-150`).
pub fn iopp_sized_fault(codes: &Codes, stages: &[IoppStageSpec], solved: &[Stage]) -> bool {
    if stages.len() != solved.len() {
        return true;
    }
    let mut i: usize = 0;
    let mut fault = false;
    while i < stages.len() && !fault {
        let f_i = iopp_one_sized_fault(codes, stages[i], solved[i].g);
        if f_i {
            fault = true;
        }
        i += 1;
    }
    fault
}

/// Exact counterpart of `blk::foldeq_fault` (`blocks/iop/foldeq.h:609-623`).
pub fn foldeq_fault(codes: &Codes, s: &FoldeqShape) -> bool {
    match s.index.validate() {
        Ok(()) => {}
        Err(_) => return true,
    }
    if oracle_spec_public_fault(&s.u) {
        return true;
    }
    if s.u.main_rows == 0 || s.u.main_deg != E_DEGREE || s.u.answers < 1 || s.columns < 1 {
        return true;
    }
    if (s.u.code as usize) >= codes.base.len() {
        return true;
    }
    s.entries() > vector_room(codes, &s.u, s.rows_high)
}

fn lin_split_spec_fault(needed: bool, o: &OracleSpec, mask_code: u32) -> bool {
    if !needed {
        return false;
    }
    o.main_rows != 0 || o.mask_rows == 0 || o.answers < 1 || o.mask_code != mask_code
}

fn lin_public_fault(s: &LinShape) -> bool {
    if s.matrix_rows < 1 || s.k_lo > 30 || s.k_row() > 30 || s.k_col() > 60 {
        return true;
    }
    let rows_needed = match shl_u64_checked(s.matrix_rows, s.k_lo) {
        Some(v) => v,
        None => return true,
    };
    if rows_needed > s.fold.index.plain() {
        return true;
    }
    if oracle_spec_public_fault(&s.omega)
        || s.omega.main_rows == 0
        || s.omega.main_deg != E_DEGREE
        || s.omega.answers < 1
    {
        return true;
    }
    if oracle_spec_public_fault(&s.w)
        || s.w.main_rows == 0
        || s.w.main_deg != E_DEGREE
        || s.w.answers < 1
    {
        return true;
    }
    if s.fold.u.mask_rows > 0 && s.fold.u.mask_code != s.shared_mask_code {
        return true;
    }
    if s.w.mask_rows > 0 && s.w.mask_code != s.own_mask_code {
        return true;
    }
    if s.omega.mask_rows > 0 {
        return true;
    }
    if s.shared_split_needed() && s.omega_leaf_class == s.shared_split_leaf_class {
        return true;
    }
    if s.own_split_needed() && s.w_leaf_class == s.own_split_leaf_class {
        return true;
    }
    if lin_split_spec_fault(s.shared_split_needed(), &s.shared_split, s.shared_mask_code)
        || lin_split_spec_fault(s.own_split_needed(), &s.own_split, s.own_mask_code)
    {
        return true;
    }
    false
}

/// Exact counterpart of `blk::lin_fault` (`blocks/iop/lin.h:99-131`) plus IOPP stage validation.
pub fn lin_fault(codes: &Codes, s: &LinShape) -> bool {
    if lin_public_fault(s) || foldeq_fault(codes, &s.fold) {
        return true;
    }
    if (s.omega.code as usize) >= codes.base.len()
        || (s.w.code as usize) >= codes.base.len()
        || (s.shared_mask_code as usize) >= codes.mask.len()
        || (s.own_mask_code as usize) >= codes.mask.len()
    {
        return true;
    }
    if s.matrix_rows > vector_room(codes, &s.omega, s.omega_rows_high) {
        return true;
    }
    let w_cols = match shl_u64_checked(1, s.k_col()) {
        Some(v) => v,
        None => return true,
    };
    if w_cols > vector_room(codes, &s.w, s.w_rows_high) {
        return true;
    }
    if iopp_fault(codes, &s.test_u, s.fold.u.answers) {
        return true;
    }
    if s.shared_split_needed() && iopp_fault(codes, &s.test_omega, s.omega.answers) {
        return true;
    }
    if iopp_fault(codes, &s.test_own, s.w.answers) {
        return true;
    }
    if s.own_split_needed() && iopp_fault(codes, &s.test_own_omega, s.omega.answers) {
        return true;
    }
    false
}

/// Exact counterpart of `blk::link_fault` (`blocks/iop/link.h:114-130`).
pub fn link_fault(codes: &Codes, s: &LinkShape, samples: u32) -> bool {
    match s.table.validate() {
        Ok(()) => {}
        Err(_) => return true,
    }
    if s.columns_first < 1 || s.columns_further < 1 || s.rows < 1 || s.later.len() == 0 {
        return true;
    }
    if foldeq_fault(codes, &s.side(false, samples)) {
        return true;
    }
    if (s.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    let st = s.test();
    iopp_fault(codes, &st, samples)
}

#[derive(Clone, Copy)]
struct WfStretch {
    start: u64,
    end: u64,
}

fn wf_part_public_fault(p: &WfPart) -> bool {
    if p.log_places > 40 {
        return true;
    }
    let limit = 1u64 << p.log_places;
    let mut upto: u64 = 0;
    let mut i: usize = 0;
    let mut fault = false;
    while i < p.runs.len() && !fault {
        let r = p.runs[i];
        if r.places < 1 || r.first_place < upto || r.first_place >= limit {
            fault = true;
        } else if r.places > limit - r.first_place {
            fault = true;
        } else {
            upto = r.first_place + r.places;
        }
        i += 1;
    }
    fault || upto == 0
}

fn wf_lookup_public_fault(l: &WfLookup) -> bool {
    let mu_cap = if l.mu <= 6 { l.mu } else { 6 };
    let planes = if l.live != 0 {
        l.live
    } else {
        1u32 << mu_cap
    };
    if l.mu < 1
        || l.mu > 6
        || l.live >= (1u32 << l.mu)
        || planes < 2
        || planes > 62
        || l.d < 1
        || l.d.saturating_add(planes) >= 64
    {
        return true;
    }
    if l.digit_weight.len() == 0 || l.parts.len() == 0 {
        return true;
    }
    let mut fault = false;
    let mut i: usize = 0;
    while i < l.digit_weight.len() && !fault {
        if l.digit_weight[i].0 == 0 {
            fault = true;
        }
        i += 1;
    }
    if fault || (l.padding_key.0 >> l.d) != 0 {
        return true;
    }
    let mut a: usize = 0;
    while a < l.first_bound.len() && !fault {
        let mut b: usize = 0;
        while b < a && !fault {
            if l.first_bound[a] == l.first_bound[b] {
                fault = true;
            }
            b += 1;
        }
        a += 1;
    }
    let mut pi: usize = 0;
    let single_digit = l.digit_weight.len() == 1;
    while pi < l.parts.len() && !fault {
        if wf_part_public_fault(&l.parts[pi]) {
            fault = true;
        } else {
            let mut ri: usize = 0;
            while ri < l.parts[pi].runs.len() && !fault {
                let stride = l.parts[pi].runs[ri].stride;
                if single_digit && stride != 0 {
                    fault = true;
                } else if !single_digit && stride == 0 {
                    fault = true;
                }
                ri += 1;
            }
        }
        pi += 1;
    }
    fault
}

fn wf_public_head_fault(s: OracleSpec, n_lookups: usize) -> bool {
    n_lookups == 0 || s.main_rows == 0 || s.mask_rows == 0 || s.main_deg != 1 || s.answers < 1
}

pub fn wf_public_fault(x: &WfPublic) -> bool {
    if wf_public_head_fault(x.message.shape, x.lookups.len()) {
        return true;
    }
    let mut i: usize = 0;
    let mut fault = false;
    while i < x.lookups.len() && !fault {
        let f_i = wf_lookup_public_fault(&x.lookups[i]);
        if f_i {
            fault = true;
        }
        i += 1;
    }
    fault
}

pub fn wf_covers_all_rows(x: &WfPublic, lookup: usize, m: &WfMatrix) -> bool {
    if lookup >= x.lookups.len() {
        return false;
    }
    let l = &x.lookups[lookup];
    if l.digit_weight.len() != 1 || l.digit_weight[0].0 != 1 {
        return false;
    }
    let mut stretch: Vec<WfStretch> = Vec::new();
    let mut pi: usize = 0;
    while pi < l.parts.len() {
        let mut ri: usize = 0;
        while ri < l.parts[pi].runs.len() {
            let r = l.parts[pi].runs[ri];
            stretch.push(WfStretch {
                start: r.first_row,
                end: r.first_row.saturating_add(r.places),
            });
            ri += 1;
        }
        pi += 1;
    }
    // Insertion sort by (start, end)
    let mut idx: usize = 1;
    while idx < stretch.len() {
        let cur = stretch[idx];
        let mut pos = idx;
        let mut shifting = true;
        while pos > 0 && shifting {
            let prev = stretch[pos - 1];
            let greater = prev.start > cur.start || (prev.start == cur.start && prev.end > cur.end);
            if greater {
                stretch[pos] = prev;
                pos -= 1;
            } else {
                shifting = false;
            }
        }
        stretch[pos] = cur;
        idx += 1;
    }
    let mut upto: u64 = 0;
    let mut si: usize = 0;
    let mut ok_flag = true;
    while si < stretch.len() && ok_flag {
        if stretch[si].start > upto {
            ok_flag = false;
        } else if stretch[si].end > upto {
            upto = stretch[si].end;
        }
        si += 1;
    }
    ok_flag && upto >= m.rows
}

fn wf_one_part_matrix_fault(
    p: &WfPart,
    first_bound: &[u32],
    dm1: u64,
    planes: u32,
    m: &WfMatrix,
) -> Option<u64> {
    let v = p.log_places.saturating_add(m.k_col);
    if v < 1 || v >= planes || v >= 63 || planes >= 64 {
        return None;
    }
    let mut fi: usize = 0;
    let mut ok = true;
    while fi < first_bound.len() && ok {
        if first_bound[fi].saturating_add(1) >= v {
            ok = false;
        }
        fi += 1;
    }
    let mut ri: usize = 0;
    while ri < p.runs.len() && ok {
        let r = p.runs[ri];
        if r.stride > m.rows || r.first_row >= m.rows || r.places > m.rows - r.first_row {
            ok = false;
        } else {
            let rem = m.rows - r.first_row - r.places;
            if sat_mul_u64(dm1, r.stride) > rem {
                ok = false;
            }
        }
        ri += 1;
    }
    if ok {
        Some(1u64 << v)
    } else {
        None
    }
}

fn wf_one_lookup_matrix_fault(l: &WfLookup, m: &WfMatrix) -> bool {
    let planes = l.planes();
    if planes >= 64 || l.digit_weight.len() == 0 {
        return true;
    }
    let dm1 = (l.digit_weight.len() - 1) as u64;
    let mut keys: u64 = 0;
    let mut pi: usize = 0;
    let mut fault = false;
    while pi < l.parts.len() && !fault {
        match wf_one_part_matrix_fault(&l.parts[pi], &l.first_bound, dm1, planes, m) {
            Some(add_k) => {
                keys = keys.saturating_add(add_k);
                if (keys >> planes) != 0 {
                    fault = true;
                }
            }
            None => fault = true,
        }
        pi += 1;
    }
    fault
}

/// Exact counterpart of `blk::wf_fault` (`blocks/iop/wf.h:274-306`).
pub fn wf_fault(codes: &Codes, x: &WfPublic, m: &WfMatrix) -> bool {
    if wf_public_fault(x) {
        return true;
    }
    if m.rows < 1 || m.k_row() > 40 || m.k_col > 40 {
        return true;
    }
    let mut i: usize = 0;
    let mut fault = false;
    while i < x.lookups.len() && !fault {
        if wf_one_lookup_matrix_fault(&x.lookups[i], m) {
            fault = true;
        }
        i += 1;
    }
    if fault {
        return true;
    }
    let mut covered = false;
    let mut ci: usize = 0;
    while ci < x.lookups.len() {
        if wf_covers_all_rows(x, ci, m) {
            covered = true;
        }
        ci += 1;
    }
    if !covered {
        return true;
    }
    let s = &x.message.shape;
    if (s.code as usize) >= codes.base.len() || (s.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    let ell = codes.base[s.code as usize].ell;
    let blocks = wf_layout(x, ell);
    if blocks.len() == 0 || blocks[0].bits >= 64 || (1u64 << blocks[0].bits) > ell {
        return true;
    }
    if blocks[blocks.len() - 1].row.saturating_add(1) != (s.main_rows as u64) {
        return true;
    }
    let free_m = free_mask_entries(
        s.mask_rows as u64,
        codes.mask[s.mask_code as usize].ell,
        s.answers as u64,
    );
    if wf_own_masks(&x.lookups, m.k_col) > free_m {
        return true;
    }
    if x.stages.len() == 0
        || x.stages[0].code != s.code
        || x.stages[0].mask_code != s.mask_code
    {
        return true;
    }
    iopp_fault(codes, &x.stages, s.answers)
}

/// Exact counterpart of `blk::key_fault` (`blocks/frame/key_fixed.h:69-80`).
pub fn key_fault(f: &KeyFixed) -> bool {
    if lin_fault(&f.codes, &f.lin) {
        return true;
    }
    let matrix = WfMatrix {
        k_col: f.lin.k_col(),
        rows: f.lin.matrix_rows,
    };
    if wf_fault(&f.codes, &f.ranges, &matrix) {
        return true;
    }
    if f.binding.log_leaves != 0 || f.ranges.message_id != 1 {
        return true;
    }
    let m = &f.index_masks.shape;
    if m.main_rows != 0
        || m.mask_rows == 0
        || m.answers < 1
        || (m.mask_code as usize) >= f.codes.mask.len()
    {
        return true;
    }
    let free_m = free_mask_entries(
        m.mask_rows as u64,
        f.codes.mask[m.mask_code as usize].ell,
        m.answers as u64,
    );
    wf_index_mask_entries(&f.ranges.lookups, matrix.k_col) > free_m
}

fn req_message_public_fault(m: &ReqMessage) -> bool {
    if m.shape.main_rows == 0 && m.shape.mask_rows == 0 {
        return true;
    }
    if m.shape.main_rows > REQ_MOST_ROWS || m.shape.mask_rows > REQ_MOST_ROWS {
        return true;
    }
    if oracle_spec_public_fault(&m.shape) {
        return true;
    }
    if m.life > 0 {
        if m.shape.main_rows == 0 || m.shape.mask_rows > 0 || m.moment != 0 {
            return true;
        }
    }
    false
}

fn req_link_public_fault(l: &ReqLink) -> bool {
    if l.messages.len() == 0 || l.messages[0].moment != 0 {
        return true;
    }
    let mut moment: u32 = 0;
    let mut i: usize = 0;
    let mut fault = false;
    while i < l.messages.len() && !fault {
        let m = &l.messages[i];
        if m.moment != moment {
            if m.moment == moment.saturating_add(1) {
                moment = m.moment;
            } else {
                fault = true;
            }
        }
        if !fault && req_message_public_fault(m) {
            fault = true;
        }
        i += 1;
    }
    fault
}

fn req_shape_links_fault(s: &ReqShape) -> Option<u32> {
    let mut most_class: u32 = 0;
    let mut l: usize = 0;
    let mut fault = false;
    while l < s.link.len() && !fault {
        if req_link_public_fault(&s.link[l]) {
            fault = true;
        } else {
            let mut has_unkept_main = false;
            let mut mi: usize = 0;
            while mi < s.link[l].messages.len() && !fault {
                let m = &s.link[l].messages[mi];
                if m.shape.answers != s.answers {
                    fault = true;
                } else if m.shape.main_rows > 0 && m.shape.code != s.code {
                    fault = true;
                } else if m.shape.mask_rows > 0 && m.shape.mask_code != s.mask_code {
                    fault = true;
                } else if (l as u64).saturating_add(m.life as u64) >= (s.link.len() as u64) {
                    fault = true;
                } else {
                    if m.leaf_class > most_class {
                        most_class = m.leaf_class;
                    }
                    if m.shape.main_rows > 0 && m.life == 0 {
                        has_unkept_main = true;
                    }
                }
                mi += 1;
            }
            if !fault && l == 0 && !has_unkept_main {
                fault = true;
            }
        }
        l += 1;
    }
    if fault {
        None
    } else {
        Some(most_class)
    }
}

fn req_at_start_one_fault(n: OracleNotice, answers: u32, most_class: u32) -> bool {
    if n.shape.main_rows != 0 || n.shape.mask_rows == 0 || n.shape.mask_rows > REQ_MOST_ROWS {
        return true;
    }
    if oracle_spec_public_fault(&n.shape) {
        return true;
    }
    n.shape.answers != answers || n.leaf_class <= most_class
}

/// Exact counterpart of `blk::req_shape_fault` (`blocks/iop/req.h:225-273`).
pub fn req_shape_fault(s: &ReqShape) -> bool {
    if s.link.len() == 0 || s.answers < 1 {
        return true;
    }
    let most_class = match req_shape_links_fault(s) {
        Some(v) => v,
        None => return true,
    };
    let mut ai: usize = 0;
    let mut fault = false;
    while ai < s.at_start.len() && !fault {
        if req_at_start_one_fault(s.at_start[ai], s.answers, most_class) {
            fault = true;
        }
        ai += 1;
    }
    if fault {
        return true;
    }
    let groups = req_groups(s);
    let mut l: usize = 0;
    while l + 1 < groups.len() && !fault {
        if groups[l].k > CODE_MOST_LOG_N {
            fault = true;
        }
        l += 1;
    }
    if fault || s.last.len() < 2 {
        return true;
    }
    let first = s.last[0];
    let last_g = &groups[groups.len() - 1];
    first.code != s.code
        || first.mask_code != s.mask_code
        || first.k != last_g.k
        || first.h != last_g.h
}

/// Exact counterpart of `blk::req_fault` (`blocks/iop/req.h:276-299`).
pub fn req_fault(codes: &Codes, s: &ReqShape) -> bool {
    if req_shape_fault(s) {
        return true;
    }
    if (s.code as usize) >= codes.base.len() || (s.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    let c = codes.base[s.code as usize];
    let zk = codes.mask[s.mask_code as usize];
    if (s.answers as u64) >= c.ell || (s.answers as u64) >= zk.ell {
        return true;
    }
    let mut ai: usize = 0;
    let mut fault = false;
    while ai < s.at_start.len() && !fault {
        let n = &s.at_start[ai];
        if (n.shape.mask_code as usize) >= codes.mask.len() {
            fault = true;
        } else if (n.shape.answers as u64) >= codes.mask[n.shape.mask_code as usize].ell {
            fault = true;
        }
        ai += 1;
    }
    if fault {
        return true;
    }
    let groups = req_groups(s);
    let mut l: usize = 0;
    while l + 1 < groups.len() && !fault {
        if zk.ell < fold_mask_columns(groups[l].k, groups[l].h) {
            fault = true;
        } else {
            let mut carried = sat_mul_u64(2, zk.ell)
                .saturating_add(c.r)
                .saturating_add(sat_mul_u64(2, zk.r))
                .saturating_add(s.answers as u64);
            let mut ki: usize = 0;
            while ki < groups[l + 1].target.kept.len() {
                let kt = &groups[l + 1].target.kept[ki];
                let deg_mul: u64 = if kt.shape.main_deg == 1 {
                    E_DEGREE as u64
                } else {
                    1
                };
                carried = carried
                    .saturating_add(sat_mul_u64(kt.shape.main_rows as u64, c.r))
                    .saturating_add(sat_mul_u64(kt.shape.answers as u64, deg_mul));
                ki += 1;
            }
            if carried > c.ell {
                fault = true;
            }
        }
        l += 1;
    }
    if fault {
        return true;
    }
    iopp_fault(codes, &s.last, s.answers)
}

// ---- ZK Hiding Conditions (`blocks/frame/hiding_conditions.h`) ----

fn hiding_missed_in_test(
    codes: &Codes,
    stages: &[IoppStageSpec],
    lists: &[u64],
    at: usize,
    more_main: u64,
    more_mask: u64,
) -> bool {
    if at.saturating_add(stages.len()) > lists.len() {
        return true;
    }
    let mut i: usize = 0;
    let mut missed = false;
    while i < stages.len() && !missed {
        let st = stages[i];
        if (st.code as usize) >= codes.base.len() || (st.mask_code as usize) >= codes.mask.len() {
            missed = true;
        } else {
            let t = lists[at + i];
            let main_h = codes.base[st.code as usize].r;
            let mask_h = codes.mask[st.mask_code as usize].r;
            let extra_main = if i == 0 { more_main } else { 0 };
            let extra_mask = if i == 0 { more_mask } else { 0 };
            if main_h < t.saturating_add(extra_main)
                || mask_h < t.saturating_add(extra_mask)
                || codes.mask[st.mask_code as usize].ell < fold_mask_columns(st.k, st.h)
            {
                missed = true;
            }
        }
        i += 1;
    }
    missed
}

fn hiding_missed_in_leaves_pair(classes: &[u32], list_bits: &[u32]) -> bool {
    let mut i: usize = 0;
    let mut missed = false;
    while i < classes.len() && !missed {
        let mut j: usize = 0;
        while j < i && !missed {
            if classes[i] == classes[j] && list_bits[i] != list_bits[j] {
                missed = true;
            }
            j += 1;
        }
        i += 1;
    }
    missed
}

fn hiding_missed_in_lin_leaves(s: &LinShape) -> bool {
    if s.own_split_needed() {
        return true;
    }
    let split = s.shared_split_needed();
    let second = lin_message_omega(s);
    let mut classes: Vec<u32> = Vec::new();
    let mut bits: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < second.len() {
        classes.push(second[i].leaf_class);
        let b: u32 = if i == 0 {
            (if split { 2 } else { 1 }) | 4
        } else if split && i == 1 {
            1 | 2
        } else if split {
            2
        } else {
            1
        };
        bits.push(b);
        i += 1;
    }
    hiding_missed_in_leaves_pair(&classes, &bits)
}

fn hiding_missed_in_lin(
    par: &Parameters,
    codes: &Codes,
    s: &LinShape,
    input_spec: &OracleSpec,
    requests: u64,
    need_input_masks: u64,
    shared_plan: &Planned,
    own_plan: &Planned,
) -> bool {
    if hiding_missed_in_lin_leaves(s) {
        return true;
    }
    let shared = shared_plan.lists_of();
    let own = own_plan.lists_of();
    let split = s.shared_split_needed();
    let exp_shared = 1 + s.test_u.len() + if split { s.test_omega.len() } else { 0 };
    if shared.len() != exp_shared || own.len() != s.test_own.len() || own.len() == 0 {
        return true;
    }
    let answers = par.answers as u64;
    let in_a_row = par.table_data.saturating_add(par.table_random);
    let room_u = sat_mul_u64(s.fold.u.main_rows as u64, codes.base[s.fold.u.code as usize].ell);
    let room_o = sat_mul_u64(s.omega.main_rows as u64, codes.base[s.omega.code as usize].ell);
    let room_w = sat_mul_u64(s.w.main_rows as u64, codes.base[s.w.code as usize].ell);
    let cols = match shl_u64_checked(1, s.k_col()) {
        Some(v) => v,
        None => return true,
    };
    let w_in_row = match shl_u64_checked(s.matrix_rows, s.k_lo) {
        Some(v) => v,
        None => return true,
    };
    if par.table_data < w_in_row.saturating_add(sat_mul_u64(3, answers))
        || room_u < in_a_row.saturating_add(answers)
        || room_o < s.matrix_rows.saturating_add(answers)
        || room_w < cols.saturating_add(if s.w.mask_rows > 0 { 0 } else { answers })
    {
        return true;
    }
    if (input_spec.mask_code as usize) >= codes.mask.len() {
        return true;
    }
    let in_room = sat_mul_u64(
        input_spec.mask_rows as u64,
        codes.mask[input_spec.mask_code as usize].ell,
    );
    if in_room < need_input_masks {
        return true;
    }
    if split {
        if (s.shared_split.mask_code as usize) >= codes.mask.len() {
            return true;
        }
        let apart = sat_mul_u64(
            s.shared_split.mask_rows as u64,
            codes.mask[s.shared_split.mask_code as usize].ell,
        );
        if apart < 1u64.saturating_add(answers) {
            return true;
        }
    }
    let t_u = shared[1];
    let t_omega = if split {
        shared[1 + s.test_u.len()]
    } else {
        t_u
    };
    let t_own = own[0];
    let req_own = sat_mul_u64(requests, t_own);
    if hiding_missed_in_test(
        codes,
        &s.test_u,
        &shared,
        1,
        if split { 0 } else { req_own },
        if split { t_omega } else { 0 },
    ) {
        return true;
    }
    if split
        && hiding_missed_in_test(
            codes,
            &s.test_omega,
            &shared,
            1 + s.test_u.len(),
            req_own,
            t_u,
        )
    {
        return true;
    }
    hiding_missed_in_test(
        codes,
        &s.test_own,
        &own,
        0,
        t_omega.saturating_add(sat_mul_u64(requests.saturating_sub(1), t_own)),
        0,
    )
}

fn hiding_missed_key_and_entry(
    par: &Parameters,
    key_fixed: &KeyFixed,
    key_one_time: &Planned,
    key_shared: &Planned,
    key_second: &Planned,
    entry_fixed: &EntryFixed,
    entry_plan: &Planned,
) -> bool {
    if par.non_zk {
        return false;
    }
    if par.salt < 40 {
        return true;
    }
    let mut parts: u64 = 0;
    let mut li: usize = 0;
    while li < key_fixed.ranges.lookups.len() {
        parts = parts.saturating_add(key_fixed.ranges.lookups[li].parts.len() as u64);
        li += 1;
    }
    let pending = if parts > 0 { parts } else { 1 };
    let need_in = pending
        .saturating_add(parts)
        .saturating_add(if pending > 1 {
            batt_masks(key_fixed.lin.k_col())
        } else {
            0
        })
        .saturating_add(par.answers as u64);
    if hiding_missed_in_lin(
        par,
        &key_fixed.codes,
        &key_fixed.lin,
        &key_fixed.index_masks.shape,
        1,
        need_in,
        key_shared,
        key_second,
    ) {
        return true;
    }
    let link_lists = entry_plan.lists_of();
    let link_st = entry_fixed.link.test();
    if link_lists.len() != 1 + link_st.len() {
        return true;
    }
    if hiding_missed_in_test(&entry_fixed.codes, &link_st, &link_lists, 1, 0, 0) {
        return true;
    }
    if link_lists[0] != entry_fixed.link.columns_first.saturating_add(entry_fixed.link.columns_further) {
        return true;
    }
    let one_time_cols = key_shared.lists_of()[0];
    let need_table = max_u64(one_time_cols, entry_fixed.link.columns_further);
    if par.table_random < need_table {
        return true;
    }
    let range_lists = key_one_time.lists_of();
    if range_lists.len() != key_fixed.ranges.stages.len() {
        return true;
    }
    if hiding_missed_in_test(
        &key_fixed.codes,
        &key_fixed.ranges.stages,
        &range_lists,
        0,
        0,
        0,
    ) {
        return true;
    }
    false
}

fn hiding_missed_request_links(
    par: &Parameters,
    codes: &Codes,
    req_shape: &ReqShape,
    proof_first: &Planned,
    sub_moment_plans: &[Vec<Plan>],
) -> bool {
    let lists = proof_first.lists_of();
    let groups = req_groups(req_shape);
    let n_links = req_shape.link.len();
    if lists.len() != n_links + req_shape.last.len() {
        return true;
    }
    let main_c = codes.base[req_shape.code as usize];
    let mask_c = codes.mask[req_shape.mask_code as usize];
    let mut l: usize = 0;
    let mut missed = false;
    while l < n_links && !missed {
        if main_c.r < lists[l]
            || mask_c.r < lists[l]
            || mask_c.ell < fold_mask_columns(groups[l].k, groups[l].h)
        {
            missed = true;
        } else {
            let mut entries: u64 = 0;
            if l < sub_moment_plans.len() {
                let mut m: usize = 0;
                while m < sub_moment_plans[l].len() {
                    let mut ri: usize = 0;
                    while ri < sub_moment_plans[l][m].rounds.len() {
                        entries = entries.saturating_add(sub_moment_plans[l][m].rounds[ri].scalar_count);
                        ri += 1;
                    }
                    m += 1;
                }
            }
            if mask_c.ell < entries.saturating_add(par.answers as u64) {
                missed = true;
            }
        }
        l += 1;
    }
    if missed {
        return true;
    }
    hiding_missed_in_test(codes, &req_shape.last, &lists, n_links, 0, 0)
}

fn hiding_missed_request(
    par: &Parameters,
    codes: &Codes,
    lin: &LinShape,
    input_spec: &OracleSpec,
    req_shape: &ReqShape,
    pending_rows: u64,
    proof_first: &Planned,
    proof_shared: &Planned,
    proof_second: &Planned,
    sub_moment_plans: &[Vec<Plan>],
) -> bool {
    if par.non_zk {
        return false;
    }
    if par.salt < 40 {
        return true;
    }
    let mut ai: usize = 0;
    let mut clash = false;
    while ai < req_shape.at_start.len() && !clash {
        let cls = req_shape.at_start[ai].leaf_class;
        let mut l: usize = 0;
        while l < req_shape.link.len() && !clash {
            let mut mi: usize = 0;
            while mi < req_shape.link[l].messages.len() && !clash {
                if req_shape.link[l].messages[mi].leaf_class == cls {
                    clash = true;
                }
                mi += 1;
            }
            l += 1;
        }
        ai += 1;
    }
    if clash {
        return true;
    }
    let need_in = pending_rows
        .saturating_add(if pending_rows > 1 {
            batt_masks(lin.k_col())
        } else {
            0
        })
        .saturating_add(par.answers as u64);
    if hiding_missed_in_lin(
        par,
        codes,
        lin,
        input_spec,
        par.slots,
        need_in,
        proof_shared,
        proof_second,
    ) {
        return true;
    }
    let a_batch = proof_shared.lists_of()[0];
    if par.table_random < a_batch {
        return true;
    }
    hiding_missed_request_links(par, codes, req_shape, proof_first, sub_moment_plans)
}

// ---- KeyFixed / EntryFixed / RequestFixed / KeyTableConfigured ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct KeyFixed {
    pub configuration: Digest,
    pub codes: Codes,
    pub lin: LinShape,
    pub index_masks: OracleNotice,
    pub ranges: WfPublic,
    pub binding: LinBindingShape,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct EntryFixed {
    pub configuration: Digest,
    pub codes: Codes,
    pub link: LinkShape,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct RequestFixed {
    pub configuration: Digest,
    pub codes: Codes,
    pub lin: LinShape,
    pub shape: ReqShape,
    pub layout: ReqLayout,
    pub identifiers: Vec<u64>,
    pub pending_rows: u64,
    pub binding: LinBindingShape,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct KeyAndEntryConfigured {
    pub set: Setting,
    pub key_fixed: KeyFixed,
    pub key_one_time: Planned,
    pub key_shared: Planned,
    pub key_second: Planned,
    pub entry_fixed: EntryFixed,
    pub entry_plan: Planned,
    pub table_size: TableSize,
}

pub fn table_tree_size(s: &Setting, par: &Parameters) -> TreeSize {
    TreeSize::plain(par.table_log_n, (s.f_bytes as u64) << par.table_rows_log)
}

/// Build the complete `key.bin` and `leaf/<k>.bin` configuration (plans + fixed public shapes)
/// solely from `Parameters`, `configuration_digest`, and `WfShape` (`WsLay`).
pub fn configure_key_and_entry(
    par: &Parameters,
    configuration: Digest,
    mut ranges_shape: WfShape,
) -> Result<KeyAndEntryConfigured, ConfigureError> {
    let s = Setting::from_parameters(par);
    let table = match derive_table(par, &s) {
        Some(t) => t,
        None => return Err(ConfigureError::InvalidTable),
    };
    ranges_shape.k_col = par.block_log;
    let wf_l = match wf_lines(&ranges_shape, &par.once_ranges, par.ranges_part) {
        Some(w) => w,
        None => return Err(ConfigureError::WfFailed),
    };
    let mut once_lines = lin_lines(par, ranges_shape.matrix_rows, true);
    let idx_entries = wf_index_mask_entries(&wf_l.lookups, wf_l.k_col);
    once_lines.input_mask_rows =
        mask_rows_for(idx_entries, 1u64 << par.once_own.mask_log_ell, par.answers);
    if once_lines.input_mask_rows == 0 {
        return Err(ConfigureError::LinFailed);
    }
    let mut key_codes = Codes::empty();
    let once = match lin_sized(&s, &once_lines, &table, &mut key_codes) {
        Some(x) => x,
        None => return Err(ConfigureError::LinFailed),
    };
    let ranges = match wf_sized(&s, &wf_l, &mut key_codes) {
        Some(x) => x,
        None => return Err(ConfigureError::WfFailed),
    };
    let mut entry_codes = Codes::empty();
    let link = match link_sized(&s, par, &table, &mut entry_codes) {
        Some(x) => x,
        None => return Err(ConfigureError::LinkFailed),
    };

    let tbl_tree = table_tree_size(&s, par);
    let mut p_one = Plan::new(s, Scope::Once);
    plan_record(&mut p_one, &once.table);
    let idx_sample = [SampleSize::one(
        once.input.shape.cube_bits(&key_codes),
        once.own.stages[0].g,
    )];
    plan_send(&mut p_one, &idx_sample, 1, true);
    wf_plan(&mut p_one, &key_codes, &ranges);
    lin_plan_first(&mut p_one, &key_codes, &once);
    plan_seal(&mut p_one);
    let key_one_time = p_one.finish();

    let mut p_sh = Plan::new(s, Scope::Once);
    lin_plan_shared(&mut p_sh, &key_codes, &once, &tbl_tree);
    plan_seal(&mut p_sh);
    let key_shared = p_sh.finish();

    let mut p_sec = Plan::new(s, Scope::Once);
    let in_trees = match tree_sizes(&mut p_sec, &key_codes, &[once.input]) {
        Some(t) => t,
        None => return Err(ConfigureError::PlanDoesNotHold),
    };
    lin_plan_second(&mut p_sec, &key_codes, &once, &in_trees);
    let key_second = p_sec.finish();

    let mut p_ent = Plan::new(s, Scope::Once);
    plan_record(&mut p_ent, &link.table);
    link_plan(&mut p_ent, &entry_codes, &link, &tbl_tree);
    let entry_plan = p_ent.finish();

    if !key_one_time.holds() || !key_shared.holds() || !key_second.holds() || !entry_plan.holds() {
        return Err(ConfigureError::PlanDoesNotHold);
    }

    let key_fixed = KeyFixed {
        configuration,
        codes: key_codes,
        lin: once.shape,
        index_masks: once.input,
        ranges: ranges.x,
        binding: LinBindingShape {
            log_leaves: 0,
            salt_bytes: s.salt_bytes,
            non_zk: par.non_zk,
        },
    };
    let entry_fixed = EntryFixed {
        configuration,
        codes: entry_codes,
        link: link.shape,
    };
    if key_fault(&key_fixed) || link_fault(&entry_fixed.codes, &entry_fixed.link, s.samples) {
        return Err(ConfigureError::KeyFault);
    }
    if hiding_missed_key_and_entry(
        par,
        &key_fixed,
        &key_one_time,
        &key_shared,
        &key_second,
        &entry_fixed,
        &entry_plan,
    ) {
        return Err(ConfigureError::PlanDoesNotHold);
    }
    Ok(KeyAndEntryConfigured {
        set: s,
        key_fixed,
        key_one_time,
        key_shared,
        key_second,
        entry_fixed,
        entry_plan,
        table_size: table,
    })
}

/// Helper: bind `KeyFixed` + `IndexKey` into the key file's one-time chain `Binder`
/// (exact match to `blocks/frame/check_key.h::bind_one_time_chain`).
pub fn bind_key_one_time_chain(
    plan: &Planned,
    f: &KeyFixed,
    table: &IndexKey,
) -> Binder {
    let mut b = Binder::new(LABEL_ONE_TIME_CHAIN, plan);
    b.configuration(f.configuration);
    let mut w = PublicWriter::new();
    write_oracle_notice(&mut w, &f.index_masks);
    b.parameter_bytes(b"index-mask message", &w.buf);
    w.buf = Vec::new();
    write_wf_public(&mut w, &f.ranges);
    b.parameter_bytes(b"ranges", &w.buf);
    w.buf = Vec::new();
    write_lin_binding_shape(&mut w, &f.binding);
    b.parameter_bytes(b"binding tree", &w.buf);
    w.buf = Vec::new();
    write_codes(&mut w, &f.codes);
    b.parameter_bytes(b"codes", &w.buf);
    w.buf = Vec::new();
    write_lin_shape(&mut w, &f.lin);
    b.parameter_bytes(b"the test on the table", &w.buf);
    w.buf = Vec::new();
    write_index_name(&mut w, table);
    b.statement_bytes(b"table", &w.buf);
    b
}

/// Bind the shared chain (`LIN_LABEL_SHARED` for key, `LABEL_PROOF_SHARED_CHAIN` for proof).
pub fn bind_lin_shared_chain(
    label: u64,
    plan: &Planned,
    configuration: Digest,
    codes: &Codes,
    lin: &LinShape,
    table: &IndexKey,
    binding_root: Digest,
) -> Binder {
    let mut b = Binder::new(label, plan);
    b.configuration(configuration);
    let mut w = PublicWriter::new();
    write_codes(&mut w, codes);
    b.parameter_bytes(b"codes", &w.buf);
    w.buf = Vec::new();
    write_lin_shape(&mut w, lin);
    b.parameter_bytes(b"the test on the table", &w.buf);
    w.buf = Vec::new();
    write_index_name(&mut w, table);
    b.statement_bytes(b"table", &w.buf);
    b.statement_digest(b"the binding tree's root", binding_root);
    b.random_bytes_are(binding_root);
    b
}

/// Bind the second chain (`LIN_LABEL_SECOND` for key, `LABEL_PROOF_SECOND_CHAIN` for proof).
pub fn bind_lin_second_chain(
    label: u64,
    plan: &Planned,
    configuration: Digest,
    own_seal: Digest,
    shared_seal: Digest,
) -> Binder {
    let mut b = Binder::new(label, plan);
    b.configuration(configuration);
    b.follows(own_seal);
    b.follows(shared_seal);
    b
}

/// Bind a leaf file's LINK chain (`LINK_LABEL`).
pub fn bind_entry_link_chain(
    plan: &Planned,
    f: &EntryFixed,
    first: &IndexKey,
    further: &IndexKey,
) -> Binder {
    let mut b = Binder::new(LINK_LABEL, plan);
    b.configuration(f.configuration);
    let mut w = PublicWriter::new();
    write_codes(&mut w, &f.codes);
    b.parameter_bytes(b"codes", &w.buf);
    w.buf = Vec::new();
    write_link_shape(&mut w, &f.link);
    b.parameter_bytes(b"the link", &w.buf);
    w.buf = Vec::new();
    write_index_name(&mut w, first);
    b.statement_bytes(b"the first table", &w.buf);
    w.buf = Vec::new();
    write_index_name(&mut w, further);
    b.statement_bytes(b"the further table", &w.buf);
    b
}

/// Bind a request proof's first chain (`LABEL_FIRST_CHAIN`, `blocks/frame/check.h`).
pub fn bind_request_first_chain(
    plan: &Planned,
    f: &RequestFixed,
    table: &IndexKey,
    entry: u32,
    request_bytes: &[u8],
    file_words: &[u8],
) -> Binder {
    let mut b = Binder::new(LABEL_FIRST_CHAIN, plan);
    b.configuration(f.configuration);
    let mut w = PublicWriter::new();
    write_codes(&mut w, &f.codes);
    b.parameter_bytes(b"codes", &w.buf);
    w.buf = Vec::new();
    write_lin_shape(&mut w, &f.lin);
    b.parameter_bytes(b"the test on the table", &w.buf);
    w.buf = Vec::new();
    write_req_shape(&mut w, &f.shape);
    b.parameter_bytes(b"request's shape", &w.buf);
    w.buf = Vec::new();
    write_req_layout(&mut w, &f.layout);
    b.parameter_bytes(b"layout", &w.buf);
    w.buf = Vec::new();
    write_u64_vec(&mut w, &f.identifiers);
    b.parameter_bytes(b"links' identifiers", &w.buf);
    w.buf = Vec::new();
    w.put_u64(f.pending_rows);
    b.parameter_bytes(b"pending rows", &w.buf);
    w.buf = Vec::new();
    write_lin_binding_shape(&mut w, &f.binding);
    b.parameter_bytes(b"binding tree", &w.buf);
    // Statement
    w.buf = Vec::new();
    write_index_name(&mut w, table);
    b.statement_bytes(b"table", &w.buf);
    b.statement_u64(b"stored copy", entry as u64);
    b.statement_byte_vec(b"request", request_bytes);
    b.statement_byte_vec(b"the request file's words", file_words);
    b
}

/// Re-export chain labels for callers.
pub const KEY_SHARED_LABEL: u64 = LIN_LABEL_SHARED;
pub const KEY_SECOND_LABEL: u64 = LIN_LABEL_SECOND;
pub const PROOF_SHARED_LABEL: u64 = LABEL_PROOF_SHARED_CHAIN;
pub const PROOF_SECOND_LABEL: u64 = LABEL_PROOF_SECOND_CHAIN;

/// Helper to plan the frame's `req_plan` rounds given a callback for sub-proof rounds
/// (called per `(link_idx, moment)` without closures — pass an explicit round-planner table).
pub fn plan_req_send_helper(
    p: &mut Plan,
    codes: &Codes,
    sent: &[OracleNotice],
    group: &GroupSize,
    at_start_g: &GroupSize,
    riders: usize,
    own_round: bool,
) {
    let mut sampled: Vec<SampleSize> = Vec::new();
    let mut i: usize = 0;
    while i < sent.len() {
        if sent[i].shape.answers > 0 {
            let g = if i + riders < sent.len() {
                *group
            } else {
                *at_start_g
            };
            sampled.push(SampleSize::one(sent[i].shape.cube_bits(codes), g));
        }
        i += 1;
    }
    let roots = match lay_trees(codes, sent, 0, true) {
        Some(l) => l.shapes.len() as u32,
        None => {
            p.refuse();
            0
        }
    };
    plan_send(p, &sampled, roots, own_round);
}

/// Complete `req_plan` for `file_proof` (`blocks/iop/req.h:322-407`), where `sub_rounds` holds
/// pre-planned subproof round sequences indexed as `sub_rounds[link][moment]`.
/// (Wait: we pass a clean subproof-round emitter enum or pre-planned round list so zero closures!)
pub fn append_subproof_rounds(p: &mut Plan, sub_plan: &Plan) {
    if sub_plan.refused {
        p.refuse();
    }
    let mut i: usize = 0;
    while i < sub_plan.rounds.len() {
        p.enter_round(sub_plan.rounds[i].clone());
        i += 1;
    }
}

fn build_segment_first_sent(s: &ReqShape, grp: &ReqGroup, l: usize) -> Vec<OracleNotice> {
    let mut sent: Vec<OracleNotice> = Vec::new();
    if l > 0 {
        sent.push(OracleNotice {
            shape: grp.target.shape,
            leaf_class: grp.target.leaf_class,
        });
    }
    let mut ki: usize = 0;
    while ki < grp.target.kept.len() {
        let kt = grp.target.kept[ki];
        sent.push(OracleNotice {
            shape: kt.shape,
            leaf_class: kt.leaf_class,
        });
        ki += 1;
    }
    if l < s.link.len() {
        let mut mi: usize = 0;
        while mi < s.link[l].messages.len() {
            let m = s.link[l].messages[mi];
            if m.moment == 0 {
                sent.push(OracleNotice {
                    shape: m.shape,
                    leaf_class: m.leaf_class,
                });
            }
            mi += 1;
        }
    }
    sent.push(fold_mask_notice(s.mask_code, grp.h, 0));
    sent
}

fn plan_segment_later_moments(
    p: &mut Plan,
    codes: &Codes,
    link: &ReqLink,
    link_group: &GroupSize,
    at_start_g: &GroupSize,
    sub_plans: &[Plan],
    trees: &mut Vec<TreeSize>,
    sample_rows: &mut u64,
) -> bool {
    let nm = link.moments();
    let mut moment: u32 = 1;
    let mut ok_flag = true;
    while moment < nm && ok_flag {
        let mut m_sent: Vec<OracleNotice> = Vec::new();
        let mut mi: usize = 0;
        while mi < link.messages.len() {
            let msg = link.messages[mi];
            if msg.moment == moment {
                m_sent.push(OracleNotice {
                    shape: msg.shape,
                    leaf_class: msg.leaf_class,
                });
                *sample_rows += msg.shape.answers as u64;
            }
            mi += 1;
        }
        plan_req_send_helper(p, codes, &m_sent, link_group, at_start_g, 0, true);
        match tree_sizes(p, codes, &m_sent) {
            Some(more_trees) => {
                let mut ti: usize = 0;
                while ti < more_trees.len() {
                    trees.push(more_trees[ti].clone());
                    ti += 1;
                }
                if (moment as usize) < sub_plans.len() {
                    append_subproof_rounds(p, &sub_plans[moment as usize]);
                } else {
                    p.refuse();
                    ok_flag = false;
                }
            }
            None => {
                p.refuse();
                ok_flag = false;
            }
        }
        moment += 1;
    }
    ok_flag
}

fn sum_kept_rows(grp: &ReqGroup) -> (u64, u64) {
    let mut kept_rows: u64 = 0;
    let mut old_samples: u64 = 0;
    let mut kj: usize = 0;
    while kj < grp.target.kept.len() {
        let kt = grp.target.kept[kj];
        kept_rows += kt.shape.main_rows as u64;
        old_samples += kt.shape.answers as u64;
        kj += 1;
    }
    (kept_rows, old_samples)
}

fn sum_sent_answers(sent: &[OracleNotice]) -> u64 {
    let mut sample_rows: u64 = 0;
    let mut si: usize = 0;
    while si < sent.len() {
        sample_rows += sent[si].shape.answers as u64;
        si += 1;
    }
    sample_rows
}

fn append_at_start_if_first(sent: &mut Vec<OracleNotice>, s: &ReqShape, l: usize) {
    if l != 0 {
        return;
    }
    let mut ai: usize = 0;
    while ai < s.at_start.len() {
        sent.push(s.at_start[ai]);
        ai += 1;
    }
}

fn plan_segment_plain_reply(p: &mut Plan, s: &ReqShape, l: usize, is_link: bool) {
    if is_link && s.link[l].plain > 0 {
        p.send_scalars(s.link[l].plain as u64);
        p.close_none(RoundName::Reply);
    }
}

fn plan_segment_carry(
    p: &mut Plan,
    g: &GroupSize,
    trees: &[TreeSize],
    grp: &ReqGroup,
    l: usize,
    carried_rows: &mut u64,
) {
    if l == 0 {
        return;
    }
    let t = plan_loc(p, g, trees);
    let (kept_rows, old_samples) = sum_kept_rows(grp);
    *carried_rows = 1 + old_samples + sat_mul_u64(t, 3 + kept_rows);
}

fn plan_segment_sub_moments(
    p: &mut Plan,
    codes: &Codes,
    link: &ReqLink,
    link_group: &GroupSize,
    at_start_g: &GroupSize,
    sub_moment_plans: &[Vec<Plan>],
    l: usize,
    trees: &mut Vec<TreeSize>,
    sample_rows: &mut u64,
) -> bool {
    if l >= sub_moment_plans.len() || sub_moment_plans[l].len() == 0 {
        p.refuse();
        return false;
    }
    append_subproof_rounds(p, &sub_moment_plans[l][0]);
    plan_segment_later_moments(
        p,
        codes,
        link,
        link_group,
        at_start_g,
        &sub_moment_plans[l],
        trees,
        sample_rows,
    )
}

fn plan_segment_close_bat_fold(
    p: &mut Plan,
    groups: &[ReqGroup],
    l: usize,
    link_group: &GroupSize,
    open_rows: &[u64],
    carried_rows: u64,
    sample_rows: u64,
    g: &mut GroupSize,
) {
    let (kept_rows_next, _unused) = sum_kept_rows(&groups[l + 1]);
    *g = *link_group;
    g.k = groups[l].k;
    g.h = groups[l].h;
    g.slots = pow2_at_least(1 + kept_rows_next);
    let rows = open_rows[l] + carried_rows + sample_rows;
    plan_bat(p, g, rows);
    plan_fold(p, g, 0);
}

fn plan_request_one_segment(
    p: &mut Plan,
    codes: &Codes,
    s: &ReqShape,
    groups: &[ReqGroup],
    l: usize,
    link_group: &GroupSize,
    last_stages: &[Stage],
    open_rows: &[u64],
    at_start_g: &GroupSize,
    sub_moment_plans: &[Vec<Plan>],
    g: &mut GroupSize,
    trees: &mut Vec<TreeSize>,
    carried_rows: &mut u64,
) -> bool {
    let is_link = l < s.link.len();
    let mut sent = build_segment_first_sent(s, &groups[l], l);
    let first_trees = match tree_sizes(p, codes, &sent) {
        Some(t) => t,
        None => {
            p.refuse();
            return false;
        }
    };
    let mut sample_rows = sum_sent_answers(&sent);
    append_at_start_if_first(&mut sent, s, l);
    plan_segment_plain_reply(p, s, l, is_link);
    let grp_for_send = if is_link {
        *link_group
    } else {
        last_stages[0].g
    };
    let riders = if l == 0 { s.at_start.len() } else { 0 };
    plan_req_send_helper(p, codes, &sent, &grp_for_send, at_start_g, riders, l == 0);
    plan_segment_carry(p, g, trees, &groups[l], l, carried_rows);
    *trees = first_trees;
    if !is_link {
        if iopp_sized_fault(codes, &s.last, last_stages) {
            p.refuse();
            return false;
        }
        plan_iopp(
            p,
            last_stages,
            trees,
            *carried_rows + sample_rows,
            0,
            s.choice.masks_ride,
        );
        return true;
    }
    let ok_later = plan_segment_sub_moments(
        p,
        codes,
        &s.link[l],
        link_group,
        at_start_g,
        sub_moment_plans,
        l,
        trees,
        &mut sample_rows,
    );
    if !ok_later {
        return false;
    }
    plan_segment_close_bat_fold(
        p,
        groups,
        l,
        link_group,
        open_rows,
        *carried_rows,
        sample_rows,
        g,
    );
    true
}

pub fn plan_request_segments(
    p: &mut Plan,
    codes: &Codes,
    s: &ReqShape,
    link_group: &GroupSize,
    last_stages: &[Stage],
    open_rows: &[u64],
    at_start_g: &GroupSize,
    sub_moment_plans: &[Vec<Plan>],
) {
    let groups = req_groups(s);
    let mut g = *link_group;
    let mut trees: Vec<TreeSize> = Vec::new();
    let mut carried_rows: u64 = 0;
    let mut l: usize = 0;
    let mut ok_flag = true;
    while l < groups.len() && ok_flag {
        ok_flag = plan_request_one_segment(
            p,
            codes,
            s,
            &groups,
            l,
            link_group,
            last_stages,
            open_rows,
            at_start_g,
            sub_moment_plans,
            &mut g,
            &mut trees,
            &mut carried_rows,
        );
        l += 1;
    }
}

/// Complete request proof sizing + planning (`blocks/frame/files.h` + `configure.h`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FullRequestConfigured {
    pub fixed: RequestFixed,
    pub proof_first: Planned,
    pub proof_shared: Planned,
    pub proof_second: Planned,
}

fn max_link_messages(req_shape: &ReqShape) -> u32 {
    let mut link_messages: u32 = 8;
    let mut li: usize = 0;
    while li < req_shape.link.len() {
        let lm = (2 * req_shape.link[li].messages.len() + 2) as u32;
        if lm > link_messages {
            link_messages = lm;
        }
        li += 1;
    }
    link_messages
}

fn next_leaf_class_in_links(req_shape: &ReqShape) -> u32 {
    let mut next_cls: u32 = 0;
    let mut i: usize = 0;
    while i < req_shape.link.len() {
        let mut j: usize = 0;
        while j < req_shape.link[i].messages.len() {
            let c = req_shape.link[i].messages[j].leaf_class + 1;
            if c > next_cls {
                next_cls = c;
            }
            j += 1;
        }
        i += 1;
    }
    next_cls
}

struct RequestSizedBundle {
    d: Derived,
    proof_codes: Codes,
    batch: LinSized,
}

fn size_request_frame_and_lin(
    par: &Parameters,
    req_shape: &mut ReqShape,
    open_rows: &[u64],
    pending_rows: u64,
    matrix_rows: u64,
) -> Result<RequestSizedBundle, ConfigureError> {
    req_shape.answers = par.answers;
    let rload = req_load(req_shape, par.link.log_ell, par.link.mask_log_ell, open_rows);
    let groups = req_groups(req_shape);
    let fshape = FrameShape {
        link_rows_log: rload.k,
        last_rows_log: groups[groups.len() - 1].k,
        link_cube_bits: rload.cube_bits,
        link_slots: rload.slots,
        link_messages: max_link_messages(req_shape),
        link_batched_rows: rload.rows + rload.rows_a_draw * 4096,
        index_rows: matrix_rows,
    };
    let d = match derive_frame(par, &fshape) {
        Some(x) => x,
        None => return Err(ConfigureError::DeriveFailed),
    };
    let s = d.set;
    let mut proof_codes = Codes::empty();
    req_shape.last = iopp_stages_into_codes(&d.last.stages, &mut proof_codes);
    req_shape.code = 0;
    req_shape.mask_code = 0;
    req_shape.answers = par.answers;
    req_shape.choice.masks_ride = true;

    let mut batch_lines = lin_lines(par, matrix_rows, false);
    let extra_masks = if pending_rows > 1 {
        batt_masks(par.block_log)
    } else {
        0
    };
    let needed_masks = pending_rows + extra_masks;
    batch_lines.input_mask_rows =
        mask_rows_for(needed_masks, 1u64 << par.own.mask_log_ell, par.answers);
    if batch_lines.input_mask_rows == 0 {
        return Err(ConfigureError::LinFailed);
    }
    let batch = match lin_sized(&s, &batch_lines, &d.table, &mut proof_codes) {
        Some(x) => x,
        None => return Err(ConfigureError::LinFailed),
    };
    let mut masks = batch.input;
    masks.leaf_class = next_leaf_class_in_links(req_shape);
    req_shape.at_start.push(masks);
    Ok(RequestSizedBundle {
        d,
        proof_codes,
        batch,
    })
}

fn plan_request_three_chains(
    par: &Parameters,
    d: &Derived,
    proof_codes: &Codes,
    req_shape: &ReqShape,
    batch: &LinSized,
    open_rows: &[u64],
    pending_rows: u64,
    sub_moment_plans: &[Vec<Plan>],
) -> Result<(Planned, Planned, Planned), ConfigureError> {
    let s = d.set;
    let tbl_tree = table_tree_size(&s, par);
    let mut p_first = Plan::new(s, Scope::Request);
    plan_request_segments(
        &mut p_first,
        proof_codes,
        req_shape,
        &d.link.group,
        &d.last.stages,
        open_rows,
        &batch.own.stages[0].g,
        sub_moment_plans,
    );
    plan_member_rows(&mut p_first, pending_rows, batch.shape.k_col());
    lin_plan_first(&mut p_first, proof_codes, batch);
    plan_seal(&mut p_first);
    let proof_first = p_first.finish();

    let mut p_sh = Plan::new(s, Scope::Shared);
    lin_plan_shared(&mut p_sh, proof_codes, batch, &tbl_tree);
    plan_seal(&mut p_sh);
    let proof_shared = p_sh.finish();

    let mut p_sec = Plan::new(s, Scope::Request);
    let in_trees = match tree_sizes(&mut p_sec, proof_codes, &[batch.input]) {
        Some(t) => t,
        None => return Err(ConfigureError::PlanDoesNotHold),
    };
    lin_plan_second(&mut p_sec, proof_codes, batch, &in_trees);
    let proof_second = p_sec.finish();

    if !proof_first.holds() || !proof_shared.holds() || !proof_second.holds() {
        return Err(ConfigureError::PlanDoesNotHold);
    }
    Ok((proof_first, proof_shared, proof_second))
}

pub fn configure_request_proof(
    par: &Parameters,
    configuration: Digest,
    mut req_shape: ReqShape,
    layout: ReqLayout,
    identifiers: Vec<u64>,
    open_rows: &[u64],
    pending_rows: u64,
    matrix_rows: u64,
    sub_moment_plans: &[Vec<Plan>],
) -> Result<FullRequestConfigured, ConfigureError> {
    if identifiers.len() != req_shape.link.len()
        || open_rows.len() != req_shape.link.len()
        || pending_rows == 0
    {
        return Err(ConfigureError::ReqFault);
    }
    let bundle = try_res!(size_request_frame_and_lin(
        par,
        &mut req_shape,
        open_rows,
        pending_rows,
        matrix_rows
    ));
    if lin_fault(&bundle.proof_codes, &bundle.batch.shape)
        || req_fault(&bundle.proof_codes, &req_shape)
    {
        return Err(ConfigureError::ReqFault);
    }
    if !req_layout_valid(&bundle.proof_codes, &req_shape, &layout) {
        return Err(ConfigureError::ReqLayoutFault);
    }
    let (proof_first, proof_shared, proof_second) = try_res!(plan_request_three_chains(
        par,
        &bundle.d,
        &bundle.proof_codes,
        &req_shape,
        &bundle.batch,
        open_rows,
        pending_rows,
        sub_moment_plans
    ));
    if hiding_missed_request(
        par,
        &bundle.proof_codes,
        &bundle.batch.shape,
        &bundle.batch.input.shape,
        &req_shape,
        pending_rows,
        &proof_first,
        &proof_shared,
        &proof_second,
        sub_moment_plans,
    ) {
        return Err(ConfigureError::PlanDoesNotHold);
    }
    let fixed = RequestFixed {
        configuration,
        codes: bundle.proof_codes,
        lin: bundle.batch.shape,
        shape: req_shape,
        layout,
        identifiers,
        pending_rows,
        binding: LinBindingShape {
            log_leaves: ceil_log2(par.slots),
            salt_bytes: bundle.d.set.salt_bytes,
            non_zk: par.non_zk,
        },
    };
    Ok(FullRequestConfigured {
        fixed,
        proof_first,
        proof_shared,
        proof_second,
    })
}
