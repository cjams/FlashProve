//! Request-frame verifier (`ReqVerifier`, `ReqRows`, `laid_tensor`, `laid_form`, `ChainCheck`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/laid.h`
//! - `FlashProve/blocks/iop/req_rows.h`
//! - `FlashProve/blocks/iop/req.h`
//! - `FlashProve/verifier/src/vf_request_chain.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::VerifierSession;
use crate::configure::{
    fold_mask_notice, laid_block_ok, req_groups, req_layout_valid, ArrayName, OracleNotice,
    ReqGroup, ReqLayout, ReqMessage, ReqShape, NONE_ID,
};
use crate::field::{mul_e, one_e, sub_e, zero_e, GoldilocksE};
use crate::iop::context::{
    cs_sigma_verify, fold_verify, iopp_verify, send_verify, AnswersRound, Cut, FoldMask,
    FoldShape, SingleRows, SwitchTarget, VerifierContext,
};
use crate::iop::tensor::{
    bat_combine, Form, GroupId, GroupLayout, OracleId, Part, Row, RowKind, Run, Statement, Tensor,
};
use crate::numbers::RoundName;
use crate::params::LaidBlock;
use crate::reader::SliceReader;

// ---- IndexWeights & laid_tensor / laid_form (blocks/iop/laid.h) ----

/// Weights on one index (`i` or `c`) of a laid matrix.
/// Either a product form (`lo[t]`, `hi[t]`) or a written-out dense vector `values`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct IndexWeights {
    pub lo: Vec<GoldilocksE>,
    pub hi: Vec<GoldilocksE>,
    pub is_written: bool,
    pub values: Vec<GoldilocksE>,
}

impl IndexWeights {
    /// Product form `eq(point)` where `point[t]` belongs to bit `t` (LSB-first) of the index.
    pub fn eq_lsb(point: &[GoldilocksE]) -> Self {
        let mut lo: Vec<GoldilocksE> = Vec::new();
        let mut hi: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < point.len() {
            lo.push(sub_e(one_e(), point[i]));
            hi.push(point[i]);
            i += 1;
        }
        IndexWeights {
            lo,
            hi,
            is_written: false,
            values: Vec::new(),
        }
    }

    /// Product form `index i -> base^i` for `i < 2^bits`.
    pub fn powers(mut base: GoldilocksE, bits: u32) -> Self {
        let mut lo: Vec<GoldilocksE> = Vec::new();
        let mut hi: Vec<GoldilocksE> = Vec::new();
        let mut t: u32 = 0;
        while t < bits {
            lo.push(one_e());
            hi.push(base);
            base = mul_e(base, base);
            t += 1;
        }
        IndexWeights {
            lo,
            hi,
            is_written: false,
            values: Vec::new(),
        }
    }

    /// Written-out dense weights vector.
    pub fn written(values: Vec<GoldilocksE>) -> Self {
        IndexWeights {
            lo: Vec::new(),
            hi: Vec::new(),
            is_written: true,
            values,
        }
    }
}

fn push_bit_of_x(
    b: &LaidBlock,
    low_bits: u32,
    x_bit: u32,
    on_i: &IndexWeights,
    on_c: &IndexWeights,
    t: &mut Tensor,
    dense_bits: &mut Vec<u32>,
    dense_vars: &mut Vec<u32>,
) -> bool {
    let of_i = (x_bit < low_bits) == b.i_is_low;
    let bit = if x_bit < low_bits {
        x_bit
    } else {
        x_bit - low_bits
    };
    let w = if of_i { on_i } else { on_c };
    if w.is_written {
        dense_bits.push(bit);
        dense_vars.push(t.vars);
        t.push(one_e(), one_e())
    } else {
        let bi = bit as usize;
        if bi >= w.lo.len() || bi >= w.hi.len() {
            return false;
        }
        t.push(w.lo[bi], w.hi[bi])
    }
}

fn apply_above_bits(w: &IndexWeights, first: u64, bits: u32, scalar: GoldilocksE) -> Option<GoldilocksE> {
    if w.is_written {
        return Some(scalar);
    }
    let n = w.lo.len();
    if n < 64 && (first >> n) != 0 {
        return None;
    }
    let mut s = scalar;
    let mut i = bits as usize;
    while i < n {
        let factor = if ((first >> i) & 1) != 0 {
            w.hi[i]
        } else {
            w.lo[i]
        };
        s = mul_e(s, factor);
        i += 1;
    }
    Some(s)
}

fn apply_written_values(
    w: &IndexWeights,
    first: u64,
    dense_bits: &[u32],
    dense_vars: &[u32],
    t: &mut Tensor,
) -> bool {
    let n_dense = dense_bits.len();
    if n_dense == 0 {
        let idx = first as usize;
        if idx >= w.values.len() {
            return false;
        }
        t.scalar = mul_e(t.scalar, w.values[idx]);
        return true;
    }
    if n_dense >= 26 {
        return false;
    }
    let mut dv: Vec<u32> = Vec::new();
    let mut k: usize = 0;
    while k < n_dense {
        dv.push(0);
        k += 1;
    }
    let mut j: usize = 0;
    let mut ok_flag = true;
    while j < n_dense && ok_flag {
        let pos = dense_bits[j] as usize;
        if pos >= n_dense {
            ok_flag = false;
        } else {
            dv[pos] = dense_vars[j];
        }
        j += 1;
    }
    if !ok_flag {
        return false;
    }
    let count = 1usize << n_dense;
    let first_u = first as usize;
    if first_u > w.values.len() || count > w.values.len() - first_u {
        return false;
    }
    let mut vals: Vec<GoldilocksE> = Vec::new();
    let mut m: usize = 0;
    while m < count {
        vals.push(w.values[first_u + m]);
        m += 1;
    }
    t.dense_vars = dv;
    t.dense_values = vals;
    true
}

/// Convert a single `LaidBlock` into a `Tensor` over a table of `2^table_row_bits` rows
/// and `2^table_place_bits` places (matches `blk::laid_tensor`).
pub fn laid_tensor(
    b: &LaidBlock,
    table_row_bits: u32,
    table_place_bits: u32,
    on_i: &IndexWeights,
    on_c: &IndexWeights,
    scalar: GoldilocksE,
) -> Option<Tensor> {
    if !laid_block_ok(b, table_row_bits, table_place_bits) {
        return None;
    }
    if on_i.is_written && on_c.is_written {
        return None;
    }
    let mut t = Tensor::one();
    t.scalar = scalar;
    let mut dense_bits: Vec<u32> = Vec::new();
    let mut dense_vars: Vec<u32> = Vec::new();
    let low_bits = if b.i_is_low { b.bits_i } else { b.bits_c };
    let mut x = b.place_bits;
    let x_end = b.place_bits + b.row_bits;
    let mut ok_flag = true;
    while x < x_end && ok_flag {
        if !push_bit_of_x(b, low_bits, x, on_i, on_c, &mut t, &mut dense_bits, &mut dense_vars) {
            ok_flag = false;
        }
        x += 1;
    }
    if !ok_flag {
        return None;
    }
    let row_pad = table_row_bits - b.row_bits;
    let v_after_rows = t.vars;
    if !t.insert_choice(v_after_rows, row_pad, b.first_row >> b.row_bits) {
        return None;
    }
    let mut xp: u32 = 0;
    while xp < b.place_bits && ok_flag {
        if !push_bit_of_x(b, low_bits, xp, on_i, on_c, &mut t, &mut dense_bits, &mut dense_vars) {
            ok_flag = false;
        }
        xp += 1;
    }
    if !ok_flag {
        return None;
    }
    let place_pad = table_place_bits - b.place_bits;
    let v_after_places = t.vars;
    if !t.insert_choice(v_after_places, place_pad, b.first_place >> b.place_bits) {
        return None;
    }
    t.scalar = try_opt!(apply_above_bits(on_i, b.first_i, b.bits_i, t.scalar));
    t.scalar = try_opt!(apply_above_bits(on_c, b.first_c, b.bits_c, t.scalar));
    if on_i.is_written {
        if !apply_written_values(on_i, b.first_i, &dense_bits, &dense_vars, &mut t) {
            return None;
        }
    } else if on_c.is_written {
        if !apply_written_values(on_c, b.first_c, &dense_bits, &dense_vars, &mut t) {
            return None;
        }
    }
    Some(t)
}

/// Sum of `laid_tensor` over all blocks of a matrix (matches `blk::laid_form`).
pub fn laid_form(
    blocks: &[LaidBlock],
    table_row_bits: u32,
    table_place_bits: u32,
    on_i: &IndexWeights,
    on_c: &IndexWeights,
    scalar: GoldilocksE,
) -> Option<Form> {
    let mut f = Form::empty();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < blocks.len() && ok_flag {
        match laid_tensor(&blocks[i], table_row_bits, table_place_bits, on_i, on_c, scalar) {
            Some(t) => f.add_tensor(t),
            None => ok_flag = false,
        }
        i += 1;
    }
    if ok_flag { Some(f) } else { None }
}

// ---- ReqTerm / ReqEquation / ReqRows (blocks/iop/req_rows.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ReqTerm {
    pub born: usize,
    pub array: ArrayName,
    pub scale: GoldilocksE,
    pub on_rows: IndexWeights,
    pub on_columns: IndexWeights,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ReqEquation {
    pub terms: Vec<ReqTerm>,
    pub on_masks: Vec<GoldilocksE>,
    pub target: GoldilocksE,
}

// ---- ReqVerifier (blocks/iop/req.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum ReqNext {
    First,
    LaterOrClose,
    Done,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ReqVerifier {
    pub shape: ReqShape,
    pub groups: Vec<ReqGroup>,
    pub next: ReqNext,
    pub link: usize,
    pub moment: u32,
    pub group: GroupId,
    pub kept_before: Vec<OracleId>,
    pub at_start: Vec<OracleId>,
    pub own: Vec<OracleId>,
    pub plain: Vec<GoldilocksE>,
    pub mask: FoldMask,
    pub has_rows: bool,
    pub rows: SingleRows,
}

fn empty_single_rows() -> SingleRows {
    SingleRows {
        base_code: 0,
        mask_code: 0,
        layout: GroupLayout::empty(),
        gamma: Vec::new(),
        masks: 0,
        fresh: NONE_ID,
        c: Form::empty(),
        kept: Vec::new(),
        d: Vec::new(),
        target: zero_e(),
        kept_rows: 0,
    }
}

fn req_messages_at_moment(link_msgs: &[ReqMessage], moment: u32) -> Vec<ReqMessage> {
    let mut out: Vec<ReqMessage> = Vec::new();
    let mut i: usize = 0;
    while i < link_msgs.len() {
        if link_msgs[i].moment == moment {
            out.push(link_msgs[i]);
        }
        i += 1;
    }
    out
}

fn req_notices_of(msgs: &[ReqMessage]) -> Vec<OracleNotice> {
    let mut out: Vec<OracleNotice> = Vec::new();
    let mut i: usize = 0;
    while i < msgs.len() {
        out.push(OracleNotice {
            shape: msgs[i].shape,
            leaf_class: msgs[i].leaf_class,
        });
        i += 1;
    }
    out
}

fn req_fold_shape(s: &ReqShape, g: &ReqGroup, mut layout: GroupLayout) -> FoldShape {
    layout.k = g.k;
    layout.h = g.h;
    FoldShape {
        base_code: s.code,
        mask_code: s.mask_code,
        layout,
        mask_leaf_class: 0,
    }
}

fn req_switch_target(g: &ReqGroup) -> SwitchTarget {
    SwitchTarget {
        shape: g.target.shape,
        leaf_class: g.target.leaf_class,
        main: Cut {
            in_mask: false,
            first_row: 0,
            bits: 0,
        },
        rest: Cut {
            in_mask: false,
            first_row: 1,
            bits: 0,
        },
        kept: g.target.kept.clone(),
    }
}

fn req_join_own(
    st: &mut Statement,
    group: GroupId,
    msgs: &[ReqMessage],
    ids: &[OracleId],
    own: &mut Vec<OracleId>,
) -> bool {
    if msgs.len() != ids.len() {
        return false;
    }
    let mut i: usize = 0;
    let mut ok_flag = true;
    while i < msgs.len() && ok_flag {
        if !st.join(group, ids[i], msgs[i].life > 0) {
            ok_flag = false;
        } else {
            own.push(ids[i]);
        }
        i += 1;
    }
    ok_flag
}

impl ReqVerifier {
    pub fn new(v: &VerifierContext, shape: ReqShape) -> Option<Self> {
        if shape.answers != v.ch.plan.set.samples || shape.link.len() == 0 {
            return None;
        }
        let groups = req_groups(&shape);
        Some(ReqVerifier {
            shape,
            groups,
            next: ReqNext::First,
            link: 0,
            moment: 0,
            group: NONE_ID,
            kept_before: Vec::new(),
            at_start: Vec::new(),
            own: Vec::new(),
            plain: Vec::new(),
            mask: FoldMask::none(),
            has_rows: false,
            rows: empty_single_rows(),
        })
    }

    pub fn where_oracle(&self, born: usize, message: usize) -> Option<OracleId> {
        if !(self.next == ReqNext::LaterOrClose) {
            return None;
        }
        if born == self.link {
            if message < self.own.len() {
                return Some(self.own[message]);
            }
            return None;
        }
        let list = &self.groups[self.link].born;
        let n_list = list.len();
        let mut i: usize = 0;
        let mut found_idx: Option<usize> = None;
        while i < n_list && found_idx.is_none() {
            if list[i].link == born && list[i].msg == message {
                found_idx = Some(i);
            }
            i += 1;
        }
        match found_idx {
            Some(idx) => {
                if idx < self.kept_before.len() {
                    Some(self.kept_before[idx])
                } else {
                    None
                }
            }
            None => None,
        }
    }

    fn first_oracles(
        &mut self,
        v: &mut VerifierContext,
        with: &[OracleNotice],
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> Option<Vec<OracleId>> {
        if self.link == 0 {
            return send_verify(v, with, AnswersRound::Own, r);
        }
        if !self.has_rows {
            v.ch.refuse(r);
            return None;
        }
        let target = req_switch_target(&self.groups[self.link]);
        let sw = try_opt!(cs_sigma_verify(v, &self.rows, &target, self.group, with, r, session));
        self.kept_before = sw.kept;
        Some(sw.with)
    }

    pub fn first(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> Option<Vec<OracleId>> {
        if !(self.next == ReqNext::First) || self.link >= self.shape.link.len() {
            v.ch.refuse(r);
            return None;
        }
        let own_msgs = req_messages_at_moment(&self.shape.link[self.link].messages, 0);
        let mut with = req_notices_of(&own_msgs);
        let h_fold = self.groups[self.link].h;
        with.push(fold_mask_notice(self.shape.mask_code, h_fold, 0));
        if self.link == 0 {
            let mut ai: usize = 0;
            while ai < self.shape.at_start.len() {
                with.push(self.shape.at_start[ai]);
                ai += 1;
            }
        }
        self.group = try_opt!(v.st.new_group(self.shape.code, self.shape.mask_code));
        self.moment = 1;
        self.own = Vec::new();
        let n_plain = self.shape.link[self.link].plain as usize;
        let mut plain_vals: Vec<GoldilocksE> = Vec::new();
        let mut pi: usize = 0;
        let mut ok_flag = true;
        while pi < n_plain && ok_flag {
            match v.ch.recv_e(r) {
                Some(x) => plain_vals.push(x),
                None => ok_flag = false,
            }
            pi += 1;
        }
        if !ok_flag {
            v.ch.refuse(r);
            return None;
        }
        if n_plain > 0 && !v.ch.close_empty(RoundName::Reply, r) {
            return None;
        }
        self.plain = plain_vals;
        let all_ids = try_opt!(self.first_oracles(v, &with, r, session));
        let n_own = own_msgs.len();
        if all_ids.len() < n_own + 1 {
            v.ch.refuse(r);
            return None;
        }
        self.mask = FoldMask { id: all_ids[n_own] };
        let mut k = n_own + 1;
        while k < all_ids.len() {
            self.at_start.push(all_ids[k]);
            k += 1;
        }
        let mut own_ids: Vec<OracleId> = Vec::new();
        let mut j: usize = 0;
        while j < n_own {
            own_ids.push(all_ids[j]);
            j += 1;
        }
        if !req_join_own(&mut v.st, self.group, &own_msgs, &own_ids, &mut self.own) {
            v.ch.refuse(r);
            return None;
        }
        self.next = ReqNext::LaterOrClose;
        Some(own_ids)
    }

    pub fn later(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
    ) -> Option<Vec<OracleId>> {
        if !(self.next == ReqNext::LaterOrClose)
            || self.moment >= self.shape.link[self.link].moments()
        {
            v.ch.refuse(r);
            return None;
        }
        let own_msgs = req_messages_at_moment(&self.shape.link[self.link].messages, self.moment);
        self.moment += 1;
        let notices = req_notices_of(&own_msgs);
        let ids = try_opt!(send_verify(v, &notices, AnswersRound::Own, r));
        if !req_join_own(&mut v.st, self.group, &own_msgs, &ids, &mut self.own) {
            v.ch.refuse(r);
            return None;
        }
        Some(ids)
    }

    pub fn close(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
    ) -> bool {
        if !(self.next == ReqNext::LaterOrClose)
            || self.moment != self.shape.link[self.link].moments()
        {
            v.ch.refuse(r);
            return false;
        }
        let in_run = match v.st.begin_run(self.group) {
            Some(ir) => ir,
            None => {
                v.ch.refuse(r);
                return false;
            }
        };
        if in_run.layout.k != self.groups[self.link].k || in_run.layout.h != self.groups[self.link].h {
            v.ch.refuse(r);
            return false;
        }
        let f_shape = req_fold_shape(&self.shape, &self.groups[self.link], in_run.layout.clone());
        let theta = match v.ch.close_algebraic_draw_one(RoundName::Bat, r) {
            Some(t) => t,
            None => return false,
        };
        let row = match bat_combine(&v.st, self.group, &in_run, theta) {
            Some(rw) => rw,
            None => {
                v.ch.refuse(r);
                return false;
            }
        };
        let sr = match fold_verify(v, &f_shape, row, self.mask, r) {
            Some(s) => s,
            None => return false,
        };
        self.rows = sr;
        self.has_rows = true;
        self.mask = FoldMask::none();
        self.link += 1;
        self.next = ReqNext::First;
        v.ch.is_ok()
    }

    pub fn finish(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> bool {
        if !(self.next == ReqNext::First) || self.link != self.shape.link.len() {
            v.ch.refuse(r);
            return false;
        }
        self.group = match v.st.new_group(self.shape.code, self.shape.mask_code) {
            Some(g) => g,
            None => {
                v.ch.refuse(r);
                return false;
            }
        };
        self.moment = 1;
        self.own = Vec::new();
        if !self.has_rows {
            v.ch.refuse(r);
            return false;
        }
        let target = req_switch_target(&self.groups[self.link]);
        let h_last = self.groups[self.link].h;
        let with = [fold_mask_notice(self.shape.mask_code, h_last, 0)];
        let sw = match cs_sigma_verify(v, &self.rows, &target, self.group, &with, r, session) {
            Some(s) => s,
            None => return false,
        };
        if sw.with.len() < 1 {
            v.ch.refuse(r);
            return false;
        }
        self.mask = FoldMask { id: sw.with[0] };
        self.next = ReqNext::Done;
        iopp_verify(v, self.group, &self.shape.last, self.shape.choice, self.mask, r, session)
    }
}

// ---- ReqRows::row (blocks/iop/req_rows.h) ----

fn req_add_term(
    st: &Statement,
    frame: &ReqVerifier,
    layout: &ReqLayout,
    term: &ReqTerm,
    row: &mut Row,
) -> bool {
    let arr_idx = match layout.find(term.born, term.array) {
        Some(idx) => idx,
        None => return false,
    };
    let arr = &layout.link[term.born][arr_idx];
    let o = match frame.where_oracle(term.born, arr.message) {
        Some(id) => id,
        None => return false,
    };
    let rb = st.row_bits(o, Part::Main);
    let pb = st.place_bits(o, Part::Main);
    let form = match laid_form(&arr.laid.blocks, rb, pb, &term.on_rows, &term.on_columns, term.scale) {
        Some(f) => f,
        None => return false,
    };
    row.add_form(o, form);
    true
}

/// Build the linear claim `Row` for the current segment's `ReqEquation`.
pub fn req_build_row(
    st: &mut Statement,
    frame: &ReqVerifier,
    layout: &ReqLayout,
    eq: &ReqEquation,
) -> Option<Row> {
    let mut row = Row::empty(RowKind::Plain);
    let mut ok_flag = true;
    let mut ti: usize = 0;
    while ti < eq.terms.len() && ok_flag {
        if !req_add_term(st, frame, layout, &eq.terms[ti], &mut row) {
            ok_flag = false;
        }
        ti += 1;
    }
    if !ok_flag {
        return None;
    }
    if eq.on_masks.len() > 0 {
        let msgs = &frame.shape.link[frame.link].messages;
        let mut m: Option<usize> = None;
        let mut i: usize = 0;
        while i < msgs.len() && m.is_none() {
            if msgs[i].shape.mask_rows > 0 {
                m = Some(i);
            }
            i += 1;
        }
        let m_idx = try_opt!(m);
        if msgs[m_idx].shape.mask_rows != 1 {
            return None;
        }
        let o = try_opt!(frame.where_oracle(frame.link, m_idx));
        let taken = try_opt!(st.oracles[o as usize].ledger.take_n(eq.on_masks.len()));
        if taken.len() == 0
            || taken[0].index != 0
            || (taken[taken.len() - 1].index as usize) + 1 != taken.len()
        {
            return None;
        }
        row.add_run(Run {
            oracle: o,
            part: Part::Mask,
            first: 0,
            step: 1,
            coeffs: eq.on_masks.clone(),
        });
    }
    row.target = eq.target;
    Some(row)
}

// ---- ChainCheck (verifier/src/vf_request_chain.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ChainCheck {
    pub frame: ReqVerifier,
    pub layout: ReqLayout,
    pub sent: Vec<OracleId>,
    pub is_good: bool,
    pub in_link: bool,
    pub moments: u32,
}

impl ChainCheck {
    pub fn new(v: &VerifierContext, shape: ReqShape, layout: ReqLayout) -> Option<Self> {
        if !req_layout_valid(&v.st.codes, &shape, &layout) {
            return None;
        }
        let frame = try_opt!(ReqVerifier::new(v, shape));
        Some(ChainCheck {
            frame,
            layout,
            sent: Vec::new(),
            is_good: true,
            in_link: false,
            moments: 0,
        })
    }

    pub fn first(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> bool {
        if !self.is_good || self.in_link || self.frame.link >= self.frame.shape.link.len() {
            self.is_good = false;
            return false;
        }
        self.in_link = true;
        self.moments = 1;
        match self.frame.first(v, r, session) {
            Some(ids) => {
                self.sent = ids;
                true
            }
            None => {
                self.is_good = false;
                false
            }
        }
    }

    pub fn later(&mut self, v: &mut VerifierContext, r: &mut SliceReader<'_>) -> bool {
        if !self.is_good
            || !self.in_link
            || self.moments >= self.frame.shape.link[self.frame.link].moments()
        {
            self.is_good = false;
            return false;
        }
        self.moments += 1;
        match self.frame.later(v, r) {
            Some(ids) => {
                self.sent = ids;
                true
            }
            None => {
                self.is_good = false;
                false
            }
        }
    }

    pub fn close(
        &mut self,
        v: &mut VerifierContext,
        equation: &ReqEquation,
        r: &mut SliceReader<'_>,
    ) -> bool {
        if !self.is_good
            || !self.in_link
            || self.moments != self.frame.shape.link[self.frame.link].moments()
        {
            self.is_good = false;
            return false;
        }
        self.in_link = false;
        let row = match req_build_row(&mut v.st, &self.frame, &self.layout, equation) {
            Some(rw) => rw,
            None => {
                self.is_good = false;
                v.ch.refuse(r);
                return false;
            }
        };
        if !v.st.add_row(self.frame.group, row) {
            self.is_good = false;
            v.ch.refuse(r);
            return false;
        }
        let closed = self.frame.close(v, r);
        self.is_good = closed;
        closed
    }

    pub fn finish(
        &mut self,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> bool {
        if !self.is_good || self.in_link || self.frame.link != self.frame.shape.link.len() {
            self.is_good = false;
            return false;
        }
        let yes = self.frame.finish(v, r, session);
        self.is_good = false;
        yes
    }
}
