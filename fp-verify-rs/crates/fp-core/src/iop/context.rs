//! Verifier IOP execution context (`PlannedChannel`, `TreeBook`, `Opened`, `VerifierContext`)
//! and core IOPP blocks (`SEND`, `BAT`, `SPLIT`, `FOLD`, `CS`/`CS^sigma`, `BASE`, `IOPP`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/{context,send,bat,split,single_rows,fold,cs,base_case,iopp}.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::{ChainKind, FirstQuery, SampleSeed, VerifierSession, VerifierTranscript};
use crate::code::{
    generator_at, generator_row_message, generator_row_tail, mask_position, short_position,
    symbol_at_e,
};
use crate::configure::{
    fold_mask_notice, lay_trees, Codes, IoppChoice, IoppStageSpec, KeptTarget, OracleNotice,
    OracleSpec, NONE_ID,
};
use crate::field::{
    add_e, ceil_log2, mul_e, neg_e, of_f, one_e, sub_e, zero_e, GoldilocksE, GoldilocksF,
    E_DEGREE,
};
use crate::hash::Digest;
use crate::iop::iopp::{
    fold_kept_factor, fold_low, fold_mask_form, fold_mask_weights, free_mask_entries, inner_e,
    send_cube, send_pad, FoldVerifierRounds, OraclePart, PadPlace,
};
use crate::iop::psc::{MaskLedger, MaskSlot};
use crate::iop::tensor::{
    bat_combine, pad_place_to_slot, spec_to_oracle_shape, Form, GroupId, GroupLayout, GroupRow,
    KeptForm, OracleId, PadSlot, Part, Row, RowKind, Run, Statement, Tensor,
};
use crate::numbers::{PlanRound, Planned, RoundName};
use crate::reader::SliceReader;
use crate::tree::{check_opening_recorded, read_opening, Opening, OracleTreeShape, PositionList};

// ---- PlannedChannel: VerifierTranscript paired with Planned round cursor ----

pub struct PlannedChannel {
    pub tr: VerifierTranscript,
    pub plan: Planned,
    pub cursor: usize,
    pub last_round_idx: usize,
    pub has_last_round: bool,
    pub session_started: bool,
}

impl PlannedChannel {
    pub fn start(
        plan: Planned,
        fq: FirstQuery,
        configuration: Digest,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
    ) -> Option<Self> {
        let nb = plan.set.nonce_bytes as usize;
        let tr = try_opt!(VerifierTranscript::start(fq, configuration, nb, r));
        session.note_chain_start();
        Some(PlannedChannel {
            tr,
            plan,
            cursor: 0,
            last_round_idx: 0,
            has_last_round: false,
            session_started: true,
        })
    }

    pub fn is_ok(&self) -> bool {
        self.tr.is_ok()
    }

    pub fn refuse(&mut self, r: &mut SliceReader<'_>) {
        self.tr.refuse(r);
    }

    /// Advance past any `RoundName::Record` entries and check the next planned round matches `expected`.
    fn next_planned_round(&mut self, expected: RoundName, r: &mut SliceReader<'_>) -> Option<usize> {
        while self.cursor < self.plan.rounds.len()
            && self.plan.rounds[self.cursor].name == RoundName::Record
        {
            self.cursor += 1;
        }
        if self.cursor >= self.plan.rounds.len() {
            self.tr.refuse(r);
            return None;
        }
        if !(self.plan.rounds[self.cursor].name == expected) {
            self.tr.refuse(r);
            return None;
        }
        let idx = self.cursor;
        self.cursor += 1;
        self.last_round_idx = idx;
        self.has_last_round = true;
        Some(idx)
    }

    pub fn last_round(&self) -> Option<&PlanRound> {
        if self.has_last_round && self.last_round_idx < self.plan.rounds.len() {
            Some(&self.plan.rounds[self.last_round_idx])
        } else {
            None
        }
    }

    pub fn recv_u64(&mut self, r: &mut SliceReader<'_>) -> Option<u64> {
        self.tr.recv_u64(r)
    }

    pub fn recv_f(&mut self, r: &mut SliceReader<'_>) -> Option<GoldilocksF> {
        self.tr.recv_f(r)
    }

    pub fn recv_e(&mut self, r: &mut SliceReader<'_>) -> Option<GoldilocksE> {
        self.tr.recv_e(r)
    }

    pub fn recv_digest(&mut self, r: &mut SliceReader<'_>) -> Option<Digest> {
        self.tr.recv_digest(r)
    }

    pub fn close_round_named(
        &mut self,
        expected: RoundName,
        kind: ChainKind,
        r: &mut SliceReader<'_>,
    ) -> Option<usize> {
        let idx = try_opt!(self.next_planned_round(expected, r));
        let work_bits = self.plan.rounds[idx].work_bits;
        if self.tr.message.len() as u64 != self.plan.rounds[idx].message_bytes {
            self.tr.refuse(r);
            return None;
        }
        if !self.tr.close_round(r, kind, work_bits) {
            return None;
        }
        Some(idx)
    }

    pub fn close_empty(&mut self, expected: RoundName, r: &mut SliceReader<'_>) -> bool {
        match self.close_round_named(expected, ChainKind::Empty, r) {
            Some(_) => true,
            None => false,
        }
    }

    pub fn close_epsilon(&mut self, expected: RoundName, r: &mut SliceReader<'_>) -> Option<GoldilocksE> {
        try_opt!(self.close_round_named(expected, ChainKind::Epsilon, r));
        let e = self.tr.draw_e(r);
        if self.tr.is_ok_with(r) { Some(e) } else { None }
    }

    pub fn close_algebraic(&mut self, expected: RoundName, r: &mut SliceReader<'_>) -> Option<usize> {
        self.close_round_named(expected, ChainKind::Algebraic, r)
    }

    pub fn close_algebraic_draw_one(
        &mut self,
        expected: RoundName,
        r: &mut SliceReader<'_>,
    ) -> Option<GoldilocksE> {
        try_opt!(self.close_algebraic(expected, r));
        let x = self.tr.draw_e(r);
        if self.tr.is_ok_with(r) { Some(x) } else { None }
    }

    pub fn close_algebraic_draw_n(
        &mut self,
        expected: RoundName,
        count: usize,
        r: &mut SliceReader<'_>,
    ) -> Option<Vec<GoldilocksE>> {
        try_opt!(self.close_algebraic(expected, r));
        let mut out: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        let mut ok_flag = true;
        while i < count && ok_flag {
            let x = self.tr.draw_e(r);
            if !self.tr.is_ok_with(r) {
                ok_flag = false;
            } else {
                out.push(x);
            }
            i += 1;
        }
        if ok_flag { Some(out) } else { None }
    }

    pub fn close_positions_draw(
        &mut self,
        expected: RoundName,
        log_n: u32,
        r: &mut SliceReader<'_>,
    ) -> Option<PositionList> {
        let idx = try_opt!(self.close_round_named(expected, ChainKind::Positions, r));
        let count = self.plan.rounds[idx].draw_positions as usize;
        self.tr.draw_positions(r, count, log_n)
    }

    pub fn close_bits_trits(
        &mut self,
        expected: RoundName,
        count: usize,
        r: &mut SliceReader<'_>,
    ) -> Option<Vec<i8>> {
        try_opt!(self.close_round_named(expected, ChainKind::Bits, r));
        match self.tr.chain.draw_trits(count) {
            Some(v) => Some(v),
            None => {
                self.tr.refuse(r);
                None
            }
        }
    }

    pub fn draw_e(&mut self, r: &mut SliceReader<'_>) -> GoldilocksE {
        self.tr.draw_e(r)
    }

    pub fn draw_e_nonzero(&mut self, r: &mut SliceReader<'_>) -> GoldilocksE {
        self.tr.draw_e_nonzero(r)
    }

    pub fn seal(&mut self, r: &mut SliceReader<'_>) -> Option<Digest> {
        let idx = try_opt!(self.next_planned_round(RoundName::Seal, r));
        let work_bits = self.plan.rounds[idx].work_bits;
        self.tr.seal(r, work_bits)
    }

    pub fn finish(
        &mut self,
        r: &mut SliceReader<'_>,
        session: &mut VerifierSession,
        require_at_end: bool,
    ) -> bool {
        while self.cursor < self.plan.rounds.len()
            && self.plan.rounds[self.cursor].name == RoundName::Record
        {
            self.cursor += 1;
        }
        let plan_done = self.cursor == self.plan.rounds.len();
        if !plan_done {
            self.tr.refuse(r);
        }
        let ok = self.tr.finish(r, require_at_end) && plan_done;
        if self.session_started {
            session.note_chain_end(ok);
            self.session_started = false;
        }
        ok
    }
}

// ---- TreeBook & Opened (blocks/iop/context.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct OpenedColumn {
    pub main_vals: Vec<GoldilocksE>,
    pub mask_vals: Vec<GoldilocksE>,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Opened {
    pub of: Vec<Vec<OpenedColumn>>,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TreeEntry {
    pub shape: OracleTreeShape,
    pub root: Digest,
    pub parts: Vec<OracleId>,
    pub one_list: bool,
    pub lists_opened: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TreePlace {
    pub tree_idx: u32,
    pub part_idx: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TreeBook {
    pub salt_bytes: u64,
    pub non_zk: bool,
    pub run: Digest,
    pub configuration: Digest,
    pub trees: Vec<TreeEntry>,
    pub places: Vec<TreePlace>,
}

fn contains_oracle_id(v: &[OracleId], x: OracleId) -> bool {
    let mut found = false;
    let mut i: usize = 0;
    while i < v.len() && !found {
        if v[i] == x {
            found = true;
        }
        i += 1;
    }
    found
}

fn insert_unique_sorted_u32(v: &mut Vec<u32>, val: u32) {
    let mut i: usize = 0;
    while i < v.len() && v[i] < val {
        i += 1;
    }
    if i < v.len() && v[i] == val {
        return;
    }
    let mut out: Vec<u32> = Vec::new();
    let mut j: usize = 0;
    while j < i {
        out.push(v[j]);
        j += 1;
    }
    out.push(val);
    while j < v.len() {
        out.push(v[j]);
        j += 1;
    }
    *v = out;
}

fn find_u32_pos(v: &[u32], val: u32) -> Option<usize> {
    let mut found: Option<usize> = None;
    let n = v.len();
    let mut i: usize = 0;
    while i < n && found.is_none() {
        if v[i] == val {
            found = Some(i);
        }
        i += 1;
    }
    found
}

impl TreeBook {
    pub fn new(salt_bytes: u64, run: Digest, configuration: Digest, non_zk: bool) -> Self {
        TreeBook {
            salt_bytes,
            non_zk,
            run,
            configuration,
            trees: Vec::new(),
            places: Vec::new(),
        }
    }

    pub fn goes_on(&mut self, run: Digest) {
        self.run = run;
    }

    pub fn set_root(&mut self, t: u32, root: Digest) {
        self.trees[t as usize].root = root;
    }

    pub fn adopt(&mut self, t: u32, from: &TreeEntry) -> bool {
        if from.parts.len() != self.trees[t as usize].parts.len() {
            return false;
        }
        if from.one_list || self.trees[t as usize].one_list {
            return false;
        }
        self.trees[t as usize].shape = from.shape.clone();
        self.trees[t as usize].root = from.root;
        self.trees[t as usize].lists_opened = from.lists_opened;
        true
    }

    pub fn enter(
        &mut self,
        st: &mut Statement,
        sent: &[OracleNotice],
    ) -> Option<(u32, Vec<OracleId>)> {
        let lay = try_opt!(lay_trees(&st.codes, sent, self.salt_bytes, self.non_zk));
        let first = self.trees.len() as u32;
        let mut s_idx: usize = 0;
        while s_idx < lay.shapes.len() {
            let mut sh = lay.shapes[s_idx].clone();
            sh.tree_number = self.trees.len() as u32;
            sh.run = self.run;
            sh.parameters = self.configuration;
            self.trees.push(TreeEntry {
                shape: sh,
                root: Digest::zero(),
                parts: Vec::new(),
                one_list: false,
                lists_opened: 0,
            });
            s_idx += 1;
        }
        let mut ids: Vec<OracleId> = Vec::new();
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < sent.len() && ok_flag {
            match st.sent(sent[i].shape) {
                Some(o) => {
                    if (o as usize) != self.places.len() {
                        ok_flag = false;
                    } else {
                        let t_id = first + lay.tree_of[i];
                        self.places.push(TreePlace {
                            tree_idx: t_id,
                            part_idx: lay.part[i],
                        });
                        self.trees[t_id as usize].parts.push(o);
                        if sent[i].shape.answers == 0 {
                            self.trees[t_id as usize].one_list = true;
                        }
                        ids.push(o);
                    }
                }
                None => {
                    ok_flag = false;
                }
            }
            i += 1;
        }
        if ok_flag { Some((first, ids)) } else { None }
    }

    pub fn trees_of(&self, ids: &[OracleId]) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        let mut i: usize = 0;
        while i < ids.len() {
            let tid = self.places[ids[i] as usize].tree_idx;
            insert_unique_sorted_u32(&mut out, tid);
            i += 1;
        }
        out
    }

    pub fn whole_trees(&self, ids: &[OracleId]) -> bool {
        let tids = self.trees_of(ids);
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < tids.len() && ok_flag {
            let tid = tids[i] as usize;
            let mut j: usize = 0;
            while j < self.trees[tid].parts.len() && ok_flag {
                if !contains_oracle_id(ids, self.trees[tid].parts[j]) {
                    ok_flag = false;
                }
                j += 1;
            }
            i += 1;
        }
        ok_flag
    }

    pub fn list_for(&self, t: u32, at: &PositionList) -> Option<PositionList> {
        let log_n = self.trees[t as usize].shape.log_n;
        if log_n == at.log_n {
            Some(at.clone())
        } else {
            at.short_list(log_n)
        }
    }

    pub fn count_opening(&mut self, st: &Statement, t: u32) -> bool {
        let tid = t as usize;
        if self.trees[tid].one_list && self.trees[tid].lists_opened != 0 {
            return false;
        }
        let n_parts = self.trees[tid].parts.len();
        let mut first_pos: Option<usize> = None;
        let mut i: usize = 0;
        while i < n_parts && first_pos.is_none() {
            let o = self.trees[tid].parts[i];
            if st.oracles[o as usize].shape.answers > 0 {
                first_pos = Some(i);
            }
            i += 1;
        }
        let has_groups = first_pos.is_some();
        let ref_groups: Vec<GroupId> = match first_pos {
            Some(pos) => {
                let o0 = self.trees[tid].parts[pos];
                st.oracles[o0 as usize].groups.clone()
            }
            None => Vec::new(),
        };
        let mut ok_flag = true;
        let mut j: usize = 0;
        while j < n_parts && ok_flag {
            let o = self.trees[tid].parts[j];
            if st.oracles[o as usize].shape.answers > 0 {
                if !u32_vec_eq(&ref_groups, &st.oracles[o as usize].groups) {
                    ok_flag = false;
                }
            }
            j += 1;
        }
        if !ok_flag {
            return false;
        }
        if self.trees[tid].one_list && has_groups && ref_groups.len() > 1 {
            return false;
        }
        self.trees[tid].lists_opened += 1;
        true
    }

    pub fn sort_out(
        &self,
        st: &Statement,
        ids: &[OracleId],
        at: &PositionList,
        tree_ids: &[u32],
        openings: &[Opening],
    ) -> Option<Opened> {
        let mut of: Vec<Vec<OpenedColumn>> = Vec::new();
        let mut ok_flag = true;
        let mut w: usize = 0;
        while w < ids.len() && ok_flag {
            match self.extract_oracle_cols(st, ids[w], at, tree_ids, openings) {
                Some(cols) => of.push(cols),
                None => ok_flag = false,
            }
            w += 1;
        }
        if ok_flag { Some(Opened { of }) } else { None }
    }

    fn extract_oracle_cols(
        &self,
        st: &Statement,
        oid: OracleId,
        at: &PositionList,
        tree_ids: &[u32],
        openings: &[Opening],
    ) -> Option<Vec<OpenedColumn>> {
        let p = self.places[oid as usize];
        let j = try_opt!(find_u32_pos(tree_ids, p.tree_idx));
        let t = &self.trees[p.tree_idx as usize];
        let own = try_opt!(self.list_for(p.tree_idx, at));
        let s = st.oracles[oid as usize].shape;
        let mut main_skip: usize = 0;
        let mut mask_skip: usize = 0;
        let mut q: usize = 0;
        while q < (p.part_idx as usize) {
            main_skip += t.shape.main_symbols[q];
            mask_skip += t.shape.mask_symbols[q];
            q += 1;
        }
        let main_w = t.shape.main_width();
        let mask_w = t.shape.mask_width();
        let col_w = main_w + mask_w;
        let mut cols: Vec<OpenedColumn> = Vec::new();
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < at.x.len() && ok_flag {
            let short_pos = try_opt!(short_position(at.log_n, own.log_n, at.x[i]));
            match own.index_of(short_pos) {
                Some(here) => {
                    let base_off = here * col_w;
                    let mut main_vals: Vec<GoldilocksE> = Vec::new();
                    let mut mask_vals: Vec<GoldilocksE> = Vec::new();
                    let mut b: usize = 0;
                    while b < (s.main_rows as usize) {
                        let off = base_off + main_skip;
                        if s.main_deg == 1 {
                            main_vals.push(of_f(openings[j].columns[off + b].0));
                        } else {
                            let c0 = openings[j].columns[off + 3 * b].0;
                            let c1 = openings[j].columns[off + 3 * b + 1].0;
                            let c2 = openings[j].columns[off + 3 * b + 2].0;
                            main_vals.push(GoldilocksE([c0, c1, c2]));
                        }
                        b += 1;
                    }
                    let mut mb: usize = 0;
                    while mb < (s.mask_rows as usize) {
                        let off = base_off + main_w + mask_skip;
                        let c0 = openings[j].columns[off + 3 * mb].0;
                        let c1 = openings[j].columns[off + 3 * mb + 1].0;
                        let c2 = openings[j].columns[off + 3 * mb + 2].0;
                        mask_vals.push(GoldilocksE([c0, c1, c2]));
                        mb += 1;
                    }
                    cols.push(OpenedColumn {
                        main_vals,
                        mask_vals,
                    });
                }
                None => {
                    ok_flag = false;
                }
            }
            i += 1;
        }
        if ok_flag { Some(cols) } else { None }
    }
}

fn u32_vec_eq(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut eq = true;
    let mut i: usize = 0;
    while i < a.len() && eq {
        if a[i] != b[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

// ---- VerifierContext (blocks/iop/context.h) ----

pub struct VerifierContext {
    pub st: Statement,
    pub ch: PlannedChannel,
    pub book: TreeBook,
}

impl VerifierContext {
    pub fn new(codes: Codes, ch: PlannedChannel) -> Option<Self> {
        let st = try_opt!(Statement::new(codes));
        let book = TreeBook::new(
            ch.plan.set.salt_bytes,
            ch.tr.run,
            ch.tr.configuration,
            ch.plan.set.non_zk,
        );
        Some(VerifierContext { st, ch, book })
    }

    /// Continue a context on a later chain (`lin_go_on`).
    pub fn go_on(mut earlier: VerifierContext, later_ch: PlannedChannel) -> Option<Self> {
        if later_ch.plan.set.salt_bytes != earlier.book.salt_bytes {
            return None;
        }
        earlier.book.goes_on(later_ch.tr.run);
        Some(VerifierContext {
            st: earlier.st,
            ch: later_ch,
            book: earlier.book,
        })
    }
}

pub fn receive_oracles(
    v: &mut VerifierContext,
    sent: &[OracleNotice],
    r: &mut SliceReader<'_>,
) -> Option<Vec<OracleId>> {
    let (first, ids) = try_opt!(v.book.enter(&mut v.st, sent));
    let total = v.book.trees.len() as u32;
    let mut t = first;
    let mut ok_flag = true;
    while t < total && ok_flag {
        match v.ch.recv_digest(r) {
            Some(root) => v.book.set_root(t, root),
            None => ok_flag = false,
        }
        t += 1;
    }
    if ok_flag { Some(ids) } else { None }
}

fn read_one_tree_opening(
    v: &mut VerifierContext,
    tid: u32,
    at: &PositionList,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Opening> {
    if !v.book.count_opening(&v.st, tid) {
        return None;
    }
    let own = try_opt!(v.book.list_for(tid, at));
    let shape = v.book.trees[tid as usize].shape.clone();
    let root = v.book.trees[tid as usize].root;
    let op = try_opt!(read_opening(r, &shape, &own));
    let rec_idx = session.record_index(root);
    let chk = check_opening_recorded(
        root,
        &shape,
        &own,
        &op,
        &mut session.records[rec_idx].values,
    );
    if !chk.passed || chk.clashed {
        return None;
    }
    Some(op)
}

fn read_opened_loop(
    v: &mut VerifierContext,
    tids: &[u32],
    at: &PositionList,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Vec<Opening>> {
    let mut openings: Vec<Opening> = Vec::new();
    let n = tids.len();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < n && ok_flag {
        match read_one_tree_opening(v, tids[j], at, r, session) {
            Some(op) => openings.push(op),
            None => ok_flag = false,
        }
        j += 1;
    }
    if ok_flag { Some(openings) } else { None }
}

pub fn read_opened(
    v: &mut VerifierContext,
    ids: &[OracleId],
    at: &PositionList,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Opened> {
    if !v.ch.is_ok() || !v.book.whole_trees(ids) {
        v.ch.refuse(r);
        return None;
    }
    let tids = v.book.trees_of(ids);
    let openings = match read_opened_loop(v, &tids, at, r, session) {
        Some(ops) => ops,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    v.book.sort_out(&v.st, ids, at, &tids, &openings)
}

// ---- SEND (blocks/iop/send.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum AnswersRound {
    Own,
    TheCallers,
}

fn send_sample_front_e(
    z: &[GoldilocksE],
    has_main: bool,
    has_mask: bool,
    bits: u32,
    table_bits: u32,
    is_mask: bool,
) -> GoldilocksE {
    if !(has_main && has_mask) {
        return one_e();
    }
    let mut f = if is_mask {
        z[(bits - 1) as usize]
    } else {
        sub_e(one_e(), z[(bits - 1) as usize])
    };
    let mut t = table_bits;
    while t + 1 < bits {
        f = mul_e(f, sub_e(one_e(), z[t as usize]));
        t += 1;
    }
    f
}

fn send_build_sample_row(
    st: &Statement,
    o: OracleId,
    seed: &SampleSeed,
    answer: u32,
) -> Option<Row> {
    let s = st.oracles[o as usize].shape;
    let shape = try_opt!(spec_to_oracle_shape(&st.codes, &s));
    let c = send_cube(&shape);
    if seed.z.len() < (c.bits as usize) || seed.beta.is_zero() {
        return None;
    }
    let mut row = Row::empty(RowKind::Sample);
    let mut on_main = Tensor::one();
    let mut on_mask = Tensor::one();
    if c.has_main {
        let f_main = send_sample_front_e(&seed.z, c.has_main, c.has_mask, c.bits, c.main_bits, false);
        on_main = try_opt!(Tensor::eq_vec(&seed.z[..c.main_bits as usize], f_main));
    }
    if c.has_mask {
        let f_mask = send_sample_front_e(&seed.z, c.has_main, c.has_mask, c.bits, c.mask_bits, true);
        on_mask = try_opt!(Tensor::eq_vec(&seed.z[..c.mask_bits as usize], f_mask));
    }
    let pads = try_opt!(send_pad(&shape));
    let mut pi: usize = 0;
    while pi < pads.len() {
        let p = pads[pi];
        let is_mask = p.part == OraclePart::Mask;
        let part = if is_mask { Part::Mask } else { Part::Main };
        let under_z = if is_mask {
            on_mask.at(p.index)
        } else {
            on_main.at(p.index)
        };
        let coeff = if p.answer == (answer as usize) {
            sub_e(mul_e(seed.beta, p.basis), under_z)
        } else {
            neg_e(under_z)
        };
        row.add_unit(o, part, p.index, coeff);
        pi += 1;
    }
    if c.has_main {
        row.add(o, Part::Main, on_main);
    }
    if c.has_mask {
        row.add(o, Part::Mask, on_mask);
    }
    Some(row)
}

fn send_draw_one_seed(
    ch: &mut PlannedChannel,
    bits: u32,
    r: &mut SliceReader<'_>,
) -> Option<SampleSeed> {
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut t: u32 = 0;
    while t < bits && ok_flag {
        let e = ch.draw_e(r);
        if !ch.tr.is_ok_with(r) {
            ok_flag = false;
        } else {
            z.push(e);
        }
        t += 1;
    }
    if !ok_flag {
        return None;
    }
    let beta = ch.draw_e_nonzero(r);
    if !ch.tr.is_ok_with(r) {
        return None;
    }
    Some(SampleSeed { z, beta })
}

fn send_max_cube_one(st: &Statement, oid: OracleId) -> Option<(u32, u32)> {
    let s = st.oracles[oid as usize].shape;
    let shape = match spec_to_oracle_shape(&st.codes, &s) {
        Some(sh) => sh,
        None => return None,
    };
    let c = send_cube(&shape);
    Some((c.bits, s.answers))
}

fn send_max_cube(st: &Statement, todo: &[OracleId]) -> Option<(u32, u32)> {
    let mut bits: u32 = 0;
    let mut answers: u32 = 0;
    let mut ok_shape = true;
    let mut i: usize = 0;
    let n = todo.len();
    while i < n && ok_shape {
        match send_max_cube_one(st, todo[i]) {
            Some((cb, ans)) => {
                bits = if cb > bits { cb } else { bits };
                answers = if ans > answers { ans } else { answers };
            }
            None => ok_shape = false,
        }
        i += 1;
    }
    if ok_shape { Some((bits, answers)) } else { None }
}

fn send_draw_seeds(
    ch: &mut PlannedChannel,
    st: &Statement,
    todo: &[OracleId],
    r: &mut SliceReader<'_>,
) -> Option<Vec<SampleSeed>> {
    let (bits, answers) = match send_max_cube(st, todo) {
        Some(pair) => pair,
        None => {
            ch.refuse(r);
            return None;
        }
    };
    try_opt!(ch.close_round_named(RoundName::SendSeed, ChainKind::Seed, r));
    let mut seeds: Vec<SampleSeed> = Vec::new();
    let mut ok_flag = true;
    let mut a: u32 = 0;
    while a < answers && ok_flag {
        match send_draw_one_seed(ch, bits, r) {
            Some(seed) => seeds.push(seed),
            None => ok_flag = false,
        }
        a += 1;
    }
    if ok_flag { Some(seeds) } else { None }
}

fn send_admit_oracle(st: &mut Statement, o: OracleId, rows: Vec<Row>) -> bool {
    let s = st.oracles[o as usize].shape;
    let shape = match spec_to_oracle_shape(&st.codes, &s) {
        Some(sh) => sh,
        None => return false,
    };
    let pads = match send_pad(&shape) {
        Some(p) => p,
        None => return false,
    };
    let mut pad_slots: Vec<PadSlot> = Vec::new();
    let mut i: usize = 0;
    while i < pads.len() {
        pad_slots.push(pad_place_to_slot(pads[i]));
        i += 1;
    }
    let ledger_opt = if s.mask_rows > 0 {
        let ell_zk = st.codes.mask[s.mask_code as usize].ell;
        let free = free_mask_entries(s.mask_rows as u64, ell_zk, s.answers as u64) as u32;
        let rows_u32 = s.mask_rows as u32;
        let log_rows = ceil_log2(rows_u32 as u64);
        MaskLedger::new(o, 0, free, rows_u32, log_rows)
    } else {
        MaskLedger::new(o, 0, 0, 1, 0)
    };
    st.set_sampled(o, rows, pad_slots, ledger_opt)
}

fn send_recv_one_sample_row(
    v: &mut VerifierContext,
    o: OracleId,
    seed: &SampleSeed,
    a: u32,
    r: &mut SliceReader<'_>,
) -> Option<Row> {
    let mut row = try_opt!(send_build_sample_row(&v.st, o, seed, a));
    let target = try_opt!(v.ch.recv_e(r));
    row.target = target;
    Some(row)
}

fn send_recv_oracle_samples(
    v: &mut VerifierContext,
    o: OracleId,
    seeds: &[SampleSeed],
    r: &mut SliceReader<'_>,
) -> bool {
    let ans = v.st.oracles[o as usize].shape.answers;
    let mut rows: Vec<Row> = Vec::new();
    let mut ok_flag = true;
    let mut a: u32 = 0;
    while a < ans && ok_flag {
        match send_recv_one_sample_row(v, o, &seeds[a as usize], a, r) {
            Some(row) => rows.push(row),
            None => ok_flag = false,
        }
        a += 1;
    }
    if !ok_flag {
        return false;
    }
    send_admit_oracle(&mut v.st, o, rows)
}

pub fn send_verify(
    v: &mut VerifierContext,
    notices: &[OracleNotice],
    round: AnswersRound,
    r: &mut SliceReader<'_>,
) -> Option<Vec<OracleId>> {
    let ids = try_opt!(receive_oracles(v, notices, r));
    let mut todo: Vec<OracleId> = Vec::new();
    let mut i: usize = 0;
    while i < ids.len() {
        let o = ids[i];
        if v.st.oracles[o as usize].shape.answers > 0 {
            todo.push(o);
        }
        i += 1;
    }
    if todo.len() == 0 {
        v.ch.refuse(r);
        return None;
    }
    let seeds = try_opt!(send_draw_seeds(&mut v.ch, &v.st, &todo, r));
    let n_todo = todo.len();
    let mut ok_flag = true;
    let mut ti: usize = 0;
    while ti < n_todo && ok_flag {
        if !send_recv_oracle_samples(v, todo[ti], &seeds, r) {
            ok_flag = false;
        }
        ti += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return None;
    }
    if round == AnswersRound::Own && !v.ch.close_empty(RoundName::SendAnswer, r) {
        return None;
    }
    Some(ids)
}

// ---- BAT & SPLIT (blocks/iop/{bat,split}.h) ----

pub fn bat_verify(
    v: &mut VerifierContext,
    g: GroupId,
    r: &mut SliceReader<'_>,
) -> Option<(GroupRow, GroupLayout)> {
    let in_run = try_opt!(v.st.begin_run(g));
    let x = try_opt!(v.ch.close_algebraic_draw_one(RoundName::Bat, r));
    let lay = in_run.layout.clone();
    let row = try_opt!(bat_combine(&v.st, g, &in_run, x));
    if !v.ch.is_ok() {
        return None;
    }
    Some((row, lay))
}

fn oracle_in_group(st: &Statement, g: GroupId, o: OracleId) -> bool {
    contains_oracle_id(&st.groups[g as usize].members, o)
}

fn split_halve_row(
    st: &mut Statement,
    row: &Row,
    g1: GroupId,
    g2: GroupId,
    mask_msg: OracleId,
) -> Option<(Row, Row)> {
    if g1 == g2 || !(row.kind == RowKind::Plain) {
        return None;
    }
    if st.oracles[mask_msg as usize].shape.main_rows != 0
        || !oracle_in_group(st, g1, mask_msg)
        || !oracle_in_group(st, g2, mask_msg)
    {
        return None;
    }
    let mut first = Row::empty(RowKind::Plain);
    let mut second = Row::empty(RowKind::Plain);
    let mut ok_flag = true;
    let mut ti: usize = 0;
    while ti < row.terms.len() && ok_flag {
        let o = row.terms[ti].oracle;
        let in1 = oracle_in_group(st, g1, o);
        let in2 = oracle_in_group(st, g2, o);
        if in1 == in2 {
            ok_flag = false;
        } else if in1 {
            first.terms.push(row.terms[ti].clone());
        } else {
            second.terms.push(row.terms[ti].clone());
        }
        ti += 1;
    }
    let mut ui: usize = 0;
    while ui < row.units.len() && ok_flag {
        let o = row.units[ui].oracle;
        let in1 = oracle_in_group(st, g1, o);
        let in2 = oracle_in_group(st, g2, o);
        if in1 == in2 {
            ok_flag = false;
        } else if in1 {
            first.units.push(row.units[ui]);
        } else {
            second.units.push(row.units[ui]);
        }
        ui += 1;
    }
    let mut ri: usize = 0;
    while ri < row.runs.len() && ok_flag {
        let o = row.runs[ri].oracle;
        let in1 = oracle_in_group(st, g1, o);
        let in2 = oracle_in_group(st, g2, o);
        if in1 == in2 {
            ok_flag = false;
        } else if in1 {
            first.runs.push(row.runs[ri].clone());
        } else {
            second.runs.push(row.runs[ri].clone());
        }
        ri += 1;
    }
    let mut fi: usize = 0;
    while fi < row.forms.len() && ok_flag {
        let o = row.forms[fi].oracle;
        let in1 = oracle_in_group(st, g1, o);
        let in2 = oracle_in_group(st, g2, o);
        if in1 == in2 {
            ok_flag = false;
        } else if in1 {
            first.forms.push(row.forms[fi].clone());
        } else {
            second.forms.push(row.forms[fi].clone());
        }
        fi += 1;
    }
    if !ok_flag {
        return None;
    }
    let kappa: MaskSlot = try_opt!(st.oracles[mask_msg as usize].ledger.take_one());
    second.add_unit(kappa.oracle, Part::Mask, kappa.index as u64, neg_e(one_e()));
    first.add_unit(kappa.oracle, Part::Mask, kappa.index as u64, one_e());
    Some((first, second))
}

pub fn split_verify(
    v: &mut VerifierContext,
    row: &Row,
    g1: GroupId,
    g2: GroupId,
    mask_msg: OracleId,
    r: &mut SliceReader<'_>,
) -> bool {
    let (mut first, mut second) = match split_halve_row(&mut v.st, row, g1, g2, mask_msg) {
        Some(pair) => pair,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let share = match v.ch.recv_e(r) {
        Some(s) => s,
        None => return false,
    };
    if !v.ch.close_empty(RoundName::Split, r) {
        return false;
    }
    first.target = share;
    second.target = sub_e(row.target, share);
    v.st.add_row(g1, first) && v.st.add_row(g2, second)
}

// ---- SingleRows, FoldMask, BaseMask, FoldStart (blocks/iop/{single_rows,fold,base_case}.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct SingleRows {
    pub base_code: u32,
    pub mask_code: u32,
    pub layout: GroupLayout,
    pub gamma: Vec<GoldilocksE>,
    pub masks: u32,
    pub fresh: OracleId,
    pub c: Form,
    pub kept: Vec<KeptForm>,
    pub d: Vec<Vec<GoldilocksE>>,
    pub target: GoldilocksE,
    pub kept_rows: usize,
}

impl SingleRows {
    pub fn rows_count(&self) -> usize {
        1 + self.kept_rows + (self.masks as usize)
    }

    pub fn mask_row_idx(&self, j: u32) -> usize {
        1 + self.kept_rows + (j as usize)
    }

    pub fn oracles(&self) -> Vec<OracleId> {
        let mut ids = self.layout.members.clone();
        if self.masks == 2 {
            ids.push(self.fresh);
        }
        ids
    }
}

pub fn single_rows_symbols(s: &SingleRows, opened: &Opened, positions: usize) -> Option<Vec<GoldilocksE>> {
    let lay = &s.layout;
    if s.gamma.len() != (lay.k as usize) || lay.h > lay.k {
        return None;
    }
    let n_main = 1usize << lay.k;
    let n_mask = 1usize << lay.h;
    let mut y: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < positions && ok_flag {
        let mut main_v: Vec<GoldilocksE> = Vec::new();
        let mut mi: usize = 0;
        while mi < n_main {
            main_v.push(zero_e());
            mi += 1;
        }
        let mut mask_v: Vec<GoldilocksE> = Vec::new();
        let mut msi: usize = 0;
        while msi < n_mask {
            mask_v.push(zero_e());
            msi += 1;
        }
        let mut kept_v: Vec<GoldilocksE> = Vec::new();
        let n_mem = lay.members.len();
        let mut w: usize = 0;
        while w < n_mem {
            let is_kept = lay.kept[w];
            let m_first = lay.main_first[w] as usize;
            let n_main_vals = opened.of[w][i].main_vals.len();
            let mut b: usize = 0;
            while b < n_main_vals {
                let val = opened.of[w][i].main_vals[b];
                if is_kept {
                    kept_v.push(val);
                } else {
                    main_v[m_first + b] = val;
                }
                b += 1;
            }
            let ms_first = lay.mask_first[w] as usize;
            let n_mask_vals = opened.of[w][i].mask_vals.len();
            let mut mb: usize = 0;
            while mb < n_mask_vals {
                mask_v[ms_first + mb] = opened.of[w][i].mask_vals[mb];
                mb += 1;
            }
            w += 1;
        }
        if kept_v.len() != s.kept_rows {
            ok_flag = false;
        } else {
            match fold_low(&main_v, &s.gamma) {
                Some(fm) => {
                    y.push(fm[0]);
                    let mut ki: usize = 0;
                    while ki < kept_v.len() {
                        y.push(kept_v[ki]);
                        ki += 1;
                    }
                    if s.masks >= 1 {
                        match fold_low(&mask_v, &s.gamma[..lay.h as usize]) {
                            Some(fmk) => y.push(fmk[0]),
                            None => ok_flag = false,
                        }
                    }
                    if ok_flag && s.masks == 2 {
                        let fresh_col = &opened.of[lay.members.len()][i].mask_vals;
                        match fold_low(fresh_col, &s.gamma[..lay.h as usize]) {
                            Some(ffr) => y.push(ffr[0]),
                            None => ok_flag = false,
                        }
                    }
                }
                None => ok_flag = false,
            }
        }
        i += 1;
    }
    if ok_flag { Some(y) } else { None }
}

pub fn single_rows_read(
    v: &mut VerifierContext,
    s: &SingleRows,
    at: &PositionList,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Vec<GoldilocksE>> {
    let ids = s.oracles();
    let opened = try_opt!(read_opened(v, &ids, at, r, session));
    single_rows_symbols(s, &opened, at.x.len())
}

pub fn single_rows_main_form(s: &SingleRows, ell: u64) -> Option<Vec<GoldilocksE>> {
    let n = ell as usize;
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        out.push(zero_e());
        i += 1;
    }
    if !s.c.add_to(&mut out, ceil_log2(ell)) {
        return None;
    }
    Some(out)
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FoldShape {
    pub base_code: u32,
    pub mask_code: u32,
    pub layout: GroupLayout,
    pub mask_leaf_class: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FoldMask {
    pub id: OracleId,
}

impl FoldMask {
    pub fn none() -> Self {
        FoldMask { id: NONE_ID }
    }
    pub fn sent(&self) -> bool {
        self.id != NONE_ID
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct BaseMask {
    pub id: OracleId,
}

impl BaseMask {
    pub fn none() -> Self {
        BaseMask { id: NONE_ID }
    }
    pub fn sent(&self) -> bool {
        self.id != NONE_ID
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FoldStart {
    pub mask_id: OracleId,
    pub sum: GoldilocksE,
    pub eps: GoldilocksE,
    pub has_eps: bool,
    pub base_code: u32,
    pub mask_code: u32,
    pub k: u32,
    pub h: u32,
}

pub fn fold_start_verify(
    v: &mut VerifierContext,
    s: &FoldShape,
    mut mask: FoldMask,
    r: &mut SliceReader<'_>,
) -> Option<FoldStart> {
    if !mask.sent() {
        let notice = fold_mask_notice(s.mask_code, s.layout.h, s.mask_leaf_class);
        let mut notices: Vec<OracleNotice> = Vec::new();
        notices.push(notice);
        let ids = try_opt!(receive_oracles(v, &notices, r));
        mask.id = ids[0];
    }
    if !v.st.spend_as_mask(mask.id) {
        v.ch.refuse(r);
        return None;
    }
    let sum = try_opt!(v.ch.recv_e(r));
    Some(FoldStart {
        mask_id: mask.id,
        sum,
        eps: zero_e(),
        has_eps: false,
        base_code: s.base_code,
        mask_code: s.mask_code,
        k: s.layout.k,
        h: s.layout.h,
    })
}

pub fn fold_epsilon(ch: &mut PlannedChannel, start: &mut FoldStart, r: &mut SliceReader<'_>) -> bool {
    if start.has_eps {
        ch.refuse(r);
        return false;
    }
    match ch.close_epsilon(RoundName::FoldEpsilon, r) {
        Some(e) => {
            start.eps = e;
            start.has_eps = true;
            true
        }
        None => false,
    }
}

pub fn fold_rounds_verify(
    v: &mut VerifierContext,
    s: &FoldShape,
    mut row: GroupRow,
    start: FoldStart,
    r: &mut SliceReader<'_>,
) -> Option<SingleRows> {
    if !start.has_eps || s.base_code != start.base_code || s.mask_code != start.mask_code {
        v.ch.refuse(r);
        return None;
    }
    let mut claim = FoldVerifierRounds::new(start.sum, start.eps, row.target);
    let mut gamma: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut j: u32 = 0;
    while j < s.layout.k && ok_flag {
        match v.ch.recv_e(r) {
            Some(c0) => match v.ch.recv_e(r) {
                Some(c2) => match v.ch.close_algebraic_draw_one(RoundName::FoldRound, r) {
                    Some(g) => {
                        claim.step(c0, c2, g);
                        gamma.push(g);
                    }
                    None => ok_flag = false,
                },
                None => ok_flag = false,
            },
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag || !v.ch.is_ok() {
        return None;
    }
    if !row.c.fix_low(&gamma, s.layout.k, start.eps) {
        v.ch.refuse(r);
        return None;
    }
    let kf = fold_kept_factor(start.eps, &gamma);
    let mut ki: usize = 0;
    while ki < row.kept.len() {
        row.kept[ki].c.scale(kf);
        ki += 1;
    }
    let mut kept_rows: usize = 0;
    let mut mi: usize = 0;
    while mi < s.layout.members.len() {
        if s.layout.kept[mi] {
            kept_rows += v.st.oracles[s.layout.members[mi] as usize].shape.main_rows as usize;
        }
        mi += 1;
    }
    let ell_zk = v.st.codes.mask[s.mask_code as usize].ell;
    let d0 = try_opt!(fold_mask_form(s.layout.k, s.layout.h, &row.d, start.eps, &gamma));
    let d1 = try_opt!(fold_mask_weights(s.layout.k, s.layout.h, ell_zk as usize, &gamma));
    let mut d: Vec<Vec<GoldilocksE>> = Vec::new();
    d.push(d0);
    d.push(d1);
    Some(SingleRows {
        base_code: s.base_code,
        mask_code: s.mask_code,
        layout: s.layout.clone(),
        gamma,
        masks: 2,
        fresh: start.mask_id,
        c: row.c,
        kept: row.kept,
        d,
        target: claim.claim,
        kept_rows,
    })
}

pub fn fold_verify(
    v: &mut VerifierContext,
    s: &FoldShape,
    row: GroupRow,
    mask: FoldMask,
    r: &mut SliceReader<'_>,
) -> Option<SingleRows> {
    let mut start = try_opt!(fold_start_verify(v, s, mask, r));
    if !fold_epsilon(&mut v.ch, &mut start, r) {
        return None;
    }
    fold_rounds_verify(v, s, row, start, r)
}

// ---- CS / CS^sigma (blocks/iop/cs.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Cut {
    pub in_mask: bool,
    pub first_row: u64,
    pub bits: u32,
}

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SwitchTarget {
    pub shape: OracleSpec,
    pub leaf_class: u32,
    pub main: Cut,
    pub rest: Cut,
    pub kept: Vec<KeptTarget>,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Switched {
    pub g: OracleId,
    pub kept: Vec<OracleId>,
    pub with: Vec<OracleId>,
    pub at: PositionList,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct SwitchParts {
    mask_at: Vec<usize>,
    main_tail_at: usize,
    kept_tail_at: Vec<usize>,
    mask_tail_at: Vec<usize>,
    old_pad_at: Vec<usize>,
}

fn switch_kept_oracles(in_rows: &SingleRows) -> Vec<OracleId> {
    let mut out: Vec<OracleId> = Vec::new();
    let mut i: usize = 0;
    while i < in_rows.layout.members.len() {
        if in_rows.layout.kept[i] {
            out.push(in_rows.layout.members[i]);
        }
        i += 1;
    }
    out
}

fn switch_parts(st: &Statement, in_rows: &SingleRows) -> Option<SwitchParts> {
    let cd = st.codes.base[in_rows.base_code as usize];
    let zk = st.codes.mask[in_rows.mask_code as usize];
    let mut at: usize = 0;
    let mut mask_at: Vec<usize> = Vec::new();
    let mut j: u32 = 0;
    while j < in_rows.masks {
        mask_at.push(at);
        at += zk.ell as usize;
        j += 1;
    }
    let main_tail_at = at;
    at += cd.r as usize;
    let kept = switch_kept_oracles(in_rows);
    let mut kept_tail_at: Vec<usize> = Vec::new();
    let mut ki: usize = 0;
    while ki < kept.len() {
        let rows = st.oracles[kept[ki] as usize].shape.main_rows as usize;
        let mut b: usize = 0;
        while b < rows {
            kept_tail_at.push(at);
            at += cd.r as usize;
            b += 1;
        }
        ki += 1;
    }
    let mut mask_tail_at: Vec<usize> = Vec::new();
    let mut mj: u32 = 0;
    while mj < in_rows.masks {
        mask_tail_at.push(at);
        at += zk.r as usize;
        mj += 1;
    }
    let mut old_pad_at: Vec<usize> = Vec::new();
    let mut pi: usize = 0;
    while pi < kept.len() {
        old_pad_at.push(at);
        let sh = try_opt!(spec_to_oracle_shape(&st.codes, &st.oracles[kept[pi] as usize].shape));
        let p = try_opt!(send_pad(&sh));
        at += p.len();
        pi += 1;
    }
    Some(SwitchParts {
        mask_at,
        main_tail_at,
        kept_tail_at,
        mask_tail_at,
        old_pad_at,
    })
}

fn cut_index(cut: &Cut, row_bits: u32, j: u64) -> u64 {
    let row = cut.first_row + (j & ((1u64 << cut.bits) - 1));
    let place = j >> cut.bits;
    row + (place << row_bits)
}

struct SwitchPlaces {
    cut: Cut,
    row_bits: u32,
    pad: Vec<u64>,
    size: usize,
}

impl SwitchPlaces {
    fn build(codes: &Codes, t: &SwitchTarget) -> Option<Self> {
        let rest_in_mask = t.rest.in_mask;
        let row_bits = if rest_in_mask {
            ceil_log2(t.shape.mask_rows as u64)
        } else {
            ceil_log2(t.shape.main_rows as u64)
        };
        let row_len = if rest_in_mask {
            codes.mask[t.shape.mask_code as usize].ell
        } else {
            codes.base[t.shape.code as usize].ell
        };
        let room = row_len << t.rest.bits;
        let sh = try_opt!(spec_to_oracle_shape(codes, &t.shape));
        let pads = try_opt!(send_pad(&sh));
        let mut pad: Vec<u64> = Vec::new();
        let mut i: usize = 0;
        while i < pads.len() {
            let p = pads[i];
            let row = p.index & ((1u64 << row_bits) - 1);
            let place = p.index >> row_bits;
            if (p.part == OraclePart::Mask) == rest_in_mask
                && row >= t.rest.first_row
                && row < t.rest.first_row + (1u64 << t.rest.bits)
            {
                let val = (row - t.rest.first_row) + (place << t.rest.bits);
                insert_sorted_u64(&mut pad, val);
            }
            i += 1;
        }
        let size = (room - (pad.len() as u64)) as usize;
        Some(SwitchPlaces {
            cut: t.rest,
            row_bits,
            pad,
            size,
        })
    }

    fn get(&self, i: usize) -> u64 {
        let mut j = i as u64;
        let mut k: usize = 0;
        while k < self.pad.len() {
            if self.pad[k] <= j {
                j += 1;
            }
            k += 1;
        }
        cut_index(&self.cut, self.row_bits, j)
    }
}

fn insert_sorted_u64(v: &mut Vec<u64>, val: u64) {
    let mut pos: usize = 0;
    while pos < v.len() && v[pos] < val {
        pos += 1;
    }
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < pos {
        out.push(v[i]);
        i += 1;
    }
    out.push(val);
    while i < v.len() {
        out.push(v[i]);
        i += 1;
    }
    *v = out;
}

#[derive(Clone, Copy)]
struct SwitchPiece {
    from: usize,
    to: usize,
    first: u64,
    step: u64,
}

fn switch_pieces(places: &SwitchPlaces, first: usize, count: usize) -> Vec<SwitchPiece> {
    let mut out: Vec<SwitchPiece> = Vec::new();
    let mut i: usize = 0;
    while i < count {
        let begin = places.get(first + i);
        let step = if i + 1 < count {
            places.get(first + i + 1) - begin
        } else {
            1
        };
        let mut end = i + 1;
        let mut last = begin;
        while end < count && places.get(first + end) == last + step {
            last += step;
            end += 1;
        }
        out.push(SwitchPiece {
            from: i,
            to: end,
            first: begin,
            step,
        });
        i = end;
    }
    out
}

#[derive(Clone, Copy)]
struct SwitchBox {
    is_box: bool,
    shift: u32,
    start: u64,
}

fn switch_box(places: &SwitchPlaces, first: usize, vars: u32) -> SwitchBox {
    let empty = SwitchBox {
        is_box: false,
        shift: 0,
        start: 0,
    };
    let count = 1usize << vars;
    if vars == 0 || first + count > places.size {
        return empty;
    }
    let base = places.get(first);
    let step = places.get(first + 1).wrapping_sub(base);
    if step == 0 || (step & (step - 1)) != 0 {
        return empty;
    }
    let mut ok_flag = true;
    let mut i: usize = 1;
    while i < count && ok_flag {
        if places.get(first + i) != base + (i as u64) * step {
            ok_flag = false;
        }
        i += 1;
    }
    if !ok_flag {
        return empty;
    }
    let shift = ceil_log2(step);
    let is_box = ((base >> shift) & ((count as u64) - 1)) == 0;
    SwitchBox {
        is_box,
        shift,
        start: base,
    }
}

fn switch_on_box(b: SwitchBox, mut v: Tensor, vars: u32, table_bits: u32) -> Option<Tensor> {
    if !v.insert_choice(0, b.shift, b.start & ((1u64 << b.shift) - 1)) {
        return None;
    }
    if !v.insert_choice(b.shift + vars, table_bits - b.shift - vars, b.start >> (b.shift + vars)) {
        return None;
    }
    Some(v)
}

fn switch_lift(
    mut c: Form,
    vars: u32,
    cut: &Cut,
    table_row_bits: u32,
    table_bits: u32,
) -> Option<Form> {
    if vars < cut.bits {
        return None;
    }
    let above = table_row_bits - cut.bits;
    if !c.insert_choice(cut.bits, above, cut.first_row >> cut.bits) {
        return None;
    }
    if !c.insert_choice(vars + above, table_bits - (vars + above), 0) {
        return None;
    }
    Some(c)
}

fn switch_add_rest_e(
    row: &mut Row,
    g: OracleId,
    part: Part,
    pieces: &[SwitchPiece],
    coeff: &[GoldilocksE],
) {
    let mut pi: usize = 0;
    while pi < pieces.len() {
        let p = pieces[pi];
        let mut sub: Vec<GoldilocksE> = Vec::new();
        let mut k = p.from;
        while k < p.to {
            sub.push(coeff[k]);
            k += 1;
        }
        row.add_run(Run {
            oracle: g,
            part,
            first: p.first,
            step: p.step,
            coeffs: sub,
        });
        pi += 1;
    }
}

fn switch_add_rest_f(
    row: &mut Row,
    g: OracleId,
    part: Part,
    pieces: &[SwitchPiece],
    coeff: &[GoldilocksF],
) {
    let mut pi: usize = 0;
    while pi < pieces.len() {
        let p = pieces[pi];
        row.add_run(Run::from_f_slice(
            g,
            part,
            p.first,
            p.step,
            &coeff[p.from..p.to],
        ));
        pi += 1;
    }
}

fn switch_add_kept(
    row: &mut Row,
    pad: &[PadPlace],
    anew: OracleId,
    g: OracleId,
    rest_part: Part,
    places: &SwitchPlaces,
    old_pad_at: usize,
    c: Form,
) {
    let mut i: usize = 0;
    while i < pad.len() {
        let there = c.at(pad[i].index);
        row.add_unit(anew, Part::Main, pad[i].index, neg_e(there));
        row.add_unit(g, rest_part, places.get(old_pad_at + i), there);
        i += 1;
    }
    row.add_form(anew, c);
}

fn switch_form_on(o: OracleId, row: &Row) -> Option<Form> {
    let mut c = Form::empty();
    let mut ok_flag = true;
    let mut ti: usize = 0;
    while ti < row.terms.len() && ok_flag {
        if row.terms[ti].oracle != o || !(row.terms[ti].part == Part::Main) {
            ok_flag = false;
        } else {
            c.add_tensor(row.terms[ti].v.clone());
        }
        ti += 1;
    }
    let mut ui: usize = 0;
    while ui < row.units.len() && ok_flag {
        if row.units[ui].oracle != o || !(row.units[ui].part == Part::Main) {
            ok_flag = false;
        } else {
            c.add_entry(row.units[ui].index, row.units[ui].coeff);
        }
        ui += 1;
    }
    let mut ri: usize = 0;
    while ri < row.runs.len() && ok_flag {
        if row.runs[ri].oracle != o || !(row.runs[ri].part == Part::Main) {
            ok_flag = false;
        } else {
            let mut j: usize = 0;
            while j < row.runs[ri].coeffs.len() {
                c.add_entry(
                    row.runs[ri].first + row.runs[ri].step * (j as u64),
                    row.runs[ri].coeffs[j],
                );
                j += 1;
            }
        }
        ri += 1;
    }
    let mut fi: usize = 0;
    while fi < row.forms.len() && ok_flag {
        if row.forms[fi].oracle != o {
            ok_flag = false;
        } else {
            c.add_form_scaled(&row.forms[fi].c, one_e());
        }
        fi += 1;
    }
    if ok_flag { Some(c) } else { None }
}

fn switch_build_carried_rows(
    st: &Statement,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    g: OracleId,
    anew: &[OracleId],
    kept: &[OracleId],
    pads: &[Vec<PadPlace>],
    places: &SwitchPlaces,
    parts: &SwitchParts,
    row_bits: u32,
    table_bits: u32,
    out_rows: &mut Vec<Row>,
) -> bool {
    let cd = st.codes.base[in_rows.base_code as usize];
    let rest_part = if t.rest.in_mask { Part::Mask } else { Part::Main };
    let lifted = match switch_lift(in_rows.c.clone(), cd.log_ell(), &t.main, row_bits, table_bits) {
        Some(f) => f,
        None => return false,
    };
    let mut old = Row::empty(RowKind::Plain);
    old.add_form(g, lifted);
    let mut ok_flag = true;
    let mut fi: usize = 0;
    while fi < in_rows.kept.len() && ok_flag {
        match find_u32_pos(kept, in_rows.kept[fi].oracle) {
            Some(ki) => {
                switch_add_kept(
                    &mut old,
                    &pads[ki],
                    anew[ki],
                    g,
                    rest_part,
                    places,
                    parts.old_pad_at[ki],
                    in_rows.kept[fi].c.clone(),
                );
            }
            None => ok_flag = false,
        }
        fi += 1;
    }
    if !ok_flag {
        return false;
    }
    let mut mj: u32 = 0;
    while mj < in_rows.masks {
        let pieces = switch_pieces(places, parts.mask_at[mj as usize], in_rows.d[mj as usize].len());
        switch_add_rest_e(&mut old, g, rest_part, &pieces, &in_rows.d[mj as usize]);
        mj += 1;
    }
    old.target = in_rows.target;
    out_rows.push(old);

    // Old sample claims of kept members
    let mut ki: usize = 0;
    while ki < kept.len() && ok_flag {
        let ko = kept[ki];
        let mut si: usize = 0;
        while si < st.oracles[ko as usize].sample_rows.len() && ok_flag {
            let sample = &st.oracles[ko as usize].sample_rows[si];
            match switch_form_on(ko, sample) {
                Some(sf) => {
                    let mut srow = Row::empty(RowKind::Plain);
                    switch_add_kept(
                        &mut srow,
                        &pads[ki],
                        anew[ki],
                        g,
                        rest_part,
                        places,
                        parts.old_pad_at[ki],
                        sf,
                    );
                    srow.target = sample.target;
                    out_rows.push(srow);
                }
                None => ok_flag = false,
            }
            si += 1;
        }
        ki += 1;
    }
    ok_flag
}

fn switch_build_gen_rows_at_draw(
    st: &Statement,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    g: OracleId,
    anew: &[OracleId],
    kept: &[OracleId],
    pads: &[Vec<PadPlace>],
    places: &SwitchPlaces,
    parts: &SwitchParts,
    boxes: &[SwitchBox],
    main_tail: &[SwitchPiece],
    kept_tail: &[Vec<SwitchPiece>],
    mask_message: &[Vec<SwitchPiece>],
    mask_tail: &[Vec<SwitchPiece>],
    row_bits: u32,
    table_bits: u32,
    rest_bits: u32,
    x: u64,
    symbols: &[GoldilocksE],
    out_rows: &mut Vec<Row>,
) -> bool {
    let cd = st.codes.base[in_rows.base_code as usize];
    let zk = st.codes.mask[in_rows.mask_code as usize];
    let rest_part = if t.rest.in_mask { Part::Mask } else { Part::Main };
    let at_x = generator_at(cd, x);
    let on_msg_t = match Tensor::product_f(
        &at_x.f[..cd.log_ell() as usize],
        of_f(at_x.message_scale.0),
    ) {
        Some(ten) => ten,
        None => return false,
    };
    let mut on_message = Form::empty();
    on_message.add_tensor(on_msg_t);
    let on_tail = match generator_row_tail(cd, x) {
        Some(v) => v,
        None => return false,
    };

    // Main row generator claim
    let lifted = match switch_lift(on_message.clone(), cd.log_ell(), &t.main, row_bits, table_bits) {
        Some(f) => f,
        None => return false,
    };
    let mut gen0 = Row::empty(RowKind::Generator);
    gen0.add_form(g, lifted);
    switch_add_rest_f(&mut gen0, g, rest_part, main_tail, &on_tail);
    gen0.target = symbols[0];
    out_rows.push(gen0);

    // Kept rows generator claims
    let mut ok_flag = true;
    let mut kept_row: usize = 0;
    let mut ki: usize = 0;
    while ki < kept.len() && ok_flag {
        let ko = kept[ki];
        let nrows = st.oracles[ko as usize].shape.main_rows as usize;
        let rb = st.row_bits(ko, Part::Main);
        let mut b: usize = 0;
        while b < nrows && ok_flag {
            let mut vf = on_message.clone();
            if !vf.insert_choice(0, rb, b as u64) {
                ok_flag = false;
            } else {
                let mut gk = Row::empty(RowKind::Generator);
                switch_add_kept(
                    &mut gk,
                    &pads[ki],
                    anew[ki],
                    g,
                    rest_part,
                    places,
                    parts.old_pad_at[ki],
                    vf,
                );
                switch_add_rest_f(&mut gk, g, rest_part, &kept_tail[kept_row], &on_tail);
                gk.target = symbols[1 + kept_row];
                out_rows.push(gk);
                kept_row += 1;
            }
            b += 1;
        }
        ki += 1;
    }
    if !ok_flag {
        return false;
    }

    // Mask rows generator claims
    let mut mj: u32 = 0;
    while mj < in_rows.masks && ok_flag {
        match mask_position(cd, zk, x) {
            Some(x_zk) => {
                let mut gm = Row::empty(RowKind::Generator);
                if boxes[mj as usize].is_box {
                    let at_zk = generator_at(zk, x_zk);
                    let lzk = zk.log_ell();
                    match Tensor::product_f(
                        &at_zk.f[..lzk as usize],
                        of_f(at_zk.message_scale.0),
                    ) {
                        Some(pt) => match switch_on_box(boxes[mj as usize], pt, lzk, rest_bits) {
                            Some(bt) => gm.add(g, rest_part, bt),
                            None => ok_flag = false,
                        },
                        None => ok_flag = false,
                    }
                } else {
                    match generator_row_message(zk, x_zk) {
                        Some(zm) => switch_add_rest_f(&mut gm, g, rest_part, &mask_message[mj as usize], &zm),
                        None => ok_flag = false,
                    }
                }
                if ok_flag {
                    match generator_row_tail(zk, x_zk) {
                        Some(zt) => {
                            switch_add_rest_f(&mut gm, g, rest_part, &mask_tail[mj as usize], &zt);
                            gm.target = symbols[in_rows.mask_row_idx(mj)];
                            out_rows.push(gm);
                        }
                        None => ok_flag = false,
                    }
                }
            }
            None => ok_flag = false,
        }
        mj += 1;
    }
    ok_flag
}

fn switch_build_rows(
    st: &Statement,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    g: OracleId,
    anew: &[OracleId],
    at: &PositionList,
    y: &[GoldilocksE],
) -> Option<Vec<Row>> {
    let parts = try_opt!(switch_parts(st, in_rows));
    let kept = switch_kept_oracles(in_rows);
    if anew.len() != kept.len() || y.len() != at.x.len() * in_rows.rows_count() {
        return None;
    }
    let mut pads: Vec<Vec<PadPlace>> = Vec::new();
    let mut pi: usize = 0;
    let mut ok_flag = true;
    while pi < kept.len() && ok_flag {
        match spec_to_oracle_shape(&st.codes, &st.oracles[kept[pi] as usize].shape) {
            Some(sh) => match send_pad(&sh) {
                Some(p) => pads.push(p),
                None => ok_flag = false,
            },
            None => ok_flag = false,
        }
        pi += 1;
    }
    if !ok_flag {
        return None;
    }
    let places = try_opt!(SwitchPlaces::build(&st.codes, t));
    let row_bits = ceil_log2(t.shape.main_rows as u64);
    let table_bits = row_bits + st.codes.base[t.shape.code as usize].log_ell();
    let cd = st.codes.base[in_rows.base_code as usize];
    let zk = st.codes.mask[in_rows.mask_code as usize];
    let rest_part = if t.rest.in_mask { Part::Mask } else { Part::Main };
    let rest_bits = st.table_bits(g, rest_part);
    let mut boxes: Vec<SwitchBox> = Vec::new();
    let mut mask_message: Vec<Vec<SwitchPiece>> = Vec::new();
    let mut mask_tail: Vec<Vec<SwitchPiece>> = Vec::new();
    let mut mj: u32 = 0;
    while mj < in_rows.masks {
        let bx = switch_box(&places, parts.mask_at[mj as usize], zk.log_ell());
        boxes.push(bx);
        if bx.is_box {
            mask_message.push(Vec::new());
        } else {
            mask_message.push(switch_pieces(&places, parts.mask_at[mj as usize], zk.ell as usize));
        }
        mask_tail.push(switch_pieces(&places, parts.mask_tail_at[mj as usize], zk.r as usize));
        mj += 1;
    }
    let main_tail = switch_pieces(&places, parts.main_tail_at, cd.r as usize);
    let mut kept_tail: Vec<Vec<SwitchPiece>> = Vec::new();
    let mut kt_i: usize = 0;
    while kt_i < parts.kept_tail_at.len() {
        kept_tail.push(switch_pieces(&places, parts.kept_tail_at[kt_i], cd.r as usize));
        kt_i += 1;
    }
    let mut out_rows: Vec<Row> = Vec::new();
    if !switch_build_carried_rows(
        st,
        in_rows,
        t,
        g,
        anew,
        &kept,
        &pads,
        &places,
        &parts,
        row_bits,
        table_bits,
        &mut out_rows,
    ) {
        return None;
    }
    let rc = in_rows.rows_count();
    let mut di: usize = 0;
    while di < at.draws.len() && ok_flag {
        let x = at.draws[di];
        match at.index_of(x) {
            Some(pos_idx) => {
                let syms = &y[pos_idx * rc..(pos_idx + 1) * rc];
                if !switch_build_gen_rows_at_draw(
                    st,
                    in_rows,
                    t,
                    g,
                    anew,
                    &kept,
                    &pads,
                    &places,
                    &parts,
                    &boxes,
                    &main_tail,
                    &kept_tail,
                    &mask_message,
                    &mask_tail,
                    row_bits,
                    table_bits,
                    rest_bits,
                    x,
                    syms,
                    &mut out_rows,
                ) {
                    ok_flag = false;
                }
            }
            None => ok_flag = false,
        }
        di += 1;
    }
    if ok_flag { Some(out_rows) } else { None }
}

fn switch_verify_inner(
    v: &mut VerifierContext,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    to: GroupId,
    with: &[OracleNotice],
    with_theta: bool,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(Switched, GoldilocksE)> {
    let mut notices: Vec<OracleNotice> = Vec::new();
    notices.push(OracleNotice {
        shape: t.shape,
        leaf_class: t.leaf_class,
    });
    let mut ki: usize = 0;
    while ki < t.kept.len() {
        notices.push(OracleNotice {
            shape: t.kept[ki].shape,
            leaf_class: t.kept[ki].leaf_class,
        });
        ki += 1;
    }
    let mut wi: usize = 0;
    while wi < with.len() {
        notices.push(with[wi]);
        wi += 1;
    }
    let ids = try_opt!(send_verify(v, &notices, AnswersRound::TheCallers, r));
    let g_id = ids[0];
    let mut kept_ids: Vec<OracleId> = Vec::new();
    let mut k2: usize = 0;
    while k2 < t.kept.len() {
        kept_ids.push(ids[1 + k2]);
        k2 += 1;
    }
    let mut with_ids: Vec<OracleId> = Vec::new();
    let mut w2 = 1 + t.kept.len();
    while w2 < ids.len() {
        with_ids.push(ids[w2]);
        w2 += 1;
    }
    let rname = if with_theta { RoundName::Cs } else { RoundName::Loc };
    let log_n = v.st.codes.base[in_rows.base_code as usize].log_n;
    let at = try_opt!(v.ch.close_positions_draw(rname, log_n, r));
    let theta = if with_theta {
        v.ch.draw_e(r)
    } else {
        zero_e()
    };
    if !v.ch.is_ok() {
        return None;
    }
    let y = try_opt!(single_rows_read(v, in_rows, &at, r, session));
    if t.shape.mask_rows > 0 {
        v.st.oracles[g_id as usize].ledger.close();
    }
    if !v.st.join(to, g_id, false) {
        v.ch.refuse(r);
        return None;
    }
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < kept_ids.len() && ok_flag {
        if !v.st.join(to, kept_ids[j], t.kept[j].kept_again) {
            ok_flag = false;
        }
        j += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return None;
    }
    let rows = try_opt!(switch_build_rows(&v.st, in_rows, t, g_id, &kept_ids, &at, &y));
    let mut ri: usize = 0;
    while ri < rows.len() && ok_flag {
        if !v.st.add_row(to, rows[ri].clone()) {
            ok_flag = false;
        }
        ri += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return None;
    }
    Some((
        Switched {
            g: g_id,
            kept: kept_ids,
            with: with_ids,
            at,
        },
        theta,
    ))
}

pub fn cs_sigma_verify(
    v: &mut VerifierContext,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    to: GroupId,
    with: &[OracleNotice],
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Switched> {
    let (sw, _) = try_opt!(switch_verify_inner(v, in_rows, t, to, with, false, r, session));
    Some(sw)
}

pub fn cs_verify(
    v: &mut VerifierContext,
    in_rows: &SingleRows,
    t: &SwitchTarget,
    to: GroupId,
    with: &[OracleNotice],
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(Switched, GroupRow, GroupLayout)> {
    let (sw, theta) = try_opt!(switch_verify_inner(v, in_rows, t, to, with, true, r, session));
    let in_run = try_opt!(v.st.begin_run(to));
    let lay = in_run.layout.clone();
    let row = try_opt!(bat_combine(&v.st, to, &in_run, theta));
    Some((sw, row, lay))
}

// ---- BASE & IOPP (blocks/iop/{base_case,iopp}.h) ----

pub fn base_mask_notice(base_code: u32, mask_code: u32, masks: u32, leaf_class: u32) -> OracleNotice {
    OracleNotice {
        shape: OracleSpec {
            code: base_code,
            mask_code: if masks > 0 { mask_code } else { NONE_ID },
            main_rows: 1,
            main_deg: E_DEGREE,
            mask_rows: masks as usize,
            answers: 0,
        },
        leaf_class,
    }
}

fn base_read_witness_rows(
    v: &mut VerifierContext,
    s: &SingleRows,
    r: &mut SliceReader<'_>,
) -> Option<(Vec<Vec<GoldilocksE>>, Vec<Vec<GoldilocksE>>)> {
    let cd = v.st.codes.base[s.base_code as usize];
    let nrows = s.rows_count();
    let mut m_rows: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut r_rows: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < nrows && ok_flag {
        let cj = if j == 0 { cd } else { v.st.codes.mask[s.mask_code as usize] };
        let mut mv: Vec<GoldilocksE> = Vec::new();
        let mut k: u64 = 0;
        while k < cj.ell && ok_flag {
            match v.ch.recv_e(r) {
                Some(x) => mv.push(x),
                None => ok_flag = false,
            }
            k += 1;
        }
        m_rows.push(mv);
        j += 1;
    }
    let mut j2: usize = 0;
    while j2 < nrows && ok_flag {
        let cj = if j2 == 0 { cd } else { v.st.codes.mask[s.mask_code as usize] };
        let mut rv: Vec<GoldilocksE> = Vec::new();
        let mut k: u64 = 0;
        while k < cj.r && ok_flag {
            match v.ch.recv_e(r) {
                Some(x) => rv.push(x),
                None => ok_flag = false,
            }
            k += 1;
        }
        r_rows.push(rv);
        j2 += 1;
    }
    if ok_flag { Some((m_rows, r_rows)) } else { None }
}

fn base_check_linear_claim(
    s: &SingleRows,
    ell: u64,
    m_rows: &[Vec<GoldilocksE>],
    target_star: GoldilocksE,
    lambda: GoldilocksE,
) -> bool {
    let c_vec = match single_rows_main_form(s, ell) {
        Some(cv) => cv,
        None => return false,
    };
    let mut left = match inner_e(&c_vec, &m_rows[0]) {
        Some(x) => x,
        None => return false,
    };
    let mut ok_flag = true;
    let mut mj: u32 = 0;
    while mj < s.masks && ok_flag {
        match inner_e(&s.d[mj as usize], &m_rows[1 + (mj as usize)]) {
            Some(x) => left = add_e(left, x),
            None => ok_flag = false,
        }
        mj += 1;
    }
    ok_flag && left == add_e(target_star, mul_e(lambda, s.target))
}

pub fn base_verify(
    v: &mut VerifierContext,
    s: &SingleRows,
    mut mask: BaseMask,
    leaf_class: u32,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    let cd = v.st.codes.base[s.base_code as usize];
    if !mask.sent() {
        let mut notices: Vec<OracleNotice> = Vec::new();
        notices.push(base_mask_notice(s.base_code, s.mask_code, s.masks, leaf_class));
        match receive_oracles(v, &notices, r) {
            Some(ids) => mask.id = ids[0],
            None => return false,
        }
    }
    if !v.st.spend_as_mask(mask.id) {
        v.ch.refuse(r);
        return false;
    }
    let target_star = match v.ch.recv_e(r) {
        Some(x) => x,
        None => return false,
    };
    let lambda = match v.ch.close_algebraic_draw_one(RoundName::BaseLambda, r) {
        Some(x) => x,
        None => return false,
    };
    let (m_rows, r_rows) = match base_read_witness_rows(v, s, r) {
        Some(pair) => pair,
        None => return false,
    };
    if !base_check_linear_claim(s, cd.ell, &m_rows, target_star, lambda) {
        v.ch.refuse(r);
        return false;
    }
    let at = match v.ch.close_positions_draw(RoundName::Base, cd.log_n, r) {
        Some(pl) => pl,
        None => return false,
    };
    if !v.ch.is_ok() {
        return false;
    }
    let mut ids = s.oracles();
    ids.push(mask.id);
    let opened = match read_opened(v, &ids, &at, r, session) {
        Some(op) => op,
        None => return false,
    };
    let y = match single_rows_symbols(s, &opened, at.x.len()) {
        Some(yv) => yv,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    base_check_symbols(v, s, &at, &opened, &y, lambda, &m_rows, &r_rows, r)
}

fn base_check_symbols(
    v: &mut VerifierContext,
    s: &SingleRows,
    at: &PositionList,
    opened: &Opened,
    y: &[GoldilocksE],
    lambda: GoldilocksE,
    m_rows: &[Vec<GoldilocksE>],
    r_rows: &[Vec<GoldilocksE>],
    r: &mut SliceReader<'_>,
) -> bool {
    let cd = v.st.codes.base[s.base_code as usize];
    let nrows = s.rows_count();
    let star_idx = opened.of.len() - 1;
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < at.x.len() && ok_flag {
        let star = &opened.of[star_idx][i];
        let mut j: usize = 0;
        while j < nrows && ok_flag {
            let cj = if j == 0 {
                cd
            } else {
                v.st.codes.mask[s.mask_code as usize]
            };
            let pos_opt = if j == 0 {
                Some(at.x[i])
            } else {
                mask_position(cd, cj, at.x[i])
            };
            match pos_opt {
                Some(x) => {
                    let star_sym = if j == 0 {
                        star.main_vals[0]
                    } else {
                        star.mask_vals[j - 1]
                    };
                    let masked = add_e(star_sym, mul_e(lambda, y[i * nrows + j]));
                    match symbol_at_e(cj, x, &m_rows[j], &r_rows[j]) {
                        Some(enc) => {
                            if !(enc == masked) {
                                ok_flag = false;
                            }
                        }
                        None => ok_flag = false,
                    }
                }
                None => ok_flag = false,
            }
            j += 1;
        }
        i += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return false;
    }
    true
}

fn switch_target_stage(
    base_code: u32,
    mask_code: u32,
    k: u32,
    h: u32,
    answers: u32,
) -> SwitchTarget {
    SwitchTarget {
        shape: OracleSpec {
            code: base_code,
            mask_code,
            main_rows: 1usize << k,
            main_deg: E_DEGREE,
            mask_rows: 1usize << h,
            answers,
        },
        leaf_class: 0,
        main: Cut {
            in_mask: false,
            first_row: 0,
            bits: k,
        },
        rest: Cut {
            in_mask: true,
            first_row: 0,
            bits: h,
        },
        kept: Vec::new(),
    }
}

fn iopp_last_rows(s: &IoppStageSpec, mut lay: GroupLayout, mut row: GroupRow) -> Option<SingleRows> {
    if lay.k != 1 || lay.h != 0 || lay.members.len() != 1 {
        return None;
    }
    let zero_arr = [zero_e()];
    if !row.c.fix_low(&zero_arr, 1, one_e()) {
        return None;
    }
    let mut d: Vec<Vec<GoldilocksE>> = Vec::new();
    d.push(row.d);
    lay.k = 0;
    Some(SingleRows {
        base_code: s.code,
        mask_code: s.mask_code,
        layout: lay,
        gamma: Vec::new(),
        masks: 1,
        fresh: NONE_ID,
        c: row.c,
        kept: Vec::new(),
        d,
        target: row.target,
        kept_rows: 0,
    })
}

pub fn iopp_verify(
    v: &mut VerifierContext,
    g: GroupId,
    stages: &[IoppStageSpec],
    choice: IoppChoice,
    first_mask: FoldMask,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    if stages.len() < 2 {
        v.ch.refuse(r);
        return false;
    }
    let answers = v.ch.plan.set.samples;
    let (mut row, mut lay) = match bat_verify(v, g, r) {
        Some(pair) => pair,
        None => return false,
    };
    if v.st.groups[g as usize].base_code != stages[0].code
        || v.st.groups[g as usize].mask_code != stages[0].mask_code
        || lay.k != stages[0].k
        || lay.h != stages[0].h
    {
        v.ch.refuse(r);
        return false;
    }
    let mut fold_mask = first_mask;
    let mut base_mask = BaseMask::none();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i + 1 < stages.len() && ok_flag {
        let mut f_lay = lay.clone();
        f_lay.k = stages[i].k;
        f_lay.h = stages[i].h;
        let fs = FoldShape {
            base_code: stages[i].code,
            mask_code: stages[i].mask_code,
            layout: f_lay,
            mask_leaf_class: 0,
        };
        match fold_verify(v, &fs, row.clone(), fold_mask, r) {
            Some(srows) => {
                fold_mask = FoldMask::none();
                let next = stages[i + 1];
                let to_last = i + 2 == stages.len();
                match v.st.new_group(next.code, next.mask_code) {
                    Some(to) => {
                        let mut with: Vec<OracleNotice> = Vec::new();
                        if choice.masks_ride {
                            if to_last {
                                with.push(base_mask_notice(next.code, next.mask_code, 1, 0));
                            } else {
                                with.push(fold_mask_notice(next.mask_code, next.h, 0));
                            }
                        }
                        let target = switch_target_stage(next.code, next.mask_code, next.k, next.h, answers);
                        match cs_verify(v, &srows, &target, to, &with, r, session) {
                            Some((sw, next_row, next_lay)) => {
                                row = next_row;
                                lay = next_lay;
                                if choice.masks_ride {
                                    if to_last {
                                        base_mask.id = sw.with[0];
                                    } else {
                                        fold_mask.id = sw.with[0];
                                    }
                                }
                            }
                            None => ok_flag = false,
                        }
                    }
                    None => ok_flag = false,
                }
            }
            None => ok_flag = false,
        }
        i += 1;
    }
    if !ok_flag {
        return false;
    }
    let last_rows = match iopp_last_rows(&stages[stages.len() - 1], lay, row) {
        Some(lr) => lr,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    base_verify(v, &last_rows, base_mask, 0, r, session)
}
