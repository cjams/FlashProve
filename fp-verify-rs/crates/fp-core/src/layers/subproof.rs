//! Subproof verification engine (`HFork`, `PscState`, `ProductLevel`, `TokenSumcheckState`,
//! `Degree3SumcheckState`, `VariedDegreeSumcheckState`, norm digit rows `Row4`/`Row5`, and
//! weight-claim merging `WsMerged`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/vf_subproof_engine.h`
//! - `FlashProve/verifier/src/vf_transcript_calls.h` & `vf_transcript_channel.h`
//! - `FlashProve/verifier/src/vf_sumcheck_{psc,receive,token,attention}.h`
//! - `FlashProve/verifier/src/vf_norm_digit_rows.h`
//! - `FlashProve/verifier/src/vf_weights_merge.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::ArrayName;
use crate::field::{add_e, mul_e, neg_e, one_e, sub_e, zero_e, GoldilocksE, GoldilocksF};
use crate::iop::context::PlannedChannel;
use crate::iop::psc::{AffForm, SlotBank};
use crate::iop::sumcheck::{hp_form, poly_at, round_values, sumcheck_slots, RoundForm, Weight};
use crate::numbers::RoundName;
use crate::reader::SliceReader;

// ---- Small GoldilocksE helpers ----

#[inline(always)]
pub fn e_u64(v: u64) -> GoldilocksE {
    GoldilocksE::from_f(GoldilocksF::from_u64(v))
}

#[inline(always)]
pub fn e_i64(v: i64) -> GoldilocksE {
    GoldilocksE::from_f(GoldilocksF::from_i64(v))
}

pub fn e_pow(mut x: GoldilocksE, mut exp: u64) -> GoldilocksE {
    let mut r = one_e();
    while exp > 0 {
        if (exp & 1) != 0 {
            r = mul_e(r, x);
        }
        x = mul_e(x, x);
        exp >>= 1;
    }
    r
}

pub fn aff_add(a: &mut AffForm, b: &AffForm, k: GoldilocksE) {
    a.add_scaled(b, k);
}

pub fn aff_plus(mut a: AffForm, b: &AffForm) -> AffForm {
    a.add_scaled(b, one_e());
    a
}

pub fn aff_minus(mut a: AffForm, b: &AffForm) -> AffForm {
    a.add_scaled(b, neg_e(one_e()));
    a
}

pub fn aff_mul(a: &AffForm, k: GoldilocksE) -> AffForm {
    a.scale(k)
}

pub fn power_of_two_at_least(v: u64) -> u64 {
    let mut p: u64 = 1;
    while p < v && p < (1u64 << 63) {
        p <<= 1;
    }
    p
}

// ---- PlannedChannel transcript wrappers (vf_transcript_channel.h) ----

pub fn tr_read(ch: &mut PlannedChannel, r: &mut SliceReader<'_>, n: usize) -> Option<Vec<GoldilocksE>> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < n && ok_flag {
        match ch.recv_e(r) {
            Some(x) => out.push(x),
            None => ok_flag = false,
        }
        i += 1;
    }
    if ok_flag { Some(out) } else { None }
}

pub fn tr_sum(ch: &mut PlannedChannel, r: &mut SliceReader<'_>) -> Option<GoldilocksE> {
    ch.recv_e(r)
}

pub fn tr_answer(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    round: RoundName,
) -> Option<GoldilocksE> {
    if round == RoundName::BatSigma {
        ch.refuse(r);
        return None;
    }
    if round == RoundName::PscEpsilon {
        return ch.close_epsilon(round, r);
    }
    ch.close_algebraic_draw_one(round, r)
}

pub fn tr_answer_nonzero(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    round: RoundName,
) -> Option<GoldilocksE> {
    if round == RoundName::BatSigma {
        ch.refuse(r);
        return None;
    }
    try_opt!(ch.close_algebraic(round, r));
    let x = ch.draw_e_nonzero(r);
    if !ch.tr.is_ok_with(r) {
        return None;
    }
    Some(x)
}

pub fn tr_empty(ch: &mut PlannedChannel, r: &mut SliceReader<'_>, round: RoundName) -> bool {
    ch.close_empty(round, r)
}

pub fn tr_point(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    round: RoundName,
    n: usize,
) -> Option<Vec<GoldilocksE>> {
    if round == RoundName::BatSigma {
        ch.refuse(r);
        return None;
    }
    ch.close_algebraic_draw_n(round, n, r)
}

pub fn tr_batch(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    rows: usize,
) -> Option<Vec<GoldilocksE>> {
    if rows == 0 {
        ch.refuse(r);
        return None;
    }
    let idx = try_opt!(ch.close_algebraic(RoundName::BatSigma, r));
    if ch.plan.rounds[idx].rows != (rows as u64) {
        ch.refuse(r);
        return None;
    }
    let x = ch.draw_e(r);
    if !ch.tr.is_ok_with(r) {
        return None;
    }
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut cur = one_e();
    let mut i: usize = 0;
    while i < rows {
        out.push(cur);
        cur = mul_e(cur, x);
        i += 1;
    }
    Some(out)
}

pub fn tr_batch_open(ch: &mut PlannedChannel, r: &mut SliceReader<'_>) -> Option<(GoldilocksE, usize)> {
    let idx = try_opt!(ch.close_algebraic(RoundName::BatSigma, r));
    let x = ch.draw_e(r);
    if !ch.tr.is_ok_with(r) {
        return None;
    }
    Some((x, idx))
}

pub fn tr_batch_rows(ch: &mut PlannedChannel, round_idx: usize, rows: u64, r: &mut SliceReader<'_>) -> bool {
    if round_idx >= ch.plan.rounds.len() || ch.plan.rounds[round_idx].rows != rows {
        ch.refuse(r);
        return false;
    }
    true
}

pub fn tr_trits(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    columns: usize,
    combinations: usize,
) -> Option<Vec<i8>> {
    let count = try_opt!(columns.checked_mul(combinations));
    let idx = try_opt!(ch.close_round_named(RoundName::Rng, crate::chain::ChainKind::Bits, r));
    if ch.plan.rounds[idx].combinations != (combinations as u64) {
        ch.refuse(r);
        return None;
    }
    match ch.tr.chain.draw_trits(count) {
        Some(v) => Some(v),
        None => {
            ch.refuse(r);
            None
        }
    }
}

// ---- HRow / HTree / HFork (vf_subproof_engine.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HRow {
    pub coef: Vec<GoldilocksE>,
    pub l_vec: Vec<GoldilocksE>,
    pub l0: u64,
    pub row_form: bool,
    pub row_ones: bool,
    pub row_point: Vec<GoldilocksE>,
    pub row_lo: Vec<GoldilocksE>,
    pub row_hi: Vec<GoldilocksE>,
    pub row_first: u64,
}

impl HRow {
    pub fn empty() -> Self {
        HRow {
            coef: Vec::new(),
            l_vec: Vec::new(),
            l0: 0,
            row_form: false,
            row_ones: false,
            row_point: Vec::new(),
            row_lo: Vec::new(),
            row_hi: Vec::new(),
            row_first: 0,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HTree {
    pub name: ArrayName,
    pub kind_p: bool, // false => 'N', true => 'P'
    pub r_rows: u64,
    pub k_cols: u64,
    pub root_taken: bool,
    pub owner: bool,
    pub rows: Vec<HRow>,
}

impl HTree {
    pub fn new(name: ArrayName, kind_p: bool, r_rows: u64, k_cols: u64, owner: bool) -> Self {
        HTree {
            name,
            kind_p,
            r_rows,
            k_cols,
            root_taken: false,
            owner,
            rows: Vec::new(),
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HFork {
    pub trees: Vec<HTree>,
    pub bank: SlotBank,
    pub ls: Vec<GoldilocksE>,
    pub c0: GoldilocksE,
    pub n_claim: u32,
    pub theta: GoldilocksE,
    pub theta_drawn: bool,
    pub plan_claims: u32,
    pub kap_map: Vec<u8>,
    pub door_shut: bool,
    pub batch_round_idx: usize,
    pub has_batch_round: bool,
}

impl HFork {
    pub fn empty() -> Self {
        HFork {
            trees: Vec::new(),
            bank: SlotBank {
                vp: Vec::new(),
                mf: Vec::new(),
                got: Vec::new(),
            },
            ls: Vec::new(),
            c0: zero_e(),
            n_claim: 0,
            theta: zero_e(),
            theta_drawn: false,
            plan_claims: 0,
            kap_map: Vec::new(),
            door_shut: false,
            batch_round_idx: 0,
            has_batch_round: false,
        }
    }

    pub fn set_root_taken(&mut self, t: usize) -> bool {
        if t >= self.trees.len() {
            return false;
        }
        self.trees[t].root_taken = true;
        true
    }

    pub fn init_slots(&mut self, n: u32) -> bool {
        let b = match SlotBank::new(n as usize) {
            Some(sb) => sb,
            None => return false,
        };
        let mut ls: Vec<GoldilocksE> = Vec::new();
        let mut i: u32 = 0;
        while i < n {
            ls.push(zero_e());
            i += 1;
        }
        self.bank = b;
        self.ls = ls;
        true
    }

    pub fn hide(&mut self, j: u32, shown_scalar: GoldilocksE, factor: GoldilocksE) -> bool {
        self.bank.hide(j, shown_scalar, factor)
    }

    pub fn shown(&self, j: u32) -> Option<GoldilocksE> {
        self.bank.shown(j)
    }

    pub fn public_part(&self, a: &AffForm) -> Option<GoldilocksE> {
        self.bank.public_part(a)
    }

    pub fn claims_in(
        &mut self,
        ch: &mut PlannedChannel,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
        n: u32,
    ) -> Option<u32> {
        let v = try_opt!(tr_read(ch, r, n as usize));
        let first = *slot;
        let mut ok_flag = true;
        let mut i: u32 = 0;
        while i < n && ok_flag {
            if !self.hide(first + i, v[i as usize], one_e()) {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return None;
        }
        *slot = first + n;
        Some(first)
    }

    pub fn push(&mut self, w: GoldilocksE, a: &AffForm) -> bool {
        if self.door_shut {
            return false;
        }
        let mut ok_flag = true;
        let mut ei: usize = 0;
        while ei < a.e.len() && ok_flag {
            let x = a.e[ei];
            let ti = x.tree as usize;
            let ri = x.row as usize;
            if ti >= self.trees.len() || ri >= self.trees[ti].rows.len() {
                ok_flag = false;
            } else {
                let row = &mut self.trees[ti].rows[ri];
                if x.idx < row.l0 {
                    ok_flag = false;
                } else {
                    let off = (x.idx - row.l0) as usize;
                    if off >= row.l_vec.len() {
                        ok_flag = false;
                    } else {
                        row.l_vec[off] = add_e(row.l_vec[off], mul_e(w, x.coef));
                    }
                }
            }
            ei += 1;
        }
        if !ok_flag {
            return false;
        }
        let mut si: usize = 0;
        while si < a.s.len() && ok_flag {
            let st = a.s[si];
            let s_idx = st.slot as usize;
            if s_idx >= self.ls.len() {
                ok_flag = false;
            } else {
                self.ls[s_idx] = add_e(self.ls[s_idx], mul_e(w, st.coef));
            }
            si += 1;
        }
        if !ok_flag {
            return false;
        }
        self.c0 = add_e(self.c0, mul_e(w, a.c));
        true
    }

    pub fn batch_by(&mut self, drawn: GoldilocksE) -> bool {
        if self.theta_drawn {
            return false;
        }
        self.theta = drawn;
        self.theta_drawn = true;
        true
    }

    pub fn kap_at(&self, c: u32) -> Option<GoldilocksE> {
        if !self.theta_drawn {
            return None;
        }
        Some(e_pow(self.theta, c as u64))
    }

    pub fn kap_take(&mut self, c: u32) -> Option<GoldilocksE> {
        if self.door_shut {
            return None;
        }
        if self.kap_map.len() > 0 {
            let cu = c as usize;
            if c >= self.plan_claims || self.kap_map.len() != (self.plan_claims as usize) || self.kap_map[cu] != 0 {
                return None;
            }
            self.kap_map[cu] = 1;
        }
        self.kap_at(c)
    }

    pub fn kap(&mut self) -> Option<GoldilocksE> {
        let c = self.n_claim;
        self.n_claim += 1;
        self.kap_take(c)
    }

    pub fn kap_all_taken(&self) -> bool {
        if self.kap_map.len() != (self.plan_claims as usize) {
            return false;
        }
        let mut i: usize = 0;
        let mut all_one = true;
        while i < self.kap_map.len() && all_one {
            if self.kap_map[i] != 1 {
                all_one = false;
            }
            i += 1;
        }
        all_one
    }

    pub fn lin(&mut self, f: &AffForm) -> bool {
        let kappa = match self.kap() {
            Some(k) => k,
            None => return false,
        };
        self.push(kappa, f)
    }

    pub fn settle(&self, used: u32) -> Option<(Vec<GoldilocksE>, GoldilocksE)> {
        let ns = self.bank.vp.len();
        if (used as usize) > ns || self.bank.got.len() != ns || self.ls.len() != ns {
            return None;
        }
        let mut j: usize = 0;
        let mut ok_flag = true;
        while j < (used as usize) && ok_flag {
            if self.bank.got[j] == 0 {
                ok_flag = false;
            }
            j += 1;
        }
        if !ok_flag {
            return None;
        }
        let mut mask_coef: Vec<GoldilocksE> = Vec::new();
        let mut constant = self.c0;
        let mut k: usize = 0;
        while k < ns && ok_flag {
            if self.ls[k].is_zero() {
                mask_coef.push(zero_e());
            } else if self.bank.got[k] == 0 {
                ok_flag = false;
            } else {
                mask_coef.push(neg_e(mul_e(self.ls[k], self.bank.mf[k])));
                constant = add_e(constant, mul_e(self.ls[k], self.bank.vp[k]));
            }
            k += 1;
        }
        if ok_flag {
            Some((mask_coef, constant))
        } else {
            None
        }
    }

    pub fn fill_l(&mut self) {
        let mut t: usize = 0;
        while t < self.trees.len() {
            let k_cols = self.trees[t].k_cols as usize;
            let mut r: usize = 0;
            while r < self.trees[t].rows.len() {
                let mut l_vec: Vec<GoldilocksE> = Vec::new();
                let mut c: usize = 0;
                while c < k_cols {
                    l_vec.push(zero_e());
                    c += 1;
                }
                self.trees[t].rows[r].l_vec = l_vec;
                r += 1;
            }
            t += 1;
        }
    }

    pub fn trim_l(&mut self) {
        let mut t: usize = 0;
        while t < self.trees.len() {
            let mut r: usize = 0;
            while r < self.trees[t].rows.len() {
                self.trees[t].rows[r].l_vec = Vec::new();
                r += 1;
            }
            t += 1;
        }
    }
}

// ---- PscState (vf_sumcheck_psc.h + vf_sumcheck_receive.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct PscState {
    pub start: AffForm,
    pub target: GoldilocksE,
    pub eps: GoldilocksE,
    pub claim: GoldilocksE,
    pub first: u32,
    pub vars: Vec<Weight>,
    pub challenges: Vec<GoldilocksE>,
    pub ended: bool,
    pub row_made: bool,
    pub started: bool,
}

impl PscState {
    pub fn empty() -> Self {
        PscState {
            start: AffForm::zero(),
            target: zero_e(),
            eps: zero_e(),
            claim: zero_e(),
            first: 0,
            vars: Vec::new(),
            challenges: Vec::new(),
            ended: false,
            row_made: false,
            started: false,
        }
    }
}

pub fn psc_begin_target(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    target: GoldilocksE,
) -> Option<PscState> {
    let first = *slot;
    let mu = try_opt!(tr_sum(ch, r));
    let eps = try_opt!(tr_answer(ch, r, RoundName::PscEpsilon));
    *slot = first + 1;
    Some(PscState {
        start: AffForm::zero(),
        target,
        eps,
        claim: add_e(mu, mul_e(eps, target)),
        first,
        vars: Vec::new(),
        challenges: Vec::new(),
        ended: false,
        row_made: false,
        started: false,
    })
}

pub fn psc_begin(
    f: &HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    c: AffForm,
) -> Option<PscState> {
    let target = try_opt!(f.public_part(&c));
    let mut p = try_opt!(psc_begin_target(ch, r, slot, target));
    p.start = c;
    p.started = true;
    Some(p)
}

pub fn psc_round(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    p: &mut PscState,
    w: Weight,
    is_y: bool,
) -> Option<GoldilocksE> {
    if w.d < 1 {
        ch.refuse(r);
        return None;
    }
    let sent = try_opt!(tr_read(ch, r, w.d - 1));
    let mut q: Vec<GoldilocksE> = Vec::new();
    let mut si: usize = 0;
    let mut t: usize = 0;
    while t < w.d {
        if t == w.fixed {
            q.push(zero_e());
        } else {
            q.push(sent[si]);
            si += 1;
        }
        t += 1;
    }
    if !w.complete(&mut q, p.claim) {
        ch.refuse(r);
        return None;
    }
    let chal = if is_y {
        try_opt!(tr_answer_nonzero(ch, r, RoundName::PscY))
    } else {
        try_opt!(tr_answer(ch, r, RoundName::PscRound))
    };
    p.claim = poly_at(&q, chal);
    p.vars.push(w);
    p.challenges.push(chal);
    *slot += (q.len() - 1) as u32;
    Some(chal)
}

pub fn round_in(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    form: RoundForm,
    p: &mut PscState,
    z: GoldilocksE,
    degree: u32,
) -> Option<GoldilocksE> {
    if p.ended {
        ch.refuse(r);
        return None;
    }
    if (form == RoundForm::Nodes || form == RoundForm::Eq) && (degree < 1 || degree > 64) {
        ch.refuse(r);
        return None;
    }
    let rv = try_opt!(round_values(form, degree));
    let d = (rv + 1) as usize;
    let w = if form == RoundForm::Eq2 || form == RoundForm::Eq {
        try_opt!(Weight::equality(z, d))
    } else {
        try_opt!(Weight::plain(d))
    };
    psc_round(ch, r, slot, p, w, false)
}

pub fn psc_ends(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    p: &mut PscState,
    degree_in_y: u32,
    n: u32,
) -> Option<u32> {
    if p.ended || degree_in_y < 1 || n < 1 {
        ch.refuse(r);
        return None;
    }
    let wy = try_opt!(Weight::at_zero((degree_in_y + 1) as usize));
    let beta = try_opt!(psc_round(ch, r, slot, p, wy, true));
    p.ended = true;
    let e_slot = *slot;
    let v = try_opt!(tr_read(ch, r, n as usize));
    if !tr_empty(ch, r, RoundName::PscValues) {
        return None;
    }
    let mut ok_flag = true;
    let mut j: u32 = 0;
    while j < n && ok_flag {
        if !f.hide(e_slot + j, v[j as usize], beta) {
            ok_flag = false;
        }
        j += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    *slot = e_slot + n;
    Some(e_slot)
}

pub fn psc_row(
    f: &mut HFork,
    p: &mut PscState,
    s0: GoldilocksE,
    kept: &AffForm,
) -> Option<AffForm> {
    if p.row_made || !p.started || p.vars.len() == 0 {
        return None;
    }
    p.row_made = true;
    let form = try_opt!(hp_form(&p.vars, &p.challenges));
    let mut u = AffForm::constant(neg_e(sub_e(p.claim, mul_e(p.eps, s0))));
    let neg_one = neg_e(one_e());
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < form.len() && ok_flag {
        let s_idx = p.first + (i as u32);
        if !f.hide(s_idx, zero_e(), neg_one) {
            ok_flag = false;
        } else {
            let sl = AffForm::slot(s_idx);
            u.add_scaled(&sl, form[i]);
        }
        i += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut prod = p.eps;
    let mut t: usize = 0;
    while t < p.vars.len() {
        prod = mul_e(prod, poly_at(&p.vars[t].psi, p.challenges[t]));
        t += 1;
    }
    let diff = aff_minus(AffForm::constant(p.target), &p.start);
    u.add_scaled(&diff, prod);
    u.add_scaled(kept, p.eps);
    Some(u)
}

// ---- ProductLevel (vf_subproof_engine.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ProductLevel {
    pub r_chal: Vec<GoldilocksE>,
    pub s_l: u32,
    pub s_r: u32,
    pub tau: GoldilocksE,
    pub row: AffForm,
}

pub fn read_product_level_rounds(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    mu: usize,
    rho: &[GoldilocksE],
    c: AffForm,
    order: &[usize],
) -> Option<ProductLevel> {
    if rho.len() < mu || order.len() < mu {
        ch.refuse(r);
        return None;
    }
    let mut r_chal: Vec<GoldilocksE> = Vec::new();
    let mut k: usize = 0;
    while k < mu {
        r_chal.push(zero_e());
        k += 1;
    }
    let mut ord_ok = true;
    let mut oi: usize = 0;
    while oi < mu && ord_ok {
        if order[oi] >= mu {
            ord_ok = false;
        }
        oi += 1;
    }
    if !ord_ok {
        ch.refuse(r);
        return None;
    }
    let mut p = try_opt!(psc_begin(f, ch, r, slot, c));
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < mu && ok_flag {
        let idx = mu - 1 - order[j];
        match round_in(ch, r, slot, RoundForm::Eq2, &mut p, rho[idx], 0) {
            Some(ch_v) => r_chal[idx] = ch_v,
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    let s_l = try_opt!(psc_ends(f, ch, r, slot, &mut p, 2, 2));
    let s_r = s_l + 1;
    let tau = try_opt!(tr_answer(ch, r, RoundName::Line));
    let vl = try_opt!(f.shown(s_l));
    let vr = try_opt!(f.shown(s_r));
    let row = try_opt!(psc_row(f, &mut p, mul_e(vl, vr), &AffForm::zero()));
    Some(ProductLevel {
        r_chal,
        s_l,
        s_r,
        tau,
        row,
    })
}

pub fn hand_down(o: &ProductLevel) -> (Vec<GoldilocksE>, AffForm) {
    let mut rho: Vec<GoldilocksE> = Vec::new();
    rho.push(o.tau);
    let mut i: usize = 0;
    while i < o.r_chal.len() {
        rho.push(o.r_chal[i]);
        i += 1;
    }
    let mut c = aff_mul(&AffForm::slot(o.s_l), sub_e(one_e(), o.tau));
    c.add_scaled(&AffForm::slot(o.s_r), o.tau);
    (rho, c)
}

pub fn layer_object(f: &mut HFork, o: &ProductLevel) -> bool {
    f.lin(&o.row)
}

// ---- TokenSumcheckState (vf_sumcheck_token.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TokenSumcheckState {
    pub s_cl: u32,
    pub s_end: u32,
    pub r_chal: Vec<GoldilocksE>,
    pub p: PscState,
    pub row_u: AffForm,
}

pub fn tsc_slots(lt: u32, shown: u64, degree_in_y: u32, more: u32) -> Option<u64> {
    let s = try_opt!(sumcheck_slots(RoundForm::Eq2, lt + more, shown, degree_in_y, 0));
    s.checked_add(1)
}

pub fn tsc_rounds(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    pt: &[GoldilocksE],
    lt: usize,
) -> Option<TokenSumcheckState> {
    if pt.len() < lt {
        ch.refuse(r);
        return None;
    }
    let s_cl = try_opt!(f.claims_in(ch, r, slot, 1));
    let mut p = try_opt!(psc_begin(f, ch, r, slot, AffForm::slot(s_cl)));
    let mut r_chal: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < lt && ok_flag {
        match round_in(ch, r, slot, RoundForm::Eq2, &mut p, pt[j], 0) {
            Some(v) => r_chal.push(v),
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    Some(TokenSumcheckState {
        s_cl,
        s_end: 0,
        r_chal,
        p,
        row_u: AffForm::zero(),
    })
}

pub fn tsc_in(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    pt: &[GoldilocksE],
    lt: usize,
    shown: u32,
    degree_in_y: u32,
) -> Option<TokenSumcheckState> {
    let mut o = try_opt!(tsc_rounds(f, ch, r, slot, pt, lt));
    o.s_end = try_opt!(psc_ends(f, ch, r, slot, &mut o.p, degree_in_y, shown));
    Some(o)
}

// ---- Degree3SumcheckState & VariedDegreeSumcheckState (vf_sumcheck_attention.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Degree3SumcheckState {
    pub r_chal: Vec<GoldilocksE>,
    pub s_end: u32,
    pub nb: usize,
    pub p: PscState,
    pub row_u: AffForm,
}

pub fn sc3_slots(nv: u32, nb: usize) -> Option<u64> {
    sumcheck_slots(RoundForm::Sum3, nv, 2 * (nb as u64), 2, 0)
}

pub fn sc3_in(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    nv: usize,
    nb: usize,
    start: AffForm,
) -> Option<Degree3SumcheckState> {
    let mut p = try_opt!(psc_begin(f, ch, r, slot, start));
    let mut r_chal: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < nv && ok_flag {
        match round_in(ch, r, slot, RoundForm::Sum3, &mut p, zero_e(), 0) {
            Some(v) => r_chal.push(v),
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    let s_end = try_opt!(psc_ends(f, ch, r, slot, &mut p, 2, (2 * nb) as u32));
    Some(Degree3SumcheckState {
        r_chal,
        s_end,
        nb,
        p,
        row_u: AffForm::zero(),
    })
}

pub fn sc3_a(o: &Degree3SumcheckState, b: usize) -> AffForm {
    AffForm::slot(o.s_end + ((2 * b) as u32))
}

pub fn sc3_b(o: &Degree3SumcheckState, b: usize) -> AffForm {
    AffForm::slot(o.s_end + ((2 * b + 1) as u32))
}

pub fn sc3_row(f: &mut HFork, o: &mut Degree3SumcheckState, w: &[GoldilocksE]) -> bool {
    if w.len() != o.nb {
        return false;
    }
    let mut s0 = zero_e();
    let mut ok_flag = true;
    let mut b: usize = 0;
    while b < o.nb && ok_flag {
        let sa = f.shown(o.s_end + ((2 * b) as u32));
        let sb = f.shown(o.s_end + ((2 * b + 1) as u32));
        match (sa, sb) {
            (Some(va), Some(vb)) => {
                s0 = add_e(s0, mul_e(w[b], mul_e(va, vb)));
            }
            _ => ok_flag = false,
        }
        b += 1;
    }
    if !ok_flag {
        return false;
    }
    match psc_row(f, &mut o.p, s0, &AffForm::zero()) {
        Some(rw) => {
            o.row_u = rw;
            true
        }
        None => false,
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct VariedDegreeSumcheckState {
    pub r_chal: Vec<GoldilocksE>,
    pub s_end: u32,
    pub p: PscState,
    pub row_u: AffForm,
}

pub fn scd_in(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    degrees: &[u32],
    degree_in_y: u32,
    n: usize,
    start: AffForm,
) -> Option<VariedDegreeSumcheckState> {
    let mut p = try_opt!(psc_begin(f, ch, r, slot, start));
    let mut r_chal: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < degrees.len() && ok_flag {
        match round_in(ch, r, slot, RoundForm::Nodes, &mut p, zero_e(), degrees[j]) {
            Some(v) => r_chal.push(v),
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    let s_end = try_opt!(psc_ends(f, ch, r, slot, &mut p, degree_in_y, n as u32));
    Some(VariedDegreeSumcheckState {
        r_chal,
        s_end,
        p,
        row_u: AffForm::zero(),
    })
}

// ---- Norm Digit Rows (vf_norm_digit_rows.h) ----

pub const LEDNE: usize = 21;
pub const EXC: usize = 3;
pub const BIGH: u64 = 1u64 << 37;

pub fn ledg_offset(idx: usize) -> usize {
    if idx == 0 {
        0
    } else if idx == 1 {
        5
    } else if idx == 2 {
        6
    } else if idx == 3 {
        11
    } else if idx == 4 {
        16
    } else {
        18
    }
}

pub fn ledg_len(idx: usize) -> usize {
    if idx == 0 || idx == 2 || idx == 3 {
        5
    } else if idx == 1 {
        1
    } else if idx == 4 {
        2
    } else {
        EXC
    }
}

#[inline(always)]
pub fn led_ns(limbs: u32) -> usize {
    (2 * limbs - 1) as usize
}

#[inline(always)]
pub fn led_nr(limbs: u32) -> usize {
    if limbs == 5 { 99 } else { 74 }
}

#[inline(always)]
pub fn led_np(limbs: u32) -> usize {
    if limbs == 5 { 7 } else { 3 }
}

#[inline(always)]
pub fn led_no(limbs: u32) -> usize {
    if limbs == 5 { 4 } else { 3 }
}

#[inline(always)]
pub fn led_lines(limbs: u32) -> usize {
    if limbs == 5 { 8 } else { 5 }
}

#[inline(always)]
pub fn led_nrh(limbs: u32) -> usize {
    led_nr(limbs) + LEDNE
}

pub fn led_mu(limbs: u32, idx: usize) -> u64 {
    if limbs == 5 {
        if idx == 9 {
            4
        } else if idx == 58 || idx == 63 || idx == 76 {
            2
        } else if idx == 59 {
            128
        } else if idx == 79 {
            32
        } else {
            1
        }
    } else if idx == 7 {
        32
    } else if idx == 44 {
        2
    } else if idx == 45 {
        128
    } else if idx == 48 {
        4
    } else {
        1
    }
}

/// 5-limb norm digit row built from 99 affine cell forms (matches `vf_norm_digit_rows.h::Row5`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Row5Aff {
    pub dg: Vec<AffForm>, // len 99
    pub c: Vec<AffForm>,  // len 10
    pub v_lo: AffForm,
    pub v_hi: AffForm,
    pub a: AffForm,
    pub b: AffForm,
    pub sig: AffForm,
    pub s0: AffForm,
    pub l1: AffForm,
    pub h1: AffForm,
    pub b_lo: AffForm,
    pub b_hi: AffForm,
    pub kap: AffForm,
    pub r_lo: AffForm,
    pub r_hi: AffForm,
    pub r_val: AffForm,
    pub q1: AffForm,
    pub rr: AffForm,
    pub rq: AffForm,
}

fn dig_aff(dg: &[AffForm], at: usize, n: usize) -> AffForm {
    let mut s = AffForm::zero();
    let mut sc: i64 = 1;
    let mut j: usize = 0;
    while j < n {
        s.add_scaled(&dg[at + j], e_i64(sc));
        sc *= 256;
        j += 1;
    }
    s
}

pub fn build_row5(cells: &[AffForm]) -> Option<Row5Aff> {
    if cells.len() < 99 {
        return None;
    }
    let c128 = AffForm::constant(e_i64(128));
    let mut dg: Vec<AffForm> = Vec::new();
    let mut j: usize = 0;
    while j < 99 {
        dg.push(aff_plus(cells[j].clone(), &c128));
        j += 1;
    }
    let v_lo = dig_aff(&dg, 0, 6);
    let v_hi = dig_aff(&dg, 6, 4);
    let mut c: Vec<AffForm> = Vec::new();
    c.push(AffForm::zero());
    let off47 = AffForm::constant(e_i64(1i64 << 47));
    let mut s: usize = 1;
    while s <= 8 {
        c.push(aff_minus(dig_aff(&dg, 10 + 6 * (s - 1), 6), &off47));
        s += 1;
    }
    c.push(dg[9].clone());
    let s0 = dg[59].clone();
    let mut a = aff_mul(&dg[58], e_i64(2));
    a.add_scaled(&dg[59], one_e());
    a.add_scaled(&dg[60], e_i64(256));
    a.add_scaled(&dg[61], e_i64(65536));
    let mut b = dg[62].clone();
    b.add_scaled(&dg[63], e_i64(256));
    let mut sig = a.clone();
    sig.add_scaled(&b, e_i64(1i64 << 24));
    let l1 = dig_aff(&dg, 64, 5);
    let h1 = dig_aff(&dg, 69, 5);
    let b_lo = dig_aff(&dg, 74, 3);
    let b_hi = dig_aff(&dg, 77, 2);
    let kap = aff_minus(dg[79].clone(), &AffForm::constant(e_i64(4)));
    let r_lo = dig_aff(&dg, 80, 3);
    let r_hi = dig_aff(&dg, 83, 3);
    let mut r_val = r_lo.clone();
    r_val.add_scaled(&r_hi, e_i64(1i64 << 24));
    let q1 = dig_aff(&dg, 86, 3);
    let rr = dig_aff(&dg, 89, 5);
    let rq = dig_aff(&dg, 94, 5);
    Some(Row5Aff {
        dg,
        c,
        v_lo,
        v_hi,
        a,
        b,
        sig,
        s0,
        l1,
        h1,
        b_lo,
        b_hi,
        kap,
        r_lo,
        r_hi,
        r_val,
        q1,
        rr,
        rq,
    })
}

pub fn led_carry5(r: &Row5Aff, s: usize, ws: &AffForm) -> AffForm {
    let mut out = ws.clone();
    out.add_scaled(&r.c[s], one_e());
    out.add_scaled(&r.dg[s], neg_e(one_e()));
    out.add_scaled(&r.c[s + 1], neg_e(e_i64(256)));
    out
}

pub fn led_lines5(r: &Row5Aff, p: &[AffForm], eps: GoldilocksE, two: &AffForm) -> Option<Vec<AffForm>> {
    if p.len() < 7 {
        return None;
    }
    let mut out: Vec<AffForm> = Vec::new();
    // E0: P1 - Blo - 2^23 Bhi
    let mut e0 = p[1].clone();
    e0.add_scaled(&r.b_lo, neg_e(one_e()));
    e0.add_scaled(&r.b_hi, neg_e(e_i64(1i64 << 23)));
    out.push(e0);
    // E1: Vlo + eps - P0 - 2^25 Blo - l1 + 2^48 kap
    let mut e1 = aff_plus(r.v_lo.clone(), &AffForm::constant(eps));
    e1.add_scaled(&p[0], neg_e(one_e()));
    e1.add_scaled(&r.b_lo, neg_e(e_i64(1i64 << 25)));
    e1.add_scaled(&r.l1, neg_e(one_e()));
    e1.add_scaled(&r.kap, e_i64(1i64 << 48));
    out.push(e1);
    // E2: Vhi - Bhi - P2 - kap
    let mut e2 = r.v_hi.clone();
    e2.add_scaled(&r.b_hi, neg_e(one_e()));
    e2.add_scaled(&p[2], neg_e(one_e()));
    e2.add_scaled(&r.kap, neg_e(one_e()));
    out.push(e2);
    // E3: l1 + h1 - 2 sig
    let mut e3 = r.l1.clone();
    e3.add_scaled(&r.h1, one_e());
    e3.add_scaled(&r.sig, neg_e(e_i64(2)));
    out.push(e3);
    // R1: P4 + P5 - q1
    let mut r1 = p[4].clone();
    r1.add_scaled(&p[5], one_e());
    r1.add_scaled(&r.q1, neg_e(one_e()));
    out.push(r1);
    // R2: P6
    out.push(p[6].clone());
    // R3: two + sig - s0 - 2 P3 - 2^25 q1 - 2 rr
    let mut r3 = two.clone();
    r3.add_scaled(&r.sig, one_e());
    r3.add_scaled(&r.s0, neg_e(one_e()));
    r3.add_scaled(&p[3], neg_e(e_i64(2)));
    r3.add_scaled(&r.q1, neg_e(e_i64(1i64 << 25)));
    r3.add_scaled(&r.rr, neg_e(e_i64(2)));
    out.push(r3);
    // R4: rr + rq - sig + 1
    let mut r4 = r.rr.clone();
    r4.add_scaled(&r.rq, one_e());
    r4.add_scaled(&r.sig, neg_e(one_e()));
    r4.add_scaled(&AffForm::constant(one_e()), one_e());
    out.push(r4);
    Some(out)
}

pub fn led_products5(
    om: &[GoldilocksE],
    a: GoldilocksE,
    b: GoldilocksE,
    lo: GoldilocksE,
    hi: GoldilocksE,
) -> GoldilocksE {
    let mut s = mul_e(om[0], mul_e(a, a));
    s = add_e(s, mul_e(om[1], mul_e(a, b)));
    s = add_e(s, mul_e(om[2], mul_e(b, b)));
    s = add_e(s, mul_e(om[3], mul_e(lo, a)));
    s = add_e(s, mul_e(om[4], mul_e(lo, b)));
    s = add_e(s, mul_e(om[5], mul_e(hi, a)));
    add_e(s, mul_e(om[6], mul_e(hi, b)))
}

/// 4-limb norm digit row built from 74 affine cell forms (matches `vf_layers_check.inc` / `vf_output_head_check.inc`).
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Row4Aff {
    pub dg: Vec<AffForm>, // len 74
    pub c: Vec<AffForm>,  // len 8
    pub v_val: AffForm,
    pub sig: AffForm,
    pub s0: AffForm,
    pub l1: AffForm,
    pub h1: AffForm,
    pub r_lo: AffForm,
    pub r_hi: AffForm,
    pub r_val: AffForm,
    pub p1: AffForm,
    pub rr: AffForm,
    pub rq: AffForm,
}

pub fn build_row4(cells: &[AffForm]) -> Option<Row4Aff> {
    if cells.len() < 74 {
        return None;
    }
    let c128 = AffForm::constant(e_i64(128));
    let mut dg: Vec<AffForm> = Vec::new();
    let mut j: usize = 0;
    while j < 74 {
        dg.push(aff_plus(cells[j].clone(), &c128));
        j += 1;
    }
    let v_val = dig_aff(&dg, 0, 8);
    let mut c: Vec<AffForm> = Vec::new();
    c.push(AffForm::zero());
    let off47 = AffForm::constant(e_i64(1i64 << 47));
    let mut s: usize = 1;
    while s <= 6 {
        c.push(aff_minus(dig_aff(&dg, 8 + 6 * (s - 1), 6), &off47));
        s += 1;
    }
    c.push(dg[7].clone());
    let s0 = dg[45].clone();
    let mut sig = aff_mul(&dg[44], e_i64(2));
    sig.add_scaled(&dg[45], one_e());
    sig.add_scaled(&dg[46], e_i64(256));
    sig.add_scaled(&dg[47], e_i64(65536));
    sig.add_scaled(&dg[48], e_i64(1i64 << 24));
    let l1 = dig_aff(&dg, 49, 4);
    let h1 = dig_aff(&dg, 53, 4);
    let r_lo = dig_aff(&dg, 57, 3);
    let r_hi = dig_aff(&dg, 60, 3);
    let mut r_val = r_lo.clone();
    r_val.add_scaled(&r_hi, e_i64(1i64 << 24));
    let p1 = dig_aff(&dg, 63, 3);
    let rr = dig_aff(&dg, 66, 4);
    let rq = dig_aff(&dg, 70, 4);
    Some(Row4Aff {
        dg,
        c,
        v_val,
        sig,
        s0,
        l1,
        h1,
        r_lo,
        r_hi,
        r_val,
        p1,
        rr,
        rq,
    })
}

pub fn led_carry4(r: &Row4Aff, s: usize, ws: &AffForm) -> AffForm {
    let mut out = ws.clone();
    out.add_scaled(&r.c[s], one_e());
    out.add_scaled(&r.dg[s], neg_e(one_e()));
    out.add_scaled(&r.c[s + 1], neg_e(e_i64(256)));
    out
}

pub fn led_lines4(r: &Row4Aff, p: &[AffForm], eps: GoldilocksE, two: &AffForm) -> Option<Vec<AffForm>> {
    if p.len() < 3 {
        return None;
    }
    let mut out: Vec<AffForm> = Vec::new();
    // E1: V + eps - P0 - l1
    let mut e1 = aff_plus(r.v_val.clone(), &AffForm::constant(eps));
    e1.add_scaled(&p[0], neg_e(one_e()));
    e1.add_scaled(&r.l1, neg_e(one_e()));
    out.push(e1);
    // E2: l1 + h1 - 2 sig
    let mut e2 = r.l1.clone();
    e2.add_scaled(&r.h1, one_e());
    e2.add_scaled(&r.sig, neg_e(e_i64(2)));
    out.push(e2);
    // R1: P2 - p1
    let mut r1 = p[2].clone();
    r1.add_scaled(&r.p1, neg_e(one_e()));
    out.push(r1);
    // R2: two + sig - s0 - 2 P1 - 2^25 p1 - 2 rr
    let mut r2 = two.clone();
    r2.add_scaled(&r.sig, one_e());
    r2.add_scaled(&r.s0, neg_e(one_e()));
    r2.add_scaled(&p[1], neg_e(e_i64(2)));
    r2.add_scaled(&r.p1, neg_e(e_i64(1i64 << 25)));
    r2.add_scaled(&r.rr, neg_e(e_i64(2)));
    out.push(r2);
    // R3: rr + rq - sig + 1
    let mut r3 = r.rr.clone();
    r3.add_scaled(&r.rq, one_e());
    r3.add_scaled(&r.sig, neg_e(one_e()));
    r3.add_scaled(&AffForm::constant(one_e()), one_e());
    out.push(r3);
    Some(out)
}

pub fn led_products4(
    om: &[GoldilocksE],
    sig: GoldilocksE,
    lo: GoldilocksE,
    hi: GoldilocksE,
) -> GoldilocksE {
    let mut s = mul_e(om[0], mul_e(sig, sig));
    s = add_e(s, mul_e(om[1], mul_e(lo, sig)));
    add_e(s, mul_e(om[2], mul_e(hi, sig)))
}

// ---- Weight-Claim Merge (vf_weights_merge.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsMerged {
    pub fvp: GoldilocksE,
    pub beta: GoldilocksE,
    pub rm: Vec<GoldilocksE>,
    pub p: PscState,
    pub s_fv: u32,
}

pub fn ws_fork_slots(lk: u32) -> Option<u64> {
    sumcheck_slots(RoundForm::Sum2, lk, 1, 1, 0)
}

pub fn ws_fork_merge(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    lk: usize,
    sv: &[u32],
) -> Option<(WsMerged, Vec<GoldilocksE>)> {
    let rho = try_opt!(tr_batch(ch, r, sv.len()));
    let mut start = AffForm::zero();
    let mut a: usize = 0;
    while a < sv.len() {
        start.add_scaled(&AffForm::slot(sv[a]), rho[a]);
        a += 1;
    }
    let mut p = try_opt!(psc_begin(f, ch, r, slot, start));
    let mut rm: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < lk && ok_flag {
        match round_in(ch, r, slot, RoundForm::Sum2, &mut p, zero_e(), 0) {
            Some(v) => rm.push(v),
            None => ok_flag = false,
        }
        i += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    let s_fv = try_opt!(psc_ends(f, ch, r, slot, &mut p, 1, 1));
    let fvp = try_opt!(f.shown(s_fv));
    if p.challenges.len() == 0 {
        ch.refuse(r);
        return None;
    }
    let beta = p.challenges[p.challenges.len() - 1];
    Some((
        WsMerged {
            fvp,
            beta,
            rm,
            p,
            s_fv,
        },
        rho,
    ))
}

pub fn ws_fork_lin(f: &mut HFork, o: &mut WsMerged) -> bool {
    let row = match psc_row(f, &mut o.p, o.fvp, &AffForm::zero()) {
        Some(rw) => rw,
        None => return false,
    };
    f.lin(&row)
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsForkOut {
    pub merged: WsMerged,
    pub rec_claims: Vec<crate::layers::weights::WsRecClaim>,
}

pub fn ws_fork_end(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    lay: &crate::layers::weights::WsLay,
    cl: &[crate::layers::weights::WsClaim],
    sv: &[u32],
) -> Option<WsForkOut> {
    if cl.len() == 0 || cl.len() > 4096 || sv.len() != cl.len() {
        ch.refuse(r);
        return None;
    }
    let mut ci: usize = 0;
    while ci < cl.len() {
        if !crate::layers::weights::ws_claim_valid(lay, &cl[ci]) {
            ch.refuse(r);
            return None;
        }
        ci += 1;
    }
    let (merged, rho) = try_opt!(ws_fork_merge(f, ch, r, slot, lay.lk as usize, sv));
    let mut rec: Vec<crate::layers::weights::WsRecClaim> = Vec::new();
    let mut a: usize = 0;
    while a < cl.len() {
        let eps = crate::layers::weights::ws_eps_t(lay, &cl[a], &merged.rm);
        let ka = mul_e(rho[a], eps);
        rec.push(crate::layers::weights::ws_row_part(lay, &cl[a], ka));
        a += 1;
    }
    Some(WsForkOut { merged, rec_claims: rec })
}

pub fn order_default(mu: usize) -> Vec<usize> {
    let mut o: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < mu {
        o.push(mu - 1 - j);
        j += 1;
    }
    o
}

pub fn order_range(mu: usize) -> Vec<usize> {
    let mut o: Vec<usize> = Vec::new();
    o.push(2);
    o.push(1);
    o.push(0);
    o.push(5);
    o.push(4);
    o.push(3);
    o.push(8);
    o.push(7);
    o.push(6);
    let mut v = mu;
    while v > 9 {
        v -= 1;
        o.push(v);
    }
    o
}

pub fn layer_slots(mu: usize) -> u64 {
    1 + 2 * (mu as u64) + 2 + 2
}

pub fn sumcheck_slots_pub(form: RoundForm, rounds: u32, ends: u64, degree_in_y: u32) -> Option<u64> {
    sumcheck_slots(form, rounds, ends, degree_in_y, 0)
}

pub fn sumcheck_slots_degrees(degree: &[u32], ends: u64, degree_in_y: u32) -> Option<u64> {
    let mut n: u64 = 1 + (degree_in_y as u64) + ends;
    let mut ok = true;
    let mut i: usize = 0;
    while i < degree.len() && ok {
        match n.checked_add(degree[i] as u64) {
            Some(v) => n = v,
            None => ok = false,
        }
        i += 1;
    }
    if ok { Some(n) } else { None }
}
