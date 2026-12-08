//! Committed-table & key/entry IOP verifier blocks:
//! - Planned `PSC` & `LINE` wrappers (`blocks/iop/{psc,line}.h`)
//! - `FOLDEQ` (`blocks/iop/foldeq.h`)
//! - `LKP` (for `WF`) and `WF` (`blocks/iop/{lkp,wf}.h`)
//! - `BATT` & `member_first_verify` (`blocks/iop/{batt,member}.h`)
//! - `LIN` (`lin_first_verify`, `lin_shared_verify`, `lin_shared_tests_verify`,
//!   `lin_second_verify`, `lin_second_tests_verify`; `blocks/iop/lin.h`)
//! - `LINK` (`link_verify`; `blocks/iop/link.h`)
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::chain::{SampleSeed, VerifierSession};
use crate::code::generator_at;
use crate::configure::{
    bind_entry_link_chain, lin_message_omega, lin_message_u, lin_message_w, link_message,
    wf_layout, wf_message, EntryFixed, FoldeqShape, LinShape, LinkShape, OracleNotice, WfBlock,
    WfLookup, WfMatrix, WfPart, WfPublic, NONE_ID,
};
use crate::field::{
    add_e, eq_eval, eq_table, mul_e, neg_e, of_f, one_e, pow_e, scale_e, sub_e, zero_e,
    GoldilocksE, GoldilocksF, E_DEGREE,
};
use crate::iop::context::{
    iopp_verify, send_verify, split_verify, AnswersRound, FoldMask, PlannedChannel, VerifierContext,
};
use crate::iop::lin::VectorLay;
use crate::iop::psc::{MaskSlot, MaskTerm, PointClaim, PscVerifyOutput, SumClaim};
use crate::iop::sumcheck::{hp_entries, hp_form, poly_at, Weight};
use crate::iop::tensor::{
    add_product_f, basis_theta, tensor_below, vector_lay_of, vector_lay_on_table, Form, GroupId,
    OracleId, Part, Row, RowKind, Statement, Tensor,
};
use crate::key_stage::{read_table_columns, table_record_seeds, IndexKey};
use crate::numbers::{Planned, RoundName};
use crate::reader::SliceReader;
use crate::tree::PositionList;

// ---- Planned PSC & LINE helpers (blocks/iop/{psc,line}.h) ----

fn psc_build_vars_planned(claim_vars: &[Weight], shown: usize, degree_y: usize) -> Option<Vec<Weight>> {
    if (shown == 0) != (degree_y == 0) {
        return None;
    }
    if shown == 0 && claim_vars.len() == 0 {
        return None;
    }
    let mut vars: Vec<Weight> = Vec::new();
    let mut i: usize = 0;
    while i < claim_vars.len() {
        vars.push(claim_vars[i].clone());
        i += 1;
    }
    if shown > 0 {
        let wy = try_opt!(Weight::at_zero(degree_y + 1));
        vars.push(wy);
    }
    Some(vars)
}

fn psc_read_coeff(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    is_fixed: bool,
) -> Option<GoldilocksE> {
    if is_fixed {
        Some(zero_e())
    } else {
        ch.recv_e(r)
    }
}

fn psc_round_planned(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    w: &Weight,
    running: GoldilocksE,
    is_y: bool,
) -> Option<(GoldilocksE, GoldilocksE)> {
    let mut q: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut t: usize = 0;
    while t < w.d && ok_flag {
        match psc_read_coeff(ch, r, t == w.fixed) {
            Some(c) => q.push(c),
            None => ok_flag = false,
        }
        t += 1;
    }
    if !ok_flag || !w.complete(&mut q, running) {
        ch.refuse(r);
        return None;
    }
    let rname = if is_y { RoundName::PscY } else { RoundName::PscRound };
    try_opt!(ch.close_algebraic(rname, r));
    let chal = if is_y {
        ch.draw_e_nonzero(r)
    } else {
        ch.draw_e(r)
    };
    if !ch.tr.is_ok_with(r) {
        return None;
    }
    Some((chal, poly_at(&q, chal)))
}

pub fn psc_verify_planned(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    claim: &SumClaim,
    shown: usize,
    degree_y: usize,
    fresh: &[MaskSlot],
) -> Option<PscVerifyOutput> {
    let vars = try_opt!(psc_build_vars_planned(&claim.vars, shown, degree_y));
    let hp_n = try_opt!(hp_entries(&vars));
    if fresh.len() != hp_n + shown {
        ch.refuse(r);
        return None;
    }
    let k = claim.vars.len();
    let mu = try_opt!(ch.recv_e(r));
    let eps = try_opt!(ch.close_epsilon(RoundName::PscEpsilon, r));
    let mut running = add_e(mu, mul_e(eps, claim.target));
    let mut challenges: Vec<GoldilocksE> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < vars.len() && ok_flag {
        match psc_round_planned(ch, r, &vars[j], running, j >= k) {
            Some((chal, next_run)) => {
                challenges.push(chal);
                running = next_run;
            }
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut end_values: Vec<GoldilocksE> = Vec::new();
    let mut ev: usize = 0;
    while ev < shown && ok_flag {
        match ch.recv_e(r) {
            Some(v) => end_values.push(v),
            None => ok_flag = false,
        }
        ev += 1;
    }
    if !ok_flag {
        return None;
    }
    if shown > 0 && !ch.close_empty(RoundName::PscValues, r) {
        return None;
    }
    let hp_weights = try_opt!(hp_form(&vars, &challenges));
    let mut psi_prod = eps;
    let mut pt_i: usize = 0;
    while pt_i < vars.len() {
        psi_prod = mul_e(psi_prod, poly_at(&vars[pt_i].psi, challenges[pt_i]));
        pt_i += 1;
    }
    let mut point: Vec<GoldilocksE> = Vec::new();
    let mut pi: usize = 0;
    while pi < k {
        point.push(challenges[pi]);
        pi += 1;
    }
    let mut row_masks: Vec<MaskTerm> = Vec::new();
    let mut fi: usize = 0;
    while fi < hp_weights.len() {
        row_masks.push(MaskTerm {
            slot: fresh[fi],
            coeff: hp_weights[fi],
        });
        fi += 1;
    }
    let mut mi: usize = 0;
    while mi < claim.masks.len() {
        row_masks.push(MaskTerm {
            slot: claim.masks[mi].slot,
            coeff: mul_e(psi_prod, claim.masks[mi].coeff),
        });
        mi += 1;
    }
    let mut ends: Vec<PointClaim> = Vec::new();
    if shown > 0 {
        let beta = challenges[challenges.len() - 1];
        let mut si: usize = 0;
        while si < shown {
            let mut em: Vec<MaskTerm> = Vec::new();
            em.push(MaskTerm {
                slot: fresh[hp_n + si],
                coeff: beta,
            });
            ends.push(PointClaim {
                point: point.clone(),
                masks: em,
                value: end_values[si],
            });
            si += 1;
        }
    }
    if !ch.is_ok() {
        return None;
    }
    Some(PscVerifyOutput {
        point,
        all_challenges: challenges,
        eps,
        running,
        hp_weights,
        psi_prod,
        end_values,
        row_masks,
        ends,
    })
}

pub fn line_verify_planned(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    half0: &PointClaim,
    half1: &PointClaim,
) -> Option<PointClaim> {
    if half0.point.len() != half1.point.len() {
        ch.refuse(r);
        return None;
    }
    let rho = try_opt!(ch.close_algebraic_draw_one(RoundName::Line, r));
    let one_minus = sub_e(one_e(), rho);
    let mut point = half0.point.clone();
    point.push(rho);
    let mut masks: Vec<MaskTerm> = Vec::new();
    let mut i: usize = 0;
    while i < half0.masks.len() {
        masks.push(MaskTerm {
            slot: half0.masks[i].slot,
            coeff: mul_e(one_minus, half0.masks[i].coeff),
        });
        i += 1;
    }
    let mut j: usize = 0;
    while j < half1.masks.len() {
        masks.push(MaskTerm {
            slot: half1.masks[j].slot,
            coeff: mul_e(rho, half1.masks[j].coeff),
        });
        j += 1;
    }
    let value = add_e(mul_e(one_minus, half0.value), mul_e(rho, half1.value));
    Some(PointClaim {
        point,
        masks,
        value,
    })
}

// ---- FOLDEQ (blocks/iop/foldeq.h) ----

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct FoldedRow {
    pub oracle: OracleId,
    pub lay: VectorLay,
}

pub fn foldeq_weights(s: &FoldeqShape, gamma: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    eq_table(&gamma[..s.index.v as usize])
}

fn foldeq_symbol(eq_gamma: &[GoldilocksE], column: &[GoldilocksF]) -> GoldilocksE {
    let mut sum = zero_e();
    let mut r: usize = 0;
    while r < eq_gamma.len() {
        sum = add_product_f(sum, eq_gamma[r], column[r]);
        r += 1;
    }
    sum
}

pub fn foldeq_record_row(
    s: &FoldeqShape,
    seed: &SampleSeed,
    record: &[GoldilocksE],
    ans_idx: u32,
    eq_gamma: &[GoldilocksE],
    at: FoldedRow,
) -> Option<Row> {
    let idx = &s.index;
    let cb = idx.cube_bits();
    let rows = idx.rows();
    if seed.z.len() != (cb as usize) || (record.len() as u64) != rows * (idx.answers as u64) {
        return None;
    }
    let mut row = Row::empty(RowKind::Plain);
    let under = try_opt!(Tensor::eq_vec(&seed.z, one_e()));
    let mut cut: Vec<Tensor> = Vec::new();
    if !tensor_below(&under, 0, cb, idx.code.ell, &mut cut) {
        return None;
    }
    let mut ok_flag = true;
    let mut ci: usize = 0;
    while ci < cut.len() && ok_flag {
        match vector_lay_on_table(&at.lay, cut[ci].clone()) {
            Some(t) => row.add(at.oracle, Part::Main, t),
            None => ok_flag = false,
        }
        ci += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut a: u32 = 0;
    while a < idx.answers && ok_flag {
        let mut t: usize = 0;
        while t < E_DEGREE && ok_flag {
            let p = idx.plain() + (a as u64) * (E_DEGREE as u64) + (t as u64);
            let coeff = if a == ans_idx {
                sub_e(mul_e(seed.beta, basis_theta(t)), under.at(p))
            } else {
                neg_e(under.at(p))
            };
            match at.lay.index(p) {
                Some(ti) => row.add_unit(at.oracle, Part::Main, ti, coeff),
                None => ok_flag = false,
            }
            t += 1;
        }
        a += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut target = zero_e();
    let mut rr: usize = 0;
    while rr < (rows as usize) {
        target = add_e(
            target,
            mul_e(eq_gamma[rr], record[rr * (idx.answers as usize) + (ans_idx as usize)]),
        );
        rr += 1;
    }
    row.target = target;
    Some(row)
}

pub fn foldeq_column_row(
    s: &FoldeqShape,
    x: u64,
    y: GoldilocksE,
    at: FoldedRow,
) -> Option<Row> {
    let c = s.index.code;
    let g = generator_at(c, x);
    let mut row = Row::empty(RowKind::Generator);
    let msg_t = try_opt!(Tensor::product_f(
        &g.f[..c.log_ell() as usize],
        of_f(g.message_scale.0),
    ));
    let mut cut: Vec<Tensor> = Vec::new();
    if !tensor_below(&msg_t, 0, c.log_ell(), c.ell, &mut cut) {
        return None;
    }
    let mut ok_flag = true;
    let mut ci: usize = 0;
    while ci < cut.len() && ok_flag {
        match vector_lay_on_table(&at.lay, cut[ci].clone()) {
            Some(t) => row.add(at.oracle, Part::Main, t),
            None => ok_flag = false,
        }
        ci += 1;
    }
    if !ok_flag {
        return None;
    }
    if c.r > 0 {
        let log_r = c.log_r();
        let tail_t = try_opt!(Tensor::product_f(
            &g.f[..log_r as usize],
            of_f(g.tail_scale.0),
        ));
        let mut tcut: Vec<Tensor> = Vec::new();
        if !tensor_below(&tail_t, 0, log_r, c.r, &mut tcut) {
            return None;
        }
        let tf = s.tail_first();
        let bits = at.lay.bits();
        let mut ti: usize = 0;
        while ti < tcut.len() && ok_flag {
            let mut t = tcut[ti].clone();
            if !t.insert_choice(log_r, bits - log_r, tf >> log_r) {
                ok_flag = false;
            } else {
                match vector_lay_on_table(&at.lay, t) {
                    Some(lt) => row.add(at.oracle, Part::Main, lt),
                    None => ok_flag = false,
                }
            }
            ti += 1;
        }
        if !ok_flag {
            return None;
        }
    }
    row.target = y;
    Some(row)
}

pub fn foldeq_joined(
    st: &mut Statement,
    s: &FoldeqShape,
    key: &IndexKey,
    eq_gamma: &[GoldilocksE],
    oracle: OracleId,
    g: GroupId,
) -> Option<FoldedRow> {
    let lay = try_opt!(vector_lay_of(&st.codes, &s.u, s.rows_high));
    let at = FoldedRow { oracle, lay };
    if !st.join(g, oracle, false) {
        return None;
    }
    let name = key.name_bytes();
    let seeds = try_opt!(table_record_seeds(&s.index, &name));
    let mut ok_flag = true;
    let mut i: u32 = 0;
    while i < s.index.answers && ok_flag {
        match foldeq_record_row(s, &seeds[i as usize], &key.record, i, eq_gamma, at) {
            Some(row) => {
                if !st.add_row(g, row) {
                    ok_flag = false;
                }
            }
            None => ok_flag = false,
        }
        i += 1;
    }
    if ok_flag { Some(at) } else { None }
}

pub fn foldeq_columns_verify(
    v: &mut VerifierContext,
    key: &IndexKey,
    s: &FoldeqShape,
    eq_gamma: &[GoldilocksE],
    list: &PositionList,
    at: FoldedRow,
    g: GroupId,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    if !v.ch.is_ok()
        || (list.draws.len() as u64) != s.columns
        || list.log_n != s.index.code.log_n
    {
        v.ch.refuse(r);
        return false;
    }
    let cols = match read_table_columns(key, r, list, session) {
        Ok(c) => c,
        Err(_) => {
            v.ch.refuse(r);
            return false;
        }
    };
    let nrows = s.index.rows() as usize;
    if cols.len() != list.x.len() * nrows {
        v.ch.refuse(r);
        return false;
    }
    let mut ok_flag = true;
    let mut di: usize = 0;
    while di < list.draws.len() && ok_flag {
        let x = list.draws[di];
        match list.index_of(x) {
            Some(pos_idx) => {
                let sym = foldeq_symbol(eq_gamma, &cols[pos_idx * nrows..(pos_idx + 1) * nrows]);
                match foldeq_column_row(s, x, sym, at) {
                    Some(row) => {
                        if !v.st.add_row(g, row) {
                            ok_flag = false;
                        }
                    }
                    None => ok_flag = false,
                }
            }
            None => ok_flag = false,
        }
        di += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
    }
    ok_flag
}

pub fn foldeq_verify(
    v: &mut VerifierContext,
    key: &IndexKey,
    s: &FoldeqShape,
    gamma: &[GoldilocksE],
    g: GroupId,
    with: &[OracleNotice],
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(FoldedRow, Vec<OracleId>)> {
    let eq_gamma = try_opt!(foldeq_weights(s, gamma));
    let mut notices: Vec<OracleNotice> = Vec::new();
    notices.push(OracleNotice {
        shape: s.u,
        leaf_class: s.leaf_class,
    });
    let mut wi: usize = 0;
    while wi < with.len() {
        notices.push(with[wi]);
        wi += 1;
    }
    let ids = try_opt!(send_verify(v, &notices, AnswersRound::Own, r));
    let mut with_ids: Vec<OracleId> = Vec::new();
    let mut i: usize = 1;
    while i < ids.len() {
        with_ids.push(ids[i]);
        i += 1;
    }
    let at = try_opt!(foldeq_joined(&mut v.st, s, key, &eq_gamma, ids[0], g));
    let list = try_opt!(v.ch.close_positions_draw(RoundName::Loc, s.index.code.log_n, r));
    if !foldeq_columns_verify(v, key, s, &eq_gamma, &list, at, g, r, session) {
        return None;
    }
    Some((at, with_ids))
}

// ---- WF & LKP for WF (blocks/iop/{lkp,wf}.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LkpKeys {
    pub point: Vec<GoldilocksE>,
    pub weights: Form,
    pub masks: Vec<MaskTerm>,
    pub target: GoldilocksE,
}

#[derive(Clone, Copy)]
struct WfPaddingRun {
    part: usize,
    first: u64,
    length: u64,
    row: u64,
}

#[derive(Clone, Copy)]
struct LkpCube {
    mask: u64,
    value: u64,
}

fn lkp_cubes_step0(first: u64, length: u64, bits: u32) -> Vec<LkpCube> {
    let mut out: Vec<LkpCube> = Vec::new();
    let all = (1u64 << bits) - 1;
    let mut x = first;
    let mut left = length;
    while left > 0 {
        let mut b: u32 = 0;
        while b < 62 && (x & ((2u64 << b) - 1)) == 0 && (2u64 << b) <= left {
            b += 1;
        }
        let block_mask = (1u64 << b) - 1;
        out.push(LkpCube {
            mask: all & !block_mask,
            value: x,
        });
        let step = 1u64 << b;
        x += step;
        left -= step;
    }
    out
}

fn lkp_cube_weight(c: LkpCube, z: &[GoldilocksE]) -> GoldilocksE {
    let mut w = one_e();
    let mut t: usize = 0;
    while t < z.len() {
        if ((c.mask >> t) & 1) != 0 {
            let f = if ((c.value >> t) & 1) != 0 {
                z[t]
            } else {
                sub_e(one_e(), z[t])
            };
            w = mul_e(w, f);
        }
        t += 1;
    }
    w
}

fn lkp_cube_tensor(c: LkpCube, z: &[GoldilocksE], scalar: GoldilocksE) -> Option<Tensor> {
    let mut v = Tensor::one();
    v.scalar = scalar;
    let mut ok_flag = true;
    let mut t: usize = 0;
    while t < z.len() && ok_flag {
        let picked = ((c.mask >> t) & 1) != 0;
        let is_one = ((c.value >> t) & 1) != 0;
        let lo = if picked && is_one {
            zero_e()
        } else {
            sub_e(one_e(), z[t])
        };
        let hi = if picked && !is_one { zero_e() } else { z[t] };
        if !v.push(lo, hi) {
            ok_flag = false;
        }
        t += 1;
    }
    if ok_flag { Some(v) } else { None }
}

fn lkp_default_order(vars: u32) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut j = vars;
    while j > 0 {
        j -= 1;
        out.push(j);
    }
    out
}

fn lkp_order_beginning(first: &[u32], vars: u32) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < first.len() {
        out.push(first[i]);
        i += 1;
    }
    let mut j = vars;
    while j > 0 {
        j -= 1;
        let mut found = false;
        let mut fi: usize = 0;
        while fi < first.len() && !found {
            if first[fi] == j {
                found = true;
            }
            fi += 1;
        }
        if !found {
            out.push(j);
        }
    }
    out
}

fn lkp_by_variable(by_round: &[GoldilocksE], order: &[u32]) -> Vec<GoldilocksE> {
    let mut pt: Vec<GoldilocksE> = Vec::new();
    let mut z: usize = 0;
    while z < by_round.len() {
        pt.push(zero_e());
        z += 1;
    }
    let mut j: usize = 0;
    while j < order.len() {
        pt[order[j] as usize] = by_round[j];
        j += 1;
    }
    pt
}

fn lkp_on_block(v: &Tensor, mu: u32, block_first: u32, block_bits: u32) -> Option<Tensor> {
    let mut part = Tensor::one();
    part.scalar = v.scalar;
    let mut ok_flag = true;
    let mut t: u32 = 0;
    while t < v.vars && ok_flag {
        if t >= block_bits && t < mu {
            let fac = if ((block_first >> t) & 1) != 0 {
                v.hi(t)
            } else {
                v.lo(t)
            };
            part.scalar = mul_e(part.scalar, fac);
        } else if !part.push(v.lo(t), v.hi(t)) {
            ok_flag = false;
        }
        t += 1;
    }
    if ok_flag { Some(part) } else { None }
}

struct WfPlanesSpec {
    mine: Vec<WfBlock>,
    log_ell: u32,
    row_bits: u32,
    mu: u32,
    oracle: OracleId,
}

impl WfPlanesSpec {
    fn add_to_row(&self, row: &mut Row, v: &Tensor) -> bool {
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < self.mine.len() && ok_flag {
            let b = self.mine[i];
            match lkp_on_block(v, self.mu, b.first_plane, b.log_planes) {
                Some(mut part) => {
                    if !part.insert_choice(b.bits, self.log_ell - b.bits, b.first_place >> b.bits) {
                        ok_flag = false;
                    } else if !part.insert_choice(0, self.row_bits, b.row) {
                        ok_flag = false;
                    } else {
                        row.add(self.oracle, Part::Main, part);
                    }
                }
                None => ok_flag = false,
            }
            i += 1;
        }
        ok_flag
    }
}

fn psc_row_u_no_kept(out: &PscVerifyOutput, a0: GoldilocksE) -> Row {
    let mut row = Row::empty(RowKind::Plain);
    let mut i: usize = 0;
    while i < out.row_masks.len() {
        let m = out.row_masks[i];
        row.add_unit(m.slot.oracle, Part::Mask, m.slot.index as u64, m.coeff);
        i += 1;
    }
    row.target = sub_e(out.running, mul_e(out.eps, a0));
    row
}

fn lkp_take_fresh(
    st: &mut Statement,
    masks: OracleId,
    key_masks: OracleId,
    n: usize,
    use_key_masks: bool,
) -> Option<Vec<MaskSlot>> {
    if !use_key_masks {
        return st.oracles[masks as usize].ledger.take_n(n);
    }
    if n < 2 {
        return None;
    }
    let mut fresh = try_opt!(st.oracles[masks as usize].ledger.take_n(n - 2));
    let km = try_opt!(st.oracles[key_masks as usize].ledger.take_n(2));
    fresh.push(km[0]);
    fresh.push(km[1]);
    Some(fresh)
}

fn lkp_wf_one_level(
    v: &mut VerifierContext,
    claim: &mut PointClaim,
    vars_n: u32,
    order: &[u32],
    masks: OracleId,
    key_masks: OracleId,
    group: GroupId,
    last_of_keys: bool,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut sum_vars: Vec<Weight> = Vec::new();
    let mut ok_w = true;
    let mut j: usize = 0;
    while j < (vars_n as usize) {
        if ok_w {
            match Weight::equality(claim.point[order[j] as usize], 3) {
                Some(w) => sum_vars.push(w),
                None => ok_w = false,
            }
        }
        j += 1;
    }
    if !ok_w {
        return false;
    }
    let sum = SumClaim {
        vars: sum_vars,
        masks: claim.masks.clone(),
        target: claim.value,
    };
    let n_masks = match crate::iop::psc::psc_mask_count(&sum.vars, 2, 2) {
        Some(nm) => nm,
        None => return false,
    };
    let fresh = match lkp_take_fresh(&mut v.st, masks, key_masks, n_masks, last_of_keys) {
        Some(f) => f,
        None => return false,
    };
    let out = match psc_verify_planned(&mut v.ch, r, &sum, 2, 2, &fresh) {
        Some(o) => o,
        None => return false,
    };
    let a0 = mul_e(out.end_values[0], out.end_values[1]);
    let row = psc_row_u_no_kept(&out, a0);
    if !v.st.add_row(group, row) {
        return false;
    }
    let mut e0 = out.ends[0].clone();
    let mut e1 = out.ends[1].clone();
    e0.point = lkp_by_variable(&e0.point, order);
    e1.point = lkp_by_variable(&e1.point, order);
    match line_verify_planned(&mut v.ch, r, &e0, &e1) {
        Some(next_claim) => {
            *claim = next_claim;
            true
        }
        None => false,
    }
}

fn lkp_wf_level_chain(
    v: &mut VerifierContext,
    is_keys: bool,
    levels: u32,
    more: u32,
    last_order: &[u32],
    masks: OracleId,
    key_masks: OracleId,
    group: GroupId,
    claim: &mut PointClaim,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut ok_flag = true;
    let mut l: u32 = 0;
    while l < levels && ok_flag {
        let vars_n = more + l;
        let last_of_keys = is_keys && (l + 1 == levels);
        let order = if last_of_keys {
            lkp_order_beginning(last_order, vars_n)
        } else {
            lkp_default_order(vars_n)
        };
        if !lkp_wf_one_level(v, claim, vars_n, &order, masks, key_masks, group, last_of_keys, r) {
            ok_flag = false;
        }
        l += 1;
    }
    ok_flag
}

fn lkp_wf_one_tie_step(
    v: &mut VerifierContext,
    j: u32,
    a_factor: GoldilocksE,
    masks: OracleId,
    group: GroupId,
    on_root: &mut PointClaim,
    on_power: &mut PointClaim,
    on_plane: &mut Vec<PointClaim>,
    r: &mut SliceReader<'_>,
) -> bool {
    let sum = if j == 0 {
        SumClaim {
            vars: Vec::new(),
            masks: Vec::new(),
            target: zero_e(),
        }
    } else {
        SumClaim {
            vars: Vec::new(),
            masks: on_power.masks.clone(),
            target: on_power.value,
        }
    };
    let shown: usize = if j == 0 { 3 } else { 2 };
    let n_masks = match crate::iop::psc::psc_mask_count(&sum.vars, shown, 3) {
        Some(nm) => nm,
        None => return false,
    };
    let fresh = match v.st.oracles[masks as usize].ledger.take_n(n_masks) {
        Some(f) => f,
        None => return false,
    };
    let step = match psc_verify_planned(&mut v.ch, r, &sum, shown, 3, &fresh) {
        Some(st) => st,
        None => return false,
    };
    let a0 = if j == 0 {
        let p2 = mul_e(step.end_values[1], step.end_values[1]);
        sub_e(step.end_values[0], mul_e(a_factor, mul_e(p2, step.end_values[2])))
    } else {
        let p2 = mul_e(step.end_values[0], step.end_values[0]);
        mul_e(p2, step.end_values[1])
    };
    let row = psc_row_u_no_kept(&step, a0);
    if !v.st.add_row(group, row) {
        return false;
    }
    if j == 0 {
        *on_root = step.ends[0].clone();
        *on_power = step.ends[1].clone();
        on_plane.push(step.ends[2].clone());
    } else {
        *on_power = step.ends[0].clone();
        on_plane.push(step.ends[1].clone());
    }
    true
}

fn lkp_wf_one_part_step(
    v: &mut VerifierContext,
    masks: OracleId,
    group: GroupId,
    on_root: &mut PointClaim,
    on_roots: &mut Vec<PointClaim>,
    r: &mut SliceReader<'_>,
) -> bool {
    let sum = SumClaim {
        vars: Vec::new(),
        masks: on_root.masks.clone(),
        target: on_root.value,
    };
    let n_masks = match crate::iop::psc::psc_mask_count(&sum.vars, 2, 2) {
        Some(nm) => nm,
        None => return false,
    };
    let fresh = match v.st.oracles[masks as usize].ledger.take_n(n_masks) {
        Some(f) => f,
        None => return false,
    };
    let step = match psc_verify_planned(&mut v.ch, r, &sum, 2, 2, &fresh) {
        Some(st) => st,
        None => return false,
    };
    let a0 = mul_e(step.end_values[0], step.end_values[1]);
    let row = psc_row_u_no_kept(&step, a0);
    if !v.st.add_row(group, row) {
        return false;
    }
    on_roots.push(step.ends[0].clone());
    *on_root = step.ends[1].clone();
    true
}

fn lkp_wf_tie_and_parts(
    v: &mut VerifierContext,
    planes: u32,
    n_parts: usize,
    a_factor: GoldilocksE,
    masks: OracleId,
    group: GroupId,
    r: &mut SliceReader<'_>,
) -> Option<(Vec<PointClaim>, Vec<PointClaim>)> {
    let mut on_root = PointClaim {
        point: Vec::new(),
        masks: Vec::new(),
        value: zero_e(),
    };
    let mut on_power = PointClaim {
        point: Vec::new(),
        masks: Vec::new(),
        value: zero_e(),
    };
    let mut on_plane: Vec<PointClaim> = Vec::new();
    let mut ok_flag = true;
    let mut j: u32 = 0;
    while j + 1 < planes && ok_flag {
        if !lkp_wf_one_tie_step(
            v,
            j,
            a_factor,
            masks,
            group,
            &mut on_root,
            &mut on_power,
            &mut on_plane,
            r,
        ) {
            ok_flag = false;
        }
        j += 1;
    }
    if !ok_flag {
        return None;
    }
    on_plane.push(on_power);

    let mut on_roots: Vec<PointClaim> = Vec::new();
    let mut pi: usize = 0;
    while pi + 1 < n_parts && ok_flag {
        if !lkp_wf_one_part_step(v, masks, group, &mut on_root, &mut on_roots, r) {
            ok_flag = false;
        }
        pi += 1;
    }
    if !ok_flag {
        return None;
    }
    on_roots.push(on_root);
    Some((on_roots, on_plane))
}

fn lkp_wf_leaves(
    v: &mut VerifierContext,
    d: u32,
    mu: u32,
    alpha: GoldilocksE,
    on_table: &PointClaim,
    order: &[u32],
    planes_spec: &WfPlanesSpec,
    masks: OracleId,
    group: GroupId,
    r: &mut SliceReader<'_>,
) -> bool {
    let all = (mu + d) as usize;
    let mut lvars: Vec<Weight> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < all && ok_flag {
        let deg = if order[j] < mu { 2 } else { 3 };
        match Weight::equality(on_table.point[order[j] as usize], deg) {
            Some(w) => lvars.push(w),
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        return false;
    }
    let lsum = SumClaim {
        vars: lvars,
        masks: on_table.masks.clone(),
        target: on_table.value,
    };
    let ln = match crate::iop::psc::psc_mask_count(&lsum.vars, 0, 0) {
        Some(nm) => nm,
        None => return false,
    };
    let lfresh = match v.st.oracles[masks as usize].ledger.take_n(ln) {
        Some(f) => f,
        None => return false,
    };
    let leaves = match psc_verify_planned(&mut v.ch, r, &lsum, 0, 0, &lfresh) {
        Some(o) => o,
        None => return false,
    };
    let lpt = lkp_by_variable(&leaves.point, order);
    let mut tbl_val = zero_e();
    let mut two_to = one_e();
    let mut tj: u32 = 0;
    while tj < d {
        tbl_val = add_e(tbl_val, mul_e(two_to, lpt[(mu + tj) as usize]));
        two_to = add_e(two_to, two_to);
        tj += 1;
    }
    let a1 = sub_e(sub_e(alpha, one_e()), tbl_val);
    let mut lrow = psc_row_u_no_kept(&leaves, one_e());
    let lten = match Tensor::eq_vec(&lpt, mul_e(leaves.eps, a1)) {
        Some(t) => t,
        None => return false,
    };
    planes_spec.add_to_row(&mut lrow, &lten) && v.st.add_row(group, lrow)
}

fn lkp_wf_bits(
    v: &mut VerifierContext,
    all: usize,
    order: &[u32],
    planes_spec: &WfPlanesSpec,
    masks: OracleId,
    group: GroupId,
    r: &mut SliceReader<'_>,
) -> bool {
    let zpt = match v.ch.close_algebraic_draw_n(RoundName::Zero, all, r) {
        Some(p) => p,
        None => return false,
    };
    let mut bvars: Vec<Weight> = Vec::new();
    let mut ok_flag = true;
    let mut bj: usize = 0;
    while bj < all && ok_flag {
        match Weight::equality(zpt[order[bj] as usize], 3) {
            Some(w) => bvars.push(w),
            None => ok_flag = false,
        }
        bj += 1;
    }
    if !ok_flag {
        return false;
    }
    let bsum = SumClaim {
        vars: bvars,
        masks: Vec::new(),
        target: zero_e(),
    };
    let bn = match crate::iop::psc::psc_mask_count(&bsum.vars, 1, 2) {
        Some(nm) => nm,
        None => return false,
    };
    let bfresh = match v.st.oracles[masks as usize].ledger.take_n(bn) {
        Some(f) => f,
        None => return false,
    };
    let bits = match psc_verify_planned(&mut v.ch, r, &bsum, 1, 2, &bfresh) {
        Some(o) => o,
        None => return false,
    };
    let ev0 = bits.end_values[0];
    let brow = psc_row_u_no_kept(&bits, sub_e(mul_e(ev0, ev0), ev0));
    if !v.st.add_row(group, brow) {
        return false;
    }
    let mut end0 = bits.ends[0].clone();
    end0.point = lkp_by_variable(&end0.point, order);
    let mut prow = Row::empty(RowKind::Plain);
    let pten = match Tensor::eq_vec(&end0.point, one_e()) {
        Some(t) => t,
        None => return false,
    };
    if !planes_spec.add_to_row(&mut prow, &pten) {
        return false;
    }
    let mut pmi: usize = 0;
    while pmi < end0.masks.len() {
        let m = end0.masks[pmi];
        prow.add_unit(m.slot.oracle, Part::Mask, m.slot.index as u64, m.coeff);
        pmi += 1;
    }
    prow.target = end0.value;
    v.st.add_row(group, prow)
}

fn lkp_wf_leaves_and_bits(
    v: &mut VerifierContext,
    d: u32,
    mu: u32,
    all_keys: u64,
    padding_count: u64,
    alpha: GoldilocksE,
    on_table: &PointClaim,
    planes_spec: &WfPlanesSpec,
    masks: OracleId,
    group: GroupId,
    r: &mut SliceReader<'_>,
) -> bool {
    let all = mu + d;
    let order = lkp_default_order(all);
    if !lkp_wf_leaves(v, d, mu, alpha, on_table, &order, planes_spec, masks, group, r) {
        return false;
    }
    if !lkp_wf_bits(v, all as usize, &order, planes_spec, masks, group, r) {
        return false;
    }
    let mut srow = Row::empty(RowKind::Plain);
    let mut sv = Tensor::one();
    let mut two_pow = add_e(one_e(), one_e());
    let mut ok_flag = true;
    let mut st_t: u32 = 0;
    while st_t < mu && ok_flag {
        if !sv.push(one_e(), two_pow) {
            ok_flag = false;
        }
        two_pow = mul_e(two_pow, two_pow);
        st_t += 1;
    }
    let mut sd_t: u32 = 0;
    while sd_t < d && ok_flag {
        if !sv.push(one_e(), one_e()) {
            ok_flag = false;
        }
        sd_t += 1;
    }
    if !ok_flag || !planes_spec.add_to_row(&mut srow, &sv) {
        return false;
    }
    srow.target = of_f(all_keys - padding_count);
    v.st.add_row(group, srow)
}

fn lkp_verify_wf(
    v: &mut VerifierContext,
    l: &WfLookup,
    m: WfMatrix,
    planes_spec: &WfPlanesSpec,
    masks: OracleId,
    key_masks: OracleId,
    group: GroupId,
    r: &mut SliceReader<'_>,
) -> Option<Vec<LkpKeys>> {
    let planes = l.planes();
    let w = 1usize << l.mu;
    let mut part_bits: Vec<u32> = Vec::new();
    let mut padding_runs: Vec<WfPaddingRun> = Vec::new();
    let mut all_keys: u64 = 0;
    let mut p_idx: usize = 0;
    while p_idx < l.parts.len() {
        let lp = l.parts[p_idx].log_places;
        let v_bits = lp + m.k_col;
        part_bits.push(v_bits);
        all_keys += 1u64 << v_bits;
        let mut upto: u64 = 0;
        let n_runs = l.parts[p_idx].runs.len();
        let mut ri: usize = 0;
        while ri < n_runs {
            let run = l.parts[p_idx].runs[ri];
            if upto < run.first_place {
                padding_runs.push(WfPaddingRun {
                    part: p_idx,
                    first: upto << m.k_col,
                    length: (run.first_place - upto) << m.k_col,
                    row: l.padding_key.0,
                });
            }
            upto = run.first_place + run.places;
            ri += 1;
        }
        let end = 1u64 << lp;
        if upto < end {
            padding_runs.push(WfPaddingRun {
                part: p_idx,
                first: upto << m.k_col,
                length: (end - upto) << m.k_col,
                row: l.padding_key.0,
            });
        }
        p_idx += 1;
    }

    let alpha = try_opt!(v.ch.close_algebraic_draw_one(RoundName::Lkp, r));
    let mut a_factor = one_e();
    let mut padding_count: u64 = 0;
    let mut pri: usize = 0;
    while pri < padding_runs.len() {
        let pr = padding_runs[pri];
        let base = sub_e(alpha, of_f(pr.row));
        a_factor = mul_e(a_factor, pow_e(base, pr.length));
        padding_count += pr.length;
        pri += 1;
    }

    let (mut on_roots, on_plane) = try_opt!(lkp_wf_tie_and_parts(
        v,
        planes,
        part_bits.len(),
        a_factor,
        masks,
        group,
        r,
    ));

    // Step 2: JOIN planes
    let join_pt = try_opt!(v.ch.close_algebraic_draw_n(RoundName::Join, l.mu as usize, r));
    let mut on_table = PointClaim {
        point: join_pt,
        masks: Vec::new(),
        value: zero_e(),
    };
    let mut pj: usize = 0;
    while pj < w {
        let mut wt = one_e();
        let mut t: u32 = 0;
        while t < l.mu {
            let f = if ((pj >> t) & 1) != 0 {
                on_table.point[t as usize]
            } else {
                sub_e(one_e(), on_table.point[t as usize])
            };
            wt = mul_e(wt, f);
            t += 1;
        }
        if pj >= (planes as usize) {
            on_table.value = add_e(on_table.value, wt);
        } else {
            let mut mi: usize = 0;
            while mi < on_plane[pj].masks.len() {
                on_table.masks.push(MaskTerm {
                    slot: on_plane[pj].masks[mi].slot,
                    coeff: mul_e(wt, on_plane[pj].masks[mi].coeff),
                });
                mi += 1;
            }
            on_table.value = add_e(on_table.value, mul_e(wt, on_plane[pj].value));
        }
        pj += 1;
    }

    // Steps 3 & 4: key trees & table tree
    let mut ok_flag = true;
    let mut kp: usize = 0;
    while kp < part_bits.len() && ok_flag {
        if !lkp_wf_level_chain(
            v,
            true,
            part_bits[kp],
            0,
            &l.first_bound,
            masks,
            key_masks,
            group,
            &mut on_roots[kp],
            r,
        ) {
            ok_flag = false;
        }
        kp += 1;
    }
    if !ok_flag
        || !lkp_wf_level_chain(v, false, l.d, l.mu, &[], masks, key_masks, group, &mut on_table, r)
    {
        return None;
    }

    // Steps 5, 6, 7
    if !lkp_wf_leaves_and_bits(
        v,
        l.d,
        l.mu,
        all_keys,
        padding_count,
        alpha,
        &on_table,
        planes_spec,
        masks,
        group,
        r,
    ) {
        return None;
    }

    // Build LkpKeys per part
    let mut keys_out: Vec<LkpKeys> = Vec::new();
    let mut part: usize = 0;
    while part < on_roots.len() && ok_flag {
        let on_leaves = &on_roots[part];
        let pt = on_leaves.point.clone();
        let mut kmasks: Vec<MaskTerm> = Vec::new();
        let mut mi: usize = 0;
        while mi < on_leaves.masks.len() {
            kmasks.push(MaskTerm {
                slot: on_leaves.masks[mi].slot,
                coeff: neg_e(on_leaves.masks[mi].coeff),
            });
            mi += 1;
        }
        let mut target = sub_e(alpha, on_leaves.value);
        let mut weights = Form::empty();
        match Tensor::eq_vec(&pt, one_e()) {
            Some(eqt) => weights.add_tensor(eqt),
            None => ok_flag = false,
        }
        let mut pr_i: usize = 0;
        while pr_i < padding_runs.len() && ok_flag {
            if padding_runs[pr_i].part == part {
                let pr = padding_runs[pr_i];
                let cubes = lkp_cubes_step0(pr.first, pr.length, pt.len() as u32);
                let mut ci: usize = 0;
                while ci < cubes.len() && ok_flag {
                    let wt = lkp_cube_weight(cubes[ci], &pt);
                    target = sub_e(target, mul_e(wt, of_f(pr.row)));
                    match lkp_cube_tensor(cubes[ci], &pt, neg_e(one_e())) {
                        Some(ct) => weights.add_tensor(ct),
                        None => ok_flag = false,
                    }
                    ci += 1;
                }
            }
            pr_i += 1;
        }
        if ok_flag {
            keys_out.push(LkpKeys {
                point: pt,
                weights,
                masks: kmasks,
                target,
            });
        }
        part += 1;
    }
    if ok_flag && v.ch.is_ok() {
        Some(keys_out)
    } else {
        None
    }
}

// ---- TensorRow, wf_pending_row, wf_verify, BATT, LIN, LINK ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct TensorRow {
    pub g: Vec<Tensor>,
    pub psi: Vec<GoldilocksE>,
    pub masks: Vec<MaskTerm>,
    pub target: GoldilocksE,
}

/// Append aligned dense/single-row `Tensor`s for `values[first..first+count]` scaled by `scale`
/// on matrix rows `first_row..first_row+count` (matches `wf_weights_on_rows` / `member_weights_on_rows`).
pub fn weights_on_rows_scaled(
    k_row: u32,
    first_row: u64,
    values: &[GoldilocksE],
    first: usize,
    count: u64,
    scale: GoldilocksE,
    out_g: &mut Vec<Tensor>,
) -> bool {
    let mut ok_flag = true;
    let mut at = first_row;
    let end = first_row + count;
    while at < end && ok_flag {
        let mut d: u32 = 0;
        while d < k_row && (at & ((2u64 << d) - 1)) == 0 && at + (2u64 << d) <= end {
            d += 1;
        }
        let mut t = Tensor::one();
        let off = first + ((at - first_row) as usize);
        if d == 0 {
            t.scalar = mul_e(values[off], scale);
            if !t.insert_choice(0, k_row, at) {
                ok_flag = false;
            }
        } else {
            t.scalar = scale;
            let len = 1usize << d;
            let mut slice_vals: Vec<GoldilocksE> = Vec::new();
            let mut si: usize = 0;
            while si < len {
                slice_vals.push(values[off + si]);
                si += 1;
            }
            if !t.push_dense(d, slice_vals) || !t.insert_choice(d, k_row - d, at >> d) {
                ok_flag = false;
            }
        }
        if ok_flag {
            out_g.push(t);
            at += 1u64 << d;
        }
    }
    ok_flag
}

fn wf_pending_row(m: WfMatrix, l: &WfLookup, p: &WfPart, claim: &LkpKeys) -> Option<TensorRow> {
    if claim.point.len() != ((m.k_col + p.log_places) as usize) {
        return None;
    }
    let e_place = try_opt!(eq_table(&claim.point[m.k_col as usize..]));
    let mut g: Vec<Tensor> = Vec::new();
    let mut covered = zero_e();
    let k_row = m.k_row();
    let mut ok_flag = true;
    let mut ri: usize = 0;
    while ri < p.runs.len() && ok_flag {
        let run = p.runs[ri];
        let mut i: u64 = 0;
        while i < run.places {
            covered = add_e(covered, e_place[(run.first_place + i) as usize]);
            i += 1;
        }
        let mut q: usize = 0;
        while q < l.digit_weight.len() && ok_flag {
            let scale = of_f(l.digit_weight[q].0);
            if !weights_on_rows_scaled(
                k_row,
                run.first_row + (q as u64) * run.stride,
                &e_place,
                run.first_place as usize,
                run.places,
                scale,
                &mut g,
            ) {
                ok_flag = false;
            }
            q += 1;
        }
        ri += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut handed = zero_e();
    let mut ti: usize = 0;
    while ti < claim.weights.tensors.len() {
        let t = &claim.weights.tensors[ti];
        let mut s = t.scalar;
        let mut vi: u32 = 0;
        while vi < t.vars {
            s = mul_e(s, add_e(t.lo(vi), t.hi(vi)));
            vi += 1;
        }
        handed = add_e(handed, s);
        ti += 1;
    }
    let mut ei: usize = 0;
    while ei < claim.weights.entries.len() {
        handed = add_e(handed, claim.weights.entries[ei].coeff);
        ei += 1;
    }
    if !(handed == covered) {
        return None;
    }
    let mut psi: Vec<GoldilocksE> = Vec::new();
    let mut ci: usize = 0;
    while ci < (m.k_col as usize) {
        psi.push(claim.point[ci]);
        ci += 1;
    }
    let target = sub_e(claim.target, scale_e(l.offset.0, covered));
    Some(TensorRow {
        g,
        psi,
        masks: claim.masks.clone(),
        target,
    })
}

pub fn wf_verify(
    v: &mut VerifierContext,
    x: &WfPublic,
    lin: &LinShape,
    index_masks: OracleId,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<Vec<TensorRow>> {
    let m = WfMatrix {
        k_col: lin.k_col(),
        rows: lin.matrix_rows,
    };
    let notices = wf_message(x);
    let ids = try_opt!(send_verify(v, &notices, AnswersRound::Own, r));
    if ids[0] != x.message_id {
        v.ch.refuse(r);
        return None;
    }
    let mut first_mask = FoldMask::none();
    if x.choice.masks_ride {
        first_mask.id = ids[1];
    }
    let s = x.message.shape;
    let grp = try_opt!(v.st.new_group(s.code, s.mask_code));
    if !v.st.join(grp, ids[0], false) {
        v.ch.refuse(r);
        return None;
    }
    let ell = v.st.codes.base[s.code as usize].ell;
    let log_ell = v.st.codes.base[s.code as usize].log_ell();
    let row_bits = crate::field::ceil_log2(s.main_rows as u64);
    let all_blocks = wf_layout(x, ell);
    let pending = match wf_verify_all_lookups(
        v,
        x,
        m,
        &all_blocks,
        log_ell,
        row_bits,
        ids[0],
        index_masks,
        grp,
        r,
    ) {
        Some(p) => p,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    if !iopp_verify(v, grp, &x.stages, x.choice, first_mask, r, session) {
        return None;
    }
    Some(pending)
}

fn wf_verify_one_lookup(
    v: &mut VerifierContext,
    lk: &WfLookup,
    li: usize,
    m: WfMatrix,
    all_blocks: &[WfBlock],
    log_ell: u32,
    row_bits: u32,
    msg_id: OracleId,
    index_masks: OracleId,
    grp: GroupId,
    pending: &mut Vec<TensorRow>,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut mine: Vec<WfBlock> = Vec::new();
    let mut bi: usize = 0;
    while bi < all_blocks.len() {
        if all_blocks[bi].lookup == li {
            mine.push(all_blocks[bi]);
        }
        bi += 1;
    }
    let pspec = WfPlanesSpec {
        mine,
        log_ell,
        row_bits,
        mu: lk.mu,
        oracle: msg_id,
    };
    let lkeys = match lkp_verify_wf(v, lk, m, &pspec, msg_id, index_masks, grp, r) {
        Some(k) => k,
        None => return false,
    };
    let n_parts = lk.parts.len();
    let mut ok_flag = true;
    let mut part: usize = 0;
    while part < n_parts {
        if ok_flag {
            match wf_pending_row(m, lk, &lk.parts[part], &lkeys[part]) {
                Some(pr) => pending.push(pr),
                None => ok_flag = false,
            }
        }
        part += 1;
    }
    ok_flag
}

fn wf_verify_all_lookups(
    v: &mut VerifierContext,
    x: &WfPublic,
    m: WfMatrix,
    all_blocks: &[WfBlock],
    log_ell: u32,
    row_bits: u32,
    msg_id: OracleId,
    index_masks: OracleId,
    grp: GroupId,
    r: &mut SliceReader<'_>,
) -> Option<Vec<TensorRow>> {
    let mut pending: Vec<TensorRow> = Vec::new();
    let n_lk = x.lookups.len();
    let mut ok_flag = true;
    let mut li: usize = 0;
    while li < n_lk && ok_flag {
        if !wf_verify_one_lookup(
            v,
            &x.lookups[li],
            li,
            m,
            all_blocks,
            log_ell,
            row_bits,
            msg_id,
            index_masks,
            grp,
            &mut pending,
            r,
        ) {
            ok_flag = false;
        }
        li += 1;
    }
    if ok_flag { Some(pending) } else { None }
}

// ---- BATT & member_first_verify (blocks/iop/{batt,member}.h) ----

pub fn batt_verify(
    ch: &mut PlannedChannel,
    rows: &[TensorRow],
    ledger: &mut crate::iop::psc::MaskLedger,
    r: &mut SliceReader<'_>,
) -> Option<TensorRow> {
    if rows.len() == 0 || rows[0].psi.len() == 0 {
        ch.refuse(r);
        return None;
    }
    let k_col = rows[0].psi.len();
    let x = try_opt!(ch.close_algebraic_draw_one(RoundName::BatSigma, r));
    let mut chi: Vec<GoldilocksE> = Vec::new();
    let mut target = zero_e();
    let mut masks: Vec<MaskTerm> = Vec::new();
    let mut power = one_e();
    let mut i: usize = 0;
    while i < rows.len() {
        chi.push(power);
        target = add_e(target, mul_e(power, rows[i].target));
        let mut mi: usize = 0;
        while mi < rows[i].masks.len() {
            masks.push(MaskTerm {
                slot: rows[i].masks[mi].slot,
                coeff: mul_e(power, rows[i].masks[mi].coeff),
            });
            mi += 1;
        }
        power = mul_e(power, x);
        i += 1;
    }
    let mut vars: Vec<Weight> = Vec::new();
    let mut ok_flag = true;
    let mut vi: usize = 0;
    while vi < k_col && ok_flag {
        match Weight::plain(3) {
            Some(w) => vars.push(w),
            None => ok_flag = false,
        }
        vi += 1;
    }
    if !ok_flag {
        ch.refuse(r);
        return None;
    }
    let claim = SumClaim {
        vars,
        masks,
        target,
    };
    let n_fresh = 1 + 2 * k_col;
    let fresh = try_opt!(ledger.take_n(n_fresh));
    let out = try_opt!(psc_verify_planned(ch, r, &claim, 0, 0, &fresh));
    let mut g_out: Vec<Tensor> = Vec::new();
    let mut j: usize = 0;
    while j < rows.len() && ok_flag {
        match eq_eval(&rows[j].psi, &out.point) {
            Some(eqv) => {
                let coeff = mul_e(out.eps, mul_e(chi[j], eqv));
                let mut ti: usize = 0;
                while ti < rows[j].g.len() {
                    let mut t = rows[j].g[ti].clone();
                    t.scalar = mul_e(t.scalar, coeff);
                    g_out.push(t);
                    ti += 1;
                }
            }
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag || !ch.is_ok() {
        return None;
    }
    Some(TensorRow {
        g: g_out,
        psi: out.point,
        masks: out.row_masks,
        target: out.running,
    })
}

// ---- LIN (blocks/iop/lin.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinFirst {
    pub w: OracleId,
    pub split: OracleId,
    pub own: GroupId,
    pub mask: FoldMask,
    pub claim: TensorRow,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinShared {
    pub psi: Vec<GoldilocksE>,
    pub zeta: Vec<GoldilocksE>,
    pub u: FoldedRow,
    pub omega: OracleId,
    pub split: OracleId,
    pub group_u: GroupId,
    pub group_omega: GroupId,
    pub mask: FoldMask,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinSecond {
    pub omega: OracleId,
    pub around_omega: GroupId,
}

fn lin_eval_row(
    s: &LinShape,
    claim: &TensorRow,
    w: OracleId,
    w_lay: VectorLay,
) -> Option<Row> {
    let mut row = Row::empty(RowKind::Plain);
    let eq_t = try_opt!(Tensor::eq_vec(&claim.psi, one_e()));
    row.add(w, Part::Main, try_opt!(vector_lay_on_table(&w_lay, eq_t)));
    let mut i: usize = 0;
    while i < claim.masks.len() {
        let m = claim.masks[i];
        row.add_unit(m.slot.oracle, Part::Mask, m.slot.index as u64, m.coeff);
        i += 1;
    }
    row.target = claim.target;
    let _ = s;
    Some(row)
}

fn lin_fold_row(
    s: &LinShape,
    psi: &[GoldilocksE],
    zeta: &[GoldilocksE],
    u: FoldedRow,
    omega: OracleId,
    omega_lay: VectorLay,
) -> Option<Row> {
    let mut row = Row::empty(RowKind::Plain);
    let z_t = try_opt!(Tensor::eq_vec(zeta, one_e()));
    let mut cut: Vec<Tensor> = Vec::new();
    if !tensor_below(&z_t, 0, s.k_row(), s.matrix_rows, &mut cut) {
        return None;
    }
    let mut ok_flag = true;
    let mut ci: usize = 0;
    while ci < cut.len() && ok_flag {
        match vector_lay_on_table(&omega_lay, cut[ci].clone()) {
            Some(t) => row.add(omega, Part::Main, t),
            None => ok_flag = false,
        }
        ci += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut on_u = Tensor::one();
    on_u.scalar = neg_e(one_e());
    let mut t: u32 = 0;
    while t < s.k_lo && ok_flag {
        if !on_u.push(sub_e(one_e(), psi[t as usize]), psi[t as usize]) {
            ok_flag = false;
        }
        t += 1;
    }
    let mut t2: u32 = 0;
    while t2 < s.k_row() && ok_flag {
        if !on_u.push(sub_e(one_e(), zeta[t2 as usize]), zeta[t2 as usize]) {
            ok_flag = false;
        }
        t2 += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut ucut: Vec<Tensor> = Vec::new();
    if !tensor_below(&on_u, s.k_lo, s.k_row(), s.matrix_rows, &mut ucut) {
        return None;
    }
    let mut ui: usize = 0;
    while ui < ucut.len() && ok_flag {
        match vector_lay_on_table(&u.lay, ucut[ui].clone()) {
            Some(ut) => row.add(u.oracle, Part::Main, ut),
            None => ok_flag = false,
        }
        ui += 1;
    }
    if ok_flag { Some(row) } else { None }
}

fn lin_dot_row(
    s: &LinShape,
    weights: &[Tensor],
    psi: &[GoldilocksE],
    omega: OracleId,
    omega_lay: VectorLay,
    w: OracleId,
    w_lay: VectorLay,
) -> Option<Row> {
    let mut row = Row::empty(RowKind::Plain);
    let mut cut: Vec<Tensor> = Vec::new();
    let mut ok_flag = true;
    let mut wi: usize = 0;
    while wi < weights.len() && ok_flag {
        if !tensor_below(&weights[wi], 0, s.k_row(), s.matrix_rows, &mut cut) {
            ok_flag = false;
        }
        wi += 1;
    }
    let mut ci: usize = 0;
    while ci < cut.len() && ok_flag {
        match vector_lay_on_table(&omega_lay, cut[ci].clone()) {
            Some(t) => row.add(omega, Part::Main, t),
            None => ok_flag = false,
        }
        ci += 1;
    }
    if !ok_flag {
        return None;
    }
    let eq_w = try_opt!(Tensor::eq_vec(psi, neg_e(one_e())));
    row.add(w, Part::Main, try_opt!(vector_lay_on_table(&w_lay, eq_w)));
    Some(row)
}

fn unique_sorted_mask_oracles(masks: &[MaskTerm]) -> Vec<OracleId> {
    let mut out: Vec<OracleId> = Vec::new();
    let mut i: usize = 0;
    while i < masks.len() {
        let o = masks[i].slot.oracle;
        let mut pos: usize = 0;
        while pos < out.len() && out[pos] < o {
            pos += 1;
        }
        if !(pos < out.len() && out[pos] == o) {
            let mut next: Vec<OracleId> = Vec::new();
            let mut j: usize = 0;
            while j < pos {
                next.push(out[j]);
                j += 1;
            }
            next.push(o);
            while j < out.len() {
                next.push(out[j]);
                j += 1;
            }
            out = next;
        }
        i += 1;
    }
    out
}

pub fn lin_first_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    claim: TensorRow,
    r: &mut SliceReader<'_>,
) -> Option<LinFirst> {
    let notices = lin_message_w(s);
    let ids = try_opt!(send_verify(v, &notices, AnswersRound::Own, r));
    let w_id = ids[0];
    let own = try_opt!(v.st.new_group(s.w.code, s.own_mask_code));
    let inputs = unique_sorted_mask_oracles(&claim.masks);
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < inputs.len() && ok_flag {
        if !v.st.join(own, inputs[i], false) {
            ok_flag = false;
        }
        i += 1;
    }
    if !ok_flag || !v.st.join(own, w_id, false) {
        v.ch.refuse(r);
        return None;
    }
    let mut split_id = NONE_ID;
    if s.own_split_needed() {
        split_id = ids[1];
        if !v.st.join(own, split_id, false) {
            v.ch.refuse(r);
            return None;
        }
    }
    let mut mask = FoldMask::none();
    if s.masks_ahead {
        mask.id = ids[ids.len() - 1];
    }
    let w_lay = try_opt!(vector_lay_of(&v.st.codes, &s.w, s.w_rows_high));
    let erow = try_opt!(lin_eval_row(s, &claim, w_id, w_lay));
    if !v.st.add_row(own, erow) {
        v.ch.refuse(r);
        return None;
    }
    Some(LinFirst {
        w: w_id,
        split: split_id,
        own,
        mask,
        claim,
    })
}

pub fn member_first_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    index_masks: OracleId,
    pending: &[TensorRow],
    r: &mut SliceReader<'_>,
) -> Option<LinFirst> {
    if pending.len() == 0 {
        v.ch.refuse(r);
        return None;
    }
    let one = if pending.len() > 1 {
        let mut ledger = v.st.oracles[index_masks as usize].ledger;
        let res = batt_verify(&mut v.ch, pending, &mut ledger, r);
        v.st.oracles[index_masks as usize].ledger = ledger;
        try_opt!(res)
    } else {
        pending[0].clone()
    };
    lin_first_verify(v, s, one, r)
}

pub fn lin_shared_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    key: &IndexKey,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<LinShared> {
    let psi = try_opt!(v.ch.close_algebraic_draw_n(RoundName::LinPoint, s.k_col() as usize, r));
    let group_u = try_opt!(v.st.new_group(s.fold.u.code, s.shared_mask_code));
    let group_omega = if s.shared_split_needed() {
        try_opt!(v.st.new_group(s.omega.code, s.shared_mask_code))
    } else {
        group_u
    };
    let all_u = lin_message_u(s);
    let mut with_u: Vec<OracleNotice> = Vec::new();
    let mut ui: usize = 1;
    while ui < all_u.len() {
        with_u.push(all_u[ui]);
        ui += 1;
    }
    let (u, with_ids) = try_opt!(foldeq_verify(
        v,
        key,
        &s.fold,
        &psi[s.k_lo as usize..],
        group_u,
        &with_u,
        r,
        session,
    ));
    let mut mask = FoldMask::none();
    if s.masks_ahead {
        mask.id = with_ids[0];
    }
    let om_notices = lin_message_omega(s);
    let om_ids = try_opt!(send_verify(v, &om_notices, AnswersRound::Own, r));
    let omega = om_ids[0];
    if !v.st.join(group_omega, omega, false) {
        v.ch.refuse(r);
        return None;
    }
    let mut split_id = NONE_ID;
    if s.shared_split_needed() {
        split_id = om_ids[1];
        if !v.st.join(group_omega, split_id, false) || !v.st.join(group_u, split_id, false) {
            v.ch.refuse(r);
            return None;
        }
    }
    let zeta = try_opt!(v.ch.close_algebraic_draw_n(RoundName::LinZeta, s.k_row() as usize, r));
    let om_lay = try_opt!(vector_lay_of(&v.st.codes, &s.omega, s.omega_rows_high));
    let frow = try_opt!(lin_fold_row(s, &psi, &zeta, u, omega, om_lay));
    let added = if s.shared_split_needed() {
        split_verify(v, &frow, group_omega, group_u, split_id, r)
    } else {
        v.st.add_row(group_u, frow)
    };
    if !added || !v.ch.is_ok() {
        v.ch.refuse(r);
        return None;
    }
    Some(LinShared {
        psi,
        zeta,
        u,
        omega,
        split: split_id,
        group_u,
        group_omega,
        mask,
    })
}

pub fn lin_shared_tests_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    shared: &LinShared,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    if !iopp_verify(v, shared.group_u, &s.test_u, s.choice, shared.mask, r, session) {
        return false;
    }
    if s.shared_split_needed() {
        iopp_verify(v, shared.group_omega, &s.test_omega, s.choice, FoldMask::none(), r, session)
    } else {
        true
    }
}

pub fn lin_second_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    first: &LinFirst,
    shared_v: &VerifierContext,
    shared: &LinShared,
    r: &mut SliceReader<'_>,
) -> Option<LinSecond> {
    let from_tree_idx = shared_v.book.places[shared.omega as usize].tree_idx;
    if shared_v.book.trees[from_tree_idx as usize].parts.len() != 1 {
        v.ch.refuse(r);
        return None;
    }
    let mut om_notice: Vec<OracleNotice> = Vec::new();
    om_notice.push(OracleNotice {
        shape: shared_v.st.oracles[shared.omega as usize].shape,
        leaf_class: s.omega_leaf_class,
    });
    let (mine_t, ids) = try_opt!(v.book.enter(&mut v.st, &om_notice));
    if !v.book.adopt(mine_t, &shared_v.book.trees[from_tree_idx as usize]) {
        v.ch.refuse(r);
        return None;
    }
    if !v.st.sampled_elsewhere(ids[0], &shared_v.st, shared.omega) {
        v.ch.refuse(r);
        return None;
    }
    let omega = ids[0];
    let around_omega = if s.own_split_needed() {
        try_opt!(v.st.new_group(s.omega.code, s.own_mask_code))
    } else {
        first.own
    };
    if !v.st.join(around_omega, omega, false) {
        v.ch.refuse(r);
        return None;
    }
    if s.own_split_needed() && !v.st.join(around_omega, first.split, false) {
        v.ch.refuse(r);
        return None;
    }
    let om_lay = try_opt!(vector_lay_of(&v.st.codes, &s.omega, s.omega_rows_high));
    let w_lay = try_opt!(vector_lay_of(&v.st.codes, &s.w, s.w_rows_high));
    let drow = try_opt!(lin_dot_row(s, &first.claim.g, &shared.psi, omega, om_lay, first.w, w_lay));
    if s.own_split_needed() {
        if !split_verify(v, &drow, around_omega, first.own, first.split, r) {
            v.ch.refuse(r);
            return None;
        }
    } else if !v.st.add_row(first.own, drow) {
        v.ch.refuse(r);
        return None;
    }
    if !v.ch.is_ok() {
        v.ch.refuse(r);
        return None;
    }
    Some(LinSecond { omega, around_omega })
}

pub fn lin_second_tests_verify(
    v: &mut VerifierContext,
    s: &LinShape,
    first: &LinFirst,
    second: LinSecond,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    if !iopp_verify(v, first.own, &s.test_own, s.choice, first.mask, r, session) {
        return false;
    }
    if s.own_split_needed() {
        iopp_verify(v, second.around_omega, &s.test_own_omega, s.choice, FoldMask::none(), r, session)
    } else {
        true
    }
}

// ---- LINK (blocks/iop/link.h) ----

fn link_equality_row(
    s: &LinkShape,
    phi: &[GoldilocksE],
    first: FoldedRow,
    further: FoldedRow,
) -> Option<Row> {
    let eb = s.table.code.log_ell();
    let cut = s.table.plain();
    let mut row = Row::empty(RowKind::Plain);
    let mut ok_flag = true;
    let mut side: u32 = 0;
    while side < 2 && ok_flag {
        let at = if side == 0 { first } else { further };
        let sc = if side == 0 { one_e() } else { neg_e(one_e()) };
        match Tensor::eq_vec(phi, sc) {
            Some(eqt) => {
                let mut pieces: Vec<Tensor> = Vec::new();
                if !tensor_below(&eqt, 0, eb, cut, &mut pieces) {
                    ok_flag = false;
                } else {
                    let mut pi: usize = 0;
                    while pi < pieces.len() && ok_flag {
                        match vector_lay_on_table(&at.lay, pieces[pi].clone()) {
                            Some(lt) => row.add(at.oracle, Part::Main, lt),
                            None => ok_flag = false,
                        }
                        pi += 1;
                    }
                }
            }
            None => ok_flag = false,
        }
        side += 1;
    }
    if ok_flag { Some(row) } else { None }
}

fn link_verify_columns_and_phi(
    v: &mut VerifierContext,
    s: &LinkShape,
    first_key: &IndexKey,
    further_key: &IndexKey,
    side_first: &FoldeqShape,
    side_further: &FoldeqShape,
    eq_gamma: &[GoldilocksE],
    first_at: FoldedRow,
    further_at: FoldedRow,
    grp: GroupId,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    let drawn = match v.ch.close_positions_draw(RoundName::Link, s.table.code.log_n, r) {
        Some(pl) => pl,
        None => return false,
    };
    if (drawn.draws.len() as u64) != s.columns_first + s.columns_further {
        v.ch.refuse(r);
        return false;
    }
    let list_first = match drawn.part(0, s.columns_first as usize) {
        Some(pl) => pl,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let list_further = match drawn.part(s.columns_first as usize, s.columns_further as usize) {
        Some(pl) => pl,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    if !foldeq_columns_verify(v, first_key, side_first, eq_gamma, &list_first, first_at, grp, r, session)
        || !foldeq_columns_verify(v, further_key, side_further, eq_gamma, &list_further, further_at, grp, r, session)
    {
        return false;
    }
    let phi = match v.ch.close_algebraic_draw_n(RoundName::LinkPhi, s.table.code.log_ell() as usize, r) {
        Some(p) => p,
        None => return false,
    };
    let eq_row = match link_equality_row(s, &phi, first_at, further_at) {
        Some(er) => er,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    v.st.add_row(grp, eq_row)
}

fn link_verify_steps(
    v: &mut VerifierContext,
    s: &LinkShape,
    first_key: &IndexKey,
    further_key: &IndexKey,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> Option<(GroupId, FoldMask)> {
    let gamma = try_opt!(v.ch.close_algebraic_draw_n(RoundName::LinkPoint, s.table.v as usize, r));
    let samples = v.ch.plan.set.samples;
    let side_first = s.side(false, samples);
    let side_further = s.side(true, samples);
    let eq_gamma = try_opt!(foldeq_weights(&side_first, &gamma));
    let grp = try_opt!(v.st.new_group(s.code, s.mask_code));
    let notices = link_message(s, samples);
    let ids = try_opt!(send_verify(v, &notices, AnswersRound::Own, r));
    let mut mask = FoldMask::none();
    if s.masks_ahead {
        mask.id = ids[2];
    }
    let first_at = try_opt!(foldeq_joined(&mut v.st, &side_first, first_key, &eq_gamma, ids[0], grp));
    let further_at = try_opt!(foldeq_joined(&mut v.st, &side_further, further_key, &eq_gamma, ids[1], grp));
    if !link_verify_columns_and_phi(
        v,
        s,
        first_key,
        further_key,
        &side_first,
        &side_further,
        &eq_gamma,
        first_at,
        further_at,
        grp,
        r,
        session,
    ) {
        return None;
    }
    Some((grp, mask))
}

pub fn link_verify(
    plan: &Planned,
    entry_fixed: &EntryFixed,
    first_key: &IndexKey,
    further_key: &IndexKey,
    r: &mut SliceReader<'_>,
    session: &mut VerifierSession,
) -> bool {
    let binder = bind_entry_link_chain(plan, entry_fixed, first_key, further_key);
    let fq = match binder.to_first_query() {
        Some(q) => q,
        None => {
            r.refuse();
            return false;
        }
    };
    let ch = match PlannedChannel::start(plan.clone(), fq, entry_fixed.configuration, r, session) {
        Some(c) => c,
        None => return false,
    };
    let mut v = match VerifierContext::new(entry_fixed.codes.clone(), ch) {
        Some(vc) => vc,
        None => {
            r.refuse();
            return false;
        }
    };
    let (grp, mask) = match link_verify_steps(&mut v, &entry_fixed.link, first_key, further_key, r, session) {
        Some(pair) => pair,
        None => return false,
    };
    let stages = entry_fixed.link.test();
    if !iopp_verify(&mut v, grp, &stages, entry_fixed.link.choice, mask, r, session) {
        return false;
    }
    if !v.ch.finish(r, session, true) {
        return false;
    }
    v.st.require_all_tested()
}
