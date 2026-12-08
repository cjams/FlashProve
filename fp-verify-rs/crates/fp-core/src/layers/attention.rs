//! Attention sub-proof `A_g` planner and verifier (`vf_attention_check.h`,
//! `prover/attn/plan_rounds.h`).
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::ArrayName;
use crate::field::{
    add_e, mul_e, neg_e, one_e, scale_e, sub_e, zero_e, GoldilocksE,
};
use crate::iop::context::VerifierContext;
use crate::iop::lookup::{
    forest_elems, forest_lins, forest_phi_b, forest_phi_p, forest_pub_run, ForestShape,
};
use crate::iop::psc::AffForm;
use crate::layers::group::LayerPlan;
use crate::layers::lookup_small::{
    door_h, forest_join, forest_objects, forest_pad_planned, forest_padding_laid,
    forest_plan_rounds, forest_plane_lins_from_forms, root_in_h, t2_batch, t2_fill_l, t2_plan,
    t2_same_shape, u_ent, HFun, HTailF2, LinkCtx, T2Foreign, TMat, Tail2,
};
use crate::layers::model::{
    block_rows, cut_last, eq_pts, head_feat, id_of, le_of, ones_of, slice_eq, ten_cell, ACall,
    AttnShape, TenAt, S_FD, S_FM, S_IX, S_RD, S_RM, S_WH, S_WL,
};
use crate::layers::req_frame::ChainCheck;
use crate::layers::subproof::{
    e_u64, psc_row, sc3_a, sc3_b, sc3_in, sc3_row, sc3_slots, scd_in, sumcheck_slots_degrees,
    tr_batch, tr_point, Degree3SumcheckState, HFork, VariedDegreeSumcheckState,
};
use crate::layers::weights::{eq_one_msb, eq_tab_msb};
use crate::numbers::{plan_bat_sigma, plan_psc, plan_zero, Plan, PscSize, RoundName};
use crate::params::Setting;
use crate::plan::Scope;
use crate::reader::SliceReader;

// ---- Round planning (prover/attn/plan_rounds.h) ----

fn repeat_u32(val: u32, n: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        out.push(val);
        i += 1;
    }
    out
}

pub fn attention_sc3_size(nv: u32, pairs: u32) -> PscSize {
    PscSize {
        degree: repeat_u32(4, nv as usize),
        degree_y: 2,
        values: 2 * pairs,
        with_y: true,
    }
}

pub fn attention_scd_size(lt: u32, lgk: u32, pairs: u32, lam: u32) -> PscSize {
    let mut deg: Vec<u32> = Vec::new();
    let mut i: u32 = 0;
    while i < lt {
        deg.push(3);
        i += 1;
    }
    i = 0;
    while i < lgk {
        deg.push(lt + 3);
        i += 1;
    }
    i = 0;
    while i < lt {
        deg.push(lt + 2);
        i += 1;
    }
    PscSize {
        degree: deg,
        degree_y: lt + 1,
        values: lam + pairs * lt,
        with_y: true,
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ScoreRoundSpec {
    pub nv: u32,
    pub np: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct AttentionRoundsSpec {
    pub lt: u32,
    pub lgk: u32,
    pub pairs: u32,
    pub lam: u32,
    pub plane_messages: u32,
    pub score: Vec<ScoreRoundSpec>,
    pub e: u32,
    pub value_m: u32,
    pub value_d: u32,
    pub attained: u32,
    pub bits: u32,
    pub rows: u64,
}

pub fn plan_attention_own(p: &mut Plan, x: &AttentionRoundsSpec) {
    if x.plane_messages > 0 {
        p.send_scalars(3 * (x.plane_messages as u64));
    }
    let mut si: usize = 0;
    while si < x.score.len() {
        p.send_scalars(7);
        let sc = attention_sc3_size(x.score[si].nv, x.score[si].np);
        plan_psc(p, &sc);
        si += 1;
    }
    p.send_scalars(5 + (x.lt as u64) + 2);
    plan_psc(p, &attention_sc3_size(x.e, x.pairs));
    plan_bat_sigma(p, 2);
    p.send_scalars(2);
    plan_psc(p, &attention_sc3_size(x.value_m, x.pairs));
    plan_psc(p, &attention_sc3_size(x.value_d, x.pairs));
    plan_zero(p, 2 * x.lgk + 2 * x.lt + 4);
    p.send_scalars(x.pairs as u64);
    plan_bat_sigma(p, x.pairs as u64);
    plan_psc(p, &attention_sc3_size(x.attained, x.pairs));
    plan_bat_sigma(p, x.pairs as u64);
    plan_psc(p, &attention_scd_size(x.lt, x.lgk, x.pairs, x.lam));
    plan_bat_sigma(p, x.pairs as u64);
    plan_psc(p, &attention_sc3_size(x.bits, x.pairs));
}

pub fn plan_attention_end(p: &mut Plan, x: &AttentionRoundsSpec) {
    plan_bat_sigma(p, x.rows);
}

// ---- Helpers on AttnShape ----

fn call_holds(c: &ACall, seg: u32) -> bool {
    let mut found = false;
    let mut i: usize = 0;
    while i < c.segs.len() {
        if c.segs[i] == seg {
            found = true;
        }
        i += 1;
    }
    found
}

fn call_np_of(c: &ACall, seg: u32) -> usize {
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < c.pcs.len() {
        if c.pcs[i].seg == seg {
            n += 1;
        }
        i += 1;
    }
    n
}

fn nv_kf(a: &AttnShape, seg: u32) -> u32 {
    if seg == S_FM {
        a.lgk + 2 * a.ln_t - 1 + a.l_dh
    } else {
        a.lgk + a.ln_t + a.l_dh
    }
}

fn nv_e(a: &AttnShape) -> u32 { a.lgk + a.lt }
fn nv_vm(a: &AttnShape) -> u32 { a.lgk + 2 * a.ln_t - 1 + a.l_b }
fn nv_vd(a: &AttnShape) -> u32 { a.lgk + a.ln_t + a.l_b }
fn nv_f(a: &AttnShape) -> u32 { a.lt + a.lgk + a.l_dh }
fn nv_h(a: &AttnShape) -> u32 { a.lt + a.lgk + 4 }

fn scd_degrees(a: &AttnShape) -> Vec<u32> {
    let lt = a.lt;
    let lgk = a.lgk;
    let total = 2 * lt + lgk;
    let mut d: Vec<u32> = Vec::new();
    let mut j: u32 = 0;
    while j < total {
        let deg = if j < lt {
            2
        } else if j < lt + lgk {
            lt + 2
        } else {
            lt + 1
        };
        d.push(deg);
        j += 1;
    }
    d
}

fn attn_table_elems(a: &AttnShape) -> u64 {
    let mut n_kf: u64 = 0;
    let mut i: usize = 0;
    while i < a.calls.len() {
        if slice_eq(a.calls[i].kind.as_bytes(), b"KFD") {
            n_kf += a.calls[i].segs.len() as u64;
        }
        i += 1;
    }
    3 * a.k_as
        + (n_kf + 6) * a.fill_h
        + ((a.fill_o * a.t_len) >> a.la)
        + (2 * n_kf + 5) * ((a.fill_q * a.t_len) >> a.la)
        + 3 * a.kb_a
}

// ---- AttentionPlan ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct AttentionPlan {
    pub g: u64,
    pub gid: u32,
    pub tl: HTailF2,
    pub fp: HFork,
    pub tp: Tail2,
    pub n_u: [u64; 3],
    pub ns: u32,
    pub n_msg: usize,
    pub n_lin: usize,
    pub n_w: u64,
    pub own: AttentionRoundsSpec,
}

fn plan_attention_mats_tl(
    gid: u32,
    a: &AttnShape,
    tau: u32,
    lidb: u32,
    mid_q: u64,
    kt_o: u64,
    a_o: u32,
) -> Option<HTailF2> {
    let t_len = a.t_len;
    let k_part = a.k_as / a.nas;
    let mut mats: Vec<TMat> = Vec::new();
    let mut q: u64 = 0;
    while q < a.nas {
        mats.push(TMat::own(
            ArrayName::from_bytes(b"as"),
            1u64 << a.lms,
            k_part,
            (gid as u64) * 256 + q,
        ));
        q += 1;
    }
    mats.push(TMat::own(
        ArrayName::from_bytes(b"ah"),
        a.wc_h * t_len,
        a.fill_h / a.wc_h,
        (gid as u64) * 256 + a.nas,
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"ao"),
        a.wc_o * t_len,
        a.fill_o / a.wc_o,
        (gid as u64) * 256 + a.nas + 1,
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"bA"),
        1u64 << a.lmb,
        a.kb_a,
        (gid as u64) * 256 + a.nas + 2,
    ));
    let mut m_qa = TMat::own(
        ArrayName::from_bytes(b"qa"),
        a.wc_q * t_len,
        a.fill_q / a.wc_q,
        mid_q,
    );
    m_qa.kind = 1;
    m_qa.foreign = 0;
    m_qa.tt_off = 0;
    let kq = m_qa.k;
    let mq = m_qa.m;
    mats.push(m_qa);
    if a.nas + 4 > 256 {
        return None;
    }
    if kt_o != kq {
        return None;
    }
    let mut tx_of: Vec<i32> = Vec::new();
    let mut ti_tx: usize = 0;
    while ti_tx < mats.len() {
        tx_of.push(-1);
        ti_tx += 1;
    }
    let mut ft: Vec<T2Foreign> = Vec::new();
    ft.push(T2Foreign {
        name: ArrayName::from_bytes(b"PXo"),
        k_cols: kt_o,
        a: a_o,
        m: mq,
        wp: 0,
    });
    let has_u = [false, false, true, false];
    let mut tl = HTailF2::empty();
    if !tl.shape(mats, &tx_of, ft, has_u, tau, lidb) {
        return None;
    }
    Some(tl)
}

fn plan_attention_call_msgs(a: &AttnShape) -> Option<(u64, u64, u64, u64, Vec<ScoreRoundSpec>)> {
    let mut msg: u64 = try_opt!(forest_elems(&a.fs_shape));
    let mut n_krp: u64 = 0;
    let mut n_kfp: u64 = 0;
    let mut sum_np: u64 = 0;
    let mut score_specs: Vec<ScoreRoundSpec> = Vec::new();
    let mut ok_calls = true;
    let mut ci: usize = 0;
    while ci < a.calls.len() && ok_calls {
        if slice_eq(a.calls[ci].kind.as_bytes(), b"KR") {
            if call_holds(&a.calls[ci], S_RM) {
                n_krp += 1;
                msg += 3;
            }
            if call_holds(&a.calls[ci], S_RD) {
                n_krp += 1;
                msg += 3;
            }
        }
        if slice_eq(a.calls[ci].kind.as_bytes(), b"KFD") {
            let mut si: usize = 0;
            while si < 2 && ok_calls {
                let sid = if si == 0 { S_FM } else { S_FD };
                if call_holds(&a.calls[ci], sid) {
                    n_kfp += 1;
                    let np_c = call_np_of(&a.calls[ci], sid);
                    sum_np += np_c as u64;
                    let nv = nv_kf(a, sid);
                    match sc3_slots(nv, np_c) {
                        Some(sc_s) => {
                            msg += 7 + sc_s;
                            score_specs.push(ScoreRoundSpec {
                                nv,
                                np: np_c as u32,
                            });
                        }
                        None => ok_calls = false,
                    }
                }
                si += 1;
            }
        }
        ci += 1;
    }
    if !ok_calls {
        return None;
    }
    Some((msg, n_krp, n_kfp, sum_np, score_specs))
}

fn plan_attention_extra_msgs(a: &AttnShape, np: usize, tl: &HTailF2) -> Option<u64> {
    let scd_deg = scd_degrees(a);
    let mut msg: u64 = 7 + (a.lt as u64) + try_opt!(sc3_slots(nv_e(a), np));
    msg += 2 + try_opt!(sc3_slots(nv_vm(a), np)) + try_opt!(sc3_slots(nv_vd(a), np));
    msg += (np as u64)
        + try_opt!(sc3_slots(nv_f(a), np))
        + try_opt!(sumcheck_slots_degrees(&scd_deg, a.lam + (np as u64) * (a.lt as u64), a.lt + 1))
        + try_opt!(sc3_slots(nv_h(a), np));
    msg += try_opt!(tl.small_elems());
    Some(msg)
}

pub fn plan_attention_group(
    g: u64,
    gid: u32,
    a: &AttnShape,
    hb: u32,
    stated_hb: u32,
    tau: u32,
    lidb: u32,
    mid_q: u64,
    kt_o: u64,
    a_o: u32,
) -> Option<AttentionPlan> {
    if hb == 0 || a_o == 0 {
        return None;
    }
    let t_len = a.t_len;
    let np = (a.lam * a.ha) as usize;
    let mut tl = try_opt!(plan_attention_mats_tl(gid, a, tau, lidb, mid_q, kt_o, a_o));
    let (msg0, n_krp, n_kfp, sum_np, score_specs) = try_opt!(plan_attention_call_msgs(a));
    let msg = msg0 + try_opt!(plan_attention_extra_msgs(a, np, &tl));
    if msg >= (1u64 << 30) {
        return None;
    }
    if (tl.nm as u64) != a.nas + 4 {
        return None;
    }

    let seg_h = a.wc_h;
    let seg_o = (a.wc_o * t_len) >> a.la;
    let seg_q = (a.wc_q * t_len) >> a.la;
    let mut n_lin_u64: u64 = (forest_lins(&a.fs_shape) as u64)
        + 3 * n_krp
        + (6 * n_kfp + 2 * sum_np)
        + (5 + (a.lt as u64) + 2 * (np as u64))
        + 1
        + (1 + 4 * (np as u64))
        + (4 * (np as u64) + a.lam + (np as u64) * (a.lt as u64))
        + 3
        + (n_kfp + 5 + 1);
    let reads = (3 * a.nas + (n_kfp + 6) * seg_h + seg_o + (2 * n_kfp + 5) * seg_q + 3) as usize;
    n_lin_u64 += tl.lins(reads) as u64;
    let rows_batched = n_lin_u64 + tl.equations_f(reads);

    let n_w = attn_table_elems(a);
    let n_u = [0u64, 0u64, n_w];
    let mut fp = HFork::empty();
    let mut tp = Tail2::empty();
    if !tl.add_trees(&mut fp, &mut tp, n_u, &[], hb, stated_hb) {
        return None;
    }
    if fp.trees.len() != 1 + tl.pk_mat.len() + 2 + 1 {
        return None;
    }
    if !t2_plan(&fp, &mut tp) {
        return None;
    }
    fp.trim_l();
    let own = AttentionRoundsSpec {
        lt: a.lt,
        lgk: a.lgk,
        pairs: np as u32,
        lam: a.lam as u32,
        plane_messages: n_krp as u32,
        score: score_specs,
        e: nv_e(a),
        value_m: nv_vm(a),
        value_d: nv_vd(a),
        attained: nv_f(a),
        bits: nv_h(a),
        rows: rows_batched,
    };
    Some(AttentionPlan {
        g,
        gid,
        tl,
        fp,
        tp,
        n_u,
        ns: msg as u32,
        n_msg: msg as usize,
        n_lin: n_lin_u64 as usize,
        n_w,
        own,
    })
}

pub fn bind_attention_owner_border(ap: &mut AttentionPlan, owner: &LayerPlan) -> bool {
    if owner.tl.ix.tx.len() == 0 || ap.tl.ix.ft.len() == 0 {
        return false;
    }
    let o_tx = owner.tl.ix.tx[0] as usize;
    let a_ft = ap.tl.ix.ft[0] as usize;
    if !t2_same_shape(
        &owner.tp.nt[o_tx],
        &owner.fp.trees[o_tx],
        &ap.tp.nt[a_ft],
        &ap.fp.trees[a_ft],
    ) {
        return false;
    }
    if !ap.tl.border_means(0, owner.g as i32, owner.tl.pk_mat.len() as i32) {
        return false;
    }
    let owner_qa = match owner.tl.own_entry_by_name(b"qa") {
        Some(p) => p,
        None => return false,
    };
    owner_qa.matches(&ap.tl.pl_for[0])
}

pub fn plan_attention_moments(ap: &AttentionPlan, fo: &ForestShape, set: &Setting) -> Vec<Plan> {
    let mut out: Vec<Plan> = Vec::new();
    let mut m0 = Plan::new(*set, Scope::Request);
    forest_plan_rounds(&mut m0, fo);
    plan_attention_own(&mut m0, &ap.own);
    out.push(m0);

    let mut m1 = Plan::new(*set, Scope::Request);
    ap.tl.plan_rounds(&mut m1, 0);
    out.push(m1);

    let mut m2 = Plan::new(*set, Scope::Request);
    ap.tl.plan_rounds(&mut m2, 1);
    plan_attention_end(&mut m2, &ap.own);
    out.push(m2);
    out
}

// ---- Verifier helpers for A_g ----

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct Pw {
    lam: u64,
    a: u64,
    wp: GoldilocksE,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct PlaneClaim {
    call: usize,
    z: Vec<GoldilocksE>,
    is_d: bool,
    pw: Vec<Pw>,
    s0: u32,
    np: usize,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct KfState {
    call: usize,
    claim: usize,
    seg: u32,
    pw: Vec<Pw>,
    zg: Vec<GoldilocksE>,
    zs: Vec<GoldilocksE>,
    zi: Vec<GoldilocksE>,
    zj: Vec<GoldilocksE>,
    wi: Vec<GoldilocksE>,
    s0: u32,
    sc: Degree3SumcheckState,
    t_m: u64,
    t_q: u64,
    t_k: u64,
}

fn pw_gt(a: Pw, b: Pw) -> bool {
    a.lam > b.lam || (a.lam == b.lam && a.a > b.a)
}

fn sort_pw(v: &mut Vec<Pw>) {
    let n = v.len();
    let mut i: usize = 0;
    while i < n {
        let mut j = i + 1;
        while j < n {
            let vi = v[i];
            let vj = v[j];
            if pw_gt(vi, vj) {
                v[i] = vj;
                v[j] = vi;
            }
            j += 1;
        }
        i += 1;
    }
}

fn collect_pieces(
    calls: &[ACall],
    call_zks: &[Vec<GoldilocksE>],
    q: usize,
    seg: u32,
    weighed: &mut [Vec<u8>],
) -> Option<Vec<Pw>> {
    let c = &calls[q];
    let zk = &call_zks[q];
    let mut v: Vec<Pw> = Vec::new();
    let mut ok = true;
    let mut pi: usize = 0;
    while pi < c.pcs.len() && ok {
        let pc = &c.pcs[pi];
        if pc.seg == seg {
            if c.spec.n < pc.b {
                ok = false;
            } else {
                let n_hi = (c.spec.n - pc.b) as usize;
                if n_hi > zk.len() {
                    ok = false;
                } else {
                    weighed[q][pi] = 1;
                    match eq_one_msb(&zk[..n_hi], pc.off >> pc.b) {
                        Some(wp) => v.push(Pw {
                            lam: pc.lam,
                            a: pc.a,
                            wp,
                        }),
                        None => ok = false,
                    }
                }
            }
        }
        pi += 1;
    }
    if !ok {
        return None;
    }
    sort_pw(&mut v);
    Some(v)
}

fn inner_point(a: &AttnShape, zk: &[GoldilocksE], seg: u32) -> Option<Vec<GoldilocksE>> {
    let b = a.seg_b(seg) as usize;
    if b > zk.len() {
        return None;
    }
    Some(zk[(zk.len() - b)..].to_vec())
}

fn sum_pw(v: &[Pw]) -> GoldilocksE {
    let mut s = zero_e();
    let mut i: usize = 0;
    while i < v.len() {
        s = add_e(s, v[i].wp);
        i += 1;
    }
    s
}

fn times_pw(v: &[Pw], f: GoldilocksE) -> Vec<GoldilocksE> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < v.len() {
        out.push(mul_e(v[i].wp, f));
        i += 1;
    }
    out
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct AttnTabDir {
    fun: Vec<HFun>,
    starts: Vec<u64>,
    lens: Vec<u64>,
    p: u64,
    i_u3: u32,
}

impl AttnTabDir {
    fn new(i_u3: u32) -> Self {
        AttnTabDir {
            fun: Vec::new(),
            starts: Vec::new(),
            lens: Vec::new(),
            p: 0,
            i_u3,
        }
    }

    fn add(&mut self, mats: &[TMat], m_idx: usize, l_run: u64, phi: Vec<GoldilocksE>, elems: u64) -> Option<u64> {
        let at = self.p;
        if m_idx >= mats.len() || l_run == 0 || (mats[m_idx].m % l_run) != 0 {
            return None;
        }
        if elems != mats[m_idx].k * (mats[m_idx].m / l_run) {
            return None;
        }
        self.fun.push(HFun {
            m_idx: m_idx as i32,
            l_len: l_run,
            phi,
            tree: 2,
            at,
        });
        self.starts.push(at);
        self.lens.push(elems);
        self.p += elems;
        Some(at)
    }

    fn add_as(&mut self, mats: &[TMat], nas: u64, ms: u64, k_part: u64, phi: Vec<GoldilocksE>) -> Option<u64> {
        let at = self.p;
        let mut ok = true;
        let mut q: u64 = 0;
        while q < nas && ok {
            if self.add(mats, q as usize, ms, phi.clone(), k_part).is_none() {
                ok = false;
            }
            q += 1;
        }
        if !ok {
            return None;
        }
        self.starts.push(at);
        self.lens.push(self.p - at);
        Some(at)
    }

    fn find_len(&self, start: u64) -> Option<u64> {
        let mut found: Option<u64> = None;
        let mut i = self.starts.len();
        while i > 0 && found.is_none() {
            i -= 1;
            if self.starts[i] == start {
                found = Some(self.lens[i]);
            }
        }
        found
    }

    fn u3_at(&self, f: &HFork, start: u64, i: u64) -> Option<AffForm> {
        let len = try_opt!(self.find_len(start));
        if i >= len {
            return None;
        }
        u_ent(f, self.i_u3, start + i)
    }
}

fn tok_phi(a: &AttnShape, hi: &[GoldilocksE], lo: &[GoldilocksE]) -> Vec<GoldilocksE> {
    let el = eq_tab_msb(lo);
    let mut v: Vec<GoldilocksE> = Vec::new();
    let mut bi: usize = 0;
    while bi < (a.n_t as usize) {
        let mut x: usize = 0;
        while x < (a.b_tile as usize) {
            v.push(mul_e(hi[bi], el[x]));
            x += 1;
        }
        bi += 1;
    }
    v
}

fn lng_phi(a: &AttnShape, zc: &[GoldilocksE], ptk: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    let (_hi, lo) = try_opt!(cut_last(&zc[..(a.l_dh as usize)], a.ls as usize));
    Some(block_rows(&eq_tab_msb(lo), ptk))
}

fn plane_form(
    td: &AttnTabDir,
    f: &HFork,
    a: &AttnShape,
    t: u64,
    x: usize,
    lam: u64,
    head_a: u64,
    z: &[GoldilocksE],
    is_d: bool,
) -> Option<AffForm> {
    let nb = if is_d { a.n_d } else { a.n_m };
    let a0 = (if is_d { (5 * a.lam * a.ha) << a.n_m } else { 0 })
        + ((((x as u64) * a.lam + lam) * a.ha + head_a) << nb);
    let eh = eq_tab_msb(&z[..((nb - a.lms) as usize)]);
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut hi: usize = 0;
    while hi < eh.len() && ok {
        match td.u3_at(f, t, (a0 >> a.lms) + (hi as u64)) {
            Some(ent) => s.add_scaled(&ent, eh[hi]),
            None => ok = false,
        }
        hi += 1;
    }
    if ok { Some(s) } else { None }
}

fn sh_v_form(
    td: &AttnTabDir,
    f: &HFork,
    lam_n: u64,
    t: u64,
    off: u64,
    nl: u64,
    j_len: u64,
    lam: u64,
    j: u64,
) -> Option<AffForm> {
    let mut s = AffForm::zero();
    let mut sc: u64 = 1;
    let mut ok = true;
    let mut l: u64 = 0;
    while l < nl && ok {
        let idx = off + (l * lam_n + lam) * j_len + j;
        match td.u3_at(f, t, idx) {
            Some(ent) => {
                s.add_scaled(&ent, e_u64(sc));
                sc *= 256;
            }
            None => ok = false,
        }
        l += 1;
    }
    if ok { Some(s) } else { None }
}

fn xl_form(
    td: &AttnTabDir,
    f: &HFork,
    a: &AttnShape,
    t: u64,
    ten: &TenAt,
    lam: u64,
    hd: u64,
    zc: &[GoldilocksE],
) -> Option<AffForm> {
    let (hi, _lo) = try_opt!(cut_last(&zc[..(a.l_dh as usize)], a.ls as usize));
    let ec = eq_tab_msb(hi);
    let j0 = try_opt!(head_feat(ten, hd, a.dh));
    let s2 = 1u64 << a.ls;
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut ch: usize = 0;
    while ch < ec.len() && ok {
        let mut sc: u64 = 1;
        let mut l: u64 = 0;
        while l < ten.nl && ok {
            let idx = ten_cell(ten, l, lam, j0) / s2 + (ch as u64);
            match td.u3_at(f, t, idx) {
                Some(ent) => {
                    s.add_scaled(&ent, scale_e(sc, ec[ch]));
                    sc *= 256;
                }
                None => ok = false,
            }
            l += 1;
        }
        ch += 1;
    }
    if ok { Some(s) } else { None }
}

fn over_g_sh_v(
    td: &AttnTabDir,
    f: &HFork,
    a: &AttnShape,
    zg: &[GoldilocksE],
    t: u64,
    off: u64,
    nl: u64,
    j_len: u64,
    lam: u64,
    base_j: u64,
    head_a: u64,
) -> Option<AffForm> {
    let eg = eq_tab_msb(&zg[..(a.lgk as usize)]);
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut g_i: u64 = 0;
    while g_i < a.g_kv && ok {
        match sh_v_form(td, f, a.lam, t, off, nl, j_len, lam, base_j + g_i * a.ha + head_a) {
            Some(v) => s.add_scaled(&v, eg[g_i as usize]),
            None => ok = false,
        }
        g_i += 1;
    }
    if ok { Some(s) } else { None }
}

fn over_g_xl(
    td: &AttnTabDir,
    f: &HFork,
    a: &AttnShape,
    zg: &[GoldilocksE],
    t: u64,
    ten: &TenAt,
    lam: u64,
    use_ha: bool,
    head_a: u64,
    zc: &[GoldilocksE],
) -> Option<AffForm> {
    let eg = eq_tab_msb(&zg[..(a.lgk as usize)]);
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut g_i: u64 = 0;
    while g_i < a.g_kv && ok {
        let hd = if use_ha { g_i * a.ha + head_a } else { g_i };
        match xl_form(td, f, a, t, ten, lam, hd, zc) {
            Some(v) => s.add_scaled(&v, eg[g_i as usize]),
            None => ok = false,
        }
        g_i += 1;
    }
    if ok { Some(s) } else { None }
}

fn build_plane_form_one(
    f: &HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    t_a: u64,
    s0: u32,
    pw: &[Pw],
    z: &[GoldilocksE],
    is_d: bool,
    x: usize,
) -> Option<AffForm> {
    let m1 = neg_e(one_e());
    let mut form = AffForm::slot(s0 + (x as u32));
    let mut ok = true;
    let mut wi: usize = 0;
    while wi < pw.len() && ok {
        let w = pw[wi];
        match plane_form(td, f, a, t_a, x, w.lam, w.a, z, is_d) {
            Some(pf) => form.add_scaled(&pf, mul_e(m1, w.wp)),
            None => ok = false,
        }
        wi += 1;
    }
    if ok { Some(form) } else { None }
}

fn lin_planes_one(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    t_a: u64,
    pc: &PlaneClaim,
    x: usize,
) -> bool {
    match build_plane_form_one(f, td, a, t_a, pc.s0, &pc.pw, &pc.z, pc.is_d, x) {
        Some(form) => f.lin(&form),
        None => false,
    }
}

fn lin_planes(f: &mut HFork, td: &AttnTabDir, a: &AttnShape, t_a: u64, pc: &PlaneClaim) -> bool {
    let mut ok = true;
    let mut x: usize = 0;
    while x < pc.np && ok {
        if !lin_planes_one(f, td, a, t_a, pc, x) {
            ok = false;
        }
        x += 1;
    }
    ok
}

fn call_tau0(c: &ACall) -> Option<u64> {
    c.spec.tau_at(c.spec.t0)
}

// ---- Split stage structs & helpers for run_attention_group ----

struct AttnWlState {
    q_wh: usize,
    pw_w: Vec<Pw>,
    pw_x: Vec<Pw>,
    pw_h: Vec<Pw>,
    z_w: Vec<GoldilocksE>,
    z_x: Vec<GoldilocksE>,
    z_h: Vec<GoldilocksE>,
    s5: u32,
    s_ib: u32,
    s5h: u32,
    sc_e: Degree3SumcheckState,
    gam_p: Vec<GoldilocksE>,
    s_cl: u32,
    vpm: Degree3SumcheckState,
    w_jv: Vec<GoldilocksE>,
    vpd: Degree3SumcheckState,
}

struct AttnMaxState {
    points: Vec<GoldilocksE>,
    s_m6: u32,
    sc_f: Degree3SumcheckState,
    scd: VariedDegreeSumcheckState,
    sc_h: Degree3SumcheckState,
}

struct AttnTabIds {
    t_a: u64,
    t_vm: u64,
    t_vd: u64,
    h_w: u64,
    h_x: u64,
    h_e: u64,
    h_t: u64,
    h_pi: u64,
    h_r2: u64,
    t_o: u64,
    q_o: u64,
    q_vm: u64,
    q_vd: u64,
    q_f: u64,
    q_kx: u64,
    t_bit0: u64,
    t_bit1: u64,
    t_pin: u64,
    pt_m: Vec<GoldilocksE>,
    pt_d: Vec<GoldilocksE>,
}

fn attn_read_one_kfd(
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    q: usize,
    s_id: u32,
    weighed: &mut [Vec<u8>],
    pcl: &mut Vec<PlaneClaim>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<KfState> {
    let lgk = a.lgk as usize;
    let l_b = a.l_b as usize;
    let ln_t = a.ln_t as usize;
    let pw = try_opt!(collect_pieces(&a.calls, &g1.call_zk, q, s_id, weighed));
    let z = try_opt!(inner_point(a, &g1.call_zk[q], s_id));
    let mut off: usize = 0;
    let zg = z[off..(off + lgk)].to_vec();
    off += lgk;
    let mut zp: Vec<GoldilocksE> = Vec::new();
    let mut zs: Vec<GoldilocksE> = Vec::new();
    let mut zi_big: Vec<GoldilocksE> = Vec::new();
    if s_id == S_FM {
        zp = z[off..(off + ln_t - 1)].to_vec();
        off += ln_t - 1;
        zs = z[off..(off + ln_t)].to_vec();
        off += ln_t;
    } else {
        zi_big = z[off..(off + ln_t)].to_vec();
        off += ln_t;
    }
    let zi = z[off..(off + l_b)].to_vec();
    off += l_b;
    let zj = z[off..(off + l_b)].to_vec();
    let s0 = try_opt!(f.claims_in(&mut v.ch, r, slot, 7));
    let claim_idx = pcl.len();
    pcl.push(PlaneClaim { call: q, z, is_d: s_id == S_FD, pw: pw.clone(), s0, np: 5 });
    let wi = if s_id == S_FM {
        let e_p = eq_tab_msb(&zp);
        let e_s = eq_tab_msb(&zs);
        let mut wv: Vec<GoldilocksE> = Vec::new();
        let mut ii: usize = 0;
        while ii < (a.n_t as usize) { wv.push(zero_e()); ii += 1; }
        let mut p_i: u64 = 0;
        while p_i < a.h_p {
            let mut sg: u64 = 0;
            while sg + 1 < a.n_t {
                let (big_i, _big_j) = a.cover(p_i, sg);
                wv[big_i as usize] = add_e(wv[big_i as usize], mul_e(e_p[p_i as usize], e_s[sg as usize]));
                sg += 1;
            }
            p_i += 1;
        }
        wv
    } else {
        eq_tab_msb(&zi_big)
    };
    let mut sc = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_kf(a, s_id) as usize, pw.len(), AffForm::slot(s0 + 6)));
    let mut fac = eq_pts(&zg, &sc.r_chal, lgk);
    if s_id == S_FM {
        let r_p = &sc.r_chal[lgk..];
        let r_s = &sc.r_chal[(lgk + ln_t - 1)..];
        let term_s = sub_e(eq_pts(&zs, r_s, ln_t), mul_e(ones_of(&zs, ln_t), ones_of(r_s, ln_t)));
        fac = mul_e(mul_e(fac, eq_pts(&zp, r_p, ln_t - 1)), term_s);
    } else {
        fac = mul_e(fac, eq_pts(&zi_big, &sc.r_chal[lgk..], ln_t));
    }
    let w_sc = times_pw(&pw, fac);
    if !sc3_row(f, &mut sc, &w_sc) {
        return None;
    }
    Some(KfState {
        call: q, claim: claim_idx, seg: s_id, pw, zg, zs, zi, zj, wi, s0, sc, t_m: 0, t_q: 0, t_k: 0,
    })
}

fn attn_read_one_kr(
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    q: usize,
    s_id: u32,
    weighed: &mut [Vec<u8>],
    pcl: &mut Vec<PlaneClaim>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> bool {
    let z = match inner_point(a, &g1.call_zk[q], s_id) {
        Some(zv) => zv,
        None => return false,
    };
    let s0 = match f.claims_in(&mut v.ch, r, slot, 3) {
        Some(sv) => sv,
        None => return false,
    };
    let pw = match collect_pieces(&a.calls, &g1.call_zk, q, s_id, weighed) {
        Some(v) => v,
        None => return false,
    };
    pcl.push(PlaneClaim { call: q, z, is_d: s_id == S_RD, pw, s0, np: 3 });
    true
}

fn attn_maybe_read_one_kr(
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    q: usize,
    s_id: u32,
    weighed: &mut [Vec<u8>],
    pcl: &mut Vec<PlaneClaim>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> bool {
    if !call_holds(&a.calls[q], s_id) {
        return true;
    }
    attn_read_one_kr(a, g1, q, s_id, weighed, pcl, f, v, r, slot)
}

fn attn_maybe_read_one_kfd(
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    q: usize,
    s_id: u32,
    weighed: &mut [Vec<u8>],
    pcl: &mut Vec<PlaneClaim>,
    kfs: &mut Vec<KfState>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> bool {
    if !call_holds(&a.calls[q], s_id) {
        return true;
    }
    match attn_read_one_kfd(a, g1, q, s_id, weighed, pcl, f, v, r, slot) {
        Some(ks) => {
            kfs.push(ks);
            true
        }
        None => false,
    }
}

fn attn_read_kr_and_kfd(
    a: &AttnShape,
    lidb: u32,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<(crate::layers::lookup_small::HForestRun, Vec<Vec<u8>>, Vec<PlaneClaim>, Vec<KfState>)> {
    let nc = a.calls.len();
    let specs = a.call_specs();
    let g1 = try_opt!(forest_pad_planned(f, &mut v.ch, r, &specs, &a.fs_pub, slot, lidb));
    let mut weighed: Vec<Vec<u8>> = Vec::new();
    let mut qi_w: usize = 0;
    while qi_w < nc {
        let mut w_row: Vec<u8> = Vec::new();
        let mut pi: usize = 0;
        while pi < a.calls[qi_w].pcs.len() { w_row.push(0); pi += 1; }
        weighed.push(w_row);
        qi_w += 1;
    }
    let mut pcl: Vec<PlaneClaim> = Vec::new();
    let mut ok = true;
    let mut q: usize = 0;
    while q < nc && ok {
        if slice_eq(a.calls[q].kind.as_bytes(), b"KR") {
            let mut si: usize = 0;
            while si < 2 && ok {
                let s_id = if si == 0 { S_RM } else { S_RD };
                ok = attn_maybe_read_one_kr(a, &g1, q, s_id, &mut weighed, &mut pcl, f, v, r, slot);
                si += 1;
            }
        }
        q += 1;
    }
    let mut kfs: Vec<KfState> = Vec::new();
    q = 0;
    while q < nc && ok {
        if slice_eq(a.calls[q].kind.as_bytes(), b"KFD") {
            let mut si: usize = 0;
            while si < 2 && ok {
                let s_id = if si == 0 { S_FM } else { S_FD };
                ok = attn_maybe_read_one_kfd(a, &g1, q, s_id, &mut weighed, &mut pcl, &mut kfs, f, v, r, slot);
                si += 1;
            }
        }
        q += 1;
    }
    if ok { Some((g1, weighed, pcl, kfs)) } else { None }
}

fn attn_read_wl_and_vp(
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    weighed: &mut [Vec<u8>],
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<AttnWlState> {
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let ln_t = a.ln_t as usize;
    let np = (a.lam * a.ha) as usize;
    let mut idx_wl: Option<usize> = None;
    let mut idx_ix: Option<usize> = None;
    let mut idx_wh: Option<usize> = None;
    let mut q: usize = 0;
    while q < a.calls.len() {
        if call_holds(&a.calls[q], S_WL) { idx_wl = Some(q); }
        if call_holds(&a.calls[q], S_IX) { idx_ix = Some(q); }
        if call_holds(&a.calls[q], S_WH) { idx_wh = Some(q); }
        q += 1;
    }
    let (q_wl, q_ix, q_wh) = match (idx_wl, idx_ix, idx_wh) {
        (Some(a1), Some(a2), Some(a3)) => (a1, a2, a3),
        _ => return None,
    };
    let pw_w = try_opt!(collect_pieces(&a.calls, &g1.call_zk, q_wl, S_WL, weighed));
    let pw_x = try_opt!(collect_pieces(&a.calls, &g1.call_zk, q_ix, S_IX, weighed));
    let pw_h = try_opt!(collect_pieces(&a.calls, &g1.call_zk, q_wh, S_WH, weighed));
    if pw_w.len() != np || pw_x.len() != np || pw_h.len() != np {
        return None;
    }
    let z_w = try_opt!(inner_point(a, &g1.call_zk[q_wl], S_WL));
    let z_x = try_opt!(inner_point(a, &g1.call_zk[q_ix], S_IX));
    let z_h = try_opt!(inner_point(a, &g1.call_zk[q_wh], S_WH));
    let s5 = try_opt!(f.claims_in(&mut v.ch, r, slot, 5));
    let s_ib = try_opt!(f.claims_in(&mut v.ch, r, slot, lt as u32));
    let s5h = try_opt!(f.claims_in(&mut v.ch, r, slot, 2));
    let zg_w = &z_w[1..(1 + lgk)];
    let zi_w = &z_w[(1 + lgk)..(1 + lgk + lt)];
    let zihi = &zi_w[..ln_t];
    let mut sc_e = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_e(a) as usize, np, AffForm::slot(s5 + 1)));
    let w_e = times_pw(&pw_w, mul_e(eq_pts(zg_w, &sc_e.r_chal, lgk), eq_pts(zi_w, &sc_e.r_chal[lgk..], lt)));
    if !sc3_row(f, &mut sc_e, &w_e) {
        return None;
    }
    let (gam_p, s_cl, vpm, w_jv, vpd) = try_opt!(attn_read_vp_sc3(a, &pw_w, zg_w, zihi, f, v, r, slot));
    Some(AttnWlState { q_wh, pw_w, pw_x, pw_h, z_w, z_x, z_h, s5, s_ib, s5h, sc_e, gam_p, s_cl, vpm, w_jv, vpd })
}

fn attn_read_vp_sc3(
    a: &AttnShape,
    pw_w: &[Pw],
    zg_w: &[GoldilocksE],
    zihi: &[GoldilocksE],
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<(Vec<GoldilocksE>, u32, Degree3SumcheckState, Vec<GoldilocksE>, Degree3SumcheckState)> {
    let lgk = a.lgk as usize;
    let ln_t = a.ln_t as usize;
    let np = (a.lam * a.ha) as usize;
    let gam_p = try_opt!(tr_batch(&mut v.ch, r, 2));
    let s_cl = try_opt!(f.claims_in(&mut v.ch, r, slot, 2));
    let mut vpm = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_vm(a) as usize, np, AffForm::slot(s_cl)));
    let mut w_jv: Vec<GoldilocksE> = Vec::new();
    let mut ji: usize = 0;
    while ji < (a.n_t as usize) { w_jv.push(zero_e()); ji += 1; }
    let e_ih = eq_tab_msb(zihi);
    let e_p = eq_tab_msb(&vpm.r_chal[lgk..(lgk + ln_t - 1)]);
    let e_s = eq_tab_msb(&vpm.r_chal[(lgk + ln_t - 1)..(lgk + 2 * ln_t - 1)]);
    let mut fac = zero_e();
    let mut p_i: u64 = 0;
    while p_i < a.h_p {
        let mut sg: u64 = 0;
        while sg + 1 < a.n_t {
            let (big_i, big_j) = a.cover(p_i, sg);
            let eps = mul_e(e_p[p_i as usize], e_s[sg as usize]);
            fac = add_e(fac, mul_e(eps, e_ih[big_i as usize]));
            w_jv[big_j as usize] = add_e(w_jv[big_j as usize], eps);
            sg += 1;
        }
        p_i += 1;
    }
    let w_vm = times_pw(pw_w, mul_e(fac, eq_pts(zg_w, &vpm.r_chal, lgk)));
    if !sc3_row(f, &mut vpm, &w_vm) {
        return None;
    }
    let mut vpd = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_vd(a) as usize, np, AffForm::slot(s_cl + 1)));
    let w_vd = times_pw(pw_w, mul_e(eq_pts(zg_w, &vpd.r_chal, lgk), eq_pts(zihi, &vpd.r_chal[lgk..], ln_t)));
    if !sc3_row(f, &mut vpd, &w_vd) {
        return None;
    }
    Some((gam_p, s_cl, vpm, w_jv, vpd))
}

fn attn_read_max_and_bits(
    a: &AttnShape,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<AttnMaxState> {
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let np = (a.lam * a.ha) as usize;
    let points = try_opt!(tr_point(&mut v.ch, r, RoundName::Zero, 2 * lgk + 2 * lt + 4));
    let tg = &points[0..lgk];
    let ti = &points[lgk..(lgk + lt)];
    let tk = &points[(lgk + lt)..(lgk + lt + 4)];
    let tbg = &points[(lgk + lt + 4)..(2 * lgk + lt + 4)];
    let tbi = &points[(2 * lgk + lt + 4)..(2 * lgk + 2 * lt + 4)];

    let s_m6 = try_opt!(f.claims_in(&mut v.ch, r, slot, np as u32));
    let om = try_opt!(tr_batch(&mut v.ch, r, np));
    let mut start_f = AffForm::zero();
    let mut b_i: usize = 0;
    while b_i < np { start_f.add_scaled(&AffForm::slot(s_m6 + (b_i as u32)), om[b_i]); b_i += 1; }
    let mut sc_f = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_f(a) as usize, np, start_f));
    let sc_f_r = sc_f.r_chal.clone();
    let ri = &sc_f_r[0..lt];
    let rg = &sc_f_r[lt..(lt + lgk)];
    let fac_f = mul_e(eq_pts(tg, rg, lgk), eq_pts(ti, ri, lt));
    let mut wf: Vec<GoldilocksE> = Vec::new();
    let mut bi: usize = 0;
    while bi < np { wf.push(mul_e(om[bi], fac_f)); bi += 1; }
    if !sc3_row(f, &mut sc_f, &wf) {
        return None;
    }

    let scd = try_opt!(attn_read_scd(a, &sc_f, ri, rg, f, v, r, slot));
    let om5 = try_opt!(tr_batch(&mut v.ch, r, np));
    let mut sc_h = try_opt!(sc3_in(f, &mut v.ch, r, slot, nv_h(a) as usize, np, AffForm::zero()));
    let sc_h_r = sc_h.r_chal.clone();
    let fac_h = mul_e(mul_e(eq_pts(tbi, &sc_h_r[0..lt], lt), eq_pts(tbg, &sc_h_r[lt..(lt + lgk)], lgk)), eq_pts(tk, &sc_h_r[(lt + lgk)..], 4));
    let mut wh: Vec<GoldilocksE> = Vec::new();
    bi = 0;
    while bi < np { wh.push(mul_e(om5[bi], fac_h)); bi += 1; }
    if !sc3_row(f, &mut sc_h, &wh) {
        return None;
    }
    Some(AttnMaxState { points, s_m6, sc_f, scd, sc_h })
}

fn attn_read_scd(
    a: &AttnShape,
    sc_f: &Degree3SumcheckState,
    ri: &[GoldilocksE],
    rg: &[GoldilocksE],
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<VariedDegreeSumcheckState> {
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let np = (a.lam * a.ha) as usize;
    let om4 = try_opt!(tr_batch(&mut v.ch, r, np));
    let mut start_d = AffForm::zero();
    let mut b_i: usize = 0;
    while b_i < np {
        let sb = sc3_b(sc_f, b_i);
        start_d.add_scaled(&sb, om4[b_i]);
        b_i += 1;
    }
    let scd_deg = scd_degrees(a);
    let mut scd = try_opt!(scd_in(f, &mut v.ch, r, slot, &scd_deg, (lt + 1) as u32, (a.lam as usize) + np * lt, start_d));
    let scd_r = scd.r_chal.clone();
    let pj = &scd_r[0..lt];
    let pg = &scd_r[lt..(lt + lgk)];
    let pi = &scd_r[(lt + lgk)..];
    let s_kc = scd.s_end;
    let mut s0 = zero_e();
    let mut ok = true;
    let mut bi: usize = 0;
    while bi < np && ok {
        match f.shown(s_kc + ((bi as u64) / a.ha) as u32) {
            Some(kc_v) => {
                let mut t = mul_e(om4[bi], kc_v);
                let mut k: usize = 0;
                while k < lt && ok {
                    let yv = pj[lt - 1 - k];
                    let ib_s = s_kc + ((a.lam as usize) + bi * lt + k) as u32;
                    match f.shown(ib_s) {
                        Some(ib_v) => {
                            let factor = add_e(mul_e(ib_v, sub_e(add_e(yv, yv), one_e())), sub_e(one_e(), yv));
                            t = mul_e(t, factor);
                        }
                        None => ok = false,
                    }
                    k += 1;
                }
                s0 = add_e(s0, t);
            }
            None => ok = false,
        }
        bi += 1;
    }
    if !ok {
        return None;
    }
    let s0_w = mul_e(mul_e(eq_pts(ri, pi, lt), eq_pts(rg, pg, lgk)), s0);
    scd.row_u = try_opt!(psc_row(f, &mut scd.p, s0_w, &AffForm::zero()));
    Some(scd)
}

fn attn_add_kfs_one_m(
    a: &AttnShape,
    mats_snap: &[TMat],
    td: &mut AttnTabDir,
    kf: &mut KfState,
    i_ah: usize,
) -> bool {
    let phi = tok_phi(a, &kf.wi, &kf.zi);
    match td.add(mats_snap, i_ah, a.t_len, phi, a.fill_h) {
        Some(tm) => {
            kf.t_m = tm;
            true
        }
        None => false,
    }
}

fn attn_add_kfs_one_qk(
    a: &AttnShape,
    mats_snap: &[TMat],
    td: &mut AttnTabDir,
    kf: &mut KfState,
    i_qa: usize,
    la_len: u64,
    gsq: u64,
) -> bool {
    let lgk = a.lgk as usize;
    let l_dh = a.l_dh as usize;
    let ln_t = a.ln_t as usize;
    let rr = &kf.sc.r_chal;
    let rc_k = &rr[(rr.len() - l_dh)..];
    let (wi_r, wj_r) = if kf.seg == S_FM {
        let e_p = eq_tab_msb(&rr[lgk..(lgk + ln_t - 1)]);
        let e_s = eq_tab_msb(&rr[(lgk + ln_t - 1)..(lgk + 2 * ln_t - 1)]);
        let mut wir: Vec<GoldilocksE> = Vec::new();
        let mut wjr: Vec<GoldilocksE> = Vec::new();
        let mut ii: usize = 0;
        while ii < (a.n_t as usize) {
            wir.push(zero_e());
            wjr.push(zero_e());
            ii += 1;
        }
        let mut p_i: u64 = 0;
        while p_i < a.h_p {
            let mut sg: u64 = 0;
            while sg + 1 < a.n_t {
                let (big_i, big_j) = a.cover(p_i, sg);
                let eps = mul_e(e_p[p_i as usize], e_s[sg as usize]);
                wir[big_i as usize] = add_e(wir[big_i as usize], eps);
                wjr[big_j as usize] = add_e(wjr[big_j as usize], eps);
                sg += 1;
            }
            p_i += 1;
        }
        (wir, wjr)
    } else {
        let eq_i = eq_tab_msb(&rr[lgk..(lgk + ln_t)]);
        (eq_i.clone(), eq_i)
    };
    let p1 = match lng_phi(a, rc_k, &tok_phi(a, &wi_r, &kf.zi)) {
        Some(v) => v,
        None => return false,
    };
    let p2 = match lng_phi(a, rc_k, &tok_phi(a, &wj_r, &kf.zj)) {
        Some(v) => v,
        None => return false,
    };
    let tq = match td.add(mats_snap, i_qa, la_len, p1, gsq) {
        Some(v) => v,
        None => return false,
    };
    let tk = match td.add(mats_snap, i_qa, la_len, p2, gsq) {
        Some(v) => v,
        None => return false,
    };
    kf.t_q = tq;
    kf.t_k = tk;
    true
}

fn attn_add_kfs_m_tables(
    a: &AttnShape,
    mats_snap: &[TMat],
    td: &mut AttnTabDir,
    kfs: &mut [KfState],
    i_ah: usize,
) -> bool {
    let mut ok = true;
    let mut ki: usize = 0;
    while ki < kfs.len() && ok {
        if !attn_add_kfs_one_m(a, mats_snap, td, &mut kfs[ki], i_ah) {
            ok = false;
        }
        ki += 1;
    }
    ok
}

fn attn_add_kfs_qk_tables(
    a: &AttnShape,
    mats_snap: &[TMat],
    td: &mut AttnTabDir,
    kfs: &mut [KfState],
    i_qa: usize,
    la_len: u64,
    gsq: u64,
) -> bool {
    let mut ok = true;
    let mut ki: usize = 0;
    while ki < kfs.len() && ok {
        if !attn_add_kfs_one_qk(a, mats_snap, td, &mut kfs[ki], i_qa, la_len, gsq) {
            ok = false;
        }
        ki += 1;
    }
    ok
}

fn attn_add_qa_and_ba_tables(
    a: &AttnShape,
    mats_snap: &[TMat],
    g1: &crate::layers::lookup_small::HForestRun,
    wl: &AttnWlState,
    mx: &AttnMaxState,
    td: &mut AttnTabDir,
    i_ba: usize,
    i_qa: usize,
    la_len: u64,
    gsq: u64,
) -> Option<(u64, u64, u64, u64, u64, u64, u64, u64)> {
    let lt = a.lt as usize;
    let l_b = a.l_b as usize;
    let lgk = a.lgk as usize;
    let ln_t = a.ln_t as usize;
    let mb = 1u64 << a.lmb;
    let zc_w = &wl.z_w[(1 + lgk + lt)..];
    let ri = &mx.sc_f.r_chal[0..lt];
    let rc = &mx.sc_f.r_chal[(lt + lgk)..];
    let pj = &mx.scd.r_chal[0..lt];

    let p_o = try_opt!(lng_phi(a, zc_w, &eq_tab_msb(&wl.sc_e.r_chal[lgk..(lgk + lt)])));
    let p_vm = try_opt!(lng_phi(a, zc_w, &tok_phi(a, &wl.w_jv, &wl.vpm.r_chal[(wl.vpm.r_chal.len() - l_b)..])));
    let p_vd = try_opt!(lng_phi(a, zc_w, &tok_phi(a, &eq_tab_msb(&wl.vpd.r_chal[lgk..(lgk + ln_t)]), &wl.vpd.r_chal[(wl.vpd.r_chal.len() - l_b)..])));
    let p_f = try_opt!(lng_phi(a, rc, &eq_tab_msb(ri)));
    let p_kx = try_opt!(lng_phi(a, rc, &eq_tab_msb(pj)));

    let q_o = try_opt!(td.add(mats_snap, i_qa, la_len, p_o, gsq));
    let q_vm = try_opt!(td.add(mats_snap, i_qa, la_len, p_vm, gsq));
    let q_vd = try_opt!(td.add(mats_snap, i_qa, la_len, p_vd, gsq));
    let q_f = try_opt!(td.add(mats_snap, i_qa, la_len, p_f, gsq));
    let q_kx = try_opt!(td.add(mats_snap, i_qa, la_len, p_kx, gsq));

    let pb0 = try_opt!(forest_phi_b(&g1.shape, &g1.zb0, a.lmb));
    let pb1 = try_opt!(forest_phi_b(&g1.shape, &g1.zb1, a.lmb));
    let pbp = try_opt!(forest_phi_p(a.lmb));
    let t_bit0 = try_opt!(td.add(mats_snap, i_ba, mb, pb0, a.kb_a));
    let t_bit1 = try_opt!(td.add(mats_snap, i_ba, mb, pb1, a.kb_a));
    let t_pin = try_opt!(td.add(mats_snap, i_ba, mb, pbp, a.kb_a));
    Some((q_o, q_vm, q_vd, q_f, q_kx, t_bit0, t_bit1, t_pin))
}

fn attn_build_u3_tables(
    ap: &AttentionPlan,
    a: &AttnShape,
    mats_snap: &[TMat],
    i_u3: u32,
    g1: &crate::layers::lookup_small::HForestRun,
    pcl: &[PlaneClaim],
    kfs: &mut [KfState],
    wl: &AttnWlState,
    mx: &AttnMaxState,
) -> Option<(AttnTabDir, AttnTabIds)> {
    let lt = a.lt as usize;
    let l_b = a.l_b as usize;
    let lgk = a.lgk as usize;
    let l_dh = a.l_dh as usize;
    let lms = a.lms as usize;
    let ln_t = a.ln_t as usize;
    let la_len = 1u64 << a.la;
    let ms = 1u64 << a.lms;
    let gso = (a.fill_o * a.t_len) >> a.la;
    let gsq = (a.fill_q * a.t_len) >> a.la;
    let k_part = a.k_as / a.nas;
    let i_ah = a.nas as usize;
    let i_ao = i_ah + 1;
    let i_ba = i_ah + 2;
    let i_qa = i_ah + 3;

    let zi_w = &wl.z_w[(1 + lgk)..(1 + lgk + lt)];
    let zc_w = &wl.z_w[(1 + lgk + lt)..];
    let zilo = &zi_w[ln_t..];
    let zi_x = &wl.z_x[lgk..(lgk + lt)];
    let ti = &mx.points[lgk..(lgk + lt)];
    let pi = &mx.scd.r_chal[(lt + lgk)..];
    let ri2 = &mx.sc_h.r_chal[0..lt];

    let mut pt_m = wl.vpm.r_chal[..(lgk + 2 * ln_t - 1)].to_vec();
    let mut pt_d = wl.vpd.r_chal[..(lgk + ln_t)].to_vec();
    let mut zi_i: usize = 0;
    while zi_i < l_b { pt_m.push(zilo[zi_i]); pt_d.push(zilo[zi_i]); zi_i += 1; }
    let vpm_len = wl.vpm.r_chal.len();
    let vpd_len = wl.vpd.r_chal.len();
    zi_i = 0;
    while zi_i < l_b {
        pt_m.push(wl.vpm.r_chal[vpm_len - l_b + zi_i]);
        pt_d.push(wl.vpd.r_chal[vpd_len - l_b + zi_i]);
        zi_i += 1;
    }
    if g1.zx.len() < lms || g1.zx.len() < lt + l_dh || pt_m.len() < lms || pt_d.len() < lms {
        return None;
    }
    let mut ok_eq = true;
    let mut pci: usize = 0;
    while pci < pcl.len() && ok_eq {
        let pz = &pcl[pci].z;
        if pz.len() < lms {
            ok_eq = false;
        }
        let mut bi: usize = 1;
        while bi <= lms && ok_eq {
            if !(pz[pz.len() - bi] == g1.zx[g1.zx.len() - bi]) { ok_eq = false; }
            bi += 1;
        }
        pci += 1;
    }
    let mut mi: usize = 0;
    while mi < lt + l_dh && ok_eq {
        let z_w_v = wl.z_w[1 + lgk + mi];
        let z_h_v = wl.z_h[lgk + mi];
        let zx_v = g1.zx[g1.zx.len() - (lt + l_dh) + mi];
        if !(z_w_v == z_h_v) || !(z_w_v == zx_v) { ok_eq = false; }
        mi += 1;
    }
    if !ok_eq {
        return None;
    }
    let mut td = AttnTabDir::new(i_u3);
    let t_a = try_opt!(td.add_as(mats_snap, a.nas, ms, k_part, eq_tab_msb(&g1.zx[(g1.zx.len() - lms)..])));
    let t_vm = try_opt!(td.add_as(mats_snap, a.nas, ms, k_part, eq_tab_msb(&pt_m[(pt_m.len() - lms)..])));
    let t_vd = try_opt!(td.add_as(mats_snap, a.nas, ms, k_part, eq_tab_msb(&pt_d[(pt_d.len() - lms)..])));
    if !attn_add_kfs_m_tables(a, mats_snap, &mut td, kfs, i_ah) {
        return None;
    }
    let h_w = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(zi_w), a.fill_h));
    let h_x = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(zi_x), a.fill_h));
    let h_e = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(&wl.sc_e.r_chal[lgk..(lgk + lt)]), a.fill_h));
    let h_t = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(ti), a.fill_h));
    let h_pi = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(pi), a.fill_h));
    let h_r2 = try_opt!(td.add(mats_snap, i_ah, a.t_len, eq_tab_msb(ri2), a.fill_h));
    let phi_o = try_opt!(lng_phi(a, zc_w, &eq_tab_msb(zi_w)));
    let t_o = try_opt!(td.add(mats_snap, i_ao, la_len, phi_o, gso));
    if !attn_add_kfs_qk_tables(a, mats_snap, &mut td, kfs, i_qa, la_len, gsq) {
        return None;
    }
    let (q_o, q_vm, q_vd, q_f, q_kx, t_bit0, t_bit1, t_pin) = try_opt!(attn_add_qa_and_ba_tables(
        a, mats_snap, g1, wl, mx, &mut td, i_ba, i_qa, la_len, gsq,
    ));
    if td.p != ap.n_w {
        return None;
    }
    Some((td, AttnTabIds { t_a, t_vm, t_vd, h_w, h_x, h_e, h_t, h_pi, h_r2, t_o, q_o, q_vm, q_vd, q_f, q_kx, t_bit0, t_bit1, t_pin, pt_m, pt_d }))
}

fn build_kfd_fm(
    f: &HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    s0: u32,
    pw: &[Pw],
    zg: &[GoldilocksE],
    t_m: u64,
) -> Option<AffForm> {
    let m1 = neg_e(one_e());
    let mut fm = AffForm::slot(s0 + 5);
    let mut ok = true;
    let mut wi: usize = 0;
    while wi < pw.len() && ok {
        let w = pw[wi];
        match over_g_sh_v(td, f, a, zg, t_m, a.o_mr, 4, a.h_heads, w.lam, 0, w.a) {
            Some(mv) => fm.add_scaled(&mv, mul_e(m1, w.wp)),
            None => ok = false,
        }
        wi += 1;
    }
    if ok { Some(fm) } else { None }
}

fn build_kfd_sc_pair(
    f: &HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    k: &KfState,
    rg_k: &[GoldilocksE],
    rc_k: &[GoldilocksE],
    bi: usize,
) -> Option<(AffForm, AffForm)> {
    let m1 = neg_e(one_e());
    let w = k.pw[bi];
    let qv = try_opt!(over_g_xl(td, f, a, rg_k, k.t_q, &a.at_q, w.lam, true, w.a, rc_k));
    let kv = try_opt!(over_g_xl(td, f, a, rg_k, k.t_k, &a.at_k, w.lam, false, 0, rc_k));
    let mut da = sc3_a(&k.sc, bi);
    da.add_scaled(&qv, m1);
    let mut db = sc3_b(&k.sc, bi);
    db.add_scaled(&kv, m1);
    Some((da, db))
}

fn emit_kfd_sc_pair(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    k: &KfState,
    rg_k: &[GoldilocksE],
    rc_k: &[GoldilocksE],
    bi: usize,
) -> bool {
    match build_kfd_sc_pair(f, td, a, k, rg_k, rc_k, bi) {
        Some((da, db)) => lin_pair(f, &da, &db),
        None => false,
    }
}

fn lin_pair(f: &mut HFork, da: &AffForm, db: &AffForm) -> bool {
    if !f.lin(da) {
        return false;
    }
    f.lin(db)
}

fn attn_emit_one_kfd(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    pcl: &[PlaneClaim],
    k: &KfState,
    t_a: u64,
    d_sh: crate::layers::model::AttnShD,
    vf: &mut AffForm,
) -> bool {
    let lgk = a.lgk as usize;
    let l_dh = a.l_dh as usize;
    let l_b = a.l_b as usize;
    let ln_t = a.ln_t as usize;
    let m1 = neg_e(one_e());
    let s = k.s0;
    if !lin_planes(f, td, a, t_a, &pcl[k.claim]) {
        return false;
    }
    let fm = match build_kfd_fm(f, td, a, k.s0, &k.pw, &k.zg, k.t_m) {
        Some(v) => v,
        None => return false,
    };
    if !f.lin(&fm) || !f.lin(&k.sc.row_u) {
        return false;
    }
    let mut ok = true;
    let rg_k = &k.sc.r_chal[..lgk];
    let rc_k = &k.sc.r_chal[(k.sc.r_chal.len() - l_dh)..];
    let mut bi: usize = 0;
    while bi < k.pw.len() && ok {
        ok = emit_kfd_sc_pair(f, td, a, k, rg_k, rc_k, bi);
        bi += 1;
    }
    if !ok {
        return false;
    }
    let lw = sum_pw(&k.pw);
    let l128 = scale_e(128, lw);
    let mut dp = AffForm::slot(s + 5);
    dp.add_scaled(&AffForm::slot(s + 6), m1);
    if k.seg == S_FM {
        dp.c = add_e(dp.c, mul_e(scale_e(d_sh.c_val, lw), ones_of(&k.zs, ln_t)));
    } else {
        dp.c = add_e(dp.c, mul_e(scale_e(d_sh.om, lw), sub_e(one_e(), le_of(&k.zj, &k.zi, l_b))));
    }
    vf.add_scaled(&dp, one_e());
    vf.add_scaled(&AffForm::slot(s), m1);
    vf.c = sub_e(vf.c, l128);
    vf.add_scaled(&AffForm::slot(s + 1), neg_e(e_u64(256)));
    vf.c = sub_e(vf.c, scale_e(256, l128));
    vf.add_scaled(&AffForm::slot(s + 2), e_u64(1u64 << 32));
    vf.add_scaled(&AffForm::slot(s + 3), e_u64(1u64 << 33));
    vf.c = add_e(vf.c, mul_e(l128, e_u64(1u64 << 33)));
    vf.add_scaled(&AffForm::slot(s + 4), e_u64(1u64 << 41));
    true
}

fn attn_emit_kr_and_kfd(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    g1: &crate::layers::lookup_small::HForestRun,
    pcl: &[PlaneClaim],
    kfs: &[KfState],
    t_a: u64,
    kf_forms: &mut [AffForm],
    joined: &mut [u8],
) -> bool {
    let nc = a.calls.len();
    let mut ok = true;
    let mut q: usize = 0;
    while q < nc && ok {
        if slice_eq(a.calls[q].kind.as_bytes(), b"KR") {
            let mut vf = AffForm::zero();
            let mut pi: usize = 0;
            while pi < pcl.len() && ok {
                if pcl[pi].call == q {
                    if !lin_planes(f, td, a, t_a, &pcl[pi]) {
                        ok = false;
                    } else {
                        let lw = sum_pw(&pcl[pi].pw);
                        let mut p0 = AffForm::slot(pcl[pi].s0);
                        p0.c = add_e(p0.c, scale_e(128, lw));
                        let mut p1 = AffForm::slot(pcl[pi].s0 + 1);
                        p1.c = add_e(p1.c, scale_e(128, lw));
                        vf.add_scaled(&p0, one_e());
                        vf.add_scaled(&p1, e_u64(1u64 << 20));
                        vf.add_scaled(&AffForm::slot(pcl[pi].s0 + 2), e_u64(1u64 << 40));
                    }
                }
                pi += 1;
            }
            kf_forms[q] = vf;
            joined[q] += 1;
        }
        q += 1;
    }
    q = 0;
    while q < nc && ok {
        if slice_eq(a.calls[q].kind.as_bytes(), b"KFD") {
            let c = &a.calls[q];
            let d_sh = a.shd(c.sh);
            let mut wall = zero_e();
            let mut pi: usize = 0;
            while pi < c.pcs.len() && ok {
                let pc = &c.pcs[pi];
                let n_hi = (c.spec.n - pc.b) as usize;
                match eq_one_msb(&g1.call_zk[q][..n_hi], pc.off >> pc.b) {
                    Some(ew) => wall = add_e(wall, ew),
                    None => ok = false,
                }
                pi += 1;
            }
            let tau0 = match call_tau0(c) {
                Some(v) => v,
                None => {
                    ok = false;
                    0
                }
            };
            let mut vf = AffForm::constant(scale_e(tau0, sub_e(one_e(), wall)));
            let mut ki2: usize = 0;
            while ki2 < kfs.len() && ok {
                if kfs[ki2].call == q {
                    ok = attn_emit_one_kfd(f, td, a, pcl, &kfs[ki2], t_a, d_sh, &mut vf);
                }
                ki2 += 1;
            }
            kf_forms[q] = vf;
            joined[q] += 1;
        }
        q += 1;
    }
    ok
}

fn build_div_pair(
    f: &HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    wl: &AttnWlState,
    ids: &AttnTabIds,
    rg_e: &[GoldilocksE],
    zc_w: &[GoldilocksE],
    bi: usize,
) -> Option<(AffForm, AffForm)> {
    let m1 = neg_e(one_e());
    let w = wl.pw_w[bi];
    let vz = try_opt!(over_g_sh_v(td, f, a, rg_e, ids.h_e, a.o_zr, 4, a.h_heads, w.lam, 0, w.a));
    let vo = try_opt!(over_g_xl(td, f, a, rg_e, ids.q_o, &a.at_o, w.lam, true, w.a, zc_w));
    let mut da = sc3_a(&wl.sc_e, bi);
    da.add_scaled(&vz, m1);
    let mut db = sc3_b(&wl.sc_e, bi);
    db.add_scaled(&vo, m1);
    Some((da, db))
}

fn emit_div_pair(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    wl: &AttnWlState,
    ids: &AttnTabIds,
    rg_e: &[GoldilocksE],
    zc_w: &[GoldilocksE],
    bi: usize,
) -> bool {
    match build_div_pair(f, td, a, wl, ids, rg_e, zc_w, bi) {
        Some((da, db)) => lin_pair(f, &da, &db),
        None => false,
    }
}

fn build_vp_pair(
    f: &HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    sc: &Degree3SumcheckState,
    gam_p1: GoldilocksE,
    w: Pw,
    t_v: u64,
    pt_v: &[GoldilocksE],
    is_d: bool,
    q_v: u64,
    lgk: usize,
    zc_w: &[GoldilocksE],
    bi: usize,
) -> Option<(AffForm, AffForm)> {
    let m1 = neg_e(one_e());
    let p3 = try_opt!(plane_form(td, f, a, t_v, 3, w.lam, w.a, pt_v, is_d));
    let p4 = try_opt!(plane_form(td, f, a, t_v, 4, w.lam, w.a, pt_v, is_d));
    let vv = try_opt!(over_g_xl(td, f, a, &sc.r_chal[..lgk], q_v, &a.at_v, w.lam, false, 0, zc_w));
    let mut da = sc3_a(sc, bi);
    da.add_scaled(&p3, m1);
    da.c = sub_e(da.c, e_u64(128));
    da.add_scaled(&p4, neg_e(e_u64(256)));
    let mut db = sc3_b(sc, bi);
    db.c = sub_e(db.c, gam_p1);
    db.add_scaled(&vv, m1);
    Some((da, db))
}

fn emit_vp_pair(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    sc: &Degree3SumcheckState,
    gam_p1: GoldilocksE,
    w: Pw,
    t_v: u64,
    pt_v: &[GoldilocksE],
    is_d: bool,
    q_v: u64,
    lgk: usize,
    zc_w: &[GoldilocksE],
    bi: usize,
) -> bool {
    match build_vp_pair(f, td, a, sc, gam_p1, w, t_v, pt_v, is_d, q_v, lgk, zc_w, bi) {
        Some((da, db)) => lin_pair(f, &da, &db),
        None => false,
    }
}

fn attn_emit_division_part1(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    wl: &AttnWlState,
    ids: &AttnTabIds,
) -> bool {
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let m1 = neg_e(one_e());
    let zg_w = &wl.z_w[1..(1 + lgk)];
    let zc_w = &wl.z_w[(1 + lgk + lt)..];
    let zg_x = &wl.z_x[..lgk];
    let zg_h = &wl.z_h[..lgk];
    let zc_h = &wl.z_h[(lgk + lt)..];
    let (s_zc, s_rh, s_rhp) = (wl.s5 + 2, wl.s5 + 3, wl.s5 + 4);
    let ten_rh = TenAt { off: a.o_rh, nl: 1, cnt: a.lam, j_len: a.dq };
    let ten_rhp = TenAt { off: a.o_rhp, nl: 1, cnt: a.lam, j_len: a.dq };
    let mut zc_f = AffForm::slot(s_zc);
    let mut rh_f = AffForm::slot(s_rh);
    let mut rhp_f = AffForm::slot(s_rhp);
    let mut r2_f = AffForm::slot(wl.s5h);
    let mut r2p_f = AffForm::slot(wl.s5h + 1);
    let mut ok = true;
    let mut wi: usize = 0;
    while wi < wl.pw_w.len() && ok {
        let w = wl.pw_w[wi];
        match (
            over_g_sh_v(td, f, a, zg_w, ids.h_w, a.o_zr, 4, a.h_heads, w.lam, 0, w.a),
            over_g_xl(td, f, a, zg_w, ids.t_o, &ten_rh, w.lam, true, w.a, zc_w),
            over_g_xl(td, f, a, zg_w, ids.t_o, &ten_rhp, w.lam, true, w.a, zc_w),
        ) {
            (Some(vz), Some(vrh), Some(vrhp)) => {
                zc_f.add_scaled(&vz, mul_e(m1, w.wp));
                rh_f.add_scaled(&vrh, mul_e(m1, w.wp));
                rhp_f.add_scaled(&vrhp, mul_e(m1, w.wp));
            }
            _ => ok = false,
        }
        wi += 1;
    }
    wi = 0;
    while wi < wl.pw_h.len() && ok {
        let w = wl.pw_h[wi];
        match (
            over_g_xl(td, f, a, zg_h, ids.t_o, &ten_rh, w.lam, true, w.a, zc_h),
            over_g_xl(td, f, a, zg_h, ids.t_o, &ten_rhp, w.lam, true, w.a, zc_h),
        ) {
            (Some(vrh), Some(vrhp)) => {
                r2_f.add_scaled(&vrh, mul_e(m1, w.wp));
                r2p_f.add_scaled(&vrhp, mul_e(m1, w.wp));
            }
            _ => ok = false,
        }
        wi += 1;
    }
    if !ok { return false; }
    if !f.lin(&zc_f) { return false; }
    if !f.lin(&rh_f) { return false; }
    if !f.lin(&rhp_f) { return false; }
    let mut k: usize = 0;
    while k < lt && ok {
        let mut fib = AffForm::slot(wl.s_ib + (k as u32));
        let mut wxi: usize = 0;
        while wxi < wl.pw_x.len() && ok {
            let w = wl.pw_x[wxi];
            match over_g_sh_v(td, f, a, zg_x, ids.h_x, a.o_ib, 1, (lt as u64) * a.h_heads, w.lam, (k as u64) * a.h_heads, w.a) {
                Some(vib) => fib.add_scaled(&vib, mul_e(m1, w.wp)),
                None => ok = false,
            }
            wxi += 1;
        }
        if ok {
            ok = f.lin(&fib);
        }
        k += 1;
    }
    if !ok { return false; }
    if !f.lin(&r2_f) { return false; }
    f.lin(&r2p_f)
}

fn attn_emit_division(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    wl: &AttnWlState,
    ids: &AttnTabIds,
    kf_forms: &mut [AffForm],
    joined: &mut [u8],
) -> bool {
    if !attn_emit_division_part1(f, td, a, wl, ids) {
        return false;
    }
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let np = (a.lam * a.ha) as usize;
    let m1 = neg_e(one_e());
    let zsl = wl.z_w[0];
    let zc_w = &wl.z_w[(1 + lgk + lt)..];
    let zi_x = &wl.z_x[lgk..(lgk + lt)];
    let (s_acc, s_zo, s_zc, s_rh, s_rhp) = (wl.s5, wl.s5 + 1, wl.s5 + 2, wl.s5 + 3, wl.s5 + 4);
    let lw_w = sum_pw(&wl.pw_w);
    let lw_x = sum_pw(&wl.pw_x);
    let lw_h = sum_pw(&wl.pw_h);
    let mut rem = AffForm::slot(s_acc).scale(e_u64(2));
    rem.add_scaled(&AffForm::slot(s_zc), one_e());
    rem.add_scaled(&AffForm::slot(s_zo), neg_e(e_u64(2)));
    let mut ib_f = AffForm::zero();
    let mut k: usize = 0;
    while k < lt { ib_f.add_scaled(&AffForm::slot(wl.s_ib + (k as u32)), e_u64(1u64 << k)); k += 1; }
    let mut tw0 = rem.clone();
    tw0.add_scaled(&AffForm::slot(s_rh), neg_e(e_u64(65536)));
    tw0.c = sub_e(tw0.c, scale_e(65536, scale_e(128, lw_w)));
    let mut tw1 = AffForm::slot(s_zc).scale(e_u64(2));
    tw1.c = sub_e(tw1.c, lw_w);
    tw1.add_scaled(&rem, m1);
    tw1.add_scaled(&AffForm::slot(s_rhp), neg_e(e_u64(65536)));
    tw1.c = sub_e(tw1.c, scale_e(65536, scale_e(128, lw_w)));
    let mut t_wl = tw0.scale(sub_e(one_e(), zsl));
    t_wl.add_scaled(&tw1, zsl);
    let mut t_ix = AffForm::constant(mul_e(lw_x, id_of(zi_x, lt)));
    t_ix.add_scaled(&ib_f, m1);
    t_ix = t_ix.scale(e_u64(1u64 << (16 - lt)));
    let mut q: usize = 0;
    while q < a.calls.len() {
        if slice_eq(a.calls[q].kind.as_bytes(), b"R16") {
            let mut vf = AffForm::zero();
            if call_holds(&a.calls[q], S_WL) { vf.add_scaled(&t_wl, one_e()); }
            if call_holds(&a.calls[q], S_IX) { vf.add_scaled(&t_ix, one_e()); }
            kf_forms[q] = vf;
            joined[q] += 1;
        }
        q += 1;
    }
    let mut wh_f = AffForm::slot(wl.s5h);
    wh_f.c = add_e(wh_f.c, scale_e(128, lw_h));
    wh_f.add_scaled(&AffForm::slot(wl.s5h + 1), e_u64(1u64 << 20));
    wh_f.c = add_e(wh_f.c, mul_e(scale_e(128, lw_h), e_u64(1u64 << 20)));
    kf_forms[wl.q_wh] = wh_f;
    joined[wl.q_wh] += 1;

    if !f.lin(&wl.sc_e.row_u) {
        return false;
    }
    let rg_e = &wl.sc_e.r_chal[..lgk];
    let mut ok = true;
    let mut bi: usize = 0;
    while bi < np && ok {
        if !emit_div_pair(f, td, a, wl, ids, rg_e, zc_w, bi) {
            ok = false;
        }
        bi += 1;
    }
    ok
}

fn attn_emit_join_and_vp(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    g1: &mut crate::layers::lookup_small::HForestRun,
    weighed: &[Vec<u8>],
    wl: &AttnWlState,
    ids: &AttnTabIds,
    kf_forms: &[AffForm],
    joined: &[u8],
) -> bool {
    let nc = a.calls.len();
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let np = (a.lam * a.ha) as usize;
    let m1 = neg_e(one_e());
    let zc_w = &wl.z_w[(1 + lgk + lt)..];
    let mut ok = true;
    let mut q: usize = 0;
    while q < nc && ok {
        if joined[q] != 1 { ok = false; }
        q += 1;
    }
    let mut laid: Vec<u64> = Vec::new();
    let mut li: usize = 0;
    while li < (g1.shape.nt as usize) { laid.push(0); li += 1; }
    q = 0;
    while q < nc && ok {
        if !slice_eq(a.calls[q].kind.as_bytes(), b"KFD") {
            match call_tau0(&a.calls[q]) {
                Some(v) => {
                    if v != 0 {
                        ok = false;
                    }
                }
                None => ok = false,
            }
        }
        let mut upto: u64 = 0;
        let mut pi: usize = 0;
        while pi < a.calls[q].pcs.len() && ok {
            let pc_off = a.calls[q].pcs[pi].off;
            let pc_b = a.calls[q].pcs[pi].b;
            if weighed[q][pi] == 0 {
                match forest_pub_run(&g1.shape, &mut laid, q, pc_off, 1u64 << pc_b) {
                    Ok(_) => {}
                    Err(_) => ok = false,
                }
            } else {
                let end = pc_off + (1u64 << pc_b);
                if end > upto { upto = end; }
            }
            pi += 1;
        }
        let spec_n = a.calls[q].spec.n;
        if ok {
            match forest_pub_run(&g1.shape, &mut laid, q, upto, (1u64 << spec_n) - upto) {
                Ok(_) => {}
                Err(_) => ok = false,
            }
        }
        q += 1;
    }
    if !ok || !forest_padding_laid(g1, &laid) {
        return false;
    }
    let join_f = match forest_join(g1, kf_forms) { Some(v) => v, None => return false };
    let mut c6 = AffForm::slot(wl.s_cl);
    c6.add_scaled(&AffForm::slot(wl.s_cl + 1), one_e());
    c6.add_scaled(&AffForm::slot(wl.s5), m1);
    c6.add_scaled(&AffForm::slot(wl.s5 + 2), neg_e(wl.gam_p[1]));
    if !f.lin(&join_f) || !f.lin(&c6) || !f.lin(&wl.vpm.row_u) {
        return false;
    }
    let mut bi: usize = 0;
    while bi < np && ok {
        let w = wl.pw_w[bi];
        if !emit_vp_pair(f, td, a, &wl.vpm, wl.gam_p[1], w, ids.t_vm, &ids.pt_m, false, ids.q_vm, lgk, zc_w, bi) {
            ok = false;
        }
        bi += 1;
    }
    if !ok || !f.lin(&wl.vpd.row_u) {
        return false;
    }
    bi = 0;
    while bi < np && ok {
        let w = wl.pw_w[bi];
        if !emit_vp_pair(f, td, a, &wl.vpd, wl.gam_p[1], w, ids.t_vd, &ids.pt_d, true, ids.q_vd, lgk, zc_w, bi) {
            ok = false;
        }
        bi += 1;
    }
    ok
}

fn attn_emit_max_and_bits(
    f: &mut HFork,
    td: &AttnTabDir,
    a: &AttnShape,
    mx: &AttnMaxState,
    ids: &AttnTabIds,
) -> bool {
    let lt = a.lt as usize;
    let lgk = a.lgk as usize;
    let np = (a.lam * a.ha) as usize;
    let m1 = neg_e(one_e());
    let tg = &mx.points[0..lgk];
    let rg = &mx.sc_f.r_chal[lt..(lt + lgk)];
    let rc = &mx.sc_f.r_chal[(lt + lgk)..];
    let pg = &mx.scd.r_chal[lt..(lt + lgk)];
    let s_kc = mx.scd.s_end;
    let rg2 = &mx.sc_h.r_chal[lt..(lt + lgk)];
    let rk = &mx.sc_h.r_chal[(lt + lgk)..];

    let mut ok = true;
    let mut bi: usize = 0;
    while bi < np && ok {
        let lam = (bi as u64) / a.ha;
        let ha_i = (bi as u64) % a.ha;
        match over_g_sh_v(td, f, a, tg, ids.h_t, a.o_mr, 4, a.h_heads, lam, 0, ha_i) {
            Some(mv) => {
                let mut dm = AffForm::slot(mx.s_m6 + (bi as u32));
                dm.add_scaled(&mv, m1);
                ok = f.lin(&dm);
            }
            None => ok = false,
        }
        bi += 1;
    }
    if !ok || !f.lin(&mx.sc_f.row_u) {
        return false;
    }
    bi = 0;
    while bi < np && ok {
        let lam = (bi as u64) / a.ha;
        let ha_i = (bi as u64) % a.ha;
        match over_g_xl(td, f, a, rg, ids.q_f, &a.at_q, lam, true, ha_i, rc) {
            Some(qv) => {
                let mut da = sc3_a(&mx.sc_f, bi);
                da.add_scaled(&qv, m1);
                ok = f.lin(&da);
            }
            None => ok = false,
        }
        bi += 1;
    }
    if !ok || !f.lin(&mx.scd.row_u) {
        return false;
    }
    let mut lam: u64 = 0;
    while lam < a.lam && ok {
        match over_g_xl(td, f, a, pg, ids.q_kx, &a.at_k, lam, false, 0, rc) {
            Some(kv) => {
                let mut dk = AffForm::slot(s_kc + (lam as u32));
                dk.add_scaled(&kv, m1);
                ok = f.lin(&dk);
            }
            None => ok = false,
        }
        lam += 1;
    }
    bi = 0;
    while bi < np && ok {
        let lam_b = (bi as u64) / a.ha;
        let ha_i = (bi as u64) % a.ha;
        let mut k: usize = 0;
        while k < lt && ok {
            match over_g_sh_v(td, f, a, pg, ids.h_pi, a.o_ib, 1, (lt as u64) * a.h_heads, lam_b, (k as u64) * a.h_heads, ha_i) {
                Some(ibv) => {
                    let mut di = AffForm::slot(s_kc + ((a.lam as usize) + bi * lt + k) as u32);
                    di.add_scaled(&ibv, m1);
                    ok = f.lin(&di);
                }
                None => ok = false,
            }
            k += 1;
        }
        bi += 1;
    }
    if !ok || !f.lin(&mx.sc_h.row_u) {
        return false;
    }
    let ek = eq_tab_msb(rk);
    bi = 0;
    while bi < np && ok {
        let lam_b = (bi as u64) / a.ha;
        let ha_i = (bi as u64) % a.ha;
        let mut diff_ba = sc3_b(&mx.sc_h, bi);
        diff_ba.add_scaled(&sc3_a(&mx.sc_h, bi), m1);
        diff_ba.c = add_e(diff_ba.c, one_e());
        ok = f.lin(&diff_ba);
        let mut fa = sc3_a(&mx.sc_h, bi);
        let mut k: usize = 0;
        while k < lt && ok {
            match over_g_sh_v(td, f, a, rg2, ids.h_r2, a.o_ib, 1, (lt as u64) * a.h_heads, lam_b, (k as u64) * a.h_heads, ha_i) {
                Some(ibv) => fa.add_scaled(&ibv, mul_e(m1, ek[k])),
                None => ok = false,
            }
            k += 1;
        }
        ok = ok && f.lin(&fa);
        bi += 1;
    }
    ok
}

fn attn_emit_planes_and_finish(
    ap: &AttentionPlan,
    a: &AttnShape,
    f: &mut HFork,
    t2: &mut Tail2,
    tl: &mut HTailF2,
    td: &AttnTabDir,
    g1: &mut crate::layers::lookup_small::HForestRun,
    ids: &AttnTabIds,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut b0_v: Vec<AffForm> = Vec::new();
    let mut b1_v: Vec<AffForm> = Vec::new();
    let mut bp_v: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut col: u64 = 0;
    while col < a.kb_a && ok {
        match (td.u3_at(f, ids.t_bit0, col), td.u3_at(f, ids.t_bit1, col), td.u3_at(f, ids.t_pin, col)) {
            (Some(a0), Some(a1), Some(ap_f)) => { b0_v.push(a0); b1_v.push(a1); bp_v.push(ap_f); }
            _ => ok = false,
        }
        col += 1;
    }
    if !ok
        || !forest_plane_lins_from_forms(f, g1, a.lmb, &b0_v, &b1_v, &bp_v)
        || !g1.is_settled()
        || !tl.objects(f, &td.fun)
    {
        v.ch.refuse(r);
        return false;
    }
    let mut ok_ls = true;
    let mut sj: usize = 0;
    while sj < ap.n_msg && ok_ls {
        if f.ls[sj].is_zero() { ok_ls = false; }
        sj += 1;
    }
    if !ok_ls || !tl.coefficients(f) {
        v.ch.refuse(r);
        return false;
    }
    let eq_laid = match tl.equations_laid_f() {
        Some(e) => e,
        None => { v.ch.refuse(r); return false; }
    };
    if !door_h(f, t2, seg, check, v, r, eq_laid, &[]) {
        return false;
    }
    if f.n_claim != f.plan_claims || !f.kap_all_taken() || (f.n_claim as usize) != ap.n_lin {
        v.ch.refuse(r);
        return false;
    }
    true
}

// ---- Main A_g verifier (vf_attention_check.h::run) ----

pub fn run_attention_group(
    ap: &AttentionPlan,
    a: &AttnShape,
    lidb: u32,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut f = HFork::empty();
    f.trees = ap.fp.trees.clone();
    let mut t2 = ap.tp.clone();
    t2_fill_l(&mut f, &t2);
    let mut tl = ap.tl.clone();
    let i_u3 = tl.ix.u[2] as u32;
    if !f.init_slots(ap.ns) {
        v.ch.refuse(r);
        return false;
    }
    let mut slot: u32 = 0;
    let (mut g1, mut weighed, pcl, mut kfs) = match attn_read_kr_and_kfd(a, lidb, &mut f, v, r, &mut slot) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let wl = match attn_read_wl_and_vp(a, &g1, &mut weighed, &mut f, v, r, &mut slot) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let mx = match attn_read_max_and_bits(a, &mut f, v, r, &mut slot) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let u3_arr = [i_u3 as i32];
    if !root_in_h(&mut f, seg, check, v, r, &u3_arr) {
        v.ch.refuse(r);
        return false;
    }
    let mats_snap = tl.mats.clone();
    let (td, ids) = match attn_build_u3_tables(ap, a, &mats_snap, i_u3, &g1, &pcl, &mut kfs, &wl, &mx) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    if !tl.transcript(&mut f, seg, check, v, r, &mut slot) {
        v.ch.refuse(r);
        return false;
    }
    f.plan_claims = ap.n_lin as u32;
    if slot != (ap.n_msg as u32) || !t2_batch(&mut f, &mut t2, seg, check, &mut v.ch, r, slot) {
        v.ch.refuse(r);
        return false;
    }
    if !forest_objects(&mut f, &mut g1) {
        v.ch.refuse(r);
        return false;
    }
    let nc = a.calls.len();
    let mut kf_forms: Vec<AffForm> = Vec::new();
    let mut joined: Vec<u8> = Vec::new();
    let mut ii_j: usize = 0;
    while ii_j < nc { kf_forms.push(AffForm::zero()); joined.push(0); ii_j += 1; }
    if !attn_emit_kr_and_kfd(&mut f, &td, a, &g1, &pcl, &kfs, ids.t_a, &mut kf_forms, &mut joined)
        || !attn_emit_division(&mut f, &td, a, &wl, &ids, &mut kf_forms, &mut joined)
        || !attn_emit_join_and_vp(&mut f, &td, a, &mut g1, &weighed, &wl, &ids, &kf_forms, &joined)
        || !attn_emit_max_and_bits(&mut f, &td, a, &mx, &ids)
    {
        v.ch.refuse(r);
        return false;
    }
    attn_emit_planes_and_finish(ap, a, &mut f, &mut t2, &mut tl, &td, &mut g1, &ids, seg, check, v, r)
}
