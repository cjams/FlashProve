//! Output-head sub-proof `H` planner and verifier (`vf_output_head_plan.inc`,
//! `vf_output_head_check.inc`, `prover/head/plan_rounds.h`).
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::ArrayName;
use crate::field::{
    add_e, ceil_log2, inv_e, mul_e, neg_e, one_e, scale_e, sub_e, zero_e, GoldilocksE,
};
use crate::iop::context::VerifierContext;
use crate::iop::lookup::{forest_elems, forest_lins, forest_phi_b, forest_phi_p, ForestShape};
use crate::iop::psc::AffForm;
use crate::iop::sumcheck::RoundForm;
use crate::layers::group::LayerPlan;
use crate::layers::lookup_small::{
    door_h, eq_low, forest_join, forest_objects, forest_pad_planned, forest_padding_laid,
    forest_plan_rounds, forest_plane_lins_from_forms, root_in_h, t2_batch, t2_fill_l, t2_plan,
    t2_same_shape, u_ent, HFun, HTailF2, LinkCtx, T2Foreign, TMat, Tail2,
};
use crate::layers::model::{
    call_d_tau0, cut_last, hi_tab, last_of, long_phi, long_point, slice_eq, ten_cell, CallD,
    HeadLay, Lay, ModelHdr,
};
use crate::layers::req_frame::ChainCheck;
use crate::layers::subproof::{
    build_row4, build_row5, e_u64, layer_object, layer_slots, led_carry5, led_lines, led_lines4,
    led_lines5, led_mu, led_no, led_np, led_nr, led_nrh, led_ns, led_products5, ledg_len,
    ledg_offset, order_default, psc_ends, psc_row, read_product_level_rounds, round_in, tr_batch,
    tr_point, tsc_in, tsc_rounds, tsc_slots, ws_fork_end, ws_fork_lin, ws_fork_slots, HFork,
    WsForkOut, BIGH, EXC,
};
use crate::layers::weights::{eq_tab_msb, WsClaim, WsFac, WsLay};
use crate::numbers::{plan_bat_sigma, plan_line, plan_psc, plan_zero, Plan, PscSize, RoundName};
use crate::params::{ModelPolicy, Setting};
use crate::plan::Scope;
use crate::reader::SliceReader;

// ---- Round planning (prover/head/plan_rounds.h) ----

fn repeat_u32(val: u32, n: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        out.push(val);
        i += 1;
    }
    out
}

fn plan_token_sum(p: &mut Plan, lt: u32, shown: u32, deg_y: u32, more: u32) {
    p.send_scalars(1);
    let x = PscSize {
        degree: repeat_u32(3, (lt + more) as usize),
        degree_y: deg_y,
        values: shown,
        with_y: true,
    };
    plan_psc(p, &x);
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HeadRoundsSpec {
    pub lt: u32,
    pub l_pd: u32,
    pub lk_w: u32,
    pub sums: u32,
    pub products: u32,
    pub row_values: u32,
    pub rows: u64,
}

pub fn plan_head_own(p: &mut Plan, x: &HeadRoundsSpec) {
    plan_zero(p, x.lt);
    p.send_scalars(x.sums as u64);
    plan_bat_sigma(p, x.sums as u64);
    let layer = PscSize {
        degree: repeat_u32(3, (x.l_pd + x.lt) as usize),
        degree_y: 2,
        values: 2,
        with_y: true,
    };
    plan_psc(p, &layer);
    plan_line(p);
    p.send_scalars(x.products as u64);
    plan_bat_sigma(p, x.products as u64);
    plan_token_sum(p, x.lt, x.row_values, 2, 0);
    plan_token_sum(p, x.lt, 2, 2, 0);
    plan_token_sum(p, x.lt, 2, 2, x.l_pd);
}

pub fn plan_head_end(p: &mut Plan, x: &HeadRoundsSpec) {
    plan_bat_sigma(p, 1);
    let merge = PscSize {
        degree: repeat_u32(3, x.lk_w as usize),
        degree_y: 1,
        values: 1,
        with_y: true,
    };
    plan_psc(p, &merge);
    plan_bat_sigma(p, x.rows);
}

// ---- HeadPlan (HPlanH2 in vf_output_head_plan.inc) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HeadPlan {
    pub tl: HTailF2,
    pub fp: HFork,
    pub tp: Tail2,
    pub n_u: [u64; 3],
    pub ns: u32,
    pub n_msg: usize,
    pub n_lin: usize,
    pub ncl: usize,
    pub lam_s: u32,
    pub own: HeadRoundsSpec,
}

pub fn plan_output_head(
    h: &ModelHdr,
    mp: &ModelPolicy,
    y: &Lay,
    hl: &HeadLay,
    last_group: &LayerPlan,
    i_xo: usize,
    n_gr: u64,
    hb: u32,
    stated_hb: u32,
    lk_w: u32,
) -> Option<HeadPlan> {
    if ceil_log2(h.vocab) > lk_w {
        return None;
    }
    let gid_h = 1 + n_gr;
    let mut mats: Vec<TMat> = Vec::new();
    let mut p: u64 = 0;
    while p < (h.nhf as u64) {
        mats.push(TMat::own(
            ArrayName::from_bytes(b"hf"),
            hl.m,
            hl.k,
            gid_h * 256 + (mats.len() as u64),
        ));
        p += 1;
    }
    mats.push(TMat::own(
        ArrayName::from_bytes(b"hd"),
        hl.m_d,
        hl.k_d,
        gid_h * 256 + (mats.len() as u64),
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"hr"),
        hl.m_r,
        hl.k_r,
        gid_h * 256 + (mats.len() as u64),
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"bH"),
        1u64 << h.lmb_h,
        hl.kb,
        gid_h * 256 + (mats.len() as u64),
    ));
    let mut m_xl = TMat::own(
        ArrayName::from_bytes(b"xbL"),
        y.mxb,
        y.kxb,
        last_group.tl.mats[i_xo].a_id,
    );
    m_xl.kind = 1;
    m_xl.foreign = 0;
    m_xl.tt_off = 0;
    mats.push(m_xl);

    let mut tx_of: Vec<i32> = Vec::new();
    let mut ti: usize = 0;
    while ti < mats.len() {
        tx_of.push(-1);
        ti += 1;
    }
    let mut ft: Vec<T2Foreign> = Vec::new();
    ft.push(T2Foreign {
        name: ArrayName::from_bytes(b"PXf0"),
        k_cols: y.kxb,
        a: 2,
        m: y.mxb,
        wp: 0,
    });
    let has_u = [false, false, true, false];
    let mut tl = HTailF2::empty();
    let lidb = if mp.lidb_seen { mp.lidb } else { 20 };
    if !tl.shape(mats, &tx_of, ft, has_u, h.tau, lidb) {
        return None;
    }

    let l_pd = y.l_pd;
    let mu_vh = (l_pd + h.lt) as usize;
    if mu_vh < 9 {
        return None;
    }
    let limbs = mp.residual_stream_limbs;
    let ns_l = led_ns(limbs) as u64;
    let np_l = led_np(limbs) as u64;
    let no_l = led_no(limbs) as u64;
    let lines_l = led_lines(limbs) as u64;

    let msg: u64 = try_opt!(forest_elems(&hl.fs_shape))
        + try_opt!(tl.small_elems())
        + ns_l
        + layer_slots(mu_vh)
        + np_l
        + try_opt!(tsc_slots(h.lt, no_l, 2, 0))
        + try_opt!(tsc_slots(h.lt, 2, 2, 0))
        + try_opt!(tsc_slots(h.lt, 2, 2, l_pd))
        + try_opt!(ws_fork_slots(lk_w));
    if msg >= (1u64 << 30) {
        return None;
    }

    let gs_x = y.kxb * (y.mxb >> h.la);
    let nhf_z: u64 = 2;
    let n_u2 = nhf_z * ((hl.filled * y.t_len) >> h.la)
        + 2 * gs_x
        + 2 * hl.fill_d
        + 6 * hl.fill_r
        + 3 * hl.kb;
    let n_u = [0u64, 0u64, n_u2];
    let reads_h = (nhf_z * (h.nhf as u64) * (hl.m >> h.la)
        + 2 * (hl.m_d >> h.lt)
        + 6 * (hl.m_r >> h.lt)
        + 3
        + 2 * (y.mxb >> h.la)) as usize;
    let n_lin_u64: u64 = (forest_lins(&hl.fs_shape) as u64)
        + 3
        + (1 + 1 + no_l + ns_l + lines_l)
        + 3
        + 1
        + 4
        + 3
        + 2
        + 1
        + (tl.lins(reads_h) as u64);
    let rows_batched = n_lin_u64 + tl.equations_f(reads_h);

    let mut fp = HFork::empty();
    let mut tp = Tail2::empty();
    if !tl.add_trees(&mut fp, &mut tp, n_u, &[], hb, stated_hb) {
        return None;
    }
    if tp.nt.len() != 1 + tl.pk_mat.len() + 2 + 1 {
        return None;
    }
    if !t2_plan(&fp, &mut tp) {
        return None;
    }
    if last_group.tl.ix.tx.len() == 0 {
        return None;
    }
    let last_tx = last_group.tl.ix.tx[last_group.tl.ix.tx.len() - 1] as usize;
    let my_ft = tl.ix.ft[0] as usize;
    if !t2_same_shape(
        &last_group.tp.nt[last_tx],
        &last_group.fp.trees[last_tx],
        &tp.nt[my_ft],
        &fp.trees[my_ft],
    ) {
        return None;
    }
    let root_idx = (last_group.tl.pk_mat.len() + last_group.tl.ix.tx.len() - 1) as i32;
    if !tl.border_means(0, (n_gr - 1) as i32, root_idx) {
        return None;
    }
    let owner_stream = try_opt!(last_group.tl.own_entry_by_name(b"xbO"));
    if !owner_stream.matches(&tl.pl_for[0]) {
        return None;
    }
    fp.trim_l();
    let own = HeadRoundsSpec {
        lt: h.lt,
        l_pd,
        lk_w,
        sums: ns_l as u32,
        products: np_l as u32,
        row_values: no_l as u32,
        rows: rows_batched,
    };
    Some(HeadPlan {
        tl,
        fp,
        tp,
        n_u,
        ns: msg as u32,
        n_msg: msg as usize,
        n_lin: n_lin_u64 as usize,
        ncl: 1,
        lam_s: l_pd,
        own,
    })
}

pub fn plan_head_moments(hp: &HeadPlan, fo: &ForestShape, set: &Setting) -> Vec<Plan> {
    let mut out: Vec<Plan> = Vec::new();
    let mut m0 = Plan::new(*set, Scope::Request);
    forest_plan_rounds(&mut m0, fo);
    plan_head_own(&mut m0, &hp.own);
    out.push(m0);

    let mut m1 = Plan::new(*set, Scope::Request);
    hp.tl.plan_rounds(&mut m1, 0);
    out.push(m1);

    let mut m2 = Plan::new(*set, Scope::Request);
    hp.tl.plan_rounds(&mut m2, 1);
    plan_head_end(&mut m2, &hp.own);
    out.push(m2);
    out
}

// ---- Head U3 table directory ----

const HT_HF_Z: usize = 0;
const HT_HF_PHIZ: usize = 1;
const HT_XBL_ZV: usize = 2;
const HT_XBL_YN: usize = 3;
const HT_HD_ZTFC: usize = 4;
const HT_HD_RH: usize = 5;
const HT_HR_ZTROW: usize = 6;
const HT_HR_PV: usize = 7;
const HT_HR_RTV: usize = 8;
const HT_HR_RTN: usize = 9;
const HT_HR_PHIC: usize = 10;
const HT_HR_RHOC: usize = 11;
const HT_BH_0: usize = 12;
const HT_BH_1: usize = 13;
const HT_BH_P: usize = 14;
const HT_COUNT: usize = 15;

struct HeadTabDir {
    fun: Vec<HFun>,
    starts: [u64; HT_COUNT],
    lens: [u64; HT_COUNT],
    p: u64,
    i_u3: u32,
}

impl HeadTabDir {
    fn new(i_u3: u32) -> Self {
        HeadTabDir {
            fun: Vec::new(),
            starts: [0u64; HT_COUNT],
            lens: [0u64; HT_COUNT],
            p: 0,
            i_u3,
        }
    }

    fn add_fun(
        &mut self,
        mats: &[TMat],
        m0: usize,
        parts: u64,
        lf: u64,
        phi: Vec<GoldilocksE>,
        slot_id: usize,
    ) -> bool {
        let first = self.p;
        let mut q: u64 = 0;
        while q < parts {
            let m = &mats[m0 + (q as usize)];
            if lf == 0 || (m.m % lf) != 0 {
                return false;
            }
            self.fun.push(HFun {
                m_idx: (m0 + (q as usize)) as i32,
                l_len: lf,
                phi: phi.clone(),
                tree: 2,
                at: self.p,
            });
            self.p += m.k * (m.m / lf);
            q += 1;
        }
        if self.p == first {
            return false;
        }
        self.starts[slot_id] = first;
        self.lens[slot_id] = self.p - first;
        true
    }

    fn u3_at(&self, f: &HFork, slot_id: usize, i: u64) -> Option<AffForm> {
        if i >= self.lens[slot_id] {
            return None;
        }
        u_ent(f, self.i_u3, self.starts[slot_id] + i)
    }
}

fn find_head_call_in(segs: &[crate::layers::model::SegD], target: ArrayName) -> Option<usize> {
    let mut found_idx: usize = usize::MAX;
    let mut si: usize = 0;
    while si < segs.len() && found_idx == usize::MAX {
        let nm = segs[si].name;
        if nm.eq_name(&target) {
            found_idx = si;
        }
        si += 1;
    }
    if found_idx == usize::MAX {
        None
    } else {
        Some(found_idx)
    }
}

fn find_head_call(calls: &[CallD], sn: &[u8]) -> Option<(usize, usize)> {
    let target = ArrayName::from_bytes(sn);
    let mut found: Option<(usize, usize)> = None;
    let mut qi: usize = 0;
    while qi < calls.len() && found.is_none() {
        if let Some(si) = find_head_call_in(&calls[qi].segs, target) {
            found = Some((qi, si));
        }
        qi += 1;
    }
    found
}

fn head_ew_of(calls: &[CallD], call_zk: &[Vec<GoldilocksE>], sn: &[u8]) -> Option<Vec<GoldilocksE>> {
    let (qi, si) = try_opt!(find_head_call(calls, sn));
    let c = &calls[qi];
    let e = eq_tab_msb(&call_zk[qi][..(c.l_j as usize)]);
    let s = &c.segs[si];
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut x: usize = 0;
    while x < (s.n as usize) {
        w.push(e[s.pos[x] as usize]);
        x += 1;
    }
    Some(w)
}

fn head_ewh_of(
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ls: u32,
    s2: u64,
    sn: &[u8],
) -> Option<Vec<GoldilocksE>> {
    let (qi, si) = try_opt!(find_head_call(calls, sn));
    let c = &calls[qi];
    let (hi, _lo) = try_opt!(cut_last(&call_zk[qi][..(c.l_j as usize)], ls as usize));
    let e = eq_tab_msb(hi);
    let s = &c.segs[si];
    let n_blks = (s.n / s2) as usize;
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut xh: usize = 0;
    while xh < n_blks {
        w.push(e[(s.pos[(s2 as usize) * xh] / s2) as usize]);
        xh += 1;
    }
    Some(w)
}

fn head_sl(
    td: &HeadTabDir,
    f: &HFork,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ls: u32,
    s2: u64,
    sn: &[u8],
    off: u64,
    nl: u64,
    j_len: u64,
) -> Option<AffForm> {
    let wh = try_opt!(head_ewh_of(calls, call_zk, ls, s2, sn));
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut xh: usize = 0;
    while xh < wh.len() && ok {
        let mut sc: u64 = 1;
        let mut l: u64 = 0;
        while l < nl && ok {
            match td.u3_at(f, HT_HF_Z, (off + l * j_len) / s2 + (xh as u64)) {
                Some(ent) => {
                    s.add_scaled(&ent, scale_e(sc, wh[xh]));
                    sc *= 256;
                }
                None => ok = false,
            }
            l += 1;
        }
        xh += 1;
    }
    if ok { Some(s) } else { None }
}

fn head_gap_at(
    td: &HeadTabDir,
    f: &HFork,
    limbs: u32,
    tab_id: usize,
    idx: usize,
    wsum: GoldilocksE,
) -> Option<AffForm> {
    let o = (led_nr(limbs) as u64) + (ledg_offset(idx) as u64);
    let len = ledg_len(idx) as u64;
    let mut s = AffForm::zero();
    let mut sc: u64 = 1;
    let mut ok = true;
    let mut l: u64 = 0;
    while l < len && ok {
        match td.u3_at(f, tab_id, o + l) {
            Some(mut cell) => {
                cell.c = add_e(cell.c, scale_e(128, wsum));
                s.add_scaled(&cell, e_u64(sc));
                sc *= 256;
            }
            None => ok = false,
        }
        l += 1;
    }
    if ok { Some(s) } else { None }
}

fn head_row4_at(td: &HeadTabDir, f: &HFork, tab_id: usize) -> Option<crate::layers::subproof::Row4Aff> {
    let mut raw: Vec<AffForm> = Vec::new();
    let mut j: u64 = 0;
    while j < 74 {
        raw.push(try_opt!(td.u3_at(f, tab_id, j)));
        j += 1;
    }
    build_row4(&raw)
}

fn head_row5_at(td: &HeadTabDir, f: &HFork, tab_id: usize) -> Option<crate::layers::subproof::Row5Aff> {
    let mut raw: Vec<AffForm> = Vec::new();
    let mut j: u64 = 0;
    while j < 99 {
        raw.push(try_opt!(td.u3_at(f, tab_id, j)));
        j += 1;
    }
    build_row5(&raw)
}

fn head_on_sum(h_on: &[u8], pt: &[GoldilocksE]) -> GoldilocksE {
    let e = eq_tab_msb(pt);
    let mut s = zero_e();
    let mut t: usize = 0;
    while t < h_on.len() {
        if h_on[t] != 0 {
            s = add_e(s, e[t]);
        }
        t += 1;
    }
    s
}

fn head_place_term(ew: &[GoldilocksE], et: &[GoldilocksE], h_on: &[u8], win: &[u32], vv: usize) -> GoldilocksE {
    let mut pre: Vec<GoldilocksE> = Vec::new();
    pre.push(zero_e());
    let mut v: usize = 1;
    while v < vv {
        let prev = pre[v - 1];
        pre.push(add_e(prev, ew[v - 1]));
        v += 1;
    }
    let mut s = zero_e();
    let mut t: usize = 0;
    while t < h_on.len() {
        if h_on[t] != 0 {
            s = add_e(s, mul_e(et[t], pre[win[t] as usize]));
        }
        t += 1;
    }
    s
}

fn head_wx_of(ew: &[GoldilocksE], vv: usize) -> GoldilocksE {
    let mut s = zero_e();
    let mut v: usize = 0;
    while v < vv {
        s = add_e(s, ew[v]);
        v += 1;
    }
    s
}

fn sum_vec_e(v: &[GoldilocksE]) -> GoldilocksE {
    let mut s = zero_e();
    let mut i: usize = 0;
    while i < v.len() {
        s = add_e(s, v[i]);
        i += 1;
    }
    s
}

// ---- Main H verifier ----

#[derive(Clone, Copy)]
pub struct HeadRunCtx<'a> {
    pub hp: &'a HeadPlan,
    pub h: &'a ModelHdr,
    pub mp: &'a ModelPolicy,
    pub y: &'a Lay,
    pub hl: &'a HeadLay,
    pub ws_lay: &'a WsLay,
    pub h_win: &'a [u32],
    pub h_on: &'a [u8],
    pub h_on_c: &'a [u8],
    pub h_rc: u64,
}

struct HeadTranscriptState {
    g1: crate::layers::lookup_small::HForestRun,
    zl: Vec<GoldilocksE>,
    pv: Vec<GoldilocksE>,
    s_w: u32,
    gp: Vec<GoldilocksE>,
    wpl: crate::layers::subproof::ProductLevel,
    s_pv: u32,
    om_v: Vec<GoldilocksE>,
    t_v: crate::layers::subproof::TokenSumcheckState,
    qi_nf: usize,
    zt_hd0: Vec<GoldilocksE>,
    zt_cnf: Vec<GoldilocksE>,
    zt_row: Vec<GoldilocksE>,
    t_n: crate::layers::subproof::TokenSumcheckState,
    t_h: crate::layers::subproof::TokenSumcheckState,
    rs: Vec<GoldilocksE>,
}

fn head_check_zl_tails(g1: &crate::layers::lookup_small::HForestRun, zl: &[GoldilocksE], la: usize) -> bool {
    let mut ok = true;
    let mut q_i: usize = 0;
    while q_i < g1.call_zk.len() && ok {
        let zk = &g1.call_zk[q_i];
        let mut bi: usize = 0;
        while bi < la && ok {
            if !(zk[zk.len() - la + bi] == zl[bi]) {
                ok = false;
            }
            bi += 1;
        }
        q_i += 1;
    }
    ok
}

fn head_read_wpl_and_tv(
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    pv: &[GoldilocksE],
    h: &ModelHdr,
    l_pd: u32,
    limbs: u32,
) -> Option<(u32, Vec<GoldilocksE>, crate::layers::subproof::ProductLevel, u32, Vec<GoldilocksE>, crate::layers::subproof::TokenSumcheckState)> {
    let mu_vh = (l_pd + h.lt) as usize;
    let half = inv_e(e_u64(2));
    let mut plain_pd = one_e();
    let mut pi_k: u32 = 0;
    while pi_k < l_pd {
        plain_pd = mul_e(plain_pd, half);
        pi_k += 1;
    }
    let ns_l = led_ns(limbs);
    let np_l = led_np(limbs);
    let no_l = led_no(limbs);
    let s_w = try_opt!(f.claims_in(&mut v.ch, r, slot, ns_l as u32));
    let gp = try_opt!(tr_batch(&mut v.ch, r, ns_l));
    let mut c_f = AffForm::zero();
    let mut s: usize = 0;
    while s < ns_l {
        c_f.add_scaled(&AffForm::slot(s_w + (s as u32)), mul_e(gp[s], plain_pd));
        s += 1;
    }
    let mut rho: Vec<GoldilocksE> = Vec::new();
    let mut k: u32 = 0;
    while k < l_pd { rho.push(half); k += 1; }
    let mut k2: usize = 0;
    while k2 < pv.len() { rho.push(pv[k2]); k2 += 1; }
    let ord = order_default(mu_vh);
    let wpl = try_opt!(read_product_level_rounds(f, &mut v.ch, r, slot, mu_vh, &rho, c_f, &ord));

    let s_pv = try_opt!(f.claims_in(&mut v.ch, r, slot, np_l as u32));
    let om_v = try_opt!(tr_batch(&mut v.ch, r, np_l));
    let mut t_v = try_opt!(tsc_in(f, &mut v.ch, r, slot, pv, h.lt as usize, no_l as u32, 2));
    let s0 = if limbs == 5 {
        let a0 = try_opt!(f.shown(t_v.s_end));
        let a1 = try_opt!(f.shown(t_v.s_end + 1));
        let a2 = try_opt!(f.shown(t_v.s_end + 2));
        let a3 = try_opt!(f.shown(t_v.s_end + 3));
        led_products5(&om_v, a0, a1, a2, a3)
    } else {
        let a0 = try_opt!(f.shown(t_v.s_end));
        let a1 = try_opt!(f.shown(t_v.s_end + 1));
        let a2 = try_opt!(f.shown(t_v.s_end + 2));
        add_e(
            add_e(mul_e(om_v[0], mul_e(a0, a0)), mul_e(om_v[1], mul_e(a1, a0))),
            mul_e(om_v[2], mul_e(a2, a0)),
        )
    };
    t_v.row_u = try_opt!(psc_row(f, &mut t_v.p, s0, &AffForm::zero()));
    Some((s_w, gp, wpl, s_pv, om_v, t_v))
}

fn head_read_tn_and_th(
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    h: &ModelHdr,
    lam_s: u32,
    zt_nf: &[GoldilocksE],
    zt_hd0: &[GoldilocksE],
) -> Option<(crate::layers::subproof::TokenSumcheckState, crate::layers::subproof::TokenSumcheckState, Vec<GoldilocksE>)> {
    let half = inv_e(e_u64(2));
    let mut t_n = try_opt!(tsc_in(f, &mut v.ch, r, slot, zt_nf, h.lt as usize, 2, 2));
    let e0 = try_opt!(f.shown(t_n.s_end));
    let e1 = try_opt!(f.shown(t_n.s_end + 1));
    t_n.row_u = try_opt!(psc_row(f, &mut t_n.p, mul_e(e0, e1), &AffForm::zero()));

    let mut t_h = try_opt!(tsc_rounds(f, &mut v.ch, r, slot, zt_hd0, h.lt as usize));
    let mut rs: Vec<GoldilocksE> = Vec::new();
    let mut ri_init: u32 = 0;
    while ri_init < lam_s { rs.push(zero_e()); ri_init += 1; }
    let mut ok = true;
    let mut ri_i: usize = 0;
    while ri_i < (lam_s as usize) && ok {
        match round_in(&mut v.ch, r, slot, RoundForm::Eq2, &mut t_h.p, half, 0) {
            Some(ch_r) => { rs[(lam_s as usize) - 1 - ri_i] = ch_r; }
            None => { ok = false; }
        }
        ri_i += 1;
    }
    if !ok {
        return None;
    }
    t_h.s_end = try_opt!(psc_ends(f, &mut v.ch, r, slot, &mut t_h.p, 2, 2));
    let h0 = try_opt!(f.shown(t_h.s_end));
    let h1 = try_opt!(f.shown(t_h.s_end + 1));
    t_h.row_u = try_opt!(psc_row(f, &mut t_h.p, mul_e(h0, h1), &AffForm::zero()));
    Some((t_n, t_h, rs))
}

fn head_read_transcripts(
    ctx: HeadRunCtx<'_>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<HeadTranscriptState> {
    let h = ctx.h;
    let hl = ctx.hl;
    let limbs = ctx.mp.residual_stream_limbs;
    let lidb = if ctx.mp.lidb_seen { ctx.mp.lidb } else { 20 };
    let specs = hl.call_specs();
    let g1 = try_opt!(forest_pad_planned(f, &mut v.ch, r, &specs, &hl.fs_pub, slot, lidb));
    let zl = try_opt!(last_of(&g1.zx, h.la as usize));
    if !head_check_zl_tails(&g1, &zl, h.la as usize) {
        v.ch.refuse(r);
        return None;
    }
    let pv = try_opt!(tr_point(&mut v.ch, r, RoundName::Zero, h.lt as usize));
    let (s_w, gp, wpl, s_pv, om_v, t_v) = try_opt!(head_read_wpl_and_tv(
        f, v, r, slot, &pv, h, ctx.y.l_pd, limbs,
    ));
    let (qi_nf, _) = try_opt!(find_head_call(&hl.calls, b"NF"));
    let (qi_hd0, _) = try_opt!(find_head_call(&hl.calls, b"HD0"));
    let (qi_cnf, _) = try_opt!(find_head_call(&hl.calls, b"CNF"));
    let (qi_row, _) = try_opt!(find_head_call(&hl.calls, b"ROW"));
    let zt_nf = g1.call_zk[qi_nf][(hl.calls[qi_nf].l_j as usize)..].to_vec();
    let zt_hd0 = g1.call_zk[qi_hd0][(hl.calls[qi_hd0].l_j as usize)..].to_vec();
    let zt_cnf = g1.call_zk[qi_cnf][(hl.calls[qi_cnf].l_j as usize)..].to_vec();
    let zt_row = g1.call_zk[qi_row][(hl.calls[qi_row].l_j as usize)..].to_vec();
    let (t_n, t_h, rs) = try_opt!(head_read_tn_and_th(f, v, r, slot, h, ctx.hp.lam_s, &zt_nf, &zt_hd0));
    Some(HeadTranscriptState {
        g1, zl, pv, s_w, gp, wpl, s_pv, om_v, t_v, qi_nf, zt_hd0, zt_cnf, zt_row, t_n, t_h, rs,
    })
}

fn head_add_u3_part1(
    td: &mut HeadTabDir,
    mats_snap: &[TMat],
    nhf: u64,
    i_hf: usize,
    i_xl: usize,
    i_hd: usize,
    la_len: u64,
    t_len: u64,
    phi_zl: Vec<GoldilocksE>,
    phi_z: Vec<GoldilocksE>,
    phi_zv: Vec<GoldilocksE>,
    phi_yn: Vec<GoldilocksE>,
    ts: &HeadTranscriptState,
) -> bool {
    if !td.add_fun(mats_snap, i_hf, nhf, la_len, phi_zl, HT_HF_Z) { return false; }
    if !td.add_fun(mats_snap, i_hf, nhf, la_len, phi_z, HT_HF_PHIZ) { return false; }
    if !td.add_fun(mats_snap, i_xl, 1, la_len, phi_zv, HT_XBL_ZV) { return false; }
    if !td.add_fun(mats_snap, i_xl, 1, la_len, phi_yn, HT_XBL_YN) { return false; }
    if !td.add_fun(mats_snap, i_hd, 1, t_len, eq_tab_msb(&ts.zt_cnf), HT_HD_ZTFC) { return false; }
    if !td.add_fun(mats_snap, i_hd, 1, t_len, eq_tab_msb(&ts.t_h.r_chal), HT_HD_RH) { return false; }
    true
}

fn head_add_u3_part2(
    td: &mut HeadTabDir,
    mats_snap: &[TMat],
    i_hr: usize,
    i_bh: usize,
    t_len: u64,
    mb: u64,
    phi_c: Vec<GoldilocksE>,
    rho_cv: Vec<GoldilocksE>,
    pb0: Vec<GoldilocksE>,
    pb1: Vec<GoldilocksE>,
    pbp: Vec<GoldilocksE>,
    ts: &HeadTranscriptState,
) -> bool {
    if !td.add_fun(mats_snap, i_hr, 1, t_len, eq_tab_msb(&ts.zt_row), HT_HR_ZTROW) { return false; }
    if !td.add_fun(mats_snap, i_hr, 1, t_len, eq_tab_msb(&ts.pv), HT_HR_PV) { return false; }
    if !td.add_fun(mats_snap, i_hr, 1, t_len, eq_tab_msb(&ts.t_v.r_chal), HT_HR_RTV) { return false; }
    if !td.add_fun(mats_snap, i_hr, 1, t_len, eq_tab_msb(&ts.t_n.r_chal), HT_HR_RTN) { return false; }
    if !td.add_fun(mats_snap, i_hr, 1, t_len, phi_c, HT_HR_PHIC) { return false; }
    if !td.add_fun(mats_snap, i_hr, 1, t_len, rho_cv, HT_HR_RHOC) { return false; }
    if !td.add_fun(mats_snap, i_bh, 1, mb, pb0, HT_BH_0) { return false; }
    if !td.add_fun(mats_snap, i_bh, 1, mb, pb1, HT_BH_1) { return false; }
    if !td.add_fun(mats_snap, i_bh, 1, mb, pbp, HT_BH_P) { return false; }
    true
}

fn head_build_u3_tables(
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    mats_snap: &[TMat],
    i_u3: u32,
) -> Option<(HeadTabDir, GoldilocksE)> {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let t_len = y.t_len as usize;
    let zv = try_opt!(last_of(&ts.wpl.r_chal, h.la as usize));
    let (_nf_hi, nf_lo) = try_opt!(cut_last(&ts.g1.call_zk[ts.qi_nf][..(hl.calls[ts.qi_nf].l_j as usize)], y.ls as usize));
    let yn = long_point(nf_lo, &ts.t_n.r_chal);
    if yn.len() != (h.la as usize) || h.la != y.ls + h.lt {
        return None;
    }
    let mut td = HeadTabDir::new(i_u3);
    let i_hf: usize = 0;
    let i_hd = h.nhf as usize;
    let i_hr = i_hd + 1;
    let i_bh = i_hr + 1;
    let i_xl = i_bh + 1;
    let la_len = 1u64 << h.la;

    let phi_zl = try_opt!(long_phi(&ts.zl, y.ls as usize, h.lt as usize));
    let mut erc = zero_e();
    let mut phi_c = eq_tab_msb(&ts.zt_hd0);
    let mut rho_cv: Vec<GoldilocksE> = Vec::new();
    let mut t: usize = 0;
    while t < t_len {
        if ctx.h_on_c[t] != 0 {
            erc = add_e(erc, phi_c[t]);
            rho_cv.push(one_e());
        } else {
            phi_c[t] = zero_e();
            rho_cv.push(zero_e());
        }
        t += 1;
    }
    let mut phi_z: Vec<GoldilocksE> = Vec::new();
    let mut i_la: u64 = 0;
    while i_la < la_len {
        phi_z.push(phi_c[(i_la & ((t_len as u64) - 1)) as usize]);
        i_la += 1;
    }
    let phi_zv = try_opt!(long_phi(&zv, y.ls as usize, h.lt as usize));
    let phi_yn = try_opt!(long_phi(&yn, y.ls as usize, h.lt as usize));
    let mb = 1u64 << h.lmb_h;
    let pb0 = try_opt!(forest_phi_b(&ts.g1.shape, &ts.g1.zb0, h.lmb_h));
    let pb1 = try_opt!(forest_phi_b(&ts.g1.shape, &ts.g1.zb1, h.lmb_h));
    let pbp = try_opt!(forest_phi_p(h.lmb_h));
    if !head_add_u3_part1(
        &mut td, mats_snap, h.nhf as u64, i_hf, i_xl, i_hd, la_len, y.t_len, phi_zl, phi_z, phi_zv, phi_yn, ts,
    ) {
        return None;
    }
    if !head_add_u3_part2(
        &mut td, mats_snap, i_hr, i_bh, y.t_len, mb, phi_c, rho_cv, pb0, pb1, pbp, ts,
    ) {
        return None;
    }
    if td.p != ctx.hp.n_u[2] {
        return None;
    }
    Some((td, erc))
}

fn head_build_weight_claim(
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    win: &[u32],
) -> Option<WsClaim> {
    let vv = ctx.h.vocab as usize;
    let t_len = ctx.y.t_len as usize;
    let ew0 = try_opt!(head_ew_of(&ctx.hl.calls, &ts.g1.call_zk, b"HD0"));
    let wx0 = head_wx_of(&ew0, vv);
    let ui_h = ctx.ws_lay.units.len() - 1;
    if ctx.ws_lay.units[ui_h].kind_x != 13 || ctx.ws_lay.units[ui_h].groups.len() != 2 {
        return None;
    }
    let e_h = eq_tab_msb(&ts.t_h.r_chal);
    let s_r = head_on_sum(ctx.h_on, &ts.t_h.r_chal);
    let mut av: Vec<GoldilocksE> = Vec::new();
    let mut vi: usize = 0;
    while vi < vv {
        av.push(neg_e(mul_e(s_r, ew0[vi])));
        vi += 1;
    }
    let mut ok_tok = true;
    let mut ti: usize = 0;
    while ti < t_len && ok_tok {
        if ctx.h_on[ti] != 0 {
            let w_tok = win[ti] as usize;
            if w_tok >= vv {
                ok_tok = false;
            } else {
                av[w_tok] = add_e(av[w_tok], mul_e(wx0, e_h[ti]));
            }
        }
        ti += 1;
    }
    if !ok_tok {
        return None;
    }
    let g1_u = &ctx.ws_lay.units[ui_h].groups[1];
    let gz = g1_u.z as usize;
    let mut pt1: Vec<GoldilocksE> = Vec::new();
    let mut gi: usize = 0;
    while gi < gz {
        pt1.push(ts.rs[gz - 1 - gi]);
        gi += 1;
    }
    let e1 = eq_low(&ts.rs, gz, ctx.hp.lam_s as usize);
    let mut hv1: Vec<GoldilocksE> = Vec::new();
    let mut hi: usize = 0;
    while hi < (g1_u.odd as usize) {
        hv1.push(e1[hi]);
        hi += 1;
    }
    let mut facs: Vec<WsFac> = Vec::new();
    facs.push(WsFac { av, hv: Vec::new(), pt: Vec::new() });
    facs.push(WsFac { av: Vec::new(), hv: hv1, pt: pt1 });
    Some(WsClaim { ui: ui_h as u32, f: facs })
}

fn head_emit_norm_ledger(
    f: &mut HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
) -> bool {
    let h = ctx.h;
    let y = ctx.y;
    let limbs = ctx.mp.residual_stream_limbs;
    let np_l = led_np(limbs);
    let m1 = neg_e(one_e());
    if !layer_object(f, &ts.wpl) || (y.xb.nl as u32) != limbs {
        return false;
    }
    let mut diff_lr = AffForm::slot(ts.wpl.s_l);
    diff_lr.add_scaled(&AffForm::slot(ts.wpl.s_r), m1);
    let e = match hi_tab(&ts.wpl.r_chal, h.la as usize, (y.l_pd - y.ls) as usize) {
        Some(v) => v,
        None => return false,
    };
    let mut b = AffForm::slot(ts.wpl.s_l);
    let mut ok = f.lin(&diff_lr);
    let mut kh: u64 = 0;
    while kh < h.d / y.s2 && ok {
        let mut l: u64 = 0;
        while l < y.xb.nl && ok {
            match td.u3_at(f, HT_XBL_ZV, ten_cell(&y.xb, l, 0, 0) / y.s2 + kh) {
                Some(ent) => b.add_scaled(&ent, neg_e(mul_e(e[kh as usize], ts.gp[l as usize]))),
                None => ok = false,
            }
            l += 1;
        }
        kh += 1;
    }
    let mut a = AffForm::slot(ts.t_v.s_cl);
    let mut i: usize = 0;
    while i < np_l {
        a.add_scaled(&AffForm::slot(ts.s_pv + (i as u32)), neg_e(ts.om_v[i]));
        i += 1;
    }
    if !ok || !f.lin(&b) || !f.lin(&a) || !f.lin(&ts.t_v.row_u) {
        return false;
    }
    head_emit_norm_rows_by_limbs(f, td, h, ts, limbs)
}

fn head_emit_norm_rows_by_limbs(
    f: &mut HFork,
    td: &HeadTabDir,
    h: &ModelHdr,
    ts: &HeadTranscriptState,
    limbs: u32,
) -> bool {
    let m1 = neg_e(one_e());
    if limbs == 5 {
        let r5 = match head_row5_at(td, f, HT_HR_RTV) { Some(v) => v, None => return false };
        let q5 = match head_row5_at(td, f, HT_HR_PV) { Some(v) => v, None => return false };
        let mut d0 = AffForm::slot(ts.t_v.s_end); d0.add_scaled(&r5.a, m1);
        let mut d1 = AffForm::slot(ts.t_v.s_end + 1); d1.add_scaled(&r5.b, m1);
        let mut d2 = AffForm::slot(ts.t_v.s_end + 2); d2.add_scaled(&r5.r_lo, m1);
        let mut d3 = AffForm::slot(ts.t_v.s_end + 3); d3.add_scaled(&r5.r_hi, m1);
        let mut ok = f.lin(&d0) && f.lin(&d1) && f.lin(&d2) && f.lin(&d3);
        let mut s: usize = 0;
        while s < 9 && ok {
            let cf = led_carry5(&q5, s, &AffForm::slot(ts.s_w + (s as u32)));
            ok = f.lin(&cf);
            s += 1;
        }
        let mut pr: Vec<AffForm> = Vec::new();
        let mut j: u32 = 0;
        while j < 7 { pr.push(AffForm::slot(ts.s_pv + j)); j += 1; }
        let out = match led_lines5(&q5, &pr, e_u64(h.eps_f), &AffForm::constant(e_u64(1u64 << (h.mf + 1)))) {
            Some(v) => v,
            None => return false,
        };
        let mut oi: usize = 0;
        while oi < out.len() && ok {
            ok = f.lin(&out[oi]);
            oi += 1;
        }
        ok
    } else {
        let r4 = match head_row4_at(td, f, HT_HR_RTV) { Some(v) => v, None => return false };
        let q4 = match head_row4_at(td, f, HT_HR_PV) { Some(v) => v, None => return false };
        let mut d0 = AffForm::slot(ts.t_v.s_end); d0.add_scaled(&r4.sig, m1);
        let mut d1 = AffForm::slot(ts.t_v.s_end + 1); d1.add_scaled(&r4.r_lo, m1);
        let mut d2 = AffForm::slot(ts.t_v.s_end + 2); d2.add_scaled(&r4.r_hi, m1);
        let mut ok = f.lin(&d0) && f.lin(&d1) && f.lin(&d2);
        let mut s: usize = 0;
        while s < 7 && ok {
            let mut cf = AffForm::slot(ts.s_w + (s as u32));
            cf.add_scaled(&q4.c[s], one_e());
            cf.add_scaled(&q4.dg[s], m1);
            cf.add_scaled(&q4.c[s + 1], neg_e(e_u64(256)));
            ok = f.lin(&cf);
            s += 1;
        }
        let p_forms = [AffForm::slot(ts.s_pv), AffForm::slot(ts.s_pv + 1), AffForm::slot(ts.s_pv + 2)];
        let two_f = AffForm::constant(e_u64(1u64 << (h.mf + 1)));
        let lines = match led_lines4(&q4, &p_forms, e_u64(h.eps_f), &two_f) {
            Some(v) => v,
            None => return false,
        };
        let mut li: usize = 0;
        while li < lines.len() && ok {
            ok = f.lin(&lines[li]);
            li += 1;
        }
        ok
    }
}

fn head_emit_stream_tn(
    f: &mut HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
) -> bool {
    let h = ctx.h;
    let y = ctx.y;
    let limbs = ctx.mp.residual_stream_limbs;
    let m1 = neg_e(one_e());
    let wh = match head_ewh_of(&ctx.hl.calls, &ts.g1.call_zk, y.ls, y.s2, b"NF") {
        Some(v) => v,
        None => return false,
    };
    let mut sx = AffForm::zero();
    let mut ok = true;
    let mut kh: u64 = 0;
    while kh < h.d / y.s2 && ok {
        let mut sc: u64 = 1;
        let mut l: u64 = 0;
        while l < y.xb.nl && ok {
            match td.u3_at(f, HT_XBL_YN, ten_cell(&y.xb, l, 0, 0) / y.s2 + kh) {
                Some(ent) => sx.add_scaled(&ent, scale_e(sc, wh[kh as usize])),
                None => ok = false,
            }
            sc *= 256;
            l += 1;
        }
        kh += 1;
    }
    if !ok {
        return false;
    }
    let r_rtn = if limbs == 5 {
        match head_row5_at(td, f, HT_HR_RTN) { Some(v) => v.r_val, None => return false }
    } else {
        match head_row4_at(td, f, HT_HR_RTN) { Some(v) => v.r_val, None => return false }
    };
    let mut d0 = AffForm::slot(ts.t_n.s_end);
    d0.add_scaled(&r_rtn, m1);
    let mut d1 = AffForm::slot(ts.t_n.s_end + 1);
    d1.add_scaled(&sx, m1);
    f.lin(&ts.t_n.row_u) && f.lin(&d0) && f.lin(&d1)
}

fn head_seg_form_hd0(
    f: &HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    ew: &[GoldilocksE],
    win: &[u32],
    erc: GoldilocksE,
) -> Option<AffForm> {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let vv = h.vocab as usize;
    let limbs = ctx.mp.residual_stream_limbs;
    let m1 = neg_e(one_e());
    let o1 = e_u64(128);
    let o2 = e_u64(32896);
    let wx = head_wx_of(ew, vv);
    let w_r = mul_e(wx, head_on_sum(ctx.h_on, &ts.zt_hd0));
    let et = eq_tab_msb(&ts.zt_hd0);
    let iw = inv_e(e_u64(1u64 << (h.dig_sh + 15)));
    let g0 = try_opt!(head_gap_at(td, f, limbs, HT_HR_PHIC, 0, erc));
    let g1_g = try_opt!(head_gap_at(td, f, limbs, HT_HR_PHIC, 1, erc));
    let sl1 = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, b"HD0", hl.o_d1, 2, hl.jv));
    let sl2 = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, b"HD0", hl.o_d2, 1, hl.jv));
    let mut v = AffForm::slot(ts.t_h.s_cl).scale(e_u64(1u64 << y.l_pd));
    v.add_scaled(&g0, wx);
    v.add_scaled(&g1_g, mul_e(e_u64(BIGH), wx));
    v.c = sub_e(v.c, head_place_term(ew, &et, ctx.h_on, win, vv));
    let sh_p = e_u64(1u64 << h.dig_sh);
    v.c = sub_e(v.c, mul_e(mul_e(o2, w_r), sh_p));
    v.add_scaled(&sl1, neg_e(sh_p));
    v.c = sub_e(v.c, mul_e(o1, w_r));
    v.add_scaled(&sl2, m1);
    Some(v.scale(iw))
}

fn head_seg_form_row_cnf(
    f: &HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    sn: &[u8],
    ew: &[GoldilocksE],
    w: GoldilocksE,
) -> Option<AffForm> {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let limbs = ctx.mp.residual_stream_limbs;
    let o1 = e_u64(128);
    if slice_eq(sn, b"ROW") {
        let nr_l = led_nr(limbs);
        let nrh = led_nrh(limbs);
        let mut a = AffForm::zero();
        let mut ok = true;
        let mut idx: usize = 0;
        while idx < nrh && ok {
            let mu_v = if idx < nr_l { led_mu(limbs, idx) } else { 1 };
            match td.u3_at(f, HT_HR_ZTROW, idx as u64) {
                Some(mut cell) => {
                    cell.c = add_e(cell.c, o1);
                    a.add_scaled(&cell, scale_e(mu_v, ew[idx]));
                }
                None => ok = false,
            }
            idx += 1;
        }
        if ok { Some(a) } else { None }
    } else if slice_eq(sn, b"CNF") {
        let mut b = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < h.d && ok {
            match (td.u3_at(f, HT_HD_ZTFC, x), td.u3_at(f, HT_HD_ZTFC, h.d + x)) {
                (Some(c0), Some(c1)) => {
                    b.add_scaled(&c0, ew[x as usize]);
                    b.add_scaled(&c1, scale_e(256, ew[x as usize]));
                }
                _ => ok = false,
            }
            x += 1;
        }
        if !ok {
            return None;
        }
        let mut a = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_aw, 2, h.d));
        a.add_scaled(&b, e_u64(1u64 << 28));
        a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 39))));
        Some(a)
    } else {
        None
    }
}

fn head_seg_form(
    f: &HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    sn: &[u8],
    zk: &[GoldilocksE],
    l_j: u32,
    ew: &[GoldilocksE],
    win: &[u32],
    erc: GoldilocksE,
    off_e: u64,
) -> Option<AffForm> {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let vv = h.vocab as usize;
    let o1 = e_u64(128);
    let o2 = e_u64(32896);
    let w = sum_vec_e(ew);
    if slice_eq(sn, b"NF") {
        let s_aw = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_aw, 2, h.d));
        let s_ra = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_ra, 2, h.d));
        let mut v = AffForm::constant(mul_e(w, sub_e(e_u64(1u64 << (h.kf - 1)), mul_e(e_u64(1u64 << 16), o2))));
        v.add_scaled(&s_aw, neg_e(e_u64(1u64 << h.kf)));
        v.add_scaled(&s_ra, neg_e(e_u64(1u64 << 16)));
        Some(v)
    } else if slice_eq(sn, b"NFH") {
        let s_ra = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_ra, 2, h.d));
        let mut v = AffForm::constant(mul_e(o2, w));
        v.add_scaled(&s_ra, one_e());
        Some(v.scale(e_u64(1u64 << (32 - h.kf))))
    } else if slice_eq(sn, b"HD1") || slice_eq(sn, b"HD2") {
        let wx = head_wx_of(ew, vv);
        let zt_s = &zk[(l_j as usize)..];
        let w_r = mul_e(wx, head_on_sum(ctx.h_on, zt_s));
        let (off_c, off_t, nl) = if slice_eq(sn, b"HD1") { (o2, hl.o_d1, 2u64) } else { (o1, hl.o_d2, 1u64) };
        let mut v = AffForm::constant(mul_e(off_c, w_r));
        let sl = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, off_t, nl, hl.jv));
        v.add_scaled(&sl, one_e());
        Some(v)
    } else if slice_eq(sn, b"HD0") {
        head_seg_form_hd0(f, td, ctx, ts, ew, win, erc)
    } else if slice_eq(sn, b"HE0") || slice_eq(sn, b"HE1") {
        let v0 = if slice_eq(sn, b"HE1") { hl.jva } else { 0 };
        let max_x = if vv > (v0 as usize) {
            let rem = vv - (v0 as usize);
            if rem < ew.len() { rem } else { ew.len() }
        } else {
            0
        };
        let mut wx = zero_e();
        let mut x: usize = 0;
        while x < max_x {
            wx = add_e(wx, ew[x]);
            x += 1;
        }
        let zt_s = &zk[(l_j as usize)..];
        let sl_d1 = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_d1 + v0, 2, hl.jv));
        let sl_e = try_opt!(head_sl(td, f, &hl.calls, &ts.g1.call_zk, y.ls, y.s2, sn, hl.o_e + v0, EXC as u64, hl.jv));
        let mut v = AffForm::constant(mul_e(mul_e(o2, wx), head_on_sum(ctx.h_on, zt_s)));
        v.add_scaled(&sl_d1, one_e());
        let p16 = e_u64(1u64 << 16);
        v.c = add_e(v.c, mul_e(scale_e(off_e, w), p16));
        v.add_scaled(&sl_e, p16);
        Some(v)
    } else {
        head_seg_form_row_cnf(f, td, ctx, ts, sn, ew, w)
    }
}

fn head_mark_weighed(
    weighed: &mut [u8],
    pos: &[u64],
    n: usize,
    entries: bool,
    v0: usize,
    vv: usize,
) -> bool {
    let wlen = weighed.len();
    let mut ok = true;
    let mut x: usize = 0;
    while x < n && ok {
        let p_x = pos[x] as usize;
        if p_x >= wlen {
            ok = false;
        } else {
            let prev = weighed[p_x];
            if prev != 0 {
                ok = false;
            } else {
                let mark: u8 = if entries && v0 + x >= vv { 2 } else { 1 };
                weighed[p_x] = mark;
            }
        }
        x += 1;
    }
    ok
}

fn head_build_one_kf_seg(
    f: &HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    q: usize,
    si: usize,
    win: &[u32],
    erc: GoldilocksE,
    off_e: u64,
    lines: &mut AffForm,
    weighed: &mut [u8],
) -> bool {
    let hl = ctx.hl;
    let vv = ctx.h.vocab as usize;
    let sname = hl.calls[q].segs[si].name;
    let sn = sname.as_bytes();
    let l_j = hl.calls[q].l_j;
    let zk = &ts.g1.call_zk[q];
    let ew = match head_ew_of(&hl.calls, &ts.g1.call_zk, sn) {
        Some(v) => v,
        None => return false,
    };
    let seg_f = match head_seg_form(f, td, ctx, ts, sn, zk, l_j, &ew, win, erc, off_e) {
        Some(v) => v,
        None => return false,
    };
    lines.add_scaled(&seg_f, one_e());
    let entries = slice_eq(sn, b"HD0")
        || slice_eq(sn, b"HD1")
        || slice_eq(sn, b"HD2")
        || slice_eq(sn, b"HE0")
        || slice_eq(sn, b"HE1");
    let v0 = if slice_eq(sn, b"HE1") { hl.jva } else { 0 };
    let s_n = hl.calls[q].segs[si].n as usize;
    head_mark_weighed(weighed, &hl.calls[q].segs[si].pos, s_n, entries, v0 as usize, vv)
}

fn head_build_one_kf_form(
    f: &HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &HeadTranscriptState,
    q: usize,
    win: &[u32],
    erc: GoldilocksE,
    off_e: u64,
    laid: &mut [u64],
) -> Option<AffForm> {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let c_lj = hl.calls[q].l_j;
    let c_jlen = hl.calls[q].j_len;
    let n_segs = hl.calls[q].segs.len();
    let zk = &ts.g1.call_zk[q];
    let e = eq_tab_msb(&zk[..(c_lj as usize)]);
    let mut weighed: Vec<u8> = Vec::new();
    let mut wi: u64 = 0;
    while wi < c_jlen { weighed.push(0); wi += 1; }
    let mut lines = AffForm::zero();
    let mut ok = true;
    let mut si: usize = 0;
    while si < n_segs && ok {
        let step_ok = head_build_one_kf_seg(
            f, td, ctx, ts, q, si, win, erc, off_e, &mut lines, &mut weighed,
        );
        if !step_ok {
            ok = false;
        }
        si += 1;
    }
    let mut pad_w = zero_e();
    let mut j: u64 = 0;
    while j < c_jlen && ok {
        if weighed[j as usize] == 0 {
            pad_w = add_e(pad_w, e[j as usize]);
        }
        if weighed[j as usize] != 1 {
            let ti = (ts.g1.shape.first[q] as u64) + (j >> (ts.g1.shape.d_t - h.lt));
            if (ti as usize) >= laid.len() {
                ok = false;
            } else {
                laid[ti as usize] += y.t_len;
            }
        }
        j += 1;
    }
    if !ok {
        return None;
    }
    let tau0 = call_d_tau0(&hl.calls[q], y, Some(hl));
    let mut vf = AffForm::constant(scale_e(tau0, pad_w));
    if q == ts.qi_nf {
        vf.add_scaled(&AffForm::slot(ts.t_n.s_cl), one_e());
    }
    vf.add_scaled(&lines, one_e());
    Some(vf)
}

fn head_emit_policy_planes_and_th(
    f: &mut HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &mut HeadTranscriptState,
    tl: &mut HTailF2,
    wo: &mut WsForkOut,
    erc: GoldilocksE,
    off_e: u64,
) -> bool {
    let h = ctx.h;
    let y = ctx.y;
    let hl = ctx.hl;
    let limbs = ctx.mp.residual_stream_limbs;
    let r_e = e_u64(ctx.h_rc);
    let ok_pol = head_emit_policy_lines(f, td, h, y, hl, limbs, r_e, erc, off_e, ctx.h_rc);
    if !ok_pol {
        return false;
    }
    let mut b0_v: Vec<AffForm> = Vec::new();
    let mut b1_v: Vec<AffForm> = Vec::new();
    let mut bp_v: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut x: u64 = 0;
    while x < hl.kb && ok {
        match (td.u3_at(f, HT_BH_0, x), td.u3_at(f, HT_BH_1, x), td.u3_at(f, HT_BH_P, x)) {
            (Some(a0), Some(a1), Some(ap)) => { b0_v.push(a0); b1_v.push(a1); bp_v.push(ap); }
            _ => ok = false,
        }
        x += 1;
    }
    if !ok || !forest_plane_lins_from_forms(f, &mut ts.g1, h.lmb_h, &b0_v, &b1_v, &bp_v) {
        return false;
    }
    if !tl.objects(f, &td.fun) {
        return false;
    }
    let eq = eq_low(&ts.rs, 0, ctx.hp.lam_s as usize);
    let mut a_lin = AffForm::zero();
    let mut kk: u64 = 0;
    while kk < h.d && ok {
        match (td.u3_at(f, HT_HD_RH, kk), td.u3_at(f, HT_HD_RH, h.d + kk)) {
            (Some(c0), Some(c1)) => {
                a_lin.add_scaled(&c0, eq[kk as usize]);
                a_lin.add_scaled(&c1, scale_e(256, eq[kk as usize]));
            }
            _ => ok = false,
        }
        kk += 1;
    }
    let mut da = AffForm::slot(ts.t_h.s_end);
    da.add_scaled(&a_lin, neg_e(one_e()));
    ok && f.lin(&ts.t_h.row_u) && f.lin(&da) && ws_fork_lin(f, &mut wo.merged)
}

fn head_emit_policy_lines(
    f: &mut HFork,
    td: &HeadTabDir,
    h: &ModelHdr,
    y: &Lay,
    hl: &HeadLay,
    limbs: u32,
    r_e: GoldilocksE,
    erc: GoldilocksE,
    off_e: u64,
    h_rc: u64,
) -> bool {
    let g_r0 = match head_gap_at(td, f, limbs, HT_HR_RHOC, 0, r_e) { Some(v) => v, None => return false };
    let g_r1 = match head_gap_at(td, f, limbs, HT_HR_RHOC, 1, r_e) { Some(v) => v, None => return false };
    let g_r2 = match head_gap_at(td, f, limbs, HT_HR_RHOC, 2, r_e) { Some(v) => v, None => return false };
    let g_r4 = match head_gap_at(td, f, limbs, HT_HR_RHOC, 4, r_e) { Some(v) => v, None => return false };
    let g_p0 = match head_gap_at(td, f, limbs, HT_HR_PHIC, 0, erc) { Some(v) => v, None => return false };
    let g_p3 = match head_gap_at(td, f, limbs, HT_HR_PHIC, 3, erc) { Some(v) => v, None => return false };
    let mut z_line = match head_gap_at(td, f, limbs, HT_HR_PHIC, 5, erc) { Some(v) => v, None => return false };

    let mut b2 = g_r0;
    b2.add_scaled(&g_r1, e_u64(h.clip_c as u64));
    b2.add_scaled(&g_r2, one_e());
    b2.c = sub_e(b2.c, scale_e(h.theta as u64, r_e));

    let mut b3 = g_r1;
    b3.add_scaled(&g_r4, one_e());
    if h_rc != 0 {
        b3.c = sub_e(b3.c, e_u64(h.cap as u64));
    }

    let mut b4 = g_p0;
    b4.add_scaled(&g_p3, one_e());
    b4.c = sub_e(b4.c, scale_e(h.clip_c as u64, erc));

    z_line.c = add_e(
        z_line.c,
        sub_e(
            mul_e(scale_e(off_e, erc), e_u64(hl.jv)),
            scale_e((hl.jv - h.vocab + 1) << h.fam_f, erc),
        ),
    );
    let mut ok = true;
    let mut sc: u64 = 1;
    let mut l: u64 = 0;
    while l < (EXC as u64) && ok {
        let mut xh: u64 = 0;
        while xh < hl.jv / y.s2 && ok {
            match td.u3_at(f, HT_HF_PHIZ, (hl.o_e + l * hl.jv) / y.s2 + xh) {
                Some(ent) => z_line.add_scaled(&ent, e_u64(sc)),
                None => ok = false,
            }
            xh += 1;
        }
        sc *= 256;
        l += 1;
    }
    ok && f.lin(&b2) && f.lin(&b3) && f.lin(&b4) && f.lin(&z_line)
}

fn head_emit_all_claims(
    f: &mut HFork,
    td: &HeadTabDir,
    ctx: HeadRunCtx<'_>,
    ts: &mut HeadTranscriptState,
    tl: &mut HTailF2,
    wo: &mut WsForkOut,
    win: &[u32],
    erc: GoldilocksE,
) -> bool {
    if !forest_objects(f, &mut ts.g1) || !head_emit_norm_ledger(f, td, ctx, ts) || !head_emit_stream_tn(f, td, ctx, ts) {
        return false;
    }
    let off_e: u64 = 128 * (((1u64 << (8 * (EXC as u64))) - 1) / 255) + 1;
    let mut laid: Vec<u64> = Vec::new();
    let mut li: usize = 0;
    while li < (ts.g1.shape.nt as usize) { laid.push(0); li += 1; }
    let mut kf_forms: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut q: usize = 0;
    while q < ctx.hl.calls.len() && ok {
        match head_build_one_kf_form(f, td, ctx, ts, q, win, erc, off_e, &mut laid) {
            Some(vf) => kf_forms.push(vf),
            None => ok = false,
        }
        q += 1;
    }
    if !ok || !forest_padding_laid(&ts.g1, &laid) {
        return false;
    }
    let fj = match forest_join(&mut ts.g1, &kf_forms) { Some(v) => v, None => return false };
    if !f.lin(&fj) {
        return false;
    }
    head_emit_policy_planes_and_th(f, td, ctx, ts, tl, wo, erc, off_e)
}

fn head_finish_door(
    f: &mut HFork,
    t2: &mut Tail2,
    tl: &HTailF2,
    hp: &HeadPlan,
    s_fv: u32,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> bool {
    let mut ok_ls = true;
    let mut sj: usize = 0;
    while sj < hp.n_msg && ok_ls {
        if f.ls[sj].is_zero() != ((sj as u32) == s_fv) {
            ok_ls = false;
        }
        sj += 1;
    }
    if !ok_ls || (f.n_claim as usize) != hp.n_lin || !tl.coefficients(f) {
        v.ch.refuse(r);
        return false;
    }
    let eq_laid = match tl.equations_laid_f() {
        Some(e) => e,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    if !door_h(f, t2, seg, check, v, r, eq_laid, &[]) {
        v.ch.refuse(r);
        return false;
    }
    if f.n_claim != f.plan_claims || !f.kap_all_taken() {
        v.ch.refuse(r);
        return false;
    }
    true
}

pub fn run_output_head(
    ctx: HeadRunCtx<'_>,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> Option<(u32, WsForkOut)> {
    let hp = ctx.hp;
    let h = ctx.h;
    let t_len = ctx.y.t_len as usize;
    if t_len == 0 || ctx.h_win.len() < t_len || ctx.h_on.len() < t_len || check.frame.plain.len() != 1 {
        v.ch.refuse(r);
        return None;
    }
    let y_e = check.frame.plain[0];
    if y_e.0[1] != 0 || y_e.0[2] != 0 || y_e.0[0] >= h.vocab {
        v.ch.refuse(r);
        return None;
    }
    let y_tok = y_e.0[0] as u32;
    let mut win = ctx.h_win.to_vec();
    if ctx.h_on[t_len - 1] != 0 {
        win[t_len - 1] = y_tok;
    }

    let mut f = HFork::empty();
    f.trees = hp.fp.trees.clone();
    let mut t2 = hp.tp.clone();
    t2_fill_l(&mut f, &t2);
    let mut tl = hp.tl.clone();
    let i_u3 = tl.ix.u[2] as u32;
    if !f.init_slots(hp.ns) {
        v.ch.refuse(r);
        return None;
    }
    let mut slot: u32 = 0;
    let mut ts = match head_read_transcripts(ctx, &mut f, v, r, &mut slot) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    let u3_arr = [i_u3 as i32];
    if !root_in_h(&mut f, seg, check, v, r, &u3_arr) {
        v.ch.refuse(r);
        return None;
    }
    let mats_snap = tl.mats.clone();
    let (td, erc) = match head_build_u3_tables(ctx, &ts, &mats_snap, i_u3) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    if !tl.transcript(&mut f, seg, check, v, r, &mut slot) {
        v.ch.refuse(r);
        return None;
    }
    let claim_h = match head_build_weight_claim(ctx, &ts, &win) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    let claims = [claim_h];
    let s_va = [ts.t_h.s_end + 1];
    let mut wo = match ws_fork_end(&mut f, &mut v.ch, r, &mut slot, ctx.ws_lay, &claims, &s_va) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    f.plan_claims = hp.n_lin as u32;
    if slot != (hp.n_msg as u32) || !t2_batch(&mut f, &mut t2, seg, check, &mut v.ch, r, slot) {
        v.ch.refuse(r);
        return None;
    }
    if !head_emit_all_claims(&mut f, &td, ctx, &mut ts, &mut tl, &mut wo, &win, erc)
        || !ts.g1.is_settled()
    {
        v.ch.refuse(r);
        return None;
    }
    if !head_finish_door(&mut f, &mut t2, &tl, hp, wo.merged.s_fv, seg, check, v, r) {
        v.ch.refuse(r);
        return None;
    }
    Some((y_tok, wo))
}
