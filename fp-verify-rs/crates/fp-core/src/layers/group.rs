//! Layer-group sub-proof `G_g` planner and verifier (`vf_layers_plan.inc`,
//! `vf_layers_check.inc`, `prover/prover/plan_rounds.h`, `cp_verify.cpp:1683-2165`).
//!
//! Wires `MI_STEER` factored rank-1 residual deltas on `O` and `D` AND `MI_TAP`
//! $\gamma$-folded linear claims at `zt` directly into `G_g`.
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
use crate::layers::lookup_small::{
    door_h, eq_low, eq_low_at, forest_objects, forest_pad_planned, forest_padding_laid,
    forest_plan_rounds, forest_plane_lins_from_forms, root_in_h, stack_rounds, t2_batch,
    t2_fill_l, t2_plan, t2_same_shape, u_ent, HForestRun, HFun, HStack, HTailF2, LinkCtx,
    T2Foreign, TMat, Tail2,
};
use crate::layers::model::{
    call_d_tau0, cut_last, head_feat, hi_tab, last_of, long_phi, long_point, slice_eq, ten_cell,
    BoundMiRequest, CallD, Lay, ModelHdr, PublicTables, Ten, LBU,
};
use crate::layers::req_frame::ChainCheck;
use crate::layers::subproof::{
    build_row4, build_row5, e_i64, e_u64, layer_object, layer_slots, led_carry5, led_lines,
    led_lines4, led_lines5, led_mu, led_no, led_np, led_nr, led_ns, led_products5, order_default,
    order_range, psc_begin, psc_ends, psc_row, read_product_level_rounds, sumcheck_slots_pub,
    tr_batch, tr_point, tsc_in, tsc_slots, ws_fork_end, ws_fork_lin, ws_fork_slots, HFork,
    ProductLevel, Row4Aff, Row5Aff, TokenSumcheckState, WsForkOut,
};
use crate::layers::weights::{eq_tab_msb, WsClaim, WsFac, WsGrp, WsLay};
use crate::mi::steer::{steer_eval_site_delta_e, MI_STEER_SITE_POST_ATTN, MI_STEER_SITE_POST_FFN};
use crate::mi::tap::{
    derive_tap_gamma, tap_fold_basis, tap_fold_coords, MI_SITE_ATTN_OUT, MI_SITE_RESID_ATTN_IN,
    MI_SITE_RESID_MLP_IN,
};
use crate::numbers::{plan_bat_sigma, plan_join, plan_line, plan_psc, plan_zero, Plan, PscSize, RoundName};
use crate::params::{KlScales, ModelPolicy, Setting};
use crate::plan::Scope;
use crate::reader::SliceReader;

// ---- Point tags ----

const PT_Z: u8 = 0;
const PT_ZV: u8 = 1;
const PT_Y: u8 = 2;
const PT_ZA: u8 = 3;
const PT_ZB: u8 = 4;
const PT_ZE: u8 = 5;
const PT_ZT: u8 = 6;
const PT_PV: u8 = 7;
const PT_RTV: u8 = 8;
const PT_RT: u8 = 9;
const PT_COUNT: usize = 10;

// Matrix family tags for table directory
const MAT_AF: u8 = 0;
const MAT_AD: u8 = 1;
const MAT_AR: u8 = 2;
const MAT_QA: u8 = 3;
const MAT_XBI: u8 = 4;
const MAT_XBO: u8 = 5;
const MAT_B0: u8 = 6;
const MAT_B1: u8 = 7;
const MAT_BP: u8 = 8;

// ---- KL shift indices ----

const LKG: usize = 0;
const LKU: usize = 1;
const LKD: usize = 2;
const LKQ: usize = 3;
const LKK: usize = 4;
const LKO: usize = 5;
const LKV: usize = 6;
const LK1: usize = 7;
const LK2: usize = 8;
const LM1: usize = 9;
const LM2: usize = 10;

fn kl_of(kl: &KlScales, l: usize, field: usize) -> u32 {
    let rec = &kl.layers[l];
    match field {
        LKG => rec.kg,
        LKU => rec.ku,
        LKD => rec.kd,
        LKQ => rec.kq,
        LKK => rec.kk,
        LKO => rec.ko,
        LKV => rec.kv,
        LK1 => rec.k1,
        LK2 => rec.k2,
        LM1 => rec.m1,
        LM2 => rec.m2,
        _ => 0,
    }
}

fn klm_of(kl: &KlScales, l: usize, which: usize) -> u32 {
    let rec = &kl.moe[l / 2];
    match which {
        0 => rec.kr,
        1 => rec.kg_r,
        2 => rec.ku_r,
        _ => 0,
    }
}

#[inline(always)]
fn t_of_shift(k: u32) -> u32 {
    if k < 16 { 16 - k } else { 0 }
}

#[inline(always)]
fn pow2_e(k: u32) -> GoldilocksE {
    e_u64(1u64 << k)
}

#[inline(always)]
fn is_acc_seg(name: &[u8]) -> bool {
    slice_eq(name, b"G")
        || slice_eq(name, b"U")
        || slice_eq(name, b"V")
        || slice_eq(name, b"O")
        || slice_eq(name, b"D")
        || slice_eq(name, b"LR")
}

fn is_dd(sn: &[u8]) -> bool {
    sn.len() == 2 && sn[0] == b'D' && sn[1] == b'D'
}

fn reads_z_mask(seg: &[u8]) -> u8 {
    if slice_eq(seg, b"O") || slice_eq(seg, b"D") {
        (1 << 0) | (1 << 2) | (1 << 3) | (1 << 6)
    } else if slice_eq(seg, b"G")
        || slice_eq(seg, b"U")
        || slice_eq(seg, b"V")
        || slice_eq(seg, b"CN1")
        || slice_eq(seg, b"CN2")
    {
        (1 << 0) | (1 << 4)
    } else if slice_eq(seg, b"ROW")
        || slice_eq(seg, b"LT")
        || is_dd(seg)
        || slice_eq(seg, b"LH")
        || slice_eq(seg, b"SEL")
        || slice_eq(seg, b"MR")
        || slice_eq(seg, b"L3")
        || slice_eq(seg, b"CLR")
    {
        1 << 5
    } else if slice_eq(seg, b"XR") {
        1 << 4
    } else if slice_eq(seg, b"LR") {
        (1 << 4) | (1 << 5)
    } else if slice_eq(seg, b"CQK") || slice_eq(seg, b"CV") {
        (1 << 0) | (1 << 1)
    } else {
        1 << 0
    }
}

fn reads_r_mask(seg: &[u8], p3: bool) -> u8 {
    if slice_eq(seg, b"N1") {
        (1 << 5) | (1 << 0) | (1 << 2)
    } else if slice_eq(seg, b"N2") {
        (1 << 5) | (1 << 0)
    } else if slice_eq(seg, b"QK") {
        1 << 4
    } else if p3 {
        if slice_eq(seg, b"G") || slice_eq(seg, b"U") || slice_eq(seg, b"XR") {
            (1 << 5) | (1 << 4)
        } else if slice_eq(seg, b"D") || is_dd(seg) || slice_eq(seg, b"MR") {
            1 << 5
        } else {
            0
        }
    } else {
        0
    }
}

// ---- LayerReadPlan (cp_verify.cpp:2109-2165) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LayerReadPlan {
    pub tsc_calls: Vec<usize>,
    pub rd_af: Vec<u8>,
    pub rd_qa: Vec<u8>,
    pub rd_xi: Vec<u8>,
    pub rd_xo: Vec<u8>,
    pub rd_ad: Vec<u8>,
    pub rd_ar: Vec<u8>,
    pub rd_qs: Vec<u8>,
    pub w_w_elems: u64,
    pub i_af: usize,
    pub i_ad: usize,
    pub i_ar: usize,
    pub i_b: usize,
    pub i_qa: usize,
    pub i_xo: usize,
    pub i_xi: usize,
}

fn push_if_u8(v: &mut Vec<u8>, cond: bool, val: u8) {
    if cond {
        v.push(val);
    }
}

impl LayerReadPlan {
    pub fn build(y: &Lay, h: &ModelHdr, p3: bool) -> Self {
        let mut all_z: u8 = 0;
        let mut all_r: u8 = 0;
        let mut tsc_calls: Vec<usize> = Vec::new();
        let mut q: usize = 0;
        while q < y.calls.len() {
            let mut z_m: u8 = 0;
            let mut r_m: u8 = 0;
            let mut si: usize = 0;
            while si < y.calls[q].segs.len() {
                let nm = y.calls[q].segs[si].name.as_bytes();
                z_m |= reads_z_mask(nm);
                r_m |= reads_r_mask(nm, p3);
                si += 1;
            }
            all_z |= z_m;
            all_r |= r_m;
            if r_m != 0 {
                tsc_calls.push(q);
            }
            q += 1;
        }
        let mut rd_af: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_af, (all_z & (1 << 0)) != 0, PT_Z);
        rd_af.push(PT_ZV);
        push_if_u8(&mut rd_af, (all_r & (1 << 0)) != 0, PT_Y);
        rd_af.push(PT_ZA);
        push_if_u8(&mut rd_af, p3, PT_ZB);

        let mut rd_qa: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_qa, (all_z & (1 << 1)) != 0, PT_Z);
        push_if_u8(&mut rd_qa, (all_r & (1 << 1)) != 0, PT_Y);

        let mut rd_xi: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_xi, (all_z & (1 << 2)) != 0, PT_Z);
        rd_xi.push(PT_ZV);
        push_if_u8(&mut rd_xi, (all_r & (1 << 2)) != 0, PT_Y);

        let mut rd_xo: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_xo, (all_z & (1 << 3)) != 0, PT_Z);
        push_if_u8(&mut rd_xo, (all_r & (1 << 3)) != 0, PT_Y);

        let mut rd_ad: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_ad, (all_z & (1 << 4)) != 0, PT_ZT);
        push_if_u8(&mut rd_ad, (all_r & (1 << 4)) != 0, PT_RT);

        let mut rd_ar: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_ar, (all_z & (1 << 5)) != 0, PT_ZT);
        rd_ar.push(PT_PV);
        rd_ar.push(PT_RTV);
        push_if_u8(&mut rd_ar, (all_r & (1 << 5)) != 0, PT_RT);

        let mut rd_qs: Vec<u8> = Vec::new();
        push_if_u8(&mut rd_qs, (all_z & (1 << 6)) != 0, PT_ZT);
        push_if_u8(&mut rd_qs, (all_r & (1 << 6)) != 0, PT_RT);

        let gs_af = (y.filled[0] * y.t_len) >> h.la;
        let gs_xb = (y.xb_filled * y.t_len) >> h.la;
        let gs_qa = (y.filled[3] * y.t_len) >> h.la;
        let w_w_elems = (rd_af.len() as u64) * gs_af
            + (rd_qa.len() as u64) * gs_qa
            + ((rd_xi.len() + rd_xo.len()) as u64) * gs_xb
            + (rd_ad.len() as u64) * y.filled[1]
            + (rd_ar.len() as u64) * y.filled[2]
            + (rd_qs.len() as u64) * y.filled[3]
            + 3 * y.kbm;

        let i_af: usize = 0;
        let i_ad = y.parts[0] as usize;
        let i_ar = i_ad + (y.parts[1] as usize);
        let i_b = i_ar + 1;
        let i_qa = i_b + 1;
        let i_xo = i_qa + 1;
        let i_xi = i_xo + 1;

        LayerReadPlan {
            tsc_calls,
            rd_af,
            rd_qa,
            rd_xi,
            rd_xo,
            rd_ad,
            rd_ar,
            rd_qs,
            w_w_elems,
            i_af,
            i_ad,
            i_ar,
            i_b,
            i_qa,
            i_xo,
            i_xi,
        }
    }
}

pub fn build_layer_group_mats(
    y: &Lay,
    h: &ModelHdr,
    g: u64,
    prev_xo_aid: u64,
) -> Vec<TMat> {
    let mut mats: Vec<TMat> = Vec::new();
    let gid = 1 + g;
    let mut p: u64 = 0;
    while p < y.parts[0] {
        mats.push(TMat::own(
            ArrayName::from_bytes(b"af"),
            y.mrow[0],
            y.kcol[0],
            gid * 256 + (mats.len() as u64),
        ));
        p += 1;
    }
    p = 0;
    while p < y.parts[1] {
        mats.push(TMat::own(
            ArrayName::from_bytes(b"ad"),
            y.mrow[1],
            y.kcol[1],
            gid * 256 + (mats.len() as u64),
        ));
        p += 1;
    }
    mats.push(TMat::own(
        ArrayName::from_bytes(b"ar"),
        y.mrow[2],
        y.kcol[2],
        gid * 256 + (mats.len() as u64),
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"b"),
        1u64 << h.lmb,
        y.kbm,
        gid * 256 + (mats.len() as u64),
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"qa"),
        y.mrow[3],
        y.kcol[3],
        gid * 256 + (mats.len() as u64),
    ));
    mats.push(TMat::own(
        ArrayName::from_bytes(b"xbO"),
        y.mxb,
        y.kxb,
        gid * 256 + (mats.len() as u64),
    ));
    let mut m_xi = TMat::own(
        ArrayName::from_bytes(b"xbI"),
        y.mxb,
        y.kxb,
        gid * 256 + (mats.len() as u64),
    );
    if g > 0 {
        m_xi.kind = 1;
        m_xi.foreign = 0;
        m_xi.a_id = prev_xo_aid;
    }
    mats.push(m_xi);
    mats
}

// ---- Round planning (prover/prover/plan_rounds.h) ----

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LayerRoundsSpec {
    pub lt: u32,
    pub ls: u32,
    pub l_ni: u32,
    pub l_pd: u32,
    pub ll: u32,
    pub l_pf: u32,
    pub lfe: u32,
    pub lam_s: u32,
    pub lk_w: u32,
    pub ni: u64,
    pub ns: u64,
    pub np: u64,
    pub no: u64,
    pub with_terms: bool,
    pub shown_by_the_terms: u64,
    pub never_sent: u64,
    pub weight_claims: u64,
    pub first_group: bool,
    pub routed: bool,
}

fn repeat_u32_vec(val: u32, n: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        out.push(val);
        i += 1;
    }
    out
}

pub fn plan_product_layer(p: &mut Plan, variables: u32) {
    let x = PscSize {
        degree: repeat_u32_vec(3, variables as usize),
        degree_y: 2,
        values: 2,
        with_y: true,
    };
    plan_psc(p, &x);
    plan_line(p);
}

pub fn plan_token_sumcheck(p: &mut Plan, lt: u32, degree_y: u32, shown: u64) {
    p.send_scalars(1);
    let x = PscSize {
        degree: repeat_u32_vec(3, lt as usize),
        degree_y,
        values: shown as u32,
        with_y: true,
    };
    plan_psc(p, &x);
}

pub fn plan_layer_own(p: &mut Plan, x: &LayerRoundsSpec) {
    plan_zero(p, x.lt);
    if x.first_group {
        plan_zero(p, x.ls + x.lt);
        plan_zero(p, x.l_pd - x.ls);
    }
    p.send_scalars(x.ns * x.ni);
    plan_bat_sigma(p, x.ns);
    if x.l_ni > 0 {
        plan_join(p, x.l_ni);
    }
    plan_product_layer(p, x.l_ni + x.l_pd + x.lt);
    p.send_scalars(x.np * x.ni);
    plan_bat_sigma(p, x.np * x.ni);
    plan_token_sumcheck(p, x.lt, 2, x.no * x.ni);
    if x.with_terms {
        plan_token_sumcheck(p, x.lt, 1, x.shown_by_the_terms);
        plan_bat_sigma(p, 2);
    }
    let s = PscSize {
        degree: repeat_u32_vec(3, x.lam_s as usize),
        degree_y: 2,
        values: (2 + x.never_sent + x.weight_claims) as u32,
        with_y: true,
    };
    plan_psc(p, &s);
    plan_product_layer(p, x.ll + x.l_pf + x.lt);
    if x.routed {
        if x.ll > 1 {
            plan_join(p, x.ll - 1);
        }
        plan_product_layer(p, x.ll - 1 + x.lfe + x.lt);
    }
    if x.first_group {
        p.send_scalars(1);
    }
    plan_bat_sigma(p, x.weight_claims + (if x.first_group { 1 } else { 0 }));
    let m = PscSize {
        degree: repeat_u32_vec(3, x.lk_w as usize),
        degree_y: 1,
        values: 1,
        with_y: true,
    };
    plan_psc(p, &m);
}

// ---- LayerPlan (HPlan2 in vf_layers_plan.inc) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LayerPlan {
    pub g: u64,
    pub tl: HTailF2,
    pub fp: HFork,
    pub tp: Tail2,
    pub n_u: [u64; 3],
    pub ns: u32,
    pub used: u32,
    pub ncl: usize,
    pub n_lin: usize,
    pub n_batched: u64,
    pub lam_s: u32,
    pub own: LayerRoundsSpec,
}

fn opt_tsc_slots(n_t: u64, lt: u32, shown_terms: u64) -> Option<u64> {
    if n_t != 0 {
        tsc_slots(lt, shown_terms, 1, 0)
    } else {
        Some(0)
    }
}

fn bind_layer_prev_border(
    g: u64,
    tl: &mut HTailF2,
    fp: &HFork,
    tp: &Tail2,
    prev: &LayerPlan,
) -> bool {
    if prev.tl.ix.tx.len() == 0 || tl.ix.ft.len() == 0 {
        return false;
    }
    let prev_tx = prev.tl.ix.tx[prev.tl.ix.tx.len() - 1] as usize;
    let my_ft = tl.ix.ft[0] as usize;
    if !t2_same_shape(
        &prev.tp.nt[prev_tx],
        &prev.fp.trees[prev_tx],
        &tp.nt[my_ft],
        &fp.trees[my_ft],
    ) {
        return false;
    }
    let prev_root = (prev.tl.pk_mat.len() + prev.tl.ix.tx.len() - 1) as i32;
    if !tl.border_means(0, (g - 1) as i32, prev_root) {
        return false;
    }
    let prev_stream = match prev.tl.own_entry_by_name(b"xbO") {
        Some(v) => v,
        None => return false,
    };
    prev_stream.matches(&tl.pl_for[0])
}

fn sel_u64(c: bool, a: u64, b: u64) -> u64 {
    if c { a } else { b }
}

fn plan_layer_group_mats_tl(
    h: &ModelHdr,
    mp: &ModelPolicy,
    rp: &LayerReadPlan,
    mats_in: &[TMat],
) -> Option<(HTailF2, Vec<u32>)> {
    let mut mats = mats_in.to_vec();
    let mut tx_of: Vec<i32> = Vec::new();
    let mut ft: Vec<T2Foreign> = Vec::new();
    let mut a_tx: Vec<u32> = Vec::new();
    let mut ok_flag = true;
    let mut mu: usize = 0;
    while mu < mats.len() && ok_flag {
        let kind = mats[mu].kind;
        if kind == 0 && (mu == rp.i_xo || mu == rp.i_qa) {
            tx_of.push(a_tx.len() as i32);
            a_tx.push(2);
        } else if kind == 1 {
            tx_of.push(-1);
            let f_idx = ft.len();
            let f_ent = T2Foreign {
                name: ArrayName::prefixed_num(b'x', f_idx),
                k_cols: mats[mu].k,
                a: 2,
                m: mats[mu].m,
                wp: mats[mu].wp,
            };
            mats[mu].foreign = f_idx as i32;
            mats[mu].tt_off = 0;
            ft.push(f_ent);
        } else if kind == 2 {
            ok_flag = false;
        } else {
            tx_of.push(-1);
        }
        mu += 1;
    }
    if !ok_flag {
        return None;
    }
    let has_u = [false, false, true, false];
    let mut tl = HTailF2::empty();
    let lidb = if mp.lidb_seen { mp.lidb } else { 20 };
    if !tl.shape(mats, &tx_of, ft, has_u, h.tau, lidb) {
        return None;
    }
    Some((tl, a_tx))
}

struct LayerPlanCounts {
    l_ni: u32,
    lam_s: u32,
    ncl: usize,
    n_t: u64,
    ns_l: u64,
    np_l: u64,
    no_l: u64,
    shown_terms: u64,
    never_sent: u64,
    weight_claims: u64,
    n_lin_u64: u64,
    n_batched: u64,
    msg: u64,
}

fn plan_layer_group_counts(
    g: u64,
    h: &ModelHdr,
    mp: &ModelPolicy,
    y: &Lay,
    rp: &LayerReadPlan,
    tl: &HTailF2,
    lk_w: u32,
    p3: bool,
) -> Option<LayerPlanCounts> {
    let lam = y.lam;
    let lam_m = y.lam_m;
    let ni = y.ni;
    let l_ni = ceil_log2(ni);
    let mu_v = (l_ni + y.l_pd + h.lt) as usize;
    let mu_h = (h.ll + y.l_pf + h.lt) as usize;
    let mu_h2 = if p3 { (h.ll - 1 + y.l_fe + h.lt) as usize } else { 0 };
    if mu_v < 9 || mu_h < 9 || (p3 && mu_h2 < 9) {
        return None;
    }
    let wi = ceil_log2(lam);
    let mut tot = 4 * (1u64 << (wi + ceil_log2(h.d)))
        + (1u64 << (wi + ceil_log2(y.dq)))
        + (1u64 << (wi + ceil_log2(h.f)))
        + 2 * (1u64 << wi);
    if p3 {
        let wm = ceil_log2(lam_m);
        let le = ceil_log2(h.ne);
        tot += (1u64 << (wm + ceil_log2(h.d)))
            + (1u64 << wm)
            + 2 * (1u64 << (wm + le))
            + lam_m
                * (2 * (1u64 << (le + ceil_log2(h.d)))
                    + (1u64 << (le + ceil_log2(h.fe))));
    }
    let lam_s = ceil_log2(tot);
    let g0 = g == 0;
    let g0_u = sel_u64(g0, 1, 0);
    let ncl: usize = (6 * lam + sel_u64(p3, 4 * lam_m, 0) + g0_u) as usize;
    let n_t: u64 = sel_u64(rp.tsc_calls.len() > 0, 1, 0);
    let limbs = mp.residual_stream_limbs;
    let ns_l = led_ns(limbs) as u64;
    let np_l = led_np(limbs) as u64;
    let no_l = led_no(limbs) as u64;
    let lines_l = led_lines(limbs) as u64;
    let shown_terms: u64 = sel_u64(n_t != 0, 2 * lam + sel_u64(p3, lam_m * (1 + h.ne), 0), 0);
    let lin: u64 = (forest_lins(&y.fo_shape) as u64)
        + 3
        + (2 + (no_l + ns_l + lines_l) * ni)
        + shown_terms
        + 3
        + sel_u64(p3, 3 + lam_m, 0)
        + 3
        + g0_u
        + 3
        + 1;
    let n_x4: usize = ((rp.rd_af.len() as u64) * y.parts[0] * (y.mrow[0] >> h.la)
        + (rp.rd_qa.len() as u64) * (y.mrow[3] >> h.la)
        + (((rp.rd_xi.len() as u64) + g0_u + (rp.rd_xo.len() as u64)) * (y.mxb >> h.la))
        + (rp.rd_ad.len() as u64) * y.parts[1] * (y.mrow[1] >> h.lt)
        + (rp.rd_ar.len() as u64) * (y.mrow[2] >> h.lt)
        + (rp.rd_qs.len() as u64) * (y.mrow[3] >> h.lt)
        + 3) as usize;
    let mi_claims: u64 = sel_u64(mp.mi_tap_seen, mp.mi_tap as u64, 0);
    let n_lin_u64 = lin + (tl.lins(n_x4) as u64) + mi_claims;
    let n_batched = n_lin_u64 + tl.equations_f(n_x4);

    let never_sent: u64 = 1 + sel_u64(p3, lam_m, 0);
    let weight_claims: u64 = (ncl as u64) - g0_u;
    let f_el = try_opt!(forest_elems(&y.fo_shape));
    let v_sl = try_opt!(tsc_slots(h.lt, no_l * ni, 2, 0));
    let t_sl = try_opt!(opt_tsc_slots(n_t, h.lt, shown_terms));
    let sc_sl = try_opt!(sumcheck_slots_pub(RoundForm::Sum2, lam_s, 2 + never_sent + weight_claims, 2));
    let ws_sl = try_opt!(ws_fork_slots(lk_w));
    let sm_sl = try_opt!(tl.small_elems());
    let h2_sl = sel_u64(p3, layer_slots(mu_h2), 0);
    let msg = f_el
        + ns_l * ni
        + layer_slots(mu_v)
        + np_l * ni
        + v_sl
        + t_sl
        + sc_sl
        + layer_slots(mu_h)
        + h2_sl
        + g0_u
        + ws_sl
        + sm_sl;
    if msg >= (1u64 << 30) {
        return None;
    }
    Some(LayerPlanCounts {
        l_ni,
        lam_s,
        ncl,
        n_t,
        ns_l,
        np_l,
        no_l,
        shown_terms,
        never_sent,
        weight_claims,
        n_lin_u64,
        n_batched,
        msg,
    })
}

fn plan_layer_group_core(
    g: u64,
    h: &ModelHdr,
    mp: &ModelPolicy,
    y: &Lay,
    rp: &LayerReadPlan,
    mats_in: &[TMat],
    hb: u32,
    stated_hb: u32,
    lk_w: u32,
    p3: bool,
) -> Option<LayerPlan> {
    let (mut tl, a_tx) = try_opt!(plan_layer_group_mats_tl(h, mp, rp, mats_in));
    let c = try_opt!(plan_layer_group_counts(g, h, mp, y, rp, &tl, lk_w, p3));
    let xi_elems: u64 = sel_u64(
        g == 0,
        tl.mats[rp.i_xi].k * (tl.mats[rp.i_xi].m >> h.la),
        0,
    );
    let n_u2 = rp.w_w_elems + xi_elems;
    let n_u = [0u64, 0u64, n_u2];
    let mut fp = HFork::empty();
    let mut tp = Tail2::empty();
    if !tl.add_trees(&mut fp, &mut tp, n_u, &a_tx, hb, stated_hb) {
        return None;
    }
    if !t2_plan(&fp, &mut tp) {
        return None;
    }
    let need_ft: usize = if g > 0 { 1 } else { 0 };
    if tl.ix.ft.len() != need_ft {
        return None;
    }
    tl.owner_is(g as i32);
    let own = LayerRoundsSpec {
        lt: h.lt,
        ls: y.ls,
        l_ni: c.l_ni,
        l_pd: y.l_pd,
        ll: h.ll,
        l_pf: y.l_pf,
        lfe: y.l_fe,
        lam_s: c.lam_s,
        lk_w,
        ni: y.ni,
        ns: c.ns_l,
        np: c.np_l,
        no: c.no_l,
        with_terms: c.n_t != 0,
        shown_by_the_terms: c.shown_terms,
        never_sent: c.never_sent,
        weight_claims: c.weight_claims,
        first_group: g == 0,
        routed: p3,
    };
    Some(LayerPlan {
        g,
        tl,
        fp,
        tp,
        n_u,
        ns: c.msg as u32,
        used: c.msg as u32,
        ncl: c.ncl,
        n_lin: c.n_lin_u64 as usize,
        n_batched: c.n_batched,
        lam_s: c.lam_s,
        own,
    })
}

pub fn plan_layer_group(
    g: u64,
    h: &ModelHdr,
    mp: &ModelPolicy,
    y: &Lay,
    rp: &LayerReadPlan,
    mats_in: &[TMat],
    hb: u32,
    stated_hb: u32,
    lk_w: u32,
    p3: bool,
    prev_plan: Option<&LayerPlan>,
) -> Option<LayerPlan> {
    let mut lp = try_opt!(plan_layer_group_core(
        g, h, mp, y, rp, mats_in, hb, stated_hb, lk_w, p3,
    ));
    if g > 0 {
        let prev = try_opt!(prev_plan);
        if !bind_layer_prev_border(g, &mut lp.tl, &lp.fp, &lp.tp, prev) {
            return None;
        }
    }
    lp.fp.trim_l();
    Some(lp)
}

pub fn plan_layer_moments(lp: &LayerPlan, fo: &ForestShape, set: &Setting) -> Vec<Plan> {
    let mut out: Vec<Plan> = Vec::new();
    let mut m0 = Plan::new(*set, Scope::Request);
    forest_plan_rounds(&mut m0, fo);
    plan_layer_own(&mut m0, &lp.own);
    out.push(m0);

    let mut m1 = Plan::new(*set, Scope::Request);
    lp.tl.plan_rounds(&mut m1, 0);
    out.push(m1);

    let mut m2 = Plan::new(*set, Scope::Request);
    lp.tl.plan_rounds(&mut m2, 1);
    plan_bat_sigma(&mut m2, lp.n_batched);
    out.push(m2);
    out
}

// ---- Table directory for U3 ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct TableEntry {
    mat_kind: u8,
    pt_tag: u8,
    start: u64,
    len: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct LaterPhi {
    first: usize,
    count: usize,
    pt_tag: u8,
    is_long: bool,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct TableDir {
    entries: Vec<TableEntry>,
    fun: Vec<HFun>,
    later: Vec<LaterPhi>,
    p: u64,
    i_u3: u32,
}

impl TableDir {
    fn new(i_u3: u32) -> Self {
        TableDir {
            entries: Vec::new(),
            fun: Vec::new(),
            later: Vec::new(),
            p: 0,
            i_u3,
        }
    }

    fn add_fun(
        &mut self,
        mats: &[TMat],
        m0: usize,
        parts: u64,
        l_run: u64,
        phi: Vec<GoldilocksE>,
        mat_kind: u8,
        pt_tag: u8,
    ) -> bool {
        let first = self.p;
        let mut q: u64 = 0;
        while q < parts {
            let mat = &mats[m0 + (q as usize)];
            if l_run == 0 || (mat.m % l_run) != 0 {
                return false;
            }
            self.fun.push(HFun {
                m_idx: (m0 + (q as usize)) as i32,
                l_len: l_run,
                phi: phi.clone(),
                tree: 2,
                at: self.p,
            });
            self.p += mat.k * (mat.m / l_run);
            q += 1;
        }
        if self.p == first {
            return false;
        }
        self.entries.push(TableEntry {
            mat_kind,
            pt_tag,
            start: first,
            len: self.p - first,
        });
        true
    }

    fn add_tables(
        &mut self,
        mats: &[TMat],
        mat_kind: u8,
        m0: usize,
        parts: u64,
        pts: &[u8],
        is_long: bool,
        la_len: u64,
        t_len: u64,
    ) -> bool {
        let mut ok = true;
        let mut i: usize = 0;
        while i < pts.len() && ok {
            let pt_tag = pts[i];
            self.later.push(LaterPhi {
                first: self.fun.len(),
                count: parts as usize,
                pt_tag,
                is_long,
            });
            let l_run = if is_long { la_len } else { t_len };
            if !self.add_fun(mats, m0, parts, l_run, Vec::new(), mat_kind, pt_tag) {
                ok = false;
            }
            i += 1;
        }
        ok
    }

    fn find_tab(&self, mat_kind: u8, pt_tag: u8) -> Option<(u64, u64)> {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.entries.len() && found.is_none() {
            if self.entries[i].mat_kind == mat_kind && self.entries[i].pt_tag == pt_tag {
                found = Some(i);
            }
            i += 1;
        }
        match found {
            Some(idx) => Some((self.entries[idx].start, self.entries[idx].len)),
            None => None,
        }
    }

    fn u3_at(&self, f: &HFork, start: u64, len: u64, i: u64) -> Option<AffForm> {
        if i >= len {
            return None;
        }
        u_ent(f, self.i_u3, start + i)
    }
}

fn mat_kind_of_ten(mat: u32) -> u8 {
    match mat {
        0 => MAT_AF,
        1 => MAT_AD,
        2 => MAT_AR,
        _ => MAT_QA,
    }
}

fn short_a(td: &TableDir, f: &HFork, start: u64, len: u64, x: &Ten, i: u64, j: u64) -> Option<AffForm> {
    let mut s = AffForm::zero();
    let mut sc: u64 = 1;
    let mut l: u64 = 0;
    let mut ok = true;
    while l < x.nl && ok {
        let cell = ten_cell(&x.at(), l, i, j);
        match td.u3_at(f, start, len, cell) {
            Some(ent) => s.add_scaled(&ent, e_u64(sc)),
            None => ok = false,
        }
        sc *= 256;
        l += 1;
    }
    if ok { Some(s) } else { None }
}

fn long_a(
    td: &TableDir,
    f: &HFork,
    start: u64,
    len: u64,
    x: &Ten,
    s2: u64,
    i: u64,
    jh: u64,
) -> Option<AffForm> {
    let mut s = AffForm::zero();
    let mut sc: u64 = 1;
    let mut l: u64 = 0;
    let mut ok = true;
    while l < x.nl && ok {
        let cell = ten_cell(&x.at(), l, i, 0) / s2 + jh;
        match td.u3_at(f, start, len, cell) {
            Some(ent) => s.add_scaled(&ent, e_u64(sc)),
            None => ok = false,
        }
        sc *= 256;
        l += 1;
    }
    if ok { Some(s) } else { None }
}

fn xb_a(td: &TableDir, f: &HFork, y: &Lay, start: u64, len: u64, kh: u64) -> Option<AffForm> {
    let mut s = AffForm::zero();
    let mut sc: u64 = 1;
    let mut l: u64 = 0;
    let mut ok = true;
    while l < y.xb.nl && ok {
        let cell = ten_cell(&y.xb, l, 0, 0) / y.s2 + kh;
        match td.u3_at(f, start, len, cell) {
            Some(ent) => s.add_scaled(&ent, e_u64(sc)),
            None => ok = false,
        }
        sc *= 256;
        l += 1;
    }
    if ok { Some(s) } else { None }
}

fn sa_form(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    wh: &[GoldilocksE],
    ten_name: &[u8],
    i: u64,
    pt_tag: u8,
) -> Option<AffForm> {
    let t = try_opt!(y.find_ten(ten_name));
    let (tb, tl) = try_opt!(td.find_tab(mat_kind_of_ten(t.mat), pt_tag));
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut xh: usize = 0;
    while xh < wh.len() && ok {
        match long_a(td, f, tb, tl, &t, y.s2, i, xh as u64) {
            Some(la_f) => s.add_scaled(&la_f, wh[xh]),
            None => ok = false,
        }
        xh += 1;
    }
    if ok { Some(s) } else { None }
}

fn sba_form(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    wh: &[GoldilocksE],
    a: u64,
    b: u64,
    ten_name: &[u8],
    i: u64,
    pt_tag: u8,
    x0: u64,
) -> Option<AffForm> {
    let t = try_opt!(y.find_ten(ten_name));
    let (tb, tl) = try_opt!(td.find_tab(mat_kind_of_ten(t.mat), pt_tag));
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut xh = a / y.s2;
    let end = b / y.s2;
    while xh < end && ok {
        match long_a(td, f, tb, tl, &t, y.s2, i, xh - x0 / y.s2) {
            Some(la_f) => s.add_scaled(&la_f, wh[xh as usize]),
            None => ok = false,
        }
        xh += 1;
    }
    if ok { Some(s) } else { None }
}

fn sxs_a_form(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    d_model: u64,
    lam: u64,
    wh: &[GoldilocksE],
    pt_tag: u8,
    sg: u64,
) -> Option<AffForm> {
    let mk = if sg == 0 {
        MAT_XBI
    } else if sg == 2 * lam {
        MAT_XBO
    } else {
        MAT_AF
    };
    let (tb, tl) = try_opt!(td.find_tab(mk, pt_tag));
    let txs = try_opt!(y.find_ten(b"xs"));
    let mut s = AffForm::zero();
    let mut ok = true;
    let mut xh: u64 = 0;
    let n_blks = d_model / y.s2;
    while xh < n_blks && ok {
        let term = if sg == 0 || sg == 2 * lam {
            xb_a(td, f, y, tb, tl, xh)
        } else {
            long_a(td, f, tb, tl, &txs, y.s2, sg - 1, xh)
        };
        match term {
            Some(v) => s.add_scaled(&v, wh[xh as usize]),
            None => ok = false,
        }
        xh += 1;
    }
    if ok { Some(s) } else { None }
}

fn sh_a_form(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    ten_name: &[u8],
    pt_tag: u8,
    i: u64,
    j: u64,
) -> Option<AffForm> {
    let t = try_opt!(y.find_ten(ten_name));
    let (tb, tl) = try_opt!(td.find_tab(mat_kind_of_ten(t.mat), pt_tag));
    short_a(td, f, tb, tl, &t, i, j)
}

fn row4_at(td: &TableDir, f: &HFork, y: &Lay, pt_tag: u8, i: u64) -> Option<Row4Aff> {
    let trow = try_opt!(y.find_ten(b"row"));
    let (tb, tl) = try_opt!(td.find_tab(MAT_AR, pt_tag));
    let mut raw: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut j: u64 = 0;
    while j < 74 && ok {
        match td.u3_at(f, tb, tl, trow.off + i * 74 + j) {
            Some(v) => raw.push(v),
            None => ok = false,
        }
        j += 1;
    }
    if !ok {
        return None;
    }
    build_row4(&raw)
}

fn row5_at(td: &TableDir, f: &HFork, y: &Lay, pt_tag: u8, i: u64) -> Option<Row5Aff> {
    let trow = try_opt!(y.find_ten(b"row"));
    let (tb, tl) = try_opt!(td.find_tab(MAT_AR, pt_tag));
    let mut raw: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut j: u64 = 0;
    while j < 99 && ok {
        match td.u3_at(f, tb, tl, trow.off + i * 99 + j) {
            Some(v) => raw.push(v),
            None => ok = false,
        }
        j += 1;
    }
    if !ok {
        return None;
    }
    build_row5(&raw)
}

fn row_r_at(td: &TableDir, f: &HFork, y: &Lay, limbs: u32, pt_tag: u8, i: u64) -> Option<AffForm> {
    if limbs == 5 {
        let r5 = try_opt!(row5_at(td, f, y, pt_tag, i));
        Some(r5.r_val)
    } else {
        let r4 = try_opt!(row4_at(td, f, y, pt_tag, i));
        Some(r4.r_val)
    }
}

// ---- Call lookup helpers ----

fn find_seg_in_call(segs: &[crate::layers::model::SegD], target: ArrayName) -> Option<usize> {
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

fn find_call_of_seg(calls: &[CallD], sn: &[u8]) -> Option<(usize, usize)> {
    let target = ArrayName::from_bytes(sn);
    let mut found: Option<(usize, usize)> = None;
    let mut qi: usize = 0;
    while qi < calls.len() && found.is_none() {
        if let Some(si) = find_seg_in_call(&calls[qi].segs, target) {
            found = Some((qi, si));
        }
        qi += 1;
    }
    found
}

fn ew_of_seg(calls: &[CallD], call_zk: &[Vec<GoldilocksE>], ll: u32, sn: &[u8]) -> Option<Vec<GoldilocksE>> {
    let (qi, si) = try_opt!(find_call_of_seg(calls, sn));
    let c = &calls[qi];
    let zj = &call_zk[qi][(ll as usize)..];
    let e = eq_tab_msb(&zj[..(c.l_j as usize)]);
    let s = &c.segs[si];
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut x: usize = 0;
    while x < (s.n as usize) {
        w.push(e[s.pos[x] as usize]);
        x += 1;
    }
    Some(w)
}

fn ewh_of_seg(
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ll: u32,
    ls: u32,
    s2: u64,
    sn: &[u8],
) -> Option<Vec<GoldilocksE>> {
    let (qi, si) = try_opt!(find_call_of_seg(calls, sn));
    let c = &calls[qi];
    let zj = &call_zk[qi][(ll as usize)..];
    let (hi, _lo) = try_opt!(cut_last(&zj[..(c.l_j as usize)], ls as usize));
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

fn sum_e(v: &[GoldilocksE]) -> GoldilocksE {
    let mut s = zero_e();
    let mut i: usize = 0;
    while i < v.len() {
        s = add_e(s, v[i]);
        i += 1;
    }
    s
}

fn sum_range_e(v: &[GoldilocksE], a: u64, b: u64) -> GoldilocksE {
    let mut s = zero_e();
    let mut i = a as usize;
    let end = b as usize;
    while i < end {
        s = add_e(s, v[i]);
        i += 1;
    }
    s
}

fn site_form(
    w: GoldilocksE,
    sq: &AffForm,
    k: u32,
    form: u32,
    srh: Option<&AffForm>,
) -> AffForm {
    let o1 = e_u64(128);
    let o2 = e_u64(32896);
    let mut v = AffForm::constant(mul_e(w, pow2_e(k - 1)));
    v.add_scaled(sq, neg_e(pow2_e(k)));
    v = v.scale(pow2_e(t_of_shift(k)));
    if form != 0 {
        let mut r_part = AffForm::constant(mul_e(if form == 1 { o1 } else { o2 }, w));
        if let Some(rf) = srh {
            r_part.add_scaled(rf, one_e());
        }
        v.add_scaled(&r_part, neg_e(pow2_e(16)));
    }
    v
}

fn high_form(w: GoldilocksE, srh: &AffForm, k: u32, form: u32) -> AffForm {
    let o1 = e_u64(128);
    let o2 = e_u64(32896);
    let mut s = AffForm::constant(mul_e(if form == 1 { o1 } else { o2 }, w));
    s.add_scaled(srh, one_e());
    let top: u32 = if form == 1 { 24 } else { 32 };
    let kk = if k > 16 { k } else { 16 };
    s.scale(pow2_e(top - kk))
}

// ---- LINE(sn, lam) (vf_layers_check.inc:393-549) ----

fn line_g_u_one_part(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    mp: &ModelPolicy,
    wh: &[GoldilocksE],
    w_sum: GoldilocksE,
    start: u64,
    end: u64,
    is_full: bool,
    lam: u64,
    up: bool,
    form: u32,
    k_val: u32,
) -> Option<AffForm> {
    let qn: &[u8] = if up { b"u" } else { b"gi" };
    let rh: &[u8] = if up { b"ru" } else { b"rg" };
    let sq = if up || !mp.gcl {
        try_opt!(sba_form(td, f, y, wh, start, end, qn, lam, PT_Z, 0))
    } else {
        let mut a = try_opt!(sba_form(td, f, y, wh, start, end, b"g0", lam, PT_Z, 0));
        let b = try_opt!(sba_form(td, f, y, wh, start, end, b"gh", lam, PT_Z, 0));
        a.add_scaled(&b, e_u64(256));
        a
    };
    let srh = if form != 0 {
        let form_r = if is_full {
            try_opt!(sa_form(td, f, y, wh, rh, lam, PT_Z))
        } else {
            try_opt!(sba_form(td, f, y, wh, start, end, rh, lam, PT_Z, 0))
        };
        Some(form_r)
    } else {
        None
    };
    match &srh {
        Some(r) => Some(site_form(w_sum, &sq, k_val, form, Some(r))),
        None => Some(site_form(w_sum, &sq, k_val, form, None)),
    }
}

fn line_g_u(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
    up: bool,
    mo: bool,
) -> Option<AffForm> {
    let form = if up { mp.digit_forms[4] } else { mp.digit_forms[3] };
    let k_main = kl_of(kl, l, if up { LKU } else { LKG });
    if !mo {
        return line_g_u_one_part(td, f, y, mp, wh, w, 0, h.f, true, lam, up, form, k_main);
    }
    let fe = h.fe;
    let mut res = try_opt!(line_g_u_one_part(
        td, f, y, mp, wh, sum_range_e(ew, 0, fe), 0, fe, false, lam, up, form, k_main
    ));
    let k_routed = klm_of(kl, l, if up { 2 } else { 1 });
    let part1 = try_opt!(line_g_u_one_part(
        td, f, y, mp, wh, sum_range_e(ew, fe, h.f), fe, h.f, false, lam, up, form, k_routed
    ));
    res.add_scaled(&part1, one_e());
    Some(res)
}

fn line_gh_uh(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
    up: bool,
    mo: bool,
) -> Option<AffForm> {
    let rh: &[u8] = if up { b"ru" } else { b"rg" };
    let form = if up { mp.digit_forms[4] } else { mp.digit_forms[3] };
    let k_main = kl_of(kl, l, if up { LKU } else { LKG });
    if !mo {
        let srh = try_opt!(sa_form(td, f, y, wh, rh, lam, PT_Z));
        return Some(high_form(w, &srh, k_main, form));
    }
    let fe = h.fe;
    let srh0 = try_opt!(sba_form(td, f, y, wh, 0, fe, rh, lam, PT_Z, 0));
    let mut res = high_form(sum_range_e(ew, 0, fe), &srh0, k_main, form);
    let srh1 = try_opt!(sba_form(td, f, y, wh, fe, h.f, rh, lam, PT_Z, 0));
    let part1 = high_form(
        sum_range_e(ew, fe, h.f),
        &srh1,
        klm_of(kl, l, if up { 2 } else { 1 }),
        form,
    );
    res.add_scaled(&part1, one_e());
    Some(res)
}

fn line_o_d(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
    is_o: bool,
) -> Option<AffForm> {
    let mut sq = if is_o {
        let mut a = try_opt!(sxs_a_form(td, f, y, h.d, y.lam, wh, PT_Z, 2 * lam + 1));
        let b = try_opt!(sxs_a_form(td, f, y, h.d, y.lam, wh, PT_Z, 2 * lam));
        a.add_scaled(&b, neg_e(one_e()));
        a
    } else {
        let mut a = try_opt!(sxs_a_form(td, f, y, h.d, y.lam, wh, PT_Z, 2 * lam + 2));
        let b = try_opt!(sxs_a_form(td, f, y, h.d, y.lam, wh, PT_Z, 2 * lam + 1));
        a.add_scaled(&b, neg_e(one_e()));
        a
    };
    if bound_mi.steer_slots_policy > 0 {
        let write_site = if is_o {
            MI_STEER_SITE_POST_ATTN
        } else {
            MI_STEER_SITE_POST_FFN
        };
        let delta = match steer_eval_site_delta_e(
            &bound_mi.steer_slots,
            &bound_mi.tap_slots,
            l as u32,
            write_site,
            y.t_len as u32,
            req_r,
            req_e,
            zt_f,
            ew,
        ) {
            Ok(d_val) => d_val,
            Err(_) => return None,
        };
        if !delta.is_zero() {
            sq.c = sub_e(sq.c, delta);
        }
    }
    let k = kl_of(kl, l, if is_o { LKO } else { LKD });
    let form = if is_o { mp.digit_forms[2] } else { mp.digit_forms[5] };
    let rh: &[u8] = if is_o { b"ro" } else { b"rd" };
    let srh = if form != 0 {
        Some(try_opt!(sa_form(td, f, y, wh, rh, lam, PT_Z)))
    } else {
        None
    };
    match &srh {
        Some(r) => Some(site_form(w, &sq, k, form, Some(r))),
        None => Some(site_form(w, &sq, k, form, None)),
    }
}

fn line_moe_lr(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    mp: &ModelPolicy,
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam_m: u64,
    ne: u64,
    kr: u32,
    f_r: u32,
) -> Option<AffForm> {
    let mut q = AffForm::zero();
    let mut ok = true;
    let mut x: u64 = 0;
    while x < ne && ok {
        if mp.rcl {
            match (sh_a_form(td, f, y, b"ly", PT_ZT, lam_m, x), sh_a_form(td, f, y, b"l3", PT_ZT, lam_m, x)) {
                (Some(ly), Some(l3)) => {
                    q.add_scaled(&ly, scale_e(8, ew[x as usize]));
                    q.add_scaled(&l3, ew[x as usize]);
                }
                _ => ok = false,
            }
        } else {
            match sh_a_form(td, f, y, b"lr", PT_ZT, lam_m, x) {
                Some(lr) => q.add_scaled(&lr, ew[x as usize]),
                None => ok = false,
            }
        }
        x += 1;
    }
    let mut srh_val = AffForm::zero();
    if f_r != 0 {
        let mut x2: u64 = 0;
        while x2 < ne && ok {
            match sh_a_form(td, f, y, b"rl", PT_ZT, lam_m, x2) {
                Some(rl) => srh_val.add_scaled(&rl, ew[x2 as usize]),
                None => ok = false,
            }
            x2 += 1;
        }
    }
    if !ok {
        return None;
    }
    let srh_opt = if f_r != 0 { Some(&srh_val) } else { None };
    Some(site_form(w, &q, kr, f_r, srh_opt))
}

fn sum_scaled_sh_a(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    ten_nm: &[u8],
    lam_m: u64,
    ne: u64,
    ew: &[GoldilocksE],
    mult: u64,
) -> Option<AffForm> {
    let mut a = AffForm::zero();
    let mut ok = true;
    let mut x: u64 = 0;
    while x < ne && ok {
        match sh_a_form(td, f, y, ten_nm, PT_ZT, lam_m, x) {
            Some(v) => a.add_scaled(&v, scale_e(mult, ew[x as usize])),
            None => ok = false,
        }
        x += 1;
    }
    if ok { Some(a) } else { None }
}

fn line_moe_segs_part2(
    sn: &[u8],
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    mp: &ModelPolicy,
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam_m: u64,
    ne: u64,
    kr: u32,
    f_r: u32,
) -> Option<AffForm> {
    if slice_eq(sn, b"LH") {
        let mut s = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < ne && ok {
            match sh_a_form(td, f, y, b"rl", PT_ZT, lam_m, x) {
                Some(rl) => s.add_scaled(&rl, ew[x as usize]),
                None => ok = false,
            }
            x += 1;
        }
        if ok { Some(high_form(w, &s, kr, f_r)) } else { None }
    } else if slice_eq(sn, b"SEL") {
        sum_scaled_sh_a(td, f, y, b"sel", lam_m, ne, ew, 128)
    } else if slice_eq(sn, b"L3") {
        sum_scaled_sh_a(td, f, y, b"l3", lam_m, ne, ew, 32)
    } else if slice_eq(sn, b"MR") {
        let sc = try_opt!(sh_a_form(td, f, y, b"sc", PT_ZT, lam_m, 0));
        let mut a = AffForm::constant(pow2_e(if mp.gcl { 14 } else { 15 }));
        a.add_scaled(&sc, pow2_e(17));
        Some(a.scale(ew[0]))
    } else if slice_eq(sn, b"CLR") {
        let mut a = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < ne && ok {
            match (
                sh_a_form(td, f, y, b"ly", PT_ZT, lam_m, x),
                sh_a_form(td, f, y, b"lr", PT_ZT, lam_m, x),
                sh_a_form(td, f, y, b"l3", PT_ZT, lam_m, x),
            ) {
                (Some(mut term), Some(lr), Some(l3)) => {
                    term.add_scaled(&lr, pow2_e(25));
                    term.add_scaled(&l3, neg_e(pow2_e(25)));
                    a.add_scaled(&term, ew[x as usize]);
                }
                _ => ok = false,
            }
            x += 1;
        }
        if ok {
            a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 39))));
            Some(a)
        } else {
            None
        }
    } else {
        None
    }
}

fn line_moe_segs(
    sn: &[u8],
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    ew: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
) -> Option<AffForm> {
    let lam_m = lam / 2;
    let ne = h.ne;
    let kr = klm_of(kl, l, 0);
    let f_r = mp.digit_forms[6];
    if slice_eq(sn, b"XR") {
        let mut b = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < h.d && ok {
            match sh_a_form(td, f, y, b"xr", PT_ZT, lam_m, x) {
                Some(v) => b.add_scaled(&v, ew[x as usize]),
                None => ok = false,
            }
            x += 1;
        }
        if !ok { return None; }
        let mut out = AffForm::constant(mul_e(pow2_e(15), w));
        out.add_scaled(&b, neg_e(pow2_e(16)));
        Some(out)
    } else if slice_eq(sn, b"LR") {
        line_moe_lr(td, f, y, mp, ew, w, lam_m, ne, kr, f_r)
    } else if slice_eq(sn, b"LT") {
        let mut a = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < ne && ok {
            match sh_a_form(td, f, y, b"lr", PT_ZT, lam_m, x) {
                Some(mut lr) => {
                    lr.c = add_e(lr.c, pow2_e(14));
                    a.add_scaled(&lr, scale_e(2, ew[x as usize]));
                }
                None => ok = false,
            }
            x += 1;
        }
        if ok { Some(a) } else { None }
    } else if is_dd(sn) {
        let mut a = AffForm::zero();
        let mut tail = AffForm::zero();
        let mut ok = true;
        let mut x = ne;
        while x > 0 && ok {
            x -= 1;
            match (sh_a_form(td, f, y, b"lr", PT_ZT, lam_m, x), sh_a_form(td, f, y, b"sel", PT_ZT, lam_m, x)) {
                (Some(mut sum), Some(sel)) => {
                    sum.add_scaled(&tail, one_e());
                    a.add_scaled(&sum, neg_e(ew[x as usize]));
                    tail.add_scaled(&sel, one_e());
                }
                _ => ok = false,
            }
        }
        if ok { Some(a) } else { None }
    } else {
        line_moe_segs_part2(sn, td, f, y, mp, ew, w, lam_m, ne, kr, f_r)
    }
}

fn line_seg_qk(
    sn: &[u8],
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    mp: &ModelPolicy,
    kl: &KlScales,
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    lam: u64,
    l: usize,
) -> Option<AffForm> {
    let f_qk = mp.digit_forms[0];
    let mut a = AffForm::zero();
    let mut ok = true;
    let mut b_i: usize = 0;
    while b_i < 2 && ok {
        let a0 = if b_i != 0 { y.dq } else { 0 };
        let b0 = if b_i != 0 { y.nqk } else { y.dq };
        let k = kl_of(kl, l, if b_i != 0 { LKK } else { LKQ });
        let w_b = sum_range_e(ew, a0, b0);
        if slice_eq(sn, b"QK") {
            let sq = sba_form(td, f, y, wh, a0, b0, b"qkw", lam, PT_Z, 0);
            let srh = if f_qk != 0 { sba_form(td, f, y, wh, a0, b0, b"rqk", lam, PT_Z, 0) } else { Some(AffForm::zero()) };
            match (sq, srh) {
                (Some(sqv), Some(srhv)) => {
                    let srh_opt = if f_qk != 0 { Some(&srhv) } else { None };
                    let p = site_form(w_b, &sqv, k, f_qk, srh_opt);
                    a.add_scaled(&p, one_e());
                }
                _ => ok = false,
            }
        } else {
            match sba_form(td, f, y, wh, a0, b0, b"rqk", lam, PT_Z, 0) {
                Some(srh) => {
                    let p = high_form(w_b, &srh, k, f_qk);
                    a.add_scaled(&p, one_e());
                }
                None => ok = false,
            }
        }
        b_i += 1;
    }
    if ok { Some(a) } else { None }
}

fn line_seg_form_part3(
    sn: &[u8],
    lam: u64,
    l: usize,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    w: GoldilocksE,
) -> Option<AffForm> {
    if slice_eq(sn, b"CQK") {
        let mut a = try_opt!(sa_form(td, f, y, wh, b"qkw", lam, PT_Z));
        let q_f = try_opt!(sba_form(td, f, y, wh, 0, y.dq, b"q", lam, PT_Z, 0));
        let k_f = try_opt!(sba_form(td, f, y, wh, y.dq, y.nqk, b"kx", lam, PT_Z, y.dq));
        a.add_scaled(&q_f, pow2_e(28));
        a.add_scaled(&k_f, pow2_e(28));
        a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 39))));
        Some(a)
    } else if slice_eq(sn, b"CV") {
        let mut a = try_opt!(sa_form(td, f, y, wh, b"vw", lam, PT_Z));
        let v_f = try_opt!(sa_form(td, f, y, wh, b"v", lam, PT_Z));
        a.add_scaled(&v_f, pow2_e(28));
        a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 39))));
        Some(a)
    } else if slice_eq(sn, b"F") {
        let mut a = if mp.gcl {
            let mut g0 = try_opt!(sa_form(td, f, y, wh, b"g0", lam, PT_Z));
            let gc = try_opt!(sa_form(td, f, y, wh, b"gc", lam, PT_Z));
            g0.add_scaled(&gc, e_u64(256));
            g0
        } else {
            try_opt!(sa_form(td, f, y, wh, b"gi", lam, PT_Z))
        };
        let s_f = try_opt!(sa_form(td, f, y, wh, b"s", lam, PT_Z));
        a.add_scaled(&s_f, pow2_e(28));
        a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 40))));
        Some(a)
    } else if slice_eq(sn, b"G0") {
        let mut a = try_opt!(sa_form(td, f, y, wh, b"g0", lam, PT_Z));
        a.c = add_e(a.c, mul_e(w, e_u64(128)));
        Some(a)
    } else if slice_eq(sn, b"CG") {
        let mut a = try_opt!(sa_form(td, f, y, wh, b"gh", lam, PT_Z));
        let gc = try_opt!(sa_form(td, f, y, wh, b"gc", lam, PT_Z));
        a.add_scaled(&gc, pow2_e(28));
        a.c = add_e(a.c, mul_e(w, e_u64(49152 + (1u64 << 35) + (1u64 << 40))));
        Some(a)
    } else {
        line_moe_segs(sn, td, f, y, h, mp, kl, ew, w, lam, l)
    }
}

fn line_seg_form_part2(
    sn: &[u8],
    lam: u64,
    l: usize,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    wh: &[GoldilocksE],
    ew: &[GoldilocksE],
    w: GoldilocksE,
) -> Option<AffForm> {
    if slice_eq(sn, b"V") {
        let f_v = mp.digit_forms[1];
        let sq = try_opt!(sa_form(td, f, y, wh, b"vw", lam, PT_Z));
        let srh_val = if f_v != 0 { try_opt!(sa_form(td, f, y, wh, b"rv", lam, PT_Z)) } else { AffForm::zero() };
        let srh_opt = if f_v != 0 { Some(&srh_val) } else { None };
        Some(site_form(w, &sq, kl_of(kl, l, LKV), f_v, srh_opt))
    } else if slice_eq(sn, b"OH") {
        let srh = try_opt!(sa_form(td, f, y, wh, b"ro", lam, PT_Z));
        Some(high_form(w, &srh, kl_of(kl, l, LKO), mp.digit_forms[2]))
    } else if slice_eq(sn, b"DH") {
        let srh = try_opt!(sa_form(td, f, y, wh, b"rd", lam, PT_Z));
        Some(high_form(w, &srh, kl_of(kl, l, LKD), mp.digit_forms[5]))
    } else if slice_eq(sn, b"VH") {
        let srh = try_opt!(sa_form(td, f, y, wh, b"rv", lam, PT_Z));
        Some(high_form(w, &srh, kl_of(kl, l, LKV), mp.digit_forms[1]))
    } else if slice_eq(sn, b"ROW") {
        let trow = try_opt!(y.find_ten(b"row"));
        let (tb, tl) = try_opt!(td.find_tab(MAT_AR, PT_ZT));
        let nr_l = led_nr(mp.residual_stream_limbs) as u64;
        let n = ew.len() as u64;
        let mut a = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < n && ok {
            let np = x / nr_l;
            let idx = x % nr_l;
            let mu_val = led_mu(mp.residual_stream_limbs, idx as usize);
            match td.u3_at(f, tb, tl, trow.off + (2 * lam + np) * nr_l + idx) {
                Some(mut cell) => {
                    cell.c = add_e(cell.c, e_u64(128));
                    a.add_scaled(&cell, scale_e(mu_val, ew[x as usize]));
                }
                None => ok = false,
            }
            x += 1;
        }
        if ok { Some(a) } else { None }
    } else if slice_eq(sn, b"CN1") || slice_eq(sn, b"CN2") {
        let is1 = slice_eq(sn, b"CN1");
        let mut b = AffForm::zero();
        let mut ok = true;
        let mut x: u64 = 0;
        while x < h.d && ok {
            let sh_res = if is1 {
                sh_a_form(td, f, y, b"a", PT_ZT, lam, x)
            } else {
                sh_a_form(td, f, y, b"m", PT_ZT, lam, x)
            };
            match sh_res {
                Some(v) => b.add_scaled(&v, ew[x as usize]),
                None => ok = false,
            }
            x += 1;
        }
        if !ok { return None; }
        let mut a = if is1 {
            try_opt!(sa_form(td, f, y, wh, b"aw", lam, PT_Z))
        } else {
            try_opt!(sa_form(td, f, y, wh, b"mw", lam, PT_Z))
        };
        a.add_scaled(&b, pow2_e(28));
        a.c = add_e(a.c, mul_e(w, e_u64((1u64 << 15) + (1u64 << 39))));
        Some(a)
    } else {
        line_seg_form_part3(sn, lam, l, td, f, y, h, mp, kl, wh, ew, w)
    }
}

fn opt_ewh_of_seg(
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ll: u32,
    ls: u32,
    s2: u64,
    n: u64,
    sn: &[u8],
) -> Option<Vec<GoldilocksE>> {
    if (n % s2) == 0 && !slice_eq(sn, b"ROW") {
        ewh_of_seg(calls, call_zk, ll, ls, s2, sn)
    } else {
        Some(Vec::new())
    }
}

fn line_n1_n2(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    kl: &KlScales,
    wh: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
    n1: bool,
) -> Option<AffForm> {
    let sq_nm: &[u8] = if n1 { b"aw" } else { b"mw" };
    let sr_nm: &[u8] = if n1 { b"ra" } else { b"rm" };
    let sq = try_opt!(sa_form(td, f, y, wh, sq_nm, lam, PT_Z));
    let srh = try_opt!(sa_form(td, f, y, wh, sr_nm, lam, PT_Z));
    let k = kl_of(kl, l, if n1 { LK1 } else { LK2 });
    Some(site_form(w, &sq, k, 2, Some(&srh)))
}

fn line_n1h_n2h(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    kl: &KlScales,
    wh: &[GoldilocksE],
    w: GoldilocksE,
    lam: u64,
    l: usize,
    n1: bool,
) -> Option<AffForm> {
    let sr_nm: &[u8] = if n1 { b"ra" } else { b"rm" };
    let srh = try_opt!(sa_form(td, f, y, wh, sr_nm, lam, PT_Z));
    let k = kl_of(kl, l, if n1 { LK1 } else { LK2 });
    Some(high_form(w, &srh, k, 2))
}

fn line_seg_form(
    sn: &[u8],
    lam: u64,
    g: u64,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    ll: u32,
    p3: bool,
) -> Option<AffForm> {
    let l = (g * y.lam + lam) as usize;
    let mo = p3 && ((lam & 1) == 1);
    let ew = try_opt!(ew_of_seg(calls, call_zk, ll, sn));
    let n = ew.len() as u64;
    let w = sum_e(&ew);
    let wh = try_opt!(opt_ewh_of_seg(calls, call_zk, ll, y.ls, y.s2, n, sn));
    if slice_eq(sn, b"G") {
        line_g_u(td, f, y, h, mp, kl, &wh, &ew, w, lam, l, false, mo)
    } else if slice_eq(sn, b"U") {
        line_g_u(td, f, y, h, mp, kl, &wh, &ew, w, lam, l, true, mo)
    } else if slice_eq(sn, b"GH") {
        line_gh_uh(td, f, y, h, mp, kl, &wh, &ew, w, lam, l, false, mo)
    } else if slice_eq(sn, b"UH") {
        line_gh_uh(td, f, y, h, mp, kl, &wh, &ew, w, lam, l, true, mo)
    } else if slice_eq(sn, b"UT") {
        let mut a = try_opt!(sa_form(td, f, y, &wh, b"u", lam, PT_Z));
        a.c = add_e(a.c, mul_e(pow2_e(LBU), w));
        Some(a)
    } else if slice_eq(sn, b"QK") || slice_eq(sn, b"QKH") {
        line_seg_qk(sn, td, f, y, mp, kl, &wh, &ew, lam, l)
    } else if slice_eq(sn, b"N1") {
        line_n1_n2(td, f, y, kl, &wh, w, lam, l, true)
    } else if slice_eq(sn, b"N2") {
        line_n1_n2(td, f, y, kl, &wh, w, lam, l, false)
    } else if slice_eq(sn, b"N1H") {
        line_n1h_n2h(td, f, y, kl, &wh, w, lam, l, true)
    } else if slice_eq(sn, b"N2H") {
        line_n1h_n2h(td, f, y, kl, &wh, w, lam, l, false)
    } else if slice_eq(sn, b"O") {
        line_o_d(td, f, y, h, mp, kl, bound_mi, req_r, req_e, zt_f, &wh, &ew, w, lam, l, true)
    } else if slice_eq(sn, b"D") {
        line_o_d(td, f, y, h, mp, kl, bound_mi, req_r, req_e, zt_f, &wh, &ew, w, lam, l, false)
    } else {
        line_seg_form_part2(sn, lam, l, td, f, y, h, mp, kl, &wh, &ew, w)
    }
}

// ---- Batched inner-product sumcheck panels ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
enum PanelKind {
    AcG,
    AcU,
    AcV,
    AcO,
    AcD,
    AcLR,
    TsN1,
    TsN2,
    TsQK,
    TsXR,
    TsDD,
    TsMR,
    TsTriG,
    TsTriU,
    TsTriD,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
struct SBlk {
    kind: PanelKind,
    tri: bool,
    moe_set: bool,
    v0: i64,
    claim: usize,
    ec: GoldilocksE,
    ni: u64,
    ny: u64,
    wy: u32,
    w: u32,
    off: u64,
    wt: Vec<GoldilocksE>,
    sl: Vec<GoldilocksE>,
    lm: u64,
    virt: i64,
}

fn build_one_ac_panel(
    y: &Lay,
    h: &ModelHdr,
    kl: &KlScales,
    g: u64,
    sname: ArrayName,
    el: &[GoldilocksE],
    ec: GoldilocksE,
    bl: &mut Vec<SBlk>,
    next_v: &mut u32,
) {
    let sn = sname.as_bytes();
    let lam_n = y.lam;
    let lam_m = y.lam_m;
    let mut add_plain = false;
    let mut pk = PanelKind::AcG;
    let mut moe_set = false;
    let mut ny: u64 = 0;
    let mut virt: i64 = -1;
    let mut kl_field: usize = LKG;
    let mut is_moe_kl = false;
    if slice_eq(sn, b"G") {
        add_plain = true;
        pk = PanelKind::AcG;
        ny = h.d;
        kl_field = LKG;
    } else if slice_eq(sn, b"U") {
        add_plain = true;
        pk = PanelKind::AcU;
        ny = h.d;
        kl_field = LKU;
    } else if slice_eq(sn, b"V") {
        add_plain = true;
        pk = PanelKind::AcV;
        ny = h.d;
        kl_field = LKV;
    } else if slice_eq(sn, b"O") {
        add_plain = true;
        pk = PanelKind::AcO;
        ny = y.dq;
        kl_field = LKO;
    } else if slice_eq(sn, b"D") {
        add_plain = true;
        pk = PanelKind::AcD;
        ny = h.f;
        virt = 0;
        kl_field = LKD;
    } else if slice_eq(sn, b"LR") {
        add_plain = true;
        pk = PanelKind::AcLR;
        moe_set = true;
        ny = h.d;
        is_moe_kl = true;
    }
    if !add_plain {
        return;
    }
    let ni = if moe_set { lam_m } else { lam_n };
    let wy = ceil_log2(ny);
    let w = ceil_log2(ni) + wy;
    let mut wt: Vec<GoldilocksE> = Vec::new();
    let mut i: u64 = 0;
    while i < ni {
        let lam = if moe_set { 2 * i + 1 } else { i };
        let l = (g * lam_n + lam) as usize;
        let sh = if is_moe_kl { klm_of(kl, l, 0) } else { kl_of(kl, l, kl_field) };
        wt.push(mul_e(el[lam as usize], pow2_e(t_of_shift(sh))));
        i += 1;
    }
    let v0 = *next_v as i64;
    *next_v += ni as u32;
    bl.push(SBlk {
        kind: pk,
        tri: false,
        moe_set,
        v0,
        claim: 0,
        ec,
        ni,
        ny,
        wy,
        w,
        off: 0,
        wt,
        sl: Vec::new(),
        lm: 0,
        virt,
    });
}

fn build_one_ts_panel(
    y: &Lay,
    h: &ModelHdr,
    kl: &KlScales,
    g: u64,
    calls: &[CallD],
    fo: &HForestRun,
    f: &HFork,
    s_sel: u32,
    ll: u32,
    p3: bool,
    sname: ArrayName,
    el: &[GoldilocksE],
    ec: GoldilocksE,
    bl: &mut Vec<SBlk>,
    next_v: &mut u32,
) -> bool {
    let sn = sname.as_bytes();
    let lam_n = y.lam;
    let lam_m = y.lam_m;
    let ne = h.ne;
    let le = if ne > 0 { ceil_log2(ne) } else { 0 };
    if slice_eq(sn, b"N1") || slice_eq(sn, b"N2") {
        let w = ceil_log2(lam_n);
        let mut wt: Vec<GoldilocksE> = Vec::new();
        let mut i: u64 = 0;
        while i < lam_n {
            wt.push(el[i as usize]);
            i += 1;
        }
        bl.push(SBlk {
            kind: if slice_eq(sn, b"N2") { PanelKind::TsN2 } else { PanelKind::TsN1 },
            tri: false,
            moe_set: false,
            v0: -1,
            claim: 1,
            ec,
            ni: lam_n,
            ny: 1,
            wy: 0,
            w,
            off: 0,
            wt,
            sl: Vec::new(),
            lm: 0,
            virt: -1,
        });
        return true;
    }
    if slice_eq(sn, b"QK") {
        let ny = h.d;
        let wy = ceil_log2(ny);
        let w = ceil_log2(lam_n) + wy;
        let mut wt: Vec<GoldilocksE> = Vec::new();
        let mut i: u64 = 0;
        while i < lam_n {
            let l = (g * lam_n + i) as usize;
            wt.push(mul_e(el[i as usize], pow2_e(t_of_shift(kl_of(kl, l, LKQ)))));
            i += 1;
        }
        let v0 = *next_v as i64;
        *next_v += lam_n as u32;
        bl.push(SBlk {
            kind: PanelKind::TsQK,
            tri: false,
            moe_set: false,
            v0,
            claim: 1,
            ec,
            ni: lam_n,
            ny,
            wy,
            w,
            off: 0,
            wt,
            sl: Vec::new(),
            lm: 0,
            virt: -1,
        });
        return true;
    }
    if !p3 {
        return true;
    }
    if slice_eq(sn, b"XR") {
        let w = ceil_log2(lam_m);
        let mut wt: Vec<GoldilocksE> = Vec::new();
        let mut i: u64 = 0;
        while i < lam_m {
            wt.push(el[(2 * i + 1) as usize]);
            i += 1;
        }
        bl.push(SBlk {
            kind: PanelKind::TsXR,
            tri: false,
            moe_set: true,
            v0: -1,
            claim: 1,
            ec,
            ni: lam_m,
            ny: 1,
            wy: 0,
            w,
            off: 0,
            wt,
            sl: Vec::new(),
            lm: 0,
            virt: -1,
        });
        return true;
    }
    if is_dd(sn) || slice_eq(sn, b"MR") {
        let ew = match ew_of_seg(calls, &fo.call_zk, ll, sn) {
            Some(v) => v,
            None => return false,
        };
        let dd_f = is_dd(sn);
        let ws = if dd_f { sum_e(&ew) } else { ew[0] };
        let wy = ceil_log2(ne);
        let w = ceil_log2(lam_m) + wy;
        let mut wt: Vec<GoldilocksE> = Vec::new();
        let mut i: u64 = 0;
        while i < lam_m {
            wt.push(mul_e(el[(2 * i + 1) as usize], ws));
            i += 1;
        }
        bl.push(SBlk {
            kind: if dd_f { PanelKind::TsDD } else { PanelKind::TsMR },
            tri: false,
            moe_set: true,
            v0: -1,
            claim: 1,
            ec,
            ni: lam_m,
            ny: ne,
            wy,
            w,
            off: 0,
            wt,
            sl: Vec::new(),
            lm: 0,
            virt: -1,
        });
        return true;
    }
    if slice_eq(sn, b"G") || slice_eq(sn, b"U") || slice_eq(sn, b"D") {
        let is_d = slice_eq(sn, b"D");
        let is_u = slice_eq(sn, b"U");
        let mut ok = true;
        let mut lm: u64 = 0;
        while lm < lam_m && ok {
            let lam = 2 * lm + 1;
            let l = (g * lam_n + lam) as usize;
            let mut sl: Vec<GoldilocksE> = Vec::new();
            let mut e_i: u64 = 0;
            while e_i < ne && ok {
                match f.shown(s_sel + ((lm * ne + e_i) as u32)) {
                    Some(sv) => sl.push(sv),
                    None => ok = false,
                }
                e_i += 1;
            }
            if ok {
                let (pk, nk, virt, sh) = if is_d {
                    (PanelKind::TsTriD, h.fe, 1 + (lm as i64), kl_of(kl, l, LKD))
                } else if is_u {
                    (PanelKind::TsTriU, h.d, -1, klm_of(kl, l, 2))
                } else {
                    (PanelKind::TsTriG, h.d, -1, klm_of(kl, l, 1))
                };
                let wy = ceil_log2(nk);
                let w = le + wy;
                let mut wt: Vec<GoldilocksE> = Vec::new();
                wt.push(mul_e(el[lam as usize], pow2_e(t_of_shift(sh))));
                let v0 = *next_v as i64;
                *next_v += 1;
                bl.push(SBlk {
                    kind: pk,
                    tri: true,
                    moe_set: true,
                    v0,
                    claim: 1,
                    ec,
                    ni: ne,
                    ny: nk,
                    wy,
                    w,
                    off: 0,
                    wt,
                    sl,
                    lm,
                    virt,
                });
            }
            lm += 1;
        }
        return ok;
    }
    true
}

fn build_panels(
    y: &Lay,
    h: &ModelHdr,
    kl: &KlScales,
    g: u64,
    calls: &[CallD],
    fo: &HForestRun,
    ac: &[usize],
    ts: &[usize],
    f: &HFork,
    s_sel: u32,
    ll: u32,
    p3: bool,
) -> Option<(Vec<SBlk>, u32)> {
    let mut bl: Vec<SBlk> = Vec::new();
    let mut next_v: u32 = 0;

    let mut ci: usize = 0;
    while ci < ac.len() {
        let q = ac[ci];
        let el = eq_tab_msb(&fo.call_zk[q][..(ll as usize)]);
        let ec = fo.e_call[q];
        let n_segs = calls[q].segs.len();
        let mut si: usize = 0;
        while si < n_segs {
            let sname = calls[q].segs[si].name;
            build_one_ac_panel(y, h, kl, g, sname, &el, ec, &mut bl, &mut next_v);
            si += 1;
        }
        ci += 1;
    }

    let mut ok = true;
    let mut ti: usize = 0;
    while ti < ts.len() && ok {
        let q = ts[ti];
        let el = eq_tab_msb(&fo.call_zk[q][..(ll as usize)]);
        let ec = fo.e_call[q];
        let n_segs = calls[q].segs.len();
        let mut si: usize = 0;
        while si < n_segs && ok {
            let sname = calls[q].segs[si].name;
            ok = build_one_ts_panel(
                y, h, kl, g, calls, fo, f, s_sel, ll, p3, sname, &el, ec, &mut bl, &mut next_v,
            );
            si += 1;
        }
        ti += 1;
    }
    if ok { Some((bl, next_v)) } else { None }
}

fn assign_panel_offsets(bl: &mut [SBlk], expected_lam_s: u32) -> bool {
    let n = bl.len();
    let mut ord: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        ord.push(i);
        i += 1;
    }
    let mut k: usize = 1;
    while k < n {
        let key = ord[k];
        let key_w = bl[key].w;
        let mut j = k;
        while j > 0 && bl[ord[j - 1]].w < key_w {
            ord[j] = ord[j - 1];
            j -= 1;
        }
        ord[j] = key;
        k += 1;
    }
    let mut off: u64 = 0;
    let mut oi: usize = 0;
    while oi < n {
        let idx = ord[oi];
        bl[idx].off = off;
        off += 1u64 << bl[idx].w;
        oi += 1;
    }
    ceil_log2(off) == expected_lam_s
}

fn eval_panel_a(
    b: &SBlk,
    i: u64,
    yv: u64,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    t_t_send: u32,
    s_sc: u32,
    s_sel: u32,
) -> Option<AffForm> {
    let lam = if b.moe_set { 2 * i + 1 } else { i };
    match b.kind {
        PanelKind::AcG | PanelKind::AcU | PanelKind::AcLR => sh_a_form(td, f, y, b"m", PT_ZT, lam, yv),
        PanelKind::AcV => sh_a_form(td, f, y, b"a", PT_ZT, lam, yv),
        PanelKind::AcO => sh_a_form(td, f, y, b"o", PT_ZT, lam, yv),
        PanelKind::TsN1 => Some(AffForm::constant(try_opt!(f.shown(t_t_send + (2 * lam) as u32)))),
        PanelKind::TsN2 => Some(AffForm::constant(try_opt!(f.shown(t_t_send + (2 * lam + 1) as u32)))),
        PanelKind::TsQK => sh_a_form(td, f, y, b"a", PT_RT, lam, yv),
        PanelKind::TsXR => Some(AffForm::constant(try_opt!(f.shown(s_sc + (lam / 2) as u32)))),
        PanelKind::TsDD | PanelKind::TsMR => {
            Some(AffForm::constant(try_opt!(f.shown(s_sel + ((lam / 2) * b.ny + yv) as u32))))
        }
        _ => None,
    }
}

fn eval_panel_b(
    b: &SBlk,
    i: u64,
    yv: u64,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ll: u32,
) -> Option<AffForm> {
    let lam = if b.moe_set { 2 * i + 1 } else { i };
    match b.kind {
        PanelKind::TsN1 => {
            let wh = try_opt!(ewh_of_seg(calls, call_zk, ll, y.ls, y.s2, b"N1"));
            sxs_a_form(td, f, y, h.d, y.lam, &wh, PT_Y, 2 * lam)
        }
        PanelKind::TsN2 => {
            let wh = try_opt!(ewh_of_seg(calls, call_zk, ll, y.ls, y.s2, b"N2"));
            sxs_a_form(td, f, y, h.d, y.lam, &wh, PT_Y, 2 * lam + 1)
        }
        PanelKind::TsXR => {
            let ew = try_opt!(ew_of_seg(calls, call_zk, ll, b"XR"));
            let mut out = AffForm::zero();
            let mut ok = true;
            let mut x: u64 = 0;
            while x < h.d && ok {
                match sh_a_form(td, f, y, b"m", PT_RT, lam, x) {
                    Some(m_f) => out.add_scaled(&m_f, ew[x as usize]),
                    None => ok = false,
                }
                x += 1;
            }
            if ok { Some(out) } else { None }
        }
        PanelKind::TsDD | PanelKind::TsMR => sh_a_form(td, f, y, b"lr", PT_RT, lam / 2, yv),
        _ => None,
    }
}

// ---- Weight claims builder ----

fn find_ws_unit(ws_lay: &WsLay, kind_x: u32, layer: u32) -> Option<u32> {
    let mut found: Option<u32> = None;
    let mut i: usize = 0;
    while i < ws_lay.units.len() && found.is_none() {
        if ws_lay.units[i].kind_x == kind_x && ws_lay.units[i].layer == layer {
            found = Some(i as u32);
        }
        i += 1;
    }
    found
}

fn fac_rs(g_grp: &WsGrp, rs: &[GoldilocksE], lo0: usize, wtot: usize) -> WsFac {
    let gz = g_grp.z as usize;
    let mut pt: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < gz {
        pt.push(rs[lo0 + gz - 1 - i]);
        i += 1;
    }
    let e = eq_low(rs, lo0 + gz, lo0 + wtot);
    let mut hv: Vec<GoldilocksE> = Vec::new();
    let mut hi: usize = 0;
    while hi < (g_grp.odd as usize) {
        hv.push(e[hi]);
        hi += 1;
    }
    WsFac {
        av: Vec::new(),
        hv,
        pt,
    }
}

fn fac_ew(
    g_grp: &WsGrp,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ll: u32,
    sn: &[u8],
    x0: u64,
) -> Option<WsFac> {
    let (qi, si) = try_opt!(find_call_of_seg(calls, sn));
    let c = &calls[qi];
    let zj = &call_zk[qi][(ll as usize)..];
    let s = &c.segs[si];
    let gz = g_grp.z as usize;
    let lj = c.l_j as usize;
    if gz > lj {
        return None;
    }
    let mut pt: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < gz {
        pt.push(zj[lj - gz + i]);
        i += 1;
    }
    let e = eq_tab_msb(&zj[..(lj - gz)]);
    let mut hv: Vec<GoldilocksE> = Vec::new();
    let mut xh: u64 = 0;
    while xh < g_grp.odd {
        hv.push(e[(s.pos[(x0 + (xh << g_grp.z)) as usize] >> g_grp.z) as usize]);
        xh += 1;
    }
    Some(WsFac {
        av: Vec::new(),
        hv,
        pt,
    })
}

fn build_ac_weight_claims_one_seg(
    ws_lay: &WsLay,
    h: &ModelHdr,
    y: &Lay,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    rs: &[GoldilocksE],
    sname: ArrayName,
    g: u64,
    ll: u32,
    p3: bool,
    claims: &mut Vec<WsClaim>,
) -> bool {
    let sn = sname.as_bytes();
    if !is_acc_seg(sn) {
        return true;
    }
    let is_lr = slice_eq(sn, b"LR");
    let is_g = slice_eq(sn, b"G");
    let is_u = slice_eq(sn, b"U");
    let is_v = slice_eq(sn, b"V");
    let is_o = slice_eq(sn, b"O");
    let is_d = slice_eq(sn, b"D");
    let n_i = if is_lr { y.lam_m } else { y.lam };
    let ny_v = if is_o { y.dq } else if is_d { h.f } else { h.d };
    let wy = ceil_log2(ny_v) as usize;
    let mut ok = true;
    let mut i: u64 = 0;
    while i < n_i && ok {
        let lam = if is_lr { 2 * i + 1 } else { i };
        let mo = p3 && ((lam & 1) == 1);
        let kind_x: u32 = if is_g {
            if mo { 5 } else { 3 }
        } else if is_u {
            if mo { 6 } else { 4 }
        } else if is_v {
            1
        } else if is_o {
            2
        } else if is_d {
            9
        } else {
            11
        };
        match find_ws_unit(ws_lay, kind_x, (g * y.lam + lam) as u32) {
            Some(ui) => {
                let u = &ws_lay.units[ui as usize];
                if u.groups.len() != 2 {
                    ok = false;
                } else {
                    match fac_ew(&u.groups[1], calls, call_zk, ll, sn, 0) {
                        Some(f1) => {
                            let mut facs: Vec<WsFac> = Vec::new();
                            facs.push(fac_rs(&u.groups[0], rs, 0, wy));
                            facs.push(f1);
                            claims.push(WsClaim { ui, f: facs });
                        }
                        None => ok = false,
                    }
                }
            }
            None => ok = false,
        }
        i += 1;
    }
    ok
}

/// Per-layer RoPE cosine/sine entry matching `cp_verify.cpp:1666-1668`:
/// when `kl.layers[l].rp == 0` (NoPE layer), returns `(1 << h.cs, 0)`.
pub fn rope_pair_for_layer(
    tables: &PublicTables,
    kl: &KlScales,
    h: &ModelHdr,
    l: usize,
    t: usize,
    i_h: usize,
    dh: usize,
) -> Option<(i64, i64)> {
    if l >= kl.layers.len() || h.cs >= 62 {
        return None;
    }
    if kl.layers[l].rp == 0 {
        Some((1i64 << h.cs, 0))
    } else {
        Some((
            tables.rope_c(t, i_h, false, dh),
            tables.rope_c(t, i_h, true, dh),
        ))
    }
}

fn build_ts_weight_claims_one_seg(
    ws_lay: &WsLay,
    h: &ModelHdr,
    kl: &KlScales,
    y: &Lay,
    tables: &PublicTables,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    rs: &[GoldilocksE],
    t_t_r: &[GoldilocksE],
    ah: &[GoldilocksE],
    lfc: &[GoldilocksE],
    sname: ArrayName,
    g: u64,
    ll: u32,
    p3: bool,
    claims: &mut Vec<WsClaim>,
) -> bool {
    let sn = sname.as_bytes();
    let lam_n = y.lam;
    let lam_m = y.lam_m;
    let le = if h.ne > 0 { ceil_log2(h.ne) as usize } else { 0 };
    if slice_eq(sn, b"QK") {
        let et = eq_tab_msb(t_t_r);
        let dh = h.dh as usize;
        let t_len = y.t_len as usize;
        let mut ok = true;
        let mut lam: u64 = 0;
        while lam < lam_n && ok {
            let l = (g * lam_n + lam) as usize;
            if l >= kl.layers.len() || h.cs >= 62 {
                ok = false;
            }
            let mut kap: Vec<GoldilocksE> = Vec::new();
            let mut ii: usize = 0;
            while ii < dh {
                kap.push(zero_e());
                ii += 1;
            }
            let mut i_h: usize = 0;
            while i_h < dh / 2 && ok {
                let mut ct = zero_e();
                let mut st = zero_e();
                let mut t: usize = 0;
                while t < t_len && ok {
                    match rope_pair_for_layer(tables, kl, h, l, t, i_h, dh) {
                        Some((cv, sv)) => {
                            if cv != 0 {
                                ct = add_e(ct, mul_e(et[t], e_i64(cv)));
                            }
                            if sv != 0 {
                                st = add_e(st, mul_e(et[t], e_i64(sv)));
                            }
                        }
                        None => ok = false,
                    }
                    t += 1;
                }
                kap[2 * i_h] = add_e(mul_e(ct, lfc[2 * i_h]), mul_e(st, lfc[2 * i_h + 1]));
                kap[2 * i_h + 1] = sub_e(mul_e(ct, lfc[2 * i_h + 1]), mul_e(st, lfc[2 * i_h]));
                i_h += 1;
            }
            match find_ws_unit(ws_lay, 0, l as u32) {
                Some(ui) => {
                    let u = &ws_lay.units[ui as usize];
                    if u.groups.len() != 3 {
                        ok = false;
                    } else {
                        let mut facs: Vec<WsFac> = Vec::new();
                        facs.push(WsFac {
                            av: ah.to_vec(),
                            hv: Vec::new(),
                            pt: Vec::new(),
                        });
                        facs.push(WsFac {
                            av: kap,
                            hv: Vec::new(),
                            pt: Vec::new(),
                        });
                        facs.push(fac_rs(&u.groups[2], rs, 0, ceil_log2(h.d) as usize));
                        claims.push(WsClaim { ui, f: facs });
                    }
                }
                None => ok = false,
            }
            lam += 1;
        }
        return ok;
    }
    if p3 && (slice_eq(sn, b"G") || slice_eq(sn, b"U") || slice_eq(sn, b"D")) {
        let is_g = slice_eq(sn, b"G");
        let is_u = slice_eq(sn, b"U");
        let is_d = slice_eq(sn, b"D");
        let kind_x: u32 = if is_g { 7 } else if is_u { 8 } else { 10 };
        let wk = ceil_log2(if is_d { h.fe } else { h.d }) as usize;
        let x0: u64 = if is_d { 0 } else { h.fe };
        let mut ok = true;
        let mut lm: u64 = 0;
        while lm < lam_m && ok {
            match find_ws_unit(ws_lay, kind_x, (g * lam_n + 2 * lm + 1) as u32) {
                Some(ui) => {
                    let u = &ws_lay.units[ui as usize];
                    if u.groups.len() != 3 {
                        ok = false;
                    } else {
                        match fac_ew(&u.groups[2], calls, call_zk, ll, sn, x0) {
                            Some(f2) => {
                                let mut facs: Vec<WsFac> = Vec::new();
                                facs.push(fac_rs(&u.groups[0], rs, 0, wk));
                                facs.push(fac_rs(&u.groups[1], rs, wk, le));
                                facs.push(f2);
                                claims.push(WsClaim { ui, f: facs });
                            }
                            None => ok = false,
                        }
                    }
                }
                None => ok = false,
            }
            lm += 1;
        }
        return ok;
    }
    true
}

fn build_ac_weight_claims_one_call(
    ws_lay: &WsLay,
    h: &ModelHdr,
    y: &Lay,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    rs: &[GoldilocksE],
    q: usize,
    g: u64,
    ll: u32,
    p3: bool,
    claims: &mut Vec<WsClaim>,
) -> bool {
    let n_segs = calls[q].segs.len();
    let mut ok = true;
    let mut si: usize = 0;
    while si < n_segs && ok {
        let sname = calls[q].segs[si].name;
        ok = build_ac_weight_claims_one_seg(
            ws_lay, h, y, calls, call_zk, rs, sname, g, ll, p3, claims,
        );
        si += 1;
    }
    ok
}

fn build_ts_weight_claims_one_call(
    ws_lay: &WsLay,
    h: &ModelHdr,
    kl: &KlScales,
    y: &Lay,
    tables: &PublicTables,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    rs: &[GoldilocksE],
    t_t_r: &[GoldilocksE],
    ah: &[GoldilocksE],
    lfc: &[GoldilocksE],
    q: usize,
    g: u64,
    ll: u32,
    p3: bool,
    claims: &mut Vec<WsClaim>,
) -> bool {
    let n_segs = calls[q].segs.len();
    let mut ok = true;
    let mut si: usize = 0;
    while si < n_segs && ok {
        let sname = calls[q].segs[si].name;
        ok = build_ts_weight_claims_one_seg(
            ws_lay, h, kl, y, tables, calls, call_zk, rs, t_t_r, ah, lfc, sname, g, ll, p3, claims,
        );
        si += 1;
    }
    ok
}

fn build_layer_weight_claims(
    ws_lay: &WsLay,
    h: &ModelHdr,
    kl: &KlScales,
    y: &Lay,
    tables: &PublicTables,
    tokv: &[u32],
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ac: &[usize],
    ts: &[usize],
    rs: &[GoldilocksE],
    t_t_r: &[GoldilocksE],
    ah: &[GoldilocksE],
    lfc: &[GoldilocksE],
    ze: &[GoldilocksE],
    tkh: &[GoldilocksE],
    g: u64,
    ll: u32,
    l_pd: u32,
    p3: bool,
    has_e: bool,
) -> Option<Vec<WsClaim>> {
    let mut claims: Vec<WsClaim> = Vec::new();
    let mut ok = true;

    let mut ci: usize = 0;
    while ci < ac.len() && ok {
        let step_ok = build_ac_weight_claims_one_call(
            ws_lay, h, y, calls, call_zk, rs, ac[ci], g, ll, p3, &mut claims,
        );
        if !step_ok {
            ok = false;
        }
        ci += 1;
    }

    let mut ti: usize = 0;
    while ti < ts.len() && ok {
        let step_ok = build_ts_weight_claims_one_call(
            ws_lay, h, kl, y, tables, calls, call_zk, rs, t_t_r, ah, lfc, ts[ti], g, ll, p3, &mut claims,
        );
        if !step_ok {
            ok = false;
        }
        ti += 1;
    }
    if !ok {
        return None;
    }

    if has_e {
        let ui = try_opt!(find_ws_unit(ws_lay, 12, h.l_layers));
        let u = &ws_lay.units[ui as usize];
        if u.groups.len() != 2 {
            return None;
        }
        let (ze_hi, ze_lo) = try_opt!(cut_last(ze, h.lt as usize));
        let mut pnt = tkh.to_vec();
        let mut i: usize = 0;
        while i < ze_hi.len() {
            pnt.push(ze_hi[i]);
            i += 1;
        }
        let et = eq_tab_msb(ze_lo);
        let vv = h.vocab as usize;
        let mut av: Vec<GoldilocksE> = Vec::new();
        let mut v_i: usize = 0;
        while v_i < vv {
            av.push(zero_e());
            v_i += 1;
        }
        let mut ok_t = true;
        let mut t: usize = 0;
        while t < (y.t_len as usize) && ok_t {
            let tv = tokv[t] as usize;
            if tv >= vv {
                ok_t = false;
            } else {
                av[tv] = add_e(av[tv], et[t]);
            }
            t += 1;
        }
        if !ok_t {
            return None;
        }
        let g1 = &u.groups[1];
        let gz = g1.z as usize;
        let lpd_u = l_pd as usize;
        if gz > lpd_u || pnt.len() != lpd_u {
            return None;
        }
        let mut pt1: Vec<GoldilocksE> = Vec::new();
        let mut gi: usize = 0;
        while gi < gz {
            pt1.push(pnt[lpd_u - gz + gi]);
            gi += 1;
        }
        let e1 = eq_tab_msb(&pnt[..(lpd_u - gz)]);
        let mut hv1: Vec<GoldilocksE> = Vec::new();
        let mut hi: usize = 0;
        while hi < (g1.odd as usize) {
            hv1.push(e1[hi]);
            hi += 1;
        }
        let mut facs: Vec<WsFac> = Vec::new();
        facs.push(WsFac {
            av,
            hv: Vec::new(),
            pt: Vec::new(),
        });
        facs.push(WsFac {
            av: Vec::new(),
            hv: hv1,
            pt: pt1,
        });
        claims.push(WsClaim { ui, f: facs });
    }
    Some(claims)
}

// ---- MI_TAP claims in G_g ----

fn emit_one_mi_tap_slot(
    f: &mut HFork,
    td: &TableDir,
    y: &Lay,
    ta: Ten,
    tm: Ten,
    t_ad: u64,
    l_ad: u64,
    bound_mi: &BoundMiRequest,
    s: u32,
    g: u64,
    lam_n: u64,
    zt_f: &[GoldilocksE],
) -> bool {
    let slot = &bound_mi.tap_slots[s as usize];
    if !slot.active || ((slot.basis.layer as u64) / lam_n) != g {
        return f.lin(&AffForm::zero());
    }
    let slot_lam = (slot.basis.layer as u64) % lam_n;
    let gamma = match derive_tap_gamma(bound_mi.req_digest, s) {
        Some(gv) => gv,
        None => return false,
    };
    let w_vec = match tap_fold_basis(&slot.basis, gamma) {
        Some(wv) => wv,
        None => return false,
    };
    let y_pub = match tap_fold_coords(slot, gamma, zt_f) {
        Some(yp) => yp,
        None => return false,
    };
    let sid = slot.basis.site_id;
    let (ten, tb, tl) = if sid == MI_SITE_RESID_ATTN_IN {
        (ta, t_ad, l_ad)
    } else if sid == MI_SITE_RESID_MLP_IN {
        (tm, t_ad, l_ad)
    } else if sid == MI_SITE_ATTN_OUT {
        let to = match y.find_ten(b"o") { Some(v) => v, None => return false };
        let (tq, lq) = match td.find_tab(MAT_QA, PT_ZT) { Some(v) => v, None => return false };
        (to, tq, lq)
    } else {
        return false;
    };
    let mut a = AffForm::constant(neg_e(y_pub));
    let dim = slot.basis.site_dim as usize;
    let mut ok = true;
    let mut j: usize = 0;
    while j < dim && ok {
        let wj = w_vec[j];
        if !wj.is_zero() {
            match short_a(td, f, tb, tl, &ten, slot_lam, j as u64) {
                Some(sa) => a.add_scaled(&sa, wj),
                None => ok = false,
            }
        }
        j += 1;
    }
    ok && f.lin(&a)
}

fn emit_mi_tap_claims(
    f: &mut HFork,
    td: &TableDir,
    y: &Lay,
    bound_mi: &BoundMiRequest,
    g: u64,
    lam_n: u64,
    zt_f: &[GoldilocksE],
) -> bool {
    if bound_mi.tap_slots_policy == 0 {
        return true;
    }
    let ta = match y.find_ten(b"a") { Some(t) => t, None => return false };
    let tm = match y.find_ten(b"m") { Some(t) => t, None => return false };
    let (t_ad, l_ad) = match td.find_tab(MAT_AD, PT_ZT) { Some(p) => p, None => return false };
    let mut ok = true;
    let mut s: u32 = 0;
    while s < bound_mi.tap_slots_policy && ok {
        if !emit_one_mi_tap_slot(f, td, y, ta, tm, t_ad, l_ad, bound_mi, s, g, lam_n, zt_f) {
            ok = false;
        }
        s += 1;
    }
    ok
}

// ---- Norm claims ----

fn emit_norm_rows5(
    f: &mut HFork,
    td: &TableDir,
    y: &Lay,
    h: &ModelHdr,
    kl: &KlScales,
    g: u64,
    ni: u64,
    s_w: u32,
    s_pv: u32,
    om_v: &[GoldilocksE],
    t_v: &TokenSumcheckState,
) -> bool {
    let lam_n = y.lam;
    let mut s0 = zero_e();
    let mut ok = true;
    let mut ii: u64 = 0;
    while ii < ni && ok {
        let base = t_v.s_end + (4 * ii) as u32;
        match (f.shown(base), f.shown(base + 1), f.shown(base + 2), f.shown(base + 3)) {
            (Some(a0), Some(a1), Some(a2), Some(a3)) => {
                s0 = add_e(s0, led_products5(&om_v[(7 * ii) as usize..], a0, a1, a2, a3));
            }
            _ => ok = false,
        }
        ii += 1;
    }
    if !ok { return false; }
    let mut p_copy = t_v.p.clone();
    let row_tv = match psc_row(f, &mut p_copy, s0, &AffForm::zero()) { Some(r) => r, None => return false };
    if !f.lin(&row_tv) { return false; }
    let mut ii2: u64 = 0;
    while ii2 < ni && ok {
        match row5_at(td, f, y, PT_RTV, ii2) {
            Some(r5) => {
                let base = t_v.s_end + (4 * ii2) as u32;
                let mut d0 = AffForm::slot(base); d0.add_scaled(&r5.a, neg_e(one_e()));
                let mut d1 = AffForm::slot(base + 1); d1.add_scaled(&r5.b, neg_e(one_e()));
                let mut d2 = AffForm::slot(base + 2); d2.add_scaled(&r5.r_lo, neg_e(one_e()));
                let mut d3 = AffForm::slot(base + 3); d3.add_scaled(&r5.r_hi, neg_e(one_e()));
                ok = f.lin(&d0) && f.lin(&d1) && f.lin(&d2) && f.lin(&d3);
            }
            None => ok = false,
        }
        ii2 += 1;
    }
    let mut r_ps: Vec<Row5Aff> = Vec::new();
    let mut ii3: u64 = 0;
    while ii3 < ni && ok {
        match row5_at(td, f, y, PT_PV, ii3) {
            Some(r) => r_ps.push(r),
            None => ok = false,
        }
        ii3 += 1;
    }
    let mut ii4: u64 = 0;
    while ii4 < ni && ok {
        let mut s: usize = 0;
        while s < 9 && ok {
            let c_f = led_carry5(&r_ps[ii4 as usize], s, &AffForm::slot(s_w + (9 * ii4 + (s as u64)) as u32));
            ok = f.lin(&c_f);
            s += 1;
        }
        ii4 += 1;
    }
    let mut ii5: u64 = 0;
    while ii5 < ni && ok {
        let n = (ii5 % 2) as usize;
        let l_idx = (g * lam_n + ii5 / 2) as usize;
        let mn = kl_of(kl, l_idx, if n != 0 { LM2 } else { LM1 });
        let mut pr: Vec<AffForm> = Vec::new();
        let mut j: u32 = 0;
        while j < 7 { pr.push(AffForm::slot(s_pv + (7 * ii5) as u32 + j)); j += 1; }
        match led_lines5(&r_ps[ii5 as usize], &pr, e_u64(h.eps[n]), &AffForm::constant(pow2_e(mn + 1))) {
            Some(out) => {
                let mut oi: usize = 0;
                while oi < out.len() && ok { ok = f.lin(&out[oi]); oi += 1; }
            }
            None => ok = false,
        }
        ii5 += 1;
    }
    ok
}

fn emit_norm_rows4(
    f: &mut HFork,
    td: &TableDir,
    y: &Lay,
    h: &ModelHdr,
    kl: &KlScales,
    g: u64,
    ni: u64,
    s_w: u32,
    s_pv: u32,
    om_v: &[GoldilocksE],
    t_v: &TokenSumcheckState,
) -> bool {
    let lam_n = y.lam;
    let mut s0 = zero_e();
    let mut ok = true;
    let mut ii: u64 = 0;
    while ii < ni && ok {
        let base = t_v.s_end + (3 * ii) as u32;
        match (f.shown(base), f.shown(base + 1), f.shown(base + 2)) {
            (Some(a0), Some(a1), Some(a2)) => {
                let b3 = (3 * ii) as usize;
                s0 = add_e(s0, mul_e(om_v[b3], mul_e(a0, a0)));
                s0 = add_e(s0, mul_e(om_v[b3 + 1], mul_e(a1, a0)));
                s0 = add_e(s0, mul_e(om_v[b3 + 2], mul_e(a2, a0)));
            }
            _ => ok = false,
        }
        ii += 1;
    }
    if !ok { return false; }
    let mut p_copy = t_v.p.clone();
    let row_tv = match psc_row(f, &mut p_copy, s0, &AffForm::zero()) { Some(r) => r, None => return false };
    if !f.lin(&row_tv) { return false; }
    let mut ii2: u64 = 0;
    while ii2 < ni && ok {
        match row4_at(td, f, y, PT_RTV, ii2) {
            Some(r4) => {
                let base = t_v.s_end + (3 * ii2) as u32;
                let mut d0 = AffForm::slot(base); d0.add_scaled(&r4.sig, neg_e(one_e()));
                let mut d1 = AffForm::slot(base + 1); d1.add_scaled(&r4.r_lo, neg_e(one_e()));
                let mut d2 = AffForm::slot(base + 2); d2.add_scaled(&r4.r_hi, neg_e(one_e()));
                ok = f.lin(&d0) && f.lin(&d1) && f.lin(&d2);
            }
            None => ok = false,
        }
        ii2 += 1;
    }
    let mut r_ps: Vec<Row4Aff> = Vec::new();
    let mut ii3: u64 = 0;
    while ii3 < ni && ok {
        match row4_at(td, f, y, PT_PV, ii3) {
            Some(r) => r_ps.push(r),
            None => ok = false,
        }
        ii3 += 1;
    }
    let mut ii4: u64 = 0;
    while ii4 < ni && ok {
        let r = &r_ps[ii4 as usize];
        let mut s: usize = 0;
        while s < 7 && ok {
            let mut cf = AffForm::slot(s_w + (7 * ii4 + (s as u64)) as u32);
            cf.add_scaled(&r.c[s], one_e());
            cf.add_scaled(&r.dg[s], neg_e(one_e()));
            cf.add_scaled(&r.c[s + 1], neg_e(e_u64(256)));
            ok = f.lin(&cf);
            s += 1;
        }
        ii4 += 1;
    }
    let mut ii5: u64 = 0;
    while ii5 < ni && ok {
        let r = &r_ps[ii5 as usize];
        let n = (ii5 % 2) as usize;
        let l_idx = (g * lam_n + ii5 / 2) as usize;
        let mn = kl_of(kl, l_idx, if n != 0 { LM2 } else { LM1 });
        let b3 = s_pv + (3 * ii5) as u32;
        let p_forms = [AffForm::slot(b3), AffForm::slot(b3 + 1), AffForm::slot(b3 + 2)];
        let two_f = AffForm::constant(pow2_e(mn + 1));
        match led_lines4(r, &p_forms, e_u64(h.eps[n]), &two_f) {
            Some(lines) => {
                let mut li: usize = 0;
                while li < lines.len() && ok { ok = f.lin(&lines[li]); li += 1; }
            }
            None => ok = false,
        }
        ii5 += 1;
    }
    ok
}

fn emit_norm_claims(
    f: &mut HFork,
    td: &TableDir,
    y: &Lay,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    g: u64,
    ni: u64,
    l_ni: u32,
    l_pd: u32,
    ns_l: u64,
    np_l: u64,
    no_l: u64,
    s_w: u32,
    gp: &[GoldilocksE],
    wpl: &ProductLevel,
    s_pv: u32,
    om_v: &[GoldilocksE],
    t_v: &TokenSumcheckState,
) -> bool {
    let limbs = mp.residual_stream_limbs;
    let txs = match y.find_ten(b"xs") { Some(t) => t, None => return false };
    let (ti_s, ti_l) = match td.find_tab(MAT_XBI, PT_ZV) { Some(p) => p, None => return false };
    let (ta_s, ta_l) = match td.find_tab(MAT_AF, PT_ZV) { Some(p) => p, None => return false };
    let e = match hi_tab(&wpl.r_chal, h.la as usize, (l_ni + l_pd - y.ls) as usize) { Some(v) => v, None => return false };
    let mut diff_lr = AffForm::slot(wpl.s_l);
    diff_lr.add_scaled(&AffForm::slot(wpl.s_r), neg_e(one_e()));
    if !layer_object(f, wpl)
        || !f.lin(&diff_lr)
        || txs.nl != y.xb.nl
        || (y.xb.nl as u32) != limbs
        || ns_l != 2 * y.xb.nl - 1
    {
        return false;
    }
    let mut a = AffForm::slot(wpl.s_l);
    let pd = 1u64 << l_pd;
    let d_blks = h.d / y.s2;
    let mut ok = true;
    let mut i: u64 = 0;
    while i < ni && ok {
        let mut kh: u64 = 0;
        while kh < d_blks && ok {
            let w_base = e[((i * pd) / y.s2 + kh) as usize];
            let mut l_i: u64 = 0;
            while l_i < y.xb.nl && ok {
                let ent = if i == 0 {
                    td.u3_at(f, ti_s, ti_l, ten_cell(&y.xb, l_i, 0, 0) / y.s2 + kh)
                } else {
                    td.u3_at(f, ta_s, ta_l, ten_cell(&txs.at(), l_i, i - 1, 0) / y.s2 + kh)
                };
                match ent {
                    Some(ef) => a.add_scaled(&ef, neg_e(mul_e(w_base, gp[l_i as usize]))),
                    None => ok = false,
                }
                l_i += 1;
            }
            kh += 1;
        }
        i += 1;
    }
    let mut bp = AffForm::slot(t_v.s_cl);
    let mut bi: u64 = 0;
    while bi < np_l * ni {
        bp.add_scaled(&AffForm::slot(s_pv + (bi as u32)), neg_e(om_v[bi as usize]));
        bi += 1;
    }
    if !ok || !f.lin(&a) || !f.lin(&bp) {
        return false;
    }
    if limbs == 5 {
        no_l == 4 && emit_norm_rows5(f, td, y, h, kl, g, ni, s_w, s_pv, om_v, t_v)
    } else {
        no_l == 3 && emit_norm_rows4(f, td, y, h, kl, g, ni, s_w, s_pv, om_v, t_v)
    }
}

// ---- Main G_g verifier ----

#[derive(Clone, Copy)]
pub struct LayerRunCtx<'a> {
    pub hp: &'a LayerPlan,
    pub h: &'a ModelHdr,
    pub mp: &'a ModelPolicy,
    pub kl: &'a KlScales,
    pub y: &'a Lay,
    pub rp: &'a LayerReadPlan,
    pub tables: &'a PublicTables,
    pub ws_lay: &'a WsLay,
    pub bound_mi: &'a BoundMiRequest,
    pub tokv: &'a [u32],
    pub req_r: u32,
    pub req_e: u32,
    pub p3: bool,
}

fn fill_pts_and_tables(
    td: &mut TableDir,
    pts: &[Vec<GoldilocksE>],
    ls: u32,
    lt: u32,
    la: u32,
) -> bool {
    let mut i: usize = 0;
    while i < td.later.len() {
        let lp = &td.later[i];
        let p_vec = &pts[lp.pt_tag as usize];
        let need = if lp.is_long { la as usize } else { lt as usize };
        if p_vec.len() != need {
            return false;
        }
        let phi = if lp.is_long {
            match long_phi(p_vec, ls as usize, lt as usize) {
                Some(v) => v,
                None => return false,
            }
        } else {
            eq_tab_msb(p_vec)
        };
        let mut q: usize = 0;
        while q < lp.count {
            td.fun[lp.first + q].phi = phi.clone();
            q += 1;
        }
        i += 1;
    }
    true
}

fn eval_batched_panels(
    bl: &[SBlk],
    st: &HStack,
    om: &[GoldilocksE],
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    h: &ModelHdr,
    calls: &[CallD],
    call_zk: &[Vec<GoldilocksE>],
    ll: u32,
    lfe: u32,
    s_a0: u32,
    s_h1: u32,
    s_b0: u32,
    s_v: u32,
    t_t_send: u32,
    s_sc: u32,
    s_sel: u32,
) -> Option<(GoldilocksE, GoldilocksE, AffForm, AffForm, u32)> {
    let mut a_s = try_opt!(f.shown(s_a0));
    let mut b_s = try_opt!(f.shown(s_b0));
    let mut a_lin = AffForm::zero();
    let mut b_lin = AffForm::zero();
    let mut w_d: u32 = 0;
    let mut ok = true;
    let mut bi: usize = 0;
    while bi < bl.len() && ok {
        let b = &bl[bi];
        match eq_low_at(&st.rs, b.w as usize, st.lam, b.off >> b.w) {
            Some(sb) => {
                let ey = eq_low(&st.rs, 0, b.wy as usize);
                let ei = eq_low(&st.rs, b.wy as usize, b.w as usize);
                let co = mul_e(mul_e(sb, om[b.claim]), b.ec);
                if b.tri {
                    let mut s1 = zero_e();
                    let mut e_i: usize = 0;
                    while e_i < (b.ni as usize) {
                        s1 = add_e(s1, mul_e(b.sl[e_i], ei[e_i]));
                        e_i += 1;
                    }
                    if b.virt >= 0 {
                        if b.wy != lfe {
                            ok = false;
                        } else {
                            match f.shown(s_h1 + (b.virt as u32)) {
                                Some(vh) => a_s = add_e(a_s, mul_e(mul_e(mul_e(co, b.wt[0]), s1), vh)),
                                None => ok = false,
                            }
                        }
                    } else {
                        let mut k2: u64 = 0;
                        while k2 < b.ny && ok {
                            match sh_a_form(td, f, y, b"xr", PT_RT, b.lm, k2) {
                                Some(xx_f) => {
                                    let coef = mul_e(mul_e(mul_e(co, b.wt[0]), s1), ey[k2 as usize]);
                                    a_lin.add_scaled(&xx_f, coef);
                                }
                                None => ok = false,
                            }
                            k2 += 1;
                        }
                    }
                    if ok {
                        match f.shown(s_v + (b.v0 as u32)) {
                            Some(vv) => b_s = add_e(b_s, mul_e(sb, vv)),
                            None => ok = false,
                        }
                    }
                } else if b.virt >= 0 {
                    if b.v0 < 0 || w_d != 0 {
                        ok = false;
                    } else {
                        w_d = b.w;
                        match f.shown(s_h1 + (b.virt as u32)) {
                            Some(vh) => a_s = add_e(a_s, mul_e(mul_e(sb, om[b.claim]), vh)),
                            None => ok = false,
                        }
                        let mut i: u64 = 0;
                        while i < b.ni && ok {
                            match f.shown(s_v + (b.v0 as u32) + (i as u32)) {
                                Some(vv) => {
                                    b_s = add_e(
                                        b_s,
                                        mul_e(mul_e(mul_e(mul_e(sb, ei[i as usize]), b.ec), b.wt[i as usize]), vv),
                                    );
                                }
                                None => ok = false,
                            }
                            i += 1;
                        }
                    }
                } else {
                    let mut i: u64 = 0;
                    while i < b.ni && ok {
                        let mut yv: u64 = 0;
                        while yv < b.ny && ok {
                            match eval_panel_a(b, i, yv, td, f, y, t_t_send, s_sc, s_sel) {
                                Some(fa) => {
                                    let c_a = mul_e(mul_e(mul_e(co, b.wt[i as usize]), ei[i as usize]), ey[yv as usize]);
                                    a_lin.add_scaled(&fa, c_a);
                                }
                                None => ok = false,
                            }
                            if ok && b.v0 < 0 {
                                match eval_panel_b(b, i, yv, td, f, y, h, calls, call_zk, ll) {
                                    Some(fb) => {
                                        let c_b = mul_e(mul_e(sb, ei[i as usize]), ey[yv as usize]);
                                        b_lin.add_scaled(&fb, c_b);
                                    }
                                    None => ok = false,
                                }
                            }
                            yv += 1;
                        }
                        if ok && b.v0 >= 0 {
                            match f.shown(s_v + (b.v0 as u32) + (i as u32)) {
                                Some(vv) => b_s = add_e(b_s, mul_e(mul_e(sb, ei[i as usize]), vv)),
                                None => ok = false,
                            }
                        }
                        i += 1;
                    }
                }
            }
            None => ok = false,
        }
        bi += 1;
    }
    if ok { Some((a_s, b_s, a_lin, b_lin, w_d)) } else { None }
}

fn mark_weighed_seg(weighed: &mut [u8], pos: &[u64], base: u64, n: usize) -> bool {
    let total_cols = weighed.len();
    let mut ok = true;
    let mut x: usize = 0;
    while x < n && ok {
        let idx = (base + pos[x]) as usize;
        if idx >= total_cols {
            ok = false;
        } else {
            let prev = weighed[idx];
            if prev != 0 {
                ok = false;
            } else {
                weighed[idx] = 1;
            }
        }
        x += 1;
    }
    ok
}

fn build_cstart_one_seg(
    q: usize,
    si: usize,
    lam: u64,
    c_jlen: u64,
    el_lam: GoldilocksE,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    calls: &[CallD],
    fo: &HForestRun,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    g: u64,
    ll: u32,
    p3: bool,
    lines: &mut AffForm,
    weighed: &mut [u8],
) -> bool {
    let mo = p3 && ((lam & 1) == 1);
    let s_moe = calls[q].segs[si].moe;
    if s_moe && !mo {
        return true;
    }
    let s_name = calls[q].segs[si].name;
    let s_n = calls[q].segs[si].n as usize;
    let lf = match line_seg_form(
        s_name.as_bytes(),
        lam,
        g,
        td,
        f,
        y,
        calls,
        &fo.call_zk,
        h,
        mp,
        kl,
        bound_mi,
        req_r,
        req_e,
        zt_f,
        ll,
        p3,
    ) {
        Some(v) => v,
        None => return false,
    };
    lines.add_scaled(&lf, neg_e(el_lam));
    mark_weighed_seg(weighed, &calls[q].segs[si].pos, lam * c_jlen, s_n)
}

fn build_cstart_one_lam(
    q: usize,
    lam: u64,
    c_jlen: u64,
    el_lam: GoldilocksE,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    calls: &[CallD],
    fo: &HForestRun,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    g: u64,
    ll: u32,
    p3: bool,
    lines: &mut AffForm,
    weighed: &mut [u8],
) -> bool {
    let n_segs = calls[q].segs.len();
    let mut ok = true;
    let mut si: usize = 0;
    while si < n_segs && ok {
        let step_ok = build_cstart_one_seg(
            q, si, lam, c_jlen, el_lam, td, f, y, calls, fo, h, mp, kl, bound_mi, req_r, req_e, zt_f,
            g, ll, p3, lines, weighed,
        );
        if !step_ok {
            ok = false;
        }
        si += 1;
    }
    ok
}

fn build_cstart_one_call(
    q: usize,
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    calls: &[CallD],
    fo: &HForestRun,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    g: u64,
    ll: u32,
    p3: bool,
    laid: &mut [u64],
) -> Option<AffForm> {
    let lam_n = y.lam;
    let c_lj = calls[q].l_j;
    let c_jlen = calls[q].j_len;
    let zk = &fo.call_zk[q];
    let el = eq_tab_msb(&zk[..(ll as usize)]);
    let e = eq_tab_msb(&zk[(ll as usize)..((ll + c_lj) as usize)]);
    let total_cols = (lam_n * c_jlen) as usize;
    let mut weighed: Vec<u8> = Vec::new();
    let mut wi: usize = 0;
    while wi < total_cols {
        weighed.push(0);
        wi += 1;
    }
    let mut lines = AffForm::zero();
    let mut ok = true;
    let mut lam: u64 = 0;
    while lam < lam_n && ok {
        let step_ok = build_cstart_one_lam(
            q, lam, c_jlen, el[lam as usize], td, f, y, calls, fo, h, mp, kl, bound_mi, req_r, req_e,
            zt_f, g, ll, p3, &mut lines, &mut weighed,
        );
        if !step_ok {
            ok = false;
        }
        lam += 1;
    }
    let mut pad_w = zero_e();
    let mut lam2: u64 = 0;
    while lam2 < lam_n && ok {
        let mut s_acc = zero_e();
        let mut j: u64 = 0;
        while j < c_jlen && ok {
            if weighed[(lam2 * c_jlen + j) as usize] == 0 {
                s_acc = add_e(s_acc, e[j as usize]);
                let t_idx = (fo.shape.first[q] as u64)
                    + ((lam2 * c_jlen + j) >> (fo.shape.d_t - h.lt));
                if (t_idx as usize) >= laid.len() {
                    ok = false;
                } else {
                    laid[t_idx as usize] += y.t_len;
                }
            }
            j += 1;
        }
        pad_w = add_e(pad_w, mul_e(el[lam2 as usize], s_acc));
        lam2 += 1;
    }
    if !ok {
        return None;
    }
    let tau0 = call_d_tau0(&calls[q], y, None);
    let mut part = AffForm::constant(sub_e(
        sub_e(fo.alpha, scale_e(q as u64, fo.theta)),
        scale_e(tau0, pad_w),
    ));
    part.add_scaled(&lines, one_e());
    Some(part)
}

fn build_cstart(
    td: &TableDir,
    f: &HFork,
    y: &Lay,
    calls: &[CallD],
    fo: &HForestRun,
    h: &ModelHdr,
    mp: &ModelPolicy,
    kl: &KlScales,
    bound_mi: &BoundMiRequest,
    req_r: u32,
    req_e: u32,
    zt_f: &[GoldilocksE],
    g: u64,
    ll: u32,
    p3: bool,
    has_t: bool,
    t_t_scl: u32,
    kt: &AffForm,
    om1: GoldilocksE,
) -> Option<AffForm> {
    let mut laid: Vec<u64> = Vec::new();
    let mut li: usize = 0;
    while li < (fo.shape.nt as usize) {
        laid.push(0);
        li += 1;
    }
    let mut cstart = AffForm::zero();
    let mut ok = true;
    let mut q: usize = 0;
    while q < calls.len() && ok {
        match build_cstart_one_call(
            q, td, f, y, calls, fo, h, mp, kl, bound_mi, req_r, req_e, zt_f, g, ll, p3, &mut laid,
        ) {
            Some(part) => cstart.add_scaled(&part, fo.e_call[q]),
            None => ok = false,
        }
        q += 1;
    }
    if !ok || !forest_padding_laid(fo, &laid) {
        return None;
    }
    let ey = eq_tab_msb(&fo.zy);
    let pad_key0 = fo.pad_key(0);
    let mut t_i = fo.shape.nt as usize;
    let total_t = 1usize << fo.shape.r_k;
    while t_i < total_t {
        cstart.c = add_e(cstart.c, mul_e(ey[t_i], sub_e(fo.alpha, pad_key0)));
        t_i += 1;
    }
    if has_t {
        cstart.add_scaled(&AffForm::slot(t_t_scl), neg_e(one_e()));
    }
    cstart.add_scaled(&fo.c_end, neg_e(one_e()));
    if has_t {
        cstart.add_scaled(kt, om1);
    }
    Some(cstart)
}

struct GroupPhase1State {
    fo: HForestRun,
    zt_f: Vec<GoldilocksE>,
    pv: Vec<GoldilocksE>,
    ze: Vec<GoldilocksE>,
    tkh: Vec<GoldilocksE>,
    s_w: u32,
    gp: Vec<GoldilocksE>,
    wpl: ProductLevel,
    s_pv: u32,
    om_v: Vec<GoldilocksE>,
    pts: Vec<Vec<GoldilocksE>>,
}

struct GroupPhase2State {
    t_v: TokenSumcheckState,
    has_t: bool,
    s_sc: u32,
    s_sel: u32,
    t_t_send: u32,
    t_t_r: Vec<GoldilocksE>,
    st: HStack,
    s_a0: u32,
    s_b0: u32,
    s_v: u32,
    a_lin: AffForm,
    b_lin: AffForm,
    row_s: AffForm,
    hd: ProductLevel,
    has_hd2: bool,
    hd2: ProductLevel,
}

fn eq_goldilocks_e(a: GoldilocksE, b: GoldilocksE) -> bool {
    a.0[0] == b.0[0] && a.0[1] == b.0[1] && a.0[2] == b.0[2]
}

fn group_check_forest_shape(fo: &HForestRun, y: &Lay, la: u32) -> bool {
    if fo.shape.d_t != y.fo_shape.d_t
        || fo.shape.k_t != y.fo_shape.k_t
        || fo.shape.nt != y.fo_shape.nt
        || fo.shape.r_k != y.fo_shape.r_k
        || fo.shape.first != y.fo_shape.first
        || fo.shape.iota != y.fo_shape.iota
        || fo.shape.call_of != y.fo_shape.call_of
        || fo.shape.d_t < la
    {
        return false;
    }
    let la_u = la as usize;
    let dt_u = fo.shape.d_t as usize;
    let xbase = dt_u - la_u;
    let mut ok = true;
    let mut q_i: usize = 0;
    while q_i < y.calls.len() && ok {
        let zbase = fo.call_zk[q_i].len() - la_u;
        let mut bi: usize = 0;
        while bi < la_u && ok {
            if !eq_goldilocks_e(fo.call_zk[q_i][zbase + bi], fo.zx[xbase + bi]) {
                ok = false;
            }
            bi += 1;
        }
        q_i += 1;
    }
    ok
}

fn opt_tr_point(
    cond: bool,
    ch: &mut crate::iop::context::PlannedChannel,
    r: &mut SliceReader<'_>,
    round: RoundName,
    len: usize,
) -> Option<Vec<GoldilocksE>> {
    if cond {
        tr_point(ch, r, round, len)
    } else {
        Some(Vec::new())
    }
}

fn group_build_phase1_rho_and_cform(
    rho_i: Vec<GoldilocksE>,
    pv: &[GoldilocksE],
    gp: &[GoldilocksE],
    s_w: u32,
    ni: u64,
    ns_l: u64,
    l_pd: u32,
) -> (Vec<GoldilocksE>, AffForm) {
    let e = eq_tab_msb(&rho_i);
    let half = inv_e(e_u64(2));
    let mut scale = one_e();
    let mut k: u32 = 0;
    while k < l_pd { scale = mul_e(scale, half); k += 1; }
    let mut c_form = AffForm::zero();
    let mut i: u64 = 0;
    while i < ni {
        let w_i = mul_e(scale, e[i as usize]);
        let mut s: u64 = 0;
        while s < ns_l {
            c_form.add_scaled(&AffForm::slot(s_w + (ns_l * i + s) as u32), mul_e(w_i, gp[s as usize]));
            s += 1;
        }
        i += 1;
    }
    let mut rho = rho_i;
    let mut pk: u32 = 0;
    while pk < l_pd { rho.push(half); pk += 1; }
    let mut pi: usize = 0;
    while pi < pv.len() { rho.push(pv[pi]); pi += 1; }
    (rho, c_form)
}

fn group_read_phase1_forest(
    ctx: LayerRunCtx<'_>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<(HForestRun, Vec<GoldilocksE>, Vec<GoldilocksE>, Vec<GoldilocksE>, Vec<GoldilocksE>)> {
    let h = ctx.h;
    let mp = ctx.mp;
    let y = ctx.y;
    let has_e = ctx.hp.g == 0;
    let lidb = if mp.lidb_seen { mp.lidb } else { 20 };
    let specs = y.call_specs();
    let fo = try_opt!(forest_pad_planned(f, &mut v.ch, r, &specs, &y.fo_pub, slot, lidb));
    if !group_check_forest_shape(&fo, y, h.la) {
        v.ch.refuse(r);
        return None;
    }
    let zt_f = try_opt!(last_of(&fo.zx, h.lt as usize));
    let pv = try_opt!(tr_point(&mut v.ch, r, RoundName::Zero, h.lt as usize));
    let ze = try_opt!(opt_tr_point(has_e, &mut v.ch, r, RoundName::Zero, (y.ls + h.lt) as usize));
    let tkh = try_opt!(opt_tr_point(has_e, &mut v.ch, r, RoundName::Zero, (y.l_pd - y.ls) as usize));
    Some((fo, zt_f, pv, ze, tkh))
}

fn group_read_phase1(
    ctx: LayerRunCtx<'_>,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<GroupPhase1State> {
    let h = ctx.h;
    let y = ctx.y;
    let has_e = ctx.hp.g == 0;
    let ni = y.ni;
    let l_ni = ceil_log2(ni);
    let l_pd = y.l_pd;
    let mu_v = (l_ni + l_pd + h.lt) as usize;
    let (fo, zt_f, pv, ze, tkh) = try_opt!(group_read_phase1_forest(ctx, f, v, r, slot));

    let limbs = ctx.mp.residual_stream_limbs;
    let ns_l = led_ns(limbs) as u64;
    let np_l = led_np(limbs) as u64;
    let s_w = try_opt!(f.claims_in(&mut v.ch, r, slot, (ns_l * ni) as u32));
    let gp = try_opt!(tr_batch(&mut v.ch, r, ns_l as usize));
    let rho_i = try_opt!(opt_tr_point(l_ni > 0, &mut v.ch, r, RoundName::Join, l_ni as usize));
    let (rho, c_form) = group_build_phase1_rho_and_cform(rho_i, &pv, &gp, s_w, ni, ns_l, l_pd);
    let ord = order_default(mu_v);
    let wpl = try_opt!(read_product_level_rounds(f, &mut v.ch, r, slot, mu_v, &rho, c_form, &ord));
    let s_pv = try_opt!(f.claims_in(&mut v.ch, r, slot, (np_l * ni) as u32));
    let om_v = try_opt!(tr_batch(&mut v.ch, r, (np_l * ni) as usize));

    let mut pts: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut pi_init: usize = 0;
    while pi_init < PT_COUNT { pts.push(Vec::new()); pi_init += 1; }
    pts[PT_Z as usize] = try_opt!(last_of(&fo.zx, h.la as usize));
    pts[PT_ZT as usize] = zt_f.clone();
    pts[PT_ZV as usize] = try_opt!(last_of(&wpl.r_chal, h.la as usize));
    pts[PT_PV as usize] = pv.clone();
    if has_e { pts[PT_ZE as usize] = ze.clone(); }
    Some(GroupPhase1State { fo, zt_f, pv, ze, tkh, s_w, gp, wpl, s_pv, om_v, pts })
}

fn group_add_u3_tables_part1(
    td: &mut TableDir,
    mats_snap: &[TMat],
    y: &Lay,
    rp: &LayerReadPlan,
    has_e: bool,
    la_len: u64,
) -> bool {
    if !td.add_tables(mats_snap, MAT_AF, rp.i_af, y.parts[0], &rp.rd_af, true, la_len, y.t_len) { return false; }
    if !td.add_tables(mats_snap, MAT_QA, rp.i_qa, 1, &rp.rd_qa, true, la_len, y.t_len) { return false; }
    if !td.add_tables(mats_snap, MAT_XBI, rp.i_xi, 1, &rp.rd_xi, true, la_len, y.t_len) { return false; }
    if has_e {
        let ze_arr = [PT_ZE];
        if !td.add_tables(mats_snap, MAT_XBI, rp.i_xi, 1, &ze_arr, true, la_len, y.t_len) { return false; }
    }
    if !td.add_tables(mats_snap, MAT_XBO, rp.i_xo, 1, &rp.rd_xo, true, la_len, y.t_len) { return false; }
    true
}

fn group_add_u3_tables_part2(
    td: &mut TableDir,
    mats_snap: &[TMat],
    y: &Lay,
    rp: &LayerReadPlan,
    la_len: u64,
    mb: u64,
    phi_b0: Vec<GoldilocksE>,
    phi_b1: Vec<GoldilocksE>,
    phi_bp: Vec<GoldilocksE>,
) -> bool {
    if !td.add_tables(mats_snap, MAT_AD, rp.i_ad, y.parts[1], &rp.rd_ad, false, la_len, y.t_len) { return false; }
    if !td.add_tables(mats_snap, MAT_AR, rp.i_ar, 1, &rp.rd_ar, false, la_len, y.t_len) { return false; }
    if !td.add_tables(mats_snap, MAT_QA, rp.i_qa, 1, &rp.rd_qs, false, la_len, y.t_len) { return false; }
    if !td.add_fun(mats_snap, rp.i_b, 1, mb, phi_b0, MAT_B0, 0) { return false; }
    if !td.add_fun(mats_snap, rp.i_b, 1, mb, phi_b1, MAT_B1, 0) { return false; }
    if !td.add_fun(mats_snap, rp.i_b, 1, mb, phi_bp, MAT_BP, 0) { return false; }
    true
}

fn group_init_u3_and_qk(
    ctx: LayerRunCtx<'_>,
    fo: &HForestRun,
    mats_snap: &[TMat],
    i_u3: u32,
) -> Option<(TableDir, Vec<GoldilocksE>, Vec<GoldilocksE>, Vec<usize>)> {
    let h = ctx.h;
    let y = ctx.y;
    let rp = ctx.rp;
    let has_e = ctx.hp.g == 0;
    let mut td = TableDir::new(i_u3);
    let la_len = 1u64 << h.la;
    let mb = 1u64 << h.lmb;
    let phi_b0 = try_opt!(forest_phi_b(&fo.shape, &fo.zb0, h.lmb));
    let phi_b1 = try_opt!(forest_phi_b(&fo.shape, &fo.zb1, h.lmb));
    let phi_bp = try_opt!(forest_phi_p(h.lmb));
    if !group_add_u3_tables_part1(&mut td, mats_snap, y, rp, has_e, la_len) {
        return None;
    }
    if !group_add_u3_tables_part2(&mut td, mats_snap, y, rp, la_len, mb, phi_b0, phi_b1, phi_bp) {
        return None;
    }
    if td.p != ctx.hp.n_u[2] {
        return None;
    }

    let (qi_qk, si_qk) = try_opt!(find_call_of_seg(&y.calls, b"QK"));
    let c_qk = &y.calls[qi_qk];
    let zj = &fo.call_zk[qi_qk][(h.ll as usize)..((h.ll + c_qk.l_j) as usize)];
    let (hi, lo) = try_opt!(cut_last(zj, y.l_dh as usize));
    let e = eq_tab_msb(hi);
    let s_qk = &c_qk.segs[si_qk];
    let mut ah_v: Vec<GoldilocksE> = Vec::new();
    let mut hi_i: usize = 0;
    while hi_i < 64 { ah_v.push(zero_e()); hi_i += 1; }
    let tq = try_opt!(y.find_ten(b"q")).at();
    let tk = try_opt!(y.find_ten(b"kx")).at();
    let mut ok_hd = true;
    let mut hd_i: u64 = 0;
    while hd_i < (h.h_heads + h.gk) && ok_hd {
        let col_opt = if hd_i < h.h_heads {
            head_feat(&tq, hd_i, h.dh)
        } else {
            match head_feat(&tk, hd_i - h.h_heads, h.dh) { Some(v) => Some(tq.j_len + v), None => None }
        };
        match col_opt {
            Some(col) => ah_v[hd_i as usize] = e[(s_qk.pos[col as usize] / h.dh) as usize],
            None => ok_hd = false,
        }
        hd_i += 1;
    }
    if !ok_hd {
        return None;
    }
    let mut ac: Vec<usize> = Vec::new();
    let mut qi_ac: usize = 0;
    while qi_ac < y.calls.len() {
        let mut has_acc = false;
        let mut si: usize = 0;
        while si < y.calls[qi_ac].segs.len() {
            if is_acc_seg(y.calls[qi_ac].segs[si].name.as_bytes()) { has_acc = true; }
            si += 1;
        }
        if has_acc { ac.push(qi_ac); }
        qi_ac += 1;
    }
    Some((td, ah_v, eq_tab_msb(lo), ac))
}

struct Phase2TscOut {
    s_sc: u32,
    s_sel: u32,
    t_t_scl: u32,
    t_t_send: u32,
    t_t_r: Vec<GoldilocksE>,
    kt: AffForm,
    om: Vec<GoldilocksE>,
}

fn group_read_phase2_tsc(
    ctx: LayerRunCtx<'_>,
    p1: &mut GroupPhase1State,
    has_t: bool,
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<Phase2TscOut> {
    if !has_t {
        let mut one_v: Vec<GoldilocksE> = Vec::new();
        one_v.push(one_e());
        return Some(Phase2TscOut {
            s_sc: 0,
            s_sel: 0,
            t_t_scl: 0,
            t_t_send: 0,
            t_t_r: Vec::new(),
            kt: AffForm::zero(),
            om: one_v,
        });
    }
    let h = ctx.h;
    let y = ctx.y;
    let lam_n = y.lam;
    let lam_m = y.lam_m;
    let n_end_t = 2 * lam_n + (if ctx.p3 { lam_m * (1 + h.ne) } else { 0 });
    let mut t_t = try_opt!(tsc_in(f, &mut v.ch, r, slot, &p1.zt_f, h.lt as usize, n_end_t as u32, 1));
    let s_sc = t_t.s_end + (2 * lam_n) as u32;
    let s_sel = s_sc + (lam_m as u32);
    let zx_tail = &p1.fo.zx[((p1.fo.shape.d_t - h.la) as usize)..];
    p1.pts[PT_Y as usize] = long_point(&zx_tail[..(y.ls as usize)], &t_t.r_chal);
    p1.pts[PT_RT as usize] = t_t.r_chal.clone();
    if t_t.p.eps.is_zero() {
        v.ch.refuse(r);
        return None;
    }
    let inv_eps = inv_e(t_t.p.eps);
    let row_t = try_opt!(psc_row(f, &mut t_t.p, zero_e(), &AffForm::zero()));
    let kt = row_t.scale(neg_e(inv_eps));
    let om = try_opt!(tr_batch(&mut v.ch, r, 2));
    Some(Phase2TscOut {
        s_sc,
        s_sel,
        t_t_scl: t_t.s_cl,
        t_t_send: t_t.s_end,
        t_t_r: t_t.r_chal,
        kt,
        om,
    })
}

fn group_read_phase2(
    ctx: LayerRunCtx<'_>,
    p1: &mut GroupPhase1State,
    td: &TableDir,
    ac: &[usize],
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<GroupPhase2State> {
    let hp = ctx.hp;
    let h = ctx.h;
    let y = ctx.y;
    let ts = &ctx.rp.tsc_calls;
    let has_t = ts.len() > 0;
    let has_e = hp.g == 0;
    let lam_m = y.lam_m;
    let no_l = led_no(ctx.mp.residual_stream_limbs) as u64;

    let t_v = try_opt!(tsc_in(f, &mut v.ch, r, slot, &p1.pv, h.lt as usize, (no_l * y.ni) as u32, 2));
    p1.pts[PT_RTV as usize] = t_v.r_chal.clone();

    let t2 = try_opt!(group_read_phase2_tsc(ctx, p1, has_t, f, v, r, slot));
    let (mut bl, next_v) = try_opt!(build_panels(y, h, ctx.kl, hp.g, &y.calls, &p1.fo, ac, ts, f, t2.s_sel, h.ll, ctx.p3));
    let ncl_p: u64 = (hp.ncl as u64) - (if has_e { 1 } else { 0 });
    if !assign_panel_offsets(&mut bl, hp.lam_s) || (next_v as u64) != ncl_p {
        return None;
    }
    let om1 = if has_t { t2.om[1] } else { zero_e() };
    let cstart = try_opt!(build_cstart(
        td, f, y, &y.calls, &p1.fo, h, ctx.mp, ctx.kl, ctx.bound_mi, ctx.req_r, ctx.req_e,
        &p1.zt_f, hp.g, h.ll, ctx.p3, has_t, t2.t_t_scl, &t2.kt, om1,
    ));
    let mut st = HStack::new(hp.lam_s as usize);
    st.p = try_opt!(psc_begin(f, &mut v.ch, r, slot, cstart));
    p1.fo.join_added = true;
    if !stack_rounds(&mut v.ch, r, slot, &mut st) {
        return None;
    }
    let n_virt: u64 = 1 + (if ctx.p3 { lam_m } else { 0 });
    let s_a0 = try_opt!(psc_ends(f, &mut v.ch, r, slot, &mut st.p, 2, (2 + n_virt + ncl_p) as u32));
    let s_h1 = s_a0 + 1;
    let s_b0 = s_h1 + (n_virt as u32);
    let s_v = s_b0 + 1;
    let (a_s, b_s, a_lin, b_lin, w_d) = try_opt!(eval_batched_panels(
        &bl, &st, &t2.om, td, f, y, h, &y.calls, &p1.fo.call_zk, h.ll, y.l_fe, s_a0, s_h1, s_b0, s_v, t2.t_t_send, t2.s_sc, t2.s_sel,
    ));
    if w_d != h.ll + y.l_pf {
        return None;
    }
    let row_s = try_opt!(psc_row(f, &mut st.p, mul_e(a_s, b_s), &AffForm::zero()));
    let (hd, has_hd2, hd2) = try_opt!(group_read_hd_layers(
        ctx, &st, &p1.zt_f, &t2.t_t_r, has_t, w_d, s_h1, &mut p1.pts, f, v, r, slot,
    ));
    Some(GroupPhase2State {
        t_v, has_t, s_sc: t2.s_sc, s_sel: t2.s_sel, t_t_send: t2.t_t_send, t_t_r: t2.t_t_r, st, s_a0, s_b0, s_v, a_lin, b_lin, row_s, hd, has_hd2, hd2,
    })
}

fn group_read_hd_layers(
    ctx: LayerRunCtx<'_>,
    st: &HStack,
    zt_f: &[GoldilocksE],
    t_t_r: &[GoldilocksE],
    has_t: bool,
    w_d: u32,
    s_h1: u32,
    pts: &mut [Vec<GoldilocksE>],
    f: &mut HFork,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
) -> Option<(ProductLevel, bool, ProductLevel)> {
    let h = ctx.h;
    let y = ctx.y;
    let ll = h.ll;
    let lfe = y.l_fe;
    let mu_h = (ll + y.l_pf + h.lt) as usize;
    let mu_h2 = if ctx.p3 { (ll - 1 + lfe + h.lt) as usize } else { 0 };
    let mut rho: Vec<GoldilocksE> = Vec::new();
    let mut vi = w_d as usize;
    while vi > 0 { vi -= 1; rho.push(st.rs[vi]); }
    let mut zi: usize = 0;
    while zi < zt_f.len() { rho.push(zt_f[zi]); zi += 1; }
    let ord = order_range(mu_h);
    let hd = try_opt!(read_product_level_rounds(f, &mut v.ch, r, slot, mu_h, &rho, AffForm::slot(s_h1), &ord));
    pts[PT_ZA as usize] = try_opt!(last_of(&hd.r_chal, h.la as usize));
    if !ctx.p3 {
        return Some((hd.clone(), false, hd));
    }
    if !has_t {
        return None;
    }
    let mut rho2 = if ll > 1 { try_opt!(tr_point(&mut v.ch, r, RoundName::Join, (ll - 1) as usize)) } else { Vec::new() };
    let e = eq_tab_msb(&rho2);
    let mut c_f = AffForm::zero();
    let mut lm: u64 = 0;
    while lm < y.lam_m {
        c_f.add_scaled(&AffForm::slot(s_h1 + 1 + (lm as u32)), e[lm as usize]);
        lm += 1;
    }
    let mut vi2 = lfe as usize;
    while vi2 > 0 { vi2 -= 1; rho2.push(st.rs[vi2]); }
    let mut ri_i: usize = 0;
    while ri_i < t_t_r.len() { rho2.push(t_t_r[ri_i]); ri_i += 1; }
    let ord2 = order_range(mu_h2);
    let hd2 = try_opt!(read_product_level_rounds(f, &mut v.ch, r, slot, mu_h2, &rho2, c_f, &ord2));
    pts[PT_ZB as usize] = try_opt!(last_of(&hd2.r_chal, h.la as usize));
    Some((hd, true, hd2))
}

fn group_emit_tsc_and_hd(
    ctx: LayerRunCtx<'_>,
    p2: &GroupPhase2State,
    td: &TableDir,
    f: &mut HFork,
) -> bool {
    let h = ctx.h;
    let y = ctx.y;
    let limbs = ctx.mp.residual_stream_limbs;
    let mut ok = true;
    if p2.has_t {
        let mut i: u64 = 0;
        while i < 2 * y.lam && ok {
            match row_r_at(td, f, y, limbs, PT_RT, i) {
                Some(rr) => {
                    let mut diff = AffForm::slot(p2.t_t_send + (i as u32));
                    diff.add_scaled(&rr, neg_e(one_e()));
                    ok = f.lin(&diff);
                }
                None => ok = false,
            }
            i += 1;
        }
        if ctx.p3 {
            let mut lm: u64 = 0;
            while lm < y.lam_m && ok {
                match sh_a_form(td, f, y, b"sc", PT_RT, lm, 0) {
                    Some(sc_f) => {
                        let mut diff = AffForm::slot(p2.s_sc + (lm as u32));
                        diff.add_scaled(&sc_f, neg_e(one_e()));
                        ok = f.lin(&diff);
                    }
                    None => ok = false,
                }
                lm += 1;
            }
            let mut lm2: u64 = 0;
            while lm2 < y.lam_m && ok {
                let mut e_i: u64 = 0;
                while e_i < h.ne && ok {
                    match sh_a_form(td, f, y, b"sel", PT_RT, lm2, e_i) {
                        Some(sel_f) => {
                            let mut diff = AffForm::slot(p2.s_sel + (lm2 * h.ne + e_i) as u32);
                            diff.add_scaled(&sel_f, neg_e(one_e()));
                            ok = f.lin(&diff);
                        }
                        None => ok = false,
                    }
                    e_i += 1;
                }
                lm2 += 1;
            }
        }
    }
    if !ok || !layer_object(f, &p2.hd) {
        return false;
    }
    let e = match hi_tab(&p2.hd.r_chal, h.la as usize, (h.ll + y.l_pf - y.ls) as usize) { Some(v) => v, None => return false };
    let (t_s, t_l) = match td.find_tab(MAT_AF, PT_ZA) { Some(v) => v, None => return false };
    let ts_ten = match y.find_ten(b"s") { Some(v) => v, None => return false };
    let tu_ten = match y.find_ten(b"u") { Some(v) => v, None => return false };
    let mut a = AffForm::slot(p2.hd.s_l);
    let mut b = AffForm::slot(p2.hd.s_r);
    let pf_blks = (1u64 << y.l_pf) / y.s2;
    let f_blks = h.f / y.s2;
    let mut lam: u64 = 0;
    while lam < y.lam && ok {
        let mut kh: u64 = 0;
        while kh < f_blks && ok {
            let w_v = e[(lam * pf_blks + kh) as usize];
            match (long_a(td, f, t_s, t_l, &ts_ten, y.s2, lam, kh), long_a(td, f, t_s, t_l, &tu_ten, y.s2, lam, kh)) {
                (Some(ls_f), Some(lu_f)) => { a.add_scaled(&ls_f, w_v); b.add_scaled(&lu_f, w_v); }
                _ => ok = false,
            }
            kh += 1;
        }
        lam += 1;
    }
    if !ok || !f.lin(&a) || !f.lin(&b) {
        return false;
    }
    if p2.has_hd2 {
        group_emit_hd2(ctx, &p2.hd2, td, f)
    } else {
        true
    }
}

fn group_emit_hd2(ctx: LayerRunCtx<'_>, hd2: &ProductLevel, td: &TableDir, f: &mut HFork) -> bool {
    let h = ctx.h;
    let y = ctx.y;
    if !layer_object(f, hd2) {
        return false;
    }
    let e = match hi_tab(&hd2.r_chal, h.la as usize, (h.ll - 1 + y.l_fe - y.ls) as usize) { Some(v) => v, None => return false };
    let (t_s, t_l) = match td.find_tab(MAT_AF, PT_ZB) { Some(v) => v, None => return false };
    let ts_ten = match y.find_ten(b"s") { Some(v) => v, None => return false };
    let tu_ten = match y.find_ten(b"u") { Some(v) => v, None => return false };
    let mut a = AffForm::slot(hd2.s_l);
    let mut b = AffForm::slot(hd2.s_r);
    let fe_blks = h.fe / y.s2;
    let mut ok = true;
    let mut lm: u64 = 0;
    while lm < y.lam_m && ok {
        let mut kh: u64 = 0;
        while kh < fe_blks && ok {
            let w_v = e[(lm * fe_blks + kh) as usize];
            match (
                long_a(td, f, t_s, t_l, &ts_ten, y.s2, 2 * lm + 1, fe_blks + kh),
                long_a(td, f, t_s, t_l, &tu_ten, y.s2, 2 * lm + 1, fe_blks + kh),
            ) {
                (Some(ls_f), Some(lu_f)) => { a.add_scaled(&ls_f, w_v); b.add_scaled(&lu_f, w_v); }
                _ => ok = false,
            }
            kh += 1;
        }
        lm += 1;
    }
    if !ok || !f.lin(&a) || !f.lin(&b) {
        return false;
    }
    let mut lm2: u64 = 0;
    while lm2 < y.lam_m && ok {
        let mut a_sel = AffForm::constant(neg_e(one_e()));
        let mut e_i: u64 = 0;
        while e_i < h.ne && ok {
            match sh_a_form(td, f, y, b"sel", PT_ZT, lm2, e_i) {
                Some(sf) => a_sel.add_scaled(&sf, one_e()),
                None => ok = false,
            }
            e_i += 1;
        }
        ok = ok && f.lin(&a_sel);
        lm2 += 1;
    }
    ok
}

fn group_emit_tail_and_finish(
    ctx: LayerRunCtx<'_>,
    p1: &mut GroupPhase1State,
    p2: &GroupPhase2State,
    td: &TableDir,
    tl: &mut HTailF2,
    wo: &mut WsForkOut,
    s_ve: u32,
    f: &mut HFork,
    t2: &mut Tail2,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> bool {
    let hp = ctx.hp;
    let h = ctx.h;
    let y = ctx.y;
    let has_e = hp.g == 0;
    let (tb0, lb0) = match td.find_tab(MAT_B0, 0) { Some(p) => p, None => return false };
    let (tb1, lb1) = match td.find_tab(MAT_B1, 0) { Some(p) => p, None => return false };
    let (tbp, lbp) = match td.find_tab(MAT_BP, 0) { Some(p) => p, None => return false };
    let mut b0_v: Vec<AffForm> = Vec::new();
    let mut b1_v: Vec<AffForm> = Vec::new();
    let mut bp_v: Vec<AffForm> = Vec::new();
    let mut ok = true;
    let mut x: u64 = 0;
    while x < y.kbm && ok {
        match (td.u3_at(f, tb0, lb0, x), td.u3_at(f, tb1, lb1, x), td.u3_at(f, tbp, lbp, x)) {
            (Some(v0), Some(v1), Some(vp)) => { b0_v.push(v0); b1_v.push(v1); bp_v.push(vp); }
            _ => ok = false,
        }
        x += 1;
    }
    if !ok || !forest_plane_lins_from_forms(f, &mut p1.fo, h.lmb, &b0_v, &b1_v, &bp_v) {
        return false;
    }
    if has_e {
        let e = eq_tab_msb(&p1.tkh);
        let (t_s, t_l) = match td.find_tab(MAT_XBI, PT_ZE) { Some(p) => p, None => return false };
        let mut a = AffForm::slot(s_ve).scale(neg_e(one_e()));
        let mut kh: u64 = 0;
        while kh < h.d / y.s2 && ok {
            match xb_a(td, f, y, t_s, t_l, kh) {
                Some(xb) => a.add_scaled(&xb, e[kh as usize]),
                None => ok = false,
            }
            kh += 1;
        }
        if !ok || !f.lin(&a) {
            return false;
        }
    }
    let mut da = AffForm::slot(p2.s_a0);
    da.add_scaled(&p2.a_lin, neg_e(one_e()));
    let mut db = AffForm::slot(p2.s_b0);
    db.add_scaled(&p2.b_lin, neg_e(one_e()));
    if !tl.objects(f, &td.fun)
        || !f.lin(&p2.row_s)
        || !f.lin(&da)
        || !f.lin(&db)
        || !ws_fork_lin(f, &mut wo.merged)
        || !emit_mi_tap_claims(f, td, y, ctx.bound_mi, hp.g, y.lam, &p1.zt_f)
    {
        return false;
    }
    let mut ok_ls = true;
    let mut sj: u32 = 0;
    while sj < hp.used && ok_ls {
        if f.ls[sj as usize].is_zero() != (sj == wo.merged.s_fv) {
            ok_ls = false;
        }
        sj += 1;
    }
    if !ok_ls || (f.n_claim as usize) != hp.n_lin || !tl.coefficients(f) {
        v.ch.refuse(r);
        return false;
    }
    let eq_laid = match tl.equations_laid_f() { Some(e) => e, None => return false };
    if !door_h(f, t2, seg, check, v, r, eq_laid, &[]) {
        return false;
    }
    if f.n_claim != f.plan_claims || !f.kap_all_taken() {
        v.ch.refuse(r);
        return false;
    }
    true
}

pub fn run_layer_group(
    ctx: LayerRunCtx<'_>,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
) -> Option<WsForkOut> {
    let hp = ctx.hp;
    let h = ctx.h;
    let y = ctx.y;
    let has_e = hp.g == 0;
    let limbs = ctx.mp.residual_stream_limbs;

    let mut f = HFork::empty();
    f.trees = hp.fp.trees.clone();
    let mut t2 = hp.tp.clone();
    t2_fill_l(&mut f, &t2);
    let mut tl = hp.tl.clone();
    let i_u3 = tl.ix.u[2] as u32;
    if !f.init_slots(hp.ns) {
        return None;
    }
    let mut slot: u32 = 0;
    let mut p1 = try_opt!(group_read_phase1(ctx, &mut f, v, r, &mut slot));
    let mats_snap = tl.mats.clone();
    let (mut td, ah, lfc, ac) = try_opt!(group_init_u3_and_qk(ctx, &p1.fo, &mats_snap, i_u3));
    let p2 = try_opt!(group_read_phase2(ctx, &mut p1, &td, &ac, &mut f, v, r, &mut slot));

    let claims = try_opt!(build_layer_weight_claims(
        ctx.ws_lay, h, ctx.kl, y, ctx.tables, ctx.tokv, &y.calls, &p1.fo.call_zk, &ac, &ctx.rp.tsc_calls,
        &p2.st.rs, &p2.t_t_r, &ah, &lfc, &p1.ze, &p1.tkh, hp.g, h.ll, y.l_pd, ctx.p3, has_e,
    ));
    if claims.len() != hp.ncl {
        v.ch.refuse(r);
        return None;
    }
    let ncl_p: u64 = (hp.ncl as u64) - (if has_e { 1 } else { 0 });
    let mut s_va: Vec<u32> = Vec::new();
    let mut ai: u64 = 0;
    while ai < ncl_p { s_va.push(p2.s_v + (ai as u32)); ai += 1; }
    let s_ve = if has_e {
        let sv = match f.claims_in(&mut v.ch, r, &mut slot, 1) {
            Some(x) => x,
            None => {
                v.ch.refuse(r);
                return None;
            }
        };
        s_va.push(sv);
        sv
    } else {
        0
    };
    let mut wo = match ws_fork_end(&mut f, &mut v.ch, r, &mut slot, ctx.ws_lay, &claims, &s_va) {
        Some(x) => x,
        None => {
            v.ch.refuse(r);
            return None;
        }
    };
    let u3_arr = [i_u3 as i32];
    if !fill_pts_and_tables(&mut td, &p1.pts, y.ls, h.lt, h.la)
        || !root_in_h(&mut f, seg, check, v, r, &u3_arr)
        || !tl.transcript(&mut f, seg, check, v, r, &mut slot)
    {
        v.ch.refuse(r);
        return None;
    }
    f.plan_claims = hp.n_lin as u32;
    if slot != hp.used || !t2_batch(&mut f, &mut t2, seg, check, &mut v.ch, r, slot) {
        v.ch.refuse(r);
        return None;
    }
    if !forest_objects(&mut f, &mut p1.fo)
        || !emit_norm_claims(
            &mut f, &td, y, h, ctx.mp, ctx.kl, hp.g, y.ni, ceil_log2(y.ni), y.l_pd,
            led_ns(limbs) as u64, led_np(limbs) as u64, led_no(limbs) as u64,
            p1.s_w, &p1.gp, &p1.wpl, p1.s_pv, &p1.om_v, &p2.t_v,
        )
        || !group_emit_tsc_and_hd(ctx, &p2, &td, &mut f)
        || !group_emit_tail_and_finish(ctx, &mut p1, &p2, &td, &mut tl, &mut wo, s_ve, &mut f, &mut t2, seg, check, v, r)
        || !p1.fo.is_settled()
    {
        v.ch.refuse(r);
        return None;
    }
    Some(wo)
}
