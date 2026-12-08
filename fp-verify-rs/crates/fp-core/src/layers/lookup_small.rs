//! Lookup forest verifier (PlannedChannel-based), smallness-test packing (`ShP`, `PlaceF`,
//! `Tail2`, `HTailF2`), and segment door (`root_in_h`, `door_h`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/vf_lookup_helpers.h`
//! - `FlashProve/verifier/src/vf_lookup_argument.h`
//! - `FlashProve/verifier/src/vf_smallness_packing.h`
//! - `FlashProve/verifier/src/vf_smallness_matrices.h`
//! - `FlashProve/verifier/src/vf_smallness_test.h` & `vf_smallness_test_members.inc`
//! - `FlashProve/verifier/src/vf_subproof_segment.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::ArrayName;
use crate::field::{
    add_e, ceil_log2, mul_e, neg_e, one_e, scale_e, sub_e, zero_e, GoldilocksE,
};
use crate::iop::context::{PlannedChannel, VerifierContext};
use crate::iop::lookup::{
    forest_elems, forest_lins, forest_plane_cols, forest_pub_ask, forest_pub_run, forest_shape,
    order_forest_range, ForestShape, LookupCallSpec,
};
use crate::iop::psc::{order_default, AffForm};
use crate::iop::smallness::t2_block_split;
use crate::iop::sumcheck::RoundForm;
use crate::layers::req_frame::{ChainCheck, IndexWeights, ReqEquation, ReqTerm};
use crate::layers::subproof::{
    aff_minus, aff_mul, e_pow, e_u64, hand_down, power_of_two_at_least, psc_begin,
    psc_ends, psc_row, read_product_level_rounds, round_in, tr_answer, tr_batch_open,
    tr_batch_rows, tr_point, tr_trits, HFork, HRow, HTree, PscState,
};
use crate::layers::weights::{eq_one_msb, eq_tab_msb};
use crate::numbers::{plan_lookup_wf, plan_rng, plan_shift, rng_combinations, Plan, RoundName};
use crate::reader::SliceReader;

fn array_name_p2(c0: u8, c1: u8, num: usize) -> ArrayName {
    let mut buf: [u8; 8] = [0u8; 8];
    buf[0] = c0;
    buf[1] = c1;
    if num == 0 {
        buf[2] = b'0';
        return ArrayName { buf, len: 3 };
    }
    let mut digits: [u8; 6] = [0u8; 6];
    let mut cnt: usize = 0;
    let mut v = num;
    while v > 0 && cnt < 6 {
        digits[cnt] = b'0' + ((v % 10) as u8);
        v /= 10;
        cnt += 1;
    }
    let mut i: usize = 0;
    while i < cnt {
        buf[2 + i] = digits[cnt - 1 - i];
        i += 1;
    }
    ArrayName {
        buf,
        len: (2 + cnt) as u8,
    }
}

// ---- Packing & Smallness Constants (vf_smallness_packing.h, vf_smallness_test.h) ----

pub const LBZ: u32 = 17;
pub const LRAD: u32 = 20;
pub const LANES: u64 = 3;
pub const KCAP: u64 = 8191;
pub const T2D0: u32 = 10;
pub const T2D1: u32 = 8; // LBZ + 1 - T2D0

// ---- Helpers (vf_lookup_helpers.h) ----

/// Element `x` of a vector stored in `f.trees[t]` of `K` columns.
pub fn u_ent(f: &HFork, t: u32, x: u64) -> Option<AffForm> {
    let ti = t as usize;
    if ti >= f.trees.len() {
        return None;
    }
    let kw = f.trees[ti].k_cols;
    if kw == 0 {
        return None;
    }
    let r = x / kw;
    if (r >> 32) != 0 {
        return None;
    }
    Some(AffForm::ent(t, r as u32, x % kw))
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HStack {
    pub lam: usize,
    pub rs: Vec<GoldilocksE>,
    pub p: PscState,
}

impl HStack {
    pub fn new(lam: usize) -> Self {
        HStack {
            lam,
            rs: Vec::new(),
            p: PscState::empty(),
        }
    }
}

/// Reads `lam` degree-2 rounds from bit `lam - 1` down into `st.rs`.
pub fn stack_rounds(
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    st: &mut HStack,
) -> bool {
    let mut rs: Vec<GoldilocksE> = Vec::new();
    let mut k: usize = 0;
    while k < st.lam {
        rs.push(zero_e());
        k += 1;
    }
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < st.lam && ok_flag {
        let v = st.lam - 1 - j;
        match round_in(ch, r, slot, RoundForm::Sum2, &mut st.p, zero_e(), 0) {
            Some(c) => rs[v] = c,
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        return false;
    }
    st.rs = rs;
    true
}

/// `eq` over bits `lo .. hi - 1` where `rs[v]` is coordinate of bit `v`.
pub fn eq_low(rs: &[GoldilocksE], lo: usize, hi: usize) -> Vec<GoldilocksE> {
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut v = hi;
    while v > lo {
        v -= 1;
        z.push(rs[v]);
    }
    eq_tab_msb(&z)
}

/// Entry `c` of `eq_low(rs, lo, hi)`.
pub fn eq_low_at(rs: &[GoldilocksE], lo: usize, hi: usize, c: u64) -> Option<GoldilocksE> {
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut v = hi;
    while v > lo {
        v -= 1;
        z.push(rs[v]);
    }
    eq_one_msb(&z, c)
}

// ---- Lookup Forest (PlannedChannel-based, vf_lookup_argument.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HForestRun {
    pub shape: ForestShape,
    pub pad_tau: Vec<u64>,
    pub pub_counts: Vec<u64>,
    pub theta: GoldilocksE,
    pub alpha: GoldilocksE,
    pub a_factor: GoldilocksE,
    pub zx: Vec<GoldilocksE>,
    pub zy: Vec<GoldilocksE>,
    pub c_end: AffForm,
    pub zb0: Vec<GoldilocksE>,
    pub zb1: Vec<GoldilocksE>,
    pub leaves: PscState,
    pub leaves_a: GoldilocksE,
    pub s_bit: u32,
    pub rows: Vec<AffForm>,
    pub e_call: Vec<GoldilocksE>,
    pub t_call: Vec<GoldilocksE>,
    pub call_zk: Vec<Vec<GoldilocksE>>,
    pub ran: bool,
    pub objects_added: bool,
    pub planes_added: bool,
    pub join_added: bool,
}

impl HForestRun {
    pub fn empty() -> Self {
        HForestRun {
            shape: ForestShape {
                nc: 0,
                nt: 0,
                d_t: 0,
                k_t: 0,
                r_k: 0,
                c_k: 0,
                iota: Vec::new(),
                first: Vec::new(),
                call_of: Vec::new(),
            },
            pad_tau: Vec::new(),
            pub_counts: Vec::new(),
            theta: zero_e(),
            alpha: zero_e(),
            a_factor: one_e(),
            zx: Vec::new(),
            zy: Vec::new(),
            c_end: AffForm::zero(),
            zb0: Vec::new(),
            zb1: Vec::new(),
            leaves: PscState::empty(),
            leaves_a: zero_e(),
            s_bit: 0,
            rows: Vec::new(),
            e_call: Vec::new(),
            t_call: Vec::new(),
            call_zk: Vec::new(),
            ran: false,
            objects_added: false,
            planes_added: false,
            join_added: false,
        }
    }

    pub fn pad_key(&self, c: usize) -> GoldilocksE {
        let base = if c < self.pad_tau.len() {
            e_u64(self.pad_tau[c])
        } else {
            zero_e()
        };
        add_e(base, scale_e(c as u64, self.theta))
    }

    pub fn padding_total(&self) -> u64 {
        let mut s: u64 = self.shape.empty_keys();
        let mut i: usize = 0;
        while i < self.pub_counts.len() {
            s += self.pub_counts[i];
            i += 1;
        }
        s
    }

    pub fn is_settled(&self) -> bool {
        self.ran && self.objects_added && self.planes_added && self.join_added
    }
}

/// Add the lookup forest's rounds to `Plan` (matches `vf_lookup_argument.h::forestPlan`).
pub fn forest_plan_rounds(p: &mut Plan, h: &ForestShape) {
    if h.nc > 1 {
        plan_shift(p, 1u64 << h.d());
    }
    let parts = [h.v()];
    plan_lookup_wf(p, h.d(), 5, 0, &parts);
}

fn forest_tie_planned(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    a_factor: GoldilocksE,
    rows: &mut Vec<AffForm>,
) -> Option<(u32, Vec<GoldilocksE>, AffForm)> {
    let mut s_z: u32 = 0;
    let mut s_p: u32 = 0;
    let mut s_g: Vec<u32> = Vec::new();
    let mut ok_flag = true;
    let mut j: usize = 0;
    while j < 31 && ok_flag {
        let start = if j != 0 {
            AffForm::slot(s_p)
        } else {
            AffForm::zero()
        };
        match psc_begin(f, ch, r, slot, start) {
            Some(mut p) => {
                let n_end: u32 = if j != 0 { 2 } else { 3 };
                match psc_ends(f, ch, r, slot, &mut p, 3, n_end) {
                    Some(at0) => {
                        let at = if j == 0 {
                            s_z = at0;
                            at0 + 1
                        } else {
                            at0
                        };
                        s_p = at;
                        let sg_j = at + 1;
                        s_g.push(sg_j);
                        let vp = f.shown(s_p);
                        let vg = f.shown(sg_j);
                        let vz = if j == 0 { f.shown(s_z) } else { Some(zero_e()) };
                        match (vp, vg, vz) {
                            (Some(vp_v), Some(vg_v), Some(vz_v)) => {
                                let power = mul_e(mul_e(vp_v, vp_v), vg_v);
                                let s0 = if j != 0 {
                                    power
                                } else {
                                    sub_e(vz_v, mul_e(a_factor, power))
                                };
                                let zf = AffForm::zero();
                                match psc_row(f, &mut p, s0, &zf) {
                                    Some(rw) => rows.push(rw),
                                    None => ok_flag = false,
                                }
                            }
                            _ => ok_flag = false,
                        }
                    }
                    None => ok_flag = false,
                }
            }
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag || s_g.len() != 31 {
        return None;
    }
    s_g.push(s_p);
    let by_var = try_opt!(tr_point(ch, r, RoundName::Join, 5));
    let mut rho_t: Vec<GoldilocksE> = Vec::new();
    let mut bi: usize = 5;
    while bi > 0 {
        bi -= 1;
        rho_t.push(by_var[bi]);
    }
    let ej = eq_tab_msb(&rho_t);
    let mut c_t = AffForm::zero();
    let mut g_idx: usize = 0;
    while g_idx < 32 {
        let fg = AffForm::slot(s_g[g_idx]);
        c_t.add_scaled(&fg, ej[g_idx]);
        g_idx += 1;
    }
    Some((s_z, rho_t, c_t))
}

fn forest_key_tree_step(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    mu: usize,
    v: usize,
    r_k: usize,
    rho: &[GoldilocksE],
    c: AffForm,
    rows: &mut Vec<AffForm>,
) -> Option<(Vec<GoldilocksE>, AffForm)> {
    let ord = if mu + 1 == v {
        try_opt!(order_forest_range(mu, r_k))
    } else {
        order_default(mu)
    };
    let o = try_opt!(read_product_level_rounds(f, ch, r, slot, mu, rho, c, &ord));
    let (nr, nc) = hand_down(&o);
    rows.push(o.row);
    Some((nr, nc))
}

fn forest_key_tree_planned(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    h: &ForestShape,
    s_z: u32,
    rows: &mut Vec<AffForm>,
) -> Option<(Vec<GoldilocksE>, Vec<GoldilocksE>, AffForm)> {
    let v = h.v() as usize;
    let d_t = h.d_t as usize;
    let r_k = h.r_k as usize;
    let mut rho: Vec<GoldilocksE> = Vec::new();
    let mut c = AffForm::slot(s_z);
    let mut ok_flag = true;
    let mut mu: usize = 0;
    while mu < v && ok_flag {
        match forest_key_tree_step(f, ch, r, slot, mu, v, r_k, &rho, c.clone(), rows) {
            Some((nr, nc)) => {
                rho = nr;
                c = nc;
            }
            None => ok_flag = false,
        }
        mu += 1;
    }
    if !ok_flag || rho.len() != v {
        return None;
    }
    let mut zx: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < d_t {
        zx.push(rho[i]);
        i += 1;
    }
    let mut zy: Vec<GoldilocksE> = Vec::new();
    let mut j = d_t;
    while j < v {
        zy.push(rho[j]);
        j += 1;
    }
    Some((zx, zy, c))
}

fn forest_table_side_planned(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    h: &ForestShape,
    mut rho_t: Vec<GoldilocksE>,
    mut c_t: AffForm,
    rows: &mut Vec<AffForm>,
) -> Option<(PscState, Vec<GoldilocksE>, Vec<GoldilocksE>, u32)> {
    let d = h.d() as usize;
    let m = 5 + d;
    let mut ok_flag = true;
    let mut l: usize = 0;
    while l < d && ok_flag {
        let ord = order_default(5 + l);
        match read_product_level_rounds(f, ch, r, slot, 5 + l, &rho_t, c_t.clone(), &ord) {
            Some(o) => {
                let (nr, nc) = hand_down(&o);
                rho_t = nr;
                c_t = nc;
                rows.push(o.row);
            }
            None => ok_flag = false,
        }
        l += 1;
    }
    if !ok_flag || rho_t.len() != m {
        return None;
    }
    let mut leaves = try_opt!(psc_begin(f, ch, r, slot, c_t));
    let mut zb0: Vec<GoldilocksE> = Vec::new();
    let mut j: usize = 0;
    while j < m && ok_flag {
        let deg: u32 = if j < d { 2 } else { 1 };
        match round_in(ch, r, slot, RoundForm::Eq, &mut leaves, rho_t[j], deg) {
            Some(v) => zb0.push(v),
            None => ok_flag = false,
        }
        j += 1;
    }
    if !ok_flag {
        return None;
    }
    let by_var = try_opt!(tr_point(ch, r, RoundName::Zero, m));
    let mut r5: Vec<GoldilocksE> = Vec::new();
    let mut bi = m;
    while bi > 0 {
        bi -= 1;
        r5.push(by_var[bi]);
    }
    let mut p_bits = try_opt!(psc_begin(f, ch, r, slot, AffForm::zero()));
    let mut zb1: Vec<GoldilocksE> = Vec::new();
    let mut k: usize = 0;
    while k < m && ok_flag {
        match round_in(ch, r, slot, RoundForm::Eq2, &mut p_bits, r5[k], 0) {
            Some(v) => zb1.push(v),
            None => ok_flag = false,
        }
        k += 1;
    }
    if !ok_flag {
        return None;
    }
    let s_bit = try_opt!(psc_ends(f, ch, r, slot, &mut p_bits, 2, 1));
    let b_val = try_opt!(f.shown(s_bit));
    let bit_row = try_opt!(psc_row(
        f,
        &mut p_bits,
        sub_e(mul_e(b_val, b_val), b_val),
        &AffForm::zero(),
    ));
    rows.push(bit_row);
    Some((leaves, zb0, zb1, s_bit))
}

fn forest_compute_call_evals(
    h: &ForestShape,
    calls: &[LookupCallSpec],
    zx: &[GoldilocksE],
    zy: &[GoldilocksE],
    zb0: &[GoldilocksE],
    theta: GoldilocksE,
    alpha: GoldilocksE,
) -> Option<(Vec<GoldilocksE>, Vec<GoldilocksE>, Vec<Vec<GoldilocksE>>, GoldilocksE)> {
    let nc = h.nc as usize;
    let r_k = h.r_k as usize;
    let k_t = h.k_t as usize;
    let c_k = h.c_k as usize;
    let mut e_call: Vec<GoldilocksE> = Vec::new();
    let mut t_call: Vec<GoldilocksE> = Vec::new();
    let mut call_zk: Vec<Vec<GoldilocksE>> = Vec::new();
    let mut ok_flag = true;
    let mut c: usize = 0;
    while c < nc && ok_flag {
        let iota_c = h.iota[c] as usize;
        if r_k < iota_c {
            ok_flag = false;
        } else {
            let hi = r_k - iota_c;
            let pre = (h.first[c] as u64) >> iota_c;
            let mut e = one_e();
            let mut i: usize = 0;
            while i < hi {
                let factor = if ((pre >> (hi - 1 - i)) & 1) != 0 {
                    zy[i]
                } else {
                    sub_e(one_e(), zy[i])
                };
                e = mul_e(e, factor);
                i += 1;
            }
            e_call.push(e);
            let mut zk: Vec<GoldilocksE> = Vec::new();
            let mut zi = hi;
            while zi < zy.len() {
                zk.push(zy[zi]);
                zi += 1;
            }
            let mut xi: usize = 0;
            while xi < zx.len() {
                zk.push(zx[xi]);
                xi += 1;
            }
            if zk.len() != (calls[c].n as usize) {
                ok_flag = false;
            } else {
                call_zk.push(zk);
                let kk = calls[c].k as usize;
                let u_off = k_t - kk;
                let mut tt = zero_e();
                if !calls[c].has_tau {
                    let mut bi: usize = 0;
                    while bi < kk {
                        tt = add_e(tt, scale_e(1u64 << (kk - 1 - bi), zb0[u_off + bi]));
                        bi += 1;
                    }
                } else {
                    let et = eq_tab_msb(&zb0[u_off..u_off + kk]);
                    let mut ti: usize = 0;
                    while ti < et.len() && ti < calls[c].tau.len() {
                        tt = add_e(tt, scale_e(calls[c].tau[ti], et[ti]));
                        ti += 1;
                    }
                }
                t_call.push(tt);
            }
        }
        c += 1;
    }
    if !ok_flag {
        return None;
    }
    let ec = eq_tab_msb(&zb0[k_t..k_t + c_k]);
    let mut row = zero_e();
    let n_c_pow = 1usize << c_k;
    let mut ci: usize = 0;
    while ci < n_c_pow {
        let of = if ci < nc { ci } else { nc - 1 };
        let term = add_e(t_call[of], scale_e(of as u64, theta));
        row = add_e(row, mul_e(ec[ci], term));
        ci += 1;
    }
    let leaves_a = sub_e(sub_e(alpha, one_e()), row);
    Some((e_call, t_call, call_zk, leaves_a))
}

/// Full lookup-forest transcript verifier using `PlannedChannel` (matches `vf_lookup_argument.h::forestPad`).
pub fn forest_pad_planned(
    f: &mut HFork,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    calls: &[LookupCallSpec],
    pub_counts: &[u64],
    slot: &mut u32,
    lid: u32,
) -> Option<HForestRun> {
    let shape = match forest_shape(calls, lid) {
        Ok(s) => s,
        Err(_) => {
            ch.refuse(r);
            return None;
        }
    };
    match forest_pub_ask(&shape, pub_counts) {
        Ok(_) => {}
        Err(_) => {
            ch.refuse(r);
            return None;
        }
    }
    let mut pad_tau: Vec<u64> = Vec::new();
    let mut pt_ok = true;
    let mut ci: usize = 0;
    while ci < calls.len() && pt_ok {
        match calls[ci].tau_at(calls[ci].t0) {
            Some(v) => pad_tau.push(v),
            None => pt_ok = false,
        }
        ci += 1;
    }
    if !pt_ok || pad_tau.len() == 0 {
        ch.refuse(r);
        return None;
    }
    let expected_slots = match forest_elems(&shape) {
        Some(v) => v,
        None => {
            ch.refuse(r);
            return None;
        }
    };
    let slot0 = *slot;
    let theta = if shape.nc > 1 {
        try_opt!(tr_answer(ch, r, RoundName::LkpShift))
    } else {
        zero_e()
    };
    let alpha = try_opt!(tr_answer(ch, r, RoundName::Lkp));
    let pad0 = e_u64(pad_tau[0]);
    let mut a_factor = e_pow(sub_e(alpha, pad0), shape.empty_keys());
    let mut yi: usize = 0;
    while yi < shape.nt {
        let c_idx = shape.call_of[yi];
        let pk = add_e(e_u64(pad_tau[c_idx]), scale_e(c_idx as u64, theta));
        a_factor = mul_e(a_factor, e_pow(sub_e(alpha, pk), pub_counts[yi]));
        yi += 1;
    }
    let mut rows: Vec<AffForm> = Vec::new();
    let (s_z, rho_t, c_t) = match forest_tie_planned(f, ch, r, slot, a_factor, &mut rows) {
        Some(v) => v,
        None => {
            ch.refuse(r);
            return None;
        }
    };
    let (zx, zy, c_end) = match forest_key_tree_planned(f, ch, r, slot, &shape, s_z, &mut rows) {
        Some(v) => v,
        None => {
            ch.refuse(r);
            return None;
        }
    };
    let (leaves, zb0, zb1, s_bit) =
        match forest_table_side_planned(f, ch, r, slot, &shape, rho_t, c_t, &mut rows) {
            Some(v) => v,
            None => {
                ch.refuse(r);
                return None;
            }
        };
    if ((*slot - slot0) as u64) != expected_slots || rows.len() != forest_lins(&shape) {
        ch.refuse(r);
        return None;
    }
    let (e_call, t_call, call_zk, leaves_a) =
        match forest_compute_call_evals(&shape, calls, &zx, &zy, &zb0, theta, alpha) {
            Some(v) => v,
            None => {
                ch.refuse(r);
                return None;
            }
        };
    Some(HForestRun {
        shape,
        pad_tau,
        pub_counts: pub_counts.to_vec(),
        theta,
        alpha,
        a_factor,
        zx,
        zy,
        c_end,
        zb0,
        zb1,
        leaves,
        leaves_a,
        s_bit,
        rows,
        e_call,
        t_call,
        call_zk,
        ran: true,
        objects_added: false,
        planes_added: false,
        join_added: false,
    })
}

pub fn forest_objects(f: &mut HFork, h: &mut HForestRun) -> bool {
    if !h.ran {
        return false;
    }
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < h.rows.len() && ok_flag {
        if !f.lin(&h.rows[i]) {
            ok_flag = false;
        }
        i += 1;
    }
    if ok_flag {
        h.objects_added = true;
    }
    ok_flag
}

pub fn forest_padding_laid(h: &HForestRun, laid: &[u64]) -> bool {
    if laid.len() != h.pub_counts.len() {
        return false;
    }
    let mut i: usize = 0;
    let mut same = true;
    while i < laid.len() && same {
        if laid[i] != h.pub_counts[i] {
            same = false;
        }
        i += 1;
    }
    same
}

/// Build the forest join claim (`vf_lookup_argument.h::forestJoin`).
pub fn forest_join(h: &mut HForestRun, kf: &[AffForm]) -> Option<AffForm> {
    if !h.ran || kf.len() != (h.shape.nc as usize) || h.e_call.len() != kf.len() {
        return None;
    }
    h.join_added = true;
    let mut out = AffForm::zero();
    let mut c: usize = 0;
    while c < kf.len() {
        let term = aff_minus(
            AffForm::constant(sub_e(h.alpha, scale_e(c as u64, h.theta))),
            &kf[c],
        );
        out.add_scaled(&term, h.e_call[c]);
        c += 1;
    }
    let ey = eq_tab_msb(&h.zy);
    let pad0 = h.pad_key(0);
    let diff0 = sub_e(h.alpha, pad0);
    let mut y = h.shape.nt as usize;
    let y_end = 1usize << (h.shape.r_k as usize);
    while y < y_end {
        out.c = add_e(out.c, mul_e(ey[y], diff0));
        y += 1;
    }
    Some(aff_minus(out, &h.c_end))
}

/// Add the 3 plane claims on `b` (`vf_lookup_argument.h::forestPlaneLins`).
/// `tb0[col]` = form for plane-row at `zb0` column `col`; `tb1[col]` = at `zb1`; `tp[col]` = sum of bits.
pub fn forest_plane_lins_from_forms(
    f: &mut HFork,
    h: &mut HForestRun,
    lm: u32,
    tb0: &[AffForm],
    tb1: &[AffForm],
    tp: &[AffForm],
) -> bool {
    let cols = match forest_plane_cols(&h.shape, lm) {
        Some(c) => c as usize,
        None => return false,
    };
    if tb0.len() != cols || tb1.len() != cols || tp.len() != cols {
        return false;
    }
    let w = (h.shape.k_t + 5 - lm) as usize;
    let w_pow = 1usize << w;
    let k_t = h.shape.k_t as usize;
    let c_k = h.shape.c_k as usize;
    let nc = h.shape.nc as usize;

    let ec0 = eq_tab_msb(&h.zb0[k_t..k_t + c_k]);
    let et0 = eq_tab_msb(&h.zb0[0..w]);
    let mut at0 = AffForm::zero();
    let mut c: usize = 0;
    while c < nc {
        let mut th: usize = 0;
        while th < w_pow {
            at0.add_scaled(&tb0[(c << w) + th], mul_e(ec0[c], et0[th]));
            th += 1;
        }
        c += 1;
    }

    let ec1 = eq_tab_msb(&h.zb1[k_t..k_t + c_k]);
    let et1 = eq_tab_msb(&h.zb1[0..w]);
    let mut at1 = AffForm::zero();
    let mut c1: usize = 0;
    while c1 < nc {
        let mut th: usize = 0;
        while th < w_pow {
            at1.add_scaled(&tb1[(c1 << w) + th], mul_e(ec1[c1], et1[th]));
            th += 1;
        }
        c1 += 1;
    }

    let mut claim2 = AffForm::constant(neg_e(e_u64((1u64 << h.shape.v()) - h.padding_total())));
    let mut col: usize = 0;
    while col < cols {
        claim2.add_scaled(&tp[col], one_e());
        col += 1;
    }

    let kept0 = aff_mul(&at0, h.leaves_a);
    let claim0 = match psc_row(f, &mut h.leaves, one_e(), &kept0) {
        Some(cl) => cl,
        None => return false,
    };
    let claim1 = aff_minus(AffForm::slot(h.s_bit), &at1);
    if !f.lin(&claim0) || !f.lin(&claim1) || !f.lin(&claim2) {
        return false;
    }
    h.planes_added = true;
    true
}

// ---- Smallness Packing & Placement (vf_smallness_packing.h, vf_smallness_matrices.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ShP {
    pub m: u64,
    pub k: u64,
    pub m_s: u64,
    pub w: u32,
    pub ln: u32,
    pub c_j: u32,
    pub a_x: u32,
    pub t: u32,
    pub a: u32,
    pub n: u64,
    pub m_k: u64,
    pub p2: u64,
    pub k1: u64,
    pub kc: u64,
    pub j: u64,
    pub r_rows: u64,
    pub rd: u64,
    pub rr: u64,
}

impl ShP {
    pub fn empty() -> Self {
        ShP {
            m: 0,
            k: 0,
            m_s: 0,
            w: 0,
            ln: 0,
            c_j: 0,
            a_x: 0,
            t: 0,
            a: 0,
            n: 0,
            m_k: 0,
            p2: 0,
            k1: 0,
            kc: 0,
            j: 0,
            r_rows: 0,
            rd: 0,
            rr: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PlaceF {
    pub owner: i32,
    pub root_index: i32,
    pub sh: ShP,
    pub have_shape: bool,
    pub col0: u64,
    pub k: u64,
    pub m: u64,
    pub have_matrix: bool,
    pub hb: u32,
    pub m_s: u64,
    pub lanes: u64,
    pub pad_rows: u64,
    pub j: u64,
    pub k_cap: u64,
    pub off: u64,
    pub w: u32,
}

impl PlaceF {
    pub fn empty() -> Self {
        PlaceF {
            owner: -1,
            root_index: -1,
            sh: ShP::empty(),
            have_shape: false,
            col0: u64::MAX,
            k: 0,
            m: 0,
            have_matrix: false,
            hb: 0,
            m_s: 0,
            lanes: 0,
            pad_rows: 0,
            j: 0,
            k_cap: 0,
            off: u64::MAX,
            w: 0,
        }
    }

    pub fn is_whole(&self) -> bool {
        self.owner >= 0 && self.root_index >= 0 && self.have_shape && self.have_matrix && self.hb > 0
    }

    pub fn matches(&self, other: &PlaceF) -> bool {
        let end_ok = match self.col0.checked_add(self.k) {
            Some(end) => end <= self.k_cap,
            None => false,
        };
        self.owner == other.owner
            && self.sh == other.sh
            && self.col0 == other.col0
            && self.k == other.k
            && end_ok
            && self.m == other.m
            && self.root_index == other.root_index
            && self.hb == other.hb
            && self.m_s == other.m_s
            && self.lanes == other.lanes
            && self.pad_rows == other.pad_rows
            && self.j == other.j
            && self.k_cap == other.k_cap
            && self.off == other.off
            && self.w == other.w
    }
}

pub fn tie_left(s: &ShP, rows: &[GoldilocksE], lo: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    if rows.len() != (s.rr as usize) || lo.len() != (s.j as usize) || s.j == 0 {
        return None;
    }
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut k: u64 = 0;
    while k < s.m {
        w.push(zero_e());
        k += 1;
    }
    let mut i: u64 = 0;
    while i < s.m_s {
        let e = mul_e(rows[(i / s.j) as usize], lo[(i % s.j) as usize]);
        let mut sc: u64 = 1;
        let mut l: u64 = 0;
        while l < LANES && LANES * i + l < s.m {
            let idx = (LANES * i + l) as usize;
            w[idx] = if l != 0 { scale_e(sc, e) } else { e };
            sc <<= LRAD;
            l += 1;
        }
        i += 1;
    }
    Some(w)
}

pub fn tie_right(s: &ShP, lo: &[GoldilocksE], gam: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    if lo.len() != (s.j as usize) || gam.len() != (s.k as usize) {
        return None;
    }
    let total = (s.j * s.k) as usize;
    let mut w: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < total {
        w.push(zero_e());
        i += 1;
    }
    let mut c: u64 = 0;
    while c < s.k {
        let mut x: u64 = 0;
        while x < s.j {
            let place = (c * s.j + x) as usize;
            w[place] = mul_e(gam[c as usize], lo[x as usize]);
            x += 1;
        }
        c += 1;
    }
    Some(w)
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TMat {
    pub name: ArrayName,
    pub m: u64,
    pub k: u64,
    pub kind: u32, // 0 = own, 1 = foreign
    pub foreign: i32,
    pub tt_off: u64,
    pub a_id: u64,
    pub wp: u32,
}

impl TMat {
    pub fn own(name: ArrayName, m: u64, k: u64, a_id: u64) -> Self {
        TMat {
            name,
            m,
            k,
            kind: 0,
            foreign: -1,
            tt_off: 0,
            a_id,
            wp: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct T2Foreign {
    pub name: ArrayName,
    pub k_cols: u64,
    pub a: u32,
    pub m: u64,
    pub wp: u32,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct N2 {
    pub ec: u32,
    pub a: u32,
    pub foreign: bool,
    pub outside: bool,
    pub is_p: bool,
    pub p: ShP,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Tail2 {
    pub link: bool,
    pub nt: Vec<N2>,
    pub used: u32,
    pub planned: bool,
    pub walked: bool,
}

impl Tail2 {
    pub fn empty() -> Self {
        Tail2 {
            link: false,
            nt: Vec::new(),
            used: 0,
            planned: false,
            walked: false,
        }
    }
}

pub fn t2_same_shape(a: &N2, at: &HTree, b: &N2, bt: &HTree) -> bool {
    at.r_rows == bt.r_rows
        && at.k_cols == bt.k_cols
        && a.ec == b.ec
        && a.a == b.a
        && a.is_p == b.is_p
        && (!a.is_p || a.p == b.p)
}

pub fn t2_add_n(
    f: &mut HFork,
    t: &mut Tail2,
    name: ArrayName,
    r_rows: u64,
    k_cols: u64,
    ec: u32,
    a: u32,
    foreign: bool,
    nv: u32,
) -> Option<u32> {
    if !t.link || t.planned || f.trees.len() != t.nt.len() {
        return None;
    }
    let mut x = HTree::new(name, false, r_rows, k_cols, !foreign);
    let mut i: u32 = 0;
    while i < nv {
        x.rows.push(HRow::empty());
        i += 1;
    }
    let n = N2 {
        ec,
        a,
        foreign,
        outside: false,
        is_p: false,
        p: ShP::empty(),
    };
    let id = f.trees.len() as u32;
    f.trees.push(x);
    t.nt.push(n);
    Some(id)
}

pub fn t2_add_p(
    f: &mut HFork,
    t: &mut Tail2,
    name: ArrayName,
    m: u64,
    k: u64,
    w: u32,
    a: u32,
    foreign: bool,
) -> Option<u32> {
    if !t.link || t.planned || f.trees.len() != t.nt.len() || w != 0 {
        return None;
    }
    let m_s = (m + 2) / 3;
    let q = ShP {
        m,
        k,
        m_s,
        w: 0,
        ln: 0,
        c_j: 0,
        a_x: ceil_log2(m_s),
        t: 0,
        a,
        n: 0,
        m_k: 0,
        p2: 0,
        k1: k,
        kc: k,
        j: 1,
        r_rows: m_s,
        rd: 0,
        rr: m_s,
    };
    let mut x = HTree::new(name, true, q.rr, q.kc, !foreign);
    x.rows.push(HRow::empty());
    let n = N2 {
        ec: 1,
        a,
        foreign,
        outside: false,
        is_p: true,
        p: q,
    };
    let id = f.trees.len() as u32;
    f.trees.push(x);
    t.nt.push(n);
    Some(id)
}

pub fn t2_plan(f: &HFork, t: &mut Tail2) -> bool {
    if !t.link || t.planned || f.trees.len() != t.nt.len() {
        return false;
    }
    t.planned = true;
    true
}

pub fn t2_fill_l(f: &mut HFork, t: &Tail2) {
    let mut ti: usize = 0;
    while ti < t.nt.len() {
        let k_cols = f.trees[ti].k_cols as usize;
        let mut ri: usize = 0;
        while ri < f.trees[ti].rows.len() {
            if f.trees[ti].rows[ri].l_vec.len() != k_cols {
                let mut lv: Vec<GoldilocksE> = Vec::new();
                let mut c: usize = 0;
                while c < k_cols {
                    lv.push(zero_e());
                    c += 1;
                }
                f.trees[ti].rows[ri].l_vec = lv;
            }
            ri += 1;
        }
        ti += 1;
    }
}

// ---- Segment Context & Door (vf_subproof_segment.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ArrayPlace {
    pub link: usize,
    pub name: ArrayName,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct LinkCtx {
    pub link: usize,
    pub array_of: Vec<ArrayPlace>,
    pub moments: u32,
    pub handed: bool,
    pub done: bool,
}

impl LinkCtx {
    pub fn new(link: usize, array_of: Vec<ArrayPlace>) -> Self {
        LinkCtx {
            link,
            array_of,
            moments: 1,
            handed: false,
            done: false,
        }
    }
}

pub fn t2_batch(
    f: &mut HFork,
    t: &mut Tail2,
    seg: &mut LinkCtx,
    check: &ChainCheck,
    ch: &mut PlannedChannel,
    r: &mut SliceReader<'_>,
    used: u32,
) -> bool {
    if !t.planned || (used as usize) != f.bank.vp.len() {
        ch.refuse(r);
        return false;
    }
    if !t.link
        || seg.handed
        || seg.moments != check.frame.shape.link[seg.link].moments()
    {
        ch.refuse(r);
        return false;
    }
    t2_fill_l(f, t);
    t.used = used;
    let (drawn, round_idx) = match tr_batch_open(ch, r) {
        Some(pair) => pair,
        None => return false,
    };
    if !f.batch_by(drawn) || f.plan_claims == 0 {
        ch.refuse(r);
        return false;
    }
    f.batch_round_idx = round_idx;
    f.has_batch_round = true;
    let mut km: Vec<u8> = Vec::new();
    let mut i: u32 = 0;
    while i < f.plan_claims {
        km.push(0);
        i += 1;
    }
    f.kap_map = km;
    seg.handed = true;
    true
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Run2 {
    pub tree: u32,
    pub row: u32,
    pub first: u64,
    pub coef: GoldilocksE,
    pub w: Vec<GoldilocksE>,
    pub w0: u64,
    pub n: u64,
}

pub fn t2_lin(f: &mut HFork, a: &AffForm, runs: &[Run2]) -> bool {
    let k = match f.kap() {
        Some(v) => v,
        None => return false,
    };
    if !f.push(k, a) {
        return false;
    }
    let mut ok_flag = true;
    let mut ri: usize = 0;
    while ri < runs.len() && ok_flag {
        let r = &runs[ri];
        let ti = r.tree as usize;
        let row_i = r.row as usize;
        if ti >= f.trees.len() || row_i >= f.trees[ti].rows.len() {
            ok_flag = false;
        } else {
            let hr = &mut f.trees[ti].rows[row_i];
            let w0 = r.w0 as usize;
            let n = r.n as usize;
            if w0 > r.w.len()
                || n > r.w.len() - w0
                || r.first < hr.l0
                || (r.first - hr.l0) as usize > hr.l_vec.len()
                || n > hr.l_vec.len() - ((r.first - hr.l0) as usize)
            {
                ok_flag = false;
            } else {
                let kc = mul_e(k, r.coef);
                let l_start = (r.first - hr.l0) as usize;
                let mut i: usize = 0;
                while i < n {
                    let wv = r.w[w0 + i];
                    hr.l_vec[l_start + i] = add_e(hr.l_vec[l_start + i], mul_e(kc, wv));
                    i += 1;
                }
            }
        }
        ri += 1;
    }
    ok_flag
}

pub fn root_in_h(
    f: &mut HFork,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    trees: &[i32],
) -> bool {
    if seg.handed || seg.done {
        v.ch.refuse(r);
        return false;
    }
    let moment = seg.moments;
    if !check.later(v, r) {
        return false;
    }
    seg.moments += 1;
    let msgs = &check.frame.shape.link[seg.link].messages;
    let mut named: usize = 0;
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < trees.len() && ok_flag {
        let t = trees[i];
        if t < 0 || (t as usize) >= seg.array_of.len() || f.trees[t as usize].root_taken {
            ok_flag = false;
        } else {
            let at = seg.array_of[t as usize];
            if at.link != seg.link {
                ok_flag = false;
            } else {
                match check.layout.find(at.link, at.name) {
                    Some(a_idx) => {
                        let msg_idx = check.layout.link[at.link][a_idx].message;
                        if msg_idx >= msgs.len() || msgs[msg_idx].moment != moment {
                            ok_flag = false;
                        } else {
                            f.trees[t as usize].root_taken = true;
                            named += 1;
                        }
                    }
                    None => ok_flag = false,
                }
            }
        }
        i += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return false;
    }
    let mut laid: usize = 0;
    let arrs = &check.layout.link[seg.link];
    let mut ai: usize = 0;
    while ai < arrs.len() {
        if msgs[arrs[ai].message].moment == moment {
            laid += 1;
        }
        ai += 1;
    }
    if named != laid {
        v.ch.refuse(r);
        return false;
    }
    true
}

fn row_weights_valid(x: &HTree, hr: &HRow, bits: u32, np: u32, given: bool) -> bool {
    if np > bits || hr.row_first >= x.r_rows {
        return false;
    }
    if (hr.row_ones || given) && (np > 0 || hr.row_first > 0) {
        return false;
    }
    if np < 64 && (hr.row_first & ((1u64 << np) - 1)) != 0 {
        return false;
    }
    if given {
        if hr.row_ones || hr.row_lo.len() != (bits as usize) || hr.row_hi.len() != (bits as usize) {
            return false;
        }
    }
    true
}

fn row_weights_form(x: &HTree, hr: &HRow) -> Option<IndexWeights> {
    let bits = ceil_log2(x.r_rows);
    let np = hr.row_point.len() as u32;
    let mut given = false;
    if hr.row_lo.len() > 0 {
        given = true;
    } else if hr.row_hi.len() > 0 {
        given = true;
    }
    if !row_weights_valid(x, hr, bits, np, given) {
        return None;
    }
    let mut lo: Vec<GoldilocksE> = Vec::new();
    let mut hi: Vec<GoldilocksE> = Vec::new();
    let mut t: u32 = 0;
    while t < bits {
        if given {
            lo.push(hr.row_lo[t as usize]);
            hi.push(hr.row_hi[t as usize]);
        } else if hr.row_ones {
            lo.push(one_e());
            hi.push(one_e());
        } else if t < np {
            let z = hr.row_point[(np - 1 - t) as usize];
            lo.push(sub_e(one_e(), z));
            hi.push(z);
        } else {
            let one = ((hr.row_first >> t) & 1) != 0;
            lo.push(if one { zero_e() } else { one_e() });
            hi.push(if one { one_e() } else { zero_e() });
        }
        t += 1;
    }
    let mut all: Vec<GoldilocksE> = Vec::new();
    all.push(one_e());
    let mut bt: u32 = 0;
    while bt < bits {
        let half = all.len();
        let mut next: Vec<GoldilocksE> = Vec::new();
        let mut j: usize = 0;
        while j < half {
            next.push(mul_e(all[j], lo[bt as usize]));
            j += 1;
        }
        let mut k: usize = 0;
        while k < half {
            next.push(mul_e(all[k], hi[bt as usize]));
            k += 1;
        }
        all = next;
        bt += 1;
    }
    let mut i: usize = 0;
    let mut ok_flag = hr.coef.len() == (x.r_rows as usize);
    while i < (x.r_rows as usize) && ok_flag {
        if !(all[i] == hr.coef[i]) {
            ok_flag = false;
        }
        i += 1;
    }
    if !ok_flag {
        return None;
    }
    Some(IndexWeights {
        lo,
        hi,
        is_written: false,
        values: Vec::new(),
    })
}

fn door_add_row_terms(
    x: &HTree,
    hr: &HRow,
    ap: ArrayPlace,
    terms: &mut Vec<ReqTerm>,
) -> bool {
    if hr.coef.len() != (x.r_rows as usize) || hr.l_vec.len() != (x.k_cols as usize) || hr.l0 != 0 {
        return false;
    }
    if hr.row_form {
        let rw = match row_weights_form(x, hr) {
            Some(w) => w,
            None => return false,
        };
        terms.push(ReqTerm {
            born: ap.link,
            array: ap.name,
            scale: one_e(),
            on_rows: rw,
            on_columns: IndexWeights::written(hr.l_vec.clone()),
        });
        return true;
    }
    let bits = ceil_log2(x.r_rows);
    let mut i: u64 = 0;
    while i < x.r_rows {
        let cf = hr.coef[i as usize];
        if !cf.is_zero() {
            let mut lo: Vec<GoldilocksE> = Vec::new();
            let mut hi: Vec<GoldilocksE> = Vec::new();
            let mut b: u32 = 0;
            while b < bits {
                let one = ((i >> b) & 1) != 0;
                lo.push(if one { zero_e() } else { one_e() });
                hi.push(if one { one_e() } else { zero_e() });
                b += 1;
            }
            terms.push(ReqTerm {
                born: ap.link,
                array: ap.name,
                scale: cf,
                on_rows: IndexWeights {
                    lo,
                    hi,
                    is_written: false,
                    values: Vec::new(),
                },
                on_columns: IndexWeights::written(hr.l_vec.clone()),
            });
        }
        i += 1;
    }
    true
}

pub fn door_h(
    f: &mut HFork,
    t: &mut Tail2,
    seg: &mut LinkCtx,
    check: &mut ChainCheck,
    v: &mut VerifierContext,
    r: &mut SliceReader<'_>,
    equations_laid: u64,
    extra_terms: &[ReqTerm],
) -> bool {
    if !t.link || t.walked || seg.done || !seg.handed || !f.has_batch_round {
        v.ch.refuse(r);
        return false;
    }
    t.walked = true;
    f.door_shut = true;
    if f.plan_claims == 0 || f.n_claim != f.plan_claims || !f.kap_all_taken() {
        v.ch.refuse(r);
        return false;
    }
    if seg.array_of.len() != t.nt.len() || f.trees.len() != t.nt.len() {
        v.ch.refuse(r);
        return false;
    }
    let mut terms: Vec<ReqTerm> = Vec::new();
    let mut ok_flag = true;
    let mut ti: usize = 0;
    let nt_len = t.nt.len();
    while ti < nt_len && ok_flag {
        if t.nt[ti].outside {
            ok_flag = false;
        } else {
            let ap = seg.array_of[ti];
            let n_rows = f.trees[ti].rows.len();
            let mut ri: usize = 0;
            while ri < n_rows && ok_flag {
                if !door_add_row_terms(&f.trees[ti], &f.trees[ti].rows[ri], ap, &mut terms) {
                    ok_flag = false;
                }
                ri += 1;
            }
        }
        ti += 1;
    }
    if !ok_flag {
        v.ch.refuse(r);
        return false;
    }
    let mut ei: usize = 0;
    while ei < extra_terms.len() {
        terms.push(extra_terms[ei].clone());
        ei += 1;
    }
    let (ls, c0) = match f.settle(t.used) {
        Some(pair) => pair,
        None => {
            v.ch.refuse(r);
            return false;
        }
    };
    let eq = ReqEquation {
        terms,
        on_masks: ls,
        target: neg_e(c0),
    };
    if !tr_batch_rows(&mut v.ch, f.batch_round_idx, (f.n_claim as u64) + equations_laid, r) {
        return false;
    }
    if !check.close(v, &eq, r) {
        return false;
    }
    seg.done = true;
    true
}

// ---- HTailF2 (vf_smallness_test.h + vf_smallness_test_members.inc) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct HPiece {
    pub tree: i32,
    pub row: i32,
    pub r0: u64,
    pub r_p: u64,
    pub c0: u64,
    pub c_p: u64,
    pub cp_pow: u64,
    pub off: u64,
    pub a: u32,
    pub b: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HCallZ {
    pub spec: LookupCallSpec,
    pub pc: Vec<HPiece>,
}

impl HCallZ {
    pub fn empty() -> Self {
        HCallZ {
            spec: LookupCallSpec {
                n: 0,
                k: 0,
                kappa: 5,
                fn_kind: 0,
                t0: 0,
                has_tau: false,
                tau: Vec::new(),
            },
            pc: Vec::new(),
        }
    }
}

pub fn place_z(z: &mut HCallZ, k: u32) {
    let mut i: usize = 0;
    while i < z.pc.len() {
        z.pc[i].a = ceil_log2(z.pc[i].r_p);
        z.pc[i].cp_pow = power_of_two_at_least(z.pc[i].c_p);
        z.pc[i].b = z.pc[i].a + ceil_log2(z.pc[i].cp_pow);
        i += 1;
    }
    // Stable sort indices by `b` descending (simple insertion sort; <= 2 pieces)
    let mut ord: Vec<usize> = Vec::new();
    let mut oi: usize = 0;
    while oi < z.pc.len() {
        ord.push(oi);
        oi += 1;
    }
    let mut a: usize = 1;
    while a < ord.len() {
        let mut b = a;
        while b > 0 && z.pc[ord[b - 1]].b < z.pc[ord[b]].b {
            let tmp = ord[b - 1];
            ord[b - 1] = ord[b];
            ord[b] = tmp;
            b -= 1;
        }
        a += 1;
    }
    let mut off: u64 = 0;
    let mut k_i: usize = 0;
    while k_i < ord.len() {
        let idx = ord[k_i];
        z.pc[idx].off = off;
        off += 1u64 << z.pc[idx].b;
        k_i += 1;
    }
    let cl = ceil_log2(off);
    z.spec = LookupCallSpec {
        n: if cl < 10 { 10 } else { cl },
        k,
        kappa: 5,
        fn_kind: 0,
        t0: 0,
        has_tau: false,
        tau: Vec::new(),
    };
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HFun {
    pub m_idx: i32,
    pub l_len: u64,
    pub phi: Vec<GoldilocksE>,
    pub tree: u32, // 0 = U1, 2 = U3
    pub at: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct T2Map {
    pub u: [i32; 4],
    pub zz: i32,
    pub bz: i32,
    pub tx: Vec<i32>,
    pub ft: Vec<i32>,
    pub pk: Vec<i32>,
    pub count: i32,
}

impl T2Map {
    pub fn empty() -> Self {
        T2Map {
            u: [-1, -1, -1, -1],
            zz: -1,
            bz: -1,
            tx: Vec::new(),
            ft: Vec::new(),
            pk: Vec::new(),
            count: 0,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HTailF2 {
    pub tau: u32,
    pub lidb: u32,
    pub mz: u64,
    pub nm: usize,
    pub mats: Vec<TMat>,
    pub off: Vec<u64>,
    pub col0: Vec<u64>,
    pub gt_tree: Vec<i32>,
    pub gt_row: Vec<u32>,
    pub k_tx: Vec<u64>,
    pub ft: Vec<T2Foreign>,
    pub ix: T2Map,
    pub z1: HCallZ,
    pub z2: HCallZ,
    pub f9_shape: ForestShape,
    pub f9_pub: Vec<u64>,
    pub f9: HForestRun,
    pub pk_mat: Vec<usize>,
    pub px_mat: Vec<usize>,
    pub shp: Vec<ShP>,
    pub pl_own: Vec<PlaceF>,
    pub pl_for: Vec<PlaceF>,
    pub n_uf: [u64; 3],
    pub tab_first: [u64; 2],
    pub tab_len: [u64; 2],
    pub cf_f: Vec<i8>,
    pub cf_first: Vec<u64>,
    pub vt: Vec<GoldilocksE>,
    pub vp: Vec<GoldilocksE>,
    pub row_x: Vec<Vec<GoldilocksE>>,
    pub lo_x: Vec<Vec<GoldilocksE>>,
    pub eq_first: Vec<u64>,
    pub gam_x: Vec<Vec<GoldilocksE>>,
    pub gam_v: Vec<Vec<GoldilocksE>>,
    pub n_x4_laid: usize,
    pub slot_a: u32,
    pub slot_b: u32,
}

impl HTailF2 {
    pub fn empty() -> Self {
        HTailF2 {
            tau: 0,
            lidb: 0,
            mz: 0,
            nm: 0,
            mats: Vec::new(),
            off: Vec::new(),
            col0: Vec::new(),
            gt_tree: Vec::new(),
            gt_row: Vec::new(),
            k_tx: Vec::new(),
            ft: Vec::new(),
            ix: T2Map::empty(),
            z1: HCallZ::empty(),
            z2: HCallZ::empty(),
            f9_shape: ForestShape {
                nc: 0,
                nt: 0,
                d_t: 0,
                k_t: 0,
                r_k: 0,
                c_k: 0,
                iota: Vec::new(),
                first: Vec::new(),
                call_of: Vec::new(),
            },
            f9_pub: Vec::new(),
            f9: HForestRun::empty(),
            pk_mat: Vec::new(),
            px_mat: Vec::new(),
            shp: Vec::new(),
            pl_own: Vec::new(),
            pl_for: Vec::new(),
            n_uf: [0, 0, 0],
            tab_first: [0, 0],
            tab_len: [0, 0],
            cf_f: Vec::new(),
            cf_first: Vec::new(),
            vt: Vec::new(),
            vp: Vec::new(),
            row_x: Vec::new(),
            lo_x: Vec::new(),
            eq_first: Vec::new(),
            gam_x: Vec::new(),
            gam_v: Vec::new(),
            n_x4_laid: 0,
            slot_a: 0,
            slot_b: 0,
        }
    }

    pub fn zz_blocks(&self) -> usize {
        match t2_block_split(self.tau as u64) {
            Some(v) => v.len(),
            None => 0,
        }
    }

    pub fn zz_row_reads(&self) -> u32 {
        (2 * self.zz_blocks()) as u32
    }

    pub fn zz_row_ties(&self) -> u32 {
        (2 * self.zz_blocks() + 1) as u32
    }

    pub fn step_f(&self) -> u64 {
        1u64 << ceil_log2(self.tau as u64)
    }

    pub fn bz_columns(&self) -> u64 {
        1u64 << (self.f9_shape.k_t + self.f9_shape.c_k)
    }

    pub fn small_elems(&self) -> Option<u64> {
        forest_elems(&self.f9_shape)
    }

    pub fn lins(&self, n_x4: usize) -> usize {
        forest_lins(&self.f9_shape) + 4 + self.nm + n_x4
    }

    pub fn equations_f(&self, n_x4: usize) -> u64 {
        let st = self.step_f();
        let mut n: u64 = 0;
        let mut mu: usize = 0;
        while mu < self.nm {
            n += st << ceil_log2((self.mats[mu].m + 2) / 3);
            mu += 1;
        }
        n + (n_x4 as u64) * st
    }

    pub fn equations_laid_f(&self) -> Option<u64> {
        if self.eq_first.len() != self.nm + 1 {
            return None;
        }
        Some(self.eq_first[self.nm] + (self.n_x4_laid as u64) * self.step_f())
    }

    pub fn zz_col(&self, mu: usize, plane: u64, i: u64) -> Option<u64> {
        if mu >= self.nm || plane > 1 || i >= self.mats[mu].m {
            return None;
        }
        Some(plane * self.mz + self.off[mu] + i)
    }

    pub fn tab_at(&self, fun: &HFun, c: u64, sg: u64) -> Option<u64> {
        if fun.m_idx < 0 || (fun.m_idx as usize) >= self.nm || fun.l_len == 0 {
            return None;
        }
        let m = &self.mats[fun.m_idx as usize];
        let nsg = m.m / fun.l_len;
        if c >= m.k || sg >= nsg {
            return None;
        }
        Some(fun.at + c * nsg + sg)
    }

    fn build_pieces(&mut self) -> bool {
        let bz = match t2_block_split(self.tau as u64) {
            Some(v) => v,
            None => return false,
        };
        if bz.len() == 0 || bz.len() > 2 {
            return false;
        }
        self.z1 = HCallZ::empty();
        self.z2 = HCallZ::empty();
        let mut i: usize = 0;
        while i < bz.len() {
            let (r0, rp) = bz[i];
            self.z1.pc.push(HPiece {
                tree: self.ix.zz,
                row: i as i32,
                r0,
                r_p: rp,
                c0: 0,
                c_p: self.mz,
                cp_pow: 0,
                off: 0,
                a: 0,
                b: 0,
            });
            self.z2.pc.push(HPiece {
                tree: self.ix.zz,
                row: (bz.len() + i) as i32,
                r0,
                r_p: rp,
                c0: self.mz,
                c_p: self.mz,
                cp_pow: 0,
                off: 0,
                a: 0,
                b: 0,
            });
            i += 1;
        }
        place_z(&mut self.z1, T2D0);
        place_z(&mut self.z2, T2D1);
        if self.z1.spec.n < 10 || self.z2.spec.n < 10 {
            return false;
        }
        let specs = [self.z1.spec.clone(), self.z2.spec.clone()];
        let fs = match forest_shape(&specs, self.lidb) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let mut pub_c: Vec<u64> = Vec::new();
        let mut yi: usize = 0;
        while yi < fs.nt {
            pub_c.push(0);
            yi += 1;
        }
        let mut ok_flag = true;
        let mut q: usize = 0;
        while q < 2 && ok_flag {
            let cz = if q == 0 { &self.z1 } else { &self.z2 };
            let mut end: u64 = 0;
            let mut pi: usize = 0;
            while pi < cz.pc.len() && ok_flag {
                let p = cz.pc[pi];
                if p.c_p < p.cp_pow {
                    let mut rr: u64 = 0;
                    while rr < p.r_p && ok_flag {
                        match forest_pub_run(
                            &fs,
                            &mut pub_c,
                            q,
                            p.off + rr * p.cp_pow + p.c_p,
                            p.cp_pow - p.c_p,
                        ) {
                            Ok(_) => {}
                            Err(_) => ok_flag = false,
                        }
                        rr += 1;
                    }
                }
                let p_end = p.off + (1u64 << p.b);
                if p_end > end {
                    end = p_end;
                }
                pi += 1;
            }
            let total_n = 1u64 << cz.spec.n;
            if ok_flag && end < total_n {
                match forest_pub_run(&fs, &mut pub_c, q, end, total_n - end) {
                    Ok(_) => {}
                    Err(_) => ok_flag = false,
                }
            }
            q += 1;
        }
        if !ok_flag {
            return false;
        }
        match forest_pub_ask(&fs, &pub_c) {
            Ok(_) => {}
            Err(_) => return false,
        }
        self.f9_shape = fs;
        self.f9_pub = pub_c;
        true
    }

    pub fn shape(
        &mut self,
        m: Vec<TMat>,
        tx_of: &[i32],
        f_list: Vec<T2Foreign>,
        has_u: [bool; 4],
        tau: u32,
        lidb: u32,
    ) -> bool {
        if tx_of.len() != m.len() || has_u[3] || m.len() >= 256 || tau == 0 {
            return false;
        }
        self.tau = tau;
        self.lidb = lidb;
        self.nm = m.len();
        self.mats = m;
        self.ft = f_list;
        self.mz = 0;
        self.off = Vec::new();
        self.col0 = Vec::new();
        self.gt_tree = Vec::new();
        self.gt_row = Vec::new();
        self.k_tx = Vec::new();
        self.pk_mat = Vec::new();
        self.px_mat = Vec::new();
        self.shp = Vec::new();

        let mut ok_tx = true;
        let mut mu: usize = 0;
        while mu < self.nm && ok_tx {
            if self.mats[mu].kind == 0 {
                if tx_of[mu] >= 0 {
                    if (tx_of[mu] as usize) != self.px_mat.len() {
                        ok_tx = false;
                    } else {
                        self.px_mat.push(mu);
                        self.k_tx.push(self.mats[mu].k);
                    }
                } else {
                    self.pk_mat.push(mu);
                }
            }
            mu += 1;
        }
        if !ok_tx {
            return false;
        }
        self.ix = T2Map::empty();
        let mut n: usize = 0;
        while n < 4 {
            if has_u[n] {
                self.ix.u[n] = self.ix.count;
                self.ix.count += 1;
            }
            n += 1;
        }
        let mut pi: usize = 0;
        while pi < self.pk_mat.len() {
            self.ix.pk.push(self.ix.count);
            self.ix.count += 1;
            pi += 1;
        }
        let mut xi: usize = 0;
        while xi < self.px_mat.len() {
            self.ix.tx.push(self.ix.count);
            self.ix.count += 1;
            xi += 1;
        }
        self.ix.zz = self.ix.count;
        self.ix.count += 1;
        self.ix.bz = self.ix.count;
        self.ix.count += 1;
        let mut fi: usize = 0;
        while fi < self.ft.len() {
            self.ix.ft.push(self.ix.count);
            self.ix.count += 1;
            fi += 1;
        }

        self.pl_own = Vec::new();
        let mut oi: usize = 0;
        while oi < self.px_mat.len() {
            self.pl_own.push(PlaceF::empty());
            oi += 1;
        }
        self.pl_for = Vec::new();
        let mut foi: usize = 0;
        while foi < self.ft.len() {
            self.pl_for.push(PlaceF::empty());
            foi += 1;
        }

        let mut next_f: usize = 0;
        let mut n_pk: usize = 0;
        let mut ok_flag = true;
        let mut m_i: usize = 0;
        while m_i < self.nm && ok_flag {
            let mat = self.mats[m_i];
            if mat.m == 0 || mat.k == 0 || mat.k > KCAP {
                ok_flag = false;
            } else {
                self.off.push(self.mz);
                self.mz += mat.m;
                self.col0.push(0);
                self.gt_row.push(0);
                if mat.kind == 0 && tx_of[m_i] < 0 {
                    self.gt_tree.push(self.ix.pk[n_pk]);
                    n_pk += 1;
                } else if mat.kind == 0 {
                    let tx_idx = tx_of[m_i] as usize;
                    self.gt_tree.push(self.ix.tx[tx_idx]);
                    self.pl_own[tx_idx].col0 = 0;
                    self.pl_own[tx_idx].k = mat.k;
                    self.pl_own[tx_idx].m = mat.m;
                    self.pl_own[tx_idx].have_matrix = true;
                } else if mat.kind == 1 {
                    if mat.foreign < 0
                        || (mat.foreign as usize) >= self.ft.len()
                        || mat.tt_off != 0
                        || (mat.foreign as usize) != next_f
                    {
                        ok_flag = false;
                    } else {
                        let fidx = mat.foreign as usize;
                        if mat.k != self.ft[fidx].k_cols
                            || mat.m != self.ft[fidx].m
                            || mat.wp != self.ft[fidx].wp
                        {
                            ok_flag = false;
                        } else {
                            self.gt_tree.push(self.ix.ft[fidx]);
                            self.pl_for[fidx].col0 = mat.tt_off;
                            self.pl_for[fidx].k = mat.k;
                            self.pl_for[fidx].m = mat.m;
                            self.pl_for[fidx].have_matrix = true;
                            next_f += 1;
                        }
                    }
                } else {
                    ok_flag = false;
                }
            }
            m_i += 1;
        }
        if !ok_flag || next_f != self.ft.len() || (2 * self.mz) >= (1u64 << 32) {
            return false;
        }
        self.build_pieces()
    }

    pub fn add_trees(
        &mut self,
        f: &mut HFork,
        t: &mut Tail2,
        n_u: [u64; 3],
        a_tx: &[u32],
        hb: u32,
        stated_hb: u32,
    ) -> bool {
        if t.nt.len() > 0 || a_tx.len() != self.px_mat.len() || self.tau < stated_hb || self.ix.u[3] >= 0 {
            return false;
        }
        t.link = true;
        self.n_uf = n_u;
        self.tab_first = [0, 0];
        self.tab_len = [0, if self.ix.u[2] >= 0 { n_u[2] } else { 0 }];

        let u_names = [
            ArrayName::from_bytes(b"U1"),
            ArrayName::from_bytes(b"U2"),
            ArrayName::from_bytes(b"U3"),
        ];
        let mut ok_flag = true;
        let mut un: usize = 0;
        while un < 3 && ok_flag {
            if self.ix.u[un] >= 0 {
                match t2_add_n(f, t, u_names[un], 1, n_u[un], 3, 1, false, 1) {
                    Some(got) => {
                        if (got as i32) != self.ix.u[un] {
                            ok_flag = false;
                        }
                    }
                    None => ok_flag = false,
                }
            }
            un += 1;
        }
        let mut pi: usize = 0;
        while pi < self.pk_mat.len() && ok_flag {
            let mat = self.mats[self.pk_mat[pi]];
            let nm = array_name_p2(b'P', b'K', pi);
            match t2_add_p(f, t, nm, mat.m, mat.k, mat.wp, 1, false) {
                Some(got) => {
                    if (got as i32) != self.ix.pk[pi] {
                        ok_flag = false;
                    }
                }
                None => ok_flag = false,
            }
            pi += 1;
        }
        let mut xi: usize = 0;
        while xi < self.px_mat.len() && ok_flag {
            let mat = self.mats[self.px_mat[xi]];
            let nm = array_name_p2(b'P', b'X', xi);
            match t2_add_p(f, t, nm, mat.m, mat.k, mat.wp, a_tx[xi], false) {
                Some(got) => {
                    if (got as i32) != self.ix.tx[xi] {
                        ok_flag = false;
                    }
                }
                None => ok_flag = false,
            }
            xi += 1;
        }
        if !ok_flag {
            return false;
        }
        let zz_nv = (2 * self.zz_blocks() + 2) as u32;
        let mut zz_name_bytes = [0u8; 2];
        zz_name_bytes[0] = b'Z';
        zz_name_bytes[1] = b'Z';
        let got_zz = match t2_add_n(
            f,
            t,
            ArrayName::from_bytes(&zz_name_bytes),
            self.tau as u64,
            2 * self.mz,
            1,
            1,
            false,
            zz_nv,
        ) {
            Some(id) => id,
            None => return false,
        };
        if (got_zz as i32) != self.ix.zz {
            return false;
        }
        let got_bz = match t2_add_n(
            f,
            t,
            ArrayName::from_bytes(b"BZ"),
            32,
            self.bz_columns(),
            1,
            1,
            false,
            3,
        ) {
            Some(id) => id,
            None => return false,
        };
        if (got_bz as i32) != self.ix.bz {
            return false;
        }
        let mut fi: usize = 0;
        while fi < self.ft.len() && ok_flag {
            let fe = self.ft[fi];
            match t2_add_p(f, t, fe.name, fe.m, fe.k_cols, fe.wp, fe.a, true) {
                Some(got) => {
                    if (got as i32) != self.ix.ft[fi] {
                        ok_flag = false;
                    }
                }
                None => ok_flag = false,
            }
            fi += 1;
        }
        if !ok_flag {
            return false;
        }

        let mut ox: usize = 0;
        while ox < self.px_mat.len() {
            let p = t.nt[self.ix.tx[ox] as usize].p;
            let pl = &mut self.pl_own[ox];
            pl.sh = p;
            pl.have_shape = true;
            pl.hb = hb;
            pl.m_s = p.m_s;
            pl.lanes = LANES;
            pl.pad_rows = p.r_rows * p.j;
            pl.j = p.j;
            pl.k_cap = p.k;
            pl.off = 0;
            pl.w = p.w;
            pl.root_index = (self.pk_mat.len() + ox) as i32;
            ox += 1;
        }
        let mut fx: usize = 0;
        while fx < self.ft.len() {
            let p = t.nt[self.ix.ft[fx] as usize].p;
            let pl = &mut self.pl_for[fx];
            pl.sh = p;
            pl.have_shape = true;
            pl.hb = hb;
            pl.m_s = p.m_s;
            pl.lanes = LANES;
            pl.pad_rows = p.r_rows * p.j;
            pl.j = p.j;
            pl.k_cap = p.k;
            pl.off = 0;
            pl.w = p.w;
            fx += 1;
        }
        self.shp = Vec::new();
        let mut ok_shp = true;
        let mut mu: usize = 0;
        while mu < self.nm && ok_shp {
            let p = t.nt[self.gt_tree[mu] as usize].p;
            if p.m != self.mats[mu].m || p.k != self.mats[mu].k {
                ok_shp = false;
            } else {
                self.shp.push(p);
            }
            mu += 1;
        }
        ok_shp
    }

    pub fn plan_rounds(&self, p: &mut Plan, which: u32) -> bool {
        if which == 0 {
            let mut cols: u64 = 0;
            let mut i: usize = 0;
            while i < self.nm {
                cols += self.mats[i].k;
                i += 1;
            }
            if rng_combinations(&p.set, p.scope) != self.tau {
                p.refuse();
                return false;
            }
            plan_rng(p, cols);
            return true;
        }
        if which != 1 {
            return false;
        }
        forest_plan_rounds(p, &self.f9_shape);
        true
    }

    fn tree_committed_before_now(
        &self,
        f: &HFork,
        seg: &LinkCtx,
        check: &ChainCheck,
        t: i32,
    ) -> bool {
        if t < 0 || (t as usize) >= seg.array_of.len() || (t as usize) >= f.trees.len() {
            return false;
        }
        let at = seg.array_of[t as usize];
        if at.link < seg.link {
            return true;
        }
        if at.link > seg.link {
            return false;
        }
        match check.layout.find(at.link, at.name) {
            Some(a_idx) => {
                let msg_idx = check.layout.link[at.link][a_idx].message;
                let msgs = &check.frame.shape.link[seg.link].messages;
                if msg_idx >= msgs.len() {
                    return false;
                }
                let m = msgs[msg_idx].moment;
                if m == 0 {
                    true
                } else {
                    m < seg.moments && f.trees[t as usize].root_taken
                }
            }
            None => false,
        }
    }

    fn fixed_before_matrix_f(
        &self,
        f: &HFork,
        seg: &LinkCtx,
        check: &ChainCheck,
    ) -> bool {
        let mut ok_flag = true;
        let mut mu: usize = 0;
        while mu < self.nm && ok_flag {
            if !self.tree_committed_before_now(f, seg, check, self.gt_tree[mu]) {
                ok_flag = false;
            }
            mu += 1;
        }
        let mut u: usize = 0;
        while u < 4 && ok_flag {
            let ut = self.ix.u[u];
            if ut >= 0 && !self.tree_committed_before_now(f, seg, check, ut) {
                ok_flag = false;
            }
            u += 1;
        }
        if ok_flag {
            if self.ix.zz < 0
                || self.ix.bz < 0
                || (self.ix.zz as usize) >= f.trees.len()
                || (self.ix.bz as usize) >= f.trees.len()
                || f.trees[self.ix.zz as usize].root_taken
                || f.trees[self.ix.bz as usize].root_taken
            {
                ok_flag = false;
            }
        }
        ok_flag
    }

    pub fn transcript(
        &mut self,
        f: &mut HFork,
        seg: &mut LinkCtx,
        check: &mut ChainCheck,
        v: &mut VerifierContext,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
    ) -> bool {
        if self.shp.len() != self.nm || !self.fixed_before_matrix_f(f, seg, check) {
            v.ch.refuse(r);
            return false;
        }
        self.slot_a = *slot;
        let mut cf_first: Vec<u64> = Vec::new();
        cf_first.push(0);
        let mut mu: usize = 0;
        while mu < self.nm {
            let prev = cf_first[mu];
            cf_first.push(prev + self.mats[mu].k);
            mu += 1;
        }
        let total_cols = cf_first[self.nm] as usize;
        self.cf_first = cf_first;
        self.cf_f = match tr_trits(&mut v.ch, r, total_cols, self.tau as usize) {
            Some(c) => c,
            None => return false,
        };
        let zz_bz = [self.ix.zz, self.ix.bz];
        if !root_in_h(f, seg, check, v, r, &zz_bz) {
            return false;
        }
        let specs = [self.z1.spec.clone(), self.z2.spec.clone()];
        self.f9 = match forest_pad_planned(f, &mut v.ch, r, &specs, &self.f9_pub, slot, self.lidb) {
            Some(fr) => fr,
            None => return false,
        };
        self.slot_b = *slot;
        true
    }

    fn powers_f(&mut self, f: &HFork) -> bool {
        if !f.theta_drawn || f.plan_claims == 0 {
            return false;
        }
        let mut vt: Vec<GoldilocksE> = Vec::new();
        let mut cur = one_e();
        let mut u: u32 = 0;
        while u < self.tau {
            vt.push(cur);
            cur = mul_e(cur, f.theta);
            u += 1;
        }
        self.vp = vt.clone();
        self.vt = vt;
        let st_pow = self.step_f();
        let step = e_pow(f.theta, st_pow);
        self.eq_first = Vec::new();
        self.eq_first.push(0);
        self.row_x = Vec::new();
        self.lo_x = Vec::new();
        let mut mu: usize = 0;
        while mu < self.nm {
            let s = self.shp[mu];
            if s.j != 1 || s.rd != 0 || s.r_rows != s.m_s || s.rr != s.m_s || s.m_s != (self.mats[mu].m + 2) / 3 {
                return false;
            }
            let prev = self.eq_first[mu];
            self.eq_first.push(prev + (st_pow << ceil_log2(s.m_s)));
            let mut rx: Vec<GoldilocksE> = Vec::new();
            let mut rcur = one_e();
            let mut i: u64 = 0;
            while i < s.m_s {
                rx.push(rcur);
                rcur = mul_e(rcur, step);
                i += 1;
            }
            self.row_x.push(rx);
            let mut lx: Vec<GoldilocksE> = Vec::new();
            lx.push(one_e());
            self.lo_x.push(lx);
            mu += 1;
        }
        true
    }

    fn lead_f(&self, f: &HFork, first: u64) -> Option<GoldilocksE> {
        if f.n_claim >= f.plan_claims {
            return None;
        }
        Some(e_pow(f.theta, ((f.plan_claims - f.n_claim) as u64) + first))
    }

    fn fold_sums_mu(&self, mu: usize) -> (Vec<GoldilocksE>, Vec<GoldilocksE>) {
        let k = self.mats[mu].k as usize;
        let tau = self.tau as usize;
        let mut gx: Vec<GoldilocksE> = Vec::new();
        let mut gv: Vec<GoldilocksE> = Vec::new();
        let mut c: usize = 0;
        while c < k {
            let base = ((self.cf_first[mu] as usize) + c) * tau;
            let mut sx = zero_e();
            let mut sv = zero_e();
            let mut u: usize = 0;
            while u < tau {
                let cf = self.cf_f[base + u];
                if cf > 0 {
                    sx = add_e(sx, self.vp[u]);
                    sv = add_e(sv, self.vt[u]);
                } else if cf < 0 {
                    sx = sub_e(sx, self.vp[u]);
                    sv = sub_e(sv, self.vt[u]);
                }
                u += 1;
            }
            gx.push(sx);
            gv.push(sv);
            c += 1;
        }
        (gx, gv)
    }

    pub fn lin_join_9(&mut self, f: &mut HFork) -> bool {
        let mut a = AffForm::zero();
        let mut runs: Vec<Run2> = Vec::new();
        let mut read: Vec<u64> = Vec::new();
        let mut yi: usize = 0;
        while yi < self.f9.shape.nt {
            read.push(0);
            yi += 1;
        }
        let mut ok_flag = true;
        let mut q: usize = 0;
        while q < 2 && ok_flag {
            a.c = add_e(
                a.c,
                mul_e(self.f9.e_call[q], sub_e(self.f9.alpha, scale_e(q as u64, self.f9.theta))),
            );
            let cz = if q == 0 { &self.z1 } else { &self.z2 };
            let zk = &self.f9.call_zk[q];
            let mut pi: usize = 0;
            while pi < cz.pc.len() && ok_flag {
                let p = cz.pc[pi];
                let z_off = (cz.spec.n - p.b) as usize;
                let ec = eq_tab_msb(&zk[z_off + (p.a as usize)..z_off + (p.b as usize)]);
                match eq_one_msb(&zk[0..z_off], p.off >> p.b) {
                    Some(eq_hi) => {
                        runs.push(Run2 {
                            tree: p.tree as u32,
                            row: p.row as u32,
                            first: p.c0,
                            coef: neg_e(mul_e(self.f9.e_call[q], eq_hi)),
                            w: ec,
                            w0: 0,
                            n: p.c_p,
                        });
                        let mut rr: u64 = 0;
                        while rr < p.r_p && ok_flag {
                            let mut first = p.off + rr * p.cp_pow;
                            let mut left = p.c_p;
                            while left > 0 && ok_flag {
                                let b = first >> self.f9.shape.d_t;
                                if (b >> self.f9.shape.iota[q]) != 0 {
                                    ok_flag = false;
                                } else {
                                    let rem_in_b = ((b + 1) << self.f9.shape.d_t) - first;
                                    let take = if left < rem_in_b { left } else { rem_in_b };
                                    read[(self.f9.shape.first[q] as usize) + (b as usize)] += take;
                                    first += take;
                                    left -= take;
                                }
                            }
                            rr += 1;
                        }
                    }
                    None => ok_flag = false,
                }
                pi += 1;
            }
            q += 1;
        }
        if !ok_flag {
            return false;
        }
        let ey = eq_tab_msb(&self.f9.zy);
        let pad0 = self.f9.pad_key(0);
        let diff0 = sub_e(self.f9.alpha, pad0);
        let mut y = self.f9.shape.nt as usize;
        let y_end = 1usize << (self.f9.shape.r_k as usize);
        while y < y_end {
            a.c = add_e(a.c, mul_e(ey[y], diff0));
            y += 1;
        }
        let mut laid: Vec<u64> = Vec::new();
        let d_pow = 1u64 << self.f9.shape.d_t;
        let mut ly: usize = 0;
        while ly < (self.f9.shape.nt as usize) && ok_flag {
            if read[ly] > d_pow {
                ok_flag = false;
            } else {
                laid.push(d_pow - read[ly]);
            }
            ly += 1;
        }
        if !ok_flag || !forest_padding_laid(&self.f9, &laid) {
            return false;
        }
        let diff_aff = aff_minus(a, &self.f9.c_end);
        if !t2_lin(f, &diff_aff, &runs) {
            return false;
        }
        self.f9.join_added = true;
        true
    }

    pub fn lin_bits_9(&mut self, f: &mut HFork) -> bool {
        let kb = self.bz_columns();
        let kt_ck = (self.f9.shape.k_t + self.f9.shape.c_k) as usize;
        let w0 = eq_tab_msb(&self.f9.zb0[5..5 + kt_ck]);
        let w1 = eq_tab_msb(&self.f9.zb1[5..5 + kt_ck]);
        let bit_factor = mul_e(self.f9.leaves.eps, self.f9.leaves_a);
        let r0_aff = match psc_row(f, &mut self.f9.leaves, one_e(), &AffForm::zero()) {
            Some(a) => a,
            None => return false,
        };
        let run0 = [Run2 {
            tree: self.ix.bz as u32,
            row: 0,
            first: 0,
            coef: bit_factor,
            w: w0,
            w0: 0,
            n: kb,
        }];
        if !t2_lin(f, &r0_aff, &run0) {
            return false;
        }
        let run1 = [Run2 {
            tree: self.ix.bz as u32,
            row: 1,
            first: 0,
            coef: neg_e(one_e()),
            w: w1,
            w0: 0,
            n: kb,
        }];
        if !t2_lin(f, &AffForm::slot(self.f9.s_bit), &run1) {
            return false;
        }
        let mut w2: Vec<GoldilocksE> = Vec::new();
        let mut u: u64 = 0;
        while u < kb {
            w2.push(e_u64(1u64 << (u & 31)));
            u += 1;
        }
        let c2 = AffForm::constant(neg_e(e_u64((1u64 << self.f9.shape.v()) - self.f9.padding_total())));
        let run2 = [Run2 {
            tree: self.ix.bz as u32,
            row: 2,
            first: 0,
            coef: one_e(),
            w: w2,
            w0: 0,
            n: kb,
        }];
        if !t2_lin(f, &c2, &run2) {
            return false;
        }
        self.f9.planes_added = true;
        true
    }

    fn objects_one_tie(&self, f: &mut HFork, m_i: usize, sx: GoldilocksE) -> bool {
        let s = self.shp[m_i];
        let wl = match tie_left(&s, &self.row_x[m_i], &self.lo_x[m_i]) {
            Some(v) => v,
            None => return false,
        };
        let wr = match tie_right(&s, &self.lo_x[m_i], &self.gam_x[m_i]) {
            Some(v) => v,
            None => return false,
        };
        let mut sw = zero_e();
        let mut wi: usize = 0;
        while wi < wl.len() {
            sw = add_e(sw, wl[wi]);
            wi += 1;
        }
        let lead = match self.lead_f(f, self.eq_first[m_i]) {
            Some(v) => v,
            None => return false,
        };
        let c0 = match self.zz_col(m_i, 0, 0) {
            Some(v) => v,
            None => return false,
        };
        let c1 = match self.zz_col(m_i, 1, 0) {
            Some(v) => v,
            None => return false,
        };
        let m1 = neg_e(one_e());
        let tie_aff = AffForm::constant(neg_e(mul_e(lead, scale_e(1u64 << LBZ, mul_e(sx, sw)))));
        let runs = [
            Run2 {
                tree: self.ix.zz as u32,
                row: self.zz_row_ties(),
                first: c0,
                coef: lead,
                w: wl.clone(),
                w0: 0,
                n: s.m,
            },
            Run2 {
                tree: self.ix.zz as u32,
                row: self.zz_row_ties(),
                first: c1,
                coef: scale_e(1u64 << T2D0, lead),
                w: wl,
                w0: 0,
                n: s.m,
            },
            Run2 {
                tree: self.gt_tree[m_i] as u32,
                row: 0,
                first: 0,
                coef: mul_e(m1, lead),
                w: wr,
                w0: 0,
                n: s.j * s.k,
            },
        ];
        t2_lin(f, &tie_aff, &runs)
    }

    pub fn objects(&mut self, f: &mut HFork, funs: &[HFun]) -> bool {
        if !self.f9.ran {
            return false;
        }
        let mut slots_ok = true;
        let mut j = self.slot_a;
        while j < self.slot_b && slots_ok {
            if !f.ls[j as usize].is_zero() {
                slots_ok = false;
            }
            j += 1;
        }
        if !slots_ok {
            return false;
        }
        if !forest_objects(f, &mut self.f9)
            || !self.lin_join_9(f)
            || !self.lin_bits_9(f)
            || !self.f9.is_settled()
        {
            return false;
        }
        let mut funs_ok = true;
        let mut fchk: usize = 0;
        while fchk < funs.len() && funs_ok {
            let fn_item = &funs[fchk];
            if fn_item.m_idx < 0
                || (fn_item.m_idx as usize) >= self.nm
                || (fn_item.tree != 0 && fn_item.tree != 2)
            {
                funs_ok = false;
            }
            fchk += 1;
        }
        if !funs_ok {
            return false;
        }
        if !self.powers_f(f) {
            return false;
        }
        self.gam_x = Vec::new();
        self.gam_v = Vec::new();
        let mut mu: usize = 0;
        while mu < self.nm {
            let (gx, gv) = self.fold_sums_mu(mu);
            self.gam_x.push(gx);
            self.gam_v.push(gv);
            mu += 1;
        }
        let mut sx = zero_e();
        let mut sv = zero_e();
        let mut ui: usize = 0;
        while ui < self.vp.len() {
            sx = add_e(sx, self.vp[ui]);
            sv = add_e(sv, self.vt[ui]);
            ui += 1;
        }
        let mut ok_ties = true;
        let mut m_i: usize = 0;
        while m_i < self.nm && ok_ties {
            if !self.objects_one_tie(f, m_i, sx) {
                ok_ties = false;
            }
            m_i += 1;
        }
        if !ok_ties {
            return false;
        }
        // Reads
        let mut rd_u0: Vec<u8> = Vec::new();
        let mut i0: u64 = 0;
        while i0 < self.tab_len[0] {
            rd_u0.push(0);
            i0 += 1;
        }
        let mut rd_u2: Vec<u8> = Vec::new();
        let mut i2: u64 = 0;
        while i2 < self.tab_len[1] {
            rd_u2.push(0);
            i2 += 1;
        }
        self.n_x4_laid = 0;
        let mut ok_reads = true;
        let mut r_mu: usize = 0;
        while r_mu < self.nm && ok_reads {
            let mut u_pass: usize = 0;
            while u_pass < 2 && ok_reads {
                let un: u32 = if u_pass == 0 { 0 } else { 2 };
                let mut fi: usize = 0;
                while fi < funs.len() && ok_reads {
                    let fun = &funs[fi];
                    if fun.m_idx == (r_mu as i32) && fun.tree == un {
                        if !self.objects_one_fun(f, r_mu, un, fun, sv, &mut rd_u0, &mut rd_u2) {
                            ok_reads = false;
                        }
                    }
                    fi += 1;
                }
                u_pass += 1;
            }
            r_mu += 1;
        }
        if !ok_reads {
            return false;
        }
        let mut all_read = true;
        let mut c0: usize = 0;
        while c0 < rd_u0.len() && all_read {
            if rd_u0[c0] == 0 {
                all_read = false;
            }
            c0 += 1;
        }
        let mut c2: usize = 0;
        while c2 < rd_u2.len() && all_read {
            if rd_u2[c2] == 0 {
                all_read = false;
            }
            c2 += 1;
        }
        all_read
    }

    fn objects_one_sg(
        &mut self,
        f: &mut HFork,
        mu: usize,
        u_tree: u32,
        t0: u64,
        fun: &HFun,
        sg: u64,
        sphi: GoldilocksE,
        sv: GoldilocksE,
        rd_u: &mut [u8],
    ) -> bool {
        let lead = match self.lead_f(f, self.eq_first[self.nm] + (self.n_x4_laid as u64) * self.step_f()) {
            Some(v) => v,
            None => return false,
        };
        let mat_k = self.mats[mu].k;
        let mut aff = AffForm::constant(neg_e(mul_e(lead, scale_e(1u64 << LBZ, mul_e(sphi, sv)))));
        let mut ok_flag = true;
        let mut c: u64 = 0;
        while c < mat_k && ok_flag {
            let at_opt = self.tab_at(fun, c, sg);
            let gc_c = self.gam_v[mu][c as usize];
            match at_opt {
                Some(at) => {
                    if at < t0 || gc_c.is_zero() {
                        ok_flag = false;
                    } else {
                        let idx = (at - t0) as usize;
                        if idx >= rd_u.len() || rd_u[idx] != 0 {
                            ok_flag = false;
                        } else {
                            rd_u[idx] = 1;
                            match u_ent(f, u_tree, at) {
                                Some(ue) => aff.add_scaled(&ue, neg_e(mul_e(lead, gc_c))),
                                None => ok_flag = false,
                            }
                        }
                    }
                }
                None => ok_flag = false,
            }
            c += 1;
        }
        if !ok_flag {
            return false;
        }
        let col0 = match self.zz_col(mu, 0, sg * fun.l_len) {
            Some(v) => v,
            None => return false,
        };
        let col1 = match self.zz_col(mu, 1, sg * fun.l_len) {
            Some(v) => v,
            None => return false,
        };
        let runs = [
            Run2 {
                tree: self.ix.zz as u32,
                row: self.zz_row_reads(),
                first: col0,
                coef: lead,
                w: fun.phi.clone(),
                w0: 0,
                n: fun.l_len,
            },
            Run2 {
                tree: self.ix.zz as u32,
                row: self.zz_row_reads(),
                first: col1,
                coef: scale_e(1u64 << T2D0, lead),
                w: fun.phi.clone(),
                w0: 0,
                n: fun.l_len,
            },
        ];
        if !t2_lin(f, &aff, &runs) {
            return false;
        }
        self.n_x4_laid += 1;
        true
    }

    fn objects_one_fun(
        &mut self,
        f: &mut HFork,
        mu: usize,
        un: u32,
        fun: &HFun,
        sv: GoldilocksE,
        rd_u0: &mut [u8],
        rd_u2: &mut [u8],
    ) -> bool {
        let u_tree = self.ix.u[un as usize];
        let mat = self.mats[mu];
        if u_tree < 0 || fun.l_len == 0 || (mat.m % fun.l_len) != 0 || fun.phi.len() != (fun.l_len as usize) {
            return false;
        }
        let nsg = mat.m / fun.l_len;
        let t0 = self.tab_first[(un / 2) as usize];
        let mut sphi = zero_e();
        let mut pi: usize = 0;
        while pi < fun.phi.len() {
            sphi = add_e(sphi, fun.phi[pi]);
            pi += 1;
        }
        let mut sg: u64 = 0;
        let mut ok_flag = true;
        if un == 0 {
            while sg < nsg && ok_flag {
                if !self.objects_one_sg(f, mu, u_tree as u32, t0, fun, sg, sphi, sv, rd_u0) {
                    ok_flag = false;
                }
                sg += 1;
            }
        } else {
            while sg < nsg && ok_flag {
                if !self.objects_one_sg(f, mu, u_tree as u32, t0, fun, sg, sphi, sv, rd_u2) {
                    ok_flag = false;
                }
                sg += 1;
            }
        }
        ok_flag
    }

    pub fn coefficients(&self, f: &mut HFork) -> bool {
        if !self.f9.is_settled() || self.row_x.len() != self.nm || self.gt_tree.len() != self.nm {
            return false;
        }
        let mut n: usize = 0;
        let mut ok_u = true;
        while n < 4 && ok_u {
            let ut = self.ix.u[n];
            if ut >= 0 {
                if (ut as usize) >= f.trees.len() || f.trees[ut as usize].rows.len() == 0 {
                    ok_u = false;
                } else if !f.trees[ut as usize].kind_p {
                    let row = &mut f.trees[ut as usize].rows[0];
                    let mut c1: Vec<GoldilocksE> = Vec::new();
                    c1.push(one_e());
                    row.coef = c1;
                    row.row_form = true;
                    row.row_ones = true;
                    row.row_point = Vec::new();
                    row.row_first = 0;
                }
            }
            n += 1;
        }
        if !ok_u {
            return false;
        }
        let mut q: usize = 0;
        while q < 2 {
            let cz = if q == 0 { &self.z1 } else { &self.z2 };
            let zk = &self.f9.call_zk[q];
            let mut pi: usize = 0;
            while pi < cz.pc.len() {
                let p = cz.pc[pi];
                let z_off = (cz.spec.n - p.b) as usize;
                let zr = &zk[z_off..z_off + (p.a as usize)];
                let e = eq_tab_msb(zr);
                let r_total = f.trees[p.tree as usize].r_rows as usize;
                let mut w: Vec<GoldilocksE> = Vec::new();
                let mut i: usize = 0;
                while i < r_total {
                    w.push(zero_e());
                    i += 1;
                }
                let mut r: u64 = 0;
                while r < p.r_p {
                    w[(p.r0 + r) as usize] = e[r as usize];
                    r += 1;
                }
                let row = &mut f.trees[p.tree as usize].rows[p.row as usize];
                row.coef = w;
                row.row_form = true;
                row.row_ones = false;
                row.row_point = zr.to_vec();
                row.row_first = p.r0;
                pi += 1;
            }
            q += 1;
        }
        let r_reads = self.zz_row_reads() as usize;
        let r_ties = self.zz_row_ties() as usize;
        let zz_t = self.ix.zz as usize;
        f.trees[zz_t].rows[r_reads].coef = self.vt.clone();
        f.trees[zz_t].rows[r_ties].coef = self.vp.clone();
        set_row_powers(&mut f.trees[zz_t].rows[r_reads], f.theta, self.tau as u64);
        set_row_powers(&mut f.trees[zz_t].rows[r_ties], f.theta, self.tau as u64);

        let bz_t = self.ix.bz as usize;
        let bz0 = &self.f9.zb0[0..5];
        f.trees[bz_t].rows[0].coef = eq_tab_msb(bz0);
        f.trees[bz_t].rows[0].row_form = true;
        f.trees[bz_t].rows[0].row_ones = false;
        f.trees[bz_t].rows[0].row_point = bz0.to_vec();
        f.trees[bz_t].rows[0].row_first = 0;

        let bz1 = &self.f9.zb1[0..5];
        f.trees[bz_t].rows[1].coef = eq_tab_msb(bz1);
        f.trees[bz_t].rows[1].row_form = true;
        f.trees[bz_t].rows[1].row_ones = false;
        f.trees[bz_t].rows[1].row_point = bz1.to_vec();
        f.trees[bz_t].rows[1].row_first = 0;

        let mut ones32: Vec<GoldilocksE> = Vec::new();
        let mut bi: usize = 0;
        while bi < 32 {
            ones32.push(one_e());
            bi += 1;
        }
        f.trees[bz_t].rows[2].coef = ones32;
        f.trees[bz_t].rows[2].row_form = true;
        f.trees[bz_t].rows[2].row_ones = true;
        f.trees[bz_t].rows[2].row_point = Vec::new();
        f.trees[bz_t].rows[2].row_first = 0;

        let step = e_pow(f.theta, self.step_f());
        let mut mu: usize = 0;
        let mut ok_gt = true;
        while mu < self.nm && ok_gt {
            let gt_i = self.gt_tree[mu];
            if gt_i < 0 || (gt_i as usize) >= f.trees.len() || f.trees[gt_i as usize].rows.len() == 0 {
                ok_gt = false;
            } else {
                let mut ri: usize = 0;
                while ri < self.row_x[mu].len() && ok_gt {
                    if self.row_x[mu][ri].is_zero() {
                        ok_gt = false;
                    }
                    ri += 1;
                }
                if ok_gt {
                    let gt = gt_i as usize;
                    f.trees[gt].rows[0].coef = self.row_x[mu].clone();
                    set_row_powers(&mut f.trees[gt].rows[0], step, self.shp[mu].m_s);
                }
            }
            mu += 1;
        }
        ok_gt
    }

    pub fn owner_is(&mut self, owner: i32) {
        let mut ox: usize = 0;
        while ox < self.pl_own.len() {
            self.pl_own[ox].owner = owner;
            self.pl_own[ox].root_index = (self.pk_mat.len() + ox) as i32;
            ox += 1;
        }
    }

    pub fn border_means(&mut self, fx: usize, owner: i32, root_index: i32) -> bool {
        if fx >= self.pl_for.len() || self.pl_for[fx].owner >= 0 {
            return false;
        }
        self.pl_for[fx].owner = owner;
        self.pl_for[fx].root_index = root_index;
        true
    }

    pub fn own_entry_by_name(&self, name: &[u8]) -> Option<PlaceF> {
        let target = ArrayName::from_bytes(name);
        let mut found: Option<usize> = None;
        let mut ox: usize = 0;
        while ox < self.px_mat.len() && found.is_none() {
            let mu = self.px_mat[ox];
            if self.mats[mu].name.eq_name(&target) {
                found = Some(ox);
            }
            ox += 1;
        }
        match found {
            Some(ox) => {
                if self.pl_own[ox].is_whole() {
                    Some(self.pl_own[ox])
                } else {
                    None
                }
            }
            None => None,
        }
    }
}

fn set_row_powers(row: &mut HRow, mut base: GoldilocksE, rows: u64) {
    let bits = ceil_log2(rows);
    let mut lo: Vec<GoldilocksE> = Vec::new();
    let mut hi: Vec<GoldilocksE> = Vec::new();
    let mut t: u32 = 0;
    while t < bits {
        lo.push(one_e());
        hi.push(base);
        base = mul_e(base, base);
        t += 1;
    }
    row.row_form = true;
    row.row_ones = false;
    row.row_point = Vec::new();
    row.row_first = 0;
    row.row_lo = lo;
    row.row_hi = hi;
}
