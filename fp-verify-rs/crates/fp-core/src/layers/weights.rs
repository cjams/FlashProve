//! Committed weight matrix layout (`WsShape`, `WsGrp`, `WsUnit`, `WsLay`), `WfShape` derivation,
//! and weight-claim evaluation/pending-row helpers (`ws_eps_t`, `ws_row_part`, `ws_gamma_add`,
//! `ws_pending_row`).
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/vf_weights_layout.h`
//! - `FlashProve/verifier/src/vf_weights_pending_claim.h`
//! - `FlashProve/blocks/frame/wf_units.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::{wf_shape_of_units, LinShape, WfShape, WfUnit};
use crate::field::{
    add_e, ceil_log2, mul_e, one_e, scale_e, sub_e, zero_e, GoldilocksE,
};
use crate::iop::psc::{MaskSlot, MaskTerm};
use crate::iop::table_verify::{weights_on_rows_scaled, TensorRow};
use crate::iop::tensor::Tensor;
use crate::params::ModelPolicy;

pub const WS_ROWS_MOST_LOG2: u32 = 22;
pub const WS_SECOND_DIGIT: u64 = 256;

/// MSB-first multilinear equality table (`eqTab` in `vf_common.h`):
/// `z[0]` selects the most significant bit `len - 1` of index `c`.
pub fn eq_tab_msb(z: &[GoldilocksE]) -> Vec<GoldilocksE> {
    let mut t: Vec<GoldilocksE> = Vec::new();
    t.push(one_e());
    let mut v: usize = 0;
    while v < z.len() {
        let zv = z[v];
        let mut next: Vec<GoldilocksE> = Vec::new();
        let mut c: usize = 0;
        while c < t.len() {
            let hi = mul_e(t[c], zv);
            let lo = sub_e(t[c], hi);
            next.push(lo);
            next.push(hi);
            c += 1;
        }
        t = next;
        v += 1;
    }
    t
}

/// Single entry `c` of `eq_tab_msb(z)` (`eqOne` in `vf_common.h`).
pub fn eq_one_msb(z: &[GoldilocksE], c: u64) -> Option<GoldilocksE> {
    let len = z.len();
    if len > 63 || (len < 64 && (c >> len) != 0) {
        return None;
    }
    let mut t = one_e();
    let mut v: usize = 0;
    while v < len {
        let hi = mul_e(t, z[v]);
        let bit = (c >> (len - 1 - v)) & 1;
        t = if bit != 0 { hi } else { sub_e(t, hi) };
        v += 1;
    }
    Some(t)
}

#[inline(always)]
pub fn ws_eq1(p: GoldilocksE, x: GoldilocksE) -> GoldilocksE {
    add_e(mul_e(p, x), mul_e(sub_e(one_e(), p), sub_e(one_e(), x)))
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsShape {
    pub d_round: u64, // D (2048 or 32)
    pub n_layers: u64, // L
    pub d_model: u64, // d
    pub dh: u64,
    pub dkv: u64,
    pub dq: u64,
    pub f_dense: u64, // f
    pub fe: u64,
    pub ne: u64,
    pub vocab: u64, // V
    pub eh: u32,
    pub is_moe: u32, // MOE
    pub moe: Vec<u8>,
}

impl WsShape {
    pub fn from_model_policy(mp: &ModelPolicy) -> Self {
        let dh = mp.dh as u64;
        let dkv = crate::numbers::sat_mul_u64(mp.num_kv_heads as u64, dh);
        let dq = crate::numbers::sat_mul_u64(mp.num_heads as u64, dh);
        let mut s = WsShape {
            d_round: mp.fixed_words[29] as u64,
            n_layers: mp.num_layers as u64,
            d_model: mp.d as u64,
            dh,
            dkv,
            dq,
            f_dense: mp.f as u64,
            fe: mp.fe as u64,
            ne: mp.num_experts as u64,
            vocab: mp.vocab as u64,
            eh: 1,
            is_moe: 0,
            moe: Vec::new(),
        };
        s.set_moe(mp.num_experts > 0);
        s
    }

    pub fn set_moe(&mut self, enable: bool) {
        self.is_moe = if enable { 1 } else { 0 };
        self.moe = Vec::new();
        if self.n_layers <= 4096 {
            let mut l: u64 = 0;
            while l < self.n_layers {
                let flag: u8 = if enable && ((l & 1) != 0) { 1 } else { 0 };
                self.moe.push(flag);
                l += 1;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum WsGrpClass {
    E,
    A,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsGrp {
    pub r_len: u64,
    pub odd: u64,
    pub left: u64,
    pub cls: WsGrpClass,
    pub high: bool,
    pub z: u32,
    pub t: u32,
    pub cb0: u32,
}

impl WsGrp {
    pub fn class_e(r_len: u64, high: bool) -> Option<Self> {
        if r_len == 0 {
            return None;
        }
        let mut odd = r_len;
        let mut z: u32 = 0;
        while (odd & 1) == 0 {
            odd >>= 1;
            z += 1;
        }
        Some(WsGrp {
            r_len,
            odd,
            left: 0,
            cls: WsGrpClass::E,
            high,
            z,
            t: 0,
            cb0: 0,
        })
    }

    pub fn class_a(r_len: u64) -> Self {
        WsGrp {
            r_len,
            odd: 0,
            left: 0,
            cls: WsGrpClass::A,
            high: false,
            z: 0,
            t: 0,
            cb0: 0,
        }
    }

    pub fn taken_bit(&self, b: u32) -> bool {
        if self.high {
            b >= self.z - self.t
        } else {
            b < self.t
        }
    }

    pub fn taken_at(&self, i: u32) -> u32 {
        if self.high {
            self.z - self.t + i
        } else {
            i
        }
    }

    pub fn a_taken(&self) -> bool {
        self.cls == WsGrpClass::A && self.t > 0
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsUnit {
    pub kind_x: u32, // 0..13
    pub layer: u32,
    pub nlw: u32,
    pub ncb: u32,
    pub groups: Vec<WsGrp>,
    pub rows: u64,
    pub off: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsLay {
    pub lk: u32,
    pub m0: u64,
    pub units: Vec<WsUnit>,
}

impl WsLay {
    fn add_unit(&mut self, kind_x: u32, layer: u32, nlw: u32, mut groups: Vec<WsGrp>) -> bool {
        let mut left = self.lk;
        let mut cb: u32 = 0;
        let mut rows: u128 = nlw as u128;
        let max_rows: u128 = 1u128 << WS_ROWS_MOST_LOG2;
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < groups.len() && ok_flag {
            let t: u32 = match groups[i].cls {
                WsGrpClass::E => {
                    if groups[i].z < left {
                        groups[i].z
                    } else {
                        left
                    }
                }
                WsGrpClass::A => {
                    let c = ceil_log2(groups[i].r_len);
                    if c <= left { c } else { 0 }
                }
            };
            groups[i].t = t;
            groups[i].cb0 = cb;
            left -= t;
            cb += t;
            let g_left = match groups[i].cls {
                WsGrpClass::E => groups[i].r_len >> t,
                WsGrpClass::A => {
                    if t > 0 { 1 } else { groups[i].r_len }
                }
            };
            groups[i].left = g_left;
            rows *= g_left as u128;
            if rows > max_rows {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return false;
        }
        let rows_u64 = rows as u64;
        let off = self.m0;
        let next_m0 = self.m0.saturating_add(rows_u64);
        if next_m0 > (1u64 << WS_ROWS_MOST_LOG2) {
            return false;
        }
        self.m0 = next_m0;
        self.units.push(WsUnit {
            kind_x,
            layer,
            nlw,
            ncb: cb,
            groups,
            rows: rows_u64,
            off,
        });
        true
    }

    fn validate_shape(s: &WsShape, lk_w: u32) -> bool {
        if lk_w < 1 || lk_w > 20 {
            return false;
        }
        if s.d_round != 2048 && s.d_round != 32 {
            return false;
        }
        if s.n_layers == 0 || s.n_layers > 4096 || (s.moe.len() as u64) != s.n_layers || s.is_moe > 1 {
            return false;
        }
        let cap: u64 = 1u64 << 24;
        if s.d_model == 0 || s.d_model > cap || s.dh == 0 || s.dh > cap || s.dkv == 0 || s.dkv > cap
            || s.dq == 0 || s.dq > cap || s.f_dense == 0 || s.f_dense > cap
        {
            return false;
        }
        let mut any_moe = false;
        let mut ok_flag = true;
        let mut l: usize = 0;
        while l < s.moe.len() && ok_flag {
            let expected = (s.is_moe != 0) && ((l & 1) != 0);
            if (s.moe[l] != 0) != expected {
                ok_flag = false;
            }
            if s.moe[l] != 0 {
                any_moe = true;
            }
            l += 1;
        }
        if !ok_flag {
            return false;
        }
        if any_moe && (s.fe == 0 || s.fe > cap || s.ne == 0 || s.ne > cap) {
            return false;
        }
        if s.eh > 1 || (s.eh != 0 && (s.vocab == 0 || s.vocab > cap)) {
            return false;
        }
        true
    }

    fn add_dense_layer(&mut self, s: &WsShape, l: u32) -> bool {
        let mut g3: Vec<WsGrp> = Vec::new();
        g3.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g3.push(try_opt_bool!(WsGrp::class_e(s.f_dense, true)));
        if !self.add_unit(3, l, 2, g3) {
            return false;
        }
        let mut g4: Vec<WsGrp> = Vec::new();
        g4.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g4.push(try_opt_bool!(WsGrp::class_e(s.f_dense, true)));
        if !self.add_unit(4, l, 2, g4) {
            return false;
        }
        let mut g9: Vec<WsGrp> = Vec::new();
        g9.push(try_opt_bool!(WsGrp::class_e(s.f_dense, false)));
        g9.push(try_opt_bool!(WsGrp::class_e(s.d_model, true)));
        self.add_unit(9, l, 2, g9)
    }

    fn add_moe_layer(&mut self, s: &WsShape, l: u32) -> bool {
        let mut g5: Vec<WsGrp> = Vec::new();
        g5.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g5.push(try_opt_bool!(WsGrp::class_e(s.fe, true)));
        if !self.add_unit(5, l, 2, g5) {
            return false;
        }
        let mut g6: Vec<WsGrp> = Vec::new();
        g6.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g6.push(try_opt_bool!(WsGrp::class_e(s.fe, true)));
        if !self.add_unit(6, l, 2, g6) {
            return false;
        }
        let mut g7: Vec<WsGrp> = Vec::new();
        g7.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g7.push(try_opt_bool!(WsGrp::class_e(s.ne, false)));
        g7.push(try_opt_bool!(WsGrp::class_e(s.fe, true)));
        if !self.add_unit(7, l, 2, g7) {
            return false;
        }
        let mut g8: Vec<WsGrp> = Vec::new();
        g8.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g8.push(try_opt_bool!(WsGrp::class_e(s.ne, false)));
        g8.push(try_opt_bool!(WsGrp::class_e(s.fe, true)));
        if !self.add_unit(8, l, 2, g8) {
            return false;
        }
        let mut g9: Vec<WsGrp> = Vec::new();
        g9.push(try_opt_bool!(WsGrp::class_e(s.fe, false)));
        g9.push(try_opt_bool!(WsGrp::class_e(s.d_model, true)));
        if !self.add_unit(9, l, 2, g9) {
            return false;
        }
        let mut g10: Vec<WsGrp> = Vec::new();
        g10.push(try_opt_bool!(WsGrp::class_e(s.fe, false)));
        g10.push(try_opt_bool!(WsGrp::class_e(s.ne, false)));
        g10.push(try_opt_bool!(WsGrp::class_e(s.d_model, true)));
        if !self.add_unit(10, l, 2, g10) {
            return false;
        }
        let mut g11: Vec<WsGrp> = Vec::new();
        g11.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g11.push(try_opt_bool!(WsGrp::class_e(s.ne, true)));
        self.add_unit(11, l, 2, g11)
    }

    fn add_attn_units(&mut self, s: &WsShape, l: u32) -> bool {
        let mut g0: Vec<WsGrp> = Vec::new();
        g0.push(WsGrp::class_a(64));
        g0.push(WsGrp::class_a(s.dh));
        g0.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        if !self.add_unit(0, l, 2, g0) {
            return false;
        }
        let mut g1: Vec<WsGrp> = Vec::new();
        g1.push(try_opt_bool!(WsGrp::class_e(s.d_model, false)));
        g1.push(try_opt_bool!(WsGrp::class_e(s.dkv, true)));
        if !self.add_unit(1, l, 2, g1) {
            return false;
        }
        let mut g2: Vec<WsGrp> = Vec::new();
        g2.push(try_opt_bool!(WsGrp::class_e(s.dq, false)));
        g2.push(try_opt_bool!(WsGrp::class_e(s.d_model, true)));
        self.add_unit(2, l, 2, g2)
    }

    pub fn build(s: &WsShape, lk_w: u32) -> Option<Self> {
        if !Self::validate_shape(s, lk_w) {
            return None;
        }
        let mut lay = WsLay {
            lk: lk_w,
            m0: 0,
            units: Vec::new(),
        };
        let mut ok_flag = true;
        let mut l: u32 = 0;
        while (l as u64) < s.n_layers && ok_flag {
            if !lay.add_attn_units(s, l) {
                ok_flag = false;
            } else if s.moe[l as usize] == 0 {
                if !lay.add_dense_layer(s, l) {
                    ok_flag = false;
                }
            } else if !lay.add_moe_layer(s, l) {
                ok_flag = false;
            }
            l += 1;
        }
        if !ok_flag {
            return None;
        }
        if s.eh != 0 {
            let mut g12: Vec<WsGrp> = Vec::new();
            g12.push(WsGrp::class_a(s.vocab));
            g12.push(try_opt!(WsGrp::class_e(s.d_model, true)));
            if !lay.add_unit(12, s.n_layers as u32, 4, g12) {
                return None;
            }
            let mut g13: Vec<WsGrp> = Vec::new();
            g13.push(WsGrp::class_a(s.vocab));
            g13.push(try_opt!(WsGrp::class_e(s.d_model, false)));
            if !lay.add_unit(13, s.n_layers as u32, 2, g13) {
                return None;
            }
        }
        lay.m0 = ((lay.m0 + s.d_round - 1) / s.d_round) * s.d_round;
        if lay.m0 > (1u64 << WS_ROWS_MOST_LOG2) {
            return None;
        }
        Some(lay)
    }

    /// Find unit index by `(kind_x, layer)`.
    pub fn find_unit(&self, kind_x: u32, layer: u32) -> Option<u32> {
        let mut found = false;
        let mut idx: u32 = 0;
        let mut i: usize = 0;
        while i < self.units.len() && !found {
            if self.units[i].kind_x == kind_x && self.units[i].layer == layer {
                found = true;
                idx = i as u32;
            }
            i += 1;
        }
        if found { Some(idx) } else { None }
    }

    /// Build `WfShape` matching `blk::wf_shape_of_layout(wsLay, block_log)`.
    pub fn to_wf_shape(&self, k_col: u32) -> Option<WfShape> {
        let mut wf_units: Vec<WfUnit> = Vec::new();
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < self.units.len() && ok_flag {
            let u = &self.units[i];
            if u.nlw == 4 && u.kind_x != 12 {
                ok_flag = false;
            } else {
                wf_units.push(WfUnit {
                    first_row: u.off,
                    rows: u.rows,
                    digits: u.nlw,
                });
            }
            i += 1;
        }
        if !ok_flag {
            return None;
        }
        wf_shape_of_units(k_col, self.m0, self.m0, &wf_units)
    }
}

macro_rules! try_opt_bool {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return false,
        }
    };
}
use try_opt_bool;

// ---- Weight claims & pending rows (vf_weights_layout.h & vf_weights_pending_claim.h) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsFac {
    pub hv: Vec<GoldilocksE>,
    pub pt: Vec<GoldilocksE>,
    pub av: Vec<GoldilocksE>,
}

impl WsFac {
    pub fn class_e(hv: Vec<GoldilocksE>, pt: Vec<GoldilocksE>) -> Self {
        WsFac {
            hv,
            pt,
            av: Vec::new(),
        }
    }

    pub fn class_a(av: Vec<GoldilocksE>) -> Self {
        WsFac {
            hv: Vec::new(),
            pt: Vec::new(),
            av,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsClaim {
    pub ui: u32,
    pub f: Vec<WsFac>,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsRowFac {
    pub hv: Vec<GoldilocksE>,
    pub pl: Vec<GoldilocksE>,
    pub av: Vec<GoldilocksE>,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct WsRecClaim {
    pub ui: u32,
    pub ka: GoldilocksE,
    pub f: Vec<WsRowFac>,
}

fn ws_fac_valid(g: WsGrp, x: &WsFac) -> bool {
    let hv_len = x.hv.len() as u64;
    let pt_len = x.pt.len() as u32;
    let av_len = x.av.len() as u64;
    match g.cls {
        WsGrpClass::E => hv_len == g.odd && pt_len == g.z && av_len == 0,
        WsGrpClass::A => av_len == g.r_len && hv_len == 0 && pt_len == 0,
    }
}

pub fn ws_claim_valid(lay: &WsLay, c: &WsClaim) -> bool {
    if (c.ui as usize) >= lay.units.len() {
        return false;
    }
    let n_groups = lay.units[c.ui as usize].groups.len();
    if c.f.len() != n_groups {
        return false;
    }
    let mut ok_flag = true;
    let mut gi: usize = 0;
    while gi < n_groups {
        if ok_flag {
            let g = lay.units[c.ui as usize].groups[gi];
            if !ws_fac_valid(g, &c.f[gi]) {
                ok_flag = false;
            }
        }
        gi += 1;
    }
    ok_flag
}

pub fn ws_eps_t(lay: &WsLay, c: &WsClaim, rm: &[GoldilocksE]) -> GoldilocksE {
    let u = &lay.units[c.ui as usize];
    let lk = lay.lk as usize;
    let mut p = one_e();
    let mut gi: usize = 0;
    while gi < u.groups.len() {
        let g = u.groups[gi];
        let x = &c.f[gi];
        if g.cls == WsGrpClass::E {
            let mut i: u32 = 0;
            while i < g.t {
                let pt_idx = (g.z - 1 - g.taken_at(i)) as usize;
                let rm_idx = lk - 1 - ((g.cb0 + i) as usize);
                p = mul_e(p, ws_eq1(x.pt[pt_idx], rm[rm_idx]));
                i += 1;
            }
        } else if g.a_taken() {
            let mut zz: Vec<GoldilocksE> = Vec::new();
            let mut s: u32 = 0;
            while s < g.t {
                let b = g.cb0 + g.t - 1 - s;
                zz.push(rm[lk - 1 - (b as usize)]);
                s += 1;
            }
            let e = eq_tab_msb(&zz);
            let mut acc = zero_e();
            let mut i: usize = 0;
            while i < (g.r_len as usize) {
                acc = add_e(acc, mul_e(x.av[i], e[i]));
                i += 1;
            }
            p = mul_e(p, acc);
        }
        gi += 1;
    }
    let mut b = u.ncb as usize;
    while b < lk {
        p = mul_e(p, sub_e(one_e(), rm[lk - 1 - b]));
        b += 1;
    }
    p
}

fn ws_row_fac_for_group(g: WsGrp, fac: &WsFac) -> WsRowFac {
    if g.cls == WsGrpClass::E {
        let hv = fac.hv.clone();
        let mut pl: Vec<GoldilocksE> = Vec::new();
        let mut b = g.z;
        while b > 0 {
            b -= 1;
            if !g.taken_bit(b) {
                pl.push(fac.pt[(g.z - 1 - b) as usize]);
            }
        }
        WsRowFac {
            hv,
            pl,
            av: Vec::new(),
        }
    } else if !g.a_taken() {
        WsRowFac {
            hv: Vec::new(),
            pl: Vec::new(),
            av: fac.av.clone(),
        }
    } else {
        WsRowFac {
            hv: Vec::new(),
            pl: Vec::new(),
            av: Vec::new(),
        }
    }
}

pub fn ws_row_part(lay: &WsLay, c: &WsClaim, ka: GoldilocksE) -> WsRecClaim {
    let n_groups = lay.units[c.ui as usize].groups.len();
    let mut rf: Vec<WsRowFac> = Vec::new();
    let mut gi: usize = 0;
    while gi < n_groups {
        let g = lay.units[c.ui as usize].groups[gi];
        rf.push(ws_row_fac_for_group(g, &c.f[gi]));
        gi += 1;
    }
    WsRecClaim {
        ui: c.ui,
        ka,
        f: rf,
    }
}

pub fn ws_gamma_add(gam: &mut [GoldilocksE], lay: &WsLay, c: &WsRecClaim, wgt: GoldilocksE) -> bool {
    let u = &lay.units[c.ui as usize];
    let mut v: Vec<GoldilocksE> = Vec::new();
    let mut s = mul_e(wgt, c.ka);
    let mut l: u32 = 0;
    while l < u.nlw {
        v.push(s);
        s = scale_e(WS_SECOND_DIGIT, s);
        l += 1;
    }
    let mut gi = u.groups.len();
    while gi > 0 {
        gi -= 1;
        let g = u.groups[gi];
        let x = &c.f[gi];
        let mut rf: Vec<GoldilocksE> = Vec::new();
        if g.cls == WsGrpClass::E {
            let zl = g.z - g.t;
            let e = eq_tab_msb(&x.pl);
            let e_len = 1usize << zl;
            let mut hi: usize = 0;
            while hi < (g.odd as usize) {
                let mut lo: usize = 0;
                while lo < e_len {
                    rf.push(mul_e(x.hv[hi], e[lo]));
                    lo += 1;
                }
                hi += 1;
            }
        } else if g.a_taken() {
            rf.push(one_e());
        } else {
            let mut i: usize = 0;
            while i < (g.r_len as usize) {
                rf.push(x.av[i]);
                i += 1;
            }
        }
        let mut next: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < v.len() {
            let mut q: usize = 0;
            while q < rf.len() {
                next.push(mul_e(v[i], rf[q]));
                q += 1;
            }
            i += 1;
        }
        v = next;
    }
    if (v.len() as u64) != u.rows || u.off + u.rows > (gam.len() as u64) {
        return false;
    }
    let mut y: usize = 0;
    while y < v.len() {
        let idx = (u.off as usize) + y;
        gam[idx] = add_e(gam[idx], v[y]);
        y += 1;
    }
    true
}

/// Build a `TensorRow` pending claim on `W` from a sub-proof's merged weight claims
/// (`wsPending` in `vf_weights_pending_claim.h` + `member_pending_row`).
pub fn ws_pending_tensor_row(
    lay: &WsLay,
    rec: &[WsRecClaim],
    rm: &[GoldilocksE],
    beta: GoldilocksE,
    fvp: GoldilocksE,
    expected_claims: usize,
    lin_shape: &LinShape,
    mask_slot: MaskSlot,
) -> Option<TensorRow> {
    let row_bits = lin_shape.k_row();
    if lay.m0 != lin_shape.matrix_rows
        || rec.len() == 0
        || rec.len() != expected_claims
        || rm.len() != (lay.lk as usize)
    {
        return None;
    }
    let mut first: u64 = u64::MAX;
    let mut last: u64 = 0;
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < rec.len() && ok_flag {
        if (rec[i].ui as usize) >= lay.units.len() {
            ok_flag = false;
        } else {
            let u = &lay.units[rec[i].ui as usize];
            if u.off < first {
                first = u.off;
            }
            if u.off + u.rows > last {
                last = u.off + u.rows;
            }
        }
        i += 1;
    }
    if !ok_flag || first >= last || last > lay.m0 || row_bits > 62 || lay.m0 > (1u64 << row_bits) {
        return None;
    }
    let mut gam: Vec<GoldilocksE> = Vec::new();
    let mut zi: u64 = 0;
    while zi < last {
        gam.push(zero_e());
        zi += 1;
    }
    let mut ci: usize = 0;
    while ci < rec.len() && ok_flag {
        if !ws_gamma_add(&mut gam, lay, &rec[ci], one_e()) {
            ok_flag = false;
        }
        ci += 1;
    }
    if !ok_flag {
        return None;
    }
    let mut g_out: Vec<Tensor> = Vec::new();
    if !weights_on_rows_scaled(
        row_bits,
        first,
        &gam,
        first as usize,
        last - first,
        one_e(),
        &mut g_out,
    ) {
        return None;
    }
    let mut psi: Vec<GoldilocksE> = Vec::new();
    let mut pi: usize = 0;
    while pi < rm.len() {
        psi.push(rm[rm.len() - 1 - pi]);
        pi += 1;
    }
    let mut masks: Vec<MaskTerm> = Vec::new();
    masks.push(MaskTerm {
        slot: mask_slot,
        coeff: beta,
    });
    Some(TensorRow {
        g: g_out,
        psi,
        masks,
        target: fvp,
    })
}
