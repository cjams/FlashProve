//! Model configuration, 177-word statement builder, layer/head/attention layouts,
//! public-table digest verification, no-overflow checks (`q9`/`h9`/`N1..N9`), and
//! `.req`/`.y` + `MI_TAP`/`MI_STEER` request binding.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/cp_verify.cpp`
//! - `FlashProve/verifier/src/vf_attention_shape.h`
//! - `FlashProve/prover/mi/plan_rounds.h`
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, 0 external deps, Aeneas-clean.

use alloc::vec::Vec;
use crate::configure::ArrayName;
use crate::field::{add_e, ceil_log2, mul_e, one_e, scale_e, sub_e, zero_e, GoldilocksE};
use crate::hash::{earlier_list_digest, earlier_tree_hash, Digest};
use crate::iop::lookup::{
    forest_plane_cols, forest_pub_ask, forest_shape, ForestShape, LookupCallSpec,
};
use crate::layers::lookup_small::LBZ;
use crate::layers::subproof::{led_nr, led_nrh, BIGH, EXC};
use crate::layers::weights::{eq_tab_msb, WsGrpClass, WsLay};
use crate::mi::steer::{
    encode_slsteer_binding, parse_steer_spec, steer_check_causal_slots, SteerSlot,
};
use crate::mi::tap::{
    encode_sltap_binding, mi_request_digest, parse_tap_basis, parse_tap_coords,
    resolve_tap_site, tap_attach_coords, tap_check_no_overflow, TapBasis, TapSlot,
};
use crate::params::{KlScales, ModelPolicy, Parameters, MODEL_FIXED_LINES};

// ---- Constants (vf_widths_and_bounds.h, vf_attention_shape.h) ----

pub const CLAMP: i32 = 2047;
pub const CLAMPED_CELL_BOUND: u128 = 2048;
pub const WEIGHT_WIDTH_BITS: u32 = 13;
pub const WEIGHT_BOUND: u128 = 1u128 << (WEIGHT_WIDTH_BITS - 1);
pub const SMAXTOP: u128 = 4095;
pub const LBU: u32 = 15;
pub const LBZW: u32 = 17;
pub const STATEMENT_WORDS: usize = 177;

// Weight class indices (cp_verify.cpp:249)
pub const KQ_: usize = 0;
pub const KK_: usize = 1;
pub const KV_: usize = 2;
pub const KO_: usize = 3;
pub const KGD: usize = 4;
pub const KUD: usize = 5;
pub const KDD: usize = 6;
pub const KR_: usize = 7;
pub const KGS: usize = 8;
pub const KUS: usize = 9;
pub const KGR: usize = 10;
pub const KUR: usize = 11;
pub const KDM: usize = 12;

// Attention segment kinds (vf_attention_shape.h:92)
pub const S_RM: u32 = 0;
pub const S_RD: u32 = 1;
pub const S_FM: u32 = 2;
pub const S_FD: u32 = 3;
pub const S_WL: u32 = 4;
pub const S_WH: u32 = 5;
pub const S_IX: u32 = 6;

// ---- Public Tables (computed by caller in fp-cli/tests; zero f64 in fp-core) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct PublicTables {
    /// 65536 entries of `gateTableEntry(t)` (signed, in `[-smax, smax]`).
    pub silu: Vec<i32>,
    /// 65536 entries of `sigmoidClampTableEntry(t)` (present iff MoE `NE > 0`).
    pub sig: Vec<i32>,
    /// `T * (dh / 2)` entries of `round((1 << cs) * cos(ang))` for `t < T, i < dh / 2`.
    pub rope_cos: Vec<i64>,
    /// `T * (dh / 2)` entries of `round((1 << cs) * sin(ang))` for `t < T, i < dh / 2`.
    pub rope_sin: Vec<i64>,
    /// Exponential table `Tt[0..u0]` from `AFork::shape` (`nearbyint(ldexp(1, S) * exp(-u / ldexp(1, rx)))`).
    pub texp: Vec<u64>,
}

// ---- Tensor geometry & attention helper math (vf_attention_shape.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct TenAt {
    pub off: u64,
    pub nl: u64,
    pub cnt: u64,
    pub j_len: u64,
}

impl TenAt {
    pub fn empty() -> Self {
        TenAt {
            off: 0,
            nl: 0,
            cnt: 0,
            j_len: 0,
        }
    }
}

#[inline(always)]
pub fn ten_cell(x: &TenAt, l: u64, i: u64, j: u64) -> u64 {
    x.off + (l * x.cnt + i) * x.j_len + j
}

#[inline(always)]
pub fn block_row(c2: usize, t: usize, t_len: usize) -> usize {
    c2 * t_len + t
}

pub fn block_rows(low: &[GoldilocksE], tok: &[GoldilocksE]) -> Vec<GoldilocksE> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut c2: usize = 0;
    while c2 < low.len() {
        let mut t: usize = 0;
        while t < tok.len() {
            out.push(mul_e(low[c2], tok[t]));
            t += 1;
        }
        c2 += 1;
    }
    out
}

pub fn long_point(low: &[GoldilocksE], tok: &[GoldilocksE]) -> Vec<GoldilocksE> {
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < low.len() {
        out.push(low[i]);
        i += 1;
    }
    let mut j: usize = 0;
    while j < tok.len() {
        out.push(tok[j]);
        j += 1;
    }
    out
}

pub fn long_phi(p: &[GoldilocksE], ls: usize, lt: usize) -> Option<Vec<GoldilocksE>> {
    if p.len() < ls + lt {
        return None;
    }
    let lo = eq_tab_msb(&p[0..ls]);
    let tk = eq_tab_msb(&p[ls..ls + lt]);
    Some(block_rows(&lo, &tk))
}

pub fn last_of(z: &[GoldilocksE], k: usize) -> Option<Vec<GoldilocksE>> {
    if k > z.len() {
        return None;
    }
    let start = z.len() - k;
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut i = start;
    while i < z.len() {
        out.push(z[i]);
        i += 1;
    }
    Some(out)
}

pub fn cut_last<'a>(z: &'a [GoldilocksE], k: usize) -> Option<(&'a [GoldilocksE], &'a [GoldilocksE])> {
    if k > z.len() {
        return None;
    }
    let mid = z.len() - k;
    Some((&z[..mid], &z[mid..]))
}

pub fn head_feat(x: &TenAt, hd: u64, dh: u64) -> Option<u64> {
    if dh == 0 || (x.j_len % dh) != 0 || hd >= x.j_len / dh {
        return None;
    }
    Some(hd * dh)
}

impl PublicTables {
    pub fn rope_c(&self, t: usize, i: usize, is_sin: bool, dh: usize) -> i64 {
        let half = dh / 2;
        let idx = t * half + i;
        if is_sin {
            self.rope_sin[idx]
        } else {
            self.rope_cos[idx]
        }
    }
}

pub fn call_d_tau0(c: &CallD, y: &Lay, hl: Option<&HeadLay>) -> u64 {
    let k = c.kind.as_bytes();
    let t0 = c.spec.t0 as usize;
    if slice_eq(k, b"FC") && t0 < y.tau_fc.len() {
        y.tau_fc[t0]
    } else if slice_eq(k, b"FL") && t0 < y.tau_fl.len() {
        y.tau_fl[t0]
    } else if slice_eq(k, b"FS") && t0 < y.tau_fs.len() {
        y.tau_fs[t0]
    } else if slice_eq(k, b"FE") {
        match hl {
            Some(h_l) => {
                if t0 < h_l.tau_fe.len() {
                    h_l.tau_fe[t0]
                } else {
                    c.spec.t0
                }
            }
            None => c.spec.t0,
        }
    } else {
        c.spec.t0
    }
}

pub fn hi_tab(z: &[GoldilocksE], la: usize, want: usize) -> Option<Vec<GoldilocksE>> {
    if la > z.len() || z.len() - la != want {
        return None;
    }
    Some(eq_tab_msb(&z[0..want]))
}

pub fn eq_pts(x: &[GoldilocksE], y: &[GoldilocksE], n: usize) -> GoldilocksE {
    let mut p = one_e();
    let mut v: usize = 0;
    while v < n {
        let t1 = mul_e(x[v], y[v]);
        let t0 = mul_e(sub_e(one_e(), x[v]), sub_e(one_e(), y[v]));
        p = mul_e(p, add_e(t1, t0));
        v += 1;
    }
    p
}

pub fn ones_of(z: &[GoldilocksE], n: usize) -> GoldilocksE {
    let mut p = one_e();
    let mut v: usize = 0;
    while v < n {
        p = mul_e(p, z[v]);
        v += 1;
    }
    p
}

pub fn id_of(z: &[GoldilocksE], n: usize) -> GoldilocksE {
    let mut s = zero_e();
    let mut v: usize = 0;
    while v < n {
        s = add_e(s, scale_e(1u64 << (n - 1 - v), z[v]));
        v += 1;
    }
    s
}

pub fn le_of(x: &[GoldilocksE], y: &[GoldilocksE], n: usize) -> GoldilocksE {
    let mut le = one_e();
    let mut v = n;
    while v > 0 {
        v -= 1;
        let ox = sub_e(one_e(), x[v]);
        let oy = sub_e(one_e(), y[v]);
        let eq_v = add_e(mul_e(x[v], y[v]), mul_e(ox, oy));
        le = add_e(mul_e(ox, y[v]), mul_e(eq_v, le));
    }
    le
}

// ---- Decoded Statement Header (cp_verify.cpp::Hdr) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ModelHdr {
    pub ver: u32,
    pub prof: u32, // prof & 15 (must be 4)
    pub lt: u32,
    pub l_layers: u32,
    pub ll: u32,
    pub d: u64,
    pub h_heads: u64,
    pub gk: u64,
    pub dh: u64,
    pub f: u64,
    pub fe: u64,
    pub ne: u64,
    pub vocab: u64,
    pub eps: [u64; 2],
    pub cs: u32,
    pub theta0: u64,
    pub hf: [u32; 13],
    pub ut: u32,
    pub la: u32,
    pub nmin: u32,
    pub d_big: u64,
    pub tau: u32,
    pub lmaf: u32,
    pub naf: u32,
    pub lmad: u32,
    pub nad: u32,
    pub lmar: u32,
    pub lmb: u32,
    pub lmq: u32,
    pub lmx: u32,
    pub wb: [u32; 12],
    pub iota: [u32; 8],
    pub seed_lo: u32,
    pub seed_hi: u32,
    // Block A
    pub l_b: u32,
    pub sx: u32,
    pub rx: u32,
    pub k_fm: u32,
    pub k_fd: u32,
    pub lms: u32,
    pub nas: u32,
    pub lmh: u32,
    pub lmo: u32,
    pub lmb_a: u32,
    pub iota_a0: u32,
    // Block EH
    pub mf: u32,
    pub kf: u32,
    pub eps_f: u64,
    pub toksrc: u32,
    pub lmhf: u32,
    pub nhf: u32,
    pub lmhd: u32,
    pub lmhr: u32,
    pub lmb_h: u32,
    pub wb_h: [u32; 2],
    pub iota_h: [u32; 6],
    pub clip_c: u32,
    pub theta: u32,
    pub cap: u32,
    pub log_s: u32,
    pub dig_sh: u32,
    pub tab_s: u32,
    pub fam_f: u32,
    // Block HD & W
    pub hb: u32,
    pub lk_w: u32,
    pub fb: u32,
    pub fln: u32,
    pub fnm: u32,
}

#[inline(always)]
fn u64_lo_hi(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

impl ModelHdr {
    /// Decode all 97 `fixed_words` from `ModelPolicy` + `Parameters` into `ModelHdr`.
    pub fn from_policy(cfg_p: &Parameters, mp: &ModelPolicy) -> Option<Self> {
        let w = &mp.fixed_words;
        if w.len() != MODEL_FIXED_LINES {
            return None;
        }
        let prof_raw = w[0];
        if (prof_raw >> 4) != 1 || (prof_raw & 15) != 4 {
            return None;
        }
        let ne = w[10] as u64;
        let experts = ne > 0;
        let mut hf: [u32; 13] = [0u32; 13];
        hf[KQ_] = w[19];
        hf[KV_] = w[20];
        hf[KO_] = w[21];
        hf[KGD] = w[22];
        hf[KUD] = w[23];
        hf[KDD] = w[24];
        hf[KR_] = w[25];
        hf[KK_] = hf[KQ_];
        if experts {
            hf[KGS] = hf[KGD];
            hf[KGR] = hf[KGD];
            hf[KUS] = hf[KUD];
            hf[KUR] = hf[KUD];
            hf[KDM] = hf[KDD];
        }
        let mut wb: [u32; 12] = [0u32; 12];
        let mut wi: usize = 0;
        while wi < 12 {
            wb[wi] = w[39 + wi];
            wi += 1;
        }
        let mut iota: [u32; 8] = [0u32; 8];
        let mut ii: usize = 0;
        while ii < 8 {
            iota[ii] = w[51 + ii];
            ii += 1;
        }
        let mut iota_h: [u32; 6] = [0u32; 6];
        let mut hi_i: usize = 0;
        while hi_i < 6 {
            iota_h[hi_i] = w[84 + hi_i];
            hi_i += 1;
        }
        if (cfg_p.table_random >> 32) != 0 {
            return None;
        }
        Some(ModelHdr {
            ver: cfg_p.version,
            prof: prof_raw & 15,
            lt: w[1],
            l_layers: w[2],
            ll: w[3],
            d: w[4] as u64,
            h_heads: w[5] as u64,
            gk: w[6] as u64,
            dh: w[7] as u64,
            f: w[8] as u64,
            fe: w[9] as u64,
            ne,
            vocab: w[11] as u64,
            eps: [u64_lo_hi(w[12], w[13]), u64_lo_hi(w[14], w[15])],
            cs: w[16],
            theta0: u64_lo_hi(w[17], w[18]),
            hf,
            ut: w[26],
            la: w[27],
            nmin: w[28],
            d_big: w[29] as u64,
            tau: w[30],
            lmaf: w[31],
            naf: w[32],
            lmad: w[33],
            nad: w[34],
            lmar: w[35],
            lmb: w[36],
            lmq: w[37],
            lmx: w[38],
            wb,
            iota,
            seed_lo: w[59],
            seed_hi: w[60],
            // Block A starts at w[61]
            l_b: w[61],
            sx: w[62],
            rx: w[63],
            k_fm: w[64],
            k_fd: w[65],
            lms: w[66],
            nas: w[67],
            lmh: w[68],
            lmo: w[69],
            lmb_a: w[70],
            iota_a0: w[71],
            // Block EH starts at w[72]
            mf: w[72],
            kf: w[73],
            eps_f: u64_lo_hi(w[74], w[75]),
            toksrc: w[76],
            lmhf: w[77],
            nhf: w[78],
            lmhd: w[79],
            lmhr: w[80],
            lmb_h: w[81],
            wb_h: [w[82], w[83]],
            iota_h,
            clip_c: w[90],
            theta: w[91],
            cap: w[92],
            log_s: w[93],
            dig_sh: w[94],
            tab_s: w[95],
            fam_f: w[96],
            // Block HD & W
            hb: cfg_p.sec,
            lk_w: cfg_p.block_log,
            fb: cfg_p.table_rows_log,
            fln: cfg_p.table_log_n,
            fnm: cfg_p.table_random as u32,
        })
    }
}

// ---- Call line parser from policy.txt ----

#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct CallLine {
    pub name: ArrayName,
    pub kind: ArrayName,
    pub segs: Vec<ArrayName>,
}

pub(crate) fn slice_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    let mut eq = true;
    while i < a.len() && eq {
        if a[i] != b[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn parse_one_call_line(line: &[u8]) -> Option<(u32, CallLine)> {
    // Splits space-separated tokens: head name kind seg0 [seg1 ...]
    let mut toks: Vec<ArrayName> = Vec::new();
    let mut pos: usize = 0;
    let mut ok_flag = true;
    while pos < line.len() && ok_flag {
        let start = pos;
        while pos < line.len() && line[pos] != b' ' {
            pos += 1;
        }
        let len = pos - start;
        if len == 0 || len > 8 {
            ok_flag = false;
        } else {
            toks.push(ArrayName::from_bytes(&line[start..pos]));
        }
        if pos < line.len() {
            pos += 1; // skip single space
        }
    }
    if !ok_flag || toks.len() < 4 {
        return None;
    }
    let head = toks[0].as_bytes();
    let kind_l: u32 = if slice_eq(head, b"call") {
        0
    } else if slice_eq(head, b"callA") {
        1
    } else if slice_eq(head, b"callH") {
        2
    } else {
        return None;
    };
    let mut segs: Vec<ArrayName> = Vec::new();
    let mut i: usize = 3;
    while i < toks.len() {
        segs.push(toks[i]);
        i += 1;
    }
    Some((
        kind_l,
        CallLine {
            name: toks[1],
            kind: toks[2],
            segs,
        },
    ))
}

/// Extract `(pol_calls, pol_calls_a, pol_calls_h)` from `policy_bytes[rest_offset..]`.
pub fn parse_policy_calls(
    policy_bytes: &[u8],
    rest_offset: usize,
) -> Option<(Vec<CallLine>, Vec<CallLine>, Vec<CallLine>)> {
    if rest_offset > policy_bytes.len() {
        return None;
    }
    let mut calls: Vec<CallLine> = Vec::new();
    let mut calls_a: Vec<CallLine> = Vec::new();
    let mut calls_h: Vec<CallLine> = Vec::new();
    let mut pos = rest_offset;
    let mut ok_flag = true;
    while pos < policy_bytes.len() && ok_flag {
        let start = pos;
        while pos < policy_bytes.len() && policy_bytes[pos] != b'\n' {
            pos += 1;
        }
        let line = &policy_bytes[start..pos];
        if pos < policy_bytes.len() {
            pos += 1;
        }
        if line.len() >= 5 && line[0] == b'c' && line[1] == b'a' && line[2] == b'l' && line[3] == b'l' {
            match parse_one_call_line(line) {
                Some((0, cl)) => calls.push(cl),
                Some((1, cl)) => calls_a.push(cl),
                Some((2, cl)) => calls_h.push(cl),
                _ => ok_flag = false,
            }
        }
    }
    if ok_flag {
        Some((calls, calls_a, calls_h))
    } else {
        None
    }
}

fn hash_text_h73(text: &[u8]) -> Option<Digest> {
    let nw = (text.len() + 3) / 4;
    let mut w: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < nw {
        w.push(0);
        i += 1;
    }
    let mut b: usize = 0;
    while b < text.len() {
        let sh = 8 * (b % 4);
        w[b / 4] |= (text[b] as u32) << sh;
        b += 1;
    }
    earlier_list_digest(73, &w)
}

fn push_bytes_vec(out: &mut Vec<u8>, s: &[u8]) {
    let mut i: usize = 0;
    while i < s.len() {
        out.push(s[i]);
        i += 1;
    }
}

// ---- SegD / CallD / place_call_d (cp_verify.cpp:129-180) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct SegD {
    pub name: ArrayName,
    pub n: u64,
    pub pos: Vec<u64>,
    pub moe: bool,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct CallD {
    pub name: ArrayName,
    pub kind: ArrayName,
    pub spec: LookupCallSpec,
    pub iota: u32,
    pub segs: Vec<SegD>,
    pub j_len: u64,
    pub l_j: u32,
    pub used: Vec<u8>,
}

impl CallD {
    pub fn padding(&self, lam: u64, j: u64) -> bool {
        let u = self.used[j as usize];
        u == 0 || (u == 2 && (lam % 2) == 0)
    }

    pub fn find_seg(&self, name: ArrayName) -> Option<usize> {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.segs.len() && found.is_none() {
            if self.segs[i].name.eq_name(&name) {
                found = Some(i);
            }
            i += 1;
        }
        found
    }
}

#[derive(Clone, Copy)]
struct SegPc {
    s: usize,
    first: u64,
    size: u64,
}

pub fn place_call_d(cd: &mut CallD, floor_lg: u32) {
    let mut pcs: Vec<SegPc> = Vec::new();
    let mut s: usize = 0;
    while s < cd.segs.len() {
        let n = cd.segs[s].n;
        let mut first: u64 = 0;
        let mut b: u32 = 41;
        while b > 0 {
            b -= 1;
            if ((n >> b) & 1) != 0 {
                let sz = 1u64 << b;
                pcs.push(SegPc { s, first, size: sz });
                first += sz;
            }
        }
        let mut pos_v: Vec<u64> = Vec::new();
        let mut x: u64 = 0;
        while x < n {
            pos_v.push(0);
            x += 1;
        }
        cd.segs[s].pos = pos_v;
        s += 1;
    }
    // Stable sort pcs by size descending (insertion sort)
    let mut a: usize = 1;
    while a < pcs.len() {
        let mut k = a;
        while k > 0 && pcs[k - 1].size < pcs[k].size {
            let tmp = pcs[k - 1];
            pcs[k - 1] = pcs[k];
            pcs[k] = tmp;
            k -= 1;
        }
        a += 1;
    }
    let mut off: u64 = 0;
    let mut pi: usize = 0;
    while pi < pcs.len() {
        let p = pcs[pi];
        let mut x: u64 = 0;
        while x < p.size {
            cd.segs[p.s].pos[(p.first + x) as usize] = off + x;
            x += 1;
        }
        off += p.size;
        pi += 1;
    }
    let mut l_j = ceil_log2(off);
    if l_j < floor_lg {
        l_j = floor_lg;
    }
    cd.l_j = l_j;
    cd.j_len = 1u64 << l_j;
    let mut used: Vec<u8> = Vec::new();
    let mut j: u64 = 0;
    while j < cd.j_len {
        used.push(0);
        j += 1;
    }
    let mut si: usize = 0;
    while si < cd.segs.len() {
        let mark: u8 = if cd.segs[si].moe { 2 } else { 1 };
        let mut xi: usize = 0;
        while xi < cd.segs[si].pos.len() {
            let col = cd.segs[si].pos[xi] as usize;
            used[col] = mark;
            xi += 1;
        }
        si += 1;
    }
    cd.used = used;
}

// ---- Layer Group Layout (`Lay`, cp_verify.cpp:457-835) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Ten {
    pub name: ArrayName,
    pub mat: u32,
    pub nl: u64,
    pub cnt: u64,
    pub j_len: u64,
    pub off: u64,
}

impl Ten {
    pub fn at(&self) -> TenAt {
        TenAt {
            off: self.off,
            nl: self.nl,
            cnt: self.cnt,
            j_len: self.j_len,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Lay {
    pub t_len: u64,
    pub lam: u64,
    pub n_gr: u64,
    pub pd: u64,
    pub pf: u64,
    pub s2: u64,
    pub nw: u64,
    pub nn: u64,
    pub ni: u64,
    pub dq: u64,
    pub dkv: u64,
    pub nqk: u64,
    pub l_pf: u32,
    pub l_fe: u32,
    pub l_pd: u32,
    pub ls: u32,
    pub l_dh: u32,
    pub ten: Vec<Ten>,
    pub feat: [u64; 4],
    pub filled: [u64; 4],
    pub kcol: [u64; 4],
    pub mrow: [u64; 4],
    pub parts: [u64; 4],
    pub xb_filled: u64,
    pub kxb: u64,
    pub mxb: u64,
    pub xb: TenAt,
    pub calls: Vec<CallD>,
    pub tau_fc: Vec<u64>,
    pub tau_fl: Vec<u64>,
    pub tau_fs: Vec<u64>,
    pub lam_m: u64,
    pub l_ne: u32,
    pub kbm: u64,
    pub fo_shape: ForestShape,
    pub fo_pub: Vec<u64>,
    pub h_calls: Digest,
    pub kind_present: [bool; 12],
}

impl Lay {
    pub fn find_ten(&self, name: &[u8]) -> Option<Ten> {
        let target = ArrayName::from_bytes(name);
        let mut found: Option<Ten> = None;
        let mut i: usize = 0;
        while i < self.ten.len() && found.is_none() {
            if self.ten[i].name.eq_name(&target) {
                found = Some(self.ten[i]);
            }
            i += 1;
        }
        found
    }

    pub fn call_specs(&self) -> Vec<LookupCallSpec> {
        let mut out: Vec<LookupCallSpec> = Vec::new();
        let mut i: usize = 0;
        while i < self.calls.len() {
            out.push(self.calls[i].spec.clone());
            i += 1;
        }
        out
    }
}

struct SegSpec {
    name: ArrayName,
    kind: ArrayName,
    n: u64,
    moe: bool,
}

fn add_ten(ten: &mut Vec<Ten>, off: &mut [u64; 4], name: &[u8], mat: u32, nl: u64, cnt: u64, j_len: u64) {
    if nl == 0 {
        return;
    }
    let m = mat as usize;
    ten.push(Ten {
        name: ArrayName::from_bytes(name),
        mat,
        nl,
        cnt,
        j_len,
        off: off[m],
    });
    off[m] += nl * cnt * j_len;
}

fn build_layer_tensors(h: &ModelHdr, mp: &ModelPolicy, lam: u64, lam_m: u64, dq: u64, dkv: u64, nqk: u64) -> (Vec<Ten>, [u64; 4]) {
    let p3 = h.ne > 0;
    let d = h.d;
    let f = h.f;
    let ne = h.ne;
    let limbs = mp.residual_stream_limbs as u64;
    let mut ten: Vec<Ten> = Vec::new();
    let mut off: [u64; 4] = [0; 4];
    if mp.gcl {
        add_ten(&mut ten, &mut off, b"g0", 0, 1, lam, f);
        add_ten(&mut ten, &mut off, b"gc", 0, 1, lam, f);
    } else {
        add_ten(&mut ten, &mut off, b"gi", 0, 2, lam, f);
    }
    add_ten(&mut ten, &mut off, b"s", 0, 2, lam, f);
    add_ten(&mut ten, &mut off, b"u", 0, 2, lam, f);
    add_ten(&mut ten, &mut off, b"rg", 0, h.hf[KGD] as u64, lam, f);
    add_ten(&mut ten, &mut off, b"ru", 0, h.hf[KUD] as u64, lam, f);
    add_ten(&mut ten, &mut off, b"xs", 0, limbs, 2 * lam - 1, d);
    add_ten(&mut ten, &mut off, b"ro", 0, h.hf[KO_] as u64, lam, d);
    add_ten(&mut ten, &mut off, b"rd", 0, h.hf[KDD] as u64, lam, d);
    add_ten(&mut ten, &mut off, b"aw", 0, 2, lam, d);
    add_ten(&mut ten, &mut off, b"ra", 0, 2, lam, d);
    add_ten(&mut ten, &mut off, b"mw", 0, 2, lam, d);
    add_ten(&mut ten, &mut off, b"rm", 0, 2, lam, d);
    add_ten(&mut ten, &mut off, b"qkw", 0, 2, lam, nqk);
    add_ten(&mut ten, &mut off, b"rqk", 0, h.hf[KQ_] as u64, lam, nqk);
    add_ten(&mut ten, &mut off, b"vw", 0, 2, lam, dkv);
    add_ten(&mut ten, &mut off, b"rv", 0, h.hf[KV_] as u64, lam, dkv);
    if mp.gcl {
        add_ten(&mut ten, &mut off, b"gh", 0, 2, lam, f);
    }
    add_ten(&mut ten, &mut off, b"a", 1, 2, lam, d);
    add_ten(&mut ten, &mut off, b"m", 1, 2, lam, d);
    if p3 {
        add_ten(&mut ten, &mut off, b"xr", 1, 2, lam_m, d);
        add_ten(&mut ten, &mut off, b"lr", 2, 2, lam_m, ne);
        add_ten(&mut ten, &mut off, b"rl", 2, h.hf[KR_] as u64, lam_m, ne);
        add_ten(&mut ten, &mut off, b"sel", 2, 1, lam_m, ne);
        add_ten(&mut ten, &mut off, b"sc", 2, 3, lam_m, 1);
    }
    add_ten(&mut ten, &mut off, b"row", 2, 1, 2 * lam, led_nr(mp.residual_stream_limbs) as u64);
    if mp.rcl {
        add_ten(&mut ten, &mut off, b"ly", 2, 2, lam_m, ne);
        add_ten(&mut ten, &mut off, b"l3", 2, 1, lam_m, ne);
    }
    add_ten(&mut ten, &mut off, b"q", 3, 2, lam, dq);
    add_ten(&mut ten, &mut off, b"kx", 3, 2, lam, dkv);
    add_ten(&mut ten, &mut off, b"v", 3, 2, lam, dkv);
    add_ten(&mut ten, &mut off, b"o", 3, 2, lam, dq);
    (ten, off)
}

fn push_if_hf(sd: &mut Vec<SegSpec>, hf_val: u32, name: &[u8], n: u64, moe: bool) {
    if hf_val != 0 {
        let kind = if hf_val == 1 {
            ArrayName::from_bytes(b"R8")
        } else {
            ArrayName::from_bytes(b"R16")
        };
        sd.push(SegSpec { name: ArrayName::from_bytes(name), kind, n, moe });
    }
}

fn push_if_seg(
    sd: &mut Vec<SegSpec>,
    cond: bool,
    name: &[u8],
    kind: ArrayName,
    n: u64,
    moe: bool,
) {
    if cond {
        sd.push(SegSpec { name: ArrayName::from_bytes(name), kind, n, moe });
    }
}

fn push_moe_core_segs(sd: &mut Vec<SegSpec>, p3: bool, h: &ModelHdr, r16: ArrayName) {
    if p3 {
        sd.push(SegSpec { name: ArrayName::from_bytes(b"XR"), kind: r16, n: h.d, moe: true });
        sd.push(SegSpec { name: ArrayName::from_bytes(b"LR"), kind: r16, n: h.ne, moe: true });
        sd.push(SegSpec { name: ArrayName::from_bytes(b"LT"), kind: r16, n: h.ne, moe: true });
        let mut dd_b = [0u8; 2];
        dd_b[0] = b'D';
        dd_b[1] = b'D';
        sd.push(SegSpec { name: ArrayName::from_bytes(&dd_b), kind: r16, n: h.ne, moe: true });
    }
}

fn push_moe_tail_segs(sd: &mut Vec<SegSpec>, p3: bool, h: &ModelHdr, mp: &ModelPolicy, r8: ArrayName) {
    if p3 {
        push_if_hf(sd, h.hf[KR_], b"LH", h.ne, true);
        sd.push(SegSpec { name: ArrayName::from_bytes(b"SEL"), kind: r8, n: h.ne, moe: true });
        push_if_seg(sd, mp.rcl, b"L3", r8, h.ne, true);
    }
}

fn build_layer_seg_specs(h: &ModelHdr, mp: &ModelPolicy, nqk: u64, dkv: u64) -> Vec<SegSpec> {
    let p3 = h.ne > 0;
    let mut sd: Vec<SegSpec> = Vec::new();
    let r16 = ArrayName::from_bytes(b"R16");
    let r8 = ArrayName::from_bytes(b"R8");
    let fc = ArrayName::from_bytes(b"FC");
    let fs = ArrayName::from_bytes(b"FS");
    let fl = ArrayName::from_bytes(b"FL");
    sd.push(SegSpec { name: ArrayName::from_bytes(b"G"), kind: r16, n: h.f, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"U"), kind: r16, n: h.f, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"UT"), kind: r16, n: h.f, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"QK"), kind: r16, n: nqk, moe: false });
    push_if_hf(&mut sd, h.hf[KQ_], b"QKH", nqk, false);
    sd.push(SegSpec { name: ArrayName::from_bytes(b"N1"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"N1H"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"N2"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"N2H"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"O"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"D"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"V"), kind: r16, n: dkv, moe: false });
    push_moe_core_segs(&mut sd, p3, h, r16);
    push_if_hf(&mut sd, h.hf[KGD], b"GH", h.f, false);
    push_if_hf(&mut sd, h.hf[KUD], b"UH", h.f, false);
    push_if_hf(&mut sd, h.hf[KO_], b"OH", h.d, false);
    push_if_hf(&mut sd, h.hf[KDD], b"DH", h.d, false);
    push_if_hf(&mut sd, h.hf[KV_], b"VH", dkv, false);
    sd.push(SegSpec { name: ArrayName::from_bytes(b"ROW"), kind: r8, n: (led_nr(mp.residual_stream_limbs) as u64) * 2, moe: false });
    push_moe_tail_segs(&mut sd, p3, h, mp, r8);
    push_if_seg(&mut sd, mp.gcl, b"G0", r8, h.f, false);
    sd.push(SegSpec { name: ArrayName::from_bytes(b"CN1"), kind: fc, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"CN2"), kind: fc, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"CQK"), kind: fc, n: nqk, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"CV"), kind: fc, n: dkv, moe: false });
    push_if_seg(&mut sd, mp.rcl, b"CLR", fc, h.ne, true);
    push_if_seg(&mut sd, p3, b"MR", fs, 1, true);
    push_if_seg(&mut sd, mp.gcl, b"CG", fs, h.f, false);
    sd.push(SegSpec { name: ArrayName::from_bytes(b"F"), kind: fl, n: h.f, moe: false });
    sd
}

fn eq_array_name(a: ArrayName, b: ArrayName) -> bool {
    if a.len != b.len {
        return false;
    }
    let n = a.len as usize;
    let mut i: usize = 0;
    let mut eq = true;
    while i < n && eq {
        if a.buf[i] != b.buf[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn has_call_name(out: &[CallD], name: ArrayName) -> bool {
    let mut dup = false;
    let mut oi: usize = 0;
    while oi < out.len() {
        let eq = eq_array_name(out[oi].name, name);
        if !dup && eq {
            dup = true;
        }
        oi += 1;
    }
    dup
}

fn find_seg_spec(sd: &[SegSpec], sname: ArrayName) -> Option<usize> {
    let mut found_idx: usize = usize::MAX;
    let mut j: usize = 0;
    while j < sd.len() && found_idx == usize::MAX {
        let nm = sd[j].name;
        if nm.eq_name(&sname) {
            found_idx = j;
        }
        j += 1;
    }
    if found_idx == usize::MAX {
        None
    } else {
        Some(found_idx)
    }
}

fn match_one_call_line(
    sd: &[SegSpec],
    ln: &CallLine,
    forbid_vabe: bool,
    out: &[CallD],
    seen: &mut [u8],
) -> Option<CallD> {
    if ln.segs.len() == 0 {
        return None;
    }
    let ln_name = ln.name;
    let ln_kind = ln.kind;
    if has_call_name(out, ln_name) {
        return None;
    }
    if forbid_vabe && ln_name.len == 1 {
        let c0 = ln_name.buf[0];
        if c0 == b'V' || c0 == b'a' || c0 == b'b' || c0 == b'E' {
            return None;
        }
    }
    let mut segs: Vec<SegD> = Vec::new();
    let mut ok = true;
    let mut k: usize = 0;
    while k < ln.segs.len() && ok {
        let sname = ln.segs[k];
        match find_seg_spec(sd, sname) {
            Some(idx) => {
                let prev = seen[idx];
                let sk = sd[idx].kind;
                if prev != 0 || !sk.eq_name(&ln_kind) {
                    ok = false;
                } else {
                    seen[idx] = 1;
                    segs.push(SegD {
                        name: sd[idx].name,
                        n: sd[idx].n,
                        pos: Vec::new(),
                        moe: sd[idx].moe,
                    });
                }
            }
            None => ok = false,
        }
        k += 1;
    }
    if !ok {
        return None;
    }
    Some(CallD {
        name: ln_name,
        kind: ln_kind,
        spec: LookupCallSpec {
            k: 0,
            n: 0,
            kappa: 5,
            fn_kind: 0,
            t0: 0,
            has_tau: false,
            tau: Vec::new(),
        },
        iota: 0,
        segs,
        j_len: 0,
        l_j: 0,
        used: Vec::new(),
    })
}

fn match_call_list(
    sd: &[SegSpec],
    cl: &[CallLine],
    max_calls: usize,
    forbid_vabe: bool,
) -> Option<Vec<CallD>> {
    if cl.len() == 0 || cl.len() > max_calls {
        return None;
    }
    let mut seen: Vec<u8> = Vec::new();
    let mut si: usize = 0;
    while si < sd.len() {
        seen.push(0);
        si += 1;
    }
    let mut out: Vec<CallD> = Vec::new();
    let mut ok_flag = true;
    let mut ci: usize = 0;
    while ci < cl.len() && ok_flag {
        match match_one_call_line(sd, &cl[ci], forbid_vabe, &out, &mut seen) {
            Some(cd) => out.push(cd),
            None => ok_flag = false,
        }
        ci += 1;
    }
    let mut chk: usize = 0;
    while chk < seen.len() && ok_flag {
        if seen[chk] == 0 {
            ok_flag = false;
        }
        chk += 1;
    }
    if ok_flag { Some(out) } else { None }
}

fn validate_layer_hdr(h: &ModelHdr, mp: &ModelPolicy) -> bool {
    let p3 = h.ne > 0;
    if h.lt < 4 || h.lt > 16 || h.ll < 1 || h.ll > 6 || h.d == 0 || h.f == 0 || h.d > (1u64 << 20) || h.f > (1u64 << 20) {
        return false;
    }
    if p3 && ((h.fe & (h.fe - 1)) != 0 || h.f != 2 * h.fe || (h.ll == 1 && h.fe == 1)) {
        return false;
    }
    let lam = 1u64 << h.ll;
    if h.l_layers == 0 || ((h.l_layers as u64) % lam) != 0 {
        return false;
    }
    let n_gr = (h.l_layers as u64) / lam;
    if 2 + 2 * n_gr > 59 || h.la <= h.lt || h.la > 16 {
        return false;
    }
    let s2 = 1u64 << (h.la - h.lt);
    if (h.d % s2) != 0 || (h.f % s2) != 0 || (p3 && (h.fe % s2) != 0) {
        return false;
    }
    validate_layer_hdr_part2(h, mp, p3, s2)
}

fn validate_layer_hdr_part2(h: &ModelHdr, mp: &ModelPolicy, p3: bool, s2: u64) -> bool {
    let ok_eps = h.eps[0] >= 1 && h.eps[0] < (1u64 << 59) && h.eps[1] >= 1 && h.eps[1] < (1u64 << 59);
    let ok_h = h.h_heads != 0
        && h.gk != 0
        && h.dh >= 2
        && (h.dh & (h.dh - 1)) == 0
        && h.h_heads * h.dh == h.d
        && h.h_heads + h.gk <= 64;
    if !ok_eps || !ok_h {
        return false;
    }
    let dq = h.h_heads * h.dh;
    let dkv = h.gk * h.dh;
    let nqk = dq + dkv;
    let ok_div = (dkv % s2) == 0 && (nqk % s2) == 0 && h.cs == 12 && h.ut == 1;
    let ok_d = h.d_big >= 2 && h.d_big <= 4096 && (h.d_big & (h.d_big - 1)) == 0;
    let ok_ne = !p3 || (h.ne >= 2 && h.ne <= 4096 && (h.ne & (h.ne - 1)) == 0);
    let ok_cl = (!mp.gcl || p3) && (!mp.rcl || p3);
    let ok_lm = h.lmq >= h.la && h.lmaf >= h.la && h.lmx >= h.la && h.lmx <= 24 && h.lmb <= 24 && h.nmin <= 28;
    ok_div && ok_d && ok_ne && ok_cl && ok_lm
}

fn build_layer_taus(tables: &PublicTables, p3: bool, gcl: bool) -> Option<(Vec<u64>, Vec<u64>, Vec<u64>)> {
    if tables.silu.len() != 65536 || (p3 && tables.sig.len() != 65536) {
        return None;
    }
    let mut tau_fc: Vec<u64> = Vec::new();
    let mut tau_fl: Vec<u64> = Vec::new();
    let mut t: usize = 0;
    while t < 65536 {
        let mut c = (t as i32) - 32768;
        if c < -CLAMP {
            c = -CLAMP;
        } else if c > CLAMP {
            c = CLAMP;
        }
        tau_fc.push((t as u64) + (((c + CLAMP + 1) as u64) << 28));
        tau_fl.push((t as u64) + (((tables.silu[t] + 4096) as u64) << 28));
        t += 1;
    }
    let mut tau_fs: Vec<u64> = Vec::new();
    if p3 {
        let mut ts: usize = 0;
        while ts < 65536 {
            let v = tables.sig[ts] as u64;
            let entry = if gcl && ts >= 32768 {
                (ts as u64) + (v << 28) + (1u64 << 40)
            } else {
                (ts as u64) + (v << 17)
            };
            tau_fs.push(entry);
            ts += 1;
        }
    }
    Some((tau_fc, tau_fl, tau_fs))
}

fn hash_calls_text(prefix: &[u8], calls: &[CallD]) -> Option<Digest> {
    let mut text: Vec<u8> = Vec::new();
    let mut q_h: usize = 0;
    while q_h < calls.len() {
        push_bytes_vec(&mut text, prefix);
        push_bytes_vec(&mut text, calls[q_h].name.as_bytes());
        text.push(b' ');
        push_bytes_vec(&mut text, calls[q_h].kind.as_bytes());
        let mut si: usize = 0;
        while si < calls[q_h].segs.len() {
            text.push(b' ');
            push_bytes_vec(&mut text, calls[q_h].segs[si].name.as_bytes());
            si += 1;
        }
        text.push(b'\n');
        q_h += 1;
    }
    hash_text_h73(&text)
}

fn build_layer_forest_pub(
    fo_shape: &ForestShape,
    calls: &[CallD],
    h: &ModelHdr,
    lam: u64,
    t_len: u64,
) -> Option<Vec<u64>> {
    let mut ok_c = true;
    let mut qi: usize = 0;
    while qi < calls.len() && ok_c {
        if calls[qi].iota != fo_shape.iota[qi] {
            ok_c = false;
        }
        qi += 1;
    }
    let mut q_rem = calls.len();
    while q_rem < 8 && ok_c {
        if h.iota[q_rem] != 0 {
            ok_c = false;
        }
        q_rem += 1;
    }
    if !ok_c {
        return None;
    }
    let mut fo_pub: Vec<u64> = Vec::new();
    let mut yi: usize = 0;
    while yi < fo_shape.nt {
        fo_pub.push(0);
        yi += 1;
    }
    let shift_dt = fo_shape.d_t - h.lt;
    let mut qc: usize = 0;
    while qc < calls.len() && ok_c {
        let mut l_i: u64 = 0;
        while l_i < lam && ok_c {
            let mut j: u64 = 0;
            while j < calls[qc].j_len && ok_c {
                if calls[qc].padding(l_i, j) {
                    let b = (l_i * calls[qc].j_len + j) >> shift_dt;
                    if (b >> fo_shape.iota[qc]) != 0 {
                        ok_c = false;
                    } else {
                        fo_pub[fo_shape.first[qc] + (b as usize)] += t_len;
                    }
                }
                j += 1;
            }
            l_i += 1;
        }
        qc += 1;
    }
    if !ok_c {
        return None;
    }
    match forest_pub_ask(fo_shape, &fo_pub) {
        Ok(_) => Some(fo_pub),
        Err(_) => None,
    }
}

fn build_layer_calls_and_forest(
    h: &ModelHdr,
    mp: &ModelPolicy,
    pol_calls: &[CallLine],
    nqk: u64,
    dkv: u64,
    lam: u64,
    t_len: u64,
    ls: u32,
    tau_fc: &[u64],
    tau_fl: &[u64],
    tau_fs: &[u64],
) -> Option<(Vec<CallD>, Digest, ForestShape, Vec<u64>, u64)> {
    let sd = build_layer_seg_specs(h, mp, nqk, dkv);
    let mut calls = try_opt!(match_call_list(&sd, pol_calls, 8, true));
    let h_calls = try_opt!(hash_calls_text(b"call ", &calls));
    let fl_min = if h.nmin > h.ll + h.lt { h.nmin - h.ll - h.lt } else { 0 };
    let mut specs: Vec<LookupCallSpec> = Vec::new();
    let mut ok_c = true;
    let mut q: usize = 0;
    while q < calls.len() && ok_c {
        place_call_d(&mut calls[q], fl_min);
        let n_bits = h.ll + calls[q].l_j + h.lt;
        let k_bits: u32 = if slice_eq(calls[q].kind.as_bytes(), b"R8") { 8 } else { 16 };
        let is_fc = slice_eq(calls[q].kind.as_bytes(), b"FC");
        let is_fl = slice_eq(calls[q].kind.as_bytes(), b"FL");
        let is_fs = slice_eq(calls[q].kind.as_bytes(), b"FS");
        let (fn_kind, t0, has_tau, tau_vec) = if is_fc {
            (1u32, 32768u64, true, tau_fc.to_vec())
        } else if is_fl {
            (1u32, 32768u64, true, tau_fl.to_vec())
        } else if is_fs {
            (1u32, 32768u64, true, tau_fs.to_vec())
        } else {
            (0u32, 0u64, false, Vec::new())
        };
        if n_bits < 10 || n_bits < h.nmin || n_bits > 44 || n_bits < h.la || calls[q].l_j < ls {
            ok_c = false;
        } else {
            let sp = LookupCallSpec { k: k_bits, n: n_bits, kappa: 5, fn_kind, t0, has_tau, tau: tau_vec };
            calls[q].spec = sp.clone();
            calls[q].iota = h.iota[q];
            specs.push(sp);
        }
        q += 1;
    }
    if !ok_c {
        return None;
    }
    let fo_shape = match forest_shape(&specs, mp.lidb) {
        Ok(s) => s,
        Err(_) => return None,
    };
    if fo_shape.d_t < h.la {
        return None;
    }
    let kbm = try_opt!(forest_plane_cols(&fo_shape, h.lmb));
    let fo_pub = try_opt!(build_layer_forest_pub(&fo_shape, &calls, h, lam, t_len));
    Some((calls, h_calls, fo_shape, fo_pub, kbm))
}

pub fn build_layer_layout(
    h: &ModelHdr,
    mp: &ModelPolicy,
    pol_calls: &[CallLine],
    tables: &PublicTables,
) -> Option<Lay> {
    if !validate_layer_hdr(h, mp) {
        return None;
    }
    let p3 = h.ne > 0;
    let t_len = 1u64 << h.lt;
    let lam = 1u64 << h.ll;
    let n_gr = (h.l_layers as u64) / lam;
    let l_pd = ceil_log2(h.d);
    let pd = 1u64 << l_pd;
    let l_pf = ceil_log2(h.f);
    let pf = 1u64 << l_pf;
    let l_fe = if p3 { ceil_log2(h.fe) } else { 0 };
    let ls = h.la - h.lt;
    let s2 = 1u64 << ls;
    let dq = h.h_heads * h.dh;
    let dkv = h.gk * h.dh;
    let nqk = dq + dkv;
    let l_dh = ceil_log2(h.dh);
    let lam_m = lam / 2;
    let l_ne = if p3 { ceil_log2(h.ne) } else { 0 };
    let (ten, off) = build_layer_tensors(h, mp, lam, lam_m, dq, dkv, nqk);

    let lm = [h.lmaf, h.lmad, h.lmar, h.lmq];
    let na = [h.naf as u64, h.nad as u64, 1u64, 1u64];
    let mut feat: [u64; 4] = [0; 4];
    let mut filled: [u64; 4] = [0; 4];
    let mut kcol: [u64; 4] = [0; 4];
    let mut mrow: [u64; 4] = [0; 4];
    let mut parts: [u64; 4] = [0; 4];
    let mut ok_m = true;
    let mut m: usize = 0;
    while m < 4 && ok_m {
        if lm[m] < h.lt || lm[m] > 24 || na[m] == 0 || na[m] > 64 {
            ok_m = false;
        } else {
            feat[m] = off[m];
            mrow[m] = 1u64 << lm[m];
            parts[m] = na[m];
            let unit = na[m] * (mrow[m] / t_len);
            filled[m] = ((off[m] + unit - 1) / unit) * unit;
            kcol[m] = filled[m] / unit;
        }
        m += 1;
    }
    if !ok_m {
        return None;
    }
    let mxb = 1u64 << h.lmx;
    let unit_x = mxb / t_len;
    let nlx = mp.residual_stream_limbs as u64;
    let xb_filled = ((nlx * h.d + unit_x - 1) / unit_x) * unit_x;
    let kxb = xb_filled / unit_x;
    let xb = TenAt { off: 0, nl: nlx, cnt: 1, j_len: h.d };

    let (tau_fc, tau_fl, tau_fs) = try_opt!(build_layer_taus(tables, p3, mp.gcl));
    let (calls, h_calls, fo_shape, fo_pub, kbm) = try_opt!(build_layer_calls_and_forest(
        h, mp, pol_calls, nqk, dkv, lam, t_len, ls, &tau_fc, &tau_fl, &tau_fs,
    ));

    let mut kind_present: [bool; 12] = [false; 12];
    kind_present[0] = true;
    kind_present[1] = true;
    kind_present[2] = true;
    kind_present[3] = true;
    kind_present[4] = true;
    kind_present[9] = true;
    if p3 {
        kind_present[5] = true;
        kind_present[6] = true;
        kind_present[7] = true;
        kind_present[8] = true;
        kind_present[10] = true;
        kind_present[11] = true;
    }
    Some(Lay {
        t_len, lam, n_gr, pd, pf, s2, nw: 2, nn: 2, ni: 2 * lam,
        dq, dkv, nqk, l_pf, l_fe, l_pd, ls, l_dh, ten,
        feat, filled, kcol, mrow, parts, xb_filled, kxb, mxb, xb,
        calls, tau_fc, tau_fl, tau_fs, lam_m, l_ne, kbm, fo_shape, fo_pub, h_calls, kind_present,
    })
}

// ---- Output-Head Layout (`HL`, cp_verify.cpp:1715-1965) ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct HeadLay {
    pub jv: u64,
    pub jva: u64,
    pub o_aw: u64,
    pub o_ra: u64,
    pub o_d1: u64,
    pub o_d2: u64,
    pub o_e: u64,
    pub feat: u64,
    pub filled: u64,
    pub k: u64,
    pub m: u64,
    pub fill_d: u64,
    pub k_d: u64,
    pub m_d: u64,
    pub fill_r: u64,
    pub k_r: u64,
    pub m_r: u64,
    pub kb: u64,
    pub calls: Vec<CallD>,
    pub tau_fe: Vec<u64>,
    pub fs_shape: ForestShape,
    pub fs_pub: Vec<u64>,
    pub h_calls_h: Digest,
}

impl HeadLay {
    pub fn call_specs(&self) -> Vec<LookupCallSpec> {
        let mut out: Vec<LookupCallSpec> = Vec::new();
        let mut i: usize = 0;
        while i < self.calls.len() {
            out.push(self.calls[i].spec.clone());
            i += 1;
        }
        out
    }
}

fn check_h9_no_wrap(h: &ModelHdr, mp: &ModelPolicy, t_len: u64, jv: u64) -> bool {
    let ty: u128 = 1u128 << (1 + LBZ);
    let p2: u128 = 1u128 << 60;
    let ty2 = ty * 257;
    let ty_x = ty * (if mp.residual_stream_limbs == 5 { 4311810305u128 } else { 16843009u128 });
    let bw = WEIGHT_BOUND;
    let bch = CLAMPED_CELL_BOUND;
    let sig_half: u128 = 1u128 << (if mp.residual_stream_limbs == 5 { 38 } else { 29 });
    let sh_b = 2 * (h.d as u128) * bch * bw + 1;
    let r256 = ((1u128 << (8 * EXC)) - 1) / 255;
    let be = ty * r256 + 128 * r256 + 1;
    let max_bch = if bch > 4096 { bch } else { 4096u128 };

    let c1 = ((1u128 << 16) << h.kf) <= p2;
    let c2 = (1u128 << h.mf) + sig_half + (1u128 << (h.kf - 1)) + ((1u128 << 15) << h.kf) + (1u128 << 16) * (ty2 + 32896) < p2;
    let c3 = (1u128 << 8) + (1u128 << (h.dig_sh + 16)) + (1u128 << (h.dig_sh + 31)) <= (1u128 << 40);
    let c4 = sh_b + (1u128 << 40) + (1u128 << 8) * (BIGH as u128) + (1u128 << h.dig_sh) * (ty2 + 32896) + (ty + 128) < p2;
    let c5 = sh_b <= (BIGH as u128) && sh_b + (BIGH as u128) + (1u128 << 32) <= ((1u128 << 16) + 1) * (1u128 << (h.dig_sh + 15));
    let c6 = (BIGH as u128) >= sh_b + (1u128 << (h.dig_sh + 15));
    let c7 = (1u128 << 16) * (be + (1u128 << h.fam_f) + 1) + (1u128 << 16) < p2;
    let c8 = (jv as u128) * (1u128 << h.fam_f) + (1u128 << (8 * EXC)) + ((jv - h.vocab + 1) as u128) * (1u128 << h.fam_f) < p2;
    let c9 = (t_len as u128) * ((1u128 << 40) + (1u128 << 8) * (h.clip_c as u128) + (1u128 << 40)) + (h.theta as u128) * (t_len as u128) < p2;
    let c10 = (t_len as u128) * ((1u128 << 8) + (1u128 << 16)) + (h.cap as u128) < p2;
    let c11 = (1u128 << 40) + (1u128 << 40) + (h.clip_c as u128) < p2;
    let c12 = ty_x + (1u128 << (LBZW + 1)) * 16843009u128 < p2;
    let c13 = (ty2 + 32768) + ((ty2 + max_bch) << 28) < p2 / 2 && ty2 + 32768 + 65536 < (1u128 << 28);
    c1 && c2 && c3 && c4 && c5 && c6 && c7 && c8 && c9 && c10 && c11 && c12 && c13
}

fn validate_head_hdr(h: &ModelHdr, lay: &Lay, jva: u64) -> bool {
    let ok1 = h.mf >= 24 && h.mf <= 47 && h.kf + 14 >= h.mf && h.kf >= 17 && h.kf <= 32 && h.eps_f >= 1 && h.eps_f < (1u64 << 59);
    let ok2 = h.toksrc == 1 && h.theta <= h.clip_c && (h.cap as u64) <= lay.t_len && h.cap < (1u32 << 16);
    let ok3 = h.fam_f == 24 && h.log_s <= 63 && h.dig_sh >= 7 && h.dig_sh <= 8;
    let ok4 = h.tab_s + 4 == h.dig_sh || (h.tab_s >= h.dig_sh + 4 && h.tab_s <= h.dig_sh + 10);
    let ok5 = (jva % lay.s2) == 0 && 2 * h.vocab <= (1u64 << h.fam_f);
    let ok6 = h.lmhf >= h.la && h.lmhf <= 24 && h.nhf != 0 && h.nhf <= 64 && h.lmhd >= h.lt && h.lmhd <= 24 && h.lmhr >= h.lt && h.lmhr <= 24 && h.lmb_h <= 24;
    ok1 && ok2 && ok3 && ok4 && ok5 && ok6
}

fn build_head_tau_fe(h: &ModelHdr) -> Vec<u64> {
    let nq: [u64; 7] = [
        4034748383, 4162825045, 4228380000, 4261543596, 4278222806, 4286586875, 4290775040,
    ];
    let n_const = if h.tab_s < h.dig_sh {
        484u64
    } else {
        nq[(h.tab_s - h.dig_sh - 4) as usize]
    };
    let mut tau_fe: Vec<u64> = Vec::new();
    let mut g_acc: u128 = 1u128 << (h.fam_f + 17);
    let mut u: u64 = 0;
    while u < 65536 {
        tau_fe.push(u + ((((g_acc + 131071) >> 17) as u64) << 16));
        g_acc = (g_acc * (n_const as u128) + 0xFFFF_FFFFu128) >> 32;
        u += 1;
    }
    tau_fe
}

fn sel_u64_if_zero(u_flag: u8, val: u64) -> u64 {
    if u_flag == 0 { val } else { 0 }
}

fn accum_one_head_seg_pub(
    seg: &SegD,
    base_f: usize,
    cs_sh: u32,
    t_len: u64,
    vocab: u64,
    jva: u64,
    fs_pub: &mut [u64],
) {
    let sb = seg.name.as_bytes();
    if sb.len() == 0 || sb[0] != b'H' {
        return;
    }
    let v0 = if slice_eq(sb, b"HE1") { jva } else { 0u64 };
    let start_x = if vocab > v0 { vocab - v0 } else { 0u64 };
    let mut x = start_x;
    while x < seg.n {
        let col = seg.pos[x as usize];
        fs_pub[base_f + ((col >> cs_sh) as usize)] += t_len;
        x += 1;
    }
}

fn accum_one_head_call_pub(
    call: &CallD,
    base_f: usize,
    cs_sh: u32,
    t_len: u64,
    vocab: u64,
    jva: u64,
    fs_pub: &mut [u64],
) {
    let mut j: u64 = 0;
    while j < call.j_len {
        let u_flag = call.used[j as usize];
        let add_v = sel_u64_if_zero(u_flag, t_len);
        fs_pub[base_f + ((j >> cs_sh) as usize)] += add_v;
        j += 1;
    }
    let mut si: usize = 0;
    while si < call.segs.len() {
        accum_one_head_seg_pub(&call.segs[si], base_f, cs_sh, t_len, vocab, jva, fs_pub);
        si += 1;
    }
}

fn accum_head_forest_pub(
    fs_shape: &ForestShape,
    calls: &[CallD],
    h: &ModelHdr,
    lay: &Lay,
    jva: u64,
) -> Option<Vec<u64>> {
    let mut fs_pub: Vec<u64> = Vec::new();
    let mut yi: usize = 0;
    while yi < fs_shape.nt {
        fs_pub.push(0);
        yi += 1;
    }
    let t_len = lay.t_len;
    let vocab = h.vocab;
    let cs_sh = fs_shape.d_t - h.lt;
    let mut ok_c = true;
    let mut qc: usize = 0;
    while qc < calls.len() && ok_c {
        let base_f = fs_shape.first[qc];
        let lhs_j = calls[qc].j_len >> cs_sh;
        let rhs_j = 1u64 << fs_shape.iota[qc];
        if lhs_j != rhs_j {
            ok_c = false;
        } else {
            accum_one_head_call_pub(&calls[qc], base_f, cs_sh, t_len, vocab, jva, &mut fs_pub);
        }
        qc += 1;
    }
    if !ok_c {
        return None;
    }
    match forest_pub_ask(fs_shape, &fs_pub) {
        Ok(_) => Some(fs_pub),
        Err(_) => None,
    }
}

fn build_head_forest_pub(
    fs_shape: &ForestShape,
    calls: &mut [CallD],
    h: &ModelHdr,
    lay: &Lay,
    jva: u64,
) -> Option<Vec<u64>> {
    let mut ok_c = true;
    let mut qi: usize = 0;
    while qi < calls.len() && ok_c {
        if h.iota_h[qi] != fs_shape.iota[qi] {
            ok_c = false;
        } else {
            calls[qi].iota = fs_shape.iota[qi];
        }
        qi += 1;
    }
    let mut q_rem = calls.len();
    while q_rem < 6 && ok_c {
        if h.iota_h[q_rem] != 0 {
            ok_c = false;
        }
        q_rem += 1;
    }
    if !ok_c {
        return None;
    }
    accum_head_forest_pub(fs_shape, calls, h, lay, jva)
}

fn build_head_calls_and_forest(
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    pol_calls_h: &[CallLine],
    jv: u64,
    jva: u64,
    nrh: u64,
    tau_fe: &[u64],
) -> Option<(Vec<CallD>, Digest, ForestShape, Vec<u64>, u64)> {
    let r16 = ArrayName::from_bytes(b"R16");
    let r8 = ArrayName::from_bytes(b"R8");
    let fc = ArrayName::from_bytes(b"FC");
    let fe = ArrayName::from_bytes(b"FE");
    let mut sd: Vec<SegSpec> = Vec::new();
    sd.push(SegSpec { name: ArrayName::from_bytes(b"NF"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"NFH"), kind: r16, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"HD0"), kind: r16, n: jv, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"HD1"), kind: r16, n: jv, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"ROW"), kind: r8, n: nrh, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"HD2"), kind: r8, n: jv, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"CNF"), kind: fc, n: h.d, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"HE0"), kind: fe, n: jva, moe: false });
    sd.push(SegSpec { name: ArrayName::from_bytes(b"HE1"), kind: fe, n: jv - jva, moe: false });

    let mut calls = try_opt!(match_call_list(&sd, pol_calls_h, 6, false));
    let h_calls_h = try_opt!(hash_calls_text(b"callH ", &calls));
    let nmin_h = if mp.nmin_h_seen { mp.nmin_h } else { h.nmin };
    let fl_h = if nmin_h > h.lt { nmin_h - h.lt } else { 0 };
    let mut specs: Vec<LookupCallSpec> = Vec::new();
    let mut ok_c = true;
    let mut q: usize = 0;
    while q < calls.len() && ok_c {
        place_call_d(&mut calls[q], fl_h);
        let n_bits = calls[q].l_j + h.lt;
        let k_bits: u32 = if slice_eq(calls[q].kind.as_bytes(), b"R8") { 8 } else { 16 };
        let is_fc = slice_eq(calls[q].kind.as_bytes(), b"FC");
        let is_fe = slice_eq(calls[q].kind.as_bytes(), b"FE");
        let (fn_kind, t0, has_tau, tau_vec) = if is_fc {
            (1u32, 32768u64, true, lay.tau_fc.clone())
        } else if is_fe {
            (1u32, 0u64, true, tau_fe.to_vec())
        } else {
            (0u32, 0u64, false, Vec::new())
        };
        if n_bits < 10 || n_bits < nmin_h || n_bits > 44 || n_bits < h.la || calls[q].l_j < lay.ls {
            ok_c = false;
        } else {
            let sp = LookupCallSpec { k: k_bits, n: n_bits, kappa: 5, fn_kind, t0, has_tau, tau: tau_vec };
            calls[q].spec = sp.clone();
            specs.push(sp);
        }
        q += 1;
    }
    if !ok_c {
        return None;
    }
    let fs_shape = match forest_shape(&specs, mp.lidb) {
        Ok(s) => s,
        Err(_) => return None,
    };
    if fs_shape.d_t < h.la {
        return None;
    }
    let kb = try_opt!(forest_plane_cols(&fs_shape, h.lmb_h));
    let fs_pub = try_opt!(build_head_forest_pub(&fs_shape, &mut calls, h, lay, jva));
    Some((calls, h_calls_h, fs_shape, fs_pub, kb))
}

pub fn build_head_layout(
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    pol_calls_h: &[CallLine],
) -> Option<HeadLay> {
    if h.vocab < 2 || lay.s2 == 0 {
        return None;
    }
    let jv = ((h.vocab + lay.s2 - 1) / lay.s2) * lay.s2;
    let cl_jv = ceil_log2(jv);
    if cl_jv < 1 || cl_jv >= 64 {
        return None;
    }
    let jva = 1u64 << (cl_jv - 1);
    if !validate_head_hdr(h, lay, jva) {
        return None;
    }
    let o_aw = 0u64;
    let o_ra = 2 * h.d;
    let o_d1 = 4 * h.d;
    let o_d2 = 4 * h.d + 2 * jv;
    let o_e = 4 * h.d + 3 * jv;
    let feat = 4 * h.d + (3 + (EXC as u64)) * jv;
    let m = 1u64 << h.lmhf;
    let unit = (h.nhf as u64) * (m / lay.t_len);
    let filled = ((feat + unit - 1) / unit) * unit;
    let k = filled / unit;
    let m_d = 1u64 << h.lmhd;
    let unit_d = m_d / lay.t_len;
    let fill_d = ((2 * h.d + unit_d - 1) / unit_d) * unit_d;
    let k_d = fill_d / unit_d;
    let m_r = 1u64 << h.lmhr;
    let unit_r = m_r / lay.t_len;
    let nrh = led_nrh(mp.residual_stream_limbs) as u64;
    let fill_r = ((nrh + unit_r - 1) / unit_r) * unit_r;
    let k_r = fill_r / unit_r;

    let tau_fe = build_head_tau_fe(h);
    let (calls, h_calls_h, fs_shape, fs_pub, kb) = try_opt!(build_head_calls_and_forest(
        h, mp, lay, pol_calls_h, jv, jva, nrh, &tau_fe,
    ));
    if !check_h9_no_wrap(h, mp, lay.t_len, jv) {
        return None;
    }
    Some(HeadLay {
        jv, jva, o_aw, o_ra, o_d1, o_d2, o_e, feat, filled, k, m,
        fill_d, k_d, m_d, fill_r, k_r, m_r, kb, calls, tau_fe, fs_shape, fs_pub, h_calls_h,
    })
}

// ---- Attention Shape (`AFork`, vf_attention_shape.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct AttnShD {
    pub c_val: u64,
    pub rho: u64,
    pub n_hd: u64,
    pub om: u64,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct APiece {
    pub seg: u32,
    pub lam: u64,
    pub a: u64,
    pub b: u32,
    pub off: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ACall {
    pub name: ArrayName,
    pub kind: ArrayName,
    pub sh: u32,
    pub segs: Vec<u32>,
    pub pcs: Vec<APiece>,
    pub tot: u64,
    pub spec: LookupCallSpec,
    pub iota: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct AttnShape {
    pub lt: u32,
    pub l_b: u32,
    pub lgk: u32,
    pub l_dh: u32,
    pub ll: u32,
    pub sx: u32,
    pub rx: u32,
    pub k_fd: u32,
    pub lms: u32,
    pub la: u32,
    pub lmb: u32,
    pub nmin: u32,
    pub h_heads: u64,
    pub nas: u64,
    pub wc_h: u64,
    pub wc_o: u64,
    pub wc_q: u64,
    pub sh: Vec<u32>,
    pub t_len: u64,
    pub b_tile: u64,
    pub n_t: u64,
    pub h_p: u64,
    pub g_kv: u64,
    pub ha: u64,
    pub dh: u64,
    pub dq: u64,
    pub dkv: u64,
    pub lam: u64,
    pub u0: u64,
    pub ln_t: u32,
    pub n_m: u32,
    pub n_d: u32,
    pub ls: u32,
    pub texp: Vec<u64>,
    pub calls: Vec<ACall>,
    pub k_as: u64,
    pub kb_a: u64,
    pub feat_h: u64,
    pub feat_o: u64,
    pub feat_q: u64,
    pub fill_h: u64,
    pub fill_o: u64,
    pub fill_q: u64,
    pub o_mr: u64,
    pub o_zr: u64,
    pub o_ib: u64,
    pub o_rh: u64,
    pub o_rhp: u64,
    pub o_q: u64,
    pub o_k: u64,
    pub o_v: u64,
    pub o_o: u64,
    pub at_q: TenAt,
    pub at_k: TenAt,
    pub at_v: TenAt,
    pub at_o: TenAt,
    pub s_max: u64,
    pub fs_shape: ForestShape,
    pub fs_pub: Vec<u64>,
}

impl AttnShape {
    pub fn shd(&self, sh: u32) -> AttnShD {
        let c_val = self.u0 << sh;
        let rho = 65536 - (1u64 << sh);
        let n_hd = (4 * self.s_max + 1 + rho - 1) / rho;
        let om = 2 * self.s_max + c_val;
        AttnShD { c_val, rho, n_hd, om }
    }

    pub fn seg_b(&self, s: u32) -> u32 {
        if s == S_RM || s == S_FM {
            self.n_m
        } else if s == S_RD || s == S_FD {
            self.n_d
        } else if s == S_WL {
            1 + self.lgk + self.lt + self.l_dh
        } else if s == S_WH {
            self.lgk + self.lt + self.l_dh
        } else {
            self.lgk + self.lt
        }
    }

    pub fn cover(&self, p: u64, sg: u64) -> (u64, u64) {
        if sg < p {
            (p, sg)
        } else {
            (self.n_t - 1 - p, sg - p)
        }
    }

    pub fn call_specs(&self) -> Vec<LookupCallSpec> {
        let mut out: Vec<LookupCallSpec> = Vec::new();
        let mut i: usize = 0;
        while i < self.calls.len() {
            out.push(self.calls[i].spec.clone());
            i += 1;
        }
        out
    }
}

fn parse_attn_seg_id(name: &[u8]) -> Option<u32> {
    if slice_eq(name, b"RM") {
        Some(S_RM)
    } else if slice_eq(name, b"RD") {
        Some(S_RD)
    } else if slice_eq(name, b"FM") {
        Some(S_FM)
    } else if slice_eq(name, b"FD") {
        Some(S_FD)
    } else if slice_eq(name, b"WL") {
        Some(S_WL)
    } else if slice_eq(name, b"WH") {
        Some(S_WH)
    } else if slice_eq(name, b"IX") {
        Some(S_IX)
    } else {
        None
    }
}

fn attn_seg_name(s: u32) -> [u8; 2] {
    if s == S_RM {
        [b'R', b'M']
    } else if s == S_RD {
        [b'R', b'D']
    } else if s == S_FM {
        [b'F', b'M']
    } else if s == S_FD {
        [b'F', b'D']
    } else if s == S_WL {
        [b'W', b'L']
    } else if s == S_WH {
        [b'W', b'H']
    } else {
        [b'I', b'X']
    }
}

pub fn hash_calls_a(pol_calls_a: &[CallLine]) -> Option<Digest> {
    if pol_calls_a.len() == 0 || pol_calls_a.len() > 12 {
        return None;
    }
    let mut text: Vec<u8> = Vec::new();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < pol_calls_a.len() && ok_flag {
        let ln = &pol_calls_a[i];
        push_bytes_vec(&mut text, b"callA ");
        push_bytes_vec(&mut text, ln.name.as_bytes());
        text.push(b' ');
        push_bytes_vec(&mut text, ln.kind.as_bytes());
        let mut si: usize = 0;
        while si < ln.segs.len() && ok_flag {
            match parse_attn_seg_id(ln.segs[si].as_bytes()) {
                Some(sid) => {
                    text.push(b' ');
                    let nm = attn_seg_name(sid);
                    text.push(nm[0]);
                    text.push(nm[1]);
                }
                None => ok_flag = false,
            }
            si += 1;
        }
        text.push(b'\n');
        i += 1;
    }
    if !ok_flag {
        return None;
    }
    hash_text_h73(&text)
}

fn unique_sorted_u32(v: &[u32]) -> Vec<u32> {
    let mut out = v.to_vec();
    let mut a: usize = 1;
    while a < out.len() {
        let mut k = a;
        while k > 0 && out[k - 1] > out[k] {
            let tmp = out[k - 1];
            out[k - 1] = out[k];
            out[k] = tmp;
            k -= 1;
        }
        a += 1;
    }
    let mut uniq: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < out.len() {
        if i == 0 || out[i] != out[i - 1] {
            uniq.push(out[i]);
        }
        i += 1;
    }
    uniq
}

fn append_u32_name(base: ArrayName, val: u32) -> ArrayName {
    let mut out = base.as_bytes().to_vec();
    let mut digits: Vec<u8> = Vec::new();
    let mut v = val;
    if v == 0 {
        digits.push(b'0');
    } else {
        while v > 0 && digits.len() < 4 {
            digits.push(b'0' + ((v % 10) as u8));
            v /= 10;
        }
    }
    let cnt = digits.len();
    let mut i: usize = 0;
    while i < cnt && out.len() < 8 {
        out.push(digits[cnt - 1 - i]);
        i += 1;
    }
    ArrayName::from_bytes(&out)
}

fn validate_attn_hdr_and_no_wrap(
    h: &ModelHdr,
    lay: &Lay,
    sh_group: &[u32],
    texp: &[u64],
    shs: &[u32],
    u0: u64,
    s_max: u64,
    n_d: u32,
    wc_o: u64,
    wc_q: u64,
) -> bool {
    let ok1 = (h.gk & (h.gk - 1)) == 0 && h.lmh >= h.lt && h.lmh <= 24 && h.lmo >= h.lt && h.lmo <= 24 && h.lmb_a <= 24 && h.lms <= 24 && h.nas != 0 && h.nas <= 64;
    let ok2 = h.lt >= 2 && h.lt <= 16 && h.l_b <= h.lt - 2 && h.sx >= 1 && h.sx <= 14 && h.rx >= 1 && h.rx <= 12 && h.lt + h.sx + 1 <= 24;
    let ok3 = texp.len() != 0 && sh_group.len() == (lay.lam as usize) && h.k_fd >= 8 && h.k_fd <= 16 && h.nmin >= 10;
    let ok4 = h.h_heads != 0 && (h.h_heads % h.gk) == 0 && h.lms <= n_d && h.lms >= 1;
    let ok5 = (1u64 << h.la) <= wc_o * lay.t_len && (1u64 << h.la) <= wc_q * lay.t_len && (wc_o % (1u64 << lay.ls)) == 0 && (wc_q % (1u64 << lay.ls)) == 0;
    if !ok1 || !ok2 || !ok3 || !ok4 || !ok5 {
        return false;
    }
    let ty: u128 = 1u128 << (1 + LBZ);
    let p2: u128 = 1u128 << 60;
    let p61: u128 = (1u128 << 61) - 1;
    let ty2 = ty * 257;
    let ty4 = ty * 16843009u128;
    let mut ok_sh = true;
    let mut si: usize = 0;
    while si < shs.len() && ok_sh {
        let sh = shs[si];
        if sh < 4 || sh > 12 {
            ok_sh = false;
        } else {
            let c_val = u0 << sh;
            let rho = 65536 - (1u64 << sh);
            let n_hd = (4 * s_max + 1 + rho - 1) / rho;
            let rows = 1u64 << h.k_fd;
            let lhs3 = 6 * (s_max as u128) + 2 * (c_val as u128) + 3 * 65536 + (1u128 << 32)
                + ((1u128 << 33) * (ty2 + 128 + (1u128 << h.sx)));
            let lhs4 = 6 * (s_max as u128) + 2 * (c_val as u128) + 3 * 65536;
            if rows < u0 + n_hd || rows - u0 - n_hd > n_hd || c_val + 65536 > (1u64 << 24) || lhs3 >= p61 || lhs4 >= (1u128 << 32) {
                ok_sh = false;
            }
        }
        si += 1;
    }
    let ts: u128 = (lay.t_len as u128) << h.sx;
    let n1 = ty4 + (s_max as u128) < p2;
    let n2 = ((1u128 << 40) * ty + (1u128 << 20) * (ty + 128) + ty + 128 + (1u128 << 41)) < p61 && ty + 128 + 256 < (1u128 << 20);
    let n5 = ts + ty4 < p2;
    let n6 = 2 * ts * (CLAMP as u128) + ts + 2 * ts * ty2 + 2 * ts + 1 + 65536 * (ty + 128) + 65536 < p2;
    let n9 = ((1u128 << (16 - h.lt)) * 2 * (lay.t_len as u128)) < p2;
    ok_sh && n1 && n2 && n5 && n6 && n9
}

fn attn_kind_id(kb: &[u8]) -> u8 {
    if slice_eq(kb, b"KR") {
        1
    } else if slice_eq(kb, b"KFD") {
        2
    } else if slice_eq(kb, b"R16") {
        3
    } else if slice_eq(kb, b"WH") {
        4
    } else {
        0
    }
}

fn attn_valid_kind_seg(kid: u8, s: u32) -> bool {
    if kid == 1 {
        s == S_RM || s == S_RD
    } else if kid == 2 {
        s == S_FM || s == S_FD
    } else if kid == 3 {
        s == S_WL || s == S_IX
    } else if kid == 4 {
        s == S_WH
    } else {
        false
    }
}

fn parse_attn_call_segs(pol_calls_a: &[CallLine]) -> Option<Vec<Vec<u32>>> {
    if pol_calls_a.len() == 0 || pol_calls_a.len() > 12 {
        return None;
    }
    let mut seen_mask: u8 = 0;
    let mut parsed_segs: Vec<Vec<u32>> = Vec::new();
    let mut ok_l = true;
    let mut li: usize = 0;
    while li < pol_calls_a.len() && ok_l {
        let ln = &pol_calls_a[li];
        let kid = attn_kind_id(ln.kind.as_bytes());
        if ln.segs.len() == 0 || kid == 0 {
            ok_l = false;
        } else {
            let mut seg_ids: Vec<u32> = Vec::new();
            let mut k: usize = 0;
            while k < ln.segs.len() && ok_l {
                match parse_attn_seg_id(ln.segs[k].as_bytes()) {
                    Some(s) => {
                        let valid_pair = attn_valid_kind_seg(kid, s);
                        let bit = if s < 7 { 1u8 << s } else { 0u8 };
                        if !valid_pair || bit == 0 || (seen_mask & bit) != 0 {
                            ok_l = false;
                        } else {
                            seen_mask |= bit;
                            seg_ids.push(s);
                        }
                    }
                    None => ok_l = false,
                }
                k += 1;
            }
            parsed_segs.push(seg_ids);
        }
        li += 1;
    }
    if !ok_l || seen_mask != 0x7fu8 {
        return None;
    }
    Some(parsed_segs)
}

fn parse_and_expand_attn_calls(pol_calls_a: &[CallLine], shs: &[u32]) -> Option<Vec<ACall>> {
    let parsed_segs = try_opt!(parse_attn_call_segs(pol_calls_a));
    let one_sh = shs.len() == 1;
    let mut calls: Vec<ACall> = Vec::new();
    let mut cli: usize = 0;
    while cli < pol_calls_a.len() {
        let ln = &pol_calls_a[cli];
        let is_k = ln.kind.len > 0 && ln.kind.buf[0] == b'K';
        if is_k {
            let mut shi: usize = 0;
            while shi < shs.len() {
                let sh_v = shs[shi];
                let nm = if one_sh { ln.name } else { append_u32_name(ln.name, sh_v) };
                calls.push(ACall {
                    name: nm,
                    kind: ln.kind,
                    sh: sh_v,
                    segs: parsed_segs[cli].clone(),
                    pcs: Vec::new(),
                    tot: 0,
                    spec: LookupCallSpec { k: 0, n: 0, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: Vec::new() },
                    iota: 0,
                });
                shi += 1;
            }
        } else {
            calls.push(ACall {
                name: ln.name,
                kind: ln.kind,
                sh: 0,
                segs: parsed_segs[cli].clone(),
                pcs: Vec::new(),
                tot: 0,
                spec: LookupCallSpec { k: 0, n: 0, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: Vec::new() },
                iota: 0,
            });
        }
        cli += 1;
    }
    if calls.len() > 12 {
        return None;
    }
    Some(calls)
}

fn build_one_attn_call_spec(
    call: &mut ACall,
    h: &ModelHdr,
    lay: &Lay,
    sh_group: &[u32],
    texp: &[u64],
    u0: u64,
    s_max: u64,
    lgk: u32,
    ha: u64,
    lam: u64,
    n_m: u32,
    n_d: u32,
) -> Option<LookupCallSpec> {
    let by_sh = call.kind.len > 0 && call.kind.buf[0] == b'K';
    let sh_c = call.sh;
    let mut pcs: Vec<APiece> = Vec::new();
    let mut si: usize = 0;
    while si < call.segs.len() {
        let seg = call.segs[si];
        let b_val = if seg == S_RM || seg == S_FM {
            n_m
        } else if seg == S_RD || seg == S_FD {
            n_d
        } else if seg == S_WL {
            1 + lgk + h.lt + lay.l_dh
        } else if seg == S_WH {
            lgk + h.lt + lay.l_dh
        } else {
            lgk + h.lt
        };
        let mut l_i: u64 = 0;
        while l_i < lam {
            if !by_sh || sh_group[l_i as usize] == sh_c {
                let mut a_i: u64 = 0;
                while a_i < ha {
                    pcs.push(APiece { seg, lam: l_i, a: a_i, b: b_val, off: 0 });
                    a_i += 1;
                }
            }
            l_i += 1;
        }
        si += 1;
    }
    let mut a_s: usize = 1;
    while a_s < pcs.len() {
        let mut k = a_s;
        while k > 0 && pcs[k - 1].b < pcs[k].b {
            let tmp = pcs[k - 1];
            pcs[k - 1] = pcs[k];
            pcs[k] = tmp;
            k -= 1;
        }
        a_s += 1;
    }
    let mut off: u64 = 0;
    let mut pi: usize = 0;
    while pi < pcs.len() {
        pcs[pi].off = off;
        off += 1u64 << pcs[pi].b;
        pi += 1;
    }
    let mut n_bits = ceil_log2(off);
    if n_bits < h.nmin {
        n_bits = h.nmin;
    }
    if n_bits < 10 || n_bits > 44 {
        return None;
    }
    let kb = call.kind.as_bytes();
    let sp = if slice_eq(kb, b"KR") {
        let mut tau: Vec<u64> = Vec::new();
        let mut t: u64 = 0;
        while t < 65536 {
            let flag: u64 = if t >= (1u64 << sh_c) { 1u64 << 40 } else { 0 };
            tau.push((t & 255) + ((t >> 8) << 20) + flag);
            t += 1;
        }
        LookupCallSpec { k: 16, n: n_bits, kappa: 5, fn_kind: 2, t0: 0, has_tau: true, tau }
    } else if slice_eq(kb, b"WH") {
        let mut tau: Vec<u64> = Vec::new();
        let mut t: u64 = 0;
        while t < 65536 {
            tau.push((t & 255) + ((t >> 8) << 20));
            t += 1;
        }
        LookupCallSpec { k: 16, n: n_bits, kappa: 5, fn_kind: 2, t0: 0, has_tau: true, tau }
    } else if slice_eq(kb, b"R16") {
        LookupCallSpec { k: 16, n: n_bits, kappa: 5, fn_kind: 0, t0: 0, has_tau: false, tau: Vec::new() }
    } else {
        let c_val = u0 << sh_c;
        let rho = 65536 - (1u64 << sh_c);
        let n_hd = (4 * s_max + 1 + rho - 1) / rho;
        let rows = 1u64 << h.k_fd;
        let mut tau: Vec<u64> = Vec::new();
        let mut t: u64 = 0;
        while t < rows {
            let v = if t < u0 {
                (t << sh_c) + (texp[t as usize] << 33)
            } else if t < u0 + n_hd {
                c_val - (1u64 << sh_c) + rho * (t - u0) + (1u64 << 32)
            } else {
                c_val - (1u64 << sh_c) + rho * (t - u0 - n_hd) + rho / 2 + (1u64 << 32)
            };
            tau.push(v);
            t += 1;
        }
        LookupCallSpec { k: h.k_fd, n: n_bits, kappa: 5, fn_kind: 1, t0: u0, has_tau: true, tau }
    };
    call.pcs = pcs;
    call.tot = off;
    call.spec = sp.clone();
    Some(sp)
}

fn build_attn_calls_forest(
    calls: &mut [ACall],
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    sh_group: &[u32],
    texp: &[u64],
    u0: u64,
    s_max: u64,
    lgk: u32,
    ha: u64,
    lam: u64,
    n_m: u32,
    n_d: u32,
) -> Option<(ForestShape, Vec<u64>, u64)> {
    let mut specs: Vec<LookupCallSpec> = Vec::new();
    let mut ok_l = true;
    let mut qi: usize = 0;
    while qi < calls.len() && ok_l {
        match build_one_attn_call_spec(&mut calls[qi], h, lay, sh_group, texp, u0, s_max, lgk, ha, lam, n_m, n_d) {
            Some(sp) => specs.push(sp),
            None => ok_l = false,
        }
        qi += 1;
    }
    if !ok_l {
        return None;
    }
    let fs_shape = match forest_shape(&specs, mp.lidb) {
        Ok(s) => s,
        Err(_) => return None,
    };
    if (h.iota_a0 as u64) != 32 + (fs_shape.d_t as u64) {
        return None;
    }
    if fs_shape.d_t < h.lms || fs_shape.d_t < h.lt.saturating_add(lay.l_dh) {
        return None;
    }
    let kb_a = try_opt!(forest_plane_cols(&fs_shape, h.lmb_a));
    let mut fs_pub: Vec<u64> = Vec::new();
    let mut yi: usize = 0;
    while yi < fs_shape.nt {
        fs_pub.push(0);
        yi += 1;
    }
    let mut qj: usize = 0;
    while qj < calls.len() && ok_l {
        calls[qj].iota = fs_shape.iota[qj];
        let total_n = 1u64 << calls[qj].spec.n;
        let tot = calls[qj].tot;
        if tot < total_n {
            match crate::iop::lookup::forest_pub_run(&fs_shape, &mut fs_pub, qj, tot, total_n - tot) {
                Ok(_) => {}
                Err(_) => ok_l = false,
            }
        }
        qj += 1;
    }
    if !ok_l {
        return None;
    }
    match forest_pub_ask(&fs_shape, &fs_pub) {
        Ok(_) => Some((fs_shape, fs_pub, kb_a)),
        Err(_) => None,
    }
}

fn token_factor_unit_ok(u: &crate::layers::weights::WsUnit, lk: u32) -> bool {
    if u.kind_x != 12 && u.kind_x != 13 {
        return true;
    }
    let mut any_a = false;
    let mut tok_ok = true;
    let mut gi: usize = 0;
    while gi < u.groups.len() && tok_ok {
        let g = u.groups[gi];
        let is_a = match g.cls {
            WsGrpClass::A => true,
            WsGrpClass::E => false,
        };
        if is_a {
            any_a = true;
            let cg = ceil_log2(g.r_len);
            if cg < 1 || cg > lk || !g.a_taken() {
                tok_ok = false;
            }
        }
        gi += 1;
    }
    tok_ok && any_a
}

/// Exact counterpart of `cp_verify.cpp` lines 1613-1663 (`policy-weight-kind`,
/// `header-absent-kind`, `policy-weight-width-emb`, `shape-V`, `hid-vocab-cols`,
/// `tokenFactorTaken`, `tokenFactorUnits`, `shape-theta0`).
pub fn validate_model_weight_policy(
    h: &ModelHdr,
    y: &Lay,
    ws_lay: &WsLay,
    lk_w: u32,
) -> bool {
    let mut k: usize = 0;
    let mut wb_ok = true;
    while k < 12 && wb_ok {
        if !y.kind_present[k] {
            if h.wb[k] != 0 {
                wb_ok = false;
            }
        } else if h.wb[k] != WEIGHT_WIDTH_BITS {
            wb_ok = false;
        }
        k += 1;
    }
    if !wb_ok {
        return false;
    }
    if h.vocab < 2 || h.vocab > (1u64 << 24) {
        return false;
    }
    if h.wb_h[0] != 21 || h.wb_h[1] != WEIGHT_WIDTH_BITS {
        return false;
    }
    let c_v = ceil_log2(h.vocab);
    if c_v < 1 || c_v > lk_w {
        return false;
    }
    if h.theta0 == 0 {
        return false;
    }
    let mut ui: usize = 0;
    let mut tok_ok = true;
    while ui < ws_lay.units.len() && tok_ok {
        if !token_factor_unit_ok(&ws_lay.units[ui], ws_lay.lk) {
            tok_ok = false;
        }
        ui += 1;
    }
    tok_ok
}

pub fn build_attn_shape(
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    pol_calls_a: &[CallLine],
    sh_group: &[u32],
    texp: &[u64],
) -> Option<AttnShape> {
    if h.gk == 0 || h.lt < 2 || h.lt > 16 || h.lmh < h.lt || h.lmh > 24 || h.lmo < h.lt || h.lmo > 24 {
        return None;
    }
    let lgk = ceil_log2(h.gk);
    let t_len = lay.t_len;
    let b_tile = 1u64 << h.l_b;
    let ln_t = h.lt - h.l_b;
    let n_t = 1u64 << ln_t;
    let h_p = n_t / 2;
    let g_kv = h.gk;
    let dh = h.dh;
    let dq = lay.dq;
    let dkv = lay.dkv;
    let lam = lay.lam;
    let ls = lay.ls;
    let u0 = texp.len() as u64;
    let s_max = dh * (CLAMP as u64) * (CLAMP as u64);
    let n_m = lgk + 2 * h.lt - 1;
    let n_d = lgk + h.lt + h.l_b;
    let wc_h = (1u64 << h.lmh) / t_len;
    let wc_o = (1u64 << h.lmo) / t_len;
    let wc_q = lay.mrow[3] / t_len;
    let shs = unique_sorted_u32(sh_group);
    if !validate_attn_hdr_and_no_wrap(h, lay, sh_group, texp, &shs, u0, s_max, n_d, wc_o, wc_q) {
        return None;
    }
    let ha = h.h_heads / g_kv;
    let mut calls = try_opt!(parse_and_expand_attn_calls(pol_calls_a, &shs));
    let (fs_shape, fs_pub, kb_a) = try_opt!(build_attn_calls_forest(
        &mut calls, h, mp, lay, sh_group, texp, u0, s_max, lgk, ha, lam, n_m, n_d,
    ));

    let cells = 5 * lam * ha * ((1u64 << n_m) + (1u64 << n_d));
    let unit_s = (h.nas as u64) << h.lms;
    let k_as = ((cells + unit_s - 1) / unit_s) * (h.nas as u64);
    let o_mr = 0u64;
    let o_zr = 4 * lam * h.h_heads;
    let o_ib = 8 * lam * h.h_heads;
    let feat_h = o_ib + lam * (h.lt as u64) * h.h_heads;
    let o_rh = 0u64;
    let o_rhp = lam * dq;
    let feat_o = 2 * lam * dq;
    let o_q = 0u64;
    let o_k = 2 * lam * dq;
    let o_v = o_k + 2 * lam * dkv;
    let o_o = o_v + 2 * lam * dkv;
    let feat_q = o_o + 2 * lam * dq;
    let fill_h = ((feat_h + wc_h - 1) / wc_h) * wc_h;
    let fill_o = ((feat_o + wc_o - 1) / wc_o) * wc_o;
    let fill_q = ((feat_q + wc_q - 1) / wc_q) * wc_q;
    if fill_q != lay.filled[3] || feat_q != lay.feat[3] || (dh % lay.s2) != 0 {
        return None;
    }
    Some(AttnShape {
        lt: h.lt, l_b: h.l_b, lgk, l_dh: lay.l_dh, ll: h.ll, sx: h.sx, rx: h.rx, k_fd: h.k_fd,
        lms: h.lms, la: h.la, lmb: h.lmb_a, nmin: h.nmin, h_heads: h.h_heads, nas: h.nas as u64,
        wc_h, wc_o, wc_q, sh: sh_group.to_vec(), t_len, b_tile, n_t, h_p, g_kv, ha, dh, dq,
        dkv, lam, u0, ln_t, n_m, n_d, ls, texp: texp.to_vec(), calls, k_as, kb_a,
        feat_h, feat_o, feat_q, fill_h, fill_o, fill_q,
        o_mr, o_zr, o_ib, o_rh, o_rhp, o_q, o_k, o_v, o_o,
        at_q: TenAt { off: o_q, nl: 2, cnt: lam, j_len: dq },
        at_k: TenAt { off: o_k, nl: 2, cnt: lam, j_len: dkv },
        at_v: TenAt { off: o_v, nl: 2, cnt: lam, j_len: dkv },
        at_o: TenAt { off: o_o, nl: 2, cnt: lam, j_len: dq },
        s_max, fs_shape, fs_pub,
    })
}

// ---- q9 no-overflow check (cp_verify.cpp:1503-1602) ----

fn q9_site(k: u32, form: u32, a: u128, sp: u128, qb: u128, ty: u128, ty2: u128) -> bool {
    let p2: u128 = 1u128 << 60;
    let kh = if k > 16 { k } else { 16 };
    if (sp << kh) > p2 {
        return false;
    }
    let t = if k < 16 { 16 - k } else { 0 };
    let form_term = if form == 1 {
        (1u128 << 16) * (ty + 128)
    } else if form == 2 {
        (1u128 << 16) * (ty2 + 32896)
    } else {
        0u128
    };
    (((a + (1u128 << (k - 1)) + (qb << k)) << t) + form_term) < p2
}

fn check_q9_one_layer(
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    kl: &KlScales,
    l: usize,
    acc: u128,
    lsg: u32,
    p3: bool,
    bu: u128,
    g_q: u128,
    g_sp: u128,
    ty: u128,
    ty2: u128,
    p2: u128,
) -> bool {
    let rec = &kl.layers[l];
    let mo = p3 && ((l % 2) == 1);
    if !q9_site(rec.kg, h.hf[KGD], acc, g_sp, g_q, ty, ty2)
        || !q9_site(rec.ku, h.hf[KUD], acc, 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(rec.k1, 2, (1u128 << rec.m1) + (1u128 << (lsg - 1)), 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(rec.k2, 2, (1u128 << rec.m2) + (1u128 << (lsg - 1)), 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(rec.kd, h.hf[KDD], (h.f as u128) * (SMAXTOP + 1) * bu * WEIGHT_BOUND, 1u128 << (lsg + 2), 1u128 << (lsg + 1), ty, ty2)
        || !q9_site(rec.kq, h.hf[KQ_], 2 * (1u128 << h.cs) * acc, 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(rec.kk, h.hf[KQ_], 2 * (1u128 << h.cs) * acc, 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(rec.ko, h.hf[KO_], (lay.dq as u128) * CLAMPED_CELL_BOUND * WEIGHT_BOUND, 1u128 << (lsg + 2), 1u128 << (lsg + 1), ty, ty2)
        || !q9_site(rec.kv, h.hf[KV_], acc, 1u128 << 16, 1u128 << 15, ty, ty2)
    {
        return false;
    }
    if !mo {
        return true;
    }
    let mrec = &kl.moe[l / 2];
    let lr_sp = if mp.rcl { 16 * ty2 + 15 } else { 1u128 << 15 };
    let lr_qb = if mp.rcl { 8 * ty2 + 7 } else { 1u128 << 14 };
    if !q9_site(mrec.kg_r, h.hf[KGD], acc, g_sp, g_q, ty, ty2)
        || !q9_site(mrec.ku_r, h.hf[KUD], acc, 1u128 << 16, 1u128 << 15, ty, ty2)
        || !q9_site(mrec.kr, h.hf[KR_], acc, lr_sp, lr_qb, ty, ty2)
    {
        return false;
    }
    if mp.rcl {
        let b1 = ((acc + (1u128 << (mrec.kr - 1))) >> (mrec.kr + 3)) + 1 + (1u128 << 15) + (1u128 << 16);
        let b2 = 32 * ty;
        let b3 = (ty2 + (1u128 << 15)) + (1u128 << 25) * (ty2 + ty) + (1u128 << 39);
        if b1 >= (1u128 << 25) || b2 >= p2 || b3 >= p2 {
            return false;
        }
    }
    true
}

pub fn check_q9_no_wrap(h: &ModelHdr, mp: &ModelPolicy, lay: &Lay, kl: &KlScales) -> bool {
    let ty: u128 = 1u128 << (1 + LBZ);
    let p2: u128 = 1u128 << 60;
    let ty2 = ty * 257;
    let ty3 = ty * 65793;
    let acc = (h.d as u128) * CLAMPED_CELL_BOUND * WEIGHT_BOUND;
    let lsg: u32 = if mp.residual_stream_limbs == 5 { 39 } else { 30 };
    let p3 = h.ne > 0;
    let bu: u128 = 1u128 << LBU;
    let g_q: u128 = if mp.gcl { 128 + (1u128 << 22) } else { 1u128 << 15 };
    let g_sp: u128 = if mp.gcl { 2 * g_q + 1 } else { 1u128 << 16 };
    let mut ok = true;
    let mut l: usize = 0;
    while l < (h.l_layers as usize) && ok {
        if !check_q9_one_layer(h, mp, lay, kl, l, acc, lsg, p3, bu, g_q, g_sp, ty, ty2, p2) {
            ok = false;
        }
        l += 1;
    }
    if !ok {
        return false;
    }
    if p3 {
        if ((2 * ty2 + 1) << 16) > p2
            || (1u128 << 16) * CLAMPED_CELL_BOUND + (1u128 << 15) + (1u128 << 16) * ty2 >= p2
            || (1u128 << 15) + (1u128 << 14) + (1u128 << 17) * ty3 >= p2 / 2
            || (h.ne as u128) * ty * ty2 + ty2 + (h.ne as u128) * ty >= p2
            || (h.ne as u128) * ty + 1 >= p2
        {
            return false;
        }
        if mp.gcl {
            if (ty2 + 49152) + ((ty + 128) << 28) + (1u128 << 40) >= p2 / 2
                || ty2 + 49152 + 65536 >= (1u128 << 28)
                || (1u128 << 40) + 49152 <= ty2 + 32767 + ((1u128 << 16) << 17)
            {
                return false;
            }
        }
    }
    if (1u128 << 16) * (ty2 + 32896) >= p2
        || (ty2 + 32768) + ((ty2 + 4096) << 28) >= p2 / 2
        || ty2 + 32768 + 65536 >= (1u128 << 28)
        || (mp.residual_stream_limbs as u128) * (h.d as u128) * ty * ty >= (1u128 << 53)
    {
        return false;
    }
    if mp.residual_stream_limbs == 5 {
        if h.eps[0] >= (1u64 << 48) || h.eps[1] >= (1u64 << 48) || h.eps_f >= (1u64 << 48) {
            return false;
        }
    }
    true
}

// ---- 177-word Statement Builder + Public Table Digest Verification ----

fn digest_eq_words(d: Digest, w: &[u32; 8]) -> bool {
    let mut i: usize = 0;
    let mut eq = true;
    while i < 8 && eq {
        if d.w[i] != w[i] {
            eq = false;
        }
        i += 1;
    }
    eq
}

fn write_digest_into(st: &mut [u32], at: usize, d: Digest) {
    let mut i: usize = 0;
    while i < 8 {
        st[at + i] = d.w[i];
        i += 1;
    }
}

fn check_public_tables_lens(p3: bool, rope_half: usize, tables: &PublicTables) -> bool {
    if tables.silu.len() != 65536 {
        return false;
    }
    if p3 && tables.sig.len() != 65536 {
        return false;
    }
    if tables.rope_cos.len() != rope_half || tables.rope_sin.len() != rope_half {
        return false;
    }
    tables.texp.len() > 0
}

fn digest_sig_table(p3: bool, sig: &[i32]) -> Option<Digest> {
    if !p3 {
        return Some(Digest::zero());
    }
    let mut w_sig: Vec<u32> = Vec::new();
    let mut ts: usize = 0;
    while ts < 65536 {
        w_sig.push(sig[ts] as u32);
        ts += 1;
    }
    earlier_list_digest(72, &w_sig)
}

fn check_table_digests_match(
    mp: &ModelPolicy,
    p3: bool,
    h_ts: Digest,
    h_sig: Digest,
    h_rope: Digest,
    h_texp: Digest,
) -> bool {
    if !mp.table_digests_present {
        return true;
    }
    if !digest_eq_words(h_ts, &mp.table_digests[0]) {
        return false;
    }
    if p3 && !digest_eq_words(h_sig, &mp.table_digests[1]) {
        return false;
    }
    if !digest_eq_words(h_rope, &mp.table_digests[2]) {
        return false;
    }
    digest_eq_words(h_texp, &mp.table_digests[3])
}

pub fn compute_public_table_digests(
    h: &ModelHdr,
    mp: &ModelPolicy,
    lay: &Lay,
    tables: &PublicTables,
) -> Option<(Digest, Digest, Digest, Digest)> {
    let p3 = h.ne > 0;
    let rope_half = (lay.t_len as usize) * ((h.dh / 2) as usize);
    if !check_public_tables_lens(p3, rope_half, tables) {
        return None;
    }
    let mut w_silu: Vec<u32> = Vec::new();
    let mut t: usize = 0;
    while t < 65536 {
        w_silu.push((tables.silu[t] + 4096) as u32);
        t += 1;
    }
    let h_ts = try_opt!(earlier_list_digest(72, &w_silu));
    let h_sig = try_opt!(digest_sig_table(p3, &tables.sig));
    let mut w_rope: Vec<u32> = Vec::new();
    let mut rc: usize = 0;
    while rc < rope_half {
        w_rope.push((tables.rope_cos[rc] + 4096) as u32);
        rc += 1;
    }
    let mut rs: usize = 0;
    while rs < rope_half {
        w_rope.push((tables.rope_sin[rs] + 4096) as u32);
        rs += 1;
    }
    let h_rope = try_opt!(earlier_list_digest(72, &w_rope));
    let mut w_exp: Vec<u32> = Vec::new();
    let mut u: usize = 0;
    while u < tables.texp.len() {
        w_exp.push(tables.texp[u] as u32);
        u += 1;
    }
    let h_texp = try_opt!(earlier_list_digest(72, &w_exp));
    if !check_table_digests_match(mp, p3, h_ts, h_sig, h_rope, h_texp) {
        return None;
    }
    Some((h_ts, h_sig, h_rope, h_texp))
}

/// Build the 177-word statement (`st_no_reply` with `yTok == 0` at word 171) matching `cp_verify.cpp`.
pub fn build_statement_no_reply(
    h: &ModelHdr,
    mp: &ModelPolicy,
    h_calls: Digest,
    h_ts: Digest,
    h_sig: Digest,
    h_rope: Digest,
    h_kv: Digest,
    h_texp: Digest,
    h_calls_a: Digest,
    h_calls_h: Digest,
    h_tok: Digest,
) -> Vec<u32> {
    let mut st: Vec<u32> = Vec::new();
    let mut z: usize = 0;
    while z < STATEMENT_WORDS {
        st.push(0);
        z += 1;
    }
    st[0] = 0x4D36_3100u32;
    st[1] = h.ver;
    // w[0..27] go into st[2..29] (prof..ut)
    let mut i: usize = 0;
    while i < 27 {
        st[2 + i] = mp.fixed_words[i];
        i += 1;
    }
    // st[29..37] = hCalls
    write_digest_into(&mut st, 29, h_calls);
    // w[27..61] (34 words: la..seed_hi) go into st[37..71]
    let mut j: usize = 0;
    while j < 34 {
        st[37 + j] = mp.fixed_words[27 + j];
        j += 1;
    }
    // st[71..103] = hTs, hSig, hRope, hKV
    write_digest_into(&mut st, 71, h_ts);
    write_digest_into(&mut st, 79, h_sig);
    write_digest_into(&mut st, 87, h_rope);
    write_digest_into(&mut st, 95, h_kv);
    // Block A: offA = 103; w[61..72] (11 words) -> st[103..114]
    let mut k: usize = 0;
    while k < 11 {
        st[103 + k] = mp.fixed_words[61 + k];
        k += 1;
    }
    // st[114..130] = hTexp, hCallsA
    write_digest_into(&mut st, 114, h_texp);
    write_digest_into(&mut st, 122, h_calls_a);
    // Block EH: offEH = 130; w[72..97] (25 words) -> st[130..155]
    let mut m: usize = 0;
    while m < 25 {
        st[130 + m] = mp.fixed_words[72 + m];
        m += 1;
    }
    // st[155..171] = hCallsH, hTok
    write_digest_into(&mut st, 155, h_calls_h);
    write_digest_into(&mut st, 163, h_tok);
    // st[171] = yTok = 0 (in stNoReplyH)
    st[171] = 0;
    // st[172] = hb (statedTarget.at = 172)
    st[172] = h.hb;
    // st[173..177] = block W: lkW, fb, fln, fnm
    st[173] = h.lk_w;
    st[174] = h.fb;
    st[175] = h.fln;
    st[176] = h.fnm;
    st
}

pub fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < words.len() {
        let x = words[i];
        out.push((x & 0xFF) as u8);
        out.push(((x >> 8) & 0xFF) as u8);
        out.push(((x >> 16) & 0xFF) as u8);
        out.push(((x >> 24) & 0xFF) as u8);
        i += 1;
    }
    out
}

pub fn le_bytes_to_words(raw: &[u8]) -> Option<Vec<u32>> {
    if (raw.len() % 4) != 0 {
        return None;
    }
    let nw = raw.len() / 4;
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < nw {
        let b = 4 * i;
        let w = (raw[b] as u32)
            | ((raw[b + 1] as u32) << 8)
            | ((raw[b + 2] as u32) << 16)
            | ((raw[b + 3] as u32) << 24);
        out.push(w);
        i += 1;
    }
    Some(out)
}

// ---- Request (.req, .y) & MI_TAP / MI_STEER Request Binding ----

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct ParsedRequest {
    pub req_words: Vec<u32>,
    pub tok: Vec<u32>,
    pub r: u32,
    pub e: u32,
    pub y: u32,
    pub h_tok: Digest,
    pub file_words: Vec<u8>,
}

pub fn parse_request_and_y(req_bytes: &[u8], y_bytes: &[u8], t_len: u64, vocab: u64) -> Option<ParsedRequest> {
    let req_words = try_opt!(le_bytes_to_words(req_bytes));
    let y_words = try_opt!(le_bytes_to_words(y_bytes));
    if req_words.len() != (t_len as usize) + 2 || y_words.len() != 1 {
        return None;
    }
    let r = req_words[t_len as usize];
    let e = req_words[(t_len as usize) + 1];
    let y = y_words[0];
    if r >= e || (e as u64) > t_len || ((e as u64) < t_len && y != 0) {
        return None;
    }
    if (y as u64) >= vocab {
        return None;
    }
    let mut tok: Vec<u32> = Vec::new();
    let mut ok_tok = true;
    let mut i: usize = 0;
    while i < (t_len as usize) && ok_tok {
        if (req_words[i] as u64) >= vocab {
            ok_tok = false;
        } else {
            tok.push(req_words[i]);
        }
        i += 1;
    }
    if !ok_tok {
        return None;
    }
    let h_tok = try_opt!(earlier_tree_hash(&req_words));
    let file_words = words_to_le_bytes(&req_words);
    Some(ParsedRequest {
        req_words,
        tok,
        r,
        e,
        y,
        h_tok,
        file_words,
    })
}

/// Raw MI input files passed into `verify_proof_pure`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct MiRawInputs {
    pub tap_coords_bytes: Vec<u8>,
    pub has_tap_coords: bool,
    pub tap_basis_bytes: Vec<Vec<u8>>,
    pub steer_spec_bytes: Vec<Vec<u8>>,
}

impl MiRawInputs {
    pub fn empty() -> Self {
        MiRawInputs {
            tap_coords_bytes: Vec::new(),
            has_tap_coords: false,
            tap_basis_bytes: Vec::new(),
            steer_spec_bytes: Vec::new(),
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct BoundMiRequest {
    pub tap_slots_policy: u32,
    pub steer_slots_policy: u32,
    pub tap_slots: Vec<TapSlot>,
    pub steer_slots: Vec<SteerSlot>,
    pub request_bytes: Vec<u8>,
    pub req_digest: Digest,
}

fn parse_and_check_one_tap_basis(
    raw: &[u8],
    h: &ModelHdr,
    lay: &Lay,
    has_qa_short: bool,
) -> Option<TapBasis> {
    let basis = match parse_tap_basis(raw, h.l_layers, 0) {
        Ok(b) => b,
        Err(_) => return None,
    };
    let sinfo = match resolve_tap_site(basis.site_id, h.d as u32, h.f as u32, has_qa_short, lay.dq as u32) {
        Ok(si) => si,
        Err(_) => return None,
    };
    if !sinfo.wired_in_g || basis.site_dim != sinfo.site_dim || basis.max_abs_wire < sinfo.default_max_abs_wire {
        return None;
    }
    match tap_check_no_overflow(basis.site_dim, lay.t_len as u32, basis.rows, basis.max_abs_v, basis.max_abs_wire) {
        Ok(_) => Some(basis),
        Err(_) => None,
    }
}

fn parse_and_check_one_steer(
    raw: &[u8],
    h: &ModelHdr,
    lay: &Lay,
    tap_slots: &[TapSlot],
) -> Option<SteerSlot> {
    let spec = match parse_steer_spec(raw, h.l_layers, h.d as u32, lay.t_len as u32) {
        Ok(s) => s,
        Err(_) => return None,
    };
    match steer_check_causal_slots(&spec, tap_slots) {
        Ok(_) => Some(SteerSlot { active: true, spec }),
        Err(_) => None,
    }
}

fn build_bound_tap_slots(
    tap_policy: u32,
    h: &ModelHdr,
    lay: &Lay,
    has_qa_short: bool,
    mi_in: &MiRawInputs,
    request_bytes: &mut Vec<u8>,
) -> Option<Vec<TapSlot>> {
    if tap_policy == 0 {
        if mi_in.has_tap_coords || mi_in.tap_basis_bytes.len() > 0 {
            return None;
        }
        return Some(Vec::new());
    }
    if !mi_in.has_tap_coords || mi_in.tap_basis_bytes.len() > (tap_policy as usize) {
        return None;
    }
    let mut bases: Vec<TapBasis> = Vec::new();
    let mut ok_b = true;
    let mut s: usize = 0;
    while s < mi_in.tap_basis_bytes.len() && ok_b {
        match parse_and_check_one_tap_basis(&mi_in.tap_basis_bytes[s], h, lay, has_qa_short) {
            Some(b) => bases.push(b),
            None => ok_b = false,
        }
        s += 1;
    }
    if !ok_b {
        return None;
    }
    let coords = match parse_tap_coords(&mi_in.tap_coords_bytes, tap_policy, h.l_layers, lay.t_len as u32) {
        Ok(c) => c,
        Err(_) => return None,
    };
    let tap_slots = match tap_attach_coords(&bases, &coords, tap_policy, lay.t_len as u32) {
        Ok(ts) => ts,
        Err(_) => return None,
    };
    let bind = try_opt!(encode_sltap_binding(&tap_slots, tap_policy));
    push_bytes_vec(request_bytes, &bind);
    Some(tap_slots)
}

fn build_bound_steer_slots(
    steer_policy: u32,
    non_zk: bool,
    h: &ModelHdr,
    lay: &Lay,
    tap_slots: &[TapSlot],
    mi_in: &MiRawInputs,
    request_bytes: &mut Vec<u8>,
) -> Option<Vec<SteerSlot>> {
    if steer_policy == 0 {
        if mi_in.steer_spec_bytes.len() > 0 {
            return None;
        }
        return Some(Vec::new());
    }
    if !non_zk || mi_in.steer_spec_bytes.len() > (steer_policy as usize) {
        return None;
    }
    let mut steer_slots: Vec<SteerSlot> = Vec::new();
    let mut ok_s = true;
    let mut s: usize = 0;
    while s < mi_in.steer_spec_bytes.len() && ok_s {
        match parse_and_check_one_steer(&mi_in.steer_spec_bytes[s], h, lay, tap_slots) {
            Some(sl) => steer_slots.push(sl),
            None => ok_s = false,
        }
        s += 1;
    }
    if !ok_s {
        return None;
    }
    while steer_slots.len() < (steer_policy as usize) {
        steer_slots.push(SteerSlot::inactive());
    }
    let bind = try_opt!(encode_slsteer_binding(&steer_slots, steer_policy));
    push_bytes_vec(request_bytes, &bind);
    Some(steer_slots)
}

/// Validate `MI_TAP` & `MI_STEER` inputs against policy, append canonical `SLTAP`/`SLSTEER`
/// binding bytes onto `request_bytes`, and compute `req_digest` (matches `cp_verify.cpp:2598-2742`).
pub fn build_bound_mi_request(
    cfg_p: &Parameters,
    mp: &ModelPolicy,
    h: &ModelHdr,
    lay: &Lay,
    has_qa_short: bool,
    st_no_reply: &[u32],
    mi_in: &MiRawInputs,
) -> Option<BoundMiRequest> {
    let tap_policy = if mp.mi_tap_seen { mp.mi_tap } else { 0 };
    let steer_policy = if mp.mi_steer_seen { mp.mi_steer } else { 0 };
    let mut request_bytes = words_to_le_bytes(st_no_reply);
    let tap_slots = try_opt!(build_bound_tap_slots(
        tap_policy, h, lay, has_qa_short, mi_in, &mut request_bytes
    ));
    let steer_slots = try_opt!(build_bound_steer_slots(
        steer_policy, cfg_p.non_zk, h, lay, &tap_slots, mi_in, &mut request_bytes
    ));
    let req_digest = try_opt!(mi_request_digest(&request_bytes));
    Some(BoundMiRequest {
        tap_slots_policy: tap_policy,
        steer_slots_policy: steer_policy,
        tap_slots,
        steer_slots,
        request_bytes,
        req_digest,
    })
}
