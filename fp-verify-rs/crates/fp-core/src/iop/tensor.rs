//! Structured multilinear coefficient vectors (`Tensor`, `Form`) and IOP linear-claim
//! state (`Row`, `GroupLayout`, `GroupRow`, `Statement`) for `fp-core` Slice 4d.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/tensor.h` (`Tensor`, `Form`)
//! - `FlashProve/blocks/iop/foldeq.h` (`tensor_below`, `VectorLay`, `vector_lay`, `vector_room`)
//! - `FlashProve/blocks/iop/relation.h` (`Part`, `Term`, `Unit`, `Run`, `Row`, `GroupLayout`,
//!   `GroupRow`, `Statement`, `add_to_group_row`)
//!
//! 100% `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero external dependencies,
//! zero `Rc`/`Arc`/`BTreeMap`/`vec![]`, strictly Aeneas-liftable with zero external axioms.

use alloc::vec::Vec;
use crate::code::{code_ok, mask_fits};
use crate::configure::{Codes, OracleSpec, NONE_ID};
use crate::field::{
    add_e, add_f, ceil_log2, mul_e, mul_f, neg_e, of_f, one_e, scale_e, sub_e, zero_e,
    GoldilocksE, GoldilocksF, E_DEGREE,
};
use crate::iop::iopp::{send_pad, OraclePart, OracleShape, PadPlace};
use crate::iop::lin::VectorLay;
use crate::iop::psc::MaskLedger;

pub type OracleId = u32;
pub type GroupId = u32;
pub type CodeId = u32;

pub const GROUP_LAYOUT_NONE: u64 = u64::MAX;

#[inline(always)]
pub fn lies_in_f(a: GoldilocksE) -> bool {
    (a.0[1] | a.0[2]) == 0
}

#[inline(always)]
pub fn times_e(a: GoldilocksE, b: GoldilocksE) -> GoldilocksE {
    if lies_in_f(b) {
        scale_e(b.0[0], a)
    } else {
        mul_e(a, b)
    }
}

#[inline(always)]
pub fn add_product_f(sum: GoldilocksE, a: GoldilocksE, b: GoldilocksF) -> GoldilocksE {
    GoldilocksE([
        add_f(sum.0[0], mul_f(a.0[0], b.0)),
        add_f(sum.0[1], mul_f(a.0[1], b.0)),
        add_f(sum.0[2], mul_f(a.0[2], b.0)),
    ])
}

#[inline(always)]
fn mask_low_bits(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

#[inline(always)]
fn shr_u64_safe(x: u64, n: u32) -> u64 {
    if n >= 64 {
        0
    } else {
        x >> n
    }
}

/// Convert `OracleSpec` (using `Codes` indices) to `OracleShape` (using concrete `Code` lengths).
pub fn spec_to_oracle_shape(codes: &Codes, s: &OracleSpec) -> Option<OracleShape> {
    s.to_oracle_shape(codes)
}

// ---- Tensor (blocks/iop/tensor.h) ----

/// Structured coefficient vector `v[j] = scalar * prod_t (bit t of j ? hi[t] : lo[t])`,
/// optionally multiplied by a dense factor `dense_values[dense_index(j)]`.
#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Tensor {
    pub scalar: GoldilocksE,
    pub dense_vars: Vec<u32>,
    pub dense_values: Vec<GoldilocksE>,
    pub vars: u32,
    pub pick_mask: u64,
    pub pick_value: u64,
    pub pairs: Vec<GoldilocksE>, // 2 * real_vars entries: [lo0, hi0, lo1, hi1, ...]
    pub pair_from: usize,
}

impl Tensor {
    pub fn one() -> Self {
        Tensor {
            scalar: one_e(),
            dense_vars: Vec::new(),
            dense_values: Vec::new(),
            vars: 0,
            pick_mask: 0,
            pick_value: 0,
            pairs: Vec::new(),
            pair_from: 0,
        }
    }

    pub fn has_dense(&self) -> bool {
        self.dense_vars.len() > 0
    }

    #[inline(always)]
    pub fn picks(&self, t: u32) -> bool {
        ((self.pick_mask >> t) & 1) != 0
    }

    pub fn real_at(&self, t: u32) -> usize {
        let mut r: usize = self.pair_from;
        let mut i: u32 = 0;
        while i < t {
            if !self.picks(i) {
                r += 1;
            }
            i += 1;
        }
        r
    }

    pub fn reals_count(&self) -> usize {
        let mut r: usize = 0;
        let mut i: u32 = 0;
        while i < self.vars {
            if !self.picks(i) {
                r += 1;
            }
            i += 1;
        }
        r
    }

    pub fn lo(&self, t: u32) -> GoldilocksE {
        if self.picks(t) {
            if ((self.pick_value >> t) & 1) != 0 {
                zero_e()
            } else {
                one_e()
            }
        } else {
            let idx = 2 * self.real_at(t);
            self.pairs[idx]
        }
    }

    pub fn hi(&self, t: u32) -> GoldilocksE {
        if self.picks(t) {
            if ((self.pick_value >> t) & 1) != 0 {
                one_e()
            } else {
                zero_e()
            }
        } else {
            let idx = 2 * self.real_at(t) + 1;
            self.pairs[idx]
        }
    }

    pub fn push(&mut self, l: GoldilocksE, h: GoldilocksE) -> bool {
        if self.vars >= 63 {
            return false;
        }
        let l0 = l.is_zero();
        let h0 = h.is_zero();
        if (l0 && h == one_e()) || (h0 && l == one_e()) {
            self.pick_mask |= 1u64 << self.vars;
            if l0 {
                self.pick_value |= 1u64 << self.vars;
            }
        } else {
            if self.pair_from > 0 {
                let mut trimmed: Vec<GoldilocksE> = Vec::new();
                let mut idx = 2 * self.pair_from;
                while idx < self.pairs.len() {
                    trimmed.push(self.pairs[idx]);
                    idx += 1;
                }
                self.pairs = trimmed;
                self.pair_from = 0;
            }
            self.pairs.push(l);
            self.pairs.push(h);
        }
        self.vars += 1;
        true
    }

    pub fn eq_vec(z: &[GoldilocksE], scalar: GoldilocksE) -> Option<Self> {
        let mut v = Tensor::one();
        v.scalar = scalar;
        let mut ok_flag = true;
        let mut t: usize = 0;
        while t < z.len() && ok_flag {
            if !v.push(sub_e(one_e(), z[t]), z[t]) {
                ok_flag = false;
            }
            t += 1;
        }
        if ok_flag { Some(v) } else { None }
    }

    pub fn product_f(f: &[GoldilocksF], scalar: GoldilocksE) -> Option<Self> {
        let mut v = Tensor::one();
        v.scalar = scalar;
        let mut ok_flag = true;
        let mut t: usize = 0;
        while t < f.len() && ok_flag {
            if !v.push(one_e(), of_f(f[t].0)) {
                ok_flag = false;
            }
            t += 1;
        }
        if ok_flag { Some(v) } else { None }
    }

    pub fn rebuild(&mut self, los: &[GoldilocksE], his: &[GoldilocksE]) -> bool {
        self.vars = 0;
        self.pick_mask = 0;
        self.pick_value = 0;
        self.pairs = Vec::new();
        self.pair_from = 0;
        let mut i: usize = 0;
        let mut ok_flag = true;
        while i < los.len() && ok_flag {
            if !self.push(los[i], his[i]) {
                ok_flag = false;
            }
            i += 1;
        }
        ok_flag
    }

    pub fn set_pair(&mut self, t: u32, l: GoldilocksE, h: GoldilocksE) -> bool {
        let mut los: Vec<GoldilocksE> = Vec::new();
        let mut his: Vec<GoldilocksE> = Vec::new();
        let mut i: u32 = 0;
        while i < self.vars {
            if i == t {
                los.push(l);
                his.push(h);
            } else {
                los.push(self.lo(i));
                his.push(self.hi(i));
            }
            i += 1;
        }
        self.rebuild(&los, &his)
    }

    pub fn rotate(&mut self, by: u32) -> bool {
        if self.vars == 0 {
            return true;
        }
        let mut los: Vec<GoldilocksE> = Vec::new();
        let mut his: Vec<GoldilocksE> = Vec::new();
        let mut i: u32 = 0;
        while i < self.vars {
            let src = (i + by) % self.vars;
            los.push(self.lo(src));
            his.push(self.hi(src));
            i += 1;
        }
        self.rebuild(&los, &his)
    }

    pub fn push_dense(&mut self, count: u32, vals: Vec<GoldilocksE>) -> bool {
        if self.dense_vars.len() > 0 || count >= 32 {
            return false;
        }
        if vals.len() != (1usize << count) {
            return false;
        }
        let mut i: u32 = 0;
        let mut ok_flag = true;
        while i < count && ok_flag {
            let v_idx = self.vars;
            self.dense_vars.push(v_idx);
            if !self.push(one_e(), one_e()) {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return false;
        }
        self.dense_values = vals;
        true
    }

    pub fn insert_choice(&mut self, at: u32, count: u32, value: u64) -> bool {
        if at > self.vars || count > 63 || self.vars.saturating_add(count) > 63 {
            return false;
        }
        if count == 0 {
            return true;
        }
        let low = (1u64 << at) - 1;
        let ones = (1u64 << count) - 1;
        let pm_hi = (self.pick_mask & !low) << count;
        let pv_hi = (self.pick_value & !low) << count;
        let ones_at = ones << at;
        let val_at = (value & ones) << at;
        self.pick_mask = (self.pick_mask & low) | pm_hi | ones_at;
        self.pick_value = (self.pick_value & low) | pv_hi | val_at;
        self.vars += count;
        let mut di: usize = 0;
        while di < self.dense_vars.len() {
            if self.dense_vars[di] >= at {
                self.dense_vars[di] += count;
            }
            di += 1;
        }
        true
    }

    pub fn dense_index(&self, j: u64) -> usize {
        let mut d: usize = 0;
        let mut i: usize = 0;
        while i < self.dense_vars.len() {
            let bit = ((j >> self.dense_vars[i]) & 1) as usize;
            let shifted = bit << i;
            d |= shifted;
            i += 1;
        }
        d
    }

    pub fn at(&self, j: u64) -> GoldilocksE {
        if (j & self.pick_mask) != self.pick_value {
            return zero_e();
        }
        let mut r = self.scalar;
        let mut pair = self.pair_from;
        let mut t: u32 = 0;
        while t < self.vars {
            if !self.picks(t) {
                let bit = ((j >> t) & 1) as usize;
                let idx = 2 * pair + bit;
                r = mul_e(r, self.pairs[idx]);
                pair += 1;
            }
            t += 1;
        }
        if !self.has_dense() || r.is_zero() {
            return r;
        }
        let d = self.dense_index(j);
        if d < self.dense_values.len() {
            mul_e(r, self.dense_values[d])
        } else {
            zero_e()
        }
    }

    fn slice_is_cut(&self, count: u32) -> bool {
        let mut cut = false;
        let mut i: usize = 0;
        while i < self.dense_vars.len() && !cut {
            if self.dense_vars[i] < count {
                cut = true;
            }
            i += 1;
        }
        cut
    }

    fn fold_dense_slice(&mut self, g: &[GoldilocksE], count: u32) -> bool {
        let mut cur = self.dense_values.clone();
        let mut i = self.dense_vars.len();
        while i > 0 {
            i -= 1;
            let dv = self.dense_vars[i];
            if dv < count {
                let x = g[dv as usize];
                let low_half = 1usize << i;
                let n = cur.len();
                let blocks = n / (2 * low_half);
                let mut next_buf: Vec<GoldilocksE> = Vec::new();
                let mut b: usize = 0;
                while b < blocks {
                    let mut a: usize = 0;
                    while a < low_half {
                        let z0 = cur[a + 2 * low_half * b];
                        let z1 = cur[a + low_half + 2 * low_half * b];
                        next_buf.push(add_e(z0, mul_e(sub_e(z1, z0), x)));
                        a += 1;
                    }
                    b += 1;
                }
                cur = next_buf;
            }
        }
        let mut rem_vars: Vec<u32> = Vec::new();
        let mut j: usize = 0;
        while j < self.dense_vars.len() {
            if self.dense_vars[j] >= count {
                rem_vars.push(self.dense_vars[j] - count);
            }
            j += 1;
        }
        self.dense_vars = rem_vars;
        if self.dense_vars.len() == 0 {
            if cur.len() != 1 {
                return false;
            }
            self.scalar = mul_e(self.scalar, cur[0]);
            self.dense_values = Vec::new();
        } else {
            self.dense_values = cur;
        }
        true
    }

    pub fn fix_low(&mut self, g: &[GoldilocksE], count: u32) -> bool {
        if count > self.vars || (count as usize) > g.len() {
            return false;
        }
        let low = mask_low_bits(count);
        let mask = self.pick_mask & low;
        let value = self.pick_value & low;
        if mask != 0 {
            let mut prod = one_e();
            let mut t: u32 = 0;
            while t < count {
                if ((mask >> t) & 1) != 0 {
                    let factor = if ((value >> t) & 1) != 0 {
                        g[t as usize]
                    } else {
                        sub_e(one_e(), g[t as usize])
                    };
                    prod = mul_e(prod, factor);
                }
                t += 1;
            }
            self.scalar = mul_e(self.scalar, prod);
        }
        let mut t: u32 = 0;
        while t < count {
            if ((mask >> t) & 1) == 0 {
                let l = self.pairs[2 * self.pair_from];
                let h = self.pairs[2 * self.pair_from + 1];
                self.pair_from += 1;
                if !(l == one_e() && h == one_e()) {
                    let term = add_e(l, mul_e(g[t as usize], sub_e(h, l)));
                    self.scalar = mul_e(self.scalar, term);
                }
            }
            t += 1;
        }
        self.pick_mask = shr_u64_safe(self.pick_mask, count);
        self.pick_value = shr_u64_safe(self.pick_value, count);
        self.vars -= count;
        if !self.has_dense() {
            return true;
        }
        if self.slice_is_cut(count) {
            self.fold_dense_slice(g, count)
        } else {
            let mut j: usize = 0;
            while j < self.dense_vars.len() {
                self.dense_vars[j] -= count;
                j += 1;
            }
            true
        }
    }

    /// Add all `2^self.vars` entries into `out` (which must have length `>= 2^self.vars`).
    pub fn add_to(&self, out: &mut [GoldilocksE]) -> bool {
        let real = self.reals_count();
        if real >= 26 {
            return false;
        }
        let n = 1usize << real;
        let mut v: Vec<GoldilocksE> = Vec::new();
        let mut zi: usize = 0;
        while zi < n {
            v.push(zero_e());
            zi += 1;
        }
        v[0] = self.scalar;
        let mut r: usize = 0;
        while r < real {
            let half = 1usize << r;
            let l = self.pairs[2 * (self.pair_from + r)];
            let h = self.pairs[2 * (self.pair_from + r) + 1];
            let mut j: usize = 0;
            while j < half {
                let base = v[j];
                v[j + half] = times_e(base, h);
                v[j] = times_e(base, l);
                j += 1;
            }
            r += 1;
        }
        let places = (!self.pick_mask) & mask_low_bits(self.vars);
        let mut at: u64 = 0;
        let mut ok_flag = true;
        let mut j: usize = 0;
        while j < n && ok_flag {
            let index = (at | self.pick_value) as usize;
            if index >= out.len() {
                ok_flag = false;
            } else {
                let contrib = if self.has_dense() {
                    let di = self.dense_index(index as u64);
                    mul_e(v[j], self.dense_values[di])
                } else {
                    v[j]
                };
                out[index] = add_e(out[index], contrib);
                at = at.wrapping_sub(places) & places;
            }
            j += 1;
        }
        ok_flag
    }
}

// ---- Form (blocks/iop/tensor.h, flat verifier representation) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct FormEntry {
    pub index: u64,
    pub coeff: GoldilocksE,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Form {
    pub tensors: Vec<Tensor>,
    pub entries: Vec<FormEntry>,
}

impl Form {
    pub fn empty() -> Self {
        Form {
            tensors: Vec::new(),
            entries: Vec::new(),
        }
    }

    pub fn add_tensor(&mut self, t: Tensor) {
        self.tensors.push(t);
    }

    pub fn add_entry(&mut self, index: u64, coeff: GoldilocksE) {
        self.entries.push(FormEntry { index, coeff });
    }

    pub fn add_form_scaled(&mut self, other: &Form, x: GoldilocksE) {
        let mut i: usize = 0;
        while i < other.tensors.len() {
            let mut t = other.tensors[i].clone();
            t.scalar = mul_e(t.scalar, x);
            self.tensors.push(t);
            i += 1;
        }
        let mut j: usize = 0;
        while j < other.entries.len() {
            self.entries.push(FormEntry {
                index: other.entries[j].index,
                coeff: mul_e(other.entries[j].coeff, x),
            });
            j += 1;
        }
    }

    pub fn scale(&mut self, x: GoldilocksE) {
        let mut i: usize = 0;
        while i < self.tensors.len() {
            self.tensors[i].scalar = mul_e(self.tensors[i].scalar, x);
            i += 1;
        }
        let mut j: usize = 0;
        while j < self.entries.len() {
            self.entries[j].coeff = mul_e(self.entries[j].coeff, x);
            j += 1;
        }
    }

    pub fn at(&self, j: u64) -> GoldilocksE {
        let mut r = zero_e();
        let mut i: usize = 0;
        while i < self.tensors.len() {
            r = add_e(r, self.tensors[i].at(j));
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.entries.len() {
            if self.entries[k].index == j {
                r = add_e(r, self.entries[k].coeff);
            }
            k += 1;
        }
        r
    }

    pub fn insert_choice(&mut self, at: u32, count: u32, value: u64) -> bool {
        if count == 0 {
            return true;
        }
        if count > 63 || (value >> count) != 0 {
            return false;
        }
        let mut i: usize = 0;
        let mut ok_flag = true;
        while i < self.tensors.len() && ok_flag {
            if !self.tensors[i].insert_choice(at, count, value) {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return false;
        }
        let low = (1u64 << at) - 1;
        let val_at = value << at;
        let mut k: usize = 0;
        while k < self.entries.len() {
            let idx = self.entries[k].index;
            let hi = (idx & !low) << count;
            self.entries[k].index = (idx & low) | hi | val_at;
            k += 1;
        }
        true
    }

    pub fn fits(&self, vars: u32) -> bool {
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < self.tensors.len() && ok_flag {
            if self.tensors[i].vars != vars {
                ok_flag = false;
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.entries.len() && ok_flag {
            if shr_u64_safe(self.entries[k].index, vars) != 0 {
                ok_flag = false;
            }
            k += 1;
        }
        ok_flag
    }

    pub fn fix_low(&mut self, g: &[GoldilocksE], count: u32, factor: GoldilocksE) -> bool {
        let scaled = !(factor == one_e());
        let mut i: usize = 0;
        let mut ok_flag = true;
        while i < self.tensors.len() && ok_flag {
            if scaled {
                self.tensors[i].scalar = mul_e(self.tensors[i].scalar, factor);
            }
            if !self.tensors[i].fix_low(g, count) {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return false;
        }
        let mut k: usize = 0;
        while k < self.entries.len() {
            let idx = self.entries[k].index;
            let mut c = self.entries[k].coeff;
            let mut t: u32 = 0;
            while t < count {
                let w = if ((idx >> t) & 1) != 0 {
                    g[t as usize]
                } else {
                    sub_e(one_e(), g[t as usize])
                };
                c = mul_e(c, w);
                t += 1;
            }
            if scaled {
                c = mul_e(c, factor);
            }
            self.entries[k].coeff = c;
            self.entries[k].index = shr_u64_safe(idx, count);
            k += 1;
        }
        true
    }

    pub fn add_to(&self, out: &mut [GoldilocksE], vars: u32) -> bool {
        if !self.fits(vars) {
            return false;
        }
        let mut i: usize = 0;
        let mut ok_flag = true;
        while i < self.tensors.len() && ok_flag {
            if !self.tensors[i].add_to(out) {
                ok_flag = false;
            }
            i += 1;
        }
        if !ok_flag {
            return false;
        }
        let mut k: usize = 0;
        while k < self.entries.len() && ok_flag {
            let idx = self.entries[k].index as usize;
            if idx >= out.len() {
                ok_flag = false;
            } else {
                out[idx] = add_e(out[idx], self.entries[k].coeff);
            }
            k += 1;
        }
        ok_flag
    }
}

// ---- tensor_below & VectorLay helpers (blocks/iop/foldeq.h) ----

fn contains_u32(slice: &[u32], val: u32) -> bool {
    let mut found = false;
    let mut i: usize = 0;
    while i < slice.len() && !found {
        if slice[i] == val {
            found = true;
        }
        i += 1;
    }
    found
}

/// Append tensors summing to `v` zeroed wherever bits `from..from+count` >= `len`.
pub fn tensor_below(
    v: &Tensor,
    from: u32,
    count: u32,
    len: u64,
    out: &mut Vec<Tensor>,
) -> bool {
    if from.saturating_add(count) > v.vars || count >= 64 || len > (1u64 << count) {
        return false;
    }
    if len == (1u64 << count) {
        out.push(v.clone());
        return true;
    }
    let mut least: u64 = 0;
    let mut most: u64 = 0;
    let mut t: u32 = 0;
    while t < count {
        let written = contains_u32(&v.dense_vars, from + t);
        if !written && v.lo(from + t).is_zero() {
            least |= 1u64 << t;
        }
        if written || !v.hi(from + t).is_zero() {
            most |= 1u64 << t;
        }
        t += 1;
    }
    if most < len {
        out.push(v.clone());
        return true;
    }
    if least >= len {
        return true;
    }
    let mut dense: u32 = 0;
    let mut di: usize = 0;
    while di < v.dense_vars.len() {
        if v.dense_vars[di] >= from && v.dense_vars[di] < from + count {
            dense += 1;
        }
        di += 1;
    }
    if dense > 0 {
        if dense != count {
            return false;
        }
        let mut w = v.clone();
        let mut d: usize = 0;
        while d < w.dense_values.len() {
            let mut number: u64 = 0;
            let mut i: usize = 0;
            while i < w.dense_vars.len() {
                let dv = w.dense_vars[i];
                if dv >= from && dv < from + count {
                    let bit = ((d as u64) >> i) & 1;
                    let sh = bit << (dv - from);
                    number |= sh;
                }
                i += 1;
            }
            if number >= len {
                w.dense_values[d] = zero_e();
            }
            d += 1;
        }
        out.push(w);
        return true;
    }
    let mut ok_flag = true;
    let mut q = count;
    while q > 0 && ok_flag {
        q -= 1;
        if ((len >> q) & 1) != 0 {
            let mut w = v.clone();
            let mut u = q + 1;
            while u < count && ok_flag {
                if ((len >> u) & 1) != 0 {
                    let hi = w.hi(from + u);
                    if !w.set_pair(from + u, zero_e(), hi) {
                        ok_flag = false;
                    }
                } else {
                    let lo = w.lo(from + u);
                    if !w.set_pair(from + u, lo, zero_e()) {
                        ok_flag = false;
                    }
                }
                u += 1;
            }
            if ok_flag {
                let lo_q = w.lo(from + q);
                if !w.set_pair(from + q, lo_q, zero_e()) {
                    ok_flag = false;
                } else {
                    out.push(w);
                }
            }
        }
    }
    ok_flag
}

pub fn vector_lay_of(codes: &Codes, s: &OracleSpec, rows_high: bool) -> Option<VectorLay> {
    if (s.code as usize) >= codes.base.len() || s.main_rows == 0 {
        return None;
    }
    Some(VectorLay {
        row_bits: ceil_log2(s.main_rows as u64),
        place_bits: codes.base[s.code as usize].log_ell(),
        rows_high,
    })
}

pub fn vector_lay_on_table(lay: &VectorLay, mut v: Tensor) -> Option<Tensor> {
    let bits = lay.bits();
    if v.vars > bits {
        return None;
    }
    if !v.insert_choice(v.vars, bits - v.vars, 0) {
        return None;
    }
    if lay.rows_high {
        if !v.rotate(lay.place_bits) {
            return None;
        }
        let mut i: usize = 0;
        while i < v.dense_vars.len() {
            let d = v.dense_vars[i];
            if d >= lay.place_bits {
                v.dense_vars[i] = d - lay.place_bits;
            } else {
                v.dense_vars[i] = d + lay.row_bits;
            }
            i += 1;
        }
    }
    Some(v)
}

pub fn vector_room_of(codes: &Codes, s: &OracleSpec, rows_high: bool) -> u64 {
    let lay = match vector_lay_of(codes, s, rows_high) {
        Some(l) => l,
        None => return 0,
    };
    if !rows_high && (s.main_rows as u64) != (1u64 << lay.row_bits) {
        return 0;
    }
    if lay.bits() > 60 {
        return 0;
    }
    let mut room = (s.main_rows as u64) << lay.place_bits;
    if s.answers > 0 {
        let shape = match spec_to_oracle_shape(codes, s) {
            Some(sh) => sh,
            None => return 0,
        };
        let pads = match send_pad(&shape) {
            Some(p) => p,
            None => return 0,
        };
        let mut i: usize = 0;
        while i < pads.len() {
            if pads[i].part == OraclePart::Main {
                if let Some(e) = lay.entry_at(pads[i].index) {
                    if e < room {
                        room = e;
                    }
                }
            }
            i += 1;
        }
    }
    room
}

// ---- Linear claims & Statement (blocks/iop/relation.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum Part {
    Main,
    Mask,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Term {
    pub oracle: OracleId,
    pub part: Part,
    pub v: Tensor,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Unit {
    pub oracle: OracleId,
    pub part: Part,
    pub index: u64,
    pub coeff: GoldilocksE,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Run {
    pub oracle: OracleId,
    pub part: Part,
    pub first: u64,
    pub step: u64,
    pub coeffs: Vec<GoldilocksE>,
}

impl Run {
    pub fn lies_as(&self, other: &Run) -> bool {
        self.oracle == other.oracle
            && self.part == other.part
            && self.first == other.first
            && self.step == other.step
            && self.coeffs.len() == other.coeffs.len()
    }

    pub fn from_f_slice(
        oracle: OracleId,
        part: Part,
        first: u64,
        step: u64,
        vals: &[GoldilocksF],
    ) -> Self {
        let mut coeffs: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < vals.len() {
            coeffs.push(of_f(vals[i].0));
            i += 1;
        }
        Run {
            oracle,
            part,
            first,
            step,
            coeffs,
        }
    }

    pub fn scaled(&self, x: GoldilocksE) -> Self {
        let mut coeffs: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < self.coeffs.len() {
            coeffs.push(times_e(x, self.coeffs[i]));
            i += 1;
        }
        Run {
            oracle: self.oracle,
            part: self.part,
            first: self.first,
            step: self.step,
            coeffs,
        }
    }

    pub fn add_scaled(&mut self, other: &Run, x: GoldilocksE) {
        let mut j: usize = 0;
        while j < self.coeffs.len() {
            self.coeffs[j] = add_e(self.coeffs[j], times_e(x, other.coeffs[j]));
            j += 1;
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct MainForm {
    pub oracle: OracleId,
    pub c: Form,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum RowKind {
    Plain,
    Sample,
    Generator,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Row {
    pub kind: RowKind,
    pub terms: Vec<Term>,
    pub units: Vec<Unit>,
    pub runs: Vec<Run>,
    pub forms: Vec<MainForm>,
    pub target: GoldilocksE,
}

impl Row {
    pub fn empty(kind: RowKind) -> Self {
        Row {
            kind,
            terms: Vec::new(),
            units: Vec::new(),
            runs: Vec::new(),
            forms: Vec::new(),
            target: zero_e(),
        }
    }

    pub fn add(&mut self, oracle: OracleId, part: Part, v: Tensor) {
        self.terms.push(Term { oracle, part, v });
    }

    pub fn add_form(&mut self, oracle: OracleId, c: Form) {
        self.forms.push(MainForm { oracle, c });
    }

    pub fn add_unit(&mut self, oracle: OracleId, part: Part, index: u64, coeff: GoldilocksE) {
        self.units.push(Unit {
            oracle,
            part,
            index,
            coeff,
        });
    }

    pub fn add_run(&mut self, run: Run) {
        self.runs.push(run);
    }

    pub fn coefficient(&self, oracle: OracleId, part: Part, index: u64) -> GoldilocksE {
        let mut sum = zero_e();
        let mut i: usize = 0;
        while i < self.terms.len() {
            if self.terms[i].oracle == oracle && self.terms[i].part == part {
                sum = add_e(sum, self.terms[i].v.at(index));
            }
            i += 1;
        }
        let mut u: usize = 0;
        while u < self.units.len() {
            if self.units[u].oracle == oracle
                && self.units[u].part == part
                && self.units[u].index == index
            {
                sum = add_e(sum, self.units[u].coeff);
            }
            u += 1;
        }
        let mut ri: usize = 0;
        while ri < self.runs.len() {
            if self.runs[ri].oracle == oracle
                && self.runs[ri].part == part
                && index >= self.runs[ri].first
                && self.runs[ri].step > 0
            {
                let diff = index - self.runs[ri].first;
                if diff % self.runs[ri].step == 0 {
                    let pos = (diff / self.runs[ri].step) as usize;
                    if pos < self.runs[ri].coeffs.len() {
                        sum = add_e(sum, self.runs[ri].coeffs[pos]);
                    }
                }
            }
            ri += 1;
        }
        if part == Part::Main {
            let mut fi: usize = 0;
            while fi < self.forms.len() {
                if self.forms[fi].oracle == oracle {
                    sum = add_e(sum, self.forms[fi].c.at(index));
                }
                fi += 1;
            }
        }
        sum
    }

    pub fn add_runs_scaled(&mut self, other: &Row, x: GoldilocksE) {
        let mut oi: usize = 0;
        while oi < other.runs.len() {
            let mut found = false;
            let mut mi: usize = 0;
            while mi < self.runs.len() && !found {
                if self.runs[mi].lies_as(&other.runs[oi]) {
                    self.runs[mi].add_scaled(&other.runs[oi], x);
                    found = true;
                }
                mi += 1;
            }
            if !found {
                self.runs.push(other.runs[oi].scaled(x));
            }
            oi += 1;
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct KeptForm {
    pub oracle: OracleId,
    pub c: Form,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct GroupRow {
    pub group: GroupId,
    pub c: Form,
    pub kept: Vec<KeptForm>,
    pub d: Vec<GoldilocksE>,
    pub target: GoldilocksE,
}

impl GroupRow {
    pub fn empty(group: GroupId) -> Self {
        GroupRow {
            group,
            c: Form::empty(),
            kept: Vec::new(),
            d: Vec::new(),
            target: zero_e(),
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct GroupLayout {
    pub k: u32,
    pub h: u32,
    pub log_ell: u32,
    pub log_ell_zk: u32,
    pub members: Vec<OracleId>,
    pub kept: Vec<bool>,
    pub main_first: Vec<u64>,
    pub mask_first: Vec<u64>,
}

impl GroupLayout {
    pub fn empty() -> Self {
        GroupLayout {
            k: 0,
            h: 0,
            log_ell: 0,
            log_ell_zk: 0,
            members: Vec::new(),
            kept: Vec::new(),
            main_first: Vec::new(),
            mask_first: Vec::new(),
        }
    }

    pub fn find(&self, o: OracleId) -> Option<usize> {
        let mut found: Option<usize> = None;
        let n = self.members.len();
        let mut i: usize = 0;
        while i < n && found.is_none() {
            if self.members[i] == o {
                found = Some(i);
            }
            i += 1;
        }
        found
    }
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PadSlot {
    pub part: Part,
    pub index: u64,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct OracleState {
    pub shape: OracleSpec,
    pub sampled: bool,
    pub sample_rows: Vec<Row>,
    pub pad: Vec<PadSlot>,
    pub groups: Vec<GroupId>,
    pub has_ledger: bool,
    pub ledger: MaskLedger,
    pub spent_as_mask: bool,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct GroupState {
    pub base_code: CodeId,
    pub mask_code: CodeId,
    pub members: Vec<OracleId>,
    pub kept: Vec<bool>,
    pub rows: Vec<Row>,
    pub in_run: bool,
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct RunInput {
    pub layout: GroupLayout,
    pub rows: Vec<Row>,
}

fn empty_mask_ledger() -> MaskLedger {
    MaskLedger {
        oracle: NONE_ID,
        next: 0,
        left: 0,
        rows: 1,
        log_rows: 0,
        closed: true,
    }
}

fn is_pow2_u64(x: u64) -> bool {
    x != 0 && (x & (x - 1)) == 0
}

#[derive(Clone)]
#[cfg_attr(feature = "debug", derive(Debug))]
pub struct Statement {
    pub codes: Codes,
    pub oracles: Vec<OracleState>,
    pub groups: Vec<GroupState>,
}

impl Statement {
    pub fn new(codes: Codes) -> Option<Self> {
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < codes.base.len() && ok_flag {
            if !code_ok(codes.base[i]) || !is_pow2_u64(codes.base[i].ell) {
                ok_flag = false;
            }
            i += 1;
        }
        let mut j: usize = 0;
        while j < codes.mask.len() && ok_flag {
            if !code_ok(codes.mask[j]) || !is_pow2_u64(codes.mask[j].ell) {
                ok_flag = false;
            }
            j += 1;
        }
        if !ok_flag {
            return None;
        }
        Some(Statement {
            codes,
            oracles: Vec::new(),
            groups: Vec::new(),
        })
    }

    pub fn has(&self, o: OracleId, part: Part) -> bool {
        if (o as usize) >= self.oracles.len() {
            return false;
        }
        let s = self.oracles[o as usize].shape;
        match part {
            Part::Main => s.main_rows > 0,
            Part::Mask => s.mask_rows > 0,
        }
    }

    pub fn row_bits(&self, o: OracleId, part: Part) -> u32 {
        let s = self.oracles[o as usize].shape;
        let rows = match part {
            Part::Main => s.main_rows as u64,
            Part::Mask => s.mask_rows as u64,
        };
        ceil_log2(rows)
    }

    pub fn place_bits(&self, o: OracleId, part: Part) -> u32 {
        if !self.has(o, part) {
            return 0;
        }
        let s = self.oracles[o as usize].shape;
        match part {
            Part::Main => self.codes.base[s.code as usize].log_ell(),
            Part::Mask => self.codes.mask[s.mask_code as usize].log_ell(),
        }
    }

    pub fn table_bits(&self, o: OracleId, part: Part) -> u32 {
        self.row_bits(o, part) + self.place_bits(o, part)
    }

    pub fn new_group(&mut self, base_code: CodeId, mask_code: CodeId) -> Option<GroupId> {
        if (base_code as usize) >= self.codes.base.len()
            || (mask_code as usize) >= self.codes.mask.len()
        {
            return None;
        }
        if !mask_fits(
            self.codes.base[base_code as usize],
            self.codes.mask[mask_code as usize],
        ) {
            return None;
        }
        let id = self.groups.len() as GroupId;
        self.groups.push(GroupState {
            base_code,
            mask_code,
            members: Vec::new(),
            kept: Vec::new(),
            rows: Vec::new(),
            in_run: false,
        });
        Some(id)
    }

    pub fn sent(&mut self, shape: OracleSpec) -> Option<OracleId> {
        if shape.main_rows + shape.mask_rows == 0 {
            return None;
        }
        if shape.main_rows > 0 && (shape.code as usize) >= self.codes.base.len() {
            return None;
        }
        if shape.mask_rows > 0 && (shape.mask_code as usize) >= self.codes.mask.len() {
            return None;
        }
        if shape.main_deg != 1 && shape.main_deg != E_DEGREE {
            return None;
        }
        let id = self.oracles.len() as OracleId;
        self.oracles.push(OracleState {
            shape,
            sampled: false,
            sample_rows: Vec::new(),
            pad: Vec::new(),
            groups: Vec::new(),
            has_ledger: false,
            ledger: empty_mask_ledger(),
            spent_as_mask: false,
        });
        Some(id)
    }

    pub fn spend_as_mask(&mut self, o: OracleId) -> bool {
        if (o as usize) >= self.oracles.len() {
            return false;
        }
        let x = &mut self.oracles[o as usize];
        if x.sampled || x.shape.answers != 0 || x.spent_as_mask {
            return false;
        }
        x.spent_as_mask = true;
        true
    }

    pub fn set_sampled(
        &mut self,
        o: OracleId,
        mut sample_rows: Vec<Row>,
        pad: Vec<PadSlot>,
        ledger_opt: Option<MaskLedger>,
    ) -> bool {
        if (o as usize) >= self.oracles.len() {
            return false;
        }
        let ans = self.oracles[o as usize].shape.answers as usize;
        if self.oracles[o as usize].sampled || sample_rows.len() != ans || ans == 0 {
            return false;
        }
        let mut i: usize = 0;
        while i < sample_rows.len() {
            sample_rows[i].kind = RowKind::Sample;
            i += 1;
        }
        let x = &mut self.oracles[o as usize];
        x.sampled = true;
        x.sample_rows = sample_rows;
        x.pad = pad;
        match ledger_opt {
            Some(l) => {
                x.has_ledger = true;
                x.ledger = l;
            }
            None => {
                x.has_ledger = false;
                x.ledger = empty_mask_ledger();
            }
        }
        true
    }

    pub fn sampled_elsewhere(
        &mut self,
        mine: OracleId,
        from: &Statement,
        theirs: OracleId,
    ) -> bool {
        if (mine as usize) >= self.oracles.len() || (theirs as usize) >= from.oracles.len() {
            return false;
        }
        let a = self.oracles[mine as usize].shape;
        let b = from.oracles[theirs as usize].shape;
        if !from.oracles[theirs as usize].sampled || self.oracles[mine as usize].sampled {
            return false;
        }
        if a.main_rows != b.main_rows
            || a.main_deg != b.main_deg
            || a.mask_rows != b.mask_rows
            || a.answers != b.answers
        {
            return false;
        }
        if a.main_rows > 0 && !(self.codes.base[a.code as usize] == from.codes.base[b.code as usize]) {
            return false;
        }
        if a.mask_rows > 0
            && !(self.codes.mask[a.mask_code as usize] == from.codes.mask[b.mask_code as usize])
        {
            return false;
        }
        let mut copied_rows = from.oracles[theirs as usize].sample_rows.clone();
        let mut ri: usize = 0;
        while ri < copied_rows.len() {
            rebind_row_oracle(&mut copied_rows[ri], mine);
            ri += 1;
        }
        let copied_pad = from.oracles[theirs as usize].pad.clone();
        let x = &mut self.oracles[mine as usize];
        x.sampled = true;
        x.sample_rows = copied_rows;
        x.pad = copied_pad;
        true
    }

    pub fn join(&mut self, g: GroupId, o: OracleId, kept: bool) -> bool {
        if (g as usize) >= self.groups.len() || (o as usize) >= self.oracles.len() {
            return false;
        }
        let x_sampled = self.oracles[o as usize].sampled;
        let xs = self.oracles[o as usize].shape;
        let g_in_run = self.groups[g as usize].in_run;
        let g_code = self.groups[g as usize].base_code;
        let g_mask = self.groups[g as usize].mask_code;
        if !x_sampled || g_in_run {
            return false;
        }
        if xs.main_rows > 0 && xs.code != g_code {
            return false;
        }
        if xs.mask_rows > 0 && xs.mask_code != g_mask {
            return false;
        }
        if kept && xs.main_rows == 0 {
            return false;
        }
        let mut already = false;
        let mut pos: usize = 0;
        let mlen = self.groups[g as usize].members.len();
        let mut i: usize = 0;
        while i < mlen {
            let cur = self.groups[g as usize].members[i];
            if cur == o {
                already = true;
            }
            if cur < o {
                pos = i + 1;
            }
            i += 1;
        }
        if already {
            return false;
        }
        insert_oracle_sorted(&mut self.groups[g as usize].members, pos, o);
        insert_bool_sorted(&mut self.groups[g as usize].kept, pos, kept);
        self.oracles[o as usize].groups.push(g);
        true
    }

    fn check_place(&self, g: GroupId, o: OracleId, part: Part, vars: u32, index: u64) -> bool {
        let mut is_mem = false;
        let mut i: usize = 0;
        while i < self.groups[g as usize].members.len() {
            if self.groups[g as usize].members[i] == o {
                is_mem = true;
            }
            i += 1;
        }
        if !is_mem || !self.has(o, part) {
            return false;
        }
        let tb = self.table_bits(o, part);
        if vars != tb {
            return false;
        }
        shr_u64_safe(index, tb) == 0
    }

    fn row_reads_pad(&self, g: GroupId, row: &Row) -> bool {
        let mut found = false;
        let mut mi: usize = 0;
        while mi < self.groups[g as usize].members.len() && !found {
            let o = self.groups[g as usize].members[mi];
            let mut pi: usize = 0;
            while pi < self.oracles[o as usize].pad.len() && !found {
                let ps = self.oracles[o as usize].pad[pi];
                if !row.coefficient(o, ps.part, ps.index).is_zero() {
                    found = true;
                }
                pi += 1;
            }
            mi += 1;
        }
        found
    }

    fn validate_row_runs(&self, g: GroupId, row: &Row) -> bool {
        let mut ok_flag = true;
        let mut ri: usize = 0;
        while ri < row.runs.len() && ok_flag {
            let rlen = row.runs[ri].coeffs.len() as u64;
            let step = row.runs[ri].step;
            let first = row.runs[ri].first;
            let o = row.runs[ri].oracle;
            let part = row.runs[ri].part;
            if rlen == 0 || step == 0 {
                ok_flag = false;
            } else {
                let tb = self.table_bits(o, part);
                let entries = 1u64 << tb;
                if first >= entries || (rlen - 1) > (entries - 1 - first) / step {
                    ok_flag = false;
                } else {
                    let last_idx = first + step * (rlen - 1);
                    if !self.check_place(g, o, part, tb, last_idx) {
                        ok_flag = false;
                    }
                }
            }
            ri += 1;
        }
        ok_flag
    }

    pub fn add_row(&mut self, g: GroupId, row: Row) -> bool {
        if (g as usize) >= self.groups.len() || self.groups[g as usize].in_run {
            return false;
        }
        if row.kind == RowKind::Sample {
            return false;
        }
        let mut ok_flag = true;
        let mut ti: usize = 0;
        while ti < row.terms.len() && ok_flag {
            if !self.check_place(
                g,
                row.terms[ti].oracle,
                row.terms[ti].part,
                row.terms[ti].v.vars,
                0,
            ) {
                ok_flag = false;
            }
            ti += 1;
        }
        let mut ui: usize = 0;
        while ui < row.units.len() && ok_flag {
            let u = row.units[ui];
            let tb = self.table_bits(u.oracle, u.part);
            if !self.check_place(g, u.oracle, u.part, tb, u.index) {
                ok_flag = false;
            }
            ui += 1;
        }
        if ok_flag && !self.validate_row_runs(g, &row) {
            ok_flag = false;
        }
        let mut fi: usize = 0;
        while fi < row.forms.len() && ok_flag {
            let o = row.forms[fi].oracle;
            let tb = self.table_bits(o, Part::Main);
            if !self.check_place(g, o, Part::Main, tb, 0) || !row.forms[fi].c.fits(tb) {
                ok_flag = false;
            }
            fi += 1;
        }
        if !ok_flag || self.row_reads_pad(g, &row) {
            return false;
        }
        self.groups[g as usize].rows.push(row);
        true
    }

    fn lay_part(&self, g: GroupId, part: Part) -> (Vec<u64>, u64) {
        let mlen = self.groups[g as usize].members.len();
        let mut first: Vec<u64> = Vec::new();
        let mut order: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < mlen {
            first.push(GROUP_LAYOUT_NONE);
            let o = self.groups[g as usize].members[i];
            let is_kept = self.groups[g as usize].kept[i];
            if self.has(o, part) && !(part == Part::Main && is_kept) {
                order.push(i);
            }
            i += 1;
        }
        // Stable insertion sort by row_bits descending.
        let mut s: usize = 1;
        while s < order.len() {
            let key = order[s];
            let key_rb = self.row_bits(self.groups[g as usize].members[key], part);
            let mut j = s;
            let mut shift = true;
            while j > 0 && shift {
                let prev_rb = self.row_bits(self.groups[g as usize].members[order[j - 1]], part);
                if prev_rb < key_rb {
                    order[j] = order[j - 1];
                    j -= 1;
                } else {
                    shift = false;
                }
            }
            order[j] = key;
            s += 1;
        }
        let mut next: u64 = 0;
        let mut oi: usize = 0;
        while oi < order.len() {
            let idx = order[oi];
            first[idx] = next;
            let rb = self.row_bits(self.groups[g as usize].members[idx], part);
            next += 1u64 << rb;
            oi += 1;
        }
        (first, next)
    }

    pub fn layout(&self, g: GroupId) -> GroupLayout {
        let grp_code = self.groups[g as usize].base_code;
        let grp_mask = self.groups[g as usize].mask_code;
        let (mask_first, mask_used) = self.lay_part(g, Part::Mask);
        let (main_first, main_used) = self.lay_part(g, Part::Main);
        let h = ceil_log2(mask_used);
        let k_main = ceil_log2(main_used);
        let k_tmp = if k_main >= h { k_main } else { h };
        let k = if k_tmp >= 1 { k_tmp } else { 1 };
        GroupLayout {
            k,
            h,
            log_ell: self.codes.base[grp_code as usize].log_ell(),
            log_ell_zk: self.codes.mask[grp_mask as usize].log_ell(),
            members: self.groups[g as usize].members.clone(),
            kept: self.groups[g as usize].kept.clone(),
            main_first,
            mask_first,
        }
    }

    pub fn begin_run(&mut self, g: GroupId) -> Option<RunInput> {
        if (g as usize) >= self.groups.len()
            || self.groups[g as usize].in_run
            || self.groups[g as usize].members.len() == 0
        {
            return None;
        }
        self.groups[g as usize].in_run = true;
        let lay = self.layout(g);
        let old_rows = core::mem::replace(&mut self.groups[g as usize].rows, Vec::new());
        let mut rows: Vec<Row> = Vec::new();
        let mut i: usize = 0;
        while i < old_rows.len() {
            if old_rows[i].kind == RowKind::Plain {
                rows.push(old_rows[i].clone());
            }
            i += 1;
        }
        let members = self.groups[g as usize].members.clone();
        let mut mi: usize = 0;
        while mi < members.len() {
            let o = members[mi];
            let mut si: usize = 0;
            while si < self.oracles[o as usize].sample_rows.len() {
                rows.push(self.oracles[o as usize].sample_rows[si].clone());
                si += 1;
            }
            if self.oracles[o as usize].has_ledger {
                self.oracles[o as usize].ledger.close();
            }
            mi += 1;
        }
        let mut gi: usize = 0;
        while gi < old_rows.len() {
            if old_rows[gi].kind == RowKind::Generator {
                rows.push(old_rows[gi].clone());
            }
            gi += 1;
        }
        Some(RunInput { layout: lay, rows })
    }

    pub fn require_all_tested(&self) -> bool {
        let mut ok_flag = true;
        let mut i: usize = 0;
        while i < self.groups.len() && ok_flag {
            if !self.groups[i].in_run {
                ok_flag = false;
            }
            i += 1;
        }
        let mut j: usize = 0;
        while j < self.oracles.len() && ok_flag {
            if self.oracles[j].sampled && self.oracles[j].groups.len() == 0 {
                ok_flag = false;
            }
            j += 1;
        }
        ok_flag
    }
}

fn rebind_row_oracle(row: &mut Row, mine: OracleId) {
    let mut i: usize = 0;
    while i < row.terms.len() {
        row.terms[i].oracle = mine;
        i += 1;
    }
    let mut u: usize = 0;
    while u < row.units.len() {
        row.units[u].oracle = mine;
        u += 1;
    }
    let mut r: usize = 0;
    while r < row.runs.len() {
        row.runs[r].oracle = mine;
        r += 1;
    }
    let mut f: usize = 0;
    while f < row.forms.len() {
        row.forms[f].oracle = mine;
        f += 1;
    }
}

fn insert_oracle_sorted(v: &mut Vec<OracleId>, pos: usize, val: OracleId) {
    let mut out: Vec<OracleId> = Vec::new();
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

fn insert_bool_sorted(v: &mut Vec<bool>, pos: usize, val: bool) {
    let mut out: Vec<bool> = Vec::new();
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

#[inline(always)]
pub fn group_index(index: u64, row_bits: u32, first: u64, group_row_bits: u32) -> u64 {
    let row = index & ((1u64 << row_bits) - 1);
    let place = index >> row_bits;
    (first + row) + (place << group_row_bits)
}

fn kept_form_index(kept: &mut Vec<KeptForm>, o: OracleId) -> usize {
    let mut at: usize = 0;
    while at < kept.len() && kept[at].oracle < o {
        at += 1;
    }
    if at < kept.len() && kept[at].oracle == o {
        return at;
    }
    let mut out: Vec<KeptForm> = Vec::new();
    let mut i: usize = 0;
    while i < at {
        out.push(kept[i].clone());
        i += 1;
    }
    out.push(KeptForm {
        oracle: o,
        c: Form::empty(),
    });
    while i < kept.len() {
        out.push(kept[i].clone());
        i += 1;
    }
    *kept = out;
    at
}

fn carry_entry_into_group(
    l: &GroupLayout,
    mem_idx: usize,
    o: OracleId,
    part: Part,
    a: u32,
    index: u64,
    coeff: GoldilocksE,
    acc: &mut GroupRow,
) {
    if part == Part::Mask {
        let gi = group_index(index, a, l.mask_first[mem_idx], l.h) as usize;
        acc.d[gi] = add_e(acc.d[gi], coeff);
    } else if l.kept[mem_idx] {
        let ki = kept_form_index(&mut acc.kept, o);
        acc.kept[ki].c.add_entry(index, coeff);
    } else {
        let gi = group_index(index, a, l.main_first[mem_idx], l.k);
        acc.c.add_entry(gi, coeff);
    }
}

fn carry_term_into_group(
    s: &Statement,
    l: &GroupLayout,
    t: &Term,
    x: GoldilocksE,
    acc: &mut GroupRow,
) -> bool {
    let mem_idx = match l.find(t.oracle) {
        Some(idx) => idx,
        None => return false,
    };
    let mut v = t.v.clone();
    v.scalar = mul_e(v.scalar, x);
    if t.part == Part::Main && l.kept[mem_idx] {
        let ki = kept_form_index(&mut acc.kept, t.oracle);
        acc.kept[ki].c.add_tensor(v);
        return true;
    }
    let a = s.row_bits(t.oracle, t.part);
    let first = match t.part {
        Part::Main => l.main_first[mem_idx],
        Part::Mask => l.mask_first[mem_idx],
    };
    let bits = match t.part {
        Part::Main => l.k,
        Part::Mask => l.h,
    };
    if !v.insert_choice(a, bits - a, first >> a) {
        return false;
    }
    match t.part {
        Part::Main => {
            acc.c.add_tensor(v);
            true
        }
        Part::Mask => v.add_to(&mut acc.d),
    }
}

fn carry_form_into_group(
    s: &Statement,
    l: &GroupLayout,
    f: &MainForm,
    x: GoldilocksE,
    acc: &mut GroupRow,
) -> bool {
    let mem_idx = match l.find(f.oracle) {
        Some(idx) => idx,
        None => return false,
    };
    if l.kept[mem_idx] {
        let ki = kept_form_index(&mut acc.kept, f.oracle);
        acc.kept[ki].c.add_form_scaled(&f.c, x);
        return true;
    }
    let a = s.row_bits(f.oracle, Part::Main);
    let mut c = f.c.clone();
    if !c.insert_choice(a, l.k - a, l.main_first[mem_idx] >> a) {
        return false;
    }
    acc.c.add_form_scaled(&c, x);
    true
}

fn add_row_units_to_group(
    s: &Statement,
    l: &GroupLayout,
    units: &[Unit],
    x: GoldilocksE,
    acc: &mut GroupRow,
) -> bool {
    let mut ok_flag = true;
    let mut ui: usize = 0;
    while ui < units.len() && ok_flag {
        let u = units[ui];
        match l.find(u.oracle) {
            Some(mem_idx) => {
                let a = s.row_bits(u.oracle, u.part);
                carry_entry_into_group(
                    l,
                    mem_idx,
                    u.oracle,
                    u.part,
                    a,
                    u.index,
                    times_e(x, u.coeff),
                    acc,
                );
            }
            None => {
                ok_flag = false;
            }
        }
        ui += 1;
    }
    ok_flag
}

fn add_row_runs_to_group(
    s: &Statement,
    l: &GroupLayout,
    runs: &[Run],
    x: GoldilocksE,
    acc: &mut GroupRow,
) -> bool {
    let mut ok_flag = true;
    let mut ri: usize = 0;
    while ri < runs.len() && ok_flag {
        let o = runs[ri].oracle;
        let part = runs[ri].part;
        let first = runs[ri].first;
        let step = runs[ri].step;
        match l.find(o) {
            Some(mem_idx) => {
                let a = s.row_bits(o, part);
                let mut j: usize = 0;
                while j < runs[ri].coeffs.len() {
                    let c = times_e(x, runs[ri].coeffs[j]);
                    carry_entry_into_group(l, mem_idx, o, part, a, first + step * (j as u64), c, acc);
                    j += 1;
                }
            }
            None => {
                ok_flag = false;
            }
        }
        ri += 1;
    }
    ok_flag
}

/// `acc += x * row` on group layout `l` (matches `blk::add_to_group_row`).
pub fn add_to_group_row(
    s: &Statement,
    l: &GroupLayout,
    row: &Row,
    x: GoldilocksE,
    acc: &mut GroupRow,
) -> bool {
    if acc.d.len() == 0 {
        let d_len = 1usize << (l.h + l.log_ell_zk);
        let mut i: usize = 0;
        while i < d_len {
            acc.d.push(zero_e());
            i += 1;
        }
    }
    let mut ok_flag = true;
    let mut ti: usize = 0;
    while ti < row.terms.len() && ok_flag {
        if !carry_term_into_group(s, l, &row.terms[ti], x, acc) {
            ok_flag = false;
        }
        ti += 1;
    }
    if ok_flag && !add_row_units_to_group(s, l, &row.units, x, acc) {
        ok_flag = false;
    }
    if ok_flag && !add_row_runs_to_group(s, l, &row.runs, x, acc) {
        ok_flag = false;
    }
    let mut fi: usize = 0;
    while fi < row.forms.len() && ok_flag {
        if !carry_form_into_group(s, l, &row.forms[fi], x, acc) {
            ok_flag = false;
        }
        fi += 1;
    }
    if !ok_flag {
        return false;
    }
    acc.target = add_e(acc.target, mul_e(x, row.target));
    true
}

/// Combine all rows of `in_run` under powers of `x` (matches `Bat::combine`).
pub fn bat_combine(s: &Statement, g: GroupId, in_run: &RunInput, x: GoldilocksE) -> Option<GroupRow> {
    let mut out = GroupRow::empty(g);
    let mut power = one_e();
    let mut ok_flag = true;
    let mut i: usize = 0;
    while i < in_run.rows.len() && ok_flag {
        if !add_to_group_row(s, &in_run.layout, &in_run.rows[i], power, &mut out) {
            ok_flag = false;
        } else {
            power = mul_e(power, x);
        }
        i += 1;
    }
    if ok_flag { Some(out) } else { None }
}

/// Convert `PadPlace` to `PadSlot`.
pub fn pad_place_to_slot(p: PadPlace) -> PadSlot {
    PadSlot {
        part: if p.part == OraclePart::Mask {
            Part::Mask
        } else {
            Part::Main
        },
        index: p.index,
    }
}

/// Basis element `theta(t)` for `t in 0..3`: `(1,0,0)`, `(0,1,0)`, `(0,0,1)`.
pub fn basis_theta(t: usize) -> GoldilocksE {
    if t == 0 {
        GoldilocksE([1, 0, 0])
    } else if t == 1 {
        GoldilocksE([0, 1, 0])
    } else {
        GoldilocksE([0, 0, 1])
    }
}

/// Evaluate `neg_e` convenience re-export for `context.rs`.
#[inline(always)]
pub fn neg_one_e() -> GoldilocksE {
    neg_e(one_e())
}
