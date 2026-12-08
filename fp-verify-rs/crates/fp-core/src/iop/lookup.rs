//! Multiset lookup-forest argument verifier with `< 2^32` `forest-keys` and
//! `no-wrap-pin-forest` guards, batched product-tree reduction, table-leaves PSC,
//! multiplicity-bit booleanity check, and `LkpPublic` validation.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/verifier/src/vf_lookup_argument.h` (`forestShape`, `forestPubRun`,
//!   `forestPubAsk`, `forestElems`, `forestLins`, `forestTie`, `forestPad`, `forestJoin`,
//!   `forestPhiB`, `forestPhiP`)
//! - `FlashProve/blocks/iop/lkp.h` (`lkp_fault`, `lkp_only_padding`)

use alloc::vec::Vec;
use crate::chain::{ChainKind, VerifierTranscript};
use crate::field::{add_e, mul_e, one_e, pow_e, scale_e, sub_e, zero_e, GoldilocksE, GoldilocksF, P_W};
use crate::iop::psc::{
    hand_down_product_level, order_default, verify_product_level, AffForm, AffSlotTerm, SlotBank,
    SlotPsc,
};
use crate::iop::sumcheck::{layer_slots, sumcheck_slots, RoundForm};
use crate::iop::IopError;
use crate::mi::tap::eq_table_msb;
use crate::reader::SliceReader;

pub const FOREST_MAX_CALLS: usize = 16;
pub const FOREST_MAX_TREES: usize = 256;
pub const FOREST_MIN_DEPTH: u32 = 10;
pub const FOREST_PLANES_LOG: u32 = 5;
pub const FOREST_PLANES: usize = 32;
pub const FOREST_MAX_TABLE_BITS: u32 = 16;
pub const FOREST_MAX_LM: u32 = FOREST_MAX_TABLE_BITS + FOREST_PLANES_LOG;

// ---- Call descriptor & ForestShape (vf_lookup_argument.h) ----

/// Lookup call descriptor mirroring `Call` in `verifier/src/vf_common.h`.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LookupCallSpec {
    pub k: u32,
    pub n: u32,
    pub kappa: u32,
    pub fn_kind: u32,
    pub t0: u64,
    /// `has_tau == false` means the range table `0, 1, ..., 2^k - 1`;
    /// `has_tau == true` means `tau` has exact length `2^k`.
    pub has_tau: bool,
    pub tau: Vec<u64>,
}

impl LookupCallSpec {
    #[inline(always)]
    pub fn tau_at(&self, t: u64) -> Option<u64> {
        if self.k > FOREST_MAX_TABLE_BITS || (t >> self.k) != 0 {
            return None;
        }
        if !self.has_tau {
            Some(t)
        } else {
            let idx = t as usize;
            if idx < self.tau.len() {
                Some(self.tau[idx])
            } else {
                None
            }
        }
    }
}

/// Validated lookup-forest geometry (matches `HForest` shape fields in `vf_lookup_argument.h`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ForestShape {
    pub d_t: u32,
    pub k_t: u32,
    pub nt: usize,
    pub r_k: u32,
    pub nc: usize,
    pub c_k: u32,
    pub iota: Vec<u32>,
    pub first: Vec<usize>,
    pub call_of: Vec<usize>,
}

impl ForestShape {
    #[inline(always)]
    pub fn v(&self) -> u32 {
        self.d_t + self.r_k
    }

    #[inline(always)]
    pub fn d(&self) -> u32 {
        self.k_t + self.c_k
    }

    #[inline(always)]
    pub fn empty_keys(&self) -> u64 {
        let total_trees = 1u64 << self.r_k;
        (total_trees - (self.nt as u64)) << self.d_t
    }

    pub fn total_padding(&self, pub_counts: &[u64]) -> Option<u64> {
        let mut s = self.empty_keys();
        let mut i: usize = 0;
        let mut valid = true;
        while i < pub_counts.len() && valid {
            match s.checked_add(pub_counts[i]) {
                Some(next) => s = next,
                None => valid = false,
            }
            i += 1;
        }
        if valid {
            Some(s)
        } else {
            None
        }
    }
}

fn validate_lookup_call(c: &LookupCallSpec) -> Result<(), IopError> {
    if c.k < 5 || c.k > FOREST_MAX_TABLE_BITS || c.fn_kind > 2 || c.n > 62 {
        return Err(IopError::ForestBadCallShape);
    }
    if (c.t0 >> c.k) != 0 {
        return Err(IopError::ForestBadCallShape);
    }
    if c.n < FOREST_MIN_DEPTH {
        return Err(IopError::ForestDepthInvalid);
    }
    if c.kappa != FOREST_PLANES_LOG {
        return Err(IopError::ForestBadPlanes);
    }
    if !c.has_tau {
        return Ok(());
    }
    let expected_len = 1usize << (c.k as usize);
    if c.tau.len() != expected_len {
        return Err(IopError::ForestBadCallShape);
    }
    let mut i: usize = 0;
    let mut valid = true;
    while i < c.tau.len() && valid {
        if c.tau[i] >= P_W {
            valid = false;
        }
        i += 1;
    }
    if valid {
        Ok(())
    } else {
        Err(IopError::ForestBadRowValue)
    }
}

/// Stable descending sort of `0..nc` by `iota[c]` (pure Aeneas-safe insertion sort).
fn stable_sort_desc_by_iota(iota: &[u32]) -> Vec<usize> {
    let nc = iota.len();
    let mut ord: Vec<usize> = Vec::new();
    let mut c: usize = 0;
    while c < nc {
        ord.push(c);
        let mut j = c;
        while j > 0 && iota[ord[j - 1]] < iota[ord[j]] {
            let a = ord[j - 1];
            let b = ord[j];
            ord[j - 1] = b;
            ord[j] = a;
            j -= 1;
        }
        c += 1;
    }
    ord
}

/// Validate and compute `ForestShape` for a batch of lookup calls (matches `forestShape`),
/// enforcing `< 2^32` `forest-keys` (`v < 32`) and `no-wrap-pin-forest` (`2^(d + 32) < P_W`).
pub fn forest_shape(calls: &[LookupCallSpec], lid: u32) -> Result<ForestShape, IopError> {
    let nc = calls.len();
    if nc < 1 || nc > FOREST_MAX_CALLS {
        return Err(IopError::ForestCallsInvalid);
    }
    let mut i: usize = 0;
    let mut err: Option<IopError> = None;
    let mut d_t = lid;
    let mut k_t: u32 = 0;
    while i < nc && err.is_none() {
        match validate_lookup_call(&calls[i]) {
            Ok(()) => {
                if calls[i].n < d_t {
                    d_t = calls[i].n;
                }
                if calls[i].k > k_t {
                    k_t = calls[i].k;
                }
            }
            Err(e) => err = Some(e),
        }
        i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if d_t < FOREST_MIN_DEPTH {
        return Err(IopError::ForestDepthInvalid);
    }
    let mut c_k: u32 = 0;
    while (1usize << (c_k as usize)) < nc {
        c_k += 1;
    }
    let mut iota: Vec<u32> = Vec::new();
    let mut nt_u64: u64 = 0;
    let mut c: usize = 0;
    while c < nc {
        let io = calls[c].n - d_t;
        iota.push(io);
        nt_u64 = nt_u64.saturating_add(1u64 << io);
        c += 1;
    }
    if nt_u64 > (FOREST_MAX_TREES as u64) {
        return Err(IopError::ForestTreesExceeded);
    }
    let nt = nt_u64 as usize;
    let mut r_k: u32 = 0;
    while (1usize << (r_k as usize)) < nt {
        r_k += 1;
    }
    // `< 2^32` forest-keys guard (vf_lookup_argument.h line 130)
    if d_t + r_k >= 32 {
        return Err(IopError::ForestKeysExceeded);
    }
    // `no-wrap-pin-forest` guard (vf_lookup_argument.h line 131)
    let d_total = k_t + c_k;
    if d_total + 32 >= 64 {
        return Err(IopError::ForestNoWrapViolated);
    }
    let bound_128: u128 = 1u128 << (d_total + 32);
    if bound_128 >= (P_W as u128) {
        return Err(IopError::ForestNoWrapViolated);
    }
    let ord = stable_sort_desc_by_iota(&iota);
    let mut first: Vec<usize> = Vec::new();
    let mut zc: usize = 0;
    while zc < nc {
        first.push(0);
        zc += 1;
    }
    let mut call_of: Vec<usize> = Vec::new();
    let mut zt: usize = 0;
    while zt < nt {
        call_of.push(0);
        zt += 1;
    }
    let mut at: usize = 0;
    let mut oi: usize = 0;
    let mut place_ok = true;
    while oi < nc && place_ok {
        let cid = ord[oi];
        let trees_c = 1usize << (iota[cid] as usize);
        if (at & (trees_c - 1)) != 0 {
            place_ok = false;
        } else {
            first[cid] = at;
            let mut b: usize = 0;
            while b < trees_c {
                call_of[at + b] = cid;
                b += 1;
            }
            at += trees_c;
        }
        oi += 1;
    }
    if !place_ok || at != nt {
        return Err(IopError::InvalidShape);
    }
    Ok(ForestShape {
        d_t,
        k_t,
        nt,
        r_k,
        nc,
        c_k,
        iota,
        first,
        call_of,
    })
}

/// Last key-level variable order (matches `orderForestRange` in `vf_lookup_argument.h`).
pub fn order_forest_range(mu: usize, r_k: usize) -> Option<Vec<usize>> {
    if mu < r_k.saturating_add(9) {
        return None;
    }
    let fixed_head: [usize; 9] = [2, 1, 0, 5, 4, 3, 8, 7, 6];
    let mut o: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < 9 {
        o.push(r_k + fixed_head[i]);
        i += 1;
    }
    let mut v = mu;
    while v > r_k + 9 {
        v -= 1;
        o.push(v);
    }
    let mut rv = r_k;
    while rv > 0 {
        rv -= 1;
        o.push(rv);
    }
    Some(o)
}

/// Accumulate `count` padding places of call `c` starting at `first` into `pub_counts`
/// (matches `forestPubRun`).
pub fn forest_pub_run(
    h: &ForestShape,
    pub_counts: &mut [u64],
    c: usize,
    mut first: u64,
    mut count: u64,
) -> Result<(), IopError> {
    if pub_counts.len() != h.nt || c >= h.nc {
        return Err(IopError::ForestPubOverflow);
    }
    let total_n = 1u64 << (h.d_t + h.iota[c]);
    let tree_sz = 1u64 << h.d_t;
    if first > total_n || count > total_n - first {
        return Err(IopError::ForestPubOverflow);
    }
    while count > 0 {
        let b = first >> h.d_t;
        let rem_in_tree = (b + 1) * tree_sz - first;
        let take = if count < rem_in_tree {
            count
        } else {
            rem_in_tree
        };
        let tree_idx = h.first[c] + (b as usize);
        pub_counts[tree_idx] = pub_counts[tree_idx].saturating_add(take);
        first += take;
        count -= take;
    }
    Ok(())
}

/// Validate per-tree padding counts `pub_counts`, rejecting any tree overflow or all-padding call
/// (matches `forestPubAsk`).
pub fn forest_pub_ask(h: &ForestShape, pub_counts: &[u64]) -> Result<(), IopError> {
    if pub_counts.len() != h.nt {
        return Err(IopError::ForestPubOverflow);
    }
    let tree_cap = 1u64 << h.d_t;
    let mut y: usize = 0;
    let mut cap_ok = true;
    while y < h.nt && cap_ok {
        if pub_counts[y] > tree_cap {
            cap_ok = false;
        }
        y += 1;
    }
    if !cap_ok {
        return Err(IopError::ForestPubOverflow);
    }
    let mut c: usize = 0;
    let mut non_empty = true;
    while c < h.nc && non_empty {
        let trees_c = 1usize << (h.iota[c] as usize);
        let mut padded: u64 = 0;
        let mut b: usize = 0;
        while b < trees_c {
            padded = padded.saturating_add(pub_counts[h.first[c] + b]);
            b += 1;
        }
        if (padded >> (h.d_t + h.iota[c])) != 0 {
            non_empty = false;
        }
        c += 1;
    }
    if !non_empty {
        return Err(IopError::ForestOnlyPadding);
    }
    Ok(())
}

/// Total message/mask slots consumed by a lookup forest (matches `forestElems`).
pub fn forest_elems(h: &ForestShape) -> Option<u64> {
    let tie0 = try_opt!(sumcheck_slots(RoundForm::Eq2, 0, 3, 3, 0));
    let tie_rest = try_opt!(sumcheck_slots(RoundForm::Eq2, 0, 2, 3, 0));
    let mut s = try_opt!(tie0.checked_add(try_opt!(30u64.checked_mul(tie_rest))));
    let v = h.v();
    let mut mu: u32 = 0;
    let mut valid = true;
    while mu < v && valid {
        match layer_slots(mu) {
            Some(ls) => match s.checked_add(ls) {
                Some(next) => s = next,
                None => valid = false,
            },
            None => valid = false,
        }
        mu += 1;
    }
    let d = h.d();
    let mut l: u32 = 0;
    while l < d && valid {
        match layer_slots(5 + l) {
            Some(ls) => match s.checked_add(ls) {
                Some(next) => s = next,
                None => valid = false,
            },
            None => valid = false,
        }
        l += 1;
    }
    if !valid {
        return None;
    }
    let leaves = 1u64 + 2u64 * (d as u64) + 5u64;
    let bits = try_opt!(sumcheck_slots(RoundForm::Eq2, 5 + d, 1, 2, 0));
    let s2 = try_opt!(s.checked_add(leaves));
    s2.checked_add(bits)
}

/// Number of linear claims emitted by `forestObjects` (`31 + v + d + 1`, matches `forestLins`).
#[inline(always)]
pub fn forest_lins(h: &ForestShape) -> usize {
    31 + (h.v() as usize) + (h.d() as usize) + 1
}

/// Number of columns of the planes matrix `BZ` of `2^lm` rows (matches `forestPlaneCols`).
pub fn forest_plane_cols(h: &ForestShape, lm: u32) -> Option<u64> {
    if lm < 5 || lm > h.k_t + 5 || lm > FOREST_MAX_LM {
        return None;
    }
    Some((h.nc as u64) << (h.k_t + 5 - lm))
}

fn forest_eq_table_msb(point_msb: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    let k = point_msb.len();
    if k > (FOREST_MAX_LM as usize) {
        return None;
    }
    let mut t: Vec<GoldilocksE> = Vec::new();
    t.push(one_e());
    let mut b: usize = 0;
    while b < k {
        let z = point_msb[b];
        let omz = sub_e(one_e(), z);
        let cur = t.len();
        let mut next: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < cur {
            let v = t[i];
            next.push(mul_e(v, omz));
            next.push(mul_e(v, z));
            i += 1;
        }
        t = next;
        b += 1;
    }
    Some(t)
}

/// Row weights `phiP[r] = 2^(r mod 32)` for multiplicity sum check (matches `forestPhiP`).
pub fn forest_phi_p(lm: u32) -> Option<Vec<GoldilocksE>> {
    if lm > FOREST_MAX_LM {
        return None;
    }
    let n = 1usize << (lm as usize);
    let mut p: Vec<GoldilocksE> = Vec::new();
    let mut r: usize = 0;
    while r < n {
        let bit = (r & 31) as u32;
        p.push(GoldilocksE::from_f(GoldilocksF::from_u64(1u64 << bit)));
        r += 1;
    }
    Some(p)
}

/// Row weights `phiB_e` for plane claim `e in {0, 1}` (matches `forestPhiB`).
pub fn forest_phi_b(
    h: &ForestShape,
    zb: &[GoldilocksE],
    lm: u32,
) -> Option<Vec<GoldilocksE>> {
    let _cols = try_opt!(forest_plane_cols(h, lm));
    let m = (5 + h.d()) as usize;
    if zb.len() != m {
        return None;
    }
    let start = (h.k_t + 5 - lm) as usize;
    let kt = h.k_t as usize;
    let ck = h.c_k as usize;
    let mut z: Vec<GoldilocksE> = Vec::new();
    let mut i = start;
    while i < kt {
        z.push(zb[i]);
        i += 1;
    }
    let mut j = kt + ck;
    while j < m {
        z.push(zb[j]);
        j += 1;
    }
    if z.len() != (lm as usize) {
        return None;
    }
    forest_eq_table_msb(&z)
}

// ---- Full Lookup-Forest Verifier (vf_lookup_argument.h::forestPad) ----

/// Work-bit schedule for the rounds of a lookup forest.
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ForestWorkBits {
    pub shift: u32,
    pub alpha: u32,
    pub psc_eps: u32,
    pub psc_round: u32,
    pub psc_y: u32,
    pub line: u32,
    pub planes: u32,
    pub zero: u32,
}

impl ForestWorkBits {
    pub fn zero() -> Self {
        ForestWorkBits {
            shift: 0,
            alpha: 0,
            psc_eps: 0,
            psc_round: 0,
            psc_y: 0,
            line: 0,
            planes: 0,
            zero: 0,
        }
    }
}

/// Complete output of `verify_lookup_forest` (matches `HForest` post-`forestPad`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ForestTranscriptOut {
    pub shape: ForestShape,
    pub theta: GoldilocksE,
    pub alpha: GoldilocksE,
    pub pad_factor: GoldilocksE,
    pub rows: Vec<AffForm>,
    pub leaves_psc: SlotPsc,
    pub leaves_a: GoldilocksE,
    pub s_bit: u32,
    pub zx: Vec<GoldilocksE>,
    pub zy: Vec<GoldilocksE>,
    pub e_weights: Vec<GoldilocksE>,
    pub c_end: AffForm,
    pub zb0: Vec<GoldilocksE>,
    pub zb1: Vec<GoldilocksE>,
    pub t_t: Vec<GoldilocksE>,
}

fn pad_key_e(calls: &[LookupCallSpec], theta: GoldilocksE, c: usize) -> Option<GoldilocksE> {
    if c >= calls.len() {
        return None;
    }
    let raw_t0 = try_opt!(calls[c].tau_at(calls[c].t0));
    let base = GoldilocksE::from_f(GoldilocksF::from_u64(raw_t0));
    Some(add_e(base, scale_e(c as u64, theta)))
}

fn draw_point_msb(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    count: usize,
    work_bits: u32,
) -> Result<Vec<GoldilocksE>, IopError> {
    if !tr.close_round(r, ChainKind::Algebraic, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let mut by_var: Vec<GoldilocksE> = Vec::new();
    let mut i: usize = 0;
    while i < count {
        by_var.push(tr.draw_e(r));
        i += 1;
    }
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    // Reverse so MSB is at index 0 (matches `rhoT.assign(byVariable.rbegin(), byVariable.rend())`)
    let mut rev: Vec<GoldilocksE> = Vec::new();
    let mut j = count;
    while j > 0 {
        j -= 1;
        rev.push(by_var[j]);
    }
    Ok(rev)
}

fn verify_forest_tie_step(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    j: usize,
    prev_s_p: u32,
    pad_factor: GoldilocksE,
    wb: ForestWorkBits,
) -> Result<(u32, u32, u32, AffForm), IopError> {
    let start = if j > 0 {
        AffForm::slot(prev_s_p)
    } else {
        AffForm::constant(zero_e())
    };
    let n_ends: u32 = if j > 0 { 2 } else { 3 };
    let mut p = try_res!(SlotPsc::begin(bank, tr, r, slot, start, wb.psc_eps));
    let mut at = try_res!(p.ends(bank, tr, r, slot, 3, n_ends, wb.psc_y));
    let s_z = if j == 0 {
        let z0 = at;
        at = match at.checked_add(1) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        z0
    } else {
        0
    };
    let s_p = at;
    let s_gj = match at.checked_add(1) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let vp = match bank.shown(s_p) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let vg = match bank.shown(s_gj) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let power = mul_e(mul_e(vp, vp), vg);
    let s0 = if j > 0 {
        power
    } else {
        let vz = match bank.shown(s_z) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        sub_e(vz, mul_e(pad_factor, power))
    };
    let zero_kept = AffForm::zero();
    let row = match p.finish_row(bank, s0, &zero_kept) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    Ok((s_z, s_p, s_gj, row))
}

fn verify_forest_tie(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    pad_factor: GoldilocksE,
    wb: ForestWorkBits,
    rows: &mut Vec<AffForm>,
) -> Result<(u32, Vec<GoldilocksE>, AffForm), IopError> {
    let mut s_z: u32 = 0;
    let mut s_p: u32 = 0;
    let mut s_g: Vec<u32> = Vec::new();
    let mut j: usize = 0;
    let mut err: Option<IopError> = None;
    while j < 31 && err.is_none() {
        match verify_forest_tie_step(bank, tr, r, slot, j, s_p, pad_factor, wb) {
            Ok((step_z, step_p, step_gj, row)) => {
                if j == 0 {
                    s_z = step_z;
                }
                s_p = step_p;
                s_g.push(step_gj);
                rows.push(row);
            }
            Err(e) => err = Some(e),
        }
        j += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    s_g.push(s_p);
    let rho_t = try_res!(draw_point_msb(tr, r, 5, wb.planes));
    let ej = match eq_table_msb(&rho_t) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    if s_g.len() != FOREST_PLANES || ej.len() != FOREST_PLANES {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let mut s_terms: Vec<AffSlotTerm> = Vec::new();
    let mut g_idx: usize = 0;
    while g_idx < FOREST_PLANES {
        s_terms.push(AffSlotTerm {
            slot: s_g[g_idx],
            coef: ej[g_idx],
        });
        g_idx += 1;
    }
    let c_t = AffForm {
        e: Vec::new(),
        s: s_terms,
        c: zero_e(),
    };
    Ok((s_z, rho_t, c_t))
}

fn verify_forest_key_level(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    mu: usize,
    v: usize,
    r_k: usize,
    rho: &[GoldilocksE],
    claim: &AffForm,
    wb: ForestWorkBits,
) -> Result<(Vec<GoldilocksE>, AffForm, AffForm), IopError> {
    let ord = if mu + 1 == v {
        match order_forest_range(mu, r_k) {
            Some(o) => o,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        }
    } else {
        order_default(mu)
    };
    let out = try_res!(verify_product_level(
        bank,
        tr,
        r,
        slot,
        mu,
        rho,
        claim,
        &ord,
        wb.psc_eps,
        wb.psc_round,
        wb.psc_y,
        wb.line,
    ));
    let (next_rho, next_claim) = hand_down_product_level(&out);
    Ok((next_rho, next_claim, out.row))
}

fn verify_forest_key_tree(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    h: &ForestShape,
    s_z: u32,
    wb: ForestWorkBits,
    rows: &mut Vec<AffForm>,
) -> Result<(Vec<GoldilocksE>, Vec<GoldilocksE>, AffForm), IopError> {
    let v = h.v() as usize;
    let r_k = h.r_k as usize;
    let d_t = h.d_t as usize;
    let mut rho: Vec<GoldilocksE> = Vec::new();
    let mut claim = AffForm::slot(s_z);
    let mut mu: usize = 0;
    let mut err: Option<IopError> = None;
    while mu < v && err.is_none() {
        match verify_forest_key_level(bank, tr, r, slot, mu, v, r_k, &rho, &claim, wb) {
            Ok((next_rho, next_claim, row)) => {
                rows.push(row);
                rho = next_rho;
                claim = next_claim;
            }
            Err(e) => err = Some(e),
        }
        mu += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    if rho.len() != v {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let mut zx: Vec<GoldilocksE> = Vec::new();
    let mut xi: usize = 0;
    while xi < d_t {
        zx.push(rho[xi]);
        xi += 1;
    }
    let mut zy: Vec<GoldilocksE> = Vec::new();
    let mut yi = d_t;
    while yi < v {
        zy.push(rho[yi]);
        yi += 1;
    }
    Ok((zx, zy, claim))
}

fn verify_forest_table_side(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    h: &ForestShape,
    mut rho_t: Vec<GoldilocksE>,
    mut c_t: AffForm,
    wb: ForestWorkBits,
    rows: &mut Vec<AffForm>,
) -> Result<(SlotPsc, Vec<GoldilocksE>, Vec<GoldilocksE>, u32), IopError> {
    let d = h.d() as usize;
    let m = 5 + d;
    let mut l: usize = 0;
    let mut err: Option<IopError> = None;
    while l < d && err.is_none() {
        let ord = order_default(5 + l);
        match verify_product_level(
            bank,
            tr,
            r,
            slot,
            5 + l,
            &rho_t,
            &c_t,
            &ord,
            wb.psc_eps,
            wb.psc_round,
            wb.psc_y,
            wb.line,
        ) {
            Ok(o) => {
                let (next_rho, next_claim) = hand_down_product_level(&o);
                rows.push(o.row);
                rho_t = next_rho;
                c_t = next_claim;
            }
            Err(e) => err = Some(e),
        }
        l += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    if rho_t.len() != m {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    // Step 7: table leaves affine PSC
    let mut leaves_psc = try_res!(SlotPsc::begin(bank, tr, r, slot, c_t, wb.psc_eps));
    let mut zb0: Vec<GoldilocksE> = Vec::new();
    let mut j: usize = 0;
    while j < m && err.is_none() {
        let deg: u32 = if j < d { 2 } else { 1 };
        match leaves_psc.round_form(tr, r, slot, RoundForm::Eq, rho_t[j], deg, wb.psc_round) {
            Ok(chal) => zb0.push(chal),
            Err(e) => err = Some(e),
        }
        j += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    // Step 8: multiplicity bits booleanity PSC
    let r5 = try_res!(draw_point_msb(tr, r, m, wb.zero));
    let mut bits_psc =
        try_res!(SlotPsc::begin(bank, tr, r, slot, AffForm::constant(zero_e()), wb.psc_eps));
    let mut zb1: Vec<GoldilocksE> = Vec::new();
    let mut bj: usize = 0;
    while bj < m && err.is_none() {
        match bits_psc.round_form(tr, r, slot, RoundForm::Eq2, r5[bj], 0, wb.psc_round) {
            Ok(chal) => zb1.push(chal),
            Err(e) => err = Some(e),
        }
        bj += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    let s_bit = try_res!(bits_psc.ends(bank, tr, r, slot, 2, 1, wb.psc_y));
    let b_sh = match bank.shown(s_bit) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let s0_bits = sub_e(mul_e(b_sh, b_sh), b_sh);
    let bits_row = match bits_psc.finish_row(bank, s0_bits, &AffForm::zero()) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    rows.push(bits_row);
    Ok((leaves_psc, zb0, zb1, s_bit))
}

fn compute_forest_table_evals(
    h: &ForestShape,
    calls: &[LookupCallSpec],
    theta: GoldilocksE,
    alpha: GoldilocksE,
    zy: &[GoldilocksE],
    zb0: &[GoldilocksE],
) -> Result<(Vec<GoldilocksE>, Vec<GoldilocksE>, GoldilocksE), IopError> {
    let mut e_weights: Vec<GoldilocksE> = Vec::new();
    let mut t_t: Vec<GoldilocksE> = Vec::new();
    let mut c: usize = 0;
    let mut err: Option<IopError> = None;
    while c < h.nc && err.is_none() {
        if h.r_k < h.iota[c] {
            err = Some(IopError::InvalidShape);
        } else {
            let hi = (h.r_k - h.iota[c]) as usize;
            let pre = (h.first[c] as u64) >> h.iota[c];
            let mut ew = one_e();
            let mut i: usize = 0;
            while i < hi {
                let bit = (pre >> ((hi - 1 - i) as u32)) & 1;
                let fac = if bit == 1 {
                    zy[i]
                } else {
                    sub_e(one_e(), zy[i])
                };
                ew = mul_e(ew, fac);
                i += 1;
            }
            e_weights.push(ew);
            let k_c = calls[c].k as usize;
            let u_start = (h.k_t as usize) - k_c;
            let mut tt = zero_e();
            if !calls[c].has_tau {
                let mut bi: usize = 0;
                while bi < k_c {
                    let pow2 = 1u64 << ((k_c - 1 - bi) as u32);
                    tt = add_e(tt, scale_e(pow2, zb0[u_start + bi]));
                    bi += 1;
                }
            } else {
                match eq_table_msb(&zb0[u_start..u_start + k_c]) {
                    Some(et) => {
                        let mut ti: usize = 0;
                        while ti < et.len() {
                            tt = add_e(tt, scale_e(calls[c].tau[ti], et[ti]));
                            ti += 1;
                        }
                    }
                    None => err = Some(IopError::InvalidShape),
                }
            }
            t_t.push(tt);
        }
        c += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let kt = h.k_t as usize;
    let ck = h.c_k as usize;
    let ec = match eq_table_msb(&zb0[kt..kt + ck]) {
        Some(v) => v,
        None => return Err(IopError::InvalidShape),
    };
    let mut row = zero_e();
    let mut ci: usize = 0;
    while ci < ec.len() {
        let of = if ci < h.nc { ci } else { h.nc - 1 };
        let shifted = add_e(t_t[of], scale_e(of as u64, theta));
        row = add_e(row, mul_e(ec[ci], shifted));
        ci += 1;
    }
    let leaves_a = sub_e(sub_e(alpha, one_e()), row);
    Ok((e_weights, t_t, leaves_a))
}

fn compute_forest_pad_factor(
    h: &ForestShape,
    calls: &[LookupCallSpec],
    pub_counts: &[u64],
    theta: GoldilocksE,
    alpha: GoldilocksE,
) -> Result<GoldilocksE, IopError> {
    let pk0 = match pad_key_e(calls, theta, 0) {
        Some(v) => v,
        None => return Err(IopError::ForestBadCallShape),
    };
    let mut pad_factor = pow_e(sub_e(alpha, pk0), h.empty_keys());
    let mut y: usize = 0;
    let mut pk_ok = true;
    while y < h.nt && pk_ok {
        match pad_key_e(calls, theta, h.call_of[y]) {
            Some(pk) => {
                pad_factor = mul_e(pad_factor, pow_e(sub_e(alpha, pk), pub_counts[y]));
            }
            None => pk_ok = false,
        }
        y += 1;
    }
    if pk_ok {
        Ok(pad_factor)
    } else {
        Err(IopError::ForestBadCallShape)
    }
}

fn prepare_forest_setup(
    calls: &[LookupCallSpec],
    pub_counts: &[u64],
    lid: u32,
) -> Result<(ForestShape, u64), IopError> {
    let h = try_res!(forest_shape(calls, lid));
    try_res!(forest_pub_ask(&h, pub_counts));
    match forest_elems(&h) {
        Some(v) => Ok((h, v)),
        None => Err(IopError::InvalidShape),
    }
}

/// Full lookup-forest transcript verifier (matches `vf_lookup_argument.h::forestPad`).
pub fn verify_lookup_forest(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    calls: &[LookupCallSpec],
    pub_counts: &[u64],
    slot: &mut u32,
    lid: u32,
    wb: ForestWorkBits,
) -> Result<ForestTranscriptOut, IopError> {
    let (h, expected_slots) = match prepare_forest_setup(calls, pub_counts, lid) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    let slot0 = *slot;
    let theta = if h.nc > 1 {
        if !tr.close_round(r, ChainKind::Algebraic, wb.shift) {
            return Err(IopError::TranscriptRefused);
        }
        tr.draw_e(r)
    } else {
        zero_e()
    };
    if !tr.close_round(r, ChainKind::Algebraic, wb.alpha) {
        return Err(IopError::TranscriptRefused);
    }
    let alpha = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let pad_factor = match compute_forest_pad_factor(&h, calls, pub_counts, theta, alpha) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    let mut rows: Vec<AffForm> = Vec::new();
    let (s_z, rho_t, c_t) =
        try_res!(verify_forest_tie(bank, tr, r, slot, pad_factor, wb, &mut rows));
    let (zx, zy, c_end) =
        try_res!(verify_forest_key_tree(bank, tr, r, slot, &h, s_z, wb, &mut rows));
    let (leaves_psc, zb0, zb1, s_bit) =
        try_res!(verify_forest_table_side(bank, tr, r, slot, &h, rho_t, c_t, wb, &mut rows));
    let used_slots = match (*slot).checked_sub(slot0) {
        Some(v) => v as u64,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    if used_slots != expected_slots || rows.len() != forest_lins(&h) {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let (e_weights, t_t, leaves_a) =
        match compute_forest_table_evals(&h, calls, theta, alpha, &zy, &zb0) {
            Ok(v) => v,
            Err(e) => {
                tr.refuse(r);
                return Err(e);
            }
        };
    Ok(ForestTranscriptOut {
        shape: h,
        theta,
        alpha,
        pad_factor,
        rows,
        leaves_psc,
        leaves_a,
        s_bit,
        zx,
        zy,
        e_weights,
        c_end,
        zb0,
        zb1,
        t_t,
    })
}

/// Build the key-side join linear claim `forestJoin` (matches `vf_lookup_argument.h::forestJoin`).
pub fn forest_join_claim(
    out: &ForestTranscriptOut,
    calls: &[LookupCallSpec],
    kf: &[AffForm],
) -> Result<AffForm, IopError> {
    let h = &out.shape;
    if calls.len() == 0
        || calls.len() != h.nc
        || kf.len() != h.nc
        || out.e_weights.len() != h.nc
    {
        return Err(IopError::InvalidShape);
    }
    let mut f = AffForm::zero();
    let mut c: usize = 0;
    while c < h.nc {
        let lhs = AffForm::constant(sub_e(out.alpha, scale_e(c as u64, out.theta))).sub_form(&kf[c]);
        f.add_scaled(&lhs, out.e_weights[c]);
        c += 1;
    }
    let ey = match eq_table_msb(&out.zy) {
        Some(v) => v,
        None => return Err(IopError::InvalidShape),
    };
    let pk0 = match pad_key_e(calls, out.theta, 0) {
        Some(v) => v,
        None => return Err(IopError::ForestBadCallShape),
    };
    let pad_diff = sub_e(out.alpha, pk0);
    let mut y = h.nt;
    while y < ey.len() {
        f.c = add_e(f.c, mul_e(ey[y], pad_diff));
        y += 1;
    }
    Ok(f.sub_form(&out.c_end))
}

// ---- Generic LkpPublic bounds check (blocks/iop/lkp.h) ----

/// Public parameter summary for `blocks/iop/lkp.h` (key-file `WF` range lookups).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct LkpPublicBounds {
    pub part_bits: Vec<u32>,
    pub d: u32,
    pub mu: u32,
    pub live: u32,
}

impl LkpPublicBounds {
    pub fn planes(&self) -> Option<u32> {
        if self.mu >= 31 {
            return None;
        }
        let max_p = 1u32 << self.mu;
        if self.live == 0 {
            Some(max_p)
        } else if self.live <= max_p {
            Some(self.live)
        } else {
            None
        }
    }

    /// Check the `lkp.h` non-wrap bounds: `sum 2^{v_i} < 2^planes` and `2^d * (2^planes - 1) < P_W`.
    pub fn validate(&self) -> Result<u64, IopError> {
        if self.part_bits.len() == 0 || self.part_bits.len() > 64 {
            return Err(IopError::ForestCallsInvalid);
        }
        let planes = match self.planes() {
            Some(p) => p,
            None => return Err(IopError::ForestBadPlanes),
        };
        if planes == 0 || planes >= 64 || self.d >= 64 {
            return Err(IopError::ForestBadPlanes);
        }
        let mut all_keys: u64 = 0;
        let mut i: usize = 0;
        let mut ok_k = true;
        while i < self.part_bits.len() && ok_k {
            let v_i = self.part_bits[i];
            if v_i >= 63 {
                ok_k = false;
            } else {
                match all_keys.checked_add(1u64 << v_i) {
                    Some(next) => all_keys = next,
                    None => ok_k = false,
                }
            }
            i += 1;
        }
        if !ok_k {
            return Err(IopError::ForestKeysExceeded);
        }
        let plane_cap: u128 = 1u128 << planes;
        if (all_keys as u128) >= plane_cap {
            return Err(IopError::ForestKeysExceeded);
        }
        if self.d + planes >= 64 {
            return Err(IopError::ForestNoWrapViolated);
        }
        let max_sum: u128 = (1u128 << self.d) * (plane_cap - 1u128);
        if max_sum >= (P_W as u128) {
            return Err(IopError::ForestNoWrapViolated);
        }
        Ok(all_keys)
    }
}
