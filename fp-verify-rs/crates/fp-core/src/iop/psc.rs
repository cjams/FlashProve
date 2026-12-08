//! Masked sumcheck (`PSC`), `MaskSlot`/`MaskLedger`, `LINE` halving, `AffForm` linear claim
//! accumulator, and layered binary product-tree verifier.
//!
//! Bit-for-bit aligned with:
//! - `FlashProve/blocks/iop/{mask.h, summand.h, psc.h, line.h}`
//! - `FlashProve/verifier/src/{vf_sumcheck_psc.h, vf_subproof_engine.h}`

use alloc::vec::Vec;
use crate::chain::{ChainKind, VerifierTranscript};
use crate::field::{add_e, mul_e, neg_e, one_e, sub_e, zero_e, GoldilocksE};
use crate::iop::sumcheck::{
    hp_entries, hp_form, poly_at, round_values, RoundForm, Weight, MAX_SUMCHECK_VARS,
};
use crate::iop::IopError;
use crate::reader::SliceReader;

pub const MAX_PSC_SHOWN: usize = 64;
pub const MAX_PRODUCT_LEVELS: usize = 32;

// ---- MaskSlot, MaskTerm, MaskLedger (blocks/iop/mask.h) ----

/// Identifies a single committed mask entry `(oracle, index)` (matches `blk::MaskSlot`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct MaskSlot {
    pub oracle: u32,
    pub index: u32,
}

/// Linear term `coeff * mask[slot]` (matches `blk::MaskTerm<E>`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct MaskTerm {
    pub slot: MaskSlot,
    pub coeff: GoldilocksE,
}

/// Deterministic sequential allocator for unused mask entries of an oracle message
/// (matches `blk::MaskLedger`).
#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct MaskLedger {
    pub oracle: u32,
    pub next: u32,
    pub left: u32,
    pub rows: u32,
    pub log_rows: u32,
    pub closed: bool,
}

impl MaskLedger {
    pub fn new(oracle: u32, first: u32, count: u32, rows: u32, log_rows: u32) -> Option<Self> {
        if rows == 0 || log_rows >= 32 || rows > (1u32 << log_rows) {
            return None;
        }
        Some(MaskLedger {
            oracle,
            next: first,
            left: count,
            rows,
            log_rows,
            closed: false,
        })
    }

    pub fn remaining(&self) -> u32 {
        if self.closed {
            0
        } else {
            self.left
        }
    }

    pub fn close(&mut self) {
        self.closed = true;
    }

    pub fn take_one(&mut self) -> Option<MaskSlot> {
        if self.closed || self.left == 0 {
            return None;
        }
        let mask = (1u32 << self.log_rows) - 1;
        let mut steps: u32 = 0;
        let max_steps = 1u32 << self.log_rows;
        let mut step_ok = true;
        while (self.next & mask) >= self.rows && steps < max_steps && step_ok {
            match self.next.checked_add(1) {
                Some(v) => self.next = v,
                None => step_ok = false,
            }
            steps += 1;
        }
        if !step_ok || (self.next & mask) >= self.rows {
            return None;
        }
        let idx = self.next;
        if self.left > 1 {
            self.next = try_opt!(self.next.checked_add(1));
        }
        self.left -= 1;
        Some(MaskSlot {
            oracle: self.oracle,
            index: idx,
        })
    }

    pub fn take_n(&mut self, n: usize) -> Option<Vec<MaskSlot>> {
        if self.closed || (n as u64) > (self.left as u64) {
            return None;
        }
        let mut out: Vec<MaskSlot> = Vec::new();
        let mut i: usize = 0;
        let mut valid = true;
        while i < n && valid {
            match self.take_one() {
                Some(s) => out.push(s),
                None => valid = false,
            }
            i += 1;
        }
        if valid {
            Some(out)
        } else {
            None
        }
    }
}

// ---- PointClaim & SumClaim (blocks/iop/summand.h) ----

/// Masked multilinear evaluation claim `V(point) + <masks> = value` (matches `blk::PointClaim<E>`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PointClaim {
    pub point: Vec<GoldilocksE>,
    pub masks: Vec<MaskTerm>,
    pub value: GoldilocksE,
}

/// Masked sumcheck claim `(phi_1 x .. x phi_k)(S(X, F(X))) + <masks> = target` (matches `blk::SumClaim<E>`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SumClaim {
    pub vars: Vec<Weight>,
    pub masks: Vec<MaskTerm>,
    pub target: GoldilocksE,
}

impl SumClaim {
    /// Build a `SumClaim` from a `PointClaim` with per-variable degree bounds `d`
    /// (matches `blk::SumClaim::at_point`).
    pub fn at_point(c: PointClaim, d: &[usize]) -> Option<Self> {
        if d.len() != c.point.len() || d.len() > MAX_SUMCHECK_VARS {
            return None;
        }
        let mut vars: Vec<Weight> = Vec::new();
        let mut j: usize = 0;
        let mut valid = true;
        while j < d.len() && valid {
            match Weight::equality(c.point[j], d[j]) {
                Some(w) => vars.push(w),
                None => valid = false,
            }
            j += 1;
        }
        if !valid {
            return None;
        }
        Some(SumClaim {
            vars,
            masks: c.masks,
            target: c.value,
        })
    }
}

// ---- PSC Verifier (blocks/iop/psc.h) ----

/// Verifier output of a single PSC run (matches `blk::PscOutput<E>`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PscVerifyOutput {
    pub point: Vec<GoldilocksE>,
    pub all_challenges: Vec<GoldilocksE>,
    pub eps: GoldilocksE,
    pub running: GoldilocksE,
    pub hp_weights: Vec<GoldilocksE>,
    pub psi_prod: GoldilocksE,
    pub end_values: Vec<GoldilocksE>,
    pub row_masks: Vec<MaskTerm>,
    pub ends: Vec<PointClaim>,
}

/// Number of fresh mask entries required by PSC: `hp_entries(vars) + shown` (matches `blk::psc_masks`).
pub fn psc_mask_count(claim_vars: &[Weight], shown: usize, degree_y: usize) -> Option<usize> {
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
        let wy = try_opt!(Weight::at_zero(degree_y.saturating_add(1)));
        vars.push(wy);
    }
    let hp_n = try_opt!(hp_entries(&vars));
    hp_n.checked_add(shown)
}

fn psc_build_vars(claim_vars: &[Weight], shown: usize, degree_y: usize) -> Option<Vec<Weight>> {
    if (shown == 0) != (degree_y == 0) {
        return None;
    }
    if shown == 0 && claim_vars.len() == 0 {
        return None;
    }
    if shown > MAX_PSC_SHOWN || claim_vars.len() > MAX_SUMCHECK_VARS {
        return None;
    }
    let mut vars: Vec<Weight> = Vec::new();
    let mut i: usize = 0;
    while i < claim_vars.len() {
        vars.push(claim_vars[i].clone());
        i += 1;
    }
    if shown > 0 {
        let wy = try_opt!(Weight::at_zero(degree_y.saturating_add(1)));
        vars.push(wy);
    }
    Some(vars)
}

fn read_psc_coeff_or_zero(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    is_fixed: bool,
) -> Option<GoldilocksE> {
    if is_fixed {
        Some(zero_e())
    } else {
        tr.recv_e(r)
    }
}

fn psc_verify_one_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    w: &Weight,
    running: GoldilocksE,
    is_y_round: bool,
    work_bits: u32,
) -> Result<(GoldilocksE, GoldilocksE), IopError> {
    let mut q: Vec<GoldilocksE> = Vec::new();
    let mut t: usize = 0;
    let mut read_ok = true;
    while t < w.d && read_ok {
        match read_psc_coeff_or_zero(tr, r, t == w.fixed) {
            Some(c) => q.push(c),
            None => read_ok = false,
        }
        t += 1;
    }
    if !read_ok {
        return Err(IopError::TranscriptRefused);
    }
    if !w.complete(&mut q, running) {
        tr.refuse(r);
        return Err(IopError::InvalidWeight);
    }
    if !tr.close_round(r, ChainKind::Algebraic, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let chal = if is_y_round {
        tr.draw_e_nonzero(r)
    } else {
        tr.draw_e(r)
    };
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let next_running = poly_at(&q, chal);
    Ok((chal, next_running))
}

/// Full verifier for `blk::psc_verify` (blocks/iop/psc.h):
/// 1. Receives hiding sum `mu`, closes `Epsilon` round -> `eps`
/// 2. Runs `vars` rounds (`X_0 .. X_{k-1}`, and `Y` if `shown > 0`) solving `q[fixed]` from `running`
/// 3. Reads `shown` masked end values and closes `Empty` round (if `shown > 0`)
/// 4. Computes `hp_form`, `psi_prod = eps * prod_t psi_t(challenge_t)`, `row_masks`, and `PointClaim`s.
pub fn psc_verify(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    claim: &SumClaim,
    shown: usize,
    degree_y: usize,
    fresh: &[MaskSlot],
    work_eps: u32,
    work_round: u32,
    work_y: u32,
) -> Result<PscVerifyOutput, IopError> {
    let vars = match psc_build_vars(&claim.vars, shown, degree_y) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let hp_n = match hp_entries(&vars) {
        Some(n) => n,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    if fresh.len() != hp_n.saturating_add(shown) {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let k = claim.vars.len();
    let mu = match tr.recv_e(r) {
        Some(v) => v,
        None => return Err(IopError::TranscriptRefused),
    };
    if !tr.close_round(r, ChainKind::Epsilon, work_eps) {
        return Err(IopError::TranscriptRefused);
    }
    let eps = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let mut running = add_e(mu, mul_e(eps, claim.target));
    let mut challenges: Vec<GoldilocksE> = Vec::new();
    let mut j: usize = 0;
    let mut err: Option<IopError> = None;
    while j < vars.len() && err.is_none() {
        let is_y = j >= k;
        let wb = if is_y { work_y } else { work_round };
        match psc_verify_one_round(tr, r, &vars[j], running, is_y, wb) {
            Ok((chal, next_run)) => {
                challenges.push(chal);
                running = next_run;
            }
            Err(e) => err = Some(e),
        }
        j += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let mut end_values: Vec<GoldilocksE> = Vec::new();
    let mut ev: usize = 0;
    let mut ev_ok = true;
    while ev < shown && ev_ok {
        match tr.recv_e(r) {
            Some(v) => end_values.push(v),
            None => ev_ok = false,
        }
        ev += 1;
    }
    if !ev_ok {
        return Err(IopError::TranscriptRefused);
    }
    if shown > 0 {
        if !tr.close_round(r, ChainKind::Empty, 0) {
            return Err(IopError::TranscriptRefused);
        }
    }
    let hp_weights = match hp_form(&vars, &challenges) {
        Some(f) => f,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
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
        let mut s_idx: usize = 0;
        while s_idx < shown {
            let mut em: Vec<MaskTerm> = Vec::new();
            em.push(MaskTerm {
                slot: fresh[hp_n + s_idx],
                coeff: beta,
            });
            ends.push(PointClaim {
                point: point.clone(),
                masks: em,
                value: end_values[s_idx],
            });
            s_idx += 1;
        }
    }
    Ok(PscVerifyOutput {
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

// ---- LINE (blocks/iop/line.h) ----

/// Combine two `PointClaim`s on the two halves of a multilinear map at the same point
/// via a single challenge `rho` drawn from `tr` (matches `blk::line`).
pub fn line_combine(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    half0: &PointClaim,
    half1: &PointClaim,
    work_bits: u32,
) -> Result<PointClaim, IopError> {
    if !(half0.point == half1.point) {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    if !tr.close_round(r, ChainKind::Algebraic, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let rho = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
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
    Ok(PointClaim {
        point,
        masks,
        value,
    })
}

// ---- Sub-proof Affine Forms & Slot-based PSC (vf_subproof_engine.h & vf_sumcheck_psc.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct AffEnt {
    pub tree: u32,
    pub row: u32,
    pub idx: u64,
    pub coef: GoldilocksE,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct AffSlotTerm {
    pub slot: u32,
    pub coef: GoldilocksE,
}

/// Linear claim form `sum(e) + sum(s) + c = 0` (matches `Aff` in `vf_subproof_engine.h`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct AffForm {
    pub e: Vec<AffEnt>,
    pub s: Vec<AffSlotTerm>,
    pub c: GoldilocksE,
}

impl AffForm {
    pub fn zero() -> Self {
        AffForm {
            e: Vec::new(),
            s: Vec::new(),
            c: zero_e(),
        }
    }

    pub fn constant(v: GoldilocksE) -> Self {
        AffForm {
            e: Vec::new(),
            s: Vec::new(),
            c: v,
        }
    }

    pub fn slot(slot: u32) -> Self {
        let mut s: Vec<AffSlotTerm> = Vec::new();
        s.push(AffSlotTerm {
            slot,
            coef: one_e(),
        });
        AffForm {
            e: Vec::new(),
            s,
            c: zero_e(),
        }
    }

    pub fn ent(tree: u32, row: u32, idx: u64) -> Self {
        let mut e: Vec<AffEnt> = Vec::new();
        e.push(AffEnt {
            tree,
            row,
            idx,
            coef: one_e(),
        });
        AffForm {
            e,
            s: Vec::new(),
            c: zero_e(),
        }
    }

    /// `self += k * other` (matches `affAdd`).
    pub fn add_scaled(&mut self, other: &AffForm, k: GoldilocksE) {
        let mut i: usize = 0;
        while i < other.e.len() {
            let x = other.e[i];
            self.e.push(AffEnt {
                tree: x.tree,
                row: x.row,
                idx: x.idx,
                coef: mul_e(x.coef, k),
            });
            i += 1;
        }
        let mut j: usize = 0;
        while j < other.s.len() {
            let x = other.s[j];
            self.s.push(AffSlotTerm {
                slot: x.slot,
                coef: mul_e(x.coef, k),
            });
            j += 1;
        }
        self.c = add_e(self.c, mul_e(other.c, k));
    }

    pub fn sub_form(&self, other: &AffForm) -> Self {
        let mut out = self.clone();
        out.add_scaled(other, neg_e(one_e()));
        out
    }

    pub fn scale(&self, k: GoldilocksE) -> Self {
        let mut out = AffForm::zero();
        out.add_scaled(self, k);
        out
    }
}

/// Slot-indexed hidden-value ledger mirroring `HFork` slot tracking (`vf_subproof_engine.h`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SlotBank {
    pub vp: Vec<GoldilocksE>,
    pub mf: Vec<GoldilocksE>,
    pub got: Vec<u8>,
}

impl SlotBank {
    pub fn new(ns: usize) -> Option<Self> {
        if ns > 1_048_576 {
            return None;
        }
        let mut vp: Vec<GoldilocksE> = Vec::new();
        let mut mf: Vec<GoldilocksE> = Vec::new();
        let mut got: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < ns {
            vp.push(zero_e());
            mf.push(zero_e());
            got.push(0);
            i += 1;
        }
        Some(SlotBank { vp, mf, got })
    }

    pub fn hide(&mut self, j: u32, shown_scalar: GoldilocksE, factor: GoldilocksE) -> bool {
        let idx = j as usize;
        if idx >= self.got.len() || self.got[idx] != 0 {
            return false;
        }
        self.got[idx] = 1;
        self.vp[idx] = shown_scalar;
        self.mf[idx] = factor;
        true
    }

    pub fn shown(&self, j: u32) -> Option<GoldilocksE> {
        let idx = j as usize;
        if idx >= self.got.len() || self.got[idx] == 0 {
            return None;
        }
        Some(self.vp[idx])
    }

    pub fn public_part(&self, a: &AffForm) -> Option<GoldilocksE> {
        let mut v = a.c;
        let mut i: usize = 0;
        let mut valid = true;
        while i < a.s.len() && valid {
            match self.shown(a.s[i].slot) {
                Some(sh) => {
                    v = add_e(v, mul_e(a.s[i].coef, sh));
                }
                None => valid = false,
            }
            i += 1;
        }
        if valid {
            Some(v)
        } else {
            None
        }
    }
}

/// Incremental slot-based PSC verifier state mirroring `struct Psc` in `vf_sumcheck_psc.h`.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct SlotPsc {
    pub start: AffForm,
    pub target: GoldilocksE,
    pub eps: GoldilocksE,
    pub claim: GoldilocksE,
    pub first: u32,
    pub vars: Vec<Weight>,
    pub challenges: Vec<GoldilocksE>,
    pub ended: bool,
    pub row_made: bool,
}

impl SlotPsc {
    pub fn begin(
        bank: &SlotBank,
        tr: &mut VerifierTranscript,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
        start: AffForm,
        work_eps: u32,
    ) -> Result<Self, IopError> {
        let target = match bank.public_part(&start) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        let first = *slot;
        let mu = match tr.recv_e(r) {
            Some(v) => v,
            None => return Err(IopError::TranscriptRefused),
        };
        if !tr.close_round(r, ChainKind::Epsilon, work_eps) {
            return Err(IopError::TranscriptRefused);
        }
        let eps = tr.draw_e(r);
        if !tr.is_ok_with(r) {
            return Err(IopError::TranscriptRefused);
        }
        let next_slot = match slot.checked_add(1) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        *slot = next_slot;
        Ok(SlotPsc {
            start,
            target,
            eps,
            claim: add_e(mu, mul_e(eps, target)),
            first,
            vars: Vec::new(),
            challenges: Vec::new(),
            ended: false,
            row_made: false,
        })
    }

    pub fn round_weight(
        &mut self,
        tr: &mut VerifierTranscript,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
        w: Weight,
        is_y_round: bool,
        work_bits: u32,
    ) -> Result<GoldilocksE, IopError> {
        if self.ended {
            tr.refuse(r);
            return Err(IopError::InvalidRounds);
        }
        let (chal, next_claim) =
            try_res!(psc_verify_one_round(tr, r, &w, self.claim, is_y_round, work_bits));
        self.claim = next_claim;
        let added_slots = (w.d - 1) as u32;
        let next_slot = match slot.checked_add(added_slots) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        self.vars.push(w);
        self.challenges.push(chal);
        *slot = next_slot;
        Ok(chal)
    }

    pub fn round_form(
        &mut self,
        tr: &mut VerifierTranscript,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
        form: RoundForm,
        z: GoldilocksE,
        degree: u32,
        work_bits: u32,
    ) -> Result<GoldilocksE, IopError> {
        let rv = match round_values(form, degree) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidDegree);
            }
        };
        let d = (rv as usize) + 1;
        let is_eq = match form {
            RoundForm::Eq2 | RoundForm::Eq => true,
            _ => false,
        };
        let w_opt = if is_eq {
            Weight::equality(z, d)
        } else {
            Weight::plain(d)
        };
        let w = match w_opt {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidWeight);
            }
        };
        self.round_weight(tr, r, slot, w, false, work_bits)
    }

    /// Receive the Y round + `n` masked end values into `bank` (matches `pscEnds`).
    pub fn ends(
        &mut self,
        bank: &mut SlotBank,
        tr: &mut VerifierTranscript,
        r: &mut SliceReader<'_>,
        slot: &mut u32,
        degree_in_y: u32,
        n: u32,
        work_y: u32,
    ) -> Result<u32, IopError> {
        if self.ended || degree_in_y < 1 || n < 1 || (n as usize) > MAX_PSC_SHOWN {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
        let wy = match Weight::at_zero((degree_in_y as usize) + 1) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidWeight);
            }
        };
        let beta = try_res!(self.round_weight(tr, r, slot, wy, true, work_y));
        self.ended = true;
        let first_end = *slot;
        let next_slot = match first_end.checked_add(n) {
            Some(v) => v,
            None => {
                tr.refuse(r);
                return Err(IopError::InvalidShape);
            }
        };
        let mut j: u32 = 0;
        let mut hide_ok = true;
        while j < n && hide_ok {
            match tr.recv_e(r) {
                Some(val) => {
                    if !bank.hide(first_end + j, val, beta) {
                        hide_ok = false;
                    }
                }
                None => hide_ok = false,
            }
            j += 1;
        }
        if !hide_ok {
            tr.refuse(r);
            return Err(IopError::TranscriptRefused);
        }
        if !tr.close_round(r, ChainKind::Empty, 0) {
            return Err(IopError::TranscriptRefused);
        }
        *slot = next_slot;
        Ok(first_end)
    }

    /// Build the residual linear claim form `pscRow` (matches `vf_sumcheck_psc.h::pscRow`).
    pub fn finish_row(
        &mut self,
        bank: &mut SlotBank,
        s0: GoldilocksE,
        kept: &AffForm,
    ) -> Result<AffForm, IopError> {
        if self.row_made || self.vars.len() == 0 {
            return Err(IopError::InvalidRounds);
        }
        self.row_made = true;
        let form = match hp_form(&self.vars, &self.challenges) {
            Some(f) => f,
            None => return Err(IopError::InvalidShape),
        };
        if (form.len() as u64) > (u32::MAX as u64) {
            return Err(IopError::InvalidShape);
        }
        let mut u = AffForm::constant(neg_e(sub_e(self.claim, mul_e(self.eps, s0))));
        let neg_one = neg_e(one_e());
        let mut i: usize = 0;
        let mut hide_ok = true;
        while i < form.len() && hide_ok {
            match self.first.checked_add(i as u32) {
                Some(sl) => {
                    if !bank.hide(sl, zero_e(), neg_one) {
                        hide_ok = false;
                    } else {
                        u.s.push(AffSlotTerm {
                            slot: sl,
                            coef: form[i],
                        });
                    }
                }
                None => hide_ok = false,
            }
            i += 1;
        }
        if !hide_ok {
            return Err(IopError::InvalidShape);
        }
        let mut p_fac = self.eps;
        let mut t: usize = 0;
        while t < self.vars.len() {
            p_fac = mul_e(p_fac, poly_at(&self.vars[t].psi, self.challenges[t]));
            t += 1;
        }
        let diff = AffForm::constant(self.target).sub_form(&self.start);
        u.add_scaled(&diff, p_fac);
        u.add_scaled(kept, self.eps);
        Ok(u)
    }
}

// ---- Layered Binary Product-Tree Verifier (vf_subproof_engine.h & lkp.h) ----

/// Output of one level of a binary product tree (`sum_x eq(rho, x) vL(x) vR(x) = C`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ProductLevelOut {
    pub r: Vec<GoldilocksE>,
    pub s_left: u32,
    pub s_right: u32,
    pub tau: GoldilocksE,
    pub row: AffForm,
}

/// Default variable order `[mu - 1, mu - 2, ..., 0]` (matches `orderDefault`).
pub fn order_default(mu: usize) -> Vec<usize> {
    let mut o: Vec<usize> = Vec::new();
    let mut v = mu;
    while v > 0 {
        v -= 1;
        o.push(v);
    }
    o
}

fn check_order_permutation(order: &[usize], mu: usize) -> bool {
    if order.len() != mu || mu > MAX_PRODUCT_LEVELS {
        return false;
    }
    let mut seen: u64 = 0;
    let mut j: usize = 0;
    let mut valid = true;
    while j < mu && valid {
        let v = order[j];
        if v >= mu {
            valid = false;
        } else {
            let bit = 1u64 << (v as u32);
            if (seen & bit) != 0 {
                valid = false;
            } else {
                seen |= bit;
            }
        }
        j += 1;
    }
    valid
}

/// Verify one level of a layered binary product tree (matches `readProductLevelRounds` in `vf_subproof_engine.h`).
pub fn verify_product_level(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    mu: usize,
    rho: &[GoldilocksE],
    claim: &AffForm,
    order: &[usize],
    work_eps: u32,
    work_round: u32,
    work_y: u32,
    work_line: u32,
) -> Result<ProductLevelOut, IopError> {
    if rho.len() != mu || !check_order_permutation(order, mu) {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let mut r_out: Vec<GoldilocksE> = Vec::new();
    let mut init_i: usize = 0;
    while init_i < mu {
        r_out.push(zero_e());
        init_i += 1;
    }
    let mut p = try_res!(SlotPsc::begin(bank, tr, r, slot, claim.clone(), work_eps));
    let mut j: usize = 0;
    let mut err: Option<IopError> = None;
    while j < mu && err.is_none() {
        let v = order[j];
        let idx = mu - 1 - v;
        match p.round_form(tr, r, slot, RoundForm::Eq2, rho[idx], 0, work_round) {
            Ok(chal) => {
                r_out[idx] = chal;
            }
            Err(e) => err = Some(e),
        }
        j += 1;
    }
    if let Some(e) = err {
        tr.refuse(r);
        return Err(e);
    }
    let s_left = try_res!(p.ends(bank, tr, r, slot, 2, 2, work_y));
    let s_right = match s_left.checked_add(1) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    if !tr.close_round(r, ChainKind::Algebraic, work_line) {
        return Err(IopError::TranscriptRefused);
    }
    let tau = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let v_l = match bank.shown(s_left) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let v_r = match bank.shown(s_right) {
        Some(v) => v,
        None => {
            tr.refuse(r);
            return Err(IopError::InvalidShape);
        }
    };
    let row = match p.finish_row(bank, mul_e(v_l, v_r), &AffForm::zero()) {
        Ok(v) => v,
        Err(e) => {
            tr.refuse(r);
            return Err(e);
        }
    };
    Ok(ProductLevelOut {
        r: r_out,
        s_left,
        s_right,
        tau,
        row,
    })
}

/// Hand down a verified product level to the next layer:
/// `next_rho = [tau, r[0], ..., r[mu-1]]`, `next_claim = (1 - tau) * slot(s_left) + tau * slot(s_right)`
/// (matches `handDown` in `vf_subproof_engine.h`).
pub fn hand_down_product_level(o: &ProductLevelOut) -> (Vec<GoldilocksE>, AffForm) {
    let mut next_rho: Vec<GoldilocksE> = Vec::new();
    next_rho.push(o.tau);
    let mut i: usize = 0;
    while i < o.r.len() {
        next_rho.push(o.r[i]);
        i += 1;
    }
    let mut next_claim = AffForm::zero();
    next_claim.add_scaled(&AffForm::slot(o.s_left), sub_e(one_e(), o.tau));
    next_claim.add_scaled(&AffForm::slot(o.s_right), o.tau);
    (next_rho, next_claim)
}

/// Result of verifying a full `depth`-level binary product tree.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct ProductTreeOut {
    pub leaf_point: Vec<GoldilocksE>,
    pub leaf_claim: AffForm,
    pub rows: Vec<AffForm>,
}

/// Verify a `depth`-level binary product tree starting from `(init_rho, init_claim)` using
/// `order_default` at every level (matches the table-side / key-side tree loops in `vf_lookup_argument.h`).
pub fn verify_product_tree(
    bank: &mut SlotBank,
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    slot: &mut u32,
    depth: usize,
    init_rho: Vec<GoldilocksE>,
    init_claim: AffForm,
    work_eps: u32,
    work_round: u32,
    work_y: u32,
    work_line: u32,
) -> Result<ProductTreeOut, IopError> {
    if depth > MAX_PRODUCT_LEVELS || init_rho.len() + depth > MAX_PRODUCT_LEVELS {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    let mut rho = init_rho;
    let mut claim = init_claim;
    let mut rows: Vec<AffForm> = Vec::new();
    let mut level: usize = 0;
    let mut err: Option<IopError> = None;
    while level < depth && err.is_none() {
        let mu = rho.len();
        let ord = order_default(mu);
        match verify_product_level(
            bank, tr, r, slot, mu, &rho, &claim, &ord, work_eps, work_round, work_y, work_line,
        ) {
            Ok(out) => {
                let (next_rho, next_claim) = hand_down_product_level(&out);
                rows.push(out.row);
                rho = next_rho;
                claim = next_claim;
            }
            Err(e) => err = Some(e),
        }
        level += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(ProductTreeOut {
            leaf_point: rho,
            leaf_claim: claim,
            rows,
        }),
    }
}
