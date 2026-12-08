//! Univariate polynomials, `Weight` linear functionals, universal hiding polynomial (`hp_*`),
//! `RoundForm` descriptors, and plain / batched degree-`d` sumcheck verifiers.
//!
//! Bit-for-bit aligned with `FlashProve/blocks/iop/hp.h` and `FlashProve/verifier/src/vf_sumcheck_receive.h`.

use alloc::vec::Vec;
use crate::chain::{ChainKind, VerifierTranscript};
use crate::field::{add_e, inv_e, mul_e, one_e, poly_eval, sub_e, zero_e, GoldilocksE};
use crate::iop::IopError;
use crate::reader::SliceReader;

/// Hard caps to protect against untrusted allocation DoS (Rule 7).
pub const MAX_SUMCHECK_VARS: usize = 64;
pub const MAX_SUMCHECK_COEFFS: usize = 65;
pub const MAX_WEIGHT_DOMAIN: usize = 65;
pub const MAX_BATCHED_CLAIMS: usize = 4096;

/// Evaluate univariate polynomial `g[0] + g[1]*x + ... + g[d-1]*x^(d-1)` at `x`
/// (matches `blk::poly_at`).
#[inline(always)]
pub fn poly_at(g: &[GoldilocksE], x: GoldilocksE) -> GoldilocksE {
    poly_eval(g, x)
}

/// Embed small unsigned integer `n` into `GoldilocksE` (matches `blk::small_int<E>`).
#[inline(always)]
pub fn small_int_e(n: u32) -> GoldilocksE {
    GoldilocksE([n as u64, 0, 0])
}

/// Interpolate the unique polynomial of degree `< values.len()` taking `values[i]` at `i = 0, 1, ...`
/// via Newton divided differences (matches `blk::poly_from_values_at_0_1_2`).
pub fn poly_from_values_at_0_1_2(values: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    let n = values.len();
    if n == 0 || n > MAX_SUMCHECK_COEFFS {
        return None;
    }
    let mut dd: Vec<GoldilocksE> = Vec::new();
    let mut k: usize = 0;
    while k < n {
        dd.push(values[k]);
        k += 1;
    }
    let mut s: usize = 1;
    while s < n {
        let step = inv_e(small_int_e(s as u32));
        let mut i = n;
        while i > s {
            i -= 1;
            dd[i] = mul_e(sub_e(dd[i], dd[i - 1]), step);
        }
        s += 1;
    }
    let mut g: Vec<GoldilocksE> = Vec::new();
    let mut z: usize = 0;
    while z < n {
        g.push(zero_e());
        z += 1;
    }
    let mut i = n;
    while i > 0 {
        i -= 1;
        let node = small_int_e(i as u32);
        let mut t = n;
        while t > 1 {
            t -= 1;
            g[t] = sub_e(g[t - 1], mul_e(node, g[t]));
        }
        g[0] = sub_e(dd[i], mul_e(node, g[0]));
    }
    Some(g)
}

// ---- Weight linear functional (blocks/iop/hp.h) ----

/// Linear functional `phi` summing one sumcheck variable over polynomials of `< d` degree
/// (`d >= 2` coefficients), plus `psi` with `phi(psi) = 1` (matches `blk::Weight<E>`).
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct Weight {
    pub d: usize,
    pub moment: Vec<GoldilocksE>,
    pub psi: Vec<GoldilocksE>,
    pub fixed: usize,
    pub fixed_inv: GoldilocksE,
}

impl Weight {
    /// Evaluate `phi(g) = sum_t moment[t] * g[t]`.
    pub fn apply(&self, g: &[GoldilocksE]) -> Option<GoldilocksE> {
        if g.len() > self.d || self.moment.len() != self.d {
            return None;
        }
        let mut r = zero_e();
        let mut t: usize = 0;
        while t < g.len() {
            r = add_e(r, mul_e(self.moment[t], g[t]));
            t += 1;
        }
        Some(r)
    }

    /// `phi(1) = moment[0]`.
    #[inline(always)]
    pub fn of_one(&self) -> GoldilocksE {
        if self.moment.len() > 0 {
            self.moment[0]
        } else {
            zero_e()
        }
    }

    /// Solve `phi(g) = claim` for `g[self.fixed]` in place (matches `Weight::complete`).
    pub fn complete(&self, g: &mut [GoldilocksE], claim: GoldilocksE) -> bool {
        if g.len() != self.d || self.moment.len() != self.d || self.fixed >= self.d {
            return false;
        }
        let mut rest = zero_e();
        let mut t: usize = 0;
        while t < self.d {
            if t != self.fixed {
                rest = add_e(rest, mul_e(self.moment[t], g[t]));
            }
            t += 1;
        }
        g[self.fixed] = mul_e(sub_e(claim, rest), self.fixed_inv);
        true
    }

    fn finalize_checked(
        d: usize,
        moment: Vec<GoldilocksE>,
        psi: Vec<GoldilocksE>,
        fixed: usize,
    ) -> Option<Self> {
        if d < 2 || d > MAX_SUMCHECK_COEFFS || moment.len() != d || fixed >= d || psi.len() > d {
            return None;
        }
        if moment[fixed].is_zero() {
            return None;
        }
        let fixed_inv = inv_e(moment[fixed]);
        let w = Weight {
            d,
            moment,
            psi,
            fixed,
            fixed_inv,
        };
        let phi_psi = try_opt!(w.apply(&w.psi));
        if !(phi_psi == one_e()) {
            return None;
        }
        Some(w)
    }

    /// `phi(g) = g(0) + g(1)`, `psi = X`, `fixed = 1` (matches `Weight::plain`).
    pub fn plain(d: usize) -> Option<Self> {
        if d < 2 || d > MAX_SUMCHECK_COEFFS {
            return None;
        }
        let mut moment: Vec<GoldilocksE> = Vec::new();
        moment.push(add_e(one_e(), one_e()));
        let mut t: usize = 1;
        while t < d {
            moment.push(one_e());
            t += 1;
        }
        let mut psi: Vec<GoldilocksE> = Vec::new();
        psi.push(zero_e());
        psi.push(one_e());
        Self::finalize_checked(d, moment, psi, 1)
    }

    /// `phi(g) = (1 - z) g(0) + z g(1)`, `psi = 1`, `fixed = 0` (matches `Weight::equality`).
    pub fn equality(z: GoldilocksE, d: usize) -> Option<Self> {
        if d < 2 || d > MAX_SUMCHECK_COEFFS {
            return None;
        }
        let mut moment: Vec<GoldilocksE> = Vec::new();
        moment.push(one_e());
        let mut t: usize = 1;
        while t < d {
            moment.push(z);
            t += 1;
        }
        let mut psi: Vec<GoldilocksE> = Vec::new();
        psi.push(one_e());
        Self::finalize_checked(d, moment, psi, 0)
    }

    /// `phi(g) = g(0)`, `psi = 1`, `fixed = 0` (matches `Weight::at_zero`).
    pub fn at_zero(d: usize) -> Option<Self> {
        Self::equality(zero_e(), d)
    }

    /// `phi(g) = sum_i c[i] * g(points[i])`, `psi = 1 / sum_i c[i]` (matches `Weight::combination`).
    pub fn combination(points: &[GoldilocksE], c: &[GoldilocksE], d: usize) -> Option<Self> {
        if d < 2
            || d > MAX_SUMCHECK_COEFFS
            || points.len() == 0
            || points.len() != c.len()
            || points.len() > MAX_WEIGHT_DOMAIN
        {
            return None;
        }
        let mut moment: Vec<GoldilocksE> = Vec::new();
        let mut init_t: usize = 0;
        while init_t < d {
            moment.push(zero_e());
            init_t += 1;
        }
        let mut i: usize = 0;
        while i < points.len() {
            let mut power = c[i];
            let mut t: usize = 0;
            while t < d {
                moment[t] = add_e(moment[t], power);
                power = mul_e(power, points[i]);
                t += 1;
            }
            i += 1;
        }
        if moment[0].is_zero() {
            return None;
        }
        let mut psi: Vec<GoldilocksE> = Vec::new();
        psi.push(inv_e(moment[0]));
        Self::finalize_checked(d, moment, psi, 0)
    }

    /// `phi(g) = sum_{x in points} g(x)` (matches `Weight::domain`).
    pub fn domain(points: &[GoldilocksE], d: usize) -> Option<Self> {
        if points.len() == 0 || points.len() > MAX_WEIGHT_DOMAIN {
            return None;
        }
        let mut ones: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        while i < points.len() {
            ones.push(one_e());
            i += 1;
        }
        Self::combination(points, &ones, d)
    }

    /// `phi(g) = sum_x Lag_x(z) g(x)` over distinct `points` (matches `Weight::lagrange`).
    pub fn lagrange(points: &[GoldilocksE], z: GoldilocksE, d: usize) -> Option<Self> {
        let m = points.len();
        if m == 0 || m > MAX_WEIGHT_DOMAIN {
            return None;
        }
        let mut c: Vec<GoldilocksE> = Vec::new();
        let mut i: usize = 0;
        let mut distinct = true;
        while i < m && distinct {
            let mut ci = one_e();
            let mut j: usize = 0;
            while j < m && distinct {
                if j != i {
                    let denom = sub_e(points[i], points[j]);
                    if denom.is_zero() {
                        distinct = false;
                    } else {
                        ci = mul_e(mul_e(ci, sub_e(z, points[j])), inv_e(denom));
                    }
                }
                j += 1;
            }
            c.push(ci);
            i += 1;
        }
        if !distinct {
            return None;
        }
        Self::combination(points, &c, d)
    }
}

// ---- Universal hiding polynomial indexing & verifier form (blocks/iop/hp.h) ----

/// Number of random coefficients of `U`: `1 + sum_j (d_j - 1)` (matches `blk::hp_entries`).
pub fn hp_entries(vars: &[Weight]) -> Option<usize> {
    let mut n: usize = 1;
    let mut i: usize = 0;
    let mut valid = true;
    while i < vars.len() && valid {
        if vars[i].d < 2 {
            valid = false;
        } else {
            match n.checked_add(vars[i].d - 1) {
                Some(next) => n = next,
                None => valid = false,
            }
        }
        i += 1;
    }
    if valid {
        Some(n)
    } else {
        None
    }
}

/// Index of coefficient `w_{l, t}` in the hiding polynomial vector (matches `blk::hp_place`).
pub fn hp_place(vars: &[Weight], l: usize, t: usize) -> Option<usize> {
    if l >= vars.len() {
        return None;
    }
    let last = l + 1 == vars.len();
    if t >= vars[l].d || (!last && t < 1) {
        return None;
    }
    let mut at: usize = 0;
    let mut j: usize = 0;
    let mut valid = true;
    while j < l && valid {
        if vars[j].d < 2 {
            valid = false;
        } else {
            match at.checked_add(vars[j].d - 1) {
                Some(v) => at = v,
                None => valid = false,
            }
        }
        j += 1;
    }
    if !valid {
        return None;
    }
    if last {
        at.checked_add(t)
    } else {
        at.checked_add(t - 1)
    }
}

/// Verifier linear form `hp_form(vars, gamma)` such that `U(gamma) = <hp_form, w>`
/// (matches `blk::hp_form`).
pub fn hp_form(vars: &[Weight], gamma: &[GoldilocksE]) -> Option<Vec<GoldilocksE>> {
    if vars.len() == 0 || gamma.len() != vars.len() {
        return None;
    }
    let total = try_opt!(hp_entries(vars));
    let mut out: Vec<GoldilocksE> = Vec::new();
    let mut z: usize = 0;
    while z < total {
        out.push(zero_e());
        z += 1;
    }
    let mut tail = one_e();
    let mut l = vars.len();
    let mut valid = true;
    while l > 0 && valid {
        l -= 1;
        let last = l + 1 == vars.len();
        let mut power = if last { tail } else { mul_e(tail, gamma[l]) };
        let mut t: usize = if last { 0 } else { 1 };
        while t < vars[l].d && valid {
            match hp_place(vars, l, t) {
                Some(idx) => {
                    out[idx] = power;
                }
                None => {
                    valid = false;
                }
            }
            power = mul_e(power, gamma[l]);
            t += 1;
        }
        tail = mul_e(tail, poly_at(&vars[l].psi, gamma[l]));
    }
    if valid {
        Some(out)
    } else {
        None
    }
}

// ---- RoundForm descriptors (verifier/src/vf_sumcheck_receive.h) ----

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub enum RoundForm {
    Eq2,
    Sum2,
    Sum3,
    Nodes,
    Eq,
}

/// Number of field elements sent per round for `form` (`d - 1`, matches `roundValues`).
pub fn round_values(form: RoundForm, degree: u32) -> Option<u32> {
    match form {
        RoundForm::Eq2 | RoundForm::Sum2 => Some(2),
        RoundForm::Sum3 => Some(3),
        RoundForm::Nodes | RoundForm::Eq => {
            if degree >= 1 && degree <= 64 {
                Some(degree)
            } else {
                None
            }
        }
    }
}

/// Total mask/message slots for a PSC sumcheck (matches `sumcheckSlots`).
pub fn sumcheck_slots(
    form: RoundForm,
    rounds: u32,
    ends: u64,
    degree_in_y: u32,
    degree: u32,
) -> Option<u64> {
    let rv = try_opt!(round_values(form, degree)) as u64;
    let prod = try_opt!((rounds as u64).checked_mul(rv));
    let s1 = try_opt!(1u64.checked_add(prod));
    let s2 = try_opt!(s1.checked_add(degree_in_y as u64));
    s2.checked_add(ends)
}

/// Total slots for a PSC sumcheck with per-round variable degrees (matches `sumcheckSlotsDegrees`).
pub fn sumcheck_slots_degrees(degrees: &[u32], ends: u64, degree_in_y: u32) -> Option<u64> {
    let mut n = try_opt!(1u64.checked_add(degree_in_y as u64));
    n = try_opt!(n.checked_add(ends));
    let mut i: usize = 0;
    let mut valid = true;
    while i < degrees.len() && valid {
        match n.checked_add(degrees[i] as u64) {
            Some(next) => n = next,
            None => valid = false,
        }
        i += 1;
    }
    if valid {
        Some(n)
    } else {
        None
    }
}

/// Slots of a binary product-tree layer with `mu` variables: 2 end values, degree 2 in Y (matches `layerSlots`).
#[inline(always)]
pub fn layer_slots(mu: u32) -> Option<u64> {
    sumcheck_slots(RoundForm::Eq2, mu, 2, 2, 0)
}

// ---- Plain / Batched Degree-d Sumcheck Verifier ----

/// Outcome of verifying a plain (unmasked) degree-`d` sumcheck over `VerifierTranscript`.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "debug", derive(Eq, Debug))]
pub struct PlainSumcheckOutput {
    pub challenges: Vec<GoldilocksE>,
    pub final_claim: GoldilocksE,
}

/// Verify a single plain sumcheck round reading all `degree + 1` coefficients from `tr`,
/// checking `g(0) + g(1) == running_claim`, closing `ChainKind::Algebraic`, drawing `r_i in E`,
/// and returning `(r_i, g(r_i))`.
pub fn verify_plain_sumcheck_round(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    degree: usize,
    running_claim: GoldilocksE,
    work_bits: u32,
) -> Result<(GoldilocksE, GoldilocksE), IopError> {
    let n_coeffs = degree.saturating_add(1);
    if degree < 1 || n_coeffs > MAX_SUMCHECK_COEFFS {
        tr.refuse(r);
        return Err(IopError::InvalidDegree);
    }
    let mut coeffs: Vec<GoldilocksE> = Vec::new();
    let mut t: usize = 0;
    let mut read_ok = true;
    while t < n_coeffs && read_ok {
        match tr.recv_e(r) {
            Some(c) => coeffs.push(c),
            None => read_ok = false,
        }
        t += 1;
    }
    if !read_ok {
        return Err(IopError::TranscriptRefused);
    }
    let g0 = coeffs[0];
    let g1 = poly_at(&coeffs, one_e());
    let sum01 = add_e(g0, g1);
    if !(sum01 == running_claim) {
        tr.refuse(r);
        return Err(IopError::ClaimMismatch);
    }
    if !tr.close_round(r, ChainKind::Algebraic, work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let chal = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let next_claim = poly_at(&coeffs, chal);
    Ok((chal, next_claim))
}

/// Verify a multi-round plain degree-`d` sumcheck over `num_vars` variables (each with degree
/// `degrees[i]`), starting from `initial_claim`.
pub fn verify_plain_sumcheck(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    degrees: &[usize],
    initial_claim: GoldilocksE,
    work_bits: u32,
) -> Result<PlainSumcheckOutput, IopError> {
    if !tr.is_ok_with(r) {
        tr.refuse(r);
        return Err(IopError::TranscriptRefused);
    }
    if degrees.len() > MAX_SUMCHECK_VARS {
        tr.refuse(r);
        return Err(IopError::InvalidRounds);
    }
    let mut challenges: Vec<GoldilocksE> = Vec::new();
    let mut cur = initial_claim;
    let mut i: usize = 0;
    let mut err: Option<IopError> = None;
    while i < degrees.len() && err.is_none() {
        match verify_plain_sumcheck_round(tr, r, degrees[i], cur, work_bits) {
            Ok((chal, next_claim)) => {
                challenges.push(chal);
                cur = next_claim;
            }
            Err(e) => err = Some(e),
        }
        i += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(PlainSumcheckOutput {
            challenges,
            final_claim: cur,
        }),
    }
}

/// Batched plain sumcheck verifier: draws batching challenge `alpha` over `claims`, computes
/// `initial_claim = sum_k alpha^k * claims[k]`, and verifies the combined degree-`d` sumcheck.
pub fn verify_batched_plain_sumcheck(
    tr: &mut VerifierTranscript,
    r: &mut SliceReader<'_>,
    claims: &[GoldilocksE],
    degrees: &[usize],
    batch_work_bits: u32,
    round_work_bits: u32,
) -> Result<(GoldilocksE, PlainSumcheckOutput), IopError> {
    if claims.len() == 0 || claims.len() > MAX_BATCHED_CLAIMS {
        tr.refuse(r);
        return Err(IopError::InvalidShape);
    }
    if !tr.close_round(r, ChainKind::Algebraic, batch_work_bits) {
        return Err(IopError::TranscriptRefused);
    }
    let alpha = tr.draw_e(r);
    if !tr.is_ok_with(r) {
        return Err(IopError::TranscriptRefused);
    }
    let mut combined = zero_e();
    let mut pow = one_e();
    let mut k: usize = 0;
    while k < claims.len() {
        combined = add_e(combined, mul_e(pow, claims[k]));
        pow = mul_e(pow, alpha);
        k += 1;
    }
    let out = try_res!(verify_plain_sumcheck(tr, r, degrees, combined, round_work_bits));
    Ok((alpha, out))
}
