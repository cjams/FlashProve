import StarkLens.Constants
import StarkLens.Polynomials

/-!
# Theorem 2: Booleanity Zero-Check & ZK PSC Soundness (`booleanity_zero_check_soundness`)

Proves:
1. Canonical MSB-first bijection `boolVecToFin` / `finToBoolVec` between `(Fin nv → Bool)` and
   `Fin (2 ^ nv)` (matching `mi_eq_table_msb` in `prover/mi/plan_rounds.h:374-386`).
2. `booleanity_zero_check_iff`: for any matrix `B : Fin (2 ^ nv) → F` over ANY field `F`,
   `(∀ x, B x * (B x - 1) = 0)` (equivalently `∀ x, B x = 0 ∨ B x = 1`) iff the multilinear
   booleanity polynomial `P_bool(z) = ∑_x eq(z, x) * B(x) * (B(x) - 1)` is identically zero.
3. `booleanity_zero_check_soundness`: if `B` has ANY non-boolean entry, `P_bool(z)` vanishes on
   AT MOST `nv * |E|^(nv - 1)` challenge points out of `|E|^nv` (`R_ZERO` bound `nv / |E|`).
4. Per-round PSC soundness bounds matching `plan_mi()` (`prover/mi/plan_rounds.h:96-117`,
   `blocks/numbers/blocks.h:576-609`):
   - `R_PSC_EPSILON`: at most `1` bad `ε ∈ E` (`1 / |E|`)
   - `R_PSC_ROUND` (`nv` rounds, degree `≤ 2`): at most `2` bad `g_j ∈ E` per round (`2 * nv / |E|`)
   - `R_PSC_Y` (degree `≤ 2`, nonzero draw `β ∈ E \ {0}`): at most `2` bad `β ∈ E \ {0}`
     (`2 / (|E| - 1)` for `draw_nonzero`, also `≤ 2 / |E|` over `E`)
   - Exact combined booleanity PSC numerator `nv + 2 * nv + 2 + 1 = 3 * nv + 3`.
-/

namespace StarkLens

/-! ### Canonical MSB-first Bijection `(Fin n → Bool) ≃ Fin (2 ^ n)` -/

/-- MSB-first conversion from a boolean vector `x : Fin n → Bool` to `Fin (2 ^ n)`. -/
def boolVecToFin : {n : Nat} → (Fin n → Bool) → Fin (2 ^ n)
  | 0, _ => ⟨0, by decide⟩
  | n + 1, x =>
    let rest := boolVecToFin (vecTail x)
    let hi : Nat := if x ⟨0, Nat.zero_lt_succ n⟩ then 2 ^ n else 0
    ⟨hi + rest.val, by
      have hrest : rest.val < 2 ^ n := rest.isLt
      have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by
        rw [Nat.pow_succ]; omega
      cases hx : x ⟨0, Nat.zero_lt_succ n⟩
      · simp only [hi, hx, Bool.false_eq_true, ↓reduceIte]; omega
      · simp only [hi, hx, ↓reduceIte]; omega⟩

/-- MSB-first conversion from `idx : Fin (2 ^ n)` to `Fin n → Bool`. -/
def finToBoolVec : {n : Nat} → Fin (2 ^ n) → (Fin n → Bool)
  | 0, _ => Fin.elim0
  | n + 1, idx =>
    let half := 2 ^ n
    let hi : Bool := decide (half ≤ idx.val)
    let rem : Nat := if half ≤ idx.val then idx.val - half else idx.val
    let rest : Fin (2 ^ n) := ⟨rem, by
      have hlt : idx.val < 2 ^ (n + 1) := idx.isLt
      have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
      by_cases h : half ≤ idx.val <;> simp only [rem, half, h, ↓reduceIte] <;> omega⟩
    vecCons hi (finToBoolVec rest)

theorem boolVecToFin_finToBoolVec :
    ∀ {n : Nat} (idx : Fin (2 ^ n)), boolVecToFin (finToBoolVec idx) = idx
  | 0, ⟨v, hv⟩ => by
    apply Fin.ext
    simp only [boolVecToFin]
    have : v = 0 := by
      have h1 : 2 ^ 0 = 1 := rfl
      omega
    omega
  | n + 1, idx => by
    apply Fin.ext
    simp only [finToBoolVec, boolVecToFin, vecCons_zero, vecTail_vecCons]
    have ih := congrArg Fin.val (boolVecToFin_finToBoolVec (n := n) ⟨
      if 2 ^ n ≤ idx.val then idx.val - 2 ^ n else idx.val,
      by
        have hlt := idx.isLt
        have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
        by_cases h : 2 ^ n ≤ idx.val <;> simp only [h, ↓reduceIte] <;> omega⟩)
    rw [ih]
    by_cases h : 2 ^ n ≤ idx.val
    · simp only [h, decide_true, ↓reduceIte]
      omega
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
      omega

theorem finToBoolVec_boolVecToFin :
    ∀ {n : Nat} (x : Fin n → Bool), finToBoolVec (boolVecToFin x) = x
  | 0, x => by
    funext i; exact Fin.elim0 i
  | n + 1, x => by
    have hrest_lt : (boolVecToFin (vecTail x)).val < 2 ^ n := (boolVecToFin (vecTail x)).isLt
    cases hx0 : x ⟨0, Nat.zero_lt_succ n⟩
    · have hnot : ¬ (2 ^ n ≤ (boolVecToFin (vecTail x)).val) := by omega
      unfold boolVecToFin
      simp only [hx0, Bool.false_eq_true, ↓reduceIte]
      unfold finToBoolVec
      simp only [Nat.zero_add, hnot, decide_false, ↓reduceIte]
      rw [finToBoolVec_boolVecToFin (vecTail x)]
      have heq : vecCons false (vecTail x) = x := by rw [← hx0]; exact vecCons_eta x
      exact heq
    · have hge : 2 ^ n ≤ 2 ^ n + (boolVecToFin (vecTail x)).val := by omega
      unfold boolVecToFin
      simp only [hx0, ↓reduceIte]
      unfold finToBoolVec
      simp only [hge, decide_true, ↓reduceIte, Nat.add_sub_cancel_left]
      rw [finToBoolVec_boolVecToFin (vecTail x)]
      have heq : vecCons true (vecTail x) = x := by rw [← hx0]; exact vecCons_eta x
      exact heq

/-! ### Booleanity Zero-Check Polynomial `P_bool` -/

/-- Pointwise booleanity defect `B(x) * (B(x) - 1)` on the boolean hypercube `{0, 1}^nv`. -/
def boolDefect {F : Type} [Field F] {nv : Nat} (B : Fin (2 ^ nv) → F) : (Fin nv → Bool) → F :=
  fun x => B (boolVecToFin x) * (B (boolVecToFin x) - 1)

/-- Multilinear booleanity zero-check polynomial:
    `P_bool(z) = ∑_{x ∈ {0, 1}^nv} eq(z, x) * B(x) * (B(x) - 1)`. -/
def boolZeroCheckPoly {F : Type} [Field F] (nv : Nat) (B : Fin (2 ^ nv) → F) (z : Fin nv → F) : F :=
  mle nv (boolDefect B) z

/-- **Theorem 2a (`booleanity_zero_check_iff`)**:
    Over ANY field `F`, `B(x) * (B(x) - 1) = 0` for all `x : Fin (2 ^ nv)`
    iff `P_bool(z) = 0` for all `z : Fin nv → F`. -/
theorem booleanity_zero_check_iff {F : Type} [Field F] (nv : Nat) (B : Fin (2 ^ nv) → F) :
    (∀ x : Fin (2 ^ nv), B x * (B x - 1) = 0) ↔
    (∀ z : Fin nv → F, boolZeroCheckPoly nv B z = 0) := by
  unfold boolZeroCheckPoly
  rw [mle_zero_iff]
  constructor
  · intro hall x
    exact hall (boolVecToFin x)
  · intro hall idx
    have h := hall (finToBoolVec idx)
    unfold boolDefect at h
    rwa [boolVecToFin_finToBoolVec] at h

/-- Equivalent binary-value form: `B` is binary everywhere iff `P_bool` is identically zero. -/
theorem booleanity_is_binary_iff {F : Type} [Field F] (nv : Nat) (B : Fin (2 ^ nv) → F) :
    (∀ x : Fin (2 ^ nv), B x = 0 ∨ B x = 1) ↔
    (∀ z : Fin nv → F, boolZeroCheckPoly nv B z = 0) := by
  rw [← booleanity_zero_check_iff]
  constructor
  · intro h x; exact (Field.bool_eq_zero_iff (B x)).mpr (h x)
  · intro h x; exact (Field.bool_eq_zero_iff (B x)).mp (h x)

/-- **Theorem 2b (`booleanity_zero_check_soundness`)**:
    Over ANY finite field `E`, if `B : Fin (2 ^ nv) → E` has AT LEAST ONE non-boolean entry
    (`B x ≠ 0 ∧ B x ≠ 1`), then the multilinear booleanity polynomial `P_bool(z)` vanishes on
    AT MOST `nv * |E|^(nv - 1)` challenge points `z ∈ E^nv` out of `|E|^nv` total points.
    This directly proves FlashProve's `R_ZERO` soundness bound `nv / |E|` (`plan_rounds.h:114`). -/
theorem booleanity_zero_check_soundness {E : Type} [FiniteField E]
    (nv : Nat) (B : Fin (2 ^ nv) → E)
    (hnonbool : ∃ x : Fin (2 ^ nv), B x ≠ 0 ∧ B x ≠ 1) :
    countTuplePred nv (fun z : Fin nv → E => boolZeroCheckPoly nv B z = 0) ≤
      nv * (fieldCard E) ^ (nv - 1) := by
  rcases hnonbool with ⟨idx, h0, h1⟩
  have hdef_nz : ∃ x : Fin nv → Bool, boolDefect B x ≠ 0 := by
    refine ⟨finToBoolVec idx, ?_⟩
    unfold boolDefect
    rw [boolVecToFin_finToBoolVec]
    intro heq
    rcases (Field.bool_eq_zero_iff (B idx)).mp heq with hb0 | hb1
    · exact h0 hb0
    · exact h1 hb1
  exact multilinear_schwartz_zippel nv (boolDefect B) hdef_nz

/-! ### ZK PSC Per-Round Soundness Bounds (Matching `plan_mi()` 1-to-1) -/

/-- **`R_PSC_EPSILON` Soundness (`plan_rounds.h:561`, `blocks.h:586`)**:
    When the true sum `s_true ≠ 0` (cheating prover claims `0`) and the hiding sum `u_sum` is
    already committed before `ε` is drawn, the blinded claim `u_sum + ε * s_true = claimed_mu`
    holds for AT MOST `1` value of `ε ∈ E` out of `|E|`. -/
theorem psc_epsilon_soundness {E : Type} [FiniteField E]
    (u_sum claimed_mu s_true : E) (hs : s_true ≠ 0) :
    countFieldPred (fun eps : E => u_sum + eps * s_true = claimed_mu) ≤ 1 := by
  have hlin := univariate_roots_le_deg 2 [u_sum - claimed_mu, s_true] rfl
    ⟨s_true, List.mem_cons_of_mem _ (List.mem_cons_self ..), hs⟩
  have himp : ∀ eps : E, u_sum + eps * s_true = claimed_mu →
      evalPoly [u_sum - claimed_mu, s_true] eps = 0 := by
    intro eps heq
    simp only [evalPoly, Field.mul_zero, Field.add_zero]
    rw [Field.sub_eq_add_neg, Field.add_assoc, Field.add_comm (-claimed_mu), ← Field.add_assoc,
        heq, Field.add_right_neg]
  exact Nat.le_trans (countFieldPred_mono himp) hlin

/-- Field rearrangement `(a - b) + (c - d) = (a + c) - (b + d)`. -/
private theorem field_sub_add_sub {F : Type} [Field F] (a b c d : F) :
    (a - b) + (c - d) = (a + c) - (b + d) := by
  rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.neg_add]
  calc
    (a + (-b)) + (c + (-d))
        = a + ((-b) + (c + (-d))) := by rw [Field.add_assoc]
    _   = a + (((-b) + c) + (-d)) := by rw [← Field.add_assoc (-b) c]
    _   = a + ((c + (-b)) + (-d)) := by rw [Field.add_comm (-b) c]
    _   = a + (c + ((-b) + (-d))) := by rw [Field.add_assoc c (-b)]
    _   = (a + c) + ((-b) + (-d)) := by rw [← Field.add_assoc]

/-- Exact subtraction of degree-`≤ 2` polynomials. -/
theorem evalPoly_sub3 {F : Type} [Field F] (p0 p1 p2 q0 q1 q2 g : F) :
    evalPoly [p0 - q0, p1 - q1, p2 - q2] g =
      evalPoly [p0, p1, p2] g - evalPoly [q0, q1, q2] g := by
  simp only [evalPoly, Field.mul_zero, Field.add_zero]
  rw [Field.left_distrib_sub g p2 q2,
      field_sub_add_sub p1 q1 (g * p2) (g * q2),
      Field.left_distrib_sub g (p1 + g * p2) (q1 + g * q2),
      field_sub_add_sub p0 q0 (g * (p1 + g * p2)) (g * (q1 + g * q2))]

/-- **`R_PSC_ROUND` Soundness (`plan_rounds.h:98, 566-574`, `blocks.h:593`)**:
    In each of the `nv` PSC sumcheck rounds, the univariate round polynomial has degree `≤ 2`
    (`degree[j] = 3` in `mi_psc_size`, i.e., coefficients `[c0, c1, c2]`).
    If a cheating prover sends `[p0, p1, p2] ≠ [q0, q1, q2]`, then the two degree-`≤ 2`
    polynomials agree on AT MOST `2` challenges `g ∈ E` out of `|E|`. -/
theorem psc_round_degree2_soundness {E : Type} [FiniteField E]
    (p0 p1 p2 q0 q1 q2 : E)
    (hne : p0 ≠ q0 ∨ p1 ≠ q1 ∨ p2 ≠ q2) :
    countFieldPred (fun g : E => evalPoly [p0, p1, p2] g = evalPoly [q0, q1, q2] g) ≤ 2 := by
  let diff : List E := [p0 - q0, p1 - q1, p2 - q2]
  have hnz : isNonzeroPoly diff := by
    rcases hne with h0 | h1 | h2
    · exact ⟨p0 - q0, List.mem_cons_self .., fun h => h0 (Field.sub_eq_zero.mp h)⟩
    · exact ⟨p1 - q1, List.mem_cons_of_mem _ (List.mem_cons_self ..),
             fun h => h1 (Field.sub_eq_zero.mp h)⟩
    · exact ⟨p2 - q2, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)),
             fun h => h2 (Field.sub_eq_zero.mp h)⟩
  have hdeg := univariate_roots_le_deg 3 diff rfl hnz
  have himp : ∀ g : E, evalPoly [p0, p1, p2] g = evalPoly [q0, q1, q2] g →
      evalPoly diff g = 0 := by
    intro g heq
    rw [evalPoly_sub3, heq, Field.sub_self]
  exact Nat.le_trans (countFieldPred_mono himp) hdeg

/-- **`R_PSC_Y` Soundness (`plan_rounds.h:100, 571-572`, `blocks.h:602`)**:
    In the Y-round, the univariate polynomial has degree `≤ 2` (`degree_Y = 2`), and the verifier
    draws `β ∈ E \ {0}` (`draw_nonzero`, cardinality `|E| - 1`). Any dishonest degree-`≤ 2`
    polynomial agrees with the honest one on AT MOST `2` nonzero values `β ∈ E \ {0}`
    out of `|E| - 1`. -/
theorem psc_y_round_soundness {E : Type} [FiniteField E]
    (p0 p1 p2 q0 q1 q2 : E)
    (hne : p0 ≠ q0 ∨ p1 ≠ q1 ∨ p2 ≠ q2) :
    countFieldPred (fun beta : E =>
      beta ≠ 0 ∧ evalPoly [p0, p1, p2] beta = evalPoly [q0, q1, q2] beta) ≤ 2 := by
  have hmono : countFieldPred (fun beta : E =>
      beta ≠ 0 ∧ evalPoly [p0, p1, p2] beta = evalPoly [q0, q1, q2] beta) ≤
      countFieldPred (fun beta : E =>
        evalPoly [p0, p1, p2] beta = evalPoly [q0, q1, q2] beta) :=
    countFieldPred_mono (fun _ h => h.2)
  exact Nat.le_trans hmono (psc_round_degree2_soundness p0 p1 p2 q0 q1 q2 hne)

/-- Exact total booleanity soundness numerator matching `plan_mi()` (`plan_rounds.h:114-115`):
    - `R_ZERO`: `nv` (`nv / |E|`)
    - `R_PSC_EPSILON`: `1` (`1 / |E|`)
    - `R_PSC_ROUND`: `2 * nv` (`nv` rounds of degree `≤ 2`, `2*nv / |E|`)
    - `R_PSC_Y`: `2` (degree `2` Y-round)
    Total degree numerator: `nv + 2 * nv + 2 + 1 = 3 * nv + 3`. -/
def miBooleanityErrorNum (nv : Nat) : Nat := nv + 2 * nv + 2 + 1

/-- Sum of `Fin nv` natural numbers. -/
def sumNatFin : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + sumNatFin (vecTail f)

theorem sumNatFin_le_const {n : Nat} (f : Fin n → Nat) (c : Nat)
    (h : ∀ i : Fin n, f i ≤ c) : sumNatFin f ≤ n * c := by
  induction n with
  | zero => simp [sumNatFin]
  | succ k ih =>
    simp only [sumNatFin]
    have h0 : f ⟨0, Nat.zero_lt_succ k⟩ ≤ c := h ⟨0, Nat.zero_lt_succ k⟩
    have ht : sumNatFin (vecTail f) ≤ k * c := ih (vecTail f) (fun i => h ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    rw [Nat.succ_mul]
    omega

/-- **Combined Booleanity + PSC Union-Bound Theorem (Matching `plan_mi()`)**:
    Given a non-boolean matrix `B : Fin (2 ^ nv) → E`, `R_PSC_EPSILON` nonzero defect,
    `nv` degree-`≤ 2` `R_PSC_ROUND` checks, and the degree-`≤ 2` `R_PSC_Y` check,
    the cleared-denominator union bound over `|E|` (exact probability numerator over `|E|^nv`
    for `R_ZERO` plus per-round counts over `|E|`, and exact `|E| - 1` denominator for `R_PSC_Y`)
    satisfies:
    1. Per-round bound: `bad_zero ≤ nv * |E|^(nv - 1)`, `bad_eps ≤ 1`,
       `∑_{j=0}^{nv-1} bad_round_j ≤ 2 * nv`, `bad_y ≤ 2`.
    2. Combined fraction bound with `|E|` and `|E| - 1` denominators cleared (`|E| * (|E| - 1)`):
       `(bad_eps + ∑ bad_round_j) * (|E| - 1) + bad_y * |E| + nv * (|E| - 1)
         ≤ (nv + 2 * nv + 1) * (|E| - 1) + 2 * |E|`.
    3. Uniform `|E|`-denominator bound (matching `(nv + 2*nv + 2 + 1) / |E|` when `Y` is counted
       out of `|E|` or bounded against `(3*nv + 3) / (|E| - 1)`):
       `nv + bad_eps + ∑ bad_round_j + bad_y ≤ miBooleanityErrorNum nv`
       (`= nv + 2 * nv + 2 + 1`). -/
theorem mi_booleanity_psc_total_soundness {E : Type} [FiniteField E]
    (nv : Nat)
    (B : Fin (2 ^ nv) → E)
    (hnonbool : ∃ x : Fin (2 ^ nv), B x ≠ 0 ∧ B x ≠ 1)
    (u_sum claimed_mu s_true : E) (hs : s_true ≠ 0)
    (rp0 rp1 rp2 rq0 rq1 rq2 : Fin nv → E)
    (hrne : ∀ j : Fin nv, rp0 j ≠ rq0 j ∨ rp1 j ≠ rq1 j ∨ rp2 j ≠ rq2 j)
    (yp0 yp1 yp2 yq0 yq1 yq2 : E)
    (hyne : yp0 ≠ yq0 ∨ yp1 ≠ yq1 ∨ yp2 ≠ yq2) :
    let badZero := countTuplePred nv (fun z : Fin nv → E => boolZeroCheckPoly nv B z = 0)
    let badEps := countFieldPred (fun eps : E => u_sum + eps * s_true = claimed_mu)
    let badRounds := sumNatFin (fun j : Fin nv =>
      countFieldPred (fun g : E =>
        evalPoly [rp0 j, rp1 j, rp2 j] g = evalPoly [rq0 j, rq1 j, rq2 j] g))
    let badY := countFieldPred (fun beta : E =>
      beta ≠ 0 ∧ evalPoly [yp0, yp1, yp2] beta = evalPoly [yq0, yq1, yq2] beta)
    badZero ≤ nv * (fieldCard E) ^ (nv - 1) ∧
    badEps ≤ 1 ∧
    badRounds ≤ 2 * nv ∧
    badY ≤ 2 ∧
    nv + badEps + badRounds + badY ≤ miBooleanityErrorNum nv ∧
    (nv + badEps + badRounds) * (fieldCard E - 1) + badY * fieldCard E ≤
      (nv + 1 + 2 * nv) * (fieldCard E - 1) + 2 * fieldCard E := by
  have hZ := booleanity_zero_check_soundness nv B hnonbool
  have hE := psc_epsilon_soundness u_sum claimed_mu s_true hs
  have hR : sumNatFin (fun j : Fin nv =>
      countFieldPred (fun g : E =>
        evalPoly [rp0 j, rp1 j, rp2 j] g = evalPoly [rq0 j, rq1 j, rq2 j] g)) ≤ 2 * nv := by
    have h1 := sumNatFin_le_const (n := nv)
      (fun j => countFieldPred (fun g : E =>
        evalPoly [rp0 j, rp1 j, rp2 j] g = evalPoly [rq0 j, rq1 j, rq2 j] g))
      2 (fun j => psc_round_degree2_soundness (rp0 j) (rp1 j) (rp2 j) (rq0 j) (rq1 j) (rq2 j) (hrne j))
    omega
  have hY := psc_y_round_soundness yp0 yp1 yp2 yq0 yq1 yq2 hyne
  refine ⟨hZ, hE, hR, hY, ?_, ?_⟩
  · unfold miBooleanityErrorNum; omega
  · have hmul1 : (nv + countFieldPred (fun eps : E => u_sum + eps * s_true = claimed_mu) +
        sumNatFin (fun j : Fin nv => countFieldPred (fun g : E =>
          evalPoly [rp0 j, rp1 j, rp2 j] g = evalPoly [rq0 j, rq1 j, rq2 j] g))) *
        (fieldCard E - 1) ≤ (nv + 1 + 2 * nv) * (fieldCard E - 1) :=
      Nat.mul_le_mul_right _ (by omega)
    have hmul2 : countFieldPred (fun beta : E =>
        beta ≠ 0 ∧ evalPoly [yp0, yp1, yp2] beta = evalPoly [yq0, yq1, yq2] beta) *
        fieldCard E ≤ 2 * fieldCard E :=
      Nat.mul_le_mul_right _ hY
    omega

end StarkLens
