import StarkLens.Constants
import StarkLens.Polynomials
import StarkLens.Booleanity

/-!
# Theorem 3: Cross-Link Tie Soundness (`cross_link_tie_soundness`) & Batching Soundness (`batch_soundness`)

Proves:
1. `cross_link_tie_iff`: For `lt : Nat` (`T = 2^lt`), real scores `s_real : Fin (2^lt) → F`
   (from layer group `G_g`'s `U3[ad@zt]`) and claimed scores `s_claimed : Fin (2^lt) → F`
   (from MI witness `C_t - ∑ 2^k B(t, k)`), the cross-link tie polynomial
     `P_tie(z) = ∑_{t ∈ {0, 1}^lt} eq(z, t) * (s_real(t) - s_claimed(t))`
   is identically zero iff `s_real(t) = s_claimed(t)` for every token `t < 2^lt`.
2. `cross_link_tie_soundness`: If `s_real(t) ≠ s_claimed(t)` for ANY token `t : Fin (2^lt)`,
   then `P_tie(z)` vanishes on AT MOST `lt * |E|^(lt - 1)` challenge points `z ∈ E^lt`
   out of `|E|^lt` total points (exact Schwartz–Zippel bound `lt / |E|`).
3. `batch_soundness`: For `R_BAT_SIGMA` batching `M = 2 + P` linear claims with powers
   `1, θ, θ^2, ..., θ^(P+1)` (`plan_rounds.h:116, 410-487, 588-590`), if ANY of the `2 + P`
   claims has nonzero residual `err i ≠ 0`, then the batched residual
     `∑_{i=0}^{2+P-1} θ^i * err_i`
   vanishes for AT MOST `2 + P - 1` (`= P + 1`) values of `θ ∈ E` out of `|E|`
   (matching `powers_error(s, 2 + bank_size) = (2 + bank_size - 1) / |E|` in `blocks/numbers/codes.h:290`).
-/

namespace StarkLens

/-! ### Theorem 3a: Cross-Link Tie Polynomial & Soundness -/

/-- Cross-link tie polynomial matching `mi_build_g_tie_terms_slot` (`plan_rounds.h:494-539`):
    `P_tie(z) = ∑_{t ∈ {0, 1}^lt} eq(z, t) * (s_real(t) - s_claimed(t))`. -/
def crossLinkTiePoly {F : Type} [Field F] (lt : Nat)
    (s_real s_claimed : Fin (2 ^ lt) → F) (z : Fin lt → F) : F :=
  mle lt (fun x => s_real (boolVecToFin x) - s_claimed (boolVecToFin x)) z

/-- Exact equivalence: `P_tie(z) = 0` for all `z` iff `s_real(t) = s_claimed(t)` for all `t < 2^lt`. -/
theorem cross_link_tie_iff {F : Type} [Field F] (lt : Nat)
    (s_real s_claimed : Fin (2 ^ lt) → F) :
    (∀ t : Fin (2 ^ lt), s_real t = s_claimed t) ↔
    (∀ z : Fin lt → F, crossLinkTiePoly lt s_real s_claimed z = 0) := by
  unfold crossLinkTiePoly
  rw [mle_zero_iff]
  constructor
  · intro hall x
    rw [hall (boolVecToFin x), Field.sub_self]
  · intro hall t
    have h := hall (finToBoolVec t)
    rw [boolVecToFin_finToBoolVec] at h
    exact Field.sub_eq_zero.mp h

/-- **Theorem 3a (`cross_link_tie_soundness`)**:
    Over ANY finite field `E`, if `s_real(t) ≠ s_claimed(t)` for some token `t < 2^lt`, then
    the multilinear tie polynomial `P_tie(z)` vanishes on AT MOST `lt * |E|^(lt - 1)` points
    out of `|E|^lt` total points in `E^lt` (Schwartz–Zippel probability `≤ lt / |E|`). -/
theorem cross_link_tie_soundness {E : Type} [FiniteField E]
    (lt : Nat) (s_real s_claimed : Fin (2 ^ lt) → E)
    (hdiff : ∃ t : Fin (2 ^ lt), s_real t ≠ s_claimed t) :
    countTuplePred lt (fun z : Fin lt → E => crossLinkTiePoly lt s_real s_claimed z = 0) ≤
      lt * (fieldCard E) ^ (lt - 1) := by
  rcases hdiff with ⟨t, ht⟩
  have hnz : ∃ x : Fin lt → Bool,
      s_real (boolVecToFin x) - s_claimed (boolVecToFin x) ≠ 0 := by
    refine ⟨finToBoolVec t, ?_⟩
    rw [boolVecToFin_finToBoolVec]
    intro h0
    exact ht (Field.sub_eq_zero.mp h0)
  exact multilinear_schwartz_zippel lt
    (fun x => s_real (boolVecToFin x) - s_claimed (boolVecToFin x)) hnz

/-! ### Theorem 3b: `R_BAT_SIGMA` Random-Power Batching Soundness -/

/-- Explicit power-weighted sum `∑_{i=0}^{M-1} θ^i * err(i)` matching `mi_build_link_equation`
    (`plan_rounds.h:410-487`: claim 0 has weight `1`, claim 1 has weight `θ`,
    mean-claim `p` has weight `θ^(2 + p)`). -/
def batchSumPow {F : Type} [Field F] : (M : Nat) → (Fin M → F) → F → F
  | 0, _, _ => 0
  | M + 1, err, θ =>
    batchSumPow M (fun i => err ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) θ +
      Field.fpow θ M * err ⟨M, Nat.lt_succ_self M⟩

/-- Convert `Fin M → F` to coefficient list `[err 0, err 1, ..., err (M - 1)]`. -/
def finToList {α : Type} : (M : Nat) → (Fin M → α) → List α
  | 0, _ => []
  | M + 1, f => f ⟨0, Nat.zero_lt_succ M⟩ :: finToList M (vecTail f)

theorem finToList_length {α : Type} (M : Nat) (f : Fin M → α) :
    (finToList M f).length = M := by
  induction M with
  | zero => rfl
  | succ k ih => simp [finToList, ih]

theorem mem_finToList {α : Type} :
    ∀ {M : Nat} (f : Fin M → α) (i : Fin M), f i ∈ finToList M f
  | 0, _, i => Fin.elim0 i
  | _ + 1, _, ⟨0, _⟩ => List.mem_cons_self ..
  | _ + 1, f, ⟨j + 1, hj⟩ =>
    List.mem_cons_of_mem _ (mem_finToList (vecTail f) ⟨j, Nat.lt_of_succ_lt_succ hj⟩)

private theorem batchSumPow_succ {F : Type} [Field F] (M : Nat) (err : Fin (M + 1) → F) (θ : F) :
    batchSumPow (M + 1) err θ =
      batchSumPow M (fun i => err ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) θ +
        Field.fpow θ M * err ⟨M, Nat.lt_succ_self M⟩ := rfl

/-- Helper: multiplying a power sum by `θ` shifts all exponents by 1. -/
private theorem mul_batchSumPow {F : Type} [Field F] (M : Nat) (err : Fin M → F) (θ : F) :
    θ * batchSumPow M err θ =
      batchSumPow (M + 1) (vecCons 0 err) θ := by
  induction M with
  | zero =>
    simp only [batchSumPow, vecCons, Field.mul_zero, Field.zero_add]
  | succ k ih =>
    rw [batchSumPow_succ (k + 1), batchSumPow_succ k, Field.left_distrib]
    have hfun :
        (fun i : Fin (k + 1) => vecCons (0 : F) err ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
        vecCons (0 : F) (fun i : Fin k => err ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
      funext ⟨j, hj⟩
      cases j <;> rfl
    rw [hfun, ← ih (fun i => err ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    congr 1
    simp only [vecCons, Field.fpow_succ]
    rw [← Field.mul_assoc, Field.mul_comm θ (Field.fpow θ k)]

/-- Exact identity: Horner evaluation `evalPoly (finToList M err) θ` equals the
    explicit power sum `batchSumPow M err θ = ∑_{i=0}^{M-1} θ^i * err(i)`. -/
theorem evalPoly_finToList_eq_batchSumPow {F : Type} [Field F] :
    ∀ (M : Nat) (err : Fin M → F) (θ : F),
      evalPoly (finToList M err) θ = batchSumPow M err θ
  | 0, _, _ => rfl
  | k + 1, err, θ => by
    simp only [finToList, evalPoly]
    rw [evalPoly_finToList_eq_batchSumPow k (vecTail err) θ, mul_batchSumPow]
    suffices ∀ (m : Nat) (c : F) (rest : Fin m → F),
        c + batchSumPow (m + 1) (vecCons 0 rest) θ = batchSumPow (m + 1) (vecCons c rest) θ by
      have h := this k (err ⟨0, Nat.zero_lt_succ k⟩) (vecTail err)
      rwa [vecCons_eta err] at h
    intro m c rest
    induction m with
    | zero =>
      simp only [batchSumPow, vecCons, Field.fpow_zero, Field.one_mul, Field.zero_add, Field.add_zero]
    | succ j ihj =>
      rw [batchSumPow_succ (j + 1) (vecCons 0 rest), batchSumPow_succ (j + 1) (vecCons c rest)]
      have hf0 : (fun i : Fin (j + 1) => vecCons (0 : F) rest ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
          vecCons (0 : F) (fun i : Fin j => rest ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
        funext ⟨u, hu⟩; cases u <;> rfl
      have hfc : (fun i : Fin (j + 1) => vecCons c rest ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
          vecCons c (fun i : Fin j => rest ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
        funext ⟨u, hu⟩; cases u <;> rfl
      rw [hf0, hfc, ← Field.add_assoc, ihj (fun i => rest ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
      rfl

/-- **Theorem 3b (`batch_soundness`)**:
    For FlashProve's `R_BAT_SIGMA` batching of `2 + P` linear claims (`plan_rounds.h:116`,
    where `P = bank_size`, claims 0 & 1 are PSC `(U)` and `(E_0)`, and claims `2 .. 2+P-1` are
    the `P` mean-slack equations), if ANY claim has nonzero residual `err i ≠ 0`, then the
    batched residual `∑_{i=0}^{2+P-1} θ^i * err(i)` vanishes on AT MOST `2 + P - 1` (`= P + 1`)
    challenges `θ ∈ E` out of `|E|` total challenges.
    Matches `powers_error(s, 2 + P) = (2 + P - 1) / |E|` (`blocks/numbers/codes.h:290`). -/
theorem batch_soundness {E : Type} [FiniteField E]
    (bankSize : Nat) (err : Fin (2 + bankSize) → E)
    (hbad : ∃ i : Fin (2 + bankSize), err i ≠ 0) :
    countFieldPred (fun θ : E => batchSumPow (2 + bankSize) err θ = 0) ≤
      (2 + bankSize) - 1 := by
  rcases hbad with ⟨i, hi⟩
  let p := finToList (2 + bankSize) err
  have hlen : p.length = 2 + bankSize := finToList_length (2 + bankSize) err
  have hnz : isNonzeroPoly p := ⟨err i, mem_finToList err i, hi⟩
  have hdeg := univariate_roots_le_deg (2 + bankSize) p hlen hnz
  have himp : ∀ θ : E, batchSumPow (2 + bankSize) err θ = 0 → evalPoly p θ = 0 := by
    intro θ h0
    rw [evalPoly_finToList_eq_batchSumPow]
    exact h0
  exact Nat.le_trans (countFieldPred_mono himp) hdeg

/-- Exact total algebraic soundness numerator for the entire `MI_BANK` link (`plan_mi()`):
    `R_ZERO` (`nv`) + `R_PSC_EPSILON` (`1`) + `nv` rounds of `R_PSC_ROUND` (`2 * nv`) +
    `R_PSC_Y` (`2`) + `R_BAT_SIGMA` (`2 + bankSize - 1`). -/
def miLinkTotalErrorNum (lt logSlots bankSize : Nat) : Nat :=
  miBooleanityErrorNum (miNv lt logSlots) + ((2 + bankSize) - 1)

theorem miLinkTotalErrorNum_eq (lt logSlots bankSize : Nat) :
    miLinkTotalErrorNum lt logSlots bankSize =
      3 * (logSlots + lt + MI_LOG_COLS) + bankSize + 4 := by
  unfold miLinkTotalErrorNum miBooleanityErrorNum miNv
  omega

end StarkLens
