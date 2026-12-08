-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/NonZk/ZeroBlindingRS.lean:
Formal verification of Reed-Solomon proximity and list-decoding soundness under zero
blinding tails (`r = 0`, `non_zk 1`).

Matches `blocks/numbers/codes.h:74` (`tail_for(s, t) = 0` under `non_zk 1`) and links
directly to upstream FlashProve's proved Reed-Solomon Johnson-regime theorems:
- `Cb.BCHKS46At`, `Cb.bchksM`, `Cb.bchksBound` (`Cb/Gen/CodeListRSAt.lean`, `CodeListRS.lean`)
- `Cb.InJohnson`, `Cb.listMax` (`Cb/Gen/JohnsonList.lean`)
- `Cb.Gl.bchks46At` (`Cb/Bridge/GlCodesProved.lean`)
- `Cb.Bridge.foldErr_ix` (`Johnson/Bridge/FoldErrIx.lean`)

Key results proved (zero `sorry`, zero custom axioms):
1. `rs_rate_zero_blinding_le`: dropping blinding tail `r → 0` decreases or preserves
   code rate `ρ' = ℓ / n ≤ (ℓ + r) / n` (strictly `<` when `r > 0, n > 0`).
2. `rs_distance_zero_blinding_ge`: minimum distance increases or is preserved
   `d' = n - ℓ + 1 ≥ n - (ℓ + r) + 1` (strictly `>` when `r > 0, ℓ + r ≤ n`).
3. `inJohnson_zero_blinding`: any radius `e` below the ZK Johnson radius automatically
   remains below the zero-blinding Johnson radius (`InJohnson n d e → InJohnson n d' e`).
4. `listMax_zero_blinding_le`: the Johnson list-size upper bound strictly tightens or stays
   equal (`listMax n d' e ≤ listMax n d e`).
5. `bchksM_zero_blinding_le`: the Johnson multiplicity parameter `bchksM` tightens or stays
   equal (`bchksM n (ℓ - 1) e ≤ bchksM n (r + ℓ - 1) e`).
6. `bchksBound_zero_blinding_ratio`: **explicit non-monotonicity note & quantitative ratio bound.**
   Because `Cb.bchksBound` divides by `ρ * √ρ = (k/n)^{3/2}`, dropping `r → 0` is NOT
   monotonically decreasing for `bchksBound` when `bchksM` stays constant (e.g., `+0.037%` at
   Llama-3-8B `n = 2^23, ℓ = 2^20, r = 256`; `2.83×` when `r = ℓ`). We prove the exact
   multiplicative inflation bound `bchksBound n (ℓ - 1) e ≤ (k₂/k₁) * √(k₂/k₁) * bchksBound n (r + ℓ - 1) e`,
   confirming negligible impact (`< 0.04%`) for large data codes (`r ≪ ℓ`) while explaining why
   C++ `configure`/`cp_verify` must re-run `blk::account` at `tail_for = 0` rather than inheriting
   ZK accounting bounds by monotonicity.
7. `bchks46_zero_blinding`: `Cb.Gl.bchks46At` directly holds at `r = 0` for every ZK-valid
   Johnson radius `e`, with no `r > 0` assumption (requires `1 < ℓ` so `k = ℓ - 1 > 0`).
8. `foldErr_ix_zero_blinding`: upstream `Cb.Bridge.foldErr_ix` holds directly at `r = 0`
   (`dropBlinding C`), bounding bad fold points of a zero-blinding committed table (with planner
   re-accounting computing the exact `bchksBound` at `k = ℓ - 1`)!
-/
import Cb.Gen.CodeListRSAt
import Cb.Bridge.GlCodesProved
import Johnson.Bridge.FoldErrIx

set_option autoImplicit false
set_option relaxedAutoImplicit false

noncomputable section

namespace StarkLensBridge.NonZk

open Cb Prob Blocks

/-! ## 1. Dropping Blinding Tails (`r ↦ 0`) on `Fmt.M1.Code` -/

/-- Drop the RS random blinding tail `r` to `0`, keeping domain size `2^a` and data length `l`
fixed (exact model of `tail_for = 0` in `blocks/numbers/codes.h:74` under `non_zk 1`). -/
def dropBlinding (C : Fmt.M1.Code) : Fmt.M1.Code :=
  { C with r := 0 }

@[simp] theorem dropBlinding_a (C : Fmt.M1.Code) : (dropBlinding C).a = C.a := rfl
@[simp] theorem dropBlinding_l (C : Fmt.M1.Code) : (dropBlinding C).l = C.l := rfl
@[simp] theorem dropBlinding_r (C : Fmt.M1.Code) : (dropBlinding C).r = 0 := rfl

/-! ## 2. Rate, Minimum Distance, Johnson Radius & List Size Monotonicity -/

/-- **Theorem 1 (`rs_rate_zero_blinding_le`):**
Dropping RS blinding tail `r → 0` decreases or preserves the code rate:
`ℓ / n ≤ (ℓ + r) / n` (and strictly `<` when `0 < r` and `0 < n`). -/
theorem rs_rate_zero_blinding_le (n l r : ℕ) :
    ((l : ℝ) / (n : ℝ)) ≤ (((l + r : ℕ) : ℝ) / (n : ℝ)) := by
  have hle : (l : ℝ) ≤ ((l + r : ℕ) : ℝ) := by exact_mod_cast Nat.le_add_right l r
  exact div_le_div_of_nonneg_right hle (Nat.cast_nonneg n)

theorem rs_rate_zero_blinding_lt {n l r : ℕ} (hn : 0 < n) (hr : 0 < r) :
    ((l : ℝ) / (n : ℝ)) < (((l + r : ℕ) : ℝ) / (n : ℝ)) := by
  have hlt : (l : ℝ) < ((l + r : ℕ) : ℝ) := by exact_mod_cast (by omega : l < l + r)
  have hn' : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  exact div_lt_div_of_pos_right hlt hn'

/-- **Theorem 2 (`rs_distance_zero_blinding_ge`):**
Dropping RS blinding tail `r → 0` increases or preserves the Reed-Solomon minimum distance
`d' = n - ℓ + 1 ≥ n - (ℓ + r) + 1` (and strictly `>` when `0 < r` and `ℓ + r ≤ n`). -/
theorem rs_distance_zero_blinding_ge (n l r : ℕ) :
    n - (l + r) + 1 ≤ n - l + 1 := by
  omega

theorem rs_distance_zero_blinding_gt {n l r : ℕ} (hr : 0 < r) (hle : l + r ≤ n) :
    n - (l + r) + 1 < n - l + 1 := by
  omega

/-- **Theorem 3 (`inJohnson_zero_blinding`):**
Every radius `e` below the blinded code's Johnson radius automatically lies below the
zero-blinding code's Johnson radius (`InJohnson n d e → InJohnson n d' e`). -/
theorem inJohnson_zero_blinding {n l r e : ℕ}
    (hJ : Cb.InJohnson n (n - (r + l) + 1) e) :
    Cb.InJohnson n (n - l + 1) e := by
  unfold Cb.InJohnson at hJ ⊢
  have hsub : n - (n - l + 1) ≤ n - (n - (r + l) + 1) := by omega
  exact lt_of_le_of_lt (Nat.mul_le_mul_left n hsub) hJ

/-- **Theorem 4 (`listMax_mono_distance`):**
The Johnson list-size upper bound `Cb.listMax n d e` is monotonically non-increasing in
minimum distance `d` (for `d ≤ d' ≤ n` and `InJohnson n d e`). -/
theorem listMax_mono_distance {n d d' e : ℕ}
    (hdd' : d ≤ d') (hd'n : d' ≤ n) (hJ : Cb.InJohnson n d e) :
    Cb.listMax n d' e ≤ Cb.listMax n d e := by
  unfold Cb.InJohnson at hJ
  unfold Cb.listMax
  -- Let t = n - e, s = n - d, s' = n - d'. We have s' ≤ s and n * s < t^2.
  set t := n - e
  set s := n - d
  set s' := n - d'
  have hs's : s' ≤ s := by omega
  have hden1_pos : 0 < t ^ 2 - n * s := by omega
  have hden2_pos : 0 < t ^ 2 - n * s' := by
    have : n * s' ≤ n * s := Nat.mul_le_mul_left n hs's
    omega
  have he_le_n : e ≤ n := by
    by_contra h
    have ht0 : t = 0 := by omega
    rw [ht0] at hJ
    simp at hJ
  have htn : t ≤ n := by omega
  -- If d' < e then LHS = 0 ≤ RHS trivially.
  by_cases hde : e ≤ d
  · have hde' : e ≤ d' := le_trans hde hdd'
    -- Cross-multiplication in ℕ: (n * (d' - e)) * (t^2 - n * s) ≤ (n * (d - e)) * (t^2 - n * s')
    have hnum1 : d' - e = t - s' := by omega
    have hnum2 : d - e = t - s := by omega
    have hts : s ≤ t := by omega
    have hts' : s' ≤ t := by omega
    have hcross : (n * (d' - e)) * (t ^ 2 - n * s) ≤ (n * (d - e)) * (t ^ 2 - n * s') := by
      rw [hnum1, hnum2]
      -- Work in ℤ to eliminate nat subtraction cleanly
      have hZ : ((n : ℤ) * ((t : ℤ) - (s' : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s : ℤ)) ≤
          ((n : ℤ) * ((t : ℤ) - (s : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s' : ℤ)) := by
        have hdiff :
            ((n : ℤ) * ((t : ℤ) - (s : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s' : ℤ)) -
            ((n : ℤ) * ((t : ℤ) - (s' : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s : ℤ)) =
            (n : ℤ) * (t : ℤ) * ((n : ℤ) - (t : ℤ)) * ((s : ℤ) - (s' : ℤ)) := by ring
        have hnonneg :
            0 ≤ (n : ℤ) * (t : ℤ) * ((n : ℤ) - (t : ℤ)) * ((s : ℤ) - (s' : ℤ)) := by
          apply mul_nonneg
          · apply mul_nonneg
            · apply mul_nonneg <;> exact Nat.cast_nonneg _
            · exact sub_nonneg.mpr (by exact_mod_cast htn)
          · exact sub_nonneg.mpr (by exact_mod_cast hs's)
        linarith
      have hcast1 : (((n * (t - s')) * (t ^ 2 - n * s) : ℕ) : ℤ) =
          ((n : ℤ) * ((t : ℤ) - (s' : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s : ℤ)) := by
        push_cast [Nat.cast_sub hts', Nat.cast_sub (le_of_lt hJ)]
        ring
      have hcast2 : (((n * (t - s)) * (t ^ 2 - n * s') : ℕ) : ℤ) =
          ((n : ℤ) * ((t : ℤ) - (s : ℤ))) * ((t : ℤ) ^ 2 - (n : ℤ) * (s' : ℤ)) := by
        have hJ' : n * s' < t ^ 2 := lt_of_le_of_lt (Nat.mul_le_mul_left n hs's) hJ
        push_cast [Nat.cast_sub hts, Nat.cast_sub (le_of_lt hJ')]
        ring
      exact_mod_cast (by linarith : (((n * (t - s')) * (t ^ 2 - n * s) : ℕ) : ℤ) ≤
        (((n * (t - s)) * (t ^ 2 - n * s') : ℕ) : ℤ))
    -- From q₁ * b₁ ≤ a₁ and a₁ * b₂ ≤ a₂ * b₁, conclude q₁ ≤ a₂ / b₂
    set q₁ := n * (d' - e) / (t ^ 2 - n * s')
    have hq₁ : q₁ * (t ^ 2 - n * s') ≤ n * (d' - e) := Nat.div_mul_le_self _ _
    have hmul : q₁ * (t ^ 2 - n * s') * (t ^ 2 - n * s) ≤
        (n * (d - e)) * (t ^ 2 - n * s') :=
      le_trans (Nat.mul_le_mul_right _ hq₁) hcross
    have hcancel : q₁ * (t ^ 2 - n * s) ≤ n * (d - e) := by
      have : (q₁ * (t ^ 2 - n * s)) * (t ^ 2 - n * s') ≤
          (n * (d - e)) * (t ^ 2 - n * s') := by
        simpa [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using hmul
      exact Nat.le_of_mul_le_mul_right this hden2_pos
    exact (Nat.le_div_iff_mul_le hden1_pos).2 hcancel
  · -- Note: if d < e, then since n*(n-d) < (n-e)^2, impossible because e > d ⇒ n-e < n-d ⇒ (n-e)^2 ≤ n*(n-d)!
    exfalso
    have h1 : n - e < n - d := by omega
    have h2 : (n - e) ^ 2 ≤ n * (n - e) := by
      rw [sq]
      exact Nat.mul_le_mul_right (n - e) (Nat.sub_le n e)
    have h3 : n * (n - e) ≤ n * (n - d) := Nat.mul_le_mul_left n (le_of_lt h1)
    exact not_lt_of_ge (le_trans h2 h3) hJ

/-- **Theorem 5 (`listMax_zero_blinding_le`):**
Dropping blinding tail `r → 0` never increases the Johnson list-size bound `Cb.listMax`. -/
theorem listMax_zero_blinding_le {n l r e : ℕ}
    (hl : 1 ≤ l) (hle : r + l ≤ n) (hJ : Cb.InJohnson n (n - (r + l) + 1) e) :
    Cb.listMax n (n - l + 1) e ≤ Cb.listMax n (n - (r + l) + 1) e :=
  listMax_mono_distance (by omega) (by omega) hJ

/-- **Theorem 6 (`bchksM_zero_blinding_le`):**
Dropping blinding tail `r → 0` decreases or preserves the Johnson multiplicity parameter
`Cb.bchksM n k e`. -/
theorem bchksM_zero_blinding_le {n k₁ k₂ e : ℕ}
    (hk : k₁ ≤ k₂) (hJ : n * k₂ < (n - e) ^ 2) :
    Cb.bchksM n k₁ e ≤ Cb.bchksM n k₂ e := by
  unfold Cb.bchksM
  apply max_le_max_right
  -- Show the inner fraction is monotone increasing in k
  have hn_pos : 0 < n := by
    by_contra h
    have hn0 : n = 0 := by omega
    subst hn0; simp at hJ
  have he_lt_n : e < n := by
    by_contra h
    have hsub : n - e = 0 := by omega
    rw [hsub] at hJ; simp at hJ
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have hsubR : ((n - e : ℕ) : ℝ) = (n : ℝ) - (e : ℝ) := Nat.cast_sub (le_of_lt he_lt_n)
  have hJ_R : (n : ℝ) * (k₂ : ℝ) < ((n : ℝ) - (e : ℝ)) ^ 2 := by
    have : ((n * k₂ : ℕ) : ℝ) < (((n - e) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hJ
    simpa [Nat.cast_mul, Nat.cast_pow, hsubR] using this
  -- Rewrite as √(k₂/n) < 1 - e/n
  have h1me_pos : (0 : ℝ) < 1 - (e : ℝ) / (n : ℝ) := by
    rw [sub_pos, div_lt_one hnR]
    exact_mod_cast he_lt_n
  have hsq : ((k₂ : ℝ) / (n : ℝ)) < (1 - (e : ℝ) / (n : ℝ)) ^ 2 := by
    have h1 : (1 - (e : ℝ) / (n : ℝ)) ^ 2 = ((n : ℝ) - (e : ℝ)) ^ 2 / (n : ℝ) ^ 2 := by
      field_simp
    rw [h1, div_lt_div_iff₀ hnR (sq_pos_of_pos hnR)]
    nlinarith
  have hsqrt2_lt : Real.sqrt ((k₂ : ℝ) / (n : ℝ)) < 1 - (e : ℝ) / (n : ℝ) := by
    rw [Real.sqrt_lt' h1me_pos]
    exact hsq
  have hsqrt_le : Real.sqrt ((k₁ : ℝ) / (n : ℝ)) ≤ Real.sqrt ((k₂ : ℝ) / (n : ℝ)) := by
    apply Real.sqrt_le_sqrt
    exact div_le_div_of_nonneg_right (by exact_mod_cast hk) (le_of_lt hnR)
  have hden2_pos : 0 < 1 - Real.sqrt ((k₂ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ) := by linarith
  have hden_le : 1 - Real.sqrt ((k₂ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ) ≤
      1 - Real.sqrt ((k₁ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ) := by linarith
  have hfrac :
      Real.sqrt ((k₁ : ℝ) / (n : ℝ)) / (1 - Real.sqrt ((k₁ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ)) ≤
      Real.sqrt ((k₂ : ℝ) / (n : ℝ)) / (1 - Real.sqrt ((k₂ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ)) := by
    have hnum_nonneg : 0 ≤ Real.sqrt ((k₁ : ℝ) / (n : ℝ)) := Real.sqrt_nonneg _
    have hden1_pos : 0 < 1 - Real.sqrt ((k₁ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ) :=
      lt_of_lt_of_le hden2_pos hden_le
    calc
      Real.sqrt ((k₁ : ℝ) / (n : ℝ)) / (1 - Real.sqrt ((k₁ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ))
        ≤ Real.sqrt ((k₁ : ℝ) / (n : ℝ)) / (1 - Real.sqrt ((k₂ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ)) :=
          div_le_div_of_nonneg_left hnum_nonneg hden2_pos hden_le
      _ ≤ Real.sqrt ((k₂ : ℝ) / (n : ℝ)) / (1 - Real.sqrt ((k₂ : ℝ) / (n : ℝ)) - (e : ℝ) / (n : ℝ)) :=
          div_le_div_of_nonneg_right hsqrt_le (le_of_lt hden2_pos)
  exact_mod_cast Int.ceil_mono hfrac

/-- **Theorem 6b (`bchksBound_zero_blinding_ratio`):**
**Non-monotonicity accounting bound for `Cb.bchksBound` under `r → 0`:**
Because `Cb.bchksBound n k e` has `ρ * √ρ = (k / n)^{3/2}` in its denominator, shrinking
`k₁ = ℓ - 1 ≤ r + ℓ - 1 = k₂` can slightly increase `bchksBound` whenever `bchksM` is unchanged
(e.g., `+0.037%` at `n = 2^23, ℓ = 2^20, r = 256`; `2.83×` at `n = 8, ℓ = 2, r = 1`).
This theorem proves the exact multiplicative upper bound
`bchksBound n k₁ e ≤ (k₂ / k₁) * √(k₂ / k₁) * bchksBound n k₂ e`, confirming that planner
re-accounting at `r = 0` (`tail_for = 0`) changes `bchksBound` by at most `(1 + r/(ℓ-1))^{3/2}`! -/
theorem bchksBound_zero_blinding_ratio {n k₁ k₂ e : ℕ}
    (hk₁ : 0 < k₁) (hk : k₁ ≤ k₂) (hJ : n * k₂ < (n - e) ^ 2) :
    Cb.bchksBound n k₁ e ≤
      ((k₂ : ℝ) / (k₁ : ℝ) * Real.sqrt ((k₂ : ℝ) / (k₁ : ℝ))) * Cb.bchksBound n k₂ e := by
  have hn_pos : 0 < n := by
    by_contra h
    have hn0 : n = 0 := by omega
    subst hn0; simp at hJ
  have hm_le : Cb.bchksM n k₁ e ≤ Cb.bchksM n k₂ e := bchksM_zero_blinding_le hk hJ
  have hm1_ge : (3 : ℝ) ≤ Cb.bchksM n k₁ e := le_max_right _ _
  have hm1_pos : (0 : ℝ) < Cb.bchksM n k₁ e + 1 / 2 := by linarith
  have hm2_pos : (0 : ℝ) < Cb.bchksM n k₂ e + 1 / 2 := by linarith
  have hm_add_le : Cb.bchksM n k₁ e + 1 / 2 ≤ Cb.bchksM n k₂ e + 1 / 2 := by linarith
  have hk₁R : (0 : ℝ) < (k₁ : ℝ) := by exact_mod_cast hk₁
  have hk₂R : (0 : ℝ) < (k₂ : ℝ) := by exact_mod_cast (lt_of_lt_of_le hk₁ hk)
  have hk_leR : (k₁ : ℝ) ≤ (k₂ : ℝ) := by exact_mod_cast hk
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  have heR : (0 : ℝ) ≤ (e : ℝ) := Nat.cast_nonneg e
  set ρ₁ : ℝ := (k₁ : ℝ) / (n : ℝ)
  set ρ₂ : ℝ := (k₂ : ℝ) / (n : ℝ)
  set ratio : ℝ := (k₂ : ℝ) / (k₁ : ℝ)
  have hρ₁_pos : 0 < ρ₁ := div_pos hk₁R hnR
  have hρ₂_pos : 0 < ρ₂ := div_pos hk₂R hnR
  have hρ_le : ρ₁ ≤ ρ₂ := div_le_div_of_nonneg_right hk_leR (le_of_lt hnR)
  have hratio_ge : (1 : ℝ) ≤ ratio := by
    rw [one_le_div hk₁R]; exact hk_leR
  have hratio_pos : 0 < ratio := lt_of_lt_of_le zero_lt_one hratio_ge
  have hρ₂_eq : ρ₂ = ratio * ρ₁ := by
    simp only [ρ₁, ρ₂, ratio]
    field_simp
  have hsqrt_ρ₂ : Real.sqrt ρ₂ = Real.sqrt ratio * Real.sqrt ρ₁ := by
    rw [hρ₂_eq, Real.sqrt_mul (le_of_lt hratio_pos)]
  have hsqrt_ρ₁_pos : 0 < Real.sqrt ρ₁ := Real.sqrt_pos.mpr hρ₁_pos
  have hsqrt_ρ₂_pos : 0 < Real.sqrt ρ₂ := Real.sqrt_pos.mpr hρ₂_pos
  have hsqrt_ratio_pos : 0 < Real.sqrt ratio := Real.sqrt_pos.mpr hratio_pos
  unfold Cb.bchksBound
  change (2 * (Cb.bchksM n k₁ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₁ e + 1 / 2) * ((e : ℝ) / n) * ρ₁) /
      (3 * (ρ₁ * Real.sqrt ρ₁)) * n + (Cb.bchksM n k₁ e + 1 / 2) / Real.sqrt ρ₁ ≤
    (ratio * Real.sqrt ratio) *
      ((2 * (Cb.bchksM n k₂ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) * ρ₂) /
        (3 * (ρ₂ * Real.sqrt ρ₂)) * n + (Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₂)
  rw [mul_add (ratio * Real.sqrt ratio)]
  apply add_le_add
  · -- Term 1: numerator is monotone in (m, ρ), and denominator shrinks by exactly `ratio * √ratio`
    have hnum_le :
        2 * (Cb.bchksM n k₁ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₁ e + 1 / 2) * ((e : ℝ) / n) * ρ₁ ≤
        2 * (Cb.bchksM n k₂ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) * ρ₂ := by
      have hp5 : (Cb.bchksM n k₁ e + 1 / 2) ^ 5 ≤ (Cb.bchksM n k₂ e + 1 / 2) ^ 5 :=
        pow_le_pow_left₀ (le_of_lt hm1_pos) hm_add_le 5
      have hterm :
          3 * (Cb.bchksM n k₁ e + 1 / 2) * ((e : ℝ) / n) * ρ₁ ≤
          3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) * ρ₂ := by
        have h1 : 3 * (Cb.bchksM n k₁ e + 1 / 2) * ((e : ℝ) / n) ≤
            3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) := by
          have hen : 0 ≤ (e : ℝ) / (n : ℝ) := div_nonneg heR (le_of_lt hnR)
          nlinarith
        have h2 : 0 ≤ 3 * (Cb.bchksM n k₁ e + 1 / 2) * ((e : ℝ) / n) := by
          have hen : 0 ≤ (e : ℝ) / (n : ℝ) := div_nonneg heR (le_of_lt hnR)
          nlinarith
        exact mul_le_mul h1 hρ_le (le_of_lt hρ₁_pos) (le_trans h2 h1)
      linarith
    have hden_eq : 3 * (ρ₂ * Real.sqrt ρ₂) = (ratio * Real.sqrt ratio) * (3 * (ρ₁ * Real.sqrt ρ₁)) := by
      rw [hsqrt_ρ₂, hρ₂_eq]; ring
    have hden1_pos : 0 < 3 * (ρ₁ * Real.sqrt ρ₁) := by positivity
    have hcancel :
        (ratio * Real.sqrt ratio) *
          ((2 * (Cb.bchksM n k₂ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) * ρ₂) /
            (3 * (ρ₂ * Real.sqrt ρ₂)) * n) =
        (2 * (Cb.bchksM n k₂ e + 1 / 2) ^ 5 + 3 * (Cb.bchksM n k₂ e + 1 / 2) * ((e : ℝ) / n) * ρ₂) /
          (3 * (ρ₁ * Real.sqrt ρ₁)) * n := by
      rw [hden_eq]
      have hr_ne : ratio * Real.sqrt ratio ≠ 0 := ne_of_gt (mul_pos hratio_pos hsqrt_ratio_pos)
      field_simp
    rw [hcancel]
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hnum_le (le_of_lt hden1_pos)) (le_of_lt hnR)
  · -- Term 2: `(m₁ + 1/2) / √ρ₁ ≤ √ratio * ((m₂ + 1/2) / √ρ₂) ≤ (ratio * √ratio) * ((m₂ + 1/2) / √ρ₂)`
    have hstep1 :
        (Cb.bchksM n k₁ e + 1 / 2) / Real.sqrt ρ₁ ≤
        Real.sqrt ratio * ((Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₂) := by
      rw [hsqrt_ρ₂]
      have hsr_ne : Real.sqrt ratio ≠ 0 := ne_of_gt hsqrt_ratio_pos
      have heq : Real.sqrt ratio * ((Cb.bchksM n k₂ e + 1 / 2) / (Real.sqrt ratio * Real.sqrt ρ₁)) =
          (Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₁ := by
        field_simp
      rw [heq]
      exact div_le_div_of_nonneg_right hm_add_le (le_of_lt hsqrt_ρ₁_pos)
    have hstep2 :
        Real.sqrt ratio * ((Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₂) ≤
        (ratio * Real.sqrt ratio) * ((Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₂) := by
      have hpos : 0 ≤ (Cb.bchksM n k₂ e + 1 / 2) / Real.sqrt ρ₂ := by positivity
      have hsr_le : Real.sqrt ratio ≤ ratio * Real.sqrt ratio := by
        nlinarith
      exact mul_le_mul_of_nonneg_right hsr_le hpos
    exact le_trans hstep1 hstep2

/-! ## 3. Codeword Subspace Embedding & Upstream `BCHKS46At` / `foldErr_ix` at `r = 0` -/

/-- **Theorem 7 (`onRS_zero_blinding_embeds`):**
Every zero-blinding RS codeword (degree `< ℓ`) is a codeword of the blinded RS code
(degree `< ℓ + r`). -/
theorem onRS_zero_blinding_embeds {K : Type} [Field K] {n l r : ℕ}
    (x : Fin n → K) (u : Fin n → K) (A : Finset (Fin n))
    (h : Cb.OnRS x (l - 1) u A) :
    Cb.OnRS x (r + l - 1) u A := by
  rcases h with ⟨p, hdeg, heval⟩
  refine ⟨p, lt_of_lt_of_le hdeg ?_, heval⟩
  exact_mod_cast (by omega : l - 1 + 1 ≤ r + l - 1 + 1)

/-- **Theorem 8 (`bchks46_zero_blinding`):**
Directly instantiates upstream `Cb.Gl.bchks46At` (Goldilocks base field `Cb.Gl.F` and
cubic extension `Cb.Gl.E`) at zero blinding (`r = 0`, degree bound `k = ℓ - 1`) for EVERY
radius `e` valid under any blinded RS code `(n, ℓ + r)` below the Johnson radius — with
zero assumption `r > 0`! -/
theorem bchks46_zero_blinding {n l r e : ℕ} (x : Fin n → Cb.Gl.F)
    (hinj : Function.Injective x) (hl : 1 < l) (he : 0 < e)
    (hJ_zk : n * (r + l - 1) < (n - e) ^ 2)
    (u₀ u₁ : Fin n → Cb.Gl.E) :
    (cnt (fun z : Cb.Gl.E => ∃ A : Finset (Fin n), n ≤ A.card + e ∧
      Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) (l - 1) (fun j => u₀ j + z * u₁ j) A ∧
      ¬ (Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) (l - 1) u₀ A ∧
         Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) (l - 1) u₁ A)) : ℝ) ≤
      Cb.bchksBound n (l - 1) e := by
  have hk_pos : 0 < l - 1 := by omega
  have hJ_nz : n * (l - 1) < (n - e) ^ 2 :=
    lt_of_le_of_lt (Nat.mul_le_mul_left n (by omega : l - 1 ≤ r + l - 1)) hJ_zk
  exact Cb.Gl.bchks46At n (l - 1) e x hinj hk_pos he hJ_nz u₀ u₁

/-- **Theorem 9 (`foldErr_ix_zero_blinding`):**
Directly instantiates upstream `Cb.Bridge.foldErr_ix` (`Johnson/Bridge/FoldErrIx.lean:51`)
on `dropBlinding C` (`r = 0`), proving that the bad-fold-point bound for a committed table
in FlashProve's `LinBinding` / `LdIx` folding holds with `r = 0` for every ZK-valid Johnson
radius `e'`, with list size `listMax (2 ^ C.a) (2 ^ C.a - C.l + 1) e' ≤ listMax (2 ^ C.a) (2 ^ C.a - (C.r + C.l) + 1) e'`! -/
theorem foldErr_ix_zero_blinding (C : Fmt.M1.Code) {J : Type} [Fintype J]
    (X : Cb.LdIx OnBytes.Slice.GE (Fin (2 ^ C.a)) (Fin (0 + C.l)) J)
    (e' : ℕ) (ha : C.a ≤ 32) (hl : 1 < C.l) (hr : C.r + C.l ≤ 2 ^ C.a)
    (hG : X.G = OnBytes.Slice.genOf (dropBlinding C)) (he : 0 < e') (hle : e' ≤ X.eM)
    (hM : X.eM < 2 ^ C.a - (C.r + C.l) + 1)
    (hJ_zk : Cb.InJohnson (2 ^ C.a) (2 ^ C.a - (C.r + C.l) + 1) e')
    (f : X.Row → Fin (2 ^ C.a) → OnBytes.Slice.GE) (rec : X.Rec) (hc : ¬ X.Coll f rec.1) :
    cnt (X.Bad f rec e') ≤
      X.v * ⌊Cb.bchksBound (2 ^ C.a) (C.l - 1) e'⌋₊ * Fintype.card OnBytes.Slice.GE ^ (X.v - 1) +
        Cb.listMax (2 ^ C.a) (2 ^ C.a - C.l + 1) e' *
          (X.v * Fintype.card OnBytes.Slice.GE ^ (X.v - 1)) := by
  have hk' : 0 < (dropBlinding C).r + (dropBlinding C).l - 1 := by simp [dropBlinding]; omega
  have hr' : (dropBlinding C).r + (dropBlinding C).l ≤ 2 ^ (dropBlinding C).a := by
    simp [dropBlinding]; omega
  have hM' : X.eM < 2 ^ (dropBlinding C).a - ((dropBlinding C).r + (dropBlinding C).l) + 1 := by
    simp [dropBlinding]; omega
  have hJ' : Cb.InJohnson (2 ^ (dropBlinding C).a)
      (2 ^ (dropBlinding C).a - ((dropBlinding C).r + (dropBlinding C).l) + 1) e' := by
    simp only [dropBlinding_a, dropBlinding_r, dropBlinding_l, Nat.zero_add]
    exact inJohnson_zero_blinding hJ_zk
  simpa [dropBlinding] using
    Cb.Bridge.foldErr_ix (dropBlinding C) X e' ha hk' hr' hG he hle hM' hJ' f rec hc

end StarkLensBridge.NonZk
