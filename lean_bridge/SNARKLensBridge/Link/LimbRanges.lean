-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
SNARKLensBridge/Link/LimbRanges.lean:
Mechanically bridges upstream FlashProve's 2-limb & 5-limb integer tensor range laws
(`IntegerModel/Model.lean`, `IntegerModel/Readable/Facts.lean`) and `SNARKLens.LimbInt8`
(`TWO_LIMB_MIN/MAX`, `FOUR_LIMB_MIN/MAX`, `matmul_2x2_i64_exact`, `matmul_4x2_i64_exact_cap65536`)
into the exact `B_max` no-wrap hypotheses required by `SNARKLens.Tap` (`2 * B_max < p`) and
`SNARKLens.Steer` (256-slot cumulative residual injection `256 * 2^28 = 2^36 < 547,599,908,735`),
with concrete certifications for Llama-3-8B (`d = 4096, f = 14336, L = 32, K = 256`) and
70B-class (`d = 8192, f = 28672, L = 80, K = 256`) models!

Zero `sorry`, zero custom axioms, zero `native_decide`.
-/
import IntegerModel.Model
import IntegerModel.Readable.Facts
import SNARKLens.Tap
import SNARKLens.Steer
import SNARKLens.LimbInt8

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace SNARKLensBridge.Link

open IntegerTransformer SNARKLens

/-! ## 1. Upstream Clamped Activation & Attention Wire Bounds (`|a|, |m|, |o| ≤ 2047`) -/

/-- Exact identity between upstream `IntegerTransformer.activationBound` and SNARKLens's wired
`MI_TAP` site bounds (`0: a`, `1: m`, `2: o`) and `MI_MAX_ABS_A`. -/
theorem upstream_activationBound_eq_tap :
    IntegerTransformer.activationBound = (SNARKLens.TapSiteId.residAttnIn.defaultMaxAbsWire : Int) ∧
    IntegerTransformer.activationBound = (SNARKLens.TapSiteId.residMlpIn.defaultMaxAbsWire : Int) ∧
    IntegerTransformer.activationBound = (SNARKLens.TapSiteId.attnOut.defaultMaxAbsWire : Int) ∧
    IntegerTransformer.activationBound = (SNARKLens.MI_MAX_ABS_A : Int) := by
  decide

/-- **Theorem 1 (`rmsNorm_out_abs_le_2047`):**
Every entry of upstream `IntegerTransformer.rmsNorm`'s output (both pre-attention `a` and pre-FFN
`m`) is strictly bounded in `[-2047, 2047]`, mechanically discharging `SNARKLens.Tap`'s `hw`
hypothesis for sites `0 (residAttnIn)` and `1 (residMlpIn)`! -/
theorem rmsNorm_out_abs_le_2047 (bits shift : Nat) (eps : Int) (x : IntegerVector) (j : Nat) :
    -(2047 : Int) ≤ (rmsNorm bits shift eps x).out.entry j ∧
    (rmsNorm bits shift eps x).out.entry j ≤ 2047 := by
  by_cases hj : j < (rmsNorm bits shift eps x).out.size
  · rw [entry_inside _ j hj]
    have heq : (rmsNorm bits shift eps x).out[j]'hj =
        clamp ((rmsNorm bits shift eps x).quotient[j]'(by
          simpa [rmsNorm] using hj)) activationBound := by
      simp [rmsNorm]
    rw [heq]
    have h := clamp_spec ((rmsNorm bits shift eps x).quotient[j]'(by
      simpa [rmsNorm] using hj)) activationBound (by decide)
    exact ⟨h.1, h.2.1⟩
  · rw [entry_outside _ j hj]
    change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
    omega

private theorem sumOver_weighted_bounds {n : Nat} {w v : Nat → Int} {B : Int}
    (hw : ∀ j, j < n → 0 ≤ w j)
    (hv : ∀ j, j < n → -B ≤ v j ∧ v j ≤ B) :
    -(B * sumOver n w) ≤ sumOver n (fun j => w j * v j) ∧
    sumOver n (fun j => w j * v j) ≤ B * sumOver n w := by
  induction n with
  | zero =>
    simp [sumOver]
  | succ k ih =>
    simp only [sumOver]
    have hprev := ih (fun j hj => hw j (Nat.lt_succ_of_lt hj))
                     (fun j hj => hv j (Nat.lt_succ_of_lt hj))
    have hwk : 0 ≤ w k := hw k (Nat.lt_succ_self k)
    have hvk := hv k (Nat.lt_succ_self k)
    have hvk1 := hvk.1
    have hvk2 := hvk.2
    have hmul1 : w k * (-B) ≤ w k * v k := Int.mul_le_mul_of_nonneg_left hvk1 hwk
    have hmul2 : w k * v k ≤ w k * B := Int.mul_le_mul_of_nonneg_left hvk2 hwk
    rw [Int.mul_add]
    have hcomm : w k * B = B * w k := Int.mul_comm _ _
    have hcommNeg : w k * (-B) = -(B * w k) := by rw [Int.mul_neg, hcomm]
    omega

/-- Helper: given non-negative weights `e_j ≥ 0` with `total = ∑ e_j > 0` and entries `|v_j| ≤ 2047`,
the rounded weighted average `(2 * acc + total) / (2 * total)` stays inside `[-2047, 2047]`. -/
theorem roundedWeightedAvg_abs_le_2047 {n : Nat} {e v : Nat → Int}
    (he : ∀ j, j < n → 0 ≤ e j)
    (htot : 0 < sumOver n e)
    (hv : ∀ j, j < n → -(2047 : Int) ≤ v j ∧ v j ≤ 2047) :
    let total := sumOver n e
    let acc := sumOver n (fun j => e j * v j)
    (-(2047 : Int) ≤ (2 * acc + total) / (2 * total) ∧
      (2 * acc + total) / (2 * total) ≤ 2047) := by
  dsimp only
  have hwb := sumOver_weighted_bounds (B := 2047) he hv
  have hlo := hwb.1
  have hhi := hwb.2
  let total := sumOver n e
  let acc := sumOver n (fun j => e j * v j)
  change -(2047 : Int) ≤ (2 * acc + total) / (2 * total) ∧
         (2 * acc + total) / (2 * total) ≤ 2047
  have hden_pos : (0 : Int) < 2 * total := by omega
  have hden_ne : 2 * total ≠ 0 := Int.ne_of_gt hden_pos
  have hdiv_le : (2 * acc + total) / (2 * total) * (2 * total) ≤ 2 * acc + total :=
    Int.ediv_mul_le (2 * acc + total) hden_ne
  have hdiv_gt : 2 * acc + total < ((2 * acc + total) / (2 * total) + 1) * (2 * total) :=
    Int.lt_ediv_add_one_mul_self (2 * acc + total) hden_pos
  constructor
  · by_cases hlt : -(2047 : Int) ≤ (2 * acc + total) / (2 * total)
    · exact hlt
    · exfalso
      have hle : (2 * acc + total) / (2 * total) + 1 ≤ -2047 := by omega
      have hmul := Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt hden_pos)
      omega
  · by_cases hgt : (2 * acc + total) / (2 * total) ≤ 2047
    · exact hgt
    · exfalso
      have hge : 2047 + 1 ≤ (2 * acc + total) / (2 * total) := by omega
      have hmul := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hden_pos)
      omega

/-- **Theorem 2a (`projections_value_abs_le_2047`):**
Directly on upstream `IntegerTransformer.projections` (`IntegerModel/Model.lean:357`):
every entry of `(projections s p tables w t a).value` is clamped to `[-2047, 2047]`. -/
theorem projections_value_abs_le_2047 (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (t : Nat) (a : IntegerVector) (k : Nat) :
    -(2047 : Int) ≤ (projections s p tables w t a).value.entry k ∧
    (projections s p tables w t a).value.entry k ≤ 2047 := by
  unfold projections
  dsimp only
  by_cases hk : k < ((product a w.value s.keyValueWidth).map (fun e => roundShift e p.valueShift)
      |>.map (fun e => clamp e activationBound)).size
  · rw [entry_inside _ k hk, Array.getElem_map]
    have h := clamp_spec (((product a w.value s.keyValueWidth).map
      (fun e => roundShift e p.valueShift))[k]'(by simpa [Array.size_map] using hk)) activationBound
      (by decide)
    exact ⟨h.1, h.2.1⟩
  · rw [entry_outside _ k hk]
    change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
    omega

private theorem sumOver_pos_of_nonneg_and_mem_pos {n j0 : Nat} {f : Nat → Int}
    (hf : ∀ j, j < n → 0 ≤ f j) (hj0 : j0 < n) (hpos : 0 < f j0) :
    0 < sumOver n f := by
  induction n with
  | zero => omega
  | succ k ih =>
    simp only [sumOver]
    by_cases hlt : j0 < k
    · have h1 := ih (fun j hj => hf j (Nat.lt_succ_of_lt hj)) hlt
      have h2 := hf k (Nat.lt_succ_self k)
      omega
    · have heq : j0 = k := by omega
      have hsum_nonneg : 0 ≤ sumOver k f := by
        have haux : ∀ m, (∀ j, j < m → 0 ≤ f j) → 0 ≤ sumOver m f := by
          intro m
          induction m with
          | zero => intro _; simp [sumOver]
          | succ r ihr =>
            intro hr
            simp only [sumOver]
            have h1 := ihr (fun j hj => hr j (Nat.lt_succ_of_lt hj))
            have h2 := hr r (Nat.lt_succ_self r)
            omega
        exact haux k (fun j hj => hf j (Nat.lt_succ_of_lt hj))
      rw [← heq] at hsum_nonneg ⊢
      omega

/-- **Theorem 2b (`attendHead_out_abs_le_2047`):**
Directly on upstream `IntegerTransformer.attendHead` (`IntegerModel/Model.lean:382-398`):
whenever `tables.exponential` is non-empty, has positive entry 0, and is entrywise non-negative
(all discharged by `wellFormed`), and every `projected.entry j` (`j ≤ i`) has clamped values in
`[-2047, 2047]`, EVERY output entry `(attendHead s p tables projected i h).out.entry c` lies in
`[-2047, 2047]`! -/
theorem attendHead_out_abs_le_2047 (s : Settings) (p : LayerSettings) (tables : Tables)
    (projected : Array Projections) (i h c : Nat)
    (hExpSize : 0 < tables.exponential.size)
    (hExp0 : 0 < tables.exponential.entry 0)
    (hExpNonneg : ∀ k, k < tables.exponential.size → 0 ≤ tables.exponential.entry k)
    (hVal : ∀ j, j ≤ i → ∀ k,
      -(2047 : Int) ≤ (projected.entry j).value.entry k ∧
      (projected.entry j).value.entry k ≤ 2047) :
    -(2047 : Int) ≤ (attendHead s p tables projected i h).out.entry c ∧
    (attendHead s p tables projected i h).out.entry c ≤ 2047 := by
  unfold attendHead
  dsimp only
  let dh := s.headDim
  let g := h / (s.queryHeads / s.keyValueHeads)
  let scores := tabulate (i + 1) fun j =>
    sumOver dh fun c' =>
      (projected.entry i).query.entry (h * dh + c') * (projected.entry j).key.entry (g * dh + c')
  let top := maxUpTo (fun j => scores.entry j) i
  let distances := scores.map fun sj => (top - sj) / 2 ^ p.softmaxShift
  let exponentials := distances.map fun (u : Int) =>
    if u < tables.exponential.size then tables.exponential.entry u.toNat else 0
  let total := sumOver (i + 1) fun j => exponentials.entry j
  let mix := tabulate dh fun c' =>
    sumOver (i + 1) fun j => exponentials.entry j * (projected.entry j).value.entry (g * dh + c')
  let out := mix.map fun acc => (2 * acc + total) / (2 * total)
  change -(2047 : Int) ≤ out.entry c ∧ out.entry c ≤ 2047
  have hScSz : scores.size = i + 1 := size_tabulate (i + 1) _
  have hDistSz : distances.size = i + 1 := by
    show (scores.map _).size = i + 1
    rw [Array.size_map, hScSz]
  have hExpArrSz : exponentials.size = i + 1 := by
    show (distances.map _).size = i + 1
    rw [Array.size_map, hDistSz]
  have hExpEntryNonneg : ∀ j, j < i + 1 → 0 ≤ exponentials.entry j := by
    intro j hj
    have hj' : j < exponentials.size := by rw [hExpArrSz]; exact hj
    rw [entry_inside exponentials j hj']
    show 0 ≤ (distances.map fun (u : Int) =>
      if u < tables.exponential.size then tables.exponential.entry u.toNat else 0)[j]'hj'
    rw [Array.getElem_map]
    split
    · rename_i hlt
      by_cases hnat : distances[j].toNat < tables.exponential.size
      · exact hExpNonneg _ hnat
      · rw [entry_outside tables.exponential _ hnat]
        exact Int.le_refl 0
    · exact Int.le_refl 0
  have hMax := maxUpTo_spec (fun j => scores.entry j) i
  rcases hMax.2 with ⟨j0, hj0_le, hj0_eq⟩
  have hj0_lt : j0 < i + 1 := by omega
  have hj0_sc : j0 < scores.size := by rw [hScSz]; exact hj0_lt
  have hj0_dist : j0 < distances.size := by rw [hDistSz]; exact hj0_lt
  have hj0_exp : j0 < exponentials.size := by rw [hExpArrSz]; exact hj0_lt
  have hDist0 : distances[j0]'hj0_dist = 0 := by
    show (scores.map fun sj => (top - sj) / 2 ^ p.softmaxShift)[j0]'hj0_dist = 0
    rw [Array.getElem_map]
    have hsc_eq : scores[j0]'hj0_sc = top := by
      rw [← entry_inside scores j0 hj0_sc]; exact hj0_eq
    rw [hsc_eq, Int.sub_self, Int.zero_ediv]
  have hExpJ0 : exponentials.entry j0 = tables.exponential.entry 0 := by
    rw [entry_inside exponentials j0 hj0_exp]
    show (distances.map fun (u : Int) =>
      if u < tables.exponential.size then tables.exponential.entry u.toNat else 0)[j0]'hj0_exp = _
    rw [Array.getElem_map, hDist0]
    have hlt0 : (0 : Int) < (tables.exponential.size : Int) := by omega
    rw [if_pos hlt0]
    rfl
  have hTotPos : 0 < total := by
    apply sumOver_pos_of_nonneg_and_mem_pos hExpEntryNonneg hj0_lt
    rw [hExpJ0]; exact hExp0
  have hMixSz : mix.size = dh := size_tabulate dh _
  have hOutSz : out.size = dh := by
    show (mix.map _).size = dh
    rw [Array.size_map, hMixSz]
  by_cases hc : c < out.size
  · have hc_dh : c < dh := by rw [← hOutSz]; exact hc
    have hc_mix : c < mix.size := by rw [hMixSz]; exact hc_dh
    rw [entry_inside out c hc]
    show -(2047 : Int) ≤ (mix.map fun acc => (2 * acc + total) / (2 * total))[c]'hc ∧
      (mix.map fun acc => (2 * acc + total) / (2 * total))[c]'hc ≤ 2047
    rw [Array.getElem_map]
    have hmix_c : mix[c]'hc_mix =
        sumOver (i + 1) (fun j => exponentials.entry j * (projected.entry j).value.entry (g * dh + c)) := by
      rw [← entry_inside mix c hc_mix]
      exact tabulate_read dh _ c hc_dh
    rw [hmix_c]
    exact roundedWeightedAvg_abs_le_2047 hExpEntryNonneg hTotPos
      (fun j hj => hVal j (by omega) (g * dh + c))
  · rw [entry_outside out c hc]
    change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
    omega

/-- **Theorem 2c (`attention_mixed_abs_le_2047`):**
Directly on upstream `IntegerTransformer.attention` (`IntegerModel/Model.lean:413-422`):
under `wellFormed s tables weights = true`, EVERY entry of `(attention s p tables w x).mixed`
(MI_TAP site `2: attnOut / o`) lies strictly in `[-2047, 2047]`, mechanically discharging
`SNARKLens.Tap`'s `hw` hypothesis with ZERO free-function abstractions! -/
theorem attention_mixed_abs_le_2047 (s : Settings) (p : LayerSettings) (tables : Tables)
    (weights : Weights) (w : LayerWeights) (x : Matrix)
    (hwf : wellFormed s tables weights = true) (i j : Nat) :
    -(2047 : Int) ≤ ((attention s p tables w x).mixed.entry i).entry j ∧
    ((attention s p tables w x).mixed.entry i).entry j ≤ 2047 := by
  have hExpBits :
      0 < tables.exponential.size ∧
      0 < tables.exponential.entry 0 ∧
      tables.exponential.all (fun e => decide (0 ≤ e)) = true := by
    unfold wellFormed at hwf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hwf
    exact ⟨hwf.1.1.1.1.1.1.1.1.1.2, hwf.1.1.1.1.1.1.1.1.2, hwf.1.1.1.1.1.1.1.2⟩
  have hExpSize : 0 < tables.exponential.size := hExpBits.1
  have hExp0 : 0 < tables.exponential.entry 0 := hExpBits.2.1
  have hExpNonneg : ∀ k, k < tables.exponential.size → 0 ≤ tables.exponential.entry k := by
    intro k hk
    have hall := hExpBits.2.2
    rw [Array.all_eq_true] at hall
    have hdec := hall k hk
    rw [decide_eq_true_eq] at hdec
    rw [entry_inside tables.exponential k hk]
    exact hdec
  unfold attention
  dsimp only
  let norm := x.map fun row => rmsNorm p.attentionBits p.attentionShift p.attentionEps row
  let projected := tabulate x.size fun t => projections s p tables w t (norm.entry t).out
  let heads := tabulate x.size fun i' => tabulate s.queryHeads fun h => attendHead s p tables projected i' h
  let mixed := tabulate x.size fun i' => tabulate s.queryWidth fun j' =>
    ((heads.entry i').entry (j' / s.headDim)).out.entry (j' % s.headDim)
  change -(2047 : Int) ≤ (mixed.entry i).entry j ∧ (mixed.entry i).entry j ≤ 2047
  have hValAll : ∀ t k, -(2047 : Int) ≤ (projected.entry t).value.entry k ∧
      (projected.entry t).value.entry k ≤ 2047 := by
    intro t k
    by_cases ht : t < x.size
    · rw [tabulate_read x.size _ t ht]
      exact projections_value_abs_le_2047 s p tables w t (norm.entry t).out k
    · have ht' : ¬ t < projected.size := by rw [size_tabulate]; exact ht
      rw [entry_outside projected t ht']
      change -(2047 : Int) ≤ (#[] : IntegerVector).entry k ∧ (#[] : IntegerVector).entry k ≤ 2047
      rw [entry_outside #[] k (by simp)]
      change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
      omega
  by_cases hi : i < x.size
  · rw [tabulate_read x.size _ i hi]
    by_cases hj : j < s.queryWidth
    · rw [tabulate_read s.queryWidth _ j hj]
      rw [tabulate_read x.size _ i hi]
      by_cases hh : j / s.headDim < s.queryHeads
      · rw [tabulate_read s.queryHeads _ (j / s.headDim) hh]
        exact attendHead_out_abs_le_2047 s p tables projected i (j / s.headDim) (j % s.headDim)
          hExpSize hExp0 hExpNonneg (fun t _ k => hValAll t k)
      · have hh' : ¬ j / s.headDim < (tabulate s.queryHeads fun h => attendHead s p tables projected i h).size := by
          rw [size_tabulate]; exact hh
        rw [entry_outside _ (j / s.headDim) hh']
        change -(2047 : Int) ≤ (#[] : IntegerVector).entry (j % s.headDim) ∧
          (#[] : IntegerVector).entry (j % s.headDim) ≤ 2047
        rw [entry_outside #[] _ (by simp)]
        change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
        omega
    · have hj' : ¬ j < (tabulate s.queryWidth fun j' =>
          ((heads.entry i).entry (j' / s.headDim)).out.entry (j' % s.headDim)).size := by
        rw [size_tabulate]; exact hj
      rw [entry_outside _ j hj']
      change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
      omega
  · have hi' : ¬ i < mixed.size := by rw [size_tabulate]; exact hi
    rw [entry_outside mixed i hi']
    change -(2047 : Int) ≤ (#[] : IntegerVector).entry j ∧ (#[] : IntegerVector).entry j ≤ 2047
    rw [entry_outside #[] j (by simp)]
    change -(2047 : Int) ≤ (0 : Int) ∧ (0 : Int) ≤ 2047
    omega

/-- **Theorem 3 (`upstream_wired_site_tap_nowrap`):**
For ANY `G_g`-wired tap site (`0: a`, `1: m`, `2: o` where `max_abs_wire = 2047`), any site
dimension `siteDim ≤ MI_TAP_MAX_DIM = 32768`, and any basis bound `S_v ≤ MI_TAP_MAX_ABS_V = 32767`:
`tapBMax siteDim S_v 2047 ≤ MI_TAP_MAX_BMAX = 2^48` AND `2 * tapBMax siteDim S_v 2047 < GOLDILOCKS_P`! -/
theorem upstream_wired_site_tap_nowrap {siteDim S_v : Nat}
    (hd : siteDim ≤ SNARKLens.MI_TAP_MAX_DIM)
    (hv : S_v ≤ SNARKLens.MI_TAP_MAX_ABS_V) :
    SNARKLens.tapBMax siteDim S_v 2047 ≤ SNARKLens.MI_TAP_MAX_BMAX ∧
    2 * SNARKLens.tapBMax siteDim S_v 2047 < SNARKLens.GOLDILOCKS_P :=
  SNARKLens.tap_bmax_nowrap_of_dims hd hv (by decide)

/-! ## 2. Upstream Condition 8, 5-Limb Residual Bounds, & 256-Slot Steer Injection -/

/-- **Theorem 4 (`five_limb_residual_lt_condition8`):**
Precise relationship between the prover's 5-limb balanced base-256 bound (`MI_STEER_5LIMB_BOUND =
547,599,908,735`), upstream `IntegerTransformer` Condition 8 (`2^39 = 549,755,813,888`), and
unguarded 5-byte balanced base-256 (`551,911,719,040` when top limb `b_4 = -128`):
- **Implication direction**: `|x| ≤ MI_STEER_5LIMB_BOUND` **implies** Condition 8 (`|x| < 2^39`),
  NOT vice versa (gap of `2,155,905,153`).
- Even under unguarded 5-limb `b_4 = -128` (`|x| ≤ 551,911,719,040`), the 3-term residual
  difference `x_steered - x_old - q` satisfies `2 * 3 * 551,911,719,040 < GOLDILOCKS_P`
  (zero Goldilocks field wrap!). -/
theorem five_limb_residual_lt_condition8 :
    (SNARKLens.MI_STEER_5LIMB_BOUND : Int) < 2 ^ 39 ∧
    (2 ^ 39 : Int) < 551911719040 ∧
    2 * (2 ^ 39 : Nat) < SNARKLens.GOLDILOCKS_P ∧
    2 * (3 * 2 ^ 39 : Nat) < SNARKLens.GOLDILOCKS_P ∧
    2 * (3 * 551911719040 : Nat) < SNARKLens.GOLDILOCKS_P ∧
    SNARKLens.FOUR_LIMB_MAX = (SNARKLens.MI_STEER_4LIMB_BOUND : Int) := by
  decide

/-- **Theorem 5 (`residual_diff_of_5limb_bounds`):**
If `x_steered`, `x_old`, and `q` each obey the 5-limb balanced base-256 residual stream bound
(`|·| ≤ 547,599,908,735`), then the implied residual delta `Delta_prov = x_steered - x_old - q`
satisfies `|Delta_prov| ≤ MI_STEER_RESIDUAL_DIFF_BOUND` (discharging `hprov_bd` in
`SNARKLens.Steer`) and `2 * MI_STEER_RESIDUAL_DIFF_BOUND < GOLDILOCKS_P`! -/
theorem residual_diff_of_5limb_bounds {xSteered xOld q : Int}
    (hs : -(SNARKLens.MI_STEER_5LIMB_BOUND : Int) ≤ xSteered ∧
          xSteered ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : Int))
    (ho : -(SNARKLens.MI_STEER_5LIMB_BOUND : Int) ≤ xOld ∧
          xOld ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : Int))
    (hq : -(SNARKLens.MI_STEER_5LIMB_BOUND : Int) ≤ q ∧
          q ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : Int)) :
    -(SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ xSteered - xOld - q ∧
    xSteered - xOld - q ≤ (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ∧
    2 * SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND < SNARKLens.GOLDILOCKS_P := by
  have hdef : (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) =
      3 * (SNARKLens.MI_STEER_5LIMB_BOUND : Int) := by decide
  have hnw : 2 * SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND < SNARKLens.GOLDILOCKS_P := by decide
  omega

/-- **Theorem 6 (`cumulative_256_slot_steer_fits_5limb`):**
Adding up to `W ≤ 256` maximal `MI_STEER` slots (each `|Delta_k| ≤ 2^28`, total `≤ 256 * 2^28 = 2^36`)
to any 4-limb residual `x_old` and 4-limb block output `q` ALWAYS stays strictly inside the
5-limb residual bound `547,599,908,735 < 2^39` with >7× headroom! -/
theorem cumulative_256_slot_steer_fits_5limb {xOld q deltaTotal : Int}
    (ho : -(SNARKLens.MI_STEER_4LIMB_BOUND : Int) ≤ xOld ∧
          xOld ≤ (SNARKLens.MI_STEER_4LIMB_BOUND : Int))
    (hq : -(SNARKLens.MI_STEER_4LIMB_BOUND : Int) ≤ q ∧
          q ≤ (SNARKLens.MI_STEER_4LIMB_BOUND : Int))
    (hd : -(SNARKLens.MI_STEER_MAX_TOTAL_DELTA : Int) ≤ deltaTotal ∧
          deltaTotal ≤ (SNARKLens.MI_STEER_MAX_TOTAL_DELTA : Int)) :
    256 * SNARKLens.MI_STEER_MAX_DELTA = 2 ^ 36 ∧
    2 ^ 36 < SNARKLens.MI_STEER_5LIMB_BOUND ∧
    -(SNARKLens.MI_STEER_5LIMB_BOUND : Int) ≤ xOld + q + deltaTotal ∧
    xOld + q + deltaTotal ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : Int) ∧
    -(2 ^ 39 : Int) < xOld + q + deltaTotal ∧
    xOld + q + deltaTotal < (2 ^ 39 : Int) := by
  have hconst :
      256 * SNARKLens.MI_STEER_MAX_DELTA = 2 ^ 36 ∧
      2 ^ 36 < SNARKLens.MI_STEER_5LIMB_BOUND ∧
      2 * SNARKLens.MI_STEER_4LIMB_BOUND + SNARKLens.MI_STEER_MAX_TOTAL_DELTA <
        SNARKLens.MI_STEER_5LIMB_BOUND ∧
      (SNARKLens.MI_STEER_5LIMB_BOUND : Int) < 2 ^ 39 := by
    decide
  refine ⟨hconst.1, hconst.2.1, ?_, ?_, ?_, ?_⟩ <;> omega

/-! ## 3. Exact `SNARKLens.LimbInt8` Serving-Parity Bridge -/

/-- Upstream 12-bit clamped activations (`|a| ≤ 2047`) and 13-bit weights (`|w| ≤ 4095`) fit
strictly inside `SNARKLens.LimbInt8`'s 2-limb code contract `[TWO_LIMB_MIN, TWO_LIMB_MAX]`. -/
theorem two_limb_contains_upstream_bounds :
    SNARKLens.TWO_LIMB_MIN ≤ -(2047 : Int) ∧ (2047 : Int) ≤ SNARKLens.TWO_LIMB_MAX ∧
    SNARKLens.TWO_LIMB_MIN ≤ -(4095 : Int) ∧ (4095 : Int) ≤ SNARKLens.TWO_LIMB_MAX ∧
    SNARKLens.TWO_LIMB_MIN = -32768 ∧ SNARKLens.TWO_LIMB_MAX = 32639 := by
  decide

/-- **Theorem 7 (`limbInt8_2x2_exact_on_upstream_clamped`):**
Mechanically links upstream 12-bit clamped activations (`|x_k| ≤ 2047`, from `rmsNorm_out_abs_le_2047`
or `attendHead_out_entry_abs_le_2047`) and 13-bit integer weights (`|w_k| ≤ 4095`) into
`SNARKLens.matmul_2x2_i64_exact`: for every inner dimension `K ≤ MAX_EXACT_K = 65536`,
all 4 limb `Int32` dot products stay in `inI32`, all `Int64` recombination steps stay in `inI64`,
and the Limb-INT8 GEMM equals `dotInt x w` bit-for-bit! -/
theorem limbInt8_2x2_exact_on_upstream_clamped {K : Nat} (hK : K ≤ SNARKLens.MAX_EXACT_K)
    (x w : Fin K → Int)
    (hx : ∀ k, -(2047 : Int) ≤ x k ∧ x k ≤ 2047)
    (hw : ∀ k, -(4095 : Int) ≤ w k ∧ w k ≤ 4095) :
    let x0 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (x k)).1
    let x1 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (x k)).2
    let w0 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (w k)).1
    let w1 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (w k)).2
    let a00 := SNARKLens.dotInt x0 w0
    let a01 := SNARKLens.dotInt x0 w1
    let a10 := SNARKLens.dotInt x1 w0
    let a11 := SNARKLens.dotInt x1 w1
    SNARKLens.inI32 a00 ∧ SNARKLens.inI32 a01 ∧ SNARKLens.inI32 a10 ∧ SNARKLens.inI32 a11 ∧
    SNARKLens.recombine2x2I64NoOverflow (SNARKLens.wrapI32 a00) (SNARKLens.wrapI32 a01)
      (SNARKLens.wrapI32 a10) (SNARKLens.wrapI32 a11) 0 ∧
    SNARKLens.recombine2x2I64 (SNARKLens.wrapI32 a00) (SNARKLens.wrapI32 a01)
      (SNARKLens.wrapI32 a10) (SNARKLens.wrapI32 a11) 0 =
      SNARKLens.dotInt x w := by
  have hK131 : K ≤ SNARKLens.MAX_I32_DOT_K := by
    have hcap : SNARKLens.MAX_EXACT_K ≤ SNARKLens.MAX_I32_DOT_K := by decide
    omega
  have hx2 : ∀ k, SNARKLens.TWO_LIMB_MIN ≤ x k ∧ x k ≤ SNARKLens.TWO_LIMB_MAX := by
    intro k; have := hx k; have := two_limb_contains_upstream_bounds; omega
  have hw2 : ∀ k, SNARKLens.TWO_LIMB_MIN ≤ w k ∧ w k ≤ SNARKLens.TWO_LIMB_MAX := by
    intro k; have := hw k; have := two_limb_contains_upstream_bounds; omega
  have h := SNARKLens.matmul_2x2_i64_exact hK131 x w 0 hx2 hw2 (by decide)
  simpa using h

/-- **Theorem 8 (`limbInt8_4x2_exact_on_downSum_product`):**
Bridges 4-limb balanced base-256 FFN `downSum` intermediate products `s[j] * u[j]`
(`FOUR_LIMB_MIN ≤ x_k ≤ FOUR_LIMB_MAX`, enforcing `b3 ∈ [-127, 127]` — note `IntegerModel/Model.lean:456-458`
computes `downSum` on `s ⊙ u × W_d`, NOT on the residual stream) and 13-bit down-projection weights
(`|w_k| ≤ 4095`) into `SNARKLens.matmul_4x2_i64_exact_cap65536`! -/
theorem limbInt8_4x2_exact_on_downSum_product {K : Nat} (hK : K ≤ SNARKLens.MAX_EXACT_K)
    (x w : Fin K → Int)
    (hx : ∀ k, SNARKLens.FOUR_LIMB_MIN ≤ x k ∧ x k ≤ SNARKLens.FOUR_LIMB_MAX)
    (hw : ∀ k, -(4095 : Int) ≤ w k ∧ w k ≤ 4095) :
    let x0 := fun k => SNARKLens.wrapI8 (SNARKLens.split4 (x k)).1
    let x1 := fun k => SNARKLens.wrapI8 (SNARKLens.split4 (x k)).2.1
    let x2 := fun k => SNARKLens.wrapI8 (SNARKLens.split4 (x k)).2.2.1
    let x3 := fun k => SNARKLens.wrapI8 (SNARKLens.split4 (x k)).2.2.2
    let w0 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (w k)).1
    let w1 := fun k => SNARKLens.wrapI8 (SNARKLens.split2 (w k)).2
    SNARKLens.recombine4x2I64
      (SNARKLens.wrapI32 (SNARKLens.dotInt x0 w0)) (SNARKLens.wrapI32 (SNARKLens.dotInt x0 w1))
      (SNARKLens.wrapI32 (SNARKLens.dotInt x1 w0)) (SNARKLens.wrapI32 (SNARKLens.dotInt x1 w1))
      (SNARKLens.wrapI32 (SNARKLens.dotInt x2 w0)) (SNARKLens.wrapI32 (SNARKLens.dotInt x2 w1))
      (SNARKLens.wrapI32 (SNARKLens.dotInt x3 w0)) (SNARKLens.wrapI32 (SNARKLens.dotInt x3 w1)) 0 =
      SNARKLens.dotInt x w := by
  have hw2 : ∀ k, SNARKLens.TWO_LIMB_MIN ≤ w k ∧ w k ≤ SNARKLens.TWO_LIMB_MAX := by
    intro k; have := hw k; have := two_limb_contains_upstream_bounds; omega
  have h := SNARKLens.matmul_4x2_i64_exact_cap65536 hK x w 0 hx hw2 (by decide)
  simpa using h.2.2.2.2.2.2.2.2.2.2.1

/-! ## 4. Concrete Model Certifications: Llama-3-8B & 70B-Class -/

/-- **Certified Llama-3-8B Limb & No-Wrap Bounds**
(`d = 4096, f = 14336, L = 32, K = 256` slots):
certifies `MI_TAP` no-wrap on both residual (`d = 4096`, `|wire| ≤ 2047`) and MLP (`f = 14336`,
`|wire| ≤ 4095`) sites at max 16-bit basis `S_v = 32767`, `LimbInt8` exact matmuls (`4096, 14336 ≤ 65536`),
and 256-slot cumulative `MI_STEER` injection inside the 5-limb bound `547,599,908,735 < 2^39`! -/
theorem llama3_8b_limb_ranges_cert :
    -- Residual & attention sites (d = 4096, max_abs_wire = 2047, max S_v = 32767)
    4096 ≤ SNARKLens.MI_TAP_MAX_DIM ∧
    SNARKLens.tapBMax 4096 32767 2047 ≤ SNARKLens.MI_TAP_MAX_BMAX ∧
    2 * SNARKLens.tapBMax 4096 32767 2047 < SNARKLens.GOLDILOCKS_P ∧
    -- MLP sites (f = 14336, max_abs_wire = 4095, max S_v = 32767)
    14336 ≤ SNARKLens.MI_TAP_MAX_DIM ∧
    SNARKLens.tapBMax 14336 32767 4095 ≤ SNARKLens.MI_TAP_MAX_BMAX ∧
    2 * SNARKLens.tapBMax 14336 32767 4095 < SNARKLens.GOLDILOCKS_P ∧
    -- Exact Limb-INT8 GEMM inner dimensions
    4096 ≤ SNARKLens.MAX_EXACT_K ∧
    14336 ≤ SNARKLens.MAX_EXACT_K ∧
    -- 32 layers = 8 four-layer groups (L = 32)
    32 = 8 * 4 ∧
    -- 256-slot cumulative MI_STEER residual injection fits in 5-limb bound < 2^39
    256 ≤ SNARKLens.MI_STEER_MAX_SLOTS ∧
    256 * SNARKLens.MI_STEER_MAX_DELTA = 2 ^ 36 ∧
    2 ^ 36 < SNARKLens.MI_STEER_5LIMB_BOUND ∧
    2 * SNARKLens.MI_STEER_4LIMB_BOUND + 256 * SNARKLens.MI_STEER_MAX_DELTA <
      SNARKLens.MI_STEER_5LIMB_BOUND ∧
    (SNARKLens.MI_STEER_5LIMB_BOUND : Int) < 2 ^ 39 ∧
    2 * SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND < SNARKLens.GOLDILOCKS_P := by
  decide

/-- **Certified 70B-Class Limb & No-Wrap Bounds**
(`d = 8192, f = 28672, L = 80, K = 256` slots):
certifies `MI_TAP` no-wrap on both residual (`d = 8192`, `|wire| ≤ 2047`) and MLP (`f = 28672`,
`|wire| ≤ 4095`) sites at max 16-bit basis `S_v = 32767`, `LimbInt8` exact matmuls (`8192, 28672 ≤ 65536`),
80 layers (`20 × 4`-layer groups), and 256-slot cumulative `MI_STEER` injection inside `547,599,908,735`! -/
theorem llama70b_limb_ranges_cert :
    -- Residual & attention sites (d = 8192, max_abs_wire = 2047, max S_v = 32767)
    8192 ≤ SNARKLens.MI_TAP_MAX_DIM ∧
    SNARKLens.tapBMax 8192 32767 2047 ≤ SNARKLens.MI_TAP_MAX_BMAX ∧
    2 * SNARKLens.tapBMax 8192 32767 2047 < SNARKLens.GOLDILOCKS_P ∧
    -- MLP sites (f = 28672, max_abs_wire = 4095, max S_v = 32767)
    28672 ≤ SNARKLens.MI_TAP_MAX_DIM ∧
    SNARKLens.tapBMax 28672 32767 4095 ≤ SNARKLens.MI_TAP_MAX_BMAX ∧
    2 * SNARKLens.tapBMax 28672 32767 4095 < SNARKLens.GOLDILOCKS_P ∧
    -- Exact Limb-INT8 GEMM inner dimensions
    8192 ≤ SNARKLens.MAX_EXACT_K ∧
    28672 ≤ SNARKLens.MAX_EXACT_K ∧
    -- 80 layers = 20 four-layer groups (L = 80)
    80 = 20 * 4 ∧
    -- 256-slot cumulative MI_STEER residual injection fits in 5-limb bound < 2^39
    256 ≤ SNARKLens.MI_STEER_MAX_SLOTS ∧
    256 * SNARKLens.MI_STEER_MAX_DELTA = 2 ^ 36 ∧
    2 ^ 36 < SNARKLens.MI_STEER_5LIMB_BOUND ∧
    2 * SNARKLens.MI_STEER_4LIMB_BOUND + 256 * SNARKLens.MI_STEER_MAX_DELTA <
      SNARKLens.MI_STEER_5LIMB_BOUND ∧
    (SNARKLens.MI_STEER_5LIMB_BOUND : Int) < 2 ^ 39 ∧
    2 * SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND < SNARKLens.GOLDILOCKS_P := by
  decide

end SNARKLensBridge.Link
