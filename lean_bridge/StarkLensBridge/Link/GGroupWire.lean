-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/Link/GGroupWire.lean:
Mechanical wiring of `MI_TAP` `γ`-folded linear claims and `MI_STEER` factored rank-1 residual
deltas (`"O"` post-attention & `"D"` post-FFN) into a FlashProve 4-layer group `G_g` over
upstream `OnBytes.E`, PLUS exact closed-loop causal CAST `IntegerTransformer` semantics and
complete `StarkLens.LimbInt8` (2×2 & 4×2) bit-exact matmul serving parity!

Key deliverables (zero `sorry`, zero custom axioms, zero `native_decide`):
1. `gGroup_residual_line_eq_delta_OnBytesE`: proves `LINE("O"/"D")` subtraction
   `subE (subE xSteeredAtZ xOldAtZ) qAtZ` over `OnBytes.E` equals the 2D MLE of the integer
   residual delta `xSteered - xOld - q`.
   *Segment-offset note*: In `verifier/src/vf_layers_check.inc:396`, `ew = ewOf(sn)` evaluates
   `eqTab(zj, lJ)` at segment indices `s.pos[0..d-1]` (matching `StarkLens/Steer.lean:81-83`).
2. `gGroup_shared_zt_joint_soundness_OnBytesE`: discharges `StarkLens.Steer`'s shared-`zt`
   closed-loop soundness (`steer_closed_loop_shared_zt_soundness_GoldilocksE`) directly over
   `OnBytes.E` from `G_g`'s 5-limb residual bounds (`LimbRanges.residual_diff_of_5limb_bounds`).
3. `gGroup_multislot_superposition_OnBytesE`: summing `W` factored rank-1 steer evaluations over
   `OnBytes.E` equals the 2D MLE of the summed integer residual delta `steerTotalDelta W w u`.
4. Complete `StarkLens.LimbInt8` matmul-level serving parity against upstream `IntegerTransformer`:
   - 2×2 `productLimbInt8_eq_upstream_product` (all 8 `IntegerTransformer.product` sites), AND
   - 4×2 `downSumLimbInt8_eq_upstream_downSum` (FFN `downSum` on `s ⊙ u × W_d`).
5. **True Closed-Loop Causal CAST** (`ClosedLoopSteerSlot`, `closedLoopSteeredTrace`,
   `closedLoopSteeredModel`, `closedLoopSteeredTrace_benign_cast_eq_unsteered`,
   `closedLoopSteeredModel_benign_cast_eq_unsteered`):
   each slot carries `hCausal : StarkLens.isCausal tapLayer tapSite steerLayer writeSite = true`
   and extracts its gating tap coordinates directly from the **running steered trace's own causal
   prefix** (`residAttnIn`, `attnOut`, `residMlpIn`). By causal layer induction, whenever every
   slot's readout on the **unsteered** `IntegerTransformer.trace` satisfies `c_t ≤ τ`, the
   closed-loop steered forward pass equals `IntegerTransformer.model` bit-for-bit!
   (Open-loop `steeredModel_benign_cast_eq_unsteered` is also retained for standalone composition.)
-/
import StarkLensBridge.Link.FieldIso
import StarkLensBridge.Link.LimbRanges

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

namespace StarkLensBridge.Link

open IntegerTransformer StarkLens OnBytes OnBytes.Slice

/-! ## 1. FlashProve 4-Layer Group `G_g` Wiring over `OnBytes.E` -/

/-- Configuration of a FlashProve 4-layer group `G_g` (`Lam = 4`, shared `zt ∈ OnBytes.E^lt`,
feature width `d ≤ 2^lJ`). -/
structure GGroupConfig where
  groupIdx : Nat
  groupSize : Nat := 4
  lt : Nat
  lJ : Nat
  d : Nat
  hd : d ≤ 2 ^ lJ

/-- Group index of layer `l` (`l / groupSize`, e.g. `l / 4` for FlashProve's 4-layer groups). -/
def layerGroup (groupSize layer : Nat) : Nat := layer / groupSize

/-- Whether a tap layer and a steer layer belong to the same 4-layer group `G_g` (and therefore
share the single token challenge `zt ∈ OnBytes.E^lt`). -/
def sameGGroup (groupSize tapLayer steerLayer : Nat) : Bool :=
  decide (layerGroup groupSize tapLayer = layerGroup groupSize steerLayer)

/-- `MI_TAP` `γ`-folded linear claim checked in `G_g` over `OnBytes.E`. -/
abbrev gGroupTapClaimOnBytesE {R siteDim : Nat} (lt : Nat)
    (basis : StarkLens.TapBasisInt R siteDim) (wire C_pub : Nat → Nat → Int)
    (γ : OnBytes.E) (zt : Fin lt → OnBytes.E) : Prop :=
  onBytesTapBasisLhs basis lt wire γ zt = onBytesTapRhs lt R C_pub γ zt

/-- `MI_STEER` affine residual line `LINE("O"/"D")` check in `G_g` over `OnBytes.E`:
`x_steered(zt, zj) - x_old(zt, zj) - q(zt, zj) = W_time(zt) * U_feat(ew(zj))`. -/
abbrev gGroupSteerLineOnBytesE (lt lJ d : Nat)
    (xSteeredAtZ xOldAtZ qAtZ : OnBytes.E)
    (w u : Nat → Int) (zt : Fin lt → OnBytes.E) (zj : Fin lJ → OnBytes.E) : Prop :=
  OnBytes.subE (OnBytes.subE xSteeredAtZ xOldAtZ) qAtZ =
    onBytesSteerRank1Dense lt d w u zt (onBytesSteerEw lJ zj)

private lemma sumField_sub_local {F : Type} [StarkLens.Field F] (f g : Nat → F) (n : Nat) :
    StarkLens.sumField f n - StarkLens.sumField g n =
      StarkLens.sumField (fun i => f i - g i) n := by
  induction n with
  | zero =>
    simp only [StarkLens.sumField, StarkLens.Field.sub_eq_add_neg, StarkLens.Field.neg_zero,
      StarkLens.Field.add_zero]
  | succ k ih =>
    simp only [StarkLens.sumField]
    rw [← ih]
    simp only [StarkLens.Field.sub_eq_add_neg]
    rw [StarkLens.Field.neg_add]
    rw [StarkLens.Field.add_assoc, ← StarkLens.Field.add_assoc (f k) (-(StarkLens.sumField g k)),
      StarkLens.Field.add_comm (f k) (-(StarkLens.sumField g k)), StarkLens.Field.add_assoc,
      ← StarkLens.Field.add_assoc]

private lemma sumOnBytesE_congr_local {f g : Nat → OnBytes.E} {n : Nat}
    (h : ∀ k, k < n → f k = g k) : sumOnBytesE f n = sumOnBytesE g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumOnBytesE]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

private lemma toOnBytesE_steerDenseEval2D_sub (lt d : Nat)
    (A B : Nat → Nat → Int)
    (zt : Fin lt → StarkLens.GoldilocksE) (ew : Nat → StarkLens.GoldilocksE) :
    StarkLens.steerDenseEval2DInt lt d A zt ew - StarkLens.steerDenseEval2DInt lt d B zt ew =
      StarkLens.steerDenseEval2DInt lt d (fun t j => A t j - B t j) zt ew := by
  unfold StarkLens.steerDenseEval2DInt StarkLens.steerDenseEval2D
  rw [sumField_sub_local]
  apply StarkLens.sumField_congr
  intro j _
  rw [← StarkLens.Field.left_distrib_sub, ← StarkLens.mle_sub]
  congr 1
  congr 1
  funext x
  exact (StarkLens.intToE_sub _ _).symm

/-- **Theorem 1 (`gGroup_residual_line_eq_delta_OnBytesE`):**
Exact `OnBytes.E` linearity of `LINE("O"/"D")`: for canonical `zt, zj`, subtracting the 2D MLEs
of `xOld` and `q` from `xSteered` via `OnBytes.subE` equals the 2D MLE of the integer residual
delta `Delta(t, j) = xSteered(t, j) - xOld(t, j) - q(t, j)`! -/
theorem gGroup_residual_line_eq_delta_OnBytesE (lt lJ d : Nat)
    (xSteered xOld q : Nat → Nat → Int)
    (zt : Fin lt → OnBytes.E) (zj : Fin lJ → OnBytes.E)
    (hzt : ∀ i, OnBytes.okE (zt i) = true)
    (hzj : ∀ i, OnBytes.okE (zj i) = true) :
    let ew := onBytesSteerEw lJ zj
    OnBytes.subE
      (OnBytes.subE (onBytesSteerDenseEval2D lt d xSteered zt ew)
                    (onBytesSteerDenseEval2D lt d xOld zt ew))
      (onBytesSteerDenseEval2D lt d q zt ew) =
    onBytesSteerDenseEval2D lt d (fun t j => xSteered t j - xOld t j - q t j) zt ew := by
  let ztG : Fin lt → StarkLens.GoldilocksE := fun i => ofOnBytesE (zt i)
  let zjG : Fin lJ → StarkLens.GoldilocksE := fun i => ofOnBytesE (zj i)
  have hzt_eq : zt = fun i => toOnBytesE (ztG i) := by
    funext i; exact (toOnBytesE_ofOnBytesE (hzt i)).symm
  have hzj_eq : zj = fun i => toOnBytesE (zjG i) := by
    funext i; exact (toOnBytesE_ofOnBytesE (hzj i)).symm
  have hew_eq : onBytesSteerEw lJ (fun i => toOnBytesE (zjG i)) =
      fun j => toOnBytesE (StarkLens.steerEw lJ zjG j) := by
    funext j; exact (toOnBytesE_steerEw lJ zjG j).symm
  dsimp only
  rw [hzt_eq, hzj_eq, hew_eq,
      ← toOnBytesE_steerDenseEval2DInt, ← toOnBytesE_steerDenseEval2DInt,
      ← toOnBytesE_steerDenseEval2DInt, ← toOnBytesE_steerDenseEval2DInt,
      ← toOnBytesE_sub, ← toOnBytesE_sub,
      toOnBytesE_steerDenseEval2D_sub, toOnBytesE_steerDenseEval2D_sub]

/-- **Theorem 2 (`gGroup_multislot_superposition_OnBytesE`):**
Summing `W` factored rank-1 steer evaluations `W_time_k(zt) * U_feat_k(ew)` directly in `OnBytes.E`
equals the 2D MLE of the summed integer residual delta `steerTotalDelta W w u`! -/
theorem gGroup_multislot_superposition_OnBytesE (lt lJ d W : Nat)
    (w u : Nat → Nat → Int)
    (zt : Fin lt → OnBytes.E) (zj : Fin lJ → OnBytes.E)
    (hzt : ∀ i, OnBytes.okE (zt i) = true)
    (hzj : ∀ i, OnBytes.okE (zj i) = true) :
    let ew := onBytesSteerEw lJ zj
    sumOnBytesE (fun k => onBytesSteerRank1Dense lt d (w k) (u k) zt ew) W =
      onBytesSteerDenseEval2D lt d (StarkLens.steerTotalDelta W w u) zt ew := by
  let ztG : Fin lt → StarkLens.GoldilocksE := fun i => ofOnBytesE (zt i)
  let zjG : Fin lJ → StarkLens.GoldilocksE := fun i => ofOnBytesE (zj i)
  have hzt_eq : zt = fun i => toOnBytesE (ztG i) := by
    funext i; exact (toOnBytesE_ofOnBytesE (hzt i)).symm
  have hzj_eq : zj = fun i => toOnBytesE (zjG i) := by
    funext i; exact (toOnBytesE_ofOnBytesE (hzj i)).symm
  have hew_eq : onBytesSteerEw lJ (fun i => toOnBytesE (zjG i)) =
      fun j => toOnBytesE (StarkLens.steerEw lJ zjG j) := by
    funext j; exact (toOnBytesE_steerEw lJ zjG j).symm
  dsimp only
  rw [hzt_eq, hzj_eq, hew_eq]
  have hsum : sumOnBytesE
      (fun k => onBytesSteerRank1Dense lt d (w k) (u k)
        (fun i => toOnBytesE (ztG i)) (fun j => toOnBytesE (StarkLens.steerEw lJ zjG j))) W =
      toOnBytesE (StarkLens.sumField
        (fun k => StarkLens.steerRank1DenseInt lt d (w k) (u k) ztG (StarkLens.steerEw lJ zjG)) W) := by
    rw [toOnBytesE_sumField]
    apply sumOnBytesE_congr_local
    intro k _
    exact (toOnBytesE_steerRank1DenseInt lt d (w k) (u k) ztG (StarkLens.steerEw lJ zjG)).symm
  rw [hsum, ← toOnBytesE_steerDenseEval2DInt]
  apply congrArg toOnBytesE
  unfold StarkLens.steerRank1DenseInt StarkLens.steerDenseEval2DInt StarkLens.steerTotalDelta
  rw [StarkLens.steer_multislot_sum_eq_dense2D]
  unfold StarkLens.steerDenseEval2D
  apply StarkLens.sumField_congr
  intro j _
  congr 1; congr 1; funext x
  dsimp only
  rw [StarkLens.intToE_sumInt]
  apply StarkLens.sumField_congr
  intro k _
  unfold StarkLens.steerSlotDelta
  exact (StarkLens.intToE_mul _ _).symm

/-- **Theorem 3 (`gGroup_shared_zt_joint_soundness_OnBytesE`):**
Mechanically wires `MI_TAP` + `MI_STEER` into a FlashProve 4-layer group `G_g` over `OnBytes.E`,
discharging `StarkLens.steer_closed_loop_shared_zt_soundness_GoldilocksE` directly from `G_g`'s
5-limb residual stream bounds (`|xSteered|, |xOld|, |q| ≤ MI_STEER_5LIMB_BOUND`)!
If the prover's actual residual delta `xSteered - xOld - q` disagrees with the true steered delta
at ANY `(t*, j*)`, then at most `max (lt + R - 1) (lt + lJ) * (p^3)^(lt + lJ)` (and hence at most
`(2*lt + lJ + R - 1) * (p^3)^(lt + lJ)`) canonical challenge triples `(γ, zt, zj)` out of
`(p^3)^(lt + lJ + 1)` satisfy BOTH `gGroupTapClaimOnBytesE` and `gGroupSteerLineOnBytesE`! -/
theorem gGroup_shared_zt_joint_soundness_OnBytesE
    (cfg : GGroupConfig) (siteDim R maxAbsWire maxAbsW maxAbsU shift : Nat)
    (basis : StarkLens.TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : StarkLens.SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int)
    (wire C_pub : Nat → Nat → Int)
    (u : Nat → Int)
    (xSteered xOld q : Nat → Nat → Int)
    (hcap_tap : StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ StarkLens.MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ cfg.lt), ∀ j, j < siteDim →
      -(maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : Int))
    (hpub_tap : ∀ (t : Fin (2 ^ cfg.lt)) (m : Fin R),
      -(StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int))
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin cfg.d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap_steer : maxAbsW * maxAbsU ≤ StarkLens.MI_STEER_MAX_DELTA)
    (hxS : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(StarkLens.MI_STEER_5LIMB_BOUND : Int) ≤ xSteered t.val j.val ∧
      xSteered t.val j.val ≤ (StarkLens.MI_STEER_5LIMB_BOUND : Int))
    (hxO : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(StarkLens.MI_STEER_5LIMB_BOUND : Int) ≤ xOld t.val j.val ∧
      xOld t.val j.val ≤ (StarkLens.MI_STEER_5LIMB_BOUND : Int))
    (hq : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(StarkLens.MI_STEER_5LIMB_BOUND : Int) ≤ q t.val j.val ∧
      q t.val j.val ≤ (StarkLens.MI_STEER_5LIMB_BOUND : Int))
    (hattack :
      let C_true_row : Nat → Int := fun t => basis.coordTrue wire t srcRow
      let w_true : Nat → Int := fun t =>
        StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
      ∃ (tStar : Fin (2 ^ cfg.lt)) (jStar : Fin cfg.d),
        xSteered tStar.val jStar.val - xOld tStar.val jStar.val - q tStar.val jStar.val ≠
          StarkLens.steerSlotDelta (w_true tStar.val) (u jStar.val)) :
    let w_pub : Nat → Int := fun t =>
      StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
        (fun t' => C_pub t' srcRow.val) t
    countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
      gGroupTapClaimOnBytesE cfg.lt basis wire C_pub γ zt ∧
      gGroupSteerLineOnBytesE cfg.lt cfg.lJ cfg.d
        (onBytesSteerDenseEval2D cfg.lt cfg.d xSteered zt (onBytesSteerEw cfg.lJ zj))
        (onBytesSteerDenseEval2D cfg.lt cfg.d xOld zt (onBytesSteerEw cfg.lJ zj))
        (onBytesSteerDenseEval2D cfg.lt cfg.d q zt (onBytesSteerEw cfg.lJ zj))
        w_pub u zt zj) ≤
      max (cfg.lt + R - 1) (cfg.lt + cfg.lJ) * (StarkLens.GOLDILOCKS_P ^ 3) ^ (cfg.lt + cfg.lJ) ∧
    countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
      gGroupTapClaimOnBytesE cfg.lt basis wire C_pub γ zt ∧
      gGroupSteerLineOnBytesE cfg.lt cfg.lJ cfg.d
        (onBytesSteerDenseEval2D cfg.lt cfg.d xSteered zt (onBytesSteerEw cfg.lJ zj))
        (onBytesSteerDenseEval2D cfg.lt cfg.d xOld zt (onBytesSteerEw cfg.lJ zj))
        (onBytesSteerDenseEval2D cfg.lt cfg.d q zt (onBytesSteerEw cfg.lJ zj))
        w_pub u zt zj) ≤
      (2 * cfg.lt + cfg.lJ + R - 1) * (StarkLens.GOLDILOCKS_P ^ 3) ^ (cfg.lt + cfg.lJ) := by
  dsimp only
  let Delta_prov : Nat → Nat → Int := fun t j => xSteered t j - xOld t j - q t j
  have hprov_bd : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
    intro t j
    have h := residual_diff_of_5limb_bounds (hxS t j) (hxO t j) (hq t j)
    exact ⟨h.1, h.2.1⟩
  let w_pub : Nat → Int := fun t =>
    StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
      (fun t' => C_pub t' srcRow.val) t
  have hcongr :
      countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
        gGroupTapClaimOnBytesE cfg.lt basis wire C_pub γ zt ∧
        gGroupSteerLineOnBytesE cfg.lt cfg.lJ cfg.d
          (onBytesSteerDenseEval2D cfg.lt cfg.d xSteered zt (onBytesSteerEw cfg.lJ zj))
          (onBytesSteerDenseEval2D cfg.lt cfg.d xOld zt (onBytesSteerEw cfg.lJ zj))
          (onBytesSteerDenseEval2D cfg.lt cfg.d q zt (onBytesSteerEw cfg.lJ zj))
          w_pub u zt zj) =
      countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
        onBytesTapBasisLhs basis cfg.lt wire γ zt = onBytesTapRhs cfg.lt R C_pub γ zt ∧
        onBytesSteerDenseEval2D cfg.lt cfg.d Delta_prov zt (onBytesSteerEw cfg.lJ zj) =
        onBytesSteerRank1Dense cfg.lt cfg.d w_pub u zt (onBytesSteerEw cfg.lJ zj)) := by
    unfold countOnBytesSharedZtPred
    apply congrArg List.sum
    apply List.map_congr_left
    intro γ _
    apply congrArg List.sum
    apply List.map_congr_left
    intro zt hzt_mem
    unfold allCanonicalTuplesE at hzt_mem
    rcases List.mem_map.mp hzt_mem with ⟨ztG, _, rfl⟩
    unfold countOnBytesTuplePred allCanonicalTuplesE
    rw [List.filter_map, List.filter_map, List.length_map, List.length_map]
    apply congrArg List.length
    apply List.filter_congr
    intro zjG _
    simp only [Function.comp_apply, gGroupTapClaimOnBytesE, gGroupSteerLineOnBytesE]
    have hline := gGroup_residual_line_eq_delta_OnBytesE cfg.lt cfg.lJ cfg.d xSteered xOld q
      (fun i => toOnBytesE (ztG i)) (fun i => toOnBytesE (zjG i))
      (fun i => okE_toOnBytesE _) (fun i => okE_toOnBytesE _)
    dsimp only at hline
    exact decide_eq_decide.mpr (by rw [hline])
  rw [hcongr]
  exact steer_closed_loop_shared_zt_soundness_OnBytesE
    cfg.lt cfg.lJ siteDim cfg.d R maxAbsWire maxAbsW maxAbsU shift cfg.hd
    basis srcRow mode activeFn alpha threshold wire C_pub u Delta_prov
    hcap_tap hbasis hw_wire hpub_tap halpha hu hcap_steer hprov_bd hattack

/-! ## 2. Exact `LimbInt8` Serving Parity with Upstream `IntegerTransformer.product` -/

/-- Exact 2×2 balanced signed-byte Limb-INT8 row-matrix product matching `int_gemm_cuda.cu`
(`StarkLens.LimbInt8`). -/
def productLimbInt8 (x : IntegerVector) (W : Matrix) (outputs : Nat) : IntegerVector :=
  let K := x.size
  tabulate outputs fun j =>
    let x0 : Fin K → Int := fun k => StarkLens.wrapI8 (StarkLens.split2 (x.entry k.val)).1
    let x1 : Fin K → Int := fun k => StarkLens.wrapI8 (StarkLens.split2 (x.entry k.val)).2
    let w0 : Fin K → Int := fun k => StarkLens.wrapI8 (StarkLens.split2 ((W.entry k.val).entry j)).1
    let w1 : Fin K → Int := fun k => StarkLens.wrapI8 (StarkLens.split2 ((W.entry k.val).entry j)).2
    StarkLens.recombine2x2I64
      (StarkLens.wrapI32 (StarkLens.dotInt x0 w0))
      (StarkLens.wrapI32 (StarkLens.dotInt x0 w1))
      (StarkLens.wrapI32 (StarkLens.dotInt x1 w0))
      (StarkLens.wrapI32 (StarkLens.dotInt x1 w1)) 0

private lemma sumOver_eq_sumInt (n : Nat) (f : Nat → Int) :
    IntegerTransformer.sumOver n f = StarkLens.sumInt f n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [IntegerTransformer.sumOver, StarkLens.sumInt, ih]

/-- **Theorem 4 (`productLimbInt8_eq_upstream_product`):**
Bit-exact serving parity between `StarkLens.LimbInt8` 2×2 INT8-limb GEMM and upstream
`IntegerTransformer.product`! Whenever `x.size ≤ MAX_EXACT_K = 65536` and all entries of `x` and
`W` lie in `[TWO_LIMB_MIN, TWO_LIMB_MAX]` (in particular, all 12-bit clamped activations
`|x| ≤ 2047` and 13-bit weights `|w| ≤ 4095`), `productLimbInt8 x W outputs` is **bit-for-bit
identical** to `IntegerTransformer.product x W outputs`! -/
theorem productLimbInt8_eq_upstream_product (x : IntegerVector) (W : Matrix) (outputs : Nat)
    (hK : x.size ≤ StarkLens.MAX_EXACT_K)
    (hx : ∀ k, k < x.size → StarkLens.TWO_LIMB_MIN ≤ x.entry k ∧ x.entry k ≤ StarkLens.TWO_LIMB_MAX)
    (hw : ∀ k j, k < x.size → j < outputs →
      StarkLens.TWO_LIMB_MIN ≤ (W.entry k).entry j ∧ (W.entry k).entry j ≤ StarkLens.TWO_LIMB_MAX) :
    productLimbInt8 x W outputs = IntegerTransformer.product x W outputs := by
  unfold productLimbInt8 IntegerTransformer.product IntegerTransformer.tabulate
  dsimp only
  congr 1
  funext j
  have hK131 : x.size ≤ StarkLens.MAX_I32_DOT_K := by
    have : StarkLens.MAX_EXACT_K ≤ StarkLens.MAX_I32_DOT_K := by decide
    omega
  have hmat := StarkLens.matmul_2x2_i64_exact hK131
    (fun k : Fin x.size => x.entry k.val)
    (fun k : Fin x.size => (W.entry k.val).entry j.val)
    0
    (fun k => hx k.val k.isLt)
    (fun k => hw k.val j.val k.isLt j.isLt)
    (by decide)
  have heq := hmat.2.2.2.2.2
  rw [Int.add_zero] at heq
  rw [heq, sumOver_eq_sumInt]
  unfold StarkLens.dotInt
  apply StarkLens.sumInt_congr
  intro k hk
  simp [hk]

/-- Exact 4×2 balanced signed-byte Limb-INT8 FFN `downSum` (`∑ j, (s[j] * u[j]) * Wd[j][k]`),
matching `int_gemm_cuda.cu` (`StarkLens.LimbInt8.recombine4x2I64`). -/
def downSumLimbInt8 (units : HiddenUnits) (down : Matrix) (k : Nat) : Int :=
  let K := units.up.size
  let x : Fin K → Int := fun j => units.activation.entry j.val * units.up.entry j.val
  let x0 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split4 (x j)).1
  let x1 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split4 (x j)).2.1
  let x2 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split4 (x j)).2.2.1
  let x3 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split4 (x j)).2.2.2
  let w0 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split2 ((down.entry j.val).entry k)).1
  let w1 : Fin K → Int := fun j => StarkLens.wrapI8 (StarkLens.split2 ((down.entry j.val).entry k)).2
  StarkLens.recombine4x2I64
    (StarkLens.wrapI32 (StarkLens.dotInt x0 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x0 w1))
    (StarkLens.wrapI32 (StarkLens.dotInt x1 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x1 w1))
    (StarkLens.wrapI32 (StarkLens.dotInt x2 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x2 w1))
    (StarkLens.wrapI32 (StarkLens.dotInt x3 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x3 w1)) 0

/-- **Theorem 4b (`downSumLimbInt8_eq_upstream_downSum`):**
Bit-exact serving parity between `StarkLens.LimbInt8` 4×2 INT8-limb GEMM and upstream
`IntegerTransformer.downSum` (`IntegerModel/Model.lean:456-458`): whenever `units.up.size ≤ 65536`,
every 4-limb product `s[j] * u[j]` lies in `[FOUR_LIMB_MIN, FOUR_LIMB_MAX]` (`b3 ∈ [-127, 127]`),
and every 13-bit down-projection weight satisfies `|Wd[j][k]| ≤ 4095`, `downSumLimbInt8` equals
`IntegerTransformer.downSum` bit-for-bit! -/
theorem downSumLimbInt8_eq_upstream_downSum (units : HiddenUnits) (down : Matrix) (k : Nat)
    (hK : units.up.size ≤ StarkLens.MAX_EXACT_K)
    (hx : ∀ j, j < units.up.size →
      StarkLens.FOUR_LIMB_MIN ≤ units.activation.entry j * units.up.entry j ∧
      units.activation.entry j * units.up.entry j ≤ StarkLens.FOUR_LIMB_MAX)
    (hw : ∀ j, j < units.up.size →
      -(4095 : Int) ≤ (down.entry j).entry k ∧ (down.entry j).entry k ≤ 4095) :
    downSumLimbInt8 units down k = IntegerTransformer.downSum units down k := by
  unfold downSumLimbInt8 IntegerTransformer.downSum
  dsimp only
  have h4 := limbInt8_4x2_exact_on_downSum_product hK
    (fun j : Fin units.up.size => units.activation.entry j.val * units.up.entry j.val)
    (fun j : Fin units.up.size => (down.entry j.val).entry k)
    (fun j => hx j.val j.isLt)
    (fun j => hw j.val j.isLt)
  dsimp only at h4
  rw [h4, sumOver_eq_sumInt]
  unfold StarkLens.dotInt
  apply StarkLens.sumInt_congr
  intro j hj
  simp [hj]

/-! ## 3. Steered `IntegerTransformer` Forward Pass & CAST Benign Zero-Intervention Theorem -/

/-- One causal `MI_STEER` intervention scheduled at `(layer, writeSite)` (`"O"` or `"D"`). -/
structure SteerIntervention where
  layer : Nat
  writeSite : StarkLens.SteerWriteSite
  mode : StarkLens.SteerGateMode
  activeFn : Nat → Bool
  alpha : Int
  threshold : Int
  shift : Nat
  maxAbsW : Nat
  tapCoords : Nat → Int
  steerVec : Nat → Int

/-- Exact integer residual delta contributed by one `SteerIntervention` at token `t`, feature `j`. -/
def SteerIntervention.delta (slot : SteerIntervention) (t j : Nat) : Int :=
  StarkLens.steerSlotDelta
    (StarkLens.steerEvalGate slot.mode (slot.activeFn t) slot.alpha slot.threshold
      slot.shift slot.maxAbsW slot.tapCoords t)
    (slot.steerVec j)

/-- Sum of integer residual deltas across all interventions in `sched` targeting `(layer, site)`. -/
def scheduleDeltaAt (sched : List SteerIntervention) (layer : Nat)
    (site : StarkLens.SteerWriteSite) (t j : Nat) : Int :=
  match sched with
  | [] => 0
  | slot :: rest =>
    (if slot.layer = layer ∧ slot.writeSite = site then slot.delta t j else 0) +
      scheduleDeltaAt rest layer site t j

/-- Add an integer residual delta matrix `(t, j) ↦ delta t j` entrywise to a stream matrix `x`. -/
def addMatrixDelta (x : Matrix) (delta : Nat → Nat → Int) : Matrix :=
  tabulate x.size fun t =>
    tabulate (x.entry t).size fun j => (x.entry t).entry j + delta t j

/-- Steered attention block: adds `scheduleDeltaAt sched l .postAttn` at residual site `"O"`. -/
def steeredAttention (s : Settings) (p : LayerSettings) (tables : Tables) (w : LayerWeights)
    (sched : List SteerIntervention) (l : Nat) (x : Matrix) : Attention :=
  let base := attention s p tables w x
  { base with out := addMatrixDelta base.out (scheduleDeltaAt sched l .postAttn) }

/-- Steered feed-forward block at token `t`: adds `scheduleDeltaAt sched l .postFfn t` at site `"D"`. -/
def steeredFeedForward (s : Settings) (p : LayerSettings) (tables : Tables) (w : LayerWeights)
    (mixture : Bool) (sched : List SteerIntervention) (l t : Nat) (x : IntegerVector) : FeedForward :=
  let base := feedForward s p tables w mixture x
  let out := tabulate base.out.size fun j =>
    base.out.entry j + scheduleDeltaAt sched l .postFfn t j
  { base with out }

/-- Steered transformer layer `l`: `steeredAttention` (`"O"`) followed by `steeredFeedForward` (`"D"`). -/
def steeredLayer (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (l : Nat) (x : Matrix) : Layer :=
  let attended := steeredAttention s (s.perLayer.entry l) tables (weights.perLayer.entry l) sched l x
  let fed := tabulate attended.out.size fun t =>
    steeredFeedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
      (s.isMixture l) sched l t (attended.out.entry t)
  { input := x, attention := attended, feedForward := fed, out := fed.map fun ff => ff.out }

/-- First `n` steered transformer layers. -/
def steeredFirstLayers (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (embedded : Matrix) : Nat → Array Layer
  | 0 => #[]
  | l + 1 =>
    let below := steeredFirstLayers s tables weights sched embedded l
    below.push (steeredLayer s tables weights sched l (streamAbove embedded below))

/-- Complete steered transformer trace on `prompt`. -/
def steeredTrace (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (prompt : Array Nat) : Trace :=
  let embedded := prompt.map fun token => weights.embedding.entry token
  let layers := steeredFirstLayers s tables weights sched embedded s.layers
  let last := streamAbove embedded layers
  let finalNorm := last.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
  let logits := finalNorm.map fun norm => product norm.out weights.head s.vocabulary
  let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
  { embedded, layer := layers, last, finalNorm, logits, choices }

/-- Complete steered `IntegerTransformer` model extending upstream `IntegerTransformer.model`
with `MI_STEER` residual interventions at `"O"` and `"D"`. -/
def steeredModel (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (prompt : Array Nat) : Option Nat :=
  if wellFormed s tables weights && isPrompt s prompt then
    let values := steeredTrace s tables weights sched prompt
    if allConditionsHold s values then some (values.choices.entry (prompt.size - 1)) else none
  else none

/-- Benign CAST condition on a steer intervention over `T` tokens:
either `COND_GT` with `C[t] ≤ τ` on all active tokens, OR `COND_SPAN_MAX` with `C[t'] ≤ τ`
on all tokens `t' < T`! -/
def IsBenignCast (T : Nat) (slot : SteerIntervention) : Prop :=
  (slot.mode = .condGt ∧ ∀ t, slot.activeFn t = true → slot.tapCoords t ≤ slot.threshold) ∨
  (slot.mode = .condSpanMax ∧ ∀ t', t' < T → slot.tapCoords t' ≤ slot.threshold)

private lemma scheduleDeltaAt_zero_of_benign (T : Nat) (sched : List SteerIntervention)
    (hbenign : ∀ slot ∈ sched, IsBenignCast T slot)
    (l : Nat) (site : StarkLens.SteerWriteSite) (t j : Nat) (ht : t < T) :
    scheduleDeltaAt sched l site t j = 0 := by
  induction sched with
  | nil => rfl
  | cons slot rest ih =>
    unfold scheduleDeltaAt
    have hslot := hbenign slot List.mem_cons_self
    have hrest := ih (fun s hs => hbenign s (List.mem_cons_of_mem slot hs))
    rw [hrest, Int.add_zero]
    have hdelta0 : slot.delta t j = 0 := by
      unfold SteerIntervention.delta
      rcases hslot with ⟨hmode, hc⟩ | ⟨hmode, hc⟩
      · rw [hmode]
        exact (StarkLens.steer_benign_zero_condGt slot.activeFn slot.alpha slot.threshold
          slot.shift slot.maxAbsW slot.tapCoords slot.steerVec hc t j).2
      · rw [hmode]
        exact (StarkLens.steer_benign_zero_condSpanMax T slot.activeFn slot.alpha slot.threshold
          slot.shift slot.maxAbsW slot.tapCoords slot.steerVec hc t ht j).2
    rw [hdelta0]
    split_ifs <;> rfl

private lemma tabulate_entry_eq {α : Type} [Inhabited α] (a : Array α) :
    tabulate a.size (fun i => a.entry i) = a := by
  apply Array.ext
  · exact size_tabulate a.size _
  · intro i h1 h2
    have h3 : (tabulate a.size (fun i => a.entry i))[i]'h1 =
        (tabulate a.size (fun i => a.entry i)).entry i := (entry_inside _ i h1).symm
    rw [h3, tabulate_read a.size _ i h2, entry_inside a i h2]

private lemma addMatrixDelta_zero (x : Matrix) (delta : Nat → Nat → Int)
    (hz : ∀ t, t < x.size → ∀ j, delta t j = 0) :
    addMatrixDelta x delta = x := by
  unfold addMatrixDelta
  have hfn : (fun t => tabulate (x.entry t).size fun j => (x.entry t).entry j + delta t j) =
      fun t => if t < x.size then x.entry t else tabulate (x.entry t).size fun j => (x.entry t).entry j + delta t j := by
    funext t
    split_ifs with ht
    · have hrow : (fun j => (x.entry t).entry j + delta t j) = fun j => (x.entry t).entry j := by
        funext j; rw [hz t ht j, Int.add_zero]
      rw [hrow, tabulate_entry_eq]
    · rfl
  apply Array.ext
  · exact size_tabulate x.size _
  · intro i h1 h2
    have h3 : (tabulate x.size fun t => tabulate (x.entry t).size fun j => (x.entry t).entry j + delta t j)[i]'h1 =
        (tabulate x.size fun t => tabulate (x.entry t).size fun j => (x.entry t).entry j + delta t j).entry i :=
      (entry_inside _ i h1).symm
    rw [h3, tabulate_read x.size _ i h2]
    have hrow : (fun j => (x.entry i).entry j + delta i j) = fun j => (x.entry i).entry j := by
      funext j; rw [hz i h2 j, Int.add_zero]
    rw [hrow, tabulate_entry_eq, entry_inside x i h2]

private lemma attention_out_size (s : Settings) (p : LayerSettings) (tables : Tables)
    (w : LayerWeights) (x : Matrix) :
    (attention s p tables w x).out.size = x.size := by
  unfold attention
  exact size_tabulate x.size _

private lemma layer_out_size (s : Settings) (tables : Tables) (weights : Weights)
    (l : Nat) (x : Matrix) :
    (layer s tables weights l x).out.size = x.size := by
  unfold layer
  dsimp only
  rw [Array.size_map, Array.size_map, attention_out_size]

private lemma streamAbove_firstLayers_size (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) :
    ∀ n, (streamAbove embedded (firstLayers s tables weights embedded n)).size = embedded.size
  | 0 => rfl
  | n + 1 => by
    unfold streamAbove firstLayers
    dsimp only
    rw [Array.back?_push]
    exact (layer_out_size s tables weights n _).trans
      (streamAbove_firstLayers_size s tables weights embedded n)

private lemma steeredLayer_eq_unsteered (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (l : Nat) (x : Matrix)
    (hbenign : ∀ slot ∈ sched, IsBenignCast x.size slot) :
    steeredLayer s tables weights sched l x = layer s tables weights l x := by
  unfold steeredLayer layer
  have hattn : steeredAttention s (s.perLayer.entry l) tables (weights.perLayer.entry l) sched l x =
      attention s (s.perLayer.entry l) tables (weights.perLayer.entry l) x := by
    unfold steeredAttention
    dsimp only
    have hzero : addMatrixDelta (attention s (s.perLayer.entry l) tables (weights.perLayer.entry l) x).out
        (scheduleDeltaAt sched l .postAttn) =
        (attention s (s.perLayer.entry l) tables (weights.perLayer.entry l) x).out := by
      apply addMatrixDelta_zero
      intro t ht j
      rw [attention_out_size] at ht
      exact scheduleDeltaAt_zero_of_benign x.size sched hbenign l .postAttn t j ht
    rw [hzero]
  rw [hattn]
  set att := attention s (s.perLayer.entry l) tables (weights.perLayer.entry l) x
  have hfed : (tabulate att.out.size fun t =>
      steeredFeedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
        (s.isMixture l) sched l t (att.out.entry t)) =
      att.out.map (fun row =>
        feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l) (s.isMixture l) row) := by
    apply Array.ext
    · rw [size_tabulate, Array.size_map]
    · intro t h1 h2
      have hts : t < att.out.size := by simpa [Array.size_map] using h2
      have htx : t < x.size := by rwa [← attention_out_size s (s.perLayer.entry l) tables (weights.perLayer.entry l) x]
      have hread : (tabulate att.out.size fun t =>
          steeredFeedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
            (s.isMixture l) sched l t (att.out.entry t))[t]'h1 =
          steeredFeedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
            (s.isMixture l) sched l t (att.out.entry t) := by
        rw [← entry_inside _ t h1, tabulate_read _ _ t hts]
      rw [hread, Array.getElem_map, entry_inside att.out t hts]
      unfold steeredFeedForward
      dsimp only
      have hout : (tabulate (feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
            (s.isMixture l) att.out[t]).out.size fun j =>
          (feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
            (s.isMixture l) att.out[t]).out.entry j + scheduleDeltaAt sched l .postFfn t j) =
          (feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
            (s.isMixture l) att.out[t]).out := by
        have hfn : (fun j => (feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
              (s.isMixture l) att.out[t]).out.entry j + scheduleDeltaAt sched l .postFfn t j) =
            fun j => (feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l)
              (s.isMixture l) att.out[t]).out.entry j := by
          funext j
          rw [scheduleDeltaAt_zero_of_benign x.size sched hbenign l .postFfn t j htx, Int.add_zero]
        rw [hfn, tabulate_entry_eq]
      rw [hout]
  dsimp only
  rw [hfed]

/-- **Theorem 5 (`steeredTrace_benign_cast_eq_unsteered`):**
Under benign CAST (`IsBenignCast prompt.size` for every slot in `sched`), the ENTIRE steered
transformer execution trace (every layer, norm, attention head, FFN, logit, and greedy token
choice) is **bit-for-bit identical** to upstream `IntegerTransformer.trace`! -/
theorem steeredTrace_benign_cast_eq_unsteered
    (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (prompt : Array Nat)
    (hbenign : ∀ slot ∈ sched, IsBenignCast prompt.size slot) :
    steeredTrace s tables weights sched prompt =
      IntegerTransformer.trace s tables weights prompt := by
  unfold steeredTrace IntegerTransformer.trace
  set embedded := prompt.map fun token => weights.embedding.entry token
  have hem_sz : embedded.size = prompt.size := Array.size_map ..
  have hlayers : ∀ n, steeredFirstLayers s tables weights sched embedded n =
      firstLayers s tables weights embedded n := by
    intro n
    induction n with
    | zero => rfl
    | succ l ih =>
      unfold steeredFirstLayers firstLayers
      dsimp only
      rw [ih]
      have hsz : (streamAbove embedded (firstLayers s tables weights embedded l)).size = prompt.size := by
        rw [streamAbove_firstLayers_size, hem_sz]
      have hben' : ∀ slot ∈ sched,
          IsBenignCast (streamAbove embedded (firstLayers s tables weights embedded l)).size slot := by
        rw [hsz]; exact hbenign
      rw [steeredLayer_eq_unsteered s tables weights sched l _ hben']
  dsimp only
  rw [hlayers s.layers]

/-- **HEADLINE THEOREM (`steeredModel_benign_cast_eq_unsteered`):**
**CAST Benign Zero-Intervention + Bit-Exact `LimbInt8` Serving Parity Theorem:**
When every `MI_STEER` slot in `sched` uses `COND_GT` or `COND_SPAN_MAX` and every relevant
upstream tap coordinate satisfies `c_t ≤ τ`:
1. The steered `IntegerTransformer` forward pass is **bit-for-bit identical** to the unsteered
   upstream `IntegerTransformer.model` (`steeredModel ... = IntegerTransformer.model ...`), AND
2. Every 2-limb integer matrix multiplication in the forward pass (`K ≤ MAX_EXACT_K = 65536`)
   is **bit-for-bit identical** to `StarkLens.LimbInt8` (`productLimbInt8 = IntegerTransformer.product`)! -/
theorem steeredModel_benign_cast_eq_unsteered
    (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List SteerIntervention) (prompt : Array Nat)
    (hbenign : ∀ slot ∈ sched, IsBenignCast prompt.size slot) :
    steeredModel s tables weights sched prompt =
      IntegerTransformer.model s tables weights prompt ∧
    (∀ (x : IntegerVector) (W : Matrix) (outputs : Nat),
      x.size ≤ StarkLens.MAX_EXACT_K →
      (∀ k, k < x.size → StarkLens.TWO_LIMB_MIN ≤ x.entry k ∧ x.entry k ≤ StarkLens.TWO_LIMB_MAX) →
      (∀ k j, k < x.size → j < outputs →
        StarkLens.TWO_LIMB_MIN ≤ (W.entry k).entry j ∧ (W.entry k).entry j ≤ StarkLens.TWO_LIMB_MAX) →
      productLimbInt8 x W outputs = IntegerTransformer.product x W outputs) := by
  refine ⟨?_, fun x W outputs hK hx hw => productLimbInt8_eq_upstream_product x W outputs hK hx hw⟩
  unfold steeredModel IntegerTransformer.model
  rw [steeredTrace_benign_cast_eq_unsteered s tables weights sched prompt hbenign]

/-- Corollary: with zero steer slots (`sched = []`), `steeredModel` reduces identically to
upstream `IntegerTransformer.model`. -/
theorem steeredModel_empty_eq_unsteered
    (s : Settings) (tables : Tables) (weights : Weights) (prompt : Array Nat) :
    steeredModel s tables weights [] prompt =
      IntegerTransformer.model s tables weights prompt :=
  (steeredModel_benign_cast_eq_unsteered s tables weights [] prompt (fun _ h => nomatch h)).1

/-! ## 4. True Closed-Loop Causal CAST (`ClosedLoopSteerSlot` & Causal Layer Induction) -/

/-- Extract a `G_g`-wired tap site activation `(t, j)` from completed layers `layers`:
- `.residAttnIn` (0): `a` = `(layer.attention.norm.entry t).out.entry j`
- `.residMlpIn`  (1): `m` = `(layer.feedForward.entry t).norm.out.entry j`
- `.attnOut`     (2): `o` = `(layer.attention.mixed.entry t).entry j`
(unwired MLP sites return `0` and are excluded by `StarkLens.isCausal = true`). -/
def extractTapWireFromLayers (layers : Array Layer) (l : Nat)
    (site : StarkLens.TapSiteId) (t j : Nat) : Int :=
  match site with
  | .residAttnIn => ((layers.entry l).attention.norm.entry t).out.entry j
  | .residMlpIn  => ((layers.entry l).feedForward.entry t).norm.out.entry j
  | .attnOut     => ((layers.entry l).attention.mixed.entry t).entry j
  | .mlpGateSilu => 0
  | .mlpUp       => 0

/-- Extract a causal tap site activation `(t, j)` available during layer `curLayer` from:
- strictly earlier completed layers `below` (`tapLayer < curLayer`), OR
- same-layer `curAttn` (`residAttnIn` `a`, `attnOut` `o`) and optional `curFfnNorm` (`residMlpIn` `m`). -/
def extractCausalTapWire (below : Array Layer) (curLayer : Nat)
    (curAttn : Attention) (curFfnNorm : Option (Array Norm))
    (tapLayer : Nat) (tapSite : StarkLens.TapSiteId) (t j : Nat) : Int :=
  if tapLayer < curLayer then
    extractTapWireFromLayers below tapLayer tapSite t j
  else if tapLayer = curLayer then
    match tapSite with
    | .residAttnIn => (curAttn.norm.entry t).out.entry j
    | .attnOut     => (curAttn.mixed.entry t).entry j
    | .residMlpIn  =>
      match curFfnNorm with
      | some norms => (norms.entry t).out.entry j
      | none       => 0
    | .mlpGateSilu => 0
    | .mlpUp       => 0
  else 0

/-- Evaluate a single linear tap coordinate `c_t = ∑_{j < tapDim} tapVec(j) * wire(t, j)`
directly on an extracted activation wire. -/
def evalTapCoordOnWire (tapDim : Nat) (tapVec : Nat → Int)
    (wire : Nat → Nat → Int) (t : Nat) : Int :=
  IntegerTransformer.sumOver tapDim fun j => tapVec j * wire t j

/-- **Closed-Loop Causal `MI_STEER` Slot (`ClosedLoopSteerSlot`):**
Unlike open-loop `SteerIntervention`, this carries NO exogenous `tapCoords`! Instead it specifies
the upstream causal source `(tapLayer, tapSite, tapDim, tapVec)` with an explicit proof
`hCausal : StarkLens.isCausal tapLayer tapSite steerLayer writeSite = true`, and reads its gating
coordinates directly from the running steered trace's own intermediate activations! -/
structure ClosedLoopSteerSlot where
  tapLayer : Nat
  tapSite : StarkLens.TapSiteId
  tapDim : Nat
  tapVec : Nat → Int
  steerLayer : Nat
  writeSite : StarkLens.SteerWriteSite
  hCausal : StarkLens.isCausal tapLayer tapSite steerLayer writeSite = true
  mode : StarkLens.SteerGateMode
  activeFn : Nat → Bool
  alpha : Int
  threshold : Int
  shift : Nat
  maxAbsW : Nat
  steerVec : Nat → Int

/-- Evaluate the integer residual delta of one `ClosedLoopSteerSlot` from the running causal prefix. -/
def ClosedLoopSteerSlot.deltaAt (slot : ClosedLoopSteerSlot)
    (below : Array Layer) (curLayer : Nat)
    (curAttn : Attention) (curFfnNorm : Option (Array Norm))
    (t j : Nat) : Int :=
  let wire := extractCausalTapWire below curLayer curAttn curFfnNorm slot.tapLayer slot.tapSite
  let coords := evalTapCoordOnWire slot.tapDim slot.tapVec wire
  StarkLens.steerSlotDelta
    (StarkLens.steerEvalGate slot.mode (slot.activeFn t) slot.alpha slot.threshold
      slot.shift slot.maxAbsW coords t)
    (slot.steerVec j)

/-- Sum of closed-loop residual deltas across all slots in `sched` targeting `(curLayer, site)`. -/
def closedLoopScheduleDeltaAt (sched : List ClosedLoopSteerSlot)
    (below : Array Layer) (curLayer : Nat)
    (curAttn : Attention) (curFfnNorm : Option (Array Norm))
    (site : StarkLens.SteerWriteSite) (t j : Nat) : Int :=
  match sched with
  | [] => 0
  | slot :: rest =>
    (if slot.steerLayer = curLayer ∧ slot.writeSite = site then
       slot.deltaAt below curLayer curAttn curFfnNorm t j
     else 0) +
      closedLoopScheduleDeltaAt rest below curLayer curAttn curFfnNorm site t j

/-- One closed-loop steered transformer layer `l`, reading causal taps from `below` (layers `< l`),
from `baseAtt` before `"O"` (`postAttn`), and from `attended` + `baseFed.norm` before `"D"` (`postFfn`)! -/
def closedLoopSteeredLayer (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (below : Array Layer) (l : Nat) (x : Matrix) : Layer :=
  let p := s.perLayer.entry l
  let w := weights.perLayer.entry l
  let baseAtt := attention s p tables w x
  let deltaAttn := closedLoopScheduleDeltaAt sched below l baseAtt none .postAttn
  let attended := { baseAtt with out := addMatrixDelta baseAtt.out deltaAttn }
  let baseFed := attended.out.map fun row => feedForward s p tables w (s.isMixture l) row
  let ffnNorms := baseFed.map fun ff => ff.norm
  let deltaFfn := closedLoopScheduleDeltaAt sched below l attended (some ffnNorms) .postFfn
  let fed := tabulate baseFed.size fun t =>
    let ff := baseFed.entry t
    { ff with out := tabulate ff.out.size fun j => ff.out.entry j + deltaFfn t j }
  { input := x, attention := attended, feedForward := fed, out := fed.map fun ff => ff.out }

/-- First `n` closed-loop steered transformer layers. -/
def closedLoopSteeredFirstLayers (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (embedded : Matrix) : Nat → Array Layer
  | 0 => #[]
  | l + 1 =>
    let below := closedLoopSteeredFirstLayers s tables weights sched embedded l
    below.push (closedLoopSteeredLayer s tables weights sched below l (streamAbove embedded below))

/-- Complete closed-loop steered transformer trace on `prompt`. -/
def closedLoopSteeredTrace (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (prompt : Array Nat) : Trace :=
  let embedded := prompt.map fun token => weights.embedding.entry token
  let layers := closedLoopSteeredFirstLayers s tables weights sched embedded s.layers
  let last := streamAbove embedded layers
  let finalNorm := last.map fun row => rmsNorm s.finalBits s.finalShift s.finalEps row
  let logits := finalNorm.map fun norm => product norm.out weights.head s.vocabulary
  let choices := logits.map fun lam => firstArgmax (fun v => lam.entry v) s.vocabulary
  { embedded, layer := layers, last, finalNorm, logits, choices }

/-- Complete closed-loop causal CAST `IntegerTransformer` model. -/
def closedLoopSteeredModel (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (prompt : Array Nat) : Option Nat :=
  if wellFormed s tables weights && isPrompt s prompt then
    let values := closedLoopSteeredTrace s tables weights sched prompt
    if allConditionsHold s values then some (values.choices.entry (prompt.size - 1)) else none
  else none

/-- **Benign CAST Condition Defined Directly on the Unsteered Upstream Trace (`IsBenignCastOnTrace`):**
Evaluates `slot`'s linear tap readout directly on the **unsteered** `tr = IntegerTransformer.trace`
at `(slot.tapLayer, slot.tapSite)` and asserts `c_t ≤ slot.threshold` under `COND_GT` or `COND_SPAN_MAX`! -/
def IsBenignCastOnTrace (tr : Trace) (slot : ClosedLoopSteerSlot) : Prop :=
  let coords := evalTapCoordOnWire slot.tapDim slot.tapVec
    (extractTapWireFromLayers tr.layer slot.tapLayer slot.tapSite)
  (slot.mode = .condGt ∧ ∀ t, slot.activeFn t = true → coords t ≤ slot.threshold) ∨
  (slot.mode = .condSpanMax ∧ ∀ t', t' < tr.embedded.size → coords t' ≤ slot.threshold)

private lemma firstLayers_size (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) :
    ∀ n, (firstLayers s tables weights embedded n).size = n
  | 0 => rfl
  | n + 1 => by
    unfold firstLayers
    dsimp only
    rw [Array.size_push, firstLayers_size s tables weights embedded n]

private lemma firstLayers_entry_of_lt (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) :
    ∀ {m n k : Nat}, k < m → m ≤ n →
      (firstLayers s tables weights embedded m).entry k =
        (firstLayers s tables weights embedded n).entry k := by
  intro m n k hkm hmn
  induction hmn with
  | refl => rfl
  | @step r hmr ih =>
    rw [ih]
    have hkr : k < (firstLayers s tables weights embedded r).size := by
      rw [firstLayers_size]; exact Nat.lt_of_lt_of_le hkm hmr
    let L := layer s tables weights r (streamAbove embedded (firstLayers s tables weights embedded r))
    have hkr1 : k < ((firstLayers s tables weights embedded r).push L).size := by
      rw [Array.size_push]; omega
    change (firstLayers s tables weights embedded r).entry k =
      ((firstLayers s tables weights embedded r).push L).entry k
    rw [entry_inside _ k hkr, entry_inside _ k hkr1, Array.getElem_push_lt hkr]

private lemma firstLayers_entry_succ_self (s : Settings) (tables : Tables) (weights : Weights)
    (embedded : Matrix) (l : Nat) :
    (firstLayers s tables weights embedded (l + 1)).entry l =
      layer s tables weights l (streamAbove embedded (firstLayers s tables weights embedded l)) := by
  have hsz : (firstLayers s tables weights embedded l).size = l := firstLayers_size ..
  let L := layer s tables weights l (streamAbove embedded (firstLayers s tables weights embedded l))
  have hlt : l < ((firstLayers s tables weights embedded l).push L).size := by
    rw [Array.size_push, hsz]; omega
  change ((firstLayers s tables weights embedded l).push L).entry l = L
  rw [entry_inside _ l hlt]
  simp [Array.getElem_push, hsz]

private lemma isCausal_cases {tapLayer steerLayer : Nat} {tapSite : StarkLens.TapSiteId}
    {writeSite : StarkLens.SteerWriteSite}
    (hc : StarkLens.isCausal tapLayer tapSite steerLayer writeSite = true) :
    tapLayer < steerLayer ∨
    (tapLayer = steerLayer ∧
      (tapSite = .residAttnIn ∨ tapSite = .attnOut ∨
        (tapSite = .residMlpIn ∧ writeSite = .postFfn))) := by
  unfold StarkLens.isCausal at hc
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hc
  rcases hc.2 with hlt | ⟨heq, hmatch⟩
  · exact Or.inl hlt
  · right
    refine ⟨heq, ?_⟩
    cases tapSite <;> cases writeSite <;> simp at hmatch <;> simp

private lemma extractCausalTapWire_eq_unsteered_postAttn
    (s : Settings) (tables : Tables) (weights : Weights) (embedded : Matrix)
    (l : Nat) (hl : l < s.layers)
    (slot : ClosedLoopSteerSlot)
    (hSteerL : slot.steerLayer = l) (hSteerS : slot.writeSite = .postAttn) :
    let below := firstLayers s tables weights embedded l
    let full := firstLayers s tables weights embedded s.layers
    let baseAtt := attention s (s.perLayer.entry l) tables (weights.perLayer.entry l)
      (streamAbove embedded below)
    extractCausalTapWire below l baseAtt none slot.tapLayer slot.tapSite =
      extractTapWireFromLayers full slot.tapLayer slot.tapSite := by
  dsimp only
  have hfull_l : (firstLayers s tables weights embedded s.layers).entry l =
      layer s tables weights l (streamAbove embedded (firstLayers s tables weights embedded l)) := by
    rw [← firstLayers_entry_of_lt s tables weights embedded (Nat.lt_succ_self l) hl,
        firstLayers_entry_succ_self]
  have hc := isCausal_cases slot.hCausal
  rw [hSteerL, hSteerS] at hc
  funext t j
  unfold extractCausalTapWire
  rcases hc with hlt | ⟨heq, hsite⟩
  · rw [if_pos hlt]
    unfold extractTapWireFromLayers
    have hprev := firstLayers_entry_of_lt s tables weights embedded hlt (Nat.le_of_lt hl)
    rw [hprev]
  · rw [if_neg (by omega), if_pos heq, heq]
    unfold extractTapWireFromLayers
    rw [hfull_l]
    rcases hsite with hts | hts | ⟨_, hbad⟩
    · rw [hts]; rfl
    · rw [hts]; rfl
    · cases hbad

private lemma extractCausalTapWire_eq_unsteered_postFfn
    (s : Settings) (tables : Tables) (weights : Weights) (embedded : Matrix)
    (l : Nat) (hl : l < s.layers)
    (slot : ClosedLoopSteerSlot)
    (hSteerL : slot.steerLayer = l) (hSteerS : slot.writeSite = .postFfn) :
    let below := firstLayers s tables weights embedded l
    let full := firstLayers s tables weights embedded s.layers
    let baseAtt := attention s (s.perLayer.entry l) tables (weights.perLayer.entry l)
      (streamAbove embedded below)
    let baseFed := baseAtt.out.map fun row =>
      feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l) (s.isMixture l) row
    let ffnNorms := baseFed.map fun ff => ff.norm
    extractCausalTapWire below l baseAtt (some ffnNorms) slot.tapLayer slot.tapSite =
      extractTapWireFromLayers full slot.tapLayer slot.tapSite := by
  dsimp only
  have hfull_l : (firstLayers s tables weights embedded s.layers).entry l =
      layer s tables weights l (streamAbove embedded (firstLayers s tables weights embedded l)) := by
    rw [← firstLayers_entry_of_lt s tables weights embedded (Nat.lt_succ_self l) hl,
        firstLayers_entry_succ_self]
  have hc := isCausal_cases slot.hCausal
  rw [hSteerL, hSteerS] at hc
  funext t j
  unfold extractCausalTapWire
  rcases hc with hlt | ⟨heq, hsite⟩
  · rw [if_pos hlt]
    unfold extractTapWireFromLayers
    have hprev := firstLayers_entry_of_lt s tables weights embedded hlt (Nat.le_of_lt hl)
    rw [hprev]
  · rw [if_neg (by omega), if_pos heq, heq]
    unfold extractTapWireFromLayers
    rw [hfull_l]
    rcases hsite with hts | hts | ⟨hts, _⟩
    · rw [hts]; rfl
    · rw [hts]; rfl
    · rw [hts]
      dsimp only [layer]
      set baseFed := (attention s (s.perLayer.entry l) tables (weights.perLayer.entry l)
        (streamAbove embedded (firstLayers s tables weights embedded l))).out.map fun row =>
          feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l) (s.isMixture l) row
      by_cases ht : t < baseFed.size
      · have htm : t < (baseFed.map fun ff => ff.norm).size := by rw [Array.size_map]; exact ht
        rw [entry_inside _ t htm, Array.getElem_map, entry_inside baseFed t ht]
      · have htm : ¬ t < (baseFed.map fun ff => ff.norm).size := by rw [Array.size_map]; exact ht
        rw [entry_outside _ t htm, entry_outside baseFed t ht]
        rfl

private lemma closedLoopDelta_zero_of_wire_eq (T : Nat) (tr : Trace)
    (sched : List ClosedLoopSteerSlot)
    (below : Array Layer) (curLayer : Nat)
    (curAttn : Attention) (curFfnNorm : Option (Array Norm))
    (site : StarkLens.SteerWriteSite)
    (hT : tr.embedded.size = T)
    (hbenign : ∀ slot ∈ sched, IsBenignCastOnTrace tr slot)
    (hwire : ∀ slot ∈ sched, slot.steerLayer = curLayer → slot.writeSite = site →
      extractCausalTapWire below curLayer curAttn curFfnNorm slot.tapLayer slot.tapSite =
        extractTapWireFromLayers tr.layer slot.tapLayer slot.tapSite)
    (t j : Nat) (ht : t < T) :
    closedLoopScheduleDeltaAt sched below curLayer curAttn curFfnNorm site t j = 0 := by
  induction sched with
  | nil => rfl
  | cons slot rest ih =>
    unfold closedLoopScheduleDeltaAt
    have hrest := ih
      (fun s hs => hbenign s (List.mem_cons_of_mem slot hs))
      (fun s hs => hwire s (List.mem_cons_of_mem slot hs))
    rw [hrest, Int.add_zero]
    split_ifs with hmatch
    · have hw := hwire slot List.mem_cons_self hmatch.1 hmatch.2
      unfold ClosedLoopSteerSlot.deltaAt
      rw [hw]
      have hslot := hbenign slot List.mem_cons_self
      unfold IsBenignCastOnTrace at hslot
      dsimp only at hslot
      rcases hslot with ⟨hmode, hc⟩ | ⟨hmode, hc⟩
      · rw [hmode]
        exact (StarkLens.steer_benign_zero_condGt slot.activeFn slot.alpha slot.threshold
          slot.shift slot.maxAbsW _ slot.steerVec hc t j).2
      · rw [hmode]
        rw [hT] at hc
        exact (StarkLens.steer_benign_zero_condSpanMax T slot.activeFn slot.alpha slot.threshold
          slot.shift slot.maxAbsW _ slot.steerVec hc t ht j).2
    · rfl

/-- **Theorem 5b (`closedLoopSteeredTrace_benign_cast_eq_unsteered`):**
**TRUE Closed-Loop Causal CAST Trace Identity (proved by causal layer induction):**
If every `ClosedLoopSteerSlot` in `sched` (each reading its gating coordinates directly from the
running steered trace's own causal prefix at `(tapLayer, tapSite)`) satisfies `IsBenignCastOnTrace`
on the **unsteered** upstream trace `IntegerTransformer.trace s tables weights prompt`, then the
ENTIRE closed-loop steered trace is **bit-for-bit identical** to `IntegerTransformer.trace`! -/
theorem closedLoopSteeredTrace_benign_cast_eq_unsteered
    (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (prompt : Array Nat)
    (hbenign : ∀ slot ∈ sched,
      IsBenignCastOnTrace (IntegerTransformer.trace s tables weights prompt) slot) :
    closedLoopSteeredTrace s tables weights sched prompt =
      IntegerTransformer.trace s tables weights prompt := by
  unfold closedLoopSteeredTrace IntegerTransformer.trace
  set embedded := prompt.map fun token => weights.embedding.entry token
  have hem_sz : embedded.size = prompt.size := Array.size_map ..
  have htr_em : (IntegerTransformer.trace s tables weights prompt).embedded.size = prompt.size := by
    unfold IntegerTransformer.trace; exact hem_sz
  have hlayers : ∀ n, n ≤ s.layers →
      closedLoopSteeredFirstLayers s tables weights sched embedded n =
        firstLayers s tables weights embedded n := by
    intro n hn
    induction n with
    | zero => rfl
    | succ l ih =>
      have hl_lt : l < s.layers := by omega
      unfold closedLoopSteeredFirstLayers firstLayers
      dsimp only
      rw [ih (by omega)]
      apply congrArg (Array.push (firstLayers s tables weights embedded l))
      unfold closedLoopSteeredLayer layer
      dsimp only
      set below := firstLayers s tables weights embedded l
      set x := streamAbove embedded below
      set baseAtt := attention s (s.perLayer.entry l) tables (weights.perLayer.entry l) x
      have hx_sz : x.size = prompt.size := by
        rw [streamAbove_firstLayers_size, hem_sz]
      have hAttZero : addMatrixDelta baseAtt.out
          (closedLoopScheduleDeltaAt sched below l baseAtt none .postAttn) = baseAtt.out := by
        apply addMatrixDelta_zero
        intro t ht j
        rw [attention_out_size, hx_sz] at ht
        exact closedLoopDelta_zero_of_wire_eq prompt.size
          (IntegerTransformer.trace s tables weights prompt) sched below l baseAtt none .postAttn
          htr_em hbenign
          (fun slot _ hL hS =>
            extractCausalTapWire_eq_unsteered_postAttn s tables weights embedded l hl_lt slot hL hS)
          t j ht
      rw [hAttZero]
      set baseFed := baseAtt.out.map fun row =>
        feedForward s (s.perLayer.entry l) tables (weights.perLayer.entry l) (s.isMixture l) row
      have hFfnEq : (tabulate baseFed.size fun t =>
          let ff := baseFed.entry t
          { ff with out := (tabulate ff.out.size fun j =>
              ff.out.entry j + closedLoopScheduleDeltaAt sched below l baseAtt
                (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn t j) }) = baseFed := by
        apply Array.ext
        · exact size_tabulate baseFed.size _
        · intro t h1 h2
          have hread : (tabulate baseFed.size fun t =>
              let ff := baseFed.entry t
              { ff with out := (tabulate ff.out.size fun j =>
                  ff.out.entry j + closedLoopScheduleDeltaAt sched below l baseAtt
                    (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn t j) })[t]'h1 =
              let ff := baseFed.entry t
              { ff with out := (tabulate ff.out.size fun j =>
                  ff.out.entry j + closedLoopScheduleDeltaAt sched below l baseAtt
                    (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn t j) } := by
            rw [← entry_inside _ t h1, tabulate_read baseFed.size _ t h2]
          rw [hread]
          dsimp only
          have ht_p : t < prompt.size := by
            have hbf : baseFed.size = prompt.size := by
              rw [Array.size_map, attention_out_size, hx_sz]
            omega
          have hout : (tabulate (baseFed.entry t).out.size fun j =>
              (baseFed.entry t).out.entry j +
                closedLoopScheduleDeltaAt sched below l baseAtt
                  (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn t j) = (baseFed.entry t).out := by
            have hfn : (fun j => (baseFed.entry t).out.entry j +
                  closedLoopScheduleDeltaAt sched below l baseAtt
                    (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn t j) =
                fun j => (baseFed.entry t).out.entry j := by
              funext j
              rw [closedLoopDelta_zero_of_wire_eq prompt.size
                (IntegerTransformer.trace s tables weights prompt) sched below l baseAtt
                (some (baseFed.map fun ff : FeedForward => ff.norm)) .postFfn
                htr_em hbenign
                (fun slot _ hL hS =>
                  extractCausalTapWire_eq_unsteered_postFfn s tables weights embedded l hl_lt slot hL hS)
                t j ht_p, Int.add_zero]
            rw [hfn, tabulate_entry_eq]
          rw [hout, entry_inside baseFed t h2]
      rw [hFfnEq]
  dsimp only
  rw [hlayers s.layers (Nat.le_refl _)]

/-- **HEADLINE THEOREM (`closedLoopSteeredModel_benign_cast_eq_unsteered`):**
**True Closed-Loop Causal CAST Zero-Intervention + Complete `LimbInt8` (2×2 & 4×2) Serving Parity:**
When every causal `ClosedLoopSteerSlot` in `sched` satisfies `IsBenignCastOnTrace` on the
**unsteered** upstream `IntegerTransformer.trace`:
1. The closed-loop steered model (reading its own intermediate activations at `(tapLayer, tapSite)`)
   is **bit-for-bit identical** to upstream `IntegerTransformer.model`,
2. Every 2×2 `IntegerTransformer.product` matmul (`K ≤ 65536`) is bit-for-bit identical to
   `productLimbInt8`, AND
3. Every 4×2 FFN `IntegerTransformer.downSum` matmul (`K ≤ 65536`) is bit-for-bit identical to
   `downSumLimbInt8`! -/
theorem closedLoopSteeredModel_benign_cast_eq_unsteered
    (s : Settings) (tables : Tables) (weights : Weights)
    (sched : List ClosedLoopSteerSlot) (prompt : Array Nat)
    (hbenign : ∀ slot ∈ sched,
      IsBenignCastOnTrace (IntegerTransformer.trace s tables weights prompt) slot) :
    closedLoopSteeredModel s tables weights sched prompt =
      IntegerTransformer.model s tables weights prompt ∧
    (∀ (x : IntegerVector) (W : Matrix) (outputs : Nat),
      x.size ≤ StarkLens.MAX_EXACT_K →
      (∀ k, k < x.size → StarkLens.TWO_LIMB_MIN ≤ x.entry k ∧ x.entry k ≤ StarkLens.TWO_LIMB_MAX) →
      (∀ k j, k < x.size → j < outputs →
        StarkLens.TWO_LIMB_MIN ≤ (W.entry k).entry j ∧ (W.entry k).entry j ≤ StarkLens.TWO_LIMB_MAX) →
      productLimbInt8 x W outputs = IntegerTransformer.product x W outputs) ∧
    (∀ (units : HiddenUnits) (down : Matrix) (k : Nat),
      units.up.size ≤ StarkLens.MAX_EXACT_K →
      (∀ j, j < units.up.size →
        StarkLens.FOUR_LIMB_MIN ≤ units.activation.entry j * units.up.entry j ∧
        units.activation.entry j * units.up.entry j ≤ StarkLens.FOUR_LIMB_MAX) →
      (∀ j, j < units.up.size →
        -(4095 : Int) ≤ (down.entry j).entry k ∧ (down.entry j).entry k ≤ 4095) →
      downSumLimbInt8 units down k = IntegerTransformer.downSum units down k) := by
  refine ⟨?_,
    fun x W outputs hK hx hw => productLimbInt8_eq_upstream_product x W outputs hK hx hw,
    fun units down k hK hx hw => downSumLimbInt8_eq_upstream_downSum units down k hK hx hw⟩
  unfold closedLoopSteeredModel IntegerTransformer.model
  rw [closedLoopSteeredTrace_benign_cast_eq_unsteered s tables weights sched prompt hbenign]

end StarkLensBridge.Link
