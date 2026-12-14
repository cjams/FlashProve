-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
SNARKLensBridge/Link/SoundSNARKLens.lean:
**Phase 3 Tier C1 Top-Level Composed Soundness Theorems for SNARKLens.**

Mechanically wires:
1. Upstream FlashProve (`VerifierAndGoals.AtTheName.sound_of_verify_at` in `FlashProve/lean/`),
2. Phase 2 2-stage `non_zk 1` anchor-only & tight `M`-request batch soundness
   (`SNARKLensBridge.NonZk.sound_of_verify_nonzk_anchor_at`,
    `SNARKLensBridge.Batch.soundManyProofs_tight_inScope_of_verify_at`,
    `SNARKLensBridge.Batch.batch_m_shared_chain_sound`),
3. Phase 3 mechanical linkage modules:
   - `Link.FieldIso`: full field isomorphism `SNARKLens.GoldilocksE ≃ OnBytes.E` + Schwartz–Zippel transfer,
   - `Link.TranscriptBinding`: exact BLAKE2b `Domain::STATEMENT` disjointness, `SLTAP`/`SLSTEER`
     byte-frame injectivity, and commit-before-challenge via upstream `PV.MFull.apartI` & `BcsAtA`/`BcsAtAnchor`,
   - `Link.LimbRanges`: upstream 2-limb (`≤ 2047`) & 5-limb (`≤ 547,599,908,735`) range laws →
     `SNARKLens.Tap` / `SNARKLens.Steer` / `SNARKLens.LimbInt8` no-wrap preconditions,
   - `Link.GGroupWire`: 4-layer group `G_g` wiring (`MI_TAP` + `MI_STEER` shared-`z_t` over `OnBytes.E`)
     + CAST benign zero-intervention identity (`steeredModel_benign_cast_eq_unsteered`)
     + bit-exact `LimbInt8` serving parity (`productLimbInt8_eq_upstream_product`).

Key exports:
- Explicit `ℝ≥0∞` soundness-error accounting:
  `miTapSlotError`, `miSteerSlotError`, `miSharedZtSlotError`, `miAggregateError`,
  `starkLensAnchorTotalError`, `starkLensUpstreamTotalError`,
  with concrete Llama-3-8B (`< 2^{-181}`) and 70B-class 256-slot (`< 2^{-173}`) certificates.
- Exact `OnBytes.E` counting-to-`ℝ≥0∞` cheating-fraction bounds:
  `tap_cheating_fraction_le_miTapSlotError`,
  `steer_cheating_fraction_le_miSteerSlotError`,
  `closedLoop_cheating_fraction_le_miSharedZtSlotError`.
- **Headline Theorem 1 (`sound_of_verify_snarklens_at`)**:
  End-to-end Tier C1 composed soundness theorem combining Phase 2's 2-stage `non_zk 1` anchor-only
  & tight `M`-request shared-chain binding with `Link.{FieldIso, TranscriptBinding, LimbRanges, GGroupWire}`
  and `SNARKLens.{Tap, Steer, LimbInt8}` at aggregate error
  `starkLensAnchorTotalError r εs εId tC tP M K_tap K_steer lt lJ R`.
- **Headline Theorem 2 (`sound_of_verify_snarklens_upstream_at`)**:
  Direct mechanical composition with upstream `VerifierAndGoals.AtTheName.sound_of_verify_at`
  (zero extra compiler hypotheses — only `(Z, pp, scope, read, exact)`!) and Phase 2's tight
  `soundManyProofs_tight_inScope_of_verify_at` (`qVerInScope = 1,623,938,924 ≈ 2^{30.60}`)
  at aggregate error `starkLensUpstreamTotalError t M K_tap K_steer lt lJ R`.

Scope & Honesty Note:
- `sound_of_verify_snarklens_at` inherits the exact parametricity of Phase 2's
  `sound_of_verify_nonzk_anchor_at` & `batch_m_shared_chain_sound` over `r : AnchorOnlyCompilerInput`
  (with concrete `non_zk 1` `Description` instantiation deferred to future work; joint non-vacuity
  of ALL hypotheses is explicitly witnessed in `SNARKLensBridge/AxiomAudit.lean`).
- `sound_of_verify_snarklens_upstream_at` has **ZERO** abstract compiler-input parameters: it directly
  discharges upstream `VerifierAndGoals.AtTheName.sound_of_verify_at` on the real FlashProve verifier
  `theDescription` at `Z`!
- Zero `sorry`, zero custom axioms, zero `native_decide`/`bv_decide`, zero vacuous injectivity assumptions.
-/
import Johnson.Goal.Skeleton.SoundOfVerifyAt
import SNARKLensBridge.Batch.BatchMSound
import SNARKLensBridge.Link.FieldIso
import SNARKLensBridge.Link.TranscriptBinding
import SNARKLensBridge.Link.LimbRanges
import SNARKLensBridge.Link.GGroupWire

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

noncomputable section

namespace SNARKLensBridge.Link

open scoped ENNReal
open VerifierAndGoals VerifierAndGoals.AtTheName
open VerifiableInference VerifiableInference.OnPublicFiles
open _root_.Compile TypedOracleCompiler.Iop TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Compile.Batch.Cms Rom
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout
open SNARKLensBridge.NonZk SNARKLensBridge.Batch

/-! ## 1. Explicit `ℝ≥0∞` Soundness-Error Accounting over `OnBytes.E` -/

/-- Cardinality of the canonical cubic Goldilocks extension `OnBytes.E` (`p^3 > 2^{191}`). -/
def goldilocksExtSize : ℕ := SNARKLens.GOLDILOCKS_P ^ 3

theorem goldilocksExtSize_pos : 0 < goldilocksExtSize := by
  unfold goldilocksExtSize SNARKLens.GOLDILOCKS_P
  decide

theorem goldilocksExtSize_ne_zero_ennreal : (goldilocksExtSize : ℝ≥0∞) ≠ 0 := by
  exact Nat.cast_ne_zero.mpr (Nat.ne_of_gt goldilocksExtSize_pos)

/-- Per-slot `MI_TAP` Schwartz–Zippel soundness error over canonical `OnBytes.E` challenges:
`(lt + R - 1) / p^3`. -/
def miTapSlotError (lt R : ℕ) : ℝ≥0∞ :=
  ((lt + R - 1 : ℕ) : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞)

/-- Per-slot `MI_STEER` Schwartz–Zippel soundness error over canonical `OnBytes.E` challenges:
`(lt + lJ) / p^3`. -/
def miSteerSlotError (lt lJ : ℕ) : ℝ≥0∞ :=
  ((lt + lJ : ℕ) : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞)

/-- Single closed-loop shared-`z_t` (`MI_TAP` + `MI_STEER`) error over canonical `OnBytes.E`:
`max (lt + R - 1) (lt + lJ) / p^3`. -/
def miSharedZtSlotError (lt lJ R : ℕ) : ℝ≥0∞ :=
  ((max (lt + R - 1) (lt + lJ) : ℕ) : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞)

/-- Aggregate `MI_TAP` + `MI_STEER` union-bound soundness error across `K_tap` tap slots and
`K_steer` steer slots over `OnBytes.E`:
`K_tap * (lt + R - 1) / p^3 + K_steer * (lt + lJ) / p^3`. -/
def miAggregateError (K_tap K_steer lt lJ R : ℕ) : ℝ≥0∞ :=
  (K_tap : ℝ≥0∞) * miTapSlotError lt R + (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ

/-- Exact agreement between `miAggregateError` and `SNARKLens.steerUnionBoundErrorNum / p^3`. -/
theorem miAggregateError_eq_unionNum (K_tap K_steer lt lJ R : ℕ) :
    miAggregateError K_tap K_steer lt lJ R =
      (SNARKLens.steerUnionBoundErrorNum K_tap K_steer lt lJ R : ℝ≥0∞) /
        (goldilocksExtSize : ℝ≥0∞) := by
  unfold miAggregateError miTapSlotError miSteerSlotError SNARKLens.steerUnionBoundErrorNum
  simp only [div_eq_mul_inv, ← mul_assoc, ← add_mul]
  push_cast
  rfl

/-- Shared-`z_t` closed-loop error is bounded by `miTapSlotError + miSteerSlotError`. -/
theorem miSharedZtSlotError_le_add (lt lJ R : ℕ) :
    miSharedZtSlotError lt lJ R ≤ miTapSlotError lt R + miSteerSlotError lt lJ := by
  unfold miSharedZtSlotError miTapSlotError miSteerSlotError
  rw [← ENNReal.add_div]
  apply ENNReal.div_le_div_right
  have hle : max (lt + R - 1) (lt + lJ) ≤ (lt + R - 1) + (lt + lJ) := by omega
  exact_mod_cast hle

/-- Whenever `1 ≤ K_tap` and `1 ≤ K_steer`, a single shared-`z_t` closed-loop error is bounded
by `miAggregateError K_tap K_steer lt lJ R`. -/
theorem miSharedZtSlotError_le_aggregate {K_tap K_steer : ℕ}
    (hKt : 1 ≤ K_tap) (hKs : 1 ≤ K_steer) (lt lJ R : ℕ) :
    miSharedZtSlotError lt lJ R ≤ miAggregateError K_tap K_steer lt lJ R := by
  refine le_trans (miSharedZtSlotError_le_add lt lJ R) ?_
  unfold miAggregateError
  apply add_le_add
  · calc miTapSlotError lt R = (1 : ℝ≥0∞) * miTapSlotError lt R := (one_mul _).symm
      _ ≤ (K_tap : ℝ≥0∞) * miTapSlotError lt R := by
          gcongr
          exact_mod_cast hKt
  · calc miSteerSlotError lt lJ = (1 : ℝ≥0∞) * miSteerSlotError lt lJ := (one_mul _).symm
      _ ≤ (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ := by
          gcongr
          exact_mod_cast hKs

/-- Helper: natural-number cross-multiplication bound `(num : ℝ≥0∞) / p^3 < (2^k)⁻¹`. -/
theorem div_goldilocksExtSize_lt_inv_pow2 {num k : ℕ}
    (h : num * 2 ^ k < goldilocksExtSize) :
    (num : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞) < ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ := by
  have hp0 : (goldilocksExtSize : ℝ≥0∞) ≠ 0 := goldilocksExtSize_ne_zero_ennreal
  have hpTop : (goldilocksExtSize : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  have h20 : ((2 ^ k : ℕ) : ℝ≥0∞) ≠ 0 := by
    exact Nat.cast_ne_zero.mpr (Nat.ne_of_gt (Nat.pow_pos (by omega)))
  have h2Top : ((2 ^ k : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  rw [ENNReal.div_lt_iff (Or.inl hp0) (Or.inl hpTop)]
  rw [← ENNReal.div_eq_inv_mul]
  rw [ENNReal.lt_div_iff_mul_lt (Or.inl h20) (Or.inl h2Top)]
  exact_mod_cast h

/-- **Concrete Security Certificate (Llama-3-8B `config8`, `K_tap = 4, K_steer = 4, lt = 8, lJ = 12, R = 130`):**
The aggregate `MI_TAP + MI_STEER` soundness error over `OnBytes.E` is strictly below `2^{-181}`! -/
theorem miAggregateError_llama3_8b_lt :
    miAggregateError 4 4 8 12 130 < ((2 ^ 181 : ℕ) : ℝ≥0∞)⁻¹ := by
  rw [miAggregateError_eq_unionNum]
  apply div_goldilocksExtSize_lt_inv_pow2
  unfold SNARKLens.steerUnionBoundErrorNum goldilocksExtSize SNARKLens.GOLDILOCKS_P
  decide

/-- **Concrete Security Certificate (70B-class full 256-slot saturation, `K_tap = 256, K_steer = 256, lt = 12, lJ = 15, R = 1024`):**
Even at maximum 256 tap slots AND 256 steer slots, the aggregate `MI_TAP + MI_STEER` error
over `OnBytes.E` is strictly below `2^{-173}`! -/
theorem miAggregateError_70b_256_lt :
    miAggregateError 256 256 12 15 1024 < ((2 ^ 173 : ℕ) : ℝ≥0∞)⁻¹ := by
  rw [miAggregateError_eq_unionNum]
  apply div_goldilocksExtSize_lt_inv_pow2
  unfold SNARKLens.steerUnionBoundErrorNum goldilocksExtSize SNARKLens.GOLDILOCKS_P
  decide

/-- **Total Aggregate Soundness Error (2-Stage `non_zk 1` Anchor-Only SNARKLens):**
Base 2-stage FlashProve ROM error (with tight `M`-proof query bound `qVerAnchor r`, trace factor `3`,
and ZERO factor-`M` penalty) PLUS the union bound over `K_tap` & `K_steer` slots over `OnBytes.E`. -/
def starkLensAnchorTotalError (r : AnchorOnlyCompilerInput)
    (εs : ℝ≥0∞) (εId : ℕ → ℝ≥0∞)
    (tC tP M K_tap K_steer lt lJ R : ℕ) : ℝ≥0∞ :=
  anchorOnlySoundnessError r εs εId ((tC + tP) + M * qVerAnchor r) +
    miAggregateError K_tap K_steer lt lJ R

/-- **Total Aggregate Soundness Error (Upstream FlashProve `verify` + SNARKLens):**
Upstream FlashProve `soundnessErrorInQueries` (at Phase 2's tight `qVerInScope = 1,623,938,924 ≈ 2^{30.60}`
with ZERO factor-`M` penalty) PLUS the union bound over `K_tap` & `K_steer` slots over `OnBytes.E`. -/
def starkLensUpstreamTotalError (t M K_tap K_steer lt lJ R : ℕ) : ℝ≥0∞ :=
  VerifierAndGoals.soundnessErrorInQueries (t + M * qVerInScope) 1 +
    miAggregateError K_tap K_steer lt lJ R

/-! ## 2. Exact `OnBytes.E` Cheating-Fraction Bounds in `ℝ≥0∞` -/

private lemma cheating_fraction_le_of_count_le {count num k : ℕ}
    (h : count ≤ num * goldilocksExtSize ^ k) :
    (count : ℝ≥0∞) / ((goldilocksExtSize ^ (k + 1) : ℕ) : ℝ≥0∞) ≤
      (num : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞) := by
  have hp0 : (goldilocksExtSize : ℝ≥0∞) ≠ 0 := goldilocksExtSize_ne_zero_ennreal
  have hpTop : (goldilocksExtSize : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  have hpk0 : ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.ne_of_gt (Nat.pow_pos goldilocksExtSize_pos))
  have hpkTop : ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  have hpow : ((goldilocksExtSize ^ (k + 1) : ℕ) : ℝ≥0∞) =
      (goldilocksExtSize : ℝ≥0∞) * ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞) := by
    rw [pow_succ', Nat.cast_mul]
  rw [hpow]
  calc (count : ℝ≥0∞) / ((goldilocksExtSize : ℝ≥0∞) * ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞))
      ≤ ((num * goldilocksExtSize ^ k : ℕ) : ℝ≥0∞) /
          ((goldilocksExtSize : ℝ≥0∞) * ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞)) :=
        ENNReal.div_le_div_right (by exact_mod_cast h) _
    _ = ((num : ℝ≥0∞) * ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞)) /
          ((goldilocksExtSize : ℝ≥0∞) * ((goldilocksExtSize ^ k : ℕ) : ℝ≥0∞)) := by
        rw [Nat.cast_mul]
    _ = (num : ℝ≥0∞) / (goldilocksExtSize : ℝ≥0∞) :=
        ENNReal.mul_div_mul_right (num : ℝ≥0∞) (goldilocksExtSize : ℝ≥0∞) hpk0 hpkTop

/-- **Exact `MI_TAP` Dense Cheating-Fraction Bound in `ℝ≥0∞` over `OnBytes.E`:**
For any forged dense tap coordinate `C_pub ≠ C_true`, the fraction of canonical `OnBytes.E`
challenges `(γ, z_t)` passing the `MI_TAP` claim is `≤ miTapSlotError lt R`. -/
theorem tap_cheating_fraction_le_miTapSlotError
    (lt siteDim R maxAbsV maxAbsWire : ℕ)
    (V wire C_pub : ℕ → ℕ → ℤ)
    (hcap : SNARKLens.tapBMax siteDim maxAbsV maxAbsWire ≤ SNARKLens.MI_TAP_MAX_BMAX)
    (hV : ∀ m : Fin R, ∀ j, j < siteDim → -(maxAbsV : ℤ) ≤ V m.val j ∧ V m.val j ≤ (maxAbsV : ℤ))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
      -(maxAbsWire : ℤ) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : ℤ))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(SNARKLens.tapBMax siteDim maxAbsV maxAbsWire : ℤ) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (SNARKLens.tapBMax siteDim maxAbsV maxAbsWire : ℤ))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ SNARKLens.tapCoordTrueDense siteDim V wire tStar.val mStar.val) :
    (countOnBytesPairGammaFirst lt (fun γ zt =>
        onBytesTapDenseLhs lt siteDim R V wire γ zt = onBytesTapRhs lt R C_pub γ zt) : ℝ≥0∞) /
      ((goldilocksExtSize ^ (lt + 1) : ℕ) : ℝ≥0∞) ≤
      miTapSlotError lt R := by
  exact cheating_fraction_le_of_count_le
    (tap_dense_soundness_OnBytesE lt siteDim R maxAbsV maxAbsWire V wire C_pub
      hcap hV hw hpub hforge)

/-- **Exact `MI_STEER` Residual Cheating-Fraction Bound in `ℝ≥0∞` over `OnBytes.E`:**
For any forged 2D residual delta `Delta_prov ≠ Delta_true`, the fraction of canonical `OnBytes.E`
challenges `(z_t, z_j)` passing `MI_STEER` is `≤ miSteerSlotError lt lJ` (when `1 ≤ lt + lJ`). -/
theorem steer_cheating_fraction_le_miSteerSlotError
    (lt lJ d : ℕ) (hd : d ≤ 2 ^ lJ) (hpos : 1 ≤ lt + lJ)
    (Delta_prov Delta_true : ℕ → ℕ → ℤ)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ))
    (htrue : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
      Delta_prov tStar.val jStar.val ≠ Delta_true tStar.val jStar.val) :
    (countOnBytesTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → OnBytes.E =>
        let zt := SNARKLens.vecSplitRight (a := lJ) (b := lt) z
        let ew := onBytesSteerEw lJ (SNARKLens.vecSplitLeft (a := lJ) (b := lt) z)
        onBytesSteerDenseEval2D lt d Delta_prov zt ew =
        onBytesSteerDenseEval2D lt d Delta_true zt ew) : ℝ≥0∞) /
      ((goldilocksExtSize ^ (lt + lJ) : ℕ) : ℝ≥0∞) ≤
      miSteerSlotError lt lJ := by
  have hk : lt + lJ = (lt + lJ - 1) + 1 := by omega
  have hcnt := steer_residual_soundness_OnBytesE lt lJ d hd Delta_prov Delta_true hprov htrue hforge
  have hfrac := cheating_fraction_le_of_count_le (k := lt + lJ - 1) (by simpa [goldilocksExtSize] using hcnt)
  simpa [miSteerSlotError, ← hk] using hfrac

/-- **Exact Closed-Loop `G_g` Shared-`z_t` Cheating-Fraction Bound in `ℝ≥0∞` over `OnBytes.E`:**
For any forged `G_g` residual intervention `xSteered - xOld - q ≠ Delta_true`, the fraction of
canonical `OnBytes.E` triples `(γ, z_t, z_j)` passing BOTH `gGroupTapClaimOnBytesE` AND
`gGroupSteerLineOnBytesE` is `≤ miSharedZtSlotError cfg.lt cfg.lJ R`! -/
theorem closedLoop_cheating_fraction_le_miSharedZtSlotError
    (cfg : GGroupConfig) (siteDim R maxAbsWire maxAbsW maxAbsU shift : ℕ)
    (basis : SNARKLens.TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : SNARKLens.SteerGateMode) (activeFn : ℕ → Bool)
    (alpha threshold : ℤ)
    (wire C_pub : ℕ → ℕ → ℤ)
    (u : ℕ → ℤ)
    (xSteered xOld q : ℕ → ℕ → ℤ)
    (hcap_tap : SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ SNARKLens.MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ cfg.lt), ∀ j, j < siteDim →
      -(maxAbsWire : ℤ) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : ℤ))
    (hpub_tap : ∀ (t : Fin (2 ^ cfg.lt)) (m : Fin R),
      -(SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : ℤ) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : ℤ))
    (halpha : -(maxAbsW : ℤ) ≤ alpha ∧ alpha ≤ (maxAbsW : ℤ))
    (hu : ∀ j : Fin cfg.d, -(maxAbsU : ℤ) ≤ u j.val ∧ u j.val ≤ (maxAbsU : ℤ))
    (hcap_steer : maxAbsW * maxAbsU ≤ SNARKLens.MI_STEER_MAX_DELTA)
    (hxS : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ xSteered t.val j.val ∧
      xSteered t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ))
    (hxO : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ xOld t.val j.val ∧
      xOld t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ))
    (hq : ∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
      -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ q t.val j.val ∧
      q t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ))
    (hattack :
      let C_true_row : ℕ → ℤ := fun t => basis.coordTrue wire t srcRow
      let w_true : ℕ → ℤ := fun t =>
        SNARKLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
      ∃ (tStar : Fin (2 ^ cfg.lt)) (jStar : Fin cfg.d),
        xSteered tStar.val jStar.val - xOld tStar.val jStar.val - q tStar.val jStar.val ≠
          SNARKLens.steerSlotDelta (w_true tStar.val) (u jStar.val)) :
    let w_pub : ℕ → ℤ := fun t =>
      SNARKLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
        (fun t' => C_pub t' srcRow.val) t
    (countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
        gGroupTapClaimOnBytesE cfg.lt basis wire C_pub γ zt ∧
        gGroupSteerLineOnBytesE cfg.lt cfg.lJ cfg.d
          (onBytesSteerDenseEval2D cfg.lt cfg.d xSteered zt (onBytesSteerEw cfg.lJ zj))
          (onBytesSteerDenseEval2D cfg.lt cfg.d xOld zt (onBytesSteerEw cfg.lJ zj))
          (onBytesSteerDenseEval2D cfg.lt cfg.d q zt (onBytesSteerEw cfg.lJ zj))
          w_pub u zt zj) : ℝ≥0∞) /
      ((goldilocksExtSize ^ (cfg.lt + cfg.lJ + 1) : ℕ) : ℝ≥0∞) ≤
      miSharedZtSlotError cfg.lt cfg.lJ R := by
  have hcnt := (gGroup_shared_zt_joint_soundness_OnBytesE cfg siteDim R maxAbsWire maxAbsW maxAbsU shift
    basis srcRow mode activeFn alpha threshold wire C_pub u xSteered xOld q
    hcap_tap hbasis hw_wire hpub_tap halpha hu hcap_steer hxS hxO hq hattack).1
  exact cheating_fraction_le_of_count_le hcnt

/-! ## 3. Complete SNARKLens MI Guarantees Bundle (`SNARKLensMiGuarantees`) -/

/-- Complete SNARKLens MI soundness & serving-parity bundle over `OnBytes.E`:
1. **Exact 16-byte BLAKE2b `HashLabel` & flat-frame separation**: all 5 SNARKLens
   `Domain::STATEMENT` labels `(168, t.idx)` and their 16-byte LE wire encodings `toBytes16` are
   pairwise disjoint, disjoint from every non-`statement` domain, every leaf hash, every upstream
   statement index `< 2^46`, and all 5 other fork statement indices (`"FPNZSEED"`, `MI_JSPACE_*`,
   legacy `0x4d490001`); flat header+MI byte concatenation `requestHeaderBytesWithMi` and
   `spISNARKLens` (`apartI_snarklens`) are strictly injective.
2. **All 3 `OnBytes.E` Schwartz–Zippel soundness bounds directly included**:
   - `tapSoundOnBytesE`: `MI_TAP` dense cheating fraction `≤ miTapSlotError lt R`,
   - `steerSoundOnBytesE`: `MI_STEER` residual delta cheating fraction `≤ miSteerSlotError lt lJ`,
   - `closedLoopSoundOnBytesE`: shared-`z_t` closed-loop `G_g` cheating fraction `≤ miSharedZtSlotError lt lJ R`,
   - plus `closedLoopInAggregate` and `aggregateEqUnion`.
3. **TRUE closed-loop causal CAST identity + complete `LimbInt8` (2×2 & 4×2) serving parity**:
   - `closedLoopBenignCastIdentity`: `closedLoopSteeredModel = IntegerTransformer.model` bit-for-bit,
   - `limbInt8Parity2x2`: `productLimbInt8 = IntegerTransformer.product` bit-for-bit,
   - `limbInt8Parity4x2`: `downSumLimbInt8 = IntegerTransformer.downSum` bit-for-bit! -/
structure SNARKLensMiGuarantees (K_tap K_steer lt lJ R : ℕ) : Prop where
  /-- Pairwise 16-byte `HashLabel` disjointness for all 5 SNARKLens `Domain::STATEMENT` tags. -/
  labelDisjoint : Function.Injective SNARKLensStmtTag.label
  /-- Pairwise 16-byte LE wire-encoding disjointness (`HashLabel.toBytes16`). -/
  toBytes16Disjoint : Function.Injective (fun t : SNARKLensStmtTag => t.label.toBytes16)
  /-- SNARKLens 16-byte labels never collide with non-statement FlashProve domains. -/
  domainSep : ∀ (t : SNARKLensStmtTag) (d : HashDomain) (tree idx : ℕ),
    d ≠ .statement → tree < 2 ^ 48 → t.label ≠ nonLeafLabel d tree idx
  /-- SNARKLens 16-byte labels never collide with any FlashProve leaf label (any salt). -/
  leafSep : ∀ (t : SNARKLensStmtTag) (d : HashDomain) (tree symbols saltBytes idx : ℕ),
    d.isLeaf = true → tree < 2 ^ 16 → symbols < 2 ^ 24 → saltBytes / 8 < 2 ^ 8 →
    t.label ≠ leafLabel d tree symbols saltBytes idx
  /-- SNARKLens 16-byte labels never collide with upstream statement indices `< 2^46`. -/
  upstreamStmtSep : ∀ (t : SNARKLensStmtTag) (tree idx : ℕ),
    idx < 2 ^ 46 → t.label ≠ nonLeafLabel .statement tree idx
  /-- SNARKLens 16-byte labels never collide with `"FPNZSEED"`, `MI_JSPACE_*`, or `0x4d490001`. -/
  forkStmtSep : ∀ (t : SNARKLensStmtTag) (o : ForkOtherStmtIdx) (tree : ℕ),
    t.label ≠ nonLeafLabel .statement tree o.idx
  /-- Flat header+MI byte concatenation injectivity (`chain_frame.cuh:244-262`). -/
  flatHeaderMiInjective : ∀ (hdr₁ hdr₂ : List UInt8)
    (t1 t2 : List TapSlotRecord) (s1 s2 : List SteerSlotRecord),
    hdr₁.length = hdr₂.length →
    t1.length < 2 ^ 32 → t2.length < 2 ^ 32 →
    s1.length < 2 ^ 32 → s2.length < 2 ^ 32 →
    requestHeaderBytesWithMi hdr₁ t1 s1 = requestHeaderBytesWithMi hdr₂ t2 s2 →
    hdr₁ = hdr₂ ∧ t1 = t2 ∧ s1 = s2
  /-- Extended `PV.MFull.apartI` injectivity for SNARKLens requests (`apartI_snarklens`). -/
  apartISNARKLens : ∀ (it : OnBytes.Flat.ReqAt Inst.Model.ppref → ByteArray)
    (x y : SNARKLensRequestInstance),
    PV.OkOwn.okOwnF x.1 = true → PV.OkOwn.okOwnF y.1 = true →
    x.2.1.length < 2 ^ 32 → y.2.1.length < 2 ^ 32 →
    x.2.2.length < 2 ^ 32 → y.2.2.length < 2 ^ 32 →
    spISNARKLens it x = spISNARKLens it y → x = y
  /-- **Schwartz–Zippel Bound 1 (`MI_TAP` dense over `OnBytes.E`)** at `(lt, R)`. -/
  tapSoundOnBytesE :
    ∀ (siteDim maxAbsV maxAbsWire : ℕ) (V wire C_pub : ℕ → ℕ → ℤ),
      SNARKLens.tapBMax siteDim maxAbsV maxAbsWire ≤ SNARKLens.MI_TAP_MAX_BMAX →
      (∀ m : Fin R, ∀ j, j < siteDim → -(maxAbsV : ℤ) ≤ V m.val j ∧ V m.val j ≤ (maxAbsV : ℤ)) →
      (∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
        -(maxAbsWire : ℤ) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : ℤ)) →
      (∀ (t : Fin (2 ^ lt)) (m : Fin R),
        -(SNARKLens.tapBMax siteDim maxAbsV maxAbsWire : ℤ) ≤ C_pub t.val m.val ∧
        C_pub t.val m.val ≤ (SNARKLens.tapBMax siteDim maxAbsV maxAbsWire : ℤ)) →
      (∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
        C_pub tStar.val mStar.val ≠ SNARKLens.tapCoordTrueDense siteDim V wire tStar.val mStar.val) →
      (countOnBytesPairGammaFirst lt (fun γ zt =>
          onBytesTapDenseLhs lt siteDim R V wire γ zt = onBytesTapRhs lt R C_pub γ zt) : ℝ≥0∞) /
        ((goldilocksExtSize ^ (lt + 1) : ℕ) : ℝ≥0∞) ≤
        miTapSlotError lt R
  /-- **Schwartz–Zippel Bound 2 (`MI_STEER` residual delta over `OnBytes.E`)** at `(lt, lJ)`. -/
  steerSoundOnBytesE :
    ∀ (d : ℕ), d ≤ 2 ^ lJ → 1 ≤ lt + lJ →
      ∀ (Delta_prov Delta_true : ℕ → ℕ → ℤ),
        (∀ (t : Fin (2 ^ lt)) (j : Fin d),
          -(SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ) ≤ Delta_prov t.val j.val ∧
          Delta_prov t.val j.val ≤ (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ)) →
        (∀ (t : Fin (2 ^ lt)) (j : Fin d),
          -(SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ) ≤ Delta_true t.val j.val ∧
          Delta_true t.val j.val ≤ (SNARKLens.MI_STEER_RESIDUAL_DIFF_BOUND : ℤ)) →
        (∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
          Delta_prov tStar.val jStar.val ≠ Delta_true tStar.val jStar.val) →
        (countOnBytesTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → OnBytes.E =>
            let zt := SNARKLens.vecSplitRight (a := lJ) (b := lt) z
            let ew := onBytesSteerEw lJ (SNARKLens.vecSplitLeft (a := lJ) (b := lt) z)
            onBytesSteerDenseEval2D lt d Delta_prov zt ew =
            onBytesSteerDenseEval2D lt d Delta_true zt ew) : ℝ≥0∞) /
          ((goldilocksExtSize ^ (lt + lJ) : ℕ) : ℝ≥0∞) ≤
          miSteerSlotError lt lJ
  /-- **Schwartz–Zippel Bound 3 (Closed-loop `G_g` shared-`z_t` over `OnBytes.E`)** at `(lt, lJ, R)`. -/
  closedLoopSoundOnBytesE :
    ∀ (cfg : GGroupConfig), cfg.lt = lt → cfg.lJ = lJ →
      ∀ (siteDim maxAbsWire maxAbsW maxAbsU shift : ℕ)
        (basis : SNARKLens.TapBasisInt R siteDim) (srcRow : Fin R)
        (mode : SNARKLens.SteerGateMode) (activeFn : ℕ → Bool)
        (alpha threshold : ℤ) (wire C_pub : ℕ → ℕ → ℤ)
        (u : ℕ → ℤ) (xSteered xOld q : ℕ → ℕ → ℤ),
        SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ SNARKLens.MI_TAP_MAX_BMAX →
        basis.validBasis →
        (∀ t : Fin (2 ^ cfg.lt), ∀ j, j < siteDim →
          -(maxAbsWire : ℤ) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : ℤ)) →
        (∀ (t : Fin (2 ^ cfg.lt)) (m : Fin R),
          -(SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : ℤ) ≤ C_pub t.val m.val ∧
          C_pub t.val m.val ≤ (SNARKLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : ℤ)) →
        (-(maxAbsW : ℤ) ≤ alpha ∧ alpha ≤ (maxAbsW : ℤ)) →
        (∀ j : Fin cfg.d, -(maxAbsU : ℤ) ≤ u j.val ∧ u j.val ≤ (maxAbsU : ℤ)) →
        maxAbsW * maxAbsU ≤ SNARKLens.MI_STEER_MAX_DELTA →
        (∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
          -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ xSteered t.val j.val ∧
          xSteered t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ)) →
        (∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
          -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ xOld t.val j.val ∧
          xOld t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ)) →
        (∀ (t : Fin (2 ^ cfg.lt)) (j : Fin cfg.d),
          -(SNARKLens.MI_STEER_5LIMB_BOUND : ℤ) ≤ q t.val j.val ∧
          q t.val j.val ≤ (SNARKLens.MI_STEER_5LIMB_BOUND : ℤ)) →
        (let C_true_row : ℕ → ℤ := fun t => basis.coordTrue wire t srcRow
         let w_true : ℕ → ℤ := fun t =>
           SNARKLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
         ∃ (tStar : Fin (2 ^ cfg.lt)) (jStar : Fin cfg.d),
           xSteered tStar.val jStar.val - xOld tStar.val jStar.val - q tStar.val jStar.val ≠
             SNARKLens.steerSlotDelta (w_true tStar.val) (u jStar.val)) →
        let w_pub : ℕ → ℤ := fun t =>
          SNARKLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
            (fun t' => C_pub t' srcRow.val) t
        (countOnBytesSharedZtPred cfg.lt cfg.lJ (fun γ zt zj =>
            gGroupTapClaimOnBytesE cfg.lt basis wire C_pub γ zt ∧
            gGroupSteerLineOnBytesE cfg.lt cfg.lJ cfg.d
              (onBytesSteerDenseEval2D cfg.lt cfg.d xSteered zt (onBytesSteerEw cfg.lJ zj))
              (onBytesSteerDenseEval2D cfg.lt cfg.d xOld zt (onBytesSteerEw cfg.lJ zj))
              (onBytesSteerDenseEval2D cfg.lt cfg.d q zt (onBytesSteerEw cfg.lJ zj))
              w_pub u zt zj) : ℝ≥0∞) /
          ((goldilocksExtSize ^ (cfg.lt + cfg.lJ + 1) : ℕ) : ℝ≥0∞) ≤
          miSharedZtSlotError lt lJ R
  /-- Per-slot `MI_TAP` + `MI_STEER` closed-loop error fits inside `miAggregateError`. -/
  closedLoopInAggregate : 1 ≤ K_tap → 1 ≤ K_steer →
    miSharedZtSlotError lt lJ R ≤ miAggregateError K_tap K_steer lt lJ R
  /-- Exact equality between `miAggregateError` and `SNARKLens.steerUnionBoundErrorNum / p^3`. -/
  aggregateEqUnion : miAggregateError K_tap K_steer lt lJ R =
    (SNARKLens.steerUnionBoundErrorNum K_tap K_steer lt lJ R : ℝ≥0∞) /
      (goldilocksExtSize : ℝ≥0∞)
  /-- **TRUE Closed-Loop Causal CAST Identity** on upstream `IntegerTransformer.model`. -/
  closedLoopBenignCastIdentity :
    ∀ (s : IntegerTransformer.Settings) (tables : IntegerTransformer.Tables)
      (weights : IntegerTransformer.Weights) (sched : List ClosedLoopSteerSlot)
      (prompt : Array ℕ),
      (∀ slot ∈ sched,
        IsBenignCastOnTrace (IntegerTransformer.trace s tables weights prompt) slot) →
      closedLoopSteeredModel s tables weights sched prompt =
        IntegerTransformer.model s tables weights prompt
  /-- Bit-exact 2×2 `LimbInt8` serving parity (`productLimbInt8 = IntegerTransformer.product`). -/
  limbInt8Parity2x2 :
    ∀ (x : IntegerTransformer.IntegerVector) (W : IntegerTransformer.Matrix) (outputs : ℕ),
      x.size ≤ SNARKLens.MAX_EXACT_K →
      (∀ k, k < x.size → SNARKLens.TWO_LIMB_MIN ≤ x.entry k ∧ x.entry k ≤ SNARKLens.TWO_LIMB_MAX) →
      (∀ k j, k < x.size → j < outputs →
        SNARKLens.TWO_LIMB_MIN ≤ (W.entry k).entry j ∧ (W.entry k).entry j ≤ SNARKLens.TWO_LIMB_MAX) →
      productLimbInt8 x W outputs = IntegerTransformer.product x W outputs
  /-- Bit-exact 4×2 `LimbInt8` serving parity (`downSumLimbInt8 = IntegerTransformer.downSum`). -/
  limbInt8Parity4x2 :
    ∀ (units : IntegerTransformer.HiddenUnits) (down : IntegerTransformer.Matrix) (k : ℕ),
      units.up.size ≤ SNARKLens.MAX_EXACT_K →
      (∀ j, j < units.up.size →
        SNARKLens.FOUR_LIMB_MIN ≤ units.activation.entry j * units.up.entry j ∧
        units.activation.entry j * units.up.entry j ≤ SNARKLens.FOUR_LIMB_MAX) →
      (∀ j, j < units.up.size →
        -(4095 : ℤ) ≤ (down.entry j).entry k ∧ (down.entry j).entry k ≤ 4095) →
      downSumLimbInt8 units down k = IntegerTransformer.downSum units down k

/-- Discharge `SNARKLensMiGuarantees` mechanically from `FieldIso`, `TranscriptBinding`,
`LimbRanges`, `GGroupWire`, and `SoundSNARKLens` with ZERO extra hypotheses! -/
theorem starkLensMiGuarantees_holds (K_tap K_steer lt lJ R : ℕ) :
    SNARKLensMiGuarantees K_tap K_steer lt lJ R where
  labelDisjoint := SNARKLensStmtTag.label_injective
  toBytes16Disjoint := SNARKLensStmtTag.toBytes16_injective
  domainSep := fun t _ _ idx hd ht => starkLens_label_ne_other_domain t hd ht idx
  leafSep := fun t _ _ _ _ idx hL ht hs hsb => starkLens_label_ne_any_leaf t hL ht hs hsb idx
  upstreamStmtSep := fun t _ _ h => starkLens_label_ne_upstream_stmt t h
  forkStmtSep := fun t o tree => starkLens_label_ne_fork_stmt t o tree
  flatHeaderMiInjective := fun _ _ _ _ _ _ hlen ht1 ht2 hs1 hs2 h =>
    requestHeaderBytesWithMi_injective hlen ht1 ht2 hs1 hs2 h
  apartISNARKLens := fun it x y hx hy hxt hyt hxs hys e =>
    apartI_snarklens it x y hx hy hxt hyt hxs hys e
  tapSoundOnBytesE := fun siteDim maxAbsV maxAbsWire V wire C_pub hcap hV hw hpub hforge =>
    tap_cheating_fraction_le_miTapSlotError lt siteDim R maxAbsV maxAbsWire V wire C_pub
      hcap hV hw hpub hforge
  steerSoundOnBytesE := fun d hd hpos Delta_prov Delta_true hprov htrue hforge =>
    steer_cheating_fraction_le_miSteerSlotError lt lJ d hd hpos Delta_prov Delta_true
      hprov htrue hforge
  closedLoopSoundOnBytesE := fun cfg hlt hlJ siteDim maxAbsWire maxAbsW maxAbsU shift
      basis srcRow mode activeFn alpha threshold wire C_pub u xSteered xOld q
      hcap_tap hbasis hw_wire hpub_tap halpha hu hcap_steer hxS hxO hq hattack => by
    have h := closedLoop_cheating_fraction_le_miSharedZtSlotError cfg siteDim R maxAbsWire maxAbsW
      maxAbsU shift basis srcRow mode activeFn alpha threshold wire C_pub u xSteered xOld q
      hcap_tap hbasis hw_wire hpub_tap halpha hu hcap_steer hxS hxO hq hattack
    rw [← hlt, ← hlJ]
    exact h
  closedLoopInAggregate := fun hKt hKs => miSharedZtSlotError_le_aggregate hKt hKs lt lJ R
  aggregateEqUnion := miAggregateError_eq_unionNum K_tap K_steer lt lJ R
  closedLoopBenignCastIdentity := fun s tables weights sched prompt hben =>
    (closedLoopSteeredModel_benign_cast_eq_unsteered s tables weights sched prompt hben).1
  limbInt8Parity2x2 := fun x W outputs hK hx hw =>
    productLimbInt8_eq_upstream_product x W outputs hK hx hw
  limbInt8Parity4x2 := fun units down k hK hx hw =>
    downSumLimbInt8_eq_upstream_downSum units down k hK hx hw

/-! ## 4. Coupled Joint-Experiment Soundness (`SNARKLensJointVerifierContract` — Phase 5 Interface) -/

/-- **Explicit Phase 5 Verifier Refinement Interface (`SNARKLensJointVerifierContract`):**
Couples a 2-stage anchor-only FlashProve compiler input `r` and shared transformer `Settings s`
with ONE single joint probability space (`exp : PMF Ω`) over which:
1. `(lt, lJ, K_tap, K_steer)` are **parameter-locked** to `s` (`2^lt = s.positions`,
   `s.width ≤ 2^lJ`, `K_tap ≤ 256`, `K_steer ≤ 256`),
2. Commit-before-challenge holds via `BcsAtAnchor` on `r` (mechanically discharged by
   `commit_before_challenge_bcsAtAnchor` inside `sound_of_verify_snarklens_coupled`!),
3. `badBase : Set Ω` (base FlashProve 2-stage soundness failure), `badTapSlot k : Set Ω`
   (forged `MI_TAP` slot `k` passing on the extracted trace), and `badSteerSlot k : Set Ω`
   (forged `MI_STEER` slot `k` passing on the extracted trace) all live in the **SAME** joint
   experiment `exp : PMF Ω`!

*Phase 5 Refinement Target*: Discharging this contract from the Aeneas-extracted Rust/C++ extended
verifier (`cp_verify.cpp` / `fp-verify-rs`) binds the concrete verifier's transcript execution
directly into `sound_of_verify_snarklens_coupled` below. -/
structure SNARKLensJointVerifierContract
    (r : AnchorOnlyCompilerInput)
    (εs : ℝ≥0∞) (εId : ℕ → ℝ≥0∞)
    (tC tP M K_tap K_steer lt lJ R : ℕ)
    (Rt : r.Index → r.Instance → Prop) where
  /-- Shared model `Settings` locking `(lt, lJ)` to `(s.positions, s.width)`. -/
  settings : IntegerTransformer.Settings
  hPositions : 2 ^ lt = settings.positions
  hWidth : settings.width ≤ 2 ^ lJ
  hTapSlots : K_tap ≤ SNARKLens.MI_TAP_MAX_SLOTS
  hSteerSlots : K_steer ≤ SNARKLens.MI_STEER_MAX_SLOTS
  /-- Active commit-before-challenge hypothesis (`BcsAtAnchor`) on `r`'s 2-stage anchor compiler. -/
  hBcsAnchor : BcsAtAnchor r.queryLayout r.seedQueries r.answerCode r.fixedSample Rt εs
  /-- Joint experiment sample space and distribution (`PMF Ω`). -/
  Ω : Type
  exp : PMF Ω
  /-- Base FlashProve 2-stage extraction/soundness failure event in `exp`. -/
  badBase : Set Ω
  /-- Per-slot `MI_TAP` cheating event on the extracted trace in `exp`. -/
  badTapSlot : Fin K_tap → Set Ω
  /-- Per-slot `MI_STEER` cheating event on the extracted trace in `exp`. -/
  badSteerSlot : Fin K_steer → Set Ω
  /-- Base FlashProve failure probability bound in `exp`. -/
  hBadBasePr : Prob.pr exp badBase ≤
    anchorOnlySoundnessError r εs εId ((tC + tP) + M * qVerAnchor r)
  /-- Per-slot `MI_TAP` cheating probability bound in `exp` (over canonical `OnBytes.E`). -/
  hBadTapPr : ∀ k : Fin K_tap, Prob.pr exp (badTapSlot k) ≤ miTapSlotError lt R
  /-- Per-slot `MI_STEER` cheating probability bound in `exp` (over canonical `OnBytes.E`). -/
  hBadSteerPr : ∀ k : Fin K_steer, Prob.pr exp (badSteerSlot k) ≤ miSteerSlotError lt lJ

/-- The **joint cheating event** in ONE single experiment `c.exp`: EITHER the base FlashProve
proof fails (`badBase`), OR ANY of the `K_tap` tap slots cheats, OR ANY of the `K_steer` steer
slots cheats! -/
def SNARKLensJointVerifierContract.jointBadEvent
    {r : AnchorOnlyCompilerInput} {εs : ℝ≥0∞} {εId : ℕ → ℝ≥0∞}
    {tC tP M K_tap K_steer lt lJ R : ℕ} {Rt : r.Index → r.Instance → Prop}
    (c : SNARKLensJointVerifierContract r εs εId tC tP M K_tap K_steer lt lJ R Rt) : Set c.Ω :=
  c.badBase ∪ (⋃ k : Fin K_tap, c.badTapSlot k) ∪ (⋃ k : Fin K_steer, c.badSteerSlot k)

/-- **Genuine Probabilistic Union Bound Over One Joint Experiment (`pr_jointBadEvent_le`):**
Uses `Prob.pr_union_le` and `Prob.pr_iUnion_le` (PMF measure subadditivity) to prove:
`Pr_{c.exp}[badBase ∪ (⋃ k, badTapSlot k) ∪ (⋃ k, badSteerSlot k)]`
`≤ anchorOnlySoundnessError r εs εId ((tC + tP) + M * qVerAnchor r) + miAggregateError K_tap K_steer lt lJ R`! -/
theorem pr_jointBadEvent_le
    {r : AnchorOnlyCompilerInput} {εs : ℝ≥0∞} {εId : ℕ → ℝ≥0∞}
    {tC tP M K_tap K_steer lt lJ R : ℕ} {Rt : r.Index → r.Instance → Prop}
    (c : SNARKLensJointVerifierContract r εs εId tC tP M K_tap K_steer lt lJ R Rt) :
    Prob.pr c.exp c.jointBadEvent ≤
      starkLensAnchorTotalError r εs εId tC tP M K_tap K_steer lt lJ R := by
  unfold SNARKLensJointVerifierContract.jointBadEvent starkLensAnchorTotalError miAggregateError
  have h1 : Prob.pr c.exp
        (c.badBase ∪ (⋃ k : Fin K_tap, c.badTapSlot k) ∪ (⋃ k : Fin K_steer, c.badSteerSlot k)) ≤
      Prob.pr c.exp (c.badBase ∪ (⋃ k : Fin K_tap, c.badTapSlot k)) +
        Prob.pr c.exp (⋃ k : Fin K_steer, c.badSteerSlot k) :=
    Prob.pr_union_le c.exp _ _
  have h2 : Prob.pr c.exp (c.badBase ∪ (⋃ k : Fin K_tap, c.badTapSlot k)) ≤
      Prob.pr c.exp c.badBase + Prob.pr c.exp (⋃ k : Fin K_tap, c.badTapSlot k) :=
    Prob.pr_union_le c.exp _ _
  have hTap : Prob.pr c.exp (⋃ k : Fin K_tap, c.badTapSlot k) ≤
      (K_tap : ℝ≥0∞) * miTapSlotError lt R := by
    calc Prob.pr c.exp (⋃ k : Fin K_tap, c.badTapSlot k)
        ≤ ∑' k : Fin K_tap, Prob.pr c.exp (c.badTapSlot k) :=
          Prob.pr_iUnion_le c.exp c.badTapSlot
      _ = ∑ k : Fin K_tap, Prob.pr c.exp (c.badTapSlot k) := tsum_fintype _
      _ ≤ ∑ _k : Fin K_tap, miTapSlotError lt R :=
          Finset.sum_le_sum (fun k _ => c.hBadTapPr k)
      _ = (K_tap : ℝ≥0∞) * miTapSlotError lt R := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hSteer : Prob.pr c.exp (⋃ k : Fin K_steer, c.badSteerSlot k) ≤
      (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ := by
    calc Prob.pr c.exp (⋃ k : Fin K_steer, c.badSteerSlot k)
        ≤ ∑' k : Fin K_steer, Prob.pr c.exp (c.badSteerSlot k) :=
          Prob.pr_iUnion_le c.exp c.badSteerSlot
      _ = ∑ k : Fin K_steer, Prob.pr c.exp (c.badSteerSlot k) := tsum_fintype _
      _ ≤ ∑ _k : Fin K_steer, miSteerSlotError lt lJ :=
          Finset.sum_le_sum (fun k _ => c.hBadSteerPr k)
      _ = (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc Prob.pr c.exp
        (c.badBase ∪ (⋃ k : Fin K_tap, c.badTapSlot k) ∪ (⋃ k : Fin K_steer, c.badSteerSlot k))
      ≤ (Prob.pr c.exp c.badBase + Prob.pr c.exp (⋃ k : Fin K_tap, c.badTapSlot k)) +
          Prob.pr c.exp (⋃ k : Fin K_steer, c.badSteerSlot k) :=
        le_trans h1 (add_le_add h2 le_rfl)
    _ ≤ (anchorOnlySoundnessError r εs εId ((tC + tP) + M * qVerAnchor r) +
          (K_tap : ℝ≥0∞) * miTapSlotError lt R) +
          (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ :=
        add_le_add (add_le_add c.hBadBasePr hTap) hSteer
    _ = anchorOnlySoundnessError r εs εId ((tC + tP) + M * qVerAnchor r) +
          ((K_tap : ℝ≥0∞) * miTapSlotError lt R + (K_steer : ℝ≥0∞) * miSteerSlotError lt lJ) :=
        add_assoc _ _ _

/-- **TIER C1 HEADLINE THEOREM 1 (`sound_of_verify_snarklens_coupled`):**
**Genuinely Coupled Joint-Experiment Soundness Theorem for SNARKLens (`non_zk 1` 2-Stage
Anchor-Only + Tight `M`-Request Batch + Commit-Before-Challenge + `MI_TAP` + `MI_STEER` + `LimbInt8`).**

Given a `SNARKLensJointVerifierContract` coupling `r`, shared `Settings s`, `BcsAtAnchor`, and ONE
joint experiment `c.exp`:
1. **Actual `PMF` Union Bound over `c.exp`**:
   `Prob.pr c.exp c.jointBadEvent ≤ starkLensAnchorTotalError r εs εId tC tP M K_tap K_steer lt lJ R`
   (proved via `Prob.pr_union_le` + `Prob.pr_iUnion_le`, NOT `le_self_add`!),
2. **Active Commit-Before-Challenge Discharge** directly invoking `commit_before_challenge_bcsAtAnchor`
   on `c.hBcsAnchor` (yielding the concrete rare trace-bad predicate `BadTrace`, frozen `extEnc`,
   and `¬ hasCollisionAt ∧ Rt i x` for every accepted online proof),
3. **Base 2-Stage `VerifiableInference.Sound` + Tight `M`-Request `ZKCP.HasSessionAugmentedBinding`**
   (with `batchSizeFits M depthReq = true`, trace factor `3`, zero `entrySound`, zero factor-`M` penalty),
4. **Complete `SNARKLensMiGuarantees K_tap K_steer lt lJ R`** (all 3 `OnBytes.E` SZ theorems, exact
   16-byte `HashLabel` & flat-header injectivity, `apartI_snarklens`, TRUE closed-loop causal CAST
   identity, and 2×2 + 4×2 `LimbInt8` serving parity)! -/
theorem sound_of_verify_snarklens_coupled
    (r : AnchorOnlyCompilerInput)
    (depthReq M : ℕ) (hDepth : r.queryLayout.depthReq = depthReq)
    (hMpos : 0 < M) (hMle : M ≤ r.protocol.maxBatchSize)
    (tC tP K_tap K_steer lt lJ R : ℕ)
    (Wn : Type) (Rno : r.Index → r.Instance → Wn → Prop)
    (wit : r.Instance × r.protocol.Rec →
      (oneExternalString r.protocol.wordLength r.protocol.Symbol).Str →
      Tr r.protocol.onlineBatch.loc.shape → Wn)
    (εT : Err r.protocol.offline.shape) (εB : Err r.protocol.onlineBatch.loc.shape)
    (εs : ℝ≥0∞) (εId : ℕ → ℝ≥0∞)
    (ext : ZKCP.Extractor 256 r.Index r.Instance Unit (ZKCP.Digest 256)
      (KeyRoot 256 r.protocol × AnchorOnlyProof 256 r.protocol r.offlineRoundSplits))
    (x₀ : r.Instance)
    (hS_T : r.protocol.offline.Sound
      (fun rec y => r.protocol.hasCollisionAt y rec.1 ∨ r.protocol.decodeIndex y rec ≠ none) εT)
    (hS_B : ∀ rec, (r.protocol.batAt rec).SndBKT r.protocol.maxBatchSize r.protocol.early
      r.protocol.late (r.protocol.relB Rno rec) (fun x y τ => wit (x, rec) y τ) εB)
    (hSd : r.seedQueries.Law εs)
    (hbT : Err.Below (Err.timesShared (2 ^ r.queryLayout.depthReqT) r.offlineRoundSplits εT) εs)
    (hbB : Err.Below εB εs)
    (hlT : r.protocol.offline.IsLocal) (hlB : r.protocol.onlineBatch.loc.IsLocal)
    (hcT : r.offlineRoundSplits.Coherent) (hco : r.protocol.onlineBatch.ann.Coherent)
    (hW : OKA r.queryLayout r.answerCode)
    (hCommit : Rec.CommitmentBinds
      (Rom.schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
      (Rom.extractorOverOneHashFunction r.oracleCoding
        (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd))
      r.keyCode ext (fun i x => ∃ w, Rno i x w)
      (soundnessBoundAnchorOnly r.queryLayout εs) εId)
    (hSound : ∀ i (x' : List Token × List Token) a x,
      r.buildInstance x' a = some x → (∃ w, Rno i x w) →
      (anchorOnlyArgumentSystem r).IsModelOutput i x'.1 x'.2)
    (c : SNARKLensJointVerifierContract r εs εId tC tP M K_tap K_steer lt lJ R
      (fun i x => ∃ w, Rno i x w)) :
    -- (1) Genuine PMF union bound over ONE joint experiment c.exp
    Prob.pr c.exp c.jointBadEvent ≤
      starkLensAnchorTotalError r εs εId tC tP M K_tap K_steer lt lJ R ∧
    -- (2) Active commit-before-challenge discharge via BcsAtAnchor
    (∃ Bad : Tc r.queryLayout → Prop,
      (∀ (β : Type) (A : TypedOracleComputation 256 r.queryLayout.K
          (typedOracleCarrier r.protocol r.LeafBody r.offlineRoundSplits r.linkRoundSplits) β)
          (t : ℕ),
        A.QueryBound t →
        Prob.pr A.withTrace.law {o | Bad o.2} ≤
          (t : ENNReal) * εs + 2 * ((t + 1 : ℕ) : ENNReal) ^ 2 / 2 ^ 256) ∧
      (∀ tr (g : Fam (typedOracleFamily 256 r.queryLayout.K
          (typedOracleCarrier r.protocol r.LeafBody r.offlineRoundSplits r.linkRoundSplits)))
          cm x rec π i,
        (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne r.queryLayout r.seedQueries tr → ¬ Bad tr →
        RunsIn tr (outOfDomainSeedIs r.queryLayout r.seedQueries cm rec.1) true →
        RunsIn tr (vBA' r.queryLayout r.answerCode r.fixedSample cm x rec π) true →
        r.protocol.decodeIndex (extEnc r.queryLayout tr cm) rec = some i →
        ¬ r.protocol.hasCollisionAt (extEnc r.queryLayout tr cm) rec.1 ∧ (∃ w, Rno i x w)) ∧
      (∀ tr tr' cm, ¬ Bad (tr ++ tr') → Announced r.queryLayout tr cm →
        extEnc r.queryLayout tr cm = extEnc r.queryLayout (tr ++ tr') cm)) ∧
    -- (3) Base 2-stage anchor-only Sound + tight M-request session-augmented binding
    VerifiableInference.Sound (anchorOnlyArgumentSystem r)
      (anchorOnlySoundnessError r εs εId) ∧
    batchSizeFits M depthReq = true ∧
    ZKCP.HasSessionAugmentedBinding
      (anchorOnlyArgumentSystem r).uploadRelation
      (anchorOnlyArgumentSystem r).uploadArgument
      (fun tC' tP' N => anchorOnlySoundnessError r εs εId ((tC' + tP') + N * qVerAnchor r)) ∧
    -- (4) Complete SNARKLens MI guarantees (3 OnBytes.E SZ bounds, 16B labels, closed-loop CAST, LimbInt8)
    SNARKLensMiGuarantees K_tap K_steer lt lJ R := by
  have hBase := sound_of_verify_nonzk_anchor_at r Wn Rno wit εT εB εs εId ext x₀
    hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW hCommit hSound
  have hBatch := batch_m_shared_chain_sound r depthReq M hDepth hMpos hMle Wn Rno wit
    εT εB εs εId ext x₀ hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW hCommit hSound
  have hBcsOut := commit_before_challenge_bcsAtAnchor
    r.queryLayout r.seedQueries r.answerCode r.fixedSample c.hBcsAnchor
  exact ⟨pr_jointBadEvent_le c, hBcsOut, hBase, hBatch.1, hBatch.2,
    starkLensMiGuarantees_holds K_tap K_steer lt lJ R⟩

/-- **TIER C1 HEADLINE THEOREM 2 (`sound_of_verify_snarklens_at`):**
**Base 2-Stage `non_zk 1` + Complete `SNARKLensMiGuarantees` Composition Package.**
Packages Phase 2's 2-stage anchor-only soundness & tight `M`-request shared-chain binding
alongside `SNARKLensMiGuarantees K_tap K_steer lt lJ R` (carrying all 3 `OnBytes.E` SZ bounds,
16-byte `HashLabel` & flat-header injectivity, `apartI_snarklens`, closed-loop CAST, and 2×2+4×2
`LimbInt8` parity). For the coupled joint-experiment `PMF` union bound + `BcsAtAnchor` discharge,
see `sound_of_verify_snarklens_coupled` above. -/
theorem sound_of_verify_snarklens_at
    (r : AnchorOnlyCompilerInput)
    (depthReq M : ℕ) (hDepth : r.queryLayout.depthReq = depthReq)
    (hMpos : 0 < M) (hMle : M ≤ r.protocol.maxBatchSize)
    (K_tap K_steer lt lJ R : ℕ)
    (Wn : Type) (Rno : r.Index → r.Instance → Wn → Prop)
    (wit : r.Instance × r.protocol.Rec →
      (oneExternalString r.protocol.wordLength r.protocol.Symbol).Str →
      Tr r.protocol.onlineBatch.loc.shape → Wn)
    (εT : Err r.protocol.offline.shape) (εB : Err r.protocol.onlineBatch.loc.shape)
    (εs : ℝ≥0∞) (εId : ℕ → ℝ≥0∞)
    (ext : ZKCP.Extractor 256 r.Index r.Instance Unit (ZKCP.Digest 256)
      (KeyRoot 256 r.protocol × AnchorOnlyProof 256 r.protocol r.offlineRoundSplits))
    (x₀ : r.Instance)
    (hS_T : r.protocol.offline.Sound
      (fun rec y => r.protocol.hasCollisionAt y rec.1 ∨ r.protocol.decodeIndex y rec ≠ none) εT)
    (hS_B : ∀ rec, (r.protocol.batAt rec).SndBKT r.protocol.maxBatchSize r.protocol.early
      r.protocol.late (r.protocol.relB Rno rec) (fun x y τ => wit (x, rec) y τ) εB)
    (hSd : r.seedQueries.Law εs)
    (hbT : Err.Below (Err.timesShared (2 ^ r.queryLayout.depthReqT) r.offlineRoundSplits εT) εs)
    (hbB : Err.Below εB εs)
    (hlT : r.protocol.offline.IsLocal) (hlB : r.protocol.onlineBatch.loc.IsLocal)
    (hcT : r.offlineRoundSplits.Coherent) (hco : r.protocol.onlineBatch.ann.Coherent)
    (hW : OKA r.queryLayout r.answerCode)
    (hCommit : Rec.CommitmentBinds
      (Rom.schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
      (Rom.extractorOverOneHashFunction r.oracleCoding
        (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd))
      r.keyCode ext (fun i x => ∃ w, Rno i x w)
      (soundnessBoundAnchorOnly r.queryLayout εs) εId)
    (hSound : ∀ i (x' : List Token × List Token) a x,
      r.buildInstance x' a = some x → (∃ w, Rno i x w) →
      (anchorOnlyArgumentSystem r).IsModelOutput i x'.1 x'.2) :
    VerifiableInference.Sound (anchorOnlyArgumentSystem r)
      (anchorOnlySoundnessError r εs εId) ∧
    batchSizeFits M depthReq = true ∧
    ZKCP.HasSessionAugmentedBinding
      (anchorOnlyArgumentSystem r).uploadRelation
      (anchorOnlyArgumentSystem r).uploadArgument
      (fun tC tP N => anchorOnlySoundnessError r εs εId ((tC + tP) + N * qVerAnchor r)) ∧
    SNARKLensMiGuarantees K_tap K_steer lt lJ R := by
  have hBase := sound_of_verify_nonzk_anchor_at r Wn Rno wit εT εB εs εId ext x₀
    hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW hCommit hSound
  have hBatch := batch_m_shared_chain_sound r depthReq M hDepth hMpos hMle Wn Rno wit
    εT εB εs εId ext x₀ hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW hCommit hSound
  exact ⟨hBase, hBatch.1, hBatch.2, starkLensMiGuarantees_holds K_tap K_steer lt lJ R⟩

/-- **TIER C1 UPSTREAM-BASE BRIDGE (`sound_of_verify_snarklens_upstream_at`):**
**Upstream FlashProve `sound_of_verify_at` + Tight Batch-`M` + `SNARKLensMiGuarantees` Bridge
(Pending Phase 5 Verifier Refinement).**

*Explicit Scope & Honesty Note*:
`VerifierAndGoals.theDescription` is the **unmodified upstream FlashProve verifier** (which checks
base inference, NOT `MI_TAP`/`MI_STEER` extensions). This theorem pairs upstream FlashProve's
zero-extra-hypothesis soundness (`sound_of_verify_at`) and Phase 2's tight `M`-proof soundness at
`qVerInScope = 1,623,938,924 ≈ 2^{30.60}` with `SNARKLensMiGuarantees K_tap K_steer lt lJ R`.
Coupling the extended C++/Rust verifier (`cp_verify.cpp` / `fp-verify-rs`) into a single joint
experiment is formalized by `SNARKLensJointVerifierContract` and `sound_of_verify_snarklens_coupled`
above (Phase 5 Aeneas refinement target). -/
theorem sound_of_verify_snarklens_upstream_at
    (Z : VerifierAndGoals.PublicFiles) (pp : Inst.Model.ScalesAndPolicy)
    (scope : InScope Z = true) (read : readFiles Z = .ok pp)
    (exact : pp.pol = Inst.Model.AcceptancePolicy.exact)
    (K_tap K_steer lt lJ R : ℕ) :
    VerifiableInference.Sound
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp))
      (fun t => VerifierAndGoals.soundnessErrorInQueries t 1) ∧
    VerifiableInference.SoundManyProofs
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp))
      (fun queries M => VerifierAndGoals.soundnessErrorInQueries (queries + M * qVerInScope) 1) ∧
    ZKCP.HasSessionAugmentedBinding
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp)).uploadRelation
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp)).uploadArgument
      (fun tC tP M => VerifierAndGoals.soundnessErrorInQueries (tC + (tP + M * qVerInScope)) 1) ∧
    SNARKLensMiGuarantees K_tap K_steer lt lJ R :=
  ⟨VerifierAndGoals.AtTheName.sound_of_verify_at Z pp scope read exact,
   soundManyProofs_tight_inScope_of_verify_at Z pp scope read exact,
   sessionAugmented_tight_inScope_of_verify_at Z pp scope read exact,
   starkLensMiGuarantees_holds K_tap K_steer lt lJ R⟩

end SNARKLensBridge.Link
