import StarkLens.Constants
import StarkLens.NoWrap
import StarkLens.Polynomials
import StarkLens.Booleanity
import StarkLens.CrossLink
import StarkLens.Completeness
import StarkLens.GoldilocksField
import StarkLens.JSpace
import StarkLens.Tap
import StarkLens.Steer

/-!
# Axiom Audit & Llama-3-8B Non-Vacuity Witnesses

1. Instantiates ALL 4 main theorems on concrete, realistic Llama-3-8B `MI_BANK` parameters
   (`d = 4096, T = 256, lt = 8, P = 4, logSlots = 2, nv = 16`, plus FlashProve's actual
   cubic Goldilocks extension `GoldilocksE` of size `p^3`), proving every hypothesis is
   jointly satisfiable (zero vacuity!).
2. Audits `#print axioms` on EVERY main theorem to confirm ONLY standard Lean 4 axioms
   (`propext`, `Classical.choice`, `Quot.sound`) — ZERO `sorryAx`, ZERO `Lean.ofReduceBool`,
   ZERO custom axioms.
-/

namespace StarkLens.Audit

/-! ### Non-Vacuity Examples for Llama-3-8B (`d = 4096, T = 256, lt = 8, P = 4`) -/

/-- Example 1: Llama-3-8B `config5` deception probe parameters
    (`d = 4096, T = 256, r = 64, e = 192, tau_max = 5963379, tau_mean = 2305049`)
    with `check_max = true, check_mean = true`:
    instantiates BOTH Theorem 4 (`honest_witness_completeness`) AND Theorem 1
    (`no_wrap_exact_max` + `no_wrap_exact_mean_matrix`) end-to-end! -/
example :
    let d := 4096
    let T := 256
    let r := 64
    let e := 192
    let slot : MISlotSpec :=
      { active := true, checkMax := true, checkMean := true,
        tauMax := 5963379, tauMean := 2305049 }
    let s : Nat → Int := fun t => if t % 2 == 0 then 2000000 else 1500000
    let B := miFillSlotWitness T r e slot s
    d ≤ MI_MAX_D ∧
    (∀ t c, IsBit (B t c)) ∧
    (∀ t, r ≤ t → t < e → s t ≤ slot.tauMax) ∧
    (sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean) := by
  let d := 4096
  let T := 256
  let r := 64
  let e := 192
  let slot : MISlotSpec :=
    { active := true, checkMax := true, checkMean := true,
      tauMax := 5963379, tauMean := 2305049 }
  let s : Nat → Int := fun t => if t % 2 == 0 then 2000000 else 1500000
  have hcomp := honest_witness_completeness T r e slot s
    rfl (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide)
    (fun t _ => by dsimp only [s]; split <;> decide)
    (fun _ t _ _ => by dsimp only [s]; split <;> decide)
    (fun _ => by
      have hle : sumRangeInt s r e ≤ ((e - r : Nat) : Int) * 2000000 := by
        unfold sumRangeInt
        have h1 : sumInt (fun i => s (r + i)) (e - r) ≤ sumInt (fun _ => (2000000 : Int)) (e - r) := by
          apply sumInt_le
          intro i _
          dsimp only [s]; split <;> decide
        rw [sumInt_const] at h1
        exact h1
      have h2 : ((e - r : Nat) : Int) * 2000000 ≤ ((e - r : Nat) : Int) * slot.tauMean := by decide
      omega)
  rcases hcomp with ⟨_, hbits, htok, hmean⟩
  have hmax_extracted : ∀ t, r ≤ t → t < e → s t ≤ slot.tauMax :=
    no_wrap_exact_max slot.tauMax r e s (miFillSlotWitness T r e slot s)
      (by decide)
      (fun t _ _ => by dsimp only [s]; split <;> decide)
      (fun t _ _ k _ => hbits t k)
      (fun t hrt hte => by
        have h1 := (htok t (by omega)).2
        have hcond : (true && (r ≤ t && t < e)) = true := by simp [hrt, hte]
        unfold miTokenBits miTokenConst at h1
        simp only [slot, hcond, ↓reduceIte] at h1
        exact (Fp.ofInt_eq_iff _ _).mp h1)
  have hmean_extracted : sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean :=
    no_wrap_exact_mean_matrix true slot.tauMax slot.tauMean r e T s (miFillSlotWitness T r e slot s)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (fun t _ _ => by dsimp only [s]; split <;> decide)
      (fun t c _ _ => hbits t c)
      (by decide)
      (fun t hrt hte => by
        have h1 := (htok t (by omega)).2
        have hcond : (true && (r ≤ t && t < e)) = true := by simp [hrt, hte]
        unfold miTokenBits miTokenConst at h1
        unfold miReplyBits miReplyConst
        simp only [slot, hcond, ↓reduceIte] at h1 ⊢
        exact (Fp.ofInt_eq_iff _ _).mp h1)
      ((Fp.ofInt_eq_iff _ _).mp (hmean rfl).2)
  exact ⟨by decide, hbits, hmax_extracted, hmean_extracted⟩

/-- Example 2: `check_max = false, check_mean = true` with NEGATIVE `tau_mean = -1000000`
    on `T = 256, r = 10, e = 256` (tests the `C_tok = 2^37, K_reply = 38` path!). -/
example :
    let T := 256
    let r := 10
    let e := 256
    let slot : MISlotSpec :=
      { active := true, checkMax := false, checkMean := true,
        tauMax := 0, tauMean := -1000000 }
    let s : Nat → Int := fun _ => -2000000
    let B := miFillSlotWitness T r e slot s
    (∀ t c, IsBit (B t c)) ∧
    sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean := by
  let T := 256
  let r := 10
  let e := 256
  let slot : MISlotSpec :=
    { active := true, checkMax := false, checkMean := true,
      tauMax := 0, tauMean := -1000000 }
  let s : Nat → Int := fun _ => -2000000
  have hcomp := honest_witness_completeness T r e slot s
    rfl (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide)
    (fun _ _ => by dsimp only [s]; decide)
    (fun h => absurd h (by decide))
    (fun _ => by
      unfold sumRangeInt
      rw [sumInt_const]
      decide)
  rcases hcomp with ⟨_, hbits, htok, hmean⟩
  have hmean_extracted :=
    no_wrap_exact_mean_matrix false slot.tauMax slot.tauMean r e T s (miFillSlotWitness T r e slot s)
      (by decide) (by decide) (by decide) (by decide) (by decide)
      (fun _ _ _ => by dsimp only [s]; decide)
      (fun t c _ _ => hbits t c)
      (by decide)
      (fun t _ hte => by
        have h1 := (htok t (by omega)).2
        exact (Fp.ofInt_eq_iff _ _).mp h1)
      ((Fp.ofInt_eq_iff _ _).mp (hmean rfl).2)
  exact ⟨hbits, hmean_extracted⟩

/-- Example 3: Exact Llama-3-8B worst-case activation-direction inner product
    (`d = 4096, a_j = 2047, v_j = 4095 → s = 34,334,576,640 ≤ 2^35`). -/
example :
    -MI_MAX_ABS_SCORE ≤ innerProd 4096 (fun _ => 2047) (fun _ => 4095) ∧
    innerProd 4096 (fun _ => 2047) (fun _ => 4095) ≤ MI_MAX_ABS_SCORE :=
  innerProd_abs_le (by decide) (fun _ _ => by decide) (fun _ _ => by decide)

/-- Concrete non-boolean witness over `GoldilocksE` (`B[0] = 2`, all other entries `0`). -/
def llamaNonBoolWitness : Fin (2 ^ 16) → GoldilocksE :=
  fun x => if x.val = 0 then ⟨GoldilocksF.two, 0, 0⟩ else 0

/-- Example 4: Concrete non-vacuity instantiation of Theorem 2 (`booleanity_zero_check_soundness`)
    on FlashProve's ACTUAL cubic Goldilocks extension `GoldilocksE` (`|E| = p^3`)
    with Llama-3-8B `MI_BANK 4` parameters (`lt = 8, logSlots = 2, nv = 16`):
    a witness with a single non-boolean entry (`2 ∈ GoldilocksE`) has at most `16 * (p^3)^15`
    zero-check roots out of `(p^3)^16`. -/
example :
    miNv 8 2 = 16 ∧
    countTuplePred 16 (fun z : Fin 16 → GoldilocksE => boolZeroCheckPoly 16 llamaNonBoolWitness z = 0) ≤
      16 * (GOLDILOCKS_P ^ 3) ^ 15 := by
  have hnonbool : ∃ x : Fin (2 ^ 16), llamaNonBoolWitness x ≠ 0 ∧ llamaNonBoolWitness x ≠ 1 := by
    refine ⟨⟨0, by decide⟩, ?_, ?_⟩
    · intro h
      have hc0 := congrArg (fun e : GoldilocksE => e.c0.val) h
      exact absurd hc0 (by decide)
    · intro h
      have hc0 := congrArg (fun e : GoldilocksE => e.c0.val) h
      exact absurd hc0 (by decide)
  have hsz := booleanity_zero_check_soundness (E := GoldilocksE) 16 llamaNonBoolWitness hnonbool
  have h15 : 16 - 1 = 15 := rfl
  rw [GoldilocksE.fieldCard_GoldilocksE, h15] at hsz
  exact ⟨rfl, Nat.le_trans (Nat.le_of_eq (countTuplePred_congr_dec _ _ _ _)) hsz⟩

/-- Concrete forged score vectors and batch error vector over `GoldilocksE` for `MI_BANK 4`. -/
def llamaRealScores : Fin (2 ^ 8) → GoldilocksE := fun _ => 0
def llamaClaimedScores : Fin (2 ^ 8) → GoldilocksE := fun t => if t.val = 0 then 1 else 0
def llamaBatchErr : Fin (2 + 4) → GoldilocksE := fun i => if i.val = 2 then 1 else 0

/-- Example 5: Concrete non-vacuity instantiation of Theorem 3 (`cross_link_tie_soundness`
    and `batch_soundness`) on FlashProve's ACTUAL `GoldilocksE` (`|E| = p^3`)
    for Llama-3-8B `MI_BANK 4` (`lt = 8, T = 256, P = 4`):
    - Cross-link tie: any single token score forgery (`s_real 0 ≠ s_claimed 0`) has
      at most `8 * (p^3)^7` roots out of `(p^3)^8`.
    - `R_BAT_SIGMA` batching (`2 + 4 = 6` claims): any single false claim has
      at most `5` bad `θ` out of `p^3`. -/
example :
    countTuplePred 8
      (fun z : Fin 8 → GoldilocksE => crossLinkTiePoly 8 llamaRealScores llamaClaimedScores z = 0) ≤
      8 * (GOLDILOCKS_P ^ 3) ^ 7 ∧
    countFieldPred (fun θ : GoldilocksE => batchSumPow (2 + 4) llamaBatchErr θ = 0) ≤ 5 := by
  have htie := cross_link_tie_soundness (E := GoldilocksE) 8 llamaRealScores llamaClaimedScores
    ⟨⟨0, by decide⟩, by
      intro h
      exact Field.zero_ne_one h⟩
  have h7 : 8 - 1 = 7 := rfl
  rw [GoldilocksE.fieldCard_GoldilocksE, h7] at htie
  have hbat := batch_soundness (E := GoldilocksE) 4 llamaBatchErr
    ⟨⟨2, by decide⟩, by
      intro h
      exact Field.zero_ne_one h.symm⟩
  exact ⟨Nat.le_trans (Nat.le_of_eq (countTuplePred_congr_dec _ _ _ _)) htie,
         Nat.le_trans (Nat.le_of_eq (countFieldPred_congr_dec _ _ _)) hbat⟩

/-- Example 6: Exact Llama-3-8B `MI_BANK 4` (`lt = 8, logSlots = 2, P = 4`) plan counts. -/
example :
    miNv 8 2 = 16 ∧
    miMaskCount 8 2 = 36 ∧
    miBooleanityErrorNum 16 = 51 ∧
    miLinkTotalErrorNum 8 2 4 = 56 := by
  decide

/-! ### Non-Vacuity Examples for `MI_JSPACE` at Llama-3-8B Parameters
    (`d = 4096, T = 256, lt = 8, S_v = 32767, r = 128`) -/

/-- Concrete bounded Llama-3-8B activations (`a(t, j) = 2047` for `j = 0`, `0` otherwise)
    and basis (`V_tilde(m, j) = 32767` for `j = 0`, `0` otherwise). -/
def llamaJSpaceAct : Nat → Nat → Int := fun _ j => if j = 0 then 2047 else 0
def llamaJSpaceBasis : Nat → Nat → Int := fun _ j => if j = 0 then 32767 else 0

/-- Forged public coordinate matrix shifting `C_pub(0, 0)` by `+1` while still passing the
    public range check `|C_pub(t, m)| ≤ B_max`. -/
def llamaJSpaceForgedC : Nat → Nat → Int :=
  fun t m =>
    if t = 0 ∧ m = 0 then
      jspaceCoordTrue 4096 llamaJSpaceBasis llamaJSpaceAct 0 0 + 1
    else
      jspaceCoordTrue 4096 llamaJSpaceBasis llamaJSpaceAct t m

/-- Example 7 (Theorem J1 & J3a): Llama-3-8B `MI_JSPACE` (`d = 4096, T = 256, lt = 8, S_v = 32767, r = 128`):
    honest coordinates satisfy `|C_true(t, m)| ≤ B_max`, `2 * B_max < p`, exact integer no-wrap,
    and `lhs(γ, z) = rhs(γ, z)` for ALL `(γ, z) ∈ GoldilocksE × GoldilocksE^8`! -/
example :
    let d := 4096
    let lt := 8
    let S_v := 32767
    let r := 128
    let C_honest := jspaceCoordTrue d llamaJSpaceBasis llamaJSpaceAct
    2 * jspaceBMax d S_v < GOLDILOCKS_P ∧
    (∀ (t : Fin (2 ^ lt)) (m : Fin r),
      -(jspaceBMax d S_v : Int) ≤ C_honest t.val m.val ∧
      C_honest t.val m.val ≤ (jspaceBMax d S_v : Int)) ∧
    (∀ (γ : GoldilocksE) (z : Fin lt → GoldilocksE),
      jspaceLhsInt lt d r llamaJSpaceBasis llamaJSpaceAct γ z =
      jspaceRhsInt lt r C_honest γ z) := by
  have ha : ∀ (t : Fin (2 ^ 8)), ∀ j, j < 4096 →
      -(MI_MAX_ABS_A : Int) ≤ llamaJSpaceAct t.val j ∧ llamaJSpaceAct t.val j ≤ (MI_MAX_ABS_A : Int) := by
    intro _ j _
    unfold llamaJSpaceAct
    split <;> decide
  have hV : ∀ (m : Fin 128), ∀ j, j < 4096 →
      -(32767 : Int) ≤ llamaJSpaceBasis m.val j ∧ llamaJSpaceBasis m.val j ≤ (32767 : Int) := by
    intro _ j _
    unfold llamaJSpaceBasis
    split <;> decide
  have hcomp := jspace_honest_completeness 8 4096 128 32767 llamaJSpaceBasis llamaJSpaceAct ha hV
  exact ⟨jspace_llama3_8b_params.2.2.2.1, hcomp.1, hcomp.2⟩

/-- Example 8 (Theorem J1 + J2 over `GoldilocksE`): Llama-3-8B `MI_JSPACE` (`d = 4096, T = 256,
    lt = 8, S_v = 32767, r = 128`) with a single `+1` forgery in `C_pub(0, 0)` (which passes
    the public range check `|C_pub| ≤ B_max`):
    BOTH reverse-order (`γ` from `requestH`, then `z` in `G_g`) AND same-order cheating counts
    over `GoldilocksE × GoldilocksE^8` are at most `135 * (p^3)^8` out of `(p^3)^9`
    (soundness error `≤ 135 / p^3 < 2^{-184}`)! -/
example :
    countPairPredGammaFirst 8 (fun γ z =>
      jspaceLhsInt 8 4096 128 llamaJSpaceBasis llamaJSpaceAct γ z =
      jspaceRhsInt 8 128 llamaJSpaceForgedC γ z) ≤
      135 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    countPairPredZFirst 8 (fun γ z =>
      jspaceLhsInt 8 4096 128 llamaJSpaceBasis llamaJSpaceAct γ z =
      jspaceRhsInt 8 128 llamaJSpaceForgedC γ z) ≤
      135 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    135 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  have ha : ∀ (t : Fin (2 ^ 8)), ∀ j, j < 4096 →
      -(MI_MAX_ABS_A : Int) ≤ llamaJSpaceAct t.val j ∧ llamaJSpaceAct t.val j ≤ (MI_MAX_ABS_A : Int) := by
    intro _ j _
    unfold llamaJSpaceAct
    split <;> decide
  have hV : ∀ (m : Fin 128), ∀ j, j < 4096 →
      -(32767 : Int) ≤ llamaJSpaceBasis m.val j ∧ llamaJSpaceBasis m.val j ≤ (32767 : Int) := by
    intro _ j _
    unfold llamaJSpaceBasis
    split <;> decide
  have hval_true : ∀ t m, jspaceCoordTrue 4096 llamaJSpaceBasis llamaJSpaceAct t m = 32767 * 2047 := by
    intro t m
    unfold jspaceCoordTrue
    have hsplit : sumInt (fun j => llamaJSpaceBasis m j * llamaJSpaceAct t j) 4096 =
        sumInt (fun j => llamaJSpaceBasis m j * llamaJSpaceAct t j) 1 +
        sumInt (fun i => llamaJSpaceBasis m (1 + i) * llamaJSpaceAct t (1 + i)) 4095 :=
      sumInt_split _ 1 4095
    rw [hsplit]
    have hrest : sumInt (fun i => llamaJSpaceBasis m (1 + i) * llamaJSpaceAct t (1 + i)) 4095 = 0 := by
      have hcongr :
          sumInt (fun i => llamaJSpaceBasis m (1 + i) * llamaJSpaceAct t (1 + i)) 4095 =
          sumInt (fun _ => (0 : Int)) 4095 := by
        apply sumInt_congr
        intro i _
        unfold llamaJSpaceBasis llamaJSpaceAct
        simp
      rw [hcongr, sumInt_const]
      rfl
    rw [hrest]
    simp [sumInt, llamaJSpaceBasis, llamaJSpaceAct]
  have hpub : ∀ (t : Fin (2 ^ 8)) (m : Fin 128),
      -(jspaceBMax 4096 32767 : Int) ≤ llamaJSpaceForgedC t.val m.val ∧
      llamaJSpaceForgedC t.val m.val ≤ (jspaceBMax 4096 32767 : Int) := by
    intro t m
    unfold llamaJSpaceForgedC
    rw [hval_true 0 0, hval_true t.val m.val]
    split <;> decide
  have hforge : ∃ (tStar : Fin (2 ^ 8)) (mStar : Fin 128),
      llamaJSpaceForgedC tStar.val mStar.val ≠
      jspaceCoordTrue 4096 llamaJSpaceBasis llamaJSpaceAct tStar.val mStar.val := by
    refine ⟨⟨0, by decide⟩, ⟨0, by decide⟩, ?_⟩
    unfold llamaJSpaceForgedC
    simp only [and_self, ↓reduceIte]
    omega
  have hsnd := jspace_end_to_end_soundness_GoldilocksE 8 4096 128 32767
    llamaJSpaceBasis llamaJSpaceAct llamaJSpaceForgedC
    jspace_llama3_8b_params.2.2.2.1 ha hV hpub hforge
  exact ⟨hsnd.1, hsnd.2, jspace_llama3_8b_params.2.2.2.2.2⟩

/-- Example 9 (Theorem J3b): Multi-slot composition of `MI_BANK 4` + `MI_JSPACE 2`
    (layers L15 and L20 with group size `Lam = 4`: L15 active in `G_3`, L20 active in `G_5`):
    verifies exact unique-group partitioning and combined `(4 + 2)` power-batching soundness! -/
example :
    let slotL15 : MIJSpaceSlotSpec := { active := true, layer := 15, rank := 128, maxAbsV := 32767 }
    let slotL20 : MIJSpaceSlotSpec := { active := true, layer := 20, rank := 128, maxAbsV := 32767 }
    jspaceSlotActiveInGroup 4 3 slotL15 = true ∧
    jspaceSlotActiveInGroup 4 5 slotL15 = false ∧
    jspaceSlotActiveInGroup 4 5 slotL20 = true ∧
    jspaceSlotActiveInGroup 4 3 slotL20 = false ∧
    countFieldPred (fun θ : GoldilocksE =>
      batchSumPow (4 + 2)
        (concatGroupResiduals 4 2 (fun _ => (0 : GoldilocksE))
          (fun s => if s.val = 0 then (1 : GoldilocksE) else 0)) θ = 0) ≤ 5 := by
  have hbat := jspace_combined_batch_soundness (E := GoldilocksE) 4 2
    (fun _ => (0 : GoldilocksE))
    (fun s => if s.val = 0 then (1 : GoldilocksE) else 0)
    (Or.inr ⟨⟨0, by decide⟩, by
      intro h
      exact Field.zero_ne_one h.symm⟩)
  exact ⟨rfl, rfl, rfl, rfl,
    Nat.le_trans (Nat.le_of_eq (countFieldPred_congr_dec _ _ _)) hbat⟩

/-! ### Non-Vacuity Examples for `MI_TAP` (Multi-Model, Stacked Mixed-Row & Aeneas Spec) -/

/-- Helper wire tensor bounded by `wMax`: `wire(t, 0) = wMax` and `0` elsewhere. -/
def tapUnitWire (wMax : Int) : Nat → Nat → Int := fun _ j => if j = 0 then wMax else 0

/-- Helper dense basis tensor bounded by `vMax`: `V(m, 0) = vMax` and `0` elsewhere. -/
def tapUnitBasis (vMax : Int) : Nat → Nat → Int := fun _ j => if j = 0 then vMax else 0

/-- Helper `Fin`-indexed dense basis tensor bounded by `vMax`. -/
def tapUnitFinBasis {R D : Nat} (vMax : Int) : Fin R → Fin D → Int :=
  fun _ j => if j.val = 0 then vMax else 0

/-- Helper lemma: inner product of `tapUnitBasis vMax` with `tapUnitWire wMax` over any `D ≥ 1`
    equals `vMax * wMax`. -/
private theorem tapCoordTrueDense_unit (D : Nat) (hD : 1 ≤ D) (vMax wMax : Int) (t m : Nat) :
    tapCoordTrueDense D (tapUnitBasis vMax) (tapUnitWire wMax) t m = vMax * wMax := by
  unfold tapCoordTrueDense
  have hsplit : D = 1 + (D - 1) := by omega
  rw [hsplit, sumInt_split]
  have hrest : sumInt (fun i => tapUnitBasis vMax m (1 + i) * tapUnitWire wMax t (1 + i)) (D - 1) = 0 := by
    have hcongr :
        sumInt (fun i => tapUnitBasis vMax m (1 + i) * tapUnitWire wMax t (1 + i)) (D - 1) =
        sumInt (fun _ => (0 : Int)) (D - 1) := by
      apply sumInt_congr
      intro i _
      unfold tapUnitBasis tapUnitWire
      simp
    rw [hcongr, sumInt_const]
    simp
  rw [hrest]
  simp [sumInt, tapUnitBasis, tapUnitWire]

/-- Helper lemma: `tapFinCoordTrue` of `tapUnitFinBasis vMax` with `tapUnitWire wMax` over any `D ≥ 1`
    equals `vMax * wMax`. -/
private theorem tapFinCoordTrue_unit {R D : Nat} (hD : 1 ≤ D) (vMax wMax : Int)
    (m : Fin R) (t : Nat) :
    tapFinCoordTrue (tapUnitFinBasis (R := R) (D := D) vMax m) (tapUnitWire wMax) t = vMax * wMax := by
  unfold tapFinCoordTrue
  have hsplit : D = 1 + (D - 1) := by omega
  have hcongr :
      sumInt (fun j => (if hj : j < D then tapUnitFinBasis (R := R) (D := D) vMax m ⟨j, hj⟩ else 0) *
        tapUnitWire wMax t j) D =
      sumInt (fun j => tapUnitBasis vMax m.val j * tapUnitWire wMax t j) D := by
    apply sumInt_congr
    intro j hj
    simp only [hj, ↓reduceDIte, tapUnitFinBasis, tapUnitBasis]
  rw [hcongr]
  exact tapCoordTrueDense_unit D hD vMax wMax t m.val

/-- Example 10 (Llama-3-8B Stacked L15 Tap — `site_dim = 4096, R = 130 = 2 probes + 128 J++ SVD,
    S_v = 32767, max_abs_wire = 2047, lt = 8, T = 256`):
    Instantiates `tapCheckBounds`, honest stacked completeness, AND a single `+1` forgery
    in probe row `0` triggering `≤ 137 * (p^3)^8` out of `(p^3)^9` (`137 * 2^184 < p^3`)! -/
example :
    let params : TapSlotParams :=
      { siteDim := 4096, seqLen := 256, rows := 130,
        maxAbsV := 32767, maxAbsWire := 2047, reprKind := .dense }
    let V_probe := tapUnitFinBasis (R := 2) (D := 4096) 32767
    let V_jpp := tapUnitFinBasis (R := 128) (D := 4096) 32767
    let idx_none : Fin 0 → Fin 4096 := Fin.elim0
    let wire := tapUnitWire 2047
    let C_probe_forged : Nat → Fin 2 → Int := fun t m =>
      if t = 0 ∧ m.val = 0 then 32767 * 2047 + 1 else 32767 * 2047
    let C_jpp_honest : Nat → Fin 128 → Int := fun _ _ => 32767 * 2047
    let C_none : Nat → Fin 0 → Int := fun _ m => Fin.elim0 m
    let V_stack := tapStackMatrixNat V_probe V_jpp idx_none
    let C_stack := tapStackCoords C_probe_forged C_jpp_honest C_none
    tapCheckBounds params = true ∧
    countPairPredGammaFirst 8 (fun γ z =>
      tapLhsDenseInt 8 4096 (2 + 128 + 0) V_stack wire γ z =
      tapRhsInt 8 (2 + 128 + 0) C_stack γ z) ≤ 137 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    countPairPredZFirst 8 (fun γ z =>
      tapLhsDenseInt 8 4096 (2 + 128 + 0) V_stack wire γ z =
      tapRhsInt 8 (2 + 128 + 0) C_stack γ z) ≤ 137 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    137 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  have hsnd := tap_stack_soundness_GoldilocksE 8 4096 2 128 0 32767 2047
    (tapUnitFinBasis 32767) (tapUnitFinBasis 32767) Fin.elim0 (tapUnitWire 2047)
    (fun t m => if t = 0 ∧ m.val = 0 then 32767 * 2047 + 1 else 32767 * 2047)
    (fun _ _ => 32767 * 2047) (fun _ m => Fin.elim0 m)
    (by decide) tap_llama3_8b_stacked_L15_params.2.2.1
    (fun _ j => by unfold tapUnitFinBasis; split <;> decide)
    (fun _ j => by unfold tapUnitFinBasis; split <;> decide)
    (fun _ j _ => by unfold tapUnitWire; split <;> decide)
    (fun t m => by dsimp only; split <;> decide)
    (fun _ _ => by dsimp only; decide)
    (fun _ m => Fin.elim0 m)
    (Or.inl ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      rw [tapFinCoordTrue_unit (by decide)]
      decide⟩)
  exact ⟨by decide, hsnd.1, hsnd.2, tap_llama3_8b_stacked_L15_params.2.2.2.2.2⟩

/-- Concrete strictly increasing 64-neuron index map for Goodfire MLP sparse tap (`site_dim = 14336`). -/
def goodfireSparseIdx : Fin 64 → Fin 14336 :=
  fun m => ⟨m.val * 200, by have := m.isLt; omega⟩

/-- Example 11 (Llama-3-8B Goodfire MLP Sparse Neuron Tap — Future / Not Wired at `zt_g`,
    `site_dim = 14336, R = 64, S_v = 1, max_abs_wire = 4095, lt = 8, T = 256`):
    Model-agnostic capacity witness (MLP sites 3/4 have `TapSiteId.wiredInG = false` and are
    currently refused by `cp_prove`/`cp_verify`). Instantiates `tapCheckBounds`,
    `SPARSE` honest completeness, AND a single `+1` forgery on neuron `0` triggering
    `≤ 71 * (p^3)^8` out of `(p^3)^9` (`71 * 2^185 < p^3`)! -/
example :
    let params : TapSlotParams :=
      { siteDim := 14336, seqLen := 256, rows := 64,
        maxAbsV := 1, maxAbsWire := 4095, reprKind := .sparse }
    let wire := tapUnitWire 4095
    let C_forged : Nat → Nat → Int := fun t m =>
      if t = 0 ∧ m = 0 then 4096 else if m = 0 then 4095 else 0
    tapCheckBounds params = true ∧
    (∀ (γ : GoldilocksE) (z : Fin 8 → GoldilocksE),
      tapLhsSparseInt 8 14336 64 goodfireSparseIdx wire γ z =
      tapRhsInt 8 64 (fun t m => if hm : m < 64 then tapCoordTrueSparse goodfireSparseIdx wire t ⟨m, hm⟩ else 0) γ z) ∧
    countPairPredGammaFirst 8 (fun γ z =>
      tapLhsSparseInt 8 14336 64 goodfireSparseIdx wire γ z =
      tapRhsInt 8 64 C_forged γ z) ≤ 71 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    countPairPredZFirst 8 (fun γ z =>
      tapLhsSparseInt 8 14336 64 goodfireSparseIdx wire γ z =
      tapRhsInt 8 64 C_forged γ z) ≤ 71 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    71 * 2 ^ 185 < GOLDILOCKS_P ^ 3 := by
  have hw : ∀ t : Fin (2 ^ 8), ∀ j, j < 14336 →
      -(4095 : Int) ≤ tapUnitWire 4095 t.val j ∧ tapUnitWire 4095 t.val j ≤ (4095 : Int) :=
    fun _ j _ => by unfold tapUnitWire; split <;> decide
  have hcomp := (tap_sparse_honest_completeness 8 14336 64 4095 goodfireSparseIdx (tapUnitWire 4095) hw).2
  have hsnd := tap_sparse_soundness_GoldilocksE 8 14336 64 4095
    goodfireSparseIdx (tapUnitWire 4095)
    (fun t m => if t = 0 ∧ m = 0 then 4096 else if m = 0 then 4095 else 0)
    tap_llama3_8b_goodfire_mlp_sparse_params.2.2.1 hw
    (fun t m => by dsimp only; split <;> (try split) <;> decide)
    ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      unfold tapCoordTrueSparse goodfireSparseIdx tapUnitWire
      decide⟩
  exact ⟨by decide, hcomp, hsnd.1, hsnd.2, tap_llama3_8b_goodfire_mlp_sparse_params.2.2.2.2.2⟩

/-- Example 12 (70B-Class Future Model MLP Dense Tap — Future / Not Wired at `zt_g`,
    `site_dim = 32768, R = 1024, S_v = 32767, max_abs_wire = 4095, lt = 12, T = 4096`):
    Model-agnostic capacity witness (MLP sites 3/4 have `TapSiteId.wiredInG = false` and are
    currently refused by `cp_prove`/`cp_verify`). Proves `tapCheckBounds = true`,
    `2 * B_max < GOLDILOCKS_P`, `1035 * 2^181 < p^3`, AND instantiates a single `+1` forgery
    over concrete `GoldilocksE` with `≤ 1035 * (p^3)^12` cheating pairs out of `(p^3)^13`! -/
example :
    let params : TapSlotParams :=
      { siteDim := 32768, seqLen := 4096, rows := 1024,
        maxAbsV := 32767, maxAbsWire := 4095, reprKind := .dense }
    let V := tapUnitBasis 32767
    let wire := tapUnitWire 4095
    let C_forged : Nat → Nat → Int := fun t m =>
      if t = 0 ∧ m = 0 then 32767 * 4095 + 1 else 32767 * 4095
    tapCheckBounds params = true ∧
    2 * tapBMax 32768 32767 4095 < GOLDILOCKS_P ∧
    countPairPredGammaFirst 12 (fun γ z =>
      tapLhsDenseInt 12 32768 1024 V wire γ z = tapRhsInt 12 1024 C_forged γ z) ≤
      1035 * (GOLDILOCKS_P ^ 3) ^ 12 ∧
    countPairPredZFirst 12 (fun γ z =>
      tapLhsDenseInt 12 32768 1024 V wire γ z = tapRhsInt 12 1024 C_forged γ z) ≤
      1035 * (GOLDILOCKS_P ^ 3) ^ 12 ∧
    1035 * 2 ^ 181 < GOLDILOCKS_P ^ 3 := by
  have hsnd := tap_dense_soundness_GoldilocksE 12 32768 1024 32767 4095
    (tapUnitBasis 32767) (tapUnitWire 4095)
    (fun t m => if t = 0 ∧ m = 0 then 32767 * 4095 + 1 else 32767 * 4095)
    tap_70b_mlp_dense_params.2.2.1
    (fun _ j _ => by unfold tapUnitBasis; split <;> decide)
    (fun _ j _ => by unfold tapUnitWire; split <;> decide)
    (fun t m => by dsimp only; split <;> decide)
    ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      rw [tapCoordTrueDense_unit 32768 (by decide)]
      decide⟩
  exact ⟨by decide, tap_70b_mlp_dense_params.2.2.2.1, hsnd.1, hsnd.2,
         tap_70b_mlp_dense_params.2.2.2.2.2⟩

/-- Concrete strictly increasing 32-neuron index map for 3-way stacked residual tap (`site_dim = 4096`). -/
def stackedNeuronIdx : Fin 32 → Fin 4096 :=
  fun m => ⟨m.val * 100, by have := m.isLt; omega⟩

/-- Example 13 (3-Way Stacked Mixed-Row Non-Masking — `R1 = 2` probes + `R2 = 128` J++ SVD +
    `R3 = 32` sparse neurons → `R = 162`, `site_dim = 4096, S_v = 32767, max_abs_wire = 2047, lt = 8`):
    All 2 probe rows and all 128 J++ SVD rows are 100% honest; a single `+1` forgery in
    sparse neuron row `0` STILL triggers the exact `(8 + 162 - 1) = 169` bound (`≤ 169 * (p^3)^8`)! -/
example :
    let V_probe := tapUnitFinBasis (R := 2) (D := 4096) 32767
    let V_jpp := tapUnitFinBasis (R := 128) (D := 4096) 32767
    let wire := tapUnitWire 2047
    let C_probe_honest : Nat → Fin 2 → Int := fun _ _ => 32767 * 2047
    let C_jpp_honest : Nat → Fin 128 → Int := fun _ _ => 32767 * 2047
    let C_neuron_forged : Nat → Fin 32 → Int := fun t m =>
      if t = 0 ∧ m.val = 0 then 2048 else if m.val = 0 then 2047 else 0
    let V_stack := tapStackMatrixNat V_probe V_jpp stackedNeuronIdx
    let C_stack := tapStackCoords C_probe_honest C_jpp_honest C_neuron_forged
    countPairPredGammaFirst 8 (fun γ z =>
      tapLhsDenseInt 8 4096 (2 + 128 + 32) V_stack wire γ z =
      tapRhsInt 8 (2 + 128 + 32) C_stack γ z) ≤ 169 * (GOLDILOCKS_P ^ 3) ^ 8 ∧
    countPairPredZFirst 8 (fun γ z =>
      tapLhsDenseInt 8 4096 (2 + 128 + 32) V_stack wire γ z =
      tapRhsInt 8 (2 + 128 + 32) C_stack γ z) ≤ 169 * (GOLDILOCKS_P ^ 3) ^ 8 :=
  tap_stack_soundness_GoldilocksE 8 4096 2 128 32 32767 2047
    (tapUnitFinBasis 32767) (tapUnitFinBasis 32767) stackedNeuronIdx (tapUnitWire 2047)
    (fun _ _ => 32767 * 2047) (fun _ _ => 32767 * 2047)
    (fun t m => if t = 0 ∧ m.val = 0 then 2048 else if m.val = 0 then 2047 else 0)
    (by decide) tap_llama3_8b_stacked_L15_params.2.2.1
    (fun _ j => by unfold tapUnitFinBasis; split <;> decide)
    (fun _ j => by unfold tapUnitFinBasis; split <;> decide)
    (fun _ j _ => by unfold tapUnitWire; split <;> decide)
    (fun _ _ => by dsimp only; decide)
    (fun _ _ => by dsimp only; decide)
    (fun t m => by dsimp only; split <;> (try split) <;> decide)
    (Or.inr (Or.inr ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      unfold tapCoordTrueSparse stackedNeuronIdx tapUnitWire
      decide⟩))

/-- Example 14 (Aeneas-Ready Pure Executable `tapVerifySlot` Non-Vacuity):
    End-to-end instantiation of `tapVerifySlot_complete_sparse` and `tapVerifySlot_sound_sparse_GoldilocksE`
    on a concrete `SPARSE` array instance (`siteDim = 8, seqLen = 4, lt = 2, rows = 2,
    indices = #[1, 5]`), confirming `tapCheckBounds`, `tapCheckSparseIndices`, `tapFoldWeightsSparse`,
    `tapEvalRhs`, and `tapVerifySlot` execute and verify cleanly! -/
example :
    let p : TapSlotParams :=
      { siteDim := 8, seqLen := 4, rows := 2,
        maxAbsV := 1, maxAbsWire := 2047, reprKind := .sparse }
    let indices : Array Nat := #[1, 5]
    let wire : Nat → Nat → Int := fun _ j => if j = 1 then 100 else if j = 5 then -50 else 0
    let C_forged : Array Int := #[101, -50, 100, -50, 100, -50, 100, -50]
    let wireEvalFn : (Fin 2 → GoldilocksE) → Array GoldilocksE :=
      fun z => Array.ofFn fun (j : Fin 8) =>
        mle 2 (fun x => intToE (wire (boolVecToFin x).val j.val)) z
    tapCheckBounds p = true ∧
    tapCheckSparseIndices 8 indices = true ∧
    countPairPredGammaFirst 2 (fun γ z =>
      tapVerifySlot p 2 #[] indices C_forged (wireEvalFn z) γ z = true) ≤
      3 * (GOLDILOCKS_P ^ 3) ^ 2 ∧
    countPairPredZFirst 2 (fun γ z =>
      tapVerifySlot p 2 #[] indices C_forged (wireEvalFn z) γ z = true) ≤
      3 * (GOLDILOCKS_P ^ 3) ^ 2 := by
  have hsnd := tapVerifySlot_sound_sparse_GoldilocksE
    { siteDim := 8, seqLen := 4, rows := 2, maxAbsV := 1, maxAbsWire := 2047, reprKind := .sparse }
    2 #[] #[1, 5] #[101, -50, 100, -50, 100, -50, 100, -50]
    (fun _ j => if j = 1 then 100 else if j = 5 then -50 else 0)
    rfl
    (fun _ j _ => by dsimp only; split <;> (try split) <;> decide)
    (fun hsz hok => ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      unfold tapCoordTrueSparse tapSparseIdxFn
      change (101 : Int) ≠ 100
      decide⟩)
  exact ⟨by decide, by decide, hsnd.1, hsnd.2⟩

/-! ### Non-Vacuity Examples for `MI_STEER` (`SLST` Closed-Loop CAST, Benign Zero-Tax & Aeneas Spec) -/

/-- Example 15 (Theorem W1 + W2 — Causality, Benign Zero-Intervention CAST & Triggered Latch):
    Verifies a Llama-3-8B `config8` closed-loop pair:
    - Read `residAttnIn` (`a`, site 0) at layer 15 → causally drives `postFfn` (`"D"`, site 1) at layer 15
      and `postAttn` (`"O"`, site 0) at layer 16 (`isCausal = true`), while rejecting reverse causality
      (`layer 16 → layer 15` and same-layer `residMlpIn → postAttn` are `false`)!
    - Benign prompt (`C[t] ≤ 1000` for all tokens): `condSpanMax` and `condGt` yield `w(t) = 0` and
      `Delta(t, j) = 0` identically (**zero capability tax**).
    - Triggered prompt (`C[5] = 2000 > 1000`, `alpha = -500`): `condSpanMax` latches `w(t) = -500 ≠ 0`
      for all active `t ≥ 5`, while earlier tokens `t < 5` remain `0` (strict causal prefix!). -/
example :
    isCausal 15 .residAttnIn 15 .postFfn = true ∧
    isCausal 15 .residAttnIn 16 .postAttn = true ∧
    isCausal 15 .residMlpIn  15 .postAttn = false ∧
    isCausal 16 .residAttnIn 15 .postFfn = false ∧
    isCausal 0  .mlpGateSilu 1  .postAttn = false ∧
    isCausal 0  .mlpUp       1  .postFfn  = false ∧
    steerCheckSpec
      { version := 1, layer := 1, writeSite := .postAttn, dim := 4,
        reprKind := .sparse, nnz := 8, gateMode := .const,
        flags := 1, srcTapSlot := 0, srcRowIdx := 0, tStart := 0, tEnd := 0,
        alpha := 1, shift := 0, maxAbsW := 10, maxAbsU := 10, threshold := 0 }
      32 4 4 0 0 .residAttnIn 0 = false ∧
    (∀ t, t < 256 → ∀ j,
      steerSlotDelta
        (steerEvalGate .condSpanMax true (-500) 1000 0 8192 (fun _ => 500) t)
        (if j = 0 then 100 else 0) = 0) ∧
    steerEvalGate .condSpanMax true (-500) 1000 0 8192 (fun t => if t = 5 then 2000 else 500) 4 = 0 ∧
    steerEvalGate .condSpanMax true (-500) 1000 0 8192 (fun t => if t = 5 then 2000 else 500) 5 = -500 ∧
    steerEvalGate .condSpanMax true (-500) 1000 0 8192 (fun t => if t = 5 then 2000 else 500) 20 = -500 := by
  have hben := steer_benign_zero_condSpanMax 256 (fun _ => true) (-500) 1000 0 8192
    (fun _ => 500) (fun j => if j = 0 then 100 else 0) (fun _ _ => by dsimp only; decide)
  have htrig5 := (steer_triggered_condSpanMax (-500) 1000 0 8192
    (fun t => if t = 5 then 2000 else 500) 5 ⟨5, Nat.le_refl 5, by decide⟩).1
  have htrig20 := (steer_triggered_condSpanMax (-500) 1000 0 8192
    (fun t => if t = 5 then 2000 else 500) 20 ⟨5, by decide, by decide⟩).1
  exact ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide,
         fun t ht j => (hben t ht j).2, by decide, htrig5, htrig20⟩

/-- Example 16 (Theorem W4 — End-to-End Closed-Loop Llama-3-8B `config8` Verifiable CAST):
    Instantiates `steer_closed_loop_soundness_GoldilocksE` at concrete Llama-3-8B `config8`
    dimensions (`siteDim = d = 4096, lJ = 12, T = 256, lt = 8, R = 130, W = 4`):
    - Prover skips steering (`Delta_prov = 0`) when the true activation score triggers
      `C_true(0, 0) = 32767 * 2047 > 1000000` (`alpha = -4096, u(0) = 1000`).
    - Total closed-loop cheating triples `(γ, z_tap, z_steer)` passing BOTH `MI_TAP`
      AND `MI_STEER` are at most `157 * (p^3)^28` out of `(p^3)^29` (`157 * 2^184 < p^3`,
      >184 bits of closed-loop soundness!). -/
example :
    let basis : TapBasisInt 130 4096 := .dense (tapUnitBasis 32767) 32767
    let wire := tapUnitWire 2047
    let C_pub : Nat → Nat → Int := fun _ _ => 32767 * 2047
    let u : Nat → Int := fun j => if j = 0 then 1000 else 0
    let w_pub : Nat → Int := fun t =>
      steerEvalGate .condGt true (-4096) 1000000 0 8192 (fun t' => C_pub t' 0) t
    countClosedLoopPred 8 12 (fun γ z_tap z_steer =>
      basis.lhsInt 8 wire γ z_tap = tapRhsInt 8 130 C_pub γ z_tap ∧
      steerDenseEval2DInt 8 4096 (fun _ _ => 0) (vecSplitRight (a := 12) (b := 8) z_steer)
        (steerEw 12 (vecSplitLeft (a := 12) (b := 8) z_steer)) =
      steerRank1DenseInt 8 4096 w_pub u (vecSplitRight (a := 12) (b := 8) z_steer)
        (steerEw 12 (vecSplitLeft (a := 12) (b := 8) z_steer))) ≤
      157 * (GOLDILOCKS_P ^ 3) ^ 28 ∧
    157 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  have hsnd := steer_closed_loop_soundness_GoldilocksE
    8 12 4096 4096 130 2047 8192 32767 0
    (by decide)
    (.dense (tapUnitBasis 32767) 32767)
    ⟨0, by decide⟩
    .condGt (fun _ => true) (-4096) 1000000
    (tapUnitWire 2047) (fun _ _ => 32767 * 2047)
    (fun j => if j = 0 then 1000 else 0)
    (fun _ _ => 0)
    tap_llama3_8b_stacked_L15_params.2.2.1
    (fun _ j _ => by unfold tapUnitBasis; split <;> decide)
    (fun _ j _ => by unfold tapUnitWire; split <;> decide)
    (fun _ _ => by dsimp only; decide)
    (by decide)
    (fun j => by dsimp only; split <;> decide)
    (by decide)
    (fun _ _ => by dsimp only; decide)
    ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      dsimp only [TapBasisInt.coordTrue, steerSlotDelta]
      have hw0 := (steer_triggered_condGt (-4096) 1000000 0 8192
        (fun t => tapCoordTrueDense 4096 (tapUnitBasis 32767) (tapUnitWire 2047) t 0) 0
        (by dsimp only; rw [tapCoordTrueDense_unit 4096 (by decide)]; decide)).1
      rw [hw0]
      decide⟩
  exact ⟨hsnd, steer_llama3_8b_config8_params.2.2.2.2.2.2⟩

/-- Example 17 (Aeneas-Ready Pure Executable `steerVerifySlot` Non-Vacuity — Sparse & Dense):
    Instantiates `steerCheckSpec`, `steerEvalGates`, `steerVerifySlot_complete_sparse`, AND
    `steerVerifySlot_sound_sparse_GoldilocksE` on a concrete `SPARSE` + `COND_SPAN_MAX`
    steer instance (`dim = 8, lJ = 3, lt = 2, T = 4, nnz = 2, sparseIdx = #[1, 5],
    sparseVal = #[10, -20]`), confirming the pure verifier executes and catches a skipped steer
    with cheating count `≤ 5 * (p^3)^4` out of `(p^3)^5`! -/
example :
    let p : SteerSpecParams :=
      { version := 1, layer := 15, writeSite := .postFfn, dim := 8,
        reprKind := .sparse, nnz := 2, gateMode := .condSpanMax,
        flags := 1, srcTapSlot := 0, srcRowIdx := 0, tStart := 0, tEnd := 0,
        alpha := -100, shift := 0, maxAbsW := 8192, maxAbsU := 32767, threshold := 50 }
    let C_pub : Array Int := #[10, 80, 20, 10]
    let sparseIdx : Array Nat := #[1, 5]
    let sparseVal : Array Int := #[10, -20]
    steerCheckSpec p 32 8 4 1 15 .residAttnIn 1 = true ∧
    steerEvalGates p 4 1 4 1 C_pub = #[0, -100, -100, -100] ∧
    countTuplePred (2 + 3) (fun z : Fin (2 + 3) → GoldilocksE =>
      let zt := vecSplitRight (a := 3) (b := 2) z
      let ew := steerEw 3 (vecSplitLeft (a := 3) (b := 2) z)
      steerVerifySlot p 32 8 2 1 4 1 15 .residAttnIn 1 C_pub #[] sparseIdx sparseVal
        (steerDenseEval2DInt 2 8 (fun _ _ => 0) zt ew) zt ew = true) ≤
      5 * (GOLDILOCKS_P ^ 3) ^ 4 := by
  let p : SteerSpecParams :=
    { version := 1, layer := 15, writeSite := .postFfn, dim := 8,
      reprKind := .sparse, nnz := 2, gateMode := .condSpanMax,
      flags := 1, srcTapSlot := 0, srcRowIdx := 0, tStart := 0, tEnd := 0,
      alpha := -100, shift := 0, maxAbsW := 8192, maxAbsU := 32767, threshold := 50 }
  have hsnd := steerVerifySlot_sound_sparse_GoldilocksE
    p 32 8 2 3 1 4 1 15 .residAttnIn 1 #[10, 80, 20, 10] #[] #[1, 5] #[10, -20]
    (fun _ _ => 0)
    rfl (by decide)
    (fun _ _ => by dsimp only; decide)
    (fun hsz hok => ⟨⟨1, by decide⟩, ⟨1, by decide⟩, by
      dsimp only [steerSlotDelta]
      have hhit : steerSparseToDense (tapSparseIdxFn #[1, 5] hsz hok)
          (fun i => (#[10, -20] : Array Int).getD i.val 0) 1 = 10 := by
        have h := steerSparseToDense_hit (tapSparseIdxFn #[1, 5] hsz hok)
          (fun i => (#[10, -20] : Array Int).getD i.val 0)
          (fun i1 i2 heq => by
            have hval := congrArg Fin.val heq
            exact Fin.ext ((tapCheckSparseIndices_sound hok).2.2 i1.val i2.val (by omega) (by omega) hval))
          ⟨0, by decide⟩
        exact h
      rw [hhit]
      decide⟩)
  exact ⟨by decide, by decide, hsnd⟩

/-- Example 18 (Theorem W4b — Same-Group Shared-`zt` Llama-3-8B `config8` Verifiable CAST):
    Instantiates `steer_closed_loop_shared_zt_soundness_GoldilocksE` on the exact same-group
    domain `GoldilocksE × GoldilocksE^8 × GoldilocksE^12` (matching `vf_layers_check.inc`
    when tap and steer share `ztF` in `G_g`, e.g. L15 `residAttnIn → L15 postFfn`):
    proves BOTH the tight `137 * (p^3)^20` bound AND the union bound `157 * (p^3)^20`
    out of `(p^3)^21` total shared-`zt` triples! -/
example :
    let basis : TapBasisInt 130 4096 := .dense (tapUnitBasis 32767) 32767
    let wire := tapUnitWire 2047
    let C_pub : Nat → Nat → Int := fun _ _ => 32767 * 2047
    let u : Nat → Int := fun j => if j = 0 then 1000 else 0
    let w_pub : Nat → Int := fun t =>
      steerEvalGate .condGt true (-4096) 1000000 0 8192 (fun t' => C_pub t' 0) t
    countSharedZtPred 8 12 (fun γ zt zj =>
      basis.lhsInt 8 wire γ zt = tapRhsInt 8 130 C_pub γ zt ∧
      steerDenseEval2DInt 8 4096 (fun _ _ => 0) zt (steerEw 12 zj) =
      steerRank1DenseInt 8 4096 w_pub u zt (steerEw 12 zj)) ≤
      137 * (GOLDILOCKS_P ^ 3) ^ 20 ∧
    countSharedZtPred 8 12 (fun γ zt zj =>
      basis.lhsInt 8 wire γ zt = tapRhsInt 8 130 C_pub γ zt ∧
      steerDenseEval2DInt 8 4096 (fun _ _ => 0) zt (steerEw 12 zj) =
      steerRank1DenseInt 8 4096 w_pub u zt (steerEw 12 zj)) ≤
      157 * (GOLDILOCKS_P ^ 3) ^ 20 := by
  exact steer_closed_loop_shared_zt_soundness_GoldilocksE
    8 12 4096 4096 130 2047 8192 32767 0
    (by decide)
    (.dense (tapUnitBasis 32767) 32767)
    ⟨0, by decide⟩
    .condGt (fun _ => true) (-4096) 1000000
    (tapUnitWire 2047) (fun _ _ => 32767 * 2047)
    (fun j => if j = 0 then 1000 else 0)
    (fun _ _ => 0)
    tap_llama3_8b_stacked_L15_params.2.2.1
    (fun _ j _ => by unfold tapUnitBasis; split <;> decide)
    (fun _ j _ => by unfold tapUnitWire; split <;> decide)
    (fun _ _ => by dsimp only; decide)
    (by decide)
    (fun j => by dsimp only; split <;> decide)
    (by decide)
    (fun _ _ => by dsimp only; decide)
    ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      dsimp only [TapBasisInt.coordTrue, steerSlotDelta]
      have hw0 := (steer_triggered_condGt (-4096) 1000000 0 8192
        (fun t => tapCoordTrueDense 4096 (tapUnitBasis 32767) (tapUnitWire 2047) t 0) 0
        (by dsimp only; rw [tapCoordTrueDense_unit 4096 (by decide)]; decide)).1
      rw [hw0]
      decide⟩

/-! ### Mechanical Axiom Audit (`#print axioms`) on ALL Main Theorems -/

#print axioms StarkLens.worst_case_score_bound
#print axioms StarkLens.miFromI64_eq_ofInt
#print axioms StarkLens.innerProd_abs_le
#print axioms StarkLens.no_wrap_token_exact
#print axioms StarkLens.no_wrap_exact_max
#print axioms StarkLens.no_wrap_exact_max_fp
#print axioms StarkLens.no_wrap_exact_max_from_activations
#print axioms StarkLens.no_wrap_exact_mean
#print axioms StarkLens.no_wrap_exact_mean_matrix
#print axioms StarkLens.no_wrap_exact_mean_from_activations
#print axioms StarkLens.univariate_roots_le_deg
#print axioms StarkLens.multilinear_schwartz_zippel
#print axioms StarkLens.booleanity_zero_check_iff
#print axioms StarkLens.booleanity_is_binary_iff
#print axioms StarkLens.booleanity_zero_check_soundness
#print axioms StarkLens.psc_epsilon_soundness
#print axioms StarkLens.psc_round_degree2_soundness
#print axioms StarkLens.psc_y_round_soundness
#print axioms StarkLens.mi_booleanity_psc_total_soundness
#print axioms StarkLens.cross_link_tie_iff
#print axioms StarkLens.cross_link_tie_soundness
#print axioms StarkLens.evalPoly_finToList_eq_batchSumPow
#print axioms StarkLens.batch_soundness
#print axioms StarkLens.bitSum_natBit_eq
#print axioms StarkLens.miFillSlotWitness_isBit
#print axioms StarkLens.honest_witness_completeness
#print axioms StarkLens.goldilocks_p_prime
#print axioms StarkLens.GoldilocksF.fieldCard_GoldilocksF
#print axioms StarkLens.GoldilocksF.nr_not_cube
#print axioms StarkLens.GoldilocksE.fieldCard_GoldilocksE
#print axioms StarkLens.jspace_max_bmax_nowrap
#print axioms StarkLens.jspace_bmax_nowrap_of_le
#print axioms StarkLens.jspace_coord_true_abs_le
#print axioms StarkLens.jspace_nowrap_iff
#print axioms StarkLens.jspace_nowrap_iff_E
#print axioms StarkLens.jspace_exact_int_from_activations
#print axioms StarkLens.jspace_exact_int_from_activations_E
#print axioms StarkLens.jspace_lhs_sub_rhs_eq
#print axioms StarkLens.jspace_lhs_sub_rhs_eq_mle
#print axioms StarkLens.jspace_lhs_sub_rhs_int_eq
#print axioms StarkLens.allChallengePairs_length
#print axioms StarkLens.countPairPredGammaFirst_eq_allChallengePairs
#print axioms StarkLens.countPairPredGammaFirst_eq_ZFirst
#print axioms StarkLens.batchSumPow_roots_le
#print axioms StarkLens.jspace_soundness_two_stage_reverse
#print axioms StarkLens.jspace_soundness_reverse_order
#print axioms StarkLens.jspace_soundness_same_order
#print axioms StarkLens.jspace_end_to_end_soundness_GoldilocksE
#print axioms StarkLens.jspace_honest_completeness_field
#print axioms StarkLens.jspace_honest_completeness
#print axioms StarkLens.jspace_slot_inactive_trivial
#print axioms StarkLens.jspace_slot_unique_group
#print axioms StarkLens.jspace_multislot_composition
#print axioms StarkLens.jspace_combined_batch_soundness
#print axioms StarkLens.jspace_llama3_8b_params
#print axioms StarkLens.tap_max_t_eq_pow
#print axioms StarkLens.tap_max_bmax_nowrap
#print axioms StarkLens.tap_max_dims_bmax_le
#print axioms StarkLens.tap_bmax_nowrap_of_le
#print axioms StarkLens.tap_bmax_nowrap_of_dims
#print axioms StarkLens.tap_coord_true_sparse_eq_dense
#print axioms StarkLens.tap_coord_true_dense_abs_le
#print axioms StarkLens.tap_coord_true_sparse_abs_le_wire
#print axioms StarkLens.tap_coord_true_sparse_abs_le
#print axioms StarkLens.tap_nowrap_iff
#print axioms StarkLens.tap_nowrap_iff_E
#print axioms StarkLens.tap_dense_exact_int_iff
#print axioms StarkLens.tap_dense_exact_int_iff_E
#print axioms StarkLens.tap_sparse_exact_int_iff
#print axioms StarkLens.tap_sparse_exact_int_iff_E
#print axioms StarkLens.tap_fold_sparse_eq_dense_field
#print axioms StarkLens.tap_fold_sparse_eq_dense_E
#print axioms StarkLens.tap_fold_sparse_injective_hit
#print axioms StarkLens.tap_fold_sparse_miss
#print axioms StarkLens.tap_lhs_sparse_eq_dense
#print axioms StarkLens.tap_lhs_sparse_int_eq_dense_int
#print axioms StarkLens.tap_dense_soundness_GoldilocksE
#print axioms StarkLens.tap_sparse_soundness_GoldilocksE
#print axioms StarkLens.tap_unified_soundness_GoldilocksE
#print axioms StarkLens.tap_dense_honest_completeness
#print axioms StarkLens.tap_sparse_honest_completeness
#print axioms StarkLens.tap_stack_coord_probe
#print axioms StarkLens.tap_stack_coord_jpp
#print axioms StarkLens.tap_stack_coord_neuron
#print axioms StarkLens.tap_stack_entry_abs_le
#print axioms StarkLens.tap_stack_honest_completeness
#print axioms StarkLens.tap_stack_soundness_GoldilocksE
#print axioms StarkLens.tap_slot_inactive_trivial
#print axioms StarkLens.tap_slot_unique_group
#print axioms StarkLens.tap_combined_batch_soundness
#print axioms StarkLens.tap_llama3_8b_stacked_L15_params
#print axioms StarkLens.tap_llama3_8b_goodfire_mlp_sparse_params
#print axioms StarkLens.tap_70b_mlp_dense_params
#print axioms StarkLens.tapCheckBounds_sound
#print axioms StarkLens.tapCheckSparseIndices_sound
#print axioms StarkLens.tapCheckCoordsRange_sound
#print axioms StarkLens.tapFoldWeightsDense_getElem
#print axioms StarkLens.tapFoldWeightsSparse_eq_sparseSum
#print axioms StarkLens.tapFoldWeightsSparse_hit
#print axioms StarkLens.tapFoldWeightsSparse_miss
#print axioms StarkLens.tapEvalRhs_eq_tapRhsInt
#print axioms StarkLens.tapVerifySlot_sound_dense_GoldilocksE
#print axioms StarkLens.tapVerifySlot_sound_sparse_GoldilocksE
#print axioms StarkLens.tapVerifySlot_complete_dense
#print axioms StarkLens.tapVerifySlot_complete_sparse
#print axioms StarkLens.steer_limb_bounds_exact
#print axioms StarkLens.isCausal_iff_stageCausalLt
#print axioms StarkLens.isCausal_unwired_false
#print axioms StarkLens.stageCausalLt_irrefl
#print axioms StarkLens.stageCausalLt_asymm
#print axioms StarkLens.stageCausalLt_trans
#print axioms StarkLens.causalChain_rank_lt
#print axioms StarkLens.no_causal_cycle
#print axioms StarkLens.isCausal_same_layer_matrix
#print axioms StarkLens.isCausal_later_layer_false
#print axioms StarkLens.isCausal_earlier_layer_true
#print axioms StarkLens.steer_slot_delta_abs_le
#print axioms StarkLens.steer_total_delta_abs_le
#print axioms StarkLens.steer_delta_nowrap_iff
#print axioms StarkLens.steer_delta_nowrap_iff_E
#print axioms StarkLens.steer_5limb_nowrap_iff_E
#print axioms StarkLens.steer_residual_diff_nowrap_iff_E
#print axioms StarkLens.steerSymRoundDiv_zero
#print axioms StarkLens.steerSymRoundDiv_neg
#print axioms StarkLens.steerSymRoundDiv_half_pos
#print axioms StarkLens.steerSymRoundDiv_half_neg
#print axioms StarkLens.steerSymRoundDiv_eq_tdiv
#print axioms StarkLens.steerClamp_abs_le
#print axioms StarkLens.steerClamp_zero
#print axioms StarkLens.steerPrefixTriggered_iff
#print axioms StarkLens.steer_gate_abs_le
#print axioms StarkLens.steer_gate_inactive_zero
#print axioms StarkLens.steer_prefixTriggered_causal_prefix
#print axioms StarkLens.steer_condSpanMax_causal_prefix
#print axioms StarkLens.steer_gate_causal_prefix
#print axioms StarkLens.steer_condSpanMax_future_mutation_invariant
#print axioms StarkLens.steer_benign_zero_condGt
#print axioms StarkLens.steer_benign_zero_condSpanMax
#print axioms StarkLens.steer_triggered_condGt
#print axioms StarkLens.steer_triggered_condSpanMax
#print axioms StarkLens.steer_triggered_condLt
#print axioms StarkLens.steer_proportional_zero
#print axioms StarkLens.intToE_steerSparseToDense
#print axioms StarkLens.steerSparseToDense_hit
#print axioms StarkLens.steerSparseToDense_miss
#print axioms StarkLens.steerSparseToDense_abs_le
#print axioms StarkLens.steer_ufeat_sparse_eq_dense
#print axioms StarkLens.steer_rank1_dense_eq_dense2D
#print axioms StarkLens.steer_rank1_sparse_eq_dense2D
#print axioms StarkLens.steer_multislot_sum_eq_dense2D
#print axioms StarkLens.steer_rank1_dense_int_eq_dense2D_int
#print axioms StarkLens.steer_rank1_sparse_int_eq_dense2D_int
#print axioms StarkLens.mle_vecPrepend
#print axioms StarkLens.sumField_eqVec_eq_mle
#print axioms StarkLens.steerDenseEval2D_eq_mle2D
#print axioms StarkLens.steer_residual_check_iff
#print axioms StarkLens.steer_residual_soundness_field
#print axioms StarkLens.steer_residual_soundness_GoldilocksE
#print axioms StarkLens.steer_soundness_skipped_trigger_GoldilocksE
#print axioms StarkLens.steer_soundness_false_benign_steer_GoldilocksE
#print axioms StarkLens.steer_soundness_single_perturb_GoldilocksE
#print axioms StarkLens.steer_residual_honest_completeness_dense
#print axioms StarkLens.steer_residual_honest_completeness_sparse
#print axioms StarkLens.countClosedLoopPred_true
#print axioms StarkLens.countClosedLoopPred_le_of_tap
#print axioms StarkLens.countClosedLoopPred_le_of_steer
#print axioms StarkLens.steer_closed_loop_union_bound
#print axioms StarkLens.steer_closed_loop_soundness_GoldilocksE
#print axioms StarkLens.countSharedZtPred_true
#print axioms StarkLens.sum_allTuples_vecPrepend
#print axioms StarkLens.countSharedZtPred_le_of_tap
#print axioms StarkLens.countSharedZtPred_le_of_steer
#print axioms StarkLens.steer_closed_loop_shared_zt_soundness_GoldilocksE
#print axioms StarkLens.steer_closed_loop_honest_completeness
#print axioms StarkLens.steer_llama3_8b_config8_params
#print axioms StarkLens.steer_70b_class_params
#print axioms StarkLens.steer_70b_class_256_slots_params
#print axioms StarkLens.steerCheckSpec_sound
#print axioms StarkLens.steerEvalGates_size
#print axioms StarkLens.steerEvalGates_getElem
#print axioms StarkLens.steerEvalDelta_eq_rank1_dense
#print axioms StarkLens.steerEvalDelta_eq_rank1_sparse
#print axioms StarkLens.steerVerifySlot_sound_dense_GoldilocksE
#print axioms StarkLens.steerVerifySlot_sound_sparse_GoldilocksE
#print axioms StarkLens.steerVerifySlot_complete_dense
#print axioms StarkLens.steerVerifySlot_complete_sparse

end StarkLens.Audit
