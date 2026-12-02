import MIBank.Constants
import MIBank.NoWrap
import MIBank.Polynomials
import MIBank.Booleanity
import MIBank.CrossLink
import MIBank.Completeness
import MIBank.GoldilocksField
import MIBank.JSpace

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

namespace MIBank.Audit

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

/-! ### Mechanical Axiom Audit (`#print axioms`) on ALL Main Theorems -/

#print axioms MIBank.worst_case_score_bound
#print axioms MIBank.miFromI64_eq_ofInt
#print axioms MIBank.innerProd_abs_le
#print axioms MIBank.no_wrap_token_exact
#print axioms MIBank.no_wrap_exact_max
#print axioms MIBank.no_wrap_exact_max_fp
#print axioms MIBank.no_wrap_exact_max_from_activations
#print axioms MIBank.no_wrap_exact_mean
#print axioms MIBank.no_wrap_exact_mean_matrix
#print axioms MIBank.no_wrap_exact_mean_from_activations
#print axioms MIBank.univariate_roots_le_deg
#print axioms MIBank.multilinear_schwartz_zippel
#print axioms MIBank.booleanity_zero_check_iff
#print axioms MIBank.booleanity_is_binary_iff
#print axioms MIBank.booleanity_zero_check_soundness
#print axioms MIBank.psc_epsilon_soundness
#print axioms MIBank.psc_round_degree2_soundness
#print axioms MIBank.psc_y_round_soundness
#print axioms MIBank.mi_booleanity_psc_total_soundness
#print axioms MIBank.cross_link_tie_iff
#print axioms MIBank.cross_link_tie_soundness
#print axioms MIBank.evalPoly_finToList_eq_batchSumPow
#print axioms MIBank.batch_soundness
#print axioms MIBank.bitSum_natBit_eq
#print axioms MIBank.miFillSlotWitness_isBit
#print axioms MIBank.honest_witness_completeness
#print axioms MIBank.goldilocks_p_prime
#print axioms MIBank.GoldilocksF.fieldCard_GoldilocksF
#print axioms MIBank.GoldilocksF.nr_not_cube
#print axioms MIBank.GoldilocksE.fieldCard_GoldilocksE
#print axioms MIBank.jspace_max_bmax_nowrap
#print axioms MIBank.jspace_bmax_nowrap_of_le
#print axioms MIBank.jspace_coord_true_abs_le
#print axioms MIBank.jspace_nowrap_iff
#print axioms MIBank.jspace_nowrap_iff_E
#print axioms MIBank.jspace_exact_int_from_activations
#print axioms MIBank.jspace_exact_int_from_activations_E
#print axioms MIBank.jspace_lhs_sub_rhs_eq
#print axioms MIBank.jspace_lhs_sub_rhs_eq_mle
#print axioms MIBank.jspace_lhs_sub_rhs_int_eq
#print axioms MIBank.allChallengePairs_length
#print axioms MIBank.countPairPredGammaFirst_eq_allChallengePairs
#print axioms MIBank.countPairPredGammaFirst_eq_ZFirst
#print axioms MIBank.batchSumPow_roots_le
#print axioms MIBank.jspace_soundness_two_stage_reverse
#print axioms MIBank.jspace_soundness_reverse_order
#print axioms MIBank.jspace_soundness_same_order
#print axioms MIBank.jspace_end_to_end_soundness_GoldilocksE
#print axioms MIBank.jspace_honest_completeness_field
#print axioms MIBank.jspace_honest_completeness
#print axioms MIBank.jspace_slot_inactive_trivial
#print axioms MIBank.jspace_slot_unique_group
#print axioms MIBank.jspace_multislot_composition
#print axioms MIBank.jspace_combined_batch_soundness
#print axioms MIBank.jspace_llama3_8b_params

end MIBank.Audit
