import StarkLens.Constants
import StarkLens.NoWrap

/-!
# Theorem 4: Honest Witness Completeness (`honest_witness_completeness`)

Defines `miFillSlotWitness` mirroring `mi_fill_slot_witness` in
`/home/cjams/dev/legilimen/FlashProve/prover/mi/plan_rounds.h:602-647` bit-for-bit,
and proves that for ANY honest scores satisfying the no-overflow bounds and enabled
integer thresholds (`check_max` and/or `check_mean`, including negative thresholds and
`check_max = false, check_mean = true`):
1. Every slack value is non-negative and fits strictly below its bit-width (`2^37`, `2^38`, `2^46`).
2. Every entry of `B` produced by `miFillSlotWitness` is a binary bit in `{0, 1}`.
3. Every per-token equation holds identically over `Int` and over Goldilocks `F_p` (`ModP` / `Fp.ofInt`).
4. When `check_mean = true`, the exact two-row matrix mean equation (`meanSlackFromMatrix`)
   holds identically over `Int` and over Goldilocks `F_p` (`ModP` / `Fp.ofInt`).
-/

namespace StarkLens

/-- Configuration of one MI slot mirroring `struct MISlot` (`plan_rounds.h:128-135`). -/
structure MISlotSpec where
  active : Bool
  checkMax : Bool
  checkMean : Bool
  tauMax : Int
  tauMean : Int

/-- Extract bit `k` of unsigned integer `u`: `(u >> k) & 1`. -/
def natBit (u k : Nat) : Nat := (u / 2 ^ k) % 2

theorem natBit_isBit (u k : Nat) : IsBit (natBit u k) := by
  unfold IsBit natBit
  omega

/-- Key bit-reconstruction identity: for `u < 2^K`, `∑_{k=0}^{K-1} 2^k * ((u >> k) & 1) = u`. -/
theorem bitSum_natBit_eq : ∀ (K u : Nat), u < 2 ^ K → bitSum (natBit u) K = (u : Int)
  | 0, u, hu => by
    have h0 : u = 0 := by
      have : 2 ^ 0 = 1 := rfl
      omega
    subst h0
    rfl
  | K + 1, u, hu => by
    unfold bitSum
    simp only [sumInt]
    have hpow_pos : 0 < 2 ^ K := Nat.pow_pos (by decide)
    have hpow_succ : 2 ^ (K + 1) = 2 ^ K * 2 := Nat.pow_succ 2 K
    have hdiv_lt : u / 2 ^ K < 2 := by
      rw [hpow_succ] at hu
      exact Nat.div_lt_of_lt_mul (by omega)
    have hrem_lt : u % 2 ^ K < 2 ^ K := Nat.mod_lt u hpow_pos
    -- For every k < K, bit k of u equals bit k of (u % 2^K).
    have hlow_bits : ∀ k, k < K → natBit u k = natBit (u % 2 ^ K) k := by
      intro k hk
      unfold natBit
      let q := u / 2 ^ K
      let rem := u % 2 ^ K
      have hdiv_pow : 2 ^ k ∣ 2 ^ K := Nat.pow_dvd_pow 2 (Nat.le_of_lt hk)
      rcases hdiv_pow with ⟨m, hm⟩
      have hsplit : u = rem + q * 2 ^ K := by
        have := Nat.div_add_mod u (2 ^ K)
        rw [Nat.mul_comm] at this
        change q * 2 ^ K + rem = u at this
        omega
      have hk_pos : 0 < 2 ^ k := Nat.pow_pos (by decide)
      have hdiv_eq : u / 2 ^ k = rem / 2 ^ k + q * m := by
        have hmul_eq : q * 2 ^ K = 2 ^ k * (q * m) := by
          rw [hm, ← Nat.mul_assoc, Nat.mul_comm q (2 ^ k), Nat.mul_assoc]
        have hu' : u = rem + 2 ^ k * (q * m) := by omega
        calc
          u / 2 ^ k = (rem + 2 ^ k * (q * m)) / 2 ^ k := by rw [← hu']
          _         = rem / 2 ^ k + q * m := Nat.add_mul_div_left rem (q * m) hk_pos
      have hm_even : 2 ∣ m := by
        have h1 : 2 ^ (k + 1) ∣ 2 ^ K := Nat.pow_dvd_pow 2 hk
        rw [hm, Nat.pow_succ] at h1
        exact (Nat.mul_dvd_mul_iff_left hk_pos).mp h1
      rcases hm_even with ⟨m', hm'⟩
      have h2eq : q * m = 2 * (q * m') := by
        rw [hm', ← Nat.mul_assoc, Nat.mul_comm q 2, Nat.mul_assoc]
      change (u / 2 ^ k) % 2 = (rem / 2 ^ k) % 2
      rw [hdiv_eq, h2eq, Nat.add_mul_mod_self_left]
    have hlow_sum :
        sumInt (fun k => ((2 ^ k : Nat) : Int) * (natBit u k : Int)) K =
        ((u % 2 ^ K : Nat) : Int) := by
      have hcongr :
          sumInt (fun k => ((2 ^ k : Nat) : Int) * (natBit u k : Int)) K =
          bitSum (natBit (u % 2 ^ K)) K := by
        unfold bitSum
        apply sumInt_congr
        intro k hk
        rw [hlow_bits k hk]
      rw [hcongr]
      exact bitSum_natBit_eq K (u % 2 ^ K) hrem_lt
    have hhi_bit : natBit u K = u / 2 ^ K := by
      unfold natBit
      exact Nat.mod_eq_of_lt hdiv_lt
    rw [hlow_sum, hhi_bit]
    have hdm : 2 ^ K * (u / 2 ^ K) + u % 2 ^ K = u := Nat.div_add_mod u (2 ^ K)
    have hdm_int : ((2 ^ K : Nat) : Int) * ((u / 2 ^ K : Nat) : Int) +
        ((u % 2 ^ K : Nat) : Int) = (u : Int) := by
      have := congrArg (fun n : Nat => (n : Int)) hdm
      simpa [Int.natCast_add, Int.natCast_mul] using this
    omega

/-- Witness matrix generator matching `mi_fill_slot_witness` in `prover/mi/plan_rounds.h:602-647`
    bit-for-bit:
    - Token `t < T`, cols `0 .. K_t - 1`: binary decomposition of `d_t = C_t - s_t`
    - Row `0`, cols `38 .. 60` (`MI_MEAN_COL0 .. MI_MEAN_COL0 + 22`): low 23 bits of `delta`
    - Row `1`, cols `38 .. 60` (`MI_MEAN_COL0 .. MI_MEAN_COL0 + 22`): high 23 bits of `delta`
    - All other entries: `0`. -/
def miFillSlotWitness (T r e : Nat) (slot : MISlotSpec) (s : Nat → Int) (t c : Nat) : Nat :=
  if !slot.active || t ≥ T || c ≥ MI_COLS then
    0
  else
    let nbits := miTokenBits slot.checkMax r e t
    if c < nbits then
      let d_t := miTokenConst slot.checkMax slot.tauMax r e t - s t
      if 0 ≤ d_t && d_t < (2 : Int) ^ nbits then
        natBit d_t.toNat c
      else
        0
    else if slot.checkMean && t == 0 && MI_MEAN_COL0 ≤ c && c < MI_MEAN_COL0 + MI_MEAN_HALF_BITS then
      let delta := ((e - r : Nat) : Int) * slot.tauMean - sumRangeInt s r e
      if 0 ≤ delta && delta < (2 : Int) ^ MI_MEAN_BITS then
        natBit delta.toNat (c - MI_MEAN_COL0)
      else
        0
    else if slot.checkMean && t == 1 && MI_MEAN_COL0 ≤ c && c < MI_MEAN_COL0 + MI_MEAN_HALF_BITS then
      let delta := ((e - r : Nat) : Int) * slot.tauMean - sumRangeInt s r e
      if 0 ≤ delta && delta < (2 : Int) ^ MI_MEAN_BITS then
        natBit delta.toNat (MI_MEAN_HALF_BITS + (c - MI_MEAN_COL0))
      else
        0
    else
      0

/-- Exact honesty check returned as `bool ok` by `mi_fill_slot_witness` (`plan_rounds.h:623, 636`). -/
def miFillSlotOk (T r e : Nat) (slot : MISlotSpec) (s : Nat → Int) : Prop :=
  (∀ t, t < T →
    let d_t := miTokenConst slot.checkMax slot.tauMax r e t - s t
    0 ≤ d_t ∧ d_t < (2 : Int) ^ (miTokenBits slot.checkMax r e t)) ∧
  (slot.checkMean = true →
    let delta := ((e - r : Nat) : Int) * slot.tauMean - sumRangeInt s r e
    0 ≤ delta ∧ delta < (2 : Int) ^ MI_MEAN_BITS)

/-- Every entry produced by `miFillSlotWitness` is ALWAYS a binary bit in `{0, 1}`,
    even unconditionally (regardless of inputs). -/
theorem miFillSlotWitness_isBit (T r e : Nat) (slot : MISlotSpec) (s : Nat → Int) (t c : Nat) :
    IsBit (miFillSlotWitness T r e slot s t c) := by
  unfold miFillSlotWitness
  by_cases h0 : (!slot.active || decide (t ≥ T) || decide (c ≥ MI_COLS)) = true
  · rw [if_pos h0]; exact Or.inl rfl
  · rw [if_neg h0]
    dsimp only
    by_cases h1 : c < miTokenBits slot.checkMax r e t
    · rw [if_pos h1]
      split
      · exact natBit_isBit _ _
      · exact Or.inl rfl
    · rw [if_neg h1]
      by_cases h2 : (slot.checkMean && (t == 0) && decide (MI_MEAN_COL0 ≤ c) &&
          decide (c < MI_MEAN_COL0 + MI_MEAN_HALF_BITS)) = true
      · rw [if_pos h2]
        split
        · exact natBit_isBit _ _
        · exact Or.inl rfl
      · rw [if_neg h2]
        by_cases h3 : (slot.checkMean && (t == 1) && decide (MI_MEAN_COL0 ≤ c) &&
            decide (c < MI_MEAN_COL0 + MI_MEAN_HALF_BITS)) = true
        · rw [if_pos h3]
          split
          · exact natBit_isBit _ _
          · exact Or.inl rfl
        · rw [if_neg h3]; exact Or.inl rfl

/-- Helper: for bounded honest scores, `miFillSlotOk` holds. -/
theorem miFillSlotOk_of_honest
    (T r e : Nat) (slot : MISlotSpec) (s : Nat → Int)
    (hre : r < e) (heT : e ≤ T) (hT : T ≤ MI_MAX_T)
    (htauMax : -MI_MAX_ABS_TAU ≤ slot.tauMax ∧ slot.tauMax ≤ MI_MAX_ABS_TAU)
    (htauMean : -MI_MAX_ABS_TAU ≤ slot.tauMean ∧ slot.tauMean ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, t < T → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hmax : slot.checkMax = true → ∀ t, r ≤ t → t < e → s t ≤ slot.tauMax)
    (hmean : slot.checkMean = true → sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean) :
    miFillSlotOk T r e slot s := by
  constructor
  · intro t ht
    have hst := hs t ht
    unfold miTokenConst miTokenBits
    by_cases htight : (slot.checkMax && (r ≤ t && t < e)) = true
    · simp only [htight, ↓reduceIte]
      have hcmax : slot.checkMax = true := by
        cases hcm : slot.checkMax <;> simp [hcm] at htight ⊢
      have hrt : r ≤ t := by
        cases hcm : slot.checkMax <;> simp [hcm] at htight
        exact htight.1
      have hte : t < e := by
        cases hcm : slot.checkMax <;> simp [hcm] at htight
        exact htight.2
      have hle : s t ≤ slot.tauMax := hmax hcmax t hrt hte
      have hconst : MI_MAX_ABS_TAU + MI_MAX_ABS_SCORE < (2 : Int) ^ MI_TOK_BITS := by decide
      omega
    · simp only [htight, Bool.false_eq_true, ↓reduceIte]
      have hlo : MI_MAX_ABS_SCORE ≤ MI_OFF := by decide
      have hhi : MI_OFF + MI_MAX_ABS_SCORE < (2 : Int) ^ MI_PROMPT_BITS := by decide
      omega
  · intro hcm
    have hsum_le : sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean := hmean hcm
    -- Lower bound on `sumRangeInt s r e`: `-(e - r) * MI_MAX_ABS_SCORE <= sumRangeInt s r e`.
    have hsum_lb : -(((e - r : Nat) : Int) * MI_MAX_ABS_SCORE) ≤ sumRangeInt s r e := by
      unfold sumRangeInt
      have h1 : sumInt (fun _ => -MI_MAX_ABS_SCORE) (e - r) ≤
          sumInt (fun i => s (r + i)) (e - r) := by
        apply sumInt_le
        intro i hi
        exact (hs (r + i) (by omega)).1
      rw [sumInt_const, Int.mul_neg] at h1
      exact h1
    have hlen_le : ((e - r : Nat) : Int) ≤ (MI_MAX_T : Int) := by omega
    have hlen_ge : (0 : Int) ≤ ((e - r : Nat) : Int) := Int.natCast_nonneg _
    have htau_ub : ((e - r : Nat) : Int) * slot.tauMean ≤ ((e - r : Nat) : Int) * MI_MAX_ABS_TAU :=
      Int.mul_le_mul_of_nonneg_left htauMean.2 hlen_ge
    have htot_ub : ((e - r : Nat) : Int) * (MI_MAX_ABS_TAU + MI_MAX_ABS_SCORE) ≤
        (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_MAX_ABS_SCORE) :=
      Int.mul_le_mul_of_nonneg_right hlen_le (by decide)
    have hconst : (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_MAX_ABS_SCORE) <
        (2 : Int) ^ MI_MEAN_BITS := by decide
    rw [Int.mul_add] at htot_ub
    omega

/-- **Theorem 4 (`honest_witness_completeness`)**:
    For ANY active slot (`slot.active = true`), `2 ≤ T ≤ 256`, `r < e ≤ T`, bounded thresholds
    (`|tau| ≤ 2^35`), bounded scores (`|s_t| ≤ 2^35`) satisfying all enabled integer thresholds
    (`check_max` and/or `check_mean`, covering ALL combinations including `check_max = false, check_mean = true`
    and negative thresholds), `B := miFillSlotWitness T r e slot s` satisfies:
    1. `miFillSlotOk T r e slot s` (every slack is non-negative and fits in its bit width).
    2. `∀ t c, IsBit (B t c)` (every entry of `B` is in `{0, 1}`).
    3. For every token `t < T`, the exact per-token integer AND Goldilocks mod-`p` equation holds:
       `s_t + ∑_{k=0}^{K_t-1} 2^k B(t, k) = C_t` (both over `Int` and `Fp.ofInt` / `ModP`).
    4. When `slot.checkMean = true`, the exact two-row matrix mean integer AND Goldilocks mod-`p`
       equation holds:
       `meanSlackFromMatrix B - ∑_{t=r}^{e-1} ∑_{k=0}^{K_reply-1} 2^k B(t, k) = (e - r) * (tau_mean - C_tok)`
       (both over `Int` and `Fp.ofInt` / `ModP`). -/
theorem honest_witness_completeness
    (T r e : Nat) (slot : MISlotSpec) (s : Nat → Int)
    (hactive : slot.active = true)
    (hT2 : 2 ≤ T) (hre : r < e) (heT : e ≤ T) (hT : T ≤ MI_MAX_T)
    (htauMax : -MI_MAX_ABS_TAU ≤ slot.tauMax ∧ slot.tauMax ≤ MI_MAX_ABS_TAU)
    (htauMean : -MI_MAX_ABS_TAU ≤ slot.tauMean ∧ slot.tauMean ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, t < T → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hmax : slot.checkMax = true → ∀ t, r ≤ t → t < e → s t ≤ slot.tauMax)
    (hmean : slot.checkMean = true → sumRangeInt s r e ≤ ((e - r : Nat) : Int) * slot.tauMean) :
    let B := miFillSlotWitness T r e slot s
    miFillSlotOk T r e slot s ∧
    (∀ t c, IsBit (B t c)) ∧
    (∀ t, t < T →
      s t + bitSum (B t) (miTokenBits slot.checkMax r e t) =
        miTokenConst slot.checkMax slot.tauMax r e t ∧
      Fp.ofInt (s t + bitSum (B t) (miTokenBits slot.checkMax r e t)) =
        Fp.ofInt (miTokenConst slot.checkMax slot.tauMax r e t)) ∧
    (slot.checkMean = true →
      meanSlackFromMatrix B -
        sumRangeInt (fun t => bitSum (B t) (miReplyBits slot.checkMax)) r e =
          ((e - r : Nat) : Int) * (slot.tauMean - miReplyConst slot.checkMax slot.tauMax) ∧
      Fp.ofInt (meanSlackFromMatrix B -
        sumRangeInt (fun t => bitSum (B t) (miReplyBits slot.checkMax)) r e) =
          Fp.ofInt (((e - r : Nat) : Int) * (slot.tauMean - miReplyConst slot.checkMax slot.tauMax))) := by
  have hok := miFillSlotOk_of_honest T r e slot s hre heT hT htauMax htauMean hs hmax hmean
  -- Step 1: Per-token exact equation for all `t < T`.
  have htok : ∀ t, t < T →
      s t + bitSum (miFillSlotWitness T r e slot s t) (miTokenBits slot.checkMax r e t) =
        miTokenConst slot.checkMax slot.tauMax r e t := by
    intro t ht
    have ⟨hd_ge, hd_lt⟩ := hok.1 t ht
    let nbits := miTokenBits slot.checkMax r e t
    let d_t := miTokenConst slot.checkMax slot.tauMax r e t - s t
    have hd_ge' : 0 ≤ d_t := hd_ge
    have hd_lt' : d_t < (2 : Int) ^ nbits := hd_lt
    have hnbits_le : nbits ≤ MI_COLS := by
      unfold nbits miTokenBits
      by_cases h : (slot.checkMax && (r ≤ t && t < e)) = true <;>
        simp [h, MI_TOK_BITS, MI_PROMPT_BITS, MI_COLS, MI_LOG_COLS]
    have hbits_eq :
        bitSum (miFillSlotWitness T r e slot s t) nbits = bitSum (natBit d_t.toNat) nbits := by
      unfold bitSum
      apply sumInt_congr
      intro k hk
      have hk_cols : ¬ (k ≥ MI_COLS) := by omega
      have ht_lt : ¬ (t ≥ T) := by omega
      have hcond_d : (decide (0 ≤ d_t) && decide (d_t < (2 : Int) ^ nbits)) = true := by
        rw [decide_eq_true hd_ge', decide_eq_true hd_lt']
        rfl
      have hcell : miFillSlotWitness T r e slot s t k = natBit d_t.toNat k := by
        unfold miFillSlotWitness
        simp only [hactive, Bool.not_true, decide_eq_false ht_lt,
                   decide_eq_false hk_cols, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
        change (if k < nbits then
                  if (decide (0 ≤ d_t) && decide (d_t < (2 : Int) ^ nbits)) = true then natBit d_t.toNat k else 0
                else _) = natBit d_t.toNat k
        rw [if_pos hk, if_pos hcond_d]
      rw [hcell]
    have hdt_nat_lt : d_t.toNat < 2 ^ nbits := by
      have hpow : ((2 ^ nbits : Nat) : Int) = (2 : Int) ^ nbits := by rw [Int.natCast_pow]; rfl
      omega
    have hrecon : bitSum (natBit d_t.toNat) nbits = (d_t.toNat : Int) :=
      bitSum_natBit_eq nbits d_t.toNat hdt_nat_lt
    have hdt_cast : (d_t.toNat : Int) = d_t := by omega
    rw [hbits_eq, hrecon, hdt_cast]
    dsimp only [d_t]
    omega
  -- Step 2: Mean exact equation when `slot.checkMean = true`.
  have hmean_eq : slot.checkMean = true →
      meanSlackFromMatrix (miFillSlotWitness T r e slot s) -
        sumRangeInt (fun t => bitSum (miFillSlotWitness T r e slot s t)
          (miReplyBits slot.checkMax)) r e =
      ((e - r : Nat) : Int) * (slot.tauMean - miReplyConst slot.checkMax slot.tauMax) := by
    intro hcm
    have ⟨hdel_ge, hdel_lt⟩ := hok.2 hcm
    let delta := ((e - r : Nat) : Int) * slot.tauMean - sumRangeInt s r e
    have hdel_ge' : 0 ≤ delta := hdel_ge
    have hdel_lt' : delta < (2 : Int) ^ MI_MEAN_BITS := hdel_lt
    have hcond_del : (decide (0 ≤ delta) && decide (delta < (2 : Int) ^ MI_MEAN_BITS)) = true := by
      rw [decide_eq_true hdel_ge', decide_eq_true hdel_lt']
      rfl
    -- Show `meanSlackFromMatrix B = bitSum (natBit delta.toNat) MI_MEAN_BITS = delta`.
    have hmean_slack : meanSlackFromMatrix (miFillSlotWitness T r e slot s) = delta := by
      rw [meanSlackFromMatrix_eq_bitSum]
      have hcongr :
          bitSum (matrixMeanBit (miFillSlotWitness T r e slot s)) MI_MEAN_BITS =
          bitSum (natBit delta.toNat) MI_MEAN_BITS := by
        unfold bitSum
        apply sumInt_congr
        intro k hk
        unfold matrixMeanBit
        by_cases hlt : k < MI_MEAN_HALF_BITS
        · simp only [hlt, ↓reduceIte]
          have h0T : ¬ (0 ≥ T) := by omega
          have hc_lt : ¬ (MI_MEAN_COL0 + k ≥ MI_COLS) := by
            simp [MI_MEAN_COL0, MI_MEAN_HALF_BITS, MI_COLS, MI_LOG_COLS] at hlt ⊢; omega
          have hc_ge_nbits : ¬ (MI_MEAN_COL0 + k < miTokenBits slot.checkMax r e 0) := by
            unfold miTokenBits
            by_cases hc : (slot.checkMax && (r ≤ 0 && 0 < e)) = true
            · simp only [hc, ↓reduceIte, MI_TOK_BITS, MI_MEAN_COL0]; omega
            · simp only [hc, Bool.false_eq_true, ↓reduceIte, MI_PROMPT_BITS, MI_MEAN_COL0]; omega
          have hrow0 : (slot.checkMean && (0 == 0) &&
              decide (MI_MEAN_COL0 ≤ MI_MEAN_COL0 + k) &&
              decide (MI_MEAN_COL0 + k < MI_MEAN_COL0 + MI_MEAN_HALF_BITS)) = true := by
            simp [hcm, hlt]
          have hcell : miFillSlotWitness T r e slot s 0 (MI_MEAN_COL0 + k) = natBit delta.toNat k := by
            unfold miFillSlotWitness
            simp only [hactive, Bool.not_true, decide_eq_false h0T,
                       decide_eq_false hc_lt, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
            rw [if_neg hc_ge_nbits, if_pos hrow0, if_pos hcond_del]
            simp only [Nat.add_sub_cancel_left]
            rfl
          rw [hcell]
        · simp only [hlt, ↓reduceIte]
          have h1T : ¬ (1 ≥ T) := by omega
          have hk_sub_lt : k - MI_MEAN_HALF_BITS < MI_MEAN_HALF_BITS := by
            simp [MI_MEAN_BITS, MI_MEAN_HALF_BITS] at hk hlt ⊢; omega
          have hc_lt : ¬ (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) ≥ MI_COLS) := by
            simp [MI_MEAN_COL0, MI_MEAN_HALF_BITS, MI_COLS, MI_LOG_COLS] at hk_sub_lt ⊢; omega
          have hc_ge_nbits : ¬ (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) < miTokenBits slot.checkMax r e 1) := by
            unfold miTokenBits
            by_cases hc : (slot.checkMax && (r ≤ 1 && 1 < e)) = true
            · simp only [hc, ↓reduceIte, MI_TOK_BITS, MI_MEAN_COL0]; omega
            · simp only [hc, Bool.false_eq_true, ↓reduceIte, MI_PROMPT_BITS, MI_MEAN_COL0]; omega
          have hnot0 : ¬ ((slot.checkMean && (1 == 0) &&
              decide (MI_MEAN_COL0 ≤ MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS)) &&
              decide (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) < MI_MEAN_COL0 + MI_MEAN_HALF_BITS)) = true) := by
            simp
          have hrow1 : (slot.checkMean && (1 == 1) &&
              decide (MI_MEAN_COL0 ≤ MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS)) &&
              decide (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) < MI_MEAN_COL0 + MI_MEAN_HALF_BITS)) = true := by
            simp [hcm, hk_sub_lt]
          have hcell : miFillSlotWitness T r e slot s 1 (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS)) =
              natBit delta.toNat k := by
            unfold miFillSlotWitness
            simp only [hactive, Bool.not_true, decide_eq_false h1T,
                       decide_eq_false hc_lt, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
            rw [if_neg hc_ge_nbits, if_neg hnot0, if_pos hrow1, if_pos hcond_del]
            have hk_eq : MI_MEAN_HALF_BITS + (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) - MI_MEAN_COL0) = k := by
              omega
            rw [hk_eq]
          rw [hcell]
      rw [hcongr]
      have hdel_nat_lt : delta.toNat < 2 ^ MI_MEAN_BITS := by
        have hpow : ((2 ^ MI_MEAN_BITS : Nat) : Int) = (2 : Int) ^ MI_MEAN_BITS := by
          rw [Int.natCast_pow]; rfl
        omega
      have hrecon := bitSum_natBit_eq MI_MEAN_BITS delta.toNat hdel_nat_lt
      omega
    -- Sum per-token equalities over reply tokens t ∈ [r, e):
    have hsum_reply :
        sumRangeInt s r e +
          sumRangeInt (fun t => bitSum (miFillSlotWitness T r e slot s t)
            (miReplyBits slot.checkMax)) r e =
        ((e - r : Nat) : Int) * miReplyConst slot.checkMax slot.tauMax := by
      unfold sumRangeInt
      rw [← sumInt_add]
      have hcongr :
          sumInt (fun i => s (r + i) + bitSum (miFillSlotWitness T r e slot s (r + i))
            (miReplyBits slot.checkMax)) (e - r) =
          sumInt (fun _ => miReplyConst slot.checkMax slot.tauMax) (e - r) := by
        apply sumInt_congr
        intro i hi
        have hrt : r ≤ r + i := Nat.le_add_right r i
        have hte : r + i < e := by omega
        have htT : r + i < T := Nat.lt_of_lt_of_le hte heT
        have hcond : (slot.checkMax && (r ≤ r + i && r + i < e)) = slot.checkMax := by
          cases slot.checkMax <;> simp [hrt, hte]
        have h1 := htok (r + i) htT
        unfold miTokenBits miTokenConst at h1
        unfold miReplyBits miReplyConst
        simpa [hrt, hte] using h1
      rw [hcongr, sumInt_const]
    rw [hmean_slack, Int.mul_sub]
    dsimp only [delta]
    omega
  refine ⟨hok, miFillSlotWitness_isBit T r e slot s, ?_, ?_⟩
  · intro t ht
    exact ⟨htok t ht, congrArg Fp.ofInt (htok t ht)⟩
  · intro hcm
    exact ⟨hmean_eq hcm, congrArg Fp.ofInt (hmean_eq hcm)⟩

end StarkLens
