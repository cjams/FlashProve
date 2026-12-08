import StarkLens.Constants

/-!
# Theorem 1: No-Wrap Exact Integer Extraction (`no_wrap_exact_max` & `no_wrap_exact_mean`)

Proves that under the FlashProve MI_BANK no-overflow bounds
(`d ≤ 4096`, `|a_{t,j}| ≤ 2047`, `|v_j| ≤ 4095`, `|tau| ≤ 2^35`, `r < e ≤ T ≤ 256`),
binary witness bits and the Goldilocks mod-`p` per-token & mean equations imply the
EXACT integer threshold inequalities:
- `check_max = true`: for every `t ∈ [r, e)`, `s_t ≤ tau_max` over `Int`.
- `check_mean = true` (for BOTH `check_max = true` and `check_max = false`):
  `∑_{t=r}^{e-1} s_t ≤ (e - r) * tau_mean` over `Int`.

Matches `prover/mi/plan_rounds.h` lines 429–539 and 600–647 1-to-1.
-/

namespace StarkLens

/-- Sum `f 0 + f 1 + ... + f (n - 1)` over `Int`. -/
def sumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumInt f n + f n

/-- Sum `∑_{t = r}^{e - 1} f t` over `Int` (0 when `e ≤ r`). -/
def sumRangeInt (f : Nat → Int) (r e : Nat) : Int :=
  sumInt (fun i => f (r + i)) (e - r)

/-- Unsigned binary integer value `∑_{k = 0}^{K - 1} 2^k * bits k`. -/
def bitSum (bits : Nat → Nat) (K : Nat) : Int :=
  sumInt (fun k => ((2 ^ k : Nat) : Int) * (bits k : Int)) K

/-- Predicate asserting a witness entry is a binary bit in `{0, 1}`. -/
def IsBit (b : Nat) : Prop := b = 0 ∨ b = 1

/-- Mean-slack bit extraction from rows 0 and 1, columns `38..60` (`plan_rounds.h:441-465`). -/
def matrixMeanBit (B : Nat → Nat → Nat) (k : Nat) : Nat :=
  if k < MI_MEAN_HALF_BITS then
    B 0 (MI_MEAN_COL0 + k)
  else
    B 1 (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS))

/-- Explicit two-row linear form checked in `mi_build_link_equation` (`plan_rounds.h:441-465`):
    `∑_{k=0}^{22} 2^k B(0, 38+k) + ∑_{k=0}^{22} 2^(23+k) B(1, 38+k)`. -/
def meanSlackFromMatrix (B : Nat → Nat → Nat) : Int :=
  bitSum (fun k => B 0 (MI_MEAN_COL0 + k)) MI_MEAN_HALF_BITS +
  sumInt (fun k => ((2 ^ (MI_MEAN_HALF_BITS + k) : Nat) : Int) *
    (B 1 (MI_MEAN_COL0 + k) : Int)) MI_MEAN_HALF_BITS

/-- Inner product `s = ∑_{j = 0}^{d - 1} a_j * v_j` over `Int`. -/
def innerProd (d : Nat) (a v : Nat → Int) : Int :=
  sumInt (fun j => a j * v j) d

/-! ### Basic `sumInt` and `bitSum` lemmas -/

theorem sumInt_congr {f g : Nat → Int} {n : Nat} (h : ∀ i, i < n → f i = g i) :
    sumInt f n = sumInt g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumInt]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumInt_add (f g : Nat → Int) (n : Nat) :
    sumInt (fun i => f i + g i) n = sumInt f n + sumInt g n := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_const (c : Int) (n : Nat) :
    sumInt (fun _ => c) n = (n : Int) * c := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, ih]
    have hsucc : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hsucc, Int.add_mul, Int.one_mul]

theorem sumInt_mul_left (c : Int) (f : Nat → Int) (n : Nat) :
    sumInt (fun i => c * f i) n = c * sumInt f n := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, ih, Int.mul_add]

theorem sumInt_nonneg {f : Nat → Int} {n : Nat} (h : ∀ i, i < n → 0 ≤ f i) :
    0 ≤ sumInt f n := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [sumInt]
    have h1 := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have h2 := h k (Nat.lt_succ_self k)
    omega

theorem sumInt_le {f g : Nat → Int} {n : Nat} (h : ∀ i, i < n → f i ≤ g i) :
    sumInt f n ≤ sumInt g n := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [sumInt]
    have h1 := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have h2 := h k (Nat.lt_succ_self k)
    omega

theorem sumInt_split (f : Nat → Int) (a b : Nat) :
    sumInt f (a + b) = sumInt f a + sumInt (fun i => f (a + i)) b := by
  induction b with
  | zero => simp [sumInt]
  | succ k ih =>
    have h : a + (k + 1) = (a + k) + 1 := Nat.add_assoc a k 1
    rw [h]
    simp only [sumInt, ih]
    omega

theorem bitSum_nonneg (bits : Nat → Nat) (K : Nat) : 0 ≤ bitSum bits K := by
  apply sumInt_nonneg
  intro k _
  have h1 : (0 : Int) ≤ ((2 ^ k : Nat) : Int) := Int.natCast_nonneg _
  have h2 : (0 : Int) ≤ (bits k : Int) := Int.natCast_nonneg _
  exact Int.mul_nonneg h1 h2

theorem bitSum_le_pow_sub_one {bits : Nat → Nat} {K : Nat}
    (hbits : ∀ k, k < K → IsBit (bits k)) :
    bitSum bits K ≤ (2 : Int) ^ K - 1 := by
  induction K with
  | zero =>
    simp [bitSum, sumInt]
  | succ m ih =>
    simp only [bitSum, sumInt]
    have hprev : bitSum bits m ≤ (2 : Int) ^ m - 1 :=
      ih (fun k hk => hbits k (Nat.lt_succ_of_lt hk))
    have hm : IsBit (bits m) := hbits m (Nat.lt_succ_self m)
    have hbm : (bits m : Int) ≤ 1 := by
      rcases hm with h0 | h1 <;> omega
    have hpow_eq : ((2 ^ m : Nat) : Int) = (2 : Int) ^ m := by
      rw [Int.natCast_pow]
      rfl
    have hpow_nonneg : (0 : Int) ≤ (2 : Int) ^ m := by
      rw [← hpow_eq]
      exact Int.natCast_nonneg _
    have hterm : ((2 ^ m : Nat) : Int) * (bits m : Int) ≤ (2 : Int) ^ m := by
      rw [hpow_eq]
      have := Int.mul_le_mul_of_nonneg_left hbm hpow_nonneg
      omega
    have hpow_succ : (2 : Int) ^ (m + 1) = (2 : Int) ^ m + (2 : Int) ^ m := by
      rw [Int.pow_succ]
      omega
    unfold bitSum at hprev
    omega

theorem bitSum_lt_pow {bits : Nat → Nat} {K : Nat}
    (hbits : ∀ k, k < K → IsBit (bits k)) :
    bitSum bits K < (2 : Int) ^ K := by
  have := bitSum_le_pow_sub_one hbits
  omega

/-- Proves that `meanSlackFromMatrix B` (the exact linear form in `mi_build_link_equation`)
    equals the 46-bit sum `bitSum (matrixMeanBit B) MI_MEAN_BITS`. -/
theorem meanSlackFromMatrix_eq_bitSum (B : Nat → Nat → Nat) :
    meanSlackFromMatrix B = bitSum (matrixMeanBit B) MI_MEAN_BITS := by
  unfold meanSlackFromMatrix bitSum MI_MEAN_BITS
  have htwo : 2 * MI_MEAN_HALF_BITS = MI_MEAN_HALF_BITS + MI_MEAN_HALF_BITS := by decide
  rw [htwo, sumInt_split]
  have h1 : sumInt (fun k => ((2 ^ k : Nat) : Int) * (B 0 (MI_MEAN_COL0 + k) : Int)) MI_MEAN_HALF_BITS =
      sumInt (fun k => ((2 ^ k : Nat) : Int) * (matrixMeanBit B k : Int)) MI_MEAN_HALF_BITS := by
    apply sumInt_congr
    intro k hk
    simp [matrixMeanBit, hk]
  have h2 : sumInt (fun k => ((2 ^ (MI_MEAN_HALF_BITS + k) : Nat) : Int) *
      (B 1 (MI_MEAN_COL0 + k) : Int)) MI_MEAN_HALF_BITS =
      sumInt (fun i => ((2 ^ (MI_MEAN_HALF_BITS + i) : Nat) : Int) *
      (matrixMeanBit B (MI_MEAN_HALF_BITS + i) : Int)) MI_MEAN_HALF_BITS := by
    apply sumInt_congr
    intro k hk
    have hnot : ¬ (MI_MEAN_HALF_BITS + k < MI_MEAN_HALF_BITS) := by omega
    have hsub : MI_MEAN_HALF_BITS + k - MI_MEAN_HALF_BITS = k := by omega
    simp [matrixMeanBit, hnot, hsub]
  rw [h1, h2]

/-! ### Inner product worst-case bound -/

theorem innerProd_abs_le {d : Nat} {a v : Nat → Int}
    (hd : d ≤ MI_MAX_D)
    (ha : ∀ j, j < d → -(MI_MAX_ABS_A : Int) ≤ a j ∧ a j ≤ (MI_MAX_ABS_A : Int))
    (hv : ∀ j, j < d → -(MI_MAX_ABS_V : Int) ≤ v j ∧ v j ≤ (MI_MAX_ABS_V : Int)) :
    -MI_MAX_ABS_SCORE ≤ innerProd d a v ∧ innerProd d a v ≤ MI_MAX_ABS_SCORE := by
  have hterm : ∀ j, j < d →
      -((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) ≤ a j * v j ∧
      a j * v j ≤ ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) := by
    intro j hj
    have ⟨ha1, ha2⟩ := ha j hj
    have ⟨hv1, hv2⟩ := hv j hj
    have hA : (0 : Int) ≤ MI_MAX_ABS_A := by decide
    have hV : (0 : Int) ≤ MI_MAX_ABS_V := by decide
    have hprod : ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) =
        (MI_MAX_ABS_A : Int) * (MI_MAX_ABS_V : Int) := by decide
    rw [hprod]
    rcases Int.le_total 0 (a j) with ha_ge | ha_le
    · constructor
      · have h1 : (a j) * (-(MI_MAX_ABS_V : Int)) ≤ a j * v j :=
          Int.mul_le_mul_of_nonneg_left hv1 ha_ge
        have h2 : (MI_MAX_ABS_A : Int) * (-(MI_MAX_ABS_V : Int)) ≤ a j * (-(MI_MAX_ABS_V : Int)) := by
          rw [Int.mul_neg, Int.mul_neg]
          have := Int.mul_le_mul_of_nonneg_right ha2 hV
          omega
        rw [Int.mul_neg] at h2
        omega
      · have h1 : a j * v j ≤ a j * (MI_MAX_ABS_V : Int) :=
          Int.mul_le_mul_of_nonneg_left hv2 ha_ge
        have h2 : a j * (MI_MAX_ABS_V : Int) ≤ (MI_MAX_ABS_A : Int) * (MI_MAX_ABS_V : Int) :=
          Int.mul_le_mul_of_nonneg_right ha2 hV
        omega
    · have ha_neg_ge : 0 ≤ -a j := by omega
      have ha_neg_le : -a j ≤ MI_MAX_ABS_A := by omega
      have hv_neg_le : -v j ≤ MI_MAX_ABS_V := by omega
      have hv_neg_ge : -(MI_MAX_ABS_V : Int) ≤ -v j := by omega
      have heq : a j * v j = (-a j) * (-v j) := by
        rw [Int.neg_mul_neg]
      rw [heq]
      constructor
      · have h1 : (-a j) * (-(MI_MAX_ABS_V : Int)) ≤ (-a j) * (-v j) :=
          Int.mul_le_mul_of_nonneg_left hv_neg_ge ha_neg_ge
        have h2 : (MI_MAX_ABS_A : Int) * (-(MI_MAX_ABS_V : Int)) ≤ (-a j) * (-(MI_MAX_ABS_V : Int)) := by
          rw [Int.mul_neg, Int.mul_neg]
          have := Int.mul_le_mul_of_nonneg_right ha_neg_le hV
          omega
        rw [Int.mul_neg] at h2
        omega
      · have h1 : (-a j) * (-v j) ≤ (-a j) * (MI_MAX_ABS_V : Int) :=
          Int.mul_le_mul_of_nonneg_left hv_neg_le ha_neg_ge
        have h2 : (-a j) * (MI_MAX_ABS_V : Int) ≤ (MI_MAX_ABS_A : Int) * (MI_MAX_ABS_V : Int) :=
          Int.mul_le_mul_of_nonneg_right ha_neg_le hV
        omega
  have hsum_ub : innerProd d a v ≤ (d : Int) * ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) := by
    unfold innerProd
    have h1 := sumInt_le (fun j hj => (hterm j hj).2)
    rw [sumInt_const] at h1
    exact h1
  have hsum_lb : -((d : Int) * ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int)) ≤ innerProd d a v := by
    unfold innerProd
    have h1 := sumInt_le (fun j hj => (hterm j hj).1)
    rw [sumInt_const, Int.mul_neg] at h1
    exact h1
  have hmax : (d : Int) * ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) ≤ MI_MAX_ABS_SCORE := by
    have hb := worst_case_score_bound d hd
    have heq : (d : Int) * ((MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) =
        ((d * MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) := by
      rw [← Int.natCast_mul, Nat.mul_assoc]
    rw [heq]
    exact hb
  omega

/-! ### Theorem 1a: Exact Per-Token Extraction & `no_wrap_exact_max` -/

/-- Exact integer lift of ANY per-token Goldilocks mod-`p` equation
    (covers both `tight = true` with `C_t = tau_max, K_t = 37` and `tight = false` with `C_t = 2^37, K_t = 38`). -/
theorem no_wrap_token_exact
    (checkMax : Bool) (tauMax : Int) (r e t : Nat)
    (s_t : Int) (B_t : Nat → Nat)
    (hs : -MI_MAX_ABS_SCORE ≤ s_t ∧ s_t ≤ MI_MAX_ABS_SCORE)
    (htau : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (hbits : ∀ k, k < miTokenBits checkMax r e t → IsBit (B_t k))
    (heq_mod : ModP (s_t + bitSum B_t (miTokenBits checkMax r e t))
                    (miTokenConst checkMax tauMax r e t)) :
    s_t + bitSum B_t (miTokenBits checkMax r e t) = miTokenConst checkMax tauMax r e t := by
  have hS_ge : 0 ≤ bitSum B_t (miTokenBits checkMax r e t) := bitSum_nonneg B_t _
  have hS_lt : bitSum B_t (miTokenBits checkMax r e t) <
      (2 : Int) ^ (miTokenBits checkMax r e t) := bitSum_lt_pow hbits
  apply modP_eq_of_abs_lt heq_mod
  · -- lower bound: -p < (s_t + S) - C_t
    unfold miTokenBits miTokenConst at *
    by_cases h : (checkMax && (r ≤ t && t < e)) = true
    · simp only [h, ↓reduceIte] at *
      have hconst : -(GOLDILOCKS_P : Int) < -MI_MAX_ABS_SCORE - MI_MAX_ABS_TAU := by decide
      omega
    · simp only [h, Bool.false_eq_true, ↓reduceIte] at *
      have hconst : -(GOLDILOCKS_P : Int) < -MI_MAX_ABS_SCORE - MI_OFF := by decide
      omega
  · -- upper bound: (s_t + S) - C_t < p
    unfold miTokenBits miTokenConst at *
    by_cases h : (checkMax && (r ≤ t && t < e)) = true
    · simp only [h, ↓reduceIte] at *
      have hconst : MI_MAX_ABS_SCORE + (2 : Int) ^ MI_TOK_BITS + MI_MAX_ABS_TAU < GOLDILOCKS_P := by decide
      omega
    · simp only [h, Bool.false_eq_true, ↓reduceIte] at *
      have hconst : MI_MAX_ABS_SCORE + (2 : Int) ^ MI_PROMPT_BITS - MI_OFF < GOLDILOCKS_P := by decide
      omega

/-- **Theorem 1a (`no_wrap_exact_max`)**:
    When `check_max = true`, under the no-overflow bounds, binary witness bits and the Goldilocks
    mod-`p` per-token equation for every reply token `t ∈ [r, e)` imply the EXACT integer bound
    `s_t ≤ tau_max` (no modular wrap-around is possible). -/
theorem no_wrap_exact_max
    (tauMax : Int) (r e : Nat)
    (s : Nat → Int) (B : Nat → Nat → Nat)
    (htau : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, r ≤ t → t < e → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hbits : ∀ t, r ≤ t → t < e → ∀ k, k < MI_TOK_BITS → IsBit (B t k))
    (heq_mod : ∀ t, r ≤ t → t < e →
      ModP (s t + bitSum (B t) MI_TOK_BITS) tauMax) :
    ∀ t, r ≤ t → t < e → s t ≤ tauMax := by
  intro t hrt hte
  have hin : (true && (r ≤ t && t < e)) = true := by
    simp [hrt, hte]
  have hbits' : ∀ k, k < miTokenBits true r e t → IsBit (B t k) := by
    unfold miTokenBits
    simpa [hin] using hbits t hrt hte
  have heq' : ModP (s t + bitSum (B t) (miTokenBits true r e t))
                   (miTokenConst true tauMax r e t) := by
    unfold miTokenBits miTokenConst
    simpa [hin] using heq_mod t hrt hte
  have hexact := no_wrap_token_exact true tauMax r e t (s t) (B t) (hs t hrt hte) htau hbits' heq'
  unfold miTokenBits miTokenConst at hexact
  simp only [hin, ↓reduceIte] at hexact
  have hnonneg : 0 ≤ bitSum (B t) MI_TOK_BITS := bitSum_nonneg (B t) MI_TOK_BITS
  omega

/-- `Fp.ofInt` wrapper for Theorem 1a matching C++ `mi_from_i64` field equations. -/
theorem no_wrap_exact_max_fp
    (tauMax : Int) (r e : Nat)
    (s : Nat → Int) (B : Nat → Nat → Nat)
    (htau : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, r ≤ t → t < e → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hbits : ∀ t, r ≤ t → t < e → ∀ k, k < MI_TOK_BITS → IsBit (B t k))
    (heq_fp : ∀ t, r ≤ t → t < e →
      Fp.ofInt (s t + bitSum (B t) MI_TOK_BITS) = Fp.ofInt tauMax) :
    ∀ t, r ≤ t → t < e → s t ≤ tauMax :=
  no_wrap_exact_max tauMax r e s B htau hs hbits
    (fun t hrt hte => (Fp.ofInt_eq_iff _ _).mp (heq_fp t hrt hte))

/-! ### Theorem 1b: Exact Mean Extraction (`no_wrap_exact_mean`) -/

/-- **Theorem 1b (`no_wrap_exact_mean`)**:
    Works for BOTH `checkMax = true` (where `C_tok = tauMax`, `K_reply = 37`) AND
    `checkMax = false` (where `C_tok = 2^37`, `K_reply = 38`).
    Under the no-overflow bounds (`r < e ≤ T ≤ 256`, `|s_t| ≤ 2^35`, `|tau| ≤ 2^35`),
    if all witness bits are in `{0, 1}` and both the per-token and mean Goldilocks mod-`p`
    equations hold, then over exact `Int`:
      `∑_{t = r}^{e - 1} s_t ≤ (e - r) * tau_mean`. -/
theorem no_wrap_exact_mean
    (checkMax : Bool) (tauMax tauMean : Int) (r e T : Nat)
    (s : Nat → Int) (B : Nat → Nat → Nat) (B_mean : Nat → Nat)
    (hre : r < e) (heT : e ≤ T) (hT : T ≤ MI_MAX_T)
    (htauMax : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (htauMean : -MI_MAX_ABS_TAU ≤ tauMean ∧ tauMean ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, r ≤ t → t < e → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hbits_tok : ∀ t, r ≤ t → t < e → ∀ k, k < miReplyBits checkMax → IsBit (B t k))
    (hbits_mean : ∀ k, k < MI_MEAN_BITS → IsBit (B_mean k))
    (heq_tok_mod : ∀ t, r ≤ t → t < e →
      ModP (s t + bitSum (B t) (miReplyBits checkMax)) (miReplyConst checkMax tauMax))
    (heq_mean_mod :
      ModP (bitSum B_mean MI_MEAN_BITS -
            sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e)
           (((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax))) :
    sumRangeInt s r e ≤ ((e - r : Nat) : Int) * tauMean := by
  -- Step 1: Every reply token's mod-p equation lifts to exact integer equality.
  have htok_exact : ∀ t, r ≤ t → t < e →
      s t + bitSum (B t) (miReplyBits checkMax) = miReplyConst checkMax tauMax := by
    intro t hrt hte
    have hcond : (checkMax && (r ≤ t && t < e)) = checkMax := by
      cases checkMax <;> simp [hrt, hte]
    have hK : miTokenBits checkMax r e t = miReplyBits checkMax := by
      unfold miTokenBits miReplyBits
      simp [hcond]
    have hC : miTokenConst checkMax tauMax r e t = miReplyConst checkMax tauMax := by
      unfold miTokenConst miReplyConst
      simp [hcond]
    have h1 := no_wrap_token_exact checkMax tauMax r e t (s t) (B t)
      (hs t hrt hte) htauMax
      (by rw [hK]; exact hbits_tok t hrt hte)
      (by rw [hK, hC]; exact heq_tok_mod t hrt hte)
    rw [hK, hC] at h1
    exact h1
  -- Step 2: Sum the per-token exact equalities over t ∈ [r, e).
  have hsum_tok :
      sumRangeInt s r e + sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e =
      ((e - r : Nat) : Int) * miReplyConst checkMax tauMax := by
    unfold sumRangeInt
    rw [← sumInt_add]
    have hcongr : sumInt (fun i => s (r + i) + bitSum (B (r + i)) (miReplyBits checkMax)) (e - r) =
        sumInt (fun _ => miReplyConst checkMax tauMax) (e - r) := by
      apply sumInt_congr
      intro i hi
      exact htok_exact (r + i) (Nat.le_add_right r i) (by omega)
    rw [hcongr, sumInt_const]
  -- Step 3: Bound every term in the mean equation so |LHS - RHS| < p.
  have hSmean_ge : 0 ≤ bitSum B_mean MI_MEAN_BITS := bitSum_nonneg B_mean MI_MEAN_BITS
  have hSmean_lt : bitSum B_mean MI_MEAN_BITS < (2 : Int) ^ MI_MEAN_BITS := bitSum_lt_pow hbits_mean
  have hlen_le : ((e - r : Nat) : Int) ≤ (MI_MAX_T : Int) := by omega
  have hlen_ge : (0 : Int) ≤ ((e - r : Nat) : Int) := Int.natCast_nonneg _
  -- Bound ∑_{t=r}^{e-1} S_tok(t) ∈ [0, 256 * 2^38).
  have hStok_sum_ge : 0 ≤ sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e := by
    unfold sumRangeInt
    apply sumInt_nonneg
    intro i _
    exact bitSum_nonneg _ _
  have hStok_sum_le :
      sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e ≤
      ((e - r : Nat) : Int) * (2 : Int) ^ MI_PROMPT_BITS := by
    unfold sumRangeInt
    have h1 : sumInt (fun i => bitSum (B (r + i)) (miReplyBits checkMax)) (e - r) ≤
        sumInt (fun _ => (2 : Int) ^ MI_PROMPT_BITS) (e - r) := by
      apply sumInt_le
      intro i hi
      have hlt := bitSum_lt_pow (hbits_tok (r + i) (Nat.le_add_right r i) (by omega))
      have hpow_le : (2 : Int) ^ (miReplyBits checkMax) ≤ (2 : Int) ^ MI_PROMPT_BITS := by
        cases checkMax <;> decide
      omega
    rw [sumInt_const] at h1
    exact h1
  have hStok_sum_ub :
      sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e ≤
      (MI_MAX_T : Int) * (2 : Int) ^ MI_PROMPT_BITS := by
    have h2 : ((e - r : Nat) : Int) * (2 : Int) ^ MI_PROMPT_BITS ≤
        (MI_MAX_T : Int) * (2 : Int) ^ MI_PROMPT_BITS :=
      Int.mul_le_mul_of_nonneg_right hlen_le (by decide)
    omega
  -- Bound |tauMean - C_tok| <= 2^35 + 2^37 = 5 * 2^35.
  have hdiff_bound :
      -(MI_MAX_ABS_TAU + MI_OFF) ≤ tauMean - miReplyConst checkMax tauMax ∧
      tauMean - miReplyConst checkMax tauMax ≤ MI_MAX_ABS_TAU + MI_OFF := by
    unfold miReplyConst
    cases checkMax
    · simp only [Bool.false_eq_true, ↓reduceIte]
      have h0 : MI_MAX_ABS_TAU ≤ MI_OFF := by decide
      omega
    · simp only [↓reduceIte]
      have h0 : MI_MAX_ABS_TAU ≤ MI_OFF := by decide
      omega
  have hrhs_bound :
      -((MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF)) ≤
        ((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax) ∧
      ((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax) ≤
        (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF) := by
    have hM_ge : (0 : Int) ≤ MI_MAX_ABS_TAU + MI_OFF := by decide
    constructor
    · have h1 : ((e - r : Nat) : Int) * (-(MI_MAX_ABS_TAU + MI_OFF)) ≤
          ((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax) :=
        Int.mul_le_mul_of_nonneg_left hdiff_bound.1 hlen_ge
      have h2 : ((e - r : Nat) : Int) * (MI_MAX_ABS_TAU + MI_OFF) ≤
          (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF) :=
        Int.mul_le_mul_of_nonneg_right hlen_le hM_ge
      rw [Int.mul_neg] at h1
      omega
    · have h1 : ((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax) ≤
          ((e - r : Nat) : Int) * (MI_MAX_ABS_TAU + MI_OFF) :=
        Int.mul_le_mul_of_nonneg_left hdiff_bound.2 hlen_ge
      have h2 : ((e - r : Nat) : Int) * (MI_MAX_ABS_TAU + MI_OFF) ≤
          (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF) :=
        Int.mul_le_mul_of_nonneg_right hlen_le hM_ge
      omega
  -- Step 4: Lift the mean mod-p equation to exact integer equality via `modP_eq_of_abs_lt`.
  have hmean_exact :
      bitSum B_mean MI_MEAN_BITS -
        sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e =
      ((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax) := by
    apply modP_eq_of_abs_lt heq_mean_mod
    · have hconst :
          -(GOLDILOCKS_P : Int) <
            -((MI_MAX_T : Int) * (2 : Int) ^ MI_PROMPT_BITS) -
            (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF) := by decide
      omega
    · have hconst :
          (2 : Int) ^ MI_MEAN_BITS + (MI_MAX_T : Int) * (MI_MAX_ABS_TAU + MI_OFF) <
            (GOLDILOCKS_P : Int) := by decide
      omega
  -- Step 5: Cancel `(e - r) * C_tok` identically and use `bitSum B_mean >= 0`.
  have hcancel :
      sumRangeInt s r e + bitSum B_mean MI_MEAN_BITS = ((e - r : Nat) : Int) * tauMean := by
    rw [Int.mul_sub] at hmean_exact
    omega
  omega

/-- Matrix-layout version of Theorem 1b directly matching `mi_build_link_equation`
    (`plan_rounds.h:441-485`) where the 46 mean-slack bits live in row 0 cols 38..60
    and row 1 cols 38..60 of `B`. -/
theorem no_wrap_exact_mean_matrix
    (checkMax : Bool) (tauMax tauMean : Int) (r e T : Nat)
    (s : Nat → Int) (B : Nat → Nat → Nat)
    (hre : r < e) (heT : e ≤ T) (hT : T ≤ MI_MAX_T)
    (htauMax : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (htauMean : -MI_MAX_ABS_TAU ≤ tauMean ∧ tauMean ≤ MI_MAX_ABS_TAU)
    (hs : ∀ t, r ≤ t → t < e → -MI_MAX_ABS_SCORE ≤ s t ∧ s t ≤ MI_MAX_ABS_SCORE)
    (hbits_all : ∀ t c, t < T → c < MI_COLS → IsBit (B t c))
    (hT2 : 2 ≤ T)
    (heq_tok_mod : ∀ t, r ≤ t → t < e →
      ModP (s t + bitSum (B t) (miReplyBits checkMax)) (miReplyConst checkMax tauMax))
    (heq_mean_mod :
      ModP (meanSlackFromMatrix B -
            sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e)
           (((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax))) :
    sumRangeInt s r e ≤ ((e - r : Nat) : Int) * tauMean := by
  rw [meanSlackFromMatrix_eq_bitSum] at heq_mean_mod
  apply no_wrap_exact_mean checkMax tauMax tauMean r e T s B (matrixMeanBit B)
    hre heT hT htauMax htauMean hs _ _ heq_tok_mod heq_mean_mod
  · intro t hrt hte k hk
    have hk_cols : k < MI_COLS := by
      unfold miReplyBits at hk
      cases checkMax <;> simp [MI_TOK_BITS, MI_PROMPT_BITS, MI_COLS, MI_LOG_COLS] at hk ⊢ <;> omega
    exact hbits_all t k (Nat.lt_of_lt_of_le hte heT) hk_cols
  · intro k hk
    unfold matrixMeanBit
    by_cases hlt : k < MI_MEAN_HALF_BITS
    · simp only [hlt, ↓reduceIte]
      have hc : MI_MEAN_COL0 + k < MI_COLS := by
        simp [MI_MEAN_COL0, MI_MEAN_HALF_BITS, MI_COLS, MI_LOG_COLS] at hlt ⊢
        omega
      exact hbits_all 0 (MI_MEAN_COL0 + k) (by omega) hc
    · simp only [hlt, ↓reduceIte]
      have hc : MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS) < MI_COLS := by
        simp [MI_MEAN_COL0, MI_MEAN_HALF_BITS, MI_MEAN_BITS, MI_COLS, MI_LOG_COLS] at hk hlt ⊢
        omega
      exact hbits_all 1 (MI_MEAN_COL0 + (k - MI_MEAN_HALF_BITS)) (by omega) hc

/-- End-to-end corollary of Theorem 1a directly from bounded activations `|a_{t,j}| ≤ 2047`,
    12-bit direction `|v_j| ≤ 4095`, and hidden dimension `d ≤ 4096`. -/
theorem no_wrap_exact_max_from_activations
    (d : Nat) (tauMax : Int) (r e : Nat)
    (a : Nat → Nat → Int) (v : Nat → Int) (B : Nat → Nat → Nat)
    (hd : d ≤ MI_MAX_D)
    (ha : ∀ t j, r ≤ t → t < e → j < d → -(MI_MAX_ABS_A : Int) ≤ a t j ∧ a t j ≤ (MI_MAX_ABS_A : Int))
    (hv : ∀ j, j < d → -(MI_MAX_ABS_V : Int) ≤ v j ∧ v j ≤ (MI_MAX_ABS_V : Int))
    (htau : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (hbits : ∀ t, r ≤ t → t < e → ∀ k, k < MI_TOK_BITS → IsBit (B t k))
    (heq_mod : ∀ t, r ≤ t → t < e →
      ModP (innerProd d (a t) v + bitSum (B t) MI_TOK_BITS) tauMax) :
    ∀ t, r ≤ t → t < e → innerProd d (a t) v ≤ tauMax :=
  no_wrap_exact_max tauMax r e (fun t => innerProd d (a t) v) B htau
    (fun t hrt hte => innerProd_abs_le hd (fun j hj => ha t j hrt hte hj) hv)
    hbits heq_mod

/-- End-to-end corollary of Theorem 1b directly from bounded activations `|a_{t,j}| ≤ 2047`,
    12-bit direction `|v_j| ≤ 4095`, hidden dimension `d ≤ 4096`, and `r < e ≤ T ≤ 256`. -/
theorem no_wrap_exact_mean_from_activations
    (checkMax : Bool) (d : Nat) (tauMax tauMean : Int) (r e T : Nat)
    (a : Nat → Nat → Int) (v : Nat → Int) (B : Nat → Nat → Nat)
    (hd : d ≤ MI_MAX_D) (hT2 : 2 ≤ T) (hre : r < e) (heT : e ≤ T) (hT : T ≤ MI_MAX_T)
    (ha : ∀ t j, r ≤ t → t < e → j < d → -(MI_MAX_ABS_A : Int) ≤ a t j ∧ a t j ≤ (MI_MAX_ABS_A : Int))
    (hv : ∀ j, j < d → -(MI_MAX_ABS_V : Int) ≤ v j ∧ v j ≤ (MI_MAX_ABS_V : Int))
    (htauMax : -MI_MAX_ABS_TAU ≤ tauMax ∧ tauMax ≤ MI_MAX_ABS_TAU)
    (htauMean : -MI_MAX_ABS_TAU ≤ tauMean ∧ tauMean ≤ MI_MAX_ABS_TAU)
    (hbits_all : ∀ t c, t < T → c < MI_COLS → IsBit (B t c))
    (heq_tok_mod : ∀ t, r ≤ t → t < e →
      ModP (innerProd d (a t) v + bitSum (B t) (miReplyBits checkMax)) (miReplyConst checkMax tauMax))
    (heq_mean_mod :
      ModP (meanSlackFromMatrix B -
            sumRangeInt (fun t => bitSum (B t) (miReplyBits checkMax)) r e)
           (((e - r : Nat) : Int) * (tauMean - miReplyConst checkMax tauMax))) :
    sumRangeInt (fun t => innerProd d (a t) v) r e ≤ ((e - r : Nat) : Int) * tauMean :=
  no_wrap_exact_mean_matrix checkMax tauMax tauMean r e T
    (fun t => innerProd d (a t) v) B hre heT hT htauMax htauMean
    (fun t hrt hte => innerProd_abs_le hd (fun j hj => ha t j hrt hte hj) hv)
    hbits_all hT2 heq_tok_mod heq_mean_mod

end StarkLens
