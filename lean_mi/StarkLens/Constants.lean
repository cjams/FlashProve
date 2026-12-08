/-!
# FlashProve MI_BANK Constants and Goldilocks Base Field

All constants mirror `/home/cjams/dev/legilimen/FlashProve/prover/mi/plan_rounds.h`
and `blocks/field/gl64.h` 1-to-1.
-/

namespace StarkLens

/-- Goldilocks prime `p = 2^64 - 2^32 + 1 = 0xFFFFFFFF00000001` (`blocks/field/gl64.h`). -/
def GOLDILOCKS_P : Nat := 18446744069414584321

theorem goldilocks_p_eq : GOLDILOCKS_P = 2^64 - 2^32 + 1 := by decide

theorem goldilocks_p_pos : 0 < GOLDILOCKS_P := by decide

theorem goldilocks_p_gt_one : 1 < GOLDILOCKS_P := by decide

/-- Cubic non-residue `NR = 2` for `E = F_p[X] / (X^3 - 2)` (`blocks/field/gl64.h`). -/
def GOLDILOCKS_NR : Nat := 2

/-- Log2 of witness columns (`prover/mi/plan_rounds.h:72`). -/
def MI_LOG_COLS : Nat := 6

/-- Number of columns in `B` per token row (`prover/mi/plan_rounds.h:73`). -/
def MI_COLS : Nat := 2 ^ MI_LOG_COLS

/-- Reply slack bits when `check_max = true` (`prover/mi/plan_rounds.h:74`). -/
def MI_TOK_BITS : Nat := 37

/-- Prompt / unchecked-max slack bits (`prover/mi/plan_rounds.h:75`). -/
def MI_PROMPT_BITS : Nat := 38

/-- Offset `2^37` for prompt / unchecked-max tokens (`prover/mi/plan_rounds.h:76`). -/
def MI_OFF : Int := (2 : Int) ^ 37

/-- Starting column of mean-slack bit-decomposition (`prover/mi/plan_rounds.h:77`). -/
def MI_MEAN_COL0 : Nat := 38

/-- Half bit-width of mean-slack stored in row 0 and row 1 (`prover/mi/plan_rounds.h:78`). -/
def MI_MEAN_HALF_BITS : Nat := 23

/-- Total bit-width of mean-slack (`prover/mi/plan_rounds.h:79`). -/
def MI_MEAN_BITS : Nat := 2 * MI_MEAN_HALF_BITS

/-- Maximum absolute threshold `|tau| <= 2^35` (`prover/mi/plan_rounds.h:80`). -/
def MI_MAX_ABS_TAU : Int := (2 : Int) ^ 35

/-- Maximum absolute 12-bit signed direction entry `|v_j| <= 4095` (`prover/mi/plan_rounds.h:81`). -/
def MI_MAX_ABS_V : Nat := 4095

/-- Maximum absolute activation entry `|a_{t,j}| <= 2047`. -/
def MI_MAX_ABS_A : Nat := 2047

/-- Maximum hidden dimension `d <= 4096` for no-overflow guarantee. -/
def MI_MAX_D : Nat := 4096

/-- Maximum sequence length `T <= 256` (`lt <= 8`) for no-overflow guarantee. -/
def MI_MAX_T : Nat := 256

/-- Maximum MI bank slots `P <= 16` (`prover/mi/plan_rounds.h:82`). -/
def MI_MAX_BANK : Nat := 16

/-- Maximum per-token score magnitude `2^35`. -/
def MI_MAX_ABS_SCORE : Int := (2 : Int) ^ 35

/-- Exact worst-case inner product bound `d * 4095 * 2047 <= 2^35` for `d <= 4096`. -/
theorem worst_case_score_bound (d : Nat) (hd : d ≤ MI_MAX_D) :
    ((d * MI_MAX_ABS_V * MI_MAX_ABS_A : Nat) : Int) ≤ MI_MAX_ABS_SCORE := by
  have h1 : d * MI_MAX_ABS_V * MI_MAX_ABS_A ≤ MI_MAX_D * MI_MAX_ABS_V * MI_MAX_ABS_A := by
    have : d * MI_MAX_ABS_V ≤ MI_MAX_D * MI_MAX_ABS_V := Nat.mul_le_mul_right _ hd
    exact Nat.mul_le_mul_right _ this
  have h2 : MI_MAX_D * MI_MAX_ABS_V * MI_MAX_ABS_A ≤ 2 ^ 35 := by decide
  have h3 : d * MI_MAX_ABS_V * MI_MAX_ABS_A ≤ 2 ^ 35 := Nat.le_trans h1 h2
  exact Int.ofNat_le.mpr h3

/-- Column ranges for token slack (`0..37`) and mean slack (`38..60`) fit disjointly in `MI_COLS = 64`. -/
theorem mi_col_layout_disjoint :
    MI_TOK_BITS ≤ MI_PROMPT_BITS ∧
    MI_PROMPT_BITS ≤ MI_MEAN_COL0 ∧
    MI_MEAN_COL0 + MI_MEAN_HALF_BITS ≤ MI_COLS := by
  decide

/-- Number of booleanity variables `nv = log_slots + lt + MI_LOG_COLS` (`plan_rounds.h:94`). -/
def miNv (lt logSlots : Nat) : Nat := logSlots + lt + MI_LOG_COLS

/-- Total PSC mask count `2 * nv + 4` (`plan_rounds.h:106-108`). -/
def miMaskCount (lt logSlots : Nat) : Nat := 2 * miNv lt logSlots + 4

/-- Per-token bit width `K_t`: 37 for reply tokens when `check_max`, else 38 (`plan_rounds.h:621`). -/
def miTokenBits (checkMax : Bool) (r e t : Nat) : Nat :=
  if checkMax && (r ≤ t && t < e) then MI_TOK_BITS else MI_PROMPT_BITS

/-- Per-token target offset `C_t`: `tau_max` for reply tokens when `check_max`, else `MI_OFF = 2^37` (`plan_rounds.h:620`). -/
def miTokenConst (checkMax : Bool) (tauMax : Int) (r e t : Nat) : Int :=
  if checkMax && (r ≤ t && t < e) then tauMax else MI_OFF

/-- Reply bit width `K_reply`: 37 when `check_max`, else 38 (`plan_rounds.h:438`). -/
def miReplyBits (checkMax : Bool) : Nat :=
  if checkMax then MI_TOK_BITS else MI_PROMPT_BITS

/-- Reply token constant `C_tok`: `tau_max` when `check_max`, else `MI_OFF = 2^37` (`plan_rounds.h:439`). -/
def miReplyConst (checkMax : Bool) (tauMax : Int) : Int :=
  if checkMax then tauMax else MI_OFF

/-- Integer congruence modulo the Goldilocks prime `p`. -/
def ModP (a b : Int) : Prop :=
  a % (GOLDILOCKS_P : Int) = b % (GOLDILOCKS_P : Int)

theorem modP_refl (a : Int) : ModP a a := rfl

theorem modP_symm {a b : Int} (h : ModP a b) : ModP b a := h.symm

theorem modP_trans {a b c : Int} (h1 : ModP a b) (h2 : ModP b c) : ModP a c := h1.trans h2

theorem modP_iff_dvd (a b : Int) : ModP a b ↔ ((GOLDILOCKS_P : Int) ∣ (a - b)) := by
  unfold ModP
  constructor
  · intro h
    have hsub : (a - b) % (GOLDILOCKS_P : Int) = 0 := by
      rw [Int.sub_emod, h, Int.sub_self, Int.zero_emod]
    exact Int.dvd_of_emod_eq_zero hsub
  · intro ⟨k, hk⟩
    have ha : a = b + (GOLDILOCKS_P : Int) * k := by omega
    rw [ha, Int.add_mul_emod_self_left]

/-- Fundamental no-wrap lemma: if `a ≡ b (mod p)` and `|a - b| < p`, then `a = b` over `Int`. -/
theorem modP_eq_of_abs_lt {a b : Int}
    (hmod : ModP a b)
    (hlo : -(GOLDILOCKS_P : Int) < a - b)
    (hhi : a - b < (GOLDILOCKS_P : Int)) : a = b := by
  have hdvd : (GOLDILOCKS_P : Int) ∣ (a - b) := (modP_iff_dvd a b).mp hmod
  rcases hdvd with ⟨k, hk⟩
  have hp : (0 : Int) < GOLDILOCKS_P := by decide
  have hk0 : k = 0 := by
    rcases Int.lt_trichotomy k 0 with hlt | heq | hgt
    · have hk1 : k ≤ -1 := by omega
      have hmul : (GOLDILOCKS_P : Int) * k ≤ (GOLDILOCKS_P : Int) * (-1) :=
        Int.mul_le_mul_of_nonneg_left hk1 (Int.le_of_lt hp)
      omega
    · exact heq
    · have hk1 : 1 ≤ k := by omega
      have hmul : (GOLDILOCKS_P : Int) * 1 ≤ (GOLDILOCKS_P : Int) * k :=
        Int.mul_le_mul_of_nonneg_left hk1 (Int.le_of_lt hp)
      omega
  subst hk0
  omega

/-- Goldilocks base field `F_p` represented by canonical residues `< GOLDILOCKS_P`. -/
abbrev Fp := Fin GOLDILOCKS_P

/-- Canonical map `Int → F_p` matching `mi_from_i64` in `prover/mi/plan_rounds.h:334-338`. -/
def Fp.ofInt (x : Int) : Fp :=
  ⟨(x % (GOLDILOCKS_P : Int)).toNat, by
    have hp : (0 : Int) < GOLDILOCKS_P := by decide
    have h0 : 0 ≤ x % (GOLDILOCKS_P : Int) := Int.emod_nonneg x (by omega)
    have hlt : x % (GOLDILOCKS_P : Int) < (GOLDILOCKS_P : Int) := Int.emod_lt_of_pos x hp
    omega⟩

theorem Fp.ofInt_eq_iff (a b : Int) : Fp.ofInt a = Fp.ofInt b ↔ ModP a b := by
  unfold Fp.ofInt ModP
  constructor
  · intro h
    have hv : (a % (GOLDILOCKS_P : Int)).toNat = (b % (GOLDILOCKS_P : Int)).toNat :=
      congrArg Fin.val h
    have hp : (0 : Int) < GOLDILOCKS_P := by decide
    have ha : 0 ≤ a % (GOLDILOCKS_P : Int) := Int.emod_nonneg a (by omega)
    have hb : 0 ≤ b % (GOLDILOCKS_P : Int) := Int.emod_nonneg b (by omega)
    omega
  · intro h
    apply Fin.ext
    simp [h]

/-- Exact match with C++ `mi_from_i64` sign-branching formula (`plan_rounds.h:334-338`). -/
def miFromI64 (x : Int) : Fp :=
  if x ≥ 0 then
    ⟨(x.toNat) % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩
  else
    let mag := (-x).toNat
    ⟨(GOLDILOCKS_P - (mag % GOLDILOCKS_P)) % GOLDILOCKS_P, Nat.mod_lt _ goldilocks_p_pos⟩

theorem miFromI64_eq_ofInt (x : Int) : miFromI64 x = Fp.ofInt x := by
  unfold miFromI64 Fp.ofInt
  apply Fin.ext
  have hp : (0 : Int) < GOLDILOCKS_P := by decide
  split
  · rename_i hge
    dsimp only
    have hx : x = ((x.toNat : Nat) : Int) := by omega
    have hrhs : x % (GOLDILOCKS_P : Int) = ((x.toNat % GOLDILOCKS_P : Nat) : Int) := by
      have hnat : ((x.toNat : Nat) : Int) % (GOLDILOCKS_P : Int) =
          ((x.toNat % GOLDILOCKS_P : Nat) : Int) := (Int.natCast_emod x.toNat GOLDILOCKS_P).symm
      rw [← hx] at hnat
      exact hnat
    rw [hrhs, Int.toNat_natCast]
  · rename_i hlt
    dsimp only
    let m := (-x).toNat
    have hneg : x = -(m : Int) := by omega
    have hmod_lt : m % GOLDILOCKS_P < GOLDILOCKS_P := Nat.mod_lt _ goldilocks_p_pos
    change (GOLDILOCKS_P - m % GOLDILOCKS_P) % GOLDILOCKS_P = (x % (GOLDILOCKS_P : Int)).toNat
    by_cases hz : m % GOLDILOCKS_P = 0
    · rw [hz, Nat.sub_zero, Nat.mod_self]
      have h1 : GOLDILOCKS_P ∣ m := Nat.dvd_of_mod_eq_zero hz
      rcases h1 with ⟨k, hk⟩
      have hx_eq : x = (GOLDILOCKS_P : Int) * (-(k : Int)) := by
        rw [hneg, hk, Int.natCast_mul, Int.mul_neg]
      have hrhs : x % (GOLDILOCKS_P : Int) = 0 := by
        rw [hx_eq, Int.mul_emod_right]
      rw [hrhs]
      rfl
    · have hpos : 0 < m % GOLDILOCKS_P := Nat.pos_of_ne_zero hz
      have hsub_lt : GOLDILOCKS_P - m % GOLDILOCKS_P < GOLDILOCKS_P := by omega
      rw [Nat.mod_eq_of_lt hsub_lt]
      have hq : GOLDILOCKS_P * (m / GOLDILOCKS_P) + m % GOLDILOCKS_P = m :=
        Nat.div_add_mod m GOLDILOCKS_P
      have hx_eq : x = ((GOLDILOCKS_P - m % GOLDILOCKS_P : Nat) : Int) +
          (GOLDILOCKS_P : Int) * (-((m / GOLDILOCKS_P : Nat) : Int) - 1) := by
        have hq' : (GOLDILOCKS_P : Int) * ((m / GOLDILOCKS_P : Nat) : Int) +
            ((m % GOLDILOCKS_P : Nat) : Int) = (m : Int) := by
          have := congrArg (fun n : Nat => (n : Int)) hq
          simpa [Int.natCast_add, Int.natCast_mul] using this
        have hsub' : ((GOLDILOCKS_P - m % GOLDILOCKS_P : Nat) : Int) =
            (GOLDILOCKS_P : Int) - ((m % GOLDILOCKS_P : Nat) : Int) := by omega
        rw [hsub', Int.mul_sub, Int.mul_neg, Int.mul_one]
        omega
      have hrhs : x % (GOLDILOCKS_P : Int) = ((GOLDILOCKS_P - m % GOLDILOCKS_P : Nat) : Int) := by
        rw [hx_eq, Int.add_mul_emod_self_left]
        exact Int.emod_eq_of_lt (Int.natCast_nonneg _) (Int.ofNat_lt.mpr hsub_lt)
      rw [hrhs, Int.toNat_natCast]

end StarkLens
