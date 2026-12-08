import StarkLens.Constants
import StarkLens.NoWrap
import StarkLens.Polynomials
import StarkLens.Booleanity
import StarkLens.CrossLink
import StarkLens.GoldilocksField

/-!
# Formal Verification of `MI_JSPACE` (Verifiable Low-Rank J++ Lens Projection)

Proves all three core theorems for FlashProve's `MI_JSPACE` protocol in pure Lean 4 core
(zero Mathlib, zero `sorry`, zero `axiom`, zero `native_decide`):

1. **Theorem J1 — Exact Integer No-Wrap for Public `MI_JSPACE` Coordinates:**
   - Given `|a(t, j)| ≤ 2047`, `|V_tilde(m, j)| ≤ S_v`, `B_max = d * S_v * 2047`,
     and `2 * B_max < GOLDILOCKS_P`:
     - `jspace_coord_true_abs_le`: `|C_true(t, m)| ≤ B_max` where
       `C_true(t, m) = ∑_{j < d} V_tilde(m, j) * a(t, j)`.
     - `jspace_nowrap_iff` / `jspace_nowrap_iff_E` / `jspace_exact_int_from_activations`:
       for any publicly range-checked `C_pub(t, m)` with `|C_pub(t, m)| ≤ B_max`,
       `intToGoldilocks (C_pub t m) = intToGoldilocks (C_true t m) ↔ C_pub t m = C_true t m`
       (and identically for `intToE` over `GoldilocksE`). Zero mod-`p` wraparound, no bit-decomposition!

2. **Theorem J2 — Batched `γ`-Folded Schwartz–Zippel Soundness over `FiniteField` & `GoldilocksE`:**
   - Formalizes the exact folded linear claim:
     - `w_folded(γ, j) = ∑_{m < r} γ^m * V(m, j)`
     - `lhs(γ, z) = ∑_{j < d} w_folded(γ, j) * (∑_{t < 2^lt} eq(z, t) * a(t, j))`
     - `rhs(γ, z) = ∑_{m < r} γ^m * (∑_{t < 2^lt} eq(z, t) * C_pub(t, m))`
   - Proves BOTH algebraic identities:
     - `jspace_lhs_sub_rhs_eq`:
       `lhs(γ, z) - rhs(γ, z) = ∑_{m < r} γ^m * (∑_{t < 2^lt} eq(z, t) * (C_true(t, m) - C_pub(t, m)))`
     - `jspace_lhs_sub_rhs_eq_mle`:
       `lhs(γ, z) - rhs(γ, z) = ∑_{t < 2^lt} eq(z, t) * (∑_{m < r} γ^m * (C_true(t, m) - C_pub(t, m)))`
   - Proves BOTH reverse-order (`γ` drawn first from `requestH`, then `z` drawn in `G_g`:
     `jspace_soundness_reverse_order`) AND same-order (`z` first, then `γ`:
     `jspace_soundness_same_order`) exact pair-counting bounds, plus their exact equality
     (`countPairPredGammaFirst_eq_ZFirst`), all yielding:
       `#(cheating (γ, z) ∈ E × E^lt) ≤ (lt + r - 1) * |E|^lt`
     out of `|E|^(lt + 1)` total pairs (exact soundness error `≤ (lt + r - 1) / |E|`).
   - Combines with Theorem J1 over FlashProve's concrete cubic extension `GoldilocksE` (`|E| = p^3`)
     in `jspace_end_to_end_soundness_GoldilocksE`.

3. **Theorem J3 — Honest Completeness & Multi-Slot Independence + Llama-3-8B Concrete Bounds:**
   - `jspace_honest_completeness`: honest `C_pub = C_true` satisfies `|C_pub(t, m)| ≤ B_max` and
     `lhs(γ, z) = rhs(γ, z)` for ALL `(γ, z)`.
   - `jspace_slot_inactive_trivial`, `jspace_slot_unique_group`, `jspace_multislot_composition`,
     `jspace_combined_batch_soundness`: `J` `MI_JSPACE` slots in `G_g` (active iff `layer / Lam == g`,
     trivial `0 = 0` otherwise) compose cleanly and independently with `MI_BANK`'s `P` slots.
   - `jspace_llama3_8b_params`: concrete verified Llama-3-8B parameter inequalities
     (`d = 4096, T = 256, lt = 8, S_v = 32767, r = 128`, `2 * B_max < p`, `(lt + r - 1) = 135`,
     and `135 * 2^184 < p^3`, i.e., > 184-bit soundness).
-/

namespace StarkLens

/-! ### `MI_JSPACE` Protocol Constants (mirroring `prover/mi/plan_rounds.h`) -/

/-- Maximum number of `MI_JSPACE` projection slots (`mi_jspace <J>`). -/
def MI_JSPACE_MAX_SLOTS : Nat := 8

/-- Maximum projection rank `r` per `MI_JSPACE` slot. -/
def MI_JSPACE_MAX_RANK : Nat := 512

/-- Maximum absolute 16-bit signed basis entry `|V_tilde_{m,j}| ≤ 32767`. -/
def MI_JSPACE_MAX_ABS_V : Nat := 32767

/-- Policy ceiling `B_max ≤ 2^40` on public coordinates `|C_{t,m}|`. -/
def MI_JSPACE_MAX_BMAX : Nat := 2 ^ 40

/-- Exact per-instance coordinate magnitude bound `B_max = d * S_v * 2047`. -/
def jspaceBMax (d S_v : Nat) : Nat := d * S_v * MI_MAX_ABS_A

/-- Policy ceiling satisfies `2 * B_max < GOLDILOCKS_P` (zero mod-`p` wraparound). -/
theorem jspace_max_bmax_nowrap : 2 * MI_JSPACE_MAX_BMAX < GOLDILOCKS_P := by decide

/-- Llama-3-8B worst-case bound `4096 * 32767 * 2047 ≤ 2^40`. -/
theorem jspace_llama_bmax_le : jspaceBMax MI_MAX_D MI_JSPACE_MAX_ABS_V ≤ MI_JSPACE_MAX_BMAX := by
  decide

/-- General monotonic bound: if `d ≤ 4096` and `S_v ≤ 32767`, then `2 * B_max < GOLDILOCKS_P`. -/
theorem jspace_bmax_nowrap_of_le {d S_v : Nat}
    (hd : d ≤ MI_MAX_D) (hSv : S_v ≤ MI_JSPACE_MAX_ABS_V) :
    2 * jspaceBMax d S_v < GOLDILOCKS_P := by
  have h1 : d * S_v ≤ MI_MAX_D * MI_JSPACE_MAX_ABS_V := Nat.mul_le_mul hd hSv
  have h2 : jspaceBMax d S_v ≤ jspaceBMax MI_MAX_D MI_JSPACE_MAX_ABS_V :=
    Nat.mul_le_mul_right MI_MAX_ABS_A h1
  have h3 : jspaceBMax d S_v ≤ MI_JSPACE_MAX_BMAX := Nat.le_trans h2 jspace_llama_bmax_le
  have h4 := jspace_max_bmax_nowrap
  omega

/-! ### Canonical Ring Homomorphisms `Int → GoldilocksF → GoldilocksE` -/

/-- Canonical map `Int → GoldilocksF` matching `mi_from_i64` (`plan_rounds.h:334-338`). -/
def intToGoldilocks (x : Int) : GoldilocksF := GoldilocksF.ofInt x

/-- Canonical map `Int → GoldilocksE` embedding `F_p` as constant polynomials `⟨x mod p, 0, 0⟩`. -/
def intToE (x : Int) : GoldilocksE := ⟨intToGoldilocks x, 0, 0⟩

theorem intToGoldilocks_val (x : Int) :
    ((intToGoldilocks x).val : Int) = x % (GOLDILOCKS_P : Int) := by
  unfold intToGoldilocks GoldilocksF.ofInt GoldilocksF.ofFp Fp.ofInt
  dsimp only
  have hp : (0 : Int) < GOLDILOCKS_P := by decide
  have h0 : 0 ≤ x % (GOLDILOCKS_P : Int) := Int.emod_nonneg x (by omega)
  exact Int.toNat_of_nonneg h0

theorem intToGoldilocks_eq_iff (a b : Int) :
    intToGoldilocks a = intToGoldilocks b ↔ ModP a b := by
  unfold intToGoldilocks GoldilocksF.ofInt GoldilocksF.ofFp
  constructor
  · intro h
    have hfp : Fp.ofInt a = Fp.ofInt b := Fin.ext (congrArg GoldilocksF.val h)
    exact (Fp.ofInt_eq_iff a b).mp hfp
  · intro h
    have hfp : Fp.ofInt a = Fp.ofInt b := (Fp.ofInt_eq_iff a b).mpr h
    exact congrArg GoldilocksF.ofFp hfp

theorem intToE_eq_iff (a b : Int) :
    intToE a = intToE b ↔ ModP a b := by
  unfold intToE
  constructor
  · intro h
    exact (intToGoldilocks_eq_iff a b).mp (congrArg GoldilocksE.c0 h)
  · intro h
    have hgf : intToGoldilocks a = intToGoldilocks b := (intToGoldilocks_eq_iff a b).mpr h
    rw [hgf]

theorem intToGoldilocks_zero : intToGoldilocks 0 = 0 := by
  apply GoldilocksF.ext
  have h := intToGoldilocks_val 0
  have h0 : (0 : Int) % (GOLDILOCKS_P : Int) = 0 := Int.zero_emod _
  rw [h0] at h
  change (intToGoldilocks 0).val = 0
  omega

theorem intToGoldilocks_add (a b : Int) :
    intToGoldilocks (a + b) = intToGoldilocks a + intToGoldilocks b := by
  apply GoldilocksF.ext
  have hp : (0 : Int) < GOLDILOCKS_P := by decide
  have ha := intToGoldilocks_val a
  have hb := intToGoldilocks_val b
  have hab := intToGoldilocks_val (a + b)
  change (intToGoldilocks (a + b)).val =
    ((intToGoldilocks a).val + (intToGoldilocks b).val) % GOLDILOCKS_P
  have hmod_nat :
      ((((intToGoldilocks a).val + (intToGoldilocks b).val) % GOLDILOCKS_P : Nat) : Int) =
      (((intToGoldilocks a).val : Int) + ((intToGoldilocks b).val : Int)) % (GOLDILOCKS_P : Int) := by
    rw [Int.natCast_emod, Int.natCast_add]
  have hmod_int :
      (((intToGoldilocks a).val : Int) + ((intToGoldilocks b).val : Int)) % (GOLDILOCKS_P : Int) =
      (a + b) % (GOLDILOCKS_P : Int) := by
    rw [ha, hb, ← Int.add_emod]
  omega

theorem intToGoldilocks_neg (a : Int) :
    intToGoldilocks (-a) = -intToGoldilocks a := by
  apply Field.add_right_cancel (c := intToGoldilocks a)
  rw [← intToGoldilocks_add, Int.add_left_neg, intToGoldilocks_zero, Field.add_left_neg]

theorem intToGoldilocks_sub (a b : Int) :
    intToGoldilocks (a - b) = intToGoldilocks a - intToGoldilocks b := by
  rw [Int.sub_eq_add_neg, intToGoldilocks_add, intToGoldilocks_neg, Field.sub_eq_add_neg]

theorem intToGoldilocks_mul (a b : Int) :
    intToGoldilocks (a * b) = intToGoldilocks a * intToGoldilocks b := by
  apply GoldilocksF.ext
  have ha := intToGoldilocks_val a
  have hb := intToGoldilocks_val b
  have hab := intToGoldilocks_val (a * b)
  change (intToGoldilocks (a * b)).val =
    ((intToGoldilocks a).val * (intToGoldilocks b).val) % GOLDILOCKS_P
  have hmod_nat :
      ((((intToGoldilocks a).val * (intToGoldilocks b).val) % GOLDILOCKS_P : Nat) : Int) =
      (((intToGoldilocks a).val : Int) * ((intToGoldilocks b).val : Int)) % (GOLDILOCKS_P : Int) := by
    rw [Int.natCast_emod, Int.natCast_mul]
  have hmod_int :
      (((intToGoldilocks a).val : Int) * ((intToGoldilocks b).val : Int)) % (GOLDILOCKS_P : Int) =
      (a * b) % (GOLDILOCKS_P : Int) := by
    rw [ha, hb, ← Int.mul_emod]
  omega

theorem intToE_zero : intToE 0 = 0 := by
  unfold intToE
  rw [intToGoldilocks_zero]
  rfl

theorem intToE_add (a b : Int) : intToE (a + b) = intToE a + intToE b := by
  apply GoldilocksE.ext
  · exact intToGoldilocks_add a b
  · change (0 : GoldilocksF) = 0 + 0; rw [Field.zero_add]
  · change (0 : GoldilocksF) = 0 + 0; rw [Field.zero_add]

theorem intToE_neg (a : Int) : intToE (-a) = -intToE a := by
  apply GoldilocksE.ext
  · exact intToGoldilocks_neg a
  · change (0 : GoldilocksF) = -(0 : GoldilocksF); rw [Field.neg_zero]
  · change (0 : GoldilocksF) = -(0 : GoldilocksF); rw [Field.neg_zero]

theorem intToE_sub (a b : Int) : intToE (a - b) = intToE a - intToE b := by
  rw [Int.sub_eq_add_neg, intToE_add, intToE_neg, Field.sub_eq_add_neg]

theorem intToE_mul (a b : Int) : intToE (a * b) = intToE a * intToE b := by
  apply GoldilocksE.ext
  · change intToGoldilocks (a * b) =
      intToGoldilocks a * intToGoldilocks b + GoldilocksF.two * (0 * 0 + 0 * 0)
    rw [intToGoldilocks_mul, Field.mul_zero, Field.zero_add, Field.mul_zero, Field.add_zero]
  · change (0 : GoldilocksF) =
      intToGoldilocks a * 0 + 0 * intToGoldilocks b + GoldilocksF.two * (0 * 0)
    rw [Field.mul_zero, Field.zero_mul, Field.zero_add, Field.mul_zero, Field.mul_zero, Field.add_zero]
  · change (0 : GoldilocksF) =
      intToGoldilocks a * 0 + 0 * 0 + 0 * intToGoldilocks b
    rw [Field.mul_zero, Field.zero_mul, Field.zero_add, Field.zero_mul, Field.add_zero]

/-! ### Theorem J1: Exact Integer No-Wrap for Public `MI_JSPACE` Coordinates -/

/-- Exact integer projected coordinate `C_true(t, m) = ∑_{j < d} V_tilde(m, j) * a(t, j)`. -/
def jspaceCoordTrue (d : Nat) (V_tilde : Nat → Nat → Int) (a : Nat → Nat → Int)
    (t m : Nat) : Int :=
  sumInt (fun j => V_tilde m j * a t j) d

/-- Product magnitude lemma: if `|x| ≤ X` and `|y| ≤ Y`, then `|x * y| ≤ X * Y`. -/
theorem int_mul_abs_le {x y : Int} {X Y : Nat}
    (hx : -(X : Int) ≤ x ∧ x ≤ (X : Int))
    (hy : -(Y : Int) ≤ y ∧ y ≤ (Y : Int)) :
    -((X * Y : Nat) : Int) ≤ x * y ∧ x * y ≤ ((X * Y : Nat) : Int) := by
  have hX : (0 : Int) ≤ (X : Int) := Int.natCast_nonneg X
  have hY : (0 : Int) ≤ (Y : Int) := Int.natCast_nonneg Y
  have hprod : ((X * Y : Nat) : Int) = (X : Int) * (Y : Int) := Int.natCast_mul X Y
  rw [hprod]
  rcases Int.le_total 0 x with hx_ge | hx_le
  · constructor
    · have h1 : x * (-(Y : Int)) ≤ x * y := Int.mul_le_mul_of_nonneg_left hy.1 hx_ge
      have h2 : (X : Int) * (-(Y : Int)) ≤ x * (-(Y : Int)) := by
        rw [Int.mul_neg, Int.mul_neg]
        have := Int.mul_le_mul_of_nonneg_right hx.2 hY
        omega
      rw [Int.mul_neg] at h2
      omega
    · have h1 : x * y ≤ x * (Y : Int) := Int.mul_le_mul_of_nonneg_left hy.2 hx_ge
      have h2 : x * (Y : Int) ≤ (X : Int) * (Y : Int) := Int.mul_le_mul_of_nonneg_right hx.2 hY
      omega
  · have hx_neg_ge : 0 ≤ -x := by omega
    have hx_neg_le : -x ≤ (X : Int) := by omega
    have hy_neg_le : -y ≤ (Y : Int) := by omega
    have hy_neg_ge : -(Y : Int) ≤ -y := by omega
    have heq : x * y = (-x) * (-y) := by rw [Int.neg_mul_neg]
    rw [heq]
    constructor
    · have h1 : (-x) * (-(Y : Int)) ≤ (-x) * (-y) := Int.mul_le_mul_of_nonneg_left hy_neg_ge hx_neg_ge
      have h2 : (X : Int) * (-(Y : Int)) ≤ (-x) * (-(Y : Int)) := by
        rw [Int.mul_neg, Int.mul_neg]
        have := Int.mul_le_mul_of_nonneg_right hx_neg_le hY
        omega
      rw [Int.mul_neg] at h2
      omega
    · have h1 : (-x) * (-y) ≤ (-x) * (Y : Int) := Int.mul_le_mul_of_nonneg_left hy_neg_le hx_neg_ge
      have h2 : (-x) * (Y : Int) ≤ (X : Int) * (Y : Int) := Int.mul_le_mul_of_nonneg_right hx_neg_le hY
      omega

/-- **Theorem J1a (`jspace_coord_true_abs_le`)**:
    Given `|a(t, j)| ≤ 2047` and `|V_tilde(m, j)| ≤ S_v` for all `j < d`,
    the true integer coordinate satisfies `|C_true(t, m)| ≤ B_max = d * S_v * 2047`. -/
theorem jspace_coord_true_abs_le {d S_v t m : Nat}
    {V_tilde a : Nat → Nat → Int}
    (ha : ∀ j, j < d → -(MI_MAX_ABS_A : Int) ≤ a t j ∧ a t j ≤ (MI_MAX_ABS_A : Int))
    (hV : ∀ j, j < d → -(S_v : Int) ≤ V_tilde m j ∧ V_tilde m j ≤ (S_v : Int)) :
    -(jspaceBMax d S_v : Int) ≤ jspaceCoordTrue d V_tilde a t m ∧
    jspaceCoordTrue d V_tilde a t m ≤ (jspaceBMax d S_v : Int) := by
  have hterm : ∀ j, j < d →
      -((S_v * MI_MAX_ABS_A : Nat) : Int) ≤ V_tilde m j * a t j ∧
      V_tilde m j * a t j ≤ ((S_v * MI_MAX_ABS_A : Nat) : Int) :=
    fun j hj => int_mul_abs_le (hV j hj) (ha j hj)
  have hprod : (d : Int) * ((S_v * MI_MAX_ABS_A : Nat) : Int) = (jspaceBMax d S_v : Int) := by
    unfold jspaceBMax
    rw [← Int.natCast_mul, Nat.mul_assoc]
  constructor
  · unfold jspaceCoordTrue
    have h1 := sumInt_le (fun j hj => (hterm j hj).1)
    rw [sumInt_const, Int.mul_neg, hprod] at h1
    exact h1
  · unfold jspaceCoordTrue
    have h1 := sumInt_le (fun j hj => (hterm j hj).2)
    rw [sumInt_const, hprod] at h1
    exact h1

/-- **Theorem J1b (`jspace_nowrap_iff`)**:
    For any `B_max` with `2 * B_max < GOLDILOCKS_P` and any two integers `C_pub, C_true`
    bounded in `[-B_max, B_max]`, equality modulo Goldilocks `p` is EXACTLY equivalent
    to equality over `Int` (zero wraparound, no bit-decomposition needed). -/
theorem jspace_nowrap_iff {B_max : Nat} {C_pub C_true : Int}
    (hnowrap : 2 * B_max < GOLDILOCKS_P)
    (hpub : -(B_max : Int) ≤ C_pub ∧ C_pub ≤ (B_max : Int))
    (htrue : -(B_max : Int) ≤ C_true ∧ C_true ≤ (B_max : Int)) :
    intToGoldilocks C_pub = intToGoldilocks C_true ↔ C_pub = C_true := by
  rw [intToGoldilocks_eq_iff]
  constructor
  · intro hmod
    have hlo : -(GOLDILOCKS_P : Int) < C_pub - C_true := by omega
    have hhi : C_pub - C_true < (GOLDILOCKS_P : Int) := by omega
    exact modP_eq_of_abs_lt hmod hlo hhi
  · intro heq
    rw [heq]
    exact modP_refl _

/-- **Theorem J1b over `GoldilocksE` (`jspace_nowrap_iff_E`)**:
    Same exact integer equivalence for the embedding `intToE : Int → GoldilocksE`. -/
theorem jspace_nowrap_iff_E {B_max : Nat} {C_pub C_true : Int}
    (hnowrap : 2 * B_max < GOLDILOCKS_P)
    (hpub : -(B_max : Int) ≤ C_pub ∧ C_pub ≤ (B_max : Int))
    (htrue : -(B_max : Int) ≤ C_true ∧ C_true ≤ (B_max : Int)) :
    intToE C_pub = intToE C_true ↔ C_pub = C_true := by
  rw [intToE_eq_iff, ← intToGoldilocks_eq_iff]
  exact jspace_nowrap_iff hnowrap hpub htrue

/-- **Theorem J1c (`jspace_exact_int_from_activations`)**:
    End-to-end Theorem J1 directly from bounded activations `|a(t, j)| ≤ 2047`, bounded basis
    `|V_tilde(m, j)| ≤ S_v`, no-wrap condition `2 * d * S_v * 2047 < p`, and public range check
    `|C_pub(t, m)| ≤ d * S_v * 2047`. -/
theorem jspace_exact_int_from_activations {d S_v t m : Nat}
    {V_tilde a C_pub : Nat → Nat → Int}
    (hnowrap : 2 * jspaceBMax d S_v < GOLDILOCKS_P)
    (ha : ∀ j, j < d → -(MI_MAX_ABS_A : Int) ≤ a t j ∧ a t j ≤ (MI_MAX_ABS_A : Int))
    (hV : ∀ j, j < d → -(S_v : Int) ≤ V_tilde m j ∧ V_tilde m j ≤ (S_v : Int))
    (hpub : -(jspaceBMax d S_v : Int) ≤ C_pub t m ∧ C_pub t m ≤ (jspaceBMax d S_v : Int)) :
    intToGoldilocks (C_pub t m) = intToGoldilocks (jspaceCoordTrue d V_tilde a t m) ↔
      C_pub t m = jspaceCoordTrue d V_tilde a t m :=
  jspace_nowrap_iff hnowrap hpub (jspace_coord_true_abs_le ha hV)

theorem jspace_exact_int_from_activations_E {d S_v t m : Nat}
    {V_tilde a C_pub : Nat → Nat → Int}
    (hnowrap : 2 * jspaceBMax d S_v < GOLDILOCKS_P)
    (ha : ∀ j, j < d → -(MI_MAX_ABS_A : Int) ≤ a t j ∧ a t j ≤ (MI_MAX_ABS_A : Int))
    (hV : ∀ j, j < d → -(S_v : Int) ≤ V_tilde m j ∧ V_tilde m j ≤ (S_v : Int))
    (hpub : -(jspaceBMax d S_v : Int) ≤ C_pub t m ∧ C_pub t m ≤ (jspaceBMax d S_v : Int)) :
    intToE (C_pub t m) = intToE (jspaceCoordTrue d V_tilde a t m) ↔
      C_pub t m = jspaceCoordTrue d V_tilde a t m :=
  jspace_nowrap_iff_E hnowrap hpub (jspace_coord_true_abs_le ha hV)

/-! ### Generic Field Summation, `mle` Linearity, and `batchSumPow` Algebra -/

/-- Sum `f 0 + f 1 + ... + f (n - 1)` over any `Field F`. -/
def sumField {F : Type} [Field F] (f : Nat → F) : Nat → F
  | 0 => 0
  | n + 1 => sumField f n + f n

theorem sumField_zero_fn {F : Type} [Field F] (n : Nat) :
    sumField (fun _ => (0 : F)) n = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [sumField, ih, Field.add_zero]

theorem sumField_add {F : Type} [Field F] (f g : Nat → F) (n : Nat) :
    sumField (fun j => f j + g j) n = sumField f n + sumField g n := by
  induction n with
  | zero => simp only [sumField, Field.add_zero]
  | succ k ih =>
    simp only [sumField, ih]
    let sf := sumField f k
    let sg := sumField g k
    let fk := f k
    let gk := g k
    change (sf + sg) + (fk + gk) = (sf + fk) + (sg + gk)
    calc
      (sf + sg) + (fk + gk)
          = sf + (sg + (fk + gk)) := Field.add_assoc _ _ _
      _   = sf + ((sg + fk) + gk) := by rw [← Field.add_assoc sg fk gk]
      _   = sf + ((fk + sg) + gk) := by rw [Field.add_comm sg fk]
      _   = sf + (fk + (sg + gk)) := by rw [Field.add_assoc fk sg gk]
      _   = (sf + fk) + (sg + gk) := (Field.add_assoc _ _ _).symm

theorem sumField_mul_left {F : Type} [Field F] (c : F) (f : Nat → F) (n : Nat) :
    sumField (fun j => c * f j) n = c * sumField f n := by
  induction n with
  | zero => simp only [sumField, Field.mul_zero]
  | succ k ih => simp only [sumField, ih, Field.left_distrib]

theorem sumField_mul_right {F : Type} [Field F] (f : Nat → F) (c : F) (n : Nat) :
    sumField (fun j => f j * c) n = sumField f n * c := by
  induction n with
  | zero => simp only [sumField, Field.zero_mul]
  | succ k ih => simp only [sumField, ih, Field.right_distrib]

theorem sumField_congr {F : Type} [Field F] {f g : Nat → F} {n : Nat}
    (h : ∀ j, j < n → f j = g j) : sumField f n = sumField g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumField]
    rw [ih (fun j hj => h j (Nat.lt_succ_of_lt hj)), h k (Nat.lt_succ_self k)]

theorem intToE_sumInt (f : Nat → Int) (n : Nat) :
    intToE (sumInt f n) = sumField (fun j => intToE (f j)) n := by
  induction n with
  | zero => exact intToE_zero
  | succ k ih => simp only [sumInt, sumField, intToE_add, ih]

theorem mle_zero_fn {F : Type} [Field F] (n : Nat) (z : Fin n → F) :
    mle n (fun _ => (0 : F)) z = 0 :=
  (mle_zero_iff n (fun _ => (0 : F))).mpr (fun _ => rfl) z

theorem mle_add {F : Type} [Field F] (n : Nat) (f g : (Fin n → Bool) → F) (z : Fin n → F) :
    mle n (fun x => f x + g x) z = mle n f z + mle n g z := by
  induction n with
  | zero => simp [mle_zero]
  | succ k ih =>
    rw [mle_succ, mle_succ, mle_succ, ih, ih]
    let z0 := z ⟨0, Nat.zero_lt_succ k⟩
    let a0 := mle k (fun y => f (vecCons false y)) (vecTail z)
    let b0 := mle k (fun y => g (vecCons false y)) (vecTail z)
    let a1 := mle k (fun y => f (vecCons true y)) (vecTail z)
    let b1 := mle k (fun y => g (vecCons true y)) (vecTail z)
    change (1 - z0) * (a0 + b0) + z0 * (a1 + b1) =
           ((1 - z0) * a0 + z0 * a1) + ((1 - z0) * b0 + z0 * b1)
    rw [Field.left_distrib, Field.left_distrib]
    let u0 := (1 - z0) * a0
    let v0 := (1 - z0) * b0
    let u1 := z0 * a1
    let v1 := z0 * b1
    change (u0 + v0) + (u1 + v1) = (u0 + u1) + (v0 + v1)
    calc
      (u0 + v0) + (u1 + v1)
          = u0 + (v0 + (u1 + v1)) := Field.add_assoc _ _ _
      _   = u0 + ((v0 + u1) + v1) := by rw [← Field.add_assoc v0 u1 v1]
      _   = u0 + ((u1 + v0) + v1) := by rw [Field.add_comm v0 u1]
      _   = u0 + (u1 + (v0 + v1)) := by rw [Field.add_assoc u1 v0 v1]
      _   = (u0 + u1) + (v0 + v1) := (Field.add_assoc _ _ _).symm

theorem mle_const_mul {F : Type} [Field F] (n : Nat) (c : F)
    (f : (Fin n → Bool) → F) (z : Fin n → F) :
    mle n (fun x => c * f x) z = c * mle n f z := by
  induction n with
  | zero => simp [mle_zero]
  | succ k ih =>
    rw [mle_succ, mle_succ, ih, ih, Field.left_distrib]
    congr 1
    · rw [← Field.mul_assoc, Field.mul_comm (1 - z ⟨0, Nat.zero_lt_succ k⟩) c, Field.mul_assoc]
    · rw [← Field.mul_assoc, Field.mul_comm (z ⟨0, Nat.zero_lt_succ k⟩) c, Field.mul_assoc]

theorem sumField_mle {F : Type} [Field F] (lt d : Nat)
    (f : Nat → (Fin lt → Bool) → F) (z : Fin lt → F) :
    sumField (fun j => mle lt (f j) z) d = mle lt (fun x => sumField (fun j => f j x) d) z := by
  induction d with
  | zero => simp only [sumField, mle_zero_fn]
  | succ k ih =>
    simp only [sumField, ih]
    exact (mle_add lt _ _ z).symm

theorem batchSumPow_zero_fn {F : Type} [Field F] (r : Nat) (γ : F) :
    batchSumPow r (fun _ => (0 : F)) γ = 0 := by
  induction r with
  | zero => rfl
  | succ k ih =>
    simp only [batchSumPow, ih, Field.mul_zero, Field.zero_add]

theorem batchSumPow_add {F : Type} [Field F] (r : Nat) (f g : Fin r → F) (γ : F) :
    batchSumPow r (fun m => f m + g m) γ = batchSumPow r f γ + batchSumPow r g γ := by
  induction r with
  | zero => simp only [batchSumPow, Field.add_zero]
  | succ k ih =>
    simp only [batchSumPow]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
           (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩),
        Field.left_distrib]
    let sf := batchSumPow k (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) γ
    let sg := batchSumPow k (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) γ
    let tf := Field.fpow γ k * f ⟨k, Nat.lt_succ_self k⟩
    let tg := Field.fpow γ k * g ⟨k, Nat.lt_succ_self k⟩
    change (sf + sg) + (tf + tg) = (sf + tf) + (sg + tg)
    calc
      (sf + sg) + (tf + tg)
          = sf + (sg + (tf + tg)) := Field.add_assoc _ _ _
      _   = sf + ((sg + tf) + tg) := by rw [← Field.add_assoc sg tf tg]
      _   = sf + ((tf + sg) + tg) := by rw [Field.add_comm sg tf]
      _   = sf + (tf + (sg + tg)) := by rw [Field.add_assoc tf sg tg]
      _   = (sf + tf) + (sg + tg) := (Field.add_assoc _ _ _).symm

theorem batchSumPow_sub {F : Type} [Field F] (r : Nat) (f g : Fin r → F) (γ : F) :
    batchSumPow r (fun m => f m - g m) γ = batchSumPow r f γ - batchSumPow r g γ := by
  induction r with
  | zero => simp only [batchSumPow, Field.sub_zero]
  | succ k ih =>
    simp only [batchSumPow]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
           (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩),
        Field.left_distrib_sub]
    let sf := batchSumPow k (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) γ
    let sg := batchSumPow k (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) γ
    let tf := Field.fpow γ k * f ⟨k, Nat.lt_succ_self k⟩
    let tg := Field.fpow γ k * g ⟨k, Nat.lt_succ_self k⟩
    change (sf - sg) + (tf - tg) = (sf + tf) - (sg + tg)
    rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.neg_add]
    calc
      (sf + (-sg)) + (tf + (-tg))
          = sf + ((-sg) + (tf + (-tg))) := Field.add_assoc _ _ _
      _   = sf + (((-sg) + tf) + (-tg)) := by rw [← Field.add_assoc (-sg) tf (-tg)]
      _   = sf + ((tf + (-sg)) + (-tg)) := by rw [Field.add_comm (-sg) tf]
      _   = sf + (tf + ((-sg) + (-tg))) := by rw [Field.add_assoc tf (-sg) (-tg)]
      _   = (sf + tf) + ((-sg) + (-tg)) := (Field.add_assoc _ _ _).symm

theorem batchSumPow_mul_right {F : Type} [Field F] (r : Nat) (f : Fin r → F) (c γ : F) :
    batchSumPow r f γ * c = batchSumPow r (fun m => f m * c) γ := by
  induction r with
  | zero => simp only [batchSumPow, Field.zero_mul]
  | succ k ih =>
    simp only [batchSumPow, Field.right_distrib, ih, Field.mul_assoc]

theorem sumField_batchSumPow {F : Type} [Field F] (d r : Nat) (f : Nat → Fin r → F) (γ : F) :
    sumField (fun j => batchSumPow r (f j) γ) d =
      batchSumPow r (fun m => sumField (fun j => f j m) d) γ := by
  induction d with
  | zero =>
    simp only [sumField]
    exact (batchSumPow_zero_fn r γ).symm
  | succ k ih =>
    simp only [sumField, ih]
    exact (batchSumPow_add r _ _ γ).symm

theorem batchSumPow_mle {F : Type} [Field F] (lt r : Nat)
    (f : Fin r → (Fin lt → Bool) → F) (γ : F) (z : Fin lt → F) :
    batchSumPow r (fun m => mle lt (f m) z) γ =
      mle lt (fun x => batchSumPow r (fun m => f m x) γ) z := by
  induction r with
  | zero =>
    simp only [batchSumPow]
    exact (mle_zero_fn lt z).symm
  | succ k ih =>
    simp only [batchSumPow]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), ← mle_const_mul, ← mle_add]

/-! ### Theorem J2: Batched `γ`-Folded Schwartz–Zippel Soundness -/

/-- Folded projection vector `w_folded(γ, j) = ∑_{m < r} γ^m * V(m, j)`. -/
def jspaceFoldedWeight {F : Type} [Field F] (r : Nat)
    (V : Fin r → Nat → F) (γ : F) (j : Nat) : F :=
  batchSumPow r (fun m => V m j) γ

/-- Folded activation-side LHS evaluated at `(γ, z)`:
    `lhs(γ, z) = ∑_{j < d} w_folded(γ, j) * (∑_{t ∈ {0,1}^lt} eq(z, t) * a(t, j))`. -/
def jspaceLhs {F : Type} [Field F] (lt d r : Nat)
    (V : Fin r → Nat → F) (a : Fin (2 ^ lt) → Nat → F)
    (γ : F) (z : Fin lt → F) : F :=
  sumField (fun j => jspaceFoldedWeight r V γ j * mle lt (fun x => a (boolVecToFin x) j) z) d

/-- Folded public-coordinate RHS evaluated at `(γ, z)`:
    `rhs(γ, z) = ∑_{m < r} γ^m * (∑_{t ∈ {0,1}^lt} eq(z, t) * C_pub(t, m))`. -/
def jspaceRhs {F : Type} [Field F] (lt r : Nat)
    (C_pub : Fin (2 ^ lt) → Fin r → F)
    (γ : F) (z : Fin lt → F) : F :=
  batchSumPow r (fun m => mle lt (fun x => C_pub (boolVecToFin x) m) z) γ

/-- True coordinate in `F`: `C_true(t, m) = ∑_{j < d} V(m, j) * a(t, j)`. -/
def jspaceTrueField {F : Type} [Field F] (d : Nat) {lt r : Nat}
    (V : Fin r → Nat → F) (a : Fin (2 ^ lt) → Nat → F)
    (t : Fin (2 ^ lt)) (m : Fin r) : F :=
  sumField (fun j => V m j * a t j) d

/-- **Algebraic Identity (Form 1 — `γ` outer, `z` inner):**
    `lhs(γ, z) - rhs(γ, z) = ∑_{m < r} γ^m * (∑_{t} eq(z, t) * (C_true(t, m) - C_pub(t, m)))`. -/
theorem jspace_lhs_sub_rhs_eq {F : Type} [Field F] (lt d r : Nat)
    (V : Fin r → Nat → F) (a : Fin (2 ^ lt) → Nat → F)
    (C_pub : Fin (2 ^ lt) → Fin r → F)
    (γ : F) (z : Fin lt → F) :
    jspaceLhs lt d r V a γ z - jspaceRhs lt r C_pub γ z =
      batchSumPow r
        (fun m => mle lt (fun x =>
          jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) z)
        γ := by
  have hlhs :
      jspaceLhs lt d r V a γ z =
        batchSumPow r (fun m => mle lt (fun x => jspaceTrueField d V a (boolVecToFin x) m) z) γ := by
    unfold jspaceLhs jspaceFoldedWeight
    have h1 :
        sumField (fun j => batchSumPow r (fun m => V m j) γ * mle lt (fun x => a (boolVecToFin x) j) z) d =
        sumField (fun j => batchSumPow r (fun m => V m j * mle lt (fun x => a (boolVecToFin x) j) z) γ) d := by
      apply sumField_congr
      intro j _
      exact batchSumPow_mul_right r (fun m => V m j) (mle lt (fun x => a (boolVecToFin x) j) z) γ
    rw [h1, sumField_batchSumPow]
    congr 1
    funext m
    have h2 :
        sumField (fun j => V m j * mle lt (fun x => a (boolVecToFin x) j) z) d =
        sumField (fun j => mle lt (fun x => V m j * a (boolVecToFin x) j) z) d := by
      apply sumField_congr
      intro j _
      exact (mle_const_mul lt (V m j) (fun x => a (boolVecToFin x) j) z).symm
    rw [h2, sumField_mle]
    rfl
  rw [hlhs]
  unfold jspaceRhs
  rw [← batchSumPow_sub]
  congr 1
  funext m
  exact (mle_sub lt _ _ z).symm

/-- **Algebraic Identity (Form 2 — `z` outer, `γ` inner):**
    `lhs(γ, z) - rhs(γ, z) = ∑_{t} eq(z, t) * (∑_{m < r} γ^m * (C_true(t, m) - C_pub(t, m)))`. -/
theorem jspace_lhs_sub_rhs_eq_mle {F : Type} [Field F] (lt d r : Nat)
    (V : Fin r → Nat → F) (a : Fin (2 ^ lt) → Nat → F)
    (C_pub : Fin (2 ^ lt) → Fin r → F)
    (γ : F) (z : Fin lt → F) :
    jspaceLhs lt d r V a γ z - jspaceRhs lt r C_pub γ z =
      mle lt
        (fun x => batchSumPow r (fun m =>
          jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) γ)
        z := by
  rw [jspace_lhs_sub_rhs_eq, batchSumPow_mle]

/-! ### Exact Pair Counting over `E × E^lt` (Reverse-Order & Same-Order) -/

/-- Exact upper bound on `countTuplePred`: never exceeds `|E|^lt`. -/
theorem countTuplePred_le_card {E : Type} [FiniteField E] (lt : Nat)
    (p : (Fin lt → E) → Prop) [DecidablePred p] :
    countTuplePred lt p ≤ (fieldCard E) ^ lt := by
  unfold countTuplePred
  have h := List.length_filter_le (fun v => decide (p v)) (allTuples E lt)
  rwa [allTuples_length E lt] at h

/-- Exact count of pairs `(γ, z) ∈ E × E^lt` satisfying `p γ z`, ordered `γ`-first (reverse order:
    `γ` drawn from `requestH`, then `z` drawn in `G_g`). -/
def countPairPredGammaFirst {E : Type} [FiniteField E] (lt : Nat)
    (p : E → (Fin lt → E) → Prop) [∀ γ, DecidablePred (p γ)] : Nat :=
  ((FiniteField.elems (F := E)).map (fun γ => countTuplePred lt (fun z => p γ z))).sum

/-- Exact count of pairs `(γ, z) ∈ E × E^lt` satisfying `p γ z`, ordered `z`-first (same order:
    `z` fixed first, then `γ`). -/
def countPairPredZFirst {E : Type} [FiniteField E] (lt : Nat)
    (p : E → (Fin lt → E) → Prop) [∀ z, DecidablePred (fun γ => p γ z)] : Nat :=
  ((allTuples E lt).map (fun z => countFieldPred (fun γ => p γ z))).sum

/-- Total number of pairs in `E × E^lt` is `|E| * |E|^lt = |E|^(lt + 1)`. -/
def allChallengePairs (E : Type) [FiniteField E] (lt : Nat) : List (E × (Fin lt → E)) :=
  (FiniteField.elems (F := E)).flatMap (fun γ =>
    (allTuples E lt).map (fun z => (γ, z)))

private theorem sum_map_const_nat {α : Type} (l : List α) (c : Nat) :
    (l.map (fun _ => c)).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons _ t ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]; omega

theorem allChallengePairs_length (E : Type) [FiniteField E] (lt : Nat) :
    (allChallengePairs E lt).length = (fieldCard E) ^ (lt + 1) := by
  unfold allChallengePairs
  rw [List.length_flatMap]
  have hmap :
      (FiniteField.elems (F := E)).map (fun γ => ((allTuples E lt).map (fun z => (γ, z))).length) =
      (FiniteField.elems (F := E)).map (fun _ => (fieldCard E) ^ lt) := by
    apply List.map_congr_left
    intro _ _
    rw [List.length_map, allTuples_length]
  rw [hmap, sum_map_const_nat]
  unfold fieldCard
  rw [Nat.pow_succ, Nat.mul_comm]

private theorem length_filter_flatMap_jspace {α β : Type} (l : List α) (g : α → List β) (p : β → Bool) :
    ((l.flatMap g).filter p).length = (l.map (fun a => ((g a).filter p).length)).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.flatMap_cons, List.filter_append, List.length_append, List.map_cons,
               List.sum_cons, ih]

/-- Exact equivalence: `countPairPredGammaFirst lt p` is the exact count of pairs `(γ, z)`
    in `allChallengePairs E lt` (of total size `|E|^(lt + 1)`) satisfying `p γ z`. -/
theorem countPairPredGammaFirst_eq_allChallengePairs {E : Type} [FiniteField E] (lt : Nat)
    (p : E → (Fin lt → E) → Prop) [d : ∀ γ, DecidablePred (p γ)] :
    @countPairPredGammaFirst E _ lt p d =
      ((allChallengePairs E lt).filter (fun pair => @decide (p pair.1 pair.2) (d pair.1 pair.2))).length := by
  unfold allChallengePairs countPairPredGammaFirst countTuplePred
  rw [length_filter_flatMap_jspace]
  congr 1
  apply List.map_congr_left
  intro γ _
  have hmap : ∀ l : List (Fin lt → E),
      ((l.map (fun z => (γ, z))).filter (fun pair => @decide (p pair.1 pair.2) (d pair.1 pair.2))).length =
      (l.filter (fun z => @decide (p γ z) (d γ z))).length := by
    intro l
    induction l with
    | nil => simp
    | cons z t ih =>
      simp only [List.map_cons, List.filter_cons]
      cases @decide (p γ z) (d γ z)
      · simp only [Bool.false_eq_true, ↓reduceIte, ih]
      · simp only [↓reduceIte, List.length_cons, ih]
  exact (hmap (allTuples E lt)).symm

private theorem sum_map_add_nat {α : Type} (l : List α) (f g : α → Nat) :
    (l.map (fun x => f x + g x)).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem filter_length_eq_sum_indicator {α : Type} (l : List α) (p : α → Bool) :
    (l.filter p).length = (l.map (fun x => if p x then 1 else 0)).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.filter_cons, List.map_cons, List.sum_cons]
    cases hp : p a
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, ih]
    · simp only [↓reduceIte, List.length_cons, ih]; omega

/-- Discrete Fubini theorem on lists: double counting commutes. -/
private theorem list_fubini_filter {α β : Type} (l1 : List α) (l2 : List β) (p : α → β → Bool) :
    (l1.map (fun a => (l2.filter (fun b => p a b)).length)).sum =
    (l2.map (fun b => (l1.filter (fun a => p a b)).length)).sum := by
  induction l1 with
  | nil =>
    simp only [List.map_nil, List.sum_nil, List.filter_nil, List.length_nil]
    have h0 : (l2.map (fun _ => 0)).sum = 0 := by rw [sum_map_const_nat, Nat.mul_zero]
    exact h0.symm
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.filter_cons]
    have hsplit :
        (l2.map (fun b => (if p a b = true then a :: t.filter (fun x => p x b) else t.filter (fun x => p x b)).length)).sum =
        (l2.map (fun b => (if p a b then 1 else 0) + (t.filter (fun x => p x b)).length)).sum := by
      congr 1
      apply List.map_congr_left
      intro b _
      cases p a b
      · simp
      · simp [Nat.add_comm]
    rw [hsplit, sum_map_add_nat, ← filter_length_eq_sum_indicator, ih]

/-- Exact Fubini equivalence: `γ`-first counting equals `z`-first counting identically! -/
theorem countPairPredGammaFirst_eq_ZFirst {E : Type} [FiniteField E] (lt : Nat)
    (p : E → (Fin lt → E) → Prop)
    [d1 : ∀ γ, DecidablePred (p γ)] [d2 : ∀ z, DecidablePred (fun γ => p γ z)] :
    @countPairPredGammaFirst E _ lt p d1 = @countPairPredZFirst E _ lt p d2 := by
  unfold countPairPredGammaFirst countPairPredZFirst countTuplePred countFieldPred
  have hdec : ∀ (γ : E) (z : Fin lt → E),
      @decide (p γ z) (d1 γ z) = @decide (p γ z) (d2 z γ) := by
    intro γ z
    cases d1 γ z <;> cases d2 z γ <;> first | rfl | contradiction
  have h1 :
      ((FiniteField.elems (F := E)).map (fun γ =>
        ((allTuples E lt).filter (fun z => @decide (p γ z) (d1 γ z))).length)).sum =
      ((allTuples E lt).map (fun z =>
        ((FiniteField.elems (F := E)).filter (fun γ => @decide (p γ z) (d1 γ z))).length)).sum :=
    list_fubini_filter FiniteField.elems (allTuples E lt) (fun γ z => @decide (p γ z) (d1 γ z))
  have h2 :
      ((allTuples E lt).map (fun z =>
        ((FiniteField.elems (F := E)).filter (fun γ => @decide (p γ z) (d1 γ z))).length)).sum =
      ((allTuples E lt).map (fun z =>
        ((FiniteField.elems (F := E)).filter (fun γ => @decide (p γ z) (d2 z γ))).length)).sum := by
    congr 1
    apply List.map_congr_left
    intro z _
    congr 2
    funext γ
    exact hdec γ z
  exact h1.trans h2

/-- Piecewise summation bound over a list (public helper for both orderings). -/
private theorem sum_map_le_split_jspace {α : Type} (l : List α) (f : α → Nat)
    (bad : α → Prop) [DecidablePred bad] (M1 M2 : Nat)
    (hbad : ∀ a ∈ l, bad a → f a ≤ M1)
    (hgood : ∀ a ∈ l, ¬ bad a → f a ≤ M2) :
    (l.map f).sum ≤
      (l.filter (fun a => decide (bad a))).length * M1 + l.length * M2 := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, List.filter_cons, List.length_cons]
    have iht := ih (fun x hx => hbad x (List.mem_cons_of_mem _ hx))
                   (fun x hx => hgood x (List.mem_cons_of_mem _ hx))
    by_cases hb : bad a
    · simp only [decide_eq_true hb, ↓reduceIte, List.length_cons]
      have ha : f a ≤ M1 := hbad a (List.mem_cons_self ..) hb
      rw [Nat.succ_mul, Nat.succ_mul]
      omega
    · simp only [decide_eq_false hb, Bool.false_eq_true, ↓reduceIte]
      have ha : f a ≤ M2 := hgood a (List.mem_cons_self ..) hb
      rw [Nat.succ_mul]
      omega

/-- Exact arithmetic identity for all `lt : Nat` (including `lt = 0`):
    `lt * |E|^(lt - 1) * |E| = lt * |E|^lt`. -/
private theorem mul_card_pow_pred (lt c : Nat) :
    lt * c ^ (lt - 1) * c = lt * c ^ lt := by
  cases lt with
  | zero => simp
  | succ k =>
    simp only [Nat.add_sub_cancel]
    rw [Nat.mul_assoc, ← Nat.pow_succ]

/-- Univariate root bound specialized to `batchSumPow r err γ`:
    if `∃ m*, err m* ≠ 0`, then at most `r - 1` values of `γ ∈ E` satisfy `batchSumPow r err γ = 0`. -/
theorem batchSumPow_roots_le {E : Type} [FiniteField E]
    (r : Nat) (err : Fin r → E) (hbad : ∃ m : Fin r, err m ≠ 0) :
    countFieldPred (fun γ : E => batchSumPow r err γ = 0) ≤ r - 1 := by
  rcases hbad with ⟨m, hm⟩
  let p := finToList r err
  have hlen : p.length = r := finToList_length r err
  have hnz : isNonzeroPoly p := ⟨err m, mem_finToList err m, hm⟩
  have hdeg := univariate_roots_le_deg r p hlen hnz
  have himp : ∀ γ : E, batchSumPow r err γ = 0 → evalPoly p γ = 0 := by
    intro γ h0
    rw [evalPoly_finToList_eq_batchSumPow]
    exact h0
  exact Nat.le_trans (countFieldPred_mono himp) hdeg

/-- **Theorem J2 (Reverse-Order Two-Stage Interactive Bound — `γ` from `requestH`, then `z` in `G_g`)**:
    Suppose `C_pub(t*, m*) ≠ C_true(t*, m*)` in `E`. Then:
    1. **Stage 1 (`γ` draw):** at most `r - 1` values of `γ ∈ E` annihilate the folded discrepancy at `t*`.
    2. **Stage 2 (`z` draw):** for EVERY good `γ ∈ E` that does not annihilate the discrepancy at `t*`,
       at most `lt * |E|^(lt - 1)` challenge points `z ∈ E^lt` satisfy `lhs(γ, z) = rhs(γ, z)`. -/
theorem jspace_soundness_two_stage_reverse {E : Type} [FiniteField E]
    (lt d r : Nat)
    (V : Fin r → Nat → E) (a : Fin (2 ^ lt) → Nat → E)
    (C_pub : Fin (2 ^ lt) → Fin r → E)
    (tStar : Fin (2 ^ lt)) (mStar : Fin r)
    (hforge : C_pub tStar mStar ≠ jspaceTrueField d V a tStar mStar) :
    let foldedErr : E → E := fun γ =>
      batchSumPow r (fun m => jspaceTrueField d V a tStar m - C_pub tStar m) γ
    countFieldPred (fun γ : E => foldedErr γ = 0) ≤ r - 1 ∧
    ∀ γ : E, foldedErr γ ≠ 0 →
      countTuplePred lt (fun z : Fin lt → E =>
        jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ≤
      lt * (fieldCard E) ^ (lt - 1) := by
  dsimp only
  constructor
  · apply batchSumPow_roots_le r (fun m => jspaceTrueField d V a tStar m - C_pub tStar m)
    refine ⟨mStar, ?_⟩
    intro h0
    exact hforge (Field.sub_eq_zero.mp h0).symm
  · intro γ hγ_good
    have hnz : ∃ x : Fin lt → Bool,
        batchSumPow r (fun m => jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) γ ≠ 0 := by
      refine ⟨finToBoolVec tStar, ?_⟩
      simpa only [boolVecToFin_finToBoolVec] using hγ_good
    have hsz := multilinear_schwartz_zippel lt
      (fun x => batchSumPow r (fun m => jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) γ)
      hnz
    have hcongr :
        countTuplePred lt (fun z : Fin lt → E =>
          jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) =
        countTuplePred lt (fun z : Fin lt → E =>
          mle lt (fun x => batchSumPow r (fun m =>
            jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) γ) z = 0) := by
      unfold countTuplePred
      congr 2
      funext z
      have heq :
          (jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ↔
          (mle lt (fun x => batchSumPow r (fun m =>
            jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) γ) z = 0) := by
        rw [← jspace_lhs_sub_rhs_eq_mle]
        exact Field.sub_eq_zero.symm
      by_cases h : jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z
      · rw [decide_eq_true h, decide_eq_true (heq.mp h)]
      · rw [decide_eq_false h, decide_eq_false (fun h' => h (heq.mpr h'))]
    rw [hcongr]
    exact hsz

/-- **Theorem J2a (`jspace_soundness_reverse_order`)**:
    Reverse-order (`γ` drawn first from `requestH`, then `z` drawn in `G_g`) exact pair-counting
    soundness bound over ANY `FiniteField E`:
    if `∃ (t*, m*), C_pub t* m* ≠ C_true t* m*`, then the number of cheating pairs `(γ, z) ∈ E × E^lt`
    where `lhs(γ, z) = rhs(γ, z)` is at most
      `(r - 1) * |E|^lt + |E| * (lt * |E|^(lt - 1)) = (lt + r - 1) * |E|^lt`
    out of `|E|^(lt + 1)` total pairs (exact cheating fraction `≤ (lt + r - 1) / |E|`). -/
theorem jspace_soundness_reverse_order {E : Type} [FiniteField E]
    (lt d r : Nat)
    (V : Fin r → Nat → E) (a : Fin (2 ^ lt) → Nat → E)
    (C_pub : Fin (2 ^ lt) → Fin r → E)
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin r),
      C_pub tStar mStar ≠ jspaceTrueField d V a tStar mStar) :
    countPairPredGammaFirst lt (fun γ z =>
      jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ≤
      (lt + r - 1) * (fieldCard E) ^ lt := by
  rcases hforge with ⟨tStar, mStar, hne⟩
  have hr_pos : 1 ≤ r := Nat.pos_of_ne_zero (by intro hr0; subst hr0; exact Fin.elim0 mStar)
  have ⟨hstage1, hstage2⟩ :=
    jspace_soundness_two_stage_reverse lt d r V a C_pub tStar mStar hne
  let foldedErr : E → E := fun γ =>
    batchSumPow r (fun m => jspaceTrueField d V a tStar m - C_pub tStar m) γ
  have hsplit := sum_map_le_split_jspace (FiniteField.elems (F := E))
    (fun γ => countTuplePred lt (fun z => jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z))
    (fun γ => foldedErr γ = 0)
    ((fieldCard E) ^ lt) (lt * (fieldCard E) ^ (lt - 1))
    (fun γ _ _ => countTuplePred_le_card lt _)
    (fun γ _ hgood => hstage2 γ hgood)
  change countPairPredGammaFirst lt (fun γ z =>
      jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ≤
    countFieldPred (fun γ => foldedErr γ = 0) * (fieldCard E) ^ lt +
    fieldCard E * (lt * (fieldCard E) ^ (lt - 1)) at hsplit
  have ht1 : countFieldPred (fun γ => foldedErr γ = 0) * (fieldCard E) ^ lt ≤
      (r - 1) * (fieldCard E) ^ lt :=
    Nat.mul_le_mul_right _ hstage1
  have ht2 : fieldCard E * (lt * (fieldCard E) ^ (lt - 1)) = lt * (fieldCard E) ^ lt := by
    rw [Nat.mul_comm (fieldCard E), mul_card_pow_pred]
  have hcomb : (r - 1) * (fieldCard E) ^ lt + lt * (fieldCard E) ^ lt =
      (lt + r - 1) * (fieldCard E) ^ lt := by
    rw [← Nat.add_mul]
    congr 1
    omega
  omega

/-- **Theorem J2b (`jspace_soundness_same_order`)**:
    Same-order (`z` fixed first in `E^lt`, then `γ` drawn in `E`) independent proof of the
    EXACT same pair-counting soundness bound `(lt + r - 1) * |E|^lt` out of `|E|^(lt + 1)`. -/
theorem jspace_soundness_same_order {E : Type} [FiniteField E]
    (lt d r : Nat)
    (V : Fin r → Nat → E) (a : Fin (2 ^ lt) → Nat → E)
    (C_pub : Fin (2 ^ lt) → Fin r → E)
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin r),
      C_pub tStar mStar ≠ jspaceTrueField d V a tStar mStar) :
    countPairPredZFirst lt (fun γ z =>
      jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ≤
      (lt + r - 1) * (fieldCard E) ^ lt := by
  rcases hforge with ⟨tStar, mStar, hne⟩
  have hr_pos : 1 ≤ r := Nat.pos_of_ne_zero (by intro hr0; subst hr0; exact Fin.elim0 mStar)
  let deltaM : (Fin lt → Bool) → E :=
    fun x => jspaceTrueField d V a (boolVecToFin x) mStar - C_pub (boolVecToFin x) mStar
  have hdelta_nz : ∃ x : Fin lt → Bool, deltaM x ≠ 0 := by
    refine ⟨finToBoolVec tStar, ?_⟩
    dsimp only [deltaM]
    rw [boolVecToFin_finToBoolVec]
    intro h0
    exact hne (Field.sub_eq_zero.mp h0).symm
  have hbad_z : countTuplePred lt (fun z : Fin lt → E => mle lt deltaM z = 0) ≤
      lt * (fieldCard E) ^ (lt - 1) :=
    multilinear_schwartz_zippel lt deltaM hdelta_nz
  have hsplit := sum_map_le_split_jspace (allTuples E lt)
    (fun z => countFieldPred (fun γ => jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z))
    (fun z => mle lt deltaM z = 0)
    (fieldCard E) (r - 1)
    (fun z _ _ => countFieldPred_le_card _)
    (fun z _ hgood => by
      have hroots := batchSumPow_roots_le r
        (fun m => mle lt (fun x =>
          jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) z)
        ⟨mStar, hgood⟩
      have himp : ∀ γ : E,
          jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z →
          batchSumPow r (fun m => mle lt (fun x =>
            jspaceTrueField d V a (boolVecToFin x) m - C_pub (boolVecToFin x) m) z) γ = 0 := by
        intro γ heq
        rw [← jspace_lhs_sub_rhs_eq]
        exact Field.sub_eq_zero.mpr heq
      exact Nat.le_trans (countFieldPred_mono himp) hroots)
  change countPairPredZFirst lt (fun γ z =>
      jspaceLhs lt d r V a γ z = jspaceRhs lt r C_pub γ z) ≤
    countTuplePred lt (fun z => mle lt deltaM z = 0) * fieldCard E +
    (allTuples E lt).length * (r - 1) at hsplit
  rw [allTuples_length E lt] at hsplit
  have ht1 : countTuplePred lt (fun z => mle lt deltaM z = 0) * fieldCard E ≤
      lt * (fieldCard E) ^ lt := by
    have hmul := Nat.mul_le_mul_right (fieldCard E) hbad_z
    rwa [mul_card_pow_pred] at hmul
  have ht2 : (fieldCard E) ^ lt * (r - 1) = (r - 1) * (fieldCard E) ^ lt := Nat.mul_comm _ _
  have hcomb : lt * (fieldCard E) ^ lt + (r - 1) * (fieldCard E) ^ lt =
      (lt + r - 1) * (fieldCard E) ^ lt := by
    rw [← Nat.add_mul]
    congr 1
    omega
  omega

/-! ### Integer-Input Wrappers & End-to-End Theorem J1 + J2 over `GoldilocksE` -/

/-- Integer-input `MI_JSPACE` LHS embedded in `GoldilocksE`. -/
def jspaceLhsInt (lt d r : Nat)
    (V_tilde : Nat → Nat → Int) (a : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  jspaceLhs lt d r
    (fun m j => intToE (V_tilde m.val j))
    (fun t j => intToE (a t.val j))
    γ z

/-- Integer-input `MI_JSPACE` RHS embedded in `GoldilocksE`. -/
def jspaceRhsInt (lt r : Nat)
    (C_pub : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  jspaceRhs lt r (fun t m => intToE (C_pub t.val m.val)) γ z

/-- Bridge lemma: `jspaceTrueField` over `GoldilocksE` equals `intToE (jspaceCoordTrue ...)`. -/
theorem jspaceTrueField_intToE (lt d r : Nat)
    (V_tilde a : Nat → Nat → Int) (t : Fin (2 ^ lt)) (m : Fin r) :
    jspaceTrueField d
      (fun m' j => intToE (V_tilde m'.val j))
      (fun t' j => intToE (a t'.val j))
      t m =
    intToE (jspaceCoordTrue d V_tilde a t.val m.val) := by
  unfold jspaceTrueField jspaceCoordTrue
  rw [intToE_sumInt]
  apply sumField_congr
  intro j _
  exact (intToE_mul _ _).symm

/-- **Integer Algebraic Identity over `GoldilocksE`**:
    `lhs(γ, z) - rhs(γ, z) = ∑_{m < r} γ^m * (∑_{t < 2^lt} eq(z, t) * intToE (C_true(t, m) - C_pub(t, m)))`. -/
theorem jspace_lhs_sub_rhs_int_eq (lt d r : Nat)
    (V_tilde a C_pub : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) :
    jspaceLhsInt lt d r V_tilde a γ z - jspaceRhsInt lt r C_pub γ z =
      batchSumPow r
        (fun m => mle lt (fun x =>
          intToE (jspaceCoordTrue d V_tilde a (boolVecToFin x).val m.val -
                  C_pub (boolVecToFin x).val m.val)) z)
        γ := by
  unfold jspaceLhsInt jspaceRhsInt
  rw [jspace_lhs_sub_rhs_eq]
  congr 1
  funext m
  congr 1
  funext x
  rw [jspaceTrueField_intToE, intToE_sub]

/-- **End-to-End `MI_JSPACE` Soundness Theorem over FlashProve's `GoldilocksE` (`|E| = p^3`)**:
    Combines Theorem J1 (exact integer no-wrap) and Theorem J2 (both reverse-order and same-order
    batched Schwartz–Zippel bounds):
    If `|a(t, j)| ≤ 2047`, `|V_tilde(m, j)| ≤ S_v`, `2 * d * S_v * 2047 < p`,
    public coordinates pass range check `|C_pub(t, m)| ≤ d * S_v * 2047`,
    and there exists ANY forged integer coordinate `C_pub(t*, m*) ≠ C_true(t*, m*)`,
    then BOTH the reverse-order (`γ` first from `requestH`, then `z` in `G_g`) AND same-order
    cheating counts over `GoldilocksE × GoldilocksE^lt` are at most
      `(lt + r - 1) * (GOLDILOCKS_P ^ 3) ^ lt`
    out of `(GOLDILOCKS_P ^ 3) ^ (lt + 1)` total challenge pairs (exact error `≤ (lt + r - 1) / p^3`). -/
theorem jspace_end_to_end_soundness_GoldilocksE
    (lt d r S_v : Nat)
    (V_tilde a C_pub : Nat → Nat → Int)
    (hnowrap : 2 * jspaceBMax d S_v < GOLDILOCKS_P)
    (ha : ∀ t : Fin (2 ^ lt), ∀ j, j < d →
      -(MI_MAX_ABS_A : Int) ≤ a t.val j ∧ a t.val j ≤ (MI_MAX_ABS_A : Int))
    (hV : ∀ m : Fin r, ∀ j, j < d →
      -(S_v : Int) ≤ V_tilde m.val j ∧ V_tilde m.val j ≤ (S_v : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin r),
      -(jspaceBMax d S_v : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (jspaceBMax d S_v : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin r),
      C_pub tStar.val mStar.val ≠ jspaceCoordTrue d V_tilde a tStar.val mStar.val) :
    countPairPredGammaFirst lt (fun γ z =>
      jspaceLhsInt lt d r V_tilde a γ z = jspaceRhsInt lt r C_pub γ z) ≤
      (lt + r - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      jspaceLhsInt lt d r V_tilde a γ z = jspaceRhsInt lt r C_pub γ z) ≤
      (lt + r - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  rcases hforge with ⟨tStar, mStar, hne_int⟩
  have hne_E :
      intToE (C_pub tStar.val mStar.val) ≠
      jspaceTrueField d
        (fun m j => intToE (V_tilde m.val j))
        (fun t j => intToE (a t.val j))
        tStar mStar := by
    rw [jspaceTrueField_intToE]
    intro heq
    have hint := (jspace_exact_int_from_activations_E hnowrap
      (ha tStar) (hV mStar) (hpub tStar mStar)).mp heq
    exact hne_int hint
  have hrev := jspace_soundness_reverse_order (E := GoldilocksE) lt d r
    (fun m j => intToE (V_tilde m.val j))
    (fun t j => intToE (a t.val j))
    (fun t m => intToE (C_pub t.val m.val))
    ⟨tStar, mStar, hne_E⟩
  have hsame := jspace_soundness_same_order (E := GoldilocksE) lt d r
    (fun m j => intToE (V_tilde m.val j))
    (fun t j => intToE (a t.val j))
    (fun t m => intToE (C_pub t.val m.val))
    ⟨tStar, mStar, hne_E⟩
  rw [GoldilocksE.fieldCard_GoldilocksE] at hrev hsame
  exact ⟨hrev, hsame⟩

/-! ### Theorem J3: Honest Completeness, Multi-Slot Independence & Concrete Llama-3-8B Bounds -/

/-- **Theorem J3a (Field-Level Honest Completeness)**:
    Whenever `C_pub = C_true` over any `Field F`, `lhs(γ, z) = rhs(γ, z)` for ALL `(γ, z)`. -/
theorem jspace_honest_completeness_field {F : Type} [Field F]
    (lt d r : Nat)
    (V : Fin r → Nat → F) (a : Fin (2 ^ lt) → Nat → F)
    (γ : F) (z : Fin lt → F) :
    jspaceLhs lt d r V a γ z = jspaceRhs lt r (jspaceTrueField d V a) γ z := by
  apply Field.sub_eq_zero.mp
  rw [jspace_lhs_sub_rhs_eq]
  have hfn :
      (fun m : Fin r => mle lt (fun x =>
        jspaceTrueField d V a (boolVecToFin x) m - jspaceTrueField d V a (boolVecToFin x) m) z) =
      (fun _ => (0 : F)) := by
    funext m
    have hsub : (fun x : Fin lt → Bool =>
        jspaceTrueField d V a (boolVecToFin x) m - jspaceTrueField d V a (boolVecToFin x) m) =
        (fun _ => (0 : F)) := by
      funext x
      exact Field.sub_self _
    rw [hsub, mle_zero_fn]
  rw [hfn, batchSumPow_zero_fn]

/-- **Theorem J3a (Integer Honest Completeness over `GoldilocksE`)**:
    Honest coordinates `C_pub(t, m) = C_true(t, m)` satisfy BOTH:
    1. Exact range bound `|C_pub(t, m)| ≤ B_max = d * S_v * 2047` for every `(t, m)`.
    2. Exact folded linear claim `lhs(γ, z) = rhs(γ, z)` for ALL `(γ, z) ∈ GoldilocksE × GoldilocksE^lt`. -/
theorem jspace_honest_completeness
    (lt d r S_v : Nat)
    (V_tilde a : Nat → Nat → Int)
    (ha : ∀ t : Fin (2 ^ lt), ∀ j, j < d →
      -(MI_MAX_ABS_A : Int) ≤ a t.val j ∧ a t.val j ≤ (MI_MAX_ABS_A : Int))
    (hV : ∀ m : Fin r, ∀ j, j < d →
      -(S_v : Int) ≤ V_tilde m.val j ∧ V_tilde m.val j ≤ (S_v : Int)) :
    let C_honest := jspaceCoordTrue d V_tilde a
    (∀ (t : Fin (2 ^ lt)) (m : Fin r),
      -(jspaceBMax d S_v : Int) ≤ C_honest t.val m.val ∧
      C_honest t.val m.val ≤ (jspaceBMax d S_v : Int)) ∧
    (∀ (γ : GoldilocksE) (z : Fin lt → GoldilocksE),
      jspaceLhsInt lt d r V_tilde a γ z = jspaceRhsInt lt r C_honest γ z) := by
  dsimp only
  constructor
  · intro t m
    exact jspace_coord_true_abs_le (ha t) (hV m)
  · intro γ z
    unfold jspaceLhsInt jspaceRhsInt
    have hrhs_eq :
        jspaceRhs lt r (fun t m => intToE (jspaceCoordTrue d V_tilde a t.val m.val)) γ z =
        jspaceRhs lt r (jspaceTrueField d
          (fun m j => intToE (V_tilde m.val j))
          (fun t j => intToE (a t.val j))) γ z := by
      unfold jspaceRhs
      congr 1
      funext m
      congr 1
      funext x
      exact (jspaceTrueField_intToE lt d r V_tilde a (boolVecToFin x) m).symm
    rw [hrhs_eq]
    exact jspace_honest_completeness_field lt d r _ _ γ z

/-! ### Theorem J3b: Multi-Slot Independence & Composition with `MI_BANK` -/

/-- Specification of one `MI_JSPACE` slot mirroring `MIJSpaceSlot` (`prover/mi/plan_rounds.h`). -/
structure MIJSpaceSlotSpec where
  active : Bool
  layer : Nat
  rank : Nat
  maxAbsV : Nat

/-- Predicate deciding whether an `MI_JSPACE` slot is active in layer group `G_g`
    (group size `Lam`): `slot.active && (slot.layer / Lam == g)`. -/
def jspaceSlotActiveInGroup (Lam g : Nat) (slot : MIJSpaceSlotSpec) : Bool :=
  slot.active && (slot.layer / Lam == g)

/-- Linear-claim residual emitted by one `MI_JSPACE` slot in layer group `G_g`:
    `lhs(γ, z) - rhs(γ, z)` if active in group `g`, and trivial `0` (`W.lin(AF{})`) otherwise. -/
def jspaceGroupSlotResidual {F : Type} [Field F]
    (Lam g lt d : Nat) (slot : MIJSpaceSlotSpec)
    (V : Fin slot.rank → Nat → F)
    (a : Fin (2 ^ lt) → Nat → F)
    (C_pub : Fin (2 ^ lt) → Fin slot.rank → F)
    (γ : F) (z : Fin lt → F) : F :=
  if jspaceSlotActiveInGroup Lam g slot then
    jspaceLhs lt d slot.rank V a γ z - jspaceRhs lt slot.rank C_pub γ z
  else
    0

/-- Inactive or out-of-group `MI_JSPACE` slots emit identically `0` (`0 = 0`). -/
theorem jspace_slot_inactive_trivial {F : Type} [Field F]
    (Lam g lt d : Nat) (slot : MIJSpaceSlotSpec)
    (V : Fin slot.rank → Nat → F)
    (a : Fin (2 ^ lt) → Nat → F)
    (C_pub : Fin (2 ^ lt) → Fin slot.rank → F)
    (γ : F) (z : Fin lt → F)
    (hnot : slot.active = false ∨ slot.layer / Lam ≠ g) :
    jspaceGroupSlotResidual Lam g lt d slot V a C_pub γ z = 0 := by
  unfold jspaceGroupSlotResidual jspaceSlotActiveInGroup
  rcases hnot with hact | hgrp
  · simp [hact]
  · have hbeq : (slot.layer / Lam == g) = false := beq_false_of_ne hgrp
    simp [hbeq]

/-- Every active `MI_JSPACE` slot is checked in EXACTLY ONE layer group `g = slot.layer / Lam`
    and is trivial `0 = 0` in every other group `g' ≠ g`. -/
theorem jspace_slot_unique_group (Lam g : Nat) (slot : MIJSpaceSlotSpec)
    (hact : slot.active = true) :
    jspaceSlotActiveInGroup Lam g slot = true ↔ g = slot.layer / Lam := by
  unfold jspaceSlotActiveInGroup
  simp only [hact, Bool.true_and, beq_iff_eq]
  exact eq_comm

/-- Concatenate `P` `MI_BANK` residuals and `J` `MI_JSPACE` residuals into `Fin (P + J) → F`,
    mirroring `G_g`'s layout where `J` `MI_JSPACE` slots follow `P` `MI_BANK` slots. -/
def concatGroupResiduals {F : Type} (P J : Nat)
    (bankRes : Fin P → F) (jspaceRes : Fin J → F) : Fin (P + J) → F :=
  fun i =>
    if h : i.val < P then
      bankRes ⟨i.val, h⟩
    else
      jspaceRes ⟨i.val - P, by omega⟩

/-- **Theorem J3b (`jspace_multislot_composition`)**:
    `P` `MI_BANK` slots and `J` `MI_JSPACE` slots in `G_g` compose cleanly and independently:
    all `P + J` combined residuals vanish iff EVERY `MI_BANK` slot residual vanishes AND
    EVERY `MI_JSPACE` slot residual vanishes. -/
theorem jspace_multislot_composition {F : Type} [Field F] (P J : Nat)
    (bankRes : Fin P → F) (jspaceRes : Fin J → F) :
    (∀ i : Fin (P + J), concatGroupResiduals P J bankRes jspaceRes i = 0) ↔
    (∀ p : Fin P, bankRes p = 0) ∧ (∀ s : Fin J, jspaceRes s = 0) := by
  constructor
  · intro hall
    constructor
    · intro p
      have hp := hall ⟨p.val, Nat.lt_add_right J p.isLt⟩
      unfold concatGroupResiduals at hp
      simpa only [p.isLt, ↓reduceDIte] using hp
    · intro s
      have hs := hall ⟨P + s.val, Nat.add_lt_add_left s.isLt P⟩
      unfold concatGroupResiduals at hs
      have hnot : ¬ (P + s.val < P) := by omega
      have hsub : P + s.val - P = s.val := Nat.add_sub_cancel_left P s.val
      simp only [hnot, ↓reduceDIte] at hs
      have hfin : (⟨P + s.val - P, by omega⟩ : Fin J) = s := Fin.ext hsub
      rwa [hfin] at hs
  · intro ⟨hbank, hjspace⟩ i
    unfold concatGroupResiduals
    split
    · exact hbank _
    · exact hjspace _

/-- **Combined `MI_BANK` + `MI_JSPACE` Power-Batching Soundness**:
    If `P` `MI_BANK` slots and `J` `MI_JSPACE` slots are batched with powers `1, θ, ..., θ^(P+J-1)`
    over any `FiniteField E`, then ANY nonzero residual in EITHER an `MI_BANK` slot OR an
    `MI_JSPACE` slot vanishes for at most `(P + J) - 1` values of `θ ∈ E`. -/
theorem jspace_combined_batch_soundness {E : Type} [FiniteField E] (P J : Nat)
    (bankRes : Fin P → E) (jspaceRes : Fin J → E)
    (hbad : (∃ p : Fin P, bankRes p ≠ 0) ∨ (∃ s : Fin J, jspaceRes s ≠ 0)) :
    countFieldPred (fun θ : E =>
      batchSumPow (P + J) (concatGroupResiduals P J bankRes jspaceRes) θ = 0) ≤
    (P + J) - 1 := by
  apply batchSumPow_roots_le (P + J) (concatGroupResiduals P J bankRes jspaceRes)
  rcases hbad with ⟨p, hp⟩ | ⟨s, hs⟩
  · refine ⟨⟨p.val, Nat.lt_add_right J p.isLt⟩, ?_⟩
    unfold concatGroupResiduals
    simpa only [p.isLt, ↓reduceDIte] using hp
  · refine ⟨⟨P + s.val, Nat.add_lt_add_left s.isLt P⟩, ?_⟩
    unfold concatGroupResiduals
    have hnot : ¬ (P + s.val < P) := by omega
    have hsub : P + s.val - P = s.val := Nat.add_sub_cancel_left P s.val
    simp only [hnot, ↓reduceDIte]
    have hfin : (⟨P + s.val - P, by omega⟩ : Fin J) = s := Fin.ext hsub
    rwa [hfin]

/-- Exact soundness error numerator `(lt + r - 1)` for a single `MI_JSPACE` slot. -/
def jspaceErrorNum (lt r : Nat) : Nat := lt + r - 1

/-- **Concrete Llama-3-8B `MI_JSPACE` Parameter & Non-Vacuity Theorem**:
    Instantiates `d = 4096, T = 256 (lt = 8), S_v = 32767, r = 128` and proves:
    1. `2 ^ 8 = 256`
    2. `B_max = 4096 * 32767 * 2047 = 274,735,304,704 ≤ 2^40`
    3. `2 * B_max < GOLDILOCKS_P` (exact integer no-wrap holds with >22 bits of headroom!)
    4. `jspaceErrorNum 8 128 = 135`
    5. `135 * 2^184 < GOLDILOCKS_P ^ 3` (soundness error `≤ 135 / p^3 < 2^{-184}`!). -/
theorem jspace_llama3_8b_params :
    2 ^ 8 = 256 ∧
    jspaceBMax 4096 32767 = 274735304704 ∧
    jspaceBMax 4096 32767 ≤ MI_JSPACE_MAX_BMAX ∧
    2 * jspaceBMax 4096 32767 < GOLDILOCKS_P ∧
    jspaceErrorNum 8 128 = 135 ∧
    135 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  decide

end StarkLens
