/-!
# Self-Contained Finite Fields, Univariate Root Bound, and Multilinear Schwartz–Zippel

Zero external dependencies (pure Lean 4 core). Provides:
- `Field` and `FiniteField` algebraic typeclasses (with finite complete `Nodup` enumeration `elems`)
- Univariate polynomial evaluation (`evalPoly`) and exact root-count bound (`univariate_roots_le_deg`)
- Multilinear Lagrange basis (`eqVec`), multilinear extension (`mle`), and exact Kronecker/equivalence properties
- Multilinear Schwartz–Zippel root-count theorem (`multilinear_schwartz_zippel`):
  for any nonzero `f : (Fin n → Bool) → F`, at most `n * |F|^(n - 1)` points `z ∈ F^n`
  satisfy `mle n f z = 0` out of `|F|^n` total points.
-/

namespace StarkLens

/-! ### Field & FiniteField Typeclasses -/

class Field (F : Type) extends Zero F, One F, Add F, Neg F, Sub F, Mul F where
  inv : F → F
  decEq : DecidableEq F
  add_assoc : ∀ a b c : F, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : F, a + b = b + a
  zero_add : ∀ a : F, 0 + a = a
  add_left_neg : ∀ a : F, (-a) + a = 0
  sub_eq_add_neg : ∀ a b : F, a - b = a + (-b)
  mul_assoc : ∀ a b c : F, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : F, a * b = b * a
  one_mul : ∀ a : F, 1 * a = a
  left_distrib : ∀ a b c : F, a * (b + c) = a * b + a * c
  zero_ne_one : (0 : F) ≠ 1
  mul_inv_cancel : ∀ a : F, a ≠ 0 → a * inv a = 1

instance [Field F] : DecidableEq F := Field.decEq

class FiniteField (F : Type) extends Field F where
  elems : List F
  elems_nodup : elems.Nodup
  elems_complete : ∀ x : F, x ∈ elems

def fieldCard (F : Type) [FiniteField F] : Nat :=
  (FiniteField.elems (F := F)).length

/-! ### Basic Field Laws -/

namespace Field

variable {F : Type} [Field F]

theorem add_zero (a : F) : a + 0 = a := by
  rw [Field.add_comm, Field.zero_add]

theorem add_right_neg (a : F) : a + (-a) = 0 := by
  rw [Field.add_comm, Field.add_left_neg]

theorem mul_one (a : F) : a * 1 = a := by
  rw [Field.mul_comm, Field.one_mul]

theorem right_distrib (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [Field.mul_comm, Field.left_distrib, Field.mul_comm c a, Field.mul_comm c b]

theorem add_left_cancel {a b c : F} (h : a + b = a + c) : b = c := by
  have h1 : (-a) + (a + b) = (-a) + (a + c) := congrArg ((-a) + ·) h
  rw [← Field.add_assoc, ← Field.add_assoc, Field.add_left_neg, Field.zero_add, Field.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : F} (h : a + c = b + c) : a = b := by
  apply add_left_cancel (a := c)
  rw [Field.add_comm c a, Field.add_comm c b]
  exact h

theorem mul_zero (a : F) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← Field.left_distrib, Field.zero_add, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : F) : 0 * a = 0 := by
  rw [Field.mul_comm]
  exact mul_zero a

theorem sub_self (a : F) : a - a = 0 := by
  rw [Field.sub_eq_add_neg]
  exact add_right_neg a

theorem neg_zero : -(0 : F) = 0 := by
  apply add_left_cancel (a := (0 : F))
  rw [add_right_neg, Field.zero_add]

theorem sub_zero (a : F) : a - 0 = a := by
  rw [Field.sub_eq_add_neg, neg_zero, add_zero]

theorem sub_eq_zero {a b : F} : a - b = 0 ↔ a = b := by
  constructor
  · intro h
    rw [Field.sub_eq_add_neg] at h
    have h1 : (a + (-b)) + b = 0 + b := congrArg (· + b) h
    rw [Field.add_assoc, Field.add_left_neg, add_zero, Field.zero_add] at h1
    exact h1
  · intro h
    rw [h]
    exact sub_self b

theorem neg_mul (a b : F) : (-a) * b = -(a * b) := by
  apply add_right_cancel (c := a * b)
  rw [← right_distrib, Field.add_left_neg, Field.add_left_neg, zero_mul]

theorem mul_neg (a b : F) : a * (-b) = -(a * b) := by
  rw [Field.mul_comm a (-b), Field.mul_comm a b]
  exact neg_mul b a

theorem left_distrib_sub (a b c : F) : a * (b - c) = a * b - a * c := by
  rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.left_distrib, mul_neg]

theorem right_distrib_sub (a b c : F) : (a - b) * c = a * c - b * c := by
  rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, right_distrib, neg_mul]

theorem neg_add (a b : F) : -(a + b) = (-a) + (-b) := by
  apply add_right_cancel (c := a + b)
  rw [Field.add_left_neg]
  have h1 : ((-a) + (-b)) + (a + b) = ((-a) + a) + ((-b) + b) := by
    rw [Field.add_assoc (-a), ← Field.add_assoc (-b) a b,
        Field.add_comm (-b) a, Field.add_assoc a (-b) b,
        ← Field.add_assoc (-a) a]
  rw [h1, Field.add_left_neg, Field.add_left_neg, Field.zero_add]

theorem add_sub_cancel (a b : F) : (a + b) - b = a := by
  rw [Field.sub_eq_add_neg, Field.add_assoc, add_right_neg, add_zero]

theorem sub_add_cancel (a b : F) : (a - b) + b = a := by
  rw [Field.sub_eq_add_neg, Field.add_assoc, Field.add_left_neg, add_zero]

/-- Integral domain property of any `Field`: `a * b = 0 → a = 0 ∨ b = 0`. -/
theorem mul_eq_zero {a b : F} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  by_cases ha : a = 0
  · exact Or.inl ha
  · right
    have h1 : Field.inv a * (a * b) = Field.inv a * 0 := congrArg (Field.inv a * ·) h
    rw [← Field.mul_assoc, Field.mul_comm (Field.inv a) a, Field.mul_inv_cancel a ha,
        Field.one_mul, mul_zero] at h1
    exact h1

/-- Booleanity characterization over ANY field `F`: `x * (x - 1) = 0 ↔ x = 0 ∨ x = 1`. -/
theorem bool_eq_zero_iff (x : F) : x * (x - 1) = 0 ↔ x = 0 ∨ x = 1 := by
  constructor
  · intro h
    rcases mul_eq_zero h with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (sub_eq_zero.mp h1)
  · intro h
    rcases h with rfl | rfl
    · exact zero_mul _
    · rw [sub_self, mul_zero]

/-- Field exponentiation `a^n`. -/
def fpow (a : F) : Nat → F
  | 0 => 1
  | n + 1 => fpow a n * a

theorem fpow_zero (a : F) : fpow a 0 = 1 := rfl
theorem fpow_succ (a : F) (n : Nat) : fpow a (n + 1) = fpow a n * a := rfl

end Field

/-! ### Finite-Field Cardinality & List Counting Helpers -/

theorem fieldCard_ge_two (F : Type) [FiniteField F] : 2 ≤ fieldCard F := by
  unfold fieldCard
  have h0 : (0 : F) ∈ FiniteField.elems := FiniteField.elems_complete 0
  have h1 : (1 : F) ∈ FiniteField.elems := FiniteField.elems_complete 1
  have hne : (0 : F) ≠ (1 : F) := Field.zero_ne_one
  cases he : (FiniteField.elems (F := F)) with
  | nil => rw [he] at h0; cases h0
  | cons a rest =>
    cases rest with
    | nil =>
      rw [he] at h0 h1
      simp only [List.mem_singleton] at h0 h1
      exact absurd (h0.trans h1.symm) hne
    | cons b tail =>
      simp

theorem fieldCard_pos (F : Type) [FiniteField F] : 0 < fieldCard F :=
  Nat.lt_of_lt_of_le (by decide) (fieldCard_ge_two F)

/-- Exact root count of a decidable predicate on a finite field `F`. -/
def countFieldPred {F : Type} [FiniteField F] (p : F → Prop) [DecidablePred p] : Nat :=
  ((FiniteField.elems (F := F)).filter (fun x => decide (p x))).length

theorem countFieldPred_congr_dec {F : Type} [FiniteField F] (p : F → Prop)
    (d1 d2 : DecidablePred p) :
    @countFieldPred F _ p d1 = @countFieldPred F _ p d2 := by
  unfold countFieldPred
  congr 2
  funext x
  cases d1 x <;> cases d2 x <;> first | rfl | contradiction

theorem countFieldPred_le_card {F : Type} [FiniteField F] (p : F → Prop) [DecidablePred p] :
    countFieldPred p ≤ fieldCard F :=
  List.length_filter_le _ _

theorem countFieldPred_mono {F : Type} [FiniteField F] {p q : F → Prop}
    [DecidablePred p] [DecidablePred q]
    (himp : ∀ x : F, p x → q x) :
    countFieldPred p ≤ countFieldPred q := by
  unfold countFieldPred
  suffices ∀ l : List F,
      (l.filter (fun x => decide (p x))).length ≤ (l.filter (fun x => decide (q x))).length from
    this FiniteField.elems
  intro l
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.filter_cons]
    by_cases hp : p a
    · have hq : q a := himp a hp
      simp only [decide_eq_true hp, decide_eq_true hq, ↓reduceIte, List.length_cons]
      omega
    · simp only [decide_eq_false hp, Bool.false_eq_true, ↓reduceIte]
      by_cases hq : q a
      · simp only [decide_eq_true hq, ↓reduceIte, List.length_cons]
        omega
      · simp only [decide_eq_false hq, Bool.false_eq_true, ↓reduceIte]
        exact ih

theorem countFieldPred_or_le {F : Type} [FiniteField F] (p q : F → Prop)
    [DecidablePred p] [DecidablePred q] :
    countFieldPred (fun x => p x ∨ q x) ≤ countFieldPred p + countFieldPred q := by
  unfold countFieldPred
  suffices ∀ l : List F,
      (l.filter (fun x => decide (p x ∨ q x))).length ≤
      (l.filter (fun x => decide (p x))).length + (l.filter (fun x => decide (q x))).length from
    this FiniteField.elems
  intro l
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.filter_cons]
    by_cases hp : p a <;> by_cases hq : q a
    · have hor : p a ∨ q a := Or.inl hp
      simp only [decide_eq_true hp, decide_eq_true hq, decide_eq_true hor, ↓reduceIte, List.length_cons]
      omega
    · have hor : p a ∨ q a := Or.inl hp
      simp only [decide_eq_true hp, decide_eq_false hq, decide_eq_true hor,
                 Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · have hor : p a ∨ q a := Or.inr hq
      simp only [decide_eq_false hp, decide_eq_true hq, decide_eq_true hor,
                 Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · have hnor : ¬ (p a ∨ q a) := fun h => h.elim hp hq
      simp only [decide_eq_false hp, decide_eq_false hq, decide_eq_false hnor,
                 Bool.false_eq_true, ↓reduceIte]
      omega

theorem countFieldPred_eq_single {F : Type} [FiniteField F] (r : F) :
    countFieldPred (fun x : F => x = r) = 1 := by
  unfold countFieldPred
  have hmem : r ∈ (FiniteField.elems (F := F)) := FiniteField.elems_complete r
  have hnd : (FiniteField.elems (F := F)).Nodup := FiniteField.elems_nodup
  suffices ∀ l : List F, l.Nodup → r ∈ l →
      (l.filter (fun x => decide (x = r))).length = 1 from
    this FiniteField.elems hnd hmem
  intro l
  induction l with
  | nil => intro _ hm; cases hm
  | cons a t ih =>
    intro hnd hm
    rw [List.nodup_cons] at hnd
    simp only [List.filter_cons]
    by_cases har : a = r
    · subst har
      simp only [decide_true, ↓reduceIte, List.length_cons]
      have hzero : (t.filter (fun x => decide (x = a))).length = 0 := by
        have hnil : t.filter (fun x => decide (x = a)) = [] := by
          rw [List.filter_eq_nil_iff]
          intro x hxt
          simp only [decide_eq_true_eq]
          intro hxa
          subst hxa
          exact hnd.1 hxt
        rw [hnil]; rfl
      omega
    · simp only [decide_eq_false har, Bool.false_eq_true, ↓reduceIte]
      have hrt : r ∈ t := by
        rcases List.mem_cons.mp hm with rfl | hrt
        · exact absurd rfl har
        · exact hrt
      exact ih hnd.2 hrt

theorem countFieldPred_zero {F : Type} [FiniteField F] (p : F → Prop) [DecidablePred p]
    (hnone : ∀ x : F, ¬ p x) : countFieldPred p = 0 := by
  unfold countFieldPred
  have hnil : (FiniteField.elems (F := F)).filter (fun x => decide (p x)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro x _
    simp [hnone x]
  rw [hnil]; rfl

/-! ### Univariate Polynomials & Exact Root-Count Bound -/

/-- Horner evaluation of a univariate polynomial given by coefficients `[c_0, c_1, ..., c_d]`. -/
def evalPoly {F : Type} [Field F] : List F → F → F
  | [], _ => 0
  | c :: cs, x => c + x * evalPoly cs x

/-- True iff all coefficients of `p` are `0`. -/
def allZeroPoly {F : Type} [Field F] (p : List F) : Prop :=
  ∀ c, c ∈ p → c = 0

/-- True iff `p` has at least one nonzero coefficient. -/
def isNonzeroPoly {F : Type} [Field F] (p : List F) : Prop :=
  ∃ c, c ∈ p ∧ c ≠ 0

theorem not_allZero_of_isNonzero {F : Type} [Field F] {p : List F}
    (h : isNonzeroPoly p) : ¬ allZeroPoly p := by
  intro hall
  rcases h with ⟨c, hmem, hne⟩
  exact hne (hall c hmem)

/-- Synthetic division of `p(X)` by `(X - r)`: returns quotient `q` of length `p.length - 1`
    such that `evalPoly p x = (x - r) * evalPoly q x + evalPoly p r`. -/
def divByLinear {F : Type} [Field F] : List F → F → List F
  | [], _ => []
  | [_], _ => []
  | _ :: cs, r => evalPoly cs r :: divByLinear cs r

theorem divByLinear_length {F : Type} [Field F] (p : List F) (r : F) :
    (divByLinear p r).length = p.length - 1 := by
  cases p with
  | nil => rfl
  | cons c cs =>
    induction cs generalizing c with
    | nil => rfl
    | cons c1 cs1 ih =>
      simp only [divByLinear, List.length_cons]
      have h := ih c1
      simp only [List.length_cons] at h
      omega

theorem evalPoly_divByLinear {F : Type} [Field F] (p : List F) (r x : F) :
    evalPoly p x = (x - r) * evalPoly (divByLinear p r) x + evalPoly p r := by
  induction p with
  | nil =>
    simp only [evalPoly, divByLinear, Field.mul_zero, Field.zero_add]
  | cons c cs ih =>
    cases cs with
    | nil =>
      simp only [evalPoly, divByLinear, Field.mul_zero, Field.zero_add]
    | cons c1 cs1 =>
      simp only [divByLinear, evalPoly]
      simp only [evalPoly] at ih
      let a := c1 + r * evalPoly cs1 r
      let q := evalPoly (divByLinear (c1 :: cs1) r) x
      change c + x * (c1 + x * evalPoly cs1 x) = (x - r) * (a + x * q) + (c + r * a)
      have hcs : c1 + x * evalPoly cs1 x = (x - r) * q + a := ih
      rw [hcs]
      have h1 : x * ((x - r) * q + a) = x * ((x - r) * q) + x * a := Field.left_distrib _ _ _
      have h2 : (x - r) * (a + x * q) = (x - r) * a + (x - r) * (x * q) := Field.left_distrib _ _ _
      have h3 : (x - r) * (x * q) = x * ((x - r) * q) := by
        rw [← Field.mul_assoc, Field.mul_comm (x - r) x, Field.mul_assoc]
      have h4 : (x - r) * a + r * a = x * a := by
        rw [Field.right_distrib_sub, Field.sub_add_cancel]
      rw [h1, h2, h3]
      let t1 := (x - r) * a
      let t2 := x * ((x - r) * q)
      let t3 := r * a
      have hrhs : (t1 + t2) + (c + t3) = c + (t2 + (t1 + t3)) := by
        calc
          (t1 + t2) + (c + t3)
              = (t2 + t1) + (c + t3) := by rw [Field.add_comm t1 t2]
          _   = t2 + (t1 + (c + t3)) := by rw [Field.add_assoc]
          _   = t2 + ((t1 + c) + t3) := by rw [← Field.add_assoc t1 c t3]
          _   = t2 + ((c + t1) + t3) := by rw [Field.add_comm t1 c]
          _   = t2 + (c + (t1 + t3)) := by rw [Field.add_assoc c t1 t3]
          _   = (t2 + c) + (t1 + t3) := by rw [← Field.add_assoc t2 c]
          _   = (c + t2) + (t1 + t3) := by rw [Field.add_comm t2 c]
          _   = c + (t2 + (t1 + t3)) := by rw [Field.add_assoc c t2]
      change c + (t2 + x * a) = (t1 + t2) + (c + t3)
      rw [hrhs, h4]

theorem allZero_of_divByLinear_allZero {F : Type} [Field F] (p : List F) (r : F)
    (hroot : evalPoly p r = 0) (hq : allZeroPoly (divByLinear p r)) :
    allZeroPoly p := by
  induction p with
  | nil => intro c hc; cases hc
  | cons c cs ih =>
    cases cs with
    | nil =>
      intro a ha
      simp only [List.mem_singleton] at ha
      subst ha
      simp only [evalPoly, Field.mul_zero, Field.add_zero] at hroot
      exact hroot
    | cons c1 cs1 =>
      simp only [divByLinear] at hq
      have hcs_root : evalPoly (c1 :: cs1) r = 0 := hq _ (List.mem_cons_self ..)
      have hq_tail : allZeroPoly (divByLinear (c1 :: cs1) r) :=
        fun a ha => hq a (List.mem_cons_of_mem _ ha)
      have hcs_zero : allZeroPoly (c1 :: cs1) := ih hcs_root hq_tail
      have hc0 : c = 0 := by
        simp only [evalPoly] at hroot hcs_root
        rw [hcs_root, Field.mul_zero, Field.add_zero] at hroot
        exact hroot
      intro a ha
      rcases List.mem_cons.mp ha with rfl | hmem
      · exact hc0
      · exact hcs_zero a hmem

theorem isNonzero_divByLinear {F : Type} [Field F] {p : List F} {r : F}
    (hnz : isNonzeroPoly p) (hroot : evalPoly p r = 0) :
    isNonzeroPoly (divByLinear p r) := by
  have hnotall : ¬ allZeroPoly (divByLinear p r) := fun hq =>
    not_allZero_of_isNonzero hnz (allZero_of_divByLinear_allZero p r hroot hq)
  suffices ∀ l : List F, ¬ allZeroPoly l → isNonzeroPoly l from this _ hnotall
  intro l
  induction l with
  | nil =>
    intro h
    exfalso
    apply h
    intro c hc; cases hc
  | cons a t ih =>
    intro h
    by_cases ha : a = 0
    · have ht : ¬ allZeroPoly t := by
        intro htz
        apply h
        intro c hc
        rcases List.mem_cons.mp hc with rfl | hmt
        · exact ha
        · exact htz c hmt
      rcases ih ht with ⟨c, hmt, hcne⟩
      exact ⟨c, List.mem_cons_of_mem _ hmt, hcne⟩
    · exact ⟨a, List.mem_cons_self .., ha⟩

/-- **Univariate Polynomial Root Bound**:
    Any nonzero univariate polynomial `p` of length `n` (degree `≤ n - 1`) over any
    `FiniteField F` has AT MOST `n - 1` roots in `F`. -/
theorem univariate_roots_le_deg {F : Type} [FiniteField F] :
    ∀ (n : Nat) (p : List F), p.length = n → isNonzeroPoly p →
      countFieldPred (fun x : F => evalPoly p x = 0) ≤ n - 1
  | 0, p, hlen, hnz => by
    cases p with
    | nil => rcases hnz with ⟨_, hm, _⟩; cases hm
    | cons _ _ => simp at hlen
  | 1, p, hlen, hnz => by
    cases p with
    | nil => simp at hlen
    | cons c cs =>
      cases cs with
      | cons _ _ => simp at hlen
      | nil =>
        have hc : c ≠ 0 := by
          rcases hnz with ⟨a, hm, hne⟩
          simp only [List.mem_singleton] at hm
          rwa [← hm]
        have hzero : countFieldPred (fun x : F => evalPoly [c] x = 0) = 0 := by
          apply countFieldPred_zero
          intro x hval
          simp only [evalPoly, Field.mul_zero, Field.add_zero] at hval
          exact hc hval
        omega
  | n + 2, p, hlen, hnz => by
    by_cases hex : ∃ r : F, evalPoly p r = 0
    · rcases hex with ⟨r, hroot⟩
      let q := divByLinear p r
      have hqlen : q.length = n + 1 := by
        change (divByLinear p r).length = n + 1
        rw [divByLinear_length p r, hlen]
        rfl
      have hqnz : isNonzeroPoly q := isNonzero_divByLinear hnz hroot
      have hih : countFieldPred (fun x : F => evalPoly q x = 0) ≤ n :=
        univariate_roots_le_deg (n + 1) q hqlen hqnz
      have himp : ∀ x : F, evalPoly p x = 0 → (x = r ∨ evalPoly q x = 0) := by
        intro x hx
        have hdiv := evalPoly_divByLinear p r x
        rw [hroot, Field.add_zero] at hdiv
        rw [hdiv] at hx
        rcases Field.mul_eq_zero hx with hxr | hqx
        · exact Or.inl (Field.sub_eq_zero.mp hxr)
        · exact Or.inr hqx
      have h1 := countFieldPred_mono himp
      have h2 := countFieldPred_or_le (fun x : F => x = r) (fun x : F => evalPoly q x = 0)
      have h3 := countFieldPred_eq_single r
      omega
    · have hzero : countFieldPred (fun x : F => evalPoly p x = 0) = 0 := by
        apply countFieldPred_zero
        intro x hx
        exact hex ⟨x, hx⟩
      omega

/-- Corollary for nonzero challenge draws `x ∈ F \ {0}` (used in `R_PSC_Y`):
    the number of nonzero roots of `p` is also at most `p.length - 1`. -/
theorem univariate_nonzero_roots_le_deg {F : Type} [FiniteField F]
    (p : List F) (hnz : isNonzeroPoly p) :
    countFieldPred (fun x : F => x ≠ 0 ∧ evalPoly p x = 0) ≤ p.length - 1 := by
  have hmono : countFieldPred (fun x : F => x ≠ 0 ∧ evalPoly p x = 0) ≤
      countFieldPred (fun x : F => evalPoly p x = 0) :=
    countFieldPred_mono (fun _ h => h.2)
  exact Nat.le_trans hmono (univariate_roots_le_deg p.length p rfl hnz)

/-- Exact count of nonzero elements in `F`: `|F \ {0}| = |F| - 1`. -/
theorem countFieldPred_nonzero {F : Type} [FiniteField F] :
    countFieldPred (fun x : F => x ≠ 0) = fieldCard F - 1 := by
  have htot : countFieldPred (fun x : F => x = 0) + countFieldPred (fun x : F => x ≠ 0) =
      fieldCard F := by
    unfold countFieldPred fieldCard
    suffices ∀ l : List F,
        (l.filter (fun x => decide (x = 0))).length +
        (l.filter (fun x => decide (x ≠ 0))).length = l.length from
      this FiniteField.elems
    intro l
    induction l with
    | nil => simp
    | cons a t ih =>
      simp only [List.filter_cons, List.length_cons]
      by_cases ha : a = 0
      · have hne : ¬ (a ≠ 0) := fun h => h ha
        simp only [decide_eq_true ha, decide_eq_false hne, Bool.false_eq_true, ↓reduceIte,
                   List.length_cons]
        omega
      · have hne : a ≠ 0 := ha
        simp only [decide_eq_false ha, decide_eq_true hne, Bool.false_eq_true, ↓reduceIte,
                   List.length_cons]
        omega
  have hz := countFieldPred_eq_single (0 : F)
  omega

/-! ### Tuples, Boolean Hypercube, Multilinear `eq`, and Schwartz–Zippel -/

/-- Prepend an element to a `Fin n → α` vector. -/
def vecCons {α : Type} {n : Nat} (a : α) (v : Fin n → α) : Fin (n + 1) → α
  | ⟨0, _⟩ => a
  | ⟨k + 1, hk⟩ => v ⟨k, Nat.lt_of_succ_lt_succ hk⟩

/-- Drop the first element of a `Fin (n + 1) → α` vector. -/
def vecTail {α : Type} {n : Nat} (v : Fin (n + 1) → α) : Fin n → α :=
  fun i => v ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩

theorem vecCons_zero {α : Type} {n : Nat} (a : α) (v : Fin n → α) :
    vecCons a v ⟨0, Nat.zero_lt_succ n⟩ = a := rfl

theorem vecTail_vecCons {α : Type} {n : Nat} (a : α) (v : Fin n → α) :
    vecTail (vecCons a v) = v := by
  funext i
  rfl

theorem vecCons_eta {α : Type} {n : Nat} (v : Fin (n + 1) → α) :
    vecCons (v ⟨0, Nat.zero_lt_succ n⟩) (vecTail v) = v := by
  funext ⟨k, hk⟩
  cases k <;> rfl

/-- All `|F|^n` tuples in `F^n`. -/
def allTuples (F : Type) [FiniteField F] : (n : Nat) → List (Fin n → F)
  | 0 => [Fin.elim0]
  | n + 1 =>
    (allTuples F n).flatMap (fun rest =>
      (FiniteField.elems (F := F)).map (fun a => vecCons a rest))

theorem allTuples_length (F : Type) [FiniteField F] (n : Nat) :
    (allTuples F n).length = (fieldCard F) ^ n := by
  induction n with
  | zero => simp [allTuples]
  | succ k ih =>
    simp only [allTuples, List.length_flatMap]
    have hconst : ∀ l : List (Fin k → F),
        (l.map (fun rest => ((FiniteField.elems (F := F)).map (fun a => vecCons a rest)).length)).sum =
        l.length * fieldCard F := by
      intro l
      induction l with
      | nil => simp
      | cons _ t iht =>
        simp only [List.map_cons, List.sum_cons, List.length_cons]
        rw [iht, List.length_map]
        unfold fieldCard
        rw [Nat.succ_mul, Nat.add_comm]
    rw [hconst, ih, Nat.pow_succ]

/-- Exact root count of a decidable predicate over all `|F|^n` tuples `z ∈ F^n`. -/
def countTuplePred {F : Type} [FiniteField F] (n : Nat)
    (p : (Fin n → F) → Prop) [DecidablePred p] : Nat :=
  ((allTuples F n).filter (fun v => decide (p v))).length

theorem countTuplePred_congr_dec {F : Type} [FiniteField F] (n : Nat)
    (p : (Fin n → F) → Prop) (d1 d2 : DecidablePred p) :
    @countTuplePred F _ n p d1 = @countTuplePred F _ n p d2 := by
  unfold countTuplePred
  congr 2
  funext v
  cases d1 v <;> cases d2 v <;> first | rfl | contradiction

/-- Single-bit multilinear equality factor `eq_1(z, b) = b*z + (1-b)*(1-z)`. -/
def eqBit {F : Type} [Field F] (z : F) (b : Bool) : F :=
  if b then z else 1 - z

/-- Multilinear Lagrange basis `eq(z, x) = ∏_{j=0}^{n-1} eqBit(z_j, x_j)`. -/
def eqVec {F : Type} [Field F] : {n : Nat} → (Fin n → F) → (Fin n → Bool) → F
  | 0, _, _ => 1
  | _ + 1, z, x =>
    eqBit (z ⟨0, Nat.zero_lt_succ _⟩) (x ⟨0, Nat.zero_lt_succ _⟩) * eqVec (vecTail z) (vecTail x)

/-- Embed a boolean vector `x : Fin n → Bool` into `F^n`. -/
def boolVecToField {F : Type} [Field F] {n : Nat} (x : Fin n → Bool) : Fin n → F :=
  fun i => if x i then 1 else 0

theorem eqBit_bool {F : Type} [Field F] (a b : Bool) :
    eqBit (if a then (1 : F) else 0) b = if a = b then 1 else 0 := by
  cases a <;> cases b <;> simp [eqBit, Field.sub_zero, Field.sub_self]

/-- Constructive decidable equality on boolean vectors `Fin n → Bool`. -/
def decEqFinBool : {n : Nat} → (x y : Fin n → Bool) → Decidable (x = y)
  | 0, x, y => isTrue (by funext i; exact Fin.elim0 i)
  | n + 1, x, y =>
    match decEq (x ⟨0, Nat.zero_lt_succ n⟩) (y ⟨0, Nat.zero_lt_succ n⟩),
          decEqFinBool (vecTail x) (vecTail y) with
    | isTrue h0, isTrue ht =>
      isTrue (by rw [← vecCons_eta x, ← vecCons_eta y, h0, ht])
    | isFalse h0, _ =>
      isFalse (fun h => h0 (congrFun h ⟨0, Nat.zero_lt_succ n⟩))
    | _, isFalse ht =>
      isFalse (fun h => ht (congrArg vecTail h))

instance {n : Nat} : DecidableEq (Fin n → Bool) := decEqFinBool

theorem eqVec_bool {F : Type} [Field F] :
    ∀ {n : Nat} (y x : Fin n → Bool),
      eqVec (boolVecToField (F := F) y) x = if y = x then (1 : F) else 0
  | 0, y, x => by
    have hyx : y = x := by funext i; exact Fin.elim0 i
    simp only [eqVec, hyx, ↓reduceIte]
  | n + 1, y, x => by
    simp only [eqVec]
    have hhead : eqBit (boolVecToField (F := F) y ⟨0, Nat.zero_lt_succ n⟩)
        (x ⟨0, Nat.zero_lt_succ n⟩) =
        if y ⟨0, Nat.zero_lt_succ n⟩ = x ⟨0, Nat.zero_lt_succ n⟩ then (1 : F) else 0 :=
      eqBit_bool _ _
    have htail : eqVec (vecTail (boolVecToField (F := F) y)) (vecTail x) =
        if vecTail y = vecTail x then (1 : F) else 0 :=
      eqVec_bool (vecTail y) (vecTail x)
    rw [hhead, htail]
    by_cases h0 : y ⟨0, Nat.zero_lt_succ n⟩ = x ⟨0, Nat.zero_lt_succ n⟩
    · by_cases ht : vecTail y = vecTail x
      · have hyx : y = x := by
          rw [← vecCons_eta y, ← vecCons_eta x, h0, ht]
        rw [if_pos h0, if_pos ht, if_pos hyx]
        exact Field.one_mul 1
      · have hyx : y ≠ x := fun h => ht (congrArg vecTail h)
        rw [if_pos h0, if_neg ht, if_neg hyx]
        exact Field.one_mul 0
    · have hyx : y ≠ x := fun h => h0 (congrFun h ⟨0, Nat.zero_lt_succ n⟩)
      rw [if_neg h0, if_neg hyx]
      exact Field.zero_mul _

/-- All `2^n` boolean vectors `{0, 1}^n`. -/
def allBoolVecs : (n : Nat) → List (Fin n → Bool)
  | 0 => [Fin.elim0]
  | n + 1 =>
    (allBoolVecs n).map (vecCons false) ++ (allBoolVecs n).map (vecCons true)

/-- Sum of a field-valued list. -/
def listSumF {F : Type} [Field F] : List F → F
  | [] => 0
  | a :: t => a + listSumF t

theorem listSumF_append {F : Type} [Field F] (l1 l2 : List F) :
    listSumF (l1 ++ l2) = listSumF l1 + listSumF l2 := by
  induction l1 with
  | nil => simp [listSumF, Field.zero_add]
  | cons a t ih =>
    simp only [List.cons_append, listSumF, ih]
    exact (Field.add_assoc a (listSumF t) (listSumF l2)).symm

theorem listSumF_mul_left {F : Type} [Field F] (c : F) (l : List F) :
    listSumF (l.map (fun x => c * x)) = c * listSumF l := by
  induction l with
  | nil => simp only [List.map_nil, listSumF]; exact (Field.mul_zero c).symm
  | cons a t ih =>
    simp only [List.map_cons, listSumF, ih]
    exact (Field.left_distrib c a (listSumF t)).symm

/-- Multilinear extension `P_f(z) = ∑_{x ∈ {0, 1}^n} eq(z, x) * f(x)`. -/
def mle {F : Type} [Field F] (n : Nat) (f : (Fin n → Bool) → F) (z : Fin n → F) : F :=
  listSumF ((allBoolVecs n).map (fun x => eqVec z x * f x))

theorem mle_zero {F : Type} [Field F] (f : (Fin 0 → Bool) → F) (z : Fin 0 → F) :
    mle 0 f z = f Fin.elim0 := by
  simp only [mle, allBoolVecs, List.map_cons, List.map_nil, listSumF, eqVec,
             Field.one_mul, Field.add_zero]

theorem mle_succ {F : Type} [Field F] (n : Nat)
    (f : (Fin (n + 1) → Bool) → F) (z : Fin (n + 1) → F) :
    mle (n + 1) f z =
      (1 - z ⟨0, Nat.zero_lt_succ n⟩) * mle n (fun y => f (vecCons false y)) (vecTail z) +
      z ⟨0, Nat.zero_lt_succ n⟩ * mle n (fun y => f (vecCons true y)) (vecTail z) := by
  unfold mle
  simp only [allBoolVecs, List.map_append, listSumF_append, List.map_map]
  have hfalse :
      ((allBoolVecs n).map ((fun x => eqVec z x * f x) ∘ vecCons false)) =
      ((allBoolVecs n).map (fun y => eqVec (vecTail z) y * f (vecCons false y))).map
        (fun v => (1 - z ⟨0, Nat.zero_lt_succ n⟩) * v) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro y _
    simp only [Function.comp, eqVec, vecCons_zero, vecTail_vecCons, eqBit, Bool.false_eq_true, ↓reduceIte]
    exact Field.mul_assoc _ _ _
  have htrue :
      ((allBoolVecs n).map ((fun x => eqVec z x * f x) ∘ vecCons true)) =
      ((allBoolVecs n).map (fun y => eqVec (vecTail z) y * f (vecCons true y))).map
        (fun v => z ⟨0, Nat.zero_lt_succ n⟩ * v) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro y _
    simp only [Function.comp, eqVec, vecCons_zero, vecTail_vecCons, eqBit, ↓reduceIte]
    exact Field.mul_assoc _ _ _
  rw [hfalse, htrue, listSumF_mul_left, listSumF_mul_left]

/-- Evaluating `mle n f` on any boolean point `x ∈ {0, 1}^n` recovers `f x` identically. -/
theorem mle_at_bool {F : Type} [Field F] :
    ∀ (n : Nat) (f : (Fin n → Bool) → F) (x : Fin n → Bool),
      mle n f (boolVecToField x) = f x
  | 0, f, x => by
    rw [mle_zero]
    have hx : x = Fin.elim0 := by funext i; exact Fin.elim0 i
    rw [hx]
  | n + 1, f, x => by
    rw [mle_succ]
    have htail : vecTail (boolVecToField (F := F) x) = boolVecToField (vecTail x) := rfl
    rw [htail, mle_at_bool n _ (vecTail x), mle_at_bool n _ (vecTail x)]
    cases hx0 : x ⟨0, Nat.zero_lt_succ n⟩
    · simp only [boolVecToField, hx0, Bool.false_eq_true, ↓reduceIte,
                 Field.sub_zero, Field.one_mul, Field.zero_mul, Field.add_zero]
      have heq : vecCons false (vecTail x) = x := by
        rw [← hx0]; exact vecCons_eta x
      rw [heq]
    · simp only [boolVecToField, hx0, ↓reduceIte,
                 Field.sub_self, Field.zero_mul, Field.one_mul, Field.zero_add]
      have heq : vecCons true (vecTail x) = x := by
        rw [← hx0]; exact vecCons_eta x
      rw [heq]

theorem mle_sub {F : Type} [Field F] (n : Nat) (f g : (Fin n → Bool) → F) (z : Fin n → F) :
    mle n (fun x => f x - g x) z = mle n f z - mle n g z := by
  induction n with
  | zero => simp [mle_zero]
  | succ k ih =>
    rw [mle_succ, mle_succ, mle_succ, ih, ih]
    let z0 := z ⟨0, Nat.zero_lt_succ k⟩
    let a0 := mle k (fun y => f (vecCons false y)) (vecTail z)
    let b0 := mle k (fun y => g (vecCons false y)) (vecTail z)
    let a1 := mle k (fun y => f (vecCons true y)) (vecTail z)
    let b1 := mle k (fun y => g (vecCons true y)) (vecTail z)
    change (1 - z0) * (a0 - b0) + z0 * (a1 - b1) = ((1 - z0) * a0 + z0 * a1) - ((1 - z0) * b0 + z0 * b1)
    rw [Field.left_distrib_sub, Field.left_distrib_sub]
    let u0 := (1 - z0) * a0
    let v0 := (1 - z0) * b0
    let u1 := z0 * a1
    let v1 := z0 * b1
    change (u0 - v0) + (u1 - v1) = (u0 + u1) - (v0 + v1)
    rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.neg_add]
    calc
      (u0 + (-v0)) + (u1 + (-v1))
          = u0 + ((-v0) + (u1 + (-v1))) := by rw [Field.add_assoc]
      _   = u0 + (((-v0) + u1) + (-v1)) := by rw [← Field.add_assoc (-v0) u1]
      _   = u0 + ((u1 + (-v0)) + (-v1)) := by rw [Field.add_comm (-v0) u1]
      _   = u0 + (u1 + ((-v0) + (-v1))) := by rw [Field.add_assoc u1 (-v0)]
      _   = (u0 + u1) + ((-v0) + (-v1)) := by rw [← Field.add_assoc]

/-- Exact equivalence: `mle n f` is identically zero on `F^n` iff `f` vanishes on `{0, 1}^n`. -/
theorem mle_zero_iff {F : Type} [Field F] (n : Nat) (f : (Fin n → Bool) → F) :
    (∀ z : Fin n → F, mle n f z = 0) ↔ (∀ x : Fin n → Bool, f x = 0) := by
  constructor
  · intro hz x
    have := hz (boolVecToField x)
    rwa [mle_at_bool] at this
  · intro hx z
    unfold mle
    suffices ∀ l : List (Fin n → Bool),
        listSumF (l.map (fun x => eqVec z x * f x)) = 0 from this _
    intro l
    induction l with
    | nil => rfl
    | cons a t ih =>
      simp only [List.map_cons, listSumF, hx a, ih, Field.mul_zero, Field.zero_add]

/-- Helper: counting predicate over `flatMap` distributes by summation. -/
private theorem length_filter_flatMap {α β : Type} (l : List α) (g : α → List β) (p : β → Bool) :
    ((l.flatMap g).filter p).length = (l.map (fun a => ((g a).filter p).length)).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.flatMap_cons, List.filter_append, List.length_append, List.map_cons,
               List.sum_cons, ih]

/-- Helper: sum of a list bounded elementwise by a piecewise bound. -/
private theorem sum_map_le_split {α : Type} (l : List α) (f : α → Nat)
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

/-- **Multilinear Schwartz–Zippel Theorem**:
    For ANY finite field `F` and ANY function `f : (Fin n → Bool) → F` that is not identically zero,
    the multilinear polynomial `P_f(z) = ∑_{x ∈ {0, 1}^n} eq(z, x) * f(x)` vanishes on
    AT MOST `n * |F|^(n - 1)` points out of `|F|^n` total points in `F^n`. -/
theorem multilinear_schwartz_zippel {F : Type} [FiniteField F] :
    ∀ (n : Nat) (f : (Fin n → Bool) → F),
      (∃ x : Fin n → Bool, f x ≠ 0) →
      countTuplePred n (fun z : Fin n → F => mle n f z = 0) ≤ n * (fieldCard F) ^ (n - 1)
  | 0, f, ⟨x, hx⟩ => by
    unfold countTuplePred allTuples
    have hfx : f Fin.elim0 ≠ 0 := by
      have hx0 : x = Fin.elim0 := by funext i; exact Fin.elim0 i
      rwa [← hx0]
    simp only [List.filter_cons, List.filter_nil, mle_zero, decide_eq_false hfx,
               Bool.false_eq_true, ↓reduceIte, List.length_nil]
    omega
  | n + 1, f, ⟨x, hx⟩ => by
    let f0 : (Fin n → Bool) → F := fun y => f (vecCons false y)
    let f1 : (Fin n → Bool) → F := fun y => f (vecCons true y)
    let g  : (Fin n → Bool) → F := fun y => f1 y - f0 y
    -- Rewrite `mle (n+1) f (vecCons a z') = mle n f0 z' + a * mle n g z'`.
    have hdecomp : ∀ (a : F) (z' : Fin n → F),
        mle (n + 1) f (vecCons a z') = mle n f0 z' + a * mle n g z' := by
      intro a z'
      rw [mle_succ, vecCons_zero, vecTail_vecCons]
      change (1 - a) * mle n f0 z' + a * mle n f1 z' = mle n f0 z' + a * mle n g z'
      have hgm : mle n g z' = mle n f1 z' - mle n f0 z' := mle_sub n f1 f0 z'
      rw [hgm, Field.right_distrib_sub, Field.one_mul, Field.left_distrib_sub]
      let u0 := mle n f0 z'
      let au0 := a * u0
      let au1 := a * mle n f1 z'
      change (u0 - au0) + au1 = u0 + (au1 - au0)
      rw [Field.sub_eq_add_neg, Field.sub_eq_add_neg, Field.add_assoc, Field.add_comm (-au0) au1]
    -- Express `countTuplePred (n+1)` via `flatMap` over `z' ∈ allTuples F n`.
    have hcount_eq :
        countTuplePred (n + 1) (fun z : Fin (n + 1) → F => mle (n + 1) f z = 0) =
        ((allTuples F n).map (fun z' =>
          countFieldPred (fun a : F => mle n f0 z' + a * mle n g z' = 0))).sum := by
      unfold countTuplePred
      change (((allTuples F n).flatMap (fun rest =>
        (FiniteField.elems (F := F)).map (fun a => vecCons a rest))).filter
          (fun v => decide (mle (n + 1) f v = 0))).length = _
      rw [length_filter_flatMap]
      congr 1
      apply List.map_congr_left
      intro z' _
      unfold countFieldPred
      have hmap : ∀ l : List F,
          ((l.map (fun a => vecCons a z')).filter (fun v => decide (mle (n + 1) f v = 0))).length =
          (l.filter (fun a => decide (mle n f0 z' + a * mle n g z' = 0))).length := by
        intro l
        induction l with
        | nil => simp
        | cons a t iht =>
          simp only [List.map_cons, List.filter_cons, hdecomp a z']
          by_cases h : mle n f0 z' + a * mle n g z' = 0
          · simp only [decide_eq_true h, ↓reduceIte, List.length_cons, iht]
          · simp only [decide_eq_false h, Bool.false_eq_true, ↓reduceIte, iht]
      exact hmap FiniteField.elems
    rw [hcount_eq]
    by_cases hg : ∃ y : Fin n → Bool, g y ≠ 0
    · -- Case 1: `g` is nonzero on `{0,1}^n`.
      have hih_g : countTuplePred n (fun z' => mle n g z' = 0) ≤ n * (fieldCard F) ^ (n - 1) :=
        multilinear_schwartz_zippel n g hg
      have hsplit := sum_map_le_split (allTuples F n)
        (fun z' => countFieldPred (fun a : F => mle n f0 z' + a * mle n g z' = 0))
        (fun z' => mle n g z' = 0)
        (fieldCard F) 1
        (fun z' _ _ => countFieldPred_le_card _)
        (fun z' _ hgnz => by
          have hlin := univariate_roots_le_deg 2 [mle n f0 z', mle n g z'] rfl
            ⟨mle n g z', List.mem_cons_of_mem _ (List.mem_cons_self ..), hgnz⟩
          have heq : ∀ a : F,
              (mle n f0 z' + a * mle n g z' = 0) ↔
              (evalPoly [mle n f0 z', mle n g z'] a = 0) := by
            intro a
            simp only [evalPoly, Field.mul_zero, Field.add_zero]
          have hmono : countFieldPred (fun a : F => mle n f0 z' + a * mle n g z' = 0) ≤
              countFieldPred (fun a : F => evalPoly [mle n f0 z', mle n g z'] a = 0) :=
            countFieldPred_mono (fun a ha => (heq a).mp ha)
          exact Nat.le_trans hmono hlin)
      have hlen_all : (allTuples F n).length = (fieldCard F) ^ n := allTuples_length F n
      change _ ≤ countTuplePred n (fun z' => mle n g z' = 0) * fieldCard F +
                 (allTuples F n).length * 1 at hsplit
      rw [hlen_all, Nat.mul_one] at hsplit
      have hterm1 : countTuplePred n (fun z' => mle n g z' = 0) * fieldCard F ≤
          n * (fieldCard F) ^ n := by
        have h1 := Nat.mul_le_mul_right (fieldCard F) hih_g
        cases n with
        | zero => simp at h1 ⊢; exact h1
        | succ m =>
          simp only [Nat.add_sub_cancel] at h1
          rw [Nat.mul_assoc, ← Nat.pow_succ] at h1
          exact h1
      have hgoal : (n + 1) * (fieldCard F) ^ n = n * (fieldCard F) ^ n + (fieldCard F) ^ n := by
        rw [Nat.succ_mul]
      simp only [Nat.add_sub_cancel]
      omega
    · -- Case 2: `g` is identically zero on `{0,1}^n`, so `f0 = f1` and `mle (n+1) f` ignores `a`.
      have hg_all : ∀ y : Fin n → Bool, g y = 0 := by
        intro y
        by_cases h : g y = 0
        · exact h
        · exact absurd ⟨y, h⟩ hg
      have hgm_zero : ∀ z' : Fin n → F, mle n g z' = 0 := (mle_zero_iff n g).mpr hg_all
      have hf0_nz : ∃ y : Fin n → Bool, f0 y ≠ 0 := by
        refine ⟨vecTail x, ?_⟩
        cases hx0 : x ⟨0, Nat.zero_lt_succ n⟩
        · have heq : vecCons false (vecTail x) = x := by rw [← hx0]; exact vecCons_eta x
          change f (vecCons false (vecTail x)) ≠ 0
          rwa [heq]
        · have heq : vecCons true (vecTail x) = x := by rw [← hx0]; exact vecCons_eta x
          have hgy : f1 (vecTail x) = f0 (vecTail x) := Field.sub_eq_zero.mp (hg_all (vecTail x))
          rw [← hgy]
          change f (vecCons true (vecTail x)) ≠ 0
          rwa [heq]
      have hih_f0 : countTuplePred n (fun z' => mle n f0 z' = 0) ≤ n * (fieldCard F) ^ (n - 1) :=
        multilinear_schwartz_zippel n f0 hf0_nz
      have hsplit := sum_map_le_split (allTuples F n)
        (fun z' => countFieldPred (fun a : F => mle n f0 z' + a * mle n g z' = 0))
        (fun z' => mle n f0 z' = 0)
        (fieldCard F) 0
        (fun z' _ _ => countFieldPred_le_card _)
        (fun z' _ hf0_ne => by
          have hz0 : countFieldPred (fun a : F => mle n f0 z' + a * mle n g z' = 0) = 0 := by
            apply countFieldPred_zero
            intro a ha
            rw [hgm_zero z', Field.mul_zero, Field.add_zero] at ha
            exact hf0_ne ha
          exact Nat.le_of_eq hz0)
      change _ ≤ countTuplePred n (fun z' => mle n f0 z' = 0) * fieldCard F +
                 (allTuples F n).length * 0 at hsplit
      rw [Nat.mul_zero, Nat.add_zero] at hsplit
      have hterm1 : countTuplePred n (fun z' => mle n f0 z' = 0) * fieldCard F ≤
          n * (fieldCard F) ^ n := by
        have h1 := Nat.mul_le_mul_right (fieldCard F) hih_f0
        cases n with
        | zero => simp at h1 ⊢; exact h1
        | succ m =>
          simp only [Nat.add_sub_cancel] at h1
          rw [Nat.mul_assoc, ← Nat.pow_succ] at h1
          exact h1
      have hle : n * (fieldCard F) ^ n ≤ (n + 1) * (fieldCard F) ^ n := by
        rw [Nat.succ_mul]
        omega
      simp only [Nat.add_sub_cancel]
      omega

end StarkLens
