-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/Link/FieldIso.lean:
Mechanical field isomorphism bridging `StarkLens.{GoldilocksF, GoldilocksE}` (zero-Mathlib
pure Lean 4 core in `FlashProve/lean_mi/`) with upstream FlashProve's runtime word fields
`OnBytes.{F, E}` (`OnBytes/Field/{Word,Ext,Mle}.lean`) and algebraic fields `Cb.Gl.{F, E}`
(`Cb/Gl/GlField.lean`, `OnBytes/Slice/{Field,ProgField,ProgMle}.lean`).

Key deliverables (zero `sorry`, zero custom axioms, zero `native_decide`):
1. Explicit bijections `toOnBytesF` / `ofOnBytesF` (`GoldilocksF ↔ {a : OnBytes.F // okF a = true}`)
   and `toOnBytesE` / `ofOnBytesE` (`GoldilocksE ↔ {e : OnBytes.E // okE e = true}`), plus
   canonicality proofs `okF_toOnBytesF`, `okE_toOnBytesE`, and `Equiv`s into `Cb.Gl.{F, E}`.
2. Complete field homomorphism & isomorphism laws for `0`, `1`, `ofNat`, `ofInt`, `add`, `sub`,
   `neg`, `mul`, `inv`, `fpow` / `powE`, `adj`, `norm` on BOTH `OnBytes.{F, E}` AND `Cb.Gl.{F, E}`.
3. Exact multilinear `eqVec` / `mle` agreement with upstream `OnBytes.eqIndex` / `OnBytes.Slice.eqW`.
4. Direct mechanical transfer of `StarkLens.Tap` and `StarkLens.Steer` Schwartz–Zippel soundness
   bounds (`tap_dense_soundness_OnBytesE`, `tap_sparse_soundness_OnBytesE`,
   `steer_residual_soundness_OnBytesE`, `steer_closed_loop_shared_zt_soundness_OnBytesE`)
   directly onto canonical `OnBytes.E` operations (`addE`, `subE`, `mulE`, `powE`, `zeroE`, `oneE`)!
-/
import OnBytes.Slice.ProgMle
import StarkLens.GoldilocksField
import StarkLens.Tap
import StarkLens.Steer

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

namespace StarkLensBridge.Link

open StarkLens OnBytes OnBytes.Slice

/-! ## 1. Exact Prime Equality (`StarkLens.GOLDILOCKS_P = OnBytes.pW.toNat = Code.pGold`) -/

theorem goldilocks_p_eq_pW : StarkLens.GOLDILOCKS_P = OnBytes.pW.toNat := rfl

theorem goldilocks_p_eq_pGold : StarkLens.GOLDILOCKS_P = Code.pGold := Code.pGold_eq.symm

theorem goldilocks_p_lt_2_pow_64 : StarkLens.GOLDILOCKS_P < 2 ^ 64 := by decide

/-! ## 2. Explicit Bijections `GoldilocksF ↔ OnBytes.F` and `GoldilocksE ↔ OnBytes.E` -/

/-- Canonical subtype of `OnBytes.F` words strictly below `pW`. -/
abbrev CanonicalF : Type := { a : OnBytes.F // OnBytes.okF a = true }

/-- Canonical subtype of `OnBytes.E` triples whose three words are strictly below `pW`. -/
abbrev CanonicalE : Type := { e : OnBytes.E // OnBytes.okE e = true }

/-- Map `StarkLens.GoldilocksF` to canonical `OnBytes.F` (`UInt64`). -/
def toOnBytesF (x : StarkLens.GoldilocksF) : OnBytes.F :=
  UInt64.ofNat x.val

/-- Map `OnBytes.F` (normalizing words `≥ pW`) back to `StarkLens.GoldilocksF`. -/
def ofOnBytesF (a : OnBytes.F) : StarkLens.GoldilocksF :=
  ⟨(OnBytes.normF a).toNat, by
    rw [OnBytes.toNat_normF]
    exact Nat.mod_lt _ StarkLens.goldilocks_p_pos⟩

/-- Map `StarkLens.GoldilocksE` to canonical `OnBytes.E`. -/
def toOnBytesE (e : StarkLens.GoldilocksE) : OnBytes.E :=
  OnBytes.E.mk3 (toOnBytesF e.c0) (toOnBytesF e.c1) (toOnBytesF e.c2)

/-- Map `OnBytes.E` (coordinate-wise normalized) back to `StarkLens.GoldilocksE`. -/
def ofOnBytesE (e : OnBytes.E) : StarkLens.GoldilocksE :=
  ⟨ofOnBytesF e.c0, ofOnBytesF e.c1, ofOnBytesF e.c2⟩

/-- Map `StarkLens.GoldilocksF` directly to upstream algebraic field `Cb.Gl.F = ZMod pGold`. -/
def toGlF (x : StarkLens.GoldilocksF) : Cb.Gl.F :=
  (x.val : Cb.Gl.F)

/-- Map upstream `Cb.Gl.F` back to `StarkLens.GoldilocksF`. -/
def ofGlF (x : Cb.Gl.F) : StarkLens.GoldilocksF :=
  ⟨x.val, by rw [goldilocks_p_eq_pGold]; exact ZMod.val_lt x⟩

/-- Map `StarkLens.GoldilocksE` directly to upstream algebraic field `Cb.Gl.E = Cubic Cb.Gl.F 2`. -/
def toGlE (e : StarkLens.GoldilocksE) : Cb.Gl.E :=
  ⟨toGlF e.c0, toGlF e.c1, toGlF e.c2⟩

/-- Map upstream `Cb.Gl.E` back to `StarkLens.GoldilocksE`. -/
def ofGlE (e : Cb.Gl.E) : StarkLens.GoldilocksE :=
  ⟨ofGlF e.c0, ofGlF e.c1, ofGlF e.c2⟩

/-! ### Canonicality & Bijection Proofs -/

theorem toNat_toOnBytesF (x : StarkLens.GoldilocksF) :
    (toOnBytesF x).toNat = x.val := by
  unfold toOnBytesF
  rw [UInt64.toNat_ofNat']
  exact Nat.mod_eq_of_lt (Nat.lt_trans x.isLt goldilocks_p_lt_2_pow_64)

theorem okF_toOnBytesF (x : StarkLens.GoldilocksF) :
    OnBytes.okF (toOnBytesF x) = true := by
  unfold OnBytes.okF
  rw [decide_eq_true_eq, UInt64.lt_iff_toNat_lt, toNat_toOnBytesF, ← goldilocks_p_eq_pW]
  exact x.isLt

theorem okE_toOnBytesE (e : StarkLens.GoldilocksE) :
    OnBytes.okE (toOnBytesE e) = true := by
  unfold OnBytes.okE toOnBytesE
  simp only [OnBytes.E.c0_mk3, OnBytes.E.c1_mk3, OnBytes.E.c2_mk3, okF_toOnBytesF, Bool.and_self]

theorem okF_iff_toNat_lt (a : OnBytes.F) :
    OnBytes.okF a = true ↔ a.toNat < StarkLens.GOLDILOCKS_P := by
  unfold OnBytes.okF
  rw [decide_eq_true_eq, UInt64.lt_iff_toNat_lt, ← goldilocks_p_eq_pW]

theorem okE_iff_coords (e : OnBytes.E) :
    OnBytes.okE e = true ↔ OnBytes.okF e.c0 = true ∧ OnBytes.okF e.c1 = true ∧ OnBytes.okF e.c2 = true := by
  unfold OnBytes.okE
  simp [Bool.and_eq_true, and_assoc]

theorem normF_of_okF {a : OnBytes.F} (ha : OnBytes.okF a = true) :
    OnBytes.normF a = a := by
  unfold OnBytes.normF
  have hlt : a < OnBytes.pW := of_decide_eq_true ha
  simp [hlt]

theorem ofOnBytesF_toOnBytesF (x : StarkLens.GoldilocksF) :
    ofOnBytesF (toOnBytesF x) = x := by
  apply StarkLens.GoldilocksF.ext
  change (OnBytes.normF (toOnBytesF x)).toNat = x.val
  rw [OnBytes.toNat_normF, toNat_toOnBytesF]
  exact Nat.mod_eq_of_lt x.isLt

theorem toOnBytesF_ofOnBytesF {a : OnBytes.F} (ha : OnBytes.okF a = true) :
    toOnBytesF (ofOnBytesF a) = a := by
  apply UInt64.toNat_inj.mp
  rw [toNat_toOnBytesF]
  change (OnBytes.normF a).toNat = a.toNat
  rw [normF_of_okF ha]

theorem toOnBytesF_ofOnBytesF_normF (a : OnBytes.F) :
    toOnBytesF (ofOnBytesF a) = OnBytes.normF a := by
  apply UInt64.toNat_inj.mp
  rw [toNat_toOnBytesF]
  rfl

theorem ofOnBytesE_toOnBytesE (e : StarkLens.GoldilocksE) :
    ofOnBytesE (toOnBytesE e) = e := by
  apply StarkLens.GoldilocksE.ext <;> exact ofOnBytesF_toOnBytesF _

theorem toOnBytesE_ofOnBytesE {e : OnBytes.E} (he : OnBytes.okE e = true) :
    toOnBytesE (ofOnBytesE e) = e := by
  rcases (okE_iff_coords e).mp he with ⟨h0, h1, h2⟩
  apply OnBytes.E.ext3
  · exact toOnBytesF_ofOnBytesF h0
  · exact toOnBytesF_ofOnBytesF h1
  · exact toOnBytesF_ofOnBytesF h2

theorem toOnBytesF_injective : Function.Injective toOnBytesF := by
  intro x y h
  have := congrArg ofOnBytesF h
  rwa [ofOnBytesF_toOnBytesF, ofOnBytesF_toOnBytesF] at this

theorem toOnBytesE_injective : Function.Injective toOnBytesE := by
  intro x y h
  have := congrArg ofOnBytesE h
  rwa [ofOnBytesE_toOnBytesE, ofOnBytesE_toOnBytesE] at this

/-- Equivalence between `StarkLens.GoldilocksF` and canonical `OnBytes.F` words (`okF = true`). -/
def equivCanonicalF : StarkLens.GoldilocksF ≃ CanonicalF where
  toFun := fun x => ⟨toOnBytesF x, okF_toOnBytesF x⟩
  invFun := fun a => ofOnBytesF a.1
  left_inv := ofOnBytesF_toOnBytesF
  right_inv := fun ⟨_, ha⟩ => Subtype.ext (toOnBytesF_ofOnBytesF ha)

/-- Equivalence between `StarkLens.GoldilocksE` and canonical `OnBytes.E` triples (`okE = true`). -/
def equivCanonicalE : StarkLens.GoldilocksE ≃ CanonicalE where
  toFun := fun e => ⟨toOnBytesE e, okE_toOnBytesE e⟩
  invFun := fun e => ofOnBytesE e.1
  left_inv := ofOnBytesE_toOnBytesE
  right_inv := fun ⟨_, he⟩ => Subtype.ext (toOnBytesE_ofOnBytesE he)

/-- Reading `toOnBytesF x` via upstream `OnBytes.Slice.toF` equals `toGlF x`. -/
theorem toF_toOnBytesF (x : StarkLens.GoldilocksF) :
    OnBytes.Slice.toF (toOnBytesF x) = toGlF x := by
  unfold OnBytes.Slice.toF toGlF
  rw [toNat_toOnBytesF]

/-- Reading `toOnBytesE e` via upstream `OnBytes.Slice.readE` equals `toGlE e`. -/
theorem readE_toOnBytesE (e : StarkLens.GoldilocksE) :
    OnBytes.Slice.readE (toOnBytesE e) = toGlE e := by
  unfold toOnBytesE toGlE
  rw [OnBytes.Slice.readE_mk3, toF_toOnBytesF, toF_toOnBytesF, toF_toOnBytesF]

theorem ofGlF_toGlF (x : StarkLens.GoldilocksF) : ofGlF (toGlF x) = x := by
  apply StarkLens.GoldilocksF.ext
  unfold ofGlF toGlF
  dsimp only
  rw [ZMod.val_natCast, ← goldilocks_p_eq_pGold]
  exact Nat.mod_eq_of_lt x.isLt

theorem toGlF_ofGlF (x : Cb.Gl.F) : toGlF (ofGlF x) = x := by
  unfold toGlF ofGlF
  exact ZMod.natCast_zmod_val x

theorem ofGlE_toGlE (e : StarkLens.GoldilocksE) : ofGlE (toGlE e) = e := by
  apply StarkLens.GoldilocksE.ext <;> exact ofGlF_toGlF _

theorem toGlE_ofGlE (e : Cb.Gl.E) : toGlE (ofGlE e) = e := by
  apply Code.Cubic.ext <;> exact toGlF_ofGlF _

/-- Equivalence `StarkLens.GoldilocksF ≃ Cb.Gl.F`. -/
def equivGlF : StarkLens.GoldilocksF ≃ Cb.Gl.F where
  toFun := toGlF
  invFun := ofGlF
  left_inv := ofGlF_toGlF
  right_inv := toGlF_ofGlF

/-- Equivalence `StarkLens.GoldilocksE ≃ Cb.Gl.E`. -/
def equivGlE : StarkLens.GoldilocksE ≃ Cb.Gl.E where
  toFun := toGlE
  invFun := ofGlE
  left_inv := ofGlE_toGlE
  right_inv := toGlE_ofGlE

/-! ## 3. Complete Field Homomorphism & Isomorphism Laws (`OnBytes.{F, E}` & `Cb.Gl.{F, E}`) -/

/-! ### 3a. Base Field `GoldilocksF → OnBytes.F` -/

theorem toOnBytesF_zero : toOnBytesF (0 : StarkLens.GoldilocksF) = (0 : OnBytes.F) := rfl

theorem toOnBytesF_one : toOnBytesF (1 : StarkLens.GoldilocksF) = (1 : OnBytes.F) := rfl

theorem toOnBytesF_two : toOnBytesF StarkLens.GoldilocksF.two = (2 : OnBytes.F) := rfl

theorem toOnBytesF_ofNat (n : Nat) :
    toOnBytesF ⟨n % StarkLens.GOLDILOCKS_P, Nat.mod_lt _ StarkLens.goldilocks_p_pos⟩ =
      Fmt.Fld.two.red n := by
  apply OnBytes.eq_red
  rw [toNat_toOnBytesF]
  rfl

theorem toOnBytesF_add (a b : StarkLens.GoldilocksF) :
    toOnBytesF (a + b) = OnBytes.addF (toOnBytesF a) (toOnBytesF b) := by
  apply UInt64.toNat_inj.mp
  rw [toNat_toOnBytesF, OnBytes.toNat_addF, toNat_toOnBytesF, toNat_toOnBytesF]
  rfl

theorem toOnBytesF_neg (a : StarkLens.GoldilocksF) :
    toOnBytesF (-a) = OnBytes.negF (toOnBytesF a) := by
  apply UInt64.toNat_inj.mp
  have ha : a.val < 18446744069414584321 := a.isLt
  rw [toNat_toOnBytesF, OnBytes.toNat_negF, toNat_toOnBytesF, Nat.mod_eq_of_lt ha]
  rfl

theorem toOnBytesF_sub (a b : StarkLens.GoldilocksF) :
    toOnBytesF (a - b) = OnBytes.subF (toOnBytesF a) (toOnBytesF b) := by
  apply UInt64.toNat_inj.mp
  have hb : b.val < 18446744069414584321 := b.isLt
  rw [toNat_toOnBytesF, OnBytes.toNat_subF, toNat_toOnBytesF, toNat_toOnBytesF,
      Nat.mod_eq_of_lt hb]
  change (a.val + (18446744069414584321 - b.val) % 18446744069414584321) % 18446744069414584321 = _
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

theorem toOnBytesF_mul (a b : StarkLens.GoldilocksF) :
    toOnBytesF (a * b) = OnBytes.mulF (toOnBytesF a) (toOnBytesF b) := by
  apply UInt64.toNat_inj.mp
  rw [toNat_toOnBytesF, OnBytes.toNat_mulF, toNat_toOnBytesF, toNat_toOnBytesF]
  rfl

theorem toOnBytesF_twice (a : StarkLens.GoldilocksF) :
    toOnBytesF (StarkLens.GoldilocksF.two * a) = OnBytes.twiceF (toOnBytesF a) := by
  have h2 : StarkLens.GoldilocksF.two * a = a + a := by
    apply StarkLens.GoldilocksF.ext
    change (2 * a.val) % StarkLens.GOLDILOCKS_P = (a.val + a.val) % StarkLens.GOLDILOCKS_P
    rw [Nat.two_mul]
  rw [h2, toOnBytesF_add]
  rfl

theorem toOnBytesF_inv (a : StarkLens.GoldilocksF) :
    toOnBytesF (StarkLens.Field.inv a) = OnBytes.invF (toOnBytesF a) := by
  apply UInt64.toNat_inj.mp
  rw [toNat_toOnBytesF]
  change StarkLens.powMod64 a.val (StarkLens.GOLDILOCKS_P - 2) StarkLens.GOLDILOCKS_P =
    (OnBytes.invF (toOnBytesF a)).toNat
  rw [StarkLens.powMod64_eq a.val (StarkLens.GOLDILOCKS_P - 2) StarkLens.GOLDILOCKS_P (by decide)]
  rw [OnBytes.invF_eq]
  unfold Fmt.Fld.inv Fmt.Fld.pow
  rw [Fmt.Fld.toNat_red, OnBytes.Slice.powMod_eq, toNat_toOnBytesF, Nat.mod_mod]
  have hp : StarkLens.GOLDILOCKS_P = Fmt.Fld.two.p := OnBytes.p_two.symm
  exact congrArg (fun m => a.val ^ (m - 2) % m) hp

theorem toOnBytesF_intToGoldilocks (x : Int) :
    toOnBytesF (StarkLens.intToGoldilocks x) =
      UInt64.ofNat (x % (StarkLens.GOLDILOCKS_P : Int)).toNat := by
  rfl

/-! ### 3b. Extension Field `GoldilocksE → OnBytes.E` -/

theorem toOnBytesE_zero : toOnBytesE (0 : StarkLens.GoldilocksE) = OnBytes.zeroE := rfl

theorem toOnBytesE_one : toOnBytesE (1 : StarkLens.GoldilocksE) = OnBytes.oneE := rfl

theorem toOnBytesE_ofF (a : StarkLens.GoldilocksF) :
    toOnBytesE ⟨a, 0, 0⟩ = OnBytes.ofF (toOnBytesF a) := rfl

theorem toOnBytesE_intToE (x : Int) :
    toOnBytesE (StarkLens.intToE x) = OnBytes.ofF (toOnBytesF (StarkLens.intToGoldilocks x)) := rfl

theorem toOnBytesE_add (a b : StarkLens.GoldilocksE) :
    toOnBytesE (a + b) = OnBytes.addE (toOnBytesE a) (toOnBytesE b) := by
  change OnBytes.E.mk3 (toOnBytesF (a.c0 + b.c0)) (toOnBytesF (a.c1 + b.c1))
    (toOnBytesF (a.c2 + b.c2)) =
    OnBytes.E.mk3 (OnBytes.addF (toOnBytesF a.c0) (toOnBytesF b.c0))
      (OnBytes.addF (toOnBytesF a.c1) (toOnBytesF b.c1))
      (OnBytes.addF (toOnBytesF a.c2) (toOnBytesF b.c2))
  rw [toOnBytesF_add, toOnBytesF_add, toOnBytesF_add]

theorem toOnBytesE_neg (a : StarkLens.GoldilocksE) :
    toOnBytesE (-a) = OnBytes.negE (toOnBytesE a) := by
  change OnBytes.E.mk3 (toOnBytesF (-a.c0)) (toOnBytesF (-a.c1)) (toOnBytesF (-a.c2)) =
    OnBytes.E.mk3 (OnBytes.negF (toOnBytesF a.c0)) (OnBytes.negF (toOnBytesF a.c1))
      (OnBytes.negF (toOnBytesF a.c2))
  rw [toOnBytesF_neg, toOnBytesF_neg, toOnBytesF_neg]

theorem toOnBytesE_sub (a b : StarkLens.GoldilocksE) :
    toOnBytesE (a - b) = OnBytes.subE (toOnBytesE a) (toOnBytesE b) := by
  change OnBytes.E.mk3 (toOnBytesF (a.c0 - b.c0)) (toOnBytesF (a.c1 - b.c1))
    (toOnBytesF (a.c2 - b.c2)) =
    OnBytes.E.mk3 (OnBytes.subF (toOnBytesF a.c0) (toOnBytesF b.c0))
      (OnBytes.subF (toOnBytesF a.c1) (toOnBytesF b.c1))
      (OnBytes.subF (toOnBytesF a.c2) (toOnBytesF b.c2))
  rw [toOnBytesF_sub, toOnBytesF_sub, toOnBytesF_sub]

theorem toOnBytesE_mul (a b : StarkLens.GoldilocksE) :
    toOnBytesE (a * b) = OnBytes.mulE (toOnBytesE a) (toOnBytesE b) := by
  change OnBytes.E.mk3
      (toOnBytesF (a.c0 * b.c0 + StarkLens.GoldilocksF.two * (a.c1 * b.c2 + a.c2 * b.c1)))
      (toOnBytesF (a.c0 * b.c1 + a.c1 * b.c0 + StarkLens.GoldilocksF.two * (a.c2 * b.c2)))
      (toOnBytesF (a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0)) =
    OnBytes.E.mk3
      (OnBytes.mulE0 (toOnBytesE a) (toOnBytesE b))
      (OnBytes.mulE1 (toOnBytesE a) (toOnBytesE b))
      (OnBytes.mulE2 (toOnBytesE a) (toOnBytesE b))
  have h0 : toOnBytesF (a.c0 * b.c0 + StarkLens.GoldilocksF.two * (a.c1 * b.c2 + a.c2 * b.c1)) =
      OnBytes.mulE0 (toOnBytesE a) (toOnBytesE b) := by
    rw [toOnBytesF_add, toOnBytesF_twice, toOnBytesF_add, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]
    rfl
  have h1 : toOnBytesF (a.c0 * b.c1 + a.c1 * b.c0 + StarkLens.GoldilocksF.two * (a.c2 * b.c2)) =
      OnBytes.mulE1 (toOnBytesE a) (toOnBytesE b) := by
    rw [toOnBytesF_add, toOnBytesF_add, toOnBytesF_twice, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]
    rfl
  have h2 : toOnBytesF (a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0) =
      OnBytes.mulE2 (toOnBytesE a) (toOnBytesE b) := by
    rw [toOnBytesF_add, toOnBytesF_add, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]
    rfl
  rw [h0, h1, h2]

theorem toOnBytesE_adj (a : StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.GoldilocksE.adj a) = OnBytes.adjE (toOnBytesE a) := by
  change OnBytes.E.mk3
      (toOnBytesF (a.c0 * a.c0 - StarkLens.GoldilocksF.two * (a.c1 * a.c2)))
      (toOnBytesF (StarkLens.GoldilocksF.two * (a.c2 * a.c2) - a.c0 * a.c1))
      (toOnBytesF (a.c1 * a.c1 - a.c0 * a.c2)) =
    OnBytes.E.mk3
      (OnBytes.subF (OnBytes.mulF (toOnBytesF a.c0) (toOnBytesF a.c0))
        (OnBytes.twiceF (OnBytes.mulF (toOnBytesF a.c1) (toOnBytesF a.c2))))
      (OnBytes.subF (OnBytes.twiceF (OnBytes.mulF (toOnBytesF a.c2) (toOnBytesF a.c2)))
        (OnBytes.mulF (toOnBytesF a.c0) (toOnBytesF a.c1)))
      (OnBytes.subF (OnBytes.mulF (toOnBytesF a.c1) (toOnBytesF a.c1))
        (OnBytes.mulF (toOnBytesF a.c0) (toOnBytesF a.c2)))
  rw [toOnBytesF_sub, toOnBytesF_sub, toOnBytesF_sub,
      toOnBytesF_twice, toOnBytesF_twice,
      toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]

theorem toOnBytesF_norm (a : StarkLens.GoldilocksE) :
    toOnBytesF (StarkLens.GoldilocksE.norm a) = OnBytes.normE (toOnBytesE a) := by
  unfold OnBytes.normE
  rw [← toOnBytesE_adj]
  have hcomm : StarkLens.GoldilocksE.norm a =
      a.c0 * (StarkLens.GoldilocksE.adj a).c0 +
      StarkLens.GoldilocksF.two *
        (a.c2 * (StarkLens.GoldilocksE.adj a).c1 + a.c1 * (StarkLens.GoldilocksE.adj a).c2) := by
    unfold StarkLens.GoldilocksE.norm StarkLens.GoldilocksE.adj
    rw [StarkLens.Field.add_comm (a.c1 * (a.c1 * a.c1 - a.c0 * a.c2))]
  rw [hcomm, toOnBytesF_add, toOnBytesF_twice, toOnBytesF_add,
      toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]
  rfl

theorem toOnBytesE_inv (a : StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.Field.inv a) = OnBytes.invE (toOnBytesE a) := by
  unfold OnBytes.invE OnBytes.scaleE
  rw [← toOnBytesE_adj, ← toOnBytesF_norm, ← toOnBytesF_inv]
  change OnBytes.E.mk3
      (toOnBytesF ((StarkLens.GoldilocksE.adj a).c0 *
        StarkLens.Field.inv (StarkLens.GoldilocksE.norm a)))
      (toOnBytesF ((StarkLens.GoldilocksE.adj a).c1 *
        StarkLens.Field.inv (StarkLens.GoldilocksE.norm a)))
      (toOnBytesF ((StarkLens.GoldilocksE.adj a).c2 *
        StarkLens.Field.inv (StarkLens.GoldilocksE.norm a))) =
    OnBytes.E.mk3
      (OnBytes.mulF (toOnBytesF (StarkLens.Field.inv (StarkLens.GoldilocksE.norm a)))
        (toOnBytesF (StarkLens.GoldilocksE.adj a).c0))
      (OnBytes.mulF (toOnBytesF (StarkLens.Field.inv (StarkLens.GoldilocksE.norm a)))
        (toOnBytesF (StarkLens.GoldilocksE.adj a).c1))
      (OnBytes.mulF (toOnBytesF (StarkLens.Field.inv (StarkLens.GoldilocksE.norm a)))
        (toOnBytesF (StarkLens.GoldilocksE.adj a).c2))
  rw [StarkLens.Field.mul_comm (StarkLens.GoldilocksE.adj a).c0,
      StarkLens.Field.mul_comm (StarkLens.GoldilocksE.adj a).c1,
      StarkLens.Field.mul_comm (StarkLens.GoldilocksE.adj a).c2,
      toOnBytesF_mul, toOnBytesF_mul, toOnBytesF_mul]

theorem toOnBytesE_fpow (a : StarkLens.GoldilocksE) (n : Nat) :
    toOnBytesE (StarkLens.Field.fpow a n) = OnBytes.powE (toOnBytesE a) n := by
  have hok_mul : ∀ x y : OnBytes.E, OnBytes.okE (OnBytes.mulE x y) = true := by
    intro x y
    unfold OnBytes.okE OnBytes.mulE OnBytes.mulE0 OnBytes.mulE1 OnBytes.mulE2
    unfold OnBytes.mulW0 OnBytes.mulW1 OnBytes.mulW2
    simp only [OnBytes.E.c0_mk3, OnBytes.E.c1_mk3, OnBytes.E.c2_mk3,
               Bool.and_eq_true, okF_iff_toNat_lt, OnBytes.toNat_addF]
    exact ⟨⟨Nat.mod_lt _ StarkLens.goldilocks_p_pos,
            Nat.mod_lt _ StarkLens.goldilocks_p_pos⟩,
           Nat.mod_lt _ StarkLens.goldilocks_p_pos⟩
  have hok_pow : ∀ k x e r, OnBytes.okE r = true → OnBytes.okE (OnBytes.powLoopE k x e r) = true := by
    intro k
    induction k with
    | zero => intro _ _ _ hr; exact hr
    | succ k ih =>
      intro x e r hr
      unfold OnBytes.powLoopE
      split
      · exact hr
      · apply ih
        split
        · exact hok_mul r x
        · exact hr
  have hok_powE : OnBytes.okE (OnBytes.powE (toOnBytesE a) n) = true := by
    unfold OnBytes.powE
    exact hok_pow n (toOnBytesE a) n OnBytes.oneE (by decide)
  apply OnBytes.Slice.readE_inj _ _ (okE_toOnBytesE _) hok_powE
  clear hok_powE hok_pow hok_mul
  rw [OnBytes.Slice.readE_pow]
  induction n with
  | zero =>
    rw [StarkLens.Field.fpow_zero, toOnBytesE_one, OnBytes.Slice.readE_one, pow_zero]
  | succ m ih =>
    rw [StarkLens.Field.fpow_succ, toOnBytesE_mul, OnBytes.Slice.readE_mul, ih, pow_succ]

/-! ### 3c. Algebraic Ring Isomorphisms into `Cb.Gl.F` and `Cb.Gl.E` -/

theorem toGlF_zero : toGlF 0 = 0 := rfl
theorem toGlF_one : toGlF 1 = 1 := rfl

theorem toGlF_add (a b : StarkLens.GoldilocksF) : toGlF (a + b) = toGlF a + toGlF b := by
  rw [← toF_toOnBytesF, toOnBytesF_add, OnBytes.Slice.toF_addF, toF_toOnBytesF, toF_toOnBytesF]

theorem toGlF_sub (a b : StarkLens.GoldilocksF) : toGlF (a - b) = toGlF a - toGlF b := by
  rw [← toF_toOnBytesF, toOnBytesF_sub, OnBytes.Slice.toF_subF, toF_toOnBytesF, toF_toOnBytesF]

theorem toGlF_neg (a : StarkLens.GoldilocksF) : toGlF (-a) = -toGlF a := by
  rw [← toF_toOnBytesF, toOnBytesF_neg, OnBytes.Slice.toF_negF, toF_toOnBytesF]

theorem toGlF_mul (a b : StarkLens.GoldilocksF) : toGlF (a * b) = toGlF a * toGlF b := by
  rw [← toF_toOnBytesF, toOnBytesF_mul, OnBytes.Slice.toF_mulF, toF_toOnBytesF, toF_toOnBytesF]

theorem toGlF_inv (a : StarkLens.GoldilocksF) : toGlF (StarkLens.Field.inv a) = (toGlF a)⁻¹ := by
  rw [← toF_toOnBytesF, toOnBytesF_inv, OnBytes.Slice.toF_invF, toF_toOnBytesF]

theorem toGlE_zero : toGlE 0 = 0 := by
  rw [← readE_toOnBytesE, toOnBytesE_zero, OnBytes.Slice.readE_zero]

theorem toGlE_one : toGlE 1 = 1 := by
  rw [← readE_toOnBytesE, toOnBytesE_one, OnBytes.Slice.readE_one]

theorem toGlE_add (a b : StarkLens.GoldilocksE) : toGlE (a + b) = toGlE a + toGlE b := by
  rw [← readE_toOnBytesE, toOnBytesE_add, OnBytes.Slice.readE_add,
      readE_toOnBytesE, readE_toOnBytesE]

theorem toGlE_sub (a b : StarkLens.GoldilocksE) : toGlE (a - b) = toGlE a - toGlE b := by
  rw [← readE_toOnBytesE, toOnBytesE_sub, OnBytes.Slice.readE_sub,
      readE_toOnBytesE, readE_toOnBytesE]

theorem toGlE_neg (a : StarkLens.GoldilocksE) : toGlE (-a) = -toGlE a := by
  rw [← readE_toOnBytesE, toOnBytesE_neg, OnBytes.Slice.readE_neg, readE_toOnBytesE]

theorem toGlE_mul (a b : StarkLens.GoldilocksE) : toGlE (a * b) = toGlE a * toGlE b := by
  rw [← readE_toOnBytesE, toOnBytesE_mul, OnBytes.Slice.readE_mul,
      readE_toOnBytesE, readE_toOnBytesE]

theorem toGlE_inv (a : StarkLens.GoldilocksE) : toGlE (StarkLens.Field.inv a) = (toGlE a)⁻¹ := by
  rw [← readE_toOnBytesE, toOnBytesE_inv, OnBytes.Slice.readE_inv, readE_toOnBytesE]

/-! ## 4. Multilinear `eq` & `mle` Operations on `OnBytes.E` + Exact Transfer -/

/-- Exact integer-to-`OnBytes.E` embedding matching `mi_from_i64` (`plan_rounds.h:334`). -/
def intToOnBytesE (x : Int) : OnBytes.E :=
  toOnBytesE (StarkLens.intToE x)

theorem okE_intToOnBytesE (x : Int) : OnBytes.okE (intToOnBytesE x) = true :=
  okE_toOnBytesE _

/-- Sum `f 0 + ... + f (n - 1)` directly using `OnBytes.addE` and `OnBytes.zeroE`. -/
def sumOnBytesE (f : Nat → OnBytes.E) : Nat → OnBytes.E
  | 0 => OnBytes.zeroE
  | n + 1 => OnBytes.addE (sumOnBytesE f n) (f n)

theorem toOnBytesE_sumField (f : Nat → StarkLens.GoldilocksE) (n : Nat) :
    toOnBytesE (StarkLens.sumField f n) = sumOnBytesE (fun i => toOnBytesE (f i)) n := by
  induction n with
  | zero => exact toOnBytesE_zero
  | succ k ih =>
    simp only [StarkLens.sumField, sumOnBytesE]
    rw [toOnBytesE_add, ih]

/-- Single-bit multilinear equality factor over `OnBytes.E`. -/
def eqBitOnBytesE (z : OnBytes.E) (b : Bool) : OnBytes.E :=
  if b then z else OnBytes.subE OnBytes.oneE z

/-- Multilinear Lagrange basis `eq(z, x)` over `OnBytes.E`. -/
def eqVecOnBytesE : {n : Nat} → (Fin n → OnBytes.E) → (Fin n → Bool) → OnBytes.E
  | 0, _, _ => OnBytes.oneE
  | _ + 1, z, x =>
    OnBytes.mulE
      (eqBitOnBytesE (z ⟨0, Nat.zero_lt_succ _⟩) (x ⟨0, Nat.zero_lt_succ _⟩))
      (eqVecOnBytesE (StarkLens.vecTail z) (StarkLens.vecTail x))

theorem toOnBytesE_eqVec :
    ∀ {n : Nat} (z : Fin n → StarkLens.GoldilocksE) (x : Fin n → Bool),
      toOnBytesE (StarkLens.eqVec z x) = eqVecOnBytesE (fun i => toOnBytesE (z i)) x
  | 0, _, _ => toOnBytesE_one
  | k + 1, z, x => by
    simp only [StarkLens.eqVec, eqVecOnBytesE]
    rw [toOnBytesE_mul]
    congr 1
    · unfold StarkLens.eqBit eqBitOnBytesE
      cases x ⟨0, Nat.zero_lt_succ k⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, toOnBytesE_sub, toOnBytesE_one]
      · simp only [↓reduceIte]
    · exact toOnBytesE_eqVec (StarkLens.vecTail z) (StarkLens.vecTail x)

private lemma eqW_append (l₁ l₂ : List OnBytes.E) (j : Nat) :
    OnBytes.Slice.eqW (l₁ ++ l₂).length (OnBytes.Slice.readL (l₁ ++ l₂)) j =
      OnBytes.Slice.eqW l₁.length (OnBytes.Slice.readL l₁) j *
        OnBytes.Slice.eqW l₂.length (OnBytes.Slice.readL l₂) (j / 2 ^ l₁.length) := by
  induction l₁ generalizing j with
  | nil => simp [OnBytes.Slice.eqW_zero]
  | cons a t ih =>
    simp only [List.cons_append, List.length_cons]
    rw [OnBytes.Slice.eqW_succ', OnBytes.Slice.eqW_succ']
    have h1 : (fun i => OnBytes.Slice.readL (a :: (t ++ l₂)) (i + 1)) =
        OnBytes.Slice.readL (t ++ l₂) := rfl
    have h2 : (fun i => OnBytes.Slice.readL (a :: t) (i + 1)) =
        OnBytes.Slice.readL t := rfl
    rw [h1, h2, OnBytes.Slice.readL_cons_zero, OnBytes.Slice.readL_cons_zero, ih (j / 2),
        mul_assoc]
    congr 2
    rw [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm]

private lemma eqW_mod (l : List OnBytes.E) :
    ∀ (j : Nat), OnBytes.Slice.eqW l.length (OnBytes.Slice.readL l) j =
      OnBytes.Slice.eqW l.length (OnBytes.Slice.readL l) (j % 2 ^ l.length) := by
  induction l with
  | nil => intro j; simp [OnBytes.Slice.eqW_zero]
  | cons a t ih =>
    intro j
    simp only [List.length_cons]
    rw [OnBytes.Slice.eqW_succ', OnBytes.Slice.eqW_succ']
    have h1 : (fun i => OnBytes.Slice.readL (a :: t) (i + 1)) = OnBytes.Slice.readL t := rfl
    rw [h1]
    have hpow : 2 ^ (t.length + 1) = 2 * 2 ^ t.length := by rw [Nat.pow_succ, Nat.mul_comm]
    have hbit : (j % 2 ^ (t.length + 1)).testBit 0 = j.testBit 0 := by
      rw [Nat.testBit_zero, Nat.testBit_zero, hpow]
      have hmod2 : (j % (2 * 2 ^ t.length)) % 2 = j % 2 :=
        Nat.mod_mod_of_dvd j (Nat.dvd_mul_right 2 _)
      rw [hmod2]
    have hdiv : (j % 2 ^ (t.length + 1)) / 2 = (j / 2) % 2 ^ t.length := by
      rw [hpow, Nat.mod_mul_right_div_self]
    rw [hbit, hdiv, ← ih (j / 2)]

/-- Exact tie between `eqVecOnBytesE` and upstream `OnBytes.eqIndex` (`OnBytes/Field/Mle.lean:41`):
`StarkLens.boolVecToFin` packs `x ⟨0⟩` at the MSB (`2^(n-1)`), whereas `OnBytes.eqIndex` reads
`j % 2` (LSB) at list head, so `eqVecOnBytesE z x` matches `OnBytes.eqIndex (List.ofFn z).reverse`
at `(StarkLens.boolVecToFin x).val` identically in `Cb.Gl.E`! -/
theorem readE_eqVecOnBytesE_eq_eqIndex :
    ∀ (n : Nat) (z : Fin n → OnBytes.E) (x : Fin n → Bool),
      OnBytes.Slice.readE (eqVecOnBytesE z x) =
        OnBytes.Slice.readE (OnBytes.eqIndex (List.ofFn z).reverse (StarkLens.boolVecToFin x).val)
  | 0, z, x => by
    rw [OnBytes.Slice.readE_eqIndex]
    simp [eqVecOnBytesE, OnBytes.Slice.readE_one, OnBytes.Slice.eqW_zero]
  | k + 1, z, x => by
    rw [OnBytes.Slice.readE_eqIndex]
    have hcons : List.ofFn z = z ⟨0, Nat.zero_lt_succ k⟩ :: List.ofFn (StarkLens.vecTail z) := by
      rw [List.ofFn_succ]; rfl
    have hrev : (List.ofFn z).reverse =
        (List.ofFn (StarkLens.vecTail z)).reverse ++ [z ⟨0, Nat.zero_lt_succ k⟩] := by
      rw [hcons, List.reverse_cons]
    have hlen : ((List.ofFn (StarkLens.vecTail z)).reverse).length = k := by simp
    have hval : (StarkLens.boolVecToFin x).val =
        (if x ⟨0, Nat.zero_lt_succ k⟩ = true then 2 ^ k else 0) +
          (StarkLens.boolVecToFin (StarkLens.vecTail x)).val := rfl
    have hlt : (StarkLens.boolVecToFin (StarkLens.vecTail x)).val < 2 ^ k :=
      (StarkLens.boolVecToFin (StarkLens.vecTail x)).isLt
    have hmod : (StarkLens.boolVecToFin x).val % 2 ^ k =
        (StarkLens.boolVecToFin (StarkLens.vecTail x)).val := by
      rw [hval]
      cases x ⟨0, Nat.zero_lt_succ k⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.mod_eq_of_lt hlt]
      · simp only [↓reduceIte, Nat.add_mod, Nat.mod_self, Nat.zero_add, Nat.mod_eq_of_lt hlt]
    have hdiv : (StarkLens.boolVecToFin x).val / 2 ^ k =
        if x ⟨0, Nat.zero_lt_succ k⟩ = true then 1 else 0 := by
      rw [hval]
      have hpos : 0 < 2 ^ k := Nat.pow_pos (by decide)
      cases x ⟨0, Nat.zero_lt_succ k⟩
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.div_eq_of_lt hlt]
      · simp only [↓reduceIte]
        rw [Nat.add_div_left _ hpos, Nat.div_eq_of_lt hlt, Nat.add_zero]
    rw [hrev, eqW_append]
    rw [eqW_mod (List.ofFn (StarkLens.vecTail z)).reverse, hlen, hdiv, hmod]
    simp only [eqVecOnBytesE, OnBytes.Slice.readE_mul]
    have ih := readE_eqVecOnBytesE_eq_eqIndex k (StarkLens.vecTail z) (StarkLens.vecTail x)
    rw [OnBytes.Slice.readE_eqIndex, hlen] at ih
    rw [ih, mul_comm]
    congr 1
    rw [List.length_singleton, OnBytes.Slice.eqW_succ', OnBytes.Slice.eqW_zero, mul_one,
        OnBytes.Slice.readL_cons_zero]
    cases hx0 : x ⟨0, Nat.zero_lt_succ k⟩
    · simp only [Bool.false_eq_true, ↓reduceIte, eqBitOnBytesE, OnBytes.Slice.readE_sub,
                 OnBytes.Slice.readE_one, Nat.testBit_zero]
      rfl
    · simp only [↓reduceIte, eqBitOnBytesE, Nat.testBit_zero]
      rfl

/-- Multilinear extension `mle` evaluated directly in `OnBytes.E`. -/
def mleOnBytesE : (n : Nat) → ((Fin n → Bool) → OnBytes.E) → (Fin n → OnBytes.E) → OnBytes.E
  | 0, f, _ => f Fin.elim0
  | n + 1, f, z =>
    OnBytes.addE
      (OnBytes.mulE (OnBytes.subE OnBytes.oneE (z ⟨0, Nat.zero_lt_succ n⟩))
        (mleOnBytesE n (fun rest => f (StarkLens.vecCons false rest)) (StarkLens.vecTail z)))
      (OnBytes.mulE (z ⟨0, Nat.zero_lt_succ n⟩)
        (mleOnBytesE n (fun rest => f (StarkLens.vecCons true rest)) (StarkLens.vecTail z)))

theorem toOnBytesE_mle :
    ∀ (n : Nat) (f : (Fin n → Bool) → StarkLens.GoldilocksE) (z : Fin n → StarkLens.GoldilocksE),
      toOnBytesE (StarkLens.mle n f z) =
        mleOnBytesE n (fun x => toOnBytesE (f x)) (fun i => toOnBytesE (z i))
  | 0, f, z => by
    rw [StarkLens.mle_zero]
    rfl
  | k + 1, f, z => by
    rw [StarkLens.mle_succ]
    simp only [mleOnBytesE]
    rw [toOnBytesE_add, toOnBytesE_mul, toOnBytesE_mul, toOnBytesE_sub, toOnBytesE_one,
        toOnBytesE_mle k _ (StarkLens.vecTail z), toOnBytesE_mle k _ (StarkLens.vecTail z)]
    rfl

/-- Batch power sum `∑_{m < R} γ^m * f m` directly in `OnBytes.E`. -/
def batchSumPowOnBytesE : (R : Nat) → (Fin R → OnBytes.E) → OnBytes.E → OnBytes.E
  | 0, _, _ => OnBytes.zeroE
  | R + 1, f, γ =>
    OnBytes.addE
      (batchSumPowOnBytesE R (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) γ)
      (OnBytes.mulE (OnBytes.powE γ R) (f ⟨R, Nat.lt_succ_self R⟩))

theorem toOnBytesE_batchSumPow :
    ∀ (R : Nat) (f : Fin R → StarkLens.GoldilocksE) (γ : StarkLens.GoldilocksE),
      toOnBytesE (StarkLens.batchSumPow R f γ) =
        batchSumPowOnBytesE R (fun i => toOnBytesE (f i)) (toOnBytesE γ)
  | 0, _, _ => toOnBytesE_zero
  | k + 1, f, γ => by
    simp only [StarkLens.batchSumPow, batchSumPowOnBytesE]
    rw [toOnBytesE_add, toOnBytesE_mul, toOnBytesE_fpow, toOnBytesE_batchSumPow k _ γ]

/-! ## 5. Direct `OnBytes.E` Formulation of `MI_TAP` & `MI_STEER` Claims -/

/-- `MI_TAP` dense LHS directly in `OnBytes.E`. -/
def onBytesTapDenseLhs (lt D R : Nat) (V wire : Nat → Nat → Int)
    (γ : OnBytes.E) (z : Fin lt → OnBytes.E) : OnBytes.E :=
  sumOnBytesE (fun j =>
    OnBytes.mulE
      (batchSumPowOnBytesE R (fun m => intToOnBytesE (V m.val j)) γ)
      (mleOnBytesE lt (fun x => intToOnBytesE (wire (StarkLens.boolVecToFin x).val j)) z)) D

/-- `MI_TAP` sparse LHS directly in `OnBytes.E`. -/
def onBytesTapSparseLhs (lt D R : Nat) (idx : Fin R → Fin D) (wire : Nat → Nat → Int)
    (γ : OnBytes.E) (z : Fin lt → OnBytes.E) : OnBytes.E :=
  onBytesTapDenseLhs lt D R (StarkLens.sparseToDenseNat idx) wire γ z

/-- `MI_TAP` unified basis LHS directly in `OnBytes.E`. -/
def onBytesTapBasisLhs {R D : Nat} (basis : StarkLens.TapBasisInt R D) (lt : Nat)
    (wire : Nat → Nat → Int) (γ : OnBytes.E) (z : Fin lt → OnBytes.E) : OnBytes.E :=
  match basis with
  | .dense V _ => onBytesTapDenseLhs lt D R V wire γ z
  | .sparse idx => onBytesTapSparseLhs lt D R idx wire γ z

/-- `MI_TAP` folded public-coordinate RHS directly in `OnBytes.E`. -/
def onBytesTapRhs (lt R : Nat) (C_pub : Nat → Nat → Int)
    (γ : OnBytes.E) (z : Fin lt → OnBytes.E) : OnBytes.E :=
  batchSumPowOnBytesE R
    (fun m => mleOnBytesE lt (fun x => intToOnBytesE (C_pub (StarkLens.boolVecToFin x).val m.val)) z)
    γ

/-- `MI_STEER` feature equality table `ew` directly in `OnBytes.E` (`eq(zj, j)` for `j < 2^lJ`). -/
def onBytesSteerEw (lJ : Nat) (zj : Fin lJ → OnBytes.E) (j : Nat) : OnBytes.E :=
  if hj : j < 2 ^ lJ then
    eqVecOnBytesE zj (StarkLens.finToBoolVec ⟨j, hj⟩)
  else
    OnBytes.zeroE

/-- `MI_STEER` 2D dense residual delta evaluation directly in `OnBytes.E`. -/
def onBytesSteerDenseEval2D (lt d : Nat) (Delta : Nat → Nat → Int)
    (zt : Fin lt → OnBytes.E) (ew : Nat → OnBytes.E) : OnBytes.E :=
  sumOnBytesE (fun j =>
    OnBytes.mulE (ew j)
      (mleOnBytesE lt (fun x => intToOnBytesE (Delta (StarkLens.boolVecToFin x).val j)) zt)) d

/-- `MI_STEER` factored rank-1 residual delta evaluation `W_time(zt) * U_feat(ew)` in `OnBytes.E`. -/
def onBytesSteerRank1Dense (lt d : Nat) (w u : Nat → Int)
    (zt : Fin lt → OnBytes.E) (ew : Nat → OnBytes.E) : OnBytes.E :=
  OnBytes.mulE
    (mleOnBytesE lt (fun x => intToOnBytesE (w (StarkLens.boolVecToFin x).val)) zt)
    (sumOnBytesE (fun j => OnBytes.mulE (ew j) (intToOnBytesE (u j))) d)

private lemma sumOnBytesE_congr {f g : Nat → OnBytes.E} {n : Nat}
    (h : ∀ i, i < n → f i = g i) : sumOnBytesE f n = sumOnBytesE g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumOnBytesE]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

private lemma batchSumPowOnBytesE_congr {R : Nat} {f g : Fin R → OnBytes.E} {γ : OnBytes.E}
    (h : ∀ i : Fin R, f i = g i) : batchSumPowOnBytesE R f γ = batchSumPowOnBytesE R g γ := by
  induction R with
  | zero => rfl
  | succ k ih =>
    simp only [batchSumPowOnBytesE]
    rw [ih (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), h ⟨k, Nat.lt_succ_self k⟩]

theorem toOnBytesE_tapLhsDenseInt (lt D R : Nat) (V wire : Nat → Nat → Int)
    (γ : StarkLens.GoldilocksE) (z : Fin lt → StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.tapLhsDenseInt lt D R V wire γ z) =
      onBytesTapDenseLhs lt D R V wire (toOnBytesE γ) (fun i => toOnBytesE (z i)) := by
  unfold StarkLens.tapLhsDenseInt StarkLens.jspaceLhsInt StarkLens.jspaceLhs
    StarkLens.jspaceFoldedWeight onBytesTapDenseLhs
  rw [toOnBytesE_sumField]
  apply sumOnBytesE_congr
  intro j _
  rw [toOnBytesE_mul, toOnBytesE_batchSumPow, toOnBytesE_mle]
  rfl

theorem toOnBytesE_tapLhsSparseInt (lt D R : Nat) (idx : Fin R → Fin D) (wire : Nat → Nat → Int)
    (γ : StarkLens.GoldilocksE) (z : Fin lt → StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.tapLhsSparseInt lt D R idx wire γ z) =
      onBytesTapSparseLhs lt D R idx wire (toOnBytesE γ) (fun i => toOnBytesE (z i)) := by
  rw [StarkLens.tap_lhs_sparse_int_eq_dense_int]
  exact toOnBytesE_tapLhsDenseInt lt D R (StarkLens.sparseToDenseNat idx) wire γ z

theorem toOnBytesE_tapBasisLhsInt {R D : Nat} (basis : StarkLens.TapBasisInt R D) (lt : Nat)
    (wire : Nat → Nat → Int) (γ : StarkLens.GoldilocksE) (z : Fin lt → StarkLens.GoldilocksE) :
    toOnBytesE (basis.lhsInt lt wire γ z) =
      onBytesTapBasisLhs basis lt wire (toOnBytesE γ) (fun i => toOnBytesE (z i)) := by
  cases basis with
  | dense V S_v => exact toOnBytesE_tapLhsDenseInt lt D R V wire γ z
  | sparse idx => exact toOnBytesE_tapLhsSparseInt lt D R idx wire γ z

theorem toOnBytesE_tapRhsInt (lt R : Nat) (C_pub : Nat → Nat → Int)
    (γ : StarkLens.GoldilocksE) (z : Fin lt → StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.tapRhsInt lt R C_pub γ z) =
      onBytesTapRhs lt R C_pub (toOnBytesE γ) (fun i => toOnBytesE (z i)) := by
  unfold StarkLens.tapRhsInt StarkLens.jspaceRhsInt StarkLens.jspaceRhs onBytesTapRhs
  rw [toOnBytesE_batchSumPow]
  apply batchSumPowOnBytesE_congr
  intro m
  rw [toOnBytesE_mle]
  rfl

theorem toOnBytesE_steerEw (lJ : Nat) (zj : Fin lJ → StarkLens.GoldilocksE) (j : Nat) :
    toOnBytesE (StarkLens.steerEw lJ zj j) = onBytesSteerEw lJ (fun i => toOnBytesE (zj i)) j := by
  unfold StarkLens.steerEw onBytesSteerEw
  split
  · exact toOnBytesE_eqVec zj _
  · exact toOnBytesE_zero

theorem toOnBytesE_steerDenseEval2DInt (lt d : Nat) (Delta : Nat → Nat → Int)
    (zt : Fin lt → StarkLens.GoldilocksE) (ew : Nat → StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.steerDenseEval2DInt lt d Delta zt ew) =
      onBytesSteerDenseEval2D lt d Delta (fun i => toOnBytesE (zt i)) (fun j => toOnBytesE (ew j)) := by
  unfold StarkLens.steerDenseEval2DInt StarkLens.steerDenseEval2D onBytesSteerDenseEval2D
  rw [toOnBytesE_sumField]
  apply sumOnBytesE_congr
  intro j _
  rw [toOnBytesE_mul, toOnBytesE_mle]
  rfl

theorem toOnBytesE_steerRank1DenseInt (lt d : Nat) (w u : Nat → Int)
    (zt : Fin lt → StarkLens.GoldilocksE) (ew : Nat → StarkLens.GoldilocksE) :
    toOnBytesE (StarkLens.steerRank1DenseInt lt d w u zt ew) =
      onBytesSteerRank1Dense lt d w u (fun i => toOnBytesE (zt i)) (fun j => toOnBytesE (ew j)) := by
  unfold StarkLens.steerRank1DenseInt StarkLens.steerWTime StarkLens.steerUFeatDense
    onBytesSteerRank1Dense
  rw [toOnBytesE_mul, toOnBytesE_mle, toOnBytesE_sumField]
  have hsum : sumOnBytesE (fun i => toOnBytesE (ew i * StarkLens.intToE (u i))) d =
      sumOnBytesE (fun j => OnBytes.mulE (toOnBytesE (ew j)) (intToOnBytesE (u j))) d := by
    apply sumOnBytesE_congr
    intro j _
    rw [toOnBytesE_mul]
    rfl
  rw [hsum]
  rfl

/-! ## 6. Direct Schwartz–Zippel Soundness Transfers onto Canonical `OnBytes.E` -/

/-- Symbolic list of all `p^3` canonical `OnBytes.E` elements (`okE e = true`), matching
`StarkLens.GoldilocksE.allElems` 1-to-1 via `toOnBytesE`. -/
def allCanonicalE : List OnBytes.E :=
  StarkLens.GoldilocksE.allElems.map toOnBytesE

theorem allCanonicalE_length : allCanonicalE.length = StarkLens.GOLDILOCKS_P ^ 3 := by
  unfold allCanonicalE
  rw [List.length_map, StarkLens.GoldilocksE.allElems_length]

theorem allCanonicalE_okE {e : OnBytes.E} (he : e ∈ allCanonicalE) : OnBytes.okE e = true := by
  unfold allCanonicalE at he
  rcases List.mem_map.mp he with ⟨x, _, rfl⟩
  exact okE_toOnBytesE x

theorem allCanonicalE_complete {e : OnBytes.E} (he : OnBytes.okE e = true) :
    e ∈ allCanonicalE := by
  unfold allCanonicalE
  rw [List.mem_map]
  exact ⟨ofOnBytesE e, StarkLens.GoldilocksE.allElems_complete _, toOnBytesE_ofOnBytesE he⟩

/-- All `(p^3)^n` canonical tuples in `OnBytes.E^n`. -/
def allCanonicalTuplesE (n : Nat) : List (Fin n → OnBytes.E) :=
  (StarkLens.allTuples StarkLens.GoldilocksE n).map (fun z i => toOnBytesE (z i))

theorem allCanonicalTuplesE_length (n : Nat) :
    (allCanonicalTuplesE n).length = (StarkLens.GOLDILOCKS_P ^ 3) ^ n := by
  unfold allCanonicalTuplesE
  rw [List.length_map, StarkLens.allTuples_length, StarkLens.GoldilocksE.fieldCard_GoldilocksE]

/-- `allCanonicalE` is duplicate-free (zero double-counting of canonical `OnBytes.E` words). -/
theorem allCanonicalE_nodup : allCanonicalE.Nodup :=
  List.Nodup.map toOnBytesE_injective StarkLens.GoldilocksE.allElems_nodup

private lemma allTuples_nodup_local (n : Nat) :
    (StarkLens.allTuples StarkLens.GoldilocksE n).Nodup := by
  induction n with
  | zero => simp [StarkLens.allTuples]
  | succ k ih =>
    unfold StarkLens.allTuples
    rw [List.nodup_flatMap]
    refine ⟨?_, ?_⟩
    · intro u _
      refine List.Nodup.map ?_ StarkLens.GoldilocksE.allElems_nodup
      intro a b h
      have h0 := congrFun h ⟨0, Nat.zero_lt_succ k⟩
      simpa [StarkLens.vecCons] using h0
    · refine List.Pairwise.imp_of_mem ?_ ih
      intro u v _ _ hne
      rw [Function.onFun, List.disjoint_left]
      intro z hzu hzv
      rcases List.mem_map.mp hzu with ⟨a, _, rfl⟩
      rcases List.mem_map.mp hzv with ⟨b, _, heq⟩
      apply hne
      funext i
      have hi := congrFun heq i.succ
      simpa [StarkLens.vecCons] using hi.symm

/-- `allCanonicalTuplesE n` is duplicate-free (exact bijection onto `(OnBytes.E)^n`). -/
theorem allCanonicalTuplesE_nodup (n : Nat) : (allCanonicalTuplesE n).Nodup := by
  refine List.Nodup.map ?_ (allTuples_nodup_local n)
  intro a b h
  funext i
  exact toOnBytesE_injective (congrFun h i)

/-- Exact cheating tuple count over canonical `OnBytes.E^n`. -/
def countOnBytesTuplePred (n : Nat) (p : (Fin n → OnBytes.E) → Prop) [DecidablePred p] : Nat :=
  ((allCanonicalTuplesE n).filter (fun z => decide (p z))).length

/-- Exact cheating pair count over canonical `OnBytes.E × OnBytes.E^lt` (`γ` first, then `z`). -/
def countOnBytesPairGammaFirst (lt : Nat) (p : OnBytes.E → (Fin lt → OnBytes.E) → Prop)
    [∀ γ, DecidablePred (p γ)] : Nat :=
  (allCanonicalE.map (fun γ => countOnBytesTuplePred lt (p γ))).sum

/-- Exact cheating triple count over shared-`zt` domain `OnBytes.E × OnBytes.E^lt × OnBytes.E^lJ`. -/
def countOnBytesSharedZtPred (lt lJ : Nat)
    (p : OnBytes.E → (Fin lt → OnBytes.E) → (Fin lJ → OnBytes.E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)] : Nat :=
  (allCanonicalE.map (fun γ =>
    ((allCanonicalTuplesE lt).map (fun zt =>
      countOnBytesTuplePred lJ (fun zj => p γ zt zj))).sum)).sum

private lemma countOnBytesTuplePred_eq_goldilocks (n : Nat)
    (p : (Fin n → OnBytes.E) → Prop) [dp : DecidablePred p]
    (q : (Fin n → StarkLens.GoldilocksE) → Prop) [dq : DecidablePred q]
    (h : ∀ z, p (fun i => toOnBytesE (z i)) ↔ q z) :
    countOnBytesTuplePred n p = StarkLens.countTuplePred n q := by
  unfold countOnBytesTuplePred allCanonicalTuplesE StarkLens.countTuplePred
  rw [List.filter_map, List.length_map]
  have hflt : (StarkLens.allTuples StarkLens.GoldilocksE n).filter
        ((fun z => decide (p z)) ∘ (fun z i => toOnBytesE (z i))) =
      (StarkLens.allTuples StarkLens.GoldilocksE n).filter (fun z => decide (q z)) := by
    apply List.filter_congr
    intro z _
    simp only [Function.comp_apply]
    cases dp (fun i => toOnBytesE (z i)) with
    | isTrue hp =>
      cases dq z with
      | isTrue _ => rfl
      | isFalse hnq => exact absurd ((h z).mp hp) hnq
    | isFalse hnp =>
      cases dq z with
      | isTrue hq => exact absurd ((h z).mpr hq) hnp
      | isFalse _ => rfl
  exact congrArg List.length hflt

private lemma countOnBytesPairGammaFirst_eq_goldilocks (lt : Nat)
    (p : OnBytes.E → (Fin lt → OnBytes.E) → Prop) [∀ γ, DecidablePred (p γ)]
    (q : StarkLens.GoldilocksE → (Fin lt → StarkLens.GoldilocksE) → Prop) [∀ γ, DecidablePred (q γ)]
    (h : ∀ γ z, p (toOnBytesE γ) (fun i => toOnBytesE (z i)) ↔ q γ z) :
    countOnBytesPairGammaFirst lt p = StarkLens.countPairPredGammaFirst lt q := by
  unfold countOnBytesPairGammaFirst allCanonicalE StarkLens.countPairPredGammaFirst
  rw [List.map_map]
  have hmap : StarkLens.GoldilocksE.allElems.map
        ((fun γ => countOnBytesTuplePred lt (p γ)) ∘ toOnBytesE) =
      StarkLens.GoldilocksE.allElems.map (fun γ => StarkLens.countTuplePred lt (q γ)) := by
    apply List.map_congr_left
    intro γ _
    exact countOnBytesTuplePred_eq_goldilocks lt (p (toOnBytesE γ)) (q γ) (h γ)
  exact congrArg List.sum hmap

private lemma countOnBytesSharedZtPred_eq_goldilocks (lt lJ : Nat)
    (p : OnBytes.E → (Fin lt → OnBytes.E) → (Fin lJ → OnBytes.E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)]
    (q : StarkLens.GoldilocksE → (Fin lt → StarkLens.GoldilocksE) → (Fin lJ → StarkLens.GoldilocksE) → Prop)
    [∀ γ zt, DecidablePred (q γ zt)]
    (h : ∀ γ zt zj,
      p (toOnBytesE γ) (fun i => toOnBytesE (zt i)) (fun i => toOnBytesE (zj i)) ↔ q γ zt zj) :
    countOnBytesSharedZtPred lt lJ p = StarkLens.countSharedZtPred lt lJ q := by
  unfold countOnBytesSharedZtPred allCanonicalE allCanonicalTuplesE StarkLens.countSharedZtPred
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro γ _
  simp only [Function.comp_apply, List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro zt _
  exact countOnBytesTuplePred_eq_goldilocks lJ _ _ (h γ zt)

/-- **Transferred Theorem 1 (`tap_dense_soundness_OnBytesE`):**
`MI_TAP` dense Schwartz–Zippel soundness transferred directly onto upstream `OnBytes.E`!
If ANY `(t*, m*)` is forged (`C_pub ≠ C_true`), then at most `(lt + R - 1) * (p^3)^lt`
canonical challenge pairs `(γ, z) ∈ OnBytes.E × OnBytes.E^lt` out of `(p^3)^(lt + 1)` pass! -/
theorem tap_dense_soundness_OnBytesE
    (lt site_dim R S_v max_abs_wire : Nat)
    (V wire C_pub : Nat → Nat → Int)
    (hcap : StarkLens.tapBMax site_dim S_v max_abs_wire ≤ StarkLens.MI_TAP_MAX_BMAX)
    (hV : ∀ m : Fin R, ∀ j, j < site_dim → -(S_v : Int) ≤ V m.val j ∧ V m.val j ≤ (S_v : Int))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(StarkLens.tapBMax site_dim S_v max_abs_wire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (StarkLens.tapBMax site_dim S_v max_abs_wire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ StarkLens.tapCoordTrueDense site_dim V wire tStar.val mStar.val) :
    countOnBytesPairGammaFirst lt (fun γ z =>
      onBytesTapDenseLhs lt site_dim R V wire γ z = onBytesTapRhs lt R C_pub γ z) ≤
      (lt + R - 1) * (StarkLens.GOLDILOCKS_P ^ 3) ^ lt := by
  rw [countOnBytesPairGammaFirst_eq_goldilocks lt _
    (fun γ z => StarkLens.tapLhsDenseInt lt site_dim R V wire γ z =
                StarkLens.tapRhsInt lt R C_pub γ z)]
  · exact (StarkLens.tap_dense_soundness_GoldilocksE lt site_dim R S_v max_abs_wire
      V wire C_pub hcap hV hw hpub hforge).1
  · intro γ z
    rw [← toOnBytesE_tapLhsDenseInt, ← toOnBytesE_tapRhsInt]
    exact ⟨fun h => toOnBytesE_injective h, fun h => congrArg toOnBytesE h⟩

/-- **Transferred Theorem 2 (`tap_sparse_soundness_OnBytesE`):**
`MI_TAP` sparse Schwartz–Zippel soundness transferred directly onto upstream `OnBytes.E`! -/
theorem tap_sparse_soundness_OnBytesE
    (lt site_dim R max_abs_wire : Nat)
    (idx : Fin R → Fin site_dim) (wire C_pub : Nat → Nat → Int)
    (hcap : StarkLens.tapBMax site_dim 1 max_abs_wire ≤ StarkLens.MI_TAP_MAX_BMAX)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(StarkLens.tapBMax site_dim 1 max_abs_wire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (StarkLens.tapBMax site_dim 1 max_abs_wire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ StarkLens.tapCoordTrueSparse idx wire tStar.val mStar) :
    countOnBytesPairGammaFirst lt (fun γ z =>
      onBytesTapSparseLhs lt site_dim R idx wire γ z = onBytesTapRhs lt R C_pub γ z) ≤
      (lt + R - 1) * (StarkLens.GOLDILOCKS_P ^ 3) ^ lt := by
  rw [countOnBytesPairGammaFirst_eq_goldilocks lt _
    (fun γ z => StarkLens.tapLhsSparseInt lt site_dim R idx wire γ z =
                StarkLens.tapRhsInt lt R C_pub γ z)]
  · exact (StarkLens.tap_sparse_soundness_GoldilocksE lt site_dim R max_abs_wire
      idx wire C_pub hcap hw hpub hforge).1
  · intro γ z
    rw [← toOnBytesE_tapLhsSparseInt, ← toOnBytesE_tapRhsInt]
    exact ⟨fun h => toOnBytesE_injective h, fun h => congrArg toOnBytesE h⟩

private lemma vecSplitRight_map {α β : Type} (f : α → β) :
    ∀ (a b : Nat) (z : Fin (b + a) → α),
      StarkLens.vecSplitRight (a := a) (b := b) (fun i => f (z i)) =
        fun i => f (StarkLens.vecSplitRight (a := a) (b := b) z i)
  | 0, _, _ => rfl
  | a + 1, b, z => vecSplitRight_map f a b (StarkLens.vecTail z)

private lemma vecSplitLeft_map {α β : Type} (f : α → β) :
    ∀ (a b : Nat) (z : Fin (b + a) → α),
      StarkLens.vecSplitLeft (a := a) (b := b) (fun i => f (z i)) =
        fun i => f (StarkLens.vecSplitLeft (a := a) (b := b) z i)
  | 0, _, _ => by funext i; exact Fin.elim0 i
  | a + 1, b, z => by
    funext ⟨k, hk⟩
    cases k with
    | zero => rfl
    | succ k' =>
      change StarkLens.vecSplitLeft (a := a) (b := b)
          (fun i => f (StarkLens.vecTail z i)) ⟨k', Nat.lt_of_succ_lt_succ hk⟩ =
        f (StarkLens.vecSplitLeft (a := a) (b := b) (StarkLens.vecTail z) ⟨k', Nat.lt_of_succ_lt_succ hk⟩)
      rw [vecSplitLeft_map f a b (StarkLens.vecTail z)]

/-- **Transferred Theorem 3 (`steer_residual_soundness_OnBytesE`):**
`MI_STEER` 2D residual delta Schwartz–Zippel soundness transferred directly onto upstream `OnBytes.E`! -/
theorem steer_residual_soundness_OnBytesE
    (lt lJ d : Nat) (hd : d ≤ 2 ^ lJ)
    (Delta_prov Delta_true : Nat → Nat → Int)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (htrue : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
      Delta_prov tStar.val jStar.val ≠ Delta_true tStar.val jStar.val) :
    countOnBytesTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → OnBytes.E =>
      let zt := StarkLens.vecSplitRight (a := lJ) (b := lt) z
      let ew := onBytesSteerEw lJ (StarkLens.vecSplitLeft (a := lJ) (b := lt) z)
      onBytesSteerDenseEval2D lt d Delta_prov zt ew =
      onBytesSteerDenseEval2D lt d Delta_true zt ew) ≤
      (lt + lJ) * (StarkLens.GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  rw [countOnBytesTuplePred_eq_goldilocks (lt + lJ) _
    (fun z : Fin (lt + lJ) → StarkLens.GoldilocksE =>
      let zt := StarkLens.vecSplitRight (a := lJ) (b := lt) z
      let ew := StarkLens.steerEw lJ (StarkLens.vecSplitLeft (a := lJ) (b := lt) z)
      StarkLens.steerDenseEval2DInt lt d Delta_prov zt ew =
      StarkLens.steerDenseEval2DInt lt d Delta_true zt ew)]
  · exact StarkLens.steer_residual_soundness_GoldilocksE lt lJ d hd
      Delta_prov Delta_true hprov htrue hforge
  · intro z
    have hsplitR := vecSplitRight_map toOnBytesE lJ lt z
    have hsplitL := vecSplitLeft_map toOnBytesE lJ lt z
    have hew : onBytesSteerEw lJ (fun i => toOnBytesE (StarkLens.vecSplitLeft (a := lJ) (b := lt) z i)) =
        fun j => toOnBytesE (StarkLens.steerEw lJ (StarkLens.vecSplitLeft (a := lJ) (b := lt) z) j) := by
      funext j; exact (toOnBytesE_steerEw lJ _ j).symm
    dsimp only
    rw [hsplitR, hsplitL, hew, ← toOnBytesE_steerDenseEval2DInt, ← toOnBytesE_steerDenseEval2DInt]
    exact ⟨fun h => toOnBytesE_injective h, fun h => congrArg toOnBytesE h⟩

/-- **Transferred Theorem 4 (`steer_closed_loop_shared_zt_soundness_OnBytesE`):**
Direct transfer of `StarkLens.steer_closed_loop_shared_zt_soundness_GoldilocksE` onto canonical
`OnBytes.E` over the shared-`zt` 4-layer group domain `OnBytes.E × OnBytes.E^lt × OnBytes.E^lJ`! -/
theorem steer_closed_loop_shared_zt_soundness_OnBytesE
    (lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift : Nat)
    (hd : d ≤ 2 ^ lJ)
    (basis : StarkLens.TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : StarkLens.SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int)
    (wire C_pub : Nat → Nat → Int)
    (u : Nat → Int)
    (Delta_prov : Nat → Nat → Int)
    (hcap_tap : StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ StarkLens.MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
      -(maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : Int))
    (hpub_tap : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (StarkLens.tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int))
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap_steer : maxAbsW * maxAbsU ≤ StarkLens.MI_STEER_MAX_DELTA)
    (hprov_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (StarkLens.MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hattack :
      let C_true_row : Nat → Int := fun t => basis.coordTrue wire t srcRow
      let w_true : Nat → Int := fun t =>
        StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
      ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
        Delta_prov tStar.val jStar.val ≠ StarkLens.steerSlotDelta (w_true tStar.val) (u jStar.val)) :
    let w_pub : Nat → Int := fun t =>
      StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
        (fun t' => C_pub t' srcRow.val) t
    countOnBytesSharedZtPred lt lJ (fun γ zt zj =>
      onBytesTapBasisLhs basis lt wire γ zt = onBytesTapRhs lt R C_pub γ zt ∧
      onBytesSteerDenseEval2D lt d Delta_prov zt (onBytesSteerEw lJ zj) =
      onBytesSteerRank1Dense lt d w_pub u zt (onBytesSteerEw lJ zj)) ≤
      max (lt + R - 1) (lt + lJ) * (StarkLens.GOLDILOCKS_P ^ 3) ^ (lt + lJ) ∧
    countOnBytesSharedZtPred lt lJ (fun γ zt zj =>
      onBytesTapBasisLhs basis lt wire γ zt = onBytesTapRhs lt R C_pub γ zt ∧
      onBytesSteerDenseEval2D lt d Delta_prov zt (onBytesSteerEw lJ zj) =
      onBytesSteerRank1Dense lt d w_pub u zt (onBytesSteerEw lJ zj)) ≤
      (2 * lt + lJ + R - 1) * (StarkLens.GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by
  dsimp only
  let w_pub : Nat → Int := fun t =>
    StarkLens.steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW
      (fun t' => C_pub t' srcRow.val) t
  have heq :
      countOnBytesSharedZtPred lt lJ (fun γ zt zj =>
        onBytesTapBasisLhs basis lt wire γ zt = onBytesTapRhs lt R C_pub γ zt ∧
        onBytesSteerDenseEval2D lt d Delta_prov zt (onBytesSteerEw lJ zj) =
        onBytesSteerRank1Dense lt d w_pub u zt (onBytesSteerEw lJ zj)) =
      StarkLens.countSharedZtPred lt lJ (fun γ zt zj =>
        basis.lhsInt lt wire γ zt = StarkLens.tapRhsInt lt R C_pub γ zt ∧
        StarkLens.steerDenseEval2DInt lt d Delta_prov zt (StarkLens.steerEw lJ zj) =
        StarkLens.steerRank1DenseInt lt d w_pub u zt (StarkLens.steerEw lJ zj)) := by
    apply countOnBytesSharedZtPred_eq_goldilocks lt lJ
    intro γ zt zj
    have hew : onBytesSteerEw lJ (fun i => toOnBytesE (zj i)) =
        fun j => toOnBytesE (StarkLens.steerEw lJ zj j) := by
      funext j; exact (toOnBytesE_steerEw lJ zj j).symm
    rw [← toOnBytesE_tapBasisLhsInt, ← toOnBytesE_tapRhsInt, hew,
        ← toOnBytesE_steerDenseEval2DInt, ← toOnBytesE_steerRank1DenseInt]
    constructor
    · intro ⟨h1, h2⟩
      exact ⟨toOnBytesE_injective h1, toOnBytesE_injective h2⟩
    · intro ⟨h1, h2⟩
      exact ⟨congrArg toOnBytesE h1, congrArg toOnBytesE h2⟩
  rw [heq]
  exact StarkLens.steer_closed_loop_shared_zt_soundness_GoldilocksE
    lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift hd basis srcRow
    mode activeFn alpha threshold wire C_pub u Delta_prov
    hcap_tap hbasis hw_wire hpub_tap halpha hu hcap_steer hprov_bd hattack

end StarkLensBridge.Link
