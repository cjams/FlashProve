import MIBank.Constants
import MIBank.NoWrap
import MIBank.Polynomials
import MIBank.Booleanity
import MIBank.CrossLink
import MIBank.GoldilocksField
import MIBank.JSpace

/-!
# Formal Verification of `MI_LINEAR_TAP` (Model-Agnostic Multi-Site Linear Tap)

Proves all four core deliverables for FlashProve's `MI_LINEAR_TAP` protocol in pure Lean 4 core
(zero Mathlib, zero `sorry`, zero `axiom`, zero `native_decide`):

1. **Theorem T1 — Model-Agnostic Multi-Site Integer No-Wrap:**
   - Parameterized over arbitrary `(site_dim, S_v, max_abs_wire)` with
     `B_max = site_dim * S_v * max_abs_wire` and policy cap `B_max ≤ 2^48`
     (`2 * 2^48 < GOLDILOCKS_P`).
   - Proves `|C_true(t, m)| ≤ B_max` for BOTH `DENSE` (`|V(m,j)| ≤ S_v`, `|wire(t,j)| ≤ max_abs_wire`)
     AND `SPARSE_INDICES` (`idx(m) < site_dim`, `S_v = 1`, `C_true(t, m) = wire(t, idx(m))`).
   - Proves exact `Int` equality ↔ Goldilocks `F_p` / `GoldilocksE` equality.

2. **Theorem T2 — Unified `DENSE` + `SPARSE_INDICES` Batched `γ`-Folded Schwartz–Zippel Soundness over `GoldilocksE`:**
   - Defines `sparseToDense (idx : Fin R → Fin D) (m : Fin R) (j : Fin D) : Int := if j = idx m then 1 else 0`.
   - Proves exact algebraic equivalence: sparse folding `∑_{m | idx m = j} γ^m` equals dense
     folding with `sparseToDense idx` (and for strictly increasing / injective `idx`, equals `γ^m`
     at `j = idx m` and `0` elsewhere).
   - Proves BOTH reverse-order (`γ` drawn from `requestH`, then `z` in `G_g`) AND same-order
     soundness over concrete `GoldilocksE` (`|E| = p^3`): if ANY `(t*, m*)` has
     `C_pub(t*, m*) ≠ C_true(t*, m*)`, cheating pairs `≤ (lt + R - 1) * (p^3)^lt` out of
     `(p^3)^(lt + 1)` (fraction `≤ (lt + R - 1) / p^3`).

3. **Theorem T3 — Stacked Mixed-Row Soundness & Completeness + Multi-Model Non-Vacuity:**
   - Formalizes a stacked matrix `V_stack` combining `R_1` probe rows + `R_2` J++ SVD rows +
     `R_3` sparse neuron rows (`R = R_1 + R_2 + R_3`) and proves that a forgery in ANY single row
     (probe, J++, or neuron) triggers the exact same `(lt + R - 1) / |E|` bound — no row can mask
     an error in another row.
   - Multi-slot independence & composition with `MI_BANK` / `MI_JSPACE`.
   - Concrete verified parameter theorems for Llama-3-8B stacked L15 tap (wired site `0 (a)`),
     plus model-agnostic capacity / future long-table MLP configurations: Llama-3-8B Goodfire
     MLP sparse neuron tap (`D = 14336`, site `3/4`, `wiredInG = false` — currently refused at
     runtime by `cp_prove`/`cp_verify`) and 70B-class future model MLP dense tap (`D = 32768,
     R = 1024, T = 4096`, `1035 * 2^181 < p^3`, site `3/4`, `wiredInG = false`).

4. **Aeneas-Ready Pure Functional Spec Structure & Refinement Theorems:**
   - Clean pure array/index definitions `tapCheckBounds`, `tapFoldWeightsDense`,
     `tapFoldWeightsSparse`, `tapEvalRhs`, and `tapVerifySlot` with machine-checked refinement,
     completeness, and end-to-end soundness theorems over `GoldilocksE` for future Charon + Aeneas
     Rust lifting.

### Verifier Composition Assumptions (Discharged Outside `plan_rounds.h` / `tapVerifySlot`)
The theorems in this module assume the following runtime checks enforced by `cp_verify.cpp`,
`mi_resolve_site`, `mi_tap_attach_coords`, and `G_g`:
- **Wire magnitude bound (`hw : |wire(t, j)| ≤ max_abs_wire`):** enforced by `cp_verify.cpp`
  checking `max_abs_wire ≥ site_info.max_abs_wire` (`2047` for `a`/`m`/`o`, `4095` for `s`/`u`)
  together with `G_g`'s 2-limb wire range constraints.
- **Site resolution & wiring (`site_dim == model d/dq/f`, `wiredInG == true`):** enforced by
  `mi_resolve_site` + `cp_verify.cpp` (sites `0 (a)`, `1 (m)`, `2 (o)` are wired at `zt_g`;
  sites `3 (s)`, `4 (u)` have `wiredInG = false` and are refused with `mi-linear-tap-site-unsupported`).
- **`FPLT` ↔ `FPLC` header/digest binding:** enforced by `mi_tap_attach_coords` and
  `BoundMIRequest::is_bound_in` (`"FPLINTAP"` absorbed into `requestH` prior to `γ` derivation).
-/

namespace MIBank

/-! ### `MI_LINEAR_TAP` Protocol Constants & Enums (mirroring `prover/mi/plan_rounds.h`) -/

/-- Maximum number of `MI_LINEAR_TAP` slots (`mi_linear_tap <S>`). -/
def MI_TAP_MAX_SLOTS : Nat := 256

/-- Maximum rows `R` per `MI_LINEAR_TAP` slot. -/
def MI_TAP_MAX_ROWS : Nat := 1024

/-- Maximum log2 sequence length `lt ≤ 12` (`T ≤ 4096`). -/
def MI_TAP_MAX_LT : Nat := 12

/-- Maximum sequence length `T ≤ 4096` (`2 ^ 12`). -/
def MI_TAP_MAX_T : Nat := 4096

/-- Maximum site dimension `site_dim ≤ 32768` (covers 70B-class MLP widths). -/
def MI_TAP_MAX_DIM : Nat := 32768

/-- Maximum absolute basis entry `|V_{m,j}| ≤ 32767` (16-bit signed). -/
def MI_TAP_MAX_ABS_V : Nat := 32767

/-- Maximum absolute wire entry `|wire_{t,j}| ≤ 32767` (covers 12-bit residual `2047` & MLP `4095`). -/
def MI_TAP_MAX_ABS_WIRE : Nat := 32767

/-- Policy ceiling `B_max ≤ 2^48` on public tap coordinates `|C_{t,m}|`. -/
def MI_TAP_MAX_BMAX : Nat := 2 ^ 48

theorem tap_max_t_eq_pow : 2 ^ MI_TAP_MAX_LT = MI_TAP_MAX_T := by decide

/-- Logical tap site identifier mirroring `mi::TapSiteId` in `plan_rounds.h`. -/
inductive TapSiteId where
  | residAttnIn  -- 0: `a` in `UD|z`, dim = d, max_abs_wire = 2047
  | residMlpIn   -- 1: `m` in `UD|z`, dim = d, max_abs_wire = 2047
  | attnOut      -- 2: `o` in `Uq|z`, dim = dq (= H * dh), max_abs_wire = 2047
  | mlpGateSilu  -- 3: `s` in `UF`,   dim = f, max_abs_wire = 4095
  | mlpUp        -- 4: `u` in `UF`,   dim = f, max_abs_wire = 4095
  deriving DecidableEq, Repr

def TapSiteId.toNat : TapSiteId → Nat
  | .residAttnIn => 0
  | .residMlpIn  => 1
  | .attnOut     => 2
  | .mlpGateSilu => 3
  | .mlpUp       => 4

def TapSiteId.defaultMaxAbsWire : TapSiteId → Nat
  | .residAttnIn => 2047
  | .residMlpIn  => 2047
  | .attnOut     => 2047
  | .mlpGateSilu => 4095
  | .mlpUp       => 4095

/-- Whether the site lives at short challenge point `zt_g` and is wired in `G_g`
    (mirrors `MITapSiteInfo::wired_in_g` in `mi_resolve_site`, `plan_rounds.h`):
    sites `0 (a)`, `1 (m)`, `2 (o)` are wired; MLP sites `3 (s)`, `4 (u)` live in `UF`
    long tables and are refused by `cp_prove`/`cp_verify` (`mi-linear-tap-site-unsupported`). -/
def TapSiteId.wiredInG : TapSiteId → Bool
  | .residAttnIn => true
  | .residMlpIn  => true
  | .attnOut     => true
  | .mlpGateSilu => false
  | .mlpUp       => false

/-- Basis representation kind mirroring `MI_TAP_REPR_DENSE = 0`, `MI_TAP_REPR_SPARSE_INDICES = 1`. -/
inductive TapReprKind where
  | dense
  | sparseIndices
  deriving DecidableEq, Repr

def TapReprKind.toNat : TapReprKind → Nat
  | .dense         => 0
  | .sparseIndices => 1

/-- Semantic row tag metadata (`0 = PROBE`, `1 = JPP_SVD`, `2 = NEURON`, `3 = CUSTOM`). -/
inductive TapRowKind where
  | probe
  | jppSvd
  | neuron
  | custom
  deriving DecidableEq, Repr

def TapRowKind.toNat : TapRowKind → Nat
  | .probe  => 0
  | .jppSvd => 1
  | .neuron => 2
  | .custom => 3

/-- Model-agnostic per-instance coordinate magnitude bound `B_max = site_dim * S_v * max_abs_wire`. -/
def tapBMax (site_dim S_v max_abs_wire : Nat) : Nat :=
  site_dim * S_v * max_abs_wire

/-- Policy ceiling satisfies `2 * 2^48 < GOLDILOCKS_P` (15 bits of headroom below `p`). -/
theorem tap_max_bmax_nowrap : 2 * MI_TAP_MAX_BMAX < GOLDILOCKS_P := by decide

/-- Even maximal policy dimensions `(32768, 32767, 32767)` stay strictly below `MI_TAP_MAX_BMAX = 2^48`. -/
theorem tap_max_dims_bmax_le :
    tapBMax MI_TAP_MAX_DIM MI_TAP_MAX_ABS_V MI_TAP_MAX_ABS_WIRE ≤ MI_TAP_MAX_BMAX := by
  decide

/-- Any `(site_dim, S_v, max_abs_wire)` within policy cap `B_max ≤ 2^48` satisfies `2 * B_max < p`. -/
theorem tap_bmax_nowrap_of_le {site_dim S_v max_abs_wire : Nat}
    (hcap : tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX) :
    2 * tapBMax site_dim S_v max_abs_wire < GOLDILOCKS_P := by
  have hmax := tap_max_bmax_nowrap
  omega

/-- Any `(site_dim, S_v, max_abs_wire)` within policy dimension caps automatically satisfies
    `tapBMax ≤ 2^48` and `2 * tapBMax < GOLDILOCKS_P`. -/
theorem tap_bmax_nowrap_of_dims {site_dim S_v max_abs_wire : Nat}
    (hd : site_dim ≤ MI_TAP_MAX_DIM)
    (hv : S_v ≤ MI_TAP_MAX_ABS_V)
    (hw : max_abs_wire ≤ MI_TAP_MAX_ABS_WIRE) :
    tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX ∧
    2 * tapBMax site_dim S_v max_abs_wire < GOLDILOCKS_P := by
  have h1 : site_dim * S_v ≤ MI_TAP_MAX_DIM * MI_TAP_MAX_ABS_V := Nat.mul_le_mul hd hv
  have h2 : tapBMax site_dim S_v max_abs_wire ≤
      tapBMax MI_TAP_MAX_DIM MI_TAP_MAX_ABS_V MI_TAP_MAX_ABS_WIRE :=
    Nat.mul_le_mul h1 hw
  have hcap : tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX :=
    Nat.le_trans h2 tap_max_dims_bmax_le
  exact ⟨hcap, tap_bmax_nowrap_of_le hcap⟩

/-! ### Helper Ring Homomorphism Lemmas (`intToGoldilocks 1 = 1`, `intToE 1 = 1`) -/

theorem intToGoldilocks_one : intToGoldilocks 1 = 1 := by
  apply GoldilocksF.ext
  have h := intToGoldilocks_val 1
  have h1 : (1 : Int) % (GOLDILOCKS_P : Int) = 1 := by decide
  rw [h1] at h
  change (intToGoldilocks 1).val = 1
  omega

theorem intToE_one : intToE 1 = 1 := by
  unfold intToE
  rw [intToGoldilocks_one]
  rfl

/-! ### Theorem T1: Model-Agnostic Multi-Site Integer No-Wrap (`DENSE` & `SPARSE_INDICES`) -/

/-- Exact dense-matrix view of a `SPARSE_INDICES` tap (`idx : Fin R → Fin D`):
    `1` at `(m, idx m)` and `0` elsewhere. -/
def sparseToDense {R D : Nat} (idx : Fin R → Fin D) (m : Fin R) (j : Fin D) : Int :=
  if j = idx m then 1 else 0

/-- `Nat`-indexed lift of `sparseToDense` (returns `0` outside `m < R, j < D`). -/
def sparseToDenseNat {R D : Nat} (idx : Fin R → Fin D) (m j : Nat) : Int :=
  if hm : m < R then
    if hj : j < D then
      sparseToDense idx ⟨m, hm⟩ ⟨j, hj⟩
    else 0
  else 0

/-- Exact integer dense tap coordinate `C_true(t, m) = ∑_{j < site_dim} V(m, j) * wire(t, j)`. -/
def tapCoordTrueDense (site_dim : Nat) (V wire : Nat → Nat → Int) (t m : Nat) : Int :=
  sumInt (fun j => V m j * wire t j) site_dim

/-- Exact integer sparse tap coordinate `C_true(t, m) = wire(t, idx m)`. -/
def tapCoordTrueSparse {R D : Nat} (idx : Fin R → Fin D) (wire : Nat → Nat → Int)
    (t : Nat) (m : Fin R) : Int :=
  wire t (idx m).val

/-- Helper: `sumInt` of a Kronecker-delta function picking a single index `k < n`. -/
theorem sumInt_ite_eq (n k : Nat) (hk : k < n) (f : Nat → Int) :
    sumInt (fun j => if j = k then f j else 0) n = f k := by
  induction n with
  | zero => exact absurd hk (Nat.not_lt_zero k)
  | succ m ih =>
    simp only [sumInt]
    by_cases hkm : k = m
    · subst hkm
      have hzero : sumInt (fun j => if j = k then f j else 0) k = 0 := by
        have hcongr : sumInt (fun j => if j = k then f j else 0) k =
            sumInt (fun _ => (0 : Int)) k := by
          apply sumInt_congr
          intro j hj
          have hne : j ≠ k := Nat.ne_of_lt hj
          simp [hne]
        rw [hcongr, sumInt_const]
        simp
      rw [hzero]
      simp
    · have hklt : k < m := by omega
      have hne : m ≠ k := fun h => hkm h.symm
      rw [ih hklt]
      simp [hne]

/-- Exact integer equivalence between sparse coordinate `wire(t, idx m)` and dense inner product
    with `sparseToDense idx`. -/
theorem tap_coord_true_sparse_eq_dense {R D : Nat}
    (idx : Fin R → Fin D) (wire : Nat → Nat → Int) (t : Nat) (m : Fin R) :
    tapCoordTrueDense D (sparseToDenseNat idx) wire t m.val =
      tapCoordTrueSparse idx wire t m := by
  unfold tapCoordTrueDense tapCoordTrueSparse
  have hcongr :
      sumInt (fun j => sparseToDenseNat idx m.val j * wire t j) D =
      sumInt (fun j => if j = (idx m).val then wire t j else 0) D := by
    apply sumInt_congr
    intro j hj
    unfold sparseToDenseNat sparseToDense
    simp only [m.isLt, hj, ↓reduceDIte]
    have hfin : (⟨j, hj⟩ : Fin D) = idx m ↔ j = (idx m).val := by
      constructor
      · intro h; exact congrArg Fin.val h
      · intro h; exact Fin.ext h
    by_cases hjeq : j = (idx m).val
    · have hfeq : (⟨j, hj⟩ : Fin D) = idx m := hfin.mpr hjeq
      rw [if_pos hfeq, if_pos hjeq, Int.one_mul]
    · have hfne : (⟨j, hj⟩ : Fin D) ≠ idx m := fun h => hjeq (hfin.mp h)
      rw [if_neg hfne, if_neg hjeq, Int.zero_mul]
  rw [hcongr]
  exact sumInt_ite_eq D (idx m).val (idx m).isLt (fun j => wire t j)

/-- **Theorem T1a (`tap_coord_true_dense_abs_le`)**:
    For arbitrary `(site_dim, S_v, max_abs_wire)`, if `|V(m, j)| ≤ S_v` and
    `|wire(t, j)| ≤ max_abs_wire` for all `j < site_dim`, then
    `|C_true_dense(t, m)| ≤ B_max = site_dim * S_v * max_abs_wire`. -/
theorem tap_coord_true_dense_abs_le {site_dim S_v max_abs_wire t m : Nat}
    {V wire : Nat → Nat → Int}
    (hV : ∀ j, j < site_dim → -(S_v : Int) ≤ V m j ∧ V m j ≤ (S_v : Int))
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int)) :
    -(tapBMax site_dim S_v max_abs_wire : Int) ≤ tapCoordTrueDense site_dim V wire t m ∧
    tapCoordTrueDense site_dim V wire t m ≤ (tapBMax site_dim S_v max_abs_wire : Int) := by
  have hterm : ∀ j, j < site_dim →
      -((S_v * max_abs_wire : Nat) : Int) ≤ V m j * wire t j ∧
      V m j * wire t j ≤ ((S_v * max_abs_wire : Nat) : Int) :=
    fun j hj => int_mul_abs_le (hV j hj) (hw j hj)
  have hprod : (site_dim : Int) * ((S_v * max_abs_wire : Nat) : Int) =
      (tapBMax site_dim S_v max_abs_wire : Int) := by
    unfold tapBMax
    rw [← Int.natCast_mul, Nat.mul_assoc]
  constructor
  · unfold tapCoordTrueDense
    have h1 := sumInt_le (fun j hj => (hterm j hj).1)
    rw [sumInt_const, Int.mul_neg, hprod] at h1
    exact h1
  · unfold tapCoordTrueDense
    have h1 := sumInt_le (fun j hj => (hterm j hj).2)
    rw [sumInt_const, hprod] at h1
    exact h1

/-- **Theorem T1b (`tap_coord_true_sparse_abs_le_wire`)**:
    Tight sparse bound: if `|wire(t, j)| ≤ max_abs_wire` for all `j < site_dim`, then
    `|C_true_sparse(t, m)| = |wire(t, idx m)| ≤ max_abs_wire`. -/
theorem tap_coord_true_sparse_abs_le_wire {R site_dim max_abs_wire t : Nat}
    {idx : Fin R → Fin site_dim} {wire : Nat → Nat → Int}
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (m : Fin R) :
    -(max_abs_wire : Int) ≤ tapCoordTrueSparse idx wire t m ∧
    tapCoordTrueSparse idx wire t m ≤ (max_abs_wire : Int) :=
  hw (idx m).val (idx m).isLt

/-- **Theorem T1b' (`tap_coord_true_sparse_abs_le`)**:
    Unified `B_max` bound for `SPARSE_INDICES` (`S_v = 1`):
    since `idx m : Fin site_dim` implies `1 ≤ site_dim`, we have `max_abs_wire ≤ tapBMax site_dim 1 max_abs_wire`,
    hence `|C_true_sparse(t, m)| ≤ tapBMax site_dim 1 max_abs_wire`. -/
theorem tap_coord_true_sparse_abs_le {R site_dim max_abs_wire t : Nat}
    {idx : Fin R → Fin site_dim} {wire : Nat → Nat → Int}
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (m : Fin R) :
    -(tapBMax site_dim 1 max_abs_wire : Int) ≤ tapCoordTrueSparse idx wire t m ∧
    tapCoordTrueSparse idx wire t m ≤ (tapBMax site_dim 1 max_abs_wire : Int) := by
  have htight := tap_coord_true_sparse_abs_le_wire (idx := idx) hw m
  have hd_pos : 1 ≤ site_dim := Nat.pos_of_ne_zero (by
    intro h0
    have hlt := (idx m).isLt
    omega)
  have hle : max_abs_wire ≤ tapBMax site_dim 1 max_abs_wire := by
    unfold tapBMax
    rw [Nat.mul_one]
    calc
      max_abs_wire = 1 * max_abs_wire := (Nat.one_mul max_abs_wire).symm
      _ ≤ site_dim * max_abs_wire := Nat.mul_le_mul_right max_abs_wire hd_pos
  have hle_int : (max_abs_wire : Int) ≤ (tapBMax site_dim 1 max_abs_wire : Int) :=
    Int.ofNat_le.mpr hle
  omega

/-- Every entry of `sparseToDense idx` lies in `[-S_v, S_v]` for any `1 ≤ S_v`. -/
theorem sparseToDenseNat_abs_le {R D S_v : Nat} (hSv : 1 ≤ S_v)
    (idx : Fin R → Fin D) (m j : Nat) :
    -(S_v : Int) ≤ sparseToDenseNat idx m j ∧ sparseToDenseNat idx m j ≤ (S_v : Int) := by
  unfold sparseToDenseNat
  split
  · split
    · unfold sparseToDense
      split <;> omega
    · omega
  · omega

/-- **Theorem T1c (`tap_nowrap_iff` & `tap_nowrap_iff_E`)**:
    Generalized exact `Int` equality ↔ Goldilocks `F_p` / `GoldilocksE` equality under
    `B_max ≤ MI_TAP_MAX_BMAX` (or any `2 * B_max < GOLDILOCKS_P`). -/
theorem tap_nowrap_iff {B_max : Nat} {C_pub C_true : Int}
    (hcap : B_max ≤ MI_TAP_MAX_BMAX)
    (hpub : -(B_max : Int) ≤ C_pub ∧ C_pub ≤ (B_max : Int))
    (htrue : -(B_max : Int) ≤ C_true ∧ C_true ≤ (B_max : Int)) :
    intToGoldilocks C_pub = intToGoldilocks C_true ↔ C_pub = C_true := by
  have hnowrap : 2 * B_max < GOLDILOCKS_P := by
    have hmax := tap_max_bmax_nowrap
    omega
  exact jspace_nowrap_iff hnowrap hpub htrue

theorem tap_nowrap_iff_E {B_max : Nat} {C_pub C_true : Int}
    (hcap : B_max ≤ MI_TAP_MAX_BMAX)
    (hpub : -(B_max : Int) ≤ C_pub ∧ C_pub ≤ (B_max : Int))
    (htrue : -(B_max : Int) ≤ C_true ∧ C_true ≤ (B_max : Int)) :
    intToE C_pub = intToE C_true ↔ C_pub = C_true := by
  have hnowrap : 2 * B_max < GOLDILOCKS_P := by
    have hmax := tap_max_bmax_nowrap
    omega
  exact jspace_nowrap_iff_E hnowrap hpub htrue

/-- **Theorem T1d (Dense End-to-End No-Wrap over `F_p` and `GoldilocksE`)**: -/
theorem tap_dense_exact_int_iff {site_dim S_v max_abs_wire t m : Nat}
    {V wire C_pub : Nat → Nat → Int}
    (hcap : tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hV : ∀ j, j < site_dim → -(S_v : Int) ≤ V m j ∧ V m j ≤ (S_v : Int))
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (hpub : -(tapBMax site_dim S_v max_abs_wire : Int) ≤ C_pub t m ∧
            C_pub t m ≤ (tapBMax site_dim S_v max_abs_wire : Int)) :
    intToGoldilocks (C_pub t m) = intToGoldilocks (tapCoordTrueDense site_dim V wire t m) ↔
      C_pub t m = tapCoordTrueDense site_dim V wire t m :=
  tap_nowrap_iff hcap hpub (tap_coord_true_dense_abs_le hV hw)

theorem tap_dense_exact_int_iff_E {site_dim S_v max_abs_wire t m : Nat}
    {V wire C_pub : Nat → Nat → Int}
    (hcap : tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hV : ∀ j, j < site_dim → -(S_v : Int) ≤ V m j ∧ V m j ≤ (S_v : Int))
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (hpub : -(tapBMax site_dim S_v max_abs_wire : Int) ≤ C_pub t m ∧
            C_pub t m ≤ (tapBMax site_dim S_v max_abs_wire : Int)) :
    intToE (C_pub t m) = intToE (tapCoordTrueDense site_dim V wire t m) ↔
      C_pub t m = tapCoordTrueDense site_dim V wire t m :=
  tap_nowrap_iff_E hcap hpub (tap_coord_true_dense_abs_le hV hw)

/-- **Theorem T1e (Sparse End-to-End No-Wrap over `F_p` and `GoldilocksE`)**: -/
theorem tap_sparse_exact_int_iff {R site_dim max_abs_wire t : Nat}
    {idx : Fin R → Fin site_dim} {wire C_pub : Nat → Nat → Int}
    (hcap : tapBMax site_dim 1 max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (m : Fin R)
    (hpub : -(tapBMax site_dim 1 max_abs_wire : Int) ≤ C_pub t m.val ∧
            C_pub t m.val ≤ (tapBMax site_dim 1 max_abs_wire : Int)) :
    intToGoldilocks (C_pub t m.val) = intToGoldilocks (tapCoordTrueSparse idx wire t m) ↔
      C_pub t m.val = tapCoordTrueSparse idx wire t m :=
  tap_nowrap_iff hcap hpub (tap_coord_true_sparse_abs_le hw m)

theorem tap_sparse_exact_int_iff_E {R site_dim max_abs_wire t : Nat}
    {idx : Fin R → Fin site_dim} {wire C_pub : Nat → Nat → Int}
    (hcap : tapBMax site_dim 1 max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hw : ∀ j, j < site_dim → -(max_abs_wire : Int) ≤ wire t j ∧ wire t j ≤ (max_abs_wire : Int))
    (m : Fin R)
    (hpub : -(tapBMax site_dim 1 max_abs_wire : Int) ≤ C_pub t m.val ∧
            C_pub t m.val ≤ (tapBMax site_dim 1 max_abs_wire : Int)) :
    intToE (C_pub t m.val) = intToE (tapCoordTrueSparse idx wire t m) ↔
      C_pub t m.val = tapCoordTrueSparse idx wire t m :=
  tap_nowrap_iff_E hcap hpub (tap_coord_true_sparse_abs_le hw m)

/-! ### Theorem T2: Unified `DENSE` + `SPARSE_INDICES` Batched `γ`-Folded Soundness over `GoldilocksE` -/

/-- Sum of elements of a list over any `Field F`. -/
def sumFieldList {F : Type} [Field F] : List F → F
  | [] => 0
  | x :: xs => x + sumFieldList xs

theorem sumFieldList_append {F : Type} [Field F] (l1 l2 : List F) :
    sumFieldList (l1 ++ l2) = sumFieldList l1 + sumFieldList l2 := by
  induction l1 with
  | nil => simp only [List.nil_append, sumFieldList, Field.zero_add]
  | cons a t ih =>
    simp only [List.cons_append, sumFieldList, ih, Field.add_assoc]

/-- Helper: `sumFieldList` over `(List.finRange R).map f` equals `batchSumPow`-style recursion. -/
private theorem finRange_succ_append (n : Nat) :
    List.finRange (n + 1) =
      (List.finRange n).map (fun i => ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) ++ [⟨n, Nat.lt_succ_self n⟩] := by
  apply List.ext_getElem
  · simp [List.length_finRange]
  · intro i h1 h2
    simp only [List.length_finRange] at h1
    by_cases hlt : i < n
    · rw [List.getElem_append_left (by simp [List.length_finRange, hlt])]
      simp [List.getElem_finRange]
    · have hi : i = n := by omega
      subst hi
      rw [List.getElem_append_right (by simp [List.length_finRange])]
      simp [List.getElem_finRange]

/-- Explicit sparse weight folding `∑_{m | idx m = j} γ^m` over any `Field F`. -/
def tapFoldSparseSum {F : Type} [Field F] {R D : Nat}
    (idx : Fin R → Fin D) (γ : F) (j : Fin D) : F :=
  sumFieldList (((List.finRange R).filter (fun m => decide (idx m = j))).map (fun m => Field.fpow γ m.val))

/-- Dense weight folding `∑_{m < R} γ^m * V(m, j)` over any `Field F`. -/
def tapFoldedWeightDense {F : Type} [Field F] (R : Nat)
    (V : Fin R → Nat → F) (γ : F) (j : Nat) : F :=
  jspaceFoldedWeight R V γ j

/-- Field-level `sparseToDense`: `1` when `j = (idx m).val`, else `0`. -/
def sparseToDenseField {F : Type} [Field F] {R D : Nat}
    (idx : Fin R → Fin D) (m : Fin R) (j : Nat) : F :=
  if j = (idx m).val then 1 else 0

/-- **Algebraic Equivalence (Field-Generic)**:
    Sparse folding `∑_{m | idx m = j} γ^m` equals dense folding with `sparseToDenseField idx`! -/
theorem tap_fold_sparse_eq_dense_field {F : Type} [Field F] {R D : Nat}
    (idx : Fin R → Fin D) (γ : F) (j : Fin D) :
    tapFoldSparseSum idx γ j =
      tapFoldedWeightDense R (sparseToDenseField idx) γ j.val := by
  induction R with
  | zero =>
    unfold tapFoldSparseSum tapFoldedWeightDense jspaceFoldedWeight batchSumPow
    simp [List.finRange, sumFieldList]
  | succ k ih =>
    unfold tapFoldSparseSum tapFoldedWeightDense jspaceFoldedWeight batchSumPow
    rw [finRange_succ_append k, List.filter_append, List.map_append, sumFieldList_append]
    have hmap_filter :
        (((List.finRange k).map (fun i : Fin k => (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)))).filter
          (fun m => decide (idx m = j))).map (fun m => Field.fpow γ m.val) =
        ((List.finRange k).filter (fun i => decide (idx ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = j))).map
          (fun i => Field.fpow γ i.val) := by
      rw [List.filter_map, List.map_map]
      rfl
    rw [hmap_filter]
    have ih' := ih (fun i => idx ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    unfold tapFoldSparseSum tapFoldedWeightDense jspaceFoldedWeight at ih'
    rw [ih']
    congr 1
    simp only [List.filter_cons, List.filter_nil, sparseToDenseField]
    by_cases hhit : idx ⟨k, Nat.lt_succ_self k⟩ = j
    · have hval : j.val = (idx ⟨k, Nat.lt_succ_self k⟩).val := by rw [hhit]
      simp only [decide_eq_true hhit, ↓reduceIte, List.map_cons, List.map_nil,
                 sumFieldList, Field.add_zero, hval, Field.mul_one]
    · have hval : j.val ≠ (idx ⟨k, Nat.lt_succ_self k⟩).val := fun h => hhit (Fin.ext h.symm)
      simp only [decide_eq_false hhit, Bool.false_eq_true, ↓reduceIte, List.map_nil,
                 sumFieldList, hval, Field.mul_zero]

/-- **Algebraic Equivalence over `GoldilocksE` (with `sparseToDense : Fin R → Fin D → Int`)**:
    `∑_{m | idx m = j} γ^m` equals dense folding with `intToE (sparseToDense idx m j)`! -/
theorem tap_fold_sparse_eq_dense_E {R D : Nat}
    (idx : Fin R → Fin D) (γ : GoldilocksE) (j : Fin D) :
    tapFoldSparseSum idx γ j =
      tapFoldedWeightDense R (fun m j' => intToE (sparseToDenseNat idx m.val j')) γ j.val := by
  rw [tap_fold_sparse_eq_dense_field]
  unfold tapFoldedWeightDense jspaceFoldedWeight
  congr 1
  funext m
  unfold sparseToDenseField sparseToDenseNat sparseToDense
  simp only [m.isLt, j.isLt, ↓reduceDIte]
  have hfin : (⟨j.val, j.isLt⟩ : Fin D) = idx m ↔ j.val = (idx m).val := by
    constructor
    · intro h; exact congrArg Fin.val h
    · intro h; exact Fin.ext h
  by_cases h : j.val = (idx m).val
  · have hf : (⟨j.val, j.isLt⟩ : Fin D) = idx m := hfin.mpr h
    rw [if_pos h, if_pos hf, intToE_one]
  · have hf : (⟨j.val, j.isLt⟩ : Fin D) ≠ idx m := fun heq => h (hfin.mp heq)
    rw [if_neg h, if_neg hf, intToE_zero]

/-- Helper: `batchSumPow` of a Kronecker-delta row indicator evaluates to `γ^mStar`. -/
theorem batchSumPow_ite_eq {F : Type} [Field F] (R : Nat) (mStar : Fin R) (γ : F) :
    batchSumPow R (fun m : Fin R => if m = mStar then (1 : F) else 0) γ = Field.fpow γ mStar.val := by
  induction R with
  | zero => exact Fin.elim0 mStar
  | succ k ih =>
    simp only [batchSumPow]
    by_cases hlast : mStar.val = k
    · have hzero :
          batchSumPow k (fun i : Fin k => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)) = mStar then (1 : F) else 0) γ = 0 := by
        have hfn : (fun i : Fin k => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)) = mStar then (1 : F) else 0) =
            (fun _ => (0 : F)) := by
          funext i
          have hne : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)) ≠ mStar := by
            intro h
            have hv : i.val = mStar.val := congrArg Fin.val h
            have hi := i.isLt
            omega
          exact if_neg hne
        rw [hfn, batchSumPow_zero_fn]
      have hlast_fin : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = mStar := Fin.ext hlast.symm
      rw [hzero, Field.zero_add, if_pos hlast_fin, Field.mul_one, hlast]
    · have hlt : mStar.val < k := by omega
      let m' : Fin k := ⟨mStar.val, hlt⟩
      have hfn :
          (fun i : Fin k => if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)) = mStar then (1 : F) else 0) =
          (fun i : Fin k => if i = m' then (1 : F) else 0) := by
        funext i
        have hiff : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k + 1)) = mStar ↔ i = m' := by
          constructor
          · intro h
            have hv : i.val = mStar.val := congrArg Fin.val h
            exact Fin.ext hv
          · intro h
            have hv : i.val = mStar.val := congrArg Fin.val h
            exact Fin.ext hv
        by_cases h : i = m'
        · rw [if_pos (hiff.mpr h), if_pos h]
        · rw [if_neg (fun h' => h (hiff.mp h')), if_neg h]
      have hne_last : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) ≠ mStar := by
        intro h
        exact hlast (congrArg Fin.val h).symm
      rw [hfn, ih m', if_neg hne_last, Field.mul_zero, Field.add_zero]

/-- **Injective / Strictly Increasing Sparse Fold (Hit Case)**:
    Matching C++ `w[indices[m]] = gamma^m`: whenever `idx` is injective (e.g., strictly
    increasing as enforced by `FPLT`), `tapFoldSparseSum idx γ (idx m) = γ^m`! -/
theorem tap_fold_sparse_injective_hit {F : Type} [Field F] {R D : Nat}
    (idx : Fin R → Fin D)
    (hinj : ∀ m1 m2 : Fin R, idx m1 = idx m2 → m1 = m2)
    (γ : F) (mStar : Fin R) :
    tapFoldSparseSum idx γ (idx mStar) = Field.fpow γ mStar.val := by
  rw [tap_fold_sparse_eq_dense_field]
  unfold tapFoldedWeightDense jspaceFoldedWeight sparseToDenseField
  have hfn :
      (fun m : Fin R => if (idx mStar).val = (idx m).val then (1 : F) else 0) =
      (fun m : Fin R => if m = mStar then (1 : F) else 0) := by
    funext m
    have hiff : (idx mStar).val = (idx m).val ↔ m = mStar := by
      constructor
      · intro h; exact (hinj mStar m (Fin.ext h)).symm
      · intro h; rw [h]
    by_cases h : m = mStar
    · rw [if_pos (hiff.mpr h), if_pos h]
    · rw [if_neg (fun h' => h (hiff.mp h')), if_neg h]
  rw [hfn]
  exact batchSumPow_ite_eq R mStar γ

/-- **Injective Sparse Fold (Miss Case)**:
    For every column `j` not in `range(idx)`, `tapFoldSparseSum idx γ j = 0`. -/
theorem tap_fold_sparse_miss {F : Type} [Field F] {R D : Nat}
    (idx : Fin R → Fin D) (γ : F) (j : Fin D)
    (hmiss : ∀ m : Fin R, idx m ≠ j) :
    tapFoldSparseSum idx γ j = 0 := by
  rw [tap_fold_sparse_eq_dense_field]
  unfold tapFoldedWeightDense jspaceFoldedWeight sparseToDenseField
  have hfn : (fun m : Fin R => if j.val = (idx m).val then (1 : F) else 0) = (fun _ => (0 : F)) := by
    funext m
    have hne : j.val ≠ (idx m).val := fun h => hmiss m (Fin.ext h.symm)
    simp [hne]
  rw [hfn, batchSumPow_zero_fn]

/-- Dense tap LHS over any `Field F`. -/
def tapLhsDense {F : Type} [Field F] (lt D R : Nat)
    (V : Fin R → Nat → F) (wire : Fin (2 ^ lt) → Nat → F)
    (γ : F) (z : Fin lt → F) : F :=
  jspaceLhs lt D R V wire γ z

/-- Sparse tap LHS over any `Field F` computed directly via `tapFoldSparseSum`:
    `∑_{j < D} (∑_{m | idx m = j} γ^m) * mle(t ↦ wire(t, j), z)`. -/
def tapLhsSparse {F : Type} [Field F] (lt D R : Nat)
    (idx : Fin R → Fin D) (wire : Fin (2 ^ lt) → Nat → F)
    (γ : F) (z : Fin lt → F) : F :=
  sumField (fun j =>
    (if hj : j < D then tapFoldSparseSum idx γ ⟨j, hj⟩ else 0) *
      mle lt (fun x => wire (boolVecToFin x) j) z) D

/-- Folded public-coordinate RHS over any `Field F`. -/
def tapRhs {F : Type} [Field F] (lt R : Nat)
    (C_pub : Fin (2 ^ lt) → Fin R → F)
    (γ : F) (z : Fin lt → F) : F :=
  jspaceRhs lt R C_pub γ z

/-- Exact algebraic equivalence of sparse LHS and dense LHS with `sparseToDenseField idx`. -/
theorem tap_lhs_sparse_eq_dense {F : Type} [Field F] (lt D R : Nat)
    (idx : Fin R → Fin D) (wire : Fin (2 ^ lt) → Nat → F)
    (γ : F) (z : Fin lt → F) :
    tapLhsSparse lt D R idx wire γ z =
      tapLhsDense lt D R (sparseToDenseField idx) wire γ z := by
  unfold tapLhsSparse tapLhsDense jspaceLhs
  apply sumField_congr
  intro j hj
  simp only [hj, ↓reduceDIte]
  rw [tap_fold_sparse_eq_dense_field]
  rfl

/-- Integer-input dense tap LHS embedded in `GoldilocksE`. -/
def tapLhsDenseInt (lt D R : Nat) (V wire : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  jspaceLhsInt lt D R V wire γ z

/-- Integer-input sparse tap LHS embedded in `GoldilocksE`. -/
def tapLhsSparseInt (lt D R : Nat) (idx : Fin R → Fin D) (wire : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  tapLhsSparse lt D R idx (fun t j => intToE (wire t.val j)) γ z

/-- Integer-input tap RHS embedded in `GoldilocksE`. -/
def tapRhsInt (lt R : Nat) (C_pub : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  jspaceRhsInt lt R C_pub γ z

/-- Exact equality of integer-input sparse LHS and dense LHS with `sparseToDenseNat idx`. -/
theorem tap_lhs_sparse_int_eq_dense_int (lt D R : Nat)
    (idx : Fin R → Fin D) (wire : Nat → Nat → Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) :
    tapLhsSparseInt lt D R idx wire γ z =
      tapLhsDenseInt lt D R (sparseToDenseNat idx) wire γ z := by
  unfold tapLhsSparseInt tapLhsDenseInt jspaceLhsInt jspaceLhs tapLhsSparse
  apply sumField_congr
  intro j hj
  simp only [hj, ↓reduceDIte]
  rw [tap_fold_sparse_eq_dense_E]
  rfl

/-- **Theorem T2a (`tap_dense_soundness_GoldilocksE`)**:
    End-to-end `DENSE` `MI_LINEAR_TAP` soundness over concrete `GoldilocksE` (`|E| = p^3`)
    for arbitrary `(site_dim, S_v, max_abs_wire)` with `B_max ≤ 2^48`:
    If ANY `(t*, m*)` has `C_pub(t*, m*) ≠ C_true_dense(t*, m*)`, BOTH reverse-order
    (`γ` from `requestH`, then `z` in `G_g`) AND same-order cheating counts over
    `GoldilocksE × GoldilocksE^lt` are at most `(lt + R - 1) * (p^3)^lt` out of `(p^3)^(lt + 1)`. -/
theorem tap_dense_soundness_GoldilocksE
    (lt site_dim R S_v max_abs_wire : Nat)
    (V wire C_pub : Nat → Nat → Int)
    (hcap : tapBMax site_dim S_v max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hV : ∀ m : Fin R, ∀ j, j < site_dim → -(S_v : Int) ≤ V m.val j ∧ V m.val j ≤ (S_v : Int))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax site_dim S_v max_abs_wire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (tapBMax site_dim S_v max_abs_wire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ tapCoordTrueDense site_dim V wire tStar.val mStar.val) :
    countPairPredGammaFirst lt (fun γ z =>
      tapLhsDenseInt lt site_dim R V wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      tapLhsDenseInt lt site_dim R V wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  rcases hforge with ⟨tStar, mStar, hne_int⟩
  have hne_E :
      intToE (C_pub tStar.val mStar.val) ≠
      jspaceTrueField site_dim
        (fun m j => intToE (V m.val j))
        (fun t j => intToE (wire t.val j))
        tStar mStar := by
    rw [jspaceTrueField_intToE]
    intro heq
    have hint := (tap_dense_exact_int_iff_E hcap (hV mStar) (hw tStar) (hpub tStar mStar)).mp heq
    exact hne_int hint
  have hrev := jspace_soundness_reverse_order (E := GoldilocksE) lt site_dim R
    (fun m j => intToE (V m.val j))
    (fun t j => intToE (wire t.val j))
    (fun t m => intToE (C_pub t.val m.val))
    ⟨tStar, mStar, hne_E⟩
  have hsame := jspace_soundness_same_order (E := GoldilocksE) lt site_dim R
    (fun m j => intToE (V m.val j))
    (fun t j => intToE (wire t.val j))
    (fun t m => intToE (C_pub t.val m.val))
    ⟨tStar, mStar, hne_E⟩
  rw [GoldilocksE.fieldCard_GoldilocksE] at hrev hsame
  exact ⟨hrev, hsame⟩

/-- Congruence helper for `countPairPredGammaFirst` avoiding decidability-instance unfolding. -/
private theorem countPairPredGammaFirst_congr_iff {E : Type} [FiniteField E] (lt : Nat)
    (p q : E → (Fin lt → E) → Prop)
    [dp : ∀ γ, DecidablePred (p γ)] [dq : ∀ γ, DecidablePred (q γ)]
    (h : ∀ γ z, p γ z ↔ q γ z) :
    @countPairPredGammaFirst E _ lt p dp = @countPairPredGammaFirst E _ lt q dq := by
  unfold countPairPredGammaFirst countTuplePred
  congr 1
  apply List.map_congr_left
  intro γ _
  have hflt : ∀ l : List (Fin lt → E),
      l.filter (fun z => @decide (p γ z) (dp γ z)) =
      l.filter (fun z => @decide (q γ z) (dq γ z)) := by
    intro l
    apply List.filter_congr
    intro z _
    cases dp γ z with
    | isTrue hp =>
      cases dq γ z with
      | isTrue _ => rfl
      | isFalse hnq => exact absurd ((h γ z).mp hp) hnq
    | isFalse hnp =>
      cases dq γ z with
      | isTrue hq => exact absurd ((h γ z).mpr hq) hnp
      | isFalse _ => rfl
  exact congrArg List.length (hflt (allTuples E lt))

/-- Congruence helper for `countPairPredZFirst` avoiding decidability-instance unfolding. -/
private theorem countPairPredZFirst_congr_iff {E : Type} [FiniteField E] (lt : Nat)
    (p q : E → (Fin lt → E) → Prop)
    [dp : ∀ z, DecidablePred (fun γ => p γ z)] [dq : ∀ z, DecidablePred (fun γ => q γ z)]
    (h : ∀ γ z, p γ z ↔ q γ z) :
    @countPairPredZFirst E _ lt p dp = @countPairPredZFirst E _ lt q dq := by
  unfold countPairPredZFirst countFieldPred
  congr 1
  apply List.map_congr_left
  intro z _
  have hflt : ∀ l : List E,
      l.filter (fun γ => @decide (p γ z) (dp z γ)) =
      l.filter (fun γ => @decide (q γ z) (dq z γ)) := by
    intro l
    apply List.filter_congr
    intro γ _
    cases dp z γ with
    | isTrue hp =>
      cases dq z γ with
      | isTrue _ => rfl
      | isFalse hnq => exact absurd ((h γ z).mp hp) hnq
    | isFalse hnp =>
      cases dq z γ with
      | isTrue hq => exact absurd ((h γ z).mpr hq) hnp
      | isFalse _ => rfl
  exact congrArg List.length (hflt (FiniteField.elems (F := E)))

/-- **Theorem T2b (`tap_sparse_soundness_GoldilocksE`)**:
    End-to-end `SPARSE_INDICES` `MI_LINEAR_TAP` soundness over concrete `GoldilocksE` (`|E| = p^3`)
    for arbitrary `(site_dim, max_abs_wire)` (`S_v = 1`, `B_max ≤ 2^48`):
    If ANY `(t*, m*)` has `C_pub(t*, m*) ≠ wire(t*, idx m*)`, BOTH reverse-order (`γ` first, then `z`)
    AND same-order cheating counts over `GoldilocksE × GoldilocksE^lt` are at most
    `(lt + R - 1) * (p^3)^lt` out of `(p^3)^(lt + 1)`. -/
theorem tap_sparse_soundness_GoldilocksE
    (lt site_dim R max_abs_wire : Nat)
    (idx : Fin R → Fin site_dim) (wire C_pub : Nat → Nat → Int)
    (hcap : tapBMax site_dim 1 max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax site_dim 1 max_abs_wire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (tapBMax site_dim 1 max_abs_wire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ tapCoordTrueSparse idx wire tStar.val mStar) :
    countPairPredGammaFirst lt (fun γ z =>
      tapLhsSparseInt lt site_dim R idx wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      tapLhsSparseInt lt site_dim R idx wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  have hforge_dense : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠
      tapCoordTrueDense site_dim (sparseToDenseNat idx) wire tStar.val mStar.val := by
    rcases hforge with ⟨tStar, mStar, hne⟩
    refine ⟨tStar, mStar, ?_⟩
    rw [tap_coord_true_sparse_eq_dense]
    exact hne
  have hV : ∀ m : Fin R, ∀ j, j < site_dim →
      -(1 : Int) ≤ sparseToDenseNat idx m.val j ∧ sparseToDenseNat idx m.val j ≤ (1 : Int) :=
    fun m j _ => sparseToDenseNat_abs_le (Nat.le_refl 1) idx m.val j
  have hsnd := tap_dense_soundness_GoldilocksE lt site_dim R 1 max_abs_wire
    (sparseToDenseNat idx) wire C_pub hcap hV hw hpub hforge_dense
  have hlhs_eq : ∀ γ z,
      tapLhsSparseInt lt site_dim R idx wire γ z =
      tapLhsDenseInt lt site_dim R (sparseToDenseNat idx) wire γ z :=
    tap_lhs_sparse_int_eq_dense_int lt site_dim R idx wire
  rw [countPairPredGammaFirst_congr_iff lt _ _ (fun γ z => by rw [hlhs_eq γ z]),
      countPairPredZFirst_congr_iff lt _ _ (fun γ z => by rw [hlhs_eq γ z])]
  exact hsnd

/-- Unified `MI_LINEAR_TAP` basis object covering BOTH `DENSE` and `SPARSE_INDICES`. -/
inductive TapBasisInt (R D : Nat) where
  | dense (V : Nat → Nat → Int) (maxAbsV : Nat)
  | sparse (idx : Fin R → Fin D)

def TapBasisInt.effMaxAbsV {R D : Nat} : TapBasisInt R D → Nat
  | .dense _ S_v => S_v
  | .sparse _    => 1

def TapBasisInt.reprKind {R D : Nat} : TapBasisInt R D → TapReprKind
  | .dense _ _ => .dense
  | .sparse _  => .sparseIndices

def TapBasisInt.coordTrue {R D : Nat} (basis : TapBasisInt R D)
    (wire : Nat → Nat → Int) (t : Nat) (m : Fin R) : Int :=
  match basis with
  | .dense V _  => tapCoordTrueDense D V wire t m.val
  | .sparse idx => tapCoordTrueSparse idx wire t m

def TapBasisInt.lhsInt {R D : Nat} (lt : Nat) (basis : TapBasisInt R D)
    (wire : Nat → Nat → Int) (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  match basis with
  | .dense V _  => tapLhsDenseInt lt D R V wire γ z
  | .sparse idx => tapLhsSparseInt lt D R idx wire γ z

def TapBasisInt.validBasis {R D : Nat} : TapBasisInt R D → Prop
  | .dense V S_v => ∀ m : Fin R, ∀ j, j < D → -(S_v : Int) ≤ V m.val j ∧ V m.val j ≤ (S_v : Int)
  | .sparse _    => True

/-- **Theorem T2c (Unified `DENSE` + `SPARSE_INDICES` Soundness over `GoldilocksE`)**: -/
theorem tap_unified_soundness_GoldilocksE
    (lt site_dim R max_abs_wire : Nat)
    (basis : TapBasisInt R site_dim)
    (wire C_pub : Nat → Nat → Int)
    (hcap : tapBMax site_dim basis.effMaxAbsV max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax site_dim basis.effMaxAbsV max_abs_wire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (tapBMax site_dim basis.effMaxAbsV max_abs_wire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin R),
      C_pub tStar.val mStar.val ≠ basis.coordTrue wire tStar.val mStar) :
    countPairPredGammaFirst lt (fun γ z =>
      basis.lhsInt lt wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      basis.lhsInt lt wire γ z = tapRhsInt lt R C_pub γ z) ≤
      (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  cases basis with
  | dense V S_v =>
    exact tap_dense_soundness_GoldilocksE lt site_dim R S_v max_abs_wire
      V wire C_pub hcap hbasis hw hpub hforge
  | sparse idx =>
    exact tap_sparse_soundness_GoldilocksE lt site_dim R max_abs_wire
      idx wire C_pub hcap hw hpub hforge

/-- **Honest Completeness for `DENSE` `MI_LINEAR_TAP`**: -/
theorem tap_dense_honest_completeness
    (lt site_dim R S_v max_abs_wire : Nat)
    (V wire : Nat → Nat → Int)
    (hV : ∀ m : Fin R, ∀ j, j < site_dim → -(S_v : Int) ≤ V m.val j ∧ V m.val j ≤ (S_v : Int))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int)) :
    let C_honest := tapCoordTrueDense site_dim V wire
    (∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax site_dim S_v max_abs_wire : Int) ≤ C_honest t.val m.val ∧
      C_honest t.val m.val ≤ (tapBMax site_dim S_v max_abs_wire : Int)) ∧
    (∀ (γ : GoldilocksE) (z : Fin lt → GoldilocksE),
      tapLhsDenseInt lt site_dim R V wire γ z = tapRhsInt lt R C_honest γ z) := by
  dsimp only
  constructor
  · intro t m
    exact tap_coord_true_dense_abs_le (hV m) (hw t)
  · intro γ z
    unfold tapLhsDenseInt tapRhsInt jspaceLhsInt jspaceRhsInt
    have hrhs_eq :
        jspaceRhs lt R (fun t m => intToE (tapCoordTrueDense site_dim V wire t.val m.val)) γ z =
        jspaceRhs lt R (jspaceTrueField site_dim
          (fun m j => intToE (V m.val j))
          (fun t j => intToE (wire t.val j))) γ z := by
      unfold jspaceRhs
      congr 1
      funext m
      congr 1
      funext x
      exact (jspaceTrueField_intToE lt site_dim R V wire (boolVecToFin x) m).symm
    rw [hrhs_eq]
    exact jspace_honest_completeness_field lt site_dim R _ _ γ z

/-- **Honest Completeness for `SPARSE_INDICES` `MI_LINEAR_TAP`**: -/
theorem tap_sparse_honest_completeness
    (lt site_dim R max_abs_wire : Nat)
    (idx : Fin R → Fin site_dim) (wire : Nat → Nat → Int)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < site_dim →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int)) :
    let C_honest : Nat → Nat → Int := fun t m =>
      if hm : m < R then tapCoordTrueSparse idx wire t ⟨m, hm⟩ else 0
    (∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax site_dim 1 max_abs_wire : Int) ≤ C_honest t.val m.val ∧
      C_honest t.val m.val ≤ (tapBMax site_dim 1 max_abs_wire : Int)) ∧
    (∀ (γ : GoldilocksE) (z : Fin lt → GoldilocksE),
      tapLhsSparseInt lt site_dim R idx wire γ z = tapRhsInt lt R C_honest γ z) := by
  dsimp only
  constructor
  · intro t m
    simp only [m.isLt, ↓reduceDIte]
    exact tap_coord_true_sparse_abs_le (idx := idx) (hw t) m
  · intro γ z
    rw [tap_lhs_sparse_int_eq_dense_int]
    have hV : ∀ m : Fin R, ∀ j, j < site_dim →
        -(1 : Int) ≤ sparseToDenseNat idx m.val j ∧ sparseToDenseNat idx m.val j ≤ (1 : Int) :=
      fun m j _ => sparseToDenseNat_abs_le (Nat.le_refl 1) idx m.val j
    have hcomp := (tap_dense_honest_completeness lt site_dim R 1 max_abs_wire
      (sparseToDenseNat idx) wire hV hw).2 γ z
    rw [hcomp]
    unfold tapRhsInt jspaceRhsInt jspaceRhs
    congr 1
    funext m
    congr 1
    funext x
    simp only [m.isLt, ↓reduceDIte]
    rw [tap_coord_true_sparse_eq_dense]

/-! ### Theorem T3: Stacked Mixed-Row Soundness & Completeness + Multi-Slot & Multi-Model Non-Vacuity -/

/-- Stacked mixed-row basis matrix `V_stack` combining:
    - rows `0 .. R1 - 1`: `R1` probe rows (`V_probe`),
    - rows `R1 .. R1 + R2 - 1`: `R2` J++ SVD rows (`V_jpp`),
    - rows `R1 + R2 .. R1 + R2 + R3 - 1`: `R3` sparse neuron rows (`sparseToDense idx_neuron`). -/
def tapStackMatrix {D R1 R2 R3 : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (m : Fin (R1 + R2 + R3)) (j : Fin D) : Int :=
  if h1 : m.val < R1 then
    V_probe ⟨m.val, h1⟩ j
  else if h2 : m.val < R1 + R2 then
    V_jpp ⟨m.val - R1, by omega⟩ j
  else
    sparseToDense idx_neuron ⟨m.val - (R1 + R2), by omega⟩ j

/-- `Nat`-indexed lift of `tapStackMatrix`. -/
def tapStackMatrixNat {D R1 R2 R3 : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (m j : Nat) : Int :=
  if hm : m < R1 + R2 + R3 then
    if hj : j < D then
      tapStackMatrix V_probe V_jpp idx_neuron ⟨m, hm⟩ ⟨j, hj⟩
    else 0
  else 0

/-- Semantic row kind for each row of `V_stack`. -/
def tapStackRowKind (R1 R2 R3 : Nat) (m : Fin (R1 + R2 + R3)) : TapRowKind :=
  if m.val < R1 then .probe
  else if m.val < R1 + R2 then .jppSvd
  else .neuron

/-- Stacked public coordinate matrix combining `(C_probe, C_jpp, C_neuron)` into one
    `T × (R1 + R2 + R3)` matrix. -/
def tapStackCoords {R1 R2 R3 : Nat}
    (C_probe : Nat → Fin R1 → Int)
    (C_jpp : Nat → Fin R2 → Int)
    (C_neuron : Nat → Fin R3 → Int)
    (t m : Nat) : Int :=
  if h1 : m < R1 then
    C_probe t ⟨m, h1⟩
  else if h2 : m < R1 + R2 then
    C_jpp t ⟨m - R1, by omega⟩
  else if h3 : m < R1 + R2 + R3 then
    C_neuron t ⟨m - (R1 + R2), by omega⟩
  else 0

/-- Exact probe-row coordinate of `V_stack`. -/
def tapFinCoordTrue {D : Nat} (v : Fin D → Int) (wire : Nat → Nat → Int) (t : Nat) : Int :=
  sumInt (fun j => (if hj : j < D then v ⟨j, hj⟩ else 0) * wire t j) D

theorem tap_stack_coord_probe {D R1 R2 R3 : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (wire : Nat → Nat → Int) (t : Nat) (m1 : Fin R1) :
    tapCoordTrueDense D (tapStackMatrixNat V_probe V_jpp idx_neuron) wire t m1.val =
      tapFinCoordTrue (V_probe m1) wire t := by
  unfold tapCoordTrueDense tapFinCoordTrue
  apply sumInt_congr
  intro j hj
  unfold tapStackMatrixNat tapStackMatrix
  have hlt : m1.val < R1 + R2 + R3 := by omega
  simp only [hlt, hj, m1.isLt, ↓reduceDIte]

theorem tap_stack_coord_jpp {D R1 R2 R3 : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (wire : Nat → Nat → Int) (t : Nat) (m2 : Fin R2) :
    tapCoordTrueDense D (tapStackMatrixNat V_probe V_jpp idx_neuron) wire t (R1 + m2.val) =
      tapFinCoordTrue (V_jpp m2) wire t := by
  unfold tapCoordTrueDense tapFinCoordTrue
  apply sumInt_congr
  intro j hj
  unfold tapStackMatrixNat tapStackMatrix
  have hlt : R1 + m2.val < R1 + R2 + R3 := by omega
  have hnot1 : ¬ (R1 + m2.val < R1) := by omega
  have hlt2 : R1 + m2.val < R1 + R2 := by omega
  simp only [hlt, hj, hnot1, hlt2, ↓reduceDIte]
  have hfin : (⟨R1 + m2.val - R1, by omega⟩ : Fin R2) = m2 := Fin.ext (Nat.add_sub_cancel_left R1 m2.val)
  rw [hfin]

theorem tap_stack_coord_neuron {D R1 R2 R3 : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (wire : Nat → Nat → Int) (t : Nat) (m3 : Fin R3) :
    tapCoordTrueDense D (tapStackMatrixNat V_probe V_jpp idx_neuron) wire t (R1 + R2 + m3.val) =
      tapCoordTrueSparse idx_neuron wire t m3 := by
  rw [← tap_coord_true_sparse_eq_dense idx_neuron wire t m3]
  unfold tapCoordTrueDense
  apply sumInt_congr
  intro j hj
  unfold tapStackMatrixNat tapStackMatrix sparseToDenseNat
  have hlt : R1 + R2 + m3.val < R1 + R2 + R3 := by omega
  have hnot1 : ¬ (R1 + R2 + m3.val < R1) := by omega
  have hnot2 : ¬ (R1 + R2 + m3.val < R1 + R2) := by omega
  simp only [hlt, hj, hnot1, hnot2, m3.isLt, ↓reduceDIte]
  have hfin : (⟨R1 + R2 + m3.val - (R1 + R2), by omega⟩ : Fin R3) = m3 :=
    Fin.ext (Nat.add_sub_cancel_left (R1 + R2) m3.val)
  rw [hfin]

/-- Every entry of `V_stack` is bounded in `[-S_v, S_v]` whenever `1 ≤ S_v` and both
    `V_probe` and `V_jpp` are bounded in `[-S_v, S_v]`. -/
theorem tap_stack_entry_abs_le {D R1 R2 R3 S_v : Nat}
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (hSv : 1 ≤ S_v)
    (hprobe : ∀ m j, -(S_v : Int) ≤ V_probe m j ∧ V_probe m j ≤ (S_v : Int))
    (hjpp : ∀ m j, -(S_v : Int) ≤ V_jpp m j ∧ V_jpp m j ≤ (S_v : Int))
    (m : Fin (R1 + R2 + R3)) (j : Nat) (hj : j < D) :
    -(S_v : Int) ≤ tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ∧
    tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ≤ (S_v : Int) := by
  unfold tapStackMatrixNat tapStackMatrix
  simp only [m.isLt, hj, ↓reduceDIte]
  split
  · exact hprobe _ _
  · split
    · exact hjpp _ _
    · unfold sparseToDense
      split <;> omega

/-- **Theorem T3a (Stacked Mixed-Row Honest Completeness)**:
    Honest stacked coordinates (probe scores + J++ projections + sparse neuron activations)
    pass the `|C| ≤ B_max` bound and satisfy `lhs(γ, z) = rhs(γ, z)` for ALL `(γ, z)`. -/
theorem tap_stack_honest_completeness
    (lt D R1 R2 R3 S_v max_abs_wire : Nat)
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (wire : Nat → Nat → Int)
    (hSv : 1 ≤ S_v)
    (hprobe : ∀ m j, -(S_v : Int) ≤ V_probe m j ∧ V_probe m j ≤ (S_v : Int))
    (hjpp : ∀ m j, -(S_v : Int) ≤ V_jpp m j ∧ V_jpp m j ≤ (S_v : Int))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < D →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int)) :
    let C_honest := tapStackCoords
      (fun t m1 => tapFinCoordTrue (V_probe m1) wire t)
      (fun t m2 => tapFinCoordTrue (V_jpp m2) wire t)
      (fun t m3 => tapCoordTrueSparse idx_neuron wire t m3)
    (∀ (t : Fin (2 ^ lt)) (m : Fin (R1 + R2 + R3)),
      -(tapBMax D S_v max_abs_wire : Int) ≤ C_honest t.val m.val ∧
      C_honest t.val m.val ≤ (tapBMax D S_v max_abs_wire : Int)) ∧
    (∀ (γ : GoldilocksE) (z : Fin lt → GoldilocksE),
      tapLhsDenseInt lt D (R1 + R2 + R3) (tapStackMatrixNat V_probe V_jpp idx_neuron) wire γ z =
      tapRhsInt lt (R1 + R2 + R3) C_honest γ z) := by
  have hV_stack : ∀ m : Fin (R1 + R2 + R3), ∀ j, j < D →
      -(S_v : Int) ≤ tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ∧
      tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ≤ (S_v : Int) :=
    fun m j hj => tap_stack_entry_abs_le V_probe V_jpp idx_neuron hSv hprobe hjpp m j hj
  have hcoord_eq : ∀ (t : Nat) (m : Fin (R1 + R2 + R3)),
      tapStackCoords
        (fun t m1 => tapFinCoordTrue (V_probe m1) wire t)
        (fun t m2 => tapFinCoordTrue (V_jpp m2) wire t)
        (fun t m3 => tapCoordTrueSparse idx_neuron wire t m3) t m.val =
      tapCoordTrueDense D (tapStackMatrixNat V_probe V_jpp idx_neuron) wire t m.val := by
    intro t m
    unfold tapStackCoords
    by_cases h1 : m.val < R1
    · simp only [h1, ↓reduceDIte]
      exact (tap_stack_coord_probe V_probe V_jpp idx_neuron wire t ⟨m.val, h1⟩).symm
    · by_cases h2 : m.val < R1 + R2
      · simp only [h1, h2, ↓reduceDIte]
        have heq := tap_stack_coord_jpp V_probe V_jpp idx_neuron wire t ⟨m.val - R1, by omega⟩
        have hidx : R1 + (m.val - R1) = m.val := by omega
        rw [hidx] at heq
        exact heq.symm
      · simp only [h1, h2, m.isLt, ↓reduceDIte]
        have heq := tap_stack_coord_neuron V_probe V_jpp idx_neuron wire t ⟨m.val - (R1 + R2), by omega⟩
        have hidx : R1 + R2 + (m.val - (R1 + R2)) = m.val := by omega
        rw [hidx] at heq
        exact heq.symm
  have hcomp := tap_dense_honest_completeness lt D (R1 + R2 + R3) S_v max_abs_wire
    (tapStackMatrixNat V_probe V_jpp idx_neuron) wire hV_stack hw
  dsimp only
  constructor
  · intro t m
    rw [hcoord_eq t.val m]
    exact hcomp.1 t m
  · intro γ z
    rw [hcomp.2 γ z]
    unfold tapRhsInt jspaceRhsInt jspaceRhs
    congr 1
    funext m
    congr 1
    funext x
    dsimp only
    rw [← hcoord_eq (boolVecToFin x).val m]

/-- **Theorem T3b (`tap_stack_soundness_GoldilocksE`) — Stacked Mixed-Row Non-Masking Soundness**:
    Given a stacked matrix `V_stack` combining `R1` probe rows + `R2` J++ SVD rows +
    `R3` sparse neuron rows (`R = R1 + R2 + R3`), a forgery in ANY SINGLE ROW
    (probe, J++, OR sparse neuron) triggers the EXACT same `(lt + R - 1) * (p^3)^lt` cheating
    bound out of `(p^3)^(lt + 1)` in BOTH reverse-order (`γ` first) and same-order (`z` first)!
    No row can mask an error in another row! -/
theorem tap_stack_soundness_GoldilocksE
    (lt D R1 R2 R3 S_v max_abs_wire : Nat)
    (V_probe : Fin R1 → Fin D → Int)
    (V_jpp : Fin R2 → Fin D → Int)
    (idx_neuron : Fin R3 → Fin D)
    (wire : Nat → Nat → Int)
    (C_probe : Nat → Fin R1 → Int)
    (C_jpp : Nat → Fin R2 → Int)
    (C_neuron : Nat → Fin R3 → Int)
    (hSv : 1 ≤ S_v)
    (hcap : tapBMax D S_v max_abs_wire ≤ MI_TAP_MAX_BMAX)
    (hprobe : ∀ m j, -(S_v : Int) ≤ V_probe m j ∧ V_probe m j ≤ (S_v : Int))
    (hjpp : ∀ m j, -(S_v : Int) ≤ V_jpp m j ∧ V_jpp m j ≤ (S_v : Int))
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < D →
      -(max_abs_wire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (max_abs_wire : Int))
    (hpub_probe : ∀ (t : Fin (2 ^ lt)) (m : Fin R1),
      -(tapBMax D S_v max_abs_wire : Int) ≤ C_probe t.val m ∧
      C_probe t.val m ≤ (tapBMax D S_v max_abs_wire : Int))
    (hpub_jpp : ∀ (t : Fin (2 ^ lt)) (m : Fin R2),
      -(tapBMax D S_v max_abs_wire : Int) ≤ C_jpp t.val m ∧
      C_jpp t.val m ≤ (tapBMax D S_v max_abs_wire : Int))
    (hpub_neuron : ∀ (t : Fin (2 ^ lt)) (m : Fin R3),
      -(tapBMax D S_v max_abs_wire : Int) ≤ C_neuron t.val m ∧
      C_neuron t.val m ≤ (tapBMax D S_v max_abs_wire : Int))
    (hforge :
      (∃ (t : Fin (2 ^ lt)) (m1 : Fin R1), C_probe t.val m1 ≠ tapFinCoordTrue (V_probe m1) wire t.val) ∨
      (∃ (t : Fin (2 ^ lt)) (m2 : Fin R2), C_jpp t.val m2 ≠ tapFinCoordTrue (V_jpp m2) wire t.val) ∨
      (∃ (t : Fin (2 ^ lt)) (m3 : Fin R3), C_neuron t.val m3 ≠ tapCoordTrueSparse idx_neuron wire t.val m3)) :
    let V_stack := tapStackMatrixNat V_probe V_jpp idx_neuron
    let C_stack := tapStackCoords C_probe C_jpp C_neuron
    countPairPredGammaFirst lt (fun γ z =>
      tapLhsDenseInt lt D (R1 + R2 + R3) V_stack wire γ z = tapRhsInt lt (R1 + R2 + R3) C_stack γ z) ≤
      (lt + (R1 + R2 + R3) - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      tapLhsDenseInt lt D (R1 + R2 + R3) V_stack wire γ z = tapRhsInt lt (R1 + R2 + R3) C_stack γ z) ≤
      (lt + (R1 + R2 + R3) - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  have hV_stack : ∀ m : Fin (R1 + R2 + R3), ∀ j, j < D →
      -(S_v : Int) ≤ tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ∧
      tapStackMatrixNat V_probe V_jpp idx_neuron m.val j ≤ (S_v : Int) :=
    fun m j hj => tap_stack_entry_abs_le V_probe V_jpp idx_neuron hSv hprobe hjpp m j hj
  have hpub_stack : ∀ (t : Fin (2 ^ lt)) (m : Fin (R1 + R2 + R3)),
      -(tapBMax D S_v max_abs_wire : Int) ≤ tapStackCoords C_probe C_jpp C_neuron t.val m.val ∧
      tapStackCoords C_probe C_jpp C_neuron t.val m.val ≤ (tapBMax D S_v max_abs_wire : Int) := by
    intro t m
    unfold tapStackCoords
    by_cases h1 : m.val < R1
    · simp only [h1, ↓reduceDIte]; exact hpub_probe t ⟨m.val, h1⟩
    · by_cases h2 : m.val < R1 + R2
      · simp only [h1, h2, ↓reduceDIte]; exact hpub_jpp t ⟨m.val - R1, by omega⟩
      · simp only [h1, h2, m.isLt, ↓reduceDIte]; exact hpub_neuron t ⟨m.val - (R1 + R2), by omega⟩
  have hforge_stack : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin (R1 + R2 + R3)),
      tapStackCoords C_probe C_jpp C_neuron tStar.val mStar.val ≠
      tapCoordTrueDense D (tapStackMatrixNat V_probe V_jpp idx_neuron) wire tStar.val mStar.val := by
    rcases hforge with ⟨t, m1, hne⟩ | ⟨t, m2, hne⟩ | ⟨t, m3, hne⟩
    · refine ⟨t, ⟨m1.val, by omega⟩, ?_⟩
      unfold tapStackCoords
      simp only [m1.isLt, ↓reduceDIte]
      rw [tap_stack_coord_probe]
      exact hne
    · refine ⟨t, ⟨R1 + m2.val, by omega⟩, ?_⟩
      unfold tapStackCoords
      have hnot1 : ¬ (R1 + m2.val < R1) := by omega
      have hlt2 : R1 + m2.val < R1 + R2 := by omega
      simp only [hnot1, hlt2, ↓reduceDIte]
      have hfin : (⟨R1 + m2.val - R1, by omega⟩ : Fin R2) = m2 :=
        Fin.ext (Nat.add_sub_cancel_left R1 m2.val)
      rw [hfin, tap_stack_coord_jpp]
      exact hne
    · refine ⟨t, ⟨R1 + R2 + m3.val, by omega⟩, ?_⟩
      unfold tapStackCoords
      have hnot1 : ¬ (R1 + R2 + m3.val < R1) := by omega
      have hnot2 : ¬ (R1 + R2 + m3.val < R1 + R2) := by omega
      have hlt3 : R1 + R2 + m3.val < R1 + R2 + R3 := by omega
      simp only [hnot1, hnot2, hlt3, ↓reduceDIte]
      have hfin : (⟨R1 + R2 + m3.val - (R1 + R2), by omega⟩ : Fin R3) = m3 :=
        Fin.ext (Nat.add_sub_cancel_left (R1 + R2) m3.val)
      rw [hfin, tap_stack_coord_neuron]
      exact hne
  exact tap_dense_soundness_GoldilocksE lt D (R1 + R2 + R3) S_v max_abs_wire
    (tapStackMatrixNat V_probe V_jpp idx_neuron) wire (tapStackCoords C_probe C_jpp C_neuron)
    hcap hV_stack hw hpub_stack hforge_stack

/-! ### Multi-Slot Independence & Composition for `MI_LINEAR_TAP` (`S ≤ 256`) -/

/-- Specification of one `MI_LINEAR_TAP` slot mirroring `MITapSlot` in `plan_rounds.h`. -/
structure MITapSlotSpec where
  active : Bool
  layer : Nat
  siteId : TapSiteId
  reprKind : TapReprKind
  siteDim : Nat
  rows : Nat
  maxAbsV : Nat
  maxAbsWire : Nat
  deriving DecidableEq, Repr

/-- Predicate deciding whether a tap slot is active in layer group `G_g` (group size `Lam`). -/
def tapSlotActiveInGroup (Lam g : Nat) (slot : MITapSlotSpec) : Bool :=
  slot.active && (slot.layer / Lam == g)

/-- Linear-claim residual emitted by one `MI_LINEAR_TAP` slot in layer group `G_g`. -/
def tapGroupSlotResidual {F : Type} [Field F]
    (Lam g : Nat) (slot : MITapSlotSpec)
    (lhs rhs : F) : F :=
  if tapSlotActiveInGroup Lam g slot then lhs - rhs else 0

theorem tap_slot_inactive_trivial {F : Type} [Field F]
    (Lam g : Nat) (slot : MITapSlotSpec) (lhs rhs : F)
    (hnot : slot.active = false ∨ slot.layer / Lam ≠ g) :
    tapGroupSlotResidual Lam g slot lhs rhs = 0 := by
  unfold tapGroupSlotResidual tapSlotActiveInGroup
  rcases hnot with hact | hgrp
  · simp [hact]
  · have hbeq : (slot.layer / Lam == g) = false := beq_false_of_ne hgrp
    simp [hbeq]

theorem tap_slot_unique_group (Lam g : Nat) (slot : MITapSlotSpec)
    (hact : slot.active = true) :
    tapSlotActiveInGroup Lam g slot = true ↔ g = slot.layer / Lam := by
  unfold tapSlotActiveInGroup
  simp only [hact, Bool.true_and, beq_iff_eq]
  exact eq_comm

/-- Combined power-batching soundness when `K` existing group claims (`MI_BANK` / `MI_JSPACE` / layer)
    compose with `S` `MI_LINEAR_TAP` slot claims in `G_g`. -/
theorem tap_combined_batch_soundness {E : Type} [FiniteField E] (K S : Nat)
    (existingRes : Fin K → E) (tapRes : Fin S → E)
    (hbad : (∃ k : Fin K, existingRes k ≠ 0) ∨ (∃ s : Fin S, tapRes s ≠ 0)) :
    countFieldPred (fun θ : E =>
      batchSumPow (K + S) (concatGroupResiduals K S existingRes tapRes) θ = 0) ≤
    (K + S) - 1 :=
  jspace_combined_batch_soundness K S existingRes tapRes hbad

/-! ### Multi-Model Concrete Parameter & Soundness Theorems (Non-Vacuity) -/

/-- Exact soundness error numerator `(lt + R - 1)` for a single `MI_LINEAR_TAP` slot. -/
def tapErrorNum (lt R : Nat) : Nat := lt + R - 1

/-- **Model 1 — Llama-3-8B Stacked L15 Tap**
    (`site_dim = 4096, R = 130 = 2 probes + 128 J++ SVD, S_v = 32767, max_abs_wire = 2047, lt = 8, T = 256`):
    - `B_max = 274,735,304,704 ≤ 2^48`, `2 * B_max < GOLDILOCKS_P`
    - `tapErrorNum 8 130 = 137`
    - `137 * 2^184 < GOLDILOCKS_P ^ 3` (>184-bit soundness!). -/
theorem tap_llama3_8b_stacked_L15_params :
    2 ^ 8 = 256 ∧
    tapBMax 4096 32767 2047 = 274735304704 ∧
    tapBMax 4096 32767 2047 ≤ MI_TAP_MAX_BMAX ∧
    2 * tapBMax 4096 32767 2047 < GOLDILOCKS_P ∧
    tapErrorNum 8 130 = 137 ∧
    137 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  decide

/-- **Model 2 — Llama-3-8B Goodfire MLP Sparse Neuron Tap (Future / Not Wired at `zt_g`)**
    (`site_dim = 14336, R = 64, S_v = 1, max_abs_wire = 4095, lt = 8, T = 256`):
    *Note:* MLP sites `3 (s)` / `4 (u)` have `TapSiteId.wiredInG = false` and are currently
    refused by `cp_prove`/`cp_verify` (`mi-linear-tap-site-unsupported`); this theorem verifies
    model-agnostic no-wrap and soundness capacity for future long-table MLP wiring.
    - `B_max = 58,705,920 ≤ 2^48`, `2 * B_max < GOLDILOCKS_P`
    - `tapErrorNum 8 64 = 71`
    - `71 * 2^185 < GOLDILOCKS_P ^ 3` (>185-bit soundness!). -/
theorem tap_llama3_8b_goodfire_mlp_sparse_params :
    2 ^ 8 = 256 ∧
    tapBMax 14336 1 4095 = 58705920 ∧
    tapBMax 14336 1 4095 ≤ MI_TAP_MAX_BMAX ∧
    2 * tapBMax 14336 1 4095 < GOLDILOCKS_P ∧
    tapErrorNum 8 64 = 71 ∧
    71 * 2 ^ 185 < GOLDILOCKS_P ^ 3 := by
  decide

/-- **Model 3 — 70B-Class Future Model MLP Dense Tap (Future / Not Wired at `zt_g`)**
    (`site_dim = 32768, R = 1024, S_v = 32767, max_abs_wire = 4095, lt = 12, T = 4096`):
    *Note:* MLP sites `3 (s)` / `4 (u)` have `TapSiteId.wiredInG = false` and are currently
    refused by `cp_prove`/`cp_verify` (`mi-linear-tap-site-unsupported`); this theorem verifies
    model-agnostic no-wrap and soundness headroom at the maximum 70B-class parameter ceiling.
    - `2^12 = 4096`
    - `B_max = 4,396,838,584,320 ≤ 2^48`, `2 * B_max < GOLDILOCKS_P`
    - `tapErrorNum 12 1024 = 1035`
    - `1035 * 2^181 < GOLDILOCKS_P ^ 3` (>181-bit soundness!). -/
theorem tap_70b_mlp_dense_params :
    2 ^ 12 = 4096 ∧
    tapBMax 32768 32767 4095 = 4396838584320 ∧
    tapBMax 32768 32767 4095 ≤ MI_TAP_MAX_BMAX ∧
    2 * tapBMax 32768 32767 4095 < GOLDILOCKS_P ∧
    tapErrorNum 12 1024 = 1035 ∧
    1035 * 2 ^ 181 < GOLDILOCKS_P ^ 3 := by
  decide

/-! ### Aeneas-Ready Pure Functional Spec Structure & Refinement Theorems

The definitions below (`tapCheckBounds`, `tapCheckSparseIndices`, `tapCheckCoordsRange`,
`tapFoldWeightsDense`, `tapFoldWeightsSparse`, `tapEvalRhs`, `tapVerifySlot`) are written
as pure total functions over `Array` / `Nat` / `Int` / `Fin` / `GoldilocksE` with explicit
bounds validation matching `prover/mi/plan_rounds.h` 1-to-1, so a future safe Rust crate
lifted via Charon + Aeneas can prove direct functional refinement against them and
immediately inherit Theorems T1, T2, and T3!
-/

/-- Pure parameter bundle mirroring `mi_tap_check_no_overflow` inputs. -/
structure TapSlotParams where
  siteDim : Nat
  seqLen : Nat
  rows : Nat
  maxAbsV : Nat
  maxAbsWire : Nat
  reprKind : TapReprKind
  deriving DecidableEq, Repr

/-- **Aeneas Spec 1 (`tapCheckBounds`)**:
    Pure parameter & no-overflow validator mirroring `mi_tap_check_no_overflow`. -/
def tapCheckBounds (p : TapSlotParams) : Bool :=
  decide (1 ≤ p.siteDim) && decide (p.siteDim ≤ MI_TAP_MAX_DIM) &&
  decide (2 ≤ p.seqLen) && decide (p.seqLen ≤ MI_TAP_MAX_T) &&
  decide (1 ≤ p.rows) && decide (p.rows ≤ MI_TAP_MAX_ROWS) &&
  decide (1 ≤ p.maxAbsV) && decide (p.maxAbsV ≤ MI_TAP_MAX_ABS_V) &&
  decide (1 ≤ p.maxAbsWire) && decide (p.maxAbsWire ≤ MI_TAP_MAX_ABS_WIRE) &&
  decide (tapBMax p.siteDim p.maxAbsV p.maxAbsWire ≤ MI_TAP_MAX_BMAX) &&
  (match p.reprKind with
   | .dense         => true
   | .sparseIndices => decide (p.maxAbsV = 1))

/-- Soundness of `tapCheckBounds`: passing guarantees every policy invariant plus `2 * B_max < p`. -/
theorem tapCheckBounds_sound {p : TapSlotParams} (h : tapCheckBounds p = true) :
    1 ≤ p.siteDim ∧ p.siteDim ≤ MI_TAP_MAX_DIM ∧
    2 ≤ p.seqLen ∧ p.seqLen ≤ MI_TAP_MAX_T ∧
    1 ≤ p.rows ∧ p.rows ≤ MI_TAP_MAX_ROWS ∧
    1 ≤ p.maxAbsV ∧ p.maxAbsV ≤ MI_TAP_MAX_ABS_V ∧
    1 ≤ p.maxAbsWire ∧ p.maxAbsWire ≤ MI_TAP_MAX_ABS_WIRE ∧
    tapBMax p.siteDim p.maxAbsV p.maxAbsWire ≤ MI_TAP_MAX_BMAX ∧
    2 * tapBMax p.siteDim p.maxAbsV p.maxAbsWire < GOLDILOCKS_P ∧
    (p.reprKind = .sparseIndices → p.maxAbsV = 1) := by
  unfold tapCheckBounds at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hd1, hd2⟩, ht1⟩, ht2⟩, hr1⟩, hr2⟩, hv1⟩, hv2⟩, hw1⟩, hw2⟩, hbmax⟩, hrepr⟩
  refine ⟨hd1, hd2, ht1, ht2, hr1, hr2, hv1, hv2, hw1, hw2, hbmax, tap_bmax_nowrap_of_le hbmax, ?_⟩
  intro hsp
  rw [hsp] at hrepr
  exact of_decide_eq_true hrepr

/-- Pure structurally recursive checker for strictly increasing sparse indices `< siteDim`:
    `0 ≤ indices[0] < indices[1] < ... < indices[R-1] < siteDim`. -/
def tapCheckSparseIndicesAux (siteDim : Nat) (indices : Array Nat) :
    Nat → Nat → Option Nat → Bool
  | 0, _, _ => true
  | rem + 1, i, prev =>
    if h : i < indices.size then
      let v := indices[i]
      let okBounds := decide (v < siteDim)
      let okOrder := match prev with
        | none => true
        | some p => decide (p < v)
      okBounds && okOrder && tapCheckSparseIndicesAux siteDim indices rem (i + 1) (some v)
    else
      true

def tapCheckSparseIndices (siteDim : Nat) (indices : Array Nat) : Bool :=
  tapCheckSparseIndicesAux siteDim indices indices.size 0 none

private theorem tapCheckSparseIndicesAux_sound (siteDim : Nat) (indices : Array Nat) :
    ∀ (rem i : Nat) (prev : Option Nat),
      i + rem = indices.size →
      tapCheckSparseIndicesAux siteDim indices rem i prev = true →
      (∀ k (hk : k < indices.size), i ≤ k → indices[k] < siteDim) ∧
      (∀ p, prev = some p → ∀ k (hk : k < indices.size), i ≤ k → p < indices[k]) ∧
      (∀ k1 k2 (hk1 : k1 < indices.size) (hk2 : k2 < indices.size),
        i ≤ k1 → k1 < k2 → indices[k1] < indices[k2]) := by
  intro rem
  induction rem with
  | zero =>
    intro i prev hsum _
    refine ⟨fun k hk hik => by omega, fun _ _ k hk hik => by omega, fun k1 _ hk1 _ hik1 _ => by omega⟩
  | succ rem ih =>
    intro i prev hsum hok
    have hi : i < indices.size := by omega
    unfold tapCheckSparseIndicesAux at hok
    simp only [hi, ↓reduceDIte, Bool.and_eq_true, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨hbd, hord⟩, hrest⟩
    rcases ih (i + 1) (some indices[i]) (by omega) hrest with ⟨hbd_rest, hgt_rest, hmono_rest⟩
    refine ⟨?_, ?_, ?_⟩
    · intro k hk hik
      by_cases hki : k = i
      · subst hki; exact hbd
      · exact hbd_rest k hk (by omega)
    · intro p hp k hk hik
      rw [hp] at hord
      have hpi : p < indices[i] := of_decide_eq_true hord
      by_cases hki : k = i
      · subst hki; exact hpi
      · have hilt := hgt_rest indices[i] rfl k hk (by omega)
        omega
    · intro k1 k2 hk1 hk2 hik1 hk12
      by_cases h1i : k1 = i
      · subst h1i
        exact hgt_rest indices[k1] rfl k2 hk2 (by omega)
      · exact hmono_rest k1 k2 hk1 hk2 (by omega) hk12

/-- Soundness of `tapCheckSparseIndices`: every index is `< siteDim`, strictly increasing,
    and therefore injective! -/
theorem tapCheckSparseIndices_sound {siteDim : Nat} {indices : Array Nat}
    (h : tapCheckSparseIndices siteDim indices = true) :
    (∀ k (hk : k < indices.size), indices[k] < siteDim) ∧
    (∀ k1 k2 (hk1 : k1 < indices.size) (hk2 : k2 < indices.size),
      k1 < k2 → indices[k1] < indices[k2]) ∧
    (∀ k1 k2 (hk1 : k1 < indices.size) (hk2 : k2 < indices.size),
      indices[k1] = indices[k2] → k1 = k2) := by
  rcases tapCheckSparseIndicesAux_sound siteDim indices indices.size 0 none (Nat.zero_add _) h with
    ⟨hbd, _, hmono⟩
  refine ⟨fun k hk => hbd k hk (Nat.zero_le k),
          fun k1 k2 hk1 hk2 hlt => hmono k1 k2 hk1 hk2 (Nat.zero_le k1) hlt,
          fun k1 k2 hk1 hk2 heq => ?_⟩
  rcases Nat.lt_trichotomy k1 k2 with hlt | hsame | hgt
  · have := hmono k1 k2 hk1 hk2 (Nat.zero_le k1) hlt; omega
  · exact hsame
  · have := hmono k2 k1 hk2 hk1 (Nat.zero_le k2) hgt; omega

/-- Signed `INT64_MIN`-safe range checker over an `Array Int` (never calls `abs`, directly
    checking `-(bMax : Int) ≤ x ∧ x ≤ (bMax : Int)`). -/
def tapCheckCoordsRangeAux (bMax : Nat) (arr : Array Int) : Nat → Nat → Bool
  | 0, _ => true
  | rem + 1, i =>
    if h : i < arr.size then
      let v := arr[i]
      decide (-(bMax : Int) ≤ v) && decide (v ≤ (bMax : Int)) &&
        tapCheckCoordsRangeAux bMax arr rem (i + 1)
    else
      true

def tapCheckCoordsRange (bMax : Nat) (arr : Array Int) : Bool :=
  tapCheckCoordsRangeAux bMax arr arr.size 0

private theorem tapCheckCoordsRangeAux_sound (bMax : Nat) (arr : Array Int) :
    ∀ (rem i : Nat), i + rem = arr.size →
      tapCheckCoordsRangeAux bMax arr rem i = true →
      ∀ k (hk : k < arr.size), i ≤ k →
        -(bMax : Int) ≤ arr[k] ∧ arr[k] ≤ (bMax : Int) := by
  intro rem
  induction rem with
  | zero => intro i hsum _ k hk hik; omega
  | succ rem ih =>
    intro i hsum hok k hk hik
    have hi : i < arr.size := by omega
    unfold tapCheckCoordsRangeAux at hok
    simp only [hi, ↓reduceDIte, Bool.and_eq_true, decide_eq_true_eq] at hok
    rcases hok with ⟨⟨hlo, hhi⟩, hrest⟩
    by_cases hki : k = i
    · subst hki; exact ⟨hlo, hhi⟩
    · exact ih (i + 1) (by omega) hrest k hk (by omega)

theorem tapCheckCoordsRange_sound {bMax : Nat} {arr : Array Int}
    (h : tapCheckCoordsRange bMax arr = true) :
    ∀ k (hk : k < arr.size), -(bMax : Int) ≤ arr[k] ∧ arr[k] ≤ (bMax : Int) :=
  fun k hk => tapCheckCoordsRangeAux_sound bMax arr arr.size 0 (Nat.zero_add _) h k hk (Nat.zero_le k)

theorem tapCheckCoordsRange_getD {bMax : Nat} {arr : Array Int}
    (h : tapCheckCoordsRange bMax arr = true) (k : Nat) :
    -(bMax : Int) ≤ arr.getD k 0 ∧ arr.getD k 0 ≤ (bMax : Int) := by
  unfold Array.getD
  split
  · rename_i hk; exact tapCheckCoordsRange_sound h k hk
  · omega

/-- **Aeneas Spec 2 (`tapFoldWeightsDense`)**:
    Pure array-returning dense weight folding:
    given flat row-major `V` (`V[m * siteDim + j]`) and `γ : GoldilocksE`,
    returns `w : Array GoldilocksE` of size `siteDim` with
    `w[j] = ∑_{m < rows} γ^m * intToE(V[m * siteDim + j])`. -/
def tapFoldWeightsDense (rows siteDim : Nat) (V : Array Int) (γ : GoldilocksE) :
    Array GoldilocksE :=
  Array.ofFn fun (j : Fin siteDim) =>
    batchSumPow rows (fun m => intToE (V.getD (m.val * siteDim + j.val) 0)) γ

theorem tapFoldWeightsDense_size (rows siteDim : Nat) (V : Array Int) (γ : GoldilocksE) :
    (tapFoldWeightsDense rows siteDim V γ).size = siteDim := by
  simp [tapFoldWeightsDense]

theorem tapFoldWeightsDense_getElem (rows siteDim : Nat) (V : Array Int) (γ : GoldilocksE)
    (j : Nat) (hj : j < siteDim) :
    (tapFoldWeightsDense rows siteDim V γ)[j]'(by rw [tapFoldWeightsDense_size]; exact hj) =
      tapFoldedWeightDense rows (fun m j' => intToE (V.getD (m.val * siteDim + j') 0)) γ j := by
  simp [tapFoldWeightsDense, tapFoldedWeightDense, jspaceFoldedWeight]

/-- **Aeneas Spec 3 (`tapFoldWeightsSparse`)**:
    Pure array-returning sparse weight folding:
    given `indices : Array Nat` (`rows` column indices) and `γ : GoldilocksE`,
    returns `w : Array GoldilocksE` of size `siteDim` with
    `w[j] = ∑_{m < rows, indices[m] = j} γ^m`. -/
def tapFoldWeightsSparse (rows siteDim : Nat) (indices : Array Nat) (γ : GoldilocksE) :
    Array GoldilocksE :=
  Array.ofFn fun (j : Fin siteDim) =>
    batchSumPow rows (fun m => if indices.getD m.val siteDim == j.val then (1 : GoldilocksE) else 0) γ

theorem tapFoldWeightsSparse_size (rows siteDim : Nat) (indices : Array Nat) (γ : GoldilocksE) :
    (tapFoldWeightsSparse rows siteDim indices γ).size = siteDim := by
  simp [tapFoldWeightsSparse]

/-- Build a verified `Fin rows → Fin siteDim` function from an array passing `tapCheckSparseIndices`. -/
def tapSparseIdxFn {rows siteDim : Nat} (indices : Array Nat)
    (hsz : indices.size = rows)
    (hok : tapCheckSparseIndices siteDim indices = true) : Fin rows → Fin siteDim :=
  fun m => ⟨indices[m.val]'(by omega), (tapCheckSparseIndices_sound hok).1 m.val (by omega)⟩

/-- Exact refinement theorem: `tapFoldWeightsSparse` matches `tapFoldSparseSum` (and hence
    dense folding with `sparseToDense`) at every coordinate `j < siteDim`! -/
theorem tapFoldWeightsSparse_eq_sparseSum {rows siteDim : Nat}
    (indices : Array Nat) (hsz : indices.size = rows)
    (hok : tapCheckSparseIndices siteDim indices = true)
    (γ : GoldilocksE) (j : Fin siteDim) :
    (tapFoldWeightsSparse rows siteDim indices γ)[j.val]'(by rw [tapFoldWeightsSparse_size]; exact j.isLt) =
      tapFoldSparseSum (tapSparseIdxFn indices hsz hok) γ j := by
  rw [tap_fold_sparse_eq_dense_field]
  simp only [tapFoldWeightsSparse, Array.getElem_ofFn, tapFoldedWeightDense,
             jspaceFoldedWeight, sparseToDenseField, tapSparseIdxFn]
  congr 1
  funext m
  have hm : m.val < indices.size := by omega
  simp only [Array.getD, hm, ↓reduceDIte, beq_iff_eq]
  by_cases heq : j.val = indices[m.val]
  · simp [heq]
  · have hne : indices[m.val] ≠ j.val := fun h => heq h.symm
    simp [heq, hne]

/-- **1-to-1 C++/Rust Scatter Parity (`tapFoldWeightsSparse_hit`)**:
    When `indices` passes `tapCheckSparseIndices` (strictly increasing `< siteDim`),
    `tapFoldWeightsSparse` puts `γ^m` at `w[indices[m]]` — matching `plan_rounds.h:2057`
    (`w[idx] = gamma_pow[m]`) identically! -/
theorem tapFoldWeightsSparse_hit {rows siteDim : Nat}
    (indices : Array Nat) (hsz : indices.size = rows)
    (hok : tapCheckSparseIndices siteDim indices = true)
    (γ : GoldilocksE) (m : Fin rows) :
    let j : Fin siteDim := tapSparseIdxFn indices hsz hok m
    (tapFoldWeightsSparse rows siteDim indices γ)[j.val]'(by rw [tapFoldWeightsSparse_size]; exact j.isLt) =
      Field.fpow γ m.val := by
  intro j
  rw [tapFoldWeightsSparse_eq_sparseSum indices hsz hok γ j]
  apply tap_fold_sparse_injective_hit (tapSparseIdxFn indices hsz hok)
  intro m1 m2 heq
  have hval : indices[m1.val]'(by omega) = indices[m2.val]'(by omega) := congrArg Fin.val heq
  exact Fin.ext ((tapCheckSparseIndices_sound hok).2.2 m1.val m2.val (by omega) (by omega) hval)

/-- **1-to-1 C++/Rust Scatter Parity (`tapFoldWeightsSparse_miss`)**:
    At every column `j < siteDim` not in `indices`, `tapFoldWeightsSparse` is `0`. -/
theorem tapFoldWeightsSparse_miss {rows siteDim : Nat}
    (indices : Array Nat) (hsz : indices.size = rows)
    (hok : tapCheckSparseIndices siteDim indices = true)
    (γ : GoldilocksE) (j : Fin siteDim)
    (hmiss : ∀ m : Fin rows, indices[m.val]'(by omega) ≠ j.val) :
    (tapFoldWeightsSparse rows siteDim indices γ)[j.val]'(by rw [tapFoldWeightsSparse_size]; exact j.isLt) = 0 := by
  rw [tapFoldWeightsSparse_eq_sparseSum indices hsz hok γ j]
  apply tap_fold_sparse_miss
  intro m heq
  exact hmiss m (congrArg Fin.val heq)

/-- **Aeneas Spec 4 (`tapEvalRhs`)**:
    Pure folded public-coordinate RHS evaluation over flat row-major `C_pub : Array Int`:
    `∑_{m < rows} γ^m * mle(t ↦ intToE(C_pub[t * rows + m]), z)`. -/
def tapEvalRhs (lt rows : Nat) (C_pub : Array Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : GoldilocksE :=
  batchSumPow rows
    (fun m => mle lt (fun x => intToE (C_pub.getD ((boolVecToFin x).val * rows + m.val) 0)) z)
    γ

theorem tapEvalRhs_eq_tapRhsInt (lt rows : Nat) (C_pub : Array Int)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) :
    tapEvalRhs lt rows C_pub γ z =
      tapRhsInt lt rows (fun t m => C_pub.getD (t * rows + m) 0) γ z := by
  rfl

/-- **Aeneas Spec 5 (`tapVerifySlot`)**:
    Pure end-to-end single-slot verifier over finite arrays, combining:
    1. `tapCheckBounds p` + `seqLen == 2^lt` + exact array size checks
    2. Signed `INT64_MIN`-safe coordinate range check `|C_pub| ≤ B_max`
    3. Representation-specific validation & weight folding (`tapFoldWeightsDense` or `tapFoldWeightsSparse`)
    4. Exact inner-product claim check `∑_{j < siteDim} w[j] * wireEvalAtZ[j] == tapEvalRhs(...)`. -/
def tapVerifySlot (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (indices : Array Nat) (C_pub : Array Int)
    (wireEvalAtZ : Array GoldilocksE)
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) : Bool :=
  if !tapCheckBounds p then false
  else if p.seqLen != 2 ^ lt then false
  else if C_pub.size != p.seqLen * p.rows then false
  else if wireEvalAtZ.size != p.siteDim then false
  else if !tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub then false
  else
    match p.reprKind with
    | .dense =>
      if V.size != p.rows * p.siteDim then false
      else if !tapCheckCoordsRange p.maxAbsV V then false
      else
        let w := tapFoldWeightsDense p.rows p.siteDim V γ
        let lhs := sumField (fun j => w.getD j 0 * wireEvalAtZ.getD j 0) p.siteDim
        let rhs := tapEvalRhs lt p.rows C_pub γ z
        decide (lhs = rhs)
    | .sparseIndices =>
      if indices.size != p.rows then false
      else if !tapCheckSparseIndices p.siteDim indices then false
      else
        let w := tapFoldWeightsSparse p.rows p.siteDim indices γ
        let lhs := sumField (fun j => w.getD j 0 * wireEvalAtZ.getD j 0) p.siteDim
        let rhs := tapEvalRhs lt p.rows C_pub γ z
        decide (lhs = rhs)

/-- Helper: `Array.getD` at an in-bounds index equals `arr[i]`. -/
private theorem array_getD_inbounds {α : Type} (arr : Array α) (i : Nat) (d : α) (h : i < arr.size) :
    arr.getD i d = arr[i] := by
  simp [Array.getD, h]

/-- Helper: when `wireEvalAtZ` holds the honest MLE wire evaluations `mle lt (wire · j) z`
    (verified by `G_g`'s sumcheck), the array inner product in `tapVerifySlot` equals `tapLhsDenseInt`. -/
private theorem tapVerifySlot_lhs_dense_eq (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (wire : Nat → Nat → Int) (wireEvalAtZ : Array GoldilocksE)
    (z : Fin lt → GoldilocksE)
    (hwe_sz : wireEvalAtZ.size = p.siteDim)
    (hwe_val : ∀ j (hj : j < p.siteDim),
      wireEvalAtZ[j]'(by omega) = mle lt (fun x => intToE (wire (boolVecToFin x).val j)) z)
    (γ : GoldilocksE) :
    sumField (fun j => (tapFoldWeightsDense p.rows p.siteDim V γ).getD j 0 * wireEvalAtZ.getD j 0) p.siteDim =
      tapLhsDenseInt lt p.siteDim p.rows (fun m j => V.getD (m * p.siteDim + j) 0) wire γ z := by
  unfold tapLhsDenseInt jspaceLhsInt jspaceLhs
  apply sumField_congr
  intro j hj
  have hw_lt : j < (tapFoldWeightsDense p.rows p.siteDim V γ).size := by
    rw [tapFoldWeightsDense_size]; exact hj
  have hwe_lt : j < wireEvalAtZ.size := by omega
  rw [array_getD_inbounds _ j 0 hw_lt, array_getD_inbounds _ j 0 hwe_lt,
      tapFoldWeightsDense_getElem p.rows p.siteDim V γ j hj, hwe_val j hj]
  rfl

/-- Helper: same for `SPARSE_INDICES` — array inner product in `tapVerifySlot` equals `tapLhsSparseInt`. -/
private theorem tapVerifySlot_lhs_sparse_eq (p : TapSlotParams) (lt : Nat)
    (indices : Array Nat) (hidx_sz : indices.size = p.rows)
    (hidx_ok : tapCheckSparseIndices p.siteDim indices = true)
    (wire : Nat → Nat → Int) (wireEvalAtZ : Array GoldilocksE)
    (z : Fin lt → GoldilocksE)
    (hwe_sz : wireEvalAtZ.size = p.siteDim)
    (hwe_val : ∀ j (hj : j < p.siteDim),
      wireEvalAtZ[j]'(by omega) = mle lt (fun x => intToE (wire (boolVecToFin x).val j)) z)
    (γ : GoldilocksE) :
    sumField (fun j => (tapFoldWeightsSparse p.rows p.siteDim indices γ).getD j 0 * wireEvalAtZ.getD j 0) p.siteDim =
      tapLhsSparseInt lt p.siteDim p.rows (tapSparseIdxFn indices hidx_sz hidx_ok) wire γ z := by
  unfold tapLhsSparseInt tapLhsSparse
  apply sumField_congr
  intro j hj
  have hw_lt : j < (tapFoldWeightsSparse p.rows p.siteDim indices γ).size := by
    rw [tapFoldWeightsSparse_size]; exact hj
  have hwe_lt : j < wireEvalAtZ.size := by omega
  simp only [hj, ↓reduceDIte]
  rw [array_getD_inbounds _ j 0 hw_lt, array_getD_inbounds _ j 0 hwe_lt,
      tapFoldWeightsSparse_eq_sparseSum indices hidx_sz hidx_ok γ ⟨j, hj⟩, hwe_val j hj]

/-- Helper: if a predicate over `GoldilocksE × GoldilocksE^lt` is identically false, both pair
    counts are `0`. -/
private theorem countPairPred_eq_zero_of_false (lt : Nat)
    (p : GoldilocksE → (Fin lt → GoldilocksE) → Prop)
    [d1 : ∀ γ, DecidablePred (p γ)] [d2 : ∀ z, DecidablePred (fun γ => p γ z)]
    (hfalse : ∀ γ z, ¬ p γ z) :
    @countPairPredGammaFirst GoldilocksE _ lt p d1 = 0 ∧
    @countPairPredZFirst GoldilocksE _ lt p d2 = 0 := by
  have hzero_rev : @countPairPredGammaFirst GoldilocksE _ lt p d1 = 0 := by
    unfold countPairPredGammaFirst countTuplePred
    have hmap :
        (FiniteField.elems (F := GoldilocksE)).map (fun γ =>
          ((allTuples GoldilocksE lt).filter (fun z => @decide (p γ z) (d1 γ z))).length) =
        (FiniteField.elems (F := GoldilocksE)).map (fun _ => 0) := by
      apply List.map_congr_left
      intro γ _
      have hflt : (allTuples GoldilocksE lt).filter (fun z => @decide (p γ z) (d1 γ z)) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro z _
        cases d1 γ z with
        | isTrue hp => exact absurd hp (hfalse γ z)
        | isFalse _ => exact Bool.false_ne_true
      rw [hflt]; rfl
    rw [hmap]
    induction (FiniteField.elems (F := GoldilocksE)) with
    | nil => rfl
    | cons _ t ih => simp [ih]
  have hzero_same : @countPairPredZFirst GoldilocksE _ lt p d2 = 0 := by
    rw [← @countPairPredGammaFirst_eq_ZFirst GoldilocksE _ lt p d1 d2]
    exact hzero_rev
  exact ⟨hzero_rev, hzero_same⟩

/-- **End-to-End Aeneas Refinement Soundness (`tapVerifySlot_sound_dense_GoldilocksE`)**:
    For ANY `DENSE` tap instance whose `wireEvalAtZ` matches `G_g`'s committed wire MLE,
    if the public coordinate array `C_pub` contains ANY single forged integer entry
    `C_pub[t* * R + m*] ≠ C_true_dense(t*, m*)`, then BOTH reverse-order (`γ` first) and
    same-order (`z` first) counts of `(γ, z) ∈ GoldilocksE × GoldilocksE^lt` accepted by
    the pure executable verifier `tapVerifySlot` are at most `(lt + p.rows - 1) * (p^3)^lt`! -/
theorem tapVerifySlot_sound_dense_GoldilocksE
    (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (indices : Array Nat) (C_pub : Array Int)
    (wire : Nat → Nat → Int)
    (hrepr : p.reprKind = .dense)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < p.siteDim →
      -(p.maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (p.maxAbsWire : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin p.rows),
      C_pub.getD (tStar.val * p.rows + mStar.val) 0 ≠
      tapCoordTrueDense p.siteDim (fun m j => V.getD (m * p.siteDim + j) 0) wire tStar.val mStar.val) :
    let wireEvalFn : (Fin lt → GoldilocksE) → Array GoldilocksE :=
      fun z => Array.ofFn fun (j : Fin p.siteDim) =>
        mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z
    countPairPredGammaFirst lt (fun γ z =>
      tapVerifySlot p lt V indices C_pub (wireEvalFn z) γ z = true) ≤
      (lt + p.rows - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      tapVerifySlot p lt V indices C_pub (wireEvalFn z) γ z = true) ≤
      (lt + p.rows - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  dsimp only
  by_cases hpre :
      tapCheckBounds p = true ∧
      p.seqLen = 2 ^ lt ∧
      C_pub.size = p.seqLen * p.rows ∧
      tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub = true ∧
      V.size = p.rows * p.siteDim ∧
      tapCheckCoordsRange p.maxAbsV V = true
  · rcases hpre with ⟨hbds, hseq, hcsz, hcrng, hvsz, hvrng⟩
    have hb := tapCheckBounds_sound hbds
    have hcap : tapBMax p.siteDim p.maxAbsV p.maxAbsWire ≤ MI_TAP_MAX_BMAX := hb.2.2.2.2.2.2.2.2.2.2.1
    have hV_bd : ∀ m : Fin p.rows, ∀ j, j < p.siteDim →
        -(p.maxAbsV : Int) ≤ V.getD (m.val * p.siteDim + j) 0 ∧
        V.getD (m.val * p.siteDim + j) 0 ≤ (p.maxAbsV : Int) :=
      fun m j _ => tapCheckCoordsRange_getD hvrng (m.val * p.siteDim + j)
    have hpub_bd : ∀ (t : Fin (2 ^ lt)) (m : Fin p.rows),
        -(tapBMax p.siteDim p.maxAbsV p.maxAbsWire : Int) ≤ C_pub.getD (t.val * p.rows + m.val) 0 ∧
        C_pub.getD (t.val * p.rows + m.val) 0 ≤ (tapBMax p.siteDim p.maxAbsV p.maxAbsWire : Int) :=
      fun t m => tapCheckCoordsRange_getD hcrng (t.val * p.rows + m.val)
    have hsnd := tap_dense_soundness_GoldilocksE lt p.siteDim p.rows p.maxAbsV p.maxAbsWire
      (fun m j => V.getD (m * p.siteDim + j) 0) wire (fun t m => C_pub.getD (t * p.rows + m) 0)
      hcap hV_bd hw hpub_bd hforge
    have heqv : ∀ γ z,
        tapVerifySlot p lt V indices C_pub
          (Array.ofFn fun (j : Fin p.siteDim) =>
            mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z) γ z = true ↔
        tapLhsDenseInt lt p.siteDim p.rows (fun m j => V.getD (m * p.siteDim + j) 0) wire γ z =
        tapRhsInt lt p.rows (fun t m => C_pub.getD (t * p.rows + m) 0) γ z := by
      intro γ z
      unfold tapVerifySlot
      have hwe_sz : (Array.ofFn fun (j : Fin p.siteDim) =>
          mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z).size = p.siteDim :=
        Array.size_ofFn
      simp only [hbds, hseq, hcsz, hwe_sz, hcrng, hrepr, hvsz, hvrng,
                 Bool.not_true, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [tapVerifySlot_lhs_dense_eq p lt V wire _ z hwe_sz (fun j hj => by simp) γ,
          tapEvalRhs_eq_tapRhsInt]
    rw [countPairPredGammaFirst_congr_iff lt _ _ heqv,
        countPairPredZFirst_congr_iff lt _ _ heqv]
    exact hsnd
  · -- Preconditions fail: `tapVerifySlot` rejects unconditionally (0 cheating pairs)!
    have hfalse : ∀ γ z,
        ¬ (tapVerifySlot p lt V indices C_pub
            (Array.ofFn fun (j : Fin p.siteDim) =>
              mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z) γ z = true) := by
      intro γ z htrue
      unfold tapVerifySlot at htrue
      have hwe_sz : (Array.ofFn fun (j : Fin p.siteDim) =>
          mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z).size = p.siteDim :=
        Array.size_ofFn
      have h1 : tapCheckBounds p = true := by
        cases hc : tapCheckBounds p
        · simp [hc] at htrue
        · rfl
      have h2 : p.seqLen = 2 ^ lt := by
        by_cases h : p.seqLen = 2 ^ lt
        · exact h
        · have hbne : (p.seqLen != 2 ^ lt) = true := bne_iff_ne.mpr h
          simp [h1, hbne] at htrue
      have h3 : C_pub.size = p.seqLen * p.rows := by
        simp [h1, h2] at htrue
        rw [h2]
        exact htrue.1
      have h4 : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub = true := by
        cases hc : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub
        · simp [h1, h2, h3, hwe_sz, hc] at htrue
        · rfl
      have h5 : V.size = p.rows * p.siteDim := by
        by_cases h : V.size = p.rows * p.siteDim
        · exact h
        · have hbne : (V.size != p.rows * p.siteDim) = true := bne_iff_ne.mpr h
          simp [h1, h2, h3, hwe_sz, h4, hrepr, hbne] at htrue
      have h6 : tapCheckCoordsRange p.maxAbsV V = true := by
        cases hc : tapCheckCoordsRange p.maxAbsV V
        · simp [h1, h2, h3, hwe_sz, h4, hrepr, h5, hc] at htrue
        · rfl
      exact hpre ⟨h1, h2, h3, h4, h5, h6⟩
    have ⟨hz1, hz2⟩ := countPairPred_eq_zero_of_false lt _ hfalse
    rw [hz1, hz2]
    exact ⟨Nat.zero_le _, Nat.zero_le _⟩

/-- **End-to-End Aeneas Refinement Soundness (`tapVerifySlot_sound_sparse_GoldilocksE`)**:
    Same exact theorem for `SPARSE_INDICES` tap instances! -/
theorem tapVerifySlot_sound_sparse_GoldilocksE
    (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (indices : Array Nat) (C_pub : Array Int)
    (wire : Nat → Nat → Int)
    (hrepr : p.reprKind = .sparseIndices)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < p.siteDim →
      -(p.maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (p.maxAbsWire : Int))
    (hforge : ∀ (hsz : indices.size = p.rows) (hok : tapCheckSparseIndices p.siteDim indices = true),
      ∃ (tStar : Fin (2 ^ lt)) (mStar : Fin p.rows),
        C_pub.getD (tStar.val * p.rows + mStar.val) 0 ≠
        tapCoordTrueSparse (tapSparseIdxFn indices hsz hok) wire tStar.val mStar) :
    let wireEvalFn : (Fin lt → GoldilocksE) → Array GoldilocksE :=
      fun z => Array.ofFn fun (j : Fin p.siteDim) =>
        mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z
    countPairPredGammaFirst lt (fun γ z =>
      tapVerifySlot p lt V indices C_pub (wireEvalFn z) γ z = true) ≤
      (lt + p.rows - 1) * (GOLDILOCKS_P ^ 3) ^ lt ∧
    countPairPredZFirst lt (fun γ z =>
      tapVerifySlot p lt V indices C_pub (wireEvalFn z) γ z = true) ≤
      (lt + p.rows - 1) * (GOLDILOCKS_P ^ 3) ^ lt := by
  dsimp only
  by_cases hpre :
      tapCheckBounds p = true ∧
      p.seqLen = 2 ^ lt ∧
      C_pub.size = p.seqLen * p.rows ∧
      tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub = true ∧
      indices.size = p.rows ∧
      tapCheckSparseIndices p.siteDim indices = true
  · rcases hpre with ⟨hbds, hseq, hcsz, hcrng, hisz, hiok⟩
    have hb := tapCheckBounds_sound hbds
    have hv1 : p.maxAbsV = 1 := hb.2.2.2.2.2.2.2.2.2.2.2.2 hrepr
    have hcap : tapBMax p.siteDim 1 p.maxAbsWire ≤ MI_TAP_MAX_BMAX := by
      rw [← hv1]
      exact hb.2.2.2.2.2.2.2.2.2.2.1
    have hpub_bd : ∀ (t : Fin (2 ^ lt)) (m : Fin p.rows),
        -(tapBMax p.siteDim 1 p.maxAbsWire : Int) ≤ C_pub.getD (t.val * p.rows + m.val) 0 ∧
        C_pub.getD (t.val * p.rows + m.val) 0 ≤ (tapBMax p.siteDim 1 p.maxAbsWire : Int) := by
      rw [← hv1]
      exact fun t m => tapCheckCoordsRange_getD hcrng (t.val * p.rows + m.val)
    have hsnd := tap_sparse_soundness_GoldilocksE lt p.siteDim p.rows p.maxAbsWire
      (tapSparseIdxFn indices hisz hiok) wire (fun t m => C_pub.getD (t * p.rows + m) 0)
      hcap hw hpub_bd (hforge hisz hiok)
    have heqv : ∀ γ z,
        tapVerifySlot p lt V indices C_pub
          (Array.ofFn fun (j : Fin p.siteDim) =>
            mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z) γ z = true ↔
        tapLhsSparseInt lt p.siteDim p.rows (tapSparseIdxFn indices hisz hiok) wire γ z =
        tapRhsInt lt p.rows (fun t m => C_pub.getD (t * p.rows + m) 0) γ z := by
      intro γ z
      unfold tapVerifySlot
      have hwe_sz : (Array.ofFn fun (j : Fin p.siteDim) =>
          mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z).size = p.siteDim :=
        Array.size_ofFn
      simp only [hbds, hseq, hcsz, hwe_sz, hcrng, hrepr, hisz, hiok,
                 Bool.not_true, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [tapVerifySlot_lhs_sparse_eq p lt indices hisz hiok wire _ z hwe_sz (fun j hj => by simp) γ,
          tapEvalRhs_eq_tapRhsInt]
    rw [countPairPredGammaFirst_congr_iff lt _ _ heqv,
        countPairPredZFirst_congr_iff lt _ _ heqv]
    exact hsnd
  · have hfalse : ∀ γ z,
        ¬ (tapVerifySlot p lt V indices C_pub
            (Array.ofFn fun (j : Fin p.siteDim) =>
              mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z) γ z = true) := by
      intro γ z htrue
      unfold tapVerifySlot at htrue
      have hwe_sz : (Array.ofFn fun (j : Fin p.siteDim) =>
          mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z).size = p.siteDim :=
        Array.size_ofFn
      have h1 : tapCheckBounds p = true := by
        cases hc : tapCheckBounds p
        · simp [hc] at htrue
        · rfl
      have h2 : p.seqLen = 2 ^ lt := by
        by_cases h : p.seqLen = 2 ^ lt
        · exact h
        · have hbne : (p.seqLen != 2 ^ lt) = true := bne_iff_ne.mpr h
          simp [h1, hbne] at htrue
      have h3 : C_pub.size = p.seqLen * p.rows := by
        simp [h1, h2] at htrue
        rw [h2]
        exact htrue.1
      have h4 : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub = true := by
        cases hc : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_pub
        · simp [h1, h2, h3, hwe_sz, hc] at htrue
        · rfl
      have h5 : indices.size = p.rows := by
        by_cases h : indices.size = p.rows
        · exact h
        · have hbne : (indices.size != p.rows) = true := bne_iff_ne.mpr h
          simp [h1, h2, h3, hwe_sz, h4, hrepr, hbne] at htrue
      have h6 : tapCheckSparseIndices p.siteDim indices = true := by
        cases hc : tapCheckSparseIndices p.siteDim indices
        · simp [h1, h2, h3, hwe_sz, h4, hrepr, h5, hc] at htrue
        · rfl
      exact hpre ⟨h1, h2, h3, h4, h5, h6⟩
    have ⟨hz1, hz2⟩ := countPairPred_eq_zero_of_false lt _ hfalse
    rw [hz1, hz2]
    exact ⟨Nat.zero_le _, Nat.zero_le _⟩

/-- Helper: `tapCheckCoordsRange` returns `true` when every entry is in `[-bMax, bMax]`. -/
theorem tapCheckCoordsRange_of_forall {bMax : Nat} {arr : Array Int}
    (hall : ∀ k (hk : k < arr.size), -(bMax : Int) ≤ arr[k] ∧ arr[k] ≤ (bMax : Int)) :
    tapCheckCoordsRange bMax arr = true := by
  unfold tapCheckCoordsRange
  suffices ∀ (rem i : Nat), i + rem = arr.size → tapCheckCoordsRangeAux bMax arr rem i = true from
    this arr.size 0 (Nat.zero_add _)
  intro rem
  induction rem with
  | zero => intro _ _; rfl
  | succ rem ih =>
    intro i hsum
    have hi : i < arr.size := by omega
    unfold tapCheckCoordsRangeAux
    simp only [hi, ↓reduceDIte, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨hall i hi, ih (i + 1) (by omega)⟩

/-- **End-to-End Aeneas Refinement Completeness (`tapVerifySlot_complete_dense`)**:
    For an honest `DENSE` tap with bounded `V` and `wire`, `tapVerifySlot` returns `true`
    for ALL `(γ, z) ∈ GoldilocksE × GoldilocksE^lt`. -/
theorem tapVerifySlot_complete_dense
    (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (indices : Array Nat) (wire : Nat → Nat → Int)
    (hbds : tapCheckBounds p = true)
    (hrepr : p.reprKind = .dense)
    (hseq : p.seqLen = 2 ^ lt)
    (hvsz : V.size = p.rows * p.siteDim)
    (hvrng : tapCheckCoordsRange p.maxAbsV V = true)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < p.siteDim →
      -(p.maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (p.maxAbsWire : Int))
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) :
    let C_honest : Array Int := Array.ofFn fun (idx : Fin (p.seqLen * p.rows)) =>
      tapCoordTrueDense p.siteDim (fun m j => V.getD (m * p.siteDim + j) 0) wire
        (idx.val / p.rows) (idx.val % p.rows)
    let wireEvalAtZ : Array GoldilocksE := Array.ofFn fun (j : Fin p.siteDim) =>
      mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z
    tapVerifySlot p lt V indices C_honest wireEvalAtZ γ z = true := by
  have hb := tapCheckBounds_sound hbds
  have hr_pos : 0 < p.rows := by omega
  have hV_bd : ∀ m : Fin p.rows, ∀ j, j < p.siteDim →
      -(p.maxAbsV : Int) ≤ V.getD (m.val * p.siteDim + j) 0 ∧
      V.getD (m.val * p.siteDim + j) 0 ≤ (p.maxAbsV : Int) :=
    fun m j _ => tapCheckCoordsRange_getD hvrng (m.val * p.siteDim + j)
  intro C_honest wireEvalAtZ
  have hcsz : C_honest.size = p.seqLen * p.rows := Array.size_ofFn
  have hwe_sz : wireEvalAtZ.size = p.siteDim := Array.size_ofFn
  have hcrng : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_honest = true := by
    apply tapCheckCoordsRange_of_forall
    intro k hk
    simp only [C_honest, Array.size_ofFn] at hk
    simp only [C_honest, Array.getElem_ofFn]
    have ht_lt : k / p.rows < 2 ^ lt := by
      rw [← hseq]
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)
    have hm_lt : k % p.rows < p.rows := Nat.mod_lt k hr_pos
    exact tap_coord_true_dense_abs_le (hV_bd ⟨k % p.rows, hm_lt⟩) (hw ⟨k / p.rows, ht_lt⟩)
  unfold tapVerifySlot
  simp only [hbds, hseq, hcsz, hwe_sz, hcrng, hrepr, hvsz, hvrng,
             Bool.not_true, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
  rw [tapVerifySlot_lhs_dense_eq p lt V wire wireEvalAtZ z hwe_sz (fun j hj => by simp [wireEvalAtZ]) γ,
      tapEvalRhs_eq_tapRhsInt]
  have hcomp := (tap_dense_honest_completeness lt p.siteDim p.rows p.maxAbsV p.maxAbsWire
    (fun m j => V.getD (m * p.siteDim + j) 0) wire hV_bd hw).2 γ z
  rw [hcomp]
  unfold tapRhsInt jspaceRhsInt jspaceRhs
  congr 1; funext m; congr 1; funext x
  have hpos : (boolVecToFin x).val * p.rows + m.val < C_honest.size := by
    rw [hcsz, hseq]
    have h1 : (boolVecToFin x).val + 1 ≤ 2 ^ lt := (boolVecToFin x).isLt
    have h2 : ((boolVecToFin x).val + 1) * p.rows ≤ 2 ^ lt * p.rows := Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    omega
  dsimp only
  rw [array_getD_inbounds C_honest _ 0 hpos]
  simp only [C_honest, Array.getElem_ofFn]
  have hdiv : ((boolVecToFin x).val * p.rows + m.val) / p.rows = (boolVecToFin x).val := by
    rw [Nat.mul_comm, Nat.mul_add_div hr_pos, Nat.div_eq_of_lt m.isLt, Nat.add_zero]
  have hmod : ((boolVecToFin x).val * p.rows + m.val) % p.rows = m.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt m.isLt]
  rw [hdiv, hmod]

/-- **End-to-End Aeneas Refinement Completeness (`tapVerifySlot_complete_sparse`)**:
    For an honest `SPARSE_INDICES` tap with strictly increasing indices and bounded `wire`,
    `tapVerifySlot` returns `true` for ALL `(γ, z) ∈ GoldilocksE × GoldilocksE^lt`. -/
theorem tapVerifySlot_complete_sparse
    (p : TapSlotParams) (lt : Nat)
    (V : Array Int) (indices : Array Nat) (wire : Nat → Nat → Int)
    (hbds : tapCheckBounds p = true)
    (hrepr : p.reprKind = .sparseIndices)
    (hseq : p.seqLen = 2 ^ lt)
    (hisz : indices.size = p.rows)
    (hiok : tapCheckSparseIndices p.siteDim indices = true)
    (hw : ∀ t : Fin (2 ^ lt), ∀ j, j < p.siteDim →
      -(p.maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (p.maxAbsWire : Int))
    (γ : GoldilocksE) (z : Fin lt → GoldilocksE) :
    let C_honest : Array Int := Array.ofFn fun (idx : Fin (p.seqLen * p.rows)) =>
      wire (idx.val / p.rows) (indices.getD (idx.val % p.rows) 0)
    let wireEvalAtZ : Array GoldilocksE := Array.ofFn fun (j : Fin p.siteDim) =>
      mle lt (fun x => intToE (wire (boolVecToFin x).val j.val)) z
    tapVerifySlot p lt V indices C_honest wireEvalAtZ γ z = true := by
  have hb := tapCheckBounds_sound hbds
  have hr_pos : 0 < p.rows := by omega
  have hv1 : p.maxAbsV = 1 := hb.2.2.2.2.2.2.2.2.2.2.2.2 hrepr
  let idxFn := tapSparseIdxFn indices hisz hiok
  intro C_honest wireEvalAtZ
  have hcsz : C_honest.size = p.seqLen * p.rows := Array.size_ofFn
  have hwe_sz : wireEvalAtZ.size = p.siteDim := Array.size_ofFn
  have hcrng : tapCheckCoordsRange (tapBMax p.siteDim p.maxAbsV p.maxAbsWire) C_honest = true := by
    rw [hv1]
    apply tapCheckCoordsRange_of_forall
    intro k hk
    simp only [C_honest, Array.size_ofFn] at hk
    simp only [C_honest, Array.getElem_ofFn]
    have ht_lt : k / p.rows < 2 ^ lt := by
      rw [← hseq]
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)
    have hm_lt : k % p.rows < p.rows := Nat.mod_lt k hr_pos
    have hm_sz : k % p.rows < indices.size := by omega
    simp only [Array.getD, hm_sz, ↓reduceDIte]
    exact tap_coord_true_sparse_abs_le (idx := idxFn) (hw ⟨k / p.rows, ht_lt⟩) ⟨k % p.rows, hm_lt⟩
  unfold tapVerifySlot
  simp only [hbds, hseq, hcsz, hwe_sz, hcrng, hrepr, hisz, hiok,
             Bool.not_true, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
  rw [tapVerifySlot_lhs_sparse_eq p lt indices hisz hiok wire wireEvalAtZ z hwe_sz
        (fun j hj => by simp [wireEvalAtZ]) γ,
      tapEvalRhs_eq_tapRhsInt]
  have hcomp := (tap_sparse_honest_completeness lt p.siteDim p.rows p.maxAbsWire
    idxFn wire hw).2 γ z
  rw [hcomp]
  unfold tapRhsInt jspaceRhsInt jspaceRhs
  congr 1; funext m; congr 1; funext x
  have hpos : (boolVecToFin x).val * p.rows + m.val < C_honest.size := by
    rw [hcsz, hseq]
    have h1 : (boolVecToFin x).val + 1 ≤ 2 ^ lt := (boolVecToFin x).isLt
    have h2 : ((boolVecToFin x).val + 1) * p.rows ≤ 2 ^ lt * p.rows := Nat.mul_le_mul_right _ h1
    rw [Nat.add_mul, Nat.one_mul] at h2
    omega
  dsimp only
  rw [array_getD_inbounds C_honest _ 0 hpos]
  simp only [C_honest, Array.getElem_ofFn, m.isLt, ↓reduceDIte]
  have hdiv : ((boolVecToFin x).val * p.rows + m.val) / p.rows = (boolVecToFin x).val := by
    rw [Nat.mul_comm, Nat.mul_add_div hr_pos, Nat.div_eq_of_lt m.isLt, Nat.add_zero]
  have hmod : ((boolVecToFin x).val * p.rows + m.val) % p.rows = m.val := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt m.isLt]
  rw [hdiv, hmod]
  have hm_sz : m.val < indices.size := by omega
  rw [array_getD_inbounds indices m.val 0 hm_sz]
  rfl

end MIBank
