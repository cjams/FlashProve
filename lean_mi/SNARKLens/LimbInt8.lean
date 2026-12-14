import SNARKLens.NoWrap

/-!
# Exact Limb-INT8 → INT32 → INT64 Arithmetic Formalization

Machine-checked formalization of the exact balanced signed-byte limb decomposition,
`__dp4a` / `cublasLt` `INT8 → INT32` accumulation, zero-padding invariance, and `INT64`
recombination pipeline implemented in:
- `integrations/vllm/integer_model/integer_model/_csrc/int_gemm_cuda.cu`
- `integrations/vllm/integer_model/integer_model/_int_gemm.py`

Pure Lean 4 core — zero Mathlib, completely proved, standard Lean kernel axioms only.

## Sections
1. **Signed Machine Integer Models** (`inI8`, `inI32`, `inI64`, two's-complement `wrapI8`,
   `wrapI32`, `wrapI64`, Lean `Int8`/`Int32`/`Int64` equivalence, and PTX `dp4aStepI32`).
2. **Balanced Base-256 Limb Decomposition** (`split2`, `split4`, exact bijective domains,
   code contracts, and bit-exact equivalence to CUDA `((v + 128) & 255) - 128` / `(v - b0) >> 8`).
3. **Reduction-Order-Independent `Int32` No-Overflow (`K ≤ 131071`)** for arbitrary duplicate-free
   subsets, sequential accumulation, 4-lane `__dp4a`, 32-lane `warp_sum_i32` butterfly reduction,
   and arbitrary binary-tree (`cublasLt` MMA tile) reductions.
4. **`cublasLt` Zero-Padding Invariance** (including when `K ≤ 131071 < K_pad`, e.g. `K = 131071`
   padded to `K_pad = 131072`, plus 2D row/column padding).
5. **Full 2×2 & 4×2 `Int64` Matmul Equivalence** proving exact equality to `(∑ k, x k * w k) + bias`
   AND `inI64` at EVERY intermediate arithmetic step in both `recombine_*_kernel`/`dp4a_*_vec16`
   and `dp4a_generic_kernel`, at both `MAX_EXACT_K = 65536` and `MAX_I32_DOT_K = 131071`, plus
   concrete Llama-3-8B (`K = 4096, 14336`) and 70B-class (`K = 8192, 28672, 32768`) examples.
6. **Adversarial Negative Boundary Counterexamples** proving sharpness of every single bound.
-/

namespace SNARKLens

/-! ### Exact Constants (`_int_gemm.py:29-35`, `int_gemm_cuda.cu:1010,1051`) -/

def LIMB_I8_MIN : Int := -128
def LIMB_I8_MAX : Int := 127
def LIMB_I32_MIN : Int := -2147483648
def LIMB_I32_MAX : Int := 2147483647
def LIMB_I64_MIN : Int := -9223372036854775808
def LIMB_I64_MAX : Int := 9223372036854775807

/-- Exact mathematical lower bound for 2 balanced signed bytes: `-128 * 256 - 128 = -32896`. -/
def TWO_LIMB_MATH_MIN : Int := -32896
/-- Code contract lower bound (`_int_gemm.py:29`): `INT16_MIN = -32768`. -/
def TWO_LIMB_MIN : Int := -32768
/-- Exact upper bound for 2 balanced signed bytes (`_int_gemm.py:30`): `127 * 256 + 127 = 32639`. -/
def TWO_LIMB_MAX : Int := 32639

/-- Exact mathematical lower bound for 4 balanced signed bytes: `-128 * (256^3 + 256^2 + 256 + 1)`. -/
def FOUR_LIMB_MATH_MIN : Int := -2155905152
/-- Code contract lower bound (`_int_gemm.py:33`), enforcing `b3 ∈ [-127, 127]`. -/
def FOUR_LIMB_MIN : Int := -2139062144
/-- Exact upper bound for 4 balanced signed bytes (`_int_gemm.py:34`): `127 * (256^3 + 256^2 + 256 + 1)`. -/
def FOUR_LIMB_MAX : Int := 2139062143

/-- Runtime exact inner-dimension cap (`_int_gemm.py:35`, `int_gemm_cuda.cu:1010,1051`). -/
def MAX_EXACT_K : Nat := 65536
/-- Exact theoretical `Int32` dot-product cap: `⌊(2^31 - 1) / 16384⌋ = 131071`. -/
def MAX_I32_DOT_K : Nat := 131071

/-! ## Section 1: Signed Machine Integer Models -/

/-- General `w`-bit two's-complement signed integer range `[-2^(w-1), 2^(w-1) - 1]`. -/
def inSigned (w : Nat) (z : Int) : Prop :=
  -((2 : Int) ^ (w - 1)) ≤ z ∧ z ≤ (2 : Int) ^ (w - 1) - 1

/-- Signed 8-bit integer range `[-128, 127]`. -/
def inI8 (z : Int) : Prop := LIMB_I8_MIN ≤ z ∧ z ≤ LIMB_I8_MAX

/-- Signed 32-bit integer range `[-2^31, 2^31 - 1]`. -/
def inI32 (z : Int) : Prop := LIMB_I32_MIN ≤ z ∧ z ≤ LIMB_I32_MAX

/-- Signed 64-bit integer range `[-2^63, 2^63 - 1]`. -/
def inI64 (z : Int) : Prop := LIMB_I64_MIN ≤ z ∧ z ≤ LIMB_I64_MAX

theorem inI8_iff_inSigned (z : Int) : inI8 z ↔ inSigned 8 z := by
  unfold inI8 inSigned LIMB_I8_MIN LIMB_I8_MAX
  constructor <;> intro h <;> omega

theorem inI32_iff_inSigned (z : Int) : inI32 z ↔ inSigned 32 z := by
  unfold inI32 inSigned LIMB_I32_MIN LIMB_I32_MAX
  constructor <;> intro h <;> omega

theorem inI64_iff_inSigned (z : Int) : inI64 z ↔ inSigned 64 z := by
  unfold inI64 inSigned LIMB_I64_MIN LIMB_I64_MAX
  constructor <;> intro h <;> omega

theorem inI32_to_inI64 {z : Int} (h : inI32 z) : inI64 z := by
  unfold inI32 inI64 LIMB_I32_MIN LIMB_I32_MAX LIMB_I64_MIN LIMB_I64_MAX at *
  omega

/-- Exact two's-complement wrap modulo `2^8 = 256` into `[-128, 127]`. -/
def wrapI8 (z : Int) : Int := ((z + 128) % 256) - 128

/-- Exact two's-complement wrap modulo `2^32` into `[-2^31, 2^31 - 1]`. -/
def wrapI32 (z : Int) : Int := ((z + 2147483648) % 4294967296) - 2147483648

/-- Exact two's-complement wrap modulo `2^64` into `[-2^63, 2^63 - 1]`. -/
def wrapI64 (z : Int) : Int := ((z + 9223372036854775808) % 18446744073709551616) - 9223372036854775808

theorem wrapI8_inI8 (z : Int) : inI8 (wrapI8 z) := by
  unfold inI8 wrapI8 LIMB_I8_MIN LIMB_I8_MAX
  omega

theorem wrapI32_inI32 (z : Int) : inI32 (wrapI32 z) := by
  unfold inI32 wrapI32 LIMB_I32_MIN LIMB_I32_MAX
  omega

theorem wrapI64_inI64 (z : Int) : inI64 (wrapI64 z) := by
  unfold inI64 wrapI64 LIMB_I64_MIN LIMB_I64_MAX
  omega

theorem wrapI8_eq_self_iff (z : Int) : wrapI8 z = z ↔ inI8 z := by
  unfold wrapI8 inI8 LIMB_I8_MIN LIMB_I8_MAX
  constructor
  · intro h
    omega
  · intro h
    omega

theorem wrapI32_eq_self_iff (z : Int) : wrapI32 z = z ↔ inI32 z := by
  unfold wrapI32 inI32 LIMB_I32_MIN LIMB_I32_MAX
  constructor
  · intro h
    omega
  · intro h
    omega

theorem wrapI64_eq_self_iff (z : Int) : wrapI64 z = z ↔ inI64 z := by
  unfold wrapI64 inI64 LIMB_I64_MIN LIMB_I64_MAX
  constructor
  · intro h
    omega
  · intro h
    omega

theorem wrapI8_eq_self {z : Int} (h : inI8 z) : wrapI8 z = z :=
  (wrapI8_eq_self_iff z).mpr h

theorem wrapI32_eq_self {z : Int} (h : inI32 z) : wrapI32 z = z :=
  (wrapI32_eq_self_iff z).mpr h

theorem wrapI64_eq_self {z : Int} (h : inI64 z) : wrapI64 z = z :=
  (wrapI64_eq_self_iff z).mpr h

/-- `wrapI8` equals Lean 4's built-in `Int8.ofInt` two's-complement conversion. -/
theorem wrapI8_eq_int8_toInt (z : Int) : wrapI8 z = (Int8.ofInt z).toInt := by
  rw [Int8.toInt_ofInt]
  unfold wrapI8 Int.bmod
  dsimp only
  change ((z + 128) % 256) - 128 =
    if z % 256 < (256 + 1) / 2 then z % 256 else z % 256 - 256
  split <;> omega

/-- `wrapI32` equals Lean 4's built-in `Int32.ofInt` two's-complement conversion. -/
theorem wrapI32_eq_int32_toInt (z : Int) : wrapI32 z = (Int32.ofInt z).toInt := by
  rw [Int32.toInt_ofInt]
  unfold wrapI32 Int.bmod
  dsimp only
  change ((z + 2147483648) % 4294967296) - 2147483648 =
    if z % 4294967296 < (4294967296 + 1) / 2 then z % 4294967296 else z % 4294967296 - 4294967296
  split <;> omega

/-- `wrapI64` equals Lean 4's built-in `Int64.ofInt` two's-complement conversion. -/
theorem wrapI64_eq_int64_toInt (z : Int) : wrapI64 z = (Int64.ofInt z).toInt := by
  rw [Int64.toInt_ofInt]
  unfold wrapI64 Int.bmod
  dsimp only
  change ((z + 9223372036854775808) % 18446744073709551616) - 9223372036854775808 =
    if z % 18446744073709551616 < (18446744073709551616 + 1) / 2 then
      z % 18446744073709551616
    else
      z % 18446744073709551616 - 18446744073709551616
  split <;> omega

/-- Signed INT8 product magnitude bound: `|a * b| ≤ 16384 = (-128) * (-128)` for `a, b ∈ [-128, 127]`. -/
theorem inI8_mul_bounds {a b : Int} (ha : inI8 a) (hb : inI8 b) :
    -16384 ≤ a * b ∧ a * b ≤ 16384 := by
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at ha hb
  rcases Int.le_total 0 a with hge | hle
  · have h1 : a * (-128) ≤ a * b := Int.mul_le_mul_of_nonneg_left hb.1 hge
    have h2 : a * b ≤ a * 127 := Int.mul_le_mul_of_nonneg_left hb.2 hge
    omega
  · have ha' : 0 ≤ -a := by omega
    have hmul : a * b = (-a) * (-b) := by rw [Int.neg_mul_neg]
    rw [hmul]
    have h1 : (-a) * (-127) ≤ (-a) * (-b) := Int.mul_le_mul_of_nonneg_left (by omega) ha'
    have h2 : (-a) * (-b) ≤ (-a) * 128 := Int.mul_le_mul_of_nonneg_left (by omega) ha'
    omega

/-- Sharper product bound when `a ∈ [-127, 127]` and `b ∈ [-128, 127]`: `|a * b| ≤ 16256 = 127 * 128`. -/
theorem inI8_sym127_mul_bounds {a b : Int} (ha : -127 ≤ a ∧ a ≤ 127) (hb : inI8 b) :
    -16256 ≤ a * b ∧ a * b ≤ 16256 := by
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hb
  rcases Int.le_total 0 a with hge | hle
  · have h1 : a * (-128) ≤ a * b := Int.mul_le_mul_of_nonneg_left hb.1 hge
    have h2 : a * b ≤ a * 127 := Int.mul_le_mul_of_nonneg_left hb.2 hge
    omega
  · have ha' : 0 ≤ -a := by omega
    have hmul : a * b = (-a) * (-b) := by rw [Int.neg_mul_neg]
    rw [hmul]
    have h1 : (-a) * (-127) ≤ (-a) * (-b) := Int.mul_le_mul_of_nonneg_left (by omega) ha'
    have h2 : (-a) * (-b) ≤ (-a) * 128 := Int.mul_le_mul_of_nonneg_left (by omega) ha'
    omega

/-- Exact 4-lane INT8 dot product sum `∑_{i=0}^{3} x_i * w_i` over `ℤ`. -/
def dp4aLaneSum (x w : Fin 4 → Int) : Int :=
  x 0 * w 0 + x 1 * w 1 + x 2 * w 2 + x 3 * w 3

/-- Exact PTX `__dp4a(x_packed, w_packed, acc)` instruction semantics:
    4-lane signed INT8 dot-product-accumulate into 32-bit two's-complement `int32_t`. -/
def dp4aStepI32 (acc : Int) (x w : Fin 4 → Int) : Int :=
  wrapI32 (wrapI32 acc + dp4aLaneSum (fun i => wrapI8 (x i)) (fun i => wrapI8 (w i)))

theorem dp4aStepI32_exact {acc : Int} {x w : Fin 4 → Int}
    (hacc : inI32 acc)
    (hx : ∀ i, inI8 (x i)) (hw : ∀ i, inI8 (w i))
    (hsum : inI32 (acc + dp4aLaneSum x w)) :
    dp4aStepI32 acc x w = acc + dp4aLaneSum x w := by
  unfold dp4aStepI32 dp4aLaneSum at *
  dsimp only
  rw [wrapI32_eq_self hacc]
  rw [wrapI8_eq_self (hx 0), wrapI8_eq_self (hx 1), wrapI8_eq_self (hx 2), wrapI8_eq_self (hx 3)]
  rw [wrapI8_eq_self (hw 0), wrapI8_eq_self (hw 1), wrapI8_eq_self (hw 2), wrapI8_eq_self (hw 3)]
  exact wrapI32_eq_self hsum

/-- Little-endian 4-byte packing of four signed `Int8` limbs into one 32-bit `Int32` word
    (matching `reinterpret_cast<const int32_t*>` / `const int4*` input to PTX `dp4a.s32.s32`). -/
def pack4I8 (b0 b1 b2 b3 : Int8) : Int32 :=
  Int32.ofBitVec (b3.toBitVec ++ (b2.toBitVec ++ (b1.toBitVec ++ b0.toBitVec)))

/-- Extract signed byte lane `i : Fin 4` from a packed 32-bit `Int32` word. -/
def unpack4I8 (w : Int32) (i : Fin 4) : Int8 :=
  Int8.ofBitVec (w.toBitVec.extractLsb' (8 * i.val) 8)

/-- Little-endian 4-byte packing round-trips every `Int8` lane verbatim. -/
theorem unpack4I8_pack4I8 (b0 b1 b2 b3 : Int8) :
    unpack4I8 (pack4I8 b0 b1 b2 b3) ⟨0, by decide⟩ = b0 ∧
    unpack4I8 (pack4I8 b0 b1 b2 b3) ⟨1, by decide⟩ = b1 ∧
    unpack4I8 (pack4I8 b0 b1 b2 b3) ⟨2, by decide⟩ = b2 ∧
    unpack4I8 (pack4I8 b0 b1 b2 b3) ⟨3, by decide⟩ = b3 := by
  have h : ∀ (x y z t : BitVec 8),
      (t ++ (z ++ (y ++ x))).extractLsb' 0 8 = x ∧
      (t ++ (z ++ (y ++ x))).extractLsb' 8 8 = y ∧
      (t ++ (z ++ (y ++ x))).extractLsb' 16 8 = z ∧
      (t ++ (z ++ (y ++ x))).extractLsb' 24 8 = t := by
    intro x y z t
    refine ⟨?_, ?_, ?_, ?_⟩
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp [hi]
      rw [BitVec.getLsbD_append, if_pos (by omega), BitVec.getLsbD_append, if_pos (by omega),
          BitVec.getLsbD_append, if_pos (by omega), BitVec.getLsbD_eq_getElem hi]
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp [hi]
      rw [BitVec.getLsbD_append, if_pos (by omega), BitVec.getLsbD_append, if_pos (by omega),
          BitVec.getLsbD_append, if_neg (by omega), show 8 + i - 8 = i by omega,
          BitVec.getLsbD_eq_getElem hi]
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp [hi]
      rw [BitVec.getLsbD_append, if_pos (by omega), BitVec.getLsbD_append, if_neg (by omega),
          show 16 + i - (8 + 8) = i by omega, BitVec.getLsbD_eq_getElem hi]
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp [hi]
      rw [BitVec.getLsbD_append, if_neg (by omega),
          show 24 + i - (8 + (8 + 8)) = i by omega, BitVec.getLsbD_eq_getElem hi]
  have h1 := h b0.toBitVec b1.toBitVec b2.toBitVec b3.toBitVec
  unfold unpack4I8 pack4I8
  simp only [Int32.toBitVec_ofBitVec]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [show 8 * (⟨0, by decide⟩ : Fin 4).val = 0 from rfl, h1.1]; exact Int8.ofBitVec_toBitVec b0
  · rw [show 8 * (⟨1, by decide⟩ : Fin 4).val = 8 from rfl, h1.2.1]; exact Int8.ofBitVec_toBitVec b1
  · rw [show 8 * (⟨2, by decide⟩ : Fin 4).val = 16 from rfl, h1.2.2.1]; exact Int8.ofBitVec_toBitVec b2
  · rw [show 8 * (⟨3, by decide⟩ : Fin 4).val = 24 from rfl, h1.2.2.2]; exact Int8.ofBitVec_toBitVec b3

/-! ## Section 2: Balanced Base-256 Limb Decomposition (2-Limb & 4-Limb) -/

/-- Balanced signed-byte residue `((v + 128) % 256) - 128 ∈ [-128, 127]`. -/
def balMod256 (v : Int) : Int := ((v + 128) % 256) - 128

/-- Balanced signed-byte quotient `(v - balMod256 v) / 256`. -/
def balDiv256 (v : Int) : Int := (v - balMod256 v) / 256

theorem balMod256_inI8 (v : Int) : inI8 (balMod256 v) := by
  unfold inI8 balMod256 LIMB_I8_MIN LIMB_I8_MAX
  omega

theorem balMod256_add_256_mul_balDiv256 (v : Int) :
    balMod256 v + 256 * balDiv256 v = v := by
  unfold balDiv256 balMod256
  omega

theorem balDiv256_bounds {v lo hi : Int}
    (hlo : lo * 256 - 128 ≤ v) (hhi : v ≤ hi * 256 + 127) :
    lo ≤ balDiv256 v ∧ balDiv256 v ≤ hi := by
  have hb := balMod256_inI8 v
  have heq := balMod256_add_256_mul_balDiv256 v
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hb
  omega

/-- 2-limb balanced base-256 split (`split_2limb_kernel`, `int_gemm_cuda.cu:60-63`). -/
def split2 (v : Int) : Int × Int :=
  let b0 := balMod256 v
  let b1 := (v - b0) / 256
  (b0, b1)

/-- 2-limb recombination `b0 + 256 * b1`. -/
def recombine2 (b0 b1 : Int) : Int := b0 + 256 * b1

/-- 4-limb balanced base-256 split (`split_4limb_padded_kernel`, `int_gemm_cuda.cu:114-123`). -/
def split4 (v : Int) : Int × Int × Int × Int :=
  let b0 := balMod256 v
  let q1 := (v - b0) / 256
  let b1 := balMod256 q1
  let q2 := (q1 - b1) / 256
  let b2 := balMod256 q2
  let b3 := (q2 - b2) / 256
  (b0, b1, b2, b3)

/-- 4-limb recombination `b0 + 256 * b1 + 65536 * b2 + 16777216 * b3`. -/
def recombine4 (b0 b1 b2 b3 : Int) : Int :=
  b0 + 256 * b1 + 65536 * b2 + 16777216 * b3

theorem recombine2_split2 (v : Int) :
    recombine2 (split2 v).1 (split2 v).2 = v := by
  unfold recombine2 split2
  exact balMod256_add_256_mul_balDiv256 v

theorem recombine4_split4 (v : Int) :
    let (b0, b1, b2, b3) := split4 v
    recombine4 b0 b1 b2 b3 = v := by
  unfold split4 recombine4
  dsimp only
  have h0 := balMod256_add_256_mul_balDiv256 v
  have h1 := balMod256_add_256_mul_balDiv256 ((v - balMod256 v) / 256)
  have h2 := balMod256_add_256_mul_balDiv256
    (((v - balMod256 v) / 256 - balMod256 ((v - balMod256 v) / 256)) / 256)
  unfold balDiv256 at h0 h1 h2
  omega

/-- Exact bijective domain of 2-limb signed-byte representation: `[-32896, 32639]`. -/
theorem split2_exact_iff (v : Int) :
    (-32896 ≤ v ∧ v ≤ 32639) ↔
    (inI8 (split2 v).1 ∧ inI8 (split2 v).2 ∧ (split2 v).1 + 256 * (split2 v).2 = v) := by
  have hb0 : inI8 (split2 v).1 := balMod256_inI8 v
  have hrec : (split2 v).1 + 256 * (split2 v).2 = v := recombine2_split2 v
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hb0 ⊢
  constructor
  · intro hv
    refine ⟨hb0, ?_, hrec⟩
    omega
  · intro ⟨h0, h1, heq⟩
    omega

/-- Uniqueness of 2-limb balanced signed-byte decomposition. -/
theorem split2_unique {v b0 b1 : Int} (hb0 : inI8 b0) (heq : recombine2 b0 b1 = v) :
    split2 v = (b0, b1) := by
  have hs0 := balMod256_inI8 v
  have hsrec := recombine2_split2 v
  unfold split2 recombine2 inI8 LIMB_I8_MIN LIMB_I8_MAX at *
  dsimp only at hs0 hsrec ⊢
  apply Prod.ext <;> omega

/-- 2-limb code contract (`_int_gemm.py:29-30`): every `v ∈ [-32768, 32639]` splits into
    in-range `int8_t` limbs whose wrapped recombination equals `v` identically. -/
theorem split2_code_contract (v : Int) (hv : TWO_LIMB_MIN ≤ v ∧ v ≤ TWO_LIMB_MAX) :
    inI8 (split2 v).1 ∧
    inI8 (split2 v).2 ∧
    wrapI8 (split2 v).1 = (split2 v).1 ∧
    wrapI8 (split2 v).2 = (split2 v).2 ∧
    recombine2 (wrapI8 (split2 v).1) (wrapI8 (split2 v).2) = v := by
  unfold TWO_LIMB_MIN TWO_LIMB_MAX at hv
  have h := (split2_exact_iff v).mp (by omega)
  have hw0 := wrapI8_eq_self h.1
  have hw1 := wrapI8_eq_self h.2.1
  refine ⟨h.1, h.2.1, hw0, hw1, ?_⟩
  rw [hw0, hw1]
  exact h.2.2

/-- Exact bijective domain of 4-limb signed-byte representation: `[-2155905152, 2139062143]`. -/
theorem split4_exact_iff (v : Int) :
    (-2155905152 ≤ v ∧ v ≤ 2139062143) ↔
    (let (b0, b1, b2, b3) := split4 v
     inI8 b0 ∧ inI8 b1 ∧ inI8 b2 ∧ inI8 b3 ∧ recombine4 b0 b1 b2 b3 = v) := by
  have hrec := recombine4_split4 v
  have hb0 : inI8 (split4 v).1 := balMod256_inI8 v
  have hb1 : inI8 (split4 v).2.1 := balMod256_inI8 _
  have hb2 : inI8 (split4 v).2.2.1 := balMod256_inI8 _
  rcases hsp : split4 v with ⟨b0, b1, b2, b3⟩
  rw [hsp] at hrec hb0 hb1 hb2
  dsimp only at hrec hb0 hb1 hb2 ⊢
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hb0 hb1 hb2 ⊢
  unfold recombine4 at hrec ⊢
  constructor
  · intro hv
    refine ⟨hb0, hb1, hb2, ?_, hrec⟩
    omega
  · intro ⟨h0, h1, h2, h3, heq⟩
    omega

/-- 4-limb code contract (`_int_gemm.py:33-34`): every `v ∈ [-2139062144, 2139062143]` splits into
    `b0, b1, b2 ∈ [-128, 127]` AND strictly symmetric `b3 ∈ [-127, 127]` (excluding `b3 = -128`,
    which is essential to prevent `Int64` overflow at `K = 131071`). -/
theorem split4_exact_contract (v : Int) (hv : FOUR_LIMB_MIN ≤ v ∧ v ≤ FOUR_LIMB_MAX) :
    let (b0, b1, b2, b3) := split4 v
    inI8 b0 ∧ inI8 b1 ∧ inI8 b2 ∧
    (-127 ≤ b3 ∧ b3 ≤ 127) ∧ inI8 b3 ∧
    wrapI8 b0 = b0 ∧ wrapI8 b1 = b1 ∧ wrapI8 b2 = b2 ∧ wrapI8 b3 = b3 ∧
    recombine4 (wrapI8 b0) (wrapI8 b1) (wrapI8 b2) (wrapI8 b3) = v := by
  unfold FOUR_LIMB_MIN FOUR_LIMB_MAX at hv
  have hrec := recombine4_split4 v
  have hb0 : inI8 (split4 v).1 := balMod256_inI8 v
  have hb1 : inI8 (split4 v).2.1 := balMod256_inI8 _
  have hb2 : inI8 (split4 v).2.2.1 := balMod256_inI8 _
  rcases hsp : split4 v with ⟨b0, b1, b2, b3⟩
  rw [hsp] at hrec hb0 hb1 hb2
  dsimp only at hrec hb0 hb1 hb2 ⊢
  have hb3_sym : -127 ≤ b3 ∧ b3 ≤ 127 := by
    unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hb0 hb1 hb2
    unfold recombine4 at hrec
    omega
  have hb3 : inI8 b3 := by
    unfold inI8 LIMB_I8_MIN LIMB_I8_MAX
    omega
  have hw0 := wrapI8_eq_self hb0
  have hw1 := wrapI8_eq_self hb1
  have hw2 := wrapI8_eq_self hb2
  have hw3 := wrapI8_eq_self hb3
  refine ⟨hb0, hb1, hb2, hb3_sym, hb3, hw0, hw1, hw2, hw3, ?_⟩
  rw [hw0, hw1, hw2, hw3]
  exact hrec

/-! ### Bitwise C++/CUDA `Int64` Equivalence (`int_gemm_cuda.cu:60-63, 114-123`) -/

/-- Exact CUDA/C++ `int64_t` bitmask & arithmetic shift 2-limb split (`int_gemm_cuda.cu:60-63`). -/
def split2BitwiseI64 (v : Int64) : Int64 × Int64 :=
  let b0 := ((v + 128) &&& 255) - 128
  let b1 := (v - b0) >>> 8
  (b0, b1)

/-- Exact CUDA/C++ `int64_t` bitmask & arithmetic shift 4-limb split (`int_gemm_cuda.cu:114-123`). -/
def split4BitwiseI64 (v : Int64) : Int64 × Int64 × Int64 × Int64 :=
  let b0 := ((v + 128) &&& 255) - 128
  let q1 := (v - b0) >>> 8
  let b1 := ((q1 + 128) &&& 255) - 128
  let q2 := (q1 - b1) >>> 8
  let b2 := ((q2 + 128) &&& 255) - 128
  let b3 := (q2 - b2) >>> 8
  (b0, b1, b2, b3)

theorem i64_toInt_and_255 (x : Int64) : (x &&& (255 : Int64)).toInt = x.toInt % 256 := by
  rw [← Int64.toInt_toBitVec, Int64.toBitVec_and, BitVec.toInt_and]
  have h255 : (255 : Int64).toBitVec.toNat = 2 ^ 8 - 1 := by decide
  rw [h255, Nat.and_two_pow_sub_one_eq_mod]
  have hmod_lt : x.toBitVec.toNat % 2 ^ 8 < 2 ^ 8 := Nat.mod_lt _ (by decide)
  have hbmod : ((x.toBitVec.toNat % 2 ^ 8 : Nat) : Int).bmod (2 ^ 64) =
      ((x.toBitVec.toNat % 2 ^ 8 : Nat) : Int) := by
    apply Int.bmod_eq_of_le <;> omega
  rw [hbmod]
  have hnat : (x.toBitVec.toNat : Int) % 256 = x.toInt % 256 := by
    rw [← Int64.toInt_toBitVec, BitVec.toInt_eq_toNat_bmod]
    have hlt : x.toBitVec.toNat < 2 ^ 64 := x.toBitVec.isLt
    unfold Int.bmod
    dsimp only
    split <;> omega
  have hcast : ((x.toBitVec.toNat % 2 ^ 8 : Nat) : Int) = (x.toBitVec.toNat : Int) % 256 := by
    omega
  rw [hcast, hnat]

theorem i64_toInt_shr_8 (x : Int64) : (x >>> (8 : Int64)).toInt = x.toInt / 256 := by
  rw [← Int64.toInt_toBitVec, Int64.toBitVec_shiftRight]
  have h8 : ((8 : Int64).toBitVec.smod 64) = BitVec.ofNat 64 8 := by decide
  rw [h8]
  change (x.toBitVec.sshiftRight 8).toInt = x.toInt / 256
  rw [BitVec.toInt_sshiftRight, Int64.toInt_toBitVec, Int.shiftRight_eq_div_pow]
  rfl

/-- Single balanced base-256 bitwise step on `Int64` equals `(balMod256, balDiv256)` whenever
    `v.toInt` stays away from `Int64` overflow (`|v| ≤ 9.22 × 10^18`). -/
theorem balStep_bitwise_i64 (v : Int64)
    (hv : -9223372036854775000 ≤ v.toInt ∧ v.toInt ≤ 9223372036854775000) :
    let b0 := ((v + (128 : Int64)) &&& (255 : Int64)) - (128 : Int64)
    let q1 := (v - b0) >>> (8 : Int64)
    b0.toInt = balMod256 v.toInt ∧ q1.toInt = balDiv256 v.toInt := by
  have h128 : (128 : Int64).toInt = 128 := by decide
  have hadd : (v + (128 : Int64)).toInt = v.toInt + 128 := by
    rw [Int64.toInt_add, h128]
    apply Int.bmod_eq_of_le <;> omega
  have hand : ((v + (128 : Int64)) &&& (255 : Int64)).toInt = (v.toInt + 128) % 256 := by
    rw [i64_toInt_and_255, hadd]
  have hb0 : (((v + (128 : Int64)) &&& (255 : Int64)) - (128 : Int64)).toInt =
      balMod256 v.toInt := by
    rw [Int64.toInt_sub, hand, h128]
    unfold balMod256
    apply Int.bmod_eq_of_le <;> omega
  have hsub : (v - (((v + (128 : Int64)) &&& (255 : Int64)) - (128 : Int64))).toInt =
      v.toInt - balMod256 v.toInt := by
    rw [Int64.toInt_sub, hb0]
    have hbm := balMod256_inI8 v.toInt
    unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hbm
    apply Int.bmod_eq_of_le <;> omega
  have hq1 : ((v - (((v + (128 : Int64)) &&& (255 : Int64)) - (128 : Int64))) >>> (8 : Int64)).toInt =
      balDiv256 v.toInt := by
    rw [i64_toInt_shr_8, hsub]
    rfl
  exact ⟨hb0, hq1⟩

theorem i64_toInt8_eq_self {x : Int64} (h : inI8 x.toInt) : x.toInt8.toInt = x.toInt := by
  rw [Int64.toInt_toInt8]
  unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at h
  apply Int.bmod_eq_of_le <;> omega

/-- Bit-exact equivalence between CUDA `split_2limb_kernel` (`((v + 128) & 255) - 128`, `(v - b0) >> 8`,
    and `static_cast<int8_t>`) and mathematical `split2` on the full 2-limb domain `[-32896, 32639]`
    (which strictly contains `[-32768, 32639]`). -/
theorem split2_bitwise_equiv (v : Int64)
    (hv : TWO_LIMB_MATH_MIN ≤ v.toInt ∧ v.toInt ≤ TWO_LIMB_MAX) :
    let (b0, b1) := split2BitwiseI64 v
    b0.toInt = (split2 v.toInt).1 ∧
    b1.toInt = (split2 v.toInt).2 ∧
    b0.toInt8.toInt = (split2 v.toInt).1 ∧
    b1.toInt8.toInt = (split2 v.toInt).2 := by
  unfold TWO_LIMB_MATH_MIN TWO_LIMB_MAX at hv
  have hstep := balStep_bitwise_i64 v (by omega)
  have hex := (split2_exact_iff v.toInt).mp hv
  unfold split2BitwiseI64
  dsimp only at hstep ⊢
  have hb0_i8 : inI8 (((v + 128) &&& 255) - 128).toInt := by
    rw [hstep.1]; exact hex.1
  have hb1_i8 : inI8 ((v - (((v + 128) &&& 255) - 128)) >>> 8).toInt := by
    rw [hstep.2]; exact hex.2.1
  refine ⟨hstep.1, hstep.2, ?_, ?_⟩
  · rw [i64_toInt8_eq_self hb0_i8]; exact hstep.1
  · rw [i64_toInt8_eq_self hb1_i8]; exact hstep.2

/-- Bit-exact equivalence between CUDA `split_4limb_padded_kernel` and mathematical `split4`
    (including `static_cast<int8_t>` on all 4 limbs) on the full 4-limb domain `[-2155905152, 2139062143]`
    (which strictly contains `[-2139062144, 2139062143]`). -/
theorem split4_bitwise_equiv (v : Int64)
    (hv : FOUR_LIMB_MATH_MIN ≤ v.toInt ∧ v.toInt ≤ FOUR_LIMB_MAX) :
    let (b0, b1, b2, b3) := split4BitwiseI64 v
    let (m0, m1, m2, m3) := split4 v.toInt
    b0.toInt = m0 ∧ b1.toInt = m1 ∧ b2.toInt = m2 ∧ b3.toInt = m3 ∧
    b0.toInt8.toInt = m0 ∧ b1.toInt8.toInt = m1 ∧ b2.toInt8.toInt = m2 ∧ b3.toInt8.toInt = m3 := by
  unfold FOUR_LIMB_MATH_MIN FOUR_LIMB_MAX at hv
  have h0 := balStep_bitwise_i64 v (by omega)
  dsimp only at h0
  let b0 := ((v + 128) &&& 255) - 128
  let q1 := (v - b0) >>> 8
  have hq1_bnd : -9223372036854775000 ≤ q1.toInt ∧ q1.toInt ≤ 9223372036854775000 := by
    have hq1_eq : q1.toInt = balDiv256 v.toInt := h0.2
    have hm := balMod256_inI8 v.toInt
    have hrec := balMod256_add_256_mul_balDiv256 v.toInt
    unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hm
    omega
  have h1 := balStep_bitwise_i64 q1 hq1_bnd
  dsimp only at h1
  let b1 := ((q1 + 128) &&& 255) - 128
  let q2 := (q1 - b1) >>> 8
  have hq2_bnd : -9223372036854775000 ≤ q2.toInt ∧ q2.toInt ≤ 9223372036854775000 := by
    have hq2_eq : q2.toInt = balDiv256 q1.toInt := h1.2
    have hm := balMod256_inI8 q1.toInt
    have hrec := balMod256_add_256_mul_balDiv256 q1.toInt
    unfold inI8 LIMB_I8_MIN LIMB_I8_MAX at hm
    omega
  have h2 := balStep_bitwise_i64 q2 hq2_bnd
  dsimp only at h2
  let b2 := ((q2 + 128) &&& 255) - 128
  let b3 := (q2 - b2) >>> 8
  have heq0 : b0.toInt = (split4 v.toInt).1 := h0.1
  have heq1 : b1.toInt = (split4 v.toInt).2.1 := by
    have : q1.toInt = balDiv256 v.toInt := h0.2
    rw [h1.1, this]; rfl
  have heq2 : b2.toInt = (split4 v.toInt).2.2.1 := by
    have hq1e : q1.toInt = balDiv256 v.toInt := h0.2
    have hq2e : q2.toInt = balDiv256 (balDiv256 v.toInt) := by rw [h1.2, hq1e]
    rw [h2.1, hq2e]; rfl
  have heq3 : b3.toInt = (split4 v.toInt).2.2.2 := by
    have hq1e : q1.toInt = balDiv256 v.toInt := h0.2
    have hq2e : q2.toInt = balDiv256 (balDiv256 v.toInt) := by rw [h1.2, hq1e]
    rw [h2.2, hq2e]; rfl
  have hex := (split4_exact_iff v.toInt).mp hv
  dsimp only at hex
  have hi0 : inI8 b0.toInt := by rw [heq0]; exact hex.1
  have hi1 : inI8 b1.toInt := by rw [heq1]; exact hex.2.1
  have hi2 : inI8 b2.toInt := by rw [heq2]; exact hex.2.2.1
  have hi3 : inI8 b3.toInt := by rw [heq3]; exact hex.2.2.2.1
  change b0.toInt = (split4 v.toInt).1 ∧
    b1.toInt = (split4 v.toInt).2.1 ∧
    b2.toInt = (split4 v.toInt).2.2.1 ∧
    b3.toInt = (split4 v.toInt).2.2.2 ∧
    b0.toInt8.toInt = (split4 v.toInt).1 ∧
    b1.toInt8.toInt = (split4 v.toInt).2.1 ∧
    b2.toInt8.toInt = (split4 v.toInt).2.2.1 ∧
    b3.toInt8.toInt = (split4 v.toInt).2.2.2
  refine ⟨heq0, heq1, heq2, heq3, ?_, ?_, ?_, ?_⟩
  · rw [i64_toInt8_eq_self hi0, heq0]
  · rw [i64_toInt8_eq_self hi1, heq1]
  · rw [i64_toInt8_eq_self hi2, heq2]
  · rw [i64_toInt8_eq_self hi3, heq3]

/-! ## Section 3: Reduction-Order-Independent `Int32` No-Overflow (`K ≤ 131071`) -/

/-- Exact integer sum of `f` over a list `S`. -/
def listSumInt {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | a :: as => f a + listSumInt f as

/-- Exact integer dot product `∑_{k < K} x k * w k` over `Fin K`. -/
def dotInt {K : Nat} (x w : Fin K → Int) : Int :=
  sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) K

theorem listSumInt_append {α : Type} (f : α → Int) (l₁ l₂ : List α) :
    listSumInt f (l₁ ++ l₂) = listSumInt f l₁ + listSumInt f l₂ := by
  induction l₁ with
  | nil => simp [listSumInt]
  | cons a t ih =>
    simp only [List.cons_append, listSumInt, ih]
    omega

theorem listSumInt_congr {α : Type} {f g : α → Int} {l : List α}
    (h : ∀ a ∈ l, f a = g a) :
    listSumInt f l = listSumInt g l := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [listSumInt]
    rw [h a List.mem_cons_self, ih (fun x hx => h x (List.mem_cons_of_mem a hx))]

theorem listSumInt_abs_le {α : Type} {f : α → Int} {B : Int} {l : List α}
    (hf : ∀ a ∈ l, -B ≤ f a ∧ f a ≤ B) :
    -((l.length : Int) * B) ≤ listSumInt f l ∧ listSumInt f l ≤ (l.length : Int) * B := by
  induction l with
  | nil =>
    simp [listSumInt]
  | cons a t ih =>
    simp only [listSumInt, List.length_cons]
    have ha := hf a List.mem_cons_self
    have ht := ih (fun x hx => hf x (List.mem_cons_of_mem a hx))
    have hsucc : ((t.length + 1 : Nat) : Int) * B = (t.length : Int) * B + B := by
      have : ((t.length + 1 : Nat) : Int) = (t.length : Int) + 1 := by omega
      rw [this, Int.add_mul, Int.one_mul]
    rw [hsucc]
    omega

theorem listSumInt_erase {α : Type} [DecidableEq α] (f : α → Int) {l : List α} {a : α}
    (ha : a ∈ l) :
    listSumInt f l = f a + listSumInt f (l.erase a) := by
  induction l with
  | nil => cases ha
  | cons b t ih =>
    by_cases hba : b == a
    · have heq : b = a := eq_of_beq hba
      subst heq
      simp [List.erase_cons_head, listSumInt]
    · have hne : b ≠ a := fun h => hba (by simp [h])
      have hat : a ∈ t := by
        cases ha with
        | head => exact absurd rfl hne
        | tail _ hm => exact hm
      have herase : (b :: t).erase a = b :: t.erase a := List.erase_cons_tail (by simp [hba])
      rw [herase]
      simp only [listSumInt]
      have iht := ih hat
      omega

theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] :
    ∀ {l₁ l₂ : List α}, l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length
  | [], _, _, _ => Nat.zero_le _
  | a :: t, l₂, hnd, hsub => by
    rw [List.nodup_cons] at hnd
    have ha_mem : a ∈ l₂ := hsub a List.mem_cons_self
    have hsub' : ∀ x ∈ t, x ∈ l₂.erase a := by
      intro x hx
      have hne : x ≠ a := fun h => hnd.1 (h ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem a hx))
    have hle := nodup_length_le_of_subset hnd.2 hsub'
    have hlen_erase : (l₂.erase a).length = l₂.length - 1 := List.length_erase_of_mem ha_mem
    have hpos : 0 < l₂.length := List.length_pos_of_mem ha_mem
    simp only [List.length_cons]
    omega

theorem nodup_length_le_fin {K : Nat} (S : List (Fin K)) (hnd : S.Nodup) :
    S.length ≤ K := by
  have h := nodup_length_le_of_subset hnd (l₂ := List.finRange K) (fun x _ => List.mem_finRange x)
  rw [List.length_finRange] at h
  exact h

/-- Order-invariance of `listSumInt` over any two duplicate-free lists with the same elements. -/
theorem listSumInt_eq_of_nodup_equiv {α : Type} [DecidableEq α] (f : α → Int) :
    ∀ {l₁ l₂ : List α}, l₁.Nodup → l₂.Nodup → (∀ x, x ∈ l₁ ↔ x ∈ l₂) →
      listSumInt f l₁ = listSumInt f l₂
  | [], l₂, _, _, heq => by
    cases l₂ with
    | nil => rfl
    | cons b t =>
      have : b ∈ ([] : List α) := (heq b).mpr List.mem_cons_self
      cases this
  | a :: t, l₂, hnd1, hnd2, heq => by
    rw [List.nodup_cons] at hnd1
    have ha2 : a ∈ l₂ := (heq a).mp List.mem_cons_self
    rw [listSumInt_erase f ha2]
    simp only [listSumInt]
    have hnd2' : (l₂.erase a).Nodup := hnd2.erase a
    have heq' : ∀ x, x ∈ t ↔ x ∈ l₂.erase a := by
      intro x
      constructor
      · intro hxt
        have hne : x ≠ a := fun h => hnd1.1 (h ▸ hxt)
        exact (List.mem_erase_of_ne hne).mpr ((heq x).mp (List.mem_cons_of_mem a hxt))
      · intro hxe
        have hne : x ≠ a := by
          intro h
          subst h
          exact (List.Nodup.not_mem_erase hnd2) hxe
        have hx2 : x ∈ l₂ := List.mem_of_mem_erase hxe
        have hx1 : x ∈ a :: t := (heq x).mpr hx2
        cases hx1 with
        | head => exact absurd rfl hne
        | tail _ hm => exact hm
    rw [listSumInt_eq_of_nodup_equiv f hnd1.2 hnd2' heq']

/-- Equivalence between `dotInt` (`sumInt` over `0..K-1`) and `listSumInt` over `List.finRange K`. -/
theorem dotInt_eq_listSumInt_finRange {K : Nat} (x w : Fin K → Int) :
    dotInt x w = listSumInt (fun k => x k * w k) (List.finRange K) := by
  have hgen : ∀ (n : Nat) (hn : n ≤ K),
      sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) n =
      listSumInt (fun k => x k * w k) ((List.finRange n).map (fun i => ⟨i.val, Nat.lt_of_lt_of_le i.isLt hn⟩)) := by
    intro n
    induction n with
    | zero =>
      intro _
      rfl
    | succ m ih =>
      intro hm
      simp only [sumInt]
      have hfr : List.finRange (m + 1) =
          (List.finRange m).map Fin.castSucc ++ [⟨m, Nat.lt_succ_self m⟩] := by
        apply List.ext_getElem
        · simp
        · intro i h1 h2
          simp only [List.getElem_finRange]
          by_cases hi : i < m
          · rw [List.getElem_append_left (by simp [hi])]
            simp
          · have him : i = m := by simp at h1; omega
            subst him
            rw [List.getElem_append_right (by simp)]
            simp
      rw [hfr, List.map_append, listSumInt_append]
      have hmap : ((List.finRange m).map Fin.castSucc).map (fun i => (⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩ : Fin K)) =
          (List.finRange m).map (fun i => ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hm)⟩) := by
        rw [List.map_map]
        rfl
      rw [hmap, ← ih (Nat.le_of_succ_le hm)]
      have hmK : m < K := by omega
      simp [listSumInt, hmK]
  have hK := hgen K (Nat.le_refl K)
  have hid : (List.finRange K).map (fun i : Fin K => (⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_refl K)⟩ : Fin K)) =
      List.finRange K := by
    apply List.ext_getElem
    · simp
    · intro i _ _
      simp
  rw [hid] at hK
  exact hK

theorem finRange_nodup (K : Nat) : (List.finRange K).Nodup := by
  rw [List.Nodup, List.pairwise_iff_getElem]
  intro i j hi hj hij heq
  have hval := congrArg Fin.val heq
  simp only [List.getElem_finRange, Fin.val_cast] at hval
  omega

/-- **Theorem 3a (Reduction-Order-Independent `Int32` No-Overflow)**:
    For ANY `K ≤ 131071`, ANY signed-byte vectors `x, w : Fin K → Int`, and ANY duplicate-free
    subset `S : List (Fin K)`, the partial dot product `∑_{k ∈ S} x k * w k` satisfies `inI32`. -/
theorem partial_sum_i32_no_overflow_any_subset {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k))
    (S : List (Fin K)) (hnd : S.Nodup) :
    inI32 (listSumInt (fun k => x k * w k) S) := by
  have hbnd := listSumInt_abs_le (B := 16384) (l := S)
    (fun k _ => inI8_mul_bounds (hx k) (hw k))
  have hlen : S.length ≤ K := nodup_length_le_fin S hnd
  unfold MAX_I32_DOT_K at hK
  unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
  omega

/-- Full dot-product magnitude bound `|dotInt x w| ≤ K * 16384` for `inI8` inputs. -/
theorem dotInt_i8_abs_le {K : Nat} (x w : Fin K → Int)
    (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    -((K : Int) * 16384) ≤ dotInt x w ∧ dotInt x w ≤ (K : Int) * 16384 := by
  rw [dotInt_eq_listSumInt_finRange]
  have hb := listSumInt_abs_le (B := 16384) (l := List.finRange K)
    (fun k _ => inI8_mul_bounds (hx k) (hw k))
  rw [List.length_finRange] at hb
  exact hb

/-- Full dot-product magnitude bound `|dotInt x w| ≤ K * 16256` when `x k ∈ [-127, 127]` and `inI8 (w k)`. -/
theorem dotInt_sym127_i8_abs_le {K : Nat} (x w : Fin K → Int)
    (hx : ∀ k, -127 ≤ x k ∧ x k ≤ 127) (hw : ∀ k, inI8 (w k)) :
    -((K : Int) * 16256) ≤ dotInt x w ∧ dotInt x w ≤ (K : Int) * 16256 := by
  rw [dotInt_eq_listSumInt_finRange]
  have hb := listSumInt_abs_le (B := 16256) (l := List.finRange K)
    (fun k _ => inI8_sym127_mul_bounds (hx k) (hw k))
  rw [List.length_finRange] at hb
  exact hb

/-- Full `Int32` no-overflow for `dotInt` whenever `K ≤ 131071`. -/
theorem dotInt_i8_inI32 {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    inI32 (dotInt x w) := by
  have hb := dotInt_i8_abs_le x w hx hw
  unfold MAX_I32_DOT_K at hK
  unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
  omega

/-! ### 3.1 Sequential `Int32` Accumulation (`dp4a_generic_kernel` unaligned scalar path) -/

/-- Sequential `int32_t` dot-product accumulator wrapping at every step `0..m-1`. -/
def dotSeqI32 {K : Nat} (x w : Fin K → Int) : Nat → Int
  | 0 => 0
  | m + 1 =>
    if hm : m < K then
      wrapI32 (dotSeqI32 x w m + wrapI8 (x ⟨m, hm⟩) * wrapI8 (w ⟨m, hm⟩))
    else
      dotSeqI32 x w m

/-- Sequential `Int32` accumulation NEVER wraps at any intermediate step `m ≤ K`
    and equals exact `dotInt x w` at `m = K`. -/
theorem dotSeqI32_exact {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    (∀ m, m ≤ K →
      inI32 (sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) m) ∧
      dotSeqI32 x w m = sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) m) ∧
    dotSeqI32 x w K = dotInt x w := by
  have hprefix : ∀ m, m ≤ K →
      inI32 (sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) m) ∧
      dotSeqI32 x w m = sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) m := by
    intro m
    induction m with
    | zero =>
      intro _
      exact ⟨by simp [sumInt, inI32, LIMB_I32_MIN, LIMB_I32_MAX], rfl⟩
    | succ r ih =>
      intro hr
      have hrK : r < K := Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hr
      have hprev := ih (Nat.le_of_succ_le hr)
      have hterm_bnd : ∀ k, k < r + 1 →
          -(16384 : Int) ≤ (if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) ∧
          (if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) ≤ 16384 := by
        intro k hk
        have hkK : k < K := Nat.lt_of_lt_of_le hk hr
        simp only [hkK, ↓reduceDIte]
        exact inI8_mul_bounds (hx ⟨k, hkK⟩) (hw ⟨k, hkK⟩)
      have hsum_ub : sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (r + 1) ≤
          ((r + 1 : Nat) : Int) * 16384 := by
        have h1 := sumInt_le (fun k hk => (hterm_bnd k hk).2)
        rw [sumInt_const] at h1
        exact h1
      have hsum_lb : -(((r + 1 : Nat) : Int) * 16384) ≤
          sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (r + 1) := by
        have h1 := sumInt_le (fun k hk => (hterm_bnd k hk).1)
        rw [sumInt_const, Int.mul_neg] at h1
        exact h1
      have hin : inI32 (sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (r + 1)) := by
        unfold MAX_I32_DOT_K at hK
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
        omega
      refine ⟨hin, ?_⟩
      simp only [dotSeqI32, hrK, ↓reduceDIte, hprev.2]
      rw [wrapI8_eq_self (hx ⟨r, hrK⟩), wrapI8_eq_self (hw ⟨r, hrK⟩)]
      have hsum_eq : sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) r +
          x ⟨r, hrK⟩ * w ⟨r, hrK⟩ =
          sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (r + 1) := by
        simp [sumInt, hrK]
      rw [hsum_eq]
      exact wrapI32_eq_self hin
  exact ⟨hprefix, (hprefix K (Nat.le_refl K)).2⟩

/-! ### 3.2 4-Lane `__dp4a` Accumulation (`dp4a_generic_kernel` aligned4 & `dp4a_*_vec16`) -/

/-- 4-lane `__dp4a` accumulator executing `m` consecutive `dp4aStepI32` instructions over `K = 4 * k4`. -/
def dotDp4aI32 {k4 : Nat} (x w : Fin (4 * k4) → Int) : Nat → Int
  | 0 => 0
  | m + 1 =>
    if hm : m < k4 then
      dp4aStepI32 (dotDp4aI32 x w m)
        (fun i => x ⟨4 * m + i.val, by have := i.isLt; omega⟩)
        (fun i => w ⟨4 * m + i.val, by have := i.isLt; omega⟩)
    else
      dotDp4aI32 x w m

/-- 4-lane `__dp4a` accumulation NEVER wraps `int32_t` at any step `m ≤ k4`
    and equals exact `dotInt x w` for all `4 * k4 ≤ 131071`. -/
theorem dp4a_dot_i32_exact {k4 : Nat} (hK : 4 * k4 ≤ MAX_I32_DOT_K)
    (x w : Fin (4 * k4) → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    (∀ m, m ≤ k4 →
      inI32 (sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * m)) ∧
      dotDp4aI32 x w m =
        sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * m)) ∧
    dotDp4aI32 x w k4 = dotInt x w := by
  have hprefix : ∀ m, m ≤ k4 →
      inI32 (sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * m)) ∧
      dotDp4aI32 x w m =
        sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * m) := by
    intro m
    induction m with
    | zero =>
      intro _
      exact ⟨by simp [sumInt, inI32, LIMB_I32_MIN, LIMB_I32_MAX], rfl⟩
    | succ r ih =>
      intro hr
      have hrk : r < k4 := Nat.lt_of_lt_of_le (Nat.lt_succ_self r) hr
      have hprev := ih (Nat.le_of_succ_le hr)
      have hstep_sum :
          sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * (r + 1)) =
          sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * r) +
          dp4aLaneSum
            (fun i => x ⟨4 * r + i.val, by have := i.isLt; omega⟩)
            (fun i => w ⟨4 * r + i.val, by have := i.isLt; omega⟩) := by
        have h4 : 4 * (r + 1) = (4 * r) + 4 := by omega
        rw [h4, sumInt_split]
        have h0 : 4 * r + 0 < 4 * k4 := by omega
        have h1 : 4 * r + 1 < 4 * k4 := by omega
        have h2 : 4 * r + 2 < 4 * k4 := by omega
        have h3 : 4 * r + 3 < 4 * k4 := by omega
        have hv0 : (0 : Fin 4).val = 0 := rfl
        have hv1 : (1 : Fin 4).val = 1 := rfl
        have hv2 : (2 : Fin 4).val = 2 := rfl
        have hv3 : (3 : Fin 4).val = 3 := rfl
        simp only [sumInt, dp4aLaneSum, h0, h1, h2, h3, ↓reduceDIte, hv0, hv1, hv2, hv3]
        omega
      have hterm_bnd : ∀ k, k < 4 * (r + 1) →
          -(16384 : Int) ≤ (if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) ∧
          (if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) ≤ 16384 := by
        intro k hk
        have hkK : k < 4 * k4 := by omega
        simp only [hkK, ↓reduceDIte]
        exact inI8_mul_bounds (hx ⟨k, hkK⟩) (hw ⟨k, hkK⟩)
      have hsum_ub : sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * (r + 1)) ≤
          ((4 * (r + 1) : Nat) : Int) * 16384 := by
        have h1 := sumInt_le (fun k hk => (hterm_bnd k hk).2)
        rw [sumInt_const] at h1
        exact h1
      have hsum_lb : -(((4 * (r + 1) : Nat) : Int) * 16384) ≤
          sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * (r + 1)) := by
        have h1 := sumInt_le (fun k hk => (hterm_bnd k hk).1)
        rw [sumInt_const, Int.mul_neg] at h1
        exact h1
      have hin : inI32 (sumInt (fun k => if hk : k < 4 * k4 then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) (4 * (r + 1))) := by
        unfold MAX_I32_DOT_K at hK
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
        omega
      refine ⟨hin, ?_⟩
      simp only [dotDp4aI32, hrk, ↓reduceDIte, hprev.2]
      rw [dp4aStepI32_exact hprev.1 (fun _ => hx _) (fun _ => hw _) (hstep_sum ▸ hin)]
      exact hstep_sum.symm
  exact ⟨hprefix, (hprefix k4 (Nat.le_refl k4)).2⟩

/-! ### 3.3 32-Lane Warp Butterfly Reduction (`warp_sum_i32`, `int_gemm_cuda.cu:155-161`) -/

/-- One step of `v += __shfl_down_sync(0xffffffffu, v, offset)` in `int32_t`.
    Under real CUDA/PTX `shfl.sync.down.b32` (default clamp `c = 31`), lanes with
    `l + offset ≥ 32` receive their own register `v l`, computing `wrapI32 (v l + v l)`. -/
def warpShflDownStepI32 (offset : Nat) (v : Fin 32 → Int) : Fin 32 → Int :=
  fun l =>
    if h : l.val + offset < 32 then
      wrapI32 (v l + v ⟨l.val + offset, h⟩)
    else
      wrapI32 (v l + v l)

/-- Full 5-stage `warp_sum_i32` butterfly (`offset = 16, 8, 4, 2, 1`, returning lane 0). -/
def warpSumI32 (v0 : Fin 32 → Int) : Int :=
  let v1 := warpShflDownStepI32 16 v0
  let v2 := warpShflDownStepI32 8 v1
  let v3 := warpShflDownStepI32 4 v2
  let v4 := warpShflDownStepI32 2 v3
  let v5 := warpShflDownStepI32 1 v4
  v5 ⟨0, by decide⟩

/-- Active-cone `Int32` no-overflow predicate for `warpSumI32`: every lane `l < offset` in
    lane 0's dependency cone across all 5 stages (`offset = 16, 8, 4, 2, 1`) stays in `inI32`. -/
def warpSumActiveConeNoOverflow (v0 : Fin 32 → Int) : Prop :=
  let v1 := warpShflDownStepI32 16 v0
  let v2 := warpShflDownStepI32 8 v1
  let v3 := warpShflDownStepI32 4 v2
  let v4 := warpShflDownStepI32 2 v3
  (∀ l : Fin 32, inI32 (v0 l)) ∧
  (∀ l : Fin 32, (h : l.val < 16) → inI32 (v0 l + v0 ⟨l.val + 16, by omega⟩)) ∧
  (∀ l : Fin 32, (h : l.val < 8)  → inI32 (v1 l + v1 ⟨l.val + 8, by omega⟩)) ∧
  (∀ l : Fin 32, (h : l.val < 4)  → inI32 (v2 l + v2 ⟨l.val + 4, by omega⟩)) ∧
  (∀ l : Fin 32, (h : l.val < 2)  → inI32 (v3 l + v3 ⟨l.val + 2, by omega⟩)) ∧
  inI32 (v4 ⟨0, by decide⟩ + v4 ⟨1, by decide⟩)

/-- Single-stage all-32-lane `Int32` no-overflow predicate (including clamped upper lanes `l + offset ≥ 32`). -/
def warpShflDownStepAllInI32 (offset : Nat) (v : Fin 32 → Int) : Prop :=
  ∀ l : Fin 32,
    if h : l.val + offset < 32 then
      inI32 (v l + v ⟨l.val + offset, h⟩)
    else
      inI32 (v l + v l)

/-- All-32-lane, all-5-stage `Int32` no-overflow predicate for `warp_sum_i32` under true PTX clamping
    (certifying zero C++ signed `int32_t` overflow UB on EVERY lane `0..31`, not just lane 0). -/
def warpSumAllLanesNoOverflow (v0 : Fin 32 → Int) : Prop :=
  let v1 := warpShflDownStepI32 16 v0
  let v2 := warpShflDownStepI32 8 v1
  let v3 := warpShflDownStepI32 4 v2
  let v4 := warpShflDownStepI32 2 v3
  (∀ l : Fin 32, inI32 (v0 l)) ∧
  warpShflDownStepAllInI32 16 v0 ∧
  warpShflDownStepAllInI32 8 v1 ∧
  warpShflDownStepAllInI32 4 v2 ∧
  warpShflDownStepAllInI32 2 v3 ∧
  warpShflDownStepAllInI32 1 v4

theorem nodup_append_sub {α : Type} {l₁ l₂ : List α} (h : (l₁ ++ l₂).Nodup) :
    l₁.Nodup ∧ l₂.Nodup := by
  rw [List.nodup_append] at h
  exact ⟨h.1, h.2.1⟩

/-- Helper: any list of distinct lanes produces a `Nodup` concatenation of their lane sets. -/
def flatLaneSets {K : Nat} (laneSet : Fin 32 → List (Fin K)) : List (Fin 32) → List (Fin K)
  | [] => []
  | l :: ls => laneSet l ++ flatLaneSets laneSet ls

theorem flatLaneSets_append {K : Nat} (laneSet : Fin 32 → List (Fin K))
    (ls₁ ls₂ : List (Fin 32)) :
    flatLaneSets laneSet (ls₁ ++ ls₂) = flatLaneSets laneSet ls₁ ++ flatLaneSets laneSet ls₂ := by
  induction ls₁ with
  | nil => rfl
  | cons l t ih => simp [flatLaneSets, ih, List.append_assoc]

theorem mem_flatLaneSets_iff {K : Nat} (laneSet : Fin 32 → List (Fin K))
    (ls : List (Fin 32)) (a : Fin K) :
    a ∈ flatLaneSets laneSet ls ↔ ∃ l ∈ ls, a ∈ laneSet l := by
  induction ls with
  | nil => simp [flatLaneSets]
  | cons l t ih =>
    simp only [flatLaneSets, List.mem_append, ih, List.mem_cons]
    constructor
    · rintro (h | ⟨l', hl', ha⟩)
      · exact ⟨l, Or.inl rfl, h⟩
      · exact ⟨l', Or.inr hl', ha⟩
    · rintro ⟨l', rfl | hl', ha⟩
      · exact Or.inl ha
      · exact Or.inr ⟨l', hl', ha⟩

theorem flatLaneSets_nodup {K : Nat} (laneSet : Fin 32 → List (Fin K))
    (hnd_each : ∀ l : Fin 32, (laneSet l).Nodup)
    (hdisj : ∀ l₁ l₂ : Fin 32, l₁ ≠ l₂ → ∀ a, a ∈ laneSet l₁ → a ∉ laneSet l₂) :
    ∀ {ls : List (Fin 32)}, ls.Nodup → (flatLaneSets laneSet ls).Nodup
  | [], _ => List.nodup_nil
  | l :: t, hnd => by
    rw [List.nodup_cons] at hnd
    simp only [flatLaneSets]
    rw [List.nodup_append]
    refine ⟨hnd_each l, flatLaneSets_nodup laneSet hnd_each hdisj hnd.2, ?_⟩
    intro a ha b hb hab
    subst hab
    rw [mem_flatLaneSets_iff] at hb
    rcases hb with ⟨l', hl', ha'⟩
    have hne : l ≠ l' := fun h => hnd.1 (h ▸ hl')
    exact hdisj l l' hne a ha ha'

/-- **Theorem 3b (32-Lane Warp Butterfly `warp_sum_i32` Active-Cone No-Overflow & Lane-0 Exactness)**:
    For ANY partition of `Fin K` (`K ≤ 131071`) across the 32 lanes of a CUDA warp under exact PTX
    `__shfl_down_sync` clamping (`wrapI32 (v l + v l)` when `l + offset ≥ 32`), EVERY active-cone
    addition (`l < offset` across all 5 stages) satisfies `inI32` (zero wrap!) and lane 0 returns
    the exact integer dot product `dotInt x w`.
    (For all-32-lane no-overflow including clamped upper lanes `l ≥ offset`, see
    `warp_butterfly_all_lanes_no_overflow` and `warp_stride32_pipeline_exact` below.) -/
theorem warp_butterfly_i32_exact {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k))
    (laneSet : Fin 32 → List (Fin K))
    (hnd_each : ∀ l : Fin 32, (laneSet l).Nodup)
    (hdisj : ∀ l₁ l₂ : Fin 32, l₁ ≠ l₂ → ∀ a, a ∈ laneSet l₁ → a ∉ laneSet l₂)
    (hcover : ∀ k : Fin K, ∃ l : Fin 32, k ∈ laneSet l) :
    let v0 : Fin 32 → Int := fun l => listSumInt (fun k => x k * w k) (laneSet l)
    warpSumActiveConeNoOverflow v0 ∧ warpSumI32 v0 = dotInt x w := by
  dsimp only
  let f : Fin K → Int := fun k => x k * w k
  let S : List (Fin 32) → Int := fun ls => listSumInt f (flatLaneSets laneSet ls)
  have hS_add : ∀ ls₁ ls₂ : List (Fin 32), S (ls₁ ++ ls₂) = S ls₁ + S ls₂ := by
    intro ls₁ ls₂
    dsimp only [S]
    rw [flatLaneSets_append, listSumInt_append]
  have hS_i32 : ∀ ls : List (Fin 32), ls.Nodup → inI32 (S ls) := by
    intro ls hnd
    exact partial_sum_i32_no_overflow_any_subset hK x w hx hw
      (flatLaneSets laneSet ls) (flatLaneSets_nodup laneSet hnd_each hdisj hnd)
  have hS_single : ∀ l : Fin 32, S [l] = listSumInt f (laneSet l) := by
    intro l
    simp [S, flatLaneSets]
  let v0 : Fin 32 → Int := fun l => listSumInt f (laneSet l)
  let L1 : Fin 32 → List (Fin 32) := fun l =>
    if h : l.val + 16 < 32 then [l, ⟨l.val + 16, h⟩] else [l]
  have hv0_i32 : ∀ l : Fin 32, inI32 (v0 l) := by
    intro l
    rw [show v0 l = S [l] from (hS_single l).symm]
    exact hS_i32 [l] (by simp)
  have hcone1 : ∀ l : Fin 32, (h : l.val < 16) → inI32 (v0 l + v0 ⟨l.val + 16, by omega⟩) := by
    intro l hl
    have hlt : l.val + 16 < 32 := by omega
    change inI32 (listSumInt f (laneSet l) + listSumInt f (laneSet ⟨l.val + 16, hlt⟩))
    rw [← hS_single l, ← hS_single ⟨l.val + 16, hlt⟩, ← hS_add]
    exact hS_i32 _ (by simp [Fin.ext_iff])
  have hv1 : ∀ l : Fin 32, l.val < 16 →
      warpShflDownStepI32 16 v0 l = S (L1 l) := by
    intro l hl
    have hlt : l.val + 16 < 32 := by omega
    simp only [warpShflDownStepI32, hlt, ↓reduceDIte, v0, L1]
    rw [← hS_single l, ← hS_single ⟨l.val + 16, hlt⟩, ← hS_add]
    exact wrapI32_eq_self (hS_i32 _ (by simp [Fin.ext_iff]))
  let v1 := warpShflDownStepI32 16 v0
  let L2 : Fin 32 → List (Fin 32) := fun l =>
    if h : l.val + 8 < 32 then L1 l ++ L1 ⟨l.val + 8, h⟩ else L1 l
  have hcone2 : ∀ l : Fin 32, (h : l.val < 8) → inI32 (v1 l + v1 ⟨l.val + 8, by omega⟩) := by
    intro l hl
    have hlt : l.val + 8 < 32 := by omega
    dsimp only [v1]
    rw [hv1 l (by omega), hv1 ⟨l.val + 8, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply hS_i32
    have h1 : l.val + 16 < 32 := by omega
    have h2 : l.val + 8 + 16 < 32 := by omega
    simp [L1, h1, h2, Fin.ext_iff]; omega
  have hv2 : ∀ l : Fin 32, l.val < 8 →
      warpShflDownStepI32 8 v1 l = S (L2 l) := by
    intro l hl
    have hlt : l.val + 8 < 32 := by omega
    simp only [warpShflDownStepI32, hlt, ↓reduceDIte, L2]
    dsimp only [v1]
    rw [hv1 l (by omega), hv1 ⟨l.val + 8, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply wrapI32_eq_self
    apply hS_i32
    have h1 : l.val + 16 < 32 := by omega
    have h2 : l.val + 8 + 16 < 32 := by omega
    simp [L1, h1, h2, Fin.ext_iff]; omega
  let v2 := warpShflDownStepI32 8 v1
  let L3 : Fin 32 → List (Fin 32) := fun l =>
    if h : l.val + 4 < 32 then L2 l ++ L2 ⟨l.val + 4, h⟩ else L2 l
  have hcone3 : ∀ l : Fin 32, (h : l.val < 4) → inI32 (v2 l + v2 ⟨l.val + 4, by omega⟩) := by
    intro l hl
    have hlt : l.val + 4 < 32 := by omega
    dsimp only [v2]
    rw [hv2 l (by omega), hv2 ⟨l.val + 4, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply hS_i32
    have h0 : l.val + 8 < 32 := by omega
    have h1 : l.val + 16 < 32 := by omega
    have h2 : l.val + 8 + 16 < 32 := by omega
    have h3 : l.val + 4 + 8 < 32 := by omega
    have h4 : l.val + 4 + 16 < 32 := by omega
    have h5 : l.val + 4 + 8 + 16 < 32 := by omega
    simp [L2, L1, h0, h1, h2, h3, h4, h5, Fin.ext_iff]; omega
  have hv3 : ∀ l : Fin 32, l.val < 4 →
      warpShflDownStepI32 4 v2 l = S (L3 l) := by
    intro l hl
    have hlt : l.val + 4 < 32 := by omega
    simp only [warpShflDownStepI32, hlt, ↓reduceDIte, L3]
    dsimp only [v2]
    rw [hv2 l (by omega), hv2 ⟨l.val + 4, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply wrapI32_eq_self
    apply hS_i32
    have h0 : l.val + 8 < 32 := by omega
    have h1 : l.val + 16 < 32 := by omega
    have h2 : l.val + 8 + 16 < 32 := by omega
    have h3 : l.val + 4 + 8 < 32 := by omega
    have h4 : l.val + 4 + 16 < 32 := by omega
    have h5 : l.val + 4 + 8 + 16 < 32 := by omega
    simp [L2, L1, h0, h1, h2, h3, h4, h5, Fin.ext_iff]; omega
  let v3 := warpShflDownStepI32 4 v2
  let L4 : Fin 32 → List (Fin 32) := fun l =>
    if h : l.val + 2 < 32 then L3 l ++ L3 ⟨l.val + 2, h⟩ else L3 l
  have hcone4 : ∀ l : Fin 32, (h : l.val < 2) → inI32 (v3 l + v3 ⟨l.val + 2, by omega⟩) := by
    intro l hl
    have hlt : l.val + 2 < 32 := by omega
    dsimp only [v3]
    rw [hv3 l (by omega), hv3 ⟨l.val + 2, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply hS_i32
    have hcase : l = ⟨0, by decide⟩ ∨ l = ⟨1, by decide⟩ := by
      rcases l with ⟨val, isLt⟩
      have : val = 0 ∨ val = 1 := by dsimp only at hl; omega
      rcases this with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr rfl
    rcases hcase with rfl | rfl
    · have h2 : (⟨(⟨0, by decide⟩ : Fin 32).val + 2, hlt⟩ : Fin 32) = ⟨2, by decide⟩ := rfl
      rw [h2]; decide
    · have h3 : (⟨(⟨1, by decide⟩ : Fin 32).val + 2, hlt⟩ : Fin 32) = ⟨3, by decide⟩ := rfl
      rw [h3]; decide
  have hv4 : ∀ l : Fin 32, l.val < 2 →
      warpShflDownStepI32 2 v3 l = S (L4 l) := by
    intro l hl
    have hlt : l.val + 2 < 32 := by omega
    simp only [warpShflDownStepI32, hlt, ↓reduceDIte, L4]
    dsimp only [v3]
    rw [hv3 l (by omega), hv3 ⟨l.val + 2, hlt⟩ (by dsimp only; omega), ← hS_add]
    apply wrapI32_eq_self
    apply hS_i32
    have hcase : l = ⟨0, by decide⟩ ∨ l = ⟨1, by decide⟩ := by
      rcases l with ⟨val, isLt⟩
      have : val = 0 ∨ val = 1 := by dsimp only at hl; omega
      rcases this with rfl | rfl
      · exact Or.inl rfl
      · exact Or.inr rfl
    rcases hcase with rfl | rfl
    · have h2 : (⟨(⟨0, by decide⟩ : Fin 32).val + 2, hlt⟩ : Fin 32) = ⟨2, by decide⟩ := rfl
      rw [h2]; decide
    · have h3 : (⟨(⟨1, by decide⟩ : Fin 32).val + 2, hlt⟩ : Fin 32) = ⟨3, by decide⟩ := rfl
      rw [h3]; decide
  let v4 := warpShflDownStepI32 2 v3
  let L5 : List (Fin 32) := L4 ⟨0, by decide⟩ ++ L4 ⟨1, by decide⟩
  have hL5_nd : L5.Nodup := by decide
  have hL5_all : ∀ l : Fin 32, l ∈ L5 := by decide
  have hcone5 : inI32 (v4 ⟨0, by decide⟩ + v4 ⟨1, by decide⟩) := by
    dsimp only [v4]
    rw [hv4 ⟨0, by decide⟩ (by decide), hv4 ⟨1, by decide⟩ (by decide), ← hS_add]
    exact hS_i32 L5 hL5_nd
  have hv5 : warpSumI32 v0 = S L5 := by
    unfold warpSumI32
    change warpShflDownStepI32 1 v4 ⟨0, by decide⟩ = S L5
    simp only [warpShflDownStepI32, show (0 : Nat) + 1 < 32 by decide, ↓reduceDIte]
    dsimp only [v4]
    rw [hv4 ⟨0, by decide⟩ (by decide), hv4 ⟨1, by decide⟩ (by decide), ← hS_add]
    exact wrapI32_eq_self (hS_i32 L5 hL5_nd)
  refine ⟨⟨hv0_i32, hcone1, hcone2, hcone3, hcone4, hcone5⟩, ?_⟩
  rw [hv5, dotInt_eq_listSumInt_finRange]
  apply listSumInt_eq_of_nodup_equiv f
  · exact flatLaneSets_nodup laneSet hnd_each hdisj hL5_nd
  · exact finRange_nodup K
  · intro k
    constructor
    · intro _; exact List.mem_finRange k
    · intro _
      rw [mem_flatLaneSets_iff]
      rcases hcover k with ⟨l, hl⟩
      exact ⟨l, hL5_all l, hl⟩

/-- Worst-case lane-count propagation for one clamped butterfly step (`offset = 16, 8, 4, 2, 1`). -/
def warpCountStep (offset : Nat) (c : Fin 32 → Nat) : Fin 32 → Nat :=
  fun l => if h : l.val + offset < 32 then c l + c ⟨l.val + offset, h⟩ else c l + c l

/-- Sharp balanced lane-count envelope: lanes `0..30` hold `≤ 4096` terms and lane `31` holds
    `≤ 4095` terms (satisfied by ALL three CUDA stride-32 schedules up to `K = 131071`, and by
    any uniform bound `≤ 4095`). Every lane's butterfly path hits lane 31 at least once, so ALL
    32 lanes stay `≤ 131071` after all 5 stages! -/
def warpMaxLaneCount0 : Fin 32 → Nat :=
  fun l => if l.val < 31 then 4096 else 4095

/-- **Theorem 3b' (All-32-Lane, All-5-Stage `Int32` No-Overflow Under True PTX Clamping)**:
    Whenever lanes `0..30` start with `|v0 l| ≤ 4096 * 16384` and lane `31` starts with
    `|v0 31| ≤ 4095 * 16384` (in particular whenever every lane has `≤ 4095` INT8 products,
    or under any CUDA stride-32 schedule up to `K ≤ 131071`), EVERY SINGLE ONE of the 32 lanes
    across ALL 5 `__shfl_down_sync` stages (including clamped upper lanes `l + offset ≥ 32`)
    stays strictly inside `inI32` — proving zero C++ signed `int32_t` overflow UB anywhere in the warp! -/
theorem warp_butterfly_all_lanes_no_overflow (v0 : Fin 32 → Int)
    (h0 : ∀ l : Fin 32,
      -((warpMaxLaneCount0 l : Int) * 16384) ≤ v0 l ∧
      v0 l ≤ (warpMaxLaneCount0 l : Int) * 16384) :
    warpSumAllLanesNoOverflow v0 := by
  have hstep : ∀ (offset : Nat) (v : Fin 32 → Int) (c : Fin 32 → Nat),
      (∀ l : Fin 32, -((c l : Int) * 16384) ≤ v l ∧ v l ≤ (c l : Int) * 16384) →
      (∀ l : Fin 32, warpCountStep offset c l ≤ MAX_I32_DOT_K) →
      warpShflDownStepAllInI32 offset v ∧
      (∀ l : Fin 32,
        -((warpCountStep offset c l : Int) * 16384) ≤ warpShflDownStepI32 offset v l ∧
        warpShflDownStepI32 offset v l ≤ (warpCountStep offset c l : Int) * 16384) := by
    intro offset v c hv hcap
    have hall : warpShflDownStepAllInI32 offset v := by
      intro l
      have hcl := hcap l
      unfold warpCountStep MAX_I32_DOT_K at hcl
      split
      · rename_i hlt
        simp only [hlt, ↓reduceDIte] at hcl
        have h1 := hv l
        have h2 := hv ⟨l.val + offset, hlt⟩
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
        omega
      · rename_i hge
        simp only [hge, ↓reduceDIte] at hcl
        have h1 := hv l
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
        omega
    refine ⟨hall, ?_⟩
    intro l
    have hall_l := hall l
    unfold warpShflDownStepI32 warpCountStep
    split
    · rename_i hlt
      simp only [hlt, ↓reduceDIte] at hall_l
      rw [wrapI32_eq_self hall_l]
      have h1 := hv l
      have h2 := hv ⟨l.val + offset, hlt⟩
      omega
    · rename_i hge
      simp only [hge, ↓reduceDIte] at hall_l
      rw [wrapI32_eq_self hall_l]
      have h1 := hv l
      omega
  let c0 := warpMaxLaneCount0
  let c1 := warpCountStep 16 c0
  let c2 := warpCountStep 8 c1
  let c3 := warpCountStep 4 c2
  let c4 := warpCountStep 2 c3
  have hc0 : ∀ l : Fin 32, c0 l ≤ MAX_I32_DOT_K := by decide
  have hc1 : ∀ l : Fin 32, c1 l ≤ MAX_I32_DOT_K := by decide
  have hc2 : ∀ l : Fin 32, c2 l ≤ MAX_I32_DOT_K := by decide
  have hc3 : ∀ l : Fin 32, c3 l ≤ MAX_I32_DOT_K := by decide
  have hc4 : ∀ l : Fin 32, c4 l ≤ MAX_I32_DOT_K := by decide
  have hc5 : ∀ l : Fin 32, warpCountStep 1 c4 l ≤ MAX_I32_DOT_K := by decide
  have hv0_i32 : ∀ l : Fin 32, inI32 (v0 l) := by
    intro l
    have h1 := h0 l
    have h2 : warpMaxLaneCount0 l ≤ MAX_I32_DOT_K := hc0 l
    unfold MAX_I32_DOT_K at h2
    unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
    omega
  have s1 := hstep 16 v0 c0 h0 hc1
  have s2 := hstep 8 (warpShflDownStepI32 16 v0) c1 s1.2 hc2
  have s3 := hstep 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16 v0)) c2 s2.2 hc3
  have s4 := hstep 2 (warpShflDownStepI32 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16 v0))) c3 s3.2 hc4
  have s5 := hstep 1 (warpShflDownStepI32 2 (warpShflDownStepI32 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16 v0)))) c4 s4.2 hc5
  exact ⟨hv0_i32, s1.1, s2.1, s3.1, s4.1, s5.1⟩

/-- Per-lane wrapping `int32_t` sequential accumulator over a lane's assigned index list. -/
def listDotI32 {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | a :: as => wrapI32 (f a + listDotI32 f as)

theorem listDotI32_exact {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    ∀ (S : List (Fin K)), S.Nodup →
      listDotI32 (fun k => x k * w k) S = listSumInt (fun k => x k * w k) S
  | [], _ => rfl
  | a :: t, hnd => by
    rw [List.nodup_cons] at hnd
    have iht := listDotI32_exact hK x w hx hw t hnd.2
    simp only [listDotI32, iht]
    have hsum_i32 := partial_sum_i32_no_overflow_any_subset hK x w hx hw (a :: t) (List.nodup_cons.mpr hnd)
    simp only [listSumInt] at hsum_i32 ⊢
    exact wrapI32_eq_self hsum_i32

/-- Concrete CUDA stride-32 warp lane assignment parameterized by `blockSize`:
    - `blockSize = 1`: scalar stride-32 (`dp4a_generic_kernel` unaligned loop)
    - `blockSize = 4`: 4-byte `__dp4a` stride-32 (`dp4a_generic_kernel` aligned4 loop)
    - `blockSize = 16`: 16-byte `vec16` stride-32 (`dp4a_gemv_*_vec16_kernel`, `dp4a_smallm_*_vec16_kernel`). -/
def strideLaneSet (blockSize K : Nat) (l : Fin 32) : List (Fin K) :=
  (List.finRange K).filter (fun k => decide ((k.val / blockSize) % 32 = l.val))

theorem strideLaneSet_partition (blockSize K : Nat) :
    (∀ l : Fin 32, (strideLaneSet blockSize K l).Nodup) ∧
    (∀ l₁ l₂ : Fin 32, l₁ ≠ l₂ → ∀ a, a ∈ strideLaneSet blockSize K l₁ → a ∉ strideLaneSet blockSize K l₂) ∧
    (∀ k : Fin K, ∃ l : Fin 32, k ∈ strideLaneSet blockSize K l) := by
  refine ⟨?_, ?_, ?_⟩
  · intro l
    exact (finRange_nodup K).filter _
  · intro l₁ l₂ hne a ha1 ha2
    have h1 := of_decide_eq_true (List.mem_filter.mp ha1).2
    have h2 := of_decide_eq_true (List.mem_filter.mp ha2).2
    exact hne (Fin.ext (h1.symm.trans h2))
  · intro k
    refine ⟨⟨(k.val / blockSize) % 32, Nat.mod_lt _ (by decide)⟩, ?_⟩
    exact List.mem_filter.mpr ⟨List.mem_finRange k, by simp⟩

/-- Exact length bound for `strideLaneSet blockSize K l`: for `blockSize ∈ {1, 4, 16}` and ANY
    `K ≤ 131071`, every lane `0..30` holds `≤ 4096` indices and lane `31` holds `≤ 4095` indices! -/
theorem strideLaneSet_length_le_maxCount (blockSize K : Nat)
    (hbs : blockSize = 1 ∨ blockSize = 4 ∨ blockSize = 16)
    (hK : K ≤ MAX_I32_DOT_K) (l : Fin 32) :
    (strideLaneSet blockSize K l).length ≤ warpMaxLaneCount0 l := by
  let S := strideLaneSet blockSize K l
  have hS_nd : S.Nodup := (strideLaneSet_partition blockSize K).1 l
  have hlt_map : ∀ k ∈ S,
      (k.val / (32 * blockSize)) * blockSize + k.val % blockSize < warpMaxLaneCount0 l := by
    intro k hk
    have hmem : (k.val / blockSize) % 32 = l.val := of_decide_eq_true (List.mem_filter.mp hk).2
    have hkK : k.val < K := k.isLt
    have hl32 : l.val < 32 := l.isLt
    unfold MAX_I32_DOT_K at hK
    unfold warpMaxLaneCount0
    rcases hbs with rfl | rfl | rfl <;> (split <;> omega)
  let mapped : List (Fin (warpMaxLaneCount0 l)) :=
    S.attach.map (fun ⟨k, hk⟩ => ⟨(k.val / (32 * blockSize)) * blockSize + k.val % blockSize, hlt_map k hk⟩)
  have hlen : mapped.length = S.length := by simp [mapped]
  rw [show (strideLaneSet blockSize K l).length = mapped.length from hlen.symm]
  apply nodup_length_le_fin
  have hmap_nd : ∀ (L : List (Fin K)) (hnd : L.Nodup)
      (hL : ∀ k ∈ L, (k.val / blockSize) % 32 = l.val)
      (hb : ∀ k ∈ L, (k.val / (32 * blockSize)) * blockSize + k.val % blockSize < warpMaxLaneCount0 l),
      (L.attach.map (fun ⟨k, hk⟩ =>
        (⟨(k.val / (32 * blockSize)) * blockSize + k.val % blockSize, hb k hk⟩ : Fin (warpMaxLaneCount0 l)))).Nodup := by
    intro L
    induction L with
    | nil => intro _ _ _; exact List.nodup_nil
    | cons a t ih =>
      intro hnd hL hb
      rw [List.nodup_cons] at hnd
      simp only [List.attach_cons, List.map_cons, List.map_map, List.nodup_cons]
      refine ⟨?_, ?_⟩
      · intro hmem
        rw [List.mem_map] at hmem
        rcases hmem with ⟨⟨b, hbt⟩, _, heq⟩
        simp only [Function.comp_apply] at heq
        have hval := congrArg (fun x : Fin (warpMaxLaneCount0 l) => x.val) heq
        dsimp only at hval
        have ha_lane : (a.val / blockSize) % 32 = l.val := hL a List.mem_cons_self
        have hb_lane : (b.val / blockSize) % 32 = l.val := hL b (List.mem_cons_of_mem a hbt)
        have hba_val : b.val = a.val := by
          rcases hbs with rfl | rfl | rfl <;> omega
        exact hnd.1 ((Fin.ext hba_val) ▸ hbt)
      · exact ih hnd.2 (fun k hk => hL k (List.mem_cons_of_mem a hk))
          (fun k hk => hb k (List.mem_cons_of_mem a hk))
  exact hmap_nd S hS_nd (fun k hk => of_decide_eq_true (List.mem_filter.mp hk).2) hlt_map

/-- **Theorem 3b'' (End-to-End CUDA Stride-32 Warp Pipeline — Per-Lane `Int32` Accumulation +
    All-32-Lane `warp_sum_i32` Butterfly)**:
    Composes per-lane wrapping `Int32` accumulation (`listDotI32`) with real PTX-clamped `warpSumI32`
    for ALL THREE concrete CUDA schedules (`blockSize = 1` scalar, `blockSize = 4` `__dp4a`,
    `blockSize = 16` `vec16`) up to `K ≤ 131071`, proving:
    1. Every lane's sequential `Int32` accumulation never wraps and equals `listSumInt`.
    2. ALL 32 lanes across ALL 5 `__shfl_down_sync` stages stay strictly inside `inI32`
       (zero C++ signed overflow UB even on clamped upper lanes!).
    3. Lane 0 returns exact `dotInt x w`. -/
theorem warp_stride32_pipeline_exact (blockSize K : Nat)
    (hbs : blockSize = 1 ∨ blockSize = 4 ∨ blockSize = 16)
    (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    let v0 : Fin 32 → Int :=
      fun l => listDotI32 (fun k => x k * w k) (strideLaneSet blockSize K l)
    warpSumAllLanesNoOverflow v0 ∧
    warpSumActiveConeNoOverflow v0 ∧
    warpSumI32 v0 = dotInt x w := by
  dsimp only
  have hpart := strideLaneSet_partition blockSize K
  have hlane_eq : (fun l => listDotI32 (fun k => x k * w k) (strideLaneSet blockSize K l)) =
      (fun l => listSumInt (fun k => x k * w k) (strideLaneSet blockSize K l)) := by
    funext l
    exact listDotI32_exact hK x w hx hw _ (hpart.1 l)
  rw [hlane_eq]
  have hwb := warp_butterfly_i32_exact hK x w hx hw (strideLaneSet blockSize K)
    hpart.1 hpart.2.1 hpart.2.2
  have hall := warp_butterfly_all_lanes_no_overflow
    (fun l => listSumInt (fun k => x k * w k) (strideLaneSet blockSize K l)) (by
      intro l
      dsimp only
      have hbnd := listSumInt_abs_le (B := 16384) (l := strideLaneSet blockSize K l)
        (fun k _ => inI8_mul_bounds (hx k) (hw k))
      have hlen := strideLaneSet_length_le_maxCount blockSize K hbs hK l
      omega)
  exact ⟨hall, hwb.1, hwb.2⟩

/-! ### 3.4 Arbitrary Binary-Tree Reduction (`cublasLt` `CUBLAS_COMPUTE_32I` MMA Tiles) -/

/-- Arbitrary binary reduction tree modeling `cublasLt` MMA K-tile and split-K reductions. -/
inductive RedTree (α : Type) where
  | empty : RedTree α
  | leaf (a : α) : RedTree α
  | node (l r : RedTree α) : RedTree α

/-- Ordered list of leaf indices in a reduction tree. -/
def RedTree.leaves {α : Type} : RedTree α → List α
  | .empty => []
  | .leaf a => [a]
  | .node l r => l.leaves ++ r.leaves

/-- Evaluate a reduction tree in two's-complement `Int32`, wrapping EVERY leaf and internal node. -/
def RedTree.evalI32 {α : Type} (f : α → Int) : RedTree α → Int
  | .empty => 0
  | .leaf a => wrapI32 (f a)
  | .node l r => wrapI32 (l.evalI32 f + r.evalI32 f)

/-- Predicate asserting EVERY subtree of `t` stays strictly inside `inI32` (zero internal wrap). -/
def RedTree.allSubtreesInI32 {α : Type} (f : α → Int) : RedTree α → Prop
  | .empty => True
  | .leaf a => inI32 (f a)
  | .node l r =>
      l.allSubtreesInI32 f ∧
      r.allSubtreesInI32 f ∧
      inI32 (listSumInt f l.leaves + listSumInt f r.leaves)

/-- Any binary reduction tree with duplicate-free leaves over `Fin K` (`K ≤ 131071`) has zero
    `Int32` overflow at EVERY internal node and equals exact `listSumInt`. -/
theorem redTree_i32_no_overflow {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k)) :
    ∀ (t : RedTree (Fin K)), t.leaves.Nodup →
      t.allSubtreesInI32 (fun k => x k * w k) ∧
      t.evalI32 (fun k => x k * w k) = listSumInt (fun k => x k * w k) t.leaves
  | .empty, _ => ⟨trivial, rfl⟩
  | .leaf a, _ => by
    have hin : inI32 (x a * w a) := by
      have hb := inI8_mul_bounds (hx a) (hw a)
      unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
      omega
    refine ⟨hin, ?_⟩
    simp only [RedTree.evalI32, RedTree.leaves, listSumInt, Int.add_zero]
    exact wrapI32_eq_self hin
  | .node l r, hnd => by
    simp only [RedTree.leaves] at hnd
    have ⟨hndl, hndr⟩ := nodup_append_sub hnd
    have ihl := redTree_i32_no_overflow hK x w hx hw l hndl
    have ihr := redTree_i32_no_overflow hK x w hx hw r hndr
    have hsum_i32 : inI32 (listSumInt (fun k => x k * w k) l.leaves +
        listSumInt (fun k => x k * w k) r.leaves) := by
      rw [← listSumInt_append]
      exact partial_sum_i32_no_overflow_any_subset hK x w hx hw (l.leaves ++ r.leaves) hnd
    refine ⟨⟨ihl.1, ihr.1, hsum_i32⟩, ?_⟩
    simp only [RedTree.evalI32, RedTree.leaves, listSumInt_append, ihl.2, ihr.2]
    exact wrapI32_eq_self hsum_i32

/-- **Theorem 3c (`cublasLt` Arbitrary Reduction-Tree Exactness)**:
    For ANY binary reduction tree `t` whose leaves form a permutation of `Fin K` (`K ≤ 131071`),
    every intermediate node stays in `inI32` and `t.evalI32 = dotInt x w`. -/
theorem redTree_i32_exact {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k))
    (t : RedTree (Fin K)) (hnd : t.leaves.Nodup) (hcover : ∀ k : Fin K, k ∈ t.leaves) :
    t.allSubtreesInI32 (fun k => x k * w k) ∧
    t.evalI32 (fun k => x k * w k) = dotInt x w := by
  have hno := redTree_i32_no_overflow hK x w hx hw t hnd
  refine ⟨hno.1, ?_⟩
  rw [hno.2, dotInt_eq_listSumInt_finRange]
  exact listSumInt_eq_of_nodup_equiv (fun k => x k * w k) hnd (finRange_nodup K)
    (fun k => ⟨fun _ => List.mem_finRange k, fun _ => hcover k⟩)

/-! ## Section 4: `cublasLt` Zero-Padding Invariance -/

/-- Zero-padding a vector from length `K` to `K_pad` (`split_*_padded_kernel`, `pad_int8_2d_kernel`). -/
def zeroPadVec {K K_pad : Nat} (v : Fin K → Int) : Fin K_pad → Int :=
  fun k => if hk : k.val < K then v ⟨k.val, hk⟩ else 0

/-- 16-byte K-padding formula `((K + 15) / 16) * 16` (`_int_gemm.py:333`). -/
def cublasLtKPad (K : Nat) : Nat := ((K + 15) / 16) * 16

/-- 4-row N-chunk padding formula `((nc + 3) / 4) * 4` (`_int_gemm.py:338`). -/
def cublasLtNPad (nc : Nat) : Nat := ((nc + 3) / 4) * 4

theorem cublasLt_kpad_align16 (K : Nat) :
    K ≤ cublasLtKPad K ∧ cublasLtKPad K % 16 = 0 := by
  unfold cublasLtKPad
  omega

theorem cublasLt_npad_align4 (nc : Nat) :
    nc ≤ cublasLtNPad nc ∧ cublasLtNPad nc % 4 = 0 := by
  unfold cublasLtNPad
  omega

/-- Filtering out zero-valued entries preserves `listSumInt`. -/
theorem listSumInt_filter_nonzero {α : Type} (f : α → Int) (p : α → Bool) (l : List α)
    (hzero : ∀ a ∈ l, p a = false → f a = 0) :
    listSumInt f l = listSumInt f (l.filter p) := by
  induction l with
  | nil => rfl
  | cons a t ih =>
    have iht := ih (fun x hx hpx => hzero x (List.mem_cons_of_mem a hx) hpx)
    cases hpa : p a with
    | true =>
      simp only [List.filter_cons, hpa, ↓reduceIte, listSumInt, iht]
    | false =>
      have hfa : f a = 0 := hzero a List.mem_cons_self hpa
      simp only [List.filter_cons, hpa, Bool.false_eq_true, ↓reduceIte, listSumInt, hfa, Int.zero_add]
      exact iht

/-- Length of a `Nodup` list of `Fin K_pad` whose elements all satisfy `k.val < K` is at most `K`. -/
theorem nodup_length_le_of_lt {K K_pad : Nat} (S : List (Fin K_pad))
    (hnd : S.Nodup) (hlt : ∀ k ∈ S, k.val < K) :
    S.length ≤ K := by
  let mapped : List (Fin K) := S.attach.map (fun ⟨k, hk⟩ => ⟨k.val, hlt k hk⟩)
  have hlen : mapped.length = S.length := by
    simp [mapped]
  rw [← hlen]
  apply nodup_length_le_fin
  -- Prove mapped is Nodup by injectivity of Val on S
  have hmap_nd : ∀ (l : List (Fin K_pad)) (h1 : l.Nodup) (h2 : ∀ k ∈ l, k.val < K),
      (l.attach.map (fun ⟨k, hk⟩ => (⟨k.val, h2 k hk⟩ : Fin K))).Nodup := by
    intro l
    induction l with
    | nil => intro _ _; exact List.nodup_nil
    | cons a t ih =>
      intro h1 h2
      rw [List.nodup_cons] at h1
      simp only [List.attach_cons, List.map_cons, List.map_map, List.nodup_cons]
      refine ⟨?_, ?_⟩
      · intro hmem
        rw [List.mem_map] at hmem
        rcases hmem with ⟨⟨b, hb⟩, _, heq⟩
        simp only [Function.comp_apply] at heq
        have hval : b.val = a.val := congrArg (fun x : Fin K => x.val) heq
        have hba : b = a := Fin.ext hval
        exact h1.1 (hba ▸ hb)
      · exact ih h1.2 (fun k hk => h2 k (List.mem_cons_of_mem a hk))
  exact hmap_nd S hnd hlt

/-- **Theorem 4a (`cublasLt` Zero-Pad Partial-Sum `Int32` No-Overflow, Even When `K_pad > 131071`)**:
    When `K ≤ 131071` and padded lanes `k ≥ K` are zero, ANY duplicate-free subset `S : List (Fin K_pad)`
    still has `inI32 (∑_{k ∈ S} x_pad k * w_pad k)` — even when `K = 131071` is padded to `K_pad = 131072`! -/
theorem cublasLt_zero_pad_subset_no_overflow {K K_pad : Nat}
    (hK : K ≤ MAX_I32_DOT_K)
    (x_pad w_pad : Fin K_pad → Int)
    (hx : ∀ k : Fin K_pad, k.val < K → inI8 (x_pad k))
    (hw : ∀ k : Fin K_pad, k.val < K → inI8 (w_pad k))
    (hpad : ∀ k : Fin K_pad, K ≤ k.val → x_pad k = 0 ∧ w_pad k = 0)
    (S : List (Fin K_pad)) (hnd : S.Nodup) :
    inI32 (listSumInt (fun k => x_pad k * w_pad k) S) := by
  let S_act := S.filter (fun k : Fin K_pad => decide (k.val < K))
  have hsum_eq : listSumInt (fun k => x_pad k * w_pad k) S =
      listSumInt (fun k => x_pad k * w_pad k) S_act := by
    apply listSumInt_filter_nonzero
    intro k _ hfalse
    have hge : K ≤ k.val := by
      simp only [decide_eq_false_iff_not, Nat.not_lt] at hfalse
      exact hfalse
    have hz := hpad k hge
    rw [hz.1, hz.2]
    rfl
  rw [hsum_eq]
  have hact_nd : S_act.Nodup := hnd.filter _
  have hact_lt : ∀ k ∈ S_act, k.val < K := by
    intro k hk
    have h := (List.mem_filter.mp hk).2
    exact of_decide_eq_true h
  have hlen : S_act.length ≤ K := nodup_length_le_of_lt S_act hact_nd hact_lt
  have hbnd := listSumInt_abs_le (B := 16384) (l := S_act) (fun k hk =>
    inI8_mul_bounds (hx k (hact_lt k hk)) (hw k (hact_lt k hk)))
  unfold MAX_I32_DOT_K at hK
  unfold inI32 LIMB_I32_MIN LIMB_I32_MAX
  omega

/-- Helper: arbitrary reduction tree on zero-padded `Fin K_pad` has zero `Int32` wrap at every node. -/
theorem cublasLt_zero_pad_redTree_no_overflow {K K_pad : Nat}
    (hK : K ≤ MAX_I32_DOT_K)
    (x_pad w_pad : Fin K_pad → Int)
    (hx : ∀ k : Fin K_pad, k.val < K → inI8 (x_pad k))
    (hw : ∀ k : Fin K_pad, k.val < K → inI8 (w_pad k))
    (hpad : ∀ k : Fin K_pad, K ≤ k.val → x_pad k = 0 ∧ w_pad k = 0) :
    ∀ (t : RedTree (Fin K_pad)), t.leaves.Nodup →
      t.allSubtreesInI32 (fun k => x_pad k * w_pad k) ∧
      t.evalI32 (fun k => x_pad k * w_pad k) = listSumInt (fun k => x_pad k * w_pad k) t.leaves
  | .empty, _ => ⟨trivial, rfl⟩
  | .leaf a, _ => by
    have hin : inI32 (x_pad a * w_pad a) := by
      by_cases ha : a.val < K
      · have hb := inI8_mul_bounds (hx a ha) (hw a ha)
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; omega
      · have hz := hpad a (Nat.le_of_not_lt ha)
        rw [hz.1, hz.2]
        unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; decide
    refine ⟨hin, ?_⟩
    simp only [RedTree.evalI32, RedTree.leaves, listSumInt, Int.add_zero]
    exact wrapI32_eq_self hin
  | .node l r, hnd => by
    simp only [RedTree.leaves] at hnd
    have ⟨hndl, hndr⟩ := nodup_append_sub hnd
    have ihl := cublasLt_zero_pad_redTree_no_overflow hK x_pad w_pad hx hw hpad l hndl
    have ihr := cublasLt_zero_pad_redTree_no_overflow hK x_pad w_pad hx hw hpad r hndr
    have hsum_i32 : inI32 (listSumInt (fun k => x_pad k * w_pad k) l.leaves +
        listSumInt (fun k => x_pad k * w_pad k) r.leaves) := by
      rw [← listSumInt_append]
      exact cublasLt_zero_pad_subset_no_overflow hK x_pad w_pad hx hw hpad (l.leaves ++ r.leaves) hnd
    refine ⟨⟨ihl.1, ihr.1, hsum_i32⟩, ?_⟩
    simp only [RedTree.evalI32, RedTree.leaves, listSumInt_append, ihl.2, ihr.2]
    exact wrapI32_eq_self hsum_i32

/-- **Theorem 4b (`cublasLt` Zero-Padding Invariance & `Int32` Exactness)**:
    Padding `K` to any `K_pad ≥ K` with zeros leaves every limb dot product identically equal
    to the unpadded dot product, preserves `inI32` on EVERY subset, AND guarantees every
    `cublasLt` binary reduction tree over `Fin K_pad` produces exact `dotInt x w` with zero wrap
    whenever unpadded `K ≤ 131071` (even if `K_pad > 131071`). -/
theorem cublasLt_zero_pad_exact (K K_pad : Nat) (hKle : K ≤ K_pad) (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (hx : ∀ k, inI8 (x k)) (hw : ∀ k, inI8 (w k))
    (x_pad w_pad : Fin K_pad → Int)
    (hagree : ∀ (k : Fin K_pad) (hk : k.val < K), x_pad k = x ⟨k.val, hk⟩ ∧ w_pad k = w ⟨k.val, hk⟩)
    (hpad : ∀ k : Fin K_pad, K ≤ k.val → x_pad k = 0 ∧ w_pad k = 0) :
    dotInt x_pad w_pad = dotInt x w ∧
    (∀ S : List (Fin K_pad), S.Nodup → inI32 (listSumInt (fun k => x_pad k * w_pad k) S)) ∧
    (∀ (t : RedTree (Fin K_pad)), t.leaves.Nodup → (∀ k : Fin K_pad, k ∈ t.leaves) →
      t.allSubtreesInI32 (fun k => x_pad k * w_pad k) ∧
      t.evalI32 (fun k => x_pad k * w_pad k) = dotInt x w) := by
  have hx_pad : ∀ k : Fin K_pad, k.val < K → inI8 (x_pad k) := fun k hk => by
    rw [(hagree k hk).1]; exact hx ⟨k.val, hk⟩
  have hw_pad : ∀ k : Fin K_pad, k.val < K → inI8 (w_pad k) := fun k hk => by
    rw [(hagree k hk).2]; exact hw ⟨k.val, hk⟩
  have hdot_eq : dotInt x_pad w_pad = dotInt x w := by
    unfold dotInt
    have hsplit : K_pad = K + (K_pad - K) := by omega
    have hdot_pad :
        sumInt (fun k => if hk : k < K_pad then x_pad ⟨k, hk⟩ * w_pad ⟨k, hk⟩ else 0) K_pad =
        sumInt (fun k => if hk : k < K_pad then x_pad ⟨k, hk⟩ * w_pad ⟨k, hk⟩ else 0) K +
        sumInt (fun i => if hk : K + i < K_pad then x_pad ⟨K + i, hk⟩ * w_pad ⟨K + i, hk⟩ else 0) (K_pad - K) := by
      have h := sumInt_split (fun k => if hk : k < K_pad then x_pad ⟨k, hk⟩ * w_pad ⟨k, hk⟩ else 0) K (K_pad - K)
      rwa [← hsplit] at h
    have hhead' :
        sumInt (fun k => if hk : k < K_pad then x_pad ⟨k, hk⟩ * w_pad ⟨k, hk⟩ else 0) K =
        sumInt (fun k => if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) K := by
      apply sumInt_congr
      intro k hk
      have hk_pad : k < K_pad := Nat.lt_of_lt_of_le hk hKle
      simp only [hk, hk_pad, ↓reduceDIte]
      have ha := hagree ⟨k, hk_pad⟩ hk
      rw [ha.1, ha.2]
    have htail' :
        sumInt (fun i => if hk : K + i < K_pad then x_pad ⟨K + i, hk⟩ * w_pad ⟨K + i, hk⟩ else 0) (K_pad - K) = 0 := by
      have hcongr :
          sumInt (fun i => if hk : K + i < K_pad then x_pad ⟨K + i, hk⟩ * w_pad ⟨K + i, hk⟩ else 0) (K_pad - K) =
          sumInt (fun _ => (0 : Int)) (K_pad - K) := by
        apply sumInt_congr
        intro i hi
        have hk_pad : K + i < K_pad := by omega
        simp only [hk_pad, ↓reduceDIte]
        have hz := hpad ⟨K + i, hk_pad⟩ (by dsimp only; omega)
        rw [hz.1, hz.2]; rfl
      rw [hcongr, sumInt_const]; simp
    rw [hdot_pad, hhead', htail', Int.add_zero]
  refine ⟨hdot_eq, ?_, ?_⟩
  · intro S hnd
    exact cublasLt_zero_pad_subset_no_overflow hK x_pad w_pad hx_pad hw_pad hpad S hnd
  · intro t hnd hcover
    have hno := cublasLt_zero_pad_redTree_no_overflow hK x_pad w_pad hx_pad hw_pad hpad t hnd
    refine ⟨hno.1, ?_⟩
    rw [hno.2, ← hdot_eq, dotInt_eq_listSumInt_finRange]
    exact listSumInt_eq_of_nodup_equiv (fun k => x_pad k * w_pad k) hnd (finRange_nodup K_pad)
      (fun k => ⟨fun _ => List.mem_finRange k, fun _ => hcover k⟩)

/-- 2D weight-row & column padding model (`pad_int8_2d_kernel`, `int_gemm_cuda.cu:133-149`). -/
def pad2D {R C R_pad C_pad : Nat} (src : Fin R → Fin C → Int) : Fin R_pad → Fin C_pad → Int :=
  fun r c => if h : r.val < R ∧ c.val < C then src ⟨r.val, h.1⟩ ⟨c.val, h.2⟩ else 0

/-- Valid output rows `r < R` in `pad_int8_2d_kernel` match `src r` on `< C` and are `0` on `≥ C`. -/
theorem cublasLt_row_pad_exact {R C R_pad C_pad : Nat} (src : Fin R → Fin C → Int)
    (r : Fin R_pad) (hr : r.val < R) :
    (∀ (c : Fin C_pad) (hc : c.val < C), pad2D src r c = src ⟨r.val, hr⟩ ⟨c.val, hc⟩) ∧
    (∀ c : Fin C_pad, C ≤ c.val → pad2D src r c = 0) := by
  constructor
  · intro c hc
    simp [pad2D, hr, hc]
  · intro c hc
    have hnot : ¬ (r.val < R ∧ c.val < C) := by omega
    simp [pad2D, hnot]

/-! ## Section 5: Full 2×2 & 4×2 `Int64` Matmul Equivalence (Every Intermediate `Int64` Step) -/

/-- Exact C++/CUDA `int64_t` 2×2 recombination (`int_gemm_cuda.cu:239-242, 384-387, 580-588, 621-624`):
    `val = (int64)a00 + ((int64)a01 + (int64)a10) * 256 + (int64)a11 * 65536 + bias`,
    with explicit `wrapI64` at EVERY intermediate operation. -/
def recombine2x2I64 (a00 a01 a10 a11 bias : Int) : Int :=
  let s1   := wrapI64 (wrapI64 a01 + wrapI64 a10)
  let t1   := wrapI64 (s1 * 256)
  let acc1 := wrapI64 (wrapI64 a00 + t1)
  let t2   := wrapI64 (wrapI64 a11 * 65536)
  let acc2 := wrapI64 (acc1 + t2)
  wrapI64 (acc2 + wrapI64 bias)

/-- No-overflow predicate certifying `inI64` at EVERY single input and intermediate step
    of `recombine2x2I64`. -/
def recombine2x2I64NoOverflow (a00 a01 a10 a11 bias : Int) : Prop :=
  inI64 a00 ∧ inI64 a01 ∧ inI64 a10 ∧ inI64 a11 ∧ inI64 bias ∧
  inI64 (a01 + a10) ∧
  inI64 ((a01 + a10) * 256) ∧
  inI64 (a00 + (a01 + a10) * 256) ∧
  inI64 (a11 * 65536) ∧
  inI64 (a00 + (a01 + a10) * 256 + a11 * 65536) ∧
  inI64 (a00 + (a01 + a10) * 256 + a11 * 65536 + bias)

theorem recombine2x2I64_eq_of_noOverflow {a00 a01 a10 a11 bias : Int}
    (h : recombine2x2I64NoOverflow a00 a01 a10 a11 bias) :
    recombine2x2I64 a00 a01 a10 a11 bias =
      a00 + (a01 + a10) * 256 + a11 * 65536 + bias := by
  rcases h with ⟨h00, h01, h10, h11, hbias, hs1, ht1, hacc1, ht2, hacc2, hres⟩
  unfold recombine2x2I64
  dsimp only
  rw [wrapI64_eq_self h01, wrapI64_eq_self h10, wrapI64_eq_self hs1,
      wrapI64_eq_self ht1, wrapI64_eq_self h00, wrapI64_eq_self hacc1,
      wrapI64_eq_self h11, wrapI64_eq_self ht2, wrapI64_eq_self hacc2,
      wrapI64_eq_self hbias, wrapI64_eq_self hres]

/-- Exact C++/CUDA `int64_t` 4×2 recombination (`recombine_4x2_kernel`, `dp4a_gemv_4x2_vec16_kernel`,
    `dp4a_smallm_4x2_vec16_kernel`, `int_gemm_cuda.cu:311-316, 474-479, 658-664`),
    with explicit `wrapI64` at EVERY intermediate operation. -/
def recombine4x2I64 (a00 a01 a10 a11 a20 a21 a30 a31 bias : Int) : Int :=
  let s1   := wrapI64 (wrapI64 a01 + wrapI64 a10)
  let t1   := wrapI64 (s1 * 256)
  let acc1 := wrapI64 (wrapI64 a00 + t1)
  let s2   := wrapI64 (wrapI64 a11 + wrapI64 a20)
  let t2   := wrapI64 (s2 * 65536)
  let acc2 := wrapI64 (acc1 + t2)
  let s3   := wrapI64 (wrapI64 a21 + wrapI64 a30)
  let t3   := wrapI64 (s3 * 16777216)
  let acc3 := wrapI64 (acc2 + t3)
  let t4   := wrapI64 (wrapI64 a31 * 4294967296)
  let acc4 := wrapI64 (acc3 + t4)
  wrapI64 (acc4 + wrapI64 bias)

/-- No-overflow predicate certifying `inI64` at EVERY single input and intermediate step
    of `recombine4x2I64`. -/
def recombine4x2I64NoOverflow (a00 a01 a10 a11 a20 a21 a30 a31 bias : Int) : Prop :=
  inI64 a00 ∧ inI64 a01 ∧ inI64 a10 ∧ inI64 a11 ∧
  inI64 a20 ∧ inI64 a21 ∧ inI64 a30 ∧ inI64 a31 ∧ inI64 bias ∧
  inI64 (a01 + a10) ∧
  inI64 ((a01 + a10) * 256) ∧
  inI64 (a00 + (a01 + a10) * 256) ∧
  inI64 (a11 + a20) ∧
  inI64 ((a11 + a20) * 65536) ∧
  inI64 (a00 + (a01 + a10) * 256 + (a11 + a20) * 65536) ∧
  inI64 (a21 + a30) ∧
  inI64 ((a21 + a30) * 16777216) ∧
  inI64 (a00 + (a01 + a10) * 256 + (a11 + a20) * 65536 + (a21 + a30) * 16777216) ∧
  inI64 (a31 * 4294967296) ∧
  inI64 (a00 + (a01 + a10) * 256 + (a11 + a20) * 65536 + (a21 + a30) * 16777216 + a31 * 4294967296) ∧
  inI64 (a00 + (a01 + a10) * 256 + (a11 + a20) * 65536 + (a21 + a30) * 16777216 + a31 * 4294967296 + bias)

theorem recombine4x2I64_eq_of_noOverflow {a00 a01 a10 a11 a20 a21 a30 a31 bias : Int}
    (h : recombine4x2I64NoOverflow a00 a01 a10 a11 a20 a21 a30 a31 bias) :
    recombine4x2I64 a00 a01 a10 a11 a20 a21 a30 a31 bias =
      a00 + (a01 + a10) * 256 + (a11 + a20) * 65536 + (a21 + a30) * 16777216 +
      a31 * 4294967296 + bias := by
  rcases h with ⟨h00, h01, h10, h11, h20, h21, h30, h31, hbias,
    hs1, ht1, hacc1, hs2, ht2, hacc2, hs3, ht3, hacc3, ht4, hacc4, hres⟩
  unfold recombine4x2I64
  dsimp only
  rw [wrapI64_eq_self h01, wrapI64_eq_self h10, wrapI64_eq_self hs1,
      wrapI64_eq_self ht1, wrapI64_eq_self h00, wrapI64_eq_self hacc1,
      wrapI64_eq_self h11, wrapI64_eq_self h20, wrapI64_eq_self hs2,
      wrapI64_eq_self ht2, wrapI64_eq_self hacc2,
      wrapI64_eq_self h21, wrapI64_eq_self h30, wrapI64_eq_self hs3,
      wrapI64_eq_self ht3, wrapI64_eq_self hacc3,
      wrapI64_eq_self h31, wrapI64_eq_self ht4, wrapI64_eq_self hacc4,
      wrapI64_eq_self hbias, wrapI64_eq_self hres]

/-- Exact C++/CUDA `int64_t` 4×2 recombination in `dp4a_generic_kernel<4>`
    (`int_gemm_cuda.cu:580-588`), which splits `val_lo` and `val_hi` before adding. -/
def recombine4x2GenericI64 (a00 a01 a10 a11 a20 a21 a30 a31 bias : Int) : Int :=
  let s1    := wrapI64 (wrapI64 a01 + wrapI64 a10)
  let t1    := wrapI64 (s1 * 256)
  let acc1  := wrapI64 (wrapI64 a00 + t1)
  let t11   := wrapI64 (wrapI64 a11 * 65536)
  let valLo := wrapI64 (acc1 + t11)
  let t20   := wrapI64 (wrapI64 a20 * 65536)
  let s3    := wrapI64 (wrapI64 a21 + wrapI64 a30)
  let t3    := wrapI64 (s3 * 16777216)
  let hi1   := wrapI64 (t20 + t3)
  let t4    := wrapI64 (wrapI64 a31 * 4294967296)
  let valHi := wrapI64 (hi1 + t4)
  let val   := wrapI64 (valLo + valHi)
  wrapI64 (val + wrapI64 bias)

/-- No-overflow predicate certifying `inI64` at EVERY intermediate step of `recombine4x2GenericI64`. -/
def recombine4x2GenericI64NoOverflow (a00 a01 a10 a11 a20 a21 a30 a31 bias : Int) : Prop :=
  inI64 a00 ∧ inI64 a01 ∧ inI64 a10 ∧ inI64 a11 ∧
  inI64 a20 ∧ inI64 a21 ∧ inI64 a30 ∧ inI64 a31 ∧ inI64 bias ∧
  inI64 (a01 + a10) ∧
  inI64 ((a01 + a10) * 256) ∧
  inI64 (a00 + (a01 + a10) * 256) ∧
  inI64 (a11 * 65536) ∧
  inI64 (a00 + (a01 + a10) * 256 + a11 * 65536) ∧
  inI64 (a20 * 65536) ∧
  inI64 (a21 + a30) ∧
  inI64 ((a21 + a30) * 16777216) ∧
  inI64 (a20 * 65536 + (a21 + a30) * 16777216) ∧
  inI64 (a31 * 4294967296) ∧
  inI64 (a20 * 65536 + (a21 + a30) * 16777216 + a31 * 4294967296) ∧
  inI64 ((a00 + (a01 + a10) * 256 + a11 * 65536) +
         (a20 * 65536 + (a21 + a30) * 16777216 + a31 * 4294967296)) ∧
  inI64 (((a00 + (a01 + a10) * 256 + a11 * 65536) +
          (a20 * 65536 + (a21 + a30) * 16777216 + a31 * 4294967296)) + bias)

theorem recombine4x2GenericI64_eq_of_noOverflow {a00 a01 a10 a11 a20 a21 a30 a31 bias : Int}
    (h : recombine4x2GenericI64NoOverflow a00 a01 a10 a11 a20 a21 a30 a31 bias) :
    recombine4x2GenericI64 a00 a01 a10 a11 a20 a21 a30 a31 bias =
      a00 + (a01 + a10) * 256 + (a11 + a20) * 65536 + (a21 + a30) * 16777216 +
      a31 * 4294967296 + bias := by
  rcases h with ⟨h00, h01, h10, h11, h20, h21, h30, h31, hbias,
    hs1, ht1, hacc1, ht11, hvalLo, ht20, hs3, ht3, hhi1, ht4, hvalHi, hval, hres⟩
  unfold recombine4x2GenericI64
  dsimp only
  rw [wrapI64_eq_self h01, wrapI64_eq_self h10, wrapI64_eq_self hs1,
      wrapI64_eq_self ht1, wrapI64_eq_self h00, wrapI64_eq_self hacc1,
      wrapI64_eq_self h11, wrapI64_eq_self ht11, wrapI64_eq_self hvalLo,
      wrapI64_eq_self h20, wrapI64_eq_self ht20,
      wrapI64_eq_self h21, wrapI64_eq_self h30, wrapI64_eq_self hs3,
      wrapI64_eq_self ht3, wrapI64_eq_self hhi1,
      wrapI64_eq_self h31, wrapI64_eq_self ht4, wrapI64_eq_self hvalHi,
      wrapI64_eq_self hval, wrapI64_eq_self hbias, wrapI64_eq_self hres]
  omega

/-- Bilinear algebraic identity for 2×2 limb dot products over `ℤ`. -/
theorem dot_2x2_algebraic {K : Nat} (x w x0 x1 w0 w1 : Fin K → Int)
    (hx : ∀ k, x0 k + 256 * x1 k = x k)
    (hw : ∀ k, w0 k + 256 * w1 k = w k) :
    dotInt x0 w0 + (dotInt x0 w1 + dotInt x1 w0) * 256 + dotInt x1 w1 * 65536 = dotInt x w := by
  unfold dotInt
  have hterm : ∀ k, k < K →
      (if hk : k < K then x0 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0) +
      ((if hk : k < K then x0 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) +
       (if hk : k < K then x1 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0)) * 256 +
      (if hk : k < K then x1 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) * 65536 =
      (if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) := by
    intro k hk
    simp only [hk, ↓reduceDIte]
    rw [← hx ⟨k, hk⟩, ← hw ⟨k, hk⟩]
    let a0 := x0 ⟨k, hk⟩; let a1 := x1 ⟨k, hk⟩
    let b0 := w0 ⟨k, hk⟩; let b1 := w1 ⟨k, hk⟩
    change a0 * b0 + (a0 * b1 + a1 * b0) * 256 + a1 * b1 * 65536 =
      (a0 + 256 * a1) * (b0 + 256 * b1)
    simp only [Int.mul_add, Int.add_mul]
    have h1 : a0 * (256 * b1) = a0 * b1 * 256 := by
      rw [Int.mul_comm 256 b1, ← Int.mul_assoc]
    have h2 : 256 * a1 * b0 = a1 * b0 * 256 := by
      rw [Int.mul_comm 256 a1, Int.mul_assoc, Int.mul_comm 256 b0, ← Int.mul_assoc]
    have h3 : 256 * a1 * (256 * b1) = a1 * b1 * 65536 := by
      have ha : 256 * a1 * (256 * b1) = (256 * 256) * (a1 * b1) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a1 256, Int.mul_comm a1 256,
            Int.mul_assoc 256 a1, ← Int.mul_assoc]
      rw [ha, Int.mul_comm]
      rfl
    rw [h1, h2, h3]
    omega
  have hmulR : ∀ (c : Int) (f : Nat → Int) (n : Nat),
      sumInt f n * c = sumInt (fun i => f i * c) n := by
    intro c f n
    rw [Int.mul_comm, ← sumInt_mul_left]
    apply sumInt_congr
    intro i _
    exact Int.mul_comm c (f i)
  rw [← sumInt_add, hmulR 256, hmulR 65536, ← sumInt_add, ← sumInt_add]
  exact sumInt_congr hterm

/-- Bilinear algebraic identity for 4×2 limb dot products over `ℤ`. -/
theorem dot_4x2_algebraic {K : Nat} (x w x0 x1 x2 x3 w0 w1 : Fin K → Int)
    (hx : ∀ k, x0 k + 256 * x1 k + 65536 * x2 k + 16777216 * x3 k = x k)
    (hw : ∀ k, w0 k + 256 * w1 k = w k) :
    dotInt x0 w0 +
    (dotInt x0 w1 + dotInt x1 w0) * 256 +
    (dotInt x1 w1 + dotInt x2 w0) * 65536 +
    (dotInt x2 w1 + dotInt x3 w0) * 16777216 +
    dotInt x3 w1 * 4294967296 = dotInt x w := by
  unfold dotInt
  have hmulR : ∀ (c : Int) (f : Nat → Int) (n : Nat),
      sumInt f n * c = sumInt (fun i => f i * c) n := by
    intro c f n
    rw [Int.mul_comm, ← sumInt_mul_left]
    apply sumInt_congr
    intro i _
    exact Int.mul_comm c (f i)
  have hterm : ∀ k, k < K →
      (if hk : k < K then x0 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0) +
      ((if hk : k < K then x0 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) +
       (if hk : k < K then x1 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0)) * 256 +
      ((if hk : k < K then x1 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) +
       (if hk : k < K then x2 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0)) * 65536 +
      ((if hk : k < K then x2 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) +
       (if hk : k < K then x3 ⟨k, hk⟩ * w0 ⟨k, hk⟩ else 0)) * 16777216 +
      (if hk : k < K then x3 ⟨k, hk⟩ * w1 ⟨k, hk⟩ else 0) * 4294967296 =
      (if hk : k < K then x ⟨k, hk⟩ * w ⟨k, hk⟩ else 0) := by
    intro k hk
    simp only [hk, ↓reduceDIte]
    rw [← hx ⟨k, hk⟩, ← hw ⟨k, hk⟩]
    let a0 := x0 ⟨k, hk⟩; let a1 := x1 ⟨k, hk⟩; let a2 := x2 ⟨k, hk⟩; let a3 := x3 ⟨k, hk⟩
    let b0 := w0 ⟨k, hk⟩; let b1 := w1 ⟨k, hk⟩
    change a0 * b0 + (a0 * b1 + a1 * b0) * 256 + (a1 * b1 + a2 * b0) * 65536 +
      (a2 * b1 + a3 * b0) * 16777216 + a3 * b1 * 4294967296 =
      (a0 + 256 * a1 + 65536 * a2 + 16777216 * a3) * (b0 + 256 * b1)
    simp only [Int.mul_add, Int.add_mul]
    have e1 : a0 * (256 * b1) = a0 * b1 * 256 := by rw [Int.mul_comm 256 b1, ← Int.mul_assoc]
    have e2 : 256 * a1 * b0 = a1 * b0 * 256 := by rw [Int.mul_comm 256 a1, Int.mul_assoc, Int.mul_comm 256 b0, ← Int.mul_assoc]
    have e3 : 256 * a1 * (256 * b1) = a1 * b1 * 65536 := by
      have : 256 * a1 * (256 * b1) = (256 * 256) * (a1 * b1) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a1 256, Int.mul_comm a1 256, Int.mul_assoc 256 a1, ← Int.mul_assoc]
      rw [this, Int.mul_comm]; rfl
    have e4 : 65536 * a2 * b0 = a2 * b0 * 65536 := by rw [Int.mul_comm 65536 a2, Int.mul_assoc, Int.mul_comm 65536 b0, ← Int.mul_assoc]
    have e5 : 65536 * a2 * (256 * b1) = a2 * b1 * 16777216 := by
      have : 65536 * a2 * (256 * b1) = (65536 * 256) * (a2 * b1) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a2 256, Int.mul_comm a2 256, Int.mul_assoc 256 a2, ← Int.mul_assoc]
      rw [this, Int.mul_comm]; rfl
    have e6 : 16777216 * a3 * b0 = a3 * b0 * 16777216 := by rw [Int.mul_comm 16777216 a3, Int.mul_assoc, Int.mul_comm 16777216 b0, ← Int.mul_assoc]
    have e7 : 16777216 * a3 * (256 * b1) = a3 * b1 * 4294967296 := by
      have : 16777216 * a3 * (256 * b1) = (16777216 * 256) * (a3 * b1) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a3 256, Int.mul_comm a3 256, Int.mul_assoc 256 a3, ← Int.mul_assoc]
      rw [this, Int.mul_comm]; rfl
    rw [e1, e2, e3, e4, e5, e6, e7]
    omega
  rw [← sumInt_add, ← sumInt_add, ← sumInt_add]
  rw [hmulR 256, hmulR 65536, hmulR 16777216, hmulR 4294967296]
  rw [← sumInt_add, ← sumInt_add, ← sumInt_add, ← sumInt_add]
  exact sumInt_congr hterm

/-- **Theorem 5a (Full 2×2 `Int64` Matmul Equivalence, `K ≤ 131071`)**:
    For any `K ≤ 131071`, `x, w ∈ [-32768, 32639]`, and `|bias| ≤ 9 × 10^18`:
    1. All 4 limb `Int32` dot products stay strictly in `inI32` (zero `Int32` wrap).
    2. EVERY intermediate `Int64` operation in `recombine2x2I64` stays strictly in `inI64`.
    3. The complete Split → `Int8` → `Int32` GEMM → `Int64` Recombine (+ bias) pipeline
       equals exact `dotInt x w + bias` over `ℤ`. -/
theorem matmul_2x2_i64_exact {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (bias : Int)
    (hx : ∀ k, TWO_LIMB_MIN ≤ x k ∧ x k ≤ TWO_LIMB_MAX)
    (hw : ∀ k, TWO_LIMB_MIN ≤ w k ∧ w k ≤ TWO_LIMB_MAX)
    (hbias : -9000000000000000000 ≤ bias ∧ bias ≤ 9000000000000000000) :
    let x0 := fun k => wrapI8 (split2 (x k)).1
    let x1 := fun k => wrapI8 (split2 (x k)).2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    let a00 := dotInt x0 w0
    let a01 := dotInt x0 w1
    let a10 := dotInt x1 w0
    let a11 := dotInt x1 w1
    inI32 a00 ∧ inI32 a01 ∧ inI32 a10 ∧ inI32 a11 ∧
    recombine2x2I64NoOverflow (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11) bias ∧
    recombine2x2I64 (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11) bias =
      dotInt x w + bias := by
  dsimp only
  have hx0_i8 : ∀ k, inI8 (wrapI8 (split2 (x k)).1) := fun k => wrapI8_inI8 _
  have hx1_i8 : ∀ k, inI8 (wrapI8 (split2 (x k)).2) := fun k => wrapI8_inI8 _
  have hw0_i8 : ∀ k, inI8 (wrapI8 (split2 (w k)).1) := fun k => wrapI8_inI8 _
  have hw1_i8 : ∀ k, inI8 (wrapI8 (split2 (w k)).2) := fun k => wrapI8_inI8 _
  have h00_b := dotInt_i8_abs_le (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).1) hx0_i8 hw0_i8
  have h01_b := dotInt_i8_abs_le (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).2) hx0_i8 hw1_i8
  have h10_b := dotInt_i8_abs_le (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).1) hx1_i8 hw0_i8
  have h11_b := dotInt_i8_abs_le (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).2) hx1_i8 hw1_i8
  have h00_32 : inI32 (dotInt (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).1)) :=
    dotInt_i8_inI32 hK _ _ hx0_i8 hw0_i8
  have h01_32 : inI32 (dotInt (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).2)) :=
    dotInt_i8_inI32 hK _ _ hx0_i8 hw1_i8
  have h10_32 : inI32 (dotInt (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).1)) :=
    dotInt_i8_inI32 hK _ _ hx1_i8 hw0_i8
  have h11_32 : inI32 (dotInt (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).2)) :=
    dotInt_i8_inI32 hK _ _ hx1_i8 hw1_i8
  rw [wrapI32_eq_self h00_32, wrapI32_eq_self h01_32, wrapI32_eq_self h10_32, wrapI32_eq_self h11_32]
  have hno : recombine2x2I64NoOverflow
      (dotInt (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).1))
      (dotInt (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (w k)).2))
      (dotInt (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).1))
      (dotInt (fun k => wrapI8 (split2 (x k)).2) (fun k => wrapI8 (split2 (w k)).2))
      bias := by
    unfold MAX_I32_DOT_K at hK
    unfold recombine2x2I64NoOverflow inI64 LIMB_I64_MIN LIMB_I64_MAX
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  refine ⟨h00_32, h01_32, h10_32, h11_32, hno, ?_⟩
  rw [recombine2x2I64_eq_of_noOverflow hno]
  have halg := dot_2x2_algebraic x w
    (fun k => wrapI8 (split2 (x k)).1) (fun k => wrapI8 (split2 (x k)).2)
    (fun k => wrapI8 (split2 (w k)).1) (fun k => wrapI8 (split2 (w k)).2)
    (fun k => (split2_code_contract (x k) (hx k)).2.2.2.2)
    (fun k => (split2_code_contract (w k) (hw k)).2.2.2.2)
  rw [halg]

/-- Helper proving 4×2 `Int64` recombination no-overflow and exactness parameterized by
    `K ≤ 131071` and bias bound `|bias| ≤ B_bias` satisfying `K * 70368752582656 + B_bias ≤ INT64_MAX`. -/
private theorem matmul_4x2_i64_exact_general {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (bias B_bias : Int)
    (hx : ∀ k, FOUR_LIMB_MIN ≤ x k ∧ x k ≤ FOUR_LIMB_MAX)
    (hw : ∀ k, TWO_LIMB_MIN ≤ w k ∧ w k ≤ TWO_LIMB_MAX)
    (hbias : -B_bias ≤ bias ∧ bias ≤ B_bias)
    (hcap : (K : Int) * 70368752582656 + B_bias ≤ LIMB_I64_MAX) :
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    let a00 := dotInt x0 w0; let a01 := dotInt x0 w1
    let a10 := dotInt x1 w0; let a11 := dotInt x1 w1
    let a20 := dotInt x2 w0; let a21 := dotInt x2 w1
    let a30 := dotInt x3 w0; let a31 := dotInt x3 w1
    inI32 a00 ∧ inI32 a01 ∧ inI32 a10 ∧ inI32 a11 ∧
    inI32 a20 ∧ inI32 a21 ∧ inI32 a30 ∧ inI32 a31 ∧
    recombine4x2I64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2GenericI64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2I64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias ∧
    recombine4x2GenericI64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias := by
  dsimp only
  let x0 := fun k => wrapI8 (split4 (x k)).1
  let x1 := fun k => wrapI8 (split4 (x k)).2.1
  let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
  let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
  let w0 := fun k => wrapI8 (split2 (w k)).1
  let w1 := fun k => wrapI8 (split2 (w k)).2
  have hx0_i8 : ∀ k, inI8 (x0 k) := fun k => wrapI8_inI8 _
  have hx1_i8 : ∀ k, inI8 (x1 k) := fun k => wrapI8_inI8 _
  have hx2_i8 : ∀ k, inI8 (x2 k) := fun k => wrapI8_inI8 _
  have hx3_i8 : ∀ k, inI8 (x3 k) := fun k => wrapI8_inI8 _
  have hx3_sym : ∀ k, -127 ≤ x3 k ∧ x3 k ≤ 127 := fun k => by
    have hc := split4_exact_contract (x k) (hx k)
    dsimp only at hc
    change -127 ≤ wrapI8 (split4 (x k)).2.2.2 ∧ wrapI8 (split4 (x k)).2.2.2 ≤ 127
    rw [hc.2.2.2.2.2.2.2.2.1]
    exact hc.2.2.2.1
  have hw0_i8 : ∀ k, inI8 (w0 k) := fun k => wrapI8_inI8 _
  have hw1_i8 : ∀ k, inI8 (w1 k) := fun k => wrapI8_inI8 _
  have h00_b := dotInt_i8_abs_le x0 w0 hx0_i8 hw0_i8
  have h01_b := dotInt_i8_abs_le x0 w1 hx0_i8 hw1_i8
  have h10_b := dotInt_i8_abs_le x1 w0 hx1_i8 hw0_i8
  have h11_b := dotInt_i8_abs_le x1 w1 hx1_i8 hw1_i8
  have h20_b := dotInt_i8_abs_le x2 w0 hx2_i8 hw0_i8
  have h21_b := dotInt_i8_abs_le x2 w1 hx2_i8 hw1_i8
  -- Key tight bounds from b3 ∈ [-127, 127]: |a30|, |a31| ≤ K * 16256
  have h30_b := dotInt_sym127_i8_abs_le x3 w0 hx3_sym hw0_i8
  have h31_b := dotInt_sym127_i8_abs_le x3 w1 hx3_sym hw1_i8
  have h00_32 := dotInt_i8_inI32 hK x0 w0 hx0_i8 hw0_i8
  have h01_32 := dotInt_i8_inI32 hK x0 w1 hx0_i8 hw1_i8
  have h10_32 := dotInt_i8_inI32 hK x1 w0 hx1_i8 hw0_i8
  have h11_32 := dotInt_i8_inI32 hK x1 w1 hx1_i8 hw1_i8
  have h20_32 := dotInt_i8_inI32 hK x2 w0 hx2_i8 hw0_i8
  have h21_32 := dotInt_i8_inI32 hK x2 w1 hx2_i8 hw1_i8
  have h30_32 := dotInt_i8_inI32 hK x3 w0 hx3_i8 hw0_i8
  have h31_32 := dotInt_i8_inI32 hK x3 w1 hx3_i8 hw1_i8
  change inI32 (dotInt x0 w0) ∧ inI32 (dotInt x0 w1) ∧ inI32 (dotInt x1 w0) ∧ inI32 (dotInt x1 w1) ∧
    inI32 (dotInt x2 w0) ∧ inI32 (dotInt x2 w1) ∧ inI32 (dotInt x3 w0) ∧ inI32 (dotInt x3 w1) ∧
    recombine4x2I64NoOverflow
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1)) (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1)) (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) bias ∧
    recombine4x2GenericI64NoOverflow
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1)) (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1)) (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) bias ∧
    recombine4x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1)) (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1)) (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) bias =
        dotInt x w + bias ∧
    recombine4x2GenericI64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1)) (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1)) (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) bias =
        dotInt x w + bias
  rw [wrapI32_eq_self h00_32, wrapI32_eq_self h01_32, wrapI32_eq_self h10_32, wrapI32_eq_self h11_32,
      wrapI32_eq_self h20_32, wrapI32_eq_self h21_32, wrapI32_eq_self h30_32, wrapI32_eq_self h31_32]
  have hacc3_bnd :
      -((K : Int) * 549764218880) ≤
        dotInt x0 w0 + (dotInt x0 w1 + dotInt x1 w0) * 256 +
        (dotInt x1 w1 + dotInt x2 w0) * 65536 + (dotInt x2 w1 + dotInt x3 w0) * 16777216 ∧
      dotInt x0 w0 + (dotInt x0 w1 + dotInt x1 w0) * 256 +
        (dotInt x1 w1 + dotInt x2 w0) * 65536 + (dotInt x2 w1 + dotInt x3 w0) * 16777216 ≤
        (K : Int) * 549764218880 := by
    omega
  have ht4_bnd :
      -((K : Int) * 69818988363776) ≤ dotInt x3 w1 * 4294967296 ∧
      dotInt x3 w1 * 4294967296 ≤ (K : Int) * 69818988363776 := by
    omega
  have hacc4_bnd :
      -((K : Int) * 70368752582656) ≤
        dotInt x0 w0 + (dotInt x0 w1 + dotInt x1 w0) * 256 +
        (dotInt x1 w1 + dotInt x2 w0) * 65536 + (dotInt x2 w1 + dotInt x3 w0) * 16777216 +
        dotInt x3 w1 * 4294967296 ∧
      dotInt x0 w0 + (dotInt x0 w1 + dotInt x1 w0) * 256 +
        (dotInt x1 w1 + dotInt x2 w0) * 65536 + (dotInt x2 w1 + dotInt x3 w0) * 16777216 +
        dotInt x3 w1 * 4294967296 ≤ (K : Int) * 70368752582656 := by
    omega
  have hno : recombine4x2I64NoOverflow
      (dotInt x0 w0) (dotInt x0 w1) (dotInt x1 w0) (dotInt x1 w1)
      (dotInt x2 w0) (dotInt x2 w1) (dotInt x3 w0) (dotInt x3 w1) bias := by
    unfold MAX_I32_DOT_K at hK
    unfold LIMB_I64_MAX at hcap
    unfold recombine4x2I64NoOverflow inI64 LIMB_I64_MIN LIMB_I64_MAX
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  have hno_gen : recombine4x2GenericI64NoOverflow
      (dotInt x0 w0) (dotInt x0 w1) (dotInt x1 w0) (dotInt x1 w1)
      (dotInt x2 w0) (dotInt x2 w1) (dotInt x3 w0) (dotInt x3 w1) bias := by
    unfold MAX_I32_DOT_K at hK
    unfold LIMB_I64_MAX at hcap
    unfold recombine4x2GenericI64NoOverflow inI64 LIMB_I64_MIN LIMB_I64_MAX
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  have halg := dot_4x2_algebraic x w x0 x1 x2 x3 w0 w1
    (fun k => (split4_exact_contract (x k) (hx k)).2.2.2.2.2.2.2.2.2)
    (fun k => (split2_code_contract (w k) (hw k)).2.2.2.2)
  refine ⟨h00_32, h01_32, h10_32, h11_32, h20_32, h21_32, h30_32, h31_32, hno, hno_gen, ?_, ?_⟩
  · rw [recombine4x2I64_eq_of_noOverflow hno, halg]
  · rw [recombine4x2GenericI64_eq_of_noOverflow hno_gen, halg]

/-- **Theorem 5b (Full 4×2 `Int64` Matmul Equivalence at Runtime Cap `MAX_EXACT_K = 65536`)**:
    Matches `_int_gemm.py:33-35` and `int_gemm_cuda.cu:1010,1051` with 2× `Int64` headroom
    (allowing `|bias| ≤ 4,611,685,467,597,832,191` ≈ `4.61 × 10^18`). -/
theorem matmul_4x2_i64_exact_cap65536 {K : Nat} (hK : K ≤ MAX_EXACT_K)
    (x w : Fin K → Int) (bias : Int)
    (hx : ∀ k, FOUR_LIMB_MIN ≤ x k ∧ x k ≤ FOUR_LIMB_MAX)
    (hw : ∀ k, TWO_LIMB_MIN ≤ w k ∧ w k ≤ TWO_LIMB_MAX)
    (hbias : -4611685467597832191 ≤ bias ∧ bias ≤ 4611685467597832191) :
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    let a00 := dotInt x0 w0; let a01 := dotInt x0 w1
    let a10 := dotInt x1 w0; let a11 := dotInt x1 w1
    let a20 := dotInt x2 w0; let a21 := dotInt x2 w1
    let a30 := dotInt x3 w0; let a31 := dotInt x3 w1
    inI32 a00 ∧ inI32 a01 ∧ inI32 a10 ∧ inI32 a11 ∧
    inI32 a20 ∧ inI32 a21 ∧ inI32 a30 ∧ inI32 a31 ∧
    recombine4x2I64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2GenericI64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2I64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias ∧
    recombine4x2GenericI64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias :=
  matmul_4x2_i64_exact_general (by unfold MAX_EXACT_K MAX_I32_DOT_K at *; omega)
    x w bias 4611685467597832191 hx hw hbias
    (by unfold MAX_EXACT_K LIMB_I64_MAX at *; omega)

/-- **Theorem 5c (Full 4×2 `Int64` Matmul Equivalence at Theoretical `Int32` Cap `K ≤ 131071`)**:
    Relies critically on `FOUR_LIMB_MIN = -2139062144` enforcing `b3 ∈ [-127, 127]`
    (with `|bias| ≤ 69,267,093,471,231` ≈ `6.92 × 10^13` headroom). -/
theorem matmul_4x2_i64_exact_cap131071 {K : Nat} (hK : K ≤ MAX_I32_DOT_K)
    (x w : Fin K → Int) (bias : Int)
    (hx : ∀ k, FOUR_LIMB_MIN ≤ x k ∧ x k ≤ FOUR_LIMB_MAX)
    (hw : ∀ k, TWO_LIMB_MIN ≤ w k ∧ w k ≤ TWO_LIMB_MAX)
    (hbias : -69267093471231 ≤ bias ∧ bias ≤ 69267093471231) :
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    let a00 := dotInt x0 w0; let a01 := dotInt x0 w1
    let a10 := dotInt x1 w0; let a11 := dotInt x1 w1
    let a20 := dotInt x2 w0; let a21 := dotInt x2 w1
    let a30 := dotInt x3 w0; let a31 := dotInt x3 w1
    inI32 a00 ∧ inI32 a01 ∧ inI32 a10 ∧ inI32 a11 ∧
    inI32 a20 ∧ inI32 a21 ∧ inI32 a30 ∧ inI32 a31 ∧
    recombine4x2I64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2GenericI64NoOverflow
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias ∧
    recombine4x2I64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias ∧
    recombine4x2GenericI64
      (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) bias = dotInt x w + bias :=
  matmul_4x2_i64_exact_general hK x w bias 69267093471231 hx hw hbias
    (by unfold MAX_I32_DOT_K LIMB_I64_MAX at *; omega)

/-! ### 5.4 End-to-End `Int64` Pipeline Composition & Pre-Split `Int8` Weight Corollaries (F3) -/

/-- **Theorem 5d (End-to-End 2×2 `Int64` Pipeline — `split2BitwiseI64` → `toInt8` → Zero-Pad `RedTree`
    & Stride-32 Warp `warpSumI32` → `recombine2x2I64`)**:
    Covers BOTH `exact_matmul_cuda` (`w ∈ [-32768, 32639]`) AND `exact_matmul_presplit`
    (pre-split `inI8` weights representing `[-32896, 32639] = [TWO_LIMB_MATH_MIN, TWO_LIMB_MAX]`),
    directly composing the CUDA `Int64` bitwise split, zero-padding, `Int32` reduction, and `Int64`
    recombination into one end-to-end exactness theorem! -/
theorem matmul_2x2_e2e_presplit_i64 {K K_pad : Nat}
    (hKle : K ≤ K_pad) (hK : K ≤ MAX_I32_DOT_K)
    (x : Fin K → Int64) (w0 w1 : Fin K → Int8) (bias : Int)
    (hx : ∀ k, TWO_LIMB_MATH_MIN ≤ (x k).toInt ∧ (x k).toInt ≤ TWO_LIMB_MAX)
    (hbias : -9000000000000000000 ≤ bias ∧ bias ≤ 9000000000000000000)
    (t : RedTree (Fin K_pad)) (hnd : t.leaves.Nodup) (hcover : ∀ k : Fin K_pad, k ∈ t.leaves) :
    let x0 := fun k => (split2BitwiseI64 (x k)).1.toInt8.toInt
    let x1 := fun k => (split2BitwiseI64 (x k)).2.toInt8.toInt
    let w0i := fun k => (w0 k).toInt
    let w1i := fun k => (w1 k).toInt
    let wVal := fun k => w0i k + 256 * w1i k
    let a00 := t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w0i k)
    let a01 := t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w1i k)
    let a10 := t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w0i k)
    let a11 := t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w1i k)
    recombine2x2I64NoOverflow a00 a01 a10 a11 bias ∧
    recombine2x2I64 a00 a01 a10 a11 bias = dotInt (fun k => (x k).toInt) wVal + bias := by
  dsimp only
  let x0 := fun k => (split2BitwiseI64 (x k)).1.toInt8.toInt
  let x1 := fun k => (split2BitwiseI64 (x k)).2.toInt8.toInt
  let w0i := fun k => (w0 k).toInt
  let w1i := fun k => (w1 k).toInt
  have hx0_eq : ∀ k, x0 k = (split2 (x k).toInt).1 := fun k => (split2_bitwise_equiv (x k) (hx k)).2.2.1
  have hx1_eq : ∀ k, x1 k = (split2 (x k).toInt).2 := fun k => (split2_bitwise_equiv (x k) (hx k)).2.2.2
  have hx0_i8 : ∀ k, inI8 (x0 k) := fun k => by
    rw [hx0_eq k]; exact ((split2_exact_iff (x k).toInt).mp (hx k)).1
  have hx1_i8 : ∀ k, inI8 (x1 k) := fun k => by
    rw [hx1_eq k]; exact ((split2_exact_iff (x k).toInt).mp (hx k)).2.1
  have hw0_i8 : ∀ k, inI8 (w0i k) := fun k =>
    (wrapI8_eq_self_iff (w0 k).toInt).mp (by rw [wrapI8_eq_int8_toInt, Int8.ofInt_toInt])
  have hw1_i8 : ∀ k, inI8 (w1i k) := fun k =>
    (wrapI8_eq_self_iff (w1 k).toInt).mp (by rw [wrapI8_eq_int8_toInt, Int8.ofInt_toInt])
  have htree : ∀ (u v : Fin K → Int), (∀ k, inI8 (u k)) → (∀ k, inI8 (v k)) →
      t.evalI32 (fun k => zeroPadVec u k * zeroPadVec v k) = dotInt u v := by
    intro u v hu hv
    have hp := cublasLt_zero_pad_exact K K_pad hKle hK u v hu hv (zeroPadVec u) (zeroPadVec v)
      (fun k hk => by simp [zeroPadVec, hk])
      (fun k hge => by
        have hnot : ¬ (k.val < K) := by omega
        simp [zeroPadVec, hnot])
    exact (hp.2.2 t hnd hcover).2
  change recombine2x2I64NoOverflow
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w0i k))
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w1i k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w0i k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w1i k)) bias ∧
    recombine2x2I64
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w0i k))
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w1i k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w0i k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w1i k)) bias =
      dotInt (fun k => (x k).toInt) (fun k => w0i k + 256 * w1i k) + bias
  rw [htree x0 w0i hx0_i8 hw0_i8, htree x0 w1i hx0_i8 hw1_i8,
      htree x1 w0i hx1_i8 hw0_i8, htree x1 w1i hx1_i8 hw1_i8]
  have h00_b := dotInt_i8_abs_le x0 w0i hx0_i8 hw0_i8
  have h01_b := dotInt_i8_abs_le x0 w1i hx0_i8 hw1_i8
  have h10_b := dotInt_i8_abs_le x1 w0i hx1_i8 hw0_i8
  have h11_b := dotInt_i8_abs_le x1 w1i hx1_i8 hw1_i8
  have hno : recombine2x2I64NoOverflow (dotInt x0 w0i) (dotInt x0 w1i) (dotInt x1 w0i) (dotInt x1 w1i) bias := by
    unfold MAX_I32_DOT_K at hK
    unfold recombine2x2I64NoOverflow inI64 LIMB_I64_MIN LIMB_I64_MAX
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega
  refine ⟨hno, ?_⟩
  rw [recombine2x2I64_eq_of_noOverflow hno]
  have halg := dot_2x2_algebraic (fun k => (x k).toInt) (fun k => w0i k + 256 * w1i k)
    x0 x1 w0i w1i
    (fun k => by rw [hx0_eq k, hx1_eq k]; exact ((split2_exact_iff (x k).toInt).mp (hx k)).2.2)
    (fun _ => rfl)
  rw [halg]

/-- **Theorem 5e (End-to-End 4×2 `Int64` Pipeline — Both `cublasLt` Zero-Padded `RedTree` AND
    CUDA Stride-32 `warpSumI32` Paths, `K ≤ 65536`)**:
    Directly chains `Int64` inputs `x, w` → CUDA `split4BitwiseI64`/`split2BitwiseI64` → `.toInt8` →
    (1) `cublasLt` zero-padded `RedTree.evalI32` AND (2) CUDA stride-32 `listDotI32` + `warpSumI32`
    (with all-32-lane no-overflow!) → `recombine4x2I64` & `recombine4x2GenericI64` = exact
    `dotInt x.toInt w.toInt + bias`. -/
theorem matmul_4x2_e2e_i64_cap65536 {K K_pad : Nat} (blockSize : Nat)
    (hKle : K ≤ K_pad) (hK : K ≤ MAX_EXACT_K)
    (hbs : blockSize = 1 ∨ blockSize = 4 ∨ blockSize = 16)
    (x w : Fin K → Int64) (bias : Int)
    (hx : ∀ k, FOUR_LIMB_MIN ≤ (x k).toInt ∧ (x k).toInt ≤ FOUR_LIMB_MAX)
    (hw : ∀ k, TWO_LIMB_MIN ≤ (w k).toInt ∧ (w k).toInt ≤ TWO_LIMB_MAX)
    (hbias : -4611685467597832191 ≤ bias ∧ bias ≤ 4611685467597832191)
    (t : RedTree (Fin K_pad)) (hnd : t.leaves.Nodup) (hcover : ∀ k : Fin K_pad, k ∈ t.leaves) :
    let x0 := fun k => (split4BitwiseI64 (x k)).1.toInt8.toInt
    let x1 := fun k => (split4BitwiseI64 (x k)).2.1.toInt8.toInt
    let x2 := fun k => (split4BitwiseI64 (x k)).2.2.1.toInt8.toInt
    let x3 := fun k => (split4BitwiseI64 (x k)).2.2.2.toInt8.toInt
    let w0 := fun k => (split2BitwiseI64 (w k)).1.toInt8.toInt
    let w1 := fun k => (split2BitwiseI64 (w k)).2.toInt8.toInt
    let c00 := t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w0 k)
    let c01 := t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w1 k)
    let c10 := t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w0 k)
    let c11 := t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w1 k)
    let c20 := t.evalI32 (fun k => zeroPadVec x2 k * zeroPadVec w0 k)
    let c21 := t.evalI32 (fun k => zeroPadVec x2 k * zeroPadVec w1 k)
    let c30 := t.evalI32 (fun k => zeroPadVec x3 k * zeroPadVec w0 k)
    let c31 := t.evalI32 (fun k => zeroPadVec x3 k * zeroPadVec w1 k)
    let d00 := warpSumI32 (fun l => listDotI32 (fun k => x0 k * w0 k) (strideLaneSet blockSize K l))
    let d01 := warpSumI32 (fun l => listDotI32 (fun k => x0 k * w1 k) (strideLaneSet blockSize K l))
    let d10 := warpSumI32 (fun l => listDotI32 (fun k => x1 k * w0 k) (strideLaneSet blockSize K l))
    let d11 := warpSumI32 (fun l => listDotI32 (fun k => x1 k * w1 k) (strideLaneSet blockSize K l))
    let d20 := warpSumI32 (fun l => listDotI32 (fun k => x2 k * w0 k) (strideLaneSet blockSize K l))
    let d21 := warpSumI32 (fun l => listDotI32 (fun k => x2 k * w1 k) (strideLaneSet blockSize K l))
    let d30 := warpSumI32 (fun l => listDotI32 (fun k => x3 k * w0 k) (strideLaneSet blockSize K l))
    let d31 := warpSumI32 (fun l => listDotI32 (fun k => x3 k * w1 k) (strideLaneSet blockSize K l))
    recombine4x2I64 c00 c01 c10 c11 c20 c21 c30 c31 bias =
      dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias ∧
    recombine4x2I64 d00 d01 d10 d11 d20 d21 d30 d31 bias =
      dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias ∧
    recombine4x2GenericI64 d00 d01 d10 d11 d20 d21 d30 d31 bias =
      dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias := by
  dsimp only
  have hK131 : K ≤ MAX_I32_DOT_K := by unfold MAX_EXACT_K MAX_I32_DOT_K at *; omega
  let x0 := fun k => (split4BitwiseI64 (x k)).1.toInt8.toInt
  let x1 := fun k => (split4BitwiseI64 (x k)).2.1.toInt8.toInt
  let x2 := fun k => (split4BitwiseI64 (x k)).2.2.1.toInt8.toInt
  let x3 := fun k => (split4BitwiseI64 (x k)).2.2.2.toInt8.toInt
  let w0 := fun k => (split2BitwiseI64 (w k)).1.toInt8.toInt
  let w1 := fun k => (split2BitwiseI64 (w k)).2.toInt8.toInt
  have hxbw : ∀ k,
      x0 k = wrapI8 (split4 (x k).toInt).1 ∧
      x1 k = wrapI8 (split4 (x k).toInt).2.1 ∧
      x2 k = wrapI8 (split4 (x k).toInt).2.2.1 ∧
      x3 k = wrapI8 (split4 (x k).toInt).2.2.2 := by
    intro k
    have hxk := hx k
    have hxm : FOUR_LIMB_MATH_MIN ≤ (x k).toInt ∧ (x k).toInt ≤ FOUR_LIMB_MAX := by
      unfold FOUR_LIMB_MIN FOUR_LIMB_MAX at hxk
      unfold FOUR_LIMB_MATH_MIN FOUR_LIMB_MAX; omega
    have hb := split4_bitwise_equiv (x k) hxm
    have hc := split4_exact_contract (x k).toInt hxk
    dsimp only at hb hc
    dsimp only [x0, x1, x2, x3]
    exact ⟨by rw [hb.2.2.2.2.1, hc.2.2.2.2.2.1],
           by rw [hb.2.2.2.2.2.1, hc.2.2.2.2.2.2.1],
           by rw [hb.2.2.2.2.2.2.1, hc.2.2.2.2.2.2.2.1],
           by rw [hb.2.2.2.2.2.2.2, hc.2.2.2.2.2.2.2.2.1]⟩
  have hwbw : ∀ k,
      w0 k = wrapI8 (split2 (w k).toInt).1 ∧
      w1 k = wrapI8 (split2 (w k).toInt).2 := by
    intro k
    have hwk := hw k
    have hwm : TWO_LIMB_MATH_MIN ≤ (w k).toInt ∧ (w k).toInt ≤ TWO_LIMB_MAX := by
      unfold TWO_LIMB_MIN TWO_LIMB_MAX at hwk
      unfold TWO_LIMB_MATH_MIN TWO_LIMB_MAX; omega
    have hb := split2_bitwise_equiv (w k) hwm
    have hc := split2_code_contract (w k).toInt hwk
    dsimp only at hb hc
    dsimp only [w0, w1]
    exact ⟨by rw [hb.2.2.1, hc.2.2.1], by rw [hb.2.2.2, hc.2.2.2.1]⟩
  have hx0_fun : x0 = fun k => wrapI8 (split4 (x k).toInt).1 := funext fun k => (hxbw k).1
  have hx1_fun : x1 = fun k => wrapI8 (split4 (x k).toInt).2.1 := funext fun k => (hxbw k).2.1
  have hx2_fun : x2 = fun k => wrapI8 (split4 (x k).toInt).2.2.1 := funext fun k => (hxbw k).2.2.1
  have hx3_fun : x3 = fun k => wrapI8 (split4 (x k).toInt).2.2.2 := funext fun k => (hxbw k).2.2.2
  have hw0_fun : w0 = fun k => wrapI8 (split2 (w k).toInt).1 := funext fun k => (hwbw k).1
  have hw1_fun : w1 = fun k => wrapI8 (split2 (w k).toInt).2 := funext fun k => (hwbw k).2
  have htree : ∀ (u v : Fin K → Int), (∀ k, inI8 (u k)) → (∀ k, inI8 (v k)) →
      t.evalI32 (fun k => zeroPadVec u k * zeroPadVec v k) = wrapI32 (dotInt u v) := by
    intro u v hu hv
    have hp := cublasLt_zero_pad_exact K K_pad hKle hK131 u v hu hv (zeroPadVec u) (zeroPadVec v)
      (fun k hk => by simp [zeroPadVec, hk])
      (fun k hge => by
        have hnot : ¬ (k.val < K) := by omega
        simp [zeroPadVec, hnot])
    rw [(hp.2.2 t hnd hcover).2, wrapI32_eq_self (dotInt_i8_inI32 hK131 u v hu hv)]
  have hwarp : ∀ (u v : Fin K → Int), (∀ k, inI8 (u k)) → (∀ k, inI8 (v k)) →
      warpSumI32 (fun l => listDotI32 (fun k => u k * v k) (strideLaneSet blockSize K l)) =
      wrapI32 (dotInt u v) := by
    intro u v hu hv
    have hp := warp_stride32_pipeline_exact blockSize K hbs hK131 u v hu hv
    rw [hp.2.2, wrapI32_eq_self (dotInt_i8_inI32 hK131 u v hu hv)]
  have hx0_i8 : ∀ k, inI8 (x0 k) := fun k => by rw [hx0_fun]; exact wrapI8_inI8 _
  have hx1_i8 : ∀ k, inI8 (x1 k) := fun k => by rw [hx1_fun]; exact wrapI8_inI8 _
  have hx2_i8 : ∀ k, inI8 (x2 k) := fun k => by rw [hx2_fun]; exact wrapI8_inI8 _
  have hx3_i8 : ∀ k, inI8 (x3 k) := fun k => by rw [hx3_fun]; exact wrapI8_inI8 _
  have hw0_i8 : ∀ k, inI8 (w0 k) := fun k => by rw [hw0_fun]; exact wrapI8_inI8 _
  have hw1_i8 : ∀ k, inI8 (w1 k) := fun k => by rw [hw1_fun]; exact wrapI8_inI8 _
  have hmain := matmul_4x2_i64_exact_cap65536 hK (fun k => (x k).toInt) (fun k => (w k).toInt) bias hx hw hbias
  change recombine4x2I64
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w0 k))
      (t.evalI32 (fun k => zeroPadVec x0 k * zeroPadVec w1 k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w0 k))
      (t.evalI32 (fun k => zeroPadVec x1 k * zeroPadVec w1 k))
      (t.evalI32 (fun k => zeroPadVec x2 k * zeroPadVec w0 k))
      (t.evalI32 (fun k => zeroPadVec x2 k * zeroPadVec w1 k))
      (t.evalI32 (fun k => zeroPadVec x3 k * zeroPadVec w0 k))
      (t.evalI32 (fun k => zeroPadVec x3 k * zeroPadVec w1 k)) bias =
        dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias ∧
    recombine4x2I64
      (warpSumI32 (fun l => listDotI32 (fun k => x0 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x0 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x1 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x1 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x2 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x2 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x3 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x3 k * w1 k) (strideLaneSet blockSize K l))) bias =
        dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias ∧
    recombine4x2GenericI64
      (warpSumI32 (fun l => listDotI32 (fun k => x0 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x0 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x1 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x1 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x2 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x2 k * w1 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x3 k * w0 k) (strideLaneSet blockSize K l)))
      (warpSumI32 (fun l => listDotI32 (fun k => x3 k * w1 k) (strideLaneSet blockSize K l))) bias =
        dotInt (fun k => (x k).toInt) (fun k => (w k).toInt) + bias
  rw [htree x0 w0 hx0_i8 hw0_i8, htree x0 w1 hx0_i8 hw1_i8,
      htree x1 w0 hx1_i8 hw0_i8, htree x1 w1 hx1_i8 hw1_i8,
      htree x2 w0 hx2_i8 hw0_i8, htree x2 w1 hx2_i8 hw1_i8,
      htree x3 w0 hx3_i8 hw0_i8, htree x3 w1 hx3_i8 hw1_i8,
      hwarp x0 w0 hx0_i8 hw0_i8, hwarp x0 w1 hx0_i8 hw1_i8,
      hwarp x1 w0 hx1_i8 hw0_i8, hwarp x1 w1 hx1_i8 hw1_i8,
      hwarp x2 w0 hx2_i8 hw0_i8, hwarp x2 w1 hx2_i8 hw1_i8,
      hwarp x3 w0 hx3_i8 hw0_i8, hwarp x3 w1 hx3_i8 hw1_i8,
      hx0_fun, hx1_fun, hx2_fun, hx3_fun, hw0_fun, hw1_fun]
  exact ⟨hmain.2.2.2.2.2.2.2.2.2.2.1, hmain.2.2.2.2.2.2.2.2.2.2.1, hmain.2.2.2.2.2.2.2.2.2.2.2⟩

/-! ### Non-Vacuity Instantiations for Llama-3-8B (`K = 4096, 14336`) & 70B-Class (`K = 8192, 28672, 32768`) -/

/-- Llama-3-8B hidden projection (`K = 4096`, 2×2 exact matmul at worst-case `TWO_LIMB_MIN` / `TWO_LIMB_MAX`). -/
example :
    let x : Fin 4096 → Int := fun _ => TWO_LIMB_MIN
    let w : Fin 4096 → Int := fun _ => TWO_LIMB_MAX
    let bias : Int := 1000000
    let x0 := fun k => wrapI8 (split2 (x k)).1
    let x1 := fun k => wrapI8 (split2 (x k)).2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    recombine2x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1))
      (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1)) bias = dotInt x w + bias :=
  (matmul_2x2_i64_exact (K := 4096) (by decide)
    (fun _ => TWO_LIMB_MIN) (fun _ => TWO_LIMB_MAX) 1000000
    (fun _ => by dsimp only; decide) (fun _ => by dsimp only; decide) (by decide)).2.2.2.2.2

/-- Llama-3-8B MLP `down_proj` (`K = 14336`, 4×2 exact matmul at worst-case `FOUR_LIMB_MIN` × `TWO_LIMB_MIN`). -/
example :
    let x : Fin 14336 → Int := fun _ => FOUR_LIMB_MIN
    let w : Fin 14336 → Int := fun _ => TWO_LIMB_MIN
    let bias : Int := -5000000
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    recombine4x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1))
      (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1))
      (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) bias = dotInt x w + bias :=
  (matmul_4x2_i64_exact_cap65536 (K := 14336) (by decide)
    (fun _ => FOUR_LIMB_MIN) (fun _ => TWO_LIMB_MIN) (-5000000)
    (fun _ => by dsimp only; decide) (fun _ => by dsimp only; decide) (by decide)).2.2.2.2.2.2.2.2.2.2.1

/-- 70B-class hidden projection (`K = 8192`, 2×2 exact matmul). -/
example :
    let x : Fin 8192 → Int := fun _ => TWO_LIMB_MAX
    let w : Fin 8192 → Int := fun _ => TWO_LIMB_MAX
    let x0 := fun k => wrapI8 (split2 (x k)).1
    let x1 := fun k => wrapI8 (split2 (x k)).2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    recombine2x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1))
      (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1)) 0 = dotInt x w + 0 :=
  (matmul_2x2_i64_exact (K := 8192) (by decide)
    (fun _ => TWO_LIMB_MAX) (fun _ => TWO_LIMB_MAX) 0
    (fun _ => by dsimp only; decide) (fun _ => by dsimp only; decide) (by decide)).2.2.2.2.2

/-- 70B-class Llama-3-70B MLP `down_proj` (`K = 28672`, 4×2 exact matmul). -/
example :
    let x : Fin 28672 → Int := fun _ => FOUR_LIMB_MAX
    let w : Fin 28672 → Int := fun _ => TWO_LIMB_MIN
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    recombine4x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1))
      (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1))
      (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) 0 = dotInt x w + 0 :=
  (matmul_4x2_i64_exact_cap65536 (K := 28672) (by decide)
    (fun _ => FOUR_LIMB_MAX) (fun _ => TWO_LIMB_MIN) 0
    (fun _ => by dsimp only; decide) (fun _ => by dsimp only; decide) (by decide)).2.2.2.2.2.2.2.2.2.2.1

/-- 70B+ future MLP `down_proj` (`K = 32768`, 4×2 exact matmul). -/
example :
    let x : Fin 32768 → Int := fun _ => FOUR_LIMB_MIN
    let w : Fin 32768 → Int := fun _ => TWO_LIMB_MAX
    let x0 := fun k => wrapI8 (split4 (x k)).1
    let x1 := fun k => wrapI8 (split4 (x k)).2.1
    let x2 := fun k => wrapI8 (split4 (x k)).2.2.1
    let x3 := fun k => wrapI8 (split4 (x k)).2.2.2
    let w0 := fun k => wrapI8 (split2 (w k)).1
    let w1 := fun k => wrapI8 (split2 (w k)).2
    recombine4x2I64
      (wrapI32 (dotInt x0 w0)) (wrapI32 (dotInt x0 w1))
      (wrapI32 (dotInt x1 w0)) (wrapI32 (dotInt x1 w1))
      (wrapI32 (dotInt x2 w0)) (wrapI32 (dotInt x2 w1))
      (wrapI32 (dotInt x3 w0)) (wrapI32 (dotInt x3 w1)) 0 = dotInt x w + 0 :=
  (matmul_4x2_i64_exact_cap65536 (K := 32768) (by decide)
    (fun _ => FOUR_LIMB_MIN) (fun _ => TWO_LIMB_MAX) 0
    (fun _ => by dsimp only; decide) (fun _ => by dsimp only; decide) (by decide)).2.2.2.2.2.2.2.2.2.2.1

/-! ## Section 6: Adversarial Negative Boundary Counterexamples (Sharpness Proofs) -/

/-- Helper: exact dot product of two constant `Fin K → Int` vectors equals `(K : Int) * (a * b)`
    in O(1) kernel steps without unfolding `K` terms. -/
theorem dotInt_const (K : Nat) (a b : Int) :
    dotInt (fun _ : Fin K => a) (fun _ : Fin K => b) = (K : Int) * (a * b) := by
  unfold dotInt
  have hcongr :
      sumInt (fun k => if hk : k < K then a * b else 0) K = sumInt (fun _ => a * b) K := by
    apply sumInt_congr
    intro k hk
    simp only [hk, ↓reduceDIte]
  rw [hcongr, sumInt_const]

/-- **Counterexample 1**: `v = 32640 = TWO_LIMB_MAX + 1` overflows `b1` to `+128`,
    which `static_cast<int8_t>` wraps to `-128` → recombines to `-32896 ≠ 32640`! -/
theorem counterexample_split2_32640 :
    split2 32640 = (-128, 128) ∧
    ¬ inI8 (split2 32640).2 ∧
    wrapI8 (split2 32640).2 = -128 ∧
    recombine2 (wrapI8 (split2 32640).1) (wrapI8 (split2 32640).2) = -32896 ∧
    recombine2 (wrapI8 (split2 32640).1) (wrapI8 (split2 32640).2) ≠ 32640 := by
  unfold split2 balMod256 inI8 LIMB_I8_MIN LIMB_I8_MAX wrapI8 recombine2
  decide

/-- **Counterexample 2**: `INT16_MAX = 32767` is NOT representable in 2 balanced signed bytes:
    `b1 = 128` wraps in `int8_t` to `-128` → recombines to `-32769 ≠ 32767`! -/
theorem counterexample_split2_int16_max :
    split2 32767 = (-1, 128) ∧
    ¬ inI8 (split2 32767).2 ∧
    wrapI8 (split2 32767).2 = -128 ∧
    recombine2 (wrapI8 (split2 32767).1) (wrapI8 (split2 32767).2) = -32769 ∧
    recombine2 (wrapI8 (split2 32767).1) (wrapI8 (split2 32767).2) ≠ 32767 := by
  unfold split2 balMod256 inI8 LIMB_I8_MIN LIMB_I8_MAX wrapI8 recombine2
  decide

/-- **Counterexample 3**: `v = -32897 = TWO_LIMB_MATH_MIN - 1` overflows `b1 = -129`,
    which wraps in `int8_t` to `+127` → recombines to `32639 ≠ -32897`! -/
theorem counterexample_split2_neg32897 :
    split2 (-32897) = (127, -129) ∧
    ¬ inI8 (split2 (-32897)).2 ∧
    wrapI8 (split2 (-32897)).2 = 127 ∧
    recombine2 (wrapI8 (split2 (-32897)).1) (wrapI8 (split2 (-32897)).2) = 32639 ∧
    recombine2 (wrapI8 (split2 (-32897)).1) (wrapI8 (split2 (-32897)).2) ≠ -32897 := by
  unfold split2 balMod256 inI8 LIMB_I8_MIN LIMB_I8_MAX wrapI8 recombine2
  decide

/-- **Counterexample 4**: `v = 2139062144 = FOUR_LIMB_MAX + 1` overflows `b3 = 128`,
    which wraps in `int8_t` to `-128` → recombines to `-2155905152 ≠ 2139062144`! -/
theorem counterexample_split4_2139062144 :
    split4 2139062144 = (-128, -128, -128, 128) ∧
    ¬ inI8 (split4 2139062144).2.2.2 ∧
    wrapI8 (split4 2139062144).2.2.2 = -128 ∧
    recombine4
      (wrapI8 (split4 2139062144).1)
      (wrapI8 (split4 2139062144).2.1)
      (wrapI8 (split4 2139062144).2.2.1)
      (wrapI8 (split4 2139062144).2.2.2) = -2155905152 ∧
    recombine4
      (wrapI8 (split4 2139062144).1)
      (wrapI8 (split4 2139062144).2.1)
      (wrapI8 (split4 2139062144).2.2.1)
      (wrapI8 (split4 2139062144).2.2.2) ≠ 2139062144 := by
  unfold split4 balMod256 inI8 LIMB_I8_MIN LIMB_I8_MAX wrapI8 recombine4
  decide

/-- **Counterexample 5**: At `K = 131072 = MAX_I32_DOT_K + 1`, `x_k = w_k = -128` (`inI8`)
    gives exact dot product `2^31 = 2147483648`, which overflows `int32_t` and wraps to
    `-2^31 = -2147483648 ≠ 2147483648`! -/
theorem counterexample_dp4a_overflow_K131072 :
    let x : Fin 131072 → Int := fun _ => -128
    let w : Fin 131072 → Int := fun _ => -128
    (∀ k, inI8 (x k)) ∧
    (∀ k, inI8 (w k)) ∧
    dotInt x w = 2147483648 ∧
    ¬ inI32 (dotInt x w) ∧
    wrapI32 (dotInt x w) = -2147483648 ∧
    wrapI32 (dotInt x w) ≠ dotInt x w := by
  dsimp only
  have hdot : dotInt (fun _ : Fin 131072 => (-128 : Int)) (fun _ : Fin 131072 => (-128 : Int)) =
      2147483648 := by
    rw [dotInt_const]
    decide
  rw [hdot]
  refine ⟨fun _ => by unfold inI8 LIMB_I8_MIN LIMB_I8_MAX; decide,
          fun _ => by unfold inI8 LIMB_I8_MIN LIMB_I8_MAX; decide,
          rfl,
          by unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; decide,
          by unfold wrapI32; decide,
          by unfold wrapI32; decide⟩

/-- **Counterexample 6 (Why `b3 ∈ [-127, 127]` Is Essential at `K = 131071` — Strictly Inside Weight Contract)**:
    At `K = 131071`, with `w_k = TWO_LIMB_MIN = -32768` (STRICTLY obeying the weight code contract
    `[-32768, 32639]`!) and `x_k = -2155905152` (violating ONLY `FOUR_LIMB_MIN` via `b3 = -128`):
    - EVERY limb of `x_k` (`-128, -128, -128, -128`) and `w_k` (`0, -128`) is strictly `inI8`,
    - EVERY one of the 8 `Int32` limb dot products (`0` or `2147467264`) is strictly inside `inI32`,
    - YET exact `dotInt x w = 9259471476417888256 > INT64_MAX (9223372036854775807)`,
    - AND `recombine4x2I64` silently wraps `int64_t` to `-9187272597291663360 ≠ dotInt x w`! -/
theorem counterexample_recomb4x2_i64_overflow_b3_neg128 :
    let x : Fin 131071 → Int := fun _ => -2155905152
    let w : Fin 131071 → Int := fun _ => TWO_LIMB_MIN
    let x0 := fun k => (split4 (x k)).1
    let x1 := fun k => (split4 (x k)).2.1
    let x2 := fun k => (split4 (x k)).2.2.1
    let x3 := fun k => (split4 (x k)).2.2.2
    let w0 := fun k => (split2 (w k)).1
    let w1 := fun k => (split2 (w k)).2
    let a00 := dotInt x0 w0; let a01 := dotInt x0 w1
    let a10 := dotInt x1 w0; let a11 := dotInt x1 w1
    let a20 := dotInt x2 w0; let a21 := dotInt x2 w1
    let a30 := dotInt x3 w0; let a31 := dotInt x3 w1
    (∀ k, TWO_LIMB_MIN ≤ w k ∧ w k ≤ TWO_LIMB_MAX) ∧
    split4 (-2155905152) = (-128, -128, -128, -128) ∧
    split2 TWO_LIMB_MIN = (0, -128) ∧
    (inI32 a00 ∧ inI32 a01 ∧ inI32 a10 ∧ inI32 a11 ∧
     inI32 a20 ∧ inI32 a21 ∧ inI32 a30 ∧ inI32 a31) ∧
    dotInt x w = 9259471476417888256 ∧
    ¬ inI64 (dotInt x w) ∧
    recombine4x2I64 (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) 0 = -9187272597291663360 ∧
    recombine4x2I64 (wrapI32 a00) (wrapI32 a01) (wrapI32 a10) (wrapI32 a11)
      (wrapI32 a20) (wrapI32 a21) (wrapI32 a30) (wrapI32 a31) 0 ≠ dotInt x w := by
  dsimp only
  have hs4 : split4 (-2155905152) = (-128, -128, -128, -128) := by
    unfold split4 balMod256; decide
  have hs2 : split2 TWO_LIMB_MIN = (0, -128) := by
    unfold split2 balMod256 TWO_LIMB_MIN; decide
  have hlimb0 : dotInt (fun _ : Fin 131071 => (-128 : Int)) (fun _ : Fin 131071 => (0 : Int)) = 0 := by
    rw [dotInt_const]; decide
  have hlimb1 : dotInt (fun _ : Fin 131071 => (-128 : Int)) (fun _ : Fin 131071 => (-128 : Int)) =
      2147467264 := by
    rw [dotInt_const]; decide
  have hdot : dotInt (fun _ : Fin 131071 => (-2155905152 : Int))
      (fun _ : Fin 131071 => TWO_LIMB_MIN) = 9259471476417888256 := by
    rw [dotInt_const]; unfold TWO_LIMB_MIN; decide
  rw [hs4, hs2]
  dsimp only
  rw [hlimb0, hlimb1, hdot]
  refine ⟨fun _ => by unfold TWO_LIMB_MIN TWO_LIMB_MAX; decide, hs4, hs2, ?_, rfl, ?_, ?_, ?_⟩
  · have h0 : inI32 0 := by unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; decide
    have h1 : inI32 2147467264 := by unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; decide
    exact ⟨h0, h1, h0, h1, h0, h1, h0, h1⟩
  · unfold inI64 LIMB_I64_MIN LIMB_I64_MAX; decide
  · unfold recombine4x2I64 wrapI32 wrapI64; decide
  · unfold recombine4x2I64 wrapI32 wrapI64; decide

/-- **Counterexample 7 (Why Balanced Warp Partitioning Is Necessary Under Real PTX `__shfl_down_sync` Clamping)**:
    At `K = 4096` (well below `MAX_EXACT_K = 65536`!), if an adversarial skewed partition puts all
    4096 elements on lane `31` (`v0[31] = 4096 * 16384 = 2^26`, `v0[0..30] = 0`):
    - Under real PTX clamping (`wrapI32 (v l + v l)` for `l + offset ≥ 32`), lane 31 doubles
      5 times across stages `16, 8, 4, 2, 1`, reaching `v4[31] + v4[31] = 2^31 = 2147483648 ∉ inI32`
      at stage 5 (wrapping to `-2^31`, violating `warpSumAllLanesNoOverflow`)!
    - Yet lane 0's active cone never enters the clamped branch and STILL returns exact `2^26 = dotInt x w`! -/
theorem counterexample_warp_skewed_lane31_overflow :
    let v0 : Fin 32 → Int := fun l => if l.val = 31 then 67108864 else 0
    let v1 := warpShflDownStepI32 16 v0
    let v2 := warpShflDownStepI32 8 v1
    let v3 := warpShflDownStepI32 4 v2
    let v4 := warpShflDownStepI32 2 v3
    let v5 := warpShflDownStepI32 1 v4
    dotInt (fun _ : Fin 4096 => (-128 : Int)) (fun _ : Fin 4096 => (-128 : Int)) = 67108864 ∧
    v4 ⟨31, by decide⟩ + v4 ⟨31, by decide⟩ = 2147483648 ∧
    ¬ inI32 (v4 ⟨31, by decide⟩ + v4 ⟨31, by decide⟩) ∧
    v5 ⟨31, by decide⟩ = -2147483648 ∧
    ¬ warpSumAllLanesNoOverflow v0 ∧
    warpSumI32 v0 = 67108864 := by
  dsimp only
  have hdot : dotInt (fun _ : Fin 4096 => (-128 : Int)) (fun _ : Fin 4096 => (-128 : Int)) =
      67108864 := by
    rw [dotInt_const]; decide
  have hv4_31 :
      warpShflDownStepI32 2 (warpShflDownStepI32 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16
        (fun l : Fin 32 => if l.val = 31 then (67108864 : Int) else 0)))) ⟨31, by decide⟩ = 1073741824 := by
    unfold warpShflDownStepI32 wrapI32; decide
  have hsum_ovf :
      warpShflDownStepI32 2 (warpShflDownStepI32 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16
        (fun l : Fin 32 => if l.val = 31 then (67108864 : Int) else 0)))) ⟨31, by decide⟩ +
      warpShflDownStepI32 2 (warpShflDownStepI32 4 (warpShflDownStepI32 8 (warpShflDownStepI32 16
        (fun l : Fin 32 => if l.val = 31 then (67108864 : Int) else 0)))) ⟨31, by decide⟩ = 2147483648 := by
    rw [hv4_31]; decide
  have hnot_i32 : ¬ inI32 (2147483648 : Int) := by
    unfold inI32 LIMB_I32_MIN LIMB_I32_MAX; decide
  refine ⟨hdot, hsum_ovf, ?_, ?_, ?_, ?_⟩
  · rw [hsum_ovf]; exact hnot_i32
  · unfold warpShflDownStepI32 wrapI32; decide
  · intro hall
    have h5 := hall.2.2.2.2.2 ⟨31, by decide⟩
    simp only [show ¬ ((31 : Nat) + 1 < 32) by decide, ↓reduceDIte] at h5
    rw [hsum_ovf] at h5
    exact hnot_i32 h5
  · unfold warpSumI32 warpShflDownStepI32 wrapI32; decide

end SNARKLens
