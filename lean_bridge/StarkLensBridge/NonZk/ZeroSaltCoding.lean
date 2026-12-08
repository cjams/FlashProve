-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/NonZk/ZeroSaltCoding.lean:
Domain-tag injectivity and stored-leaf encoding equivalence at `salt = 0` (`non_zk 1`).

Proves:
1. Exact 64-bit `TagT::word` bitfield packing (`blocks/hash/hash.h:96-126`, `domains.h:31-68`)
   remains strictly injective across ALL `(Domain, tree, symbols, saltBytes)` including `salt = 0`
   (`leafTagWord_injective`, `leafTag_injective_at_zero_salt`).
2. A zero-salt leaf (`salt = 0`) NEVER collides in `TagT::word` with any salted leaf
   (`salt ∈ {40, 48, 56, 64}`), inner Merkle vertex (`TREE_NODE = 166`, `BINDING_NODE = 178`),
   or chaining/protocol domain (`CHAIN_START = 160`, `CHAIN_QUERY = 162`, `PUBLISHED_ID = 179`, etc.).
3. Exact leaf byte-length formula at `salt = 0` (`leafBytes_zero_salt`: zero padding waste).
4. Mechanical linkage to upstream `OnBytes.Slice.sameStored_pageX` and
   `OnBytes.Slice.extLeaf_same_pageX` instantiated at `salt = 0` (`sameStoredAt_zero_salt`,
   `extLeaf_same_zero_salt`), and to upstream `PV.MFull.apartI` (`apartI_zero_salt`).

Zero `sorry`, zero custom axioms.
-/
import OnBytes.Slice.SameStoredAt
import Johnson.Top.Fire.Code.Dec.MOneD
import StarkLensBridge.NonZk.Params

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace StarkLensBridge.NonZk

/-! ## 1. Exact FlashProve Hash Domains (`blocks/hash/domains.h:31-68`) -/

/-- Exact FlashProve `blk::Domain` enumeration (`blocks/hash/domains.h:31-46`). -/
inductive HashDomain where
  | chainStart      -- 160
  | chainQuery      -- 162
  | leafMain        -- 164
  | treeNode        -- 166
  | statement       -- 168
  | parameters      -- 169
  | testCoins       -- 171
  | run             -- 172
  | leafBinding     -- 173
  | leafStoredMain  -- 174
  | coinInputs      -- 176
  | reserved        -- 177
  | bindingNode     -- 178
  | publishedId     -- 179
  deriving DecidableEq, Repr, Inhabited

/-- Numeric domain ID (`blocks/hash/domains.h:31-46`). -/
def HashDomain.code : HashDomain → Nat
  | .chainStart     => 160
  | .chainQuery     => 162
  | .leafMain       => 164
  | .treeNode       => 166
  | .statement      => 168
  | .parameters     => 169
  | .testCoins      => 171
  | .run            => 172
  | .leafBinding    => 173
  | .leafStoredMain => 174
  | .coinInputs     => 176
  | .reserved       => 177
  | .bindingNode    => 178
  | .publishedId    => 179

/-- `domain_is_leaf` (`blocks/hash/domains.h:64`). -/
def HashDomain.isLeaf : HashDomain → Bool
  | .leafMain | .leafBinding | .leafStoredMain => true
  | _ => false

/-- `domain_is_vertex` (`blocks/hash/domains.h:65`). -/
def HashDomain.isVertex : HashDomain → Bool
  | .treeNode | .bindingNode => true
  | _ => false

/-- `domain_is_given_out` (`blocks/hash/domains.h:49-53`). -/
def HashDomain.isGivenOut : HashDomain → Bool
  | .reserved => false
  | _ => true

theorem HashDomain.code_injective : Function.Injective HashDomain.code := by
  intro a b h
  cases a <;> cases b <;> simp [HashDomain.code] at h ⊢

theorem HashDomain.code_lt_65536 (d : HashDomain) : d.code < 2 ^ 16 := by
  cases d <;> decide

/-! ## 2. Exact `TagT::word` Bit-Packing (`blocks/hash/hash.h:96-126`) -/

/-- Exact 64-bit `TagT::word` for leaves (`blocks/hash/hash.h:107`):
`word = (u64)d | (u64)tree << 16 | symbols << 32 | (salt_bytes / 8) << 56`. -/
def leafTagWord (d : HashDomain) (tree symbols saltBytes : Nat) : UInt64 :=
  UInt64.ofNat d.code |||
    (UInt64.ofNat tree <<< 16) |||
    (UInt64.ofNat symbols <<< 32) |||
    (UInt64.ofNat (saltBytes / 8) <<< 56)

/-- Exact 64-bit `TagT::word` for non-leaf tags: vertices, chains, statements, parameters,
published IDs (`blocks/hash/hash.h:98, 118`): `word = (u64)d | (u64)tree << 16`. -/
def nonLeafTagWord (d : HashDomain) (tree : Nat) : UInt64 :=
  UInt64.ofNat d.code ||| (UInt64.ofNat tree <<< 16)

/-- Pure-`Nat` disjoint-bitfield lemma: when `x < 2 ^ k`, `x ||| (y <<< k) = x + y * 2 ^ k`. -/
private theorem nat_lor_shiftLeft_eq_add {x y k : Nat} (hx : x < 2 ^ k) :
    x ||| (y <<< k) = x + y * 2 ^ k := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.mul_comm y (2 ^ k), Nat.add_comm x (2 ^ k * y),
      Nat.testBit_two_pow_mul_add _ hx]
  by_cases hi : i < k
  · have hge : ¬ (k ≤ i) := by omega
    simp [hi, hge]
  · have hge : k ≤ i := by omega
    have hxbit : x.testBit i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hx (Nat.pow_le_pow_right (by omega) hge))
    simp [hi, hge, hxbit]

/-- Natural-number value of `leafTagWord` for valid bitfield ranges. -/
theorem leafTagWord_toNat {d : HashDomain} {tree symbols saltBytes : Nat}
    (ht : tree < 2 ^ 16) (hs : symbols < 2 ^ 24) (hsb : saltBytes / 8 < 2 ^ 8) :
    (leafTagWord d tree symbols saltBytes).toNat =
      d.code + tree * 2 ^ 16 + symbols * 2 ^ 32 + (saltBytes / 8) * 2 ^ 56 := by
  have hd : d.code < 2 ^ 16 := d.code_lt_65536
  unfold leafTagWord
  have hMod : ∀ (x : Nat), x < 2 ^ 64 → (UInt64.ofNat x).toNat = x := fun x hx => by
    rw [UInt64.toNat_ofNat']
    exact Nat.mod_eq_of_lt hx
  have hShift : ∀ (x k : Nat), x * 2 ^ k < 2 ^ 64 → k < 64 →
      (UInt64.ofNat x <<< UInt64.ofNat k).toNat = x <<< k := fun x k hxk hk => by
    rw [UInt64.toNat_shiftLeft, hMod x (by
      have : 1 ≤ 2 ^ k := Nat.one_le_pow k 2 (by omega)
      have : x ≤ x * 2 ^ k := Nat.le_mul_of_pos_right x this
      omega), hMod k (by omega), Nat.mod_eq_of_lt hk]
    rw [Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt hxk
  have h1 : (UInt64.ofNat d.code).toNat = d.code := hMod d.code (by omega)
  have h2 : (UInt64.ofNat tree <<< 16).toNat = tree <<< 16 := hShift tree 16 (by omega) (by omega)
  have h3 : (UInt64.ofNat symbols <<< 32).toNat = symbols <<< 32 :=
    hShift symbols 32 (by omega) (by omega)
  have h4 : (UInt64.ofNat (saltBytes / 8) <<< 56).toNat = (saltBytes / 8) <<< 56 :=
    hShift (saltBytes / 8) 56 (by omega) (by omega)
  rw [UInt64.toNat_or, UInt64.toNat_or, UInt64.toNat_or, h1, h2, h3, h4]
  rw [nat_lor_shiftLeft_eq_add hd]
  have hlt32 : d.code + tree * 2 ^ 16 < 2 ^ 32 := by omega
  rw [nat_lor_shiftLeft_eq_add hlt32]
  have hlt56 : d.code + tree * 2 ^ 16 + symbols * 2 ^ 32 < 2 ^ 56 := by omega
  rw [nat_lor_shiftLeft_eq_add hlt56]

/-- Natural-number value of `nonLeafTagWord` for valid ranges (`tree < 2^48`, `blocks/hash/hash.h:99`). -/
theorem nonLeafTagWord_toNat {d : HashDomain} {tree : Nat} (ht : tree < 2 ^ 48) :
    (nonLeafTagWord d tree).toNat = d.code + tree * 2 ^ 16 := by
  have hd : d.code < 2 ^ 16 := d.code_lt_65536
  unfold nonLeafTagWord
  have h1 : (UInt64.ofNat d.code).toNat = d.code := by
    rw [UInt64.toNat_ofNat']; exact Nat.mod_eq_of_lt (by omega)
  have h2 : (UInt64.ofNat tree <<< 16).toNat = tree <<< 16 := by
    rw [UInt64.toNat_shiftLeft, UInt64.toNat_ofNat']
    have h16 : ((16 : UInt64).toNat) % 64 = 16 := by decide
    rw [h16, Nat.mod_eq_of_lt (by omega : tree < 2 ^ 64), Nat.shiftLeft_eq]
    exact Nat.mod_eq_of_lt (by omega)
  rw [UInt64.toNat_or, h1, h2, nat_lor_shiftLeft_eq_add hd]

/-- **Theorem 1 (`leafTagWord_injective`):**
`TagT::word` is strictly injective across all valid `(Domain, tree, symbols, saltBytes)`
tuples — including both `saltBytes = 0` (`non_zk 1`) and salted leaves (`40..64` bytes). -/
theorem leafTagWord_injective
    {d₁ d₂ : HashDomain} {t₁ t₂ s₁ s₂ sb₁ sb₂ : Nat}
    (ht₁ : t₁ < 2 ^ 16) (ht₂ : t₂ < 2 ^ 16)
    (hs₁ : s₁ < 2 ^ 24) (hs₂ : s₂ < 2 ^ 24)
    (hmod₁ : sb₁ % 8 = 0) (hmod₂ : sb₂ % 8 = 0)
    (hsb₁ : sb₁ ≤ 64) (hsb₂ : sb₂ ≤ 64)
    (heq : leafTagWord d₁ t₁ s₁ sb₁ = leafTagWord d₂ t₂ s₂ sb₂) :
    d₁ = d₂ ∧ t₁ = t₂ ∧ s₁ = s₂ ∧ sb₁ = sb₂ := by
  have hnat := congrArg UInt64.toNat heq
  rw [leafTagWord_toNat ht₁ hs₁ (by omega), leafTagWord_toNat ht₂ hs₂ (by omega)] at hnat
  have hd₁ : d₁.code < 2 ^ 16 := d₁.code_lt_65536
  have hd₂ : d₂.code < 2 ^ 16 := d₂.code_lt_65536
  have hcode : d₁.code = d₂.code := by omega
  have htree : t₁ = t₂ := by omega
  have hsym : s₁ = s₂ := by omega
  have hdiv : sb₁ / 8 = sb₂ / 8 := by omega
  have hsb : sb₁ = sb₂ := by omega
  exact ⟨HashDomain.code_injective hcode, htree, hsym, hsb⟩

/-- **Theorem 2 (`leafTag_injective_at_zero_salt`):**
At `salt = 0`, `TagT::word` remains strictly injective across `(Domain, tree, symbols)`. -/
theorem leafTag_injective_at_zero_salt
    {d₁ d₂ : HashDomain} {t₁ t₂ s₁ s₂ : Nat}
    (ht₁ : t₁ < 2 ^ 16) (ht₂ : t₂ < 2 ^ 16)
    (hs₁ : s₁ < 2 ^ 24) (hs₂ : s₂ < 2 ^ 24)
    (heq : leafTagWord d₁ t₁ s₁ 0 = leafTagWord d₂ t₂ s₂ 0) :
    d₁ = d₂ ∧ t₁ = t₂ ∧ s₁ = s₂ := by
  have ⟨hd, ht, hs, _⟩ :=
    leafTagWord_injective ht₁ ht₂ hs₁ hs₂ (by omega) (by omega) (by omega) (by omega) heq
  exact ⟨hd, ht, hs⟩

/-- **Theorem 3 (`zero_salt_leaf_ne_salted_leaf`):**
A zero-salt leaf (`salt = 0`) NEVER has the same `TagT::word` as any ZK salted leaf
(`salt ∈ {40, 48, 56, 64}`), even for identical `(Domain, tree, symbols)`. -/
theorem zero_salt_leaf_ne_salted_leaf
    {d₁ d₂ : HashDomain} {t₁ t₂ s₁ s₂ sb₂ : Nat}
    (ht₁ : t₁ < 2 ^ 16) (ht₂ : t₂ < 2 ^ 16)
    (hs₁ : s₁ < 2 ^ 24) (hs₂ : s₂ < 2 ^ 24)
    (hSalted : saltLengthFits sb₂ = true) :
    leafTagWord d₁ t₁ s₁ 0 ≠ leafTagWord d₂ t₂ s₂ sb₂ := by
  intro heq
  have hzk : saltLengthAllowed false sb₂ = true := hSalted
  have ⟨hmod₂, hle₂⟩ := saltLengthAllowed_mod8 hzk
  have hpos : 40 ≤ sb₂ := by
    simp [saltLengthFits, saltFloorBytes] at hSalted
    exact hSalted.1.1
  have ⟨_, _, _, hsb⟩ :=
    leafTagWord_injective ht₁ ht₂ hs₁ hs₂ (by omega) hmod₂ (by omega) hle₂ heq
  omega

/-- **Theorem 4 (`zero_salt_leaf_ne_non_leaf`):**
A zero-salt leaf (`d₁.isLeaf = true`, i.e., `LEAF_MAIN`, `LEAF_BINDING`, `LEAF_STORED_MAIN`)
NEVER collides in `TagT::word` with ANY non-leaf domain (`TREE_NODE = 166`, `BINDING_NODE = 178`,
`CHAIN_START = 160`, `CHAIN_QUERY = 162`, `STATEMENT = 168`, `PARAMETERS = 169`, `RUN = 172`,
`PUBLISHED_ID = 179`, etc.), even at `salt = 0` and `symbols = 0`! -/
theorem zero_salt_leaf_ne_non_leaf
    {d₁ d₂ : HashDomain} {t₁ s₁ t₂ : Nat}
    (hLeaf : d₁.isLeaf = true) (hNonLeaf : d₂.isLeaf = false)
    (ht₁ : t₁ < 2 ^ 16) (hs₁ : s₁ < 2 ^ 24) (ht₂ : t₂ < 2 ^ 48) :
    leafTagWord d₁ t₁ s₁ 0 ≠ nonLeafTagWord d₂ t₂ := by
  intro heq
  have hnat := congrArg UInt64.toNat heq
  rw [leafTagWord_toNat ht₁ hs₁ (by omega), nonLeafTagWord_toNat ht₂] at hnat
  have hd₁ : d₁.code < 2 ^ 16 := d₁.code_lt_65536
  have hd₂ : d₂.code < 2 ^ 16 := d₂.code_lt_65536
  have hcode : d₁.code = d₂.code := by omega
  have hdEq : d₁ = d₂ := HashDomain.code_injective hcode
  subst hdEq
  rw [hLeaf] at hNonLeaf
  cases hNonLeaf

/-- **Theorem 5 (`leafTagWord_decodes_exact`):**
Exact 4-field bitfield round-trip matching C++ `TagT::number()`, `TagT::tree()`, `TagT::symbols()`,
and `TagT::salt_bytes()` (`blocks/hash/hash.h:115-116,125`) at any admitted salt including
`salt = 0`. -/
theorem leafTagWord_decodes_exact
    {d : HashDomain} {tree symbols saltBytes : Nat}
    (ht : tree < 2 ^ 16) (hs : symbols < 2 ^ 24)
    (hmod : saltBytes % 8 = 0) (hsb : saltBytes ≤ 64) :
    let w := leafTagWord d tree symbols saltBytes
    (w &&& 0xFFFF).toNat = d.code ∧
    ((w >>> 16) &&& 0xFFFF).toNat = tree ∧
    ((w >>> 32) &&& 0xFFFFFF).toNat = symbols ∧
    8 * (w >>> 56).toNat = saltBytes := by
  intro w
  have hw : w.toNat = d.code + tree * 2 ^ 16 + symbols * 2 ^ 32 + (saltBytes / 8) * 2 ^ 56 :=
    leafTagWord_toNat ht hs (by omega)
  have hd : d.code < 2 ^ 16 := d.code_lt_65536
  refine ⟨?_, ?_, ?_, ?_⟩
  · have : (w &&& 0xFFFF).toNat = w.toNat % 2 ^ 16 := by
      rw [UInt64.toNat_and]
      change w.toNat &&& (2 ^ 16 - 1) = w.toNat % 2 ^ 16
      exact Nat.and_two_pow_sub_one_eq_mod w.toNat 16
    rw [this, hw]; omega
  · have : ((w >>> 16) &&& 0xFFFF).toNat = (w.toNat / 2 ^ 16) % 2 ^ 16 := by
      rw [UInt64.toNat_and, UInt64.toNat_shiftRight]
      change (w.toNat >>> (16 % 64)) &&& (2 ^ 16 - 1) = (w.toNat / 2 ^ 16) % 2 ^ 16
      rw [Nat.mod_eq_of_lt (by omega : 16 < 64), Nat.shiftRight_eq_div_pow]
      exact Nat.and_two_pow_sub_one_eq_mod (w.toNat / 2 ^ 16) 16
    rw [this, hw]; omega
  · have : ((w >>> 32) &&& 0xFFFFFF).toNat = (w.toNat / 2 ^ 32) % 2 ^ 24 := by
      rw [UInt64.toNat_and, UInt64.toNat_shiftRight]
      change (w.toNat >>> (32 % 64)) &&& (2 ^ 24 - 1) = (w.toNat / 2 ^ 32) % 2 ^ 24
      rw [Nat.mod_eq_of_lt (by omega : 32 < 64), Nat.shiftRight_eq_div_pow]
      exact Nat.and_two_pow_sub_one_eq_mod (w.toNat / 2 ^ 32) 24
    rw [this, hw]; omega
  · have : (w >>> 56).toNat = w.toNat / 2 ^ 56 := by
      rw [UInt64.toNat_shiftRight]
      change w.toNat >>> (56 % 64) = w.toNat / 2 ^ 56
      rw [Nat.mod_eq_of_lt (by omega : 56 < 64), Nat.shiftRight_eq_div_pow]
    rw [this, hw]; omega

/-- **Theorem 5b (`leafTagWord_eq_fmt_leafPlace`):**
Exact algebraic tie between `leafTagWord` and upstream `Fmt.leafPlace` (`Fmt/Rules23.lean:123`):
`(leafTagWord d tree symbols saltBytes).toNat = d.code + 2^16 * Fmt.leafPlace tree symbols (saltBytes / 8)`.
In particular, at `d = .leafStoredMain` (`code = 174`, `tree = 0`, `saltBytes = 0`), this matches
upstream `174 + 65536 * Fmt.leafPlace 0 symbols 0` identically. -/
theorem leafTagWord_eq_fmt_leafPlace
    {d : HashDomain} {tree symbols saltBytes : Nat}
    (ht : tree < 2 ^ 16) (hs : symbols < 2 ^ 24) (hsb : saltBytes / 8 < 2 ^ 8) :
    (leafTagWord d tree symbols saltBytes).toNat =
      d.code + 2 ^ 16 * _root_.Fmt.leafPlace tree symbols (saltBytes / 8) := by
  rw [leafTagWord_toNat ht hs hsb]
  unfold _root_.Fmt.leafPlace
  omega

/-! ## 3. Exact Leaf Byte-Length at `salt = 0` (`blocks/hash/hash.h:79-83`) -/

/-- `leaf_salt_at` for BLAKE2b (`4 * BLKW = 128` bytes, `LABEL_BYTES = 16`). -/
def leafSaltAt (symbols saltBytes : Nat) : Nat :=
  if (16 + 8 * symbols) % 128 + saltBytes ≤ 128 then
    16 + 8 * symbols
  else
    ((16 + 8 * symbols) / 128 + 1) * 128

/-- `leaf_bytes` for BLAKE2b (`blocks/hash/hash.h:83`). -/
def leafBytes (symbols saltBytes : Nat) : Nat :=
  leafSaltAt symbols saltBytes + saltBytes

theorem leafBytes_zero_salt (symbols : Nat) :
    leafSaltAt symbols 0 = 16 + 8 * symbols ∧ leafBytes symbols 0 = 16 + 8 * symbols := by
  have hmod : (16 + 8 * symbols) % 128 ≤ 128 := by omega
  simp [leafSaltAt, leafBytes, hmod]

/-! ## 4. Mechanical Linkage to Upstream `SameStoredAt` & `apartI` at `salt = 0` -/

/-- **Theorem 6 (`sameStoredAt_zero_salt`):**
Direct instantiation of upstream `OnBytes.Slice.sameStored_pageX` at `salt = 0`.
Upstream's `sameStored_pageX` (and `Run/CodingPage174.lean:282` `storedOK`, which accepts
`salt = 0` without falling back to `back.put`) holds generically for any `salt : Nat`,
so two `Tie.pageX` descriptions with equal configuration digest, equal stored-tree depth,
and `salt = 0` spell stored leaves and inner vertices identically. -/
theorem sameStoredAt_zero_salt
    (D₁ D₂ : Run.PQ.XD) (dec₁ dec₂ : Run.PQ.View → Bool) (K₁ K₂ : ℕ)
    (hcfg₁ : D₁.base.cfg.size = 32) (hcfg₂ : D₂.base.cfg.size = 32)
    (V₁ : OnBytes.Tie.StmInv D₁) (V₂ : OnBytes.Tie.StmInv D₂)
    (hc : D₁.base.cfg = D₂.base.cfg)
    (hs₁ : D₁.base.plan.salt = 0) (hs₂ : D₂.base.plan.salt = 0)
    (ha : D₁.a = D₂.a) :
    OnBytes.Slice.SameStored
      (OnBytes.Tie.theImplX (OnBytes.Tie.pageX dec₁ K₁ hcfg₁ V₁))
      (OnBytes.Tie.theImplX (OnBytes.Tie.pageX dec₂ K₂ hcfg₂ V₂))
      (Equiv.refl Run.PQ.SgX) :=
  OnBytes.Slice.sameStored_pageX D₁ D₂ dec₁ dec₂ K₁ K₂ hcfg₁ hcfg₂ V₁ V₂
    hc (hs₁.trans hs₂.symm) ha

/-- **Theorem 7 (`extLeaf_same_zero_salt`):**
Instantiates upstream `OnBytes.Slice.extLeaf_same_pageX` at `salt = 0`: on any
collision-free random-oracle trace `σ` (`NoClash σ`), both encodings extract the exact
same stored symbol at every leaf `j` under every root `cm` when `salt = 0`. -/
theorem extLeaf_same_zero_salt
    (D₁ D₂ : Run.PQ.XD) (dec₁ dec₂ : Run.PQ.View → Bool) (K₁ K₂ : ℕ)
    (hcfg₁ : D₁.base.cfg.size = 32) (hcfg₂ : D₂.base.cfg.size = 32)
    (V₁ : OnBytes.Tie.StmInv D₁) (V₂ : OnBytes.Tie.StmInv D₂)
    (hc : D₁.base.cfg = D₂.base.cfg)
    (hs₁ : D₁.base.plan.salt = 0) (hs₂ : D₂.base.plan.salt = 0)
    (ha : D₁.a = D₂.a) (σ : Rom.Trace (Rom.rom 256)) (hσ : OnBytes.Slice.NoClash σ)
    (d j : ℕ) (cm : Iop.Dig 256) :
    (Compile.Batch.extLeaf (Rom.singleTr
        (OnBytes.Tie.theImplX (OnBytes.Tie.pageX dec₁ K₁ hcfg₁ V₁)) σ) d cm j).bind
        OnBytes.Slice.storedSym =
      (Compile.Batch.extLeaf (Rom.singleTr
        (OnBytes.Tie.theImplX (OnBytes.Tie.pageX dec₂ K₂ hcfg₂ V₂)) σ) d cm j).bind
        OnBytes.Slice.storedSym :=
  OnBytes.Slice.extLeaf_same_pageX D₁ D₂ dec₁ dec₂ K₁ K₂ hcfg₁ hcfg₂ V₁ V₂
    hc (hs₁.trans hs₂.symm) ha σ hσ d j cm

/-- **Theorem 8 (`apartI_zero_salt`):**
Direct bridge to upstream `PV.MFull.apartI` (`Johnson/Top/Fire/Code/Dec/MOneD.lean:59`):
upstream's request-pair serialization `spI it` is already salt-agnostic and strictly injective
on all requests passing `okOwnF`, so it carries over unchanged under `non_zk = 1, salt = 0`. -/
theorem apartI_zero_salt
    (it : OnBytes.Flat.ReqAt Inst.Model.ppref → ByteArray)
    (x y : OnBytes.Flat.ReqAt Inst.Model.ppref)
    (hx : PV.OkOwn.okOwnF x = true) (hy : PV.OkOwn.okOwnF y = true)
    (e : PV.MFull.spI it x = PV.MFull.spI it y) : x = y :=
  PV.MFull.apartI it x y hx hy e

end StarkLensBridge.NonZk
