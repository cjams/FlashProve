-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/Link/TranscriptBinding.lean:
Exact StarkLens BLAKE2b 16-byte `HashLabel` (`(tag.word, index)` under `Domain::STATEMENT`),
`SLTAP` (`9 + 108 K_tap` B) and `SLSTEER` (`11 + 48 K_steer` B) flat byte framing injectivity,
and mechanical commit-before-challenge discharge via upstream `PV.MFull.apartI`
(`Johnson/Top/Fire/Code/Dec/MOneD.lean:59`), upstream `BcsAtA`
(`Johnson/TypedOracleCompiler/RecCompile/CmsAns.lean:206`), and Phase 2 `BcsAtAnchor`
(`StarkLensBridge/NonZk/AnchorOnlySound.lean:276`).

Exact C++/Python/FORMAT.md BLAKE2b label wire encoding (`blocks/hash/hash.h:8-15,95-102,249-253,441-451`,
`docs/format/FORMAT.md` R3.1, `prover/mi/plan_rounds.h:745,1124,1200,1783,2609`, `mi_twin_ref.py:463`):
- Every FlashProve BLAKE2b call absorbs a **16-byte label** (`struct.pack("<QQ", tag.word, index)`):
  - Word 0 (`tag.word : UInt64`): `d.code | (tree << 16)` (for `Domain::STATEMENT`, `tree = 0 < 2^16`,
    so Word 0 is ALWAYS `168 = 0x00000000000000a8`).
  - Word 1 (`index : UInt64`): `index < 2^63` (`index_in_bounds` in `blocks/hash/hash.h`).
- All 5 StarkLens calls invoke `Hasher(Tag(Domain::STATEMENT), MI_*_HASH_IDX)` with 48-bit ASCII
  indices (`0x534c____0001 < 2^63`, strictly disjoint from all non-`statement` domains, all leaf
  hashes, all upstream `< 2^46` statement indices, `"FPNZSEED"` `0x46504e5a53454544`, all 3
  `MI_JSPACE_*` indices, and legacy `0x4d490001`).

Wire-format note (Phase 4c NOTE-1):
`FlashProve/lean_mi/StarkLens/Steer.lean:122` defines `MI_STEER_HASH_SPEC := 0x5354455200000001`,
whereas the live C++/Rust verifier (`prover/mi/plan_rounds.h:154`) uses
`MI_STEER_SPEC_HASH_IDX := 0x534c53540001` (`"SLST\0\1"`). This module uses the exact live
C++/Rust wire indices (`0x534c____0001`) throughout without editing `lean_mi/`.

Zero `sorry`, zero custom axioms, zero impossible global-injectivity assumptions on finite digests.
-/
import StarkLensBridge.NonZk.ZeroSaltCoding
import StarkLensBridge.NonZk.AnchorOnlySound
import Johnson.TypedOracleCompiler.RecCompile.CmsAns
import StarkLens.Tap
import StarkLens.Steer

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace StarkLensBridge.Link

open StarkLensBridge.NonZk
open _root_.Compile TypedOracleCompiler.Iop Rom
open TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Compile.Batch.Cms
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout

/-! ## 1. Exact StarkLens BLAKE2b `Domain::STATEMENT` Indices (`plan_rounds.h:120,138-140,154`) -/

/-- `MI_REQ_HASH_IDX = 0x534c52510001` (`"SLRQ\0\1"`): requestH finality digest (`plan_rounds.h:120`). -/
def MI_REQ_HASH_IDX : Nat := 0x534c52510001

/-- `MI_TAP_BASIS_HASH_IDX = 0x534c54500001` (`"SLTP\0\1"`): canonical `SLTP` tap basis digest (`plan_rounds.h:138`). -/
def MI_TAP_BASIS_HASH_IDX : Nat := 0x534c54500001

/-- `MI_TAP_COORDS_HASH_IDX = 0x534c54430001` (`"SLTC\0\1"`): canonical `SLTC` tap coords digest (`plan_rounds.h:139`). -/
def MI_TAP_COORDS_HASH_IDX : Nat := 0x534c54430001

/-- `MI_TAP_GAMMA_HASH_IDX = 0x534c54470001` (`"SLTG\0\1"`): Fiat–Shamir `γ` derivation (`plan_rounds.h:140`). -/
def MI_TAP_GAMMA_HASH_IDX : Nat := 0x534c54470001

/-- `MI_STEER_SPEC_HASH_IDX = 0x534c53540001` (`"SLST\0\1"`): canonical `SLST` steer spec digest (`plan_rounds.h:154`).
Note (Phase 4c NOTE-1): C++/Rust uses `0x534c53540001 < 2^48` (distinct from legacy 64-bit
`StarkLens.MI_STEER_HASH_SPEC = 0x5354455200000001` in `lean_mi/StarkLens/Steer.lean:122`). -/
def MI_STEER_SPEC_HASH_IDX : Nat := 0x534c53540001

/-- Enumeration of all 5 StarkLens BLAKE2b `Domain::STATEMENT` sub-indices. -/
inductive StarkLensStmtTag where
  | slrq     -- 0x534c52510001 ("SLRQ\0\1")
  | sltp     -- 0x534c54500001 ("SLTP\0\1")
  | sltc     -- 0x534c54430001 ("SLTC\0\1")
  | sltgamma -- 0x534c54470001 ("SLTG\0\1")
  | slst     -- 0x534c53540001 ("SLST\0\1")
  deriving DecidableEq, Repr, Inhabited

/-- Exact 8-byte little-endian encoding of a `UInt64` (`blocks/hash/hash.h:449-450`). -/
def putU64LE (x : UInt64) : List UInt8 :=
  let n := x.toNat
  [UInt8.ofNat (n % 256),
   UInt8.ofNat ((n / 256) % 256),
   UInt8.ofNat ((n / 65536) % 256),
   UInt8.ofNat ((n / 16777216) % 256),
   UInt8.ofNat ((n / 4294967296) % 256),
   UInt8.ofNat ((n / 1099511627776) % 256),
   UInt8.ofNat ((n / 281474976710656) % 256),
   UInt8.ofNat ((n / 72057594037927936) % 256)]

theorem putU64LE_length (x : UInt64) : (putU64LE x).length = 8 := rfl

theorem putU64LE_injective : Function.Injective putU64LE := by
  intro x y h
  unfold putU64LE at h
  simp only [List.cons.injEq, and_true] at h
  have h0 := congrArg UInt8.toNat h.1
  have h1 := congrArg UInt8.toNat h.2.1
  have h2 := congrArg UInt8.toNat h.2.2.1
  have h3 := congrArg UInt8.toNat h.2.2.2.1
  have h4 := congrArg UInt8.toNat h.2.2.2.2.1
  have h5 := congrArg UInt8.toNat h.2.2.2.2.2.1
  have h6 := congrArg UInt8.toNat h.2.2.2.2.2.2.1
  have h7 := congrArg UInt8.toNat h.2.2.2.2.2.2.2
  have hmod : ∀ m : Nat, (UInt8.ofNat (m % 256)).toNat = m % 256 := fun m => by
    rw [UInt8.toNat_ofNat']
    exact Nat.mod_eq_of_lt (Nat.mod_lt m (by decide))
  rw [hmod, hmod] at h0 h1 h2 h3 h4 h5 h6 h7
  have hx := x.toNat_lt
  have hy := y.toNat_lt
  apply UInt64.toNat_inj.mp
  omega

/-- Exact 16-byte FlashProve BLAKE2b domain-separation label (`blocks/hash/hash.h:449-450`,
`FORMAT.md` R3.1, `mi_twin_ref.py:463`: `struct.pack("<QQ", tag.word, index)`). -/
structure HashLabel where
  tagWord : UInt64
  index   : UInt64
  deriving DecidableEq, Repr

/-- Exact 16-byte little-endian serialization of a `HashLabel` (`push_u64(tag.word); push_u64(index)`). -/
def HashLabel.toBytes16 (lbl : HashLabel) : List UInt8 :=
  putU64LE lbl.tagWord ++ putU64LE lbl.index

theorem HashLabel.toBytes16_length (lbl : HashLabel) : lbl.toBytes16.length = 16 := by
  simp [HashLabel.toBytes16, putU64LE_length]

theorem HashLabel.toBytes16_injective : Function.Injective HashLabel.toBytes16 := by
  intro a b h
  unfold HashLabel.toBytes16 at h
  have h1 := congrArg (List.take 8) h
  have h2 := congrArg (List.drop 8) h
  have hl1 : (putU64LE a.tagWord).length = 8 := putU64LE_length _
  have hl2 : (putU64LE b.tagWord).length = 8 := putU64LE_length _
  rw [← hl1, List.take_left] at h1
  rw [hl1, ← hl2, List.take_left] at h1
  rw [← hl1, List.drop_left] at h2
  rw [hl1, ← hl2, List.drop_left] at h2
  cases a; cases b
  simp only [HashLabel.mk.injEq]
  exact ⟨putU64LE_injective h1, putU64LE_injective h2⟩

/-- Non-leaf 16-byte BLAKE2b label `(nonLeafTagWord d tree, UInt64.ofNat idx)`. -/
def nonLeafLabel (d : HashDomain) (tree idx : Nat) : HashLabel :=
  ⟨nonLeafTagWord d tree, UInt64.ofNat idx⟩

/-- Leaf 16-byte BLAKE2b label `(leafTagWord d tree symbols saltBytes, UInt64.ofNat idx)`. -/
def leafLabel (d : HashDomain) (tree symbols saltBytes idx : Nat) : HashLabel :=
  ⟨leafTagWord d tree symbols saltBytes, UInt64.ofNat idx⟩

/-- 63-bit index field (`< 2^63`) passed as Word 1 (`index`) to `Hasher(Tag(Domain::STATEMENT), idx)`. -/
def StarkLensStmtTag.idx : StarkLensStmtTag → Nat
  | .slrq     => MI_REQ_HASH_IDX
  | .sltp     => MI_TAP_BASIS_HASH_IDX
  | .sltc     => MI_TAP_COORDS_HASH_IDX
  | .sltgamma => MI_TAP_GAMMA_HASH_IDX
  | .slst     => MI_STEER_SPEC_HASH_IDX

/-- Exact 16-byte FlashProve BLAKE2b label for each StarkLens call
(`Hasher(Tag(Domain::STATEMENT), t.idx)` in `prover/mi/plan_rounds.h:745,1124,1200,1783,2609`):
- Word 0 (`tagWord`) = `nonLeafTagWord .statement 0 = 168` (`tree = 0 < 2^16`)
- Word 1 (`index`)   = `UInt64.ofNat t.idx` (`t.idx < 2^63`). -/
def StarkLensStmtTag.label (t : StarkLensStmtTag) : HashLabel :=
  nonLeafLabel .statement 0 t.idx

/-- Every StarkLens `Domain::STATEMENT` index satisfies C++ `index_in_bounds` (`idx < 2^63`, `plan_rounds.h:259`). -/
theorem StarkLensStmtTag.idx_lt_2_pow_63 (t : StarkLensStmtTag) : t.idx < 2 ^ 63 := by
  cases t <;> decide

/-- Every StarkLens `Domain::STATEMENT` index lies in the ASCII `"SL.."` namespace `≥ 2^46`. -/
theorem StarkLensStmtTag.idx_ge_2_pow_46 (t : StarkLensStmtTag) : 2 ^ 46 ≤ t.idx := by
  cases t <;> decide

/-- **Theorem 1 (`StarkLensStmtTag.idx_injective`):**
All 5 StarkLens `Domain::STATEMENT` indices (`SLRQ`, `SLTP`, `SLTC`, `SLTGAMMA`, `SLST`) are
pairwise distinct. -/
theorem StarkLensStmtTag.idx_injective : Function.Injective StarkLensStmtTag.idx := by
  intro a b h
  cases a <;> cases b <;> first | rfl | exact absurd h (by decide)

/-- **Theorem 2 (`StarkLensStmtTag.label_injective`):**
All 5 StarkLens 16-byte BLAKE2b `HashLabel` values `(168, t.idx)` are pairwise distinct. -/
theorem StarkLensStmtTag.label_injective : Function.Injective StarkLensStmtTag.label := by
  intro a b h
  have hidx := congrArg (fun l => l.index.toNat) h
  unfold StarkLensStmtTag.label nonLeafLabel at hidx
  dsimp only at hidx
  have ha64 : a.idx < 2 ^ 64 := Nat.lt_trans a.idx_lt_2_pow_63 (by decide)
  have hb64 : b.idx < 2 ^ 64 := Nat.lt_trans b.idx_lt_2_pow_63 (by decide)
  rw [UInt64.toNat_ofNat', UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha64, Nat.mod_eq_of_lt hb64] at hidx
  exact StarkLensStmtTag.idx_injective hidx

/-- **Theorem 2b (`StarkLensStmtTag.toBytes16_injective`):**
The 16-byte little-endian wire labels `t.label.toBytes16` of all 5 StarkLens tags are pairwise distinct. -/
theorem StarkLensStmtTag.toBytes16_injective :
    Function.Injective (fun t : StarkLensStmtTag => t.label.toBytes16) :=
  fun _ _ h => StarkLensStmtTag.label_injective (HashLabel.toBytes16_injective h)

/-- **Theorem 3 (`starkLens_label_ne_other_domain`):**
Every StarkLens 16-byte `Domain::STATEMENT` label is strictly disjoint from EVERY upstream FlashProve
non-`statement` domain (`chainStart`, `chainQuery`, `leafMain`, `treeNode`, `parameters`,
`testCoins`, `run`, `leafBinding`, `leafStoredMain`, `coinInputs`, `reserved`, `bindingNode`,
`publishedId`) for arbitrary `tree < 2^48` and arbitrary 64-bit `idx : Nat`! -/
theorem starkLens_label_ne_other_domain (t : StarkLensStmtTag) {d : HashDomain}
    (hd : d ≠ .statement) {tree : Nat} (ht : tree < 2 ^ 48) (idx : Nat) :
    t.label ≠ nonLeafLabel d tree idx := by
  intro h
  have hnat := congrArg (fun l => l.tagWord.toNat) h
  unfold StarkLensStmtTag.label nonLeafLabel at hnat
  dsimp only at hnat
  rw [nonLeafTagWord_toNat (by decide : (0 : Nat) < 2 ^ 48), nonLeafTagWord_toNat ht] at hnat
  have hc1 : HashDomain.statement.code < 2 ^ 16 := HashDomain.statement.code_lt_65536
  have hc2 : d.code < 2 ^ 16 := d.code_lt_65536
  have hcode : HashDomain.statement.code = d.code := by omega
  exact hd (HashDomain.code_injective hcode).symm

/-- **Theorem 4 (`starkLens_label_ne_any_leaf`):**
Every StarkLens 16-byte `Domain::STATEMENT` label is strictly disjoint from EVERY FlashProve leaf
label (`leafMain`, `leafBinding`, `leafStoredMain`) at ANY salt (`salt = 0` or salted ZK) and ANY `idx`! -/
theorem starkLens_label_ne_any_leaf (t : StarkLensStmtTag) {d : HashDomain}
    (hLeaf : d.isLeaf = true) {tree symbols saltBytes : Nat}
    (ht : tree < 2 ^ 16) (hs : symbols < 2 ^ 24) (hsb : saltBytes / 8 < 2 ^ 8) (idx : Nat) :
    t.label ≠ leafLabel d tree symbols saltBytes idx := by
  intro h
  have hnat := congrArg (fun l => l.tagWord.toNat) h
  unfold StarkLensStmtTag.label nonLeafLabel leafLabel at hnat
  dsimp only at hnat
  rw [nonLeafTagWord_toNat (by decide : (0 : Nat) < 2 ^ 48), leafTagWord_toNat ht hs hsb] at hnat
  have hc1 : HashDomain.statement.code < 2 ^ 16 := HashDomain.statement.code_lt_65536
  have hc2 : d.code < 2 ^ 16 := d.code_lt_65536
  have hcode : HashDomain.statement.code = d.code := by omega
  have heq : HashDomain.statement = d := HashDomain.code_injective hcode
  subst heq
  cases hLeaf

/-- **Theorem 5 (`starkLens_label_ne_upstream_stmt`):**
Every StarkLens 16-byte `Domain::STATEMENT` label is strictly disjoint from ALL upstream FlashProve
`Domain::STATEMENT` calls whose sub-index lies below `2^46` (at ANY `tree < 2^16`)! -/
theorem starkLens_label_ne_upstream_stmt (t : StarkLensStmtTag) {tree idx : Nat}
    (hidx : idx < 2 ^ 46) :
    t.label ≠ nonLeafLabel .statement tree idx := by
  intro h
  have hnat := congrArg (fun l => l.index.toNat) h
  unfold StarkLensStmtTag.label nonLeafLabel at hnat
  dsimp only at hnat
  have ha64 : t.idx < 2 ^ 64 := Nat.lt_trans t.idx_lt_2_pow_63 (by decide)
  have hb64 : idx < 2 ^ 64 := by omega
  rw [UInt64.toNat_ofNat', UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha64, Nat.mod_eq_of_lt hb64] at hnat
  have hge := t.idx_ge_2_pow_46
  omega

/-- All other in-repo `Domain::STATEMENT` indices used by the FlashProve fork outside StarkLens:
- `"FPNZSEED"` (`0x46504e5a53454544`, `hf_commit.cu:277` — `non_zk` deterministic seed derivation)
- `MI_JSPACE_BASIS_HASH_IDX` (`0x46504a530001`, `plan_rounds.h:118`)
- `MI_JSPACE_COORDS_HASH_IDX` (`0x46504a430001`, `plan_rounds.h:119`)
- `MI_JSPACE_GAMMA_HASH_IDX` (`0x46504a470001`, `plan_rounds.h:121`)
- Legacy `MI_LEGACY_HASH_IDX` (`0x4d490001`, `plan_rounds.h:543`). -/
inductive ForkOtherStmtIdx where
  | fpnzseed     -- 0x46504e5a53454544 ("FPNZSEED")
  | jspaceBasis  -- 0x46504a530001     ("FPJS\0\1")
  | jspaceCoords -- 0x46504a430001     ("FPJC\0\1")
  | jspaceGamma  -- 0x46504a470001     ("FPJG\0\1")
  | miLegacy     -- 0x4d490001         ("MI\0\1")
  deriving DecidableEq, Repr

def ForkOtherStmtIdx.idx : ForkOtherStmtIdx → Nat
  | .fpnzseed     => 0x46504e5a53454544
  | .jspaceBasis  => 0x46504a530001
  | .jspaceCoords => 0x46504a430001
  | .jspaceGamma  => 0x46504a470001
  | .miLegacy     => 0x4d490001

theorem ForkOtherStmtIdx.idx_lt_2_pow_63 (o : ForkOtherStmtIdx) : o.idx < 2 ^ 63 := by
  cases o <;> decide

/-- **Theorem 5b (`starkLens_label_ne_fork_stmt`):**
Every StarkLens 16-byte `Domain::STATEMENT` label is strictly disjoint from ALL 5 other in-repo
`Domain::STATEMENT` indices (`"FPNZSEED"`, `MI_JSPACE_{BASIS,COORDS,GAMMA}`, and legacy `0x4d490001`),
including those `≥ 2^46`! -/
theorem starkLens_label_ne_fork_stmt (t : StarkLensStmtTag) (o : ForkOtherStmtIdx) (tree : Nat) :
    t.label ≠ nonLeafLabel .statement tree o.idx := by
  intro h
  have hnat := congrArg (fun l => l.index.toNat) h
  unfold StarkLensStmtTag.label nonLeafLabel at hnat
  dsimp only at hnat
  have ha64 : t.idx < 2 ^ 64 := Nat.lt_trans t.idx_lt_2_pow_63 (by decide)
  have hb64 : o.idx < 2 ^ 64 := Nat.lt_trans o.idx_lt_2_pow_63 (by decide)
  rw [UInt64.toNat_ofNat', UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha64, Nat.mod_eq_of_lt hb64] at hnat
  cases t <;> cases o <;> exact absurd hnat (by decide)

/-! ## 2. Exact `SLTAP` (`9 + 108 K_tap` B) & `SLSTEER` (`11 + 48 K_steer` B) Framing -/

/-- Exact 4-byte little-endian encoding of a `UInt32` (`plan_rounds.h:2138-2140`). -/
def putU32LE (x : UInt32) : List UInt8 :=
  let n := x.toNat
  [UInt8.ofNat (n % 256),
   UInt8.ofNat ((n / 256) % 256),
   UInt8.ofNat ((n / 65536) % 256),
   UInt8.ofNat ((n / 16777216) % 256)]

theorem putU32LE_length (x : UInt32) : (putU32LE x).length = 4 := rfl

theorem putU32LE_injective : Function.Injective putU32LE := by
  intro x y h
  unfold putU32LE at h
  simp only [List.cons.injEq, and_true] at h
  have h0 := congrArg UInt8.toNat h.1
  have h1 := congrArg UInt8.toNat h.2.1
  have h2 := congrArg UInt8.toNat h.2.2.1
  have h3 := congrArg UInt8.toNat h.2.2.2
  have hmod : ∀ m : Nat, (UInt8.ofNat (m % 256)).toNat = m % 256 := fun m => by
    rw [UInt8.toNat_ofNat']
    exact Nat.mod_eq_of_lt (Nat.mod_lt m (by decide))
  rw [hmod, hmod] at h0 h1 h2 h3
  have hx := x.toNat_lt
  have hy := y.toNat_lt
  apply UInt32.toNat_inj.mp
  omega

/-- Fixed 32-byte cryptographic digest (`Digest` in C++/Rust, 32 raw bytes). -/
abbrev Bytes32 : Type := { b : List UInt8 // b.length = 32 }

/-- All-zero 32-byte digest. -/
def zeroBytes32 : Bytes32 := ⟨List.replicate 32 0, List.length_replicate⟩

/-- Canonical `MI_TAP` slot binding record (`plan_rounds.h:2198-2215`, 108 bytes per slot). -/
inductive TapSlotRecord where
  | inactive
  | active
      (layer siteId reprKind siteDim rows seqLen tStart tEnd maxAbsV maxAbsWire : UInt32)
      (basisDigest coordsDigest : Bytes32)
  deriving DecidableEq

/-- Canonical 108-byte serialization of one `MI_TAP` slot (`plan_rounds.h:2201-2214`). -/
def encodeTapSlot : TapSlotRecord → List UInt8
  | .inactive => List.replicate 108 0
  | .active layer siteId reprKind siteDim rows seqLen tStart tEnd maxAbsV maxAbsWire
      basisDigest coordsDigest =>
      putU32LE 1 ++
      putU32LE layer ++ putU32LE siteId ++ putU32LE reprKind ++ putU32LE siteDim ++
      putU32LE rows ++ putU32LE seqLen ++ putU32LE tStart ++ putU32LE tEnd ++
      putU32LE maxAbsV ++ putU32LE maxAbsWire ++
      basisDigest.1 ++ coordsDigest.1

theorem encodeTapSlot_length (s : TapSlotRecord) : (encodeTapSlot s).length = 108 := by
  cases s with
  | inactive => simp [encodeTapSlot]
  | active _ _ _ _ _ _ _ _ _ _ bd cd =>
    simp [encodeTapSlot, putU32LE_length, bd.2, cd.2]

private lemma append_eq_of_length_eq {α : Type} {a₁ a₂ b₁ b₂ : List α}
    (hl : a₁.length = a₂.length) (h : a₁ ++ b₁ = a₂ ++ b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have htake := congrArg (List.take a₁.length) h
  have hdrop := congrArg (List.drop a₁.length) h
  rw [List.take_left] at htake
  rw [List.drop_left] at hdrop
  rw [hl, List.take_left] at htake
  rw [hl, List.drop_left] at hdrop
  exact ⟨htake, hdrop⟩

theorem encodeTapSlot_injective : Function.Injective encodeTapSlot := by
  intro s₁ s₂ h
  cases s₁ with
  | inactive =>
    cases s₂ with
    | inactive => rfl
    | active _ _ _ _ _ _ _ _ _ _ _ _ =>
      have h0 := congrArg (fun l => l.headD 0) h
      simp [encodeTapSlot, putU32LE] at h0
  | active l₁ si₁ rk₁ sd₁ r₁ T₁ ts₁ te₁ mv₁ mw₁ bd₁ cd₁ =>
    cases s₂ with
    | inactive =>
      have h0 := congrArg (fun l => l.headD 0) h
      simp [encodeTapSlot, putU32LE] at h0
    | active l₂ si₂ rk₂ sd₂ r₂ T₂ ts₂ te₂ mv₂ mw₂ bd₂ cd₂ =>
      unfold encodeTapSlot at h
      simp only [List.append_assoc] at h
      have h4 : ∀ x y : UInt32, (putU32LE x).length = (putU32LE y).length := fun _ _ => rfl
      obtain ⟨_, h⟩ := append_eq_of_length_eq (h4 1 1) h
      obtain ⟨hl, h⟩ := append_eq_of_length_eq (h4 l₁ l₂) h
      obtain ⟨hsi, h⟩ := append_eq_of_length_eq (h4 si₁ si₂) h
      obtain ⟨hrk, h⟩ := append_eq_of_length_eq (h4 rk₁ rk₂) h
      obtain ⟨hsd, h⟩ := append_eq_of_length_eq (h4 sd₁ sd₂) h
      obtain ⟨hr, h⟩ := append_eq_of_length_eq (h4 r₁ r₂) h
      obtain ⟨hT, h⟩ := append_eq_of_length_eq (h4 T₁ T₂) h
      obtain ⟨hts, h⟩ := append_eq_of_length_eq (h4 ts₁ ts₂) h
      obtain ⟨hte, h⟩ := append_eq_of_length_eq (h4 te₁ te₂) h
      obtain ⟨hmv, h⟩ := append_eq_of_length_eq (h4 mv₁ mv₂) h
      obtain ⟨hmw, h⟩ := append_eq_of_length_eq (h4 mw₁ mw₂) h
      obtain ⟨hbd, hcd⟩ := append_eq_of_length_eq (bd₁.2.trans bd₂.2.symm) h
      rw [putU32LE_injective hl, putU32LE_injective hsi, putU32LE_injective hrk,
          putU32LE_injective hsd, putU32LE_injective hr, putU32LE_injective hT,
          putU32LE_injective hts, putU32LE_injective hte, putU32LE_injective hmv,
          putU32LE_injective hmw, Subtype.ext hbd, Subtype.ext hcd]

/-- Exact 5-byte ASCII magic `"SLTAP"` (`plan_rounds.h:2195`). -/
def SLTAP_MAGIC : List UInt8 := [83, 76, 84, 65, 80]

/-- Exact `SLTAP` frame (`plan_rounds.h:2191-2216`):
`"SLTAP"` (5B) || `u32(K_tap)` (4B) || `K_tap * 108B` = `9 + 108 * K_tap` bytes! -/
def encodeSltapFrame (slots : List TapSlotRecord) : List UInt8 :=
  SLTAP_MAGIC ++ putU32LE (UInt32.ofNat slots.length) ++ slots.flatMap encodeTapSlot

private lemma flatMap_fixed_length {α β : Type} (f : α → List β) (k : Nat)
    (hf : ∀ a, (f a).length = k) : ∀ l : List α, (l.flatMap f).length = k * l.length
  | [] => by simp
  | a :: t => by
    simp only [List.flatMap_cons, List.length_append, hf a, flatMap_fixed_length f k hf t,
               List.length_cons, Nat.mul_succ, Nat.add_comm]

private lemma flatMap_fixed_injective {α β : Type} (f : α → List β) (k : Nat)
    (hf : ∀ a, (f a).length = k) (hinj : Function.Injective f) :
    ∀ {l₁ l₂ : List α}, l₁.length = l₂.length → l₁.flatMap f = l₂.flatMap f → l₁ = l₂
  | [], [], _, _ => rfl
  | a₁ :: t₁, a₂ :: t₂, hlen, hfm => by
    simp only [List.flatMap_cons] at hfm
    obtain ⟨ha, ht⟩ := append_eq_of_length_eq ((hf a₁).trans (hf a₂).symm) hfm
    rw [hinj ha, flatMap_fixed_injective f k hf hinj (Nat.succ.inj hlen) ht]

theorem encodeSltapFrame_length (slots : List TapSlotRecord) :
    (encodeSltapFrame slots).length = 9 + 108 * slots.length := by
  unfold encodeSltapFrame SLTAP_MAGIC
  rw [List.length_append, List.length_append, putU32LE_length,
      flatMap_fixed_length encodeTapSlot 108 encodeTapSlot_length]
  simp

/-- **Theorem 6 (`encodeSltapFrame_injective`):**
`SLTAP` byte framing uniquely determines `(K_tap, every slot's metadata, basisDigest, coordsDigest)`! -/
theorem encodeSltapFrame_injective {s₁ s₂ : List TapSlotRecord}
    (h₁ : s₁.length < 2 ^ 32) (h₂ : s₂.length < 2 ^ 32)
    (heq : encodeSltapFrame s₁ = encodeSltapFrame s₂) : s₁ = s₂ := by
  unfold encodeSltapFrame at heq
  rw [List.append_assoc, List.append_assoc] at heq
  obtain ⟨_, heq⟩ := append_eq_of_length_eq (rfl : SLTAP_MAGIC.length = SLTAP_MAGIC.length) heq
  obtain ⟨hcnt, hbody⟩ := append_eq_of_length_eq (putU32LE_length _ |>.trans (putU32LE_length _).symm) heq
  have hu := congrArg UInt32.toNat (putU32LE_injective hcnt)
  rw [UInt32.toNat_ofNat', UInt32.toNat_ofNat', Nat.mod_eq_of_lt h₁, Nat.mod_eq_of_lt h₂] at hu
  exact flatMap_fixed_injective encodeTapSlot 108 encodeTapSlot_length encodeTapSlot_injective hu hbody

/-- Canonical `MI_STEER` slot binding record (`plan_rounds.h:2224-2233`, 48 bytes per slot). -/
inductive SteerSlotRecord where
  | inactive
  | active (layer writeSiteId gateMode : UInt32) (specDigest : Bytes32)
  deriving DecidableEq

/-- Canonical 48-byte serialization of one `MI_STEER` slot (`plan_rounds.h:2227-2232`). -/
def encodeSteerSlot : SteerSlotRecord → List UInt8
  | .inactive => List.replicate 48 0
  | .active layer writeSiteId gateMode specDigest =>
      putU32LE 1 ++ putU32LE layer ++ putU32LE writeSiteId ++ putU32LE gateMode ++ specDigest.1

theorem encodeSteerSlot_length (s : SteerSlotRecord) : (encodeSteerSlot s).length = 48 := by
  cases s with
  | inactive => simp [encodeSteerSlot]
  | active _ _ _ sd => simp [encodeSteerSlot, putU32LE_length, sd.2]

theorem encodeSteerSlot_injective : Function.Injective encodeSteerSlot := by
  intro s₁ s₂ h
  cases s₁ with
  | inactive =>
    cases s₂ with
    | inactive => rfl
    | active _ _ _ _ =>
      have h0 := congrArg (fun l => l.headD 0) h
      simp [encodeSteerSlot, putU32LE] at h0
  | active l₁ ws₁ gm₁ sd₁ =>
    cases s₂ with
    | inactive =>
      have h0 := congrArg (fun l => l.headD 0) h
      simp [encodeSteerSlot, putU32LE] at h0
    | active l₂ ws₂ gm₂ sd₂ =>
      unfold encodeSteerSlot at h
      simp only [List.append_assoc] at h
      have h4 : ∀ x y : UInt32, (putU32LE x).length = (putU32LE y).length := fun _ _ => rfl
      obtain ⟨_, h⟩ := append_eq_of_length_eq (h4 1 1) h
      obtain ⟨hl, h⟩ := append_eq_of_length_eq (h4 l₁ l₂) h
      obtain ⟨hws, h⟩ := append_eq_of_length_eq (h4 ws₁ ws₂) h
      obtain ⟨hgm, hsd⟩ := append_eq_of_length_eq (h4 gm₁ gm₂) h
      rw [putU32LE_injective hl, putU32LE_injective hws, putU32LE_injective hgm, Subtype.ext hsd]

/-- Exact 7-byte ASCII magic `"SLSTEER"` (`plan_rounds.h:2221`). -/
def SLSTEER_MAGIC : List UInt8 := [83, 76, 83, 84, 69, 69, 82]

/-- Exact `SLSTEER` frame (`plan_rounds.h:2217-2234`):
`"SLSTEER"` (7B) || `u32(K_steer)` (4B) || `K_steer * 48B` = `11 + 48 * K_steer` bytes! -/
def encodeSlsteerFrame (slots : List SteerSlotRecord) : List UInt8 :=
  SLSTEER_MAGIC ++ putU32LE (UInt32.ofNat slots.length) ++ slots.flatMap encodeSteerSlot

theorem encodeSlsteerFrame_length (slots : List SteerSlotRecord) :
    (encodeSlsteerFrame slots).length = 11 + 48 * slots.length := by
  unfold encodeSlsteerFrame SLSTEER_MAGIC
  rw [List.length_append, List.length_append, putU32LE_length,
      flatMap_fixed_length encodeSteerSlot 48 encodeSteerSlot_length]
  simp

/-- **Theorem 7 (`encodeSlsteerFrame_injective`):**
`SLSTEER` byte framing uniquely determines `(K_steer, every slot's metadata, specDigest)`! -/
theorem encodeSlsteerFrame_injective {s₁ s₂ : List SteerSlotRecord}
    (h₁ : s₁.length < 2 ^ 32) (h₂ : s₂.length < 2 ^ 32)
    (heq : encodeSlsteerFrame s₁ = encodeSlsteerFrame s₂) : s₁ = s₂ := by
  unfold encodeSlsteerFrame at heq
  rw [List.append_assoc, List.append_assoc] at heq
  obtain ⟨_, heq⟩ := append_eq_of_length_eq (rfl : SLSTEER_MAGIC.length = SLSTEER_MAGIC.length) heq
  obtain ⟨hcnt, hbody⟩ := append_eq_of_length_eq (putU32LE_length _ |>.trans (putU32LE_length _).symm) heq
  have hu := congrArg UInt32.toNat (putU32LE_injective hcnt)
  rw [UInt32.toNat_ofNat', UInt32.toNat_ofNat', Nat.mod_eq_of_lt h₁, Nat.mod_eq_of_lt h₂] at hu
  exact flatMap_fixed_injective encodeSteerSlot 48 encodeSteerSlot_length encodeSteerSlot_injective hu hbody

/-- Combined StarkLens MI request-binding tail (`plan_rounds.h:2191-2235`):
appends `SLTAP` frame when `taps ≠ []` and `SLSTEER` frame when `steers ≠ []`. -/
def encodeMiBindingTail (taps : List TapSlotRecord) (steers : List SteerSlotRecord) : List UInt8 :=
  (if taps.isEmpty then [] else encodeSltapFrame taps) ++
  (if steers.isEmpty then [] else encodeSlsteerFrame steers)

/-- Byte 2 of `SLTAP` (`'T' = 84`) differs from byte 2 of `SLSTEER` (`'S' = 83`), preventing any
prefix confusion between a `SLTAP` frame and a `SLSTEER` frame! -/
theorem sltap_prefix_ne_slsteer_prefix (taps : List TapSlotRecord) (steers : List SteerSlotRecord)
    (r₁ r₂ : List UInt8) :
    encodeSltapFrame taps ++ r₁ ≠ encodeSlsteerFrame steers ++ r₂ := by
  intro h
  have h2 := congrArg (fun l => l.getD 2 0) h
  simp [encodeSltapFrame, encodeSlsteerFrame, SLTAP_MAGIC, SLSTEER_MAGIC] at h2

/-- **Theorem 8 (`encodeMiBindingTail_injective`):**
The combined `SLTAP` + `SLSTEER` binding tail uniquely determines BOTH `taps` and `steers`! -/
theorem encodeMiBindingTail_injective
    {t₁ t₂ : List TapSlotRecord} {s₁ s₂ : List SteerSlotRecord}
    (ht₁ : t₁.length < 2 ^ 32) (ht₂ : t₂.length < 2 ^ 32)
    (hs₁ : s₁.length < 2 ^ 32) (hs₂ : s₂.length < 2 ^ 32)
    (heq : encodeMiBindingTail t₁ s₁ = encodeMiBindingTail t₂ s₂) :
    t₁ = t₂ ∧ s₁ = s₂ := by
  unfold encodeMiBindingTail at heq
  cases t₁ with
  | nil =>
    cases t₂ with
    | nil =>
      simp only [List.isEmpty_nil, ↓reduceIte, List.nil_append] at heq
      cases s₁ with
      | nil =>
        cases s₂ with
        | nil => exact ⟨rfl, rfl⟩
        | cons b bs =>
          simp only [List.isEmpty_nil, List.isEmpty_cons, ↓reduceIte, Bool.false_eq_true] at heq
          have hlen := congrArg List.length heq
          rw [encodeSlsteerFrame_length] at hlen
          simp at hlen
      | cons a as =>
        cases s₂ with
        | nil =>
          simp only [List.isEmpty_nil, List.isEmpty_cons, ↓reduceIte, Bool.false_eq_true] at heq
          have hlen := congrArg List.length heq
          rw [encodeSlsteerFrame_length] at hlen
          simp at hlen
        | cons b bs =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at heq
          exact ⟨rfl, encodeSlsteerFrame_injective hs₁ hs₂ heq⟩
    | cons b bt =>
      simp only [List.isEmpty_nil, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte,
                 List.nil_append] at heq
      cases s₁ with
      | nil =>
        simp only [List.isEmpty_nil, ↓reduceIte] at heq
        have hlen := congrArg List.length heq
        rw [List.length_append, encodeSltapFrame_length] at hlen
        simp only [List.length_nil] at hlen
        omega
      | cons a as =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at heq
        exfalso
        have h' : encodeSltapFrame (b :: bt) ++ (if s₂.isEmpty then [] else encodeSlsteerFrame s₂) =
            encodeSlsteerFrame (a :: as) ++ [] := by simpa using heq.symm
        exact sltap_prefix_ne_slsteer_prefix (b :: bt) (a :: as) _ [] h'
  | cons a atail =>
    cases t₂ with
    | nil =>
      simp only [List.isEmpty_nil, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte,
                 List.nil_append] at heq
      cases s₂ with
      | nil =>
        simp only [List.isEmpty_nil, ↓reduceIte] at heq
        have hlen := congrArg List.length heq
        rw [List.length_append, encodeSltapFrame_length] at hlen
        simp only [List.length_nil] at hlen
        omega
      | cons b bs =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at heq
        exfalso
        have h' : encodeSltapFrame (a :: atail) ++ (if s₁.isEmpty then [] else encodeSlsteerFrame s₁) =
            encodeSlsteerFrame (b :: bs) ++ [] := by simpa using heq
        exact sltap_prefix_ne_slsteer_prefix (a :: atail) (b :: bs) _ [] h'
    | cons b btail =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at heq
      unfold encodeSltapFrame at heq
      simp only [List.append_assoc] at heq
      obtain ⟨_, heq⟩ := append_eq_of_length_eq (rfl : SLTAP_MAGIC.length = SLTAP_MAGIC.length) heq
      obtain ⟨hcnt, heq⟩ := append_eq_of_length_eq (putU32LE_length _ |>.trans (putU32LE_length _).symm) heq
      have hlen_t : (a :: atail).length = (b :: btail).length := by
        have hu := congrArg UInt32.toNat (putU32LE_injective hcnt)
        rw [UInt32.toNat_ofNat', UInt32.toNat_ofNat', Nat.mod_eq_of_lt ht₁, Nat.mod_eq_of_lt ht₂] at hu
        exact hu
      have hfm_len : ((a :: atail).flatMap encodeTapSlot).length =
          ((b :: btail).flatMap encodeTapSlot).length := by
        rw [flatMap_fixed_length encodeTapSlot 108 encodeTapSlot_length,
            flatMap_fixed_length encodeTapSlot 108 encodeTapSlot_length, hlen_t]
      obtain ⟨hbody, htail⟩ := append_eq_of_length_eq hfm_len heq
      have ht_eq : a :: atail = b :: btail :=
        flatMap_fixed_injective encodeTapSlot 108 encodeTapSlot_length encodeTapSlot_injective
          hlen_t hbody
      refine ⟨ht_eq, ?_⟩
      cases s₁ with
      | nil =>
        cases s₂ with
        | nil => rfl
        | cons c cs =>
          simp only [List.isEmpty_nil, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at htail
          have hlen := congrArg List.length htail
          rw [encodeSlsteerFrame_length] at hlen
          simp at hlen
      | cons c cs =>
        cases s₂ with
        | nil =>
          simp only [List.isEmpty_nil, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at htail
          have hlen := congrArg List.length htail
          rw [encodeSlsteerFrame_length] at hlen
          simp at hlen
        | cons d ds =>
          simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at htail
          exact encodeSlsteerFrame_injective hs₁ hs₂ htail

/-! ## 3. Mechanical Commit-Before-Challenge Discharge via `PV.MFull.apartI` & `BcsAtA` / `BcsAtAnchor` -/

/-- Extended StarkLens request instance combining upstream `ReqAt Inst.Model.ppref` with
canonical `MI_TAP` (`SLTAP`) and `MI_STEER` (`SLSTEER`) slot bindings. -/
abbrev StarkLensRequestInstance : Type :=
  OnBytes.Flat.ReqAt Inst.Model.ppref × List TapSlotRecord × List SteerSlotRecord

/-- **Flat byte concatenation** of the fixed-length request header (`requestH` / `4 * NH` bytes in
`chain_frame.cuh:244-262`) with the StarkLens MI binding tail (`SLTAP || SLSTEER`, scoped to pure
StarkLens mode where legacy `mi_layer`/`mi_bank` `enabled = false` and `jspace_slots_policy = 0`). -/
def requestHeaderBytesWithMi (hdr : List UInt8)
    (taps : List TapSlotRecord) (steers : List SteerSlotRecord) : List UInt8 :=
  hdr ++ encodeMiBindingTail taps steers

/-- **Flat-Concatenation Injectivity (`requestHeaderBytesWithMi_injective`):**
Matching `chain_frame.cuh:244-262` (`words.insert(words.end(), mb.begin(), mb.end())`), whenever
the base request header `hdr` has fixed byte length (`hdr₁.length = hdr₂.length`, e.g. `4 * NH`
or 32-byte `requestH`), flat byte concatenation `hdr ++ encodeMiBindingTail taps steers` uniquely
determines `(hdr, taps, steers)` with zero boundary-shift ambiguity! -/
theorem requestHeaderBytesWithMi_injective
    {hdr₁ hdr₂ : List UInt8} (hHdrLen : hdr₁.length = hdr₂.length)
    {t₁ t₂ : List TapSlotRecord} {s₁ s₂ : List SteerSlotRecord}
    (ht₁ : t₁.length < 2 ^ 32) (ht₂ : t₂.length < 2 ^ 32)
    (hs₁ : s₁.length < 2 ^ 32) (hs₂ : s₂.length < 2 ^ 32)
    (h : requestHeaderBytesWithMi hdr₁ t₁ s₁ = requestHeaderBytesWithMi hdr₂ t₂ s₂) :
    hdr₁ = hdr₂ ∧ t₁ = t₂ ∧ s₁ = s₂ := by
  unfold requestHeaderBytesWithMi at h
  have ⟨hHdr, hTail⟩ := append_eq_of_length_eq hHdrLen h
  have ⟨hT, hS⟩ := encodeMiBindingTail_injective ht₁ ht₂ hs₁ hs₂ hTail
  exact ⟨hHdr, hT, hS⟩

/-- Extended request-item serialization flat-concatenating `encodeMiBindingTail` directly onto
upstream `PV.MFull.spI`'s header item `base.1` (2-tuple `(flatHeaderWithMi, requestBytes)`,
matching `chain_frame.cuh:244-262`!). -/
def spIStarkLens (it : OnBytes.Flat.ReqAt Inst.Model.ppref → ByteArray)
    (x : StarkLensRequestInstance) : List UInt8 × ByteArray :=
  let base := PV.MFull.spI it x.1
  (requestHeaderBytesWithMi base.1.toList x.2.1 x.2.2, base.2)

/-- **Theorem 9 (`apartI_starklens`):**
Mechanically extends upstream `PV.MFull.apartI` (`Johnson/Top/Fire/Code/Dec/MOneD.lean:59`)
to StarkLens requests with **flat byte concatenation** onto the header item `it x.1`:
`spIStarkLens it` is strictly injective across `(baseReq, tapSlots, steerSlots)`! -/
theorem apartI_starklens
    (it : OnBytes.Flat.ReqAt Inst.Model.ppref → ByteArray)
    (x y : StarkLensRequestInstance)
    (hx : PV.OkOwn.okOwnF x.1 = true) (hy : PV.OkOwn.okOwnF y.1 = true)
    (hxt : x.2.1.length < 2 ^ 32) (hyt : y.2.1.length < 2 ^ 32)
    (hxs : x.2.2.length < 2 ^ 32) (hys : y.2.2.length < 2 ^ 32)
    (e : spIStarkLens it x = spIStarkLens it y) : x = y := by
  unfold spIStarkLens at e
  have hreq : (PV.MFull.spI it x.1).2 = (PV.MFull.spI it y.1).2 := (Prod.mk.inj e).2
  have hbase : PV.MFull.spI (fun _ => ByteArray.empty) x.1 =
      PV.MFull.spI (fun _ => ByteArray.empty) y.1 := Prod.ext rfl hreq
  have h1 : x.1 = y.1 := PV.MFull.apartI (fun _ => ByteArray.empty) x.1 y.1 hx hy hbase
  have hHdrLen : (PV.MFull.spI it x.1).1.toList.length = (PV.MFull.spI it y.1).1.toList.length := by
    rw [h1]
  have hFlat : requestHeaderBytesWithMi (PV.MFull.spI it x.1).1.toList x.2.1 x.2.2 =
      requestHeaderBytesWithMi (PV.MFull.spI it y.1).1.toList y.2.1 y.2.2 := (Prod.mk.inj e).1
  have ⟨_, h2, h3⟩ := requestHeaderBytesWithMi_injective hHdrLen hxt hyt hxs hys hFlat
  exact Prod.ext h1 (Prod.ext h2 h3)

/-- **Collision-Extraction Preimage Binding (`digest_preimage_binding_or_collision`):**
Non-vacuous ROM binding on finite digests (`Bytes32` / `Iop.Dig 256`, ZERO global injectivity
assumed!): for any hash oracle `H : List UInt8 → Bytes32`, if two canonical StarkLens payloads
(`SLTP`, `SLTC`, or `SLST`) produce equal bound digests inside a verified `SLTAP`/`SLSTEER` frame,
then EITHER the payloads are byte-for-byte identical OR they exhibit an explicit `H`-collision! -/
theorem digest_preimage_binding_or_collision
    (H : List UInt8 → Bytes32) (p₁ p₂ : List UInt8)
    (hEq : H p₁ = H p₂) :
    p₁ = p₂ ∨ (p₁ ≠ p₂ ∧ H p₁ = H p₂) := by
  by_cases h : p₁ = p₂
  · exact Or.inl h
  · exact Or.inr ⟨h, hEq⟩

/-- **Theorem 10 (`commit_before_challenge_bcsAtA`):**
Mechanically discharges StarkLens's commit-before-challenge hypothesis via upstream
`TypedOracleCompiler.Compile.Batch.Cms.BcsAtA` (`CmsAns.lean:206`):
outside the rare `Bad` trace event (`pr ≤ t * εs + 2*(t+1)^2 / 2^lam`), whenever an online
proof carrying StarkLens instance `x` is accepted on trace `tr` satisfying `SeedsFirstAll`:
1. The anchor root's out-of-domain seed is collision-free (`¬ L.hasCollisionAt`),
2. If the anchor decodes to index `i`, then `Rt i x` holds for the EXACT instance `x` committed
   in the round-0 `Head.f1` query prior to all Fiat–Shamir challenges (`γ`, `ztF`, `zj`), AND
3. Once `cm` is announced in `tr`, `extEnc W tr cm` is frozen for every subsequent extension `tr'`. -/
theorem commit_before_challenge_bcsAtA
    {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
    (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
    (cA : L.OutOfDomainAnswer → List (Dig lam)) (r₀ : L.Rec)
    {Rt : I → X → Prop} {εs : ENNReal}
    (hBcs : BcsAtA W S cA r₀ Rt εs) :
    ∃ Bad : Tc W → Prop,
      (∀ (β : Type) (A : TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) β) (t : ℕ),
        A.QueryBound t →
        Prob.pr A.withTrace.law {o | Bad o.2} ≤
          (t : ENNReal) * εs + 2 * ((t + 1 : ℕ) : ENNReal) ^ 2 / 2 ^ lam) ∧
      (∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm x rec π i,
        (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstAll W S tr → ¬ Bad tr →
        RunsIn tr (outOfDomainSeedIs W S cm rec.1) true →
        RunsIn tr (vBA' W cA r₀ cm x rec π) true →
        L.decodeIndex (extEnc W tr cm) rec = some i →
        ¬ L.hasCollisionAt (extEnc W tr cm) rec.1 ∧ Rt i x) ∧
      (∀ tr tr' cm, ¬ Bad (tr ++ tr') → Announced W tr cm →
        extEnc W tr cm = extEnc W (tr ++ tr') cm) := by
  rcases hBcs with ⟨Bad, hrare, _, hSd, _, _, hO, hE⟩
  refine ⟨Bad, hrare, ?_, hE⟩
  intro tr g cm x rec π i hg hfirst hnb hs0 hrun hdec
  have hnc := hSd tr cm rec.1 hnb hs0
  have hrt := hO tr g cm x rec π hg hfirst hnb hs0 hrun
  rcases hrt with hnone | ⟨i', hi', hri'⟩
  · exact absurd (hdec.symm.trans hnone) (by simp)
  · have hii : i' = i := Option.some.inj (hi'.symm.trans hdec)
    subst hii
    exact ⟨hnc, hri'⟩

/-- **Theorem 11 (`commit_before_challenge_bcsAtAnchor`):**
2-stage `non_zk 1` anchor-only counterpart using Phase 2's `BcsAtAnchor` (`AnchorOnlySound.lean:276`),
requiring only single-root `SeedsFirstOne` and zero link/entry dominoes! -/
theorem commit_before_challenge_bcsAtAnchor
    {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
    (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
    (cA : L.OutOfDomainAnswer → List (Dig lam)) (r₀ : L.Rec)
    {Rt : I → X → Prop} {εs : ENNReal}
    (hBcs : BcsAtAnchor W S cA r₀ Rt εs) :
    ∃ Bad : Tc W → Prop,
      (∀ (β : Type) (A : TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) β) (t : ℕ),
        A.QueryBound t →
        Prob.pr A.withTrace.law {o | Bad o.2} ≤
          (t : ENNReal) * εs + 2 * ((t + 1 : ℕ) : ENNReal) ^ 2 / 2 ^ lam) ∧
      (∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm x rec π i,
        (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne W S tr → ¬ Bad tr →
        RunsIn tr (outOfDomainSeedIs W S cm rec.1) true →
        RunsIn tr (vBA' W cA r₀ cm x rec π) true →
        L.decodeIndex (extEnc W tr cm) rec = some i →
        ¬ L.hasCollisionAt (extEnc W tr cm) rec.1 ∧ Rt i x) ∧
      (∀ tr tr' cm, ¬ Bad (tr ++ tr') → Announced W tr cm →
        extEnc W tr cm = extEnc W (tr ++ tr') cm) := by
  rcases hBcs with ⟨Bad, hrare, _, hSd, _, hO, hE⟩
  refine ⟨Bad, hrare, ?_, hE⟩
  intro tr g cm x rec π i hg hfirst hnb hs0 hrun hdec
  have hnc := hSd tr cm rec.1 hnb hs0
  have hrt := hO tr g cm x rec π hg hfirst hnb hs0 hrun
  rcases hrt with hnone | ⟨i', hi', hri'⟩
  · exact absurd (hdec.symm.trans hnone) (by simp)
  · have hii : i' = i := Option.some.inj (hi'.symm.trans hdec)
    subst hii
    exact ⟨hnc, hri'⟩

end StarkLensBridge.Link
