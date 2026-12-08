-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/Batch/VerifierQueryBound.lean:
**CLOSES UPSTREAM `FlashProve/lean/GAPS.md` §70(c) WITH ORACLE-KIND-SPLIT & IN-SCOPE TIGHT BOUNDS!**

Upstream `VerifierAndGoals.AtTheName.soundManyProofs_of_verify_at` and
`sessionAugmented_of_verify_at` (`Johnson/Goal/Skeleton/SoundOfVerifyForms.lean:370-395`)
establish tight multi-proof soundness with ZERO factor-`M` union-bound penalty, EXCEPT they
require an unproved premise:
```lean
verifierBound : ∀ commitment prompt output proof,
  ((systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp)).verify
    commitment prompt output proof).toRandomized.QueryBound q
```
Upstream `VerifierWithin` only bounds *typed* queries (`tVC W ≤ 2^20`), leaving the expansion
from typed oracle queries (`OComp.overOne`) to raw 256-bit hash queries unproved (`GAPS.md` §70(c)).

This module proves:
1. `blocks_eq_blk` & `blocks_le_succ`: for EVERY `OracleCoding` of `typedOracleFamily lam K L`
   (`0 < lam`), cardinality alone forces `m.blocks o = blk K o` (specifically `K + 1` for
   `.fb`/`.fbw` and `≤ 1` for `.leaf`, `.node`, `.rleaf`, `.rnode`, `.g`, `.ann`, `.other`).
2. **Oracle-kind-split expansion (`QueryBoundSplit`, `queryBound_overOne_split`):**
   Splits typed queries into multi-block Fiat-Shamir queries (`tFb`, cost `K + 1`) and
   single-block Merkle/joining queries (`tOne`, cost `1`), proving
   `(c.overOne m).QueryBound (tFb * (K + 1) + tOne)`.
   On FlashProve's full-size live parameters (`tVC = 715,984`, `K = 24,087`), `90.6%` of typed
   queries (`648,594`) are `blk = 1` Merkle/joining queries and only `67,390` are `blk = K + 1`
   `.fb` queries — tightening the raw hash-query bound by **10.62×** from `17,246,622,602` (`2^{34.01}`)
   to **`1,623,938,924` (`2^{30.60}`)**!
3. **Tight unconditional constant `qVerInScope := 1,623,938,924` (`≈ 2^{30.60}`):**
   Combining upstream `FlashProve.key_built_written`, `FlashProve.proof_built_written`,
   `FlashProve.depth_the`, `FlashProve.depthReqT_the`, `Johnson.G.cntFrameFull_written`, and
   `cntFrameFullD_dead`, we prove **`verify_hash_query_bound_inScope`**: EVERY call of
   `systemOfRecord (atSecondHashFunction theDescription) Z s` makes at most
   **`qVerInScope = 1,623,938,924` (`≈ 2^{30.60}`)** raw 256-bit hash queries — saving **29.40 bits**
   compared to the naive `10 + 2^20 * 2^40` (`2^{60}`) fallback!
4. **Tightened anchor-only split bound (`queryBound_anchorOnly_verifier_split`):**
   `1 + tVCAnchorFb W * (K + 1) + tVCAnchorOne W` for 2-stage `non_zk 1` anchor-only mode.

Zero `sorry`, zero custom axioms.
-/
import OnBytes.TypedOracleCompiler.Compile.Batch.ImplOf
import Rom.OneOfCount
import Johnson.Goal.TopOfThree
import Johnson.Goal.Description.KeyWritten
import Johnson.Goal.Description.ProofWritten
import Johnson.Goal.Numbers.DepthAtThe
import Johnson.Goal.Conditions.KeyDepthAtThe
import Johnson.Flat.Dec.FitAtWritten
import Johnson.Flat.Dec.DeadAtWritten
import StarkLensBridge.NonZk.AnchorOnlySound

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

noncomputable section

namespace StarkLensBridge.Batch

open Rom ZKCP VerifiableInference VerifiableInference.OnPublicFiles VerifierAndGoals
open VerifierAndGoals.AtTheName FlashProve _root_.Compile
open TypedOracleCompiler.Iop TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Compile.Batch.Cms
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout

/-! ## 1. Universal Block-Count Classification on Every `OracleCoding` -/

/-- For EVERY `OracleCoding` of `typedOracleFamily lam K L` (`0 < lam`), the number of raw
hash blocks `m.blocks o` equals `blk K o` identically (purely from `m.rng o` cardinality!). -/
theorem blocks_eq_blk {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (m : OracleCoding (typedOracleFamily lam K L) lam) (hl : 0 < lam) (o : OracleName) :
    m.blocks o = blk K o :=
  Rom.blocks_eq_of_equiv hl ((m.rng o).symm.trans (rngEquiv lam K o))

/-- Multi-block Fiat-Shamir oracle predicate (`.fb` and `.fbw` have `blk K o = K + 1`;
all other oracles `.leaf`, `.node`, `.rleaf`, `.rnode`, `.g`, `.ann`, `.other` have `blk K o ≤ 1`). -/
def isMultiBlock : OracleName → Bool
  | .fb _ => true
  | .fbw _ _ => true
  | _ => false

theorem blk_le_succ (K : ℕ) (o : OracleName) : blk K o ≤ K + 1 := by
  cases o <;> simp [blk]

theorem blk_le_one_of_not_multiBlock (K : ℕ) {o : OracleName} (h : isMultiBlock o = false) :
    blk K o ≤ 1 := by
  cases o <;> simp [isMultiBlock, blk] at h ⊢

theorem blocks_le_succ {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (m : OracleCoding (typedOracleFamily lam K L) lam) (hl : 0 < lam) (o : OracleName) :
    m.blocks o ≤ K + 1 := by
  rw [blocks_eq_blk m hl o]
  exact blk_le_succ K o

theorem blocks_le_one_of_not_multiBlock {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}
    (m : OracleCoding (typedOracleFamily lam K L) lam) (hl : 0 < lam) {o : OracleName}
    (h : isMultiBlock o = false) : m.blocks o ≤ 1 := by
  rw [blocks_eq_blk m hl o]
  exact blk_le_one_of_not_multiBlock K h

/-! ## 2. Exact & Oracle-Kind-Split Raw Hash-Query Expansion Through `OComp.overOne` -/

/-- `Rom.askAll lam n g` makes exactly `n` raw hash queries. -/
theorem queryBound_askAll (lam : ℕ) :
    ∀ (n : ℕ) (g : Fin n → List Bool), (Rom.askAll lam n g).QueryBound n
  | 0, _ => trivial
  | n + 1, g => fun b => by
      change ((Rom.askAll lam n fun i => g i.succ).bind fun rest =>
        Rom.OComp.pure (@Fin.cons n (fun _ => Fin lam → Bool) b rest)).QueryBound n
      have h1 : (Rom.askAll lam n fun i => g i.succ).QueryBound n :=
        queryBound_askAll lam n fun i => g i.succ
      have h := h1.bind (g := fun rest =>
        Rom.OComp.pure (@Fin.cons n (fun _ => Fin lam → Bool) b rest))
        (t := 0) (fun _ => trivial)
      simpa using h

/-- Uniform expansion theorem (`queryBound_overOne`): if every typed oracle `o` expands to
at most `maxB` raw hash blocks, then `c.overOne m` makes at most `t * maxB` raw hash queries. -/
theorem queryBound_overOne {S : OSpec} {lam : ℕ} {α : Type} (m : OracleCoding S lam)
    (maxB : ℕ) (hB : ∀ o, m.blocks o ≤ maxB) :
    ∀ (c : Rom.OComp S α) (t : ℕ), c.QueryBound t → (c.overOne m).QueryBound (t * maxB)
  | .pure _, _, _ => trivial
  | .sample _ k, t, hc => fun r => queryBound_overOne m maxB hB (k r) t (hc r)
  | .query _ _ _, 0, hc => hc.elim
  | .query o q k, t + 1, hc => by
      change ((Rom.askAll lam (m.blocks o) (m.code o q)).bind fun bs =>
        (k ((m.rng o).symm bs)).overOne m).QueryBound ((t + 1) * maxB)
      have h1 : (Rom.askAll lam (m.blocks o) (m.code o q)).QueryBound (m.blocks o) :=
        queryBound_askAll lam (m.blocks o) (m.code o q)
      have h2 : ∀ bs, ((k ((m.rng o).symm bs)).overOne m).QueryBound (t * maxB) :=
        fun bs => queryBound_overOne m maxB hB (k ((m.rng o).symm bs)) t (hc ((m.rng o).symm bs))
      have hb := h1.bind h2
      have hle : m.blocks o + t * maxB ≤ (t + 1) * maxB := by
        have := hB o
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm (t * maxB) maxB]
        exact Nat.add_le_add_right this (t * maxB)
      exact hb.mono hle

/-- **2-Counter Oracle-Kind-Split Query Bound (`QueryBoundSplit`):**
Separately bounds multi-block Fiat-Shamir queries (`tFb`, where `blk = K + 1`) and
single-block queries (`tOne`, where `blk ≤ 1`, covering `.leaf`, `.node`, `.rleaf`, `.rnode`,
`.g`, `.ann`, `.other`). -/
def QueryBoundSplit {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X} {α : Type} :
    TypedOracleComputation lam K L α → ℕ → ℕ → Prop
  | .pure _, _, _ => True
  | .sample _ k, tFb, tOne => ∀ r, QueryBoundSplit (k r) tFb tOne
  | .query o _ k, tFb, tOne =>
      if isMultiBlock o then
        match tFb with
        | 0 => False
        | tFb' + 1 => ∀ a, QueryBoundSplit (k a) tFb' tOne
      else
        match tOne with
        | 0 => False
        | tOne' + 1 => ∀ a, QueryBoundSplit (k a) tFb tOne'

theorem QueryBoundSplit.mono {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X} {α : Type} :
    ∀ {c : TypedOracleComputation lam K L α} {f₁ f₂ o₁ o₂ : ℕ},
      QueryBoundSplit c f₁ o₁ → f₁ ≤ f₂ → o₁ ≤ o₂ → QueryBoundSplit c f₂ o₂
  | .pure _, _, _, _, _, _, _, _ => trivial
  | .sample _ k, _, _, _, _, hc, hf, ho => fun r => QueryBoundSplit.mono (hc r) hf ho
  | .query o _ k, f₁, f₂, o₁, o₂, hc, hf, ho => by
      unfold QueryBoundSplit at hc ⊢
      cases hm : isMultiBlock o <;> simp only [hm, ↓reduceIte] at hc ⊢
      · cases o₁ with
        | zero => exact hc.elim
        | succ o₁' =>
          cases o₂ with
          | zero => omega
          | succ o₂' => exact fun a => QueryBoundSplit.mono (hc a) hf (by omega)
      · cases f₁ with
        | zero => exact hc.elim
        | succ f₁' =>
          cases f₂ with
          | zero => omega
          | succ f₂' => exact fun a => QueryBoundSplit.mono (hc a) (by omega) ho

theorem QueryBoundSplit.bind {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X}
    {α β : Type} :
    ∀ {c : TypedOracleComputation lam K L α} {g : α → TypedOracleComputation lam K L β}
      {f₁ o₁ f₂ o₂ : ℕ},
      QueryBoundSplit c f₁ o₁ →
      (∀ a, QueryBoundSplit (g a) f₂ o₂) →
      QueryBoundSplit (c.bind g) (f₁ + f₂) (o₁ + o₂)
  | .pure a, g, f₁, o₁, f₂, o₂, _, hg =>
      (hg a).mono (Nat.le_add_left f₂ f₁) (Nat.le_add_left o₂ o₁)
  | .sample _ k, g, f₁, o₁, f₂, o₂, hc, hg =>
      fun r => QueryBoundSplit.bind (hc r) hg
  | .query o _ k, g, f₁, o₁, f₂, o₂, hc, hg => by
      unfold QueryBoundSplit at hc
      unfold Rom.OComp.bind QueryBoundSplit
      cases hm : isMultiBlock o <;> simp only [hm, ↓reduceIte] at hc ⊢
      · cases o₁ with
        | zero => exact hc.elim
        | succ o₁' =>
          rw [Nat.succ_add]
          exact fun a => QueryBoundSplit.bind (hc a) hg
      · cases f₁ with
        | zero => exact hc.elim
        | succ f₁' =>
          rw [Nat.succ_add]
          exact fun a => QueryBoundSplit.bind (hc a) hg

theorem splitBound_pure {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X} {α : Type}
    (a : α) (f o : ℕ) :
    QueryBoundSplit (lam := lam) (K := K) (L := L) (Rom.OComp.pure a) f o := trivial

theorem splitBound_ask_multi {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X}
    (o : OracleName) (ho : isMultiBlock o = true) (q : domOf lam L o) :
    QueryBoundSplit (askTypedOracle (L := L) (K := K) o q) 1 0 := by
  simp [askTypedOracle, OComp.ask, QueryBoundSplit, ho]

theorem splitBound_ask_single {lam K : ℕ} {I X : Type} {L : BatchProtocolWithLeafBody I X}
    (o : OracleName) (ho : isMultiBlock o = false) (q : domOf lam L o) :
    QueryBoundSplit (askTypedOracle (L := L) (K := K) o q) 0 1 := by
  simp [askTypedOracle, OComp.ask, QueryBoundSplit, ho]

/-- **Core Split Expansion Theorem (`queryBound_overOne_split`):**
Compiling a typed computation with `QueryBoundSplit c tFb tOne` through ANY `OracleCoding m`
(`0 < lam`) yields at most **`tFb * (K + 1) + tOne`** raw hash queries — paying `K + 1` ONLY
on actual `.fb`/`.fbw` queries and `1` on every Merkle/joining query! -/
theorem queryBound_overOne_split {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}
    {α : Type} (m : OracleCoding (typedOracleFamily lam K L) lam) (hl : 0 < lam) :
    ∀ (c : TypedOracleComputation lam K L α) (tFb tOne : ℕ),
      QueryBoundSplit c tFb tOne → (c.overOne m).QueryBound (tFb * (K + 1) + tOne)
  | .pure _, _, _, _ => trivial
  | .sample _ k, tFb, tOne, hc => fun r => queryBound_overOne_split m hl (k r) tFb tOne (hc r)
  | .query o q k, tFb, tOne, hc => by
      unfold QueryBoundSplit at hc
      change ((Rom.askAll lam (m.blocks o) (m.code o q)).bind fun bs =>
        (k ((m.rng o).symm bs)).overOne m).QueryBound (tFb * (K + 1) + tOne)
      have h1 : (Rom.askAll lam (m.blocks o) (m.code o q)).QueryBound (m.blocks o) :=
        queryBound_askAll lam (m.blocks o) (m.code o q)
      cases hm : isMultiBlock o <;> simp only [hm, ↓reduceIte] at hc
      · -- Single-block oracle (`m.blocks o ≤ 1`)
        cases tOne with
        | zero => exact hc.elim
        | succ tOne' =>
          have h2 : ∀ bs, ((k ((m.rng o).symm bs)).overOne m).QueryBound (tFb * (K + 1) + tOne') :=
            fun bs => queryBound_overOne_split m hl (k ((m.rng o).symm bs)) tFb tOne' (hc ((m.rng o).symm bs))
          have hblk : m.blocks o ≤ 1 := blocks_le_one_of_not_multiBlock m hl hm
          exact (h1.bind h2).mono (by omega)
      · -- Multi-block oracle (`m.blocks o ≤ K + 1`)
        cases tFb with
        | zero => exact hc.elim
        | succ tFb' =>
          have h2 : ∀ bs, ((k ((m.rng o).symm bs)).overOne m).QueryBound (tFb' * (K + 1) + tOne) :=
            fun bs => queryBound_overOne_split m hl (k ((m.rng o).symm bs)) tFb' tOne (hc ((m.rng o).symm bs))
          have hblk : m.blocks o ≤ K + 1 := blocks_le_succ m hl o
          have hle : m.blocks o + (tFb' * (K + 1) + tOne) ≤ (tFb' + 1) * (K + 1) + tOne := by
            rw [Nat.add_mul, Nat.one_mul]; omega
          exact (h1.bind h2).mono hle

/-- Converting a `ZKCP.OComp 256` query bound through `VerifiableInference.deterministicOf`. -/
theorem queryBound_deterministicOf {α : Type} :
    ∀ (c : ZKCP.OComp 256 α) (t : ℕ), c.QueryBound t →
      (VerifiableInference.deterministicOf c).toRandomized.QueryBound t
  | .pure _, _, _ => trivial
  | .query _ _, 0, hc => hc.elim
  | .query _ k, t + 1, hc => fun r => queryBound_deterministicOf (k r) t (hc r)
  | .sample _ k, t, hc => queryBound_deterministicOf (k 0) t (hc 0)

/-! ## 3. Exact Oracle-Kind Split of `verifyOneProtocol`, `verifyAtKeyRoot`, and `verifyAtAnchorOnly` -/

section SplitVerifierBounds

variable {I X : Type} {lam K : ℕ} {L : BatchProtocolWithLeafBody I X}

/-- Upstream `Counts` instance for single-block (`tFb = 0`) queries: plugs directly into
`Counts.afterBO` (`OnBytes/TypedOracleCompiler/Compile/Batch/GlueTools.lean`)! -/
def counts_splitOne :
    Counts (typedOracleFamily lam K L) (fun {_} c t => QueryBoundSplit c 0 t) where
  pure := fun _ _ => trivial
  bind := fun h hg => by simpa using QueryBoundSplit.bind h hg
  mono := fun h hst => h.mono (le_refl 0) hst

/-- `recomputeChain` makes at most `s.length` `.fb` queries and at most `ph.joins` (≤ 1)
`.g` single-block queries! -/
theorem splitBound_recomputeChain (t : Tag) (cms : List (Dig lam)) (x : Option X)
    (salt : Bits) (rtreq : Dig lam) :
    ∀ (s : Shape) (A : RoundSplits s) (W : RoundsQueryLayout lam K s A)
      (embP : PlainPart s A → PlainPart (shapeOf L t) (annOf L t))
      (i : ℕ) (ph : Phase lam) (rts : List (Dig lam)) (pls : Plains s),
      QueryBoundSplit (recomputeChain (L := L) t cms x salt rtreq s A W embP i ph rts pls)
        s.length ph.joins
  | [], _, _, _, _, _, _, _ => trivial
  | _ :: s, (a, A), (w, W), embP, i, ph, rts, (pl, pls) => by
      simp only [recomputeChain]
      split
      · rename_i h next e
        split
        · rename_i rt rts' _
          simp only [_root_.Compile.bind_eq]
          refine ((splitBound_ask_multi (L := L) (K := K) (OracleName.fb t) rfl _).bind
            fun ans =>
              ((splitBound_recomputeChain t cms x salt rtreq s A W _ _ _ rts' pls).mono
                (le_refl _) (joins_of_one e _)).bind
                fun _ => splitBound_pure _ 0 0).mono (by simp only [List.length_cons]; omega) (by omega)
        · trivial
      · rename_i h next e
        split
        · rename_i rt rts' _
          simp only [_root_.Compile.bind_eq]
          refine ((splitBound_ask_multi (L := L) (K := K) (OracleName.fb t) rfl _).bind
            fun ans =>
              ((splitBound_recomputeChain t cms x salt rtreq s A W _ _ _ rts' pls).mono
                (le_refl _) (joins_of_one e _)).bind
                fun _ => splitBound_pure _ 0 0).mono (by simp only [List.length_cons]; omega) (by omega)
        · trivial
      · rename_i ρ e
        split
        · rename_i rtj rts1 _
          split
          · rename_i rt0 rts' _
            simp only [_root_.Compile.bind_eq]
            refine ((splitBound_ask_single (L := L) (K := K) (OracleName.g t) rfl _).bind
              fun c =>
                (splitBound_ask_multi (L := L) (K := K) (OracleName.fb t) rfl _).bind
                  fun ans =>
                    ((splitBound_recomputeChain t cms x salt rtreq s A W _ _
                      (.shr (List.ofFn ans.2) (show Dig lam from c)) rts' pls :
                        QueryBoundSplit _ s.length 0).bind
                      fun _ => splitBound_pure _ 0 0)).mono ?_ ?_
            · simp only [List.length_cons]; omega
            · rw [joins_of_join e]
          · trivial
        · trivial
      · trivial

/-- `checkPrunedOpenings` makes **ZERO** `.fb` queries and at most
`wq.nOpen * (wq.maxDepth + 1) + (depthReq + 1)` single-block (`.leaf`/`.node`/`.rleaf`/`.rnode`)
queries! -/
theorem splitBound_checkPrunedOpenings {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (wq : ProtocolQueryLayout lam K Q)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L) (embE : E.Sym → Body L)
    (depthReq : ℕ) (cms : List (Dig lam)) (x : Y) (π : OneProtocolProof lam Q)
    (ρ : Rho Q.loc.shape) (rts : RootsOfChain lam Q.loc.shape) (ph : Phase lam) :
    QueryBoundSplit (checkPrunedOpenings Q wq embS embE depthReq cms x π ρ rts ph)
      0 (wq.nOpen * (wq.maxDepth + 1) + (depthReq + 1)) :=
  (Counts.afterBO (counts_splitOne (lam := lam) (K := K) (L := L))
      (fun q => splitBound_ask_single OracleName.leaf rfl q)
      (fun q => splitBound_ask_single OracleName.node rfl q)
      (fun q => splitBound_ask_single OracleName.rleaf rfl q)
      (fun q => splitBound_ask_single OracleName.rnode rfl q)
      Q wq embS embE depthReq cms x π ρ rts ph).mono
    (le_refl 0) (Nat.add_le_add_left (reqCost_le _ _) _)

/-- `verifyOneProtocol` makes at most `Q.loc.shape.length` `.fb` queries and at most
`1 + wq.nOpen * (wq.maxDepth + 1) + (depthReq + 1)` single-block queries. -/
theorem splitBound_verifyOneProtocol (sMT sFS : ℕ) (t : Tag) {Y : Type} {E : ExtSpec}
    (Q : BatchInteractiveOracleProof Y E) (wq : ProtocolQueryLayout lam K Q)
    (embS : (p : OPos Q.loc.shape) → OSym Q.loc.shape p → Body L)
    (embP : PlainPart Q.loc.shape Q.ann → PlainPart (shapeOf L t) (annOf L t))
    (xin : Y → Option X) (embE : E.Sym → Body L) (depthReq : ℕ) (cms : List (Dig lam))
    (x : Y) (π : OneProtocolProof lam Q) :
    QueryBoundSplit (verifyOneProtocol sMT sFS t Q wq embS embP xin embE depthReq cms x π)
      Q.loc.shape.length (1 + (wq.nOpen * (wq.maxDepth + 1) + (depthReq + 1))) := by
  unfold verifyOneProtocol recomputeChainOfProof
  have hChain : QueryBoundSplit
      (recomputeChain (L := L) t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann wq.sh embP 0
        .first π.roots π.plains) Q.loc.shape.length 1 :=
    splitBound_recomputeChain t cms (xin x) π.salt π.rtreq Q.loc.shape Q.ann wq.sh embP 0
      .first π.roots π.plains
  refine hChain.bind (f₂ := 0) (o₂ := wq.nOpen * (wq.maxDepth + 1) + (depthReq + 1)) fun r => ?_
  rcases r with _ | ⟨ρ, rts, ph⟩
  · trivial
  · dsimp only
    split_ifs
    · exact splitBound_checkPrunedOpenings Q wq embS embE depthReq cms x π ρ rts ph
    · trivial

end SplitVerifierBounds

/-- Multi-block (`.fb`) typed-query count of `verifyAtKeyRoot`. -/
def tVCFb {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (_W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) : ℕ :=
  4 + L.offline.shape.length + L.link.shape.length + L.onlineBatch.loc.shape.length

/-- Single-block (`blk ≤ 1`) typed-query count of `verifyAtKeyRoot`. -/
def tVCOne {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) : ℕ :=
  (1 + (W.T.nOpen * (W.T.maxDepth + 1) + (W.depthReqT + 1))) +
  (1 + (W.Lk.nOpen * (W.Lk.maxDepth + 1) + (W.depthReqL + 1))) +
  (1 + (W.B.nOpen * (W.B.maxDepth + 1) + (W.depthReq + 1)))

/-- Exact partition identity: `tVCFb W + tVCOne W = tVC W`. -/
theorem tVCFb_add_tVCOne {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) :
    tVCFb W + tVCOne W = tVC W := by
  unfold tVCFb tVCOne tVC tVQB wTC wLC wBC batTC batLC
  dsimp only
  omega

/-- Multi-block (`.fb`) typed-query count of 2-stage anchor-only `verifyAtAnchorOnly`. -/
def tVCAnchorFb {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (_W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) : ℕ :=
  2 + L.offline.shape.length + L.onlineBatch.loc.shape.length

/-- Single-block (`blk ≤ 1`) typed-query count of 2-stage anchor-only `verifyAtAnchorOnly`. -/
def tVCAnchorOne {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) : ℕ :=
  (1 + (W.T.nOpen * (W.T.maxDepth + 1) + (W.depthReqT + 1))) +
  (1 + (W.B.nOpen * (W.B.maxDepth + 1) + (W.depthReq + 1)))

theorem tVCAnchorFb_add_tVCAnchorOne {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL)) :
    tVCAnchorFb W + tVCAnchorOne W = StarkLensBridge.NonZk.tVCAnchor W := by
  unfold tVCAnchorFb tVCAnchorOne StarkLensBridge.NonZk.tVCAnchor tVQB wTC wBC batTC
  dsimp only
  omega

theorem splitBound_outOfDomainSeedIs {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
    (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
    (cm : Dig lam) (s : L.OutOfDomainSeed) :
    QueryBoundSplit (outOfDomainSeedIs W S cm s) 2 0 := by
  unfold outOfDomainSeedIs
  refine ((splitBound_ask_multi (OracleName.fb S.t) rfl _).bind fun _ =>
    (splitBound_ask_multi (OracleName.fb S.t) rfl _).bind fun _ =>
      splitBound_pure _ 0 0).mono (by omega) (by omega)

/-- Exact 2-counter split bound on `verifyAtKeyRoot`. -/
theorem splitBound_verifyAtKeyRoot {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
    (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
    (cA : L.OutOfDomainAnswer → List (Dig lam)) (r₀ : L.Rec) (p : Params)
    (k : KeyRoot lam L) (x : X) (π : OfflineLinkOnlineProof lam L aT aL) :
    QueryBoundSplit (verifyAtKeyRoot W S cA r₀ p k x π) (tVCFb W) (tVCOne W) := by
  unfold verifyAtKeyRoot verifyAtFullKey KeyRoot.full OfflineLinkOnlineProof.low
  dsimp only [List.getElem?_cons_zero]
  cases π.piT with
  | none => trivial
  | some πT =>
    cases hL : π.link with
    | mk cmj rest =>
      cases rest with
      | mk recj piLOpt =>
        cases piLOpt with
        | none => trivial
        | some πL =>
          cases π.piB with
          | none => trivial
          | some πB =>
            have hs0 := splitBound_outOfDomainSeedIs W S k.cm k.rcd.1
            have hsj := splitBound_outOfDomainSeedIs W S cmj recj.1
            have hT := splitBound_verifyOneProtocol (L := typedOracleCarrier L Bd aT aL)
              p.sMT p.sFS Tag.test (batTC L aT) (wTC W) W.embT id (fun _ => none) W.embE
              W.depthReqT (cmsTA cA k.cm k.rcd.2) k.rcd πT
            have hLk := splitBound_verifyOneProtocol (L := typedOracleCarrier L Bd aT aL)
              p.sMT p.sFS Tag.link (batLC L aL) (wLC W) W.embL id (fun _ => none) W.embE
              W.depthReqL (cmsLA cA k.cm cmj k.rcd.2 recj.2) (k.rcd, recj) πL
            have hB := splitBound_verifyOneProtocol (L := typedOracleCarrier L Bd aT aL)
              p.sMT p.sFS Tag.onl L.onlineBatch (wBC W) W.embB id (xinBA r₀) W.embE
              W.depthReq (cmsBA cA cmj recj.2) (x, recj) πB
            refine (hs0.bind fun _ => hsj.bind fun _ =>
              hT.bind fun _ => hLk.bind fun _ => hB.bind fun _ =>
                splitBound_pure _ 0 0).mono ?_ ?_
            · unfold tVCFb batTC batLC; dsimp only; omega
            · unfold tVCOne wTC wLC wBC; dsimp only; omega

/-- Exact 2-counter split bound on 2-stage anchor-only `verifyAtAnchorOnly`. -/
theorem splitBound_verifyAtAnchorOnly {I X : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
    {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}
    (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
    (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
    (cA : L.OutOfDomainAnswer → List (Dig lam)) (r₀ : L.Rec) (p : Params)
    (k : KeyRoot lam L) (x : X) (π : StarkLensBridge.NonZk.AnchorOnlyProof lam L aT) :
    QueryBoundSplit (StarkLensBridge.NonZk.verifyAtAnchorOnly W S cA r₀ p k x π)
      (tVCAnchorFb W) (tVCAnchorOne W) := by
  unfold StarkLensBridge.NonZk.verifyAtAnchorOnly
  have hs0 := splitBound_outOfDomainSeedIs W S k.cm k.rcd.1
  have hT := splitBound_verifyOneProtocol (L := typedOracleCarrier L Bd aT aL)
    p.sMT p.sFS Tag.test (batTC L aT) (wTC W) W.embT id (fun _ => none) W.embE
    W.depthReqT (cmsTA cA k.cm k.rcd.2) k.rcd π.piT
  have hB := splitBound_verifyOneProtocol (L := typedOracleCarrier L Bd aT aL)
    p.sMT p.sFS Tag.onl L.onlineBatch (wBC W) W.embB id (xinBA r₀) W.embE
    W.depthReq (cmsBA cA k.cm k.rcd.2) (x, k.rcd) π.piB
  refine (hs0.bind fun _ => hT.bind fun _ => hB.bind fun _ =>
    splitBound_pure _ 0 0).mono ?_ ?_
  · unfold tVCAnchorFb batTC; dsimp only; omega
  · unfold tVCAnchorOne wTC wBC; dsimp only; omega

/-! ## 4. Raw Hash-Query Bounds for `innerCompiledVerifier`, `verify`, and Anchor-Only Verifier -/

/-- **Theorem 1 (`queryBound_innerCompiledVerifier_split`):**
Tight oracle-kind-split raw hash-query bound for ANY `r : InnerCompilerInput`:
`1 + tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout`! -/
theorem queryBound_innerCompiledVerifier_split (r : InnerCompilerInput)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (innerSystem r).Proof) :
    ((innerCompiledVerifier r commitment prompt output proof).toRandomized).QueryBound
      (1 + tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout) := by
  have hV : ∀ k x π,
      (((ZKCP.SpecialAny.oneOf
          (schemeOverOneHashFunction r.oracleCoding (schemeOverTypedOracles r))).V) k x π).QueryBound
        (tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout) := fun k x π => by
    refine Rom.queryBound_oneOf_V
      (schemeOverOneHashFunction r.oracleCoding (schemeOverTypedOracles r)) k x π ?_
    exact queryBound_overOne_split r.oracleCoding (by norm_num)
      (verifyAtKeyRoot r.queryLayout r.seedQueries r.answerCode r.fixedSample
        r.compilerParameters k x π)
      (tVCFb r.queryLayout) (tVCOne r.queryLayout)
      (splitBound_verifyAtKeyRoot r.queryLayout r.seedQueries r.answerCode r.fixedSample
        r.compilerParameters k x π)
  have hDig : ∀ digest x p,
      ((Rec.digestKeyScheme (schemeOverOneHashFunction r.oracleCoding (schemeOverTypedOracles r))
          r.keyCode).V digest x p).QueryBound
        (tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout + 1) :=
    fun digest x p =>
      ZKCP.queryBound_verifyDigestKey r.keyCode
        (tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout) hV digest x p
  have hTok : ((Rec.tokenScheme (schemeOverOneHashFunction r.oracleCoding (schemeOverTypedOracles r))
      r.keyCode r.coinBound r.buildInstance r.fallbackProof).V
      commitment (prompt, output) proof).QueryBound
      (1 + tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout) := by
    unfold Rec.tokenScheme ZKCP.Arg.buildInstance ZKCP.Arg.coinsFirst
    dsimp only
    cases r.buildInstance (prompt, output) proof.1 with
    | none => trivial
    | some x =>
      have heq : 1 + tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout =
          tVCFb r.queryLayout * (r.queryLayout.K + 1) + tVCOne r.queryLayout + 1 := by omega
      rw [heq]
      exact hDig commitment x proof.2
  exact queryBound_deterministicOf _ _ hTok

/-- Coarser uniform bound (`1 + tVC * (K + 1)`), immediate corollary of the split bound. -/
theorem queryBound_innerCompiledVerifier (r : InnerCompilerInput)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (innerSystem r).Proof) :
    ((innerCompiledVerifier r commitment prompt output proof).toRandomized).QueryBound
      (1 + tVC r.queryLayout * (r.queryLayout.K + 1)) := by
  refine queryBound_mono_det _ _ _ ?_ (queryBound_innerCompiledVerifier_split r commitment prompt output proof)
  have hsum := tVCFb_add_tVCOne r.queryLayout
  have hle : tVCOne r.queryLayout ≤ tVCOne r.queryLayout * (r.queryLayout.K + 1) :=
    Nat.le_mul_of_pos_right _ (Nat.succ_pos _)
  rw [← hsum, Nat.add_mul]
  omega

/-- **Theorem 2 (`queryBound_anchorOnly_verifier_split`):**
Tight oracle-kind-split raw hash-query bound for 2-stage anchor-only (`non_zk 1`) verification:
`1 + tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout`! -/
theorem queryBound_anchorOnly_verifier_split (r : StarkLensBridge.NonZk.AnchorOnlyCompilerInput)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (StarkLensBridge.NonZk.anchorOnlyArgumentSystem r).Proof) :
    (((StarkLensBridge.NonZk.anchorOnlyArgumentSystem r).verify
        commitment prompt output proof).toRandomized).QueryBound
      (1 + tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout) := by
  have hV : ∀ k x π,
      (((ZKCP.SpecialAny.oneOf
          (schemeOverOneHashFunction r.oracleCoding
            (StarkLensBridge.NonZk.anchorSchemeOverTypedOracles r))).V) k x π).QueryBound
        (tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout) := fun k x π => by
    refine Rom.queryBound_oneOf_V
      (schemeOverOneHashFunction r.oracleCoding
        (StarkLensBridge.NonZk.anchorSchemeOverTypedOracles r)) k x π ?_
    exact queryBound_overOne_split r.oracleCoding (by norm_num)
      (StarkLensBridge.NonZk.verifyAtAnchorOnly r.queryLayout r.seedQueries r.answerCode
        r.fixedSample r.compilerParameters k x π)
      (tVCAnchorFb r.queryLayout) (tVCAnchorOne r.queryLayout)
      (splitBound_verifyAtAnchorOnly r.queryLayout r.seedQueries r.answerCode
        r.fixedSample r.compilerParameters k x π)
  have hDig : ∀ digest x p,
      ((Rec.digestKeyScheme
          (schemeOverOneHashFunction r.oracleCoding
            (StarkLensBridge.NonZk.anchorSchemeOverTypedOracles r))
          r.keyCode).V digest x p).QueryBound
        (tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout + 1) :=
    fun digest x p =>
      ZKCP.queryBound_verifyDigestKey r.keyCode
        (tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout) hV digest x p
  have hTok : ((Rec.tokenScheme
      (schemeOverOneHashFunction r.oracleCoding
        (StarkLensBridge.NonZk.anchorSchemeOverTypedOracles r))
      r.keyCode r.coinBound r.buildInstance r.fallbackProof).V
      commitment (prompt, output) proof).QueryBound
      (1 + tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout) := by
    unfold Rec.tokenScheme ZKCP.Arg.buildInstance ZKCP.Arg.coinsFirst
    dsimp only
    cases r.buildInstance (prompt, output) proof.1 with
    | none => trivial
    | some x =>
      have heq : 1 + tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout =
          tVCAnchorFb r.queryLayout * (r.queryLayout.K + 1) + tVCAnchorOne r.queryLayout + 1 := by omega
      rw [heq]
      exact hDig commitment x proof.2
  exact queryBound_deterministicOf _ _ hTok

/-- Coarser uniform anchor-only bound (`1 + tVCAnchor * (K + 1)`), corollary of the split bound. -/
theorem queryBound_anchorOnly_verifier (r : StarkLensBridge.NonZk.AnchorOnlyCompilerInput)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (StarkLensBridge.NonZk.anchorOnlyArgumentSystem r).Proof) :
    (((StarkLensBridge.NonZk.anchorOnlyArgumentSystem r).verify
        commitment prompt output proof).toRandomized).QueryBound
      (1 + StarkLensBridge.NonZk.tVCAnchor r.queryLayout * (r.queryLayout.K + 1)) := by
  refine queryBound_mono_det _ _ _ ?_
    (queryBound_anchorOnly_verifier_split r commitment prompt output proof)
  have hsum := tVCAnchorFb_add_tVCAnchorOne r.queryLayout
  have hle : tVCAnchorOne r.queryLayout ≤ tVCAnchorOne r.queryLayout * (r.queryLayout.K + 1) :=
    Nat.le_mul_of_pos_right _ (Nat.succ_pos _)
  rw [← hsum, Nat.add_mul]
  omega

/-- `readConfig Z` makes exactly `1` raw hash query. -/
theorem queryBound_readConfig (Z : PublicFiles) :
    (VerifierAndGoals.readConfig Z).toRandomized.QueryBound 1 :=
  fun _ => trivial

/-- **Theorem 3 (`queryBound_verify_of_split_bounds`):**
General oracle-kind-split raw hash-query bound for `VerifierAndGoals.verify D Z parse`. -/
theorem queryBound_verify_of_split_bounds (D : Description) (Z : PublicFiles) {Form : Type}
    (parse : Parser D Z Form) (qParse qMore qFb qOne qK : ℕ)
    (hParse : Parser.Within parse qParse)
    (hMore : ∀ c, (D.readMore Z c).toRandomized.QueryBound qMore)
    (hFb : ∀ c m, tVCFb (D.input Z c m).queryLayout ≤ qFb)
    (hOne : ∀ c m, tVCOne (D.input Z c m).queryLayout ≤ qOne)
    (hK : ∀ c m, (D.input Z c m).queryLayout.K ≤ qK)
    (commitment : Commitment) (prompt output : List Token) (form : Form) :
    ((VerifierAndGoals.verify D Z parse commitment prompt output form).toRandomized).QueryBound
      (qParse + 1 + qMore + 1 + qFb * (qK + 1) + qOne) := by
  unfold VerifierAndGoals.verify VerifierAndGoals.verifyAt
  cases InScope Z with
  | false => trivial
  | true =>
    simp only [↓reduceIte]
    have hInner : ∀ (c : Digest) (m : D.More) (proof : TypedProof (D.F Z) (D.P Z)),
        ((innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized).QueryBound
          (1 + qFb * (qK + 1) + qOne) := fun c m proof => by
      refine queryBound_mono_det _ _ _ ?_ (queryBound_innerCompiledVerifier_split (D.input Z c m)
        commitment prompt output proof)
      have h1 := hFb c m
      have h2 := hOne c m
      have h3 := hK c m
      have hmul := Nat.mul_le_mul h1 (Nat.add_le_add_right h3 1)
      omega
    have hStep3 : ∀ (c : Digest) (proof : TypedProof (D.F Z) (D.P Z)),
        ((D.readMore Z c).andThen fun m =>
          innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized.QueryBound
          (qMore + (1 + qFb * (qK + 1) + qOne)) := fun c proof =>
      queryBound_andThen (D.readMore Z c) _ qMore (1 + qFb * (qK + 1) + qOne) (hMore c)
        (fun m => hInner c m proof)
    have hStep2 : ∀ (proof : TypedProof (D.F Z) (D.P Z)),
        ((VerifierAndGoals.readConfig Z).andThen fun c =>
          (D.readMore Z c).andThen fun m =>
            innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized.QueryBound
          (1 + (qMore + (1 + qFb * (qK + 1) + qOne))) := fun proof =>
      queryBound_andThen (VerifierAndGoals.readConfig Z) _ 1 _ (queryBound_readConfig Z)
        (fun c => hStep3 c proof)
    have hStep1 := queryBound_andThen (parse prompt output form) _ qParse
      (1 + (qMore + (1 + qFb * (qK + 1) + qOne))) (hParse prompt output form) hStep2
    simp only [VerifierAndGoals.Fit.andThen_eq]
    exact queryBound_mono_det _ _ _ (by omega) hStep1

/-- Coarser uniform `queryBound_verify_of_bounds`, immediate corollary of the split bound. -/
theorem queryBound_verify_of_bounds (D : Description) (Z : PublicFiles) {Form : Type}
    (parse : Parser D Z Form) (qParse qMore qTVC qK : ℕ)
    (hParse : Parser.Within parse qParse)
    (hMore : ∀ c, (D.readMore Z c).toRandomized.QueryBound qMore)
    (hTVC : ∀ c m, tVC (D.input Z c m).queryLayout ≤ qTVC)
    (hK : ∀ c m, (D.input Z c m).queryLayout.K ≤ qK)
    (commitment : Commitment) (prompt output : List Token) (form : Form) :
    ((VerifierAndGoals.verify D Z parse commitment prompt output form).toRandomized).QueryBound
      (qParse + 1 + qMore + 1 + qTVC * (qK + 1)) := by
  unfold VerifierAndGoals.verify VerifierAndGoals.verifyAt
  cases InScope Z with
  | false => trivial
  | true =>
    simp only [↓reduceIte]
    have hInner : ∀ (c : Digest) (m : D.More) (proof : TypedProof (D.F Z) (D.P Z)),
        ((innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized).QueryBound
          (1 + qTVC * (qK + 1)) := fun c m proof => by
      refine queryBound_mono_det _ _ _ ?_ (queryBound_innerCompiledVerifier (D.input Z c m)
        commitment prompt output proof)
      exact Nat.add_le_add_left (Nat.mul_le_mul (hTVC c m) (Nat.add_le_add_right (hK c m) 1)) 1
    have hStep3 : ∀ (c : Digest) (proof : TypedProof (D.F Z) (D.P Z)),
        ((D.readMore Z c).andThen fun m =>
          innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized.QueryBound
          (qMore + (1 + qTVC * (qK + 1))) := fun c proof =>
      queryBound_andThen (D.readMore Z c) _ qMore (1 + qTVC * (qK + 1)) (hMore c)
        (fun m => hInner c m proof)
    have hStep2 : ∀ (proof : TypedProof (D.F Z) (D.P Z)),
        ((VerifierAndGoals.readConfig Z).andThen fun c =>
          (D.readMore Z c).andThen fun m =>
            innerCompiledVerifier (D.input Z c m) commitment prompt output proof).toRandomized.QueryBound
          (1 + (qMore + (1 + qTVC * (qK + 1)))) := fun proof =>
      queryBound_andThen (VerifierAndGoals.readConfig Z) _ 1 _ (queryBound_readConfig Z)
        (fun c => hStep3 c proof)
    have hStep1 := queryBound_andThen (parse prompt output form) _ qParse
      (1 + (qMore + (1 + qTVC * (qK + 1)))) (hParse prompt output form) hStep2
    simp only [VerifierAndGoals.Fit.andThen_eq]
    exact queryBound_mono_det _ _ _ (by omega) hStep1

/-! ## 5. Closing Upstream `GAPS.md` §70(c) with 10.62× Tighter Oracle-Split & `qVerInScope` (`2^{30.60}`) -/

/-- Exact number of rounds in a `WholeD` chain (`ds₁`, `ds₂`, `ds₃` plus 3 front/join rounds). -/
def wholeDRounds (D : OnBytes.Maker.WholeD) : ℕ :=
  1 + (D.ds₁.length + (1 + (D.ds₂.length + (1 + D.ds₃.length))))

/-- Exact per-public-files `K` parameter of FlashProve's `theDescription` (`KF DK DP + 1`). -/
def kOfFiles (Z : PublicFiles) : ℕ :=
  LPFD.Full.KF (dataAtFiles flashProveData Z).DK (dataAtFiles flashProveData Z).DP + 1

/-- Exact per-public-files total typed-query count `tVC` of FlashProve's `theDescription`. -/
def tvcOfFiles (Z : PublicFiles) : ℕ :=
  cntFrameFullD (dataAtFiles flashProveData Z).DK (dataAtFiles flashProveData Z).DP
    OnBytes.Flat.dsFull OnBytes.Slice.frD.xs
    (dataAtFiles flashProveData Z).G.c.first.binding.logLeaves
    (dataAtFiles flashProveData Z).G.k.oneTime.binding.logLeaves

/-- Exact per-public-files multi-block (`.fb`) typed-query count of FlashProve's `theDescription`.
Evaluates to **`67,390`** on full-size live parameters (only `9.4%` of `715,984`). -/
def tvcFbOfFiles (Z : PublicFiles) : ℕ :=
  4 + wholeDRounds ((dataAtFiles flashProveData Z).DK.at OnBytes.Slice.frS.P.T.a) +
    (OnBytes.Flat.dsFull.length + 1) +
    wholeDRounds ((dataAtFiles flashProveData Z).DP.at OnBytes.Slice.frS.P.T.a)

/-- Exact per-public-files single-block (`blk ≤ 1`) typed-query count (`tvcOfFiles Z - tvcFbOfFiles Z`).
Evaluates to **`648,594`** on full-size live parameters (`90.6%` of `715,984`). -/
def tvcOneOfFiles (Z : PublicFiles) : ℕ :=
  tvcOfFiles Z - tvcFbOfFiles Z

/-- **Tight Oracle-Kind-Split Per-Public-Files Bound (`qVerOfFilesSplit Z`):**
`10 + tvcFbOfFiles Z * (kOfFiles Z + 1) + tvcOneOfFiles Z`.
Evaluates to **`1,623,938,924` (`≈ 2^{30.60}`)** on full-size live files — **10.62× tighter** than
the unsplit bound `qVerOfFiles Z = 17,246,622,602` (`2^{34.01}`)! -/
def qVerOfFilesSplit (Z : PublicFiles) : ℕ :=
  10 + tvcFbOfFiles Z * (kOfFiles Z + 1) + tvcOneOfFiles Z

/-- **Tight Universal Constant (`qVerInScope := 1,623,938,924 ≈ 2^{30.60}`):**
Exact raw 256-bit hash-query bound for EVERY call of FlashProve's
`systemOfRecord (atSecondHashFunction theDescription) Z s` across ALL `Z : PublicFiles`!
Saves **29.40 bits** over the loose `10 + 2^20 * 2^40` (`2^{60}`) fallback:
- `InScope Z = false` ⇒ `0` queries (`≤ 1,623,938,924`),
- `InScope Z = true`, `live = false` ⇒ `20,897` queries (`≤ 1,623,938,924`),
- `InScope Z = true`, `live = true` ⇒ `1,623,938,924` queries (exact match: `10 + 67,390 * (24,087 + 1) + 648,594`!). -/
def qVerInScope : ℕ := 1623938924

/-- Legacy unsplit per-public-files bound (`10 + tvcOfFiles Z * (kOfFiles Z + 1)`).
Prefer `qVerOfFilesSplit Z` (10.62× tighter). -/
def qVerOfFiles (Z : PublicFiles) : ℕ :=
  10 + tvcOfFiles Z * (kOfFiles Z + 1)

/-- Legacy loose fallback constant (`10 + 2^20 * 2^40 ≈ 2^{60}`).
Deprecated for concrete security claims — use `qVerInScope = 1,623,938,924` (`≈ 2^{30.60}`,
saving 29.40 bits!). -/
def qVerUniversal : ℕ :=
  10 + 2 ^ 20 * 2 ^ 40

theorem tvcOfFiles_le (Z : PublicFiles) : tvcOfFiles Z ≤ 2 ^ 20 := by
  simpa [tvcOfFiles, theQueries] using (frameFitFullD_parts (fit_theLay Z)).hcnt

theorem kOfFiles_succ_le (Z : PublicFiles) : kOfFiles Z + 1 ≤ 2 ^ 40 := by
  have h := (frameFitFullD_parts (fit_theLay Z)).hK40
  unfold kOfFiles
  omega

theorem input_K_eq (Z : PublicFiles) (c : Digest) (m : List (Dig 256)) :
    ((descriptionOfDataOnBytes flashProveData).input Z c m).queryLayout.K = kOfFiles Z := rfl

theorem input_tVC_eq (Z : PublicFiles) (c : Digest) (m : List (Dig 256)) :
    tVC ((descriptionOfDataOnBytes flashProveData).input Z c m).queryLayout = tvcOfFiles Z := by
  rw [input_W flashProveData Z c m]
  exact tVC_wireOfFullD ..

theorem input_tVCFb_eq (Z : PublicFiles) (c : Digest) (m : List (Dig 256)) :
    tVCFb ((descriptionOfDataOnBytes flashProveData).input Z c m).queryLayout = tvcFbOfFiles Z := by
  unfold tVCFb tvcFbOfFiles wholeDRounds
  have hT : (((descriptionOfDataOnBytes flashProveData).input Z c m).protocol).offline.shape.length =
      1 + (((dataAtFiles flashProveData Z).DK.at OnBytes.Slice.frS.P.T.a).ds₁.length +
        (1 + (((dataAtFiles flashProveData Z).DK.at OnBytes.Slice.frS.P.T.a).ds₂.length +
          (1 + ((dataAtFiles flashProveData Z).DK.at OnBytes.Slice.frS.P.T.a).ds₃.length)))) := by
    exact OnBytes.K.Arm.length_sh ..
  have hL : (((descriptionOfDataOnBytes flashProveData).input Z c m).protocol).link.shape.length =
      OnBytes.Flat.dsFull.length + 1 := by
    exact length_linkW ..
  have hB : (((descriptionOfDataOnBytes flashProveData).input Z c m).protocol).onlineBatch.loc.shape.length =
      1 + (((dataAtFiles flashProveData Z).DP.at OnBytes.Slice.frS.P.T.a).ds₁.length +
        (1 + (((dataAtFiles flashProveData Z).DP.at OnBytes.Slice.frS.P.T.a).ds₂.length +
          (1 + ((dataAtFiles flashProveData Z).DP.at OnBytes.Slice.frS.P.T.a).ds₃.length)))) := by
    exact OnBytes.K.Arm.length_sh ..
  rw [hT, hL, hB]

theorem input_tVCOne_eq (Z : PublicFiles) (c : Digest) (m : List (Dig 256)) :
    tVCOne ((descriptionOfDataOnBytes flashProveData).input Z c m).queryLayout = tvcOneOfFiles Z := by
  have hSum := tVCFb_add_tVCOne ((descriptionOfDataOnBytes flashProveData).input Z c m).queryLayout
  rw [input_tVC_eq Z c m, input_tVCFb_eq Z c m] at hSum
  unfold tvcOneOfFiles
  omega

theorem tvcFbOfFiles_le_tvcOfFiles (Z : PublicFiles) : tvcFbOfFiles Z ≤ tvcOfFiles Z := by
  have hSum := tVCFb_add_tVCOne ((descriptionOfDataOnBytes flashProveData).input Z (fun _ => false) []).queryLayout
  rw [input_tVC_eq, input_tVCFb_eq] at hSum
  omega

theorem qVerOfFilesSplit_le_unsplit (Z : PublicFiles) : qVerOfFilesSplit Z ≤ qVerOfFiles Z := by
  unfold qVerOfFilesSplit qVerOfFiles tvcOneOfFiles
  have hFbLe := tvcFbOfFiles_le_tvcOfFiles Z
  have hOne : tvcOfFiles Z - tvcFbOfFiles Z ≤ (tvcOfFiles Z - tvcFbOfFiles Z) * (kOfFiles Z + 1) :=
    Nat.le_mul_of_pos_right _ (Nat.succ_pos _)
  have hSplit : tvcFbOfFiles Z * (kOfFiles Z + 1) + (tvcOfFiles Z - tvcFbOfFiles Z) * (kOfFiles Z + 1) =
      tvcOfFiles Z * (kOfFiles Z + 1) := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hFbLe]
  omega

theorem qVerOfFiles_le_universal (Z : PublicFiles) : qVerOfFiles Z ≤ qVerUniversal := by
  unfold qVerOfFiles qVerUniversal
  exact Nat.add_le_add_left (Nat.mul_le_mul (tvcOfFiles_le Z) (kOfFiles_succ_le Z)) 10

private theorem dk_built_dead (Z : PublicFiles)
    (h : protocolDataWellFormed (asDescriptionFiles Z) = false) :
    (dataAtFiles flashProveData Z).DK = deadW := by
  show flashProveData.keyRoundsOrEmpty (asDescriptionFiles Z) = deadW
  unfold DescriptionData.keyRoundsOrEmpty
  rw [show flashProveData.live = protocolDataWellFormed from theLay_live, h]
  rfl

private theorem dp_built_dead (Z : PublicFiles)
    (h : protocolDataWellFormed (asDescriptionFiles Z) = false) :
    (dataAtFiles flashProveData Z).DP = deadW := by
  show flashProveData.proofRoundsOrEmpty (asDescriptionFiles Z) = deadW
  unfold DescriptionData.proofRoundsOrEmpty
  rw [show flashProveData.live = protocolDataWellFormed from theLay_live, h]
  rfl

private theorem dep_built_dead (Z : PublicFiles)
    (h : protocolDataWellFormed (asDescriptionFiles Z) = false) :
    (dataAtFiles flashProveData Z).G.c.first.binding.logLeaves = 0 ∧
    (dataAtFiles flashProveData Z).G.k.oneTime.binding.logLeaves = 0 := by
  have hg : (dataAtFiles flashProveData Z).G = theDeadPlan (asDescriptionFiles Z) := by
    show flashProveData.filesParametersOrDefault (asDescriptionFiles Z) = _
    unfold DescriptionData.filesParametersOrDefault
    rw [show flashProveData.live = protocolDataWellFormed from theLay_live, h]
    rfl
  rw [hg]
  exact ⟨rfl, rfl⟩

private theorem wholeDRounds_of_lenE (D : OnBytes.Maker.WholeD) (a l₁ l₂ l₃ : ℕ)
    (h₁ : Johnson.G.lenE 0 D.ds₁ = l₁)
    (h₂ : Johnson.G.lenE 0 D.ds₂ = l₂)
    (h₃ : Johnson.G.lenE 0 D.ds₃ = l₃) :
    wholeDRounds (D.at a) = 1 + (l₁ + (1 + (l₂ + (1 + l₃)))) := by
  unfold wholeDRounds
  have e1 : (D.at a).ds₁ = D.ds₁ := rfl
  have e2 : (D.at a).ds₂ = D.ds₂ := rfl
  have e3 : (D.at a).ds₃ = D.ds₃ := rfl
  rw [e1, e2, e3,
    Johnson.G.length_of_lenE h₁,
    Johnson.G.length_of_lenE h₂,
    Johnson.G.length_of_lenE h₃]

/-- **Exact In-Scope Quantitative Theorem (`qVerOfFilesSplit_le_inScope`):**
For EVERY `Z : PublicFiles` with `InScope Z = true`, the oracle-kind-split query count satisfies
`qVerOfFilesSplit Z ≤ qVerInScope = 1,623,938,924` (`≈ 2^{30.60}`)! -/
theorem qVerOfFilesSplit_le_inScope (Z : PublicFiles) (hScope : InScope Z = true) :
    qVerOfFilesSplit Z ≤ qVerInScope := by
  cases hLive : protocolDataWellFormed (asDescriptionFiles Z) with
  | true =>
    have hDK : (dataAtFiles flashProveData Z).DK = Johnson.G.writtenKFull :=
      FlashProve.key_built_written Z hScope hLive
    have hDP : (dataAtFiles flashProveData Z).DP = Johnson.G.writtenPFull :=
      FlashProve.proof_built_written Z hScope hLive
    have hDepP : (dataAtFiles flashProveData Z).G.c.first.binding.logLeaves = 6 :=
      FlashProve.depth_the Z hScope hLive
    have hDepK : (dataAtFiles flashProveData Z).G.k.oneTime.binding.logLeaves = 0 :=
      FlashProve.depthReqT_the Z hLive (fun _ => false) []
    have hTvc : tvcOfFiles Z = 715984 := by
      unfold tvcOfFiles
      rw [hDK, hDP, hDepP, hDepK, cntFrameFullD_landed, Johnson.G.cntFrameFull_written]
    have hK : kOfFiles Z ≤ 24087 := by
      unfold kOfFiles LPFD.Full.KF PV.Front.KFull OnBytes.Flat.kThree
      rw [hDK, hDP]
      have h1 := Johnson.G.blocks_keyFull
      have h2 := Johnson.G.blocks_proofFull
      have h3 : Run.PQ.kMax (fun e k => (Run.bsRound Fmt.Fld.two e k).b) OnBytes.Slice.frD.ds ≤ 140 := by
        rw [OnBytes.Slice.fr_ds_C]
        exact VerifiableInference.OnPublicFiles.kMax_frRds_le
      omega
    have hFb : tvcFbOfFiles Z = 67390 := by
      unfold tvcFbOfFiles
      rw [hDK, hDP, Johnson.G.writtenKFull_eq, Johnson.G.writtenPFull_eq,
          wholeDRounds_of_lenE Johnson.G.dKeyFull _ _ _ _
            Johnson.G.len_keyFull.1 Johnson.G.len_keyFull.2.1 Johnson.G.len_keyFull.2.2,
          wholeDRounds_of_lenE Johnson.G.dProofFull _ _ _ _
            Johnson.G.len_proofFull.1 Johnson.G.len_proofFull.2.1 Johnson.G.len_proofFull.2.2,
          (length_linkW _ _ _ _ _).symm.trans sibF_len]
    unfold qVerOfFilesSplit tvcOneOfFiles qVerInScope
    rw [hTvc, hFb]
    omega
  | false =>
    have hDK := dk_built_dead Z hLive
    have hDP := dp_built_dead Z hLive
    have ⟨hDepP, hDepK⟩ := dep_built_dead Z hLive
    have hTvc : tvcOfFiles Z = 13555 := by
      unfold tvcOfFiles
      rw [hDK, hDP, hDepP, hDepK]
      exact cntFrameFullD_dead
    have hK : kOfFiles Z ≤ 24087 := by
      unfold kOfFiles LPFD.Full.KF PV.Front.KFull OnBytes.Flat.kThree
      rw [hDK, hDP]
      have h0 : OnBytes.Flat.blocksT Fmt.Fld.two (deadW.ds₁ ++ (deadW.ds₂ ++ deadW.ds₃)) = 0 := rfl
      have h3 : Run.PQ.kMax (fun e k => (Run.bsRound Fmt.Fld.two e k).b) OnBytes.Slice.frD.ds ≤ 140 := by
        rw [OnBytes.Slice.fr_ds_C]
        exact VerifiableInference.OnPublicFiles.kMax_frRds_le
      omega
    have hFb : tvcFbOfFiles Z = 52 := by
      unfold tvcFbOfFiles wholeDRounds
      rw [hDK, hDP]
      have hds : OnBytes.Flat.dsFull.length + 1 = 42 :=
        (length_linkW _ _ _ _ _).symm.trans sibF_len
      change 4 + (1 + (0 + (1 + (0 + (1 + 0))))) + (OnBytes.Flat.dsFull.length + 1) +
        (1 + (0 + (1 + (0 + (1 + 0))))) = 52
      rw [hds]
    unfold qVerOfFilesSplit tvcOneOfFiles qVerInScope
    rw [hTvc, hFb]
    omega

/-- **HEADLINE THEOREM (Closes Upstream `GAPS.md` §70(c), Tight Oracle-Kind-Split Per-Files Form):**
One call of FlashProve's verifier `systemOfRecord (atSecondHashFunction theDescription) Z s`
makes at most `qVerOfFilesSplit Z` raw 256-bit hash queries (`1,623,938,924 ≈ 2^{30.60}` on
full-size live files — **10.62× tighter** than `qVerOfFiles Z`), for EVERY commitment, prompt,
output, and proof — with ZERO unproved hypotheses! -/
theorem verify_hash_query_bound_split_at (Z : PublicFiles) (s : IntegerTransformer.Settings)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (systemOfRecord (atSecondHashFunction theDescription) Z s).Proof) :
    ((systemOfRecord (atSecondHashFunction theDescription) Z s).verify
        commitment prompt output proof).toRandomized.QueryBound (qVerOfFilesSplit Z) := by
  suffices h : ∀ (D : Description) (_ : D = descriptionOfDataOnBytes flashProveData)
      (proof : (systemOfRecord D Z s).Proof),
      ((systemOfRecord D Z s).verify commitment prompt output proof).toRandomized.QueryBound
        (qVerOfFilesSplit Z) by
    exact h (atSecondHashFunction theDescription) theDescription_eq proof
  rintro _ rfl proof
  have hMore : ∀ c, ((descriptionOfDataOnBytes flashProveData).readMore Z c).toRandomized.QueryBound 7 := by
    intro c
    have hl : (OnBytes.K.Arm.Pub.ssOf (OnBytes.K.Arm.Pub.par7 OnBytes.Tie.recordGround Z.pol Z.KL Z.lay) c).length ≤ 7 := by
      unfold OnBytes.K.Arm.Pub.ssOf OnBytes.K.Arm.Pub.par7
      rw [List.length_map]
      split <;> simp
    rw [readMore_built]
    exact queryBound_mono_det _ _ _ hl (queryBound_asks _)
  have hBound := queryBound_verify_of_split_bounds (descriptionOfDataOnBytes flashProveData) Z
    ((descriptionOfDataOnBytes flashProveData).parse Z) 1 7
    (tvcFbOfFiles Z) (tvcOneOfFiles Z) (kOfFiles Z)
    (descriptionOfDataOnBytes_within flashProveData Z) hMore
    (fun c m => le_of_eq (input_tVCFb_eq Z c m))
    (fun c m => le_of_eq (input_tVCOne_eq Z c m))
    (fun c m => le_of_eq (input_K_eq Z c m))
    commitment prompt output proof
  exact queryBound_mono_det _ _ _ (by unfold qVerOfFilesSplit; omega) hBound

/-- **HEADLINE THEOREM (Closes Upstream `GAPS.md` §70(c), Tight Constant `qVerInScope = 1,623,938,924 ≈ 2^{30.60}`):**
Unconditionally across EVERY `Z : PublicFiles`, `s`, `commitment`, `prompt`, `output`, and `proof`,
one call of FlashProve's `systemOfRecord (atSecondHashFunction theDescription) Z s` makes at most
**`qVerInScope = 1,623,938,924` (`≈ 2^{30.60}`)** raw 256-bit hash queries — **29.40 bits tighter**
than `qVerUniversal = 10 + 2^60`! -/
theorem verify_hash_query_bound_inScope (Z : PublicFiles) (s : IntegerTransformer.Settings)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (systemOfRecord (atSecondHashFunction theDescription) Z s).Proof) :
    ((systemOfRecord (atSecondHashFunction theDescription) Z s).verify
        commitment prompt output proof).toRandomized.QueryBound qVerInScope := by
  cases hScope : InScope Z with
  | false =>
    change ((VerifierAndGoals.verify (atSecondHashFunction theDescription) Z
      ((atSecondHashFunction theDescription).parse Z) commitment prompt output proof).toRandomized).QueryBound
      qVerInScope
    unfold VerifierAndGoals.verify VerifierAndGoals.verifyAt
    simp [hScope]
    trivial
  | true =>
    exact queryBound_mono_det _ _ _ (qVerOfFilesSplit_le_inScope Z hScope)
      (verify_hash_query_bound_split_at Z s commitment prompt output proof)

/-- Legacy per-files unsplit form (`qVerOfFiles Z`), immediate corollary of `verify_hash_query_bound_split_at`. -/
theorem verify_hash_query_bound_at (Z : PublicFiles) (s : IntegerTransformer.Settings)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (systemOfRecord (atSecondHashFunction theDescription) Z s).Proof) :
    ((systemOfRecord (atSecondHashFunction theDescription) Z s).verify
        commitment prompt output proof).toRandomized.QueryBound (qVerOfFiles Z) :=
  queryBound_mono_det _ _ _ (qVerOfFilesSplit_le_unsplit Z)
    (verify_hash_query_bound_split_at Z s commitment prompt output proof)

/-- Legacy loose fallback constant (`qVerUniversal = 10 + 2^60`).
Prefer `verify_hash_query_bound_inScope` (`qVerInScope = 1,623,938,924 ≈ 2^{30.60}`, 29.40 bits tighter). -/
theorem verify_hash_query_bound_universal (Z : PublicFiles) (s : IntegerTransformer.Settings)
    (commitment : Commitment) (prompt output : List Token)
    (proof : (systemOfRecord (atSecondHashFunction theDescription) Z s).Proof) :
    ((systemOfRecord (atSecondHashFunction theDescription) Z s).verify
        commitment prompt output proof).toRandomized.QueryBound qVerUniversal :=
  queryBound_mono_det _ _ _ (qVerOfFiles_le_universal Z)
    (verify_hash_query_bound_at Z s commitment prompt output proof)

end StarkLensBridge.Batch
