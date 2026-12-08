-- Copyright 2026 StarkLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
StarkLensBridge/AxiomAudit.lean:
Concrete non-vacuity witnesses, adversarial negative counterexamples, and **100% complete
`#print axioms` audit of ALL 285 public theorems** (131 Phase 2 `StarkLensBridge.NonZk.*` /
`StarkLensBridge.Batch.*` + 154 Phase 3 `StarkLensBridge.Link.*`) across all 11 library modules.

Confirms:
1. Every headline theorem is concretely satisfiable (non-vacuous), including:
   - `verifyNonZkGate`, `parseNonZkTail`, `non_zk_policy_bytes_domain_separation` (`Fmt.configBytes`)
   - `leafTag_injective_at_zero_salt`, `leafTagWord_decodes_exact` (4 fields), `leafTagWord_eq_fmt_leafPlace`
   - `bchksBound_zero_blinding_ratio`, `bchks46_zero_blinding`
   - `sound_of_verify_nonzk_anchor_at` AND `batch_m_shared_chain_sound` (concrete 1-round `depthReq = 8`, `M = 256` witness!)
   - `linBinding_slot_binding_or_collision` & `linBinding_slot_binding_of_noClash` instantiated on
     **finite 256-bit digests `Iop.Dig 256`** (`depthReq = 8`, `Salt = Unit`)
   - `verify_hash_query_bound_inScope` (`qVerInScope = 1,623,938,924 ≈ 2^{30.60}`) &
     `tight_soundnessError_le_union` at realistic `t = 2^{32}, M = 64`
2. Negative security boundaries are tight:
   - `mi_steer` rejected under `non_zk = 0` (policy gate & byte parser)
   - `mi_steer > 256` & `mi_tap > 256` & `listed ≠ 0` rejected fail-closed
   - bare 9-byte `"mi_steer "` boundary matches `blocks/frame/parameters.h:244`
   - `non_zk = 1` rejected without `-allow-non-zk`
   - `salt = 0` and anchor-only (`hasEntryFile = false`) rejected under `non_zk = 0`
   - `nonzk_not_index_private`: 1-query distinguisher breaks `ZKCP.HasIndexPrivacy` at `lam = 256`
   - Batch overflow rejected (`M = 65 > 2^6`, `M = 257 > 2^8`)
3. All **285 public theorems** across all 11 library modules depend STRICTLY on Lean's standard axioms
   `[propext, Classical.choice, Quot.sound]` (zero `sorryAx`, zero `Lean.ofReduceBool`,
   zero custom axioms).
-/
import StarkLensBridge.NonZk.Params
import StarkLensBridge.NonZk.ZeroSaltCoding
import StarkLensBridge.NonZk.ZeroBlindingRS
import StarkLensBridge.NonZk.AnchorOnlySound
import StarkLensBridge.Batch.VerifierQueryBound
import StarkLensBridge.Batch.BatchMSound
import StarkLensBridge.Link.FieldIso
import StarkLensBridge.Link.TranscriptBinding
import StarkLensBridge.Link.LimbRanges
import StarkLensBridge.Link.GGroupWire
import StarkLensBridge.Link.SoundStarkLens

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

noncomputable section

namespace StarkLensBridge.AxiomAudit

open StarkLensBridge.NonZk StarkLensBridge.Batch StarkLensBridge.Link
open TypedOracleCompiler.Iop TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Compile.Batch.Cms
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout
open Rom ZKCP VerifiableInference
open scoped ENNReal

/-! ## 1. Non-Vacuity Witnesses & Negative Counterexamples — `NonZk/Params.lean` -/

/-- Sample base lines with `salt = 0`, `listed = 0`, `tableRandom = 0` (`non_zk 1` style). -/
def sampleBaseLinesZeroSalt : OnBytes.Params.Lines :=
  { (default : OnBytes.Params.Lines) with
    sec := 128, slots := 64, salt := 0, listed := 0, tableData := 4096, tableRandom := 0 }

/-- Sample base lines with `salt = 40`, `listed = 0` (standard ZK mode). -/
def sampleBaseLinesZk : OnBytes.Params.Lines :=
  { (default : OnBytes.Params.Lines) with
    sec := 128, slots := 64, salt := 40, listed := 0, tableData := 4096, tableRandom := 256 }

/-- Non-vacuity witness: `non_zk 1` + `salt 0` + `listed 0` + `mi_tap 16` + `mi_steer 16` +
`-allow-non-zk` + anchor-only (`hasEntryFile = false`, `entryIndex = 0`) is admitted! -/
example :
    let ext : NonZkPolicyExt :=
      { lines := { base := sampleBaseLinesZeroSalt, nonZk := true }
        miTapSlots := 16
        miSteerSlots := 16
        allowNonZkFlag := true
        hasEntryFile := false
        entryIndex := 0 }
    verifyNonZkGate ext = .ok () ∧ isAnchorOnly ext = true := by
  decide

/-- Byte-level non-vacuity witness: `parseNonZkTail` accepts `"non_zk 1\nmi_steer 16\n"`
with `salt = 0` and extracts `nonZk = true`. -/
example :
    ∃ ln rest,
      parseNonZkTail sampleBaseLinesZeroSalt ("non_zk 1\nmi_steer 16\n".toUTF8.toList) =
        .ok (ln, rest) ∧ ln.nonZk = true :=
  ⟨{ base := sampleBaseLinesZeroSalt, nonZk := true },
    "mi_steer 16\n".toUTF8.toList, by decide +kernel, rfl⟩

/-- Genuine `Fmt.configBytes` preimage separation witness: two policy ByteArrays differing in
`non_zk` bytes produce distinct `Fmt.configBytes (f :: tail)` preimages! -/
example :
    let f₁ := "non_zk 0\n".toUTF8
    let f₂ := "non_zk 1\n".toUTF8
    Fmt.configBytes [f₁, ByteArray.empty] ≠ Fmt.configBytes [f₂, ByteArray.empty] := by
  intro f₁ f₂ hEq
  have hf := configBytes_head_inj (by decide +kernel) (by decide +kernel) hEq
  have hne : f₁ ≠ f₂ := by decide +kernel
  exact hne hf

/-- **Negative Counterexample 1:** `mi_steer 16` under `non_zk = 0` is rejected fail-closed! -/
example :
    let ext : NonZkPolicyExt :=
      { lines := { base := sampleBaseLinesZk, nonZk := false }
        miSteerSlots := 16
        allowNonZkFlag := true
        hasEntryFile := true
        entryIndex := 0 }
    verifyNonZkGate ext = .error "policy-mi-steer-requires-non-zk" := by
  decide

/-- **Negative Counterexample 2:** Byte-level parser rejects `"mi_steer 16\n"` when `non_zk`
is omitted (default `non_zk = 0`), matching `blocks/frame/parameters.h:247`. -/
example :
    parseNonZkTail sampleBaseLinesZk ("mi_steer 16\n".toUTF8.toList) =
      .error "parameter-mi-steer-requires-non-zk" := by
  decide +kernel

/-- **Negative Counterexample 3:** `miSteerSlots = 257 > 256` and `miTapSlots = 257 > 256` and
`listed = 1 ≠ 0` are all rejected fail-closed (`cp_verify.cpp:1093-1160`, `parameters.h:216`). -/
example :
    verifyNonZkGate { lines := { base := sampleBaseLinesZeroSalt, nonZk := true },
                      miTapSlots := 257, miSteerSlots := 0,
                      allowNonZkFlag := true, hasEntryFile := false, entryIndex := 0 } =
      .error "policy-mi-tap-slots" ∧
    verifyNonZkGate { lines := { base := sampleBaseLinesZeroSalt, nonZk := true },
                      miTapSlots := 0, miSteerSlots := 257,
                      allowNonZkFlag := true, hasEntryFile := false, entryIndex := 0 } =
      .error "policy-mi-steer-slots" ∧
    verifyNonZkGate { lines := { base := { sampleBaseLinesZeroSalt with listed := 1 }, nonZk := true },
                      miTapSlots := 0, miSteerSlots := 0,
                      allowNonZkFlag := true, hasEntryFile := false, entryIndex := 0 } =
      .error "parameter-range: listed" := by
  decide

/-- **Negative Counterexample 4:** `non_zk 1` without `-allow-non-zk` is rejected fail-closed. -/
example :
    let ext : NonZkPolicyExt :=
      { lines := { base := sampleBaseLinesZeroSalt, nonZk := true }
        miSteerSlots := 0
        allowNonZkFlag := false
        hasEntryFile := true
        entryIndex := 0 }
    verifyNonZkGate ext = .error "non-zk-not-allowed" := by
  decide

/-- **Negative Counterexample 5:** `salt = 0` under `non_zk = 0` is rejected fail-closed. -/
example :
    let ext : NonZkPolicyExt :=
      { lines := { base := sampleBaseLinesZeroSalt, nonZk := false }
        miSteerSlots := 0
        allowNonZkFlag := true
        hasEntryFile := true
        entryIndex := 0 }
    verifyNonZkGate ext = .error "parameter-range: salt" := by
  decide

/-- **Negative Counterexample 6:** Anchor-only (`hasEntryFile = false`) under `non_zk = 0`
is rejected fail-closed. -/
example :
    let ext : NonZkPolicyExt :=
      { lines := { base := sampleBaseLinesZk, nonZk := false }
        miSteerSlots := 0
        allowNonZkFlag := true
        hasEntryFile := false
        entryIndex := 0 }
    verifyNonZkGate ext = .error "internal-cp-cut" := by
  decide

/-! ## 2. Non-Vacuity Witnesses — `NonZk/ZeroSaltCoding.lean` -/

/-- Non-vacuity witness for `leafTag_injective_at_zero_salt`, `zero_salt_leaf_ne_salted_leaf`,
`zero_salt_leaf_ne_non_leaf`, 4-field `leafTagWord_decodes_exact`, `leafTagWord_eq_fmt_leafPlace`,
and `leafBytes_zero_salt`. -/
example :
    leafTagWord .leafStoredMain 0 64 0 ≠ leafTagWord .leafStoredMain 0 64 40 ∧
    leafTagWord .leafMain 0 0 0 ≠ nonLeafTagWord .treeNode 0 ∧
    leafTagWord .leafBinding 0 4 0 ≠ nonLeafTagWord .bindingNode 0 ∧
    leafTagWord .leafMain 0 0 0 ≠ nonLeafTagWord .publishedId 0 ∧
    (leafTagWord .leafStoredMain 0 64 0).toNat = 174 + 2 ^ 16 * _root_.Fmt.leafPlace 0 64 0 ∧
    leafBytes 128 0 = 1040 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact zero_salt_leaf_ne_salted_leaf (by omega) (by omega) (by omega) (by omega) (by decide)
  · exact zero_salt_leaf_ne_non_leaf rfl rfl (by omega) (by omega) (by omega)
  · exact zero_salt_leaf_ne_non_leaf rfl rfl (by omega) (by omega) (by omega)
  · exact zero_salt_leaf_ne_non_leaf rfl rfl (by omega) (by omega) (by omega)
  · exact leafTagWord_eq_fmt_leafPlace (by omega) (by omega) (by omega)
  · exact (leafBytes_zero_salt 128).2

/-! ## 3. Non-Vacuity Witnesses — `NonZk/ZeroBlindingRS.lean` -/

/-- Non-vacuity witness at realistic FlashProve / Llama-3-8B code parameters
(`n = 2^23`, `l = 2^20`, `r = 256`, `e = 2^21`):
dropping blinding tail `r = 256 → 0` strictly decreases rate, strictly increases distance,
preserves Johnson regime, non-increases `listMax` and `bchksM`, and bounds the `ρ^{-3/2}`
`bchksBound` ratio cleanly via `bchksBound_zero_blinding_ratio`! -/
example :
    let n : ℕ := 2 ^ 23
    let l : ℕ := 2 ^ 20
    let r : ℕ := 256
    let e : ℕ := 2 ^ 21
    ((l : ℝ) / (n : ℝ)) < (((l + r : ℕ) : ℝ) / (n : ℝ)) ∧
    n - (l + r) + 1 < n - l + 1 ∧
    Cb.InJohnson n (n - l + 1) e ∧
    Cb.listMax n (n - l + 1) e ≤ Cb.listMax n (n - (r + l) + 1) e ∧
    Cb.bchksM n (l - 1) e ≤ Cb.bchksM n (r + l - 1) e ∧
    Cb.bchksBound n (l - 1) e ≤
      (((r + l - 1 : ℕ) : ℝ) / ((l - 1 : ℕ) : ℝ) *
        Real.sqrt (((r + l - 1 : ℕ) : ℝ) / ((l - 1 : ℕ) : ℝ))) *
        Cb.bchksBound n (r + l - 1) e := by
  intro n l r e
  have hJ_zk : Cb.InJohnson n (n - (r + l) + 1) e := by
    unfold Cb.InJohnson
    norm_num [n, l, r, e]
  have hJ_k : n * (r + l - 1) < (n - e) ^ 2 := by
    norm_num [n, l, r, e]
  refine ⟨rs_rate_zero_blinding_lt (by norm_num [n]) (by norm_num [r]),
    rs_distance_zero_blinding_gt (by norm_num [r]) (by norm_num [n, l, r]),
    inJohnson_zero_blinding hJ_zk,
    listMax_zero_blinding_le (by norm_num [l]) (by norm_num [n, l, r]) hJ_zk,
    bchksM_zero_blinding_le (by norm_num [l, r]) hJ_k,
    bchksBound_zero_blinding_ratio (by norm_num [l]) (by norm_num [l, r]) hJ_k⟩

/-- Concrete non-vacuity witness for `bchks46_zero_blinding` over Goldilocks `Cb.Gl.F`/`Cb.Gl.E`
at `n = 8, l = 2, r = 1, e = 1` using distinct evaluation points `fun i : Fin 8 => (i.val : Cb.Gl.F)`. -/
example (u₀ u₁ : Fin 8 → Cb.Gl.E) :
    let x : Fin 8 → Cb.Gl.F := fun i => (i.val : Cb.Gl.F)
    (Prob.cnt (fun z : Cb.Gl.E => ∃ A : Finset (Fin 8), 8 ≤ A.card + 1 ∧
      Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) 1 (fun j => u₀ j + z * u₁ j) A ∧
      ¬ (Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) 1 u₀ A ∧
         Cb.OnRS (fun j => algebraMap Cb.Gl.F Cb.Gl.E (x j)) 1 u₁ A)) : ℝ) ≤
      Cb.bchksBound 8 1 1 := by
  intro x
  have hinj : Function.Injective x := by
    intro a b hab
    have hval : a.val % Code.pGold = b.val % Code.pGold := by
      have := congrArg ZMod.val hab
      simpa [x, ZMod.val_natCast] using this
    have hp : 8 < Code.pGold := by unfold Code.pGold; norm_num
    have ha : a.val < Code.pGold := lt_trans a.isLt hp
    have hb : b.val < Code.pGold := lt_trans b.isLt hp
    rw [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hval
    exact Fin.ext hval
  exact bchks46_zero_blinding (n := 8) (l := 2) (r := 1) (e := 1) x hinj
    (by omega) (by omega) (by norm_num) u₀ u₁

/-! ## 4. Concrete Non-Vacuity Witnesses for `sound_of_verify_nonzk_anchor_at` &
`batch_m_shared_chain_sound` (at `depthReq = 8, M = 256`) + `nonzk_not_index_private` -/

/-- Minimal 1-round `Iop.Round` (zero oracle positions, trivial challenge `Unit`). -/
abbrev witnessRound : Iop.Round where
  Orc := Unit
  Pos := Empty
  Sym := fun p => p.elim
  rd := fun _ p => p.elim
  Plain := Unit
  Chal := Unit
  dOrc := ()
  dPlain := ()
  finChalT := fun _ => inferInstance
  neChal := ⟨()⟩

abbrev witnessRAnn : Iop.RAnn witnessRound where
  kind := .lo
  M0 := Unit
  Mj := Unit × Unit
  split := ⟨fun m => ((), m), fun p => p.2, fun _ => rfl, fun ⟨(), _⟩ => rfl⟩
  P0 := Unit
  Pj := Unit
  pl0 := fun _ => ()
  plj := fun m => m.2
  plain := ⟨fun _ => ((), ()), fun _ => (), fun _ => rfl, fun ⟨(), ()⟩ => rfl⟩
  own := fun p => p.elim

/-- Concrete `HolographicProtocol Unit Unit` with 1 offline round and `maxBatchSize = 256` (`2^8`),
proving joint satisfiability (non-vacuity) of EVERY hypothesis of `sound_of_verify_nonzk_anchor_at`,
`soundManyProofs_nonzk_anchor_at`, and `batch_m_shared_chain_sound`! -/
abbrev witnessProto : HolographicProtocol Unit Unit where
  wordLength := 0
  Symbol := Unit
  EncodingRandomness := Unit
  encodingRandomnessIsFinite := inferInstance
  encodingRandomnessIsNonempty := ⟨()⟩
  encodeIndex := fun _ _ p => p.elim0
  OutOfDomainSeed := Unit
  outOfDomainSeedIsFinite := inferInstance
  outOfDomainSeedIsNonempty := ⟨()⟩
  OutOfDomainAnswer := Unit
  honestOutOfDomainAnswer := fun _ _ _ => ()
  hasCollisionAt := fun _ _ => False
  decodeIndex := fun _ _ => some ()
  offline :=
    { shape := [witnessRound], blinded := fun p => p.elim Empty.elim Empty.elim,
      extReads := fun _ _ => ∅, reads := fun _ _ _ => ∅, accept := fun _ _ _ => true }
  link :=
    { shape := [], blinded := fun p => p.elim,
      extReads := fun _ _ => ∅, reads := fun _ _ _ => ∅, accept := fun _ _ _ => true }
  maxBatchSize := 256
  onlineBatch :=
    { loc :=
        { shape := [], blinded := fun p => p.elim,
          extReads := fun _ _ => ∅, reads := fun _ _ _ => ∅, accept := fun _ _ _ => true }
      ann := PUnit.unit }
  honestOfflineProver :=
    { Coin := Unit, finCoin := inferInstance, neCoin := ⟨()⟩,
      ext := fun _ p => p.elim0, strat := fun _ _ _ => (((), ()), fun _ => PUnit.unit),
      Bad := ∅, Hid := fun _ _ => ∅ }
  honestLinkProver :=
    { Coin := Unit, finCoin := inferInstance, neCoin := ⟨()⟩,
      ext := fun _ => (fun p => p.elim0, fun p => p.elim0),
      strat := fun _ _ _ => PUnit.unit, Bad := ∅, Hid := fun _ _ => ∅ }
  honestOnlineBatchProver :=
    { Coin0 := Unit, Coin := Unit, finCoin0 := inferInstance, neCoin0 := ⟨()⟩,
      finCoin := inferInstance, neCoin := ⟨()⟩, ext := fun _ p => p.elim0,
      strat0 := fun _ _ => PUnit.unit, strat := fun _ _ _ _ => PUnit.unit,
      Bad := ∅, Hid := fun _ _ => ∅, stop0 := fun _ => false }
  early := id
  late := none

abbrev witnessOfflineSplits : RoundSplits witnessProto.offline.shape := (witnessRAnn, PUnit.unit)
abbrev witnessCarrier := typedOracleCarrier witnessProto Unit witnessOfflineSplits PUnit.unit

def witnessWireRB : WireRB 256 0 witnessRound witnessRAnn where
  pt :=
    { finPos := inferInstance
      decPos := fun a => a.elim
      ofSyms := fun _ => ()
      rd_ofSyms := fun _ p => p.elim
      ofSyms_rd := fun _ => rfl
      zero := fun p => p.elim }
  depth0 := []
  depthJ := []
  tree := fun p => p.elim
  place := fun p => p.elim
  posAt0 := fun _ _ => none
  posAtJ := fun _ _ => none
  chal := fun _ => ()
  pr0 := false
  prJ := false
  gr0 := none
  grJ := none

def witnessLayout : QueryLayout 256 witnessCarrier where
  K := 0
  depth := 0
  depthReqT := 0
  depthReqL := 0
  depthReq := 8
  T :=
    { sh := (witnessWireRB, PUnit.unit)
      ext := { depth := 0, pr := true, all := [], which := fun p => p.elim0, leaf := fun p => p.elim0,
               build := fun _ p => p.elim0, dec := inferInstance }
      decO := fun a => a.elim Empty.elim Empty.elim
      nOpen := 0
      maxDepth := 0 }
  Lk :=
    { sh := PUnit.unit
      ext := { depth := 0, pr := true, all := [],
               which := fun p => p.elim Fin.elim0 Fin.elim0,
               leaf := fun p => p.elim Fin.elim0 Fin.elim0,
               build := fun _ => (fun p => p.elim0, fun p => p.elim0), dec := inferInstance }
      decO := fun a => a.elim
      nOpen := 0
      maxDepth := 0 }
  B :=
    { sh := PUnit.unit
      ext := { depth := 0, pr := true, all := [], which := fun p => p.elim0, leaf := fun p => p.elim0,
               build := fun _ p => p.elim0, dec := inferInstance }
      decO := fun a => a.elim
      nOpen := 0
      maxDepth := 0 }
  embE := fun _ => ()
  embT := fun p => p.elim Empty.elim Empty.elim
  embL := fun p => p.elim
  embB := fun p => p.elim
  prjE := fun _ => some ()
  prjT := fun p => p.elim Empty.elim Empty.elim
  prjL := fun p => p.elim
  prjB := fun p => p.elim

def witnessSeedQueries :
    OutOfDomainSampleQueryLayout 256 0 witnessProto Unit witnessOfflineSplits PUnit.unit where
  t := .test
  cfg := []
  shape := []
  pl0 := .inl (.inl ())
  pl1 := .inl (.inl ())
  seed := fun _ => ()
  code := fun _ => []
  num := fun _ _ => true
  decS := inferInstance

private theorem witnessPts_equiv_bits : Nonempty (Pts 256 0 witnessCarrier ≃ List Bool) := by
  haveI : Infinite (List Bool) :=
    Infinite.of_injective (fun n : ℕ => List.replicate n true)
      fun a b h => by simpa using congrArg List.length h
  haveI : Infinite (Pts 256 0 witnessCarrier) :=
    Infinite.of_injective (fun s : List Bool => (⟨.other, s, ⟨0, by decide⟩⟩ : Pts 256 0 witnessCarrier))
      fun a b h => by cases h; rfl
  haveI : Countable (Pts 256 0 witnessCarrier) := by
    have hEq := ptsEquiv 256 0 witnessCarrier
    haveI : Countable _root_.Compile.Tag :=
      Function.Injective.countable
        (f := fun t : _root_.Compile.Tag => match t with | .test => (0 : ℕ) | .link => 1 | .onl => 2)
        (by intro a b h; cases a <;> cases b <;> simp at h <;> rfl)
    haveI : Countable (Dig 256) := Finite.to_countable
    haveI : Countable witnessCarrier.Bd := show Countable Unit from inferInstance
    haveI : Countable (LeafIn witnessCarrier) := by
      refine Function.Injective.countable (f := fun x : LeafIn witnessCarrier => (x.body, x.salt)) ?_
      intro a b h; cases a; cases b; simp only [Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩; rfl
    haveI : Countable witnessProto.XC := by
      unfold HolographicProtocol.XC; infer_instance
    haveI : Countable (TypedOracleCompiler.Compile.Batch.Head 256 witnessProto.XC) := by
      refine Function.Injective.countable
        (f := fun h : TypedOracleCompiler.Compile.Batch.Head 256 witnessProto.XC => match h with
          | .f1 cms x s => Sum.inl (cms, x, s)
          | .f2 x r => Sum.inr (Sum.inl (x, r))
          | .f3 r0 c => Sum.inr (Sum.inr (Sum.inl (r0, c)))
          | .f4 cms rt => Sum.inr (Sum.inr (Sum.inr (Sum.inl (cms, rt))))
          | .f5 r0 => Sum.inr (Sum.inr (Sum.inr (Sum.inr r0)))) ?_
      intro a b h
      cases a <;> cases b <;> cases h <;> rfl
    haveI : ∀ t : _root_.Compile.Tag,
        Countable (PlainPart (shapeOf witnessCarrier t) (annOf witnessCarrier t)) := by
      intro t
      cases t
      · exact (show Countable ((Unit ⊕ Unit) ⊕ Empty) from inferInstance)
      · exact (show Countable Empty from inferInstance)
      · exact (show Countable Empty from inferInstance)
    haveI : ∀ t : _root_.Compile.Tag, Countable (FbIn 256 witnessCarrier t) := by
      intro t
      refine Function.Injective.countable (f := fun x : FbIn 256 witnessCarrier t =>
        (x.round, x.head, x.rt, x.plain)) ?_
      intro a b h; cases a; cases b; simp only [Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl, rfl, rfl⟩; rfl
    haveI : ∀ t : _root_.Compile.Tag, Countable (JoiningRoundQuery 256 witnessCarrier t) := by
      intro t
      refine Function.Injective.countable (f := fun x : JoiningRoundQuery 256 witnessCarrier t =>
        (x.round, x.ρ, x.rt, x.plain)) ?_
      intro a b h; cases a; cases b; simp only [Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl, rfl, rfl⟩; rfl
    haveI : Countable (RealPts 256 0 witnessCarrier) := by unfold RealPts; infer_instance
    haveI : Countable (GhostPts 256 0 witnessCarrier) := by unfold GhostPts; infer_instance
    exact hEq.countable_iff.mpr inferInstance
  have h1 : Cardinal.mk (Pts 256 0 witnessCarrier) = Cardinal.aleph0 := Cardinal.mk_eq_aleph0 _
  have h2 : Cardinal.mk (List Bool) = Cardinal.aleph0 := Cardinal.mk_eq_aleph0 _
  exact Quotient.exact (h1.trans h2.symm)

def witnessOracleCoding : OracleCoding (typedOracleFamily 256 0 witnessCarrier) 256 :=
  let e := Classical.choice witnessPts_equiv_bits
  { blocks := blk 0
    rng := rngEquiv 256 0
    code := fun o q j => e ⟨o, q, j⟩
    inv := e.symm
    inv_code := fun x => e.symm_apply_apply x
    code_inv := fun s => e.apply_symm_apply s }

def witnessDummyProof : AnchorOnlyProof 256 witnessProto witnessOfflineSplits :=
  { piT :=
      { salt := [], roots := [], plains := ((), ()),
        opens := fun p => p.elim Empty.elim Empty.elim,
        ext := fun p => p.elim0, slot := 0, rtreq := fun _ => false, path := [], rsalt := [] }
    piB :=
      { salt := [], roots := [], plains := (),
        opens := fun p => p.elim,
        ext := fun p => p.elim0, slot := 0, rtreq := fun _ => false, path := [], rsalt := [] } }

abbrev witnessAnchorInput : AnchorOnlyCompilerInput where
  Index := Unit
  Instance := Unit
  protocol := witnessProto
  LeafBody := Unit
  offlineRoundSplits := witnessOfflineSplits
  linkRoundSplits := PUnit.unit
  queryLayout := witnessLayout
  seedQueries := witnessSeedQueries
  answerCode := fun _ => []
  fixedSample := ((), ())
  compilerParameters := { sMT := 0, sFS := 0, M := 1, s1 := 0 }
  oracleCoding := witnessOracleCoding
  keyCode := fun _ => some []
  buildInstance := fun x' _ => if x'.2 = [] then some () else none
  nextToken := fun _ _ => none
  ProverKey := Unit
  commit := fun _ => OComp.pure (⟨fun _ => false, ((), ())⟩, ())
  prove := fun _ b => OComp.pure ⟨List.replicate b.length witnessDummyProof, List.length_replicate⟩
  coinBound := 0
  fallbackProof := (⟨fun _ => false, ((), ())⟩, witnessDummyProof)

private lemma ocomp_run_bind {lam : ℕ} {α β : Type} (f : ZKCP.Oracle lam)
    (c : ZKCP.OComp lam α) (k : α → ZKCP.OComp lam β) :
    ZKCP.OComp.run f (c.bind k) = (ZKCP.OComp.run f c).bind (fun a => ZKCP.OComp.run f (k a)) := by
  induction c with
  | pure a => exact (PMF.pure_bind a (fun a => ZKCP.OComp.run f (k a))).symm
  | query q g ih => exact ih (f q)
  | sample n g ih =>
    dsimp only [ZKCP.OComp.bind, ZKCP.OComp.run]
    rw [PMF.bind_bind]
    congr 1
    funext r
    exact ih r

private lemma bindingExp_true_rel_zero {lam : ℕ} {IVK ISK Pf St : Type}
    (A : ZKCP.Arg lam Unit Unit Unit IVK ISK Pf)
    (ext : ZKCP.Extractor lam Unit Unit Unit IVK Pf)
    (hEi : ∀ ivk tr, ext.Ei ivk tr = some ())
    (Ct : ZKCP.OComp lam (IVK × St)) (Pt : St → ZKCP.OComp lam (Unit × Pf)) :
    ZKCP.Pr (ZKCP.bindingExp A ext Ct Pt)
      (fun _ => ZKCP.bindingBad (I := Unit) (X := Unit)
        (ZKCP.languageRelation (fun (_ _ : Unit) => ∃ _ : Unit, True))) = 0 := by
  have hZero : ∀ f : ZKCP.Oracle lam,
      ZKCP.PrCoins f (ZKCP.bindingExp A ext Ct Pt)
        (ZKCP.bindingBad (I := Unit) (X := Unit)
          (ZKCP.languageRelation (fun (_ _ : Unit) => ∃ _ : Unit, True))) = 0 := by
    intro f
    unfold ZKCP.PrCoins ZKCP.prob
    rw [PMF.toOuterMeasure_apply, ENNReal.tsum_eq_zero]
    intro o
    by_cases hE : o ∈ ZKCP.bindingBad (I := Unit) (X := Unit)
        (ZKCP.languageRelation (fun (_ _ : Unit) => ∃ _ : Unit, True))
    · rw [Set.indicator_of_mem hE]
      by_contra hne
      have ho : o ∈ (ZKCP.OComp.run f (ZKCP.bindingExp A ext Ct Pt)).support :=
        (PMF.mem_support_iff _ _).mpr hne
      have hRunPure : ∀ {α : Type} (a : α), ZKCP.OComp.run f (ZKCP.OComp.pure a) = PMF.pure a :=
        fun _ => rfl
      simp only [ZKCP.bindingExp, Bind.bind, Pure.pure, ocomp_run_bind, hRunPure,
        PMF.mem_support_bind_iff, PMF.mem_support_pure_iff] at ho
      rcases ho with ⟨⟨⟨ivk, _⟩, trC⟩, _, ⟨⟨x, _⟩, _⟩, _, _, _, rfl⟩
      cases x
      rcases hE with ⟨_, hbad | hbad⟩
      · dsimp only at hbad
        rw [hEi ivk trC] at hbad
        exact hbad ⟨(), ⟨(), trivial⟩⟩
      · dsimp only at hbad
        rw [hEi ivk trC] at hbad
        exact hbad ⟨(), trivial⟩
    · simp only [Set.indicator, if_neg hE]
  calc ZKCP.Pr (ZKCP.bindingExp A ext Ct Pt) _
      = ∫⁻ f, ZKCP.PrCoins f (ZKCP.bindingExp A ext Ct Pt) _ ∂(ZKCP.U lam) := rfl
    _ = ∫⁻ _, (0 : ℝ≥0∞) ∂(ZKCP.U lam) := by congr 1; funext f; exact hZero f
    _ = 0 := MeasureTheory.lintegral_zero

/-- **Concrete Non-Vacuity Witness for BOTH `sound_of_verify_nonzk_anchor_at` AND
`batch_m_shared_chain_sound` (at `depthReq = 8, M = 256`)!**
Jointly discharges ALL 12 hypotheses (`hS_T`, `hS_B`, `hSd`, `hbT`, `hbB`, `hlT`, `hlB`, `hcT`,
`hco`, `hW : OKA`, `hCommit : CommitmentBinds`, `hSound`) on the concrete `witnessAnchorInput`! -/
example :
    VerifiableInference.Sound (anchorOnlyArgumentSystem witnessAnchorInput)
      (anchorOnlySoundnessError witnessAnchorInput 0 (fun _ => 0)) ∧
    (batchSizeFits 256 8 = true ∧
      ZKCP.HasSessionAugmentedBinding
        (anchorOnlyArgumentSystem witnessAnchorInput).uploadRelation
        (anchorOnlyArgumentSystem witnessAnchorInput).uploadArgument
        fun tC tP N => anchorOnlySoundnessError witnessAnchorInput 0 (fun _ => 0)
          ((tC + tP) + N * qVerAnchor witnessAnchorInput)) := by
  let ext : ZKCP.Extractor 256 Unit Unit Unit (ZKCP.Digest 256)
      (KeyRoot 256 witnessProto × AnchorOnlyProof 256 witnessProto witnessOfflineSplits) :=
    ⟨fun _ _ => some (), fun _ _ _ _ _ => ()⟩
  have hS_T : witnessProto.offline.Sound
      (fun rec y => witnessProto.hasCollisionAt y rec.1 ∨ witnessProto.decodeIndex y rec ≠ none)
      (0, ()) := fun _ _ hNot => absurd (Or.inr (by simp)) hNot
  have hS_B : ∀ rec, (witnessProto.batAt rec).SndBKT witnessProto.maxBatchSize witnessProto.early
      witnessProto.late (witnessProto.relB (fun _ _ (_ : Unit) => True) rec)
      (fun _ _ _ => ()) () := by
    intro rec
    have hRel : ∀ x y, witnessProto.relB (fun _ _ (_ : Unit) => True) rec x y () := fun _ _ =>
      Or.inr ⟨(), rfl, trivial⟩
    refine ⟨(fun _ h => by cases h), ⟨fun _ _ _ => false,
      fun _ _ _ => rfl,
      fun _ _ _ _ _ => rfl,
      fun _ _ _ _ _ _ => rfl,
      (fun y x τ _ _ => by simp [Iop.BatchInteractiveOracleProof.guardP, hRel]),
      fun _ _ => trivial⟩⟩
  have hSd : witnessSeedQueries.Law 0 := by
    intro y
    letI : Nonempty (Fin 0 → Dig 256) := ⟨fun i => i.elim0⟩
    change Prob.pr (Prob.unif (Fin 0 → Dig 256)) {a | False} ≤ 0
    simp [Prob.pr]
  have hWireOk : witnessWireRB.OKG := by
    refine ⟨fun p => p.elim, fun p => p.elim, fun p => p.elim, fun p => p.elim,
      fun _ _ p h => by simp [witnessWireRB] at h,
      fun _ _ p h => by simp [witnessWireRB] at h,
      fun _ _ _ => rfl, fun _ _ _ => rfl, ?_,
      fun _ h => by simp [witnessWireRB] at h, fun _ h => by simp [witnessWireRB] at h⟩
    ext u
    cases u
    have hUnit : ∀ p : PMF Unit, p () = 1 := fun p => by
      have h := p.tsum_coe
      rw [tsum_fintype, Fintype.sum_unique] at h
      exact h
    rw [hUnit, hUnit]
  have hExt1 : (witnessLayout.T.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim0, fun _ p => p.elim0⟩
  have hExt2 : (witnessLayout.Lk.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim Fin.elim0 Fin.elim0, fun _ p => p.elim Fin.elim0 Fin.elim0⟩
  have hExt3 : (witnessLayout.B.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim0, fun _ p => p.elim0⟩
  have hW : OKA witnessLayout (fun (_ : Unit) => ([] : List (Dig 256))) := by
    have hDepths : (∀ e ∈ witnessWireRB.depth0, e ≤ witnessLayout.T.maxDepth) ∧
        ∀ e ∈ witnessWireRB.depthJ, e ≤ witnessLayout.T.maxDepth :=
      ⟨fun _ h => by simp [witnessWireRB] at h, fun _ h => by simp [witnessWireRB] at h⟩
    refine ⟨⟨⟨⟨hWireOk, trivial⟩, hExt1, fun _ _ _ => Nat.zero_le _, ⟨hDepths, trivial⟩⟩,
             ⟨trivial, hExt2, fun _ _ _ => Nat.zero_le _, trivial⟩,
             ⟨trivial, hExt3, fun _ _ _ => Nat.zero_le _, trivial⟩,
             by decide, by decide, ⟨rfl, rfl, rfl⟩, le_rfl, le_rfl, le_rfl,
             fun p => p.elim0, fun p => p.elim0, ⟨fun p => p.elim0, fun p => p.elim0⟩,
             fun _ => rfl, fun p => p.elim Empty.elim Empty.elim, fun p => p.elim, fun p => p.elim⟩,
            ⟨⟨hWireOk, trivial⟩, hExt1, fun _ _ _ => Nat.zero_le _, ⟨hDepths, trivial⟩⟩,
            ⟨trivial, hExt2, fun _ _ _ => Nat.zero_le _, trivial⟩,
            ⟨trivial, hExt3, fun _ _ _ => Nat.zero_le _, trivial⟩,
            ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩⟩
  have hCommit : VerifiableInference.Rec.CommitmentBinds
      (Rom.schemeOverOneHashFunction witnessAnchorInput.oracleCoding
        (anchorSchemeOverTypedOracles witnessAnchorInput))
      (Rom.extractorOverOneHashFunction witnessAnchorInput.oracleCoding
        (extractorG witnessAnchorInput.queryLayout KeyRoot.cm KeyRoot.rcd))
      witnessAnchorInput.keyCode ext (fun _ _ => ∃ _ : Unit, True)
      (soundnessBoundAnchorOnly witnessAnchorInput.queryLayout 0) (fun _ => 0) :=
    fun _ _ _ _ Ct Pt _ _ => by
      rw [bindingExp_true_rel_zero _ ext (fun _ _ => rfl) Ct Pt]
      exact zero_le _
  have hSound : ∀ i (x' : List Token × List Token) a x,
      witnessAnchorInput.buildInstance x' a = some x → (∃ _ : Unit, True) →
      (anchorOnlyArgumentSystem witnessAnchorInput).IsModelOutput i x'.1 x'.2 := by
    intro _ ⟨prompt, out⟩ _ _ hB _
    dsimp only [witnessAnchorInput] at hB
    split_ifs at hB with hout
    · subst hout
      exact fun _ h => nomatch h
  refine ⟨sound_of_verify_nonzk_anchor_at witnessAnchorInput Unit (fun _ _ _ => True)
            (fun _ _ _ => ()) (0, ()) () 0 (fun _ => 0) ext ()
            hS_T hS_B hSd ⟨by simp, trivial⟩ trivial
            (fun _ _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ _ => rfl)
            ⟨⟨fun _ _ => rfl, fun _ _ _ p => p.elim, fun _ _ _ p => p.elim⟩, trivial⟩
            trivial hW hCommit hSound,
          batch_m_shared_chain_sound witnessAnchorInput 8 256 rfl (by decide) (by decide)
            Unit (fun _ _ _ => True) (fun _ _ _ => ()) (0, ()) () 0 (fun _ => 0) ext ()
            hS_T hS_B hSd ⟨by simp, trivial⟩ trivial
            (fun _ _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ _ => rfl)
            ⟨⟨fun _ _ => rfl, fun _ _ _ p => p.elim, fun _ _ _ p => p.elim⟩, trivial⟩
            trivial hW hCommit hSound⟩

/-- **Adversarial Negative Theorem Witness (`nonzk_not_index_private` at `lam = 256`):**
At 256-bit security, deterministic zero-salt/zero-blinding commitments FAIL `ZKCP.HasIndexPrivacy`
for ANY privacy bound `ζ` with `ζ 1 0 ≤ 1/4` (a 1-query distinguisher wins with advantage
`1 - 2^{-256}`)! -/
example :
    ¬ ZKCP.HasIndexPrivacy nonZkIndexRel
      (nonZkZeroSaltScheme 256 [false] [true])
      (fun _ _ => (4 : ℝ≥0∞)⁻¹) := by
  apply nonzk_not_index_private 256 [false] [true] (by decide)
  have h1 : (2 : ℝ≥0∞) * (4 : ℝ≥0∞)⁻¹ = (2 : ℝ≥0∞)⁻¹ := by
    have h4 : (4 : ℝ≥0∞) = 2 * 2 := by norm_num
    rw [h4, ENNReal.mul_inv (Or.inl (by norm_num)) (Or.inl (by norm_num)), ← mul_assoc,
      ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
  rw [h1]
  have h2 : ((2 ^ 256 : ℕ) : ℝ≥0∞)⁻¹ < (2 : ℝ≥0∞)⁻¹ := by
    rw [ENNReal.inv_lt_inv]
    norm_cast
  have hsum : (2 : ℝ≥0∞)⁻¹ + (2 : ℝ≥0∞)⁻¹ = 1 := by
    rw [← two_mul, ENNReal.mul_inv_cancel (by norm_num) (by norm_num)]
  calc (2 : ℝ≥0∞)⁻¹ + ((2 ^ 256 : ℕ) : ℝ≥0∞)⁻¹
      < (2 : ℝ≥0∞)⁻¹ + (2 : ℝ≥0∞)⁻¹ := ENNReal.add_lt_add_left (by norm_num) h2
    _ = 1 := hsum

/-! ## 5. Non-Vacuity Witnesses & Negative Counterexamples — `Batch/VerifierQueryBound.lean` & `BatchMSound.lean` -/

/-- Non-vacuity witness for `verify_hash_query_bound_inScope` (`qVerInScope = 1,623,938,924 ≈ 2^{30.60}`)
and `verify_hash_query_bound_split_at` on `VerifierAndGoals.systemOfRecord`. -/
example (Z : VerifierAndGoals.PublicFiles) (s : IntegerTransformer.Settings)
    (commitment : VerifiableInference.Commitment)
    (prompt output : List VerifiableInference.Token)
    (proof : (VerifierAndGoals.systemOfRecord
      (VerifierAndGoals.atSecondHashFunction VerifierAndGoals.theDescription) Z s).Proof) :
    ((VerifierAndGoals.systemOfRecord
        (VerifierAndGoals.atSecondHashFunction VerifierAndGoals.theDescription) Z s).verify
      commitment prompt output proof).toRandomized.QueryBound qVerInScope :=
  verify_hash_query_bound_inScope Z s commitment prompt output proof

/-- Realistic non-vacuity witness for `tight_soundnessError_le_union` at **`qVerInScope = 1,623,938,924` (`≈ 2^{30.60}`)**,
`M = 64`, and realistic adversary budget **`t = 2^{34}`** (`17.18B` queries — right above the
quadratic crossover `M * qVerInScope / (√M - 1) ≈ 1.485 × 10^{10} ≈ 2^{33.8}`, saving
**30 bits (1 billion×)** over the old `t = 2^{64}` witness!). -/
example :
    VerifierAndGoals.soundnessErrorInQueries (2 ^ 34 + 64 * qVerInScope) 1 ≤
      (64 : ℝ≥0∞) * VerifierAndGoals.soundnessErrorInQueries (2 ^ 34) 1 := by
  apply tight_soundnessError_le_union (by norm_num)
  · unfold qVerInScope VerifierAndGoals.verifierQueryAllowance
    norm_num
  · unfold qVerInScope VerifierAndGoals.verifierQueryAllowance
    norm_num

/-- Non-vacuity witnesses for parameterized batch depths `M = 1, 8, 16, 64, 256`
(`depthReq = 0, 3, 4, 6, 8`) AND **negative batch-overflow counterexamples**
(`M = 65 > 2^6` and `M = 257 > 2^8`)! -/
example :
    batchSizeFits 1 0 = true ∧
    batchSizeFits 8 3 = true ∧
    batchSizeFits 16 4 = true ∧
    batchSizeFits 64 6 = true ∧
    batchSizeFits 256 8 = true ∧
    batchSizeFits 65 6 = false ∧
    batchSizeFits 257 8 = false := by
  refine ⟨by decide, by decide, by decide, by decide, by decide,
    batch_overflow_rejected (by norm_num),
    batch_overflow_rejected (by norm_num)⟩

/-- **Concrete Non-Vacuity Witness on FINITE 256-bit Digests (`Iop.Dig 256 = Fin 256 → Bool`)!**
Instantiates BOTH `linBinding_slot_binding_or_collision` AND `linBinding_slot_binding_of_noClash`
at `Digest := Iop.Dig 256`, `Seal := Iop.Dig 256`, `Salt := Unit` (`salt = 0` zero-salt mode!),
`depthReq = 8` (`M = 256` slots) with a concrete finite compression function `hNode` (bitwise XOR)
and concrete `NoClashOn` witness! -/
example (place : ℕ) (reqSeal : Iop.Dig 256) (path : Fin 8 → Iop.Dig 256) :
    let hLeaf : ℕ → Iop.Dig 256 → Unit → Iop.Dig 256 := fun _ s _ => s
    let hNode : Iop.Dig 256 → Iop.Dig 256 → Iop.Dig 256 := fun a b i => xor (a i) (b i)
    let zeroDig : Iop.Dig 256 := fun _ => false
    let zeroPath : Fin 8 → Iop.Dig 256 := fun _ => zeroDig
    -- Contrapositive collision-extraction holds unconditionally on finite `Iop.Dig 256`:
    ((reqSeal = reqSeal ∧ () = () ∧ path = path) ∨
     (∃ u ∈ linBindingNodePairs hNode 8 place (hLeaf place reqSeal ()) path,
      ∃ v ∈ linBindingNodePairs hNode 8 place (hLeaf place reqSeal ()) path,
        u ≠ v ∧ hNode u.1 u.2 = hNode v.1 v.2) ∨
     ((reqSeal, ()) ≠ (reqSeal, ()) ∧ hLeaf place reqSeal () = hLeaf place reqSeal ())) ∧
    -- Concrete `NoClashOn` witness on `Iop.Dig 256` (`reqSeal = zeroDig`, `path = zeroPath`):
    NoClashOn hLeaf hNode 8 0 zeroDig zeroDig () () zeroPath zeroPath := by
  intro hLeaf hNode zeroDig zeroPath
  refine ⟨linBinding_slot_binding_or_collision (hLeaf := hLeaf) (hNode := hNode)
            8 place reqSeal reqSeal () () path path rfl, ?_⟩
  have hAllZero : ∀ (d pl : ℕ) (c : Iop.Dig 256) (p : Fin d → Iop.Dig 256),
      c = zeroDig → p = (fun _ => zeroDig) →
      ∀ u ∈ linBindingNodePairs hNode d pl c p, u = (zeroDig, zeroDig) := by
    intro d
    induction d with
    | zero => intro _ _ _ _ _ u hu; simp [linBindingNodePairs] at hu
    | succ d ih =>
      intro pl c p hc hp u hu
      subst hc hp
      unfold linBindingNodePairs at hu
      rcases List.mem_cons.mp hu with rfl | htail
      · split_ifs <;> rfl
      · have hnext : hNode (if pl % 2 = 0 then (zeroDig, zeroDig)
                              else (zeroDig, zeroDig)).1
                            (if pl % 2 = 0 then (zeroDig, zeroDig)
                              else (zeroDig, zeroDig)).2 = zeroDig := by
          split_ifs <;> funext i <;> rfl
        exact ih (pl / 2) _ (fun _ => zeroDig) hnext rfl u htail
  refine ⟨fun u hu v hv _ => ?_, fun _ => rfl⟩
  rw [hAllZero 8 0 _ _ rfl rfl u hu, hAllZero 8 0 _ _ rfl rfl v hv]

/-! ## 5b. Phase 3 Non-Vacuity Witnesses & Negative Counterexamples — `Link/*` -/

/-- **Phase 3 Witness 1 (`Link/FieldIso.lean`):**
Concrete `GoldilocksE ↔ OnBytes.E` canonical round-trip, `okE`, homomorphism (`add`, `mul`, `inv`),
and `eqVecOnBytesE` vs upstream `OnBytes.eqIndex` agreement! -/
example :
    let a : StarkLens.GoldilocksE :=
      StarkLens.GoldilocksE.mk (StarkLens.intToGoldilocks 3)
        (StarkLens.intToGoldilocks 5) (StarkLens.intToGoldilocks 7)
    let b : StarkLens.GoldilocksE :=
      StarkLens.GoldilocksE.mk (StarkLens.intToGoldilocks 11)
        (StarkLens.intToGoldilocks 13) (StarkLens.intToGoldilocks 17)
    OnBytes.okE (toOnBytesE a) = true ∧
    ofOnBytesE (toOnBytesE a) = a ∧
    toOnBytesE (a * b) = OnBytes.mulE (toOnBytesE a) (toOnBytesE b) ∧
    toOnBytesE (StarkLens.Field.inv a) = OnBytes.invE (toOnBytesE a) ∧
    OnBytes.Slice.readE (eqVecOnBytesE (n := 1) (fun _ => toOnBytesE a) (fun _ => true)) =
      OnBytes.Slice.readE (OnBytes.eqIndex [toOnBytesE a] 1) := by
  intro a b
  refine ⟨okE_toOnBytesE a, ofOnBytesE_toOnBytesE a, toOnBytesE_mul a b, toOnBytesE_inv a, ?_⟩
  have heq := readE_eqVecOnBytesE_eq_eqIndex 1 (fun _ => toOnBytesE a) (fun _ => true)
  simpa [StarkLens.boolVecToFin] using heq

/-- **Phase 3 Negative Counterexample 1 (Forged Tap Coord Caught Under `OnBytes.E`):**
On a concrete 1-token (`lt = 0`), 1-dim (`siteDim = 1`), 1-row (`R = 1`) instance with
`V = 1, wire = 0`, forging `C_pub 0 0 = 1 ≠ 0 = C_true 0 0` yields **ZERO** passing canonical
`OnBytes.E` challenges (`countOnBytesPairGammaFirst 0 ... ≤ 0`)! -/
example :
    let V : ℕ → ℕ → ℤ := fun _ _ => 1
    let wire : ℕ → ℕ → ℤ := fun _ _ => 0
    let C_pub : ℕ → ℕ → ℤ := fun _ _ => 1
    countOnBytesPairGammaFirst 0 (fun γ z =>
      onBytesTapDenseLhs 0 1 1 V wire γ z = onBytesTapRhs 0 1 C_pub γ z) ≤ 0 := by
  intro V wire C_pub
  have h := tap_dense_soundness_OnBytesE 0 1 1 1 2047 V wire C_pub
    (by decide)
    (fun _ _ _ => by dsimp only [V]; omega)
    (fun _ _ _ => by dsimp only [wire]; omega)
    (fun _ _ => by dsimp only [C_pub]; unfold StarkLens.tapBMax; omega)
    ⟨⟨0, by decide⟩, ⟨0, by decide⟩, by
      dsimp only [V, wire, C_pub]
      unfold StarkLens.tapCoordTrueDense StarkLens.sumInt
      decide⟩
  simpa using h

/-- **Phase 3 Witness 2 (`Link/TranscriptBinding.lean`):**
Exact 16-byte BLAKE2b `HashLabel` (`toBytes16` = 16 B), pairwise disjointness against upstream
domains, leaves, upstream `< 2^46` indices, `"FPNZSEED"`, `MI_JSPACE_*`, and `0x4d490001`;
exact `SLTAP` (117 B) & `SLSTEER` (59 B) framing; flat header+MI concatenation; AND **non-reflexive**
collision-extraction on TWO DISTINCT concrete records `tapSlot₁ ≠ tapSlot₂` over finite `Bytes32`! -/
example (h : List UInt8 → Bytes32) :
    let hdr : List UInt8 := List.replicate 32 0
    let tapSlot₁ : TapSlotRecord :=
      .active 15 1 0 4096 130 256 0 256 256 2047 zeroBytes32 zeroBytes32
    let tapSlot₂ : TapSlotRecord :=
      .active 16 1 0 4096 130 256 0 256 256 2047 zeroBytes32 zeroBytes32
    let steerSlot : SteerSlotRecord :=
      .active 15 0 0 zeroBytes32
    let p₁ := requestHeaderBytesWithMi hdr [tapSlot₁] [steerSlot]
    let p₂ := requestHeaderBytesWithMi hdr [tapSlot₂] [steerSlot]
    StarkLensStmtTag.slst.label.toBytes16.length = 16 ∧
    (encodeSltapFrame [tapSlot₁]).length = 117 ∧
    (encodeSlsteerFrame [steerSlot]).length = 59 ∧
    StarkLensStmtTag.slst.label ≠ StarkLensStmtTag.sltp.label ∧
    StarkLensStmtTag.slst.label ≠ nonLeafLabel .treeNode 0 0 ∧
    StarkLensStmtTag.slst.label ≠ nonLeafLabel .statement 0 42 ∧
    StarkLensStmtTag.slst.label ≠ nonLeafLabel .statement 0 ForkOtherStmtIdx.fpnzseed.idx ∧
    StarkLensStmtTag.slst.label ≠ nonLeafLabel .statement 0 ForkOtherStmtIdx.jspaceBasis.idx ∧
    (h p₁ = h p₂ → p₁ ≠ p₂ ∧ h p₁ = h p₂) := by
  intro hdr tapSlot₁ tapSlot₂ steerSlot p₁ p₂
  refine ⟨HashLabel.toBytes16_length _, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa using encodeSltapFrame_length [tapSlot₁]
  · simpa using encodeSlsteerFrame_length [steerSlot]
  · intro heq; exact absurd (StarkLensStmtTag.label_injective heq) (by decide)
  · exact starkLens_label_ne_other_domain .slst (by decide) (by decide) 0
  · exact starkLens_label_ne_upstream_stmt .slst (by decide)
  · exact starkLens_label_ne_fork_stmt .slst .fpnzseed 0
  · exact starkLens_label_ne_fork_stmt .slst .jspaceBasis 0
  · intro heq
    have hpre := digest_preimage_binding_or_collision h p₁ p₂ heq
    rcases hpre with hEq | hCol
    · exfalso
      have hsplit := requestHeaderBytesWithMi_injective rfl
        (by decide) (by decide) (by decide) (by decide) hEq
      have hslot : tapSlot₁ = tapSlot₂ := (List.cons.inj hsplit.2.1).1
      exact absurd hslot (by decide)
    · exact hCol

/-- **Phase 3 Negative Counterexample 2 (`SLTAP` vs `SLSTEER` Frame Prefix Separation):**
Even empty `SLTAP` and `SLSTEER` byte frames can NEVER collide (`"SLTAP"` vs `"SLSTEER"`). -/
example : encodeSltapFrame [] ≠ encodeSlsteerFrame [] := by
  have h := sltap_prefix_ne_slsteer_prefix [] [] [] []
  simpa using h

/-- **Phase 3 Witness 3 (`Link/LimbRanges.lean`):**
Concrete Llama-3-8B and 70B-class range certifications (`tapBMax ≤ MI_TAP_MAX_BMAX`,
`2 * tapBMax < GOLDILOCKS_P`, `LimbInt8` `≤ MAX_EXACT_K`, and 256-slot 5-limb headroom)
PLUS direct upstream `attention_mixed_abs_le_2047` instantiation! -/
example (s : IntegerTransformer.Settings) (p : IntegerTransformer.LayerSettings)
    (tables : IntegerTransformer.Tables) (weights : IntegerTransformer.Weights)
    (w : IntegerTransformer.LayerWeights) (x : IntegerTransformer.Matrix)
    (hwf : IntegerTransformer.wellFormed s tables weights = true) (i j : ℕ) :
    (StarkLens.tapBMax 4096 32767 2047 ≤ StarkLens.MI_TAP_MAX_BMAX ∧
     256 * StarkLens.MI_STEER_MAX_DELTA < StarkLens.MI_STEER_5LIMB_BOUND) ∧
    (StarkLens.tapBMax 28672 32767 4095 ≤ StarkLens.MI_TAP_MAX_BMAX ∧
     28672 ≤ StarkLens.MAX_EXACT_K) ∧
    (-(2047 : ℤ) ≤ ((IntegerTransformer.attention s p tables w x).mixed.entry i).entry j ∧
     ((IntegerTransformer.attention s p tables w x).mixed.entry i).entry j ≤ 2047) :=
  ⟨⟨llama3_8b_limb_ranges_cert.2.1,
    llama3_8b_limb_ranges_cert.2.2.2.2.2.2.2.2.2.2.1.symm ▸
      llama3_8b_limb_ranges_cert.2.2.2.2.2.2.2.2.2.2.2.1⟩,
   ⟨llama70b_limb_ranges_cert.2.2.2.2.1, llama70b_limb_ranges_cert.2.2.2.2.2.2.2.1⟩,
   attention_mixed_abs_le_2047 s p tables weights w x hwf i j⟩

/-- **Phase 3 Negative Counterexample 3 (Unguarded `b3 = -128` 4-Limb Overflow vs `LimbRanges`):**
Without `LimbRanges`'s `FOUR_LIMB_MIN = -2139062144` clamp (`b3 ∈ [-127, 127]`), a single
`b3 = -128` entry (`-2155905152`) overflows `recombine4x2I64` in signed `int64` arithmetic! -/
example :
    (let x : Fin 131071 → ℤ := fun _ => -2155905152
     let w : Fin 131071 → ℤ := fun _ => StarkLens.TWO_LIMB_MIN
     let x0 := fun k => (StarkLens.split4 (x k)).1
     let x1 := fun k => (StarkLens.split4 (x k)).2.1
     let x2 := fun k => (StarkLens.split4 (x k)).2.2.1
     let x3 := fun k => (StarkLens.split4 (x k)).2.2.2
     let w0 := fun k => (StarkLens.split2 (w k)).1
     let w1 := fun k => (StarkLens.split2 (w k)).2
     StarkLens.recombine4x2I64
       (StarkLens.wrapI32 (StarkLens.dotInt x0 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x0 w1))
       (StarkLens.wrapI32 (StarkLens.dotInt x1 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x1 w1))
       (StarkLens.wrapI32 (StarkLens.dotInt x2 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x2 w1))
       (StarkLens.wrapI32 (StarkLens.dotInt x3 w0)) (StarkLens.wrapI32 (StarkLens.dotInt x3 w1)) 0 ≠
     StarkLens.dotInt x w) ∧
    -2155905152 < StarkLens.FOUR_LIMB_MIN :=
  ⟨StarkLens.counterexample_recomb4x2_i64_overflow_b3_neg128.2.2.2.2.2.2.2, by decide⟩

/-- **Phase 3 Witness 4 (`Link/GGroupWire.lean` — TRUE Closed-Loop Causal CAST on Non-Empty Schedule):**
With a concrete **non-empty** 2-slot `ClosedLoopSteerSlot` schedule (explicitly proving
`StarkLens.isCausal = true` for `(0, .residAttnIn) → (0, .postAttn)` AND `(0, .residMlpIn) → (0, .postFfn)`
under BOTH `.condGt` and `.condSpanMax`), `closedLoopSteeredModel_benign_cast_eq_unsteered` proves
the closed-loop steered `IntegerTransformer` forward pass is bit-for-bit identical to unsteered
`IntegerTransformer.model`! -/
example (s : IntegerTransformer.Settings) (tables : IntegerTransformer.Tables)
    (weights : IntegerTransformer.Weights) (prompt : Array ℕ) :
    let slot1 : ClosedLoopSteerSlot :=
      { tapLayer := 0, tapSite := .residAttnIn, tapDim := 1, tapVec := fun _ => 0,
        steerLayer := 0, writeSite := .postAttn, hCausal := by decide,
        mode := .condGt, activeFn := fun _ => true,
        alpha := 64, threshold := 10, shift := 0, maxAbsW := 64,
        steerVec := fun _ => 128 }
    let slot2 : ClosedLoopSteerSlot :=
      { tapLayer := 0, tapSite := .residMlpIn, tapDim := 1, tapVec := fun _ => 0,
        steerLayer := 0, writeSite := .postFfn, hCausal := by decide,
        mode := .condSpanMax, activeFn := fun _ => true,
        alpha := 32, threshold := 10, shift := 0, maxAbsW := 32,
        steerVec := fun _ => -64 }
    closedLoopSteeredModel s tables weights [slot1, slot2] prompt =
      IntegerTransformer.model s tables weights prompt := by
  intro slot1 slot2
  have hben : ∀ slot ∈ ([slot1, slot2] : List ClosedLoopSteerSlot),
      IsBenignCastOnTrace (IntegerTransformer.trace s tables weights prompt) slot := by
    intro slot hmem
    rcases List.mem_cons.mp hmem with rfl | htail
    · exact Or.inl ⟨rfl, fun t _ => by
        dsimp only [slot1, evalTapCoordOnWire, IntegerTransformer.sumOver]
        omega⟩
    · rcases List.mem_cons.mp htail with rfl | hnil
      · exact Or.inr ⟨rfl, fun t _ => by
          dsimp only [slot2, evalTapCoordOnWire, IntegerTransformer.sumOver]
          omega⟩
      · exact absurd hnil List.not_mem_nil
  exact (closedLoopSteeredModel_benign_cast_eq_unsteered s tables weights [slot1, slot2] prompt hben).1

/-- **Phase 3 Negative Counterexample 4 (Non-Causal `MI_STEER` Rejected):**
Tapping `residMlpIn` (post-attention) in layer 15 to steer `postAttn` in layer 15, OR tapping
layer 16 to steer layer 15, are BOTH rejected by `StarkLens.isCausal = false`! -/
example :
    StarkLens.isCausal 15 .residMlpIn 15 .postAttn = false ∧
    StarkLens.isCausal 16 .residAttnIn 15 .postFfn = false := by
  decide

/-- **Phase 3 Witness 5 (`Link/SoundStarkLens.lean` — Closed Concrete Non-Vacuity of
`sound_of_verify_starklens_coupled` & `sound_of_verify_starklens_at`):**
Instantiates `StarkLensJointVerifierContract` AND **`sound_of_verify_starklens_coupled`** on
`witnessAnchorInput` (`depthReq = 8`, `M = 256`, Llama-3-8B `positions = 256, width = 4096`,
`K_tap = 4, K_steer = 4, lt = 8, lJ = 12, R = 130`), discharging `BcsAtAnchor` via Phase 2's
`cmsAnchor_bcs`, proving joint satisfiability of EVERY hypothesis, AND verifying `< 2^{-181}` (8B)
and `< 2^{-173}` (70B-256) aggregate MI soundness error over `OnBytes.E`! -/
example :
    ∃ (c : StarkLensJointVerifierContract witnessAnchorInput 0 (fun _ => 0) 0 0 256 4 4 8 12 130
        (fun _ _ => ∃ _ : Unit, True)),
      Prob.pr c.exp c.jointBadEvent ≤
        starkLensAnchorTotalError witnessAnchorInput 0 (fun _ => 0) 0 0 256 4 4 8 12 130 ∧
      VerifiableInference.Sound (anchorOnlyArgumentSystem witnessAnchorInput)
        (anchorOnlySoundnessError witnessAnchorInput 0 (fun _ => 0)) ∧
      batchSizeFits 256 8 = true ∧
      ZKCP.HasSessionAugmentedBinding
        (anchorOnlyArgumentSystem witnessAnchorInput).uploadRelation
        (anchorOnlyArgumentSystem witnessAnchorInput).uploadArgument
        (fun tC tP N =>
          anchorOnlySoundnessError witnessAnchorInput 0 (fun _ => 0)
            ((tC + tP) + N * qVerAnchor witnessAnchorInput)) ∧
      StarkLensMiGuarantees 4 4 8 12 130 ∧
      miAggregateError 4 4 8 12 130 < ((2 ^ 181 : ℕ) : ℝ≥0∞)⁻¹ ∧
      miAggregateError 256 256 12 15 1024 < ((2 ^ 173 : ℕ) : ℝ≥0∞)⁻¹ := by
  let ext : ZKCP.Extractor 256 Unit Unit Unit (ZKCP.Digest 256)
      (KeyRoot 256 witnessProto × AnchorOnlyProof 256 witnessProto witnessOfflineSplits) :=
    ⟨fun _ _ => some (), fun _ _ _ _ _ => ()⟩
  have hS_T : witnessProto.offline.Sound
      (fun rec y => witnessProto.hasCollisionAt y rec.1 ∨ witnessProto.decodeIndex y rec ≠ none)
      (0, ()) := fun _ _ hNot => absurd (Or.inr (by simp)) hNot
  have hS_B : ∀ rec, (witnessProto.batAt rec).SndBKT witnessProto.maxBatchSize witnessProto.early
      witnessProto.late (witnessProto.relB (fun _ _ (_ : Unit) => True) rec)
      (fun _ _ _ => ()) () := by
    intro rec
    have hRel : ∀ x y, witnessProto.relB (fun _ _ (_ : Unit) => True) rec x y () := fun _ _ =>
      Or.inr ⟨(), rfl, trivial⟩
    refine ⟨(fun _ h => by cases h), ⟨fun _ _ _ => false,
      fun _ _ _ => rfl,
      fun _ _ _ _ _ => rfl,
      fun _ _ _ _ _ _ => rfl,
      (fun y x τ _ _ => by simp [Iop.BatchInteractiveOracleProof.guardP, hRel]),
      fun _ _ => trivial⟩⟩
  have hSd : witnessSeedQueries.Law 0 := by
    intro y
    letI : Nonempty (Fin 0 → Dig 256) := ⟨fun i => i.elim0⟩
    change Prob.pr (Prob.unif (Fin 0 → Dig 256)) {a | False} ≤ 0
    simp [Prob.pr]
  have hWireOk : witnessWireRB.OKG := by
    refine ⟨fun p => p.elim, fun p => p.elim, fun p => p.elim, fun p => p.elim,
      fun _ _ p h => by simp [witnessWireRB] at h,
      fun _ _ p h => by simp [witnessWireRB] at h,
      fun _ _ _ => rfl, fun _ _ _ => rfl, ?_,
      fun _ h => by simp [witnessWireRB] at h, fun _ h => by simp [witnessWireRB] at h⟩
    ext u
    cases u
    have hUnit : ∀ p : PMF Unit, p () = 1 := fun p => by
      have h := p.tsum_coe
      rw [tsum_fintype, Fintype.sum_unique] at h
      exact h
    rw [hUnit, hUnit]
  have hExt1 : (witnessLayout.T.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim0, fun _ p => p.elim0⟩
  have hExt2 : (witnessLayout.Lk.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim Fin.elim0 Fin.elim0, fun _ p => p.elim Fin.elim0 Fin.elim0⟩
  have hExt3 : (witnessLayout.B.ext).OK :=
    ⟨List.nodup_nil, fun p => p.elim0, fun _ p => p.elim0⟩
  have hW : OKA witnessLayout (fun (_ : Unit) => ([] : List (Dig 256))) := by
    have hDepths : (∀ e ∈ witnessWireRB.depth0, e ≤ witnessLayout.T.maxDepth) ∧
        ∀ e ∈ witnessWireRB.depthJ, e ≤ witnessLayout.T.maxDepth :=
      ⟨fun _ h => by simp [witnessWireRB] at h, fun _ h => by simp [witnessWireRB] at h⟩
    refine ⟨⟨⟨⟨hWireOk, trivial⟩, hExt1, fun _ _ _ => Nat.zero_le _, ⟨hDepths, trivial⟩⟩,
             ⟨trivial, hExt2, fun _ _ _ => Nat.zero_le _, trivial⟩,
             ⟨trivial, hExt3, fun _ _ _ => Nat.zero_le _, trivial⟩,
             by decide, by decide, ⟨rfl, rfl, rfl⟩, le_rfl, le_rfl, le_rfl,
             fun p => p.elim0, fun p => p.elim0, ⟨fun p => p.elim0, fun p => p.elim0⟩,
             fun _ => rfl, fun p => p.elim Empty.elim Empty.elim, fun p => p.elim, fun p => p.elim⟩,
            ⟨⟨hWireOk, trivial⟩, hExt1, fun _ _ _ => Nat.zero_le _, ⟨hDepths, trivial⟩⟩,
            ⟨trivial, hExt2, fun _ _ _ => Nat.zero_le _, trivial⟩,
            ⟨trivial, hExt3, fun _ _ _ => Nat.zero_le _, trivial⟩,
            ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩⟩
  have hCommit : VerifiableInference.Rec.CommitmentBinds
      (Rom.schemeOverOneHashFunction witnessAnchorInput.oracleCoding
        (anchorSchemeOverTypedOracles witnessAnchorInput))
      (Rom.extractorOverOneHashFunction witnessAnchorInput.oracleCoding
        (extractorG witnessAnchorInput.queryLayout KeyRoot.cm KeyRoot.rcd))
      witnessAnchorInput.keyCode ext (fun _ _ => ∃ _ : Unit, True)
      (soundnessBoundAnchorOnly witnessAnchorInput.queryLayout 0) (fun _ => 0) :=
    fun _ _ _ _ Ct Pt _ _ => by
      rw [bindingExp_true_rel_zero _ ext (fun _ _ => rfl) Ct Pt]
      exact zero_le _
  have hSound : ∀ i (x' : List Token × List Token) a x,
      witnessAnchorInput.buildInstance x' a = some x → (∃ _ : Unit, True) →
      (anchorOnlyArgumentSystem witnessAnchorInput).IsModelOutput i x'.1 x'.2 := by
    intro _ ⟨prompt, out⟩ _ _ hB _
    dsimp only [witnessAnchorInput] at hB
    split_ifs at hB with hout
    · subst hout
      exact fun _ h => nomatch h
  have hBcs : BcsAtAnchor witnessAnchorInput.queryLayout witnessAnchorInput.seedQueries
      witnessAnchorInput.answerCode witnessAnchorInput.fixedSample
      (fun _ _ => ∃ _ : Unit, True) 0 :=
    cmsAnchor_bcs witnessAnchorInput.queryLayout witnessAnchorInput.seedQueries
      witnessAnchorInput.answerCode witnessAnchorInput.fixedSample
      (fun _ _ (_ : Unit) => True) (fun _ _ _ => ()) (0, ()) () 0
      hS_T hS_B hSd ⟨by simp, trivial⟩ trivial
      (fun _ _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ _ => rfl)
      ⟨⟨fun _ _ => rfl, fun _ _ _ p => p.elim, fun _ _ _ p => p.elim⟩, trivial⟩
      trivial hW
  let llama8bSettings : IntegerTransformer.Settings :=
    { (default : IntegerTransformer.Settings) with positions := 256, width := 4096 }
  let c : StarkLensJointVerifierContract witnessAnchorInput 0 (fun _ => 0) 0 0 256 4 4 8 12 130
      (fun _ _ => ∃ _ : Unit, True) :=
    { settings := llama8bSettings
      hPositions := by decide
      hWidth := by decide
      hTapSlots := by decide
      hSteerSlots := by decide
      hBcsAnchor := hBcs
      Ω := Unit
      exp := PMF.pure ()
      badBase := ∅
      badTapSlot := fun _ => ∅
      badSteerSlot := fun _ => ∅
      hBadBasePr := by simp [Prob.pr]
      hBadTapPr := fun _ => by simp [Prob.pr]
      hBadSteerPr := fun _ => by simp [Prob.pr] }
  have hCoupled := sound_of_verify_starklens_coupled witnessAnchorInput 8 256 rfl (by decide) (by decide)
    0 0 4 4 8 12 130 Unit (fun _ _ _ => True) (fun _ _ _ => ()) (0, ()) () 0 (fun _ => 0) ext ()
    hS_T hS_B hSd ⟨by simp, trivial⟩ trivial
    (fun _ _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ _ => rfl)
    ⟨⟨fun _ _ => rfl, fun _ _ _ p => p.elim, fun _ _ _ p => p.elim⟩, trivial⟩
    trivial hW hCommit hSound c
  exact ⟨c, hCoupled.1, hCoupled.2.2.1, hCoupled.2.2.2.1, hCoupled.2.2.2.2.1,
    hCoupled.2.2.2.2.2, miAggregateError_llama3_8b_lt, miAggregateError_70b_256_lt⟩

/-- **Phase 3 Parametric Composition Check 6 (`sound_of_verify_starklens_upstream_at`):**
Parametric type-compatibility check against upstream `VerifierAndGoals.AtTheName.sound_of_verify_at`
taking upstream's 5 public-file hypotheses `(Z, pp, scope, read, exact)`. -/
example (Z : VerifierAndGoals.PublicFiles) (pp : Inst.Model.ScalesAndPolicy)
    (scope : VerifierAndGoals.InScope Z = true) (read : VerifierAndGoals.readFiles Z = .ok pp)
    (exact : pp.pol = Inst.Model.AcceptancePolicy.exact) :
    VerifiableInference.Sound
      (VerifierAndGoals.systemOfRecord (VerifierAndGoals.atSecondHashFunction VerifierAndGoals.theDescription)
        Z (VerifierAndGoals.settingsOfRead pp))
      (fun t => VerifierAndGoals.soundnessErrorInQueries t 1) ∧
    StarkLensMiGuarantees 4 4 8 12 130 := by
  have h := sound_of_verify_starklens_upstream_at Z pp scope read exact 4 4 8 12 130
  exact ⟨h.1, h.2.2.2⟩

/-! ## 6. 100% Complete `#print axioms` Audit of ALL 285 Public Theorems (131 Phase 2 + 154 Phase 3) -/

-- NonZk/Params.lean (19 public theorems)
#print axioms StarkLensBridge.NonZk.saltLengthAllowed_zk_rejects_zero
#print axioms StarkLensBridge.NonZk.saltLengthAllowed_non_zk_admits_zero
#print axioms StarkLensBridge.NonZk.saltLengthAllowed_zero_implies_non_zk
#print axioms StarkLensBridge.NonZk.saltLengthAllowed_mod8
#print axioms StarkLensBridge.NonZk.saltLengthAllowed_mono
#print axioms StarkLensBridge.NonZk.tailFor_non_zk_zero
#print axioms StarkLensBridge.NonZk.isMiSteerLineBytes_bare_space_false
#print axioms StarkLensBridge.NonZk.verifyNonZkGate_ok_iff
#print axioms StarkLensBridge.NonZk.mi_steer_requires_non_zk
#print axioms StarkLensBridge.NonZk.mi_steer_admitted_implies_non_zk
#print axioms StarkLensBridge.NonZk.mi_slots_bounded
#print axioms StarkLensBridge.NonZk.non_zk_requires_opt_in_flag
#print axioms StarkLensBridge.NonZk.anchor_only_requires_non_zk
#print axioms StarkLensBridge.NonZk.salt_zero_requires_non_zk
#print axioms StarkLensBridge.NonZk.parseNonZkTail_sound
#print axioms StarkLensBridge.NonZk.readLinesNonZk_sound
#print axioms StarkLensBridge.NonZk.readLinesNonZk_rejects_mi_steer_when_zk
#print axioms StarkLensBridge.NonZk.configBytes_head_inj
#print axioms StarkLensBridge.NonZk.non_zk_policy_bytes_domain_separation

-- NonZk/ZeroSaltCoding.lean (14 public theorems)
#print axioms StarkLensBridge.NonZk.HashDomain.code_injective
#print axioms StarkLensBridge.NonZk.HashDomain.code_lt_65536
#print axioms StarkLensBridge.NonZk.leafTagWord_toNat
#print axioms StarkLensBridge.NonZk.nonLeafTagWord_toNat
#print axioms StarkLensBridge.NonZk.leafTagWord_injective
#print axioms StarkLensBridge.NonZk.leafTag_injective_at_zero_salt
#print axioms StarkLensBridge.NonZk.zero_salt_leaf_ne_salted_leaf
#print axioms StarkLensBridge.NonZk.zero_salt_leaf_ne_non_leaf
#print axioms StarkLensBridge.NonZk.leafTagWord_decodes_exact
#print axioms StarkLensBridge.NonZk.leafTagWord_eq_fmt_leafPlace
#print axioms StarkLensBridge.NonZk.leafBytes_zero_salt
#print axioms StarkLensBridge.NonZk.sameStoredAt_zero_salt
#print axioms StarkLensBridge.NonZk.extLeaf_same_zero_salt
#print axioms StarkLensBridge.NonZk.apartI_zero_salt

-- NonZk/ZeroBlindingRS.lean (15 public theorems)
#print axioms StarkLensBridge.NonZk.dropBlinding_a
#print axioms StarkLensBridge.NonZk.dropBlinding_l
#print axioms StarkLensBridge.NonZk.dropBlinding_r
#print axioms StarkLensBridge.NonZk.rs_rate_zero_blinding_le
#print axioms StarkLensBridge.NonZk.rs_rate_zero_blinding_lt
#print axioms StarkLensBridge.NonZk.rs_distance_zero_blinding_ge
#print axioms StarkLensBridge.NonZk.rs_distance_zero_blinding_gt
#print axioms StarkLensBridge.NonZk.inJohnson_zero_blinding
#print axioms StarkLensBridge.NonZk.listMax_mono_distance
#print axioms StarkLensBridge.NonZk.listMax_zero_blinding_le
#print axioms StarkLensBridge.NonZk.bchksM_zero_blinding_le
#print axioms StarkLensBridge.NonZk.bchksBound_zero_blinding_ratio
#print axioms StarkLensBridge.NonZk.onRS_zero_blinding_embeds
#print axioms StarkLensBridge.NonZk.bchks46_zero_blinding
#print axioms StarkLensBridge.NonZk.foldErr_ix_zero_blinding

-- NonZk/AnchorOnlySound.lean (25 public theorems)
#print axioms StarkLensBridge.NonZk.tVCAnchor_le_tVC
#print axioms StarkLensBridge.NonZk.detBound_verifyAtAnchorOnly
#print axioms StarkLensBridge.NonZk.timesShared_zeroErr
#print axioms StarkLensBridge.NonZk.laneIdleL_ok
#print axioms StarkLensBridge.NonZk.seedAskedOne_of_ours
#print axioms StarkLensBridge.NonZk.seedsFirstOne_of_asksFirst
#print axioms StarkLensBridge.NonZk.detBound_preAtAnchor
#print axioms StarkLensBridge.NonZk.detBound_preAllAnchor
#print axioms StarkLensBridge.NonZk.filter_lenBAnchor
#print axioms StarkLensBridge.NonZk.extEnc_lenBAnchor
#print axioms StarkLensBridge.NonZk.preAllAnchor_round
#print axioms StarkLensBridge.NonZk.round_preAllAnchor
#print axioms StarkLensBridge.NonZk.idle_preAllAnchor
#print axioms StarkLensBridge.NonZk.cmsAnchor_bcs
#print axioms StarkLensBridge.NonZk.coreAnchor
#print axioms StarkLensBridge.NonZk.joinedAnchor_queryBound
#print axioms StarkLensBridge.NonZk.bindingAnchorAt
#print axioms StarkLensBridge.NonZk.soundnessBoundAnchorOnly_sum
#print axioms StarkLensBridge.NonZk.soundnessBoundAnchorOnly_le_threeStage
#print axioms StarkLensBridge.NonZk.cmsRA_binding_anchor_only_at
#print axioms StarkLensBridge.NonZk.sound_of_verify_nonzk_anchor_at
#print axioms StarkLensBridge.NonZk.nonZkTrivialEnv_valid
#print axioms StarkLensBridge.NonZk.nonZkOneQueryDistinguisher_bound
#print axioms StarkLensBridge.NonZk.U_collision_prob
#print axioms StarkLensBridge.NonZk.nonzk_not_index_private

-- Batch/VerifierQueryBound.lean (43 public theorems)
#print axioms StarkLensBridge.Batch.blocks_eq_blk
#print axioms StarkLensBridge.Batch.blk_le_succ
#print axioms StarkLensBridge.Batch.blk_le_one_of_not_multiBlock
#print axioms StarkLensBridge.Batch.blocks_le_succ
#print axioms StarkLensBridge.Batch.blocks_le_one_of_not_multiBlock
#print axioms StarkLensBridge.Batch.queryBound_askAll
#print axioms StarkLensBridge.Batch.queryBound_overOne
#print axioms StarkLensBridge.Batch.QueryBoundSplit.mono
#print axioms StarkLensBridge.Batch.QueryBoundSplit.bind
#print axioms StarkLensBridge.Batch.splitBound_pure
#print axioms StarkLensBridge.Batch.splitBound_ask_multi
#print axioms StarkLensBridge.Batch.splitBound_ask_single
#print axioms StarkLensBridge.Batch.queryBound_overOne_split
#print axioms StarkLensBridge.Batch.queryBound_deterministicOf
#print axioms StarkLensBridge.Batch.splitBound_recomputeChain
#print axioms StarkLensBridge.Batch.splitBound_checkPrunedOpenings
#print axioms StarkLensBridge.Batch.splitBound_verifyOneProtocol
#print axioms StarkLensBridge.Batch.tVCFb_add_tVCOne
#print axioms StarkLensBridge.Batch.tVCAnchorFb_add_tVCAnchorOne
#print axioms StarkLensBridge.Batch.splitBound_outOfDomainSeedIs
#print axioms StarkLensBridge.Batch.splitBound_verifyAtKeyRoot
#print axioms StarkLensBridge.Batch.splitBound_verifyAtAnchorOnly
#print axioms StarkLensBridge.Batch.queryBound_innerCompiledVerifier_split
#print axioms StarkLensBridge.Batch.queryBound_innerCompiledVerifier
#print axioms StarkLensBridge.Batch.queryBound_anchorOnly_verifier_split
#print axioms StarkLensBridge.Batch.queryBound_anchorOnly_verifier
#print axioms StarkLensBridge.Batch.queryBound_readConfig
#print axioms StarkLensBridge.Batch.queryBound_verify_of_split_bounds
#print axioms StarkLensBridge.Batch.queryBound_verify_of_bounds
#print axioms StarkLensBridge.Batch.tvcOfFiles_le
#print axioms StarkLensBridge.Batch.kOfFiles_succ_le
#print axioms StarkLensBridge.Batch.input_K_eq
#print axioms StarkLensBridge.Batch.input_tVC_eq
#print axioms StarkLensBridge.Batch.input_tVCFb_eq
#print axioms StarkLensBridge.Batch.input_tVCOne_eq
#print axioms StarkLensBridge.Batch.tvcFbOfFiles_le_tvcOfFiles
#print axioms StarkLensBridge.Batch.qVerOfFilesSplit_le_unsplit
#print axioms StarkLensBridge.Batch.qVerOfFiles_le_universal
#print axioms StarkLensBridge.Batch.qVerOfFilesSplit_le_inScope
#print axioms StarkLensBridge.Batch.verify_hash_query_bound_split_at
#print axioms StarkLensBridge.Batch.verify_hash_query_bound_inScope
#print axioms StarkLensBridge.Batch.verify_hash_query_bound_at
#print axioms StarkLensBridge.Batch.verify_hash_query_bound_universal

-- Batch/BatchMSound.lean (15 public theorems)
#print axioms StarkLensBridge.Batch.soundManyProofs_tight_of_verify_at
#print axioms StarkLensBridge.Batch.sessionAugmented_tight_of_verify_at
#print axioms StarkLensBridge.Batch.soundManyProofs_tight_inScope_of_verify_at
#print axioms StarkLensBridge.Batch.sessionAugmented_tight_inScope_of_verify_at
#print axioms StarkLensBridge.Batch.tight_soundnessError_le_union
#print axioms StarkLensBridge.Batch.batchSizeFits_iff
#print axioms StarkLensBridge.Batch.batch_overflow_rejected
#print axioms StarkLensBridge.Batch.batchSizeFits_mono
#print axioms StarkLensBridge.Batch.linBindingNodePairs_length
#print axioms StarkLensBridge.Batch.linBindingRootAux_eq_or_collision
#print axioms StarkLensBridge.Batch.linBinding_slot_binding_or_collision
#print axioms StarkLensBridge.Batch.linBinding_slot_binding_of_noClash
#print axioms StarkLensBridge.Batch.soundManyProofs_nonzk_anchor_at
#print axioms StarkLensBridge.Batch.batch_m_shared_chain_sound
#print axioms StarkLensBridge.Batch.k14_shared_chain_up_to_64

-- Link/FieldIso.lean (82 public theorems)
#print axioms StarkLensBridge.Link.goldilocks_p_eq_pW
#print axioms StarkLensBridge.Link.goldilocks_p_eq_pGold
#print axioms StarkLensBridge.Link.goldilocks_p_lt_2_pow_64
#print axioms StarkLensBridge.Link.toNat_toOnBytesF
#print axioms StarkLensBridge.Link.okF_toOnBytesF
#print axioms StarkLensBridge.Link.okE_toOnBytesE
#print axioms StarkLensBridge.Link.okF_iff_toNat_lt
#print axioms StarkLensBridge.Link.okE_iff_coords
#print axioms StarkLensBridge.Link.normF_of_okF
#print axioms StarkLensBridge.Link.ofOnBytesF_toOnBytesF
#print axioms StarkLensBridge.Link.toOnBytesF_ofOnBytesF
#print axioms StarkLensBridge.Link.toOnBytesF_ofOnBytesF_normF
#print axioms StarkLensBridge.Link.ofOnBytesE_toOnBytesE
#print axioms StarkLensBridge.Link.toOnBytesE_ofOnBytesE
#print axioms StarkLensBridge.Link.toOnBytesF_injective
#print axioms StarkLensBridge.Link.toOnBytesE_injective
#print axioms StarkLensBridge.Link.toF_toOnBytesF
#print axioms StarkLensBridge.Link.readE_toOnBytesE
#print axioms StarkLensBridge.Link.ofGlF_toGlF
#print axioms StarkLensBridge.Link.toGlF_ofGlF
#print axioms StarkLensBridge.Link.ofGlE_toGlE
#print axioms StarkLensBridge.Link.toGlE_ofGlE
#print axioms StarkLensBridge.Link.toOnBytesF_zero
#print axioms StarkLensBridge.Link.toOnBytesF_one
#print axioms StarkLensBridge.Link.toOnBytesF_two
#print axioms StarkLensBridge.Link.toOnBytesF_ofNat
#print axioms StarkLensBridge.Link.toOnBytesF_add
#print axioms StarkLensBridge.Link.toOnBytesF_neg
#print axioms StarkLensBridge.Link.toOnBytesF_sub
#print axioms StarkLensBridge.Link.toOnBytesF_mul
#print axioms StarkLensBridge.Link.toOnBytesF_twice
#print axioms StarkLensBridge.Link.toOnBytesF_inv
#print axioms StarkLensBridge.Link.toOnBytesF_intToGoldilocks
#print axioms StarkLensBridge.Link.toOnBytesE_zero
#print axioms StarkLensBridge.Link.toOnBytesE_one
#print axioms StarkLensBridge.Link.toOnBytesE_ofF
#print axioms StarkLensBridge.Link.toOnBytesE_intToE
#print axioms StarkLensBridge.Link.toOnBytesE_add
#print axioms StarkLensBridge.Link.toOnBytesE_neg
#print axioms StarkLensBridge.Link.toOnBytesE_sub
#print axioms StarkLensBridge.Link.toOnBytesE_mul
#print axioms StarkLensBridge.Link.toOnBytesE_adj
#print axioms StarkLensBridge.Link.toOnBytesF_norm
#print axioms StarkLensBridge.Link.toOnBytesE_inv
#print axioms StarkLensBridge.Link.toOnBytesE_fpow
#print axioms StarkLensBridge.Link.toGlF_zero
#print axioms StarkLensBridge.Link.toGlF_one
#print axioms StarkLensBridge.Link.toGlF_add
#print axioms StarkLensBridge.Link.toGlF_sub
#print axioms StarkLensBridge.Link.toGlF_neg
#print axioms StarkLensBridge.Link.toGlF_mul
#print axioms StarkLensBridge.Link.toGlF_inv
#print axioms StarkLensBridge.Link.toGlE_zero
#print axioms StarkLensBridge.Link.toGlE_one
#print axioms StarkLensBridge.Link.toGlE_add
#print axioms StarkLensBridge.Link.toGlE_sub
#print axioms StarkLensBridge.Link.toGlE_neg
#print axioms StarkLensBridge.Link.toGlE_mul
#print axioms StarkLensBridge.Link.toGlE_inv
#print axioms StarkLensBridge.Link.okE_intToOnBytesE
#print axioms StarkLensBridge.Link.toOnBytesE_sumField
#print axioms StarkLensBridge.Link.toOnBytesE_eqVec
#print axioms StarkLensBridge.Link.readE_eqVecOnBytesE_eq_eqIndex
#print axioms StarkLensBridge.Link.toOnBytesE_mle
#print axioms StarkLensBridge.Link.toOnBytesE_batchSumPow
#print axioms StarkLensBridge.Link.toOnBytesE_tapLhsDenseInt
#print axioms StarkLensBridge.Link.toOnBytesE_tapLhsSparseInt
#print axioms StarkLensBridge.Link.toOnBytesE_tapBasisLhsInt
#print axioms StarkLensBridge.Link.toOnBytesE_tapRhsInt
#print axioms StarkLensBridge.Link.toOnBytesE_steerEw
#print axioms StarkLensBridge.Link.toOnBytesE_steerDenseEval2DInt
#print axioms StarkLensBridge.Link.toOnBytesE_steerRank1DenseInt
#print axioms StarkLensBridge.Link.allCanonicalE_length
#print axioms StarkLensBridge.Link.allCanonicalE_okE
#print axioms StarkLensBridge.Link.allCanonicalE_complete
#print axioms StarkLensBridge.Link.allCanonicalTuplesE_length
#print axioms StarkLensBridge.Link.allCanonicalE_nodup
#print axioms StarkLensBridge.Link.allCanonicalTuplesE_nodup
#print axioms StarkLensBridge.Link.tap_dense_soundness_OnBytesE
#print axioms StarkLensBridge.Link.tap_sparse_soundness_OnBytesE
#print axioms StarkLensBridge.Link.steer_residual_soundness_OnBytesE
#print axioms StarkLensBridge.Link.steer_closed_loop_shared_zt_soundness_OnBytesE

-- Link/TranscriptBinding.lean (31 public theorems)
#print axioms StarkLensBridge.Link.putU64LE_length
#print axioms StarkLensBridge.Link.putU64LE_injective
#print axioms StarkLensBridge.Link.HashLabel.toBytes16_length
#print axioms StarkLensBridge.Link.HashLabel.toBytes16_injective
#print axioms StarkLensBridge.Link.StarkLensStmtTag.idx_lt_2_pow_63
#print axioms StarkLensBridge.Link.StarkLensStmtTag.idx_ge_2_pow_46
#print axioms StarkLensBridge.Link.StarkLensStmtTag.idx_injective
#print axioms StarkLensBridge.Link.StarkLensStmtTag.label_injective
#print axioms StarkLensBridge.Link.StarkLensStmtTag.toBytes16_injective
#print axioms StarkLensBridge.Link.starkLens_label_ne_other_domain
#print axioms StarkLensBridge.Link.starkLens_label_ne_any_leaf
#print axioms StarkLensBridge.Link.starkLens_label_ne_upstream_stmt
#print axioms StarkLensBridge.Link.ForkOtherStmtIdx.idx_lt_2_pow_63
#print axioms StarkLensBridge.Link.starkLens_label_ne_fork_stmt
#print axioms StarkLensBridge.Link.putU32LE_length
#print axioms StarkLensBridge.Link.putU32LE_injective
#print axioms StarkLensBridge.Link.encodeTapSlot_length
#print axioms StarkLensBridge.Link.encodeTapSlot_injective
#print axioms StarkLensBridge.Link.encodeSltapFrame_length
#print axioms StarkLensBridge.Link.encodeSltapFrame_injective
#print axioms StarkLensBridge.Link.encodeSteerSlot_length
#print axioms StarkLensBridge.Link.encodeSteerSlot_injective
#print axioms StarkLensBridge.Link.encodeSlsteerFrame_length
#print axioms StarkLensBridge.Link.encodeSlsteerFrame_injective
#print axioms StarkLensBridge.Link.sltap_prefix_ne_slsteer_prefix
#print axioms StarkLensBridge.Link.encodeMiBindingTail_injective
#print axioms StarkLensBridge.Link.requestHeaderBytesWithMi_injective
#print axioms StarkLensBridge.Link.apartI_starklens
#print axioms StarkLensBridge.Link.digest_preimage_binding_or_collision
#print axioms StarkLensBridge.Link.commit_before_challenge_bcsAtA
#print axioms StarkLensBridge.Link.commit_before_challenge_bcsAtAnchor

-- Link/LimbRanges.lean (15 public theorems)
#print axioms StarkLensBridge.Link.upstream_activationBound_eq_tap
#print axioms StarkLensBridge.Link.rmsNorm_out_abs_le_2047
#print axioms StarkLensBridge.Link.roundedWeightedAvg_abs_le_2047
#print axioms StarkLensBridge.Link.projections_value_abs_le_2047
#print axioms StarkLensBridge.Link.attendHead_out_abs_le_2047
#print axioms StarkLensBridge.Link.attention_mixed_abs_le_2047
#print axioms StarkLensBridge.Link.upstream_wired_site_tap_nowrap
#print axioms StarkLensBridge.Link.five_limb_residual_lt_condition8
#print axioms StarkLensBridge.Link.residual_diff_of_5limb_bounds
#print axioms StarkLensBridge.Link.cumulative_256_slot_steer_fits_5limb
#print axioms StarkLensBridge.Link.two_limb_contains_upstream_bounds
#print axioms StarkLensBridge.Link.limbInt8_2x2_exact_on_upstream_clamped
#print axioms StarkLensBridge.Link.limbInt8_4x2_exact_on_downSum_product
#print axioms StarkLensBridge.Link.llama3_8b_limb_ranges_cert
#print axioms StarkLensBridge.Link.llama70b_limb_ranges_cert

-- Link/GGroupWire.lean (10 public theorems)
#print axioms StarkLensBridge.Link.gGroup_residual_line_eq_delta_OnBytesE
#print axioms StarkLensBridge.Link.gGroup_multislot_superposition_OnBytesE
#print axioms StarkLensBridge.Link.gGroup_shared_zt_joint_soundness_OnBytesE
#print axioms StarkLensBridge.Link.productLimbInt8_eq_upstream_product
#print axioms StarkLensBridge.Link.downSumLimbInt8_eq_upstream_downSum
#print axioms StarkLensBridge.Link.steeredTrace_benign_cast_eq_unsteered
#print axioms StarkLensBridge.Link.steeredModel_benign_cast_eq_unsteered
#print axioms StarkLensBridge.Link.steeredModel_empty_eq_unsteered
#print axioms StarkLensBridge.Link.closedLoopSteeredTrace_benign_cast_eq_unsteered
#print axioms StarkLensBridge.Link.closedLoopSteeredModel_benign_cast_eq_unsteered

-- Link/SoundStarkLens.lean (16 public theorems)
#print axioms StarkLensBridge.Link.goldilocksExtSize_pos
#print axioms StarkLensBridge.Link.goldilocksExtSize_ne_zero_ennreal
#print axioms StarkLensBridge.Link.miAggregateError_eq_unionNum
#print axioms StarkLensBridge.Link.miSharedZtSlotError_le_add
#print axioms StarkLensBridge.Link.miSharedZtSlotError_le_aggregate
#print axioms StarkLensBridge.Link.div_goldilocksExtSize_lt_inv_pow2
#print axioms StarkLensBridge.Link.miAggregateError_llama3_8b_lt
#print axioms StarkLensBridge.Link.miAggregateError_70b_256_lt
#print axioms StarkLensBridge.Link.tap_cheating_fraction_le_miTapSlotError
#print axioms StarkLensBridge.Link.steer_cheating_fraction_le_miSteerSlotError
#print axioms StarkLensBridge.Link.closedLoop_cheating_fraction_le_miSharedZtSlotError
#print axioms StarkLensBridge.Link.starkLensMiGuarantees_holds
#print axioms StarkLensBridge.Link.pr_jointBadEvent_le
#print axioms StarkLensBridge.Link.sound_of_verify_starklens_coupled
#print axioms StarkLensBridge.Link.sound_of_verify_starklens_at
#print axioms StarkLensBridge.Link.sound_of_verify_starklens_upstream_at

end StarkLensBridge.AxiomAudit
