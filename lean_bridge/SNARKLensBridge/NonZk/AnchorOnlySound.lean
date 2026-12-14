-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
SNARKLensBridge/NonZk/AnchorOnlySound.lean:
1. 2-Domino Anchor-Only Compiler Soundness for FlashProve `non_zk 1` (`stages=key,request`,
   no `leaf/<k>.bin`, `tableH = first` in `verifier/src/cp_verify.cpp:2456,2600`).
   - Collapses the 3-stage domino chain (`keySound → entrySound → proofSound`) to 2 dominoes
     (`keySound → proofSound` directly on anchor `(k.cm, k.rcd)`), dropping `entrySound`,
     `entryLocal`, and `entryCoherent` completely!
   - Shrinks trace-insertion factor from `5 = 1 + 4` (2 roots × 2 seed queries) to
     `3 = 1 + 2` (1 root × 2 seed queries), and drops `tVQB (wLC W) W.depthReqL + 2` from `tVC`!
   - Proves `cmsRA_binding_anchor_only_at`, `soundnessBoundAnchorOnly_le_threeStage`, and
     lifts all the way to `VerifiableInference.Sound` (`sound_of_verify_nonzk_anchor_at`).
2. Adversarial Negative Theorem (`nonzk_not_index_private`):
   - Exhibits an explicit 1-query distinguisher against the deterministic zero-salt / zero-blinding
     commitment model `nonZkZeroSaltScheme` (`salt = 0, r = 0`) and proves
     `¬ ZKCP.HasIndexPrivacy R A ζ` for every privacy bound `ζ` with
     `2 * ζ 1 0 + (2 ^ lam)⁻¹ < 1` (e.g. `ζ 1 0 ≤ 1/4` at `lam = 256`).

Scope & Honesty Note:
- `sound_of_verify_nonzk_anchor_at` is a **general 2-domino compiler soundness theorem**
  parameterized over `r : AnchorOnlyCompilerInput` (the exact 2-stage analogue of upstream
  `VerifiableInference.OnPublicFiles.innerCompiledVerifier_sound` in
  `Johnson/Top/InnerCompiledVerifier.lean`). Concrete instantiation on a full `non_zk 1`
  (`salt = 0, r = 0`) FlashProve `Description` is deferred to Phase 3 (upstream `theDescription`
  hardcodes ZK `salt = 40, r > 0`); concrete joint satisfiability (non-vacuity) of all hypotheses
  is verified by explicit instantiation in `SNARKLensBridge/AxiomAudit.lean`.
- `nonzk_not_index_private` proves the 1-query index-privacy break on the deterministic
  `nonZkZeroSaltScheme` (`C b = H(leaf_b)`, `V = true`), formalizing why zero-salt/zero-blinding
  commitments cannot satisfy `ZKCP.HasIndexPrivacy`.

Zero `sorry`, zero custom axioms.
-/
import Johnson.TypedOracleCompiler.RecCompile.FrontRootAns
import Johnson.Top.InnerCompiledVerifier
import ZKCP.Lemmas

set_option autoImplicit false
set_option relaxedAutoImplicit false

noncomputable section

namespace SNARKLensBridge.NonZk

open _root_.Compile TypedOracleCompiler.Iop Rom Prob
open TypedOracleCompiler.Compile.Batch TypedOracleCompiler.Compile.Batch.Cms
open _root_.Iop hiding BatchProtocol GrW WireRB RoundsQueryLayout ProtocolQueryLayout QueryLayout
open OnBytes.Slice
open scoped ENNReal

/-! ## Part 1: 2-Stage Anchor-Only Compiled Verifier (`tableH = first`) -/

section AnchorCompiler

variable {I X Wn : Type} {lam : ℕ} {L : HolographicProtocol I X} {Bd : Type}
  {aT : RoundSplits L.offline.shape} {aL : RoundSplits L.link.shape}

/-- Anchor-only proof (`stages=key,request`): carries the key's one-time proof `piT` and
the online request proof `piB` verified directly against the anchor table `(k.cm, k.rcd)`.
No `leaf/<k>.bin` entry proof `piL` is present. -/
structure AnchorOnlyProof (lam : ℕ) {I X : Type} (L : HolographicProtocol I X)
    (aT : RoundSplits L.offline.shape) where
  piT : OneProtocolProof lam (batTC L aT)
  piB : OneProtocolProof lam L.onlineBatch

variable (W : QueryLayout lam (typedOracleCarrier L Bd aT aL))
  (S : OutOfDomainSampleQueryLayout lam W.K L Bd aT aL)
  (cA : L.OutOfDomainAnswer → List (Dig lam)) (r₀ : L.Rec)

/-- **Anchor-only 2-stage compiled verifier** (`cp_verify.cpp:2456,2600`: `tableH = first`):
verifies ONLY the anchor seed `s0`, the offline key proof `piT` on `(k.cm, k.rcd)`, and
the online request proof `piB` DIRECTLY on `(k.cm, k.rcd)`. -/
def verifyAtAnchorOnly (p : Params) (k : KeyRoot lam L) (x : X)
    (π : AnchorOnlyProof lam L aT) :
    TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) Bool :=
  (outOfDomainSeedIs W S k.cm k.rcd.1).bind fun s0 =>
  (verifyOfflineProof W cA p k.cm k.rcd π.piT).bind fun a =>
  (verifyOnlineProof W cA r₀ p k.cm x k.rcd π.piB).bind fun c =>
  OComp.pure (s0 && a && c)

/-- Typed-query upper bound for the 2-stage anchor-only verifier:
drops `2 + tVQB (wLC W) W.depthReqL` (the link seed and link proof queries) from `tVC W`. -/
def tVCAnchor : ℕ :=
  2 + tVQB (wTC W) W.depthReqT + tVQB (wBC W) W.depthReq

theorem tVCAnchor_le_tVC : tVCAnchor W ≤ tVC W := by
  unfold tVCAnchor tVC
  omega

theorem detBound_verifyAtAnchorOnly (p : Params) (k : KeyRoot lam L) (x : X)
    (π : AnchorOnlyProof lam L aT) :
    DetBound (verifyAtAnchorOnly W S cA r₀ p k x π) (tVCAnchor W) := by
  unfold verifyAtAnchorOnly tVCAnchor
  refine ((detBound_seedIs W S _ _).bind
    (t := tVQB (wTC W) W.depthReqT + (tVQB (wBC W) W.depthReq + 0)) fun _ =>
    (detBound_verifyBS _ _ _ _ _ _ _ _ _ _ _ _ _).bind
      (t := tVQB (wBC W) W.depthReq + 0) fun _ =>
      (detBound_verifyBS _ _ _ _ _ _ _ _ _ _ _ _ _).bind (t := 0) fun _ =>
        detBound_pure _ _).mono ?_
  omega

/-! ## Part 2: Single-Root Trace Insertion (Tightening Trace Factor `5 → 3`) -/

/-- Before a first query of any chain in anchor-only mode, insert ONLY the seed queries of
the FIRST root `cms.take 1` (at most `2` queries, vs `4` for `cms.take 2` in 3-stage mode). -/
def preAtAnchor {t : Tag} (q : FbIn lam (typedOracleCarrier L Bd aT aL) t) :
    TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) Unit :=
  if q.round = 0 then
    match q.head with
    | .f1 cms _ _ => askSeeds W S (cms.take 1)
    | _ => OComp.pure ()
  else OComp.pure ()

def preAllAnchor : (o : OracleName) → domOf lam (typedOracleCarrier L Bd aT aL) o →
    TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) Unit
  | OracleName.fb _, q => preAtAnchor W S q
  | _, _ => OComp.pure ()

abbrev preAAnchor : (o : (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)).ι) →
    (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)).Dom o →
    OComp (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)) Unit :=
  preAllAnchor W S

theorem detBound_preAtAnchor {t : Tag} (q : FbIn lam (typedOracleCarrier L Bd aT aL) t) :
    DetBound (preAtAnchor W S q) 2 := by
  unfold preAtAnchor
  split
  · split
    · rename_i cms _ _ _
      exact (detBound_askSeeds W S _).mono (by
        have := List.length_take_le 1 cms
        omega)
    · exact detBound_pure _ _
  · exact detBound_pure _ _

theorem detBound_preAllAnchor (o : OracleName) (q : domOf lam (typedOracleCarrier L Bd aT aL) o) :
    DetBound (preAllAnchor W S o q) 2 := by
  cases o with
  | fb _ => exact detBound_preAtAnchor W S q
  | _ => exact detBound_pure _ _

/-- Single-root seed ordering: before every round-0 `(F1)` query, the seed query of
its FIRST root (`cms.take 1`) already stands in the prefix trace. -/
def SeedsFirstOne (tr : Tc W) : Prop :=
  ∀ (t : Tag) (pre : Tc W) (q : FbIn lam (typedOracleCarrier L Bd aT aL) t) (a : FsAns lam W.K)
    (post : Tc W) (cms : List (Dig lam)) (x : Option L.XC) (salt : Bits),
    tr = pre ++ fbE t q a :: post → q.round = 0 → q.head = Head.f1 cms x salt →
    ∀ c ∈ cms.take 1, SeedAsked W S pre c

theorem preAllAnchor_round {t : Tag} (q : FbIn lam (typedOracleCarrier L Bd aT aL) t)
    (h : q.round ≠ 0) :
    preAllAnchor W S (OracleName.fb t) q = OComp.pure () := by
  show preAtAnchor W S q = _
  unfold preAtAnchor
  rw [if_neg h]

theorem round_preAllAnchor (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)))
    (o : OracleName) (q : domOf lam (typedOracleCarrier L Bd aT aL) o) :
    ∀ x ∈ ((preAllAnchor W S o q).withTrace.det g).2,
      ∃ (q' : FbIn lam (typedOracleCarrier L Bd aT aL) S.t) (a : FsAns lam W.K),
        x = fbE S.t q' a ∧ q'.round ≠ 0 := by
  intro x hx
  cases o with
  | fb _ =>
    have hx' : x ∈ ((preAtAnchor W S q).withTrace.det g).2 := hx
    unfold preAtAnchor at hx'
    split at hx'
    · split at hx'
      · exact round_log W S g _ x hx'
      · exact absurd hx' List.not_mem_nil
    · exact absurd hx' List.not_mem_nil
  | _ => exact absurd hx List.not_mem_nil

theorem idle_preAllAnchor (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)))
    (o : OracleName) (q : domOf lam (typedOracleCarrier L Bd aT aL) o) :
    ∀ x ∈ ((preAllAnchor W S o q).withTrace.det g).2,
      ((preAllAnchor W S x.1 x.2.1).withTrace.det g).2 = [] := by
  intro x hx
  obtain ⟨q', a, rfl, hr⟩ := round_preAllAnchor W S g o q x hx
  show ((preAllAnchor W S (OracleName.fb S.t) q').withTrace.det g).2 = []
  rw [preAllAnchor_round W S q' hr]
  rfl

theorem seedsFirstOne_of_asksFirst
    (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)))
    (σ : Tc W) (h : AsksFirst (preAAnchor W S) g σ) :
    SeedsFirstOne W S σ := by
  intro t pre q a post cms x salt htr hr hq c hc
  have hb := asksFirst_before (preAAnchor W S) g σ h (idle_preAllAnchor W S g) pre
    (fbE t q a) post htr
  have e : preAllAnchor W S (OracleName.fb t) q = askSeeds W S (cms.take 1) := by
    show preAtAnchor W S q = _
    unfold preAtAnchor
    rw [if_pos hr, hq]
  have hb' : ∀ x ∈ ((askSeeds W S (cms.take 1)).withTrace.det g).2, x ∈ pre := by
    rw [← e]; exact hb
  exact (seedAsked_log W S g _ c hc).mono hb'

theorem seedAskedOne_of_ours {tr : Tc W} (hfirst : SeedsFirstOne W S tr) (C : Ctx W)
    {pre : Tc W} {q : FbIn lam (typedOracleCarrier L Bd aT aL) C.t} {a : FsAns lam W.K}
    {post : Tc W} {l : List (Rec lam W.K (typedOracleCarrier L Bd aT aL) C.t)}
    {cur : Item lam (typedOracleCarrier L Bd aT aL) C.t}
    (htr : tr = pre ++ fbE C.t q a :: post) (hours : Ours C pre q l cur) :
    ∀ c ∈ C.cms.take 1, SeedAsked W S pre c := by
  rcases ours_first0 C hours with ⟨⟨salt, hq⟩, hr⟩ | ⟨q1, a1, salt, hm, hq, hr⟩
  · exact hfirst C.t pre q a post _ _ salt htr hr hq
  · obtain ⟨p1, p2, hp⟩ := List.append_of_mem hm
    intro c hc
    refine (hfirst C.t p1 q1 a1 (p2 ++ fbE C.t q a :: post) _ _ salt ?_ hr hq c hc).mono ?_
    · rw [htr, hp]; simp
    · intro e he; rw [hp]; exact List.mem_append_left _ he

theorem filter_lenBAnchor (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) :
    ∀ σ : Tc W, (lenB (preAAnchor W S) g σ).filter (notFb W) = σ.filter (notFb W)
  | [] => rfl
  | e :: σ => by
    show (((preAllAnchor W S e.1 e.2.1).withTrace.det g).2 ++ e :: lenB (preAAnchor W S) g σ).filter
      (notFb W) = _
    have h0 : (((preAllAnchor W S e.1 e.2.1).withTrace.det g).2).filter (notFb W) = [] := by
      rw [List.filter_eq_nil_iff]
      intro x hx
      obtain ⟨q', a, rfl, -⟩ := round_preAllAnchor W S g e.1 e.2.1 x hx
      simp [notFb, fbE]
    rw [List.filter_append, h0, List.nil_append, List.filter_cons, List.filter_cons,
      filter_lenBAnchor g σ]

theorem extEnc_lenBAnchor (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)))
    (σ : Tc W) (cm : Dig lam) :
    extEnc W (lenB (preAAnchor W S) g σ) cm = extEnc W σ cm := by
  rw [← extEnc_filter W (lenB (preAAnchor W S) g σ), filter_lenBAnchor, extEnc_filter]

/-! ## Part 3: 2-Lane `BadAnchor` & `BcsAtAnchor` (Zero `entrySound`!) -/

/-- All-zero error vector for an idle link lane (requires zero `entrySound` hypothesis). -/
def zeroErr : (s : Shape) → Err s
  | [] => ()
  | _ :: s => (0, zeroErr s)

theorem timesShared_zeroErr (N : ℕ) :
    ∀ (s : Shape) (A : RoundSplits s) (εs : ℝ≥0∞),
      Err.Below (Err.timesShared N A (zeroErr s)) εs
  | [], _, _ => trivial
  | _ :: s, (a, A), εs => by
    constructor
    · cases a.kind <;> simp
    · exact timesShared_zeroErr N s A εs

/-- Idle link lane: returns `none` on every trace and carries zero error, allowing reuse of
upstream `pr_step4_le` with ZERO `entrySound`, ZERO `entryLocal`, ZERO `entryCoherent`. -/
def laneIdleL : Lane W :=
  laneAt W Tag.link (batLC L aL) (wLC W).sh W.prjL some
    (Err.timesShared (2 ^ W.depthReqL) aL (zeroErr L.link.shape))
    (fun _ _ _ => none)

theorem laneIdleL_ok (hLk : (wLC W).OKG) :
    (laneIdleL W).OK (2 ^ W.depthReqL) :=
  laneAt_ok hLk.sh fun _ _ xs => by
    refine cast (congrArg (JointLaw (2 ^ W.depthReqL) L.link.shape aL
        (Err.timesShared (2 ^ W.depthReqL) aL (zeroErr L.link.shape))) ?_)
      (Iop.BatchOne.jointLaw_none (2 ^ W.depthReqL) L.link.shape aL
        (Err.timesShared (2 ^ W.depthReqL) aL (zeroErr L.link.shape)))
    funext j
    cases xs j <;> rfl

/-- Bad-trace event for anchor-only mode: only the key test (`laneTA`), online batch (`laneBA`),
seed collision (`stepSeed`), and hash collisions (`EM ∨ EF`). -/
def BadAnchor (εT : Err L.offline.shape) (εB : Err L.onlineBatch.loc.shape)
    (State : (oneExternalString L.wordLength L.Symbol).Str → X × L.Rec →
      PTr L.onlineBatch.loc.shape → Bool) (tr : Tc W) : Prop :=
  (EM tr ∨ EF tr) ∨ StepEvent (fun pre e =>
    stepS W (laneTA W S cA εT) (laneIdleL W) (laneBA W S cA εB State) pre e ∨
      stepSeed W S pre e) tr

/-- 2-domino `BcsAtAnchor`: outside a rare event, ONLY key-test soundness and online-proof
soundness are needed (NO link domino!), and only `SeedsFirstOne` (1 root) is required. -/
def BcsAtAnchor (Rt : I → X → Prop) (εs : ℝ≥0∞) : Prop :=
  ∃ Bad : Tc W → Prop,
    (∀ (β : Type) (A : TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) β) (t : ℕ),
      A.QueryBound t →
      pr A.withTrace.law {o | Bad o.2} ≤
        (t : ℝ≥0∞) * εs + 2 * ((t + 1 : ℕ) : ℝ≥0∞) ^ 2 / 2 ^ lam) ∧
    (∀ tr tr', Bad tr → Bad (tr ++ tr')) ∧
    (∀ tr cm s, ¬ Bad tr → RunsIn tr (outOfDomainSeedIs W S cm s) true →
      ¬ L.hasCollisionAt (extEnc W tr cm) s) ∧
    (∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm rec π,
      (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne W S tr → ¬ Bad tr →
      RunsIn tr (outOfDomainSeedIs W S cm rec.1) true → RunsIn tr (vTA' W cA cm rec π) true →
      L.hasCollisionAt (extEnc W tr cm) rec.1 ∨ L.decodeIndex (extEnc W tr cm) rec ≠ none) ∧
    (∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm x rec π,
      (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne W S tr → ¬ Bad tr →
      RunsIn tr (outOfDomainSeedIs W S cm rec.1) true → RunsIn tr (vBA' W cA r₀ cm x rec π) true →
      L.decodeIndex (extEnc W tr cm) rec = none ∨
        ∃ i, L.decodeIndex (extEnc W tr cm) rec = some i ∧ Rt i x) ∧
    (∀ tr tr' cm, ¬ Bad (tr ++ tr') → Announced W tr cm →
      extEnc W tr cm = extEnc W (tr ++ tr') cm)

/-- **Theorem 1 (`cmsAnchor_bcs`):**
Derives `BcsAtAnchor` using ONLY offline key soundness (`hS_T`) and online batch soundness
(`hS_B`), with **ZERO `entrySound`, ZERO `entryLocal`, and ZERO `entryCoherent`**! -/
theorem cmsAnchor_bcs (Rno : I → X → Wn → Prop)
    (wit : X × L.Rec → (oneExternalString L.wordLength L.Symbol).Str →
      Tr L.onlineBatch.loc.shape → Wn)
    (εT : Err L.offline.shape) (εB : Err L.onlineBatch.loc.shape) (εs : ℝ≥0∞)
    (hS_T : L.offline.Sound
      (fun rec y => L.hasCollisionAt y rec.1 ∨ L.decodeIndex y rec ≠ none) εT)
    (hS_B : ∀ rec, (L.batAt rec).SndBKT L.maxBatchSize L.early L.late (L.relB Rno rec)
      (fun x y τ => wit (x, rec) y τ) εB)
    (hSd : S.Law εs)
    (hbT : Err.Below (Err.timesShared (2 ^ W.depthReqT) aT εT) εs)
    (hbB : Err.Below εB εs)
    (hlT : L.offline.IsLocal) (hlB : L.onlineBatch.loc.IsLocal)
    (hcT : aT.Coherent) (hco : L.onlineBatch.ann.Coherent) (hW : OKA W cA) :
    BcsAtAnchor W S cA r₀ (fun i x => ∃ w, Rno i x w) εs := by
  choose h0 St h1 h2 h3 h4 h5 using fun rec =>
    (Iop.sndBKT_laws X Wn _ (L.batAt rec) L.maxBatchSize L.early L.late (L.relB Rno rec)
      (fun x y τ => wit (x, rec) y τ) εB).1 (hS_B rec)
  let State : (oneExternalString L.wordLength L.Symbol).Str → X × L.Rec →
      PTr L.onlineBatch.loc.shape → Bool :=
    fun y a => St a.2 y a.1
  have oT : (laneTA W S cA εT).OK (2 ^ W.depthReqT) := laneTA_ok W S cA εT hW.T
  have oL : (laneIdleL W).OK (2 ^ W.depthReqL) := laneIdleL_ok W hW.Lk
  have hbL : Err.Below (Err.timesShared (2 ^ W.depthReqL) aL (zeroErr L.link.shape)) εs :=
    timesShared_zeroErr (2 ^ W.depthReqL) L.link.shape aL εs
  have oB : (laneBA W S cA εB State).OK L.maxBatchSize := by
    refine laneAt_ok hW.B.sh fun pre cms xs => ?_
    cases hr : recBA W S cA pre cms with
    | none =>
      refine cast (congrArg (JointLaw L.maxBatchSize L.onlineBatch.loc.shape L.onlineBatch.ann εB) ?_)
        (Iop.BatchOne.jointLaw_none L.maxBatchSize L.onlineBatch.loc.shape L.onlineBatch.ann εB)
      funext j
      show none = (xs j).bind (stBA W S cA State pre cms)
      cases xs j with
      | none => rfl
      | some xo =>
        show none = stBA W S cA State pre cms xo
        unfold stBA
        rw [hr]; rfl
    | some rec =>
      refine cast (congrArg (JointLaw L.maxBatchSize L.onlineBatch.loc.shape L.onlineBatch.ann εB) ?_)
        (h5 rec (extEnc W pre (cms.getD 0 default))
          fun j => (xs j).bind fun xo => xo.bind fun a => a.1)
      funext j
      show Option.map (St rec (extEnc W pre (cms.getD 0 default)))
          ((xs j).bind fun xo => xo.bind fun a => a.1) = (xs j).bind (stBA W S cA State pre cms)
      cases xs j with
      | none => rfl
      | some xo =>
        show Option.map (St rec (extEnc W pre (cms.getD 0 default))) (xo.bind fun a => a.1) =
          stBA W S cA State pre cms xo
        unfold stBA
        rw [hr]; rfl
  refine ⟨BadAnchor W S cA εT εB State, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro β A t hA
    have h := pr_stepEvent_le (S := typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))
      (fun pre e =>
        stepS W (laneTA W S cA εT) (laneIdleL W) (laneBA W S cA εB State) pre e ∨
          stepSeed W S pre e)
      (fun _ => εs)
      (fun pre e he hs => hs.elim
        (fun hs => hs.elim (fun h1 => h1.1 he) fun h1 =>
          h1.elim (fun h2 => h2.1 he) fun h2 => h2.1 he)
        fun h1 => h1.1 he)
      (fun pre o q _ => pr_step4_le W S rfl rfl rfl rfl rfl hW.base.slots oT oL oB hbT hbL hbB hSd
        pre o q) A t hA
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h
    calc
      pr A.withTrace.law {o | BadAnchor W S cA εT εB State o.2} ≤
          pr A.withTrace.law {o | EM o.2 ∨ EF o.2} +
            pr A.withTrace.law
              {o | StepEvent (fun pre e =>
                stepS W (laneTA W S cA εT) (laneIdleL W) (laneBA W S cA εB State) pre e ∨
                  stepSeed W S pre e) o.2} :=
        pr_union_le _ _ _
      _ ≤ 2 * (t : ℝ≥0∞) ^ 2 / 2 ^ lam + (t : ℝ≥0∞) * εs := add_le_add (hashEvents A t hA) h
      _ ≤ (t : ℝ≥0∞) * εs + 2 * ((t + 1 : ℕ) : ℝ≥0∞) ^ 2 / 2 ^ lam := by
          rw [add_comm]
          gcongr
          exact Nat.le_succ t
  · rintro tr tr' ((h | h) | h)
    · exact Or.inl (Or.inl (h.append tr'))
    · exact Or.inl (Or.inr (h.append tr'))
    · exact Or.inr (StepEvent.append h tr')
  · intro tr cm s hB hrun
    exact seed_not_coll' (fun h => hB (Or.inl (Or.inl h))) (fun h => hB (Or.inl (Or.inr h)))
      (fun h => hB (Or.inr h)) hrun
  · intro tr g cm rec π hg hfirst hB hs0 hrun
    have hM : ¬ EM tr := fun h => hB (Or.inl (Or.inl h))
    have hF : ¬ EF tr := fun h => hB (Or.inl (Or.inr h))
    exact mem_of_accepted_at Tag.test (batTC L aT) (wTC W) W.embT id (fun _ => none)
      W.embE hW.T hlT hcT
      (Lg := fun rec y => L.hasCollisionAt y rec.1 ∨ L.decodeIndex y rec ≠ none)
      (stTA W S cA εT) W.prjT hW.base.prjT_emb some (fun _ => rfl)
      (Err.timesShared (2 ^ W.depthReqT) aT εT) hM hF
      (fun ⟨pre, e, post, h1, h2⟩ => hB (Or.inr ⟨pre, e, post, h1, Or.inl (Or.inl h2)⟩))
      (cmsTA cA cm rec.2) rec π (extEnc W tr cm)
      (fun _ => stOf L.offline εT (extEnc W tr cm) rec)
      (fun _ _ h => absurd rfl h)
      (fun hL => stOf_start hS_T _ rec hL)
      (fun τ m _ h => stOf_prover _ rec τ m h)
      (fun τ _ h => stOf_full _ rec τ h) hrun
      (fun pre q a post l cur htr hours => by
        have hsub : pre ⊆ tr := fun e he => by rw [htr]; exact List.mem_append_left _ he
        have hsd := seedAskedOne_of_ours W S hfirst _ htr hours
        have e1 : seedIn W S pre cm = some rec.1 :=
          seedIn_of_run hg hsub (hsd cm (by simp [cmsTA])) hs0
        have e4 : extEnc W pre cm = extEnc W tr cm :=
          extEnc_before htr hM (ours_cms _ a hours _ (by simp [cmsTA]))
        show ((seedIn W S pre cm).bind fun s =>
            (ansOutT cA (cmsTA cA cm rec.2)).map fun an => (s, an)).map
          (stOf L.offline εT (extEnc W pre cm)) = _
        rw [e1, ansOutT_cmsTA hW.ans, e4]
        rfl)
      (fun p a sl h => by
        change extLeaf tr W.T.ext.depth ((cmsTA cA cm rec.2).getD (W.T.ext.which p) default)
          (W.T.ext.leaf p) = _ at h
        rw [hW.base.extDepth.1, (hW.base.extT p).1, (hW.base.extT p).2] at h
        exact extEnc_apply hW.base h)
  · intro tr g cm x rec π hg hfirst hB hs0 hrun
    have hM : ¬ EM tr := fun h => hB (Or.inl (Or.inl h))
    have hF : ¬ EF tr := fun h => hB (Or.inl (Or.inr h))
    exact mem_of_accepted_at Tag.onl L.onlineBatch (wBC W) W.embB id (xinBA r₀) W.embE hW.B hlB hco
      (Lg := fun a y => L.decodeIndex y a.2 = none ∨
        ∃ i, L.decodeIndex y a.2 = some i ∧ ∃ w, Rno i a.1 w)
      (stBA W S cA State) W.prjB hW.base.prjB_emb some (fun _ => rfl) εB hM hF
      (fun ⟨pre, e, post, h1, h2⟩ =>
        hB (Or.inr ⟨pre, e, post, h1, Or.inl (Or.inr (Or.inr h2))⟩))
      (cmsBA cA cm rec.2) (x, rec) π (extEnc W tr cm)
      (fun i => St rec (extEnc W tr cm) (instR L x i))
      (fun n hn _ => h0 rec n hn)
      (fun _ => by
        show St rec _ (instR L x 0) _ = false
        rw [instR_zero (h0 rec)]
        exact h1 rec _ x)
      (fun τ m _ h => by
        have h' : St rec (extEnc W tr cm) (instR L x (τ.idx - 1)) (.atP τ) = false := h
        show St rec (extEnc W tr cm) (instR L x τ.idx) _ = false
        rcases instR_step (h0 rec) x τ.idx with e | ⟨e1, e2, e3⟩
        · rw [e] at h'
          exact h2 rec _ _ τ m h'
        · rw [e2] at h'
          rw [e3]
          exact h2 rec _ x τ m (h3 rec _ x τ e1 h'))
      (fun τ hL h => Bool.eq_false_iff.2 fun hacc => hL (by
        have h' : St rec (extEnc W tr cm) (instR L x ((L.batAt rec).loc.shape.length - 1))
            (.full τ) = false := h
        rw [instR_last (h0 rec)] at h'
        rcases h4 rec _ x τ h' hacc with h7 | ⟨i, hi, hr⟩
        · exact Or.inl h7
        · exact Or.inr ⟨i, hi, _, hr⟩)) hrun
      (fun pre q a post l cur htr hours => by
        have hsub : pre ⊆ tr := fun e he => by rw [htr]; exact List.mem_append_left _ he
        have hsd := seedAskedOne_of_ours W S hfirst _ htr hours
        have e1 : seedIn W S pre cm = some rec.1 :=
          seedIn_of_run hg hsub (hsd cm (by simp [cmsBA])) hs0
        have e4 : extEnc W pre cm = extEnc W tr cm :=
          extEnc_before htr hM (ours_cms _ a hours _ (by simp [cmsBA]))
        have e : instX (typedOracleCarrier L Bd aT aL) (xinBA r₀ (x, rec)) l.length =
            some (some (instR L x l.length), r₀, r₀) := by
          unfold instX instR
          show (match L.late with
            | some n => if n ≤ l.length then xinBA r₀ (x, rec)
                else (xinBA r₀ (x, rec)).map (typedOracleCarrier L Bd aT aL).early
            | none => (xinBA r₀ (x, rec)).map (typedOracleCarrier L Bd aT aL).early) = _
          cases L.late with
          | none => rfl
          | some n => by_cases hn : n ≤ l.length <;> simp only [hn, if_true, if_false] <;> rfl
        rw [e]
        show ((seedIn W S pre cm).bind fun s =>
            (ansOutB cA (cmsBA cA cm rec.2)).map fun an => (s, an)).bind (fun rc =>
          (some (instR L x l.length)).map fun x' => State (extEnc W pre cm) (x', rc)) = _
        rw [e1, ansOutB_cmsBA hW.ans, e4]
        rfl)
      (fun p a sl h => by
        change extLeaf tr W.B.ext.depth ((cmsBA cA cm rec.2).getD (W.B.ext.which p) default)
          (W.B.ext.leaf p) = _ at h
        rw [hW.base.extDepth.2.2, (hW.base.extB p).1, (hW.base.extB p).2] at h
        exact extEnc_apply hW.base h)
  · intro tr tr' cm hB hann
    exact extEnc_stable (fun h => hB (Or.inl (Or.inl h)))
      (List.prefix_append _ _) (occursIn_of_announced hann)

/-! ## Part 4: 2-Domino Core & Tighter Soundness Bound (`5 → 3`) -/

/-- **Tightened anchor-only soundness bound** over typed oracles:
trace-insertion factor drops from `5 = 1 + 4` to **`3 = 1 + 2`**, and `tVCAnchor ≤ tVC`! -/
def soundnessBoundAnchorOnly (εs : ℝ≥0∞) : ℕ → ℕ → ℝ≥0∞ := fun tC tP =>
  (((tC + tP + tVCAnchor W + 1) * (1 + 2) : ℕ) : ℝ≥0∞) * εs +
    2 * (((tC + tP + tVCAnchor W + 1) * (1 + 2) + 1 : ℕ) : ℝ≥0∞) ^ 2 / 2 ^ lam

theorem soundnessBoundAnchorOnly_sum (εs : ℝ≥0∞) (tC tP : ℕ) :
    soundnessBoundAnchorOnly W εs tC tP = soundnessBoundAnchorOnly W εs (tC + tP) 0 := by
  simp only [soundnessBoundAnchorOnly, Nat.add_zero]

/-- **Theorem 2 (`soundnessBoundAnchorOnly_le_threeStage`):**
The 2-domino anchor-only soundness error is ALWAYS less than or equal to the 3-stage
`soundnessBoundOverTypedOracles` (strictly tighter whenever `εs > 0` or `lam` is finite). -/
theorem soundnessBoundAnchorOnly_le_threeStage (εs : ℝ≥0∞) (tC tP : ℕ) :
    soundnessBoundAnchorOnly W εs tC tP ≤ soundnessBoundOverTypedOracles W εs tC tP := by
  unfold soundnessBoundAnchorOnly soundnessBoundOverTypedOracles
  have hle : (tC + tP + tVCAnchor W + 1) * (1 + 2) ≤ (tC + tP + tVC W + 1) * (1 + 4) := by
    have ht := tVCAnchor_le_tVC W
    omega
  gcongr

/-- **2-Domino Deterministic Core (`coreAnchor`):**
Directly chains `keySound → proofSound` on anchor `(k.cm, k.rcd)` without any entry/link stage! -/
theorem coreAnchor (hW : OKA W cA) (p : Params) {Rt : I → X → Prop} {Bad : Tc W → Prop}
    (hSd : ∀ tr cm s, ¬ Bad tr → RunsIn tr (outOfDomainSeedIs W S cm s) true →
      ¬ L.hasCollisionAt (extEnc W tr cm) s)
    (hT : ∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm rec π,
      (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne W S tr → ¬ Bad tr →
      RunsIn tr (outOfDomainSeedIs W S cm rec.1) true → RunsIn tr (vTA' W cA cm rec π) true →
      L.hasCollisionAt (extEnc W tr cm) rec.1 ∨ L.decodeIndex (extEnc W tr cm) rec ≠ none)
    (hO : ∀ tr (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))) cm x rec π,
      (∀ e ∈ tr, e.2.2 = g e.1 e.2.1) → SeedsFirstOne W S tr → ¬ Bad tr →
      RunsIn tr (outOfDomainSeedIs W S cm rec.1) true → RunsIn tr (vBA' W cA r₀ cm x rec π) true →
      L.decodeIndex (extEnc W tr cm) rec = none ∨
        ∃ i, L.decodeIndex (extEnc W tr cm) rec = some i ∧ Rt i x)
    (hE : ∀ tr tr' cm,
      ¬ Bad (tr ++ tr') → Announced W tr cm → extEnc W tr cm = extEnc W (tr ++ tr') cm)
    (g : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)))
    (k : KeyRoot lam L) (x : X) (π : AnchorOnlyProof lam L aT) (trC rest trV : Tc W) (u : Unit)
    (hsub : trV ⊆ rest) (hrun : RunsIn trV (verifyAtAnchorOnly W S cA r₀ p k x π) true)
    (hg : ∀ e ∈ (trC ++ [annE W k.cm u]) ++ rest, e.2.2 = g e.1 e.2.1)
    (hnb : ¬ Bad (lenB (preAAnchor W S) g ((trC ++ [annE W k.cm u]) ++ rest))) :
    ∃ i, L.decodeIndex (extEnc W trC k.cm) k.rcd = some i ∧ Rt i x := by
  have hn : ∀ o q, (preAllAnchor W S o q).NoCoin := fun o q =>
    noCoin_of_detBound (detBound_preAllAnchor W S o q)
  set tr : Tc W := lenB (preAAnchor W S) g ((trC ++ [annE W k.cm u]) ++ rest) with htr
  have hrun' : RunsIn tr (verifyAtAnchorOnly W S cA r₀ p k x π) true :=
    hrun.mono fun e he => mem_lenB (preAAnchor W S) g _ e (List.mem_append_right _ (hsub he))
  have hans : ∀ e ∈ tr, e.2.2 = g e.1 e.2.1 := lenB_ans (preAAnchor W S) hn g _ hg
  have hfirst : SeedsFirstOne W S tr := seedsFirstOne_of_asksFirst W S g tr ⟨_, rfl⟩
  have hsplit : tr = lenB (preAAnchor W S) g (trC ++ [annE W k.cm u]) ++
      lenB (preAAnchor W S) g rest :=
    lenB_append (preAAnchor W S) g _ _
  have hann : Announced W (lenB (preAAnchor W S) g (trC ++ [annE W k.cm u])) k.cm := by
    cases u
    exact mem_lenB (preAAnchor W S) g _ _ (List.mem_append_right _ (List.mem_singleton.2 rfl))
  have hext : extEnc W trC k.cm = extEnc W tr k.cm := by
    rw [← extEnc_ann trC k.cm u k.cm, ← extEnc_lenBAnchor W S g (trC ++ [annE W k.cm u]) k.cm,
      hsplit]
    exact hE _ _ k.cm (hsplit ▸ hnb) hann
  rw [hext]
  unfold verifyAtAnchorOnly at hrun'
  simp only [runsIn_bind_iff, runsIn_pure_iff] at hrun'
  obtain ⟨s0, hs0, a, ha, c, hc, habc⟩ := hrun'
  simp only [Bool.and_eq_true] at habc
  obtain ⟨⟨rfl, rfl⟩, rfl⟩ := habc
  have hc0 : ¬ L.hasCollisionAt (extEnc W tr k.cm) k.rcd.1 := hSd tr _ _ hnb hs0
  obtain ⟨_, _, ha'⟩ := runsIn_verifyB_of_strict hW.T ha
  obtain ⟨_, _, hc'⟩ := runsIn_verifyB_of_strict hW.B hc
  -- Domino 1 (keySound): anchor decodes!
  have hdec : L.decodeIndex (extEnc W tr k.cm) k.rcd ≠ none :=
    (hT tr g k.cm k.rcd _ hans hfirst hnb hs0 ha').resolve_left hc0
  -- Domino 2 (proofSound): directly on anchor (k.cm, k.rcd)!
  exact (hO tr g k.cm x k.rcd _ hans hfirst hnb hs0 hc').resolve_left hdec

def joinedAnchor (p : Params) {St : Type}
    (Ct : TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) (KeyRoot lam L × St))
    (Pt : St → TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL)
      (X × AnchorOnlyProof lam L aT)) :
    TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) Unit :=
  Ct.bind fun a =>
    (OComp.ask (S := typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))
      OracleName.ann a.1.cm).bind fun _ =>
    (Pt a.2).bind fun xp =>
      (verifyAtAnchorOnly W S cA r₀ p a.1 xp.1 xp.2).bind fun _ => OComp.pure ()

theorem joinedAnchor_queryBound (p : Params) {St : Type}
    {Ct : TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL) (KeyRoot lam L × St)}
    {Pt : St → TypedOracleComputation lam W.K (typedOracleCarrier L Bd aT aL)
      (X × AnchorOnlyProof lam L aT)}
    {tC tP : ℕ} (hC : Ct.QueryBound tC) (hP : ∀ st, (Pt st).QueryBound tP) :
    (joinedAnchor W S cA r₀ p Ct Pt).QueryBound (tC + tP + tVCAnchor W + 1) := by
  have h : (joinedAnchor W S cA r₀ p Ct Pt).QueryBound
      (tC + (1 + (tP + (tVCAnchor W + 0)))) := by
    unfold joinedAnchor
    exact hC.bind fun a =>
      (detBound_ask (S := typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL))
        OracleName.ann a.1.cm).queryBound.bind fun _ =>
      (hP a.2).bind fun xp =>
        (detBound_verifyAtAnchorOnly W S cA r₀ p a.1 xp.1 xp.2).queryBound.bind fun _ => trivial
  exact h.mono (by omega)

/-- Index binding for anchor-only verifier from `BcsAtAnchor`, with trace factor `3 = 1 + 2`. -/
theorem bindingAnchorAt {ISK : Type} (p : Params) (Ryes Rt : I → X → Prop) (εs : ℝ≥0∞)
    (hsub : ∀ i x, Ryes i x → Rt i x)
    (hB : BcsAtAnchor W S cA r₀ Rt εs) (hW : OKA W cA)
    (A : ZKCP.Gen.Arg (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)) I X Unit
      (KeyRoot lam L) ISK (AnchorOnlyProof lam L aT))
    (hA : A.V = verifyAtAnchorOnly W S cA r₀ p) :
    ZKCP.Gen.HasIndexBindingWith (relPair Ryes Rt hsub) A
      (extractorG W KeyRoot.cm KeyRoot.rcd)
      (soundnessBoundAnchorOnly W εs) := by
  intro tC tP St Ct Pt hC hP
  obtain ⟨Bad, hrare, -, hSd, hT, hO, hE⟩ := hB
  have hn : ∀ o q, (preAllAnchor W S o q).NoCoin := fun o q =>
    noCoin_of_detBound (detBound_preAllAnchor W S o q)
  have hpt : ∀ f : Fam (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)),
      PrCoins f (ZKCP.Gen.bindingExp A (extractorG W KeyRoot.cm KeyRoot.rcd) Ct Pt)
          (ZKCP.Gen.bindingBad (relPair Ryes Rt hsub)) ≤
        PrCoins f (between (preAAnchor W S) (joinedAnchor W S cA r₀ p Ct Pt)).withTrace
          {o | Bad o.2} := by
    intro f
    unfold PrCoins
    rw [between_law (preAAnchor W S) hn f, pr_map]
    simp only [ZKCP.Gen.bindingExp, bind_eq, pure_eq, joinedAnchor, _root_.Compile.withTrace_bind,
      OComp.bind_assoc, OComp.ask, OComp.withTrace, OComp.bind, OComp.runEager_bind, OComp.runEager]
    refine pr_bind_le_bind _ _ _ _ _ fun a ha => pr_bind_le_bind _ _ _ _ _ fun b hb => ?_
    have e1 : (A.V a.1.1 b.1.1 b.1.2).runEager f =
        ((verifyAtAnchorOnly W S cA r₀ p a.1.1 b.1.1 b.1.2).withTrace.runEager f).map Prod.fst := by
      rw [hA]
      exact (runEager_withTrace_fst f _).symm
    rw [e1, PMF.bind_map]
    refine pr_bind_le_bind _ _ _ _ _ fun c hc => pr_pure_le_pure ?_
    rintro ⟨hacc, hbad⟩
    by_contra hnb
    have hrun : RunsIn c.2 (verifyAtAnchorOnly W S cA r₀ p a.1.1 b.1.1 b.1.2) true := by
      have := runsIn_of_mem_support
        (detBound_verifyAtAnchorOnly W S cA r₀ p a.1.1 b.1.1 b.1.2) f c hc
      have hc1 : c.1 = true := hacc
      rwa [hc1] at this
    have hnb' : ¬ Bad (lenB (preAAnchor W S) f
        ((a.2 ++ [annE W a.1.1.cm (f OracleName.ann a.1.1.cm)]) ++ (b.2 ++ (c.2 ++ [])))) := by
      simpa [annE] using hnb
    have hgs : ∀ e ∈ (a.2 ++ [annE W a.1.1.cm (f OracleName.ann a.1.1.cm)]) ++
        (b.2 ++ (c.2 ++ [])), e.2.2 = f e.1 e.2.1 := by
      intro e he
      rcases List.mem_append.1 he with h | h
      · rcases List.mem_append.1 h with h | h
        · exact support_withTrace_ans f _ a ha e h
        · rw [List.mem_singleton.1 h]; rfl
      · rcases List.mem_append.1 h with h | h
        · exact support_withTrace_ans f _ b hb e h
        · rcases List.mem_append.1 h with h | h
          · exact support_withTrace_ans f _ c hc e h
          · exact absurd h List.not_mem_nil
    obtain ⟨i, hi, hr⟩ := coreAnchor W S cA r₀ hW p hSd hT hO hE f a.1.1 b.1.1 b.1.2 a.2
      (b.2 ++ (c.2 ++ [])) c.2 _
      (fun e he => List.mem_append_right _ (List.mem_append_left _ he)) hrun hgs hnb'
    have hi' : (extractorG W KeyRoot.cm KeyRoot.rcd (X := X) (Pf := AnchorOnlyProof lam L aT)).Ei
        a.1.1 a.2 = some i := hi
    simp only [hi'] at hbad
    rcases hbad with hb | hb
    · exact hb ⟨(), hr⟩
    · exact hb hr
  calc
    Rom.Pr (ZKCP.Gen.bindingExp A (extractorG W KeyRoot.cm KeyRoot.rcd) Ct Pt)
          (fun _ => ZKCP.Gen.bindingBad (relPair Ryes Rt hsub)) ≤
        Rom.Pr (between (preAAnchor W S) (joinedAnchor W S cA r₀ p Ct Pt)).withTrace
          (fun _ => {o | Bad o.2}) :=
      MeasureTheory.lintegral_mono hpt
    _ = pr (between (preAAnchor W S) (joinedAnchor W S cA r₀ p Ct Pt)).withTrace.law
          {o | Bad o.2} := Pr_eq_law _ _
    _ ≤ soundnessBoundAnchorOnly W εs tC tP :=
        hrare Unit _ _ (between_bound (preAAnchor W S) 2
          (fun o q => (detBound_preAllAnchor W S o q).queryBound) _ _
          (joinedAnchor_queryBound W S cA r₀ p hC hP))

/-- **Theorem 3 (`cmsRA_binding_anchor_only_at`):**
Full 2-domino index-binding soundness over typed oracles for anchor-only (`non_zk 1`) mode!
Requires ONLY `keySound` and `proofSound` (NO `entrySound`, NO `entryLocal`, NO `entryCoherent`),
and achieves the strictly tighter trace factor `3 = 1 + 2` (vs `5 = 1 + 4` in `cmsRA_binding_at`). -/
theorem cmsRA_binding_anchor_only_at {ISK : Type} (p : Params) (Ryes Rno : I → X → Wn → Prop)
    (wit : X × L.Rec → (oneExternalString L.wordLength L.Symbol).Str →
      Tr L.onlineBatch.loc.shape → Wn)
    (εT : Err L.offline.shape) (εB : Err L.onlineBatch.loc.shape) (εs : ℝ≥0∞)
    (sub : ∀ i x, (∃ w, Ryes i x w) → ∃ w, Rno i x w)
    (hS_T : L.offline.Sound
      (fun rec y => L.hasCollisionAt y rec.1 ∨ L.decodeIndex y rec ≠ none) εT)
    (hS_B : ∀ rec, (L.batAt rec).SndBKT L.maxBatchSize L.early L.late (L.relB Rno rec)
      (fun x y τ => wit (x, rec) y τ) εB)
    (hSd : S.Law εs)
    (hbT : Err.Below (Err.timesShared (2 ^ W.depthReqT) aT εT) εs)
    (hbB : Err.Below εB εs)
    (hlT : L.offline.IsLocal) (hlB : L.onlineBatch.loc.IsLocal)
    (hcT : aT.Coherent) (hco : L.onlineBatch.ann.Coherent) (hW : OKA W cA)
    (A : ZKCP.Gen.Arg (typedOracleFamily lam W.K (typedOracleCarrier L Bd aT aL)) I X Unit
      (KeyRoot lam L) ISK (AnchorOnlyProof lam L aT))
    (hA : A.V = verifyAtAnchorOnly W S cA r₀ p) :
    ZKCP.Gen.HasIndexBindingWith
      (relPair (fun i x => ∃ w, Ryes i x w) (fun i x => ∃ w, Rno i x w) sub)
      A (extractorG W KeyRoot.cm KeyRoot.rcd) (soundnessBoundAnchorOnly W εs) :=
  bindingAnchorAt W S cA r₀ p _ _ εs sub
    (cmsAnchor_bcs W S cA r₀ Rno wit εT εB εs hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW)
    hW A hA

end AnchorCompiler

/-! ## Part 5: Lifting 2-Domino Anchor-Only Soundness to `VerifiableInference.Sound` -/

section TopAnchorSound

open VerifiableInference VerifiableInference.OnPublicFiles

/-- Compiler input for a 2-stage anchor-only (`non_zk 1`) argument system. -/
structure AnchorOnlyCompilerInput where
  Index : Type
  Instance : Type
  protocol : HolographicProtocol Index Instance
  LeafBody : Type
  offlineRoundSplits : RoundSplits protocol.offline.shape
  linkRoundSplits : RoundSplits protocol.link.shape
  queryLayout : QueryLayout 256
    (typedOracleCarrier protocol LeafBody offlineRoundSplits linkRoundSplits)
  seedQueries : OutOfDomainSampleQueryLayout 256 queryLayout.K protocol LeafBody
    offlineRoundSplits linkRoundSplits
  answerCode : protocol.OutOfDomainAnswer → List (Dig 256)
  fixedSample : protocol.Rec
  compilerParameters : Params
  oracleCoding : OracleCoding
    (typedOracleFamily 256 queryLayout.K
      (typedOracleCarrier protocol LeafBody offlineRoundSplits linkRoundSplits)) 256
  keyCode : KeyRoot 256 protocol → Option ZKCP.Str
  buildInstance : List Token × List Token → List Token → Option Instance
  nextToken : Index → List Token → Option Token
  ProverKey : Type
  commit : Index → Rom.OComp
    (typedOracleFamily 256 queryLayout.K
      (typedOracleCarrier protocol LeafBody offlineRoundSplits linkRoundSplits))
    (KeyRoot 256 protocol × ProverKey)
  prove : ProverKey → (b : List (Instance × Unit)) →
    Rom.OComp
      (typedOracleFamily 256 queryLayout.K
        (typedOracleCarrier protocol LeafBody offlineRoundSplits linkRoundSplits))
      (ZKCP.Gen.Slots (AnchorOnlyProof 256 protocol offlineRoundSplits) b)
  coinBound : ℕ
  fallbackProof : KeyRoot 256 protocol × AnchorOnlyProof 256 protocol offlineRoundSplits

/-- Typed-oracle anchor-only scheme. -/
def anchorSchemeOverTypedOracles (r : AnchorOnlyCompilerInput) :
    ZKCP.Gen.Arg
      (typedOracleFamily 256 r.queryLayout.K
        (typedOracleCarrier r.protocol r.LeafBody r.offlineRoundSplits r.linkRoundSplits))
      r.Index r.Instance Unit (KeyRoot 256 r.protocol) r.ProverKey
      (AnchorOnlyProof 256 r.protocol r.offlineRoundSplits) :=
  ⟨r.commit, r.prove,
    verifyAtAnchorOnly r.queryLayout r.seedQueries r.answerCode r.fixedSample r.compilerParameters⟩

/-- Full 2-stage anchor-only `VerifiableInference.ArgumentSystem` over one 256-bit hash oracle. -/
def anchorOnlyArgumentSystem (r : AnchorOnlyCompilerInput) : ArgumentSystem :=
  Rec.tokenArgumentSystem
    (schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
    r.keyCode r.coinBound r.buildInstance r.fallbackProof r.nextToken

/-- Anchor-only soundness error in total query budget `t` (trace factor `3`, `tVCAnchor ≤ tVC`). -/
def anchorOnlySoundnessError (r : AnchorOnlyCompilerInput) (εs : ℝ≥0∞)
    (εId : ℕ → ℝ≥0∞) (t : ℕ) : ℝ≥0∞ :=
  soundnessBoundAnchorOnly r.queryLayout εs t 0 + εId t

/-- **Theorem 4 (`sound_of_verify_nonzk_anchor_at`):**
General 2-domino compiler soundness (`VerifiableInference.Sound`) for the 2-stage anchor-only
(`non_zk 1`) argument system — the exact 2-stage analogue of upstream
`VerifiableInference.OnPublicFiles.innerCompiledVerifier_sound`!
Requires ONLY 2 dominoes (`hS_T` / `keySound` and `hS_B` / `proofSound` — ZERO `entrySound`,
ZERO `entryLocal`, ZERO `entryCoherent`!), tightens the compiler trace-insertion factor from
`5` to `3`, and yields `VerifiableInference.Sound` at `anchorOnlySoundnessError r εs εId`
(which is `≤` the 3-stage error). Concrete instantiation on a full `non_zk 1` FlashProve
`Description` is Phase 3; concrete non-vacuity of all hypotheses is witnessed in `AxiomAudit.lean`. -/
theorem sound_of_verify_nonzk_anchor_at (r : AnchorOnlyCompilerInput)
    (Wn : Type) (Rno : r.Index → r.Instance → Wn → Prop)
    (wit : r.Instance × r.protocol.Rec →
      (oneExternalString r.protocol.wordLength r.protocol.Symbol).Str →
      Tr r.protocol.onlineBatch.loc.shape → Wn)
    (εT : Err r.protocol.offline.shape) (εB : Err r.protocol.onlineBatch.loc.shape)
    (εs : ℝ≥0∞) (εId : ℕ → ℝ≥0∞)
    (ext : ZKCP.Extractor 256 r.Index r.Instance Unit (ZKCP.Digest 256)
      (KeyRoot 256 r.protocol × AnchorOnlyProof 256 r.protocol r.offlineRoundSplits))
    (x₀ : r.Instance)
    (hS_T : r.protocol.offline.Sound
      (fun rec y => r.protocol.hasCollisionAt y rec.1 ∨ r.protocol.decodeIndex y rec ≠ none) εT)
    (hS_B : ∀ rec, (r.protocol.batAt rec).SndBKT r.protocol.maxBatchSize r.protocol.early
      r.protocol.late (r.protocol.relB Rno rec) (fun x y τ => wit (x, rec) y τ) εB)
    (hSd : r.seedQueries.Law εs)
    (hbT : Err.Below (Err.timesShared (2 ^ r.queryLayout.depthReqT) r.offlineRoundSplits εT) εs)
    (hbB : Err.Below εB εs)
    (hlT : r.protocol.offline.IsLocal) (hlB : r.protocol.onlineBatch.loc.IsLocal)
    (hcT : r.offlineRoundSplits.Coherent) (hco : r.protocol.onlineBatch.ann.Coherent)
    (hW : OKA r.queryLayout r.answerCode)
    (hCommit : Rec.CommitmentBinds
      (schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
      (extractorOverOneHashFunction r.oracleCoding
        (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd))
      r.keyCode ext (fun i x => ∃ w, Rno i x w)
      (soundnessBoundAnchorOnly r.queryLayout εs) εId)
    (hSound : ∀ i (x' : List Token × List Token) a x,
      r.buildInstance x' a = some x → (∃ w, Rno i x w) →
      (anchorOnlyArgumentSystem r).IsModelOutput i x'.1 x'.2) :
    VerifiableInference.Sound (anchorOnlyArgumentSystem r)
      (anchorOnlySoundnessError r εs εId) := by
  have hBindsTyped : ZKCP.Gen.HasIndexBindingWith
      (relPair (fun i x => ∃ w, Rno i x w) (fun i x => ∃ w, Rno i x w) fun _ _ hw => hw)
      (anchorSchemeOverTypedOracles r)
      (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd)
      (soundnessBoundAnchorOnly r.queryLayout εs) :=
    cmsRA_binding_anchor_only_at r.queryLayout r.seedQueries r.answerCode r.fixedSample
      r.compilerParameters Rno Rno wit εT εB εs (fun _ _ hw => hw)
      hS_T hS_B hSd hbT hbB hlT hlB hcT hco hW (anchorSchemeOverTypedOracles r) rfl
  have hLoc : LocalTo (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd
      (X := r.Instance) (Pf := AnchorOnlyProof 256 r.protocol r.offlineRoundSplits))
      r.oracleCoding := by
    have hleaf : r.oracleCoding.blocks OracleName.leaf = 1 :=
      r.oracleCoding.blocks_eq_one (by norm_num) OracleName.leaf (Equiv.refl _)
    have hnode : r.oracleCoding.blocks OracleName.node = 1 :=
      r.oracleCoding.blocks_eq_one (by norm_num) OracleName.node (Equiv.refl _)
    refine ⟨fun k tr => ?_, fun _ _ _ _ _ => rfl⟩
    show r.protocol.decodeIndex (extEnc r.queryLayout tr k.cm) k.rcd =
      r.protocol.decodeIndex (extEnc r.queryLayout (single r.oracleCoding tr) k.cm) k.rcd
    rw [extEnc_single r.queryLayout r.oracleCoding hleaf hnode tr]
  have hBindsOne : ZKCP.Gen.HasIndexBindingWith
      (ZKCP.Special.toPair (ZKCP.languageRelation fun i x => ∃ w, Rno i x w))
      (schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
      (extractorOverOneHashFunction r.oracleCoding
        (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd))
      (soundnessBoundAnchorOnly r.queryLayout εs) :=
    Rom.binding_overOne r.oracleCoding
      (ZKCP.Special.toPair (ZKCP.languageRelation fun i x => ∃ w, Rno i x w))
      (anchorSchemeOverTypedOracles r)
      (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd) hLoc
      (soundnessBoundAnchorOnly r.queryLayout εs)
      (fun tC tP St Ct Pt hC hP => hBindsTyped tC tP St Ct Pt hC hP)
  have hSFW : SoundForWith (anchorOnlyArgumentSystem r)
      (ext.buildInstance : ZKCP.Extractor 256 r.Index (List Token × List Token) Unit
        (ZKCP.Digest 256)
        (List Token × (KeyRoot 256 r.protocol ×
          AnchorOnlyProof 256 r.protocol r.offlineRoundSplits))).Ei
      (anchorOnlyArgumentSystem r).IsModelOutput
      (anchorOnlySoundnessError r εs εId) :=
    Rec.soundForWith_systemE_ext
      (schemeOverOneHashFunction r.oracleCoding (anchorSchemeOverTypedOracles r))
      (extractorOverOneHashFunction r.oracleCoding
        (extractorG r.queryLayout KeyRoot.cm KeyRoot.rcd))
      r.keyCode ext r.coinBound r.fallbackProof r.nextToken
      hBindsOne
      (fun k x π => noCoin_overOne r.oracleCoding _
        (noCoin_of_detBound _ _
          (detBound_verifyAtAnchorOnly r.queryLayout r.seedQueries r.answerCode
            r.fixedSample r.compilerParameters k x π)))
      hCommit (anchorOnlyArgumentSystem r).IsModelOutput x₀ hSound
      (fun tC tP => le_of_eq (congrArg (fun e => e + εId (tC + tP))
        (soundnessBoundAnchorOnly_sum r.queryLayout εs tC tP)))
  exact ⟨_, hSFW⟩

end TopAnchorSound

/-! ## Part 6: Adversarial Negative Theorem — `non_zk 1` Is NOT Index-Private! -/

section NonZkNotIndexPrivate

open MeasureTheory

/-- Trivial indexed relation over two distinct weight indices (`false` vs `true`) that share
identical public parameters `pp = ()` (e.g. two weight matrices of the same Llama-3-8B shape). -/
def nonZkIndexRel : ZKCP.IndexedRelation Bool Unit Unit Unit where
  rel := fun _ _ _ => True
  pp := fun _ => ()

/-- Deterministic zero-salt (`salt = 0`), zero-blinding (`r = 0`) commitment scheme:
commits to index `b : Bool` by hashing its deterministic leaf preimage `leafOf b` directly
with the random oracle (zero salt, zero RS blinding randomness). -/
def nonZkZeroSaltScheme (lam : ℕ) (leaf0 leaf1 : ZKCP.Str) :
    ZKCP.Arg lam Bool Unit Unit (ZKCP.Digest lam) Unit Unit where
  C := fun b =>
    ZKCP.OComp.query (if b then leaf1 else leaf0) fun d => ZKCP.OComp.pure (d, ())
  P := fun _ _ _ => ZKCP.OComp.pure ()
  V := fun _ _ _ => ZKCP.OComp.pure true

/-- Explicit 1-query adversarial verifier (`tV = 1`, `N = 0` sessions):
ignores `ivk`, queries the random oracle ONCE on `leaf1`, and halts. -/
def nonZkOneQueryDistinguisher (lam : ℕ) (leaf1 : ZKCP.Str) :
    ZKCP.Digest lam → ZKCP.AdvVerifier lam Unit Unit :=
  fun _ => ZKCP.AdvVerifier.query leaf1 fun _ => ZKCP.AdvVerifier.halt

theorem nonZkOneQueryDistinguisher_bound (lam : ℕ) (leaf1 : ZKCP.Str) (ivk : ZKCP.Digest lam) :
    (nonZkOneQueryDistinguisher lam leaf1 ivk).QueryBound 1 :=
  fun _ => trivial

/-- Valid environment (trivial, since the 1-query distinguisher runs `N = 0` sessions). -/
def nonZkTrivialEnv : ZKCP.Env Bool Unit Unit Unit :=
  fun _ _ => ((), ())

theorem nonZkTrivialEnv_valid (b : Bool) : nonZkTrivialEnv.IsValid nonZkIndexRel b :=
  fun _ => trivial

/-- Distinguishing event: the single query `(leaf1, d)` returned `d = ivk`. -/
def distinguishEvent (lam : ℕ) (leaf1 : ZKCP.Str) : Set (ZKCP.View lam (ZKCP.Digest lam) Unit Unit) :=
  {v | v.trace = [(leaf1, v.ivk)]}

/-- Probability under `ZKCP.U lam` that two distinct strings collide: `Pr[f q₀ = f q₁] = (2^lam)⁻¹`. -/
theorem U_collision_prob (lam : ℕ) {q0 q1 : ZKCP.Str} (hne : q0 ≠ q1) :
    ZKCP.U lam {f : ZKCP.Oracle lam | f q0 = f q1} = ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ := by
  classical
  have hunion : {f : ZKCP.Oracle lam | f q0 = f q1} =
      ⋃ d : ZKCP.Digest lam, {f : ZKCP.Oracle lam | ∀ q ∈ ({q0, q1} : Finset ZKCP.Str), f q = d} := by
    ext f
    simp only [Set.mem_setOf_eq, Set.mem_iUnion, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · intro h
      refine ⟨f q0, fun q hq => ?_⟩
      rcases hq with rfl | rfl
      · rfl
      · exact h.symm
    · rintro ⟨d, hd⟩
      rw [hd q0 (Or.inl rfl), hd q1 (Or.inr rfl)]
  rw [hunion, measure_iUnion]
  · have hcard : ({q0, q1} : Finset ZKCP.Str).card = 2 := Finset.card_pair hne
    have hterm : ∀ d : ZKCP.Digest lam,
        ZKCP.U lam {f : ZKCP.Oracle lam | ∀ q ∈ ({q0, q1} : Finset ZKCP.Str), f q = d} =
          ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ ^ 2 := fun d => by
      simpa [hcard] using ZKCP.U_cylinder ({q0, q1} : Finset ZKCP.Str) (fun _ => d)
    simp_rw [hterm]
    rw [tsum_fintype, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have hcardD : Fintype.card (ZKCP.Digest lam) = 2 ^ lam := by
      simp [ZKCP.Digest]
    rw [hcardD, sq, ← mul_assoc]
    have hne0 : ((2 ^ lam : ℕ) : ℝ≥0∞) ≠ 0 := by positivity
    have hnetop : ((2 ^ lam : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
    rw [ENNReal.mul_inv_cancel hne0 hnetop, one_mul]
  · intro d₁ d₂ hneD
    rw [Function.onFun, Set.disjoint_left]
    intro f hf₁ hf₂
    have e1 := hf₁ q0 (Finset.mem_insert_self _ _)
    have e2 := hf₂ q0 (Finset.mem_insert_self _ _)
    exact hneD (e1.symm.trans e2)
  · intro d
    have heq : {f : ZKCP.Oracle lam | ∀ q ∈ ({q0, q1} : Finset ZKCP.Str), f q = d} =
        Set.pi ({q0, q1} : Finset ZKCP.Str) fun _ => {d} := by
      ext f; simp
    rw [heq]
    exact MeasurableSet.pi (Finset.countable_toSet _) fun _ _ => MeasurableSet.singleton _

/-- **Adversarial Negative Theorem (`nonzk_not_index_private`):**
Under `salt = 0, r = 0` (deterministic leaf commitment with distinct leaf preimages
`leaf0 ≠ leaf1` for two indices sharing identical public parameters `pp`), a 1-query
adversarial verifier distinguishes the two indices with advantage `1 - 2^{-lam}`!
Hence `¬ ZKCP.HasIndexPrivacy nonZkIndexRel (nonZkZeroSaltScheme lam leaf0 leaf1) ζ`
for EVERY privacy bound `ζ` satisfying `2 * ζ 1 0 + (2 ^ lam)⁻¹ < 1` (in particular,
any `ζ 1 0 ≤ 1/4` at `lam = 256`). -/
theorem nonzk_not_index_private (lam : ℕ) (leaf0 leaf1 : ZKCP.Str) (hne : leaf0 ≠ leaf1)
    (ζ : ℕ → ℕ → ℝ≥0∞) (hζ : 2 * ζ 1 0 + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ < 1) :
    ¬ ZKCP.HasIndexPrivacy nonZkIndexRel (nonZkZeroSaltScheme lam leaf0 leaf1) ζ := by
  rintro ⟨Sim, hSim⟩
  let Vt := nonZkOneQueryDistinguisher lam leaf1
  let E := distinguishEvent lam leaf1
  have hVt : ∀ ivk, (Vt ivk).QueryBound 1 := nonZkOneQueryDistinguisher_bound lam leaf1
  have hTrue := (hSim true nonZkTrivialEnv (nonZkTrivialEnv_valid true) 1 Vt 0 hVt).1
  have hFalse := (hSim false nonZkTrivialEnv (nonZkTrivialEnv_valid false) 1 Vt 0 hVt).1
  -- Step 1: Real probability at `true` is 1.
  have hRealTrue : ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
      (nonZkTrivialEnv.onView true) true 0) (fun _ => E) = 1 := by
    have hpt : ∀ f : ZKCP.Oracle lam,
        ZKCP.PrCoins f (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
          (nonZkTrivialEnv.onView true) true 0) E = 1 := fun f => by
      simp [ZKCP.PrCoins, ZKCP.realExp, ZKCP.realLoop, nonZkZeroSaltScheme, Vt,
        nonZkOneQueryDistinguisher, ZKCP.OComp.run, ZKCP.OComp.bind, Bind.bind,
        ZKCP.prob, E, distinguishEvent]
    simp [ZKCP.Pr, hpt]
  -- Step 2: Real probability at `false` is (2^lam)⁻¹.
  have hRealFalse : ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
      (nonZkTrivialEnv.onView false) false 0) (fun _ => E) = ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ := by
    have hpt : ∀ f : ZKCP.Oracle lam,
        ZKCP.PrCoins f (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
          (nonZkTrivialEnv.onView false) false 0) E =
          Set.indicator {f : ZKCP.Oracle lam | f leaf0 = f leaf1} (1 : ZKCP.Oracle lam → ℝ≥0∞) f := by
      intro f
      simp only [ZKCP.PrCoins, ZKCP.realExp, ZKCP.realLoop, nonZkZeroSaltScheme, Vt,
        nonZkOneQueryDistinguisher, ZKCP.OComp.run, ZKCP.OComp.bind, Bind.bind,
        Bool.false_eq_true, ↓reduceIte, List.nil_append, ZKCP.prob, PMF.toOuterMeasure_pure_apply,
        E, distinguishEvent, Set.mem_setOf_eq, List.cons.injEq, Prod.mk.injEq, true_and, and_true,
        Set.indicator, Pi.one_apply]
      by_cases h : f leaf0 = f leaf1
      · simp [h]
      · simp [h, Ne.symm h]
    have hmeas : MeasurableSet {f : ZKCP.Oracle lam | f leaf0 = f leaf1} := by
      have heq : {f : ZKCP.Oracle lam | f leaf0 = f leaf1} =
          ⋃ d : ZKCP.Digest lam,
            Set.pi ({leaf0, leaf1} : Finset ZKCP.Str) fun _ => {d} := by
        ext f
        simp only [Set.mem_setOf_eq, Set.mem_iUnion, Set.mem_pi, Finset.mem_coe,
          Finset.mem_insert, Finset.mem_singleton, Set.mem_singleton_iff]
        constructor
        · intro h; refine ⟨f leaf0, fun q hq => ?_⟩
          rcases hq with rfl | rfl
          · rfl
          · exact h.symm
        · rintro ⟨d, hd⟩; rw [hd leaf0 (Or.inl rfl), hd leaf1 (Or.inr rfl)]
      rw [heq]
      exact MeasurableSet.iUnion fun _ =>
        MeasurableSet.pi (Finset.countable_toSet _) fun _ _ => MeasurableSet.singleton _
    change ∫⁻ f, ZKCP.PrCoins f (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
      (nonZkTrivialEnv.onView false) false 0) E ∂(ZKCP.U lam) = _
    simp_rw [hpt]
    rw [lintegral_indicator_one hmeas]
    exact U_collision_prob lam hne
  -- Step 3: Ideal probability is identical for `true` and `false` (same `pp = ()`, `N = 0`).
  have hIdealEq :
      ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView true) true 0) E =
      ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView false) false 0) E := by
    rfl
  set pI := ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView true) true 0) E
  -- Step 4: SD bounds give `1 - pI ≤ ζ 1 0` and `pI - (2^lam)⁻¹ ≤ ζ 1 0`.
  have h1 : 1 - pI ≤ ζ 1 0 := by
    have hle := le_iSup (fun T => max
      (ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
        (nonZkTrivialEnv.onView true) true 0) (fun _ => T) -
       ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView true) true 0) T)
      (ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView true) true 0) T -
       ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
        (nonZkTrivialEnv.onView true) true 0) (fun _ => T))) E
    have hle' := le_trans hle hTrue
    rw [hRealTrue] at hle'
    exact le_trans (le_max_left _ _) hle'
  have h2 : pI - ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ ≤ ζ 1 0 := by
    have hle := le_iSup (fun T => max
      (ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
        (nonZkTrivialEnv.onView false) false 0) (fun _ => T) -
       ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView false) false 0) T)
      (ZKCP.prob (ZKCP.idealExp nonZkIndexRel Sim Vt (nonZkTrivialEnv.onView false) false 0) T -
       ZKCP.Pr (ZKCP.realExp (nonZkZeroSaltScheme lam leaf0 leaf1) Vt
        (nonZkTrivialEnv.onView false) false 0) (fun _ => T))) E
    have hle' := le_trans hle hFalse
    rw [hRealFalse, ← hIdealEq] at hle'
    exact le_trans (le_max_right _ _) hle'
  -- Step 5: Combine: `1 ≤ (1 - pI) + pI ≤ (1 - pI) + (pI - (2^lam)⁻¹) + (2^lam)⁻¹ ≤ 2*ζ 1 0 + (2^lam)⁻¹ < 1`!
  have hcontra : (1 : ℝ≥0∞) ≤ 2 * ζ 1 0 + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ := by
    calc (1 : ℝ≥0∞) ≤ (1 - pI) + pI := le_tsub_add
      _ ≤ (1 - pI) + ((pI - ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹) + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹) := by
          gcongr
          exact le_tsub_add
      _ = ((1 - pI) + (pI - ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹)) + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ :=
          (add_assoc _ _ _).symm
      _ ≤ (ζ 1 0 + ζ 1 0) + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ := by gcongr
      _ = 2 * ζ 1 0 + ((2 ^ lam : ℕ) : ℝ≥0∞)⁻¹ := by rw [two_mul]
  exact not_lt_of_ge hcontra hζ

end NonZkNotIndexPrivate

end SNARKLensBridge.NonZk
