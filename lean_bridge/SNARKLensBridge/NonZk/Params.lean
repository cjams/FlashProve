-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
/-
SNARKLensBridge/NonZk/Params.lean:
Formal model of FlashProve `non_zk 1` policy parameters, byte-level parsing, and fail-closed gates.

Matches the exact C++ `non_zk` diff (`main..non-zk-assured`):
- `blocks/hash/hash.h:72-74` (`salt_length_fits`, `salt_length_fits_non_zk`)
- `blocks/numbers/codes.h:74` (`tail_for` returns 0 under `non_zk`)
- `blocks/frame/parameters.h:91,148-154,204-254` (`read_parameters`: optional `non_zk <0|1>`,
  allowing `salt 0` iff `non_zk 1`, rejecting `mi_steer` whenever `non_zk = 0`)
- `blocks/frame/configure.h:192-206` (skipping `hiding_conditions_missed` iff `non_zk 1`)
- `verifier/src/cp_verify.cpp:1224,1392,2211,2456` (`-allow-non-zk` opt-in gate,
  `mi_steer` requires `non_zk 1`, `anchorOnly` requires `non_zk 1` and `entry == 0`)

Zero `sorry`, zero custom axioms.
-/
import OnBytes.Params.File
import OnBytes.Params.Configure
import Fmt.Rules4
import Fmt.Rules1Laws

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace SNARKLensBridge.NonZk

open OnBytes.Params

/-! ## 1. Salt length & RS blinding tail rules (`blocks/hash/hash.h`, `blocks/numbers/codes.h`) -/

/-- Minimum leaf salt length in ZK mode (40 bytes, `blocks/hash/hash.h:72`). -/
def saltFloorBytes : Nat := 40

/-- Maximum leaf salt length (64 bytes, `blocks/hash/hash.h:72`). -/
def saltMostBytes : Nat := 64

/-- ZK salt length predicate (`blocks/hash/hash.h:73`: `salt_length_fits`). -/
def saltLengthFits (saltBytes : Nat) : Bool :=
  decide (saltFloorBytes ≤ saltBytes) && decide (saltBytes ≤ saltMostBytes) &&
    decide (saltBytes % 8 = 0)

/-- Non-ZK salt length predicate (`blocks/hash/hash.h:74`: `salt_length_fits_non_zk`). -/
def saltLengthFitsNonZk (saltBytes : Nat) : Bool :=
  (saltBytes == 0) || saltLengthFits saltBytes

/-- Unified salt length predicate parameterized by `nonZk`. -/
def saltLengthAllowed (nonZk : Bool) (saltBytes : Nat) : Bool :=
  if nonZk then saltLengthFitsNonZk saltBytes else saltLengthFits saltBytes

/-- Blinding tail length `tail_for(s, t)` (`blocks/numbers/codes.h:74`).
In `non_zk = true` mode, blinding tails collapse to `0`. -/
def tailFor (nonZk circle : Bool) (t : Nat) : Nat :=
  if nonZk then 0
  else if circle && t != 0 && t % 2 == 0 then t + 1 else t

theorem tailFor_non_zk_zero (circle : Bool) (t : Nat) :
    tailFor true circle t = 0 := rfl

theorem saltLengthAllowed_zk_rejects_zero :
    saltLengthAllowed false 0 = false := by decide

theorem saltLengthAllowed_non_zk_admits_zero :
    saltLengthAllowed true 0 = true := by decide

theorem saltLengthAllowed_zero_implies_non_zk {nonZk : Bool}
    (h : saltLengthAllowed nonZk 0 = true) : nonZk = true := by
  cases nonZk
  · simp [saltLengthAllowed, saltLengthFits, saltFloorBytes] at h
  · rfl

theorem saltLengthAllowed_mono {saltBytes : Nat}
    (h : saltLengthAllowed false saltBytes = true) :
    saltLengthAllowed true saltBytes = true := by
  have hf : saltLengthFits saltBytes = true := by
    simpa [saltLengthAllowed] using h
  simp [saltLengthAllowed, saltLengthFitsNonZk, hf]

theorem saltLengthAllowed_mod8 {nonZk : Bool} {saltBytes : Nat}
    (h : saltLengthAllowed nonZk saltBytes = true) :
    saltBytes % 8 = 0 ∧ saltBytes ≤ 64 := by
  cases nonZk <;> simp [saltLengthAllowed, saltLengthFitsNonZk, saltLengthFits,
    saltFloorBytes, saltMostBytes] at h
  · exact ⟨h.2, h.1.2⟩
  · rcases h with rfl | ⟨⟨_, hle⟩, hmod⟩
    · omega
    · exact ⟨hmod, hle⟩

/-! ## 2. Extended policy record & strict parser (`blocks/frame/parameters.h`) -/

/-- Extended policy lines with `non_zk` flag (`blocks/frame/parameters.h:91`). -/
structure NonZkLines where
  /-- Base 32-line parameter structure from upstream `OnBytes.Params.Lines`. -/
  base : OnBytes.Params.Lines
  /-- Optional `non_zk <0|1>` flag (defaults to `false` when omitted). -/
  nonZk : Bool
  deriving DecidableEq, Repr, Inhabited

/-- Maximum number of `mi_tap` or `mi_steer` slots admitted by C++ `polScan`
(`verifier/src/cp_verify.cpp:1093-1160`, `mi_is_valid_tap_slots` / `mi_is_valid_steer_slots`). -/
def maxMiSlots : Nat := 256

/-- Policy-level metadata and verifier CLI flags (`verifier/src/cp_verify.cpp`).
Note: C++ `cpMain:3724` enforces `non_zk ⇒ allowNonZkFlag` unconditionally on real verification
calls (while `runStage:1389` skips it only in `-plan` planning mode and internal callbacks). -/
structure NonZkPolicyExt where
  /-- Parsed parameter lines including `nonZk`. -/
  lines : NonZkLines
  /-- Number of `mi_tap` slots declared in the policy tail (`0` if absent, `≤ 256`). -/
  miTapSlots : Nat := 0
  /-- Number of `mi_steer` slots declared in the policy tail (`0` if absent, `≤ 256`). -/
  miSteerSlots : Nat
  /-- Whether the verifier was invoked with `-allow-non-zk`. -/
  allowNonZkFlag : Bool
  /-- Whether an entry/leaf file (`leaf/<k>.bin`) was supplied (`false` ⇒ anchor-only). -/
  hasEntryFile : Bool
  /-- Entry copy index (`0` in anchor-only mode). -/
  entryIndex : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Peek whether the next `\n`-terminated line begins with `head ++ " "`
(`StrictLines::peek_head`, `blocks/frame/parameters.h:148-154`). -/
def peekHead (head : String) (t : List UInt8) : Bool :=
  match OnBytes.Params.cutAt 0x0A t with
  | none => false
  | some (l, _) => (OnBytes.Params.behind (head.toUTF8.toList ++ [0x20]) l).isSome

/-- Exact byte-level check matching `blocks/frame/parameters.h:244-246`:
`(end - pos > 9 && compare(pos, 9, "mi_steer ") == 0) || (end - pos == 8 && compare(pos, 8, "mi_steer") == 0)`.
In particular, a bare 9-byte `"mi_steer "` line with empty argument is NOT matched here
(it is refused later by `cp_verify.cpp:1154` `oneSpelling()`). -/
def isMiSteerLineBytes (line : List UInt8) : Bool :=
  let tok := "mi_steer".toUTF8.toList
  line == tok ||
    match OnBytes.Params.behind (tok ++ [0x20]) line with
    | some rest => !rest.isEmpty
    | none => false

/-- Exact C++ boundary verification: bare 9-byte `"mi_steer "` is not matched by `read_parameters`. -/
theorem isMiSteerLineBytes_bare_space_false :
    isMiSteerLineBytes ("mi_steer ".toUTF8.toList) = false := by
  decide +kernel

/-- Split a byte list into lines separated by `0x0A` (`\n`), matching the C++ `for` loop
in `blocks/frame/parameters.h:241-252`. -/
def splitLinesBytesAux : Nat → List UInt8 → List (List UInt8)
  | 0, _ => []
  | _, [] => []
  | fuel + 1, bs =>
    match OnBytes.Params.cutAt 0x0A bs with
    | none => [bs]
    | some (line, rest) => line :: splitLinesBytesAux fuel rest

def splitLinesBytes (bs : List UInt8) : List (List UInt8) :=
  splitLinesBytesAux (bs.length + 1) bs

/-- Scan `rest` for any `mi_steer` policy line (`blocks/frame/parameters.h:241-252`). -/
def hasMiSteerLine (rest : List UInt8) : Bool :=
  (splitLinesBytes rest).any isMiSteerLineBytes

/-- First 32 parameter lines allowing `salt 0` (pre-`non_zk` floor check). -/
def linesPrefixNonZk : OnBytes.Params.Reading OnBytes.Params.Lines := do
  versionLine
  let sec ← one "sec" 1 256
  let reading ← one "reading" 1 2
  let rowcost ← one "rowcost" 1 2
  let slots ← one "slots" 1 (2 ^ 20)
  demand (isPowerOfTwo slots) "parameter-range: slots"
  let answers ← one "answers" 1 4
  let _ ← one "record" 1 1
  let wf ← workLine "work field" sec
  let ws ← workLine "work sample" sec
  let wc ← workLine "work closeness" sec
  let wp ← workLine "work positions" sec
  let wm ← workLine "work smallness" sec
  let salt ← one "salt" 0 64
  demand (saltLengthFitsNonZk salt) "parameter-range: salt"
  let listed ← one "listed" 0 0
  let link ← groupLines "link"
  let folded ← groupLines "folded"
  let omega ← groupLines "omega"
  let own ← groupLines "own"
  let onceFolded ← groupLines "once-folded"
  let onceOmega ← groupLines "once-omega"
  let onceOwn ← groupLines "once-own"
  let onceRanges ← groupLines "once-ranges"
  let rangesPart ← one "ranges-part" 1 40
  demand (own.logN == omega.logN && own.logL == omega.logL && onceOwn.logN == onceOmega.logN &&
    onceOwn.logL == onceOmega.logL) "parameter-own-code"
  demand (folded.maskLogN == omega.maskLogN && folded.maskLogL == omega.maskLogL &&
    onceFolded.maskLogN == onceOmega.maskLogN && onceFolded.maskLogL == onceOmega.maskLogL)
    "parameter-one-mask-code"
  match ← numbers "table" (some 6) with
  | [b, n, i, m, e, w] =>
    demand (decide (n ≤ 32)) "parameter-table-shape"
    demand (decide (b ≤ 20) && i != 0 && decide (i + m < 2 ^ n) && (e == 0) &&
      decide (w ≤ 40) && decide (b ≤ w)) "parameter-table-shape"
    pure {
      sec, reading, rowcost, slots, answers,
      workField := wf, workSample := ws, workCloseness := wc,
      workPositions := wp, workSmallness := wm,
      salt, listed, link, folded, omega, own,
      onceFolded, onceOmega, onceOwn, onceRanges, rangesPart,
      tableRowsLog := b, tableLogN := n, tableData := i,
      tableRandom := m, blockLog := w
    }
  | _ => refuse "parameter-line-values: table"

/-- Post-`table` tail check (`blocks/frame/parameters.h:239-252`):
reads optional `non_zk <0|1>`, enforces salt floor & `mi_steer` gate when `non_zk = 0`. -/
def parseNonZkTail (base : OnBytes.Params.Lines) : OnBytes.Params.Reading NonZkLines := fun rem =>
  let parsed : Except String (Bool × List UInt8) :=
    if peekHead "non_zk" rem then
      match one "non_zk" 0 1 rem with
      | .error e => .error e
      | .ok (v, r1) => .ok (v != 0, r1)
    else
      .ok (false, rem)
  match parsed with
  | .error e => .error e
  | .ok (nonZk, rest) =>
    if !saltLengthAllowed nonZk base.salt then
      .error "parameter-range: salt"
    else if !nonZk && hasMiSteerLine rest then
      .error "parameter-mi-steer-requires-non-zk"
    else
      .ok ({ base, nonZk }, rest)

/-- Exact Lean formalization of `read_parameters` with `non_zk` support
(`blocks/frame/parameters.h:186-254`). -/
def linesNonZk : OnBytes.Params.Reading NonZkLines := do
  let base ← linesPrefixNonZk
  parseNonZkTail base

/-- Read a parameter file with `non_zk` support (`blocks/frame/parameters.h`). -/
def readLinesNonZk (file : ByteArray) : Except String (NonZkLines × ByteArray) :=
  (linesNonZk file.toList).map fun x => (x.1, ⟨x.2.toArray⟩)

/-! ## 3. Policy admission & verifier fail-closed gates (`cp_verify.cpp`, `configure.h`) -/

/-- Whether hiding conditions (`OnBytes/Params/Gate.lean`) are enforced during `configure`.
Matches `blocks/frame/configure.h:195`: skipped iff `non_zk = true`. -/
def enforcesHidingConditions (ln : NonZkLines) : Bool := !ln.nonZk

/-- Verifier policy & CLI gate (`verifier/src/cp_verify.cpp:1093-1160,1224,1392,2211,2456,3724`).
Returns `Except.ok ()` iff all fail-closed `non_zk` / `mi_tap` / `mi_steer` / `anchorOnly` checks pass,
including the C++ slot caps `miTapSlots ≤ 256` and `miSteerSlots ≤ 256` and `listed = 0`. -/
def verifyNonZkGate (ext : NonZkPolicyExt) : Except String Unit :=
  if ext.lines.base.listed != 0 then
    .error "parameter-range: listed"
  else if !saltLengthAllowed ext.lines.nonZk ext.lines.base.salt then
    .error "parameter-range: salt"
  else if ext.miTapSlots > maxMiSlots then
    .error "policy-mi-tap-slots"
  else if ext.miSteerSlots > maxMiSlots then
    .error "policy-mi-steer-slots"
  else if ext.miSteerSlots > 0 && !ext.lines.nonZk then
    .error "policy-mi-steer-requires-non-zk"
  else if ext.lines.nonZk && !ext.allowNonZkFlag then
    .error "non-zk-not-allowed"
  else if !ext.hasEntryFile && !(ext.lines.nonZk && ext.entryIndex == 0) then
    .error "internal-cp-cut"
  else
    .ok ()

/-- Whether the verifier runs in 2-stage anchor-only mode (`stages=key,request`). -/
def isAnchorOnly (ext : NonZkPolicyExt) : Bool :=
  ext.lines.nonZk && !ext.hasEntryFile

/-! ## 4. Core Policy Theorems -/

/-- Characterization of `verifyNonZkGate ext = .ok ()`: all 7 fail-closed conditions hold. -/
theorem verifyNonZkGate_ok_iff (ext : NonZkPolicyExt) :
    verifyNonZkGate ext = .ok () ↔
      ext.lines.base.listed = 0 ∧
      saltLengthAllowed ext.lines.nonZk ext.lines.base.salt = true ∧
      ext.miTapSlots ≤ maxMiSlots ∧
      ext.miSteerSlots ≤ maxMiSlots ∧
      (ext.miSteerSlots > 0 → ext.lines.nonZk = true) ∧
      (ext.lines.nonZk = true → ext.allowNonZkFlag = true) ∧
      (ext.hasEntryFile = false → ext.lines.nonZk = true ∧ ext.entryIndex = 0) := by
  unfold verifyNonZkGate
  constructor
  · intro hOk
    by_cases h1 : (ext.lines.base.listed != 0) = true
    · rw [if_pos h1] at hOk; cases hOk
    rw [if_neg h1] at hOk
    by_cases h2 : (!saltLengthAllowed ext.lines.nonZk ext.lines.base.salt) = true
    · rw [if_pos h2] at hOk; cases hOk
    rw [if_neg h2] at hOk
    by_cases h3 : ext.miTapSlots > maxMiSlots
    · rw [if_pos h3] at hOk; cases hOk
    rw [if_neg h3] at hOk
    by_cases h4 : ext.miSteerSlots > maxMiSlots
    · rw [if_pos h4] at hOk; cases hOk
    rw [if_neg h4] at hOk
    by_cases h5 : (decide (ext.miSteerSlots > 0) && !ext.lines.nonZk) = true
    · rw [if_pos h5] at hOk; cases hOk
    rw [if_neg h5] at hOk
    by_cases h6 : (ext.lines.nonZk && !ext.allowNonZkFlag) = true
    · rw [if_pos h6] at hOk; cases hOk
    rw [if_neg h6] at hOk
    by_cases h7 : (!ext.hasEntryFile && !(ext.lines.nonZk && ext.entryIndex == 0)) = true
    · rw [if_pos h7] at hOk; cases hOk
    refine ⟨?_, ?_, by omega, by omega, ?_, ?_, ?_⟩
    · simp only [bne_iff_ne, ne_eq] at h1; exact Decidable.of_not_not h1
    · cases hs : saltLengthAllowed ext.lines.nonZk ext.lines.base.salt <;> simp_all
    · intro hst; cases hnz : ext.lines.nonZk <;> simp_all
    · intro hnz; cases hf : ext.allowNonZkFlag <;> simp_all
    · intro hne; cases hnz : ext.lines.nonZk <;> simp_all
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7⟩
    have hn1 : ¬ ((ext.lines.base.listed != 0) = true) := by simp [h1]
    have hn2 : ¬ ((!saltLengthAllowed ext.lines.nonZk ext.lines.base.salt) = true) := by simp [h2]
    have hn3 : ¬ (ext.miTapSlots > maxMiSlots) := by omega
    have hn4 : ¬ (ext.miSteerSlots > maxMiSlots) := by omega
    have hn5 : ¬ ((decide (ext.miSteerSlots > 0) && !ext.lines.nonZk) = true) := by
      intro h; simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
      have := h5 h.1; rw [h.2] at this; cases this
    have hn6 : ¬ ((ext.lines.nonZk && !ext.allowNonZkFlag) = true) := by
      intro h; simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
      have := h6 h.1; rw [h.2] at this; cases this
    have hn7 : ¬ ((!ext.hasEntryFile && !(ext.lines.nonZk && ext.entryIndex == 0)) = true) := by
      intro h; simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff,
        beq_eq_false_iff_ne] at h
      have ⟨ha, hb⟩ := h7 h.1
      rcases h.2 with hc | hc
      · rw [ha] at hc; cases hc
      · exact hc hb
    rw [if_neg hn1, if_neg hn2, if_neg hn3, if_neg hn4, if_neg hn5, if_neg hn6, if_neg hn7]

/-- **Theorem 1 (`mi_steer_requires_non_zk`):**
Any verifier configuration with `miSteerSlots > 0` and `nonZk = false` is rejected
fail-closed by `verifyNonZkGate`. -/
theorem mi_steer_requires_non_zk (ext : NonZkPolicyExt)
    (hSteer : ext.miSteerSlots > 0) (hZk : ext.lines.nonZk = false) :
    verifyNonZkGate ext ≠ .ok () := by
  intro hOk
  have h := ((verifyNonZkGate_ok_iff ext).mp hOk).2.2.2.2.1 hSteer
  rw [hZk] at h; cases h

/-- **Theorem 2 (`mi_steer_admitted_implies_non_zk`):**
Conversely, if `verifyNonZkGate ext = .ok ()` and `miSteerSlots > 0`, then `nonZk = true`. -/
theorem mi_steer_admitted_implies_non_zk (ext : NonZkPolicyExt)
    (hOk : verifyNonZkGate ext = .ok ()) (hSteer : ext.miSteerSlots > 0) :
    ext.lines.nonZk = true :=
  ((verifyNonZkGate_ok_iff ext).mp hOk).2.2.2.2.1 hSteer

/-- **Theorem 2b (`mi_slots_bounded`):**
Any verifier configuration admitted by `verifyNonZkGate` satisfies `miTapSlots ≤ 256`,
`miSteerSlots ≤ 256`, and `listed = 0` (`cp_verify.cpp:1093-1160`, `parameters.h:216`). -/
theorem mi_slots_bounded (ext : NonZkPolicyExt) (hOk : verifyNonZkGate ext = .ok ()) :
    ext.miTapSlots ≤ maxMiSlots ∧ ext.miSteerSlots ≤ maxMiSlots ∧ ext.lines.base.listed = 0 := by
  have h := (verifyNonZkGate_ok_iff ext).mp hOk
  exact ⟨h.2.2.1, h.2.2.2.1, h.1⟩

/-- **Theorem 3 (`non_zk_requires_opt_in_flag`):**
A `non_zk = 1` policy is rejected unless `-allow-non-zk` (`allowNonZkFlag = true`) is set. -/
theorem non_zk_requires_opt_in_flag (ext : NonZkPolicyExt)
    (hOk : verifyNonZkGate ext = .ok ()) (hNonZk : ext.lines.nonZk = true) :
    ext.allowNonZkFlag = true :=
  ((verifyNonZkGate_ok_iff ext).mp hOk).2.2.2.2.2.1 hNonZk

/-- **Theorem 4 (`anchor_only_requires_non_zk`):**
Omitting the entry/leaf file (`hasEntryFile = false`) is admitted ONLY under `non_zk = 1`
with `entryIndex = 0`. -/
theorem anchor_only_requires_non_zk (ext : NonZkPolicyExt)
    (hOk : verifyNonZkGate ext = .ok ()) (hNoEntry : ext.hasEntryFile = false) :
    ext.lines.nonZk = true ∧ ext.entryIndex = 0 :=
  ((verifyNonZkGate_ok_iff ext).mp hOk).2.2.2.2.2.2 hNoEntry

/-- **Theorem 5 (`salt_zero_requires_non_zk`):**
Zero leaf salt (`salt = 0`) is admitted ONLY when `non_zk = true`. -/
theorem salt_zero_requires_non_zk (ext : NonZkPolicyExt)
    (hOk : verifyNonZkGate ext = .ok ()) (hSalt : ext.lines.base.salt = 0) :
    ext.lines.nonZk = true := by
  have hs := ((verifyNonZkGate_ok_iff ext).mp hOk).2.1
  rw [hSalt] at hs
  exact saltLengthAllowed_zero_implies_non_zk hs

/-- **Theorem 6 (`parseNonZkTail_sound`):**
Byte-level parser soundness for the `non_zk` tail: if `parseNonZkTail base rem = .ok (ln, rest)`,
then `saltLengthAllowed ln.nonZk ln.base.salt = true`, and whenever `ln.nonZk = false`,
both `40 ≤ ln.base.salt` and `hasMiSteerLine rest = false` hold. -/
theorem parseNonZkTail_sound (base : OnBytes.Params.Lines) (rem : List UInt8)
    {ln : NonZkLines} {rest : List UInt8}
    (h : parseNonZkTail base rem = .ok (ln, rest)) :
    ln.base = base ∧
      saltLengthAllowed ln.nonZk ln.base.salt = true ∧
      (ln.nonZk = false → 40 ≤ ln.base.salt ∧ hasMiSteerLine rest = false) := by
  unfold parseNonZkTail at h
  dsimp only at h
  split at h
  · cases h
  · rename_i nonZk rest' _
    split at h
    · cases h
    · rename_i hs
      split at h
      · cases h
      · rename_i hm
        injection h with h1
        injection h1 with hln hrest
        subst hln hrest
        have hs' : saltLengthAllowed nonZk base.salt = true := by
          cases hval : saltLengthAllowed nonZk base.salt <;> simp_all
        refine ⟨rfl, hs', fun hnz => ?_⟩
        dsimp only at hnz ⊢
        rw [hnz] at hs' hm
        simp [saltLengthAllowed, saltLengthFits, saltFloorBytes] at hs'
        have hm' : hasMiSteerLine rest' = false := by
          cases hmv : hasMiSteerLine rest' <;> simp_all
        exact ⟨hs'.1.1, hm'⟩

/-- **Theorem 7 (`readLinesNonZk_sound`):**
Full end-to-end byte-level parser soundness: every accepted policy file satisfies
`saltLengthAllowed`, and if `nonZk = false`, both `40 ≤ salt` and no `mi_steer` line
occurs in the policy tail `rest`. -/
theorem readLinesNonZk_sound {file : ByteArray} {ln : NonZkLines} {rest : ByteArray}
    (h : readLinesNonZk file = .ok (ln, rest)) :
    saltLengthAllowed ln.nonZk ln.base.salt = true ∧
      (ln.nonZk = false → 40 ≤ ln.base.salt ∧ hasMiSteerLine rest.data.toList = false) := by
  unfold readLinesNonZk linesNonZk at h
  simp only [Except.map, Bind.bind, Except.bind, StateT.bind] at h
  cases hp : linesPrefixNonZk file.toList with
  | error e => rw [hp] at h; cases h
  | ok p =>
    rcases p with ⟨base, rem⟩
    rw [hp] at h
    dsimp only at h
    cases ht : parseNonZkTail base rem with
    | error e => rw [ht] at h; cases h
    | ok q =>
      rcases q with ⟨ln', rest'⟩
      rw [ht] at h
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hts := parseNonZkTail_sound base rem ht
      simpa using ⟨hts.2.1, hts.2.2⟩

/-- **Theorem 8 (`readLinesNonZk_rejects_mi_steer_when_zk`):**
If `readLinesNonZk` accepts a policy file whose tail contains a `mi_steer` line,
then `nonZk` MUST be `true`. -/
theorem readLinesNonZk_rejects_mi_steer_when_zk {file : ByteArray}
    {ln : NonZkLines} {rest : ByteArray}
    (hOk : readLinesNonZk file = .ok (ln, rest))
    (hSteer : hasMiSteerLine rest.data.toList = true) :
    ln.nonZk = true := by
  have ⟨_, hzk⟩ := readLinesNonZk_sound hOk
  cases hnz : ln.nonZk
  · have hno := (hzk hnz).2
    rw [hSteer] at hno
    cases hno
  · rfl

/-- **Length-prefixed byte-framing injectivity of `Fmt.configBytes` (`Fmt/Rules4.lean:223`):**
For any two public-file lists `f₁ :: tail₁` and `f₂ :: tail₂` with `f₁.size, f₂.size < 2^64`,
equal serialized `Fmt.configBytes` preimages force identical head policy byte arrays `f₁ = f₂`
(even across arbitrary trailing layout/key-layout files `tail₁`, `tail₂`!). -/
theorem configBytes_head_inj {f₁ f₂ : ByteArray} {tail₁ tail₂ : List ByteArray}
    (hf₁ : f₁.size < 2 ^ 64) (hf₂ : f₂.size < 2 ^ 64)
    (hEq : Fmt.configBytes (f₁ :: tail₁) = Fmt.configBytes (f₂ :: tail₂)) :
    f₁ = f₂ := by
  have h1 := Fmt.undoes_text f₁ hf₁ (Fmt.u64n (f₁ :: tail₁).length) (Fmt.cat (tail₁.map Fmt.text))
  have h2 := Fmt.undoes_text f₂ hf₂ (Fmt.u64n (f₂ :: tail₂).length) (Fmt.cat (tail₂.map Fmt.text))
  have hc1 : Fmt.configBytes (f₁ :: tail₁) =
      Fmt.u64n (f₁ :: tail₁).length ++ Fmt.text f₁ ++ Fmt.cat (tail₁.map Fmt.text) := by
    unfold Fmt.configBytes
    rw [List.map_cons, Fmt.cat_cons, ByteArray.append_assoc]
  have hc2 : Fmt.configBytes (f₂ :: tail₂) =
      Fmt.u64n (f₂ :: tail₂).length ++ Fmt.text f₂ ++ Fmt.cat (tail₂.map Fmt.text) := by
    unfold Fmt.configBytes
    rw [List.map_cons, Fmt.cat_cons, ByteArray.append_assoc]
  rw [← hc1] at h1
  rw [← hc2] at h2
  have hs : (Fmt.u64n (f₁ :: tail₁).length).size = (Fmt.u64n (f₂ :: tail₂).length).size := by
    simp [Fmt.u64n, Fmt.size_u64]
  rw [hEq, hs] at h1
  have hOpt := h1.symm.trans h2
  simp only [Option.some.injEq, Prod.mk.injEq] at hOpt
  exact hOpt.1

/-- **Theorem 9 (`non_zk_policy_bytes_domain_separation`):**
Genuine byte-framing commitment-ID domain separation: any two policy files `f₁, f₂`
(with `< 2^64` bytes) accepted with different `nonZk` modes or different `salt` values
produce **strictly distinct length-prefixed Blake2b preimages**
`Fmt.configBytes (f₁ :: tail₁) ≠ Fmt.configBytes (f₂ :: tail₂)` into `Fmt.configDigestW`
(and hence into `PUBLISHED_ID`), across ANY trailing public files `tail₁`, `tail₂`! -/
theorem non_zk_policy_bytes_domain_separation {f₁ f₂ : ByteArray}
    {tail₁ tail₂ : List ByteArray}
    {ln₁ ln₂ : NonZkLines} {r₁ r₂ : ByteArray}
    (hf₁ : f₁.size < 2 ^ 64) (hf₂ : f₂.size < 2 ^ 64)
    (h₁ : readLinesNonZk f₁ = .ok (ln₁, r₁))
    (h₂ : readLinesNonZk f₂ = .ok (ln₂, r₂))
    (hDiff : ln₁.nonZk ≠ ln₂.nonZk ∨ ln₁.base.salt ≠ ln₂.base.salt) :
    Fmt.configBytes (f₁ :: tail₁) ≠ Fmt.configBytes (f₂ :: tail₂) := by
  intro hEq
  have hfEq : f₁ = f₂ := configBytes_head_inj hf₁ hf₂ hEq
  subst hfEq
  rw [h₁] at h₂
  cases h₂
  rcases hDiff with h | h <;> exact h rfl

end SNARKLensBridge.NonZk
