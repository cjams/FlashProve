import MIBank.Constants
import MIBank.NoWrap
import MIBank.Polynomials
import MIBank.Booleanity
import MIBank.CrossLink
import MIBank.GoldilocksField
import MIBank.JSpace
import MIBank.LinearTap

/-!
# Formal Verification of `MI_STEER` (`mi_steer <W>`, magic `FPLS`)

Proves all four core deliverables for FlashProve's `MI_STEER` verifiable closed-loop
activation steering protocol in pure Lean 4 core (zero Mathlib, zero `sorry`, zero
custom `axiom`, zero `native_decide`):

1. **Theorem W1 — Causality & Residual No-Wrap:**
   - Formalizes `isCausal (tapLayer : Nat) (tapSite : TapSiteId) (steerLayer : Nat) (writeSite : SteerWriteSite) : Bool`
     matching `mi_steer_check_causal` in `prover/mi/plan_rounds.h` 1-to-1, and proves it induces
     a strict irreflexive, asymmetric, transitive partial order on transformer execution stages
     (no causal cycle of any length is ever admitted!).
   - Proves exact integer boundedness: `|w(t)| ≤ max_abs_w`, `|u(j)| ≤ max_abs_u`,
     `max_abs_w * max_abs_u ≤ MI_STEER_MAX_DELTA = 2^28` implies `|w(t) * u(j)| ≤ 2^28`,
     and summing up to `MI_STEER_MAX_SLOTS = 256` steer specs yields
     `|Delta_total(t, j)| ≤ 256 * 2^28 = 2^36 < MI_STEER_5LIMB_BOUND << GOLDILOCKS_P / 2`,
     so exact `Int` equality ↔ Goldilocks `F_p` / `GoldilocksE` equality holds with zero wrap-around!

2. **Theorem W2 — Deterministic Gate Semantics & Benign Zero-Intervention (CAST Guarantee):**
   - Defines exact pure integer gate functions for all 5 modes (`const`, `condGt`, `condLt`,
     `condSpanMax`, `proportional` with exact symmetric round-half-away-from-zero and clamping
     to `[-max_abs_w, max_abs_w]`).
   - Proves **Magnitude Safety** (`|evalGate ...| ≤ max_abs_w`) for all 5 modes.
   - Proves **Causal Prefix Property** for `condSpanMax` (and all 5 modes): `w(t)` depends ONLY
     on `C[t']` for `t' ≤ t` (mutating any future token `t' > t` leaves `w(t)` identically unchanged!).
   - Proves **Benign Zero-Intervention Theorem (CAST Guarantee)**: if all relevant tokens satisfy
     `C[t] ≤ tau` (for `condGt` / `condSpanMax`), then `Delta(t, j) = 0` identically for all `(t, j)`
     — zero capability tax!
   - Proves **Triggered Intervention Theorem**: if `active = true` and `C[t] > tau` (with `alpha ≠ 0`),
     then `w(t) = alpha ≠ 0` (and for `condSpanMax`, triggering persists across all subsequent
     active tokens `t' ≥ t`).

3. **Theorem W3 — Dense/Sparse Algebraic Equivalence & `GoldilocksE` Schwartz–Zippel Soundness:**
   - Defines `steerSparseToDense` and proves exact algebraic equivalence of sparse rank-1
     evaluation `W_time(zt) * ∑_i ew[idx[i]] * val[i]` vs dense 2D evaluation
     `∑_{t, j} eq(zt, t) * ew[j] * Delta(t, j)` (and multi-slot superposition).
   - Proves over concrete `GoldilocksE` (`|E| = p^3`): if a cheating prover injects ANY wrong
     residual delta `Delta_prov(t*, j*) ≠ Delta_true(t*, j*)` (including skipping a triggered
     steer `Delta_prov = 0`, falsely steering a benign prompt, or perturbing 1 single coordinate
     by `±1`), the multilinear residual check `LINE("O"/"D")` catches it with cheating fraction
     `≤ (lt + lJ) / p^3` over `(zt, zj) ∈ E^(lt + lJ)`.

4. **Theorem W4 — End-to-End Closed-Loop Read-Modify-Write Composition & Aeneas-Ready Specs:**
   - Combines `MI_LINEAR_TAP` soundness (`(lt + R - 1) / p^3`) + deterministic gate evaluation
     (`W2`) + `MI_STEER` residual soundness (`(lt + lJ) / p^3`) for BOTH:
     - **Cross-group** pairs (`tapLayer / Lam ≠ steerLayer / Lam`, independent `(γ, z_tap, z_steer) ∈ E × E^lt × E^(lt + lJ)`):
       cheating fraction `≤ (2*lt + lJ + R - 1) / p^3` (`steer_closed_loop_soundness_GoldilocksE`).
     - **Same-group** pairs (`tapLayer / Lam = steerLayer / Lam`, shared `ztF` domain `(γ, zt, zj) ∈ E × E^lt × E^lJ`,
       matching `vf_layers_check.inc` e.g. Llama-3-8B `config8` L15 `residAttnIn → postFfn`):
       cheating fraction `≤ max(lt + R - 1, lt + lJ) / p^3 ≤ (2*lt + lJ + R - 1) / p^3`
       (`steer_closed_loop_shared_zt_soundness_GoldilocksE`).
   - Concrete verified parameter theorems (`by decide`) for Llama-3-8B `config8`
     (`d = 4096, lJ = 12, lt = 8, R = 130, W = 4`: `157 * 2^184 < p^3`, >184 bits of soundness!),
     70B-class (`d = 32768, lJ = 15, lt = 12, R = 1024, W = 16`: `1062 * 2^181 < p^3`), and
     full 256-slot 70B-class union bound (`d = 32768, lJ = 15, lt = 12, R = 1024, S = 256, W = 256`:
     `256 * 2^28 = 2^36 < MI_STEER_5LIMB_BOUND`, `271872 * 2^173 < p^3`, >173 bits!).
   - Clean Aeneas-ready pure functional verifier specs (`steerCheckSpec`, `steerEvalGates`,
     `steerEvalDelta`, `steerVerifySlot`) + machine-checked soundness & completeness refinement!

### Verifier Composition Assumptions (Discharged Outside `plan_rounds.h` / `steerVerifySlot`)
The theorems in this module assume the following runtime checks enforced by `cp_verify.cpp`,
`vf_layers_check.inc`, `BoundMIRequest::is_bound_in`, and `G_g`:
- **(a) Non-adaptive commitment & Fiat–Shamir binding:** `"FPLINTAP"` (tap basis + public `C_pub`
  digests) and `"FPMISTEER"` (steer spec digests + metadata) are absorbed into `requestH` prior to
  deriving `γ` (`"FPLTGAMMA"`) and `G_g` challenges (`ztF`, `zj` / `ew`).
- **(b) `G_g` sumcheck & balanced base-256 limb range soundness:** `G_g`'s residual lookup/limb
  constraints enforce `|x_steered|, |x_old|, |q| ≤ MI_STEER_5LIMB_BOUND` (hence any adversarial
  injected residual `Delta_prov = x_steered - x_old - q` satisfies
  `|Delta_prov| ≤ 3 * MI_STEER_5LIMB_BOUND = MI_STEER_RESIDUAL_DIFF_BOUND << GOLDILOCKS_P / 2`),
  and `G_g` sumcheck soundness reduces `LINE("O"/"D")` to the multilinear evaluation equality checked
  in Theorem W3.
- **(c) `ewOf("O"/"D")` segment placement (`s.pos` in `2^(c.lJ)`):** `vf_layers_check.inc` maps
  hidden coordinates `0 .. d - 1` into a contiguous `d`-element segment of the `2^(c.lJ)` equality
  table `ew` (`d ≤ 2^lJ`, zero outside `[0, d)`).
- **(d) Request span, sequence length, and `non_zk 1` policy gating:** `cp_verify.cpp` enforces
  `non_zk = 1`, `2 ≤ 2^lt ≤ MI_TAP_MAX_T`, `reqR ≤ reqE ≤ 2^lt`, `W ≤ MI_STEER_MAX_SLOTS`, and
  `dim = model_d` outside `steerVerifySlot`.
- **(e) Single tap-to-steer slot scope:** Theorems W4a/W4b prove soundness for a single closed-loop
  tap-to-steer link; composing `W ≤ 256` active steer slots at the same write site adds their deltas
  linearly (`steer_multislot_sum_eq_dense2D`, bounded by `W * 2^28 ≤ 2^36`), and standard union
  bound over up to `S` tap slots and `W` steer slots scales the error numerator linearly.
-/

namespace MIBank

/-! ### `MI_STEER` (`FPLS`) Protocol Constants & Enums -/

/-- Maximum number of `MI_STEER` slots (`mi_steer <W>`). -/
def MI_STEER_MAX_SLOTS : Nat := 256

/-- Maximum hidden dimension `dim ≤ 32768` (covers 70B-class models). -/
def MI_STEER_MAX_DIM : Nat := 32768

/-- Maximum sparse non-zeros `nnz ≤ 1024` for `SPARSE_INDICES` steer vectors. -/
def MI_STEER_MAX_SPARSE : Nat := 1024

/-- Maximum gate magnitude `max_abs_w ≤ 65536`. -/
def MI_STEER_MAX_ABS_W : Nat := 65536

/-- Maximum vector entry magnitude `max_abs_u ≤ 32767` (signed 16-bit). -/
def MI_STEER_MAX_ABS_U : Nat := 32767

/-- Per-slot residual delta ceiling `max_abs_w * max_abs_u ≤ 2^28 = 268,435,456`. -/
def MI_STEER_MAX_DELTA : Nat := 2 ^ 28

/-- Maximum shift for `PROPORTIONAL` gate rounding (`0 ≤ shift ≤ 48`). -/
def MI_STEER_MAX_SHIFT : Nat := 48

/-- Flag bit 0 (`MI_STEER_FLAG_REPLY_SPAN = 1`): apply steer over request reply span `[r, e)`. -/
def MI_STEER_FLAG_REPLY_SPAN : Nat := 1

/-- BLAKE2b domain tag `MI_STEER_HASH_SPEC = 0x5354455200000001` (`"STER" || 1`). -/
def MI_STEER_HASH_SPEC : Nat := 0x5354455200000001

/-- 4-limb balanced base-256 residual stream bound: `127 * (1 + 256 + 256^2 + 256^3) = 2,139,062,143`. -/
def MI_STEER_4LIMB_BOUND : Nat := 2139062143

/-- 5-limb balanced base-256 residual stream bound: `127 * (1 + 256 + 256^2 + 256^3 + 256^4) = 547,599,908,735`. -/
def MI_STEER_5LIMB_BOUND : Nat := 547599908735

/-- Worst-case total delta magnitude across all `MI_STEER_MAX_SLOTS = 256` slots: `256 * 2^28 = 2^36`. -/
def MI_STEER_MAX_TOTAL_DELTA : Nat := MI_STEER_MAX_SLOTS * MI_STEER_MAX_DELTA

/-- Worst-case adversarial residual difference `|x_steered - x_old - q|` when each of `x_steered`,
    `x_old`, `q` is bounded by `MI_STEER_5LIMB_BOUND`: `3 * 547,599,908,735 = 1,642,799,726,205`. -/
def MI_STEER_RESIDUAL_DIFF_BOUND : Nat := 3 * MI_STEER_5LIMB_BOUND

/-- Verified arithmetic identities for `MI_STEER` constants and 4-limb/5-limb residual stream bounds. -/
theorem steer_limb_bounds_exact :
    MI_STEER_4LIMB_BOUND = 127 * (1 + 256 + 256 ^ 2 + 256 ^ 3) ∧
    MI_STEER_5LIMB_BOUND = 127 * (1 + 256 + 256 ^ 2 + 256 ^ 3 + 256 ^ 4) ∧
    MI_STEER_MAX_DELTA = 268435456 ∧
    MI_STEER_MAX_TOTAL_DELTA = 2 ^ 36 ∧
    MI_STEER_MAX_DELTA < MI_STEER_4LIMB_BOUND ∧
    MI_STEER_MAX_TOTAL_DELTA < MI_STEER_5LIMB_BOUND ∧
    2 * MI_STEER_MAX_TOTAL_DELTA < GOLDILOCKS_P ∧
    2 * MI_STEER_4LIMB_BOUND < GOLDILOCKS_P ∧
    2 * MI_STEER_5LIMB_BOUND < GOLDILOCKS_P ∧
    2 * (2 * MI_STEER_4LIMB_BOUND + MI_STEER_MAX_TOTAL_DELTA) < GOLDILOCKS_P ∧
    2 * MI_STEER_RESIDUAL_DIFF_BOUND < GOLDILOCKS_P := by
  decide

/-- Residual write site mirroring `FPLS` `write_site_id` (`0 = post_attn / "O"`, `1 = post_ffn / "D"`). -/
inductive SteerWriteSite where
  | postAttn  -- 0: `"O"`, residual addition immediately after attention
  | postFfn   -- 1: `"D"`, residual addition immediately after FFN
  deriving DecidableEq, Repr

def SteerWriteSite.toNat : SteerWriteSite → Nat
  | .postAttn => 0
  | .postFfn  => 1

/-- Steering vector representation mirroring `FPLS` `repr_kind` (`0 = DENSE`, `1 = SPARSE_INDICES`). -/
inductive SteerReprKind where
  | dense
  | sparseIndices
  deriving DecidableEq, Repr

def SteerReprKind.toNat : SteerReprKind → Nat
  | .dense         => 0
  | .sparseIndices => 1

/-- Gate mode mirroring `FPLS` `gate_mode` (`0..4`). -/
inductive SteerGateMode where
  | const        -- 0: constant `alpha` on active tokens
  | condGt       -- 1: `alpha` iff `C[t] > threshold`
  | condLt       -- 2: `alpha` iff `C[t] < threshold`
  | condSpanMax  -- 3: causal prefix latch (`alpha` iff `∃ t' ≤ t, C[t'] > threshold`)
  | proportional -- 4: clamped symmetric rounded `(alpha * C[t]) / 2^shift`
  deriving DecidableEq, Repr

def SteerGateMode.toNat : SteerGateMode → Nat
  | .const        => 0
  | .condGt       => 1
  | .condLt       => 2
  | .condSpanMax  => 3
  | .proportional => 4

/-- Whether a gate mode reads from a source `MI_LINEAR_TAP` slot (`gate_mode ∈ {1, 2, 3, 4}`). -/
def SteerGateMode.usesTap : SteerGateMode → Bool
  | .const        => false
  | .condGt       => true
  | .condLt       => true
  | .condSpanMax  => true
  | .proportional => true

/-- Whether a gate mode uses the `threshold` field (`gate_mode ∈ {1, 2, 3}`). -/
def SteerGateMode.usesThreshold : SteerGateMode → Bool
  | .const        => false
  | .condGt       => true
  | .condLt       => true
  | .condSpanMax  => true
  | .proportional => false

/-! ### Theorem W1 — Causality Strict Partial Order & Residual No-Wrap -/

/-- Exact causality predicate mirroring `mi_steer_is_causal_stage` in `prover/mi/plan_rounds.h`:
    A tap at `(tapLayer, tapSite)` can causally drive a steer at `(steerLayer, writeSite)` iff
    `tapSite` is wired in `G_g` (`tapSite.wiredInG = true`, i.e., `site_id ∈ {0, 1, 2}`; unwired
    MLP sites `3/4` are refused unconditionally), AND:
    - `tapLayer < steerLayer`, OR
    - `tapLayer = steerLayer` and `tapSite ∈ {residAttnIn (0), attnOut (2)}`, OR
    - `tapLayer = steerLayer` and `tapSite = residMlpIn (1)` and `writeSite = postFfn (1)`. -/
def isCausal (tapLayer : Nat) (tapSite : TapSiteId) (steerLayer : Nat) (writeSite : SteerWriteSite) : Bool :=
  tapSite.wiredInG &&
  (decide (tapLayer < steerLayer) ||
   (decide (tapLayer = steerLayer) &&
     match tapSite, writeSite with
     | .residAttnIn, _        => true
     | .attnOut,     _        => true
     | .residMlpIn,  .postFfn => true
     | _,            _        => false))

/-- Unified transformer execution stage: either a read tap point or a residual write point. -/
inductive TransformerExecStage where
  | tap   (layer : Nat) (site : TapSiteId)
  | steer (layer : Nat) (site : SteerWriteSite)
  deriving DecidableEq, Repr

/-- Monotone execution-stage rank in the physical transformer forward pass (6 slots per layer):
    - `6*L + 0`: `tap(L, residAttnIn)` (`a`, pre-attention residual)
    - `6*L + 1`: `tap(L, attnOut)` (`o`, attention output before `"O"` residual add)
    - `6*L + 2`: `steer(L, postAttn)` (`"O"`, post-attention residual add)
    - `6*L + 3`: `tap(L, residMlpIn)` (`m`, post-attention / pre-FFN residual)
    - `6*L + 4`: `tap(L, mlpGateSilu / mlpUp)` (`s`/`u`, inside FFN before `"D"`; unwired in `G_g`, refused by `isCausal`)
    - `6*L + 5`: `steer(L, postFfn)` (`"D"`, post-FFN residual add). -/
def execStageRank : TransformerExecStage → Nat
  | .tap   l .residAttnIn => 6 * l + 0
  | .tap   l .attnOut     => 6 * l + 1
  | .steer l .postAttn    => 6 * l + 2
  | .tap   l .residMlpIn  => 6 * l + 3
  | .tap   l .mlpGateSilu => 6 * l + 4
  | .tap   l .mlpUp       => 6 * l + 4
  | .steer l .postFfn     => 6 * l + 5

/-- Strict causal ordering on transformer execution stages induced by `execStageRank`. -/
def stageCausalLt (s1 s2 : TransformerExecStage) : Prop :=
  execStageRank s1 < execStageRank s2

/-- **Theorem W1a (`isCausal_iff_stageCausalLt`)**:
    `isCausal` is EXACTLY characterized by `tapSite.wiredInG = true` together with the strict
    execution-stage order `stageCausalLt` (matching `mi_steer_is_causal_stage` 1-to-1)! -/
theorem isCausal_iff_stageCausalLt (tapLayer : Nat) (tapSite : TapSiteId)
    (steerLayer : Nat) (writeSite : SteerWriteSite) :
    isCausal tapLayer tapSite steerLayer writeSite = true ↔
      tapSite.wiredInG = true ∧ stageCausalLt (.tap tapLayer tapSite) (.steer steerLayer writeSite) := by
  unfold isCausal TapSiteId.wiredInG stageCausalLt execStageRank
  cases tapSite <;> cases writeSite <;> simp only [Bool.true_and, Bool.false_and,
    Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, Bool.false_eq_true,
    and_false, and_true, true_and, false_and, or_false] <;> omega

/-- Unwired MLP tap sites (`mlpGateSilu`, `mlpUp`) are unconditionally refused by `isCausal`,
    matching `mi_steer_is_causal_stage` (`if (tap_site_id > MI_SITE_ATTN_OUT) return false;`). -/
theorem isCausal_unwired_false (tapLayer steerLayer : Nat)
    (tapSite : TapSiteId) (writeSite : SteerWriteSite)
    (hunwired : tapSite.wiredInG = false) :
    isCausal tapLayer tapSite steerLayer writeSite = false := by
  unfold isCausal
  simp [hunwired]

/-- `stageCausalLt` is irreflexive: no execution stage strictly precedes itself. -/
theorem stageCausalLt_irrefl (s : TransformerExecStage) : ¬ stageCausalLt s s := by
  unfold stageCausalLt
  exact Nat.lt_irrefl _

/-- `stageCausalLt` is asymmetric: if `s1` causally precedes `s2`, then `s2` cannot precede `s1`. -/
theorem stageCausalLt_asymm {s1 s2 : TransformerExecStage}
    (h : stageCausalLt s1 s2) : ¬ stageCausalLt s2 s1 := by
  unfold stageCausalLt at *
  omega

/-- `stageCausalLt` is transitive: causal precedence composes cleanly across arbitrarily many layers. -/
theorem stageCausalLt_trans {s1 s2 s3 : TransformerExecStage}
    (h12 : stageCausalLt s1 s2) (h23 : stageCausalLt s2 s3) : stageCausalLt s1 s3 := by
  unfold stageCausalLt at *
  exact Nat.lt_trans h12 h23

/-- A valid causal dependency chain of length `k`: every edge `i → i+1` satisfies `stageCausalLt`. -/
def IsCausalChain (k : Nat) (chain : Fin (k + 1) → TransformerExecStage) : Prop :=
  ∀ i : Fin k, stageCausalLt (chain ⟨i.val, by omega⟩) (chain ⟨i.val + 1, by omega⟩)

/-- Every causal chain of length `k ≥ 1` strictly increases `execStageRank` from start to end. -/
theorem causalChain_rank_lt :
    ∀ (k : Nat) (chain : Fin (k + 1) → TransformerExecStage),
      1 ≤ k → IsCausalChain k chain →
      stageCausalLt (chain ⟨0, Nat.zero_lt_succ k⟩) (chain ⟨k, Nat.lt_succ_self k⟩)
  | 0, _, hk, _ => by omega
  | 1, chain, _, hchain => hchain ⟨0, by decide⟩
  | k + 2, chain, _, hchain => by
    let prefixChain : Fin (k + 2) → TransformerExecStage :=
      fun i => chain ⟨i.val, by omega⟩
    have hpre : IsCausalChain (k + 1) prefixChain := by
      intro i
      exact hchain ⟨i.val, by omega⟩
    have ih := causalChain_rank_lt (k + 1) prefixChain (by omega) hpre
    have hlast := hchain ⟨k + 1, by omega⟩
    exact stageCausalLt_trans ih hlast

/-- **Theorem W1b (`no_causal_cycle`) — Global Acyclicity**:
    No causal cycle of ANY length `k ≥ 1` can ever exist among transformer tap/steer stages
    admitted by `isCausal`! -/
theorem no_causal_cycle (k : Nat) (chain : Fin (k + 1) → TransformerExecStage)
    (hk : 1 ≤ k) (hchain : IsCausalChain k chain) :
    chain ⟨k, Nat.lt_succ_self k⟩ ≠ chain ⟨0, Nat.zero_lt_succ k⟩ := by
  intro heq
  have hlt := causalChain_rank_lt k chain hk hchain
  rw [heq] at hlt
  exact stageCausalLt_irrefl _ hlt

/-- Direct non-causality sanity check on same-layer post-write readback:
    reading `residMlpIn` (`m`) at layer `L` CANNOT drive `postAttn` (`"O"`) at the same layer `L`,
    and reading any later layer `tapLayer > steerLayer` is ALWAYS rejected! -/
theorem isCausal_same_layer_matrix (L : Nat) :
    isCausal L .residAttnIn L .postAttn = true ∧
    isCausal L .residAttnIn L .postFfn  = true ∧
    isCausal L .attnOut     L .postAttn = true ∧
    isCausal L .attnOut     L .postFfn  = true ∧
    isCausal L .residMlpIn  L .postAttn = false ∧
    isCausal L .residMlpIn  L .postFfn  = true ∧
    isCausal L .mlpGateSilu L .postAttn = false ∧
    isCausal L .mlpGateSilu L .postFfn  = false ∧
    isCausal L .mlpUp       L .postAttn = false ∧
    isCausal L .mlpUp       L .postFfn  = false := by
  unfold isCausal TapSiteId.wiredInG
  simp

theorem isCausal_later_layer_false {tapLayer steerLayer : Nat}
    (hgt : steerLayer < tapLayer) (tapSite : TapSiteId) (writeSite : SteerWriteSite) :
    isCausal tapLayer tapSite steerLayer writeSite = false := by
  unfold isCausal
  have h1 : ¬ (tapLayer < steerLayer) := by omega
  have h2 : ¬ (tapLayer = steerLayer) := by omega
  simp [h1, h2]

theorem isCausal_earlier_layer_true {tapLayer steerLayer : Nat}
    (hlt : tapLayer < steerLayer) (tapSite : TapSiteId) (writeSite : SteerWriteSite)
    (hwired : tapSite.wiredInG = true) :
    isCausal tapLayer tapSite steerLayer writeSite = true := by
  unfold isCausal
  simp [hwired, hlt]

/-! #### Theorem W1c — Single-Slot & Multi-Slot Residual Delta Boundedness & No-Wrap -/

/-- Exact integer residual delta contributed by one rank-1 steer slot: `w(t) * u(j)`. -/
def steerSlotDelta (w u : Int) : Int := w * u

/-- Exact integer total residual delta summed across `W` steer slots at `(t, j)`. -/
def steerTotalDelta (W : Nat) (w u : Nat → Nat → Int) (t j : Nat) : Int :=
  sumInt (fun k => steerSlotDelta (w k t) (u k j)) W

/-- **Theorem W1c (`steer_slot_delta_abs_le`)**:
    If `|w| ≤ max_abs_w`, `|u| ≤ max_abs_u`, and `max_abs_w * max_abs_u ≤ MI_STEER_MAX_DELTA = 2^28`,
    then `|w * u| ≤ MI_STEER_MAX_DELTA`. -/
theorem steer_slot_delta_abs_le {w u : Int} {maxAbsW maxAbsU : Nat}
    (hw : -(maxAbsW : Int) ≤ w ∧ w ≤ (maxAbsW : Int))
    (hu : -(maxAbsU : Int) ≤ u ∧ u ≤ (maxAbsU : Int))
    (hcap : maxAbsW * maxAbsU ≤ MI_STEER_MAX_DELTA) :
    -(MI_STEER_MAX_DELTA : Int) ≤ steerSlotDelta w u ∧
    steerSlotDelta w u ≤ (MI_STEER_MAX_DELTA : Int) := by
  have hmul := int_mul_abs_le hw hu
  have hcapInt : ((maxAbsW * maxAbsU : Nat) : Int) ≤ (MI_STEER_MAX_DELTA : Int) :=
    Int.ofNat_le.mpr hcap
  unfold steerSlotDelta
  omega

/-- **Theorem W1d (`steer_total_delta_abs_le`)**:
    Summing up to `W ≤ MI_STEER_MAX_SLOTS = 256` bounded steer slots yields
    `|Delta_total(t, j)| ≤ W * 2^28 ≤ 256 * 2^28 = 2^36 = MI_STEER_MAX_TOTAL_DELTA`. -/
theorem steer_total_delta_abs_le {W t j : Nat} {w u : Nat → Nat → Int}
    (hW : W ≤ MI_STEER_MAX_SLOTS)
    (hslot : ∀ k, k < W →
      -(MI_STEER_MAX_DELTA : Int) ≤ steerSlotDelta (w k t) (u k j) ∧
      steerSlotDelta (w k t) (u k j) ≤ (MI_STEER_MAX_DELTA : Int)) :
    -(MI_STEER_MAX_TOTAL_DELTA : Int) ≤ steerTotalDelta W w u t j ∧
    steerTotalDelta W w u t j ≤ (MI_STEER_MAX_TOTAL_DELTA : Int) := by
  have hWmul : W * MI_STEER_MAX_DELTA ≤ MI_STEER_MAX_TOTAL_DELTA :=
    Nat.mul_le_mul_right MI_STEER_MAX_DELTA hW
  have hWint : (W : Int) * (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_MAX_TOTAL_DELTA : Int) := by
    rw [← Int.natCast_mul]
    exact Int.ofNat_le.mpr hWmul
  constructor
  · unfold steerTotalDelta
    have h1 := sumInt_le (fun k hk => (hslot k hk).1)
    rw [sumInt_const, Int.mul_neg] at h1
    omega
  · unfold steerTotalDelta
    have h1 := sumInt_le (fun k hk => (hslot k hk).2)
    rw [sumInt_const] at h1
    omega

/-- **Theorem W1e (`steer_delta_nowrap_iff` & `steer_delta_nowrap_iff_E`)**:
    For ANY two integer residual deltas bounded by `MI_STEER_MAX_TOTAL_DELTA = 2^36`
    (or even the 5-limb stream bound `MI_STEER_5LIMB_BOUND = 547,599,908,735`),
    equality over Goldilocks `F_p` / `GoldilocksE` is EXACTLY equivalent to equality over `Int`
    (zero mod-`p` wrap-around!). -/
theorem steer_delta_nowrap_iff {d1 d2 : Int}
    (h1 : -(MI_STEER_MAX_TOTAL_DELTA : Int) ≤ d1 ∧ d1 ≤ (MI_STEER_MAX_TOTAL_DELTA : Int))
    (h2 : -(MI_STEER_MAX_TOTAL_DELTA : Int) ≤ d2 ∧ d2 ≤ (MI_STEER_MAX_TOTAL_DELTA : Int)) :
    intToGoldilocks d1 = intToGoldilocks d2 ↔ d1 = d2 :=
  jspace_nowrap_iff steer_limb_bounds_exact.2.2.2.2.2.2.1 h1 h2

theorem steer_delta_nowrap_iff_E {d1 d2 : Int}
    (h1 : -(MI_STEER_MAX_TOTAL_DELTA : Int) ≤ d1 ∧ d1 ≤ (MI_STEER_MAX_TOTAL_DELTA : Int))
    (h2 : -(MI_STEER_MAX_TOTAL_DELTA : Int) ≤ d2 ∧ d2 ≤ (MI_STEER_MAX_TOTAL_DELTA : Int)) :
    intToE d1 = intToE d2 ↔ d1 = d2 :=
  jspace_nowrap_iff_E steer_limb_bounds_exact.2.2.2.2.2.2.1 h1 h2

theorem steer_5limb_nowrap_iff_E {x1 x2 : Int}
    (h1 : -(MI_STEER_5LIMB_BOUND : Int) ≤ x1 ∧ x1 ≤ (MI_STEER_5LIMB_BOUND : Int))
    (h2 : -(MI_STEER_5LIMB_BOUND : Int) ≤ x2 ∧ x2 ≤ (MI_STEER_5LIMB_BOUND : Int)) :
    intToE x1 = intToE x2 ↔ x1 = x2 :=
  jspace_nowrap_iff_E steer_limb_bounds_exact.2.2.2.2.2.2.2.2.1 h1 h2

theorem steer_residual_diff_nowrap_iff_E {x1 x2 : Int}
    (h1 : -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ x1 ∧ x1 ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (h2 : -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ x2 ∧ x2 ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int)) :
    intToE x1 = intToE x2 ↔ x1 = x2 :=
  jspace_nowrap_iff_E steer_limb_bounds_exact.2.2.2.2.2.2.2.2.2.2 h1 h2

/-! ### Theorem W2 — Deterministic Gate Semantics & Benign Zero-Intervention (CAST Guarantee) -/

/-- Exact symmetric round-half-away-from-zero division by `2^shift`:
    - If `shift = 0`: returns `raw`.
    - If `shift ≥ 1` and `raw ≥ 0`: `((raw + 2^(shift - 1)) / 2^shift)`.
    - If `shift ≥ 1` and `raw < 0`: `-((-raw + 2^(shift - 1)) / 2^shift)`.
    Matches BOTH C++ `(raw >= 0 ? raw + half : raw - half) / (1 << shift)` (truncating division)
    AND Python's `mi_twin_ref.py` formula identically! -/
def steerSymRoundDiv (raw : Int) (shift : Nat) : Int :=
  if shift = 0 then
    raw
  else
    let half : Nat := 2 ^ (shift - 1)
    let denom : Nat := 2 ^ shift
    if 0 ≤ raw then
      (((raw.toNat + half) / denom : Nat) : Int)
    else
      -(((((-raw).toNat + half) / denom : Nat) : Int))

/-- `steerSymRoundDiv 0 shift = 0` for all `shift`. -/
theorem steerSymRoundDiv_zero (shift : Nat) : steerSymRoundDiv 0 shift = 0 := by
  unfold steerSymRoundDiv
  split
  · rfl
  · rename_i hne
    have hpos : 0 < shift := Nat.pos_of_ne_zero hne
    have hpow : 2 ^ shift = 2 ^ (shift - 1) * 2 := by
      have hs : shift = (shift - 1) + 1 := by omega
      calc
        2 ^ shift = 2 ^ ((shift - 1) + 1) := congrArg (2 ^ ·) hs
        _         = 2 ^ (shift - 1) * 2 := Nat.pow_succ 2 (shift - 1)
    have hhalf_pos : 0 < 2 ^ (shift - 1) := Nat.pow_pos (by decide)
    have hlt : 2 ^ (shift - 1) < 2 ^ shift := by omega
    have hdiv : 2 ^ (shift - 1) / 2 ^ shift = 0 := Nat.div_eq_of_lt hlt
    simp [hdiv]

/-- Exact odd symmetry of `steerSymRoundDiv`: `round(-raw) = -round(raw)` for ALL `raw : Int`
    and ALL `shift : Nat`! -/
theorem steerSymRoundDiv_neg (raw : Int) (shift : Nat) :
    steerSymRoundDiv (-raw) shift = -steerSymRoundDiv raw shift := by
  by_cases h0 : raw = 0
  · subst h0
    simp [steerSymRoundDiv_zero]
  · unfold steerSymRoundDiv
    split
    · rfl
    · by_cases hge : 0 ≤ raw
      · have hpos : 0 < raw := by omega
        have hneg_not_ge : ¬ (0 ≤ -raw) := by omega
        simp only [hge, hneg_not_ge, ↓reduceIte, Int.neg_neg]
      · have hneg_ge : 0 ≤ -raw := by omega
        simp only [hge, hneg_ge, ↓reduceIte, Int.neg_neg]

/-- Exact half-way tie behavior: for `shift ≥ 1`, `+(2^(shift - 1))` rounds to `+1` and
    `-(2^(shift - 1))` rounds to `-1` (half away from zero). -/
theorem steerSymRoundDiv_half_pos {shift : Nat} (hpos : 1 ≤ shift) :
    steerSymRoundDiv ((2 ^ (shift - 1) : Nat) : Int) shift = 1 := by
  unfold steerSymRoundDiv
  have hne : shift ≠ 0 := by omega
  have hpow : 2 ^ shift = 2 ^ (shift - 1) + 2 ^ (shift - 1) := by
    have hs : shift = (shift - 1) + 1 := by omega
    have h1 : 2 ^ shift = 2 ^ (shift - 1) * 2 := by
      calc
        2 ^ shift = 2 ^ ((shift - 1) + 1) := congrArg (2 ^ ·) hs
        _         = 2 ^ (shift - 1) * 2 := Nat.pow_succ 2 (shift - 1)
    omega
  have hdpos : 0 < 2 ^ shift := Nat.pow_pos (by decide)
  simp only [hne, ↓reduceIte, Int.natCast_nonneg, Int.toNat_natCast]
  rw [← hpow, Nat.div_self hdpos]
  rfl

theorem steerSymRoundDiv_half_neg {shift : Nat} (hpos : 1 ≤ shift) :
    steerSymRoundDiv (-((2 ^ (shift - 1) : Nat) : Int)) shift = -1 := by
  rw [steerSymRoundDiv_neg, steerSymRoundDiv_half_pos hpos]

/-- Exact parity with C++ signed truncating division `Int.tdiv`:
    `(raw >= 0 ? raw + half : raw - half).tdiv (2^shift)` equals `steerSymRoundDiv raw shift`. -/
theorem steerSymRoundDiv_eq_tdiv (raw : Int) (shift : Nat) (hpos : 1 ≤ shift) :
    steerSymRoundDiv raw shift =
      Int.tdiv
        (if 0 ≤ raw then raw + ((2 ^ (shift - 1) : Nat) : Int)
         else raw - ((2 ^ (shift - 1) : Nat) : Int))
        ((2 ^ shift : Nat) : Int) := by
  unfold steerSymRoundDiv
  have hne : shift ≠ 0 := by omega
  simp only [hne, ↓reduceIte]
  by_cases hge : 0 ≤ raw
  · simp only [hge, ↓reduceIte]
    have hadd : raw + ((2 ^ (shift - 1) : Nat) : Int) = ((raw.toNat + 2 ^ (shift - 1) : Nat) : Int) := by
      rw [Int.natCast_add, Int.toNat_of_nonneg hge]
    rw [hadd]
    rfl
  · simp only [hge, ↓reduceIte]
    have hneg : 0 ≤ -raw := by omega
    have hsub : raw - ((2 ^ (shift - 1) : Nat) : Int) = -((((-raw).toNat + 2 ^ (shift - 1) : Nat) : Int)) := by
      rw [Int.natCast_add, Int.toNat_of_nonneg hneg]
      omega
    rw [hsub, Int.neg_tdiv]
    rfl

/-- Exact integer clamping to `[-maxAbsW, maxAbsW]`. -/
def steerClamp (maxAbsW : Nat) (x : Int) : Int :=
  if x > (maxAbsW : Int) then (maxAbsW : Int)
  else if x < -(maxAbsW : Int) then -(maxAbsW : Int)
  else x

theorem steerClamp_abs_le (maxAbsW : Nat) (x : Int) :
    -(maxAbsW : Int) ≤ steerClamp maxAbsW x ∧ steerClamp maxAbsW x ≤ (maxAbsW : Int) := by
  unfold steerClamp
  split <;> (try split) <;> omega

theorem steerClamp_zero (maxAbsW : Nat) : steerClamp maxAbsW 0 = 0 := by
  unfold steerClamp
  split <;> (try split) <;> omega

/-- Causal prefix trigger latch for `COND_SPAN_MAX`:
    `true` at token `t` iff `∃ t' ≤ t, C t' > threshold`. -/
def steerPrefixTriggered (C : Nat → Int) (threshold : Int) : Nat → Bool
  | 0     => decide (C 0 > threshold)
  | t + 1 => steerPrefixTriggered C threshold t || decide (C (t + 1) > threshold)

/-- Exact logical characterization of `steerPrefixTriggered`. -/
theorem steerPrefixTriggered_iff (C : Nat → Int) (threshold : Int) :
    ∀ t : Nat, steerPrefixTriggered C threshold t = true ↔ ∃ t', t' ≤ t ∧ C t' > threshold
  | 0 => by
    simp only [steerPrefixTriggered, decide_eq_true_eq]
    constructor
    · intro h; exact ⟨0, Nat.le_refl 0, h⟩
    · intro ⟨t', hle, hgt⟩
      have ht0 : t' = 0 := by omega
      rwa [ht0] at hgt
  | t + 1 => by
    simp only [steerPrefixTriggered, Bool.or_eq_true, decide_eq_true_eq, steerPrefixTriggered_iff C threshold t]
    constructor
    · intro h
      rcases h with ⟨t', hle, hgt⟩ | hgt
      · exact ⟨t', by omega, hgt⟩
      · exact ⟨t + 1, Nat.le_refl _, hgt⟩
    · intro ⟨t', hle, hgt⟩
      by_cases heq : t' = t + 1
      · subst heq; exact Or.inr hgt
      · exact Or.inl ⟨t', by omega, hgt⟩

/-- Exact active-token predicate matching `FPLS` (`flags & 1` → reply span `[reqR, reqE)`,
    else explicit span `[tStart, tEnd)`). -/
def steerTokenActive (replySpan : Bool) (reqR reqE tStart tEnd t : Nat) : Bool :=
  if replySpan then
    decide (reqR ≤ t) && decide (t < reqE)
  else
    decide (tStart ≤ t) && decide (t < tEnd)

/-- Exact pure integer gate evaluation for ALL 5 `MI_STEER` gate modes (`const`, `condGt`,
    `condLt`, `condSpanMax`, `proportional`), matching `mi_steer_eval_gates` 1-to-1. -/
def steerEvalGate (mode : SteerGateMode) (active : Bool) (alpha : Int) (threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (t : Nat) : Int :=
  match mode with
  | .const        => if active then alpha else 0
  | .condGt       => if active && decide (C t > threshold) then alpha else 0
  | .condLt       => if active && decide (C t < threshold) then alpha else 0
  | .condSpanMax  => if active && steerPrefixTriggered C threshold t then alpha else 0
  | .proportional => if active then steerClamp maxAbsW (steerSymRoundDiv (alpha * C t) shift) else 0

/-- **Theorem W2a (`steer_gate_abs_le`) — Universal Magnitude Safety**:
    For ALL 5 gate modes, whenever `|alpha| ≤ maxAbsW`, the gate output satisfies
    `-(maxAbsW : Int) ≤ steerEvalGate ... ≤ (maxAbsW : Int)`. -/
theorem steer_gate_abs_le (mode : SteerGateMode) (active : Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (t : Nat)
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int)) :
    -(maxAbsW : Int) ≤ steerEvalGate mode active alpha threshold shift maxAbsW C t ∧
    steerEvalGate mode active alpha threshold shift maxAbsW C t ≤ (maxAbsW : Int) := by
  cases mode with
  | const | condGt | condLt | condSpanMax =>
    dsimp only [steerEvalGate]
    split
    · exact halpha
    · omega
  | proportional =>
    dsimp only [steerEvalGate]
    split
    · exact steerClamp_abs_le maxAbsW _
    · omega

/-- Inactive tokens ALWAYS produce `w(t) = 0` across ALL 5 gate modes. -/
theorem steer_gate_inactive_zero (mode : SteerGateMode) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (t : Nat) :
    steerEvalGate mode false alpha threshold shift maxAbsW C t = 0 := by
  cases mode <;> simp [steerEvalGate]

/-- **Theorem W2b (`steer_prefixTriggered_causal_prefix`)**:
    `steerPrefixTriggered` depends ONLY on prefix tokens `t' ≤ t`. -/
theorem steer_prefixTriggered_causal_prefix (C1 C2 : Nat → Int) (threshold : Int) :
    ∀ t : Nat, (∀ t', t' ≤ t → C1 t' = C2 t') →
      steerPrefixTriggered C1 threshold t = steerPrefixTriggered C2 threshold t
  | 0, h => by
    simp only [steerPrefixTriggered, h 0 (Nat.le_refl 0)]
  | t + 1, h => by
    simp only [steerPrefixTriggered,
      steer_prefixTriggered_causal_prefix C1 C2 threshold t (fun t' ht' => h t' (by omega)),
      h (t + 1) (Nat.le_refl (t + 1))]

/-- **Theorem W2b (`steer_condSpanMax_causal_prefix`) — Causal Prefix Property for `condSpanMax`**:
    If `C1` and `C2` agree on all tokens `t' ≤ t`, then `condSpanMax` produces the IDENTICAL
    gate weight `w(t)` (mutating any future token `t' > t` leaves `w(t)` identically unchanged!). -/
theorem steer_condSpanMax_causal_prefix (active : Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C1 C2 : Nat → Int) (t : Nat)
    (hprefix : ∀ t', t' ≤ t → C1 t' = C2 t') :
    steerEvalGate .condSpanMax active alpha threshold shift maxAbsW C1 t =
    steerEvalGate .condSpanMax active alpha threshold shift maxAbsW C2 t := by
  unfold steerEvalGate
  rw [steer_prefixTriggered_causal_prefix C1 C2 threshold t hprefix]

/-- **Universal Causal Prefix Property (`steer_gate_causal_prefix`)**:
    ALL 5 gate modes depend ONLY on `C[t']` for `t' ≤ t` (no future-token leakage!). -/
theorem steer_gate_causal_prefix (mode : SteerGateMode) (active : Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C1 C2 : Nat → Int) (t : Nat)
    (hprefix : ∀ t', t' ≤ t → C1 t' = C2 t') :
    steerEvalGate mode active alpha threshold shift maxAbsW C1 t =
    steerEvalGate mode active alpha threshold shift maxAbsW C2 t := by
  cases mode with
  | const => rfl
  | condGt => simp only [steerEvalGate, hprefix t (Nat.le_refl t)]
  | condLt => simp only [steerEvalGate, hprefix t (Nat.le_refl t)]
  | condSpanMax => exact steer_condSpanMax_causal_prefix active alpha threshold shift maxAbsW C1 C2 t hprefix
  | proportional => simp only [steerEvalGate, hprefix t (Nat.le_refl t)]

/-- Explicit future-token mutation invariance corollary for `condSpanMax`:
    updating `C` at any future index `tFuture > t` to any arbitrary value `v` leaves `w(t)` unchanged. -/
theorem steer_condSpanMax_future_mutation_invariant (active : Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (t tFuture : Nat) (v : Int)
    (hfut : t < tFuture) :
    steerEvalGate .condSpanMax active alpha threshold shift maxAbsW
      (fun k => if k = tFuture then v else C k) t =
    steerEvalGate .condSpanMax active alpha threshold shift maxAbsW C t := by
  apply steer_condSpanMax_causal_prefix
  intro t' ht'
  have hne : t' ≠ tFuture := by omega
  simp [hne]

/-- **Theorem W2c (`steer_benign_zero_condGt`) — Benign Zero-Intervention Theorem (CAST, `condGt`)**:
    If every active (e.g., reply) token satisfies `C[t] ≤ tau`, then `w(t) = 0` AND
    `Delta(t, j) = w(t) * u(j) = 0` identically for ALL `(t, j)` — **zero capability tax**! -/
theorem steer_benign_zero_condGt (activeFn : Nat → Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (u : Nat → Int)
    (hbenign : ∀ t, activeFn t = true → C t ≤ threshold) :
    ∀ t j,
      steerEvalGate .condGt (activeFn t) alpha threshold shift maxAbsW C t = 0 ∧
      steerSlotDelta (steerEvalGate .condGt (activeFn t) alpha threshold shift maxAbsW C t) (u j) = 0 := by
  intro t j
  have hw : steerEvalGate .condGt (activeFn t) alpha threshold shift maxAbsW C t = 0 := by
    unfold steerEvalGate
    cases hact : activeFn t
    · rfl
    · have hle := hbenign t hact
      have hnot : ¬ (C t > threshold) := by omega
      simp [hnot]
  exact ⟨hw, by unfold steerSlotDelta; rw [hw, Int.zero_mul]⟩

/-- **Theorem W2d (`steer_benign_zero_condSpanMax`) — Benign Zero-Intervention Theorem (CAST, `condSpanMax`)**:
    If all tokens `t' < T` satisfy `C[t'] ≤ tau`, then for EVERY token `t < T` and feature `j`,
    `w(t) = 0` AND `Delta(t, j) = 0` identically — **zero capability tax**! -/
theorem steer_benign_zero_condSpanMax (T : Nat) (activeFn : Nat → Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (u : Nat → Int)
    (hbenign : ∀ t', t' < T → C t' ≤ threshold) :
    ∀ t, t < T → ∀ j,
      steerEvalGate .condSpanMax (activeFn t) alpha threshold shift maxAbsW C t = 0 ∧
      steerSlotDelta (steerEvalGate .condSpanMax (activeFn t) alpha threshold shift maxAbsW C t) (u j) = 0 := by
  intro t ht j
  have hnot_trig : steerPrefixTriggered C threshold t = false := by
    cases htr : steerPrefixTriggered C threshold t
    · rfl
    · rcases (steerPrefixTriggered_iff C threshold t).mp htr with ⟨t', hle, hgt⟩
      have hben := hbenign t' (by omega)
      omega
  have hw : steerEvalGate .condSpanMax (activeFn t) alpha threshold shift maxAbsW C t = 0 := by
    unfold steerEvalGate
    simp [hnot_trig]
  exact ⟨hw, by unfold steerSlotDelta; rw [hw, Int.zero_mul]⟩

/-- **Theorem W2e (`steer_triggered_condGt` & `steer_triggered_condSpanMax`) — Triggered Intervention**:
    - For `condGt`: if `active = true` and `C[t] > tau`, then `w(t) = alpha` (and `alpha ≠ 0 → w(t) ≠ 0`).
    - For `condSpanMax`: if `active = true` and `∃ t' ≤ t, C[t'] > tau` (in particular `C[t] > tau`),
      then `w(t) = alpha` (and `alpha ≠ 0 → w(t) ≠ 0`). -/
theorem steer_triggered_condGt (alpha threshold : Int) (shift maxAbsW : Nat)
    (C : Nat → Int) (t : Nat)
    (hgt : C t > threshold) :
    steerEvalGate .condGt true alpha threshold shift maxAbsW C t = alpha ∧
    (alpha ≠ 0 → steerEvalGate .condGt true alpha threshold shift maxAbsW C t ≠ 0) := by
  have hw : steerEvalGate .condGt true alpha threshold shift maxAbsW C t = alpha := by
    unfold steerEvalGate
    simp [hgt]
  exact ⟨hw, fun hne => by rwa [hw]⟩

theorem steer_triggered_condSpanMax (alpha threshold : Int) (shift maxAbsW : Nat)
    (C : Nat → Int) (t : Nat)
    (htrig : ∃ t', t' ≤ t ∧ C t' > threshold) :
    steerEvalGate .condSpanMax true alpha threshold shift maxAbsW C t = alpha ∧
    (alpha ≠ 0 → steerEvalGate .condSpanMax true alpha threshold shift maxAbsW C t ≠ 0) := by
  have htr : steerPrefixTriggered C threshold t = true :=
    (steerPrefixTriggered_iff C threshold t).mpr htrig
  have hw : steerEvalGate .condSpanMax true alpha threshold shift maxAbsW C t = alpha := by
    unfold steerEvalGate
    simp [htr]
  exact ⟨hw, fun hne => by rwa [hw]⟩

theorem steer_triggered_condLt (alpha threshold : Int) (shift maxAbsW : Nat)
    (C : Nat → Int) (t : Nat)
    (hlt : C t < threshold) :
    steerEvalGate .condLt true alpha threshold shift maxAbsW C t = alpha ∧
    (alpha ≠ 0 → steerEvalGate .condLt true alpha threshold shift maxAbsW C t ≠ 0) := by
  have hw : steerEvalGate .condLt true alpha threshold shift maxAbsW C t = alpha := by
    unfold steerEvalGate
    simp [hlt]
  exact ⟨hw, fun hne => by rwa [hw]⟩

/-- `PROPORTIONAL` zero-input preservation: `C[t] = 0` or `alpha = 0` gives `w(t) = 0`. -/
theorem steer_proportional_zero (active : Bool) (alpha threshold : Int)
    (shift maxAbsW : Nat) (C : Nat → Int) (t : Nat)
    (hz : alpha = 0 ∨ C t = 0) :
    steerEvalGate .proportional active alpha threshold shift maxAbsW C t = 0 := by
  dsimp only [steerEvalGate]
  split
  · have hmul : alpha * C t = 0 := by
      rcases hz with rfl | hct
      · exact Int.zero_mul _
      · rw [hct, Int.mul_zero]
    rw [hmul, steerSymRoundDiv_zero, steerClamp_zero]
  · rfl

/-! ### Theorem W3 — Dense/Sparse Algebraic Equivalence & `GoldilocksE` Schwartz–Zippel Soundness -/

/-- Exact integer dense expansion of a `SPARSE_INDICES` steer vector `(idx, val)`:
    `u_dense(j) = ∑_{i < nnz, (idx i).val = j} val i`. -/
def steerSparseToDense {nnz d : Nat} (idx : Fin nnz → Fin d) (val : Fin nnz → Int) (j : Nat) : Int :=
  sumInt (fun i => if hi : i < nnz then (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0) else 0) nnz

/-- Generic field dense expansion of a `SPARSE_INDICES` steer vector `(idx, val)`. -/
def steerSparseToDenseField {F : Type} [Field F] {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → F) (j : Nat) : F :=
  sumField (fun i => if hi : i < nnz then (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0) else 0) nnz

/-- Bridge lemma: `intToE` commutes with `steerSparseToDense`. -/
theorem intToE_steerSparseToDense {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → Int) (j : Nat) :
    intToE (steerSparseToDense idx val j) =
      steerSparseToDenseField idx (fun i => intToE (val i)) j := by
  unfold steerSparseToDense steerSparseToDenseField
  rw [intToE_sumInt]
  apply sumField_congr
  intro i hi
  simp only [hi, ↓reduceDIte]
  split
  · rfl
  · exact intToE_zero

/-- Injective sparse hit: when `idx` is injective (e.g., strictly increasing),
    `steerSparseToDense idx val (idx iStar).val = val iStar`. -/
theorem steerSparseToDense_hit {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → Int)
    (hinj : ∀ i1 i2 : Fin nnz, idx i1 = idx i2 → i1 = i2)
    (iStar : Fin nnz) :
    steerSparseToDense idx val (idx iStar).val = val iStar := by
  unfold steerSparseToDense
  have hcongr :
      sumInt (fun i => if hi : i < nnz then
        (if (idx ⟨i, hi⟩).val = (idx iStar).val then val ⟨i, hi⟩ else 0) else 0) nnz =
      sumInt (fun i => if i = iStar.val then val iStar else 0) nnz := by
    apply sumInt_congr
    intro i hi
    simp only [hi, ↓reduceDIte]
    have hiff : (idx ⟨i, hi⟩).val = (idx iStar).val ↔ i = iStar.val := by
      constructor
      · intro heq
        exact congrArg Fin.val (hinj ⟨i, hi⟩ iStar (Fin.ext heq))
      · intro heq
        have hfin : (⟨i, hi⟩ : Fin nnz) = iStar := Fin.ext heq
        rw [hfin]
    by_cases h : i = iStar.val
    · have hfin : (⟨i, hi⟩ : Fin nnz) = iStar := Fin.ext h
      rw [if_pos (hiff.mpr h), if_pos h, hfin]
    · rw [if_neg (fun heq => h (hiff.mp heq)), if_neg h]
  rw [hcongr]
  exact sumInt_ite_eq nnz iStar.val iStar.isLt (fun _ => val iStar)

/-- Sparse miss: at any column `j` not in `range(idx)`, `steerSparseToDense idx val j = 0`. -/
theorem steerSparseToDense_miss {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → Int) (j : Nat)
    (hmiss : ∀ i : Fin nnz, (idx i).val ≠ j) :
    steerSparseToDense idx val j = 0 := by
  unfold steerSparseToDense
  have hcongr :
      sumInt (fun i => if hi : i < nnz then (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0) else 0) nnz =
      sumInt (fun _ => (0 : Int)) nnz := by
    apply sumInt_congr
    intro i hi
    simp only [hi, ↓reduceDIte, hmiss ⟨i, hi⟩, ↓reduceIte]
  rw [hcongr, sumInt_const]
  simp

/-- Boundedness of `steerSparseToDense`: if `idx` is injective and `|val i| ≤ maxAbsU`,
    then `|steerSparseToDense idx val j| ≤ maxAbsU` for EVERY `j : Nat`. -/
theorem steerSparseToDense_abs_le {nnz d maxAbsU : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → Int)
    (hinj : ∀ i1 i2 : Fin nnz, idx i1 = idx i2 → i1 = i2)
    (hval : ∀ i : Fin nnz, -(maxAbsU : Int) ≤ val i ∧ val i ≤ (maxAbsU : Int))
    (j : Nat) :
    -(maxAbsU : Int) ≤ steerSparseToDense idx val j ∧
    steerSparseToDense idx val j ≤ (maxAbsU : Int) := by
  by_cases hex : ∃ i : Fin nnz, (idx i).val = j
  · rcases hex with ⟨i, hi⟩
    rw [← hi, steerSparseToDense_hit idx val hinj i]
    exact hval i
  · have hmiss : ∀ i : Fin nnz, (idx i).val ≠ j := fun i heq => hex ⟨i, heq⟩
    rw [steerSparseToDense_miss idx val j hmiss]
    omega

/-! #### Rank-1 Factored Evaluation vs Full Dense 2D Evaluation -/

/-- Helper: `sumField` of a Kronecker delta picking a single index `k < n`. -/
theorem sumField_ite_eq {F : Type} [Field F] (n k : Nat) (hk : k < n) (f : Nat → F) :
    sumField (fun j => if j = k then f j else 0) n = f k := by
  induction n with
  | zero => exact absurd hk (Nat.not_lt_zero k)
  | succ m ih =>
    simp only [sumField]
    by_cases hkm : k = m
    · subst hkm
      have hzero : sumField (fun j => if j = k then f j else 0) k = 0 := by
        have hcongr : sumField (fun j => if j = k then f j else 0) k =
            sumField (fun _ => (0 : F)) k := by
          apply sumField_congr
          intro j hj
          have hne : j ≠ k := Nat.ne_of_lt hj
          simp [hne]
        rw [hcongr, sumField_zero_fn]
      rw [hzero, Field.zero_add]
      simp
    · have hklt : k < m := by omega
      have hne : m ≠ k := fun h => hkm h.symm
      rw [ih hklt]
      simp [hne, Field.add_zero]

/-- Helper: swap order of two nested `sumField` summations. -/
theorem sumField_swap {F : Type} [Field F] (n m : Nat) (f : Nat → Nat → F) :
    sumField (fun j => sumField (fun i => f j i) m) n =
      sumField (fun i => sumField (fun j => f j i) n) m := by
  induction n with
  | zero =>
    simp only [sumField]
    exact (sumField_zero_fn m).symm
  | succ k ih =>
    simp only [sumField, ih]
    rw [← sumField_add]

/-- Time-dimension multilinear evaluation `W_time(zt) = ∑_{t < 2^lt} eq(zt, t) * w(t)`. -/
def steerWTime {F : Type} [Field F] (lt : Nat) (w : Fin (2 ^ lt) → F) (zt : Fin lt → F) : F :=
  mle lt (fun x => w (boolVecToFin x)) zt

/-- Dense feature-dimension evaluation `U_feat(ew) = ∑_{j < d} ew[j] * u[j]`. -/
def steerUFeatDense {F : Type} [Field F] (d : Nat) (u : Nat → F) (ew : Nat → F) : F :=
  sumField (fun j => ew j * u j) d

/-- Sparse feature-dimension evaluation `U_feat_sparse(ew) = ∑_{i < nnz} ew[idx[i]] * val[i]`. -/
def steerUFeatSparse {F : Type} [Field F] {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → F) (ew : Nat → F) : F :=
  sumField (fun i => if hi : i < nnz then ew (idx ⟨i, hi⟩).val * val ⟨i, hi⟩ else 0) nnz

/-- Full 2D residual delta evaluation `∑_{j < d} ew[j] * (∑_{t < 2^lt} eq(zt, t) * Delta(t, j))`. -/
def steerDenseEval2D {F : Type} [Field F] (lt d : Nat)
    (Delta : Fin (2 ^ lt) → Nat → F) (zt : Fin lt → F) (ew : Nat → F) : F :=
  sumField (fun j => ew j * mle lt (fun x => Delta (boolVecToFin x) j) zt) d

/-- **Exact Sparse-to-Dense Feature Equivalence (`steer_ufeat_sparse_eq_dense`)**:
    Over ANY `Field F` and ANY feature weights `ew`, sparse evaluation `∑_i ew[idx[i]] * val[i]`
    equals dense evaluation `∑_j ew[j] * steerSparseToDenseField(idx, val)[j]`! -/
theorem steer_ufeat_sparse_eq_dense {F : Type} [Field F] {nnz d : Nat}
    (idx : Fin nnz → Fin d) (val : Fin nnz → F) (ew : Nat → F) :
    steerUFeatSparse idx val ew = steerUFeatDense d (steerSparseToDenseField idx val) ew := by
  unfold steerUFeatSparse steerUFeatDense steerSparseToDenseField
  have hdist :
      sumField (fun j => ew j * sumField (fun i =>
        if hi : i < nnz then (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0) else 0) nnz) d =
      sumField (fun j => sumField (fun i =>
        ew j * (if hi : i < nnz then (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0) else 0)) nnz) d := by
    apply sumField_congr
    intro j _
    exact (sumField_mul_left (ew j) _ nnz).symm
  rw [hdist, sumField_swap]
  apply sumField_congr
  intro i hi
  simp only [hi, ↓reduceDIte]
  have hinner :
      sumField (fun j => ew j * (if (idx ⟨i, hi⟩).val = j then val ⟨i, hi⟩ else 0)) d =
      sumField (fun j => if j = (idx ⟨i, hi⟩).val then ew j * val ⟨i, hi⟩ else 0) d := by
    apply sumField_congr
    intro j _
    by_cases h : j = (idx ⟨i, hi⟩).val
    · rw [if_pos h.symm, if_pos h]
    · have h' : (idx ⟨i, hi⟩).val ≠ j := fun heq => h heq.symm
      rw [if_neg h', if_neg h, Field.mul_zero]
  rw [hinner]
  exact (sumField_ite_eq d (idx ⟨i, hi⟩).val (idx ⟨i, hi⟩).isLt (fun j => ew j * val ⟨i, hi⟩)).symm

/-- **Theorem W3a (`steer_rank1_dense_eq_dense2D`) — Factored Rank-1 Dense Equivalence**:
    `W_time(zt) * U_feat_dense(ew) = ∑_{t, j} eq(zt, t) * ew[j] * (w(t) * u(j))`! -/
theorem steer_rank1_dense_eq_dense2D {F : Type} [Field F] (lt d : Nat)
    (w : Fin (2 ^ lt) → F) (u : Nat → F) (zt : Fin lt → F) (ew : Nat → F) :
    steerWTime lt w zt * steerUFeatDense d u ew =
      steerDenseEval2D lt d (fun t j => w t * u j) zt ew := by
  unfold steerWTime steerUFeatDense steerDenseEval2D
  rw [Field.mul_comm, ← sumField_mul_right]
  apply sumField_congr
  intro j _
  have hmle :
      mle lt (fun x => w (boolVecToFin x) * u j) zt =
      u j * mle lt (fun x => w (boolVecToFin x)) zt := by
    have hcomm : (fun x : Fin lt → Bool => w (boolVecToFin x) * u j) =
        (fun x : Fin lt → Bool => u j * w (boolVecToFin x)) := by
      funext x; exact Field.mul_comm _ _
    rw [hcomm, mle_const_mul]
  rw [hmle, Field.mul_assoc]

/-- **Theorem W3b (`steer_rank1_sparse_eq_dense2D`) — Factored Rank-1 Sparse Equivalence**:
    `W_time(zt) * ∑_i ew[idx[i]] * val[i] = ∑_{t, j} eq(zt, t) * ew[j] * (w(t) * u_sparse_to_dense(j))`! -/
theorem steer_rank1_sparse_eq_dense2D {F : Type} [Field F] (lt : Nat) {nnz d : Nat}
    (w : Fin (2 ^ lt) → F) (idx : Fin nnz → Fin d) (val : Fin nnz → F)
    (zt : Fin lt → F) (ew : Nat → F) :
    steerWTime lt w zt * steerUFeatSparse idx val ew =
      steerDenseEval2D lt d (fun t j => w t * steerSparseToDenseField idx val j) zt ew := by
  rw [steer_ufeat_sparse_eq_dense, steer_rank1_dense_eq_dense2D]

/-- **Multi-Slot Superposition Identity (`steer_multislot_sum_eq_dense2D`)**:
    Summing `W` rank-1 steer evaluations `∑_{k < W} W_time_k(zt) * U_feat_k(ew)` equals the
    2D evaluation of the combined residual delta `Delta_total(t, j) = ∑_{k < W} w_k(t) * u_k(j)`! -/
theorem steer_multislot_sum_eq_dense2D {F : Type} [Field F] (W lt d : Nat)
    (w : Nat → Fin (2 ^ lt) → F) (u : Nat → Nat → F) (zt : Fin lt → F) (ew : Nat → F) :
    sumField (fun k => steerWTime lt (w k) zt * steerUFeatDense d (u k) ew) W =
      steerDenseEval2D lt d (fun t j => sumField (fun k => w k t * u k j) W) zt ew := by
  induction W with
  | zero =>
    simp only [sumField]
    unfold steerDenseEval2D
    have hzero : sumField (fun j => ew j * mle lt (fun _ => (0 : F)) zt) d =
        sumField (fun _ => (0 : F)) d := by
      apply sumField_congr
      intro j _
      rw [mle_zero_fn, Field.mul_zero]
    rw [hzero, sumField_zero_fn]
  | succ k ih =>
    simp only [sumField]
    rw [ih, steer_rank1_dense_eq_dense2D]
    unfold steerDenseEval2D
    rw [← sumField_add]
    apply sumField_congr
    intro j _
    rw [← Field.left_distrib, ← mle_add]

/-- Integer-input `GoldilocksE` wrappers for dense, sparse, and 2D steer evaluations. -/
def steerRank1DenseInt (lt d : Nat) (w : Nat → Int) (u : Nat → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) : GoldilocksE :=
  steerWTime lt (fun t => intToE (w t.val)) zt * steerUFeatDense d (fun j => intToE (u j)) ew

def steerRank1SparseInt (lt : Nat) {nnz d : Nat}
    (w : Nat → Int) (idx : Fin nnz → Fin d) (val : Fin nnz → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) : GoldilocksE :=
  steerWTime lt (fun t => intToE (w t.val)) zt *
    steerUFeatSparse idx (fun i => intToE (val i)) ew

def steerDenseEval2DInt (lt d : Nat) (Delta : Nat → Nat → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) : GoldilocksE :=
  steerDenseEval2D lt d (fun t j => intToE (Delta t.val j)) zt ew

theorem steer_rank1_dense_int_eq_dense2D_int (lt d : Nat) (w u : Nat → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerRank1DenseInt lt d w u zt ew =
      steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w t) (u j)) zt ew := by
  unfold steerRank1DenseInt steerDenseEval2DInt
  rw [steer_rank1_dense_eq_dense2D]
  unfold steerDenseEval2D
  apply sumField_congr
  intro j _
  congr 1
  congr 1
  funext x
  exact (intToE_mul _ _).symm

theorem steer_rank1_sparse_int_eq_dense2D_int (lt : Nat) {nnz d : Nat}
    (w : Nat → Int) (idx : Fin nnz → Fin d) (val : Fin nnz → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerRank1SparseInt lt w idx val zt ew =
      steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w t) (steerSparseToDense idx val j)) zt ew := by
  unfold steerRank1SparseInt steerDenseEval2DInt
  rw [steer_rank1_sparse_eq_dense2D]
  unfold steerDenseEval2D
  apply sumField_congr
  intro j _
  congr 1
  congr 1
  funext x
  dsimp only [steerSlotDelta]
  rw [← intToE_steerSparseToDense, ← intToE_mul]

/-! #### Zero-Cast 2D Multilinear Fubini Theorem (`lt + lJ` variables) & `GoldilocksE` Soundness -/

/-- Prepend a vector `u : Fin a → α` onto `v : Fin b → α` producing `Fin (b + a) → α`
    with zero dependent-type casts (`b + 0 = b`, `b + (k + 1) = (b + k) + 1` definitionally!). -/
def vecPrepend {α : Type} : {a b : Nat} → (Fin a → α) → (Fin b → α) → (Fin (b + a) → α)
  | 0, _, _, v => v
  | _ + 1, _, u, v => vecCons (u ⟨0, Nat.zero_lt_succ _⟩) (vecPrepend (vecTail u) v)

/-- Extract the leading `a` entries of `w : Fin (b + a) → α`. -/
def vecSplitLeft {α : Type} : {a b : Nat} → (Fin (b + a) → α) → (Fin a → α)
  | 0, _, _ => Fin.elim0
  | _ + 1, _, w => vecCons (w ⟨0, Nat.zero_lt_succ _⟩) (vecSplitLeft (vecTail w))

/-- Extract the trailing `b` entries of `w : Fin (b + a) → α`. -/
def vecSplitRight {α : Type} : {a b : Nat} → (Fin (b + a) → α) → (Fin b → α)
  | 0, _, w => w
  | _ + 1, _, w => vecSplitRight (vecTail w)

theorem vecSplitLeft_vecPrepend {α : Type} :
    ∀ {a b : Nat} (u : Fin a → α) (v : Fin b → α),
      vecSplitLeft (vecPrepend u v) = u
  | 0, _, u, _ => by funext i; exact Fin.elim0 i
  | _ + 1, _, u, v => by
    simp only [vecPrepend, vecSplitLeft, vecCons_zero, vecTail_vecCons,
               vecSplitLeft_vecPrepend (vecTail u) v, vecCons_eta]

theorem vecSplitRight_vecPrepend {α : Type} :
    ∀ {a b : Nat} (u : Fin a → α) (v : Fin b → α),
      vecSplitRight (vecPrepend u v) = v
  | 0, _, _, _ => rfl
  | _ + 1, _, u, v => by
    simp only [vecPrepend, vecSplitRight, vecTail_vecCons,
               vecSplitRight_vecPrepend (vecTail u) v]

theorem vecPrepend_eta {α : Type} :
    ∀ {a b : Nat} (w : Fin (b + a) → α),
      vecPrepend (vecSplitLeft w) (vecSplitRight w) = w
  | 0, _, _ => rfl
  | _ + 1, _, w => by
    simp only [vecSplitLeft, vecSplitRight, vecPrepend, vecCons_zero, vecTail_vecCons,
               vecPrepend_eta (vecTail w), vecCons_eta]

/-- **Multilinear Fubini Theorem (`mle_vecPrepend`)**:
    Evaluating a `(b + a)`-variable multilinear extension at `vecPrepend u v` equals the nested
    evaluation of the `a`-variable MLE at `u` over the `b`-variable MLE at `v`! -/
theorem mle_vecPrepend {F : Type} [Field F] :
    ∀ (a b : Nat) (f : (Fin a → Bool) → (Fin b → Bool) → F)
      (u : Fin a → F) (v : Fin b → F),
      mle (b + a) (fun x => f (vecSplitLeft x) (vecSplitRight x)) (vecPrepend u v) =
        mle a (fun y => mle b (fun x => f y x) v) u
  | 0, b, f, u, v => by
    simp only [vecPrepend, vecSplitLeft, vecSplitRight, mle_zero]
    rfl
  | k + 1, b, f, u, v => by
    have hstep := mle_succ (b + k)
      (fun x : Fin (b + (k + 1)) → Bool => f (vecSplitLeft (a := k + 1) (b := b) x) (vecSplitRight (a := k + 1) (b := b) x))
      (vecPrepend (a := k + 1) (b := b) u v)
    refine Eq.trans hstep ?_
    rw [mle_succ k]
    simp only [vecPrepend, vecCons_zero, vecTail_vecCons]
    have h0 :
        mle (b + k) (fun y : Fin (b + k) → Bool =>
          f (vecSplitLeft (a := k + 1) (b := b) (vecCons false y))
            (vecSplitRight (a := k + 1) (b := b) (vecCons false y)))
          (vecPrepend (vecTail u) v) =
        mle k (fun y => mle b (fun x => f (vecCons false y) x) v) (vecTail u) := by
      have hfn :
          (fun y : Fin (b + k) → Bool =>
            f (vecSplitLeft (a := k + 1) (b := b) (vecCons false y))
              (vecSplitRight (a := k + 1) (b := b) (vecCons false y))) =
          (fun y : Fin (b + k) → Bool =>
            f (vecCons false (vecSplitLeft (a := k) (b := b) y))
              (vecSplitRight (a := k) (b := b) y)) := by
        funext y
        simp only [vecSplitLeft, vecSplitRight, vecCons_zero, vecTail_vecCons]
      rw [hfn]
      exact mle_vecPrepend k b (fun y x => f (vecCons false y) x) (vecTail u) v
    have h1 :
        mle (b + k) (fun y : Fin (b + k) → Bool =>
          f (vecSplitLeft (a := k + 1) (b := b) (vecCons true y))
            (vecSplitRight (a := k + 1) (b := b) (vecCons true y)))
          (vecPrepend (vecTail u) v) =
        mle k (fun y => mle b (fun x => f (vecCons true y) x) v) (vecTail u) := by
      have hfn :
          (fun y : Fin (b + k) → Bool =>
            f (vecSplitLeft (a := k + 1) (b := b) (vecCons true y))
              (vecSplitRight (a := k + 1) (b := b) (vecCons true y))) =
          (fun y : Fin (b + k) → Bool =>
            f (vecCons true (vecSplitLeft (a := k) (b := b) y))
              (vecSplitRight (a := k) (b := b) y)) := by
        funext y
        simp only [vecSplitLeft, vecSplitRight, vecCons_zero, vecTail_vecCons]
      rw [hfn]
      exact mle_vecPrepend k b (fun y x => f (vecCons true y) x) (vecTail u) v
    rw [h0, h1]

/-- Helper: splitting `sumField` at `m + n`. -/
theorem sumField_split {F : Type} [Field F] (f : Nat → F) (m n : Nat) :
    sumField f (m + n) = sumField f m + sumField (fun i => f (m + i)) n := by
  induction n with
  | zero => simp only [Nat.add_zero, sumField, Field.add_zero]
  | succ k ih =>
    rw [Nat.add_succ]
    simp only [sumField, ih, Field.add_assoc]

private theorem finToBoolVec_lo {n j : Nat} (hj : j < 2 ^ n) (hj2 : j < 2 ^ (n + 1)) :
    finToBoolVec (n := n + 1) ⟨j, hj2⟩ = vecCons false (finToBoolVec ⟨j, hj⟩) := by
  have hnot : ¬ (2 ^ n ≤ j) := by omega
  simp only [finToBoolVec, hnot, decide_false, ↓reduceIte]

private theorem finToBoolVec_hi {n i : Nat} (hi : i < 2 ^ n) (hi2 : 2 ^ n + i < 2 ^ (n + 1)) :
    finToBoolVec (n := n + 1) ⟨2 ^ n + i, hi2⟩ = vecCons true (finToBoolVec ⟨i, hi⟩) := by
  have hge : 2 ^ n ≤ 2 ^ n + i := by omega
  simp only [finToBoolVec, hge, decide_true, ↓reduceIte, Nat.add_sub_cancel_left]

/-- Exact MSB-first equality table summation matches `mle`:
    `∑_{j < 2^n} eqVec z (finToBoolVec j) * g (finToBoolVec j) = mle n g z`! -/
theorem sumField_eqVec_eq_mle {F : Type} [Field F] :
    ∀ (n : Nat) (g : (Fin n → Bool) → F) (z : Fin n → F),
      sumField (fun j => if hj : j < 2 ^ n then eqVec z (finToBoolVec ⟨j, hj⟩) * g (finToBoolVec ⟨j, hj⟩) else 0) (2 ^ n) =
        mle n g z
  | 0, g, z => by
    let term : Nat → F := fun j => if hj : j < 2 ^ 0 then eqVec z (finToBoolVec ⟨j, hj⟩) * g (finToBoolVec ⟨j, hj⟩) else 0
    have h0 : 0 < 2 ^ 0 := by decide
    change sumField term 1 = mle 0 g z
    simp only [sumField, term, h0, ↓reduceDIte, finToBoolVec, eqVec,
               Field.zero_add, Field.one_mul, mle_zero]
  | n + 1, g, z => by
    have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
    let term : Nat → F := fun j =>
      if hj : j < 2 ^ (n + 1) then eqVec z (finToBoolVec ⟨j, hj⟩) * g (finToBoolVec ⟨j, hj⟩) else 0
    have hsplit : sumField term (2 ^ (n + 1)) =
        sumField term (2 ^ n) + sumField (fun i => term (2 ^ n + i)) (2 ^ n) := by
      calc
        sumField term (2 ^ (n + 1)) = sumField term (2 ^ n + 2 ^ n) := congrArg (sumField term) hpow
        _                           = sumField term (2 ^ n) + sumField (fun i => term (2 ^ n + i)) (2 ^ n) :=
          sumField_split term (2 ^ n) (2 ^ n)
    change sumField term (2 ^ (n + 1)) = mle (n + 1) g z
    rw [hsplit, mle_succ]
    have hlo :
        sumField term (2 ^ n) =
        (1 - z ⟨0, Nat.zero_lt_succ n⟩) * mle n (fun y => g (vecCons false y)) (vecTail z) := by
      rw [← sumField_eqVec_eq_mle n (fun y => g (vecCons false y)) (vecTail z), ← sumField_mul_left]
      apply sumField_congr
      intro j hj
      have hj2 : j < 2 ^ (n + 1) := by omega
      dsimp only [term]
      simp only [hj, hj2, ↓reduceDIte]
      rw [finToBoolVec_lo hj hj2]
      simp only [eqVec, vecCons_zero, vecTail_vecCons, eqBit, Bool.false_eq_true, ↓reduceIte]
      exact Field.mul_assoc _ _ _
    have hhi :
        sumField (fun i => term (2 ^ n + i)) (2 ^ n) =
        z ⟨0, Nat.zero_lt_succ n⟩ * mle n (fun y => g (vecCons true y)) (vecTail z) := by
      rw [← sumField_eqVec_eq_mle n (fun y => g (vecCons true y)) (vecTail z), ← sumField_mul_left]
      apply sumField_congr
      intro i hi
      have hi2 : 2 ^ n + i < 2 ^ (n + 1) := by omega
      dsimp only [term]
      simp only [hi, hi2, ↓reduceDIte]
      rw [finToBoolVec_hi hi hi2]
      simp only [eqVec, vecCons_zero, vecTail_vecCons, eqBit, ↓reduceIte]
      exact Field.mul_assoc _ _ _
    rw [hlo, hhi]

/-- Feature-dimension Lagrange equality table `ew[j] = eqVec zj (finToBoolVec j)` for `j < 2^lJ`,
    matching FlashProve's `ew` array in `G_g` (`LINE("O"/"D")`). -/
def steerEw {F : Type} [Field F] (lJ : Nat) (zj : Fin lJ → F) (j : Nat) : F :=
  if hj : j < 2 ^ lJ then eqVec zj (finToBoolVec ⟨j, hj⟩) else 0

/-- Zero-padded 2D delta table on the boolean hypercube `{0,1}^(lt + lJ)`:
    returns `Delta(t, j)` when `j < d` and `0` for padded indices `d ≤ j < 2^lJ`. -/
def steerPadDelta2D {F : Type} [Field F] (lt lJ d : Nat)
    (Delta : Fin (2 ^ lt) → Nat → F) (x : Fin (lt + lJ) → Bool) : F :=
  let j := (boolVecToFin (vecSplitLeft (a := lJ) (b := lt) x)).val
  let t := boolVecToFin (vecSplitRight (a := lJ) (b := lt) x)
  if j < d then Delta t j else 0

/-- **2D Multilinear Extension Equivalence (`steerDenseEval2D_eq_mle2D`)**:
    For ANY `d ≤ 2^lJ` and ANY challenge `z : Fin (lt + lJ) → F` (with `zj = vecSplitLeft z`,
    `zt = vecSplitRight z`), the residual check evaluation `steerDenseEval2D lt d Delta zt (steerEw lJ zj)`
    equals the `(lt + lJ)`-variable multilinear extension `mle (lt + lJ) (steerPadDelta2D lt lJ d Delta) z`! -/
theorem steerDenseEval2D_eq_mle2D {F : Type} [Field F] (lt lJ d : Nat) (hd : d ≤ 2 ^ lJ)
    (Delta : Fin (2 ^ lt) → Nat → F) (z : Fin (lt + lJ) → F) :
    steerDenseEval2D lt d Delta (vecSplitRight (a := lJ) (b := lt) z)
      (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
    mle (lt + lJ) (steerPadDelta2D lt lJ d Delta) z := by
  let zj : Fin lJ → F := vecSplitLeft (a := lJ) (b := lt) z
  let zt : Fin lt → F := vecSplitRight (a := lJ) (b := lt) z
  have hsplit_pow : 2 ^ lJ = d + (2 ^ lJ - d) := by omega
  have hrhs : mle (lt + lJ) (steerPadDelta2D lt lJ d Delta) z =
      mle lJ (fun xj => mle lt (fun xt =>
        if (boolVecToFin xj).val < d then Delta (boolVecToFin xt) (boolVecToFin xj).val else 0) zt) zj := by
    have heta := vecPrepend_eta (a := lJ) (b := lt) z
    calc
      mle (lt + lJ) (steerPadDelta2D lt lJ d Delta) z
          = mle (lt + lJ) (steerPadDelta2D lt lJ d Delta) (vecPrepend zj zt) := by rw [heta]
      _   = mle lJ (fun xj => mle lt (fun xt =>
              if (boolVecToFin xj).val < d then Delta (boolVecToFin xt) (boolVecToFin xj).val else 0) zt) zj :=
            mle_vecPrepend lJ lt (fun xj xt =>
              if (boolVecToFin xj).val < d then Delta (boolVecToFin xt) (boolVecToFin xj).val else 0) zj zt
  let term : Nat → F := fun j =>
    if hj : j < 2 ^ lJ then
      eqVec zj (finToBoolVec ⟨j, hj⟩) *
        mle lt (fun xt =>
          if (boolVecToFin (finToBoolVec ⟨j, hj⟩)).val < d then
            Delta (boolVecToFin xt) (boolVecToFin (finToBoolVec ⟨j, hj⟩)).val
          else 0) zt
    else 0
  have hsum_split : sumField term (2 ^ lJ) =
      sumField term d + sumField (fun i => term (d + i)) (2 ^ lJ - d) := by
    calc
      sumField term (2 ^ lJ) = sumField term (d + (2 ^ lJ - d)) := congrArg (sumField term) hsplit_pow
      _                      = sumField term d + sumField (fun i => term (d + i)) (2 ^ lJ - d) :=
        sumField_split term d (2 ^ lJ - d)
  have htail_zero : sumField (fun i => term (d + i)) (2 ^ lJ - d) = 0 := by
    have hcongr : sumField (fun i => term (d + i)) (2 ^ lJ - d) =
        sumField (fun _ => (0 : F)) (2 ^ lJ - d) := by
      apply sumField_congr
      intro i hi
      have hlt : d + i < 2 ^ lJ := by omega
      dsimp only [term]
      simp only [hlt, ↓reduceDIte, boolVecToFin_finToBoolVec]
      have hnot : ¬ (d + i < d) := by omega
      simp only [hnot, ↓reduceIte, mle_zero_fn, Field.mul_zero]
    rw [hcongr, sumField_zero_fn]
  rw [hrhs, ← sumField_eqVec_eq_mle lJ _ zj]
  change steerDenseEval2D lt d Delta zt (steerEw lJ zj) = sumField term (2 ^ lJ)
  rw [hsum_split, htail_zero, Field.add_zero]
  unfold steerDenseEval2D steerEw
  apply sumField_congr
  intro j hj
  have hjl : j < 2 ^ lJ := by omega
  dsimp only [term]
  simp only [hjl, ↓reduceDIte, boolVecToFin_finToBoolVec, hj, ↓reduceIte]

/-- **Residual Check `LINE("O"/"D")` Algebraic Equivalence (`steer_residual_check_iff`)**:
    In FlashProve's `G_g` residual equation (`x_steered = x_old + q + Delta_prov`),
    checking `Sxs_steered - Sxs_old - Delta_true_eval = Sxs_q` is algebraically IDENTICAL
    to checking `Delta_prov_eval = Delta_true_eval`! -/
theorem steer_residual_check_iff {F : Type} [Field F] (lt d : Nat)
    (x_old q Delta_prov Delta_true : Fin (2 ^ lt) → Nat → F)
    (zt : Fin lt → F) (ew : Nat → F) :
    let x_steered : Fin (2 ^ lt) → Nat → F := fun t j => x_old t j + q t j + Delta_prov t j
    steerDenseEval2D lt d x_steered zt ew - steerDenseEval2D lt d x_old zt ew -
      steerDenseEval2D lt d Delta_true zt ew = steerDenseEval2D lt d q zt ew ↔
    steerDenseEval2D lt d Delta_prov zt ew = steerDenseEval2D lt d Delta_true zt ew := by
  dsimp only
  have hadd :
      steerDenseEval2D lt d (fun t j => x_old t j + q t j + Delta_prov t j) zt ew =
      (steerDenseEval2D lt d x_old zt ew + steerDenseEval2D lt d q zt ew) +
        steerDenseEval2D lt d Delta_prov zt ew := by
    unfold steerDenseEval2D
    rw [← sumField_add, ← sumField_add]
    apply sumField_congr
    intro j _
    rw [← Field.left_distrib, ← Field.left_distrib, ← mle_add, ← mle_add]
  rw [hadd]
  let S_old := steerDenseEval2D lt d x_old zt ew
  let S_q := steerDenseEval2D lt d q zt ew
  let S_dp := steerDenseEval2D lt d Delta_prov zt ew
  let S_dt := steerDenseEval2D lt d Delta_true zt ew
  have hcancel : ((S_old + S_q) + S_dp) - S_old = S_q + S_dp := by
    rw [Field.add_comm S_old S_q, Field.add_assoc S_q S_old S_dp,
        Field.add_comm S_old S_dp, ← Field.add_assoc S_q S_dp S_old,
        Field.add_sub_cancel]
  change (((S_old + S_q) + S_dp) - S_old) - S_dt = S_q ↔ S_dp = S_dt
  rw [hcancel]
  constructor
  · intro h
    have h1 : (S_q + S_dp) - S_dt + S_dt = S_q + S_dt := congrArg (· + S_dt) h
    rw [Field.sub_add_cancel] at h1
    exact Field.add_left_cancel h1
  · intro h
    rw [h, Field.add_sub_cancel]

/-- Helper: congruence of `countTuplePred` under logical equivalence. -/
theorem countTuplePred_congr_iff {E : Type} [FiniteField E] (n : Nat)
    (p q : (Fin n → E) → Prop)
    [dp : DecidablePred p] [dq : DecidablePred q]
    (h : ∀ z, p z ↔ q z) :
    @countTuplePred E _ n p dp = @countTuplePred E _ n q dq := by
  unfold countTuplePred
  congr 1
  apply List.filter_congr
  intro z _
  cases dp z with
  | isTrue hp =>
    cases dq z with
    | isTrue _ => rfl
    | isFalse hnq => exact absurd ((h z).mp hp) hnq
  | isFalse hnp =>
    cases dq z with
    | isTrue hq => exact absurd ((h z).mpr hq) hnp
    | isFalse _ => rfl

/-- **Theorem W3c (`steer_residual_soundness_field`) — Field-Generic 2D Residual Soundness**:
    Over ANY `FiniteField E`, if `d ≤ 2^lJ` and `Delta_prov(t*, j*) ≠ Delta_true(t*, j*)` at
    ANY coordinate `(t*, j*)`, then the multilinear residual check over `z ∈ E^(lt + lJ)`
    passes on AT MOST `(lt + lJ) * |E|^(lt + lJ - 1)` challenge points out of `|E|^(lt + lJ)`
    (exact cheating fraction `≤ (lt + lJ) / |E|`)! -/
theorem steer_residual_soundness_field {E : Type} [FiniteField E]
    (lt lJ d : Nat) (hd : d ≤ 2 ^ lJ)
    (Delta_prov Delta_true : Fin (2 ^ lt) → Nat → E)
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
      Delta_prov tStar jStar.val ≠ Delta_true tStar jStar.val) :
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → E =>
      steerDenseEval2D lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
      steerDenseEval2D lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
      (lt + lJ) * (fieldCard E) ^ (lt + lJ - 1) := by
  rcases hforge with ⟨tStar, jStar, hne⟩
  let diffFn : (Fin (lt + lJ) → Bool) → E :=
    fun x => steerPadDelta2D lt lJ d Delta_prov x - steerPadDelta2D lt lJ d Delta_true x
  have hnz : ∃ x : Fin (lt + lJ) → Bool, diffFn x ≠ 0 := by
    let xj : Fin lJ → Bool := finToBoolVec ⟨jStar.val, Nat.lt_of_lt_of_le jStar.isLt hd⟩
    let xt : Fin lt → Bool := finToBoolVec tStar
    refine ⟨vecPrepend xj xt, ?_⟩
    dsimp only [diffFn]
    unfold steerPadDelta2D
    rw [vecSplitLeft_vecPrepend, vecSplitRight_vecPrepend,
        boolVecToFin_finToBoolVec, boolVecToFin_finToBoolVec]
    simp only [jStar.isLt, ↓reduceIte]
    intro h0
    exact hne (Field.sub_eq_zero.mp h0)
  have hsz := multilinear_schwartz_zippel (lt + lJ) diffFn hnz
  have hcongr : ∀ z : Fin (lt + lJ) → E,
      (steerDenseEval2D lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
       steerDenseEval2D lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ↔
      (mle (lt + lJ) diffFn z = 0) := by
    intro z
    rw [steerDenseEval2D_eq_mle2D lt lJ d hd Delta_prov z,
        steerDenseEval2D_eq_mle2D lt lJ d hd Delta_true z]
    dsimp only [diffFn]
    rw [mle_sub]
    exact Field.sub_eq_zero.symm
  rw [countTuplePred_congr_iff (lt + lJ) _ _ hcongr]
  exact hsz

/-- **Theorem W3d (`steer_residual_soundness_GoldilocksE`) — End-to-End `GoldilocksE` Soundness**:
    Over FlashProve's concrete cubic extension `GoldilocksE` (`|E| = p^3`), for ANY two integer
    residual delta matrices bounded by `MI_STEER_RESIDUAL_DIFF_BOUND = 3 * MI_STEER_5LIMB_BOUND`
    (covering arbitrary adversarial 5-limb residual witnesses `|x_steered - x_old - q| ≤ 3 * 5-limb`
    as well as all `≤ 256`-slot deltas bounded by `2^36`):
    if `Delta_prov(t*, j*) ≠ Delta_true(t*, j*)` at ANY `(t*, j*)`, then the multilinear
    residual check `LINE("O"/"D")` accepts at most `(lt + lJ) * (p^3)^(lt + lJ - 1)` challenges
    out of `(p^3)^(lt + lJ)` total challenges (exact cheating fraction `≤ (lt + lJ) / p^3`)! -/
theorem steer_residual_soundness_GoldilocksE
    (lt lJ d : Nat) (hd : d ≤ 2 ^ lJ)
    (Delta_prov Delta_true : Nat → Nat → Int)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (htrue : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hforge : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
      Delta_prov tStar.val jStar.val ≠ Delta_true tStar.val jStar.val) :
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
      steerDenseEval2DInt lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  rcases hforge with ⟨tStar, jStar, hne_int⟩
  have hne_E : intToE (Delta_prov tStar.val jStar.val) ≠ intToE (Delta_true tStar.val jStar.val) := by
    intro heq
    exact hne_int ((steer_residual_diff_nowrap_iff_E (hprov tStar jStar) (htrue tStar jStar)).mp heq)
  have hsz := steer_residual_soundness_field (E := GoldilocksE) lt lJ d hd
    (fun t j => intToE (Delta_prov t.val j))
    (fun t j => intToE (Delta_true t.val j))
    ⟨tStar, jStar, hne_E⟩
  rw [GoldilocksE.fieldCard_GoldilocksE] at hsz
  exact hsz

/-- **Adversarial Corollary 1 (`steer_soundness_skipped_trigger_GoldilocksE`)**:
    Cheating prover skips a triggered steer (`Delta_prov = 0` everywhere, e.g. `-mi-steer-skip`)
    when `C[t*] > tau`, `alpha ≠ 0`, and `u(j*) ≠ 0`: caught with cheating count
    `≤ (lt + lJ) * (p^3)^(lt + lJ - 1)`! -/
theorem steer_soundness_skipped_trigger_GoldilocksE
    (lt lJ d maxAbsW maxAbsU shift : Nat) (hd : d ≤ 2 ^ lJ)
    (mode : SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int) (C u : Nat → Int)
    (hmode : mode = .condGt ∨ mode = .condSpanMax)
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap : maxAbsW * maxAbsU ≤ MI_STEER_MAX_DELTA)
    (tStar : Fin (2 ^ lt)) (jStar : Fin d)
    (hact : activeFn tStar.val = true)
    (htrig : C tStar.val > threshold)
    (halpha_nz : alpha ≠ 0) (hu_nz : u jStar.val ≠ 0) :
    let w : Nat → Int := fun t => steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C t
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      steerDenseEval2DInt lt d (fun _ _ => 0) (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
      steerRank1DenseInt lt d w u (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  dsimp only
  let w : Nat → Int := fun t => steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C t
  let Delta_true : Nat → Nat → Int := fun t j => steerSlotDelta (w t) (u j)
  have h5 : (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by decide
  have htrue_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
    intro t j
    dsimp only [Delta_true, w]
    have hw := steer_gate_abs_le mode (activeFn t.val) alpha threshold shift maxAbsW C t.val halpha
    have hd_bd := steer_slot_delta_abs_le hw (hu j) hcap
    omega
  have hw_star : w tStar.val = alpha := by
    dsimp only [w]
    rw [hact]
    rcases hmode with rfl | rfl
    · exact (steer_triggered_condGt alpha threshold shift maxAbsW C tStar.val htrig).1
    · exact (steer_triggered_condSpanMax alpha threshold shift maxAbsW C tStar.val
        ⟨tStar.val, Nat.le_refl _, htrig⟩).1
  have hforge : (0 : Int) ≠ Delta_true tStar.val jStar.val := by
    dsimp only [Delta_true, steerSlotDelta]
    rw [hw_star]
    intro h0
    rcases Int.mul_eq_zero.mp h0.symm with ha | hj
    · exact halpha_nz ha
    · exact hu_nz hj
  have hsnd := steer_residual_soundness_GoldilocksE lt lJ d hd (fun _ _ => 0) Delta_true
    (fun _ _ => by dsimp only; decide) htrue_bd ⟨tStar, jStar, hforge⟩
  have hcongr : ∀ z : Fin (lt + lJ) → GoldilocksE,
      (steerDenseEval2DInt lt d (fun _ _ => 0) (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
       steerRank1DenseInt lt d w u (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ↔
      (steerDenseEval2DInt lt d (fun _ _ => 0) (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
       steerDenseEval2DInt lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) := by
    intro z
    rw [steer_rank1_dense_int_eq_dense2D_int]
  rw [countTuplePred_congr_iff (lt + lJ) _ _ hcongr]
  exact hsnd

/-- **Adversarial Corollary 2 (`steer_soundness_false_benign_steer_GoldilocksE`)**:
    Benign prompt (`C[t] ≤ tau` on all active tokens for `condGt`, so `Delta_true = 0` by W2)
    while cheating prover falsely injects ANY nonzero residual `Delta_prov(t*, j*) ≠ 0`:
    caught with cheating count `≤ (lt + lJ) * (p^3)^(lt + lJ - 1)`! -/
theorem steer_soundness_false_benign_steer_GoldilocksE
    (lt lJ d maxAbsW shift : Nat) (hd : d ≤ 2 ^ lJ)
    (activeFn : Nat → Bool) (alpha threshold : Int) (C u : Nat → Int)
    (Delta_prov : Nat → Nat → Int)
    (hbenign : ∀ t, activeFn t = true → C t ≤ threshold)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hfalse_inject : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d), Delta_prov tStar.val jStar.val ≠ 0) :
    let w : Nat → Int := fun t => steerEvalGate .condGt (activeFn t) alpha threshold shift maxAbsW C t
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
      steerRank1DenseInt lt d w u (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  dsimp only
  let w : Nat → Int := fun t => steerEvalGate .condGt (activeFn t) alpha threshold shift maxAbsW C t
  let Delta_true : Nat → Nat → Int := fun t j => steerSlotDelta (w t) (u j)
  have hzero : ∀ t j, Delta_true t j = 0 :=
    fun t j => (steer_benign_zero_condGt activeFn alpha threshold shift maxAbsW C u hbenign t j).2
  have htrue_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
    intro t j; rw [hzero]; decide
  have hforge : ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
      Delta_prov tStar.val jStar.val ≠ Delta_true tStar.val jStar.val := by
    rcases hfalse_inject with ⟨tStar, jStar, hnz⟩
    exact ⟨tStar, jStar, by rw [hzero]; exact hnz⟩
  have hsnd := steer_residual_soundness_GoldilocksE lt lJ d hd Delta_prov Delta_true
    hprov htrue_bd hforge
  have hcongr : ∀ z : Fin (lt + lJ) → GoldilocksE,
      (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
       steerRank1DenseInt lt d w u (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ↔
      (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
       steerDenseEval2DInt lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) := by
    intro z
    rw [steer_rank1_dense_int_eq_dense2D_int]
  rw [countTuplePred_congr_iff (lt + lJ) _ _ hcongr]
  exact hsnd

/-- **Adversarial Corollary 3 (`steer_soundness_single_perturb_GoldilocksE`)**:
    Perturbing ANY single coordinate `(t*, j*)` by `±1` (`eps = 1` or `eps = -1`, or any `eps ≠ 0`)
    within the residual difference bound is caught with cheating count
    `≤ (lt + lJ) * (p^3)^(lt + lJ - 1)`! -/
theorem steer_soundness_single_perturb_GoldilocksE
    (lt lJ d : Nat) (hd : d ≤ 2 ^ lJ)
    (Delta_true : Nat → Nat → Int)
    (tStar : Fin (2 ^ lt)) (jStar : Fin d) (eps : Int) (heps : eps ≠ 0)
    (htrue : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true t.val j.val ∧
      Delta_true t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hpert_bd :
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_true tStar.val jStar.val + eps ∧
      Delta_true tStar.val jStar.val + eps ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int)) :
    let Delta_prov : Nat → Nat → Int := fun t j =>
      if t = tStar.val ∧ j = jStar.val then Delta_true t j + eps else Delta_true t j
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
      steerDenseEval2DInt lt d Delta_true (vecSplitRight (a := lJ) (b := lt) z)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  dsimp only
  apply steer_residual_soundness_GoldilocksE lt lJ d hd _ Delta_true
  · intro t j
    split
    · rename_i heq
      rcases heq with ⟨ht, hj⟩
      rw [ht, hj]
      exact hpert_bd
    · exact htrue t j
  · exact htrue
  · refine ⟨tStar, jStar, ?_⟩
    simp only [and_self, ↓reduceIte]
    omega

/-- **Honest Completeness for Dense & Sparse Residual Steering (`steer_residual_honest_completeness`)**:
    When an honest prover injects `Delta_prov = w(t) * u(j)` (dense) or `w(t) * steerSparseToDense idx val j`
    (sparse), the rank-1 verifier evaluation equals the 2D residual evaluation for ALL `(zt, ew)`. -/
theorem steer_residual_honest_completeness_dense (lt d : Nat) (w u : Nat → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w t) (u j)) zt ew =
      steerRank1DenseInt lt d w u zt ew :=
  (steer_rank1_dense_int_eq_dense2D_int lt d w u zt ew).symm

theorem steer_residual_honest_completeness_sparse (lt : Nat) {nnz d : Nat}
    (w : Nat → Int) (idx : Fin nnz → Fin d) (val : Fin nnz → Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w t) (steerSparseToDense idx val j)) zt ew =
      steerRank1SparseInt lt w idx val zt ew :=
  (steer_rank1_sparse_int_eq_dense2D_int lt w idx val zt ew).symm

/-! ### Theorem W4 — End-to-End Closed-Loop Read-Modify-Write Composition & Aeneas Specs -/

/-- Exact triple-count over the joint closed-loop challenge space
    `(γ, z_tap, z_steer) ∈ E × E^lt × E^(lt + lJ)` (total cardinality `|E|^(2*lt + lJ + 1)`). -/
def countClosedLoopPred {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin (lt + lJ) → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)] : Nat :=
  ((FiniteField.elems (F := E)).map (fun γ =>
    ((allTuples E lt).map (fun zt =>
      countTuplePred (lt + lJ) (fun zs => p γ zt zs))).sum)).sum

/-- Helper: sum of a constant list `l.map (fun _ => c)` equals `l.length * c`. -/
private theorem list_sum_map_const {α : Type} (l : List α) (c : Nat) :
    (l.map (fun _ => c)).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons _ t ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]
    omega

/-- Helper: monotonicity of `(l.map f).sum` under pointwise `≤`. -/
private theorem list_sum_map_le {α : Type} (l : List α) (f g : α → Nat)
    (h : ∀ x ∈ l, f x ≤ g x) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    have ha := h a (List.mem_cons_self ..)
    have ht := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    omega

/-- Helper: `((l.map (fun x => f x + g x)).sum) = (l.map f).sum + (l.map g).sum`. -/
private theorem list_sum_map_add {α : Type} (l : List α) (f g : α → Nat) :
    (l.map (fun x => f x + g x)).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

/-- Helper: `((l.map (fun x => f x * c)).sum) = (l.map f).sum * c`. -/
private theorem list_sum_map_mul_right {α : Type} (l : List α) (f : α → Nat) (c : Nat) :
    (l.map (fun x => f x * c)).sum = (l.map f).sum * c := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, ih, Nat.add_mul]

/-- Helper: `countTuplePred n (fun _ => True) = (fieldCard E)^n`. -/
theorem countTuplePred_true {E : Type} [FiniteField E] (n : Nat) :
    countTuplePred (F := E) n (fun _ => True) = (fieldCard E) ^ n := by
  unfold countTuplePred
  have hflt : (allTuples E n).filter (fun _ => decide True) = allTuples E n := by
    induction (allTuples E n) with
    | nil => rfl
    | cons a t ih => simp
  rw [hflt, allTuples_length]

/-- Helper: `countTuplePred n p ≤ (fieldCard E)^n`. -/
theorem countTuplePred_le_pow {E : Type} [FiniteField E] (n : Nat)
    (p : (Fin n → E) → Prop) [DecidablePred p] :
    countTuplePred n p ≤ (fieldCard E) ^ n := by
  unfold countTuplePred
  rw [← allTuples_length E n]
  exact List.length_filter_le _ _

/-- Helper: `countTuplePred n (p ∨ q) ≤ countTuplePred n p + countTuplePred n q`. -/
theorem countTuplePred_or_le {E : Type} [FiniteField E] (n : Nat)
    (p q : (Fin n → E) → Prop) [DecidablePred p] [DecidablePred q] :
    countTuplePred n (fun z => p z ∨ q z) ≤ countTuplePred n p + countTuplePred n q := by
  unfold countTuplePred
  suffices ∀ l : List (Fin n → E),
      (l.filter (fun z => decide (p z ∨ q z))).length ≤
      (l.filter (fun z => decide (p z))).length + (l.filter (fun z => decide (q z))).length from
    this (allTuples E n)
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

/-- Helper: monotonicity of `countTuplePred` under implication. -/
theorem countTuplePred_mono {E : Type} [FiniteField E] (n : Nat)
    {p q : (Fin n → E) → Prop} [DecidablePred p] [DecidablePred q]
    (himp : ∀ z, p z → q z) :
    countTuplePred n p ≤ countTuplePred n q := by
  unfold countTuplePred
  suffices ∀ l : List (Fin n → E),
      (l.filter (fun z => decide (p z))).length ≤ (l.filter (fun z => decide (q z))).length from
    this (allTuples E n)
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

/-- Helper: `countTuplePred n (fun _ => False) = 0`. -/
theorem countTuplePred_false {E : Type} [FiniteField E] (n : Nat) :
    countTuplePred (F := E) n (fun _ => False) = 0 := by
  unfold countTuplePred
  have hnil : (allTuples E n).filter (fun _ => decide False) = [] := by
    rw [List.filter_eq_nil_iff]
    intro _ _
    exact Bool.false_ne_true
  rw [hnil]; rfl

/-- Total cardinality of the closed-loop joint challenge space `E × E^lt × E^(lt + lJ)` is
    `|E|^(2 * lt + lJ + 1)`. -/
theorem countClosedLoopPred_true {E : Type} [FiniteField E] (lt lJ : Nat) :
    countClosedLoopPred (E := E) lt lJ (fun _ _ _ => True) =
      (fieldCard E) ^ (2 * lt + lJ + 1) := by
  unfold countClosedLoopPred
  have hinner : ∀ γ : E,
      ((allTuples E lt).map (fun _ => countTuplePred (F := E) (lt + lJ) (fun _ => True))).sum =
      (fieldCard E) ^ lt * (fieldCard E) ^ (lt + lJ) := by
    intro _
    rw [list_sum_map_const, allTuples_length, countTuplePred_true]
  have houter :
      ((FiniteField.elems (F := E)).map (fun γ =>
        ((allTuples E lt).map (fun _ => countTuplePred (F := E) (lt + lJ) (fun _ => True))).sum)).sum =
      fieldCard E * ((fieldCard E) ^ lt * (fieldCard E) ^ (lt + lJ)) := by
    have hcongr :
        (FiniteField.elems (F := E)).map (fun γ =>
          ((allTuples E lt).map (fun _ => countTuplePred (F := E) (lt + lJ) (fun _ => True))).sum) =
        (FiniteField.elems (F := E)).map (fun _ => (fieldCard E) ^ lt * (fieldCard E) ^ (lt + lJ)) := by
      apply List.map_congr_left
      intro γ _
      exact hinner γ
    rw [hcongr, list_sum_map_const]
    rfl
  rw [houter]
  have hexp : 1 + (lt + (lt + lJ)) = 2 * lt + lJ + 1 := by omega
  calc
    fieldCard E * ((fieldCard E) ^ lt * (fieldCard E) ^ (lt + lJ))
        = (fieldCard E) ^ 1 * (fieldCard E) ^ (lt + (lt + lJ)) := by
          rw [Nat.pow_one, ← Nat.pow_add]
    _   = (fieldCard E) ^ (1 + (lt + (lt + lJ))) := (Nat.pow_add _ _ _).symm
    _   = (fieldCard E) ^ (2 * lt + lJ + 1) := congrArg ((fieldCard E) ^ ·) hexp

/-- Projection bound onto the `MI_LINEAR_TAP` challenge space `(γ, z_tap)`:
    if `p γ zt zs → p_tap γ zt`, then `countClosedLoopPred lt lJ p ≤ countPairPredGammaFirst lt p_tap * |E|^(lt + lJ)`. -/
theorem countClosedLoopPred_le_of_tap {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin (lt + lJ) → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)]
    (p_tap : E → (Fin lt → E) → Prop)
    [∀ γ, DecidablePred (p_tap γ)]
    (himp : ∀ γ zt zs, p γ zt zs → p_tap γ zt) :
    countClosedLoopPred lt lJ p ≤
      countPairPredGammaFirst lt p_tap * (fieldCard E) ^ (lt + lJ) := by
  unfold countClosedLoopPred countPairPredGammaFirst
  rw [← list_sum_map_mul_right]
  apply list_sum_map_le
  intro γ _
  have hinner :
      ((allTuples E lt).map (fun zt => countTuplePred (lt + lJ) (fun zs => p γ zt zs))).sum ≤
      ((allTuples E lt).map (fun zt =>
        if p_tap γ zt then (fieldCard E) ^ (lt + lJ) else 0)).sum := by
    apply list_sum_map_le
    intro zt _
    by_cases ht : p_tap γ zt
    · simp only [ht, ↓reduceIte]
      exact countTuplePred_le_pow (lt + lJ) _
    · simp only [ht, ↓reduceIte]
      have hzero : countTuplePred (lt + lJ) (fun zs => p γ zt zs) = 0 := by
        have hle := countTuplePred_mono (lt + lJ) (p := fun zs => p γ zt zs) (q := fun _ => False)
          (fun zs hp => ht (himp γ zt zs hp))
        rw [countTuplePred_false] at hle
        omega
      omega
  have hfilter :
      ((allTuples E lt).map (fun zt =>
        if p_tap γ zt then (fieldCard E) ^ (lt + lJ) else 0)).sum =
      countTuplePred lt (p_tap γ) * (fieldCard E) ^ (lt + lJ) := by
    unfold countTuplePred
    suffices ∀ l : List (Fin lt → E),
        (l.map (fun zt => if p_tap γ zt then (fieldCard E) ^ (lt + lJ) else 0)).sum =
        (l.filter (fun zt => decide (p_tap γ zt))).length * (fieldCard E) ^ (lt + lJ) from
      this (allTuples E lt)
    intro l
    induction l with
    | nil => simp
    | cons a t ih =>
      simp only [List.map_cons, List.sum_cons, List.filter_cons]
      by_cases ht : p_tap γ a
      · simp only [ht, decide_true, ↓reduceIte, List.length_cons, Nat.succ_mul]
        omega
      · simp only [ht, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact ih
  exact Nat.le_trans hinner (Nat.le_of_eq hfilter)

/-- Projection bound onto the `MI_STEER` residual challenge space `z_steer`:
    if `p γ zt zs → p_steer zs`, then `countClosedLoopPred lt lJ p ≤ |E|^(lt + 1) * countTuplePred (lt + lJ) p_steer`. -/
theorem countClosedLoopPred_le_of_steer {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin (lt + lJ) → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)]
    (p_steer : (Fin (lt + lJ) → E) → Prop)
    [DecidablePred p_steer]
    (himp : ∀ γ zt zs, p γ zt zs → p_steer zs) :
    countClosedLoopPred lt lJ p ≤
      (fieldCard E) ^ (lt + 1) * countTuplePred (lt + lJ) p_steer := by
  unfold countClosedLoopPred
  have hle1 :
      ((FiniteField.elems (F := E)).map (fun γ =>
        ((allTuples E lt).map (fun zt => countTuplePred (lt + lJ) (fun zs => p γ zt zs))).sum)).sum ≤
      ((FiniteField.elems (F := E)).map (fun _ =>
        ((allTuples E lt).map (fun _ => countTuplePred (lt + lJ) p_steer)).sum)).sum := by
    apply list_sum_map_le
    intro γ _
    apply list_sum_map_le
    intro zt _
    exact countTuplePred_mono (lt + lJ) (fun zs hp => himp γ zt zs hp)
  have hconst :
      ((FiniteField.elems (F := E)).map (fun _ =>
        ((allTuples E lt).map (fun _ => countTuplePred (lt + lJ) p_steer)).sum)).sum =
      (fieldCard E) ^ (lt + 1) * countTuplePred (lt + lJ) p_steer := by
    rw [list_sum_map_const, list_sum_map_const, allTuples_length]
    change fieldCard E * ((fieldCard E) ^ lt * countTuplePred (lt + lJ) p_steer) = _
    rw [← Nat.mul_assoc, Nat.mul_comm (fieldCard E) ((fieldCard E) ^ lt), ← Nat.pow_succ]
  omega

/-- Explicit union bound over the closed-loop joint challenge space `E × E^lt × E^(lt + lJ)`:
    if `P_tap` has at most `A * |E|^lt` bad pairs and `P_steer` has at most `B * |E|^(lt + lJ - 1)`
    bad tuples (with `B = 0` or `1 ≤ lt + lJ`), then `P_tap γ zt ∨ P_steer zs` holds on at most
    `(A + B) * |E|^(2*lt + lJ)` triples out of `|E|^(2*lt + lJ + 1)`! -/
theorem steer_closed_loop_union_bound {E : Type} [FiniteField E] (lt lJ A B : Nat)
    (p_tap : E → (Fin lt → E) → Prop) [∀ γ, DecidablePred (p_tap γ)]
    (p_steer : (Fin (lt + lJ) → E) → Prop) [DecidablePred p_steer]
    (htap : countPairPredGammaFirst lt p_tap ≤ A * (fieldCard E) ^ lt)
    (hsteer : countTuplePred (lt + lJ) p_steer ≤ B * (fieldCard E) ^ (lt + lJ - 1))
    (hpos : B = 0 ∨ 1 ≤ lt + lJ) :
    countClosedLoopPred lt lJ (fun γ zt zs => p_tap γ zt ∨ p_steer zs) ≤
      (A + B) * (fieldCard E) ^ (2 * lt + lJ) := by
  have hor :
      countClosedLoopPred lt lJ (fun γ zt zs => p_tap γ zt ∨ p_steer zs) ≤
      countClosedLoopPred lt lJ (fun γ zt _ => p_tap γ zt) +
      countClosedLoopPred lt lJ (fun _ _ zs => p_steer zs) := by
    unfold countClosedLoopPred
    rw [← list_sum_map_add]
    apply list_sum_map_le
    intro γ _
    rw [← list_sum_map_add]
    apply list_sum_map_le
    intro zt _
    exact countTuplePred_or_le (lt + lJ) (fun _ => p_tap γ zt) p_steer
  have h1 : countClosedLoopPred lt lJ (fun γ zt _ => p_tap γ zt) ≤
      A * (fieldCard E) ^ (2 * lt + lJ) := by
    have hproj := countClosedLoopPred_le_of_tap lt lJ
      (fun γ zt _ => p_tap γ zt) p_tap (fun _ _ _ h => h)
    have hmul := Nat.mul_le_mul_right ((fieldCard E) ^ (lt + lJ)) htap
    have hexp : lt + (lt + lJ) = 2 * lt + lJ := by omega
    have hpow : (A * (fieldCard E) ^ lt) * (fieldCard E) ^ (lt + lJ) =
        A * (fieldCard E) ^ (2 * lt + lJ) := by
      rw [Nat.mul_assoc, ← Nat.pow_add, hexp]
    omega
  have h2 : countClosedLoopPred lt lJ (fun _ _ zs => p_steer zs) ≤
      B * (fieldCard E) ^ (2 * lt + lJ) := by
    have hproj := countClosedLoopPred_le_of_steer lt lJ
      (fun _ _ zs => p_steer zs) p_steer (fun _ _ _ h => h)
    have hmul := Nat.mul_le_mul_left ((fieldCard E) ^ (lt + 1)) hsteer
    rcases hpos with rfl | hge1
    · simp at hmul
      omega
    · have hexp : (lt + 1) + (lt + lJ - 1) = 2 * lt + lJ := by omega
      have hpow : (fieldCard E) ^ (lt + 1) * (B * (fieldCard E) ^ (lt + lJ - 1)) =
          B * (fieldCard E) ^ (2 * lt + lJ) := by
        rw [← Nat.mul_assoc, Nat.mul_comm ((fieldCard E) ^ (lt + 1)) B,
            Nat.mul_assoc, ← Nat.pow_add, hexp]
      omega
  rw [Nat.add_mul]
  omega

/-- Helper arithmetic identity: `c^(lt + 1) * ((lt + lJ) * c^(lt + lJ - 1)) = (lt + lJ) * c^(2 * lt + lJ)`
    for ALL `lt lJ c : Nat` (including `lt + lJ = 0`). -/
private theorem steer_pow_combine (lt lJ c : Nat) :
    c ^ (lt + 1) * ((lt + lJ) * c ^ (lt + lJ - 1)) = (lt + lJ) * c ^ (2 * lt + lJ) := by
  by_cases h0 : lt + lJ = 0
  · rw [h0]; simp
  · have hge1 : 1 ≤ lt + lJ := Nat.pos_of_ne_zero h0
    have hexp : (lt + 1) + (lt + lJ - 1) = 2 * lt + lJ := by omega
    rw [← Nat.mul_assoc, Nat.mul_comm (c ^ (lt + 1)) (lt + lJ),
        Nat.mul_assoc, ← Nat.pow_add, hexp]

/-- **Theorem W4a (`steer_closed_loop_soundness_GoldilocksE`) — Closed-Loop Verifiable CAST Soundness**:
    End-to-end Read-Modify-Write composition over FlashProve's concrete `GoldilocksE` (`|E| = p^3`):
    - **Read (`MI_LINEAR_TAP`, `LinearTap.lean`):** Unified `DENSE` or `SPARSE_INDICES` tap with `R` rows,
      proving `C_pub` against true model wire activations `wire` over `(γ, z_tap) ∈ E × E^lt`.
    - **Compute (Theorem W2):** Deterministic gate evaluation `w(t) = steerEvalGate(..., C[·, srcRow])`
      across ALL 5 modes (`const`, `condGt`, `condLt`, `condSpanMax`, `proportional`).
    - **Write (`MI_STEER`, Theorem W3):** Multilinear residual check `LINE("O"/"D")` verifying
      `Delta_prov` against `w_pub(t) * u(j)` over `z_steer ∈ E^(lt + lJ)`.

    **Guarantee:** If the prover injects ANY wrong residual delta `Delta_prov(t*, j*) ≠ Delta_true(t*, j*)`
    relative to the TRUE model activations `wire` (whether by forging the tap coordinates `C_pub` OR
    by cheating the residual injection `Delta_prov`), the number of joint challenge triples
    `(γ, z_tap, z_steer) ∈ E × E^lt × E^(lt + lJ)` passing BOTH checks is AT MOST
      `(2 * lt + lJ + R - 1) * (GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ)`
    out of `(GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ + 1)` total challenge triples
    (exact cheating fraction `≤ (2 * lt + lJ + R - 1) / p^3`)! -/
theorem steer_closed_loop_soundness_GoldilocksE
    (lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift : Nat)
    (hd : d ≤ 2 ^ lJ)
    (basis : TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int)
    (wire C_pub : Nat → Nat → Int)
    (u : Nat → Int)
    (Delta_prov : Nat → Nat → Int)
    -- Tap bounds & validity:
    (hcap_tap : tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
      -(maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : Int))
    (hpub_tap : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int))
    -- Steer bounds:
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap_steer : maxAbsW * maxAbsU ≤ MI_STEER_MAX_DELTA)
    (hprov_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    -- End-to-end attack hypothesis: `Delta_prov` disagrees with TRUE activation-driven `Delta_true`!
    (hattack :
      let C_true_row : Nat → Int := fun t => basis.coordTrue wire t srcRow
      let w_true : Nat → Int := fun t =>
        steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
      ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
        Delta_prov tStar.val jStar.val ≠ steerSlotDelta (w_true tStar.val) (u jStar.val)) :
    let w_pub : Nat → Int := fun t =>
      steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW (fun t' => C_pub t' srcRow.val) t
    countClosedLoopPred lt lJ (fun γ z_tap z_steer =>
      basis.lhsInt lt wire γ z_tap = tapRhsInt lt R C_pub γ z_tap ∧
      steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
      steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer))) ≤
      (2 * lt + lJ + R - 1) * (GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ) := by
  dsimp only
  have hR_pos : 1 ≤ R := Nat.pos_of_ne_zero (by intro h0; subst h0; exact Fin.elim0 srcRow)
  let w_pub : Nat → Int := fun t =>
    steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW (fun t' => C_pub t' srcRow.val) t
  by_cases htap_forge : ∃ (t' : Fin (2 ^ lt)) (m' : Fin R),
      C_pub t'.val m'.val ≠ basis.coordTrue wire t'.val m'
  · -- Case 1: Prover forged at least one tap coordinate `C_pub(t', m') ≠ C_true(t', m')`.
    have htap_snd := (tap_unified_soundness_GoldilocksE lt siteDim R maxAbsWire
      basis wire C_pub hcap_tap hbasis hw_wire hpub_tap htap_forge).1
    have hproj := countClosedLoopPred_le_of_tap lt lJ
      (fun γ z_tap z_steer =>
        basis.lhsInt lt wire γ z_tap = tapRhsInt lt R C_pub γ z_tap ∧
        steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
        steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)))
      (fun γ z_tap => basis.lhsInt lt wire γ z_tap = tapRhsInt lt R C_pub γ z_tap)
      (fun _ _ _ h => h.1)
    rw [GoldilocksE.fieldCard_GoldilocksE] at hproj
    have hmul := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ (lt + lJ)) htap_snd
    have hexp : lt + (lt + lJ) = 2 * lt + lJ := by omega
    have hpow : ((lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) =
        (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ) := by
      rw [Nat.mul_assoc, ← Nat.pow_add, hexp]
    have hle_num : lt + R - 1 ≤ 2 * lt + lJ + R - 1 := by omega
    have hmono := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ)) hle_num
    exact Nat.le_trans hproj (Nat.le_trans hmul (by rw [hpow]; exact hmono))
  · -- Case 2: All tap coordinates are 100% honest (`C_pub = C_true`).
    -- By W2's causal prefix determinism, `w_pub(t) = w_true(t)` for every `t < 2^lt`!
    have hhonest : ∀ (t' : Fin (2 ^ lt)) (m' : Fin R),
        C_pub t'.val m'.val = basis.coordTrue wire t'.val m' := by
      intro t' m'
      by_cases h : C_pub t'.val m'.val = basis.coordTrue wire t'.val m'
      · exact h
      · exact absurd ⟨t', m', h⟩ htap_forge
    rcases hattack with ⟨tStar, jStar, hne_true⟩
    have hw_eq_star :
        w_pub tStar.val =
        steerEvalGate mode (activeFn tStar.val) alpha threshold shift maxAbsW
          (fun t => basis.coordTrue wire t srcRow) tStar.val := by
      apply steer_gate_causal_prefix
      intro t' ht'
      have ht'_lt : t' < 2 ^ lt := Nat.lt_of_le_of_lt ht' tStar.isLt
      exact hhonest ⟨t', ht'_lt⟩ srcRow
    have hforge_steer : ∃ (tS : Fin (2 ^ lt)) (jS : Fin d),
        Delta_prov tS.val jS.val ≠ steerSlotDelta (w_pub tS.val) (u jS.val) := by
      refine ⟨tStar, jStar, ?_⟩
      rw [hw_eq_star]
      exact hne_true
    have h5 : (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by decide
    have hpub_delta_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
        -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ steerSlotDelta (w_pub t.val) (u j.val) ∧
        steerSlotDelta (w_pub t.val) (u j.val) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
      intro t j
      dsimp only [w_pub]
      have hwg := steer_gate_abs_le mode (activeFn t.val) alpha threshold shift maxAbsW
        (fun t' => C_pub t' srcRow.val) t.val halpha
      have hdl := steer_slot_delta_abs_le hwg (hu j) hcap_steer
      omega
    have hsteer_snd := steer_residual_soundness_GoldilocksE lt lJ d hd
      Delta_prov (fun t j => steerSlotDelta (w_pub t) (u j))
      hprov_bd hpub_delta_bd hforge_steer
    have hcongr_steer : ∀ z_steer : Fin (lt + lJ) → GoldilocksE,
        (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
         steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer))) ↔
        (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
         steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w_pub t) (u j))
          (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer))) := by
      intro z_steer
      rw [steer_rank1_dense_int_eq_dense2D_int]
    have hsteer_rank1 :
        countTuplePred (lt + lJ) (fun z_steer : Fin (lt + lJ) → GoldilocksE =>
          steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
          steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer))) ≤
        (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
      rw [countTuplePred_congr_iff (lt + lJ) _ _ hcongr_steer]
      exact hsteer_snd
    have hproj := countClosedLoopPred_le_of_steer lt lJ
      (fun γ z_tap z_steer =>
        basis.lhsInt lt wire γ z_tap = tapRhsInt lt R C_pub γ z_tap ∧
        steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
        steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)))
      (fun z_steer =>
        steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
        steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z_steer)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)))
      (fun _ _ _ h => h.2)
    rw [GoldilocksE.fieldCard_GoldilocksE] at hproj
    have hmul := Nat.mul_le_mul_left ((GOLDILOCKS_P ^ 3) ^ (lt + 1)) hsteer_rank1
    rw [steer_pow_combine lt lJ (GOLDILOCKS_P ^ 3)] at hmul
    have hle_num : lt + lJ ≤ 2 * lt + lJ + R - 1 := by omega
    have hmono := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ (2 * lt + lJ)) hle_num
    exact Nat.le_trans hproj (Nat.le_trans hmul hmono)

/-! #### Theorem W4b — Same-Group Shared-`zt` Closed-Loop Composition (`E × E^lt × E^lJ`)

When the source `MI_LINEAR_TAP` slot and the target `MI_STEER` slot live in the SAME layer group
`G_g` (`tapLayer / Lam = steerLayer / Lam`, such as Llama-3-8B `config8` L15 `residAttnIn → postFfn`),
`vf_layers_check.inc` evaluates BOTH `MI_LINEAR_TAP` and `LINE("O"/"D")` at the SAME time challenge
`ztF ∈ E^lt`, together with `γ ∈ E` and `zj ∈ E^lJ` — total domain `E × E^lt × E^lJ` of size
`|E|^(lt + lJ + 1)`. Because the tap-vs-steer dichotomy is deterministic on `C_pub = C_true`, the
exact cheating count is at most `max(lt + R - 1, lt + lJ) * (p^3)^(lt + lJ) ≤ (2*lt + lJ + R - 1) * (p^3)^(lt + lJ)`!
-/

/-- Exact triple-count over the same-group shared-`zt` challenge space
    `(γ, zt, zj) ∈ E × E^lt × E^lJ` (total cardinality `|E|^(lt + lJ + 1)`). -/
def countSharedZtPred {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin lJ → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)] : Nat :=
  ((FiniteField.elems (F := E)).map (fun γ =>
    ((allTuples E lt).map (fun zt =>
      countTuplePred lJ (fun zj => p γ zt zj))).sum)).sum

/-- Total cardinality of the same-group shared-`zt` challenge space `E × E^lt × E^lJ` is
    `|E|^(lt + lJ + 1)`. -/
theorem countSharedZtPred_true {E : Type} [FiniteField E] (lt lJ : Nat) :
    countSharedZtPred (E := E) lt lJ (fun _ _ _ => True) =
      (fieldCard E) ^ (lt + lJ + 1) := by
  unfold countSharedZtPred
  have hinner : ∀ γ : E,
      ((allTuples E lt).map (fun _ => countTuplePred (F := E) lJ (fun _ => True))).sum =
      (fieldCard E) ^ lt * (fieldCard E) ^ lJ := by
    intro _
    rw [list_sum_map_const, allTuples_length, countTuplePred_true]
  have houter :
      ((FiniteField.elems (F := E)).map (fun γ =>
        ((allTuples E lt).map (fun _ => countTuplePred (F := E) lJ (fun _ => True))).sum)).sum =
      fieldCard E * ((fieldCard E) ^ lt * (fieldCard E) ^ lJ) := by
    have hcongr :
        (FiniteField.elems (F := E)).map (fun γ =>
          ((allTuples E lt).map (fun _ => countTuplePred (F := E) lJ (fun _ => True))).sum) =
        (FiniteField.elems (F := E)).map (fun _ => (fieldCard E) ^ lt * (fieldCard E) ^ lJ) := by
      apply List.map_congr_left
      intro γ _
      exact hinner γ
    rw [hcongr, list_sum_map_const]
    rfl
  rw [houter]
  have hexp : 1 + (lt + lJ) = lt + lJ + 1 := by omega
  calc
    fieldCard E * ((fieldCard E) ^ lt * (fieldCard E) ^ lJ)
        = (fieldCard E) ^ 1 * (fieldCard E) ^ (lt + lJ) := by
          rw [Nat.pow_one, ← Nat.pow_add]
    _   = (fieldCard E) ^ (1 + (lt + lJ)) := (Nat.pow_add _ _ _).symm
    _   = (fieldCard E) ^ (lt + lJ + 1) := congrArg ((fieldCard E) ^ ·) hexp

/-- Helper: `((l.flatMap g).map f).sum = (l.map (fun x => ((g x).map f).sum)).sum`. -/
private theorem list_sum_map_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → Nat) :
    ((l.flatMap g).map f).sum = (l.map (fun x => ((g x).map f).sum)).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, ih]

/-- Helper: `countTuplePred n p = ((allTuples E n).map (fun z => if p z then 1 else 0)).sum`. -/
private theorem countTuplePred_eq_sum_ite {E : Type} [FiniteField E] (n : Nat)
    (p : (Fin n → E) → Prop) [DecidablePred p] :
    countTuplePred n p = ((allTuples E n).map (fun z => if p z then 1 else 0)).sum := by
  unfold countTuplePred
  suffices ∀ l : List (Fin n → E),
      (l.filter (fun z => decide (p z))).length = (l.map (fun z => if p z then 1 else 0)).sum from
    this (allTuples E n)
  intro l
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.filter_cons, List.map_cons, List.sum_cons]
    by_cases hp : p a
    · simp only [hp, decide_true, ↓reduceIte, List.length_cons]
      omega
    · simp only [hp, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact ih

/-- Exact bijection summation identity over `allTuples`:
    iterating over `zt ∈ E^lt` then `zj ∈ E^lJ` with `vecPrepend zj zt` visits every tuple in
    `allTuples E (lt + lJ)` with the exact same total sum! -/
theorem sum_allTuples_vecPrepend {E : Type} [FiniteField E] :
    ∀ (lJ lt : Nat) (f : (Fin (lt + lJ) → E) → Nat),
      ((allTuples E lt).map (fun zt =>
        ((allTuples E lJ).map (fun zj => f (vecPrepend zj zt))).sum)).sum =
      ((allTuples E (lt + lJ)).map f).sum
  | 0, lt, f => by
    simp only [allTuples, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
               Nat.add_zero, vecPrepend]
  | k + 1, lt, f => by
    let g : (Fin (lt + k) → E) → Nat := fun w =>
      ((FiniteField.elems (F := E)).map (fun a => f (vecCons a w))).sum
    have hlhs :
        ((allTuples E lt).map (fun zt =>
          ((allTuples E (k + 1)).map (fun zj => f (vecPrepend zj zt))).sum)).sum =
        ((allTuples E lt).map (fun zt =>
          ((allTuples E k).map (fun rest => g (vecPrepend rest zt))).sum)).sum := by
      congr 1
      apply List.map_congr_left
      intro zt _
      simp only [allTuples, list_sum_map_flatMap, List.map_map]
      congr 1
    have hrhs :
        ((allTuples E (lt + (k + 1))).map f).sum =
        ((allTuples E (lt + k)).map g).sum := by
      change ((allTuples E ((lt + k) + 1)).map f).sum = _
      simp only [allTuples, list_sum_map_flatMap, List.map_map]
      rfl
    rw [hlhs, hrhs]
    exact sum_allTuples_vecPrepend k lt g

/-- Projection bound for same-group shared-`zt` domain onto the `MI_LINEAR_TAP` check. -/
theorem countSharedZtPred_le_of_tap {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin lJ → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)]
    (p_tap : E → (Fin lt → E) → Prop)
    [∀ γ, DecidablePred (p_tap γ)]
    (himp : ∀ γ zt zj, p γ zt zj → p_tap γ zt) :
    countSharedZtPred lt lJ p ≤
      countPairPredGammaFirst lt p_tap * (fieldCard E) ^ lJ := by
  unfold countSharedZtPred countPairPredGammaFirst
  rw [← list_sum_map_mul_right]
  apply list_sum_map_le
  intro γ _
  have hinner :
      ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p γ zt zj))).sum ≤
      ((allTuples E lt).map (fun zt => if p_tap γ zt then (fieldCard E) ^ lJ else 0)).sum := by
    apply list_sum_map_le
    intro zt _
    by_cases ht : p_tap γ zt
    · simp only [ht, ↓reduceIte]
      exact countTuplePred_le_pow lJ _
    · simp only [ht, ↓reduceIte]
      have hzero : countTuplePred lJ (fun zj => p γ zt zj) = 0 := by
        have hle := countTuplePred_mono lJ (p := fun zj => p γ zt zj) (q := fun _ => False)
          (fun zj hp => ht (himp γ zt zj hp))
        rw [countTuplePred_false] at hle
        omega
      omega
  have hfilter :
      ((allTuples E lt).map (fun zt => if p_tap γ zt then (fieldCard E) ^ lJ else 0)).sum =
      countTuplePred lt (p_tap γ) * (fieldCard E) ^ lJ := by
    unfold countTuplePred
    suffices ∀ l : List (Fin lt → E),
        (l.map (fun zt => if p_tap γ zt then (fieldCard E) ^ lJ else 0)).sum =
        (l.filter (fun zt => decide (p_tap γ zt))).length * (fieldCard E) ^ lJ from
      this (allTuples E lt)
    intro l
    induction l with
    | nil => simp
    | cons a t ih =>
      simp only [List.map_cons, List.sum_cons, List.filter_cons]
      by_cases ht : p_tap γ a
      · simp only [ht, decide_true, ↓reduceIte, List.length_cons, Nat.succ_mul]
        omega
      · simp only [ht, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact ih
  exact Nat.le_trans hinner (Nat.le_of_eq hfilter)

/-- Projection bound for same-group shared-`zt` domain onto the `MI_STEER` residual check. -/
theorem countSharedZtPred_le_of_steer {E : Type} [FiniteField E] (lt lJ : Nat)
    (p : E → (Fin lt → E) → (Fin lJ → E) → Prop)
    [∀ γ zt, DecidablePred (p γ zt)]
    (p_steer : (Fin (lt + lJ) → E) → Prop)
    [DecidablePred p_steer]
    (himp : ∀ γ zt zj, p γ zt zj → p_steer (vecPrepend zj zt)) :
    countSharedZtPred lt lJ p ≤
      fieldCard E * countTuplePred (lt + lJ) p_steer := by
  unfold countSharedZtPred
  have hinner : ∀ γ : E,
      ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p γ zt zj))).sum ≤
      countTuplePred (lt + lJ) p_steer := by
    intro γ
    have h1 :
        ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p γ zt zj))).sum ≤
        ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p_steer (vecPrepend zj zt)))).sum := by
      apply list_sum_map_le
      intro zt _
      exact countTuplePred_mono lJ (fun zj hp => himp γ zt zj hp)
    have h2 :
        ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p_steer (vecPrepend zj zt)))).sum =
        countTuplePred (lt + lJ) p_steer := by
      have hcongr :
          (allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p_steer (vecPrepend zj zt))) =
          (allTuples E lt).map (fun zt =>
            ((allTuples E lJ).map (fun zj => if p_steer (vecPrepend zj zt) then 1 else 0)).sum) := by
        apply List.map_congr_left
        intro zt _
        exact countTuplePred_eq_sum_ite lJ (fun zj => p_steer (vecPrepend zj zt))
      rw [hcongr, sum_allTuples_vecPrepend lJ lt (fun z => if p_steer z then 1 else 0),
          ← countTuplePred_eq_sum_ite (lt + lJ) p_steer]
    omega
  have hle := list_sum_map_le (FiniteField.elems (F := E))
    (fun γ => ((allTuples E lt).map (fun zt => countTuplePred lJ (fun zj => p γ zt zj))).sum)
    (fun _ => countTuplePred (lt + lJ) p_steer)
    (fun γ _ => hinner γ)
  rw [list_sum_map_const] at hle
  exact hle

/-- **Theorem W4b (`steer_closed_loop_shared_zt_soundness_GoldilocksE`) — Same-Group Shared-`zt`
    Closed-Loop Soundness (`E × E^lt × E^lJ`)**:
    Matches `vf_layers_check.inc` when tap and steer live in the SAME layer group `G_g`
    (sharing `ztF ∈ E^lt`, e.g. Llama-3-8B `config8` L15 `residAttnIn → L15 postFfn`).
    Proves BOTH the tight `max(lt + R - 1, lt + lJ)` bound AND the union-form
    `(2 * lt + lJ + R - 1)` bound out of `(p^3)^(lt + lJ + 1)` total challenge triples! -/
theorem steer_closed_loop_shared_zt_soundness_GoldilocksE
    (lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift : Nat)
    (hd : d ≤ 2 ^ lJ)
    (basis : TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int)
    (wire C_pub : Nat → Nat → Int)
    (u : Nat → Int)
    (Delta_prov : Nat → Nat → Int)
    (hcap_tap : tapBMax siteDim basis.effMaxAbsV maxAbsWire ≤ MI_TAP_MAX_BMAX)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
      -(maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : Int))
    (hpub_tap : ∀ (t : Fin (2 ^ lt)) (m : Fin R),
      -(tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int) ≤ C_pub t.val m.val ∧
      C_pub t.val m.val ≤ (tapBMax siteDim basis.effMaxAbsV maxAbsWire : Int))
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap_steer : maxAbsW * maxAbsU ≤ MI_STEER_MAX_DELTA)
    (hprov_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hattack :
      let C_true_row : Nat → Int := fun t => basis.coordTrue wire t srcRow
      let w_true : Nat → Int := fun t =>
        steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW C_true_row t
      ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin d),
        Delta_prov tStar.val jStar.val ≠ steerSlotDelta (w_true tStar.val) (u jStar.val)) :
    let w_pub : Nat → Int := fun t =>
      steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW (fun t' => C_pub t' srcRow.val) t
    countSharedZtPred lt lJ (fun γ zt zj =>
      basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt ∧
      steerDenseEval2DInt lt d Delta_prov zt (steerEw lJ zj) =
      steerRank1DenseInt lt d w_pub u zt (steerEw lJ zj)) ≤
      max (lt + R - 1) (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) ∧
    countSharedZtPred lt lJ (fun γ zt zj =>
      basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt ∧
      steerDenseEval2DInt lt d Delta_prov zt (steerEw lJ zj) =
      steerRank1DenseInt lt d w_pub u zt (steerEw lJ zj)) ≤
      (2 * lt + lJ + R - 1) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by
  dsimp only
  have hR_pos : 1 ≤ R := Nat.pos_of_ne_zero (by intro h0; subst h0; exact Fin.elim0 srcRow)
  let w_pub : Nat → Int := fun t =>
    steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW (fun t' => C_pub t' srcRow.val) t
  have htight :
      countSharedZtPred lt lJ (fun γ zt zj =>
        basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt ∧
        steerDenseEval2DInt lt d Delta_prov zt (steerEw lJ zj) =
        steerRank1DenseInt lt d w_pub u zt (steerEw lJ zj)) ≤
      max (lt + R - 1) (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by
    by_cases htap_forge : ∃ (t' : Fin (2 ^ lt)) (m' : Fin R),
        C_pub t'.val m'.val ≠ basis.coordTrue wire t'.val m'
    · have htap_snd := (tap_unified_soundness_GoldilocksE lt siteDim R maxAbsWire
        basis wire C_pub hcap_tap hbasis hw_wire hpub_tap htap_forge).1
      have hproj := countSharedZtPred_le_of_tap lt lJ
        (fun γ zt zj =>
          basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt ∧
          steerDenseEval2DInt lt d Delta_prov zt (steerEw lJ zj) =
          steerRank1DenseInt lt d w_pub u zt (steerEw lJ zj))
        (fun γ zt => basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt)
        (fun _ _ _ h => h.1)
      rw [GoldilocksE.fieldCard_GoldilocksE] at hproj
      have hmul := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ lJ) htap_snd
      have hpow : ((lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ lt) * (GOLDILOCKS_P ^ 3) ^ lJ =
          (lt + R - 1) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by
        rw [Nat.mul_assoc, ← Nat.pow_add]
      have hmax : lt + R - 1 ≤ max (lt + R - 1) (lt + lJ) := Nat.le_max_left _ _
      have hmono := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ (lt + lJ)) hmax
      exact Nat.le_trans hproj (Nat.le_trans hmul (by rw [hpow]; exact hmono))
    · have hhonest : ∀ (t' : Fin (2 ^ lt)) (m' : Fin R),
          C_pub t'.val m'.val = basis.coordTrue wire t'.val m' := by
        intro t' m'
        by_cases h : C_pub t'.val m'.val = basis.coordTrue wire t'.val m'
        · exact h
        · exact absurd ⟨t', m', h⟩ htap_forge
      rcases hattack with ⟨tStar, jStar, hne_true⟩
      have hw_eq_star :
          w_pub tStar.val =
          steerEvalGate mode (activeFn tStar.val) alpha threshold shift maxAbsW
            (fun t => basis.coordTrue wire t srcRow) tStar.val := by
        apply steer_gate_causal_prefix
        intro t' ht'
        have ht'_lt : t' < 2 ^ lt := Nat.lt_of_le_of_lt ht' tStar.isLt
        exact hhonest ⟨t', ht'_lt⟩ srcRow
      have hforge_steer : ∃ (tS : Fin (2 ^ lt)) (jS : Fin d),
          Delta_prov tS.val jS.val ≠ steerSlotDelta (w_pub tS.val) (u jS.val) := by
        refine ⟨tStar, jStar, ?_⟩
        rw [hw_eq_star]
        exact hne_true
      have h5 : (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by decide
      have hpub_delta_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin d),
          -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ steerSlotDelta (w_pub t.val) (u j.val) ∧
          steerSlotDelta (w_pub t.val) (u j.val) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
        intro t j
        dsimp only [w_pub]
        have hwg := steer_gate_abs_le mode (activeFn t.val) alpha threshold shift maxAbsW
          (fun t' => C_pub t' srcRow.val) t.val halpha
        have hdl := steer_slot_delta_abs_le hwg (hu j) hcap_steer
        omega
      have hsteer_snd := steer_residual_soundness_GoldilocksE lt lJ d hd
        Delta_prov (fun t j => steerSlotDelta (w_pub t) (u j))
        hprov_bd hpub_delta_bd hforge_steer
      have hcongr_steer : ∀ z : Fin (lt + lJ) → GoldilocksE,
          (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
           steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ↔
          (steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
           steerDenseEval2DInt lt d (fun t j => steerSlotDelta (w_pub t) (u j))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) := by
        intro z
        rw [steer_rank1_dense_int_eq_dense2D_int]
      have hsteer_rank1 :
          countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
            steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
              (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
            steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z)
              (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) ≤
          (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
        rw [countTuplePred_congr_iff (lt + lJ) _ _ hcongr_steer]
        exact hsteer_snd
      have hproj := countSharedZtPred_le_of_steer lt lJ
        (fun γ zt zj =>
          basis.lhsInt lt wire γ zt = tapRhsInt lt R C_pub γ zt ∧
          steerDenseEval2DInt lt d Delta_prov zt (steerEw lJ zj) =
          steerRank1DenseInt lt d w_pub u zt (steerEw lJ zj))
        (fun z =>
          steerDenseEval2DInt lt d Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
          steerRank1DenseInt lt d w_pub u (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)))
        (fun _ zt zj h => by
          dsimp only
          rw [vecSplitLeft_vecPrepend, vecSplitRight_vecPrepend]
          exact h.2)
      rw [GoldilocksE.fieldCard_GoldilocksE] at hproj
      have hmul := Nat.mul_le_mul_left (GOLDILOCKS_P ^ 3) hsteer_rank1
      have hpow : (GOLDILOCKS_P ^ 3) * ((lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1)) =
          (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by
        by_cases h0 : lt + lJ = 0
        · rw [h0]; simp
        · have hge1 : 1 ≤ lt + lJ := Nat.pos_of_ne_zero h0
          have hs : (lt + lJ - 1) + 1 = lt + lJ := by omega
          calc
            (GOLDILOCKS_P ^ 3) * ((lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1))
                = (lt + lJ) * ((GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) * (GOLDILOCKS_P ^ 3)) := by
                  rw [← Nat.mul_assoc, Nat.mul_comm (GOLDILOCKS_P ^ 3) (lt + lJ),
                      Nat.mul_assoc, Nat.mul_comm (GOLDILOCKS_P ^ 3) _]
            _   = (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ ((lt + lJ - 1) + 1) := by
                  rw [← Nat.pow_succ (GOLDILOCKS_P ^ 3) (lt + lJ - 1)]
            _   = (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ) := by rw [hs]
      have hmax : lt + lJ ≤ max (lt + R - 1) (lt + lJ) := Nat.le_max_right _ _
      have hmono := Nat.mul_le_mul_right ((GOLDILOCKS_P ^ 3) ^ (lt + lJ)) hmax
      exact Nat.le_trans hproj (Nat.le_trans hmul (by rw [hpow]; exact hmono))
  have hmax_le_union : max (lt + R - 1) (lt + lJ) ≤ 2 * lt + lJ + R - 1 := by omega
  exact ⟨htight, Nat.le_trans htight (Nat.mul_le_mul_right _ hmax_le_union)⟩

/-- **Closed-Loop Honest Completeness (`steer_closed_loop_honest_completeness`)**:
    When the prover honestly computes `C_pub = C_true`, evaluates `w_true`, and injects
    `Delta_true(t, j) = w_true(t) * u(j)`, BOTH the `MI_LINEAR_TAP` check AND the `MI_STEER`
    residual check pass identically for ALL `(γ, z_tap, z_steer)`! -/
theorem steer_closed_loop_honest_completeness
    (lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift : Nat)
    (basis : TapBasisInt R siteDim)
    (srcRow : Fin R)
    (mode : SteerGateMode) (activeFn : Nat → Bool)
    (alpha threshold : Int)
    (wire : Nat → Nat → Int) (u : Nat → Int)
    (hbasis : basis.validBasis)
    (hw_wire : ∀ t : Fin (2 ^ lt), ∀ j, j < siteDim →
      -(maxAbsWire : Int) ≤ wire t.val j ∧ wire t.val j ≤ (maxAbsWire : Int))
    (halpha : -(maxAbsW : Int) ≤ alpha ∧ alpha ≤ (maxAbsW : Int))
    (hu : ∀ j : Fin d, -(maxAbsU : Int) ≤ u j.val ∧ u j.val ≤ (maxAbsU : Int))
    (hcap_steer : maxAbsW * maxAbsU ≤ MI_STEER_MAX_DELTA) :
    let C_honest : Nat → Nat → Int := fun t m =>
      if hm : m < R then basis.coordTrue wire t ⟨m, hm⟩ else 0
    let w_honest : Nat → Int := fun t =>
      steerEvalGate mode (activeFn t) alpha threshold shift maxAbsW (fun t' => C_honest t' srcRow.val) t
    let Delta_honest : Nat → Nat → Int := fun t j => steerSlotDelta (w_honest t) (u j)
    (∀ (t : Fin (2 ^ lt)) (j : Fin d),
      -(MI_STEER_MAX_DELTA : Int) ≤ Delta_honest t.val j.val ∧
      Delta_honest t.val j.val ≤ (MI_STEER_MAX_DELTA : Int)) ∧
    (∀ (γ : GoldilocksE) (z_tap : Fin lt → GoldilocksE) (z_steer : Fin (lt + lJ) → GoldilocksE),
      basis.lhsInt lt wire γ z_tap = tapRhsInt lt R C_honest γ z_tap ∧
      steerDenseEval2DInt lt d Delta_honest (vecSplitRight (a := lJ) (b := lt) z_steer)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer)) =
      steerRank1DenseInt lt d w_honest u (vecSplitRight (a := lJ) (b := lt) z_steer)
        (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z_steer))) := by
  dsimp only
  constructor
  · intro t j
    have hwg := steer_gate_abs_le mode (activeFn t.val) alpha threshold shift maxAbsW
      (fun t' => if hm : srcRow.val < R then basis.coordTrue wire t' ⟨srcRow.val, hm⟩ else 0) t.val halpha
    exact steer_slot_delta_abs_le hwg (hu j) hcap_steer
  · intro γ z_tap z_steer
    constructor
    · cases basis with
      | dense V S_v =>
        dsimp only [TapBasisInt.lhsInt]
        have hcomp := (tap_dense_honest_completeness lt siteDim R S_v maxAbsWire V wire hbasis hw_wire).2 γ z_tap
        rw [hcomp]
        unfold tapRhsInt jspaceRhsInt jspaceRhs
        congr 1; funext m; congr 1; funext x
        simp only [m.isLt, ↓reduceDIte, TapBasisInt.coordTrue]
      | sparse idx =>
        exact (tap_sparse_honest_completeness lt siteDim R maxAbsWire idx wire hw_wire).2 γ z_tap
    · exact steer_residual_honest_completeness_dense lt d _ u _ _

/-! #### Concrete Verified Parameter & Soundness Theorems (`by decide`) -/

/-- Exact closed-loop Read-Modify-Write soundness numerator `2 * lt + lJ + R - 1`. -/
def steerClosedLoopErrorNum (lt lJ R : Nat) : Nat := 2 * lt + lJ + R - 1

/-- **Concrete Llama-3-8B `config8` Closed-Loop Parameters**
    (`d = 4096, lJ = 12, T = 256, lt = 8, R = 130, W = 4`):
    - `4 * MI_STEER_MAX_DELTA < MI_STEER_4LIMB_BOUND` (fits even in 4-limb stream!)
    - `steerClosedLoopErrorNum 8 12 130 = 157`
    - `157 * 2^184 < GOLDILOCKS_P ^ 3` (>184 bits of closed-loop soundness!). -/
theorem steer_llama3_8b_config8_params :
    2 ^ 12 = 4096 ∧
    2 ^ 8 = 256 ∧
    4 ≤ MI_STEER_MAX_SLOTS ∧
    4 * MI_STEER_MAX_DELTA < MI_STEER_4LIMB_BOUND ∧
    2 * (4 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P ∧
    steerClosedLoopErrorNum 8 12 130 = 157 ∧
    157 * 2 ^ 184 < GOLDILOCKS_P ^ 3 := by
  decide

/-- **Concrete 70B-Class Closed-Loop Parameters**
    (`d = 32768, lJ = 15, T = 4096, lt = 12, R = 1024, W = 16`):
    - `16 * MI_STEER_MAX_DELTA = 2^32 < MI_STEER_5LIMB_BOUND`
    - `2 * (16 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P`
    - `steerClosedLoopErrorNum 12 15 1024 = 1062`
    - `1062 * 2^181 < GOLDILOCKS_P ^ 3` (>181 bits of closed-loop soundness!). -/
theorem steer_70b_class_params :
    2 ^ 15 = 32768 ∧
    2 ^ 12 = 4096 ∧
    16 ≤ MI_STEER_MAX_SLOTS ∧
    16 * MI_STEER_MAX_DELTA = 2 ^ 32 ∧
    16 * MI_STEER_MAX_DELTA < MI_STEER_5LIMB_BOUND ∧
    2 * (16 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P ∧
    steerClosedLoopErrorNum 12 15 1024 = 1062 ∧
    1062 * 2 ^ 181 < GOLDILOCKS_P ^ 3 := by
  decide

/-- Multi-slot union-bound soundness numerator across `S` linear tap slots (each `(lt + R - 1)`)
    and `W` activation steering slots (each `(lt + lJ)`). -/
def steerUnionBoundErrorNum (S W lt lJ R : Nat) : Nat :=
  S * (lt + R - 1) + W * (lt + lJ)

/-- **Concrete 70B-Class 256-Slot Closed-Loop Union-Bound Parameters**
    (`d = 32768, lJ = 15, T = 4096, lt = 12, R = 1024, S = 256, W = 256`):
    - `256 ≤ MI_TAP_MAX_SLOTS` and `256 ≤ MI_STEER_MAX_SLOTS`
    - `256 * MI_STEER_MAX_DELTA = 2^36 < MI_STEER_5LIMB_BOUND` (~8x headroom below 5-limb bound!)
    - `2 * (256 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P`
    - `steerUnionBoundErrorNum 256 256 12 15 1024 = 256 * 1035 + 256 * 27 = 271872`
    - `271872 * 2^173 < GOLDILOCKS_P ^ 3` (>173 bits of full 256-slot union-bound soundness!). -/
theorem steer_70b_class_256_slots_params :
    2 ^ 15 = 32768 ∧
    2 ^ 12 = 4096 ∧
    256 ≤ MI_TAP_MAX_SLOTS ∧
    256 ≤ MI_STEER_MAX_SLOTS ∧
    256 * MI_STEER_MAX_DELTA = 2 ^ 36 ∧
    256 * MI_STEER_MAX_DELTA < MI_STEER_5LIMB_BOUND ∧
    2 * (256 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P ∧
    2 * (2 * MI_STEER_4LIMB_BOUND + 256 * MI_STEER_MAX_DELTA) < GOLDILOCKS_P ∧
    steerUnionBoundErrorNum 256 256 12 15 1024 = 271872 ∧
    256 * steerClosedLoopErrorNum 12 15 1024 = 271872 ∧
    271872 * 2 ^ 173 < GOLDILOCKS_P ^ 3 := by
  decide

/-! ### Aeneas-Ready Pure Functional Verifier Specs & Refinement Theorems

Pure total definitions (`steerCheckSpec`, `steerEvalGates`, `steerEvalDelta`, `steerVerifySlot`)
mirroring the locked `FPLS` binary spec and `prover/mi/plan_rounds.h` 1-to-1, with machine-checked
refinement, soundness, and completeness theorems over concrete `GoldilocksE`.
-/

/-- Pure `FPLS` header parameter bundle mirroring the locked 76-byte header. -/
structure SteerSpecParams where
  version : Nat
  layer : Nat
  writeSite : SteerWriteSite
  dim : Nat
  reprKind : SteerReprKind
  nnz : Nat
  gateMode : SteerGateMode
  flags : Nat
  srcTapSlot : Nat
  srcRowIdx : Nat
  tStart : Nat
  tEnd : Nat
  alpha : Int
  shift : Nat
  maxAbsW : Nat
  maxAbsU : Nat
  threshold : Int
  deriving DecidableEq, Repr

/-- **Aeneas Spec 1 (`steerCheckSpec`)**:
    Pure header & causality validator mirroring every locked `FPLS` check in `plan_rounds.h`! -/
def steerCheckSpec (p : SteerSpecParams) (numLayers modelDim seqLen : Nat)
    (activeTaps srcTapLayer : Nat) (srcTapSite : TapSiteId) (srcTapRows : Nat) : Bool :=
  decide (p.version = 1) &&
  decide (p.layer < numLayers) &&
  decide (1 ≤ p.dim) && decide (p.dim ≤ MI_STEER_MAX_DIM) && decide (p.dim = modelDim) &&
  (match p.reprKind with
   | .dense         => decide (p.nnz = p.dim)
   | .sparseIndices => decide (1 ≤ p.nnz) && decide (p.nnz ≤ MI_STEER_MAX_SPARSE) && decide (p.nnz ≤ p.dim)) &&
  decide (p.flags ≤ MI_STEER_FLAG_REPLY_SPAN) &&
  (if p.flags == MI_STEER_FLAG_REPLY_SPAN then
     decide (p.tStart = 0) && decide (p.tEnd = 0)
   else
     decide (p.tStart ≤ p.tEnd) && decide (p.tEnd ≤ seqLen)) &&
  (if p.gateMode.usesTap then
     decide (p.srcTapSlot < activeTaps) &&
     decide (p.srcRowIdx < srcTapRows) &&
     isCausal srcTapLayer srcTapSite p.layer p.writeSite
   else
     decide (p.srcTapSlot = 0) && decide (p.srcRowIdx = 0)) &&
  decide (1 ≤ p.maxAbsW) && decide (p.maxAbsW ≤ MI_STEER_MAX_ABS_W) &&
  decide (1 ≤ p.maxAbsU) && decide (p.maxAbsU ≤ MI_STEER_MAX_ABS_U) &&
  decide (p.maxAbsW * p.maxAbsU ≤ MI_STEER_MAX_DELTA) &&
  decide (-(p.maxAbsW : Int) ≤ p.alpha) && decide (p.alpha ≤ (p.maxAbsW : Int)) &&
  (match p.gateMode with
   | .proportional => decide (p.shift ≤ MI_STEER_MAX_SHIFT)
   | _             => decide (p.shift = 0)) &&
  (if p.gateMode.usesThreshold then true else decide (p.threshold = 0))

/-- Soundness of `steerCheckSpec`: passing guarantees every policy, bound, and causality invariant! -/
theorem steerCheckSpec_sound {p : SteerSpecParams}
    {numLayers modelDim seqLen activeTaps srcTapLayer srcTapRows : Nat}
    {srcTapSite : TapSiteId}
    (h : steerCheckSpec p numLayers modelDim seqLen activeTaps srcTapLayer srcTapSite srcTapRows = true) :
    p.version = 1 ∧
    p.layer < numLayers ∧
    1 ≤ p.dim ∧ p.dim ≤ MI_STEER_MAX_DIM ∧ p.dim = modelDim ∧
    1 ≤ p.maxAbsW ∧ p.maxAbsW ≤ MI_STEER_MAX_ABS_W ∧
    1 ≤ p.maxAbsU ∧ p.maxAbsU ≤ MI_STEER_MAX_ABS_U ∧
    p.maxAbsW * p.maxAbsU ≤ MI_STEER_MAX_DELTA ∧
    (-(p.maxAbsW : Int) ≤ p.alpha ∧ p.alpha ≤ (p.maxAbsW : Int)) ∧
    (p.reprKind = .sparseIndices → 1 ≤ p.nnz ∧ p.nnz ≤ MI_STEER_MAX_SPARSE ∧ p.nnz ≤ p.dim) ∧
    (p.gateMode.usesTap = true →
      p.srcTapSlot < activeTaps ∧ p.srcRowIdx < srcTapRows ∧
      isCausal srcTapLayer srcTapSite p.layer p.writeSite = true) := by
  unfold steerCheckSpec at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hv, hl⟩, hd1⟩, hd2⟩, hdm⟩, hnnz⟩, _⟩, _⟩, htap⟩,
    hw1⟩, hw2⟩, hu1⟩, hu2⟩, hcap⟩, hal1⟩, hal2⟩, _⟩, _⟩
  refine ⟨hv, hl, hd1, hd2, hdm, hw1, hw2, hu1, hu2, hcap, ⟨hal1, hal2⟩, ?_, ?_⟩
  · intro hsp
    rw [hsp] at hnnz
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hnnz
    exact ⟨hnnz.1.1, hnnz.1.2, hnnz.2⟩
  · intro huse
    rw [huse] at htap
    simp only [↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at htap
    exact ⟨htap.1.1, htap.1.2, htap.2⟩

/-- Pure structurally recursive gate-array builder mirroring the exact imperative loop of
    `mi_steer_eval_gates` (including stateful causal prefix latch `trig` for `COND_SPAN_MAX`). -/
def steerEvalGatesAux (p : SteerSpecParams) (reqR reqE tapRows : Nat) (C_pub : Array Int) :
    Nat → Nat → Bool → Array Int → Array Int
  | 0, _, _, acc => acc
  | rem + 1, t, trig, acc =>
    let replySpan := p.flags == MI_STEER_FLAG_REPLY_SPAN
    let active := steerTokenActive replySpan reqR reqE p.tStart p.tEnd t
    let cVal := C_pub.getD (t * tapRows + p.srcRowIdx) 0
    let trig' := trig || decide (cVal > p.threshold)
    let wt : Int :=
      match p.gateMode with
      | .const        => if active then p.alpha else 0
      | .condGt       => if active && decide (cVal > p.threshold) then p.alpha else 0
      | .condLt       => if active && decide (cVal < p.threshold) then p.alpha else 0
      | .condSpanMax  => if active && trig' then p.alpha else 0
      | .proportional => if active then steerClamp p.maxAbsW (steerSymRoundDiv (p.alpha * cVal) p.shift) else 0
    steerEvalGatesAux p reqR reqE tapRows C_pub rem (t + 1) trig' (acc.push wt)

/-- **Aeneas Spec 2 (`steerEvalGates`)**:
    Pure executable `Array Int` gate evaluator over `seqLen` tokens. -/
def steerEvalGates (p : SteerSpecParams) (seqLen reqR reqE tapRows : Nat)
    (C_pub : Array Int) : Array Int :=
  steerEvalGatesAux p reqR reqE tapRows C_pub seqLen 0 false #[]

private theorem steerEvalGatesAux_size (p : SteerSpecParams) (reqR reqE tapRows : Nat)
    (C_pub : Array Int) :
    ∀ (rem t : Nat) (trig : Bool) (acc : Array Int),
      (steerEvalGatesAux p reqR reqE tapRows C_pub rem t trig acc).size = acc.size + rem
  | 0, _, _, acc => by simp [steerEvalGatesAux]
  | rem + 1, t, trig, acc => by
    unfold steerEvalGatesAux
    rw [steerEvalGatesAux_size p reqR reqE tapRows C_pub rem (t + 1) _ (acc.push _), Array.size_push]
    omega

theorem steerEvalGates_size (p : SteerSpecParams) (seqLen reqR reqE tapRows : Nat)
    (C_pub : Array Int) :
    (steerEvalGates p seqLen reqR reqE tapRows C_pub).size = seqLen := by
  unfold steerEvalGates
  rw [steerEvalGatesAux_size]
  simp

/-- Helper: functional invariant relating the imperative `trig` latch to `steerPrefixTriggered`. -/
private theorem steerEvalGatesAux_getElem (p : SteerSpecParams) (reqR reqE tapRows : Nat)
    (C_pub : Array Int) :
    let replySpan := p.flags == MI_STEER_FLAG_REPLY_SPAN
    let C_fn : Nat → Int := fun t => C_pub.getD (t * tapRows + p.srcRowIdx) 0
    ∀ (rem t : Nat) (trig : Bool) (acc : Array Int) (hsz : acc.size = t),
      (∀ k (hk : k < t), acc[k]'(by omega) =
        steerEvalGate p.gateMode (steerTokenActive replySpan reqR reqE p.tStart p.tEnd k)
          p.alpha p.threshold p.shift p.maxAbsW C_fn k) →
      (t = 0 → trig = false) →
      (∀ t', t = t' + 1 → trig = steerPrefixTriggered C_fn p.threshold t') →
      ∀ k (hk : k < t + rem),
        (steerEvalGatesAux p reqR reqE tapRows C_pub rem t trig acc)[k]'(by
          rw [steerEvalGatesAux_size, hsz]; exact hk) =
        steerEvalGate p.gateMode (steerTokenActive replySpan reqR reqE p.tStart p.tEnd k)
          p.alpha p.threshold p.shift p.maxAbsW C_fn k := by
  intro replySpan C_fn rem
  induction rem with
  | zero =>
    intro t trig acc hsz hprev _ _ k hk
    simp only [steerEvalGatesAux]
    exact hprev k (by omega)
  | succ rem ih =>
    intro t trig acc hsz hprev htrig0 htrigS k hk
    unfold steerEvalGatesAux
    dsimp only
    have htrig_next :
        (trig || decide (C_pub.getD (t * tapRows + p.srcRowIdx) 0 > p.threshold)) =
        steerPrefixTriggered C_fn p.threshold t := by
      cases t with
      | zero =>
        rw [htrig0 rfl]
        rfl
      | succ t' =>
        rw [htrigS t' rfl]
        rfl
    let wt : Int :=
      match p.gateMode with
      | .const => if steerTokenActive replySpan reqR reqE p.tStart p.tEnd t then p.alpha else 0
      | .condGt => if steerTokenActive replySpan reqR reqE p.tStart p.tEnd t &&
                      decide (C_pub.getD (t * tapRows + p.srcRowIdx) 0 > p.threshold) then p.alpha else 0
      | .condLt => if steerTokenActive replySpan reqR reqE p.tStart p.tEnd t &&
                      decide (C_pub.getD (t * tapRows + p.srcRowIdx) 0 < p.threshold) then p.alpha else 0
      | .condSpanMax => if steerTokenActive replySpan reqR reqE p.tStart p.tEnd t &&
                           (trig || decide (C_pub.getD (t * tapRows + p.srcRowIdx) 0 > p.threshold)) then p.alpha else 0
      | .proportional => if steerTokenActive replySpan reqR reqE p.tStart p.tEnd t then
                           steerClamp p.maxAbsW (steerSymRoundDiv (p.alpha * C_pub.getD (t * tapRows + p.srcRowIdx) 0) p.shift)
                         else 0
    have hwt_eq : wt =
        steerEvalGate p.gateMode (steerTokenActive replySpan reqR reqE p.tStart p.tEnd t)
          p.alpha p.threshold p.shift p.maxAbsW C_fn t := by
      cases hm : p.gateMode <;> simp only [wt, steerEvalGate, hm, C_fn, htrig_next]
    apply ih (t + 1) _ (acc.push wt) (by rw [Array.size_push, hsz])
    · intro k' hk'
      by_cases hlt : k' < acc.size
      · rw [Array.getElem_push_lt hlt]
        exact hprev k' (by omega)
      · have hkeq : k' = acc.size := by omega
        subst hkeq
        rw [Array.getElem_push_eq]
        have hteq : acc.size = t := hsz
        rw [hteq]
        exact hwt_eq
    · intro h0; omega
    · intro t' ht'
      have heq : t' = t := by omega
      subst heq
      exact htrig_next
    · omega

/-- **Exact Refinement of `steerEvalGates`**:
    Every entry `k < seqLen` of `steerEvalGates` equals the mathematical specification `steerEvalGate`! -/
theorem steerEvalGates_getElem (p : SteerSpecParams) (seqLen reqR reqE tapRows : Nat)
    (C_pub : Array Int) (k : Nat) (hk : k < seqLen) :
    (steerEvalGates p seqLen reqR reqE tapRows C_pub)[k]'(by rw [steerEvalGates_size]; exact hk) =
      steerEvalGate p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd k)
        p.alpha p.threshold p.shift p.maxAbsW (fun t => C_pub.getD (t * tapRows + p.srcRowIdx) 0) k := by
  unfold steerEvalGates
  exact steerEvalGatesAux_getElem p reqR reqE tapRows C_pub seqLen 0 false #[]
    rfl (fun _ hk0 => by omega) (fun _ => rfl) (fun _ h => by omega) k (by omega)

/-- **Aeneas Spec 3 (`steerEvalDelta`)**:
    Pure `GoldilocksE` rank-1 delta evaluation `W_time(zt) * U_feat(ew)` over finite arrays
    for BOTH `DENSE` and `SPARSE_INDICES` steer vectors! -/
def steerEvalDelta (p : SteerSpecParams) (lt : Nat)
    (w : Array Int) (uDense : Array Int)
    (sparseIdx : Array Nat) (sparseVal : Array Int)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) : GoldilocksE :=
  let wTime := mle lt (fun x => intToE (w.getD (boolVecToFin x).val 0)) zt
  let uFeat :=
    match p.reprKind with
    | .dense =>
      sumField (fun j => ew j * intToE (uDense.getD j 0)) p.dim
    | .sparseIndices =>
      sumField (fun i => ew (sparseIdx.getD i 0) * intToE (sparseVal.getD i 0)) p.nnz
  wTime * uFeat

/-- Exact refinement of `steerEvalDelta` on `DENSE` slots. -/
theorem steerEvalDelta_eq_rank1_dense (p : SteerSpecParams) (lt : Nat)
    (w uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (hrepr : p.reprKind = .dense)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerEvalDelta p lt w uDense sparseIdx sparseVal zt ew =
      steerRank1DenseInt lt p.dim (fun t => w.getD t 0) (fun j => uDense.getD j 0) zt ew := by
  unfold steerEvalDelta steerRank1DenseInt steerWTime steerUFeatDense
  rw [hrepr]

/-- Exact refinement of `steerEvalDelta` on `SPARSE_INDICES` slots. -/
theorem steerEvalDelta_eq_rank1_sparse (p : SteerSpecParams) (lt : Nat)
    (w uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (hrepr : p.reprKind = .sparseIndices)
    (hidx_sz : sparseIdx.size = p.nnz)
    (hidx_ok : tapCheckSparseIndices p.dim sparseIdx = true)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    steerEvalDelta p lt w uDense sparseIdx sparseVal zt ew =
      steerRank1SparseInt lt (fun t => w.getD t 0)
        (tapSparseIdxFn sparseIdx hidx_sz hidx_ok) (fun i => sparseVal.getD i.val 0) zt ew := by
  unfold steerEvalDelta steerRank1SparseInt steerWTime steerUFeatSparse
  rw [hrepr]
  dsimp only
  congr 1
  apply sumField_congr
  intro i hi
  have hi_sz : i < sparseIdx.size := by omega
  simp only [hi, ↓reduceDIte, tapSparseIdxFn, Array.getD, hi_sz]
  rfl

/-- **Aeneas Spec 4 (`steerVerifySlot`)**:
    Pure end-to-end single-slot `MI_STEER` verifier combining:
    1. `steerCheckSpec` (all 76-byte `FPLS` header checks + strict causality)
    2. Payload validation (`uDense` range check OR `sparseIdx` strictly-increasing `< dim` + `sparseVal` range check)
    3. Deterministic gate computation `steerEvalGates`
    4. Exact rank-1 multilinear residual check `deltaClaimAtZ == steerEvalDelta ...`. -/
def steerVerifySlot (p : SteerSpecParams)
    (numLayers modelDim lt reqR reqE activeTaps srcTapLayer : Nat)
    (srcTapSite : TapSiteId) (srcTapRows : Nat)
    (C_pub uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (deltaClaimAtZ : GoldilocksE)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) : Bool :=
  let seqLen := 2 ^ lt
  if !steerCheckSpec p numLayers modelDim seqLen activeTaps srcTapLayer srcTapSite srcTapRows then false
  else if p.gateMode.usesTap && (C_pub.size != seqLen * srcTapRows) then false
  else
    let payloadOk :=
      match p.reprKind with
      | .dense =>
        (uDense.size == p.dim) && tapCheckCoordsRange p.maxAbsU uDense
      | .sparseIndices =>
        (sparseIdx.size == p.nnz) && (sparseVal.size == p.nnz) &&
        tapCheckSparseIndices p.dim sparseIdx && tapCheckCoordsRange p.maxAbsU sparseVal
    if !payloadOk then false
    else
      let w := steerEvalGates p seqLen reqR reqE srcTapRows C_pub
      let expected := steerEvalDelta p lt w uDense sparseIdx sparseVal zt ew
      decide (deltaClaimAtZ = expected)

/-- Helper: `countTuplePred` of an identically-false predicate is `0`. -/
private theorem countTuplePred_eq_zero_of_false {E : Type} [FiniteField E] (n : Nat)
    (p : (Fin n → E) → Prop) [DecidablePred p] (hfalse : ∀ z, ¬ p z) :
    countTuplePred n p = 0 := by
  have hle := countTuplePred_mono n (p := p) (q := fun _ => False) (fun z hp => hfalse z hp)
  rw [countTuplePred_false] at hle
  omega

/-- **End-to-End Aeneas Refinement Soundness (`steerVerifySlot_sound_dense_GoldilocksE`)**:
    For ANY `DENSE` steer slot, if the prover's injected residual delta `Delta_prov` disagrees
    with the true deterministic gate-times-vector delta at ANY `(t*, j*)`, then the pure
    executable verifier `steerVerifySlot` accepts AT MOST `(lt + lJ) * (p^3)^(lt + lJ - 1)`
    challenges out of `(p^3)^(lt + lJ)`! -/
theorem steerVerifySlot_sound_dense_GoldilocksE
    (p : SteerSpecParams)
    (numLayers modelDim lt lJ reqR reqE activeTaps srcTapLayer : Nat)
    (srcTapSite : TapSiteId) (srcTapRows : Nat)
    (C_pub uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (Delta_prov : Nat → Nat → Int)
    (hrepr : p.reprKind = .dense)
    (hd : p.dim ≤ 2 ^ lJ)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin p.dim),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hforge :
      let w_true : Nat → Int := fun t =>
        steerEvalGate p.gateMode
          (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
          p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
      ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin p.dim),
        Delta_prov tStar.val jStar.val ≠ steerSlotDelta (w_true tStar.val) (uDense.getD jStar.val 0)) :
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      let zt := vecSplitRight (a := lJ) (b := lt) z
      let ew := steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)
      steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
        C_pub uDense sparseIdx sparseVal
        (steerDenseEval2DInt lt p.dim Delta_prov zt ew) zt ew = true) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  by_cases hpre :
      steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true ∧
      (p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows) ∧
      uDense.size = p.dim ∧
      tapCheckCoordsRange p.maxAbsU uDense = true
  · rcases hpre with ⟨hspec, hcsz, husz, hurng⟩
    have hs := steerCheckSpec_sound hspec
    have hcap : p.maxAbsW * p.maxAbsU ≤ MI_STEER_MAX_DELTA := hs.2.2.2.2.2.2.2.2.2.1
    have halpha := hs.2.2.2.2.2.2.2.2.2.2.1
    let w_arr := steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub
    let w_true : Nat → Int := fun t =>
      steerEvalGate p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
        p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
    have hw_eq : ∀ t : Fin (2 ^ lt), w_arr.getD t.val 0 = w_true t.val := by
      intro t
      have ht : t.val < w_arr.size := by rw [steerEvalGates_size]; exact t.isLt
      simp only [Array.getD, ht, ↓reduceDIte]
      exact steerEvalGates_getElem p (2 ^ lt) reqR reqE srcTapRows C_pub t.val t.isLt
    have h5 : (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by decide
    have htrue_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin p.dim),
        -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ steerSlotDelta (w_true t.val) (uDense.getD j.val 0) ∧
        steerSlotDelta (w_true t.val) (uDense.getD j.val 0) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
      intro t j
      dsimp only [w_true]
      have hwg := steer_gate_abs_le p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t.val)
        p.alpha p.threshold p.shift p.maxAbsW
        (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t.val halpha
      have hug := tapCheckCoordsRange_getD hurng j.val
      have hdl := steer_slot_delta_abs_le hwg hug hcap
      omega
    have hsnd := steer_residual_soundness_GoldilocksE lt lJ p.dim hd
      Delta_prov (fun t j => steerSlotDelta (w_true t) (uDense.getD j 0))
      hprov htrue_bd hforge
    have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
      cases hu_use : p.gateMode.usesTap
      · rfl
      · have := hcsz hu_use
        simp [this]
    have heqv : ∀ z : Fin (lt + lJ) → GoldilocksE,
        (steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
          C_pub uDense sparseIdx sparseVal
          (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)))
          (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) = true) ↔
        (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
         steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_true t) (uDense.getD j 0))
          (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) := by
      intro z
      unfold steerVerifySlot
      simp only [hspec, hnot_cbad, hrepr, husz, hurng, beq_self_eq_true, Bool.and_self,
                 Bool.not_true, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [steerEvalDelta_eq_rank1_dense p lt _ uDense sparseIdx sparseVal hrepr,
          steer_rank1_dense_int_eq_dense2D_int]
      have hcongr_w :
          steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_arr.getD t 0) (uDense.getD j 0))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
          steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_true t) (uDense.getD j 0))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) := by
        unfold steerDenseEval2DInt steerDenseEval2D
        apply sumField_congr
        intro j _
        congr 1; congr 1; funext x
        dsimp only
        rw [hw_eq (boolVecToFin x)]
      change _ = steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_arr.getD t 0) (uDense.getD j 0)) _ _ ↔ _
      rw [hcongr_w]
    rw [countTuplePred_congr_iff (lt + lJ) _ _ heqv]
    exact hsnd
  · have hfalse : ∀ z : Fin (lt + lJ) → GoldilocksE,
        ¬ (steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
            C_pub uDense sparseIdx sparseVal
            (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
              (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) = true) := by
      intro z htrue
      unfold steerVerifySlot at htrue
      have h1 : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true := by
        cases hc : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows
        · simp [hc] at htrue
        · rfl
      have h2 : p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows := by
        intro huse
        by_cases heq : C_pub.size = 2 ^ lt * srcTapRows
        · exact heq
        · have hbne : (C_pub.size != 2 ^ lt * srcTapRows) = true := bne_iff_ne.mpr heq
          simp [h1, huse, hbne] at htrue
      have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
        cases hu_use : p.gateMode.usesTap
        · rfl
        · simp [h2 hu_use]
      have h3 : uDense.size = p.dim := by
        by_cases heq : uDense.size = p.dim
        · exact heq
        · have hbeq : (uDense.size == p.dim) = false := beq_false_of_ne heq
          simp [h1, hnot_cbad, hrepr, hbeq] at htrue
      have h4 : tapCheckCoordsRange p.maxAbsU uDense = true := by
        cases hc : tapCheckCoordsRange p.maxAbsU uDense
        · simp [h1, hnot_cbad, hrepr, h3, hc] at htrue
        · rfl
      exact hpre ⟨h1, h2, h3, h4⟩
    rw [countTuplePred_eq_zero_of_false (lt + lJ) _ hfalse]
    exact Nat.zero_le _

/-- **End-to-End Aeneas Refinement Soundness (`steerVerifySlot_sound_sparse_GoldilocksE`)**:
    Same exact soundness guarantee for `SPARSE_INDICES` steer slots! -/
theorem steerVerifySlot_sound_sparse_GoldilocksE
    (p : SteerSpecParams)
    (numLayers modelDim lt lJ reqR reqE activeTaps srcTapLayer : Nat)
    (srcTapSite : TapSiteId) (srcTapRows : Nat)
    (C_pub uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (Delta_prov : Nat → Nat → Int)
    (hrepr : p.reprKind = .sparseIndices)
    (hd : p.dim ≤ 2 ^ lJ)
    (hprov : ∀ (t : Fin (2 ^ lt)) (j : Fin p.dim),
      -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ Delta_prov t.val j.val ∧
      Delta_prov t.val j.val ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int))
    (hforge : ∀ (hidx_sz : sparseIdx.size = p.nnz) (hidx_ok : tapCheckSparseIndices p.dim sparseIdx = true),
      let w_true : Nat → Int := fun t =>
        steerEvalGate p.gateMode
          (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
          p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
      let u_dense : Nat → Int :=
        steerSparseToDense (tapSparseIdxFn sparseIdx hidx_sz hidx_ok) (fun i => sparseVal.getD i.val 0)
      ∃ (tStar : Fin (2 ^ lt)) (jStar : Fin p.dim),
        Delta_prov tStar.val jStar.val ≠ steerSlotDelta (w_true tStar.val) (u_dense jStar.val)) :
    countTuplePred (lt + lJ) (fun z : Fin (lt + lJ) → GoldilocksE =>
      let zt := vecSplitRight (a := lJ) (b := lt) z
      let ew := steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)
      steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
        C_pub uDense sparseIdx sparseVal
        (steerDenseEval2DInt lt p.dim Delta_prov zt ew) zt ew = true) ≤
      (lt + lJ) * (GOLDILOCKS_P ^ 3) ^ (lt + lJ - 1) := by
  by_cases hpre :
      steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true ∧
      (p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows) ∧
      sparseIdx.size = p.nnz ∧
      sparseVal.size = p.nnz ∧
      tapCheckSparseIndices p.dim sparseIdx = true ∧
      tapCheckCoordsRange p.maxAbsU sparseVal = true
  · rcases hpre with ⟨hspec, hcsz, hisz, hvsz, hiok, hvrng⟩
    have hs := steerCheckSpec_sound hspec
    have hcap : p.maxAbsW * p.maxAbsU ≤ MI_STEER_MAX_DELTA := hs.2.2.2.2.2.2.2.2.2.1
    have halpha := hs.2.2.2.2.2.2.2.2.2.2.1
    let idxFn := tapSparseIdxFn sparseIdx hisz hiok
    let w_arr := steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub
    let w_true : Nat → Int := fun t =>
      steerEvalGate p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
        p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
    let u_dense : Nat → Int := steerSparseToDense idxFn (fun i => sparseVal.getD i.val 0)
    have hw_eq : ∀ t : Fin (2 ^ lt), w_arr.getD t.val 0 = w_true t.val := by
      intro t
      have ht : t.val < w_arr.size := by rw [steerEvalGates_size]; exact t.isLt
      simp only [Array.getD, ht, ↓reduceDIte]
      exact steerEvalGates_getElem p (2 ^ lt) reqR reqE srcTapRows C_pub t.val t.isLt
    have hinj : ∀ i1 i2 : Fin p.nnz, idxFn i1 = idxFn i2 → i1 = i2 := by
      intro i1 i2 heq
      have hval : sparseIdx[i1.val]'(by omega) = sparseIdx[i2.val]'(by omega) := congrArg Fin.val heq
      exact Fin.ext ((tapCheckSparseIndices_sound hiok).2.2 i1.val i2.val (by omega) (by omega) hval)
    have h5 : (MI_STEER_MAX_DELTA : Int) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by decide
    have htrue_bd : ∀ (t : Fin (2 ^ lt)) (j : Fin p.dim),
        -(MI_STEER_RESIDUAL_DIFF_BOUND : Int) ≤ steerSlotDelta (w_true t.val) (u_dense j.val) ∧
        steerSlotDelta (w_true t.val) (u_dense j.val) ≤ (MI_STEER_RESIDUAL_DIFF_BOUND : Int) := by
      intro t j
      dsimp only [w_true, u_dense]
      have hwg := steer_gate_abs_le p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t.val)
        p.alpha p.threshold p.shift p.maxAbsW
        (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t.val halpha
      have hug := steerSparseToDense_abs_le idxFn (fun i => sparseVal.getD i.val 0) hinj
        (fun i => tapCheckCoordsRange_getD hvrng i.val) j.val
      have hdl := steer_slot_delta_abs_le hwg hug hcap
      omega
    have hsnd := steer_residual_soundness_GoldilocksE lt lJ p.dim hd
      Delta_prov (fun t j => steerSlotDelta (w_true t) (u_dense j))
      hprov htrue_bd (hforge hisz hiok)
    have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
      cases hu_use : p.gateMode.usesTap
      · rfl
      · simp [hcsz hu_use]
    have heqv : ∀ z : Fin (lt + lJ) → GoldilocksE,
        (steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
          C_pub uDense sparseIdx sparseVal
          (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)))
          (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) = true) ↔
        (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
         steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_true t) (u_dense j))
          (vecSplitRight (a := lJ) (b := lt) z)
          (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z))) := by
      intro z
      unfold steerVerifySlot
      simp only [hspec, hnot_cbad, hrepr, hisz, hvsz, hiok, hvrng, beq_self_eq_true, Bool.and_self,
                 Bool.not_true, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
      rw [steerEvalDelta_eq_rank1_sparse p lt _ uDense sparseIdx sparseVal hrepr hisz hiok,
          steer_rank1_sparse_int_eq_dense2D_int]
      have hcongr_w :
          steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_arr.getD t 0) (u_dense j))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) =
          steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_true t) (u_dense j))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) := by
        unfold steerDenseEval2DInt steerDenseEval2D
        apply sumField_congr
        intro j _
        congr 1; congr 1; funext x
        dsimp only
        rw [hw_eq (boolVecToFin x)]
      change _ = steerDenseEval2DInt lt p.dim (fun t j => steerSlotDelta (w_arr.getD t 0) (u_dense j)) _ _ ↔ _
      rw [hcongr_w]
    rw [countTuplePred_congr_iff (lt + lJ) _ _ heqv]
    exact hsnd
  · have hfalse : ∀ z : Fin (lt + lJ) → GoldilocksE,
        ¬ (steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
            C_pub uDense sparseIdx sparseVal
            (steerDenseEval2DInt lt p.dim Delta_prov (vecSplitRight (a := lJ) (b := lt) z)
              (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)))
            (vecSplitRight (a := lJ) (b := lt) z)
            (steerEw lJ (vecSplitLeft (a := lJ) (b := lt) z)) = true) := by
      intro z htrue
      unfold steerVerifySlot at htrue
      have h1 : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true := by
        cases hc : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows
        · simp [hc] at htrue
        · rfl
      have h2 : p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows := by
        intro huse
        by_cases heq : C_pub.size = 2 ^ lt * srcTapRows
        · exact heq
        · have hbne : (C_pub.size != 2 ^ lt * srcTapRows) = true := bne_iff_ne.mpr heq
          simp [h1, huse, hbne] at htrue
      have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
        cases hu_use : p.gateMode.usesTap
        · rfl
        · simp [h2 hu_use]
      have h3 : sparseIdx.size = p.nnz := by
        by_cases heq : sparseIdx.size = p.nnz
        · exact heq
        · have hbeq : (sparseIdx.size == p.nnz) = false := beq_false_of_ne heq
          simp [h1, hnot_cbad, hrepr, hbeq] at htrue
      have h4 : sparseVal.size = p.nnz := by
        by_cases heq : sparseVal.size = p.nnz
        · exact heq
        · have hbeq : (sparseVal.size == p.nnz) = false := beq_false_of_ne heq
          simp [h1, hnot_cbad, hrepr, h3, hbeq] at htrue
      have h5 : tapCheckSparseIndices p.dim sparseIdx = true := by
        cases hc : tapCheckSparseIndices p.dim sparseIdx
        · simp [h1, hnot_cbad, hrepr, h3, h4, hc] at htrue
        · rfl
      have h6 : tapCheckCoordsRange p.maxAbsU sparseVal = true := by
        cases hc : tapCheckCoordsRange p.maxAbsU sparseVal
        · simp [h1, hnot_cbad, hrepr, h3, h4, h5, hc] at htrue
        · rfl
      exact hpre ⟨h1, h2, h3, h4, h5, h6⟩
    rw [countTuplePred_eq_zero_of_false (lt + lJ) _ hfalse]
    exact Nat.zero_le _

/-- **End-to-End Aeneas Refinement Completeness (`steerVerifySlot_complete_dense`)**:
    For an honest `DENSE` steer slot, `steerVerifySlot` returns `true` for ALL `(zt, ew)`. -/
theorem steerVerifySlot_complete_dense
    (p : SteerSpecParams)
    (numLayers modelDim lt reqR reqE activeTaps srcTapLayer : Nat)
    (srcTapSite : TapSiteId) (srcTapRows : Nat)
    (C_pub uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (hspec : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true)
    (hrepr : p.reprKind = .dense)
    (hcsz : p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows)
    (husz : uDense.size = p.dim)
    (hurng : tapCheckCoordsRange p.maxAbsU uDense = true)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    let w_true : Nat → Int := fun t =>
      steerEvalGate p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
        p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
    let Delta_honest : Nat → Nat → Int := fun t j => steerSlotDelta (w_true t) (uDense.getD j 0)
    steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
      C_pub uDense sparseIdx sparseVal
      (steerDenseEval2DInt lt p.dim Delta_honest zt ew) zt ew = true := by
  dsimp only
  have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
    cases hu_use : p.gateMode.usesTap
    · rfl
    · simp [hcsz hu_use]
  unfold steerVerifySlot
  simp only [hspec, hnot_cbad, hrepr, husz, hurng, beq_self_eq_true, Bool.and_self,
             Bool.not_true, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
  rw [steerEvalDelta_eq_rank1_dense p lt _ uDense sparseIdx sparseVal hrepr,
      steer_rank1_dense_int_eq_dense2D_int]
  unfold steerDenseEval2DInt steerDenseEval2D
  apply sumField_congr
  intro j _
  congr 1; congr 1; funext x
  dsimp only
  have ht : (boolVecToFin x).val < (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub).size := by
    rw [steerEvalGates_size]; exact (boolVecToFin x).isLt
  have hget : (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub).getD (boolVecToFin x).val 0 =
      (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub)[(boolVecToFin x).val]'ht := by
    simp [Array.getD, ht]
  rw [hget, steerEvalGates_getElem p (2 ^ lt) reqR reqE srcTapRows C_pub (boolVecToFin x).val (boolVecToFin x).isLt]

/-- **End-to-End Aeneas Refinement Completeness (`steerVerifySlot_complete_sparse`)**:
    For an honest `SPARSE_INDICES` steer slot, `steerVerifySlot` returns `true` for ALL `(zt, ew)`. -/
theorem steerVerifySlot_complete_sparse
    (p : SteerSpecParams)
    (numLayers modelDim lt reqR reqE activeTaps srcTapLayer : Nat)
    (srcTapSite : TapSiteId) (srcTapRows : Nat)
    (C_pub uDense : Array Int) (sparseIdx : Array Nat) (sparseVal : Array Int)
    (hspec : steerCheckSpec p numLayers modelDim (2 ^ lt) activeTaps srcTapLayer srcTapSite srcTapRows = true)
    (hrepr : p.reprKind = .sparseIndices)
    (hcsz : p.gateMode.usesTap = true → C_pub.size = 2 ^ lt * srcTapRows)
    (hisz : sparseIdx.size = p.nnz)
    (hvsz : sparseVal.size = p.nnz)
    (hiok : tapCheckSparseIndices p.dim sparseIdx = true)
    (hvrng : tapCheckCoordsRange p.maxAbsU sparseVal = true)
    (zt : Fin lt → GoldilocksE) (ew : Nat → GoldilocksE) :
    let w_true : Nat → Int := fun t =>
      steerEvalGate p.gateMode
        (steerTokenActive (p.flags == MI_STEER_FLAG_REPLY_SPAN) reqR reqE p.tStart p.tEnd t)
        p.alpha p.threshold p.shift p.maxAbsW (fun t' => C_pub.getD (t' * srcTapRows + p.srcRowIdx) 0) t
    let u_dense : Nat → Int :=
      steerSparseToDense (tapSparseIdxFn sparseIdx hisz hiok) (fun i => sparseVal.getD i.val 0)
    let Delta_honest : Nat → Nat → Int := fun t j => steerSlotDelta (w_true t) (u_dense j)
    steerVerifySlot p numLayers modelDim lt reqR reqE activeTaps srcTapLayer srcTapSite srcTapRows
      C_pub uDense sparseIdx sparseVal
      (steerDenseEval2DInt lt p.dim Delta_honest zt ew) zt ew = true := by
  dsimp only
  have hnot_cbad : (p.gateMode.usesTap && (C_pub.size != 2 ^ lt * srcTapRows)) = false := by
    cases hu_use : p.gateMode.usesTap
    · rfl
    · simp [hcsz hu_use]
  unfold steerVerifySlot
  simp only [hspec, hnot_cbad, hrepr, hisz, hvsz, hiok, hvrng, beq_self_eq_true, Bool.and_self,
             Bool.not_true, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq]
  rw [steerEvalDelta_eq_rank1_sparse p lt _ uDense sparseIdx sparseVal hrepr hisz hiok,
      steer_rank1_sparse_int_eq_dense2D_int]
  unfold steerDenseEval2DInt steerDenseEval2D
  apply sumField_congr
  intro j _
  congr 1; congr 1; funext x
  dsimp only
  have ht : (boolVecToFin x).val < (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub).size := by
    rw [steerEvalGates_size]; exact (boolVecToFin x).isLt
  have hget : (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub).getD (boolVecToFin x).val 0 =
      (steerEvalGates p (2 ^ lt) reqR reqE srcTapRows C_pub)[(boolVecToFin x).val]'ht := by
    simp [Array.getD, ht]
  rw [hget, steerEvalGates_getElem p (2 ^ lt) reqR reqE srcTapRows C_pub (boolVecToFin x).val (boolVecToFin x).isLt]

end MIBank
