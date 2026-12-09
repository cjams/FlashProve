# StarkLens Lean 4 & `fp-verify-rs` Handoff Status

**Paused date:** 2026-12-08  
**Branch:** `non-zk-assured` (in `/home/cjams/dev/legilimen/FlashProve/`, strictly local commits, not pushed; `gb10-port` and upstream `FlashProve/lean/` untouched).

This note captures the exact verified state of the Lean 4 formalization (`lean_mi/`, `lean_bridge/`) and pure-safe Rust verifier (`fp-verify-rs/`) so work can resume cleanly later (deferred to follow-on work beyond the current paper).

---

## Completed & Independently Audited Milestones

| Phase | Scope | Commit (`non-zk-assured`) | Independent Audit & Verification |
|---|---|---|---|
| **Phase 0** | Aeneas + Charon Spike on `aarch64-linux` | *(scratch)* | **GO (4/4 PASS)** — static `aeneas nightly-2026.12.08-0a8562f`, `charon 3f69bd9f`, `rustc nightly-2026-11-25`, `Aeneas.Std` pinned at `v4.29.1` (`f142ece2`); pure `u64` 4-half `mul_hi` compiles to single ARM64 `umulh` (`1.000x` vs `u128`). |
| **Phase 1** | Exact Limb-INT8 Formalization (`lean_mi/StarkLens/LimbInt8.lean`) | `8469d9e7` | **UNCONDITIONAL PASS** — 2,754 LOC, 90 source thms, 7 sharp boundary counterexamples, full end-to-end `Int64 -> splitBitwise -> toInt8 -> RedTree/stride32 -> recombineI64` + real PTX `__shfl_down_sync`. Verified across **5/5 independent kernels** (`v4.29.1`, `leanchecker`, `lean4lean`, `nanoda_powguard`, `v4.30.0`). |
| **Phase 2** | Non-ZK Soundness + Tight Batch-$M$ & `GAPS.md` §70(c) Closure (`lean_bridge/StarkLensBridge/{NonZk,Batch}/`) | `709d4720` | **UNCONDITIONAL PASS** — Proves `non_zk 1` anchor-only soundness + 1-query privacy distinguisher; closes upstream `GAPS.md` §70(c) via oracle-kind-split query bound (`qVerOfFilesSplit = 1,623,938,924 ≈ 2^{30.60}`, 10.62× tighter than unsplit, 29.40 bits tighter than `2^{60}`); finite-digest `Iop.Dig 256` contrapositive collision extraction. 131/131 axioms standard; 207,704 decls verified by Rust `nanoda_bin`. |
| **Phase 3** | Tier C1 Mechanical Linkage into Upstream `FlashProve/lean/` (`lean_bridge/StarkLensBridge/Link/`) | `709d4720` | **UNCONDITIONAL PASS** (after re-audit) — 5 modules (`FieldIso`, `TranscriptBinding`, `LimbRanges`, `GGroupWire`, `SoundStarkLens`), 3,204 LOC, 154 public thms (285/285 total in `StarkLensBridge` strictly `[propext, Classical.choice, Quot.sound]`). Exact 16-byte BLAKE2b `HashLabel`, coupled joint-experiment `PMF` measure union bound (`sound_of_verify_starklens_coupled`), direct upstream `IntegerTransformer` attention proofs, closed-loop causal CAST. 13/13 `leanchecker`, **208,934 decls** verified in `nanoda_powguard`. |
| **Phase 4a–4d** | Full Pure-Safe `#![no_std]` Rust Verifier + CLI + Aeneas Lift (`fp-verify-rs/`) | `99995779` | **UNCONDITIONAL PASS** (all 4 slices audited; Phase 4d re-audited clean after 22/22 findings fixed) — `fp-core` is 100% `#![no_std] + alloc`, `#![forbid(unsafe_code)]`, 0 external deps, 0 `unsafe`/`unwrap`/`unwrap_or`/`expect`/`panic!`/`HashMap`/`BTreeMap`. **54/54** workspace tests + **10/10** live archived Llama-3-8B proofs (`YES`) + all live tamper/PoC probes match C++ `bin/cp_verify` 100%. **Byte-for-byte zero-drift Aeneas lift** of **2,625 / 2,625** transparent functions (**168,925** Lean `v4.29.1` lines, 0 external axioms, `lake build FpCore` clean, `#print axioms fp_core.layers.verify.verify_proof_pure` = `[propext, Classical.choice, Quot.sound]`). |

---

## Where to Resume Later

1. **Phase 5 — Full Aeneas Rust <-> Lean 4 Equivalence Proof (`fp-verify-rs/lean_lifted/Proofs/`):**
   - Adopt the `arXiv:2605.30106` workflow: start with a shared `Proofs/Prelude.lean` (reusable `@[step]`/`@[progress]`/`@[simp]` monad inversion, `SliceReader`, and `i128` `nlinarith` lemmas), then split into an Architect + parallel Prover fan-out bottom-up (`field`, `hash`, `code`, `tree`, `chain` -> `params`, `key_stage` -> `iop/*`, `mi/*` -> `layers/*` -> `verify_proof_pure` linked into `StarkLensBridge.sound_of_verify_starklens_coupled`).
   - Keep axioms strictly `[propext, Classical.choice, Quot.sound]` (no `bv_decide` / `native_decide`) and verify with `leanchecker` + `nanoda_powguard`.
2. **Optional Phase 4e — Parallel `fp-cli` Performance Parity (or WASM Build):**
   - Current single-threaded `--serial` `fp-cli` runs in ~19–20 s on GB10 (vs. ~4.2–4.6 s multi-threaded OpenMP C++). Adding a thin auditable `rayon` chunk runner in `fp-cli` (keeping `--serial` 100% lifted) should reach ~3.5–4.2 s parity.
   - Because `fp-core` is `#![no_std] + alloc` with 0 external deps, it is also directly compilable to `wasm32-unknown-unknown` for client-side browser verification.
3. **Minor Cleanups Deferred to Next Pass:**
   - `lean_mi/StarkLens/Steer.lean:122`: align `MI_STEER_HASH_SPEC` constant from `0x5354455200000001` to actual C++/Rust/bridge value `0x534c53540001` (`"SLST\0\1"`).
   - `integrations/vllm/integer_model/integer_model/_int_gemm.py:220-251, 299-307, 452-468`: add defensive range checks on `bias` and `split_to_2limb` (`32640..32767` silently wraps; Phase 1 review `F4`).
   - `fp-verify-rs/lean_lifted/lakefile.lean` and `fp-verify-rs/scripts/lift_aeneas.sh`: vendor or parameterize scratch paths (`aeneas-bin`, `aeneas-lean-v4291`) before public release.
   - `fp-core/src/configure.rs` (Phase 4d `INFO-2`, non-blocking): optionally tighten ZK-mode multi-batch privacy bound `max(one_time, link_further) + batches * a_batch` + ranges mask-room + `range_check_bits` if multi-batch ZK commitments are deployed.
   - Note for ARM64 kernel checks: always use `nanoda_powguard/target/release/nanoda_bin` (not pristine `nanoda_lib`) whenever `StarkLens.GoldilocksField` is in the DAG, and pass `--tstack=65536` (`FpCore`) / `--tstack=131072` (`EntryRunAny`).
