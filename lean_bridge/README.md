# `SNARKLensBridge` (`FlashProve/lean_bridge/`)

Formal Lean 4 (`v4.29.1`) bridge linking FlashProve's upstream soundness mechanization (`../lean`, package `verifiableInference`) and SNARKLens's MI soundness mechanization (`../lean_mi`, package `snarklens`) for:

1. **Non-ZK (`non_zk 1`) policy, zero-salt tag coding, zero-blinding RS accounting, and 2-domino anchor-only compiler soundness** (`SNARKLensBridge/NonZk/{Params,ZeroSaltCoding,ZeroBlindingRS,AnchorOnlySound}.lean`), plus the adversarial negative theorem `nonzk_not_index_private` (`¬ ZKCP.HasIndexPrivacy`).
2. **Closure of upstream `FlashProve/lean/GAPS.md` §70(c)** via exact oracle-kind-split raw hash-query bounds (`qVerOfFilesSplit Z` / `qVerInScope = 1,623,938,924 ≈ 2^{30.60}`) and tight $M$-request batch soundness (`SNARKLensBridge/Batch/{VerifierQueryBound,BatchMSound}.lean`).
3. **100% public-theorem axiom audit & concrete non-vacuity witnesses** (`SNARKLensBridge/AxiomAudit.lean`): strictly `[propext, Classical.choice, Quot.sound]`, zero `sorry`, zero custom axioms, zero `native_decide`/`Lean.ofReduceBool`.

## Building & Checking

```bash
cd FlashProve/lean_bridge
lake exe cache get          # fetch prebuilt Mathlib .oleans
lake build SNARKLensBridge  # 0 errors, 0 warnings
lake env leanchecker SNARKLensBridge
```

### ARM64 (`aarch64`) First-Time Upstream Dependency Build Note

`lakefile.toml` passes `moreLeanArgs = ["--tstack=131072"]` for `SNARKLensBridge`. However, Lake does **not** forward a downstream package's `moreLeanArgs` when compiling upstream `../lean` modules. On Linux `aarch64` (8 MiB default pthread stack), building upstream `OnBytes.TypedOracleCompiler.Slice.EntryRunAny` from scratch requires a larger worker thread stack (`--tstack=131072`). If building `../lean` from a cold checkout on ARM64, either:
- prebuild `../lean` first with `LEAN_OPTS="--tstack=131072"` (or a `lean` wrapper injecting `--tstack=131072`), or
- pass `--tstack=131072` via a local `LEAN_SYSROOT` shim wrapper.

Once `../lean/.lake/build/` is populated, standard `lake build SNARKLensBridge` succeeds directly without any wrapper.
