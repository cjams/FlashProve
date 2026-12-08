#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CRATE_DIR="${ROOT_DIR}/crates/fp-core"
OUT_DIR="${ROOT_DIR}/lean_lifted/Generated/FpCore"
SCRATCH_DIR="${SCRATCH_DIR:-/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/fp_verify_rs}"
AENEAS_BIN="${AENEAS_BIN:-/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/aeneas_spike/aeneas-bin}"
RUST_NIGHTLY_BIN="${RUST_NIGHTLY_BIN:-${HOME}/.rustup/toolchains/nightly-2026-11-25-aarch64-unknown-linux-gnu/bin}"

mkdir -p "${OUT_DIR}" "${SCRATCH_DIR}"
LLBC_FILE="${SCRATCH_DIR}/fp_core.llbc"

echo "[1/3] Running charon on fp-core (no_std, debug feature OFF)..."
(
  cd "${CRATE_DIR}"
  PATH="${AENEAS_BIN}:${RUST_NIGHTLY_BIN}:${PATH}" \
    charon cargo --preset=aeneas --dest-file "${LLBC_FILE}" -- --no-default-features
)

echo "[2/3] Running aeneas -> ${OUT_DIR}..."
rm -f "${OUT_DIR}/Types.lean" "${OUT_DIR}/Funs.lean" "${OUT_DIR}/FunsExternal_Template.lean" "${OUT_DIR}/TypesExternal_Template.lean"
"${AENEAS_BIN}/aeneas" \
  -backend lean \
  -use-lean-modules false \
  -split-files \
  -max-heartbeats 200000 \
  -dest "${OUT_DIR}" \
  "${LLBC_FILE}"

if [[ -f "${OUT_DIR}/FunsExternal_Template.lean" || -f "${OUT_DIR}/TypesExternal_Template.lean" ]]; then
  echo "ERROR: External axiom template generated! fp-core must lift with ZERO external axioms." >&2
  ls -la "${OUT_DIR}" >&2
  exit 1
fi

echo "[3/3] Applying Lean v4.29.1 compatibility filter..."
sed -i 's/^set_option linter.internalConstructors false/-- [v4.29.1 compat] &/' \
  "${OUT_DIR}/Types.lean" "${OUT_DIR}/Funs.lean"
if grep -q 'core\.cmp\.PartialEq\.ne\.trait_default' "${OUT_DIR}/Funs.lean"; then
  python3 - "${OUT_DIR}/Funs.lean" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p).read()
compat = (
    "-- [v4.29.1 compat] Aeneas 0a8562f trait_default def for Aeneas.Std f142ece2:\n"
    "@[trait_default]\n"
    "def Aeneas.Std.core.cmp.PartialEq.ne.trait_default {Self Rhs : Type _}\n"
    "  (inst : Aeneas.Std.core.cmp.PartialEq Self Rhs) (self : Self) (other : Rhs)\n"
    "  : Aeneas.Std.Result Bool :=\n"
    "  Aeneas.Std.core.cmp.PartialEq.ne.default inst.eq self other\n\n"
)
s = s.replace("open Aeneas Aeneas.Std Result ControlFlow Error\n", compat + "open Aeneas Aeneas.Std Result ControlFlow Error\n", 1)
open(p, "w").write(s)
PYEOF
fi

echo "Lift succeeded cleanly:"
wc -l "${OUT_DIR}/Types.lean" "${OUT_DIR}/Funs.lean"
