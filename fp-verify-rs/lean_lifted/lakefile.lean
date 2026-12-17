import Lake
open Lake DSL

package «fp_verify_lifted» where
  leanOptions := #[
    ⟨`weak.linter.dupNamespace, false⟩
  ]

-- Point to a local checkout of Aeneas Lean 4 standard library (v4.29.1)
require aeneas from "./vendor/aeneas-lean"

@[default_target]
lean_lib «FpCore» where
  srcDir := "Generated"
  roots := #[`FpCore.Types, `FpCore.Funs]
  weakLeanArgs := #["--tstack=65536"]
