import Lake
open Lake DSL

package «fp_verify_lifted» where
  packagesDir := "/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/aeneas_spike/aeneas-lean-v4291/.lake/packages"
  leanOptions := #[
    ⟨`weak.linter.dupNamespace, false⟩
  ]

require aeneas from "/home/cjams/.gemini/antigravity/brain/da0dbd17-2df5-4717-a661-efe79a227e5d/scratch/aeneas_spike/aeneas-lean-v4291"

@[default_target]
lean_lib «FpCore» where
  srcDir := "Generated"
  roots := #[`FpCore.Types, `FpCore.Funs]
  weakLeanArgs := #["--tstack=65536"]
