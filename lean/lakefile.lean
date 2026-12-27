import Lake
open Lake DSL

package «jepa_lossy_multimodal_formal» where
  leanOptions := #[⟨`warningAsError, true⟩]

@[default_target]
lean_lib «LossyMultimodalStatement» where

@[default_target]
lean_lib «LossyMultimodalProof» where
