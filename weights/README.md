# Model weights

Model weights are not included. Inference and evaluation require compatible
Stage-1 and Stage-2 exported bundles and adjacent `<weight>.json` sidecars.
The sidecar must contain a `sha256` field matching the weight file; the loader
verifies this hash and loads tensors strictly. The supplied sidecars identify
specific bundles by hash. Use a matching sidecar for each bundle you supply
and verify that its embedded configuration is suitable for the intended
evaluation. The Stage-1 weights must match the frozen localizer in Stage-2.

Native training checkpoints are not inference bundles. This repository does
not currently include a native-checkpoint export utility.
