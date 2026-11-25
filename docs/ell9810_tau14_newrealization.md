# Tau 1.4 independent realization and frozen diagnosis

2026-11-25 user requested original training left intact and a new realization.
Run ell9810_tau14_newrealization_v1 computes exactly n1260/pool3/dataset4.
Same pool, original initialization301, independent training dataset seed2256004,
byte-identical parent evaluation contexts. Affine KQV plus direct Gamma ridge.
This is one diagnostic realization, not a substitute for the unconverged dataset1,
and is not included in the original B4R4 or B6 ensemble curves. No E1 from one model.
Convergence criteria and 7200 active seconds cap unchanged, original wall deadline.
Uses CPU2/3 BLAS1 below-normal priority; existing workers unmodified. Shared CPU/memory
contention remains possible. Original full-model seeds/regularization unchanged.
Before training, evaluates a frozen copy of the old 7200-second endpoint: splits
conditional/free gradient norms, directional finite differences and five-iteration
L-BFGS-B probe with optimizer return message. Does not write the old checkpoint.
Command: `.venv/Scripts/python.exe -B -u scripts/diagnose_tau14_and_newrealization.py`.
See run status.json, frozen_diagnosis/result.json, provenance.json, affine_full job.
