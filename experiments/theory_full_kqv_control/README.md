# Bias-free full KQV: theory block control

Authorized single-dataset pilot, 2026-11-16. Existing affine full sweep is untouched.

## Data / Model / Objective

Matched cached n630/pool0/dataset0, d30,k15,ell3270,sigma0.3; same4096 ICL/IDG contexts and hashes. Q,K,V each31x31. Paper column convention: A=Z+(1/ell)VZ(KZ)^T(QZ), prediction=A[30,-1]. Code stores Q and K transposed relative to this column convention. No projection bias, no learned readout, no output bias, no value-input symmetry constraint. Query label is zero, so residual contributes zero to selected output.

All2883 nominal factor parameters belong to the original block. Only V's last row affects selected output; the other930 V entries are analytically minimized to zero under positive factor L2. The31 Q entries multiplying zero query label are also zero. No constraint is imposed on the31 entries in V's final row. This eliminates unobservable parameters, not the v21 feature. Explicit full matrices are saved in every checkpoint.

Objective: MSE + lambda_NN/2*(||Q||F^2+||K||F^2+||V||F^2), lambda_NN=1e-6. This matches the FORM of existing factor-L2, not its effective regularization: scale1/ell, hidden31 vs30, no affine bias/readout, and initialization differ. It also does not equal Gamma-ridge3e-5. Thus this is a theory-block pilot, not a one-variable causal ablation.

## Optimizer and verification

Conditional exact31-dimensional ridge solve for V's last row; optimize actual Q,K factors by full-batch L-BFGS-B (variable projection). No Gamma optimum used in initialization/updates. Initial Q,K independent Gaussian with sd1/sqrt31, seed301. Float64 optimizer on original float32 cached G/q. CPUs6,7, oneBLASthread, low priority; existing extension uses4,5.

Small-input forward comparison to literal paper block and full/conditional directional derivative tests are in validate(). Positive factor-L2 makes inactive factor rows' exact zero solution legitimate. Initial3000 iteration pilot archived; continuation capped240sec, 30000iterations. Checkpoint resume uses saved x. Certificate runs only when relative gradient<1e-3, with two seeded relative1e-3 perturbations, <=90sec each. Require both perturbed gradients<1e-3, relative objective change<1e-7 and ICL/IDG RMS<1e-3; no threshold relaxation. If initial gradient fails, no certification claim.

Checkpoint and output: runs/theory_full_kqv_control_v1 (not Git). latest.npz contains Q,K,V, predictions and train hash; config.json has evaluation hashes. result.json compares single-dataset train/ICL/IDG MSE to accepted affine full and same-data Gamma ridge. One dataset cannot estimate E1. No ensemble expansion authorized.

Run from project root: `.venv/Scripts/python.exe -B -u experiments/theory_full_kqv_control/pilot.py`. Existing checkpoint resumes; archive results before a deliberate repeat. Graphs and compact results are exported with report.py.

## Pilot outcome

Initial3000 steps24.86s, then30000 steps85.94s. Relative gradient0.03690 >1e-3: NOT certified; perturbation tests not invoked. Train MSE2.675e-7, IDG MSE0.52142, ICL MSE7.52517. These are provisional single-dataset errors, not E1. At continuation throughput ~349updates/s, optimizer cost is low, but convergence time remains unknown. Last-window prediction drift is not a certificate. Future refinement should target curvature/conditioning on this checkpoint before ensemble expansion.
