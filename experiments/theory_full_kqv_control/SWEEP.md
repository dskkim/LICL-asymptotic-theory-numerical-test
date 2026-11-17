# Bias-free full KQV matched sweep, authorized 2026-11-17

## Data / Model / Objective

32 jobs: n=450,630,900,1080 (tau=.5,.7,1,1.2), B=2 pools and R=4 datasets per point. d30,k15,ell3270,sigma.3. Read the existing affine study's exact cached training and evaluation contexts; assert G/q/y fingerprints and evaluation hashes. Pool-level ensembles never mix pools. Init seed301 is fixed across datasets, pool and dataset seeds remain those in the original cache. This is calibration, not an untouched final test.

Model: original paper theoretical block Z + VZ(KZ)^T(QZ)/ell, selected query-label output. No biases or learned readout. Q,K,V are 31x31 (2883 nominal parameters). In the stored convention Q,K are transposed relative to column-token notation. Query-label Q row and unused output rows of V have exact zero optima under positive L2 and are eliminated; all components of the selected V row remain free. This does not impose the Gamma-reduction symmetry constraint. Raw full Q,K,V are saved.

Loss: mean training MSE + 1e-6/2*(||Q||_F^2+||K||_F^2+||V||_F^2). Conditional V exact solve; full-batch L-BFGS followed by alternating exact ridge-SVD Q/K solves with predictor-preserving factor balancing. If necessary, a bounded 180-second trust-krylov continuation plus block solves. No Gamma optimum initializes or trains KQV. Reduced ridge and affine full results are read-only controls, with separately labeled regularization conventions. Dimensions/scaling/initialization differ from affine full, so this is not a causal bias-only ablation.

## Acceptance and safety

Existing acceptance unchanged: relative full gradient<1e-3, two seeded relative1e-3 perturbations, relative objective difference<1e-7, prediction RMS<1e-3 on both splits. Strict RMS1e-5 recorded separately. Block target1e-6 is an optimization target, not a relaxed acceptance criterion. No peak-based optimizer or parameter selection.

Existing n630,p0,r0 is reused only after checking train/eval hashes, recomputing full gradients and both perturbation comparisons. All other jobs start seed301. A failed certificate is preserved and skipped on a repeated invocation pending diagnosis; unfinished phases resume their last Q/K checkpoint, with conditional V recomputed. L-BFGS curvature memory is restarted, not restored. Checkpoints are atomic and written periodically. Per phase bounded; no infinite retries. Exceptions are saved per job and independent jobs continue. A process lock prevents duplicate sweeps. Numerical criteria never relaxed.

Two low-priority workers: sweep CPU6,7 and affine representative diagnosis CPU4,5; BLAS/OpenMP one thread set before imports. They still share physical memory/cache. Affine diagnosis is one saved n990,p0,r0 checkpoint: finite-difference Hessian validation, spectral conditioning and diagonal scaling analysis, then <=600 seconds L-BFGS plus existing certificate budget. It does not overwrite previous checkpoints or accepted/failed markers, nor automatically retrain all five failures. The new sweep never waits for this diagnosis.

## Commands / outputs

- `.venv/Scripts/python.exe -B -u experiments/theory_full_kqv_control/sweep.py`
- `.venv/Scripts/python.exe -B experiments/theory_full_kqv_control/report_sweep.py`
- `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/diagnose_tau110.py`

Sweep: runs/theory_full_kqv_sweep_v1. Diagnosis: runs/stationary_full_sweep_v4/tau110_diagnosis_20261117. Each complete tau writes tau_N_complete.json. Comparison CSV and PNG/PDF: results/{tables,figures}/theory_full_kqv_sweep_v1. Reports require complete B2/R4 ensembles; omitted failed models are not missing at random. E1 with denominator R satisfies EQ=E0+E1; R/(R-1) corrected E1 and corresponding E0 saved separately. B2 is descriptive only; no population CI claimed. Partial results do not prove absence of peaks.

## Validation performed before launch

Original literal forward and full/conditional directional-gradient validation re-run. Small actual-input block solve decreases loss; full QKV checkpoint roundtrip checked; conditional Hessian-vector finite difference relative error 2.69e-7; finite-ensemble identity verified. Results saved at runs/theory_full_kqv_sweep_validation. No new dependencies installed. Existing single-dataset convergence certificate is not assumed to generalize to 32 datasets.
