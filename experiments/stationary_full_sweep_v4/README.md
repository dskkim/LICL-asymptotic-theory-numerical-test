# Stationary full KQV fluctuation sweep v4

Authorized 2026-11-12. Fixed d=30, k=15, ell=3270, sigma=.3; factor-L2 lambda_NN=1e-6. Original unconstrained K,Q,V and readout/bias, 2911 coordinates. Objective: mean MSE + lambda_NN/2 sum(theta_active^2). The separately solved Gamma reference uses mean MSE + (3e-5/d) ||Gamma||². These are different penalties.

## Execution

From the project directory:

```powershell
.venv/Scripts/python.exe -B experiments/stationary_full_sweep_v4/scripts/validate.py
.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/run.py pilot
.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/run.py main
.venv/Scripts/python.exe -B experiments/stationary_full_sweep_v4/scripts/report.py
```

Main requires successful pilot and is launched only after measured cost review. One hidden detached worker, two CPU logical processors 4,5 at below-normal priority; existing softmax remains untouched and is allowed all eight logical processors, so physical CPU contention remains and is included in observed timing. OS lock prevents duplicates. No scheduler and no infinite restart. Compute stops November 15 14:00 KST, leaving four hours before the requested output deadline. Accepted models skip on resume. Factor checkpoints are saved every five variable-projection iterations / each Newton iteration. L-BFGS curvature history is rebuilt on resume: numerical continuation, not bitwise replay. The deadline is checked at conditional objective evaluations. At most the last checkpoint interval may be recomputed after interruption.

## Design

Pilot audits existing seed301 endpoints at tau .5,.7,1 without training and fits three independent seed302 endpoints, including tau1. Init differences use exactly the same dataset and evaluation contexts. Main fixed seven tau points .45,.50,.55,.70,.95,1,1.05; staged complete blocks B2/R4, B4/R4, B8/R4, B8/R8. The target 448 models is conditional on measured time, not guaranteed. No hyperparameter or peak-based selection. Additional tau and architecture replication have lower priority and are not launched by this queue.

Use the old actual-context data when available, asserting hashes. Extend the original pool seed 11001+b, training seed 2100000+10000*b+100*n+r, ICL31001+b, IDG41001+b; evaluation size4096. Datasets are independent within each pool; cross-tau data are not nested. All models within a pool share identical evaluation contexts. Unlike v3-A's H-only sufficient statistics, these preserve all xx and affine features. Reduced ridge is solved on these exact same inputs; v3-A is a separate population-evaluation reference, not a matched dataset control. No new data are written into old run folders.

## Acceptance and failures

Same v3 SVD variable projection; strict gtol1e-8 prevents early prediction-window exit before refinement. Relative gradient <1e-3, prediction RMS drift <1e-5, relative objective change <1e-7 for three windows, or the existing independent two-perturbation certificate with those unchanged tolerances. If needed use v3 conditional residual-curvature Newton, at most100 corrections, including min scaled Hessian >=-1e-7. Local stationarity does not prove a global minimum. Failed certificate and solver logs remain preserved. A per-job two-hour guard is a diagnostic stop, not a silent exclusion. Any failed job stops queue expansion for investigation. No completed-only ensemble is presented as an unbiased full sweep.

## Statistics and storage

Each pool uses complete prespecified R4 or R8 blocks only. Raw EQ=E0+E1 is checked separately from R/(R-1) corrected E1 and corrected E0. Results retain pool identity, coverage, hashes, diagnostics, and all missing jobs. Pool bootstrap intervals require at least4 pools; B2 is descriptive. Six prespecified paired IDG contrasts use jointly resampled common complete pools and a simultaneous max-T interval. Finite M=4096 evaluation uncertainty is not removed by the pool bootstrap; the latter estimates variability of this finite-context estimator. B8/16 expansion and larger evaluation sets should be considered before fine peak localization.

Code/config/reports/lightweight CSV/PNG/PDF are tracked and pushed at milestones. Large data, predictions, and checkpoints remain under runs/stationary_full_sweep_v4 and prerequisite runs/full_linear_fig5a_main_v1 and runs/ridge_statistics_stationarity_v3. GitHub alone cannot restore those local caches. For a fresh machine install the recorded dependencies and regenerate actual contexts using the stored seed convention; old checkpoints need separate local backup. Original v3 solver sources are unchanged and source hashes are recorded by validation.
