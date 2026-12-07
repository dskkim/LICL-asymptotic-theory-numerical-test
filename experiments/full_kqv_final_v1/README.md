# Final matched KQV study, authorized 2026-11-18

## Data / model / objective
11 tau=.4,.5,...,1.4; n=360,450,...,1260; B=8 fixed independent task pools, R=8 independent datasets within each pool. d30,k15,ell3270,sigma.3,gamma.01. Init seed301 fixed, evaluation4096 each ICL/IDG split. Same exact cached training/evaluation contexts across all three models, never mix pools. Seed bases remain pool11001,dataset2100000,ICL31001,IDG41001. No replacement sampling for failed jobs.

Models reuse original validated affine-full solver, theory-block bias/readout-free full KQV solver, and direct RLA normal equations. Full factor penalty meanMSE+1e-6/2 sum squares; Gamma objective meanMSE+3e-5/d||Gamma||². These penalties and architectures are not equivalent. No softmax, reduced-model substitution, or unvalidated curvature preconditioner in full training. Existing evaluation sets were used in calibration: this is the final numerical study stage, not a new untouched test set.

## Reuse and schedule
Each architecture target704 results. Launch inventory39 affine,32 biasfree,40 ridge. Prior model/seed301 and data/evaluation hashes validated, ridge normal-equation residual checked. New manifests reference immutable original endpoints, including full factor checkpoints; existing results and diagnostics are not overwritten. Old off-grid partial40-model worker/supervisor stopped with handoff manifest and checkpoints preserved. Only target-grid results count toward704.

Final workers enumerate unique jobs in coverage tiers (B2/R4, B4/R4, then B8/R8) to expose provisional matched curves early, without retraining any job or changing final target. Each full worker first attempts every independent job, then recovers difficult jobs from existing factors using established L-BFGS/trust or biasfree exact-block solver. First attempt <=1800 active seconds, cumulative final cap14400 active seconds including certificates. At most10s of active-time accounting may be lost on abrupt process death; downtime does not accrue. Existing depleted recovery budget for affine n990p0r2 is preserved and remains diagnosis-needed; final launch does not silently grant more time to that endpoint. Fresh failures and checkpoints remain visible; no completeness claim or final unbiased population interpretation if unresolved models remain.

Full acceptance: relative full gradient<1e-3; two seeded perturbations relative1e-3; objective agreement<1e-7; both ICL/IDG predictionRMS<1e-3. Strict1e-5 verdict retained separately. New affine endpoints that pass the initial solver are explicitly subjected to dual perturbation certification before final acceptance. Raw factors are saved in referenced checkpoint files for later component analysis.

## Processes and recovery
worker.py --model affine_full (CPU4,5); --model theory_full (CPU6,7); --model reduced_linear_attention (CPU2,3), below-normal priority and single BLAS thread. Shared data lock serializes generation/cache writes; per-model and old-run locks prevent duplicate training. supervise.py restarts unexpectedly absent workers, max3 launches/10min per model before diagnosis. Other independent workers continue. No guarantee against OS shutdown/power loss. To pause intentionally, create runs/full_kqv_final_v1/PAUSE_REQUESTED before stopping processes; remove only on user-authorized resume. Preserve budget ledgers. Restarts may restart optimizer memory, not factors or completed models.

## Reporting
report.py locks output generation, verifies hashes and exact finite-ensemble EQ=E0+E1. It selects common complete pools and identical R across all three models (R8 preferred, otherwise provisionalR4). Target64 per tau per architecture remains explicit in coverage.csv. Incomplete coverage is not missing at random; open markers are provisional. Store denominatorR decomposition and R/(R-1) corrected E1 with corresponding E0. Bootstrap whole paired pools4000 replicates, seed611886; no CI for B<4. Fixed contrasts use common pools, same R, seed611887; no after-the-fact peak maximization. Per-pool tables and uncertainty exported to results/tables/full_kqv_final_v1; PNG/PDF to results/figures/full_kqv_final_v1.

## Launch checks
704 unique jobs, all target n within declared grid; compatible reuse39/32/40 with recomputed cache hashes; original literal forward/directional-gradient validation passed; active cap and resumed ledger continuity exercised. Actual report CLI passed: decomposition max error7.11e-15 on reused ensembles. A test import named report initially resolved a historical module; validation was repeated via the production explicit script path and succeeded. Scientific solvers unchanged; no new dependency installed. Config and run status record launch; final worker can report needs_diagnosis without certifying every target.

Commands:
- .venv/Scripts/python.exe -B -u experiments/full_kqv_final_v1/supervise.py
- .venv/Scripts/python.exe -B experiments/full_kqv_final_v1/report.py

Run status: runs/full_kqv_final_v1/{affine_full,theory_full,reduced_linear_attention}/status.json and supervisor_status.json. These override stale historical statuses. Hourly user-requested checks and ChatGPT result alerts remain enabled.

## Tau 1.1 hold (2026-11-19)
User requested unfinished n990 jobs in both full models be held until error diagnosis. tau_holds.json gates first attempts and recovery, preserves accepted results and budgets. Other tau continue. Do not automatically clear this hold.


### 2026-11-23 SVD recovery
All unheld jobs finished their attempts: affine 647/704, bias-free 679/704, ridge 704/704 accepted. Seven bias-free failures were SVD nonconvergence; three reproduced on newest saved endpoints. All seven finite matrices solve with LAPACK gesvd; normalized normal residual <8.5e-15. Four successful NumPy solutions agree in predictions within 9.2e-15. Independent Cholesky ridge solutions agree within 1.8e-14. Actual Q/K block steps pass unchanged objective nonincrease tolerance. This validates the numerical solve, not convergence of the remaining models.

The block solver retains NumPy SVD normally and falls back to gesvd only on LinAlgError, checking finiteness and residual and logging each fallback. No ridge, objective, jitter, or certificate threshold changes. Diagnosis and validation scripts and JSON are named diagnose_svd.py / validate_svd.py and svd_diagnosis_20261123.json / svd_validation_20261123.json.

User-authorized tau=1.1 hold released after validation. Seven historical failure and recovery-finished markers archived in runs/full_kqv_final_v1/20261123_svd_recovery; active budget files unchanged. Existing accepted results reused. Affine n990 pool0 dataset2 has already exhausted its prior approved 4h and remains excluded from automatic budget reset.
