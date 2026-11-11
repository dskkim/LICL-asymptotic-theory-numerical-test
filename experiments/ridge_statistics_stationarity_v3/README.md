# Ridge peak statistics and full-KQV stationarity (v3)

Authorized follow-up,2026-11-12 KST. Existing kqv_convergence_v272 constrained Gamma-ridge fits are not repeated. No new automation. Original datasets/checkpoints/commits and active softmax experiment are preserved. Local commits only; no remote push.

## Goal A — Data, model, objective

New independent Gaussian task pools (d30,k15), ell3270,sigma0.3; kappa0.5,gamma0.01. Pool seeds831200+b. Independent dataset seeds913400+100*b+r. B16,R8. n405,450,495,585,630,855,900,945. Within each dataset, sample prefixes couple tau points for paired comparisons without changing any marginal sampling distribution. Datasets remain independent conditional on pool. These are new data, not the old full-model matched contexts.

Direct ridge solves MSE+(3e-5/30)||Gamma||², hence HtH+n*lambda/d I. Float64 Cholesky primal/dual; residual and hashes saved. The exact conditional Gaussian sufficient-statistics generator from src/softmax_icl/linear_probe.py avoids materializing3270 tokens per context. This sampler is exact in distribution, not a Gaussian CLT replacement. Raw H/y and fitted Gamma are saved for every dataset. Actual8-point benchmark was0.453s before CPU affinity/concurrent contention; production timing is recorded separately.

### Exact population evaluation

Let v=(d mean(xy),mean(y²)), s=||w||²/d+sigma². Conditional on task w,

- E[v_x v_x^T]=(1+1/ell)ww^T+(d*s/ell)I.
- E[v_x v_y]=(1+2/ell)w*s.
- E[v_y²]=(1+2/ell)s².

Query x is independent of demonstrations and task choice, with covarianceI/d. Thus E[H H^T]=(I/d) tensor C_v. Cross moment E[H y] has rows E[w_i v]/d. Query noise is included in E[y²]=E[s]. For IDG average these moments over the actual fixed task pool. For fresh Gaussian ICL use E[ww^T]=I,E[ws]=0,E[s²]=(1+sigma²)²+2/d.

For each fitted matrix Gamma, population MSE=tr(Gamma C_v Gamma^T)/d -2<Gamma,E[wv^T]/d>+E[s]. Apply this to each predictor and its mean; E1 is mean tr((Gamma_r-Gamma_bar)C_v(Gamma_r-Gamma_bar)^T)/d. This is the exact test-context expectation for the Gaussian model, avoiding finite-M context noise. It is independently checked against explicit token generation (not the sufficient-statistics code) for IDG/ICL, and primal/dual ridge is independently compared. No task pools are mixed into one dataset ensemble.

Both raw denominatorR E1 and unbiased R/(R-1) E1 are stored, with corresponding E0 correction. EQ=E0+E1 is verified separately for every pool/tau/split. Theory comparisons use unbiased E1.

### Uncertainty and predefined contrasts

50000 bootstrap replicates resample the16 entire pool vectors jointly across tau. Each cluster includes its independently generated R8 dataset experiment. This estimates uncertainty of the mean finite-R unbiased estimator, including pool and dataset sampling variation at the cluster level; contexts are not pseudo-replicates. Do not additionally resample inner datasets on top without correcting double counting. B16 bootstrap remains an approximation, not a guarantee of high precision.

Pointwise95% percentile intervals are plotted. Eight IDG contrasts are predeclared:0.50-0.45,0.50-0.55,0.50-0.65,0.50-0.70,1.00-0.70,1.00-0.95,1.00-1.05,0.55-0.70. Simultaneous95% intervals use the bootstrap maximum centered standardized contrast statistic over this family. Bootstrap argmax frequencies within0.45/0.50/0.55 describe grid-location stability, not posterior probabilities or exact continuous peak positions. Peak criteria are not changed after viewing results.

## Goal B — Actual factor-space Newton extension

Reuse the original affine K,Q,V,readout architecture and exact cached n630,pool0,dataset0. Objective mean MSE+(1e-6/2)sum(active factors²), float64. Same convention applies to H-only masks. It is not Gamma ridge or AdamW decay.

Gauss–Newton neglects the residual-weighted second derivative of the multilinear predictor. In a weak-penalty interpolating regime, this term can be comparable to the entire curvature along data-Jacobian null directions. v3 implements the exact analytic Hessian, validates Hessian-vector products against independent JAX autodiff, diagonally scales the system, shifts negative/near-zero eigenvalues, limits step size and performs Armijo backtracking on the original objective. It still updates actual factor coordinates.

The first pilot refines the preserved learned LM checkpoint, never a factored ridge optimum. This is solver diagnosis, not a fresh matched architecture comparison. Each source, iteration, gradient relative to lambda||theta||, prediction drift, scaled minimum Hessian eigenvalue, damping and termination reason is saved. Convergence requires five successive small-gradient, stable-prediction/objective windows and no material negative scaled curvature. It is a local stationarity/curvature check, not a global optimum certificate. Later independent initializations and fresh matched protocols are required before causal architecture conclusions.

Goal C is gated on B stationarity; no unconverged factor ensemble is authorized automatically by this script. Optional linear-extra-feature controls must separately state their larger function space and penalty convention.

## Commands and persistence

From the project root use `.venv/Scripts/python.exe -B`:

- scripts/ridge_statistics.py --validate
- scripts/ridge_statistics.py (defaults B16,R8; skips completed dataset solves)
- scripts/report_statistics.py
- scripts/stationary_newton.py (Hessian validation only)

Paths above are relative to this experiment directory. Programmatic `stationary_newton.fit(...)` takes explicit variant,seed,n,maxiter and optional learned-checkpoint path. Saves accepted factor iterates each update and resumes them; completed converged runs are skipped. No indefinite worker loop or new scheduled task is created. Dependencies use the existing project venv. Raw NPZ and logs remain ignored by Git.


## Stationary-factor and architecture commands

See B_METHODS.md and B_RESULTS_KO.md. All factors use float64 with mean MSE + (1e-6/2) active-factor squared norm.

```powershell
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_stationarity.py
.venv/Scripts/python.exe -B -u experiments/ridge_statistics_stationarity_v3/scripts/architecture_queue.py --pool 0 --datasets 4
.venv/Scripts/python.exe -B -u experiments/ridge_statistics_stationarity_v3/scripts/architecture_queue.py --pool 1 --datasets 4
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_architecture.py
```

Each pool queue holds an OS lock, skips completed jobs, resumes saved factors, and stops at an unconverged model. Optimizer curvature history is rebuilt on resume. The architecture report requires matched complete datasets across every mask, checks hashes, and separately stores finite-R decomposition and R/(R-1) correction. B=2 pool lines are descriptive, not reliable population confidence intervals. No new automation was created.


After both pools finish, also run report_gamma_reference.py, audit_architecture_factors.py, report_historical_reference.py and summarize_architecture.py from this scripts directory. The complete report requires32 accepted masks/datasets; failed certificates and pre-refinement checkpoints remain in their run subfolders. source hashes and package versions are in results/tables/ridge_statistics_stationarity_v3/provenance_BC.json.
