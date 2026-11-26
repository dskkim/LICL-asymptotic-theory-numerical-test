# 2026-11-26: fixed-cohort one-hour extension

Seven uncertified affine models were selected once using final relative gradient / 1e-3 < 1000 (not test error). Six are at tau1.1; one at tau1.3. Frozen baseline/result/budget and predictions are in runs/ell9810_b4r4_v1/ratio_lt1000_extension/before. manifest.json fixes original active usage and adds 3600 seconds per model, including certification. Original global deadline and all convergence criteria remain unchanged. Stop early if certified; resume skips completed jobs and never replenishes budget. Worker uses CPU4/5, BLAS1, below-normal priority. No change to canonical optimizer kernels.

Run: .venv/Scripts/python.exe -B -u scripts/extend_affine_ratio_cohort.py
Before graph: .venv/Scripts/python.exe scripts/plot_ratio_cohort.py

At tau1.1, six uncertified plus two certified affine models give exactly B4/R2. Bias-free and Gamma comparisons use the same selected datasets. Tau1.3 uses B4/R4 including one uncertified model. Other graph points use the largest complete certified ensemble. Hollow diamonds mark provisional points. Bootstrap intervals omit optimization error and selection bias; these are NOT unconditional certified E1 estimates. Raw EQ identity max5.68e-14; train and evaluation hashes verified.

Each completed extension saves before/after objective, MSE, gradient, full certification checks and IDG/ICL prediction RMS drift in *_done.json. Keep the original seven-model selection even if endpoint gradients change; do not reselect favorable models. Final E1 comparison must use the same fixed cohort before/after. Existing certified reports remain separate.

Read-only short spectral diagnostic is saved as spectrum_diagnostic.json: reduced features use canonical features_from_gram; eigenvalues of H.T H/n, ridge shift lambda_theory/d. Pool0 condition numbers tau1.1/1.2/1.3 ~4.22e5/2.14e5/1.22e5. Tau<930/900 has exact parameter null modes, so full-space slowest time can be irrelevant to zero-initialized prediction dynamics. Gradient-flow time units are NOT CPU seconds or L-BFGS iterations. Affine conditional systems have condition numbers ~5.3e8 to1.3e9, yet conditional gradient ratios ~1e-8; free-factor gradients dominate. This is suggestive conditioning evidence, not a proof of full-model dynamics or a numerical-bug exclusion.
