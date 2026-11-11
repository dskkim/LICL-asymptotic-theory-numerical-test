# Optimizer and feature/bias separation — 2026-11-11

## Scope and findings
User approved the small optimizer comparison and original-model structural diagnostic. No original full-model training was resumed, no lambda_NN sweep was launched, and existing checkpoints are preserved. Softmax training is unchanged.

Two distinct results:
1. On the same restricted Gamma=AB problem, same float64/full-batch objective and initialization, Adam128k gets close to direct ridge, but its remaining objective gap is larger than L-BFGS. This does not show that Adam cannot realize a small-lambda solution.
2. Frozen original full-model checkpoints rely strongly on non-H context moments and bias terms. Their prediction fluctuations have large cross-component cancellations. Query self attention has a small effect here. Thus the original full model is not merely a differently optimized version of the reduced ridge predictor.

## Controlled optimizer comparison
A30x30,B30x31, identical initialization I+.01Gaussian/.01Gaussian at seeds301/302. Three datasets n450/630/900,pool0,dataset0. Objective MSE+(3e-5/30)||AB||², no factor-level penalty, no decay. Both methods use float64 and full data. Adam lr1e-4,beta.9/.999,eps1e-8,128k updates; L-BFGS endpoints are the prior identical-initialization fits (3704–5000 iterations). All six Adam fits reached128k within90s/fit; total389s including preparation and output. L-BFGS six fits previously took~62s. Iterations are not equal computational units; timings are measured under background CPU load, not a controlled performance benchmark.

|tau|Adam relative objective gap (two inits)|L-BFGS relative objective gap (two inits)|Adam relative Gamma error|
|---|---|---|---|
|.5|1.64e-4,1.23e-3|6.25e-8,6.50e-7|1.22%,1.99%|
|.7|5.14e-4,2.99e-5|6.02e-9,1.25e-8|2.08%,0.485%|
|1|4.87e-6,3.80e-5|6.72e-10,1.12e-9|0.000810%,0.00174%|

The factor/effective gradients and train MSE are also saved. Euclidean Gamma distance and objective gap need not rank methods identically: the Hessian is anisotropic. Indeed Adam has smaller Gamma distance in the tau1 cases despite larger objective gap. Do not claim L-BFGS dominates every metric. One prior L-BFGS fit hit its iteration cap, even though its measured exact-optimum gap was small. The current Adam controlled problem differs from original stochastic float32 full KQV training, so it does not isolate the original run's optimizer effect by itself.

Validation: analytic NumPy gradients from the independently checked AB objective matched JAX autodiff at all six initializations (rtol1e-10,atol1e-12). The exact convex ridge solution is used only for diagnostics, not initialization or parameter tuning. Checkpoints every1000updates include Adam moments; evaluations at8k,32k,128k. Current runs are complete.

## Exact original-checkpoint decomposition
For all48 full models (baseline/L2 x3tau x2pool x4datasets), load original1.1M parameters. Let Q,K,V denote augmented affine matrices; T=QK^T, v=V times readout kernel, q=(x_query,0,1), and G=mean of augmented token outer products. The full prediction is N/sqrt(d) q^T T G v + readout bias.

Decompose into four correlated components:
- reduced_H: all bias-free terms proportional to x_query times demo xy or yy;
- extra_xx_demo: bias-free x_query times demo input-input second moments;
- self_token: complete query-self contribution, including its biases;
- bias_demo_readout: remaining demo-bias and output-bias terms.

With y index d, the extracted reduced coefficient is
Gamma[:,:d] = ell/sqrt(d)/d * (v_y*T[:d,:d] + outer(T[:d,d],v[:d]));
Gamma[:,d] = ell/sqrt(d) * v_y*T[:d,d].
Thus no label-cross-moment terms are silently placed in extra_xx. Removing all biases is additionally computed exactly, including the bias within the self-token contribution. Zeroing biases here changes evaluation only, not training.

Tests:
- Independent direct token-level Q/K/V computation matches decomposition, including all-bias-zero case.
- All48 checkpoints: direct parameter-zeroing test agrees with decomposed all-bias removal to max6.72e-15 on16 training contexts/model.
- Float64 reconstructed full predictions agree with stored float32 predictions to max7.56e-6 across common evaluation contexts.
- Component predictions sum to full; component variances plus twice their cross covariances sum to E1 within each pool. Pools are never merged.

## Frozen-weight results
Corrected IDG E1 (R/(R-1)=4/3), L2 condition:

|tau|full|H-only|remove extra xx demos|remove all bias|remove self|
|---|---:|---:|---:|---:|---:|
|.5|.50665|.89272|.93713|.58938|.50688|
|.7|.51693|1.73693|2.17861|1.45740|.51672|
|1|.90349|6.58060|12.38770|6.14702|.90289|

At tau1, uncorrected component variance contributions are H4.93545, extra_xx9.09373, bias4.06985, self0.000161. Major twice-covariance terms are H–xx -9.42204 and xx–bias -8.28300. Including all cross terms gives full E1~.67762 (corrected~.90349). Removing a component destroys cancellations; variances cannot be summed as if independent.

Full L2 training MSE at tau1 is7.16e-5; keeping only its extracted H component gives train MSE6.14056. This extracted Gamma is not the independently trained reduced-ridge Gamma. Frozen ablation therefore shows reliance on added terms, not the test performance of a retrained restricted model. Both full regularization conditions show qualitatively similar patterns.

## Interpretation and next justified experiment
The hypothesis that small-lambda mismatch is simply caused by Adam is not established: controlled Adam can approach the ridge solution, while the original model demonstrably uses additional terms. Optimization-budget dependence remains present, but architecture/regularization differences cannot be ignored.
A clean next training ablation would use the original QKV code with value restricted to labels, all biases disabled, query self contribution excluded, and an explicitly derived effective-Gamma penalty; verify forward/gradient equivalence to H before training. Train/retrain under the same optimizer and initialization conventions, comparing to the exact ridge optimum. This has NOT been launched. Do not merely zero parameters of trained models and call that an architectural training comparison.
No new large experiment is queued. Existing factor diagnostics are small (one dataset per tau, two initializations), not E1 ensemble estimates. Original frozen-checkpoint E1 usesB2/R4; statistically precise peak localization still needs more reduced-only replication.

## Reproduce
From project root:
.venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/adam_factor_control.py
.venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/checkpoint_ablation.py
.venv/Scripts/python.exe -B experiments/full_linear_fig5a/tests/test_ablation.py

CSV/JSON: results/tables/full_linear_adam_factor and full_linear_checkpoint_ablation.
PNG/PDF: results/figures/full_linear_adam_factor/optimizer_comparison and full_linear_checkpoint_ablation/frozen_ablation.
New Adam checkpoints: runs/full_linear_adam_factor (ignored by Git).
