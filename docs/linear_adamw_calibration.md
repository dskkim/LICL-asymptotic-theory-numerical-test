# Reduced-linear AdamW calibration (2026-11-07)

Purpose: isolate optimizer/decay from parameterization before a long softmax run.
Direct P (930 coordinates) predicts P.H; no factorized Q,K, no LayerNorm.
Gamma=0.001, d=30, k=15, sigma=0.1, ell=30300.
Ridge objective: MSE+(lambda/d)||P||^2, lambda=1e-6 and 1e-7.
AdamW: no explicit L2 penalty; learning rate 1e-3/1e-4, decay 0,1e-6,1e-5,1e-4,1e-3,1e-2;
zero initialization, float64, batch16, beta1=.9,beta2=.999,eps=1e-8.
Checkpoints 8000,32000,128000; no early stopping based on evaluation.
n=225,360,450,630,810,900,930,972,1080,1350. Two fresh pools x four datasets.
All candidates use identical per-dataset minibatches. Evaluation: 2048 common ICL
and IDG calibration contexts per pool; final test is not generated or used.
Report E0/E1 as finite R=4 ensemble, ddof0 (unbiased variance factor 4/3 separate).
Pool curves are replicates, not confidence intervals. AdamW on P need not preserve
Euclidean minimum-norm bias at decay zero. Equal decay is not equal ridge.

Exact sampler: y_demo is Gaussian with variance s=||w||^2/d+sigma^2.
S=mean(y_demo^2)=s*chi_square(ell)/ell. Conditional on the labels,
mean(x_demo*y_demo) is Gaussian with mean w*S/(d*s) and covariance
S/ell*(I/d-ww^T/(d^2*s)). Generate this Gaussian directly and append S;
H=vec(x_query outer [d*mean(x*y),S]). Query is sampled independently.
This is exact in distribution, including the shared S fluctuation, not CLT.
It does not reproduce the individual contexts of earlier softmax runs.

Validation: five tests pass: explicit-token feature contraction; analytic H*y
moments and independent explicit-token second moments (150000 samples, 6-SE
threshold); SVD ridge vs independent normal-equation solve; theory large-tau
limit; batched optimizer vs independent Optax/autodiff updates.
Benchmark: 12 settings together take ~5.08e-5 seconds/update; pure training
80 datasets x128k estimated 8.66 minutes. Compilation, data, SVD and evaluation
are additional. This is not a convergence guarantee.

Run: .venv/Scripts/python scripts/sweep_linear_adamw.py
Plot: .venv/Scripts/python scripts/plot_linear_adamw.py
Resume reuses completed model checkpoints and exact chunk seeds; source hashes
and dependency versions must match. Predicted progress is recorded in status.json.
Selection must consider learning-budget stability and finite-d ridge baseline,
not merely the tallest peak. Final test verification and softmax transfer remain
separate later stages. No softmax training is started by this experiment.
## Completed screening (2026-11-07 KST)
Completed 80/80 datasets at all 8k/32k/128k checkpoints and two ridge solutions.
CSV: 1520 rows; max abs(EQ-E0-E1)=5.684341886080802e-14.
Wall time about 8m40s. These are calibration results, not final-test estimates.
No stable AdamW candidate matching the ridge interpolation peak has been found.

Ridge lambda1e-6: ICL EQ at tau1=105.7743, tau31/30=144.3207,
tau1.2=40.8880. Lambda1e-7 peak on sampled grid=514.4780 at tau31/30.
The peak shift from asymptotic tau1 is consistent with 930 finite-d parameters,
but finite pool/dataset fluctuations and finite-size effects remain.

AdamW lr1e-3 decay0: at tau31/30, ICL EQ 0.6546/0.8234/2.5314
at 8k/32k/128k. Corresponding training MSE .00686/.00586/.00383.
At 128k, the sampled ICL maximum is tau.7 (EQ2.7716), not the ridge peak.
At tau31/30, two pool EQ values are 2.4456 and 2.6171; ICL E1 mean1.3978.
Changing decay0 to1e-4 barely changes that EQ (2.5109); decay1e-2 lowers it to1.3314.
AdamW lr1e-4 decay0, tau31/30: 128k EQ.67149, E1.0410, train.00498.
Ridge lambda1e-6 there: train.00016, EQ144.3207, E1=107.1865.
Thus optimizer budget is a major confounder even in a model with a verified
ridge double-descent curve; lowering decay alone does not recover it at this budget.
Absence of a softmax peak cannot yet be attributed to nonlinearity.

Next recommended calibration: retain lr1e-3 and decay0/1e-4, extend selected
points near tau .7,1,31/30,1.2 to 512k/2M updates, inspect deterministic loss
gradient and learning-rate schedule dependence. Do not label decay as ridge lambda.
No additional run was started by this completion check.
