# 9-point reduced ridge and controlled factorization — 2026-11-11

## Scope
User approved the proposed diagnostic sequence. Existing full K,Q,V checkpoints are preserved. Original AdamW expansion remains paused; no lambda_NN sweep, new full-model ensemble, or softmax changes were made.

## Nine-point matched data
Reused the exact72 training datasets (9 tau x2pools x4datasets) and existing common4096-context evaluation sets. No new contexts generated. H and ridge convention match the previous independently validated diagnostic: MSE+lambda/d||Gamma||², lambda=3e-5,d30. Solver residual <=2.25e-12; EQ-E0-E1 <=7.11e-15. All72 baseline1.1M prediction metadata/training hashes match. Direct solve elapsed12.55s (not a training runtime estimate).

Corrected IDG E1 (R/(R-1)=4/3):

|tau|reduced|pool SE|full baseline1.1M|
|---|---:|---:|---:|
|.35|.39814|.00697|.50674|
|.45|.52163|.06050|.51840|
|.50|.59698|.05152|.51836|
|.55|.59081|.01729|.71804|
|.70|.48681|.01281|.52583|
|.85|.60773|.08334|.67646|
|.95|1.02603|.04243|.82379|
|1.00|1.21643|.12964|.90746|
|1.05|1.16097|.09943|1.21659|

The reduced sample-mean curve has local maxima at .5 and1.0, with a valley at.7. This is evidence for the expected two-hump shape, not a significance claim or exact peak localization. The .5/.55 difference is only.0062 and much smaller than pool variation. Pool0's first-region maximum is at.55 and pool1's at.5; both pools decrease from1.0 to1.05. B2/R4 is small; errorbars are descriptive pool SE, not well-powered confidence intervals. The full baseline continues increasing at the right edge1.05, so do not declare a second local peak there. Thin plot lines show separate pools. Uncorrected E1 and corrected E0 are retained in CSV.

## Controlled factorization
Separate diagnostic, NOT the original Lu Fig5A full K,Q,V architecture. Gamma=A B, A30x30,B30x31 (1830 factor parameters). This covers all30x31 Gamma matrices. Training uses exactly the same H,y and MSE+lambda/d||AB||². No L2 penalty on A or B individually. No decoupled decay. Full-batch float64 L-BFGS-B is used to test attainability of the known ridge solution, not to reproduce Adam learning dynamics. A initialized I+0.01Gaussian, B0.01Gaussian; seeds301/302. No ridge-solution warm start. Exact Gamma represented as A=I,B=Gamma_star is only an algebraic validation, not the optimization initial condition.

Three existing datasets: tau.5,.7,1.0, pool0,dataset0, each two initializations =6 fits. This is not an ensemble E1 experiment. Max5000iterations and90s per fit; total bound600s. Actual completed diagnostic61.97s. Intermediate factor parameters saved every50iterations; these do not include L-BFGS curvature history. Completed fits are retained separately. An initial attempt encountered a variable-name collision in result serialization; fixed before recording the six reported fits. No numerical result was selected by peak behavior.

Direct-sample vs quadratic sufficient-statistic objective check passes. Independent central directional derivative checks: maximum relative difference2.44e-10. Factorization can represent the exact ridge solution, and its factor gradient there is <1e-8.

|tau|max relative Gamma error across2inits|max relative objective gap|
|---|---:|---:|
|.5|7.97e-4|6.50e-7|
|.7|1.12e-4|1.26e-8|
|1.0|3.18e-5|1.12e-9|

Largest common-IDG-context prediction RMS discrepancy from direct ridge is4.04e-4; largest ICL discrepancy1.13e-3. Five fits returned the solver's function-reduction stopping criterion. Tau.5 seed302 hit5000iterations; report this explicitly, despite its small measured distance from the exact solution. Neither a solver-success flag alone nor a tiny training loss proves convergence; here distance to an independently known optimum is available.

## Interpretation and next branch
1. Data/normalization are unlikely to explain the main mismatch: same-data reduced ridge recovers the expected two-hump sample-mean shape.
2. Factorization alone does not necessarily prevent reaching the ridge solution when H and effective-Gamma penalty are fixed. This is an existence/optimization check for the restricted AB model.
3. This does NOT establish that the original full model's only issue is Adam optimization. The original full model has additional affine and context-moment terms, factor-level regularization/decay rather than effective-Gamma ridge, float32, and stochastic Adam. Those changes remain confounded.
4. A next small matched-objective optimizer comparison (Adam vs full-batch solver on AB with same initialization) would isolate optimizer-budget effects. A later explicit ablation of original full features/biases would isolate hypothesis-class differences. Neither has been launched; no automatic expansion is queued.
5. If stronger statistical evidence for the two reduced peaks is needed, expand reduced-only ensembles/pools around .45,.5,.55,.7,.95,1,1.05 before spending days on full models. Current results already support a cautious classroom statement, not precise critical-point estimation.

## Reproduction and artifacts
From project root:
- .venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/reduced_nine.py
- .venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/factorized_control.py

results/tables/full_linear_reduced_nine: ensemble/per_pool/solve_audit CSV,validation JSON.
results/figures/full_linear_reduced_nine: idg_nine,icl_nine PNG/PDF.
results/tables/full_linear_factorized_control: fits/history CSV,validation JSON.
results/figures/full_linear_factorized_control: objective_gap PNG/PDF.
Large/restart arrays live under corresponding runs directories (ignored by Git).
