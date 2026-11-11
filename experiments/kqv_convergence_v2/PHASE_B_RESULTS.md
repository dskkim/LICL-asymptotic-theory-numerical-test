# Phase B: all72 constrained KQV fits verified

Nine existing tau values x2 pools x4 datasets, seed301 held fixed. Every model passed the same strict stopping tests. Maximum relative objective gap9.2577e-9; maximum relative Gamma error4.8553e-7; maximum relative prediction RMS error ICL5.2390e-7 and IDG1.4841e-6. Maximum per-pool, per-split E1_unbiased difference from direct finite ridge2.6294e-7. Maximum exact finite-ensemble EQ-E0-E1 residual7.1054e-15. All data/evaluation hashes match. Optimization elapsed time summed across models3449.9s; median37.2s, maximum209.2s, under varying contention, excluding setup/loading.

| tau | mean E1_IDG | pool0 | pool1 |
|---|---:|---:|---:|
|0.35|0.398144|0.391177|0.405112|
|0.45|0.521629|0.582133|0.461125|
|0.50|0.596977|0.545461|0.648493|
|0.55|0.590814|0.608105|0.573524|
|0.70|0.486814|0.474006|0.499621|
|0.85|0.607727|0.691069|0.524384|
|0.95|1.026028|1.068456|0.983601|
|1.00|1.216429|1.346067|1.086791|
|1.05|1.160969|1.260402|1.061535|

Values use R/(R-1) correction; raw denominatorR E1 and corrected E0 are saved separately. The discrete mean curve has maxima at0.5 and1.0 with a valley near0.7. The first maximum is weakly localized: the0.5-to0.55 difference is only0.00616 and the pool curves differ. The two pools also have an additional small irregularity around0.45. B=2,R=4 does not establish statistically robust population-level peak locations. Figure error bars are pool SEM, not definitive confidence intervals. The sampling grid does not establish exact continuous peak positions.

Constrained KQV and direct ridge overlap numerically. Both show finite-d/sample differences from asymptotic theory; matching direct ridge is not evidence of exact asymptotic convergence atd30. This validation does not claim the original affine full model, factor-L2 objective, or AdamW dynamics have the same limit.

This completes Q1/Q2 on the tested datasets. Extra repetitions or d-scaling are not prioritized over the still-unresolved full-model optimization and architecture controls, because equality for the constrained shared objective is already mathematically expected and numerically verified.