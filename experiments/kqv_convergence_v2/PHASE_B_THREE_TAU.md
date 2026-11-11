# Phase B: three-tau validation, completed

All24 actual constrained KQV fits (3tau x2 task pools x4 independent datasets) passed gap<1e-8, relative Gamma error<1e-5 and both relative prediction RMS errors<1e-5. All use the preserved data and common per-pool evaluation contexts, fixed original initialization301, and the exact Gamma ridge objective. No factors were initialized from the ridge optimum.

| tau | KQV E1_IDG | direct E1_IDG | KQV E1_ICL | direct E1_ICL | KQV train MSE |
|---|---:|---:|---:|---:|---:|
|0.5|0.5969769192|0.5969769211|1.4371081715|1.4371081710|1.3935839e-7|
|0.7|0.4868139429|0.4868139601|7.0058093454|7.0058093607|2.8362729e-6|
|1.0|1.2164292645|1.2164292647|61.8265601842|61.8265601922|8.8323582e-4|

Table E1 uses R/(R-1) correction for comparison with population theory. The exact finite-ensemble decomposition instead uses denominatorR and is saved separately alongside the correspondingly corrected E0. Ensembles never mix pools. Largest per-pool E1_unbiased difference versus direct ridge2.2864e-8. Largest EQ-E0-E1 residual7.1054e-15. Data hashes and common-context hashes match.

This answers Q2 at these three points: the earlier constrained mismatch was optimization error. Equality at the global optimum is expected from the proven function-space/objective equivalence, not a new physical result. The original unconstrained architecture and AdamW/factor-L2 objectives are not covered by this conclusion.

These three points do not establish two local maxima. The existing nine-point grid is being completed to check flanks; B=2,R=4 still gives limited uncertainty information. Pool SEM in figures is descriptive and cannot establish robust population-level peak significance on its own.

A frozen snapshot of these results is stored under results/figures/kqv_convergence_v2/phaseB_three_tau and corresponding phaseB_three_tau CSVs. The live Figure2 files may later incorporate the verified nine-point expansion.