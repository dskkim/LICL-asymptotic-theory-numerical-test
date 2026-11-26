# Effective curvature diagnostic — 2026-11-26

Existing seven-job extra-training queue remains unchanged. All diagnostic optimization uses frozen copies; no diagnostic endpoint is promoted to training.

## Definition and verification
The 1950-dimensional effective Hessian is the exact objective Schur complement after conditional optimization of Q and scalar bias, including residual-dependent curvature (not merely Gauss–Newton). Objective: MSE + lambda_nn/2 times factor squared norm, lambda_nn=1e-6. Spectra are coordinate-dependent, not invariant function-space condition numbers. Plot eigenvalues are divided by lambda_nn. Factor redundancies create near-null modes, making naive max/min condition numbers unreliable.

Four cases: uncertified/certified at tau1.1 pool1 data0/data2 and tau1.3 pool3 data2/data1. Different datasets limit causal interpretation. Source hashes and frozen inputs are saved in runs/ell9810_b4r4_v1/curvature_diagnostic_v1. Random HVP central finite differences support the implemented curvature; minimum-mode checks separately assess tiny negative eigenvalues.

## Findings
Raw largest eigenvalues: tau1.1 uncertified183.863 vs certified51.625; tau1.3 uncertified1350.152 vs certified4.615. All four have median eigenvalue approximately1e-6. Strong curvature tails coexist with near-null directions.

Squared-gradient-weighted median absolute eigenvalues (raw): tau1.1 uncertified4.285 vs certified0.1165; tau1.3 uncertified1124.718 vs certified0.01834. Thus remaining gradients are not concentrated in the flattest modes. Normalized gradient distributions of certified models should be interpreted cautiously because their absolute gradients are tiny.

Tau1.1 uncertified minimum eigenvalue -1.25269e-6 is corroborated by directional finite difference -1.25248e-6 at step1e-5. At step1e-3 nonlinear contamination changes its sign. Certified tiny negative tails are not reliably resolved; do not call these saddles. A blanket relative cutoff at1e-8 times maximum eigenvalue misses the corroborated negative tau1.1 mode; the negative-count field is threshold-specific and is NOT evidence of positive semidefiniteness.

Fresh probes use <=30 iterations and approximately45s per optimizer, canonical settings and identical frozen starting points. Historical parameter steps were not saved and are not reconstructed. Callback displacement is measured; rejected/unchanged steps are zero and displayed at1e-17 in the logarithmic plot. Proposed trust radii are not recorded.

Tau1.1 uncertified: median relative step4.71e-8 (L-BFGS) vs2.51e-6 (trust-krylov); relative objective reductions1.24e-7 vs9.88e-4. Relative gradient changes from0.1892 to0.2117 vs15.7166. More objective decrease is not convergence. Different iteration counts and solver costs preclude interpreting the reduction ratio as a speedup estimate.

Tau1.3 uncertified: both fresh probes make no parameter progress. Existing independently running one-hour extension also finished this case with exactly unchanged objective, gradient and predictions, remaining6.71 times the gradient criterion. Absolute gradient norm2.74e-8; numerical objective resolution/line-search termination and conditioning warrant investigation. This is not proof of corrupt data or proof that the checkpoint is stationary.

## Interpretation and next discriminating test
Curvature heterogeneity and nonconvexity are observed, but these four frozen endpoints do not establish that curvature alone caused slow training. Dataset differences, parameter scaling, optimizer state and numerical precision remain confounders. A bounded same-checkpoint scaling/preconditioning and directional high-precision objective test would distinguish geometric stiffness from objective-resolution stagnation. No additional long training or relaxation of convergence criteria was performed.

## Reproduction
- python -B scripts/diagnose_effective_curvature.py
- python -B scripts/validate_curvature_minimum.py
- python -B scripts/plot_effective_curvature.py

Summary and minimum-mode validation are also preserved in results/tables/ell9810_curvature. Figures: results/figures/ell9810_curvature/{spectrum,gradient_alignment,step_sizes}.{png,pdf}.
