# Matched optimizer comparison: results, 2026-11-15

Both methods started at the preserved iteration500 checkpoint, same data, float64 and explicit factor-L2 objective. Local HVP finite differences passed (smallest-step relative errors 3.65e-6 to9.10e-6).

| Method | Optimization | Final relative gradient | Certification |
|---|---|---|---|
| L-BFGS-B | 1500-iteration limit,621s |0.278279|Not eligible; gradient fails|
| trust-krylov |152 iterations,380s; bad approximation caused failure to predict improvement|8.49086e-6|Two-perturbation certificate failed; total616s including certificate|

Trust-krylov endpoint objective6.179024378661e-6; ICL prediction drift1.86466e-5 (threshold1e-5), IDG drift2.95278e-6; relative objective change1.07294e-12. No three-window stability certificate was established. Small gradient is progress, not full acceptance or proof of a minimum.

The existing perturbation certificate used L-BFGS-B250 iterations per perturbation. Both terminated at the iteration limit, gradients0.174924 and0.810773, ICL prediction RMS differences0.008319 and0.010616. This does NOT distinguish a genuinely unstable/nonunique endpoint from insufficient optimization of the perturbed starts. A failed recovery optimizer is not proof of physical instability.

L-BFGS final saved drift is zero because its last callback and exit saved the same endpoint twice. Do not use that zero as evidence of stability. It fails the gradient threshold regardless. Original raw logs are retained.

Decision: no certified method; no new ensemble jobs, no threshold relaxation, no model exclusion. Main stage remains28 accepted models and is incomplete. Checkpoints from both methods are preserved.

Next proposed diagnostic, not executed: evaluate curvature and HVP accuracy at the trust-krylov endpoint, including the most negative-curvature direction; reoptimize the same two saved perturbation checkpoints using trust-region with unchanged objective, gradient/drift/objective thresholds and an explicit bounded budget. Verify stability over distinct accepted iterates, not duplicate saves. Investigate scaling/numerical cancellation if predicted versus actual reduction becomes unreliable. If independently converged predictions differ, report nonuniqueness rather than selecting desired peaks.
