# Phase C: matched factor-L2 optimization diagnostics

The original affine full architecture and the H-only `both` mask are retrained from the same original seed301 (with the relevant coordinates set to zero), same n630,pool0,dataset0, same actual evaluation contexts, float64 and full-batch objective MSE + (1e-6/2) sum(theta**2). Initialization coordinates are shared; the initial functions differ after masking. These are actual factor updates, not independent Gamma regression. Neither objective is the Phase B Gamma ridge objective.

## Verified architecture algebra

Forward against the original implementation: maximum error1.42e-14. Independent autodiff gradient agreement:1.42e-14. The no-bias, V_x=0 mask agrees with the H-only formula to5.33e-15. V_x=0 is stronger than requiring only the effective value vector V_x readout=0. It removes all value-input contributions, including the associated query self term; it is not an isolated post-hoc xx subtraction. No-bias alone retains those contributions. Full has2911 active coordinates; both1920, including30 unused query-label coordinates penalized to zero.

## Optimization findings and real termination reasons

- Original full-batch LM was saved at490 updates for optimizer diagnosis. Objective2.9979347e-6. Its same-output factor penalty is already within about6e-6 relative of the gauge minimum. Gauge imbalance alone therefore does not explain all remaining slow function-space drift.
- Output-preserving balanced LM was saved at230 updates for the same diagnostic handoff. It did not demonstrate sufficient convergence.
- Exact-Hessian trust-krylov from original initialization stopped at135 iterations with the actual SciPy message: `A bad approximation caused failure to predict improvement.` This was solver failure, not a time limit or successful convergence. Objective4.12165e-5; gradient norm4.18952e-4.
- LM490 followed by trust-krylov used learned factors only, never a ridge-optimum warm start. It failed after2 additional updates with the same message. Objective2.9978072e-6; gradient norm1.33946e-6. This absolute gradient looks small but is not small compared with the penalty-gradient scale lambda_NN||theta|| (ratio about0.55).
- A separate trust-ncg continuation reached550 cumulative iterations before checkpointed diagnostic handoff. Objective2.9964426e-6; total-gradient/penalty-gradient ratio154.88. Prediction stability was not established. The change of solver is explicitly recorded rather than silently concatenated as one method.
- Alternating exact conditional Q/K/V/readout solves are benchmarked from the original initialization, separately for full and both masks. Every accepted block checks non-increasing objective. The Q/K/readout solves use SVD ridge with normal-equation coefficient n*lambda_NN/2. The V solve exploits its exact conditional dependence on V readout, then returns the minimum-norm actual V conditional on the current readout. It does not optimize an independent Gamma.

All trajectories and their checkpoints are preserved. Original AdamW/L2 and softmax jobs are not modified. These diagnostics use logical CPUs6,7 and contend with the preserved softmax job; wall times are not isolated optimizer speed measurements. No GPU was used.

## Interpretation limits

The single-dataset pilot cannot estimate dataset fluctuation E1. Small training MSE does not establish stationary weak-L2 optimization: prediction drift and the gradient relative to lambda_NN||theta|| are monitored. A solver success flag alone is insufficient. A converged factor-L2 solution, if obtained, would still have no demonstrated global-optimum certificate, unlike the quadratic Gamma-ridge reference.

No C ensemble was expanded from these unconverged trajectories. We cannot yet attribute the historical full-model E1 discrepancy predominantly to extra features, symmetry, or regularization. Frozen ablations remain suggestive function decompositions, not matched converged retraining experiments. Optional d-scaling is deferred because it would not remove this central optimization confound.

## Recovery

From the project root, use the project Python interpreter with `-B`. Add `experiments/kqv_convergence_v2/scripts` to sys.path and call `fit_als('full', maxcycles=...)` / `fit_als('both', maxcycles=...)` from als_architecture. It resumes saved factors and skips already-converged jobs; a new cycle budget must be chosen explicitly after inspecting diagnostics. `fit_trust` likewise resumes parameters but restarts trust-region internals; it does not preserve a solver-internal Krylov state. Do not call the historical baseline sweep merely to resume these diagnostics.

Saved numerical endpoints and termination flags are in results/tables/kqv_convergence_v2/architecture_pilot.csv. Figures3a and3b explicitly distinguish historical regularization-confounded E1 curves from the single-dataset optimizer/mask pilot.


## Conditional-block validation and paired endpoint

Small-context tests of all four conditional blocks for full and both masks passed objective monotonicity and conditional-gradient checks (maximum infinity norm5.7532e-13). These certify each conditional solve, not convergence of the alternating sequence.

At30 unbalanced cycles, full has training MSE1.368e-9 but gradient/penalty-gradient ratio8.927 and IDG prediction change1.158e-3 per last cycle; both has training MSE3.087e-9 but ratio18.788 and IDG change1.162e-3. Neither is stationary. Thus even the same factor-L2 objective and very small training error are insufficient for a valid converged E1 architecture comparison.

A second paired benchmark, C_als_balanced, applies the exact coefficient-tensor-preserving factor gauge minimization after each cycle. This changes optimizer behavior while preserving the model and objective. It is isolated from the first paired benchmark and starts from the same original initialization. Its endpoints are saved in architecture_pilot.csv, with convergence flags rather than inferred from low MSE. No factor rebalancing uses a reference ridge solution.

Balanced conditional endpoints (both not converged):

|mask|cycles|training MSE|gradient / penalty-gradient norm|last-cycle IDG prediction RMS change|
|---|---:|---:|---:|---:|
|full|30|1.27666e-10|11.6992|0.00105723|
|both|30|4.21979e-11|0.51928|0.00170169|
