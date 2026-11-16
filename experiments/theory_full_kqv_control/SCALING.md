# Factor gauge / conditioning / scaled Newton diagnostic

Matched single dataset n630,pool0,data0. Original pilot and trust checkpoints are immutable sources; continuation outputs are in scaled_newton_v1 and spectral_newton_v1 under runs/theory_full_kqv_control_v1.

## Redundancy and balancing

Simultaneous Q->QO and K->KO for orthogonal O preserves QK^T, predictions and factor-L2. Rotational gauge directions make the Hessian degenerate at a stationary solution. Away from stationarity the Hessian-vector product need not be zero along the tangent. General inverse factor rescaling preserves the predictor but not the L2 objective.

With M=QK^T=U diag(s) W^T, SVD balanced Q,K minimize their sum of squared norms at fixed M. Simultaneous M->aM, v->v/a preserves prediction. Minimize 2a*sum(s)+||v||^2/a^2 at a=(||v||^2/sum(s))^(1/3). This is an exact factor-space descent step for the SAME loss, not fitting Gamma ridge. Re-optimize conditional v afterward. Verify tensor equality and nonincreasing norm; original tensor error1.83e-15.

At saved trust endpoint Q,K,v norms were all11.74916; balancing reduced sum of squares by only3.4e-11. Factor norm imbalance was not the major issue.

## Curvature

Build the full conditional Hessian from already finite-difference-validated exact HVPs, check symmetry. Rescale with inverse sqrt(abs(diagonal)) (floor1e-6 in lambda-scaled objective). Raw largest eigenvalue1.1767e7; thresholded positive spectrum condition~9.93e9. After diagonal scaling~7.15e9. These are NOT nonsingular full condition numbers: near-zero/gauge directions are omitted using relative threshold1e-10. Near-zero counts at differing absolute cutoffs are not directly comparable rank estimates.

Uniform damping Newton (<=8 steps) decreased relativegradient0.008819->0.005160 but did not certify. Uniform shifts set by negative curvature also damp weak positive directions. A second bounded continuation uses eigenvalue flooring max(w,mu), mu=max(1e-8,1e-6*maxabs(w)), a step norm cap, and Armijo decrease on the unchanged objective. This modifies only the local quadratic model. No L2 or convergence criteria change. At most12 steps/300sec per fit; same two original perturbations and acceptance tests, strict verdict retained.

CPU6,7 single BLAS thread low priority; no edits/process actions on current32-model sweep. Same physical machine can still share cache/memory resources. No ensemble expansion and no result-based regularization selection.

## Block solve and certificate refinement

Conditional V matrix condition~800; V gradient ratio2.28e-12, whereas Q/K ratios0.00104/0.00435. Replacing V Cholesky with SVD changed v by1e-13 and did not fix gradient. Thus V solve precision is not limiting. Exact alternating SVD Q/K solves followed by conditional V optimize the same factor-L2 loss and attack the remaining factor gradients. In40 sweeps baseline relativegradient reaches1.723e-5. All matrices are actual learned factors; no effective Gamma optimum is used.

Forty block sweeps alone did not adequately re-optimize relative1e-3 perturbed endpoints (gradient>2). Preserve these failures. Hybrid verification fixes baseline and runs <=120seconds/40000 L-BFGS steps for each seeded perturbation followed by <=40 block-SVD sweeps. This is a convergence refinement of the same perturbations, not selection by test error. Acceptance thresholds unchanged; no claim until all endpoint comparisons pass.

## Final outcome

Hybrid certificate PASS under unchanged approved tolerances; strict1e-5 prediction verdict FAIL (max ICL RMS1.1091e-5). Baseline relativegradient1.7232e-5; two perturbations9.7108e-5 and6.6785e-5. Objective relative differences3.5980e-12 and2.8493e-12. IDG RMS2.1891e-6 and1.7592e-6. Raw saved QKV predictions and gradients independently recomputed; original trust checkpoint SHA unchanged. This is local stability for one dataset/initialization, not global optimality or E1 validation. Baseline correction~78+109+15seconds; final two-perturbation hybrid verification88seconds. Failed block-only certificates preserved.
