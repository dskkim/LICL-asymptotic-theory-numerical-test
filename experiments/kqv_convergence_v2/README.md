# KQV convergence and symmetry reduction, v2

User authorization: completed request dated2026-11-11, superseding the old3h cap. Preserve prior runs. Priority A convergence, B matched ensemble, C controlled causal interpretation; optional d-scaling only if useful. Presentation2026-11-16; aim to finish core results byNov15. No new automation is created.

Data/model/objective: reuse d30,k15,ell3270,sigma.3,gamma.01, fixed actual datasets/evaluation from full_linear_fig5a_main_v1. Exact same constrained Q_x,K,V_y,readout factorization as fig5a_symmetry_v1; all biases/V_x/unused Q_y are fixed0. 1890 trained factor coordinates, Gamma dimension930. Mean MSE+(3e-5/30)||Gamma||². Float64 for every optimizer, init301 matched;302/303 test sensitivity. No direct-ridge optimum is factorized into initialization.

The objective can be computed as ||R Gamma(theta)-t||²+constant, where R^T R=H^T H/n+(lambda/d)I and R^T t=H^T y/n. R,t derive only from training data. This is an exact evaluation acceleration, not independently optimizing Gamma. The cached ridge solution is used only for diagnostics/stopping, never for parameter initialization or optimizer updates.

Optimizers:
- Full-batch Adam,lr1e-4,no decay; first128k updates diagnostic, all optimizer state checkpointed.
- Continuous full-batch analytic-gradient L-BFGS-B,20k-iteration initial diagnostic, maxcor20,maxls40,gtol1e-12,ftol1e-16. The reported function omits a constant only. A restart preserves parameters and explicitly restarts curvature memory.
- Damped joint-factor Gauss–Newton (Levenberg–Marquardt), adaptive damping based on actual/predicted decrease.
- Joint-factor Gauss–Newton with Armijo line search on actual nonlinear factor loss. Solve the residual Jacobian system for a simultaneous1890-coordinate parameter increment (minimum norm); no Gamma parameter is directly updated. QR fallback checks the linearized solve when dual Cholesky is inaccurate. This optimizer deliberately exploits quadratic-in-Gamma structure and is an optimization diagnostic, not a proposed general Transformer trainer.

Independent analytic Jacobian and factor gradient are compared against JAX automatic differentiation. The already validated original forward equivalence is reused. Every model records objective, relative gap, Gamma error, prediction RMS/relative RMS, effective gradient and individual factor norms/gradient norms.

Epsilon_scale=1e-12*mean(y_train²), explicitly recorded. Primary user criterion1e-3 is tracked, but an ensemble model must additionally achieve the stricter gap<1e-8, Gamma relative error<1e-5, and ICL/IDG relative prediction RMS<1e-5. Prediction normalization=max(RMS(reference prediction),RMS(target),1e-12). Values1e-3/1e-4/1e-5 are reporting thresholds, not reasons to change lambda or select test-curve peaks.

The factorization has exact scale gauges Q->aQ,K->K/a and V_y->bV_y,readout->readout/b. At a stationary Gamma optimum the factor Hessian has rank<=930, hence at least960 zero directions. Effective Hessian and nonzero Gauss–Newton spectrum, Q/K conditions and rescaling invariance are measured. Prior L-BFGS runs were stopped by their wall-time cap, not a diagnosed line-search failure; new solver return messages are preserved.

No90min/3h cutoff is imposed. Finite iteration safeguards prevent an infinite unsuccessful optimizer loop and trigger diagnosis rather than silent claims of convergence. Completed converged jobs are skipped. LM saves damping/state; GN saves its accepted iterate; Adam saves optimizer state. Every saved result names its data hash. Purely diagnostic L-BFGS/Adam budgets are not represented as converged results.

Commands from project root, using .venv/Scripts/python.exe -B -u:
- experiments/kqv_convergence_v2/scripts/core.py (Jacobian tests and first LM pilot)
- experiments/kqv_convergence_v2/scripts/gn.py (same-init GN plus sensitivity seeds)
- experiments/kqv_convergence_v2/scripts/compare.py (Adam/L-BFGS/conditioning diagnostics)

Local commits only unless a remote exists and authorization is checked. Raw datasets, checkpoints and logs remain ignored by Git. Existing source/runtime manifests and all historical runs remain unchanged.

Phase B runs `scripts/ensemble.py` after three GN initializations pass; supplementary Adam/L-BFGS diagnostics may finish in parallel. It completes24 models at tau.5/.7/1, then72 at the existing nine points. Every model must meet all convergence criteria; a failure stops expansion for diagnosis. `scripts/report.py` checks training/evaluation hashes and EQ=E0+E1 separately inside each pool. The exact finite ensemble uses denominatorR; plots additionally label R/(R-1) corrected E1 and save corrected E0. B=2 pool SEM is descriptive, not strong evidence of population-level peak significance.

Phase C `scripts/architecture.py` first benchmarks one n630,pool0,dataset0 across full/no_bias/value_x_zero/both architectures. This is fresh retraining, not frozen ablation. All use the same masked original seed301, float64, full-batch joint-factor LM, same actual data and evaluation, and objective mean MSE+1e-6/2 times sum of active factor coordinates squared. This objective intentionally differs from Phase B Gamma ridge: architecture comparisons are matched inside C; B-vs-C is not an architecture-only comparison. V_x=0 is stronger than the effective condition V_x readout=0. No_bias alone retains xx; value_x_zero alone retains affine/bias terms; both yield the proven H-only function. Removing biases also removes readout bias. Original full coordinates2911; fixed masked coordinates are zero, so all variants use the same sum-of-squares convention.

C convergence requires small full gradient, objective and shared-context prediction changes for100 further updates (ten windows); no global optimality claim is made for the nonconvex factor-L2 objective. The1000-iteration initial safeguard is diagnostic; failure triggers inspection and extension rather than reporting convergence. The first test is benchmarked before any ensemble expansion. New evaluations are calibration comparisons on shared existing contexts, not an untouched final test.

A separate Q/K SVD gauge-balancing pilot is saved under A_balanced*. It preserves QK^T and every prediction, verified at each step, and never inserts the ridge optimum. Production B retains its unbalanced GN method unless a documented need arises; the gauge pilot is not automatically selected for showing better peaks.
