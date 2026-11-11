# Phase A verified results — 2026-11-11

All methods optimize actual constrained Q,K,V_y,readout coordinates on the same existing n630,pool0,dataset0 data, float64, mean MSE+(3e-5/30)||Gamma||_F^2. No reference optimum was injected into parameters or update directions. The reference is used only for error/stopping diagnostics.

| Method | Initialization | Iterations | Relative objective gap | Gamma relative error | Conclusion |
|---|---:|---:|---:|---:|---|
| Adam lr1e-4, decay0 |301|128000|0.1721|0.3897|Not converged|
| Adam lr1e-4, decay0 |302|128000|0.1341|0.3602|Not converged|
| L-BFGS-B |301|20000|0.4930|0.6684|Iteration safeguard; not converged|
| Damped Gauss–Newton |301|284|4.14e-12|1.43e-6|Passed all criteria|
| Gauss–Newton+Armijo |301|15|2.78e-19|1.15e-10|Passed all criteria|
| Gauss–Newton+Armijo |302|11|1.34e-13|1.79e-9|Passed all criteria|
| Gauss–Newton+Armijo |303|11|4.48e-16|1.06e-10|Passed all criteria|

The unbalanced joint-factor Gauss–Newton method is used for Phase B. An additional output-preserving Q/K SVD balancing pilot also passed all three initialization tests, and a harder n450 dataset; it was not selected automatically. Some unbalanced production fits require a pivoted-QR solve and take longer. Every accepted production result still passes the same accuracy criteria.

All tests use the same available two logical CPU cores; wall times include differing contention from concurrent diagnostics and the preserved softmax job. The recorded optimization times are not a controlled wall-clock speed contest. They exclude data loading/initialization/JIT setup. Compare convergence accuracy and iteration counts as well as elapsed time. Adam and L-BFGS were given finite diagnostic iteration budgets, not declared incapable of converging with other schedules or longer runs.

Analytic Jacobian max discrepancy versus JAX automatic differentiation2.84e-14; factor gradient relative discrepancy9.38e-16. Effective Gamma Hessian condition approximately3.85e5; initial nonzero factor Gauss–Newton spectrum condition approximately1.08e12. At a stationary Gamma optimum at least960 factor Hessian directions are zero by rank. Exact scale changes preserve output but change factor norms and gradients. Separate gauge diagnostics preserve the trained checkpoints.

The initial checkpoint writer hit a NumPy boolean serialization error exactly when convergence was reached. The parameter/history checkpoint had already been saved. The writer now converts the convergence flag to Python bool; resumed LM passed all criteria. No old experiment data was modified.

Q1 is positively answered for the tested dataset and initializations. This is an optimization implementation result. Equality with direct ridge at a global optimum is guaranteed by the established function space and objective, and is not a new fluctuation phenomenon. Phase B tests this across datasets before interpreting E1.

Full architecture retraining uses a different but internally matched factor-L2 objective and is reported separately. FACTOR_PENALTY.md derives why that penalty is not Gamma ridge. No claims about unconstrained full-model convergence follow from Phase A alone.