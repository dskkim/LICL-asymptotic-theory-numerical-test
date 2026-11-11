# Actual-factor stationarity: numerical method and validation log

Fixed target: mean MSE+(1e-6/2)||theta_active||², same actual cached datasets and evaluation contexts, float64. No Gamma optimum is used in initialization. Initial factors follow original Flax seeds301/302; each architecture zeros its specified coordinates. Original AdamW/softmax runs are unchanged.

## Why the original Gauss–Newton can be slow

Full prediction is multilinear in Q,K,V,readout. Exact objective Hessian is2 J^T J/n +lambda I + (2/n)sum residual_i Hessian(f_i). Along small/non-observed Jacobian directions, the last term need not be negligible compared with lambda I even when train MSE is tiny. The new analytic Hessian includes all cross-factor blocks. Independent JAX HVP checks gave relative errors below9e-16.

Scaled/damped full-factor Newton uses the same objective with step-size checks and Armijo backtracking. A second-order correction attempts to restore each trial's linearized training prediction through actual factor-coordinate updates. It never injects target ridge factors. These learned-checkpoint continuations are solver pilots, not fresh matched architecture comparisons.

## Exact conditional factor minimization (variable projection)

For fixed K,V,readout, prediction is linear in the actual Q matrix and output bias. Minimize that block exactly by SVD, with denominator s²+n*lambda/2. Then optimize the remaining actual factors using the envelope gradient. All Q,K,V,readout remain learned; Q is recomputed as a conditional optimizer at every evaluation. This does not replace the model by an unrestricted Gamma or lifted-feature regression.

The whole objective and gradient are divided by lambda for numerical scaling, without changing their minimizer. L-BFGS-B uses maxcor30,maxls40,gtol1e-6 in these scaled units,ftol1e-15. A resume restores factors but restarts quasi-Newton curvature history; this is recorded as continuation rather than bitwise optimizer-state replay. Every fifth accepted iteration stores actual full gradient and shared-context prediction drift. Independent finite directional-gradient checks passed at3e-11 to1.2e-10 relative scale.

For conditional-objective Newton, use the exact Schur complement after minimizing Q/bias. A direct subtraction of large data-curvature terms is unstable in weak regularization, so the implementation expands the complement into SVD-weighted data terms plus explicit residual-curvature terms. The independent HVP finite-difference test initially failed with step1e-4 (up to4.1e-5 relative error); the gradients themselves are O(lambda), so subtractive roundoff is important. Richardson-extrapolated steps0.01/0.005 gave relative errors1.99e-6 and6.27e-7, below the unchanged1e-5 tolerance, before fitting was allowed.

## Convergence reporting

Track objective, train MSE, ||gradient||, ||gradient||/(lambda||theta||), same-context ICL/IDG prediction RMS changes, and optimizer termination reason. Conditional L-BFGS requires three successive five-update windows with relative gradient<1e-3, prediction drift<1e-5 and relative objective change<1e-7. Objective-only solver termination is not sufficient. Conditional Newton additionally tracks the minimum diagonally scaled Schur Hessian eigenvalue; negative curvature is examined independently rather than silently assumed numerical noise. These are practical local tests, not global optimum certificates.

A finite-objective curvature audit confirmed a tiny negative direction at an intermediate iterate: predicted about−2.56e-11, observed about−2.55e-11 at step1e-4. Larger perturbations see positive higher-order curvature, so a large-step curvature check alone would have been misleading. This audit is preserved even if a later iterate converges.

No dataset ensemble is expanded merely because training MSE is tiny. Independent initializations are compared only after stationary endpoints or clearly labeled as unfinished trajectories. The32-bit historical AdamW vs L2 paths are not conflated with these64-bit stationary diagnostics.

## Lifted-feature fallback: function space is different

A linear feature map with16369 columns is q_active tensor svec(G), plus output bias, where q_active has30 input coordinates and one affine coordinate. svec scales off-diagonal symmetric Gram entries bysqrt(2). A constructive coefficient map exactly reproduces any current full KQV predictor (forward equivalence is checked separately).

However, for each query, full KQV has symmetric Gram coefficient matrix sym(t w^T), of rank at most2, with a common value vector w. An unrestricted lifted regression allows general symmetric coefficient matrices. For example x_query,1 times trace(G_xx) needs a rank30 Gram coefficient for a fixed nonzero first query coordinate, which the rank<=2 form cannot represent. Thus the lifted linear control is a strict superset on the Gaussian context support; its columns also include redundancies, so16369 is a column count, not a claim of independent function-space dimension.

Any ridge on these lifted coefficients is a different penalty. Such a control could isolate availability of extra feature directions, but could not establish the learned factorized model's stationary behavior. Only the forward/function-space validation is prepared now; it is not reported as a trained architecture ensemble.

## Prepared architecture decomposition

The four masks form a2x2 nested family: H-only (no biases,V_x=0), value-input allowed/no biases, affine allowed/V_x=0, and original full. Value-input changes H coefficients as well as adding context-xx and query-self terms; it is not a single additive feature toggled after training. A validated algebraic decomposition labels H,context-xx,query-self,affine remainder. Future covariance decomposition must use freshly retrained converged ensembles and common evaluation contexts; frozen subtraction is not causal retraining evidence.

## Rejected acceleration and logging correction

The refined-dual shortcut failed the unchanged gradient comparison tolerance (about1.96e-5 vs1e-5). Production uses SVD only; fast=True is gated on a passing audit file. Sequential legacy stdout omitted n; the450 endpoint was mistakenly classified while900 was running. Original450 completion/history restored its status without changing parameters. The brief projected450 diagnostic is explicitly excluded. New logs include n,pool,dataset,seed.

## Architecture precision refinement

A no-bias pool0/dataset2 solution passed small-gradient diagnostics but failed the unchanged1e-5 local-perturbation prediction threshold (ICL about1.2e-5 to1.6e-5). Its queue stopped. The first tighter requested L-BFGS gtol was preempted by the prediction-window callback, so strict refinement now requires the requested gradient tolerance before that early-exit path. Failed certificates and pre-refinement factors are backed up. No penalty, data, or prediction acceptance threshold is changed.
