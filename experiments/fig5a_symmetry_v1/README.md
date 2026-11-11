# Fig.5A reproduction and symmetry-constrained full factors

This isolated experiment follows the user's 2026-11-11 request. Existing runs and original sources are unchanged. No new scheduled task, hyperparameter sweep, or old-run extension.

## Data / model / objective

### A: actual released Fig.5A code

Source archive: `incontext-asymptotics-experiments-main.zip`, revision `9f9b5626befd5ff58239f4a074657c6d9589fb85`. Reuse the preserved vendor model under `experiments/full_linear_fig5a/vendor`; original notices remain there. Source: https://github.com/Pehlevan-Group/incontext-asymptotics-experiments.

Audited files: `run_from_scratch/Figure5/run_transformers.py`, `transformer_codebase/model/transformerold.py`, `transformer_codebase/trainminiold.py`, `transformer_codebase/task/regression.py`. PNAS main text sections2.2–2.5, section4, Fig.5 caption and SI are the context.

- Fresh Gaussian task for every independent context (kappa=infinity); x~N(0,I/d), w~N(0,I), label noise SD=.1; ell=d. Fixed offline pretraining dataset.
- Original one-layer pure-linear branch: independent affine Dense Q,K,V, hidden dimension d, affine scalar output Dense. No softmax, positional embedding, residual, LayerNorm, embedding or MLP in this branch. Query label is0; self-token included. Scaling1/sqrt(d), NOT paper equation3's1/ell.
- 3d^2+7d+1 trainable parameters: 5081 (d40),19761 (d80).
- Mean squared error (no factor1/2), AdamW learning_rate1e-4, weight_decay1e-4, default beta(.9,.999),eps1e-8; no explicit L2.
- Uniform batch without replacement of floor(n/10) for each update. Original outer loop has1+n//batch_size updates (normally11). Its default100000 outer iterations corresponds to1.1M updates; these are NOT100000 updates. Original data iterator draws initialization data and then a second fixed training dataset; our independently seeded fixed draw has the same distribution but not identical random numbers.
- Seeded data generation replaces seed=None. Init301+rep; dataset seed sequence[810000,d,rep,n]; minibatch[501,d,n,rep,step]; evaluation910000+d, common within dimension. Test4096 fresh contexts instead of the original1000 batches of sizeP. No test-driven parameter choice.
- Original paper Fig.5 averages10 datasets. Budget here: d40 R2, d80 R1; tau=.7,1,1.3. First128k updates for all; then d40 extends256k. Intermediate32k,64k saved. No full1.1M reproduction claim.
- CPU RyzenAI5 430, two logical cores6/7; integrated Radeon is not a JAX GPU backend. GPU memory=N/A. Existing separate softmax run is not modified.

### Exact efficient computation

Append a constant to each token z. G=(1/N)sum(z_i z_i^T), q=z_query, N=ell+1. With affine matrices Q_a,K_a,V_a and output r,b,

`f = N/sqrt(d) * (q Q_a K_a^T) G (V_a r) + b`.

All factors are separately differentiated and updated. G is computed from actual generated contexts, not a Gaussian sufficient-statistic approximation. Storage float32 follows the previously validated adapter. No independently fitted effective parameter is substituted. d40/80 original forward, all gradients and10 matched AdamW training steps passed. Actual errors and timings are recorded in `benchmark.json`.

### Asymptotic reference for A

This is total ICL risk, not finite-diversity E1. For alpha=1,rho=.01,gamma=1.01, kappa=infinity and theoretical ridge0, let c=rho+gamma/(1+gamma). The exact limit of Lu's Eq.15 / official `ridgeless_icl` is

- tau<1: `c/(1-tau)+(1-tau)/(1+gamma)`;
- tau>1: `c*tau/(tau-1)`.

It diverges at1; do not assign a finite theory value there. Independent check against official finite-kappa1e8 formula is in the plot script. Paper Fig.5A was visually inspected; no paper points were digitized or invented. Its axis extends to5, whereas this limited figure explicitly zooms to.6–1.4. Three points cannot resolve peak displacement accurately.

## B: exact symmetry-constrained full factorization

Row-token code has T=Q K^T, transposed relative to paper M=K^TQ. After the scalar output projection r, the effective value coefficients are v=V r. Paper v21=0 means the effective feature coefficients v_x=0, not simply an arbitrary block of the pre-output V matrix.

Sufficient constraints used from scratch:

1. All Q/K/V/output biases fixed zero (additional affine restrictions: paper's model has no biases).
2. V_x rows fixed zero; V_y row and scalar output projection r remain trainable. This is a stronger parameter-level condition than V_x r=0, but has the same unrestricted effective-Gamma image proved below.
3. Unused query-label row Q_y fixed zero: query label is always0, so it never affects prediction. Q_x is dxd, K is(d+1)xd, V_y and r each d. 1890 free factors for d30.

Let s=V_y r, T=Q_x K^T. Then the optimized model, including original1/sqrt(d) scaling and query token, has

`Gamma = ell/sqrt(d) * s * [T[:,:d]/d, T[:,d]]`.

The query self-term vanishes identically because its value is s*y_query=0. Thus exactly `f=<Gamma,H_Z>`, where `H_Z=x_query [d*mean(x*y), mean(y^2)]`. No xx or affine term remains. m21 is NOT forced to zero: the yy feature is retained.

Every d x(d+1) Gamma is representable: set Q_x=I, s=1 and choose K^T=Gamma*diag(d,...,d,1)*sqrt(d)/ell. This construction proves surjectivity only; it is NOT used as an optimum warm start. Parameters start at the original Flax initialization301, then the fixed-zero blocks are masked.

Direct original-model forward and parameter-Jacobian checks on small raw tokens pass in float64; max errors4.44e-16 and1.78e-15. No independently optimized Gamma replaces the factors.

B uses the exact same saved training and evaluation contexts as the old d30,k15,ell3270,sigma.3 runs; hash checks for every model and pool. Objective `mean MSE+(3e-5/30)||Gamma(Q,K,V_y,r)||_F^2`; same convention as finite ridge. This is neither factor L2 nor AdamW decay.

Within the remaining budget, B uses full-batch float64 L-BFGS-B (max60s/model,10000iterations) for24 models:3tau x2pool x4datasets. It is an attainability/function-space diagnostic, NOT a one-variable ablation of architecture alone: optimizer AND objective differ from original AdamW. Every stop reason and objective gap to exact ridge is reported. Fixed initialization across datasets separates dataset variance from initialization variation.

Pool-specific ensemble with R4 uses exact finite E1=(1/R)sum deviations² for EQ=E0+E1. Plots separately use R/(R-1) corrected variance to compare population theory; corrected E0 is saved too. Never merge pools into one dataset ensemble. Thin lines show pool variation; two pools are not a precise uncertainty estimate.

## Budget / commands / persistence

Total task hard wall deadline is conservatively3h after initial benchmark code creation; recorded in `runs/fig5a_symmetry_v1/budget.json`. A additionally stops after110min. B starts only after A finishes, reserves2min for output, and caps each fit60s. No automatic deadline reset or scheduled follow-up.

Run from project root with `.venv/Scripts/python.exe -B -u`:

1. `experiments/fig5a_symmetry_v1/scripts/common.py` (benchmark/tests)
2. `experiments/fig5a_symmetry_v1/scripts/run_a.py`
3. `experiments/fig5a_symmetry_v1/scripts/run_b.py`
4. `experiments/fig5a_symmetry_v1/scripts/plot.py`

These commands describe this execution; do not rerun without reviewing the saved budget. A stores optimizer checkpoints every8k and completed predictions; B stores factor snapshots/history every100iterations and final outputs. All original runs untouched. Large run files excluded by existing .gitignore; small reviewed CSV/PNG/PDF and scripts tracked. Repo has no GitHub remote; no push.
A error bars include both dataset and initialization variation (init301/302); they are NOT a pure dataset-fluctuation estimator. B uses fixed init301. A hit its110min cap before completing d80 tau1.3 at128k; the planned d40 extension was not started. The matched comparison therefore uses64k at all points, and the128k panel omits unfinished points.

## Recorded continuation and output audit

All24 first B fits remained short of the exact optimum. A uniform additional60s was allowed for each within the original hard deadline; no lambda or test-based condition was selected. The continuation restarts L-BFGS curvature at the saved factors and uses an algebraically identical NumPy factor gradient, checked against JAX at all24 actual starting points (maximum relative difference2.10e-10). Its iteration cap is50000; time cap still60s. Run with `B_CONTINUE=1` only after the first24 finish and enough original budget remains. The first60s outputs remain in results/*/fig5a_symmetry_v1_60s and result_60s files. Final fits remain unconverged; see RESULTS.md.

The first-launch A script emitted a premature stage marker when its last model hit the time limit. The raw marker and original status were preserved; a checkpoint audit corrected completion to9 at64k,8 at128k,0 at256k, with the last model at107k. The source now checks the limit before emitting a complete-stage marker. No training values were altered.

The benchmark initializes a3h budget only if none exists; reruns never reset an existing deadline. For a new independent reproduction, copy this isolated experiment to a new run namespace before benchmarking; do not delete or overwrite existing runs. `evaluate_partial.py` evaluates unfinished saved A parameters without training.
