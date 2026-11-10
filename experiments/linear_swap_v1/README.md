# Linear-attention swap calibration (2026-11-09)

User-authorized parallel experiment. The running softmax_l2_gamma001_v1 sources,
optimizer, outputs and process are untouched. New code lives under this isolated
experiment directory (including src/scripts/tests) because the active worker's
resume guard hashes every Python file in the root src and scripts directories.
The new runner records BOTH the base source manifest and its own experiment hashes.

## Question and interpretation
Replace only softmax attention weights, retaining the exact embedding, Q/K/V,
masked query self-attention, residuals, both LayerNorms and output head.
The model remains nonlinear because of LayerNorm and parameter factorization.
The theory for a directly learned P does not guarantee tau=kappa or tau=1 peaks.
At finite gamma, kappa is a crossover and need not be an error maximum.
Do not force two peaks or select a setting based on a single noisy maximum.

Two clearly separate variants:
- raw: softmax(QK^T/sqrt(d)) -> QK^T/sqrt(d), literally one operation removed.
- mean: raw scores additionally divided by ell+1, to test context-length scaling.
Both include query as in the original attention mask. Mean normalization is an
additional change, not silently equivalent to the raw variant.

L2 objective: MSE+(lambda_NN/2)*sum(ALL parameter leaves squared), including
bias and LayerNorm to match ongoing L2 experiment. Adam, decay0; lr1e-3,
betas .9/.999 eps1e-8. lambda_NN=0,1e-8,1e-6,1e-5,1e-4,1e-3,1e-2.
d30 k15 ell30300 gamma.001 sigma.1, float32, original init301, batch16.
n=225,360,405,450,495,630,810,900,930,972,1080,1350.
Two pools x four datasets =96 dataset jobs, each training14 candidate models.
Checkpoints8k/32k/128k; explicit full-data objective gradient norm recorded.
Common calibration ICL/IDG1024 per pool. No final test is generated or tuned on.
E0/E1: ddof0 R4 exact decomposition, population variance correction would be4/3.

## Exact compression and sampling
Append1 to raw tokens to retain embedding bias. Store G=mean(z z^T) over all
ell+1 tokens, including masked query, and query z_q. Let E stack embedding
kernel and bias. The raw final-query attention is
(ell+1) * (h_q W_Q) W_K^T (E^T G E) W_V / sqrt(d).
This is an algebraic reassociation, not an attention approximation.

To generate G without constructing30300 tokens, use the exact independent
Gaussian sample mean and Wishart scatter (Bartlett decomposition with ell-1
degrees of freedom), then transform standard Gaussian rows to [x,y]. Add the
independent masked query and augmented1 coordinate. This preserves finite-ell
scatter, sample mean, their correlations in the second moment, and label noise.
Same sampled statistics and batches across all14 candidates. Same pool seeds
as ongoing softmax; different realized contexts, explicitly recorded. A final
transfer check should use paired actual contexts rather than claim seed equality.
Reduced-linear ridge1e-6/1e-7 is computed on these same statistics as a reference.

## Validation
Four tests passed: explicit-token versus compressed forward and all-parameter
gradients for both variants at ell9/120; independent Gaussian token Monte Carlo
vs exact sampler moments and H*y cross moments (60000 samples,6-SE bound);
compressed H vs original token-feature contraction; L2 gradient=lambda*theta.

## Resources and execution
Windows process limited to two allowed logical CPUs at BELOW_NORMAL priority,
set before JAX import. Memory is compact-statistic scale. This reduces but does
not eliminate contention with the main softmax job; do not alter its affinity.
Run from project root:
.venv/Scripts/python experiments/linear_swap_v1/scripts/run.py
Benchmark: add --benchmark. Plot: same prefix with scripts/plot.py.
Checkpoints restore model/optimizer; per-chunk minibatch seeds make replay exact.
OS lock prevents duplicate worker. Completion monitor will check curves and
learning-budget dependence, report candidates or explicitly state none found.
Real d30 ell30300 direct-token validation passed: raw max output abs2.54e-6, gradient1.07e-5; mean output1.20e-7, gradient3.58e-7. Batched optimizer serialization preserves exact next updates. Two-CPU/below-normal benchmark:14 settings together .007487s/update, ~25.56h pure training for96 datasets x128k, plus evaluation/compilation.
