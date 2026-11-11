# Full linear Fig.5A: bounded feasibility study

Current authorization: code preparation, validation and <=15-minute pilot only.
Main sweep is NOT launched. configs/proposed_main.json is a proposal, not a runner.
Existing softmax experiments and root src/scripts are untouched.

## Data / Model / Objective
Data: d=30, k=15, Gaussian task pool N(0,I), x~N(0,I/d), sigma=.3,
ell=3270, alpha=109, gamma=.01. Offline datasets; fixed pool seed2101 in
pilot, independent dataset seeds310000+10*n+r. Each actual context has one task.
Token generation uses independent SeedSequence([dataset_seed,chunk_index]),
chunks16. Query label is masked; unmasked target retained. No reduced regression
is used to train this model. Pilot calibration ICL/IDG512 each, seeds2201/2301,
shared identically across datasets. No final test has been generated.

Model: local ZIP official Fig.5A model_type=1 -> pure_linear_self_att=True ->
LinearSelfAttentionBlock -> final Dense readout. Q/K/V each (31,30) kernel and
30 bias. Readout (30,1) and1 bias. Total2911 learned scalars. No input embedding,
no residual, no LayerNorm, no MLP, no softmax, no positional embedding. Attention
scores divided by sqrt(30), NOT ell. Final query attends to itself as upstream.
This is different from the earlier linear_swap_v1 experiment that retained LN.
Full model has additional affine/self-query terms and factorized parameters;
the direct-P asymptotic model is a reference, not an identical hypothesis class.

Exact computation: augment raw token z=[x,y,1]. G=mean(z z^T), q=last z,
A_Q=[K_Q;b_Q], similarly A_K,A_V. Final attention is
N*(q A_Q)*(A_K^T G A_V)/sqrt(d), N=ell+1, followed by affine readout.
G is computed from actual sampled tokens in float64 and stored float32.
All original Q/K/V/readout leaves remain trainable. Association avoids O(ell^2)
attention allocation; optimization state is not replaced by effective Gamma.

Objective: MSE + lambda_NN/2 * sum(all trainable leaves squared), including biases.
No division of penalty by parameter count. AdamW decoupled decay separately
controlled. Baseline matches official code: lr1e-4, decay1e-4, beta .9/.999,
eps1e-8, explicit L2=0, float32. Minibatch floor(n/10) without replacement.
The upstream outer train_iters loop does 1+n//batch updates (11 for pilot n).
Our logged steps are actual gradient updates. 100k original outer iterations
therefore correspond to approximately1.1 million updates, not100k updates.
Original Fig.5A data use alpha1, sigma.1, fresh Gaussian tasks; the requested
finite pool, alpha109 and sigma.3 are deliberate data changes.
Theoretical lambda3e-5 regularizes effective P; it is NOT lambda_NN or decay.

## Verified execution commands (project root, Windows)
.venv/Scripts/python.exe -B -m unittest discover -s experiments/full_linear_fig5a/tests -v
.venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/verify_theory.py
.venv/Scripts/python.exe -B -u experiments/full_linear_fig5a/scripts/benchmark.py --steps 8000 --max-seconds 900
On a separately prepared JAX GPU environment use the same benchmark with
--require-gpu. It fails before training when JAX has no GPU. No installation or
unmeasured GPU speed assumption is made here. On Linux use .venv/bin/python.

Pilot is limited to16 model jobs: upstream baseline at n450/630/900 x2 datasets,
then5 explicit-L2 controls at n630 x2 datasets. Shared init301 and minibatch401
control initialization/optimizer noise within dataset ensembles. Initializations
are not averaged into E1. Independent initialization robustness remains a followup.
Checkpoint every1000 updates contains params, Adam optimizer and step; minibatch
seeds [401,n,chunk_start] allow deterministic replay. Atomic checkpoint/JSON,
completed jobs skipped, source hashes checked on an unfinished rerun. A pilot
interruption can rerun the same bounded command; no main sweep starts on import.
A production runner with process lock, absolute deadline, pool/context identity
validation and task-level status is required after main approval, before launch.

## Validation and uncertainty
Tests compare original upstream output, all parameter gradients, and25 AdamW
updates on three small input sizes. Explicit L2 gradient and per-pool E0/E1
identity, including unbiased correction, are tested. Independent theory solver
uses MP spectral quadrature including the zero atom and Brent root; it is compared
with existing closed-form code on41 tau values. No desired peak is imposed.
E1=mean_j mean_r(f_rj-mean_r f_rj)^2. The unbiased estimate is R/(R-1)*E1;
matched E0 correction subtracts E1/(R-1). Pool variability and dataset-bootstrap
uncertainty must be kept distinct from test-context Monte Carlo uncertainty.
Pilot B1,R2 can measure neither pool uncertainty nor reliable peak locations.

## Source / preservation
Official URL: https://github.com/Pehlevan-Group/incontext-asymptotics-experiments
Local ZIP revision comment9f9b5626befd5ff58239f4a074657c6d9589fb85.
Selected files are copied byte-for-byte under vendor/ with manifest.json;
MIT LICENSE and transformerold.py Apache-2.0 notices preserved. Original archive,
PDFs, course materials and research_context.md are unchanged.
README audit based on project handoff, original model and training code, Landau
Eq.(4.2),(4.4),(4.5) p7, Week6 verification, Week12 causality/provenance and Week15
responsible-AI requirements. Code written with Codex; reported tests were executed.
Human scientific review remains necessary. No Git remote or author was configured
at audit time. Local author subsequently configured only here: dskkim <226819891+dskkim@users.noreply.github.com>. Baseline snapshot committed; no remote or push.

## Scalar-readout reassociation (validated followup)
The recommended implementation is src/scalar_model.py. Compute q*(A_Q*A_K^T)
and G*(A_V*readout_kernel), then their dot product, N/sqrt(d) scaling and readout
bias. Every Q/K/V/readout parameter is still optimized through backpropagation;
these composites are rebuilt on every update, not fitted as independent Gamma.
Small original-forward/gradient/25-update training equivalence passed; actual
ell3270 output and full-gradient comparison also passed. The relative gradient
L2 discrepancy was2.26e-7. See scalar_validation_benchmark.json for absolute
errors, inputs, compile times and measurements (float32 equivalence, not bitwise
identity for all possible inputs).

JAX exposes CPU only on this Windows machine. The initial below-normal Gram
pilot hit its900-second limit:8/16 full8k jobs complete plus1partial2k job.
It is retained as v1. A below-normal scalar verification attempt was stopped
before output because of CPU contention, then repeated at normal priority.
Final scalar timing uses logical CPUs6,7, normal priority; it does not alter the
running softmax worker. Throughput-only timing repeats a fixed1000-batch array;
convergence is measured separately with fresh deterministic minibatches.

The recommended bounded pilot command is:
.venv/Scripts/python.exe -B -u experiments/full_linear_fig5a/scripts/pilot_scalar.py --steps 128000 --max-seconds 600
This is still only3 tau values and2 datasets: six upstream baseline models up
to128k and10 no-decay L2 controls up to8k. They must be compared at matching8k
budgets when assessing regularization. The main sweep remains unimplemented
and requires approval. Checkpoint1000updates, metrics8000updates. An incomplete
pilot may be resumed after verifying its recorded source hashes; sources added
only for analysis are documented in the post-pilot provenance audit.

Rebuild figures/CSV (after pilot and scalar benchmark):
.venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/report.py
The proposal must use uniform R within each finite-E1 curve: common B2,R4
for the global provisional curve, B4,R8 on all enriched peak/flank/valley points.
Do not splice R4 and R8 ddof0 values, which would introduce a16.7percent change
in expected finite-ensemble variance solely from R. Show unbiased estimates and
matched E0 correction separately when comparing unequal R.

## Completed pilot (2026-11-11)
Scalar pilot v2 completed16/16 models in521.758 active seconds, including resumed
execution overhead; compute cap600s was preserved. Six upstream runs reached128k;
ten L2/no-decay controls reached8k. Final decomposition max residual4.44e-16.
Timing microbenchmark median8152updates/s; practical pilot including data,
compile, evaluation and checkpoints averaged1625updates/s. Planning uses
0.00074924seconds/update, then30percent overhead margin plus2h. CPU peak working
set in scalar validation390615040bytes (~373MiB); GPU memory not applicable.
8k controls are almost identical; no defensible lambda_NN selection yet.
At tau1 the baseline mean train MSE is0.04105 at32k and0.00588 at128k, while IDG
validation rises0.2820 to0.6051. Small train loss alone does not certify convergence.
Pilot B1,R2,512 calibration contexts cannot establish two peaks or pool uncertainty.
See FEASIBILITY.md for the proposed staged96h budget. Main sweep not launched.
Analysis-only report.py changed after the completed pilot; training source hashes
are verified unchanged in results/tables/full_linear_fig5a/final_validation.json.


## Approved main run — 2026-11-11
User approved stages1/2/3 and milestone reports. configs/approved_main.json freezes original AdamW baseline. Fresh task pools11001+b; datasets2100000+10000*b+100*n+r; init301; minibatch501; common held-out ICL31001+b/IDG41001+b,4096 contexts each. Stage1:72models128k; stage2:same72 to1.1M; stage3:168additional, total240. Base B2,R4 and expanded7-point B4,R8 summaries stay separate. Runtime-source guards, OS lock, atomic checkpoints and deterministic minibatch replay. Three new tests passed including exact next-update restore; source syntax checked.
Run/resume: .venv/Scripts/python.exe -B -u experiments/full_linear_fig5a/scripts/run_main.py. Same command with --summarize-only regenerates reports without training. runs/full_linear_fig5a_main_v1 holds status, stage completion records and fixed deadline. Deadline never resets: min(start+96h,start+120h,Nov15 14:00KST), preserving4h before output target18:00. Each completed stage writes CSV and PNG/PDF. No automation created for this job.
