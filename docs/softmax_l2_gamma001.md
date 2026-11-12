# Paired softmax explicit-L2 experiment (2026-11-07)

Question: does explicit L2 inside Adam recover a stronger sample-wise peak than
AdamW, at fixed data, architecture, initialization, LR and update budget?
This is calibration, not held-out final-test evaluation.

## Fixed conditions
- d=30, k=15, sigma=0.1, ell=30300, alpha=1010, gamma=0.001.
- n=360,450,630,900,930,1080 (tau=.4,.5,.7,1,31/30,1.2).
- 2 pools x 2 datasets x 4 arms =96 fits. Small ensemble R=2 is a pilot:
  E1 is ddof0 for exact EQ=E0+E1, not an unbiased population variance.
- Upstream one-block softmax, query-only exact computation, float32.
- Init301, LR=.001, minibatch16, Adam betas .9/.999, eps1e-8.
- 8k,16k,32k checkpoint evaluation. Cover all conditions at16k before32k.
- Same initialization, contexts and minibatch sequence across arms.
- Full offline train MSE, explicit penalty, parameter norm, full-data objective
  gradient norm, shared ICL/IDG calibration predictions (256 each) are recorded.
- Pool seeds1101+b; train510000+10000*b+10*n+r; cal ICL6101+b,
  cal IDG7101+b; minibatch401. Exact token generation in chunks16.
- Final test is not generated or used for selection.

## Arms (lambda_nn is NOT lambda_linear)
1. AdamW: MSE only, decoupled weight_decay=1e-4.
2. Adam: MSE only, no decay.
3. Adam+L2: MSE + (1e-6/2)*sum(all parameter leaves squared), no decay.
4. Adam+L2: MSE + (1e-4/2)*sum(all parameter leaves squared), no decay.
All leaves includes biases and LayerNorm, intentionally matching the historical
AdamW mask to avoid changing two factors. No parameter-count normalization.
Optax AdamW with decay=0 is used to implement Adam; verified against optax.adam.

For SAME actual contexts, compute reduced-linear features H and SVD ridge
solutions at lambda_linear=1e-6 and1e-7 with penalty(lambda_linear/d)||P||^2.
This gives a finite-d baseline alongside asymptotic theory. No equality between
lambda_nn and lambda_linear is assumed. No matching by tallest validation peak.
Report shape/peak location/E1 and training-budget stability; L2 need not make
the nonlinear model closer to a converged linear solution. Finite-time effects
identified in the preceding linear experiment are unresolved.

## Validation and budget
Three tests pass: exact extra gradient lambda_nn*theta for all leaves;
zero-L2 agreement with previous updates and explicit-L2 Adam agreement with
independent optax.adam; chunked data identity and linear feature contraction.
Resume checkpoint stores model, optimizer, RNG and update index atomically in
one msgpack, every1000 updates. Resumes verify source/dependency/data hashes.
OS worker lock prevents duplicate execution. Deadline168h from launch.

Real n1080 ell30300 benchmark: .1412-.1471 seconds/update across arms;
data generation22.1s; observed process working set about6.18GiB.
Original 7-tau plan was143.7h pure training /179.6h with25% margin.
Dropped tau.95, keeping both tau1 and31/30: revised 6-tau plan is123.2h pure
training /154.0h with25% margin (~6.4days). Estimates are not guarantees;
computer availability/load and evaluations affect completion time.

Run: .venv/Scripts/python scripts/sweep_softmax_l2.py
Plot: .venv/Scripts/python scripts/plot_softmax_l2.py
Outputs: runs/softmax_l2_gamma001_v1; results/tables/softmax_l2_gamma001_v1.csv;
results/figures/softmax_l2_gamma001_32000.png and *_linear_reference.png.
Original PDFs, upstream code, previous runs and research_context.md preserved.
Additional validation: atomic msgpack checkpoint round trip preserves the exact next optimizer update and minibatch RNG draw; PASS.


## Authorized reboot recovery (2026-11-12 KST)

User requested deadline adjustment relative to the reboot and checkpoint resume. Reboot:2026-11-12 05:35:11.5 KST; resumed:10:12:55.6 KST. Added only4h37m44s of reboot-to-resume downtime to the old absolute deadline. New deadline:2026-11-14 08:39:32 KST. No fresh168-hour budget. Previous deadline/status/logs are backed up in the run directory; resume_20261112T011255Z.json records the authorization and exact calculation. Completed47 32k jobs and96 16k jobs are preserved.
