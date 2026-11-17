# Additional four-hour recovery, authorized 2026-11-17

Scope: only13 unresolved models, no new tau points. Affine full: n990 pool/data(0,0),(0,1),(0,2),(1,2),(1,3). Bias-free theoretical full: n630,p0,r2 and n900 all exceptp1,r0. Existing accepted83 affine and24 bias-free checkpoints are not retrained. Earlier failed artifacts and strict decisions remain intact.

Two independent workers: affineCPU4,5 and bias-freeCPU6,7, below-normal priority, one BLAS/OpenMP thread before imports. Physical cache/memory contention remains. Per-model additional wall-clock deadline14400seconds includes optimization and perturbation certificates, begins on first recovery visit, is persisted, and does not reset on restart. Reporting after a job is outside its training budget. Final queue limit20h affine and32h bias-free, plus loading/reporting/OS delays; these are budget envelopes, not convergence guarantees. No global scientific deadline. Accepted jobs skip. Expired budgets do not restart automatically.

Affine resumes latest saved trust or diagnostic L-BFGS checkpoint. Alternating bounded L-BFGS and trust chunks (<=1800seconds each) use larger iteration ceilings; successful gradients trigger original two-perturbation trust certificate. Bias-free resumes certified_candidate.npz (uncertified endpoint name inherited from original runner), continuing L-BFGS/trust and exact block-SVD; both original perturbations reoptimized. Numerical criteria unchanged: relativegradient1e-3, relativeobjective1e-7, bothsplitpredictionRMS1e-3; strict1e-5 separately. No parameter, data, loss, scaling, architecture or seed changes. Optimization budget depends on unresolved status, not observed test error or desired peak.

Original sources copied and SHA recorded. Each round writes its own history/checkpoint. Bias-free public predictions update only after new acceptance, with old predictions backed up in recovery; original result.json failure remains preserved alongside new accepted.json. Local convergence does not imply global optimality.

Commands:
- `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/recover4h.py`
- `.venv/Scripts/python.exe -B -u experiments/theory_full_kqv_control/recover4h.py`

Runs: runs/stationary_full_sweep_v4/recovery4h_20261117 and runs/theory_full_kqv_recovery4h_v1. Original process locks prevent duplicate workers. Re-launch logs must use new filenames to preserve existing logs. Report programs unchanged, complete within-pool ensembles only. Failure and completion JSON retained. Destination for user-authorized completion/stoppage message: experiments/theory_full_kqv_control/notification_destination.json; chat message delivery does not establish device push delivery. No new scheduled automation created.

Prelaunch verification: all13 sources exist and have no accepted marker; syntax passes; bias-free model deadline exception is exercised; no competing worker. Original report/gradient/certificate routines reuse previously verified code. Both workers observed running with separate PIDs and no initial stderr.

## Final-stage plan and timing interpretation

Keep uniform tau spacing when the final interval is selected after peak localization; no need to prespecify a1.5 endpoint. Final original repetition targetB8/R8 means64 learned models per tau per architecture. Successful-model median-time extrapolation only (not a forecast for failed jobs): affine tau1.10 about66h/tau,1.20 about17h,1.35-1.50 about14-15h; bias-free .5 about2.7h,.7 about4.4h,1.2 about5.2h. Bias-free1.0 has onlyone success (~10min), so a reliable forecast is unavailable. These estimates exclude data generation for new pools/evaluation and reports, assume comparable hardware load, and do not guarantee that new datasets converge. A universal4h cap for64 models would be256h per architecture/tau and is not an expected runtime or an authorized new final sweep.
