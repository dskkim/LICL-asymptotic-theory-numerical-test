# Matched comparison preparation, 2026-11-18

Remaining affine n990/p0/r2: curvature-only audit at the exact latest checkpoint, no new optimization. Three directional finite-difference tests pass (best relative errors 8.77e-8,2.93e-8,3.71e-8). Symmetry error0. Thresholded positive-spectrum condition8.94e9; diagonal scaling5.59e9. Minimum eigenvalue-3.56e-5, maximum12.77. This is an ill-conditioned nonstationary endpoint, not evidence of a global minimum or a derivative bug. Gradient relative0.652 vs criterion1e-3; original source SHA verified unchanged. Wall-clock interruption consumed part of its earlier budget. Audit source: scripts/diagnose_remaining.py and runs/stationary_full_sweep_v4/remaining_diagnosis_20261118.

User requested equal tau/pool/dataset comparison of affine full, bias-free full and reduced ridge. Full next-stage size remains under explicit selection (19 equally spaced tau .40:.05:1.30, B2/R4 first recommended; alternatives B8/R8 or existing11 tau). No large final ensemble has been launched.

Common preparation independent of that selection: bias-free tau .45,.55,.95,1.05,1.10, eachB2/R4=40 new models. Every input and evaluation context is read from existing affine cache, checked by hash; fixed init301 and unchanged full KQV objective/acceptance/perturbation routines. No accepted model is retrained. Conditional V is analytically eliminated, Q/K remain trainable; full QKV saved. Existing reduced and affine outputs preserved. Initial bounded solver failure is recorded and other independent jobs continue; no automatic acceptance or unbounded retry. Persisted4h maximum/model includes certificates and interruption time; existing fit phase limits may stop earlier. Reports include complete within-pool ensembles only and retain strict RMS1e-5 verdict. B2/R4 remains descriptive. Full factor L2 is not Gamma ridge.

Command: .venv/Scripts/python.exe -B -u experiments/theory_full_kqv_control/match_existing.py
Run: runs/theory_full_kqv_match_existing_v2
Results: results/tables and figures/full_kqv_matched_v2
Actual per-model status and checkpoints: runs/theory_full_kqv_sweep_v1
Same worker.lock prevents duplicate bias-free workers. Re-launch with new log filenames. Larger ensemble budget must be selected before dependent work starts.

## Resume 2026-11-18 after maintenance
The documented maintenance interval468.35s was excluded exactly once; the active model retains44.38s already spent. New match worker uses active monotonic seconds, persists every10s and at job end. A sudden crash can leave up to approximately10s unrecorded; this accounting granularity is not a convergence tolerance. Existing checkpoint SHA verified before resume. Prior expired affine recovery budgets unchanged. Actual model budget remains4h including certificates.

Local supervisor supervise_match.py watches the existing worker every30s and restarts absent workers from checkpoints with separate logs. Original worker.lock prevents duplicates. Intentional pause must first write runs/theory_full_kqv_match_existing_v2/PAUSE_REQUESTED or set paused_by_user, then stop worker. Three restarts within10min stop automatic retries and require diagnosis; never silently weaken certification. Power loss/forced OS shutdown cannot be prevented by this supervisor. The hourly app check was reactivated.

Final grid .4:.1:1.4 B8/R8 is conditionally authorized after an effective optimizer verification. Config is experiments/full_kqv_final_v1/config.json, not launched. The same difficult affine checkpoint is compared with plain trust and fixed SPD curvature-coordinate trust120s each. Transformed objective/gradient/Hessian are mathematically equivalent, verified by directional finite differences; eigenvalue clipping defines only an invertible coordinate map. Original factors and acceptance are preserved. Production adoption requires existing gradient/objective/two-perturbation certificate, not a desired peak shape or objective reduction alone.
