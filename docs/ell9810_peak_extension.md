# Peak uncertainty extension — 2026-11-25

Authorized six tau: 0.4, 0.5, 0.6, 0.9, 1.0, 1.1; B=5, R=5.
Only bias-free full KQV and direct Gamma ridge. Affine recovery continues unchanged.
Per model: 96 existing certified results reused, 54 new results; target 150.
Each tau adds datasets r4 in pools b0..3 and r0..4 in new pool b4.
Parent results and evaluation contexts are copied with byte SHA256 verification.
Accepted records retain original config hash and point to the original provenance.
No scientific settings, seeds or convergence tolerances changed.
Canonical Study optimizer and certificate are reused unchanged. CPU6/7, BLAS1,
below-normal priority. Original affine CPU4/5 allocation unchanged; shared hardware
contention remains possible. Both models run sequentially in the new worker.
Parent absolute deadline is inherited; active 7200-second per-model cap remains.
First pass 900 seconds, difficult models deferred to recovery. Checkpoints and budgets
survive restart; process-level exits retried at most three times. No unbounded retry.

Prepare: `.venv/Scripts/python.exe -B scripts/run_peak_extension.py prepare`
Run: `.venv/Scripts/python.exe -B -u scripts/run_peak_extension.py supervise`
Report: `.venv/Scripts/python.exe -B scripts/report_study.py --config configs/ell9810_peak_b5r5.json`

Only complete certified 5x5 ensembles appear in curves. E1 is calculated within pool;
raw EQ=E0+E1 and R/(R-1)-corrected E1 are saved separately. Pool bootstrap 95% CI
with five pools remains exploratory. Paired differences (.5-.4), (.5-.6), (1-.9),
(1-1.1) use the same pools, not overlap of separate marginal CIs. These are sampled-point
comparisons, not proof of continuous local extrema; no multiplicity adjustment.
