# Tau 1.1 finite-budget completion (2026-11-24)

The user authorized completion without requiring the existing stationarity certificate. Only affine tau=1.1 changes. Bias-free and Gamma-ridge results remain unchanged. No new parameter sweep.

Saved histories of pool2/data0..3 and pool3/data0 show no universal plateau: 30–60-minute flat regions can resume changing. Two certified examples required about 120 and 187 active minutes including preparation/certification. Thus two hours is a pragmatic finite-training budget, NOT an empirically guaranteed convergence time.

Implementation: `finite_tau11.py`, selected by `runs/full_kqv_final_v1/tau11_finite_policy.json` in the existing worker. Existing supervisor, locks, optimizer, data, seeds, checkpoints and certificate remain. Existing active time counts toward 7,200 seconds. Historical longer endpoints are preserved, not retrained or truncated. All 55 remaining endpoints are retained; 51 require additional computation at transition. Up to about 96 CPU-worker hours plus overhead; overall deadline set to 108 hours from policy creation. Downtime does not consume model active budgets; absolute overall deadline is separate.

After at least 60 active minutes, compare saved endpoints spanning at least 1,700 seconds (approximately 30 minutes with phase-save overhead). Objective change <1% and normalized prediction RMS <1% in BOTH IDG and ICL, including intermediate endpoints, permit early termination. RMS is divided by max(1, RMS of reference predictions). These are screening thresholds, not relaxed stationarity criteria and not inferred from peak shape. At two hours stop even if screening fails. Save the reason and metrics.

`accepted.json` remains exclusively certified. Uncertified snapshots and hashes are saved under `finite_budget_endpoint/` with `finite_budget.json`. Mixed historical budgets must be disclosed. Pool bootstrap cannot quantify optimization error. Later compare shorter/longer saved endpoints and E1; do not claim all results converged.

The five-model phase history evidence is `runs/full_kqv_final_v1/tau11_budget_evidence.csv`. Recorded training phase seconds exclude preparation/certification and are not the active budget ledger. Tests cover stable plateau, objective change, intermediate prediction excursion and insufficient window; syntax checked for all changed scripts. Unexpected process exit is handled by the existing supervisor; per-job failures are retained and other jobs continue. Three attempts maximum, then report unresolved jobs rather than loop forever.
