# Prediction tolerance policy and precision audit — 2026-11-16

User explicitly authorized changing ONLY prediction RMS agreement from1e-5 to1e-3. Relative gradient<1e-3 and relative objective difference<1e-7 remain unchanged. Same factor-L2 objective, data, initialization, conditional solve and independent perturbations. Applies uniformly, not selected by desired peaks. This is a post-observation protocol amendment, not the original strict protocol.

Command: `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/relaxed_stage1.py`.

All old strict tables/figures and accepted records are snapshotted in runs/stationary_full_sweep_v4/relaxed_stage1_20261116. Dataset1 recovery is copied; original strict failure certificate and status are unchanged. New dual_acceptance.json explicitly stores strict_pass and relaxed_pass. Separate acceptance manifests record every model's category. The original experiment config remains unchanged; the new policy.json defines this run. Existing accepted29 models remain valid under both prediction thresholds. Dataset1 is newly accepted only under relaxed prediction agreement (now30 main models).

No extra training was needed to reevaluate this saved certificate. Main queue cap56, same absolute deadline2026-11-16 06:48:44 KST, same CPU affinity and OS lock. Complete per-pool blocks trigger reports; any model failing the amended criteria stops queue expansion. No silent exclusions and no56+ expansion.

precision_audit.py compares unbiased E1=mean_j var_r(f_rj,ddof=1) on each complete R4 pool against substitution of available lower-gradient trust perturbation endpoints. Both perturbation indices are checked separately; no selecting an endpoint by E1 shape. Other predictions stay fixed. Report refined_models and full_refinement_available. Zero delta with zero refined models is NOT precision evidence. The saved checkpoint gradient must be lower than the baseline's gradient to count as a refinement. These are finite-context sensitivity measurements, not proof of global minima or statistical uncertainty.

Prospective sensitivity screen: absolute E1 change<1e-3 AND relative change<1% when baseline E1>=1e-3; for smaller E1 use the absolute screen. These are practical numerical tolerances and must also be considered alongside peak-valley contrast and pool variation. Missing refinements must be disclosed, and passing a partial substitution must not be called a full-ensemble precision certificate. The per-model predictions and old strict verdicts are preserved so all curves can be reproduced under both policies.

Outputs: results/tables/stationary_full_sweep_v4/precision_audit.json and precision_sensitivity.csv, plus ordinary pool/summary/coverage reports. Figures now label the amended prediction tolerance. The strict figures snapshot remains available locally.
