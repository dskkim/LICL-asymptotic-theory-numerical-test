# Tau extension, authorized 2026-11-16

32 new models: n=990,1080,1215,1350 (tau=1.10,1.20,1.35,1.50), B=2, R=4, init301. Run tau-major; no additional points authorized. Existing 56 checkpoints and tables remain intact. Shared job directories have unique n keys; new run status is runs/stationary_full_sweep_v4/tau_extension_20261116.

Data/model/objective and conditional SVD + curvature/trust recovery use the validated stage-one implementation. Full factor L2=1e-6, matched Gamma ridge=3e-5 with MSE+(lambda/d)||Gamma||^2; not equivalent regularizers. Ridge normal equations residual <1e-8. Same pool/evaluation contexts; dataset seed rule unchanged. New models start from original init301, not a nearby tau solution.

Acceptance: relative gradient <1e-3, relative objective difference <1e-7, two perturbation prediction RMS <1e-3. Strict 1e-5 verdict retained separately. Bounded three retries per model, checkpoints preserved; failed models never accepted. No global deadline. OS lock excludes duplicate workers. Old solver per-attempt time safeguards remain.

Run: `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/extend_tau.py`

Report: `.venv/Scripts/python.exe -B experiments/stationary_full_sweep_v4/scripts/report_extension.py`

New combined PNG/PDF and CSV outputs: results/figures/stationary_full_tau_extension and results/tables/stationary_full_tau_extension. Reports after each completed pool; tau completion marker only after all eight models accepted. E1 is formed within pools; raw EQ=E0+E1 checked, R/(R-1) corrected E1 plotted. B2 is descriptive, no reliable population CI. Precision audit states available refinement coverage. Parameter archives retain raw and effective coefficients. No second peak assumed; unresolved models and boundary maxima must be reported.
