# Matched optimizer comparison and conditional stage-one continuation

2026-11-15 user authorization: verify curvature at the same failed checkpoint, compare trust-region and L-BFGS briefly without relaxing acceptance, and continue only to 56 models if a stable method is found.

Entry point: `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/compare_continue.py`.

The iteration500 full-parameter checkpoint is copied unchanged into `runs/stationary_full_sweep_v4/optimizer_compare_20261115/initial_iteration500.npz`. Float64, same actual contexts, factor-L2 1e-6, original conditional SVD objective. Whole objective and derivatives are divided by lambda_NN as in the existing code; the minimizer is unchanged. No Gamma-ridge substitution.

Three fixed random Hessian-vector directions are compared to central differences of the analytic conditional gradient at three step sizes (1e-3,5e-4,2.5e-4). At least one step size per direction must have relative error below1e-4 before optimization starts. Evidence and checkpoint SHA256 are saved. This is a local diagnostic, not a proof for every subsequent parameter value.

Methods: L-BFGS-B (maxcor30, maxls40, ftol1e-15) and scipy trust-krylov (exact analytic reduced Hessian, initial radius0.1, max radius10). Same initial factors; each at most900 seconds or1500 iterations. Checkpoints/metrics every5 callbacks and at optimizer exit. Each eligible endpoint gets up to300 seconds for the existing independent two-perturbation stationarity certificate. Optimizer success flags alone do not authorize acceptance. Acceptance tolerances are unchanged. Both methods run before selection; select a certified method by measured runtime, never by a desired peak shape.

Only if a method passes, the original B2/R4/7tau first stage proceeds. Previously accepted jobs are revalidated and skipped. Original solver pipeline is retained for new jobs; an uncertified endpoint gets the selected recovery method under the same budget. If this also fails, the queue stops, with no silent exclusion. At most56 models, no B4/B8 expansion. A single fixed12-hour deadline is stored at first launch, shared by comparison and continuation; rerunning does not reset it. Source and checkpoints from earlier studies remain preserved. Results are regenerated at each completed pool/dataset block. Original main status may remain blocked; the authoritative orchestration status is optimizer_compare_20261115/status.json.

No numerical pass is asserted by this document; inspect curvature_validation.json, comparison.json, selection.json and status.json for actual outcomes.
