# Repository publication snapshot — 2026-11-22 KST

This update publishes existing source and saved reports; no worker, optimizer, report generator, dataset, or checkpoint was executed or modified during publication. The full-model calculation remains managed by the other chat. No tau hold was cleared.

## Reading order

- experiments/full_kqv_final_v1/README.md, config.json: current matched study.
- common.py, worker.py, supervise.py: shared data, active budgets, reuse, recovery and holds.
- experiments/theory_full_kqv_control/pilot.py, trust.py, sweep.py: bias-free KQV and conditional/curvature/block solvers.
- experiments/ridge_statistics_stationarity_v3/scripts/variable_projection.py and projected_newton.py: affine conditional SVD and curvature solver.
- experiments/full_kqv_final_v1/report.py and report_ridge_complete.py: matched full comparison and complete ridge-only reference.

## Result scope

- results/{tables,figures}/full_kqv_final_v1: current saved matched report, incomplete full-model coverage. Consult coverage.csv rather than inferring completion from curves. reduced_linear_attention_full_* and reduced_linear_attention_complete are the separate completed 704-dataset B8/R8 ridge reference.
- full_kqv_matched_v2 and theory_full_kqv_sweep_v1: historical matched/pilot-ensemble reports, not the final target.
- stationary_full_tau_extension: historical affine range extension, with incomplete coverage and available-endpoint precision audit. Do not interpret refinement checks as full reoptimization of every model.

Reports are existing on-disk snapshots, not regenerated during publication; live local files may subsequently advance. File hashes and independent CSV decomposition checks are recorded in publication_20261122_manifest.json. The manifest does not constitute rerunning training or independently recertifying every checkpoint.

Raw EQ=E0+E1 uses denominator R. Plotted E1 is R/(R-1) corrected where labeled; corrected E0 is separate. Bootstrap intervals/paired contrasts must be interpreted with their coverage and multiplicity notes. Factor L2 is not RLA. Stationarity is local, not proof of a global optimum. Evaluation sets have prior calibration use and are not untouched holdouts.

## Excluded

Raw datasets, checkpoints, runs, environments, logs and local notification routing remain local. Older retired study results are not swept into this update. Recovery requires local checkpoints; the Git repository provides source, configuration and compact reports.
