# Reproduction and checkpoint continuation

Run from the project root using `.venv/Scripts/python.exe -B`. Cached training data and evaluation contexts under `runs/full_linear_fig5a_main_v1` are prerequisites; hashes are asserted. Do not delete or overwrite those original files. Raw runs are intentionally not in Git.

## A

```powershell
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/ridge_statistics.py --validate
.venv/Scripts/python.exe -B -u experiments/ridge_statistics_stationarity_v3/scripts/ridge_statistics.py --pools 16 --datasets 8
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_statistics.py
```

The run skips saved dataset solutions. The same configuration must be retained. Source seed rules, exact moment equations and bootstrap design are in README.md and A_RESULTS_KO.md.

## B Python entry points

The following calls describe the successful routes. Run them with the project interpreter; existing converged endpoints are skipped. For a genuinely independent replication, use a separate output root rather than erasing this study.

```python
import sys
sys.path.insert(0, 'experiments/ridge_statistics_stationarity_v3/scripts')
import stationary_newton as sn
import variable_projection as vp
import projected_newton as pn
from certify_stationarity import certify
sn.validate(); vp.validate(); pn.validate()
vp.fit('full', 301, 100, n=630)
pn.fit('full', 301, n=630, maxiter=60)
vp.fit('full', 302, 200, n=630)
vp.fit('full', 302, 1000, n=630)
vp.fit('both', 301, 200, n=630)
vp.fit('both', 301, 1000, n=630)
vp.fit('full', 301, 1000, n=450)
vp.fit('both', 301, 1000, n=450)
certify(sn.NEW/'varpro_both_n450_seed301', 450, 'both')
vp.fit('full', 301, 325, n=900)
pn.fit('full', 301, n=900, maxiter=60)
```

The n900 H-only diagnostic continued a285-update variable-projection checkpoint with60 conditional Newton updates and did NOT converge. Its status is preserved. It is not a prerequisite to claim success at n630 and must not be plotted as a converged n900 result.

SVD conditional minimization and Schur Newton operate on actual factors, without a Gamma reference optimum. L-BFGS resumes restore factors and diagnostics but rebuild curvature history; this is numerical reproducibility, not bitwise replay of interrupted optimizer internals. Stored histories and source.json identify actual continuation points. Full301/n630 was continued across the30-update Newton checkpoint and passed at34. Independent-seed302 passed at245; H-only n630 passed at345.

## C

```powershell
.venv/Scripts/python.exe -B -u experiments/ridge_statistics_stationarity_v3/scripts/architecture_queue.py --pool 0 --datasets 4
.venv/Scripts/python.exe -B -u experiments/ridge_statistics_stationarity_v3/scripts/architecture_queue.py --pool 1 --datasets 4
```

Each pool takes an OS file lock, validates the B stationarity gate, skips accepted markers, and stops on an unaccepted model. Two n630 endpoints from B are reused without training. All other jobs start from masked original seed301. No failed models are silently excluded to produce a favorable ensemble.

Two model certificates initially failed: pool0/dataset2/no_bias and pool1/dataset1/full. `refine_architecture.refine(pool,dataset,variant,strict=True)` was used after retaining previous factors and certificates in backup subfolders. It requests gtol1e-8 and prevents prediction-window early exit from preempting that stricter criterion. The original prediction threshold1e-5 and objective are unchanged. Both passed fresh local-perturbation certificates. Re-running that refinement on an existing backup is intentionally refused; completed queues should simply be resumed.

## Final reports

```powershell
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_stationarity.py
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_architecture.py
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_gamma_reference.py
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/report_historical_reference.py
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/audit_architecture_factors.py
.venv/Scripts/python.exe -B experiments/ridge_statistics_stationarity_v3/scripts/summarize_architecture.py
```

The complete summary asserts all32 matched model results. PNG/PDF and CSV are in the corresponding results directories. `provenance_BC.json` records package versions, source hashes, CPU affinity and observed C wall interval. `RESULTS_KO.md` separates demonstrated findings from unresolved hypotheses. No automatic recurring task or GitHub push is needed.
