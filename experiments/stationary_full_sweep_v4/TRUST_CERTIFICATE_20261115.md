# Trust-region perturbation verification, 2026-11-15

User approved continuing the same two perturbation checkpoints with trust-region, preserving criteria, and continuing to first-stage56 only after stability certification.

Command: `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/trust_certify_continue.py`.

Original comparison outputs are copied to runs/stationary_full_sweep_v4/trust_certificate_20261115/baseline; originals remain unchanged. The trust-krylov baseline is fixed. Start from certificate_perturb0/1.npz, i.e. the existing250-iteration L-BFGS endpoints of the original seed991201/991202 relative1e-3 perturbations, not newly sampled favorable perturbations. Same objective and actual contexts. Each trust-krylov refinement is capped at900seconds/500iterations, with metrics and checkpoints every5callbacks. Comparison of predictions is always to the fixed baseline (not a duplicate final save).

Both endpoints must have relative gradient<1e-3, relative objective difference from baseline<1e-7, and ICL/IDG prediction RMS difference<1e-5. Baseline gradient must also pass. Neither optimizer success flag nor low training MSE is sufficient. This is the pre-existing independent perturbation certificate with only the recovery optimizer changed; local robustness is not global optimality.

The original comparison's absolute twelve-hour deadline is shared, not reset. OS lock avoids duplicate workers. On certificate failure, stop. On success, register the certified baseline and continue original B2/R4/7tau stage only, skipping/revalidating accepted jobs; use trust-region perturbation verification for any required fallback. Stop on new uncertified model or deadline, no silent exclusions. No56+ expansion.

Actual status: runs/stationary_full_sweep_v4/trust_certificate_20261115/status.json. Logs: trust_cert_worker.log/trust_cert_error.log. Original comparison status is historical. Numerical results are pending and must be read from trust_certificate.json and per-perturbation diagnostics.
