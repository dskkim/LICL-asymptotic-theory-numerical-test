# Trust-region perturbation verification, 2026-11-15

User approved continuing the same two perturbation checkpoints with trust-region, preserving criteria, and continuing to first-stage56 only after stability certification.

Command: `.venv/Scripts/python.exe -B -u experiments/stationary_full_sweep_v4/scripts/trust_certify_continue.py`.

Original comparison outputs are copied to runs/stationary_full_sweep_v4/trust_certificate_20261115/baseline; originals remain unchanged. The trust-krylov baseline is fixed. Start from certificate_perturb0/1.npz, i.e. the existing250-iteration L-BFGS endpoints of the original seed991201/991202 relative1e-3 perturbations, not newly sampled favorable perturbations. Same objective and actual contexts. Each trust-krylov refinement is capped at900seconds/500iterations, with metrics and checkpoints every5callbacks. Comparison of predictions is always to the fixed baseline (not a duplicate final save).

Both endpoints must have relative gradient<1e-3, relative objective difference from baseline<1e-7, and ICL/IDG prediction RMS difference<1e-5. Baseline gradient must also pass. Neither optimizer success flag nor low training MSE is sufficient. This is the pre-existing independent perturbation certificate with only the recovery optimizer changed; local robustness is not global optimality.

The original comparison's absolute twelve-hour deadline is shared, not reset. OS lock avoids duplicate workers. On certificate failure, stop. On success, register the certified baseline and continue original B2/R4/7tau stage only, skipping/revalidating accepted jobs; use trust-region perturbation verification for any required fallback. Stop on new uncertified model or deadline, no silent exclusions. No56+ expansion.

Actual status: runs/stationary_full_sweep_v4/trust_certificate_20261115/status.json. Logs: trust_cert_worker.log/trust_cert_error.log. Original comparison status is historical. Numerical results are pending and must be read from trust_certificate.json and per-perturbation diagnostics.

## Observed result
Both saved perturbations passed unchanged independent certificate thresholds. Trust-region refinement took14 and19 iterations (59.719 and69.672seconds). Relative gradients8.079e-6 and2.632e-5; ICL RMS differences9.831e-7 and3.319e-6; IDG1.631e-7 and5.649e-7; objective relative differences3.84e-15 and6.00e-14. Baseline gradient8.49e-6. Both scipy runs reported a failure-to-predict-improvement termination message; acceptance is based on independently recomputed metrics and same-baseline agreement, not optimizer success flags. No thresholds were relaxed. This supports local robustness to the tested perturbations, not a global minimum/unique solution claim. It also supports that the prior L-BFGS perturbation failure was insufficient reoptimization rather than evidence of unstable predictions.

The baseline was accepted as model29 and the first-stage queue started; already accepted models are revalidated/skipped. No full-stage completion is claimed here.
