# Approved weak-regularization comparison (2026-11-11)
Baseline remains untouched: AdamW lr=1e-4, decay=1e-4, explicit L2=0.
Additional arms: decay=0 with explicit L2=0 or 1e-6. Objective: minibatch mean squared error + lambda_nn/2 times sum of all parameter squares, including biases. Neither is identified with effective-Gamma ridge lambda_theory=3e-5.
Each arm uses n=450,630,900, B=2, R=4 (24 models), same deterministic contexts, initialization301 and minibatch streams as baseline. Compare only matched B2/R4 ensembles. Pool ensembles are never mixed. Held-out sensitivity analysis must be identified as such; do not select by desired peaks.
Queue starts after all baseline stages complete, never concurrently. Both arms finish128k before either extends to1.1M. Checkpoints8k/32k/64k/128k/256k/512k/1.1M include training MSE, penalty, full objective gradient norm and common-context predictions. Optimizer and deterministic minibatch position restore every1000steps.
Original baseline absolute96h deadline applies to all arms, not a new96h allowance. Queue requires3.7h remaining for short comparison,14.7h for extension; otherwise reports insufficient_budget. No extension beyond deadline. Estimates are not convergence guarantees.
Commands from repository root:
.venv/Scripts/python.exe -B -u experiments/full_linear_fig5a/scripts/queue_weak.py
Manual checkpoint resume: .venv/Scripts/python.exe -B -u experiments/full_linear_fig5a/scripts/run_weak.py --arm no_decay --phase 1
Use phase2 only after both short arms complete and budget remains; arm l2_1e6 for second condition.
Separate run folders full_linear_weak_no_decay_v1 and full_linear_weak_l2_1e6_v1 preserve baseline. Results in identically named tables/figures directories. Compare E1 finite and corrected estimators, pool variability and training-budget dependence. Three locations alone cannot establish two local maxima.
