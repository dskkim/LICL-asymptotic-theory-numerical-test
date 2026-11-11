## Priority change authorized 2026-11-11
This section supersedes the original queue order below. User requested explicit L2 priority to avoid further AdamW baseline cost. Baseline stage2 is complete (72 models at1.1M); stage3 paused with optimizer checkpoint preserved. Do not resume baseline automatically.
Run only decay0, explicit lambda_nn=1e-6, Adam optimizer (implemented as AdamW with zero decay), lr1e-4. Three tau x2pools x4datasets=24 models. Finish128k across all24 then extend to1.1M within original deadline. The no-decay/no-L2 arm remains deferred; queue does not launch it. Report L2 checkpoints against matched baseline B2/R4; future expansion determined by convergence and reproducibility, not desired peak shape. Theoretical Gamma ridge is not quantitatively equivalent to factor L2.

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
