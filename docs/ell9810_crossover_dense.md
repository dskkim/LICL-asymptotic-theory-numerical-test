# Crossover refinement: tau0.45/0.55, B6R6

User authorized 2026-11-26. Config: configs/ell9810_crossover_dense_b6r6.json. Run: runs/ell9810_crossover_dense_b6r6_v1. Execute .venv/Scripts/python.exe -B -u scripts/run_crossover_dense.py supervise.

Two sample sizes n405/n495, six original pools, six independent datasets per pool. 72 datasets,144 iterative full-model fits and72 direct ridge solves. Same ell9810/sigma0.3/regularization/initialization as parent. Evaluation files copied from completed B6 parent and SHA256 checked. Training data are fresh for these n, deterministic shared seeds across architectures. Existing studies are untouched.

Existing canonical solver and certification unchanged. First pass900 active seconds/model, difficult models deferred to recovery, total7200 seconds/model. Existing absolute deadline inherited, never silently extended. Worker uses logical CPUs6/7, single BLAS thread, below-normal priority. It waits for6GiB available memory before each job to reduce interference with existing workers; this is not a guarantee of zero shared-resource contention. Pause sentinel and checkpoints retained; completed jobs skipped. Supervisor retries process crashes up to3 times; per-job errors preserved and revisited in recovery.

Reporting after each pool pass uses certified, matched ensembles, pool bootstrap and EQ decomposition validation; complete points shown only after B6R6 certification. Intermediate coverage explicitly distinguishes incomplete and uncertified. This new two-point report must later be combined with existing0.4/0.5/0.6 points without treating different ensemble sizes as matched. Existing affine0.5 remainsB4R4; theory_full/ridge0.5 haveB6R6. Use common-pool paired contrasts (and a common R subset where required) to localize the sampled peak; do not infer significance from overlapping marginal bars alone.

Validation performed: source AST, config invariants,12 evaluation-file hashes, empty-result report smoke test. No new convergence claim at launch.
