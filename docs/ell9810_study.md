# ell=9810, B=4, R=4: next three-model study

New run: runs/ell9810_b4r4_v1. Configuration: configs/ell9810_b4r4.json. Root path, all old runs, results and pause sentinels remain unchanged. Old tau1.1 finite-budget continuation is not resumed.

Data: d30 k15 sigma0.3 ell9810 gamma1/300. Tau .3..1.4 by .1 (12 points); B4 R4, 192 datasets per model, 576 endpoints including direct ridge. This keeps the most recent tau.3 extension. Seeds are the previous pool/dataset/evaluation/init seeds, but contexts must be regenerated for the new ell. Common evaluation contexts M4096 per pool/split are cached once. Source initialization of affine factors is copied and hashed, never obtained from the Gamma optimum.

Reduced ridge: mean MSE + (2e-5/d)||Gamma||². Full models: mean MSE + (1e-6/2)||theta||². No equivalence between these penalties is asserted. Affine attention scale (ell+1)/sqrt(d); bias-free scale (ell+1)/ell. Both are explicit arguments to canonical src/licl models. New source code has no hardcoded old ell in the active kernels.

Pilot: actual n630 pool0/data0, all three models. Explicit-token vs compressed prediction and directional gradient checks first. Data generation and exact reduced ridge timed. Full models run concurrently, CPU4,5 and6,7, one BLAS thread each, below-normal priority. 300s baseline optimizer guard plus up to120s for each of two independent perturbation fits. Same gradient1e-3, relative objective difference1e-7, ICL/IDG RMS1e-3 gate, with strict RMS1e-5 flag retained. A missing/failed certificate blocks long-run launch. The pilot is not an ensemble estimate and no E1 can be claimed from one dataset.

Entry point: .venv/Scripts/python.exe -B -u scripts/run_study.py --mode pilot --start-if-pass
It launches the supervisor only if both full models and ridge pass. Otherwise pilot_gate.json records the unresolved condition. A pilot pass establishes numerical feasibility at one tau, not convergence of all future models.

Long-run worker: first-pass900s then difficult cases deferred; historical active budget7200s/model retained. Checkpoints every approximately20s, including full learned factors, predictions and hashes. Phase histories archived between sessions. 168h wall guard starts only on a passing pilot and is a maximum, not an ETA guarantee. Existing completed new-run pilot endpoints are reused. Unknown errors are recorded without replacing them with certified results. Supervisor restarts unexpected process exits at most3 per10min; a pause sentinel takes precedence. Existing hourly app monitoring targets this run, not the old study.

Report: scripts/report_study.py. Only common complete R4 ensembles across all three models enter curves; coverage.csv retains missing/uncertified counts. Raw EQ=E0+E1 and unbiased R/(R-1) E1 are distinct. Four-pool bootstrap is reported only for B>=4; no spurious B1 errorbar. Configuration, sources and timing are stored in the run directory.

No new finite-budget exception to certification is assumed from the earlier ell3270 tau1.1 decision. If difficult cases exceed budget, report diagnostics and missing coverage. Do not discard seeds or select results for visually desirable peaks.

Pilot supplement: first bias-free 300s endpoint had gradient ratio1.05886e-3 (5.9% above threshold), so one additional300s continuation from the same checkpoint was allowed before any main launch. First gate and uncached data timing are archived as *_first.json and data_benchmark_uncached.json. No tolerance change. Active7200s cap and main absolute deadline include perturbation certification, with checks at optimizer evaluation boundaries.

Pilot completed: both full models passed original and strict RMS1e-5 certificates. Affine109.422s; bias-free305.609+327.110=632.719s total including extension/certificates. Shared uncached data56.219s, direct ridge0.062s. Conditional supervisor launched and all three workers verified running. Tau.7-only bias-free extrapolation33.75h is not an overall ETA; peak cases unknown. Hourly monitoring active; old run still paused. Detailed pilot_summary.json saved in results/tables/ell9810_b4r4_v1.
