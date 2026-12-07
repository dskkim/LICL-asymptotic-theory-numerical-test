# AI 사용 기록

| 날짜 | 도구 | 작성 범위 | 근거 | 독립 검증 상태 |
|---|---|---|---|---|
| 2026-11-03 | Codex | 구조, 문서, 계획, ignore, Git 초기화 | research_context, 수업 PDF/노트북/코드, 제공 ZIP 정적 확인 | 원본 hash/Git root/ignore 점검. 수치·학습 검증은 미실행; 학생 검토 필요 |

후속: AI 생성 파일/함수, 사람이 수정한 부분, 실제 검증 명령/결과, 실패/제한, commit을 기록한다. AI의 재설명만으로 독립 검증을 대체하지 않는다.

## 기반 코드 작성

Codex가 config/data/model adapter/evaluation/baseline/provenance/training runner와 unittest를 작성했다. 원본 모델은 재작성하지 않고 ZIP에서 그대로 추출했다. 데이터/평가는 NumPy 기준 12개 테스트로 확인했으며, 이 확인은 AI가 작성한 테스트 실행 결과이고 학생의 최종 독립 검토를 대체하지 않는다. Oracle/noiseless least-squares/손계산 MSE가 독립 수학 기준이다. JAX 모델/학습 루프 실행 검증은 미수행. 상세 환경·명령은 implementation_status.md 참조.

2026-11-05: Codex가 CPU smoke notebook을 작성하고 원본 Flax 모델로 실행. 중앙차분과 autodiff 파라미터 방향미분 비교, 파라미터 변화 및 full train MSE 감소, 독립 ICL/IDG 평가와 직접 MSE 계산 대조. 실제 수치·seed·환경은 노트북 출력과 metrics.json 참조.

2026-11-05: 사용자 요청으로 Codex가 CPU tau ensemble 학습·재개·시각화 스크립트를 작성하고 실행. 원본 Flax 모델, 프로젝트 생성기 및 MSE 평가기를 재사용한다. 공통 test fingerprint 대조와 수치적 EQ=E0+E1 확인을 각 pool/checkpoint에서 수행한다. 1k 중간 결과를 16k/32k 본실험과 구분한다. Raw predictions, RNG/optimizer state, 환경·seed·hash가 저장된다.

2026-11-05: Query-only final-token optimization written and verified against original forward/all parameter gradients at ell=6/120/300 (initial and perturbed parameters) and a trained 32k checkpoint. Chunked generator reproducibility checked. CPU timing measured ell=1200/3000/6000/12000 and a real-data ell=4500 run (500 updates). Long sweep starts under user's 48h request; results are not yet available.

2026-11-07: Added linear_probe.py, linear_optim.py, sweep/plot_linear_adamw.py and five tests for direct-P ridge/AdamW calibration. Exact Gaussian sufficient-statistic derivation, independent token moments and Optax equivalence tested; all five tests passed. Full screening and convergence conclusions pending. See docs/linear_adamw_calibration.md.

2026-11-07 completion: linear AdamW calibration 80 datasets completed all checkpoints; 1520 CSV rows checked with EQ=E0+E1 residual <5.7e-14. Generated and visually reviewed 128k comparison and ridge-theory figures. Strong budget dependence; no stable transferable decay identified. Final test untouched.

2026-11-07: Added explicit_l2.py, l2_data.py, sweep_softmax_l2.py, plot_softmax_l2.py and tests/test_explicit_l2.py. Three tests passed for regularization gradient, optimizer equivalence and streamed data/features. Real ell30300 benchmark completed; reduced plan to6 tau for ~154h including25% margin. Loss definition and same-context linear reference documented in docs/softmax_l2_gamma001.md.

2026-11-09: User requested architecture-matched linear-attention swap alongside active softmax. Added isolated experiments/linear_swap_v1 src/scripts/tests to preserve active run source hashes. Four tests passed, including direct vs compressed forward/all gradients and independent token statistics. Raw and length-normalized variants separated; LayerNorm retained. Search candidates are calibration only.


## 2026-11-11: full-linear Fig.5A feasibility
Codex implemented exact Gram/scalar-readout reassociation with all2911 original Q/K/V/readout parameters trainable. Upstream forward/all-gradient/short-training comparisons and independent MP spectral quadrature verified the implementation and theory. CPU-only bounded pilots completed; no main sweep or final test. The initial900s pilot was incomplete. The scalar pilot recovered a WinError5 checkpoint replacement via bounded retry, preserving optimizer/data and the600s total computation budget;16 models completed in521.758s. Analysis was interrupted by an automatic approval-review usage-limit failure, then resumed without retraining. No independent human verification is claimed. Local Git author configured as requested; no remote or push.

2026-11-11: approved staged main worker, fixed deadline and per-pool E1 summaries.3 new schedule/resume/uncertainty tests passed. Corrected report-only title newline after syntax check; no training code or optimizer changed. Active softmax runtime-source hashes unchanged.


2026-11-11: Implemented matched-context reduced ridge diagnostic (24 direct solves; no new full training). Independently checked upstream n*lambda/d normalization, primal/dual solutions, cache-vs-token H, dataset/test hashes, and ensemble decomposition; aggregated all seven full-model checkpoints and prediction drift. Results and limitations in experiments/full_linear_fig5a/REDUCED_DIAGNOSTIC.md.

2026-11-11 follow-up: reused72 datasets for9-point reduced ridge; checked hashes/residual/ensemble identity. Ran6 bounded restricted AB factor fits with effective-RLA, independent directional gradients and exact-optimum checks. Original full-model learning was not resumed. Outputs and limitations in FOLLOWUP_NINE_AND_FACTOR.md.

2026-11-11: Same-objective/init float64 full-batch Adam vs existing L-BFGS, six bounded fits completed128k; independent gradient check passed. Exact frozen-checkpoint H/xx/self/bias decomposition on48 models, covariance bookkeeping and direct token/all-bias-zero tests passed. No original full-model retraining. Details in OPTIMIZER_AND_ABLATION.md.


## 2026-11-11 bounded Fig5A / symmetry diagnostic
Prepared isolated experiments/fig5a_symmetry_v1 code and source audit. Verified original-vs-associative forward, gradient and 10-step training for d40/d80. Derived the constrained original-factor Gamma mapping and checked direct original forward/Jacobian and constructive representability. Actual benchmark/outputs and remaining limitations are recorded in that experiment README and RESULTS. No original source or prior checkpoint modified. No new automation or hyperparameter search.


2026-11-12: kqv_convergence_v2 completed72 constrained RLA fits (no repeat in v3). ridge_statistics_stationarity_v3 adds16-pool/R8 direct-ridge statistics, exact Gaussian population moments, independent token and fitted-model MC checks, primal/dual residual checks, joint pool bootstrap and simultaneous contrasts. Full-model exact-Hessian and conditional-Q optimizer diagnostics are isolated; no architecture ensemble is claimed converged before validation. Original sources/checkpoints preserved; no new automation.


## 2026-11-12: v3 stationary-factor diagnostics
Implemented and independently checked actual-factor Hessian and conditional-Q Schur complement. Verified stationary full KQV endpoints at tau0.5/0.7/1.0 and two initializations at0.7. Retained failed acceleration and intermediate negative-curvature audits; excluded mislabeled brief450 refinement. Started gated matched architecture pilot only after stationarity; no new automation or push. Old Gamma-ridge72-model training not repeated.


## 2026-11-12: v3 completed architecture control
All32 matched tau.7 masks/datasets passed stationary/prediction checks. Two models failed local certification; those records were retained and refined with stricter numerical stopping, not changed penalties or acceptance thresholds. Verified full finite-R decomposition and component covariance identities. ICL effect consistent across2 pools; IDG architecture contrast changes sign across pools, reported without B2 significance claims. A1024 ridge solutions and all old checkpoints preserved; no push or new automation.


## 2026-11-12: authorized softmax reboot recovery
Read-only checkpoint/process inspection confirmed no worker. Backed up deadline/status/logs, added reboot-to-resume downtime (16664.0649721 seconds) to the existing absolute deadline, and relaunched the unchanged sweep script hidden. No model, optimizer, seed or checkpoint was modified.


## 2026-11-12 — Stationary full-KQV long sweep v4

Prepared an isolated adapter/finite queue around unchanged v3 SVD variable-projection and conditional curvature solvers, fixed explicit factor-L2 1e-6, paired direct RLA, hash-checked reuse, absolute compute deadline, pool-level reports and milestone-only Git publishing. Existing untracked conversation/intermediate results excluded. Independently checked adapter outputs/objective/gradients against v3; verified eight reused tau0.7 endpoints reproduce old per-pool EQ/E0/E1/MSE exactly; actual five-to-ten-iteration checkpoint continuation and duplicate-worker rejection passed. New-seed pilots and actual-context generation benchmark are recorded under the new run. Main expansion is conditional on completed pilot and measured cost; no peak-based tuning. Old results/checkpoints and current softmax worker preserved.

2026-11-15: Added bounded recover_20261115.py. User authorized continuation after deadline. Single n945/p0/d0/seed301 recovery only, one hour fixed deadline, Newton100 checkpoint backed up, max500 iterations, unchanged objective and stationarity tolerances. Syntax checked; numerical result pending. No main sweep restart.

2026-11-15: Independently inspected iteration100/500 and last50 diagnostics; recorded failed recovery in RECOVERY_20261115.md. No convergence criteria changed; no main sweep launched. User requested two-hour monitoring, configured separately. Proposed trust-region/HVP study is not yet implemented or executed.

2026-11-15: Implemented compare_continue.py: same-checkpoint HVP finite-difference validation, bounded L-BFGS-B/trust-krylov comparison, existing independent certificate, conditional stage-one-only queue. Syntax checked; worker started. All numerical outcomes recorded separately, no convergence claimed before evidence.

Actual checkpoint HVP validation passed: three directions, central differences at three step sizes; smallest-step relative errors3.6456e-6,6.6482e-6,9.0990e-6, decreasing quadratically. Optimizer comparison remains in progress.

2026-11-15: Comparison completed with no certified method. Recorded small-gradient trust-krylov endpoint and failed L-BFGS perturbation recovery separately; no claim of physical instability. Identified duplicate exit/callback drift zero in L-BFGS record, not used for acceptance. No further training launched.

2026-11-15: Implemented trust_certify_continue.py; same saved two perturbations, fixed baseline comparisons, same acceptance thresholds, inherited absolute deadline, conditional stage-one continuation. Syntax checked and actual worker start confirmed; numerical outcomes pending.

Observed trust perturbation certificate PASS for both original perturbations; recomputed gradient/objective/ICL/IDG metrics below unchanged thresholds. Saved evidence to results/tables/stationary_full_sweep_v4/trust_certificate_20261115.json. Stage-one queue actually started; no global-optimum claim.

2026-11-15: User approved bounded dataset1 continuation. Added resume_stage1_20261115.py: same saved trust-region endpoint, additional1800s optimizer budget, unchanged trust perturbation certificate, original absolute deadline and56-model cap. Generated interim PNG/PDF from complete R4 pools only, tau1.05 explicitly incomplete. No failed-model E1 included.

2026-11-16: User explicitly approved prediction tolerance1e-3 only. Implemented relaxed_stage1.py, dual strict/relaxed certificates, snapshots, and precision_audit.py. Syntax checked; actual dataset1 reevaluation strict=False relaxed=True; main accepted30; worker running. Precision results pending complete R4 coverage, no missing-refinement pass claims.

2026-11-16 monitor: detected FileNotFoundError at dataset2 when baseline gradient rejection returned before writing trust_certificate.json. Fixed dual_certificate to return False if no certificate exists, preserving optimizer fallback. Isolated regression test passed. Failure status/checkpoint preserved; no automatic restart.


## 2026-11-16 Parameter preservation
Added lossless content-addressed full-KQV archive exporter and report integration. Saved named factors, biases, composite coefficients, H-only mask, matched ridge and provenance. Verified exact parameter reconstruction for 33 accepted records (including pilots); no training, acceptance changes, or new scientific comparison.

## 2026-11-16 Deadline-free resumption
Added isolated resume_unbounded driver with preserved thresholds, checkpoint recovery, bounded automatic retries, per-job unresolved records and nonfatal reporting. Syntax/startup checked; no claim that pending models have converged. Existing hourly monitoring updated per explicit user request.

2026-11-16 hourly check: fixed report-only KeyError for absent optional peak_rss_bytes in recovered models; missing measurements remain null. Report rerun succeeded, EQ decomposition max residual 7.11e-15; training uninterrupted.


2026-11-16: Authorized 32-model tau extension; isolated tau-major driver, separate combined reports/config and precision output option. Validated solver/model/objective unchanged. Validation and startup results recorded in tau_extension_20261116.
Validation: 32 unique disjoint jobs; four scripts parsed; combined historical report passed EQ=E0+E1 (max 2.84e-14); n990/p0/r0 ridge residual 4.22e-15 and matching train/evaluation hashes. Worker confirmed advancing original init301 optimization; new models not yet certified at launch.

2026-11-16 GitHub scope cleanup: retired softmax and Transformer-swap assets removed from Git index only; all local bytes retained and hashes verified in runs/github_full_linear_cleanup_20261116. Full-linear README and teaching notebook added; shared data/config/theory import namespace retained to preserve running jobs.
Publication validation: index-only checkout notebook cells executed; 4 reduced-ridge tests and 3 original/optimized full-model tests passed (forward, gradient, short training, penalty, decomposition); full solver imports resolved inside exported checkout. Removed obsolete direct-Gamma AdamW test with original test file backed up locally. Active tau-extension worker remained running.

2026-11-16: Added isolated theory-block KQV control, 31x31 matrices, no bias/readout,1/ell scaling. Exact conditional value-row solve with actual Q,K optimization. Verified literal forward and directional gradients, matched cached train/evaluation hashes; single-dataset bounded pilot only. Existing 32-model run unchanged. Initial Windows atomic replacement error recovered from checkpoint with bounded file-lock retry; initial artifacts retained.
Pilot result: forward error7.11e-15; max full gradient directional error2.21e-10, conditional1.21e-9. 3000+30000 L-BFGS steps ~111seconds, final relativegradient0.0369, NOT certified. Matched data hashes verified; single-dataset comparison and plots saved. No E1 estimate or ensemble expansion.

2026-11-16: Same-checkpoint theory KQV trust continuation. Implemented exact implicit-value Hessian-vector products; verified three directional errors <3.2e-10 at eps1e-5 and symmetry5.95e-15. Original pilot preserved, separate output, fixed criteria; CPU6/7 one thread separate from active sweep.
Trust result:163 iterations181.7sec; relativegradient0.0088194, NOT certified. Two-perturbation check not run because endpoint gradient fails. Original checkpoint SHA verified unchanged; existing sweep CPU4/5 and control6/7 confirmed. Provisional comparison preserved, not E1 or a converged architecture-effect claim.

2026-11-16: Theory-block gauge/SVD balancing validation, exact-HVP dense Hessian spectrum, diagonal scaling and bounded damped/spectral Newton continuations. Same objective/data/checkpoints preserved, unchanged certificates, isolated CPU6/7. Initial balancing tensor error1.83e-15; norms already balanced. Thresholded positive condition ~1e10 remains severe after diagonal scaling.
Final theory-control hybrid certificate PASS: baselinegrad1.723e-5, perturbgrads9.711e-5/6.679e-5, relativeobjective<=3.60e-12, maxpredictionRMS1.109e-5<1e-3. Strict1e-5 verdict fails and is retained. Recomputed saved full-factor gradients/predictions independently, verified prior checkpoint hash unchanged. No E1 ensemble claim. Existing32-model first job unresolved after3attempts; driver continued dataset1 without modification.

## 2026-11-17: bias-free KQV 32-job sweep and independent affine diagnosis

Added sweep.py and report_sweep.py under experiments/theory_full_kqv_control, and diagnose_tau110.py under stationary_full_sweep_v4/scripts. Reused validated factor objective/conditional Hessian and existing cached contexts, preserving all previous source checkpoints. Added bounded per-phase optimization, independent perturbation certificates, complete-pool-only reports and source/hash checks. Small-input numerical tests actually run: literal forward/gradients, monotonic block solve, checkpoint roundtrip, HVP finite differences (2.69e-7), EQ=E0+E1. Full new sweep convergence remains to be measured; no claim of universal convergence or equivalence of factor-L2 and RLA.

## 2026-11-17: user-approved additional four-hour recovery
Added two isolated recover4h.py entrypoints for5 affine and8 bias-free unresolved models. Persisted per-model4h budget includes perturbation validation; source checkpoints and failed decisions preserved. No tolerance/model/data changes, no new tau/ensemble expansion. Syntax/source-exclusion/deadline checks executed; two independent low-priority workers observed. Runtime forecasts are successful-model extrapolations, not guarantees for unresolved models.

2026-11-18: Added remaining affine checkpoint curvature-only audit (finite-difference HVP passed, original SHA preserved). Prepared matched bias-free 40-model common subset; original forward/gradient validation, all40 dataset/evaluation hashes, syntax and deadline guard tested. Larger grid/B/R selection pending; no Gamma replacement or criteria change.

2026-11-18 resume: checkpoint SHA verified; maintenance interval excluded once; active-time ledger and bounded local restart supervisor added. Original difficult affine checkpoint used for120s matched trust/preconditioned trust validation, no source overwrite. Final11tau B8R8 config prepared but conditionally gated, no launch.

2026-11-18 final launch: User explicitly approved established methods,11tau B8R8. Added final matched workers, unique704-job schedule, complete-pool reporting/bootstrap, active-time budgets and bounded supervisor. Reuse39affine/32biasfree/40ridge verified against original data/evaluation hashes. Original model forward/gradient checks and budget continuity exercised. Production report CLI identity error7.11e-15 on reused ensembles. Single-writer ridge safeguard applied by checkpoint-preserving affine reload; all three actual workers observed running. No new solver or acceptance relaxation.

2026-11-22: Reviewed and published current KQV source/documentation and saved compact reports. Parsed final-study Python source without imports; independently checked raw EQ=E0+E1 in all selected per-pool CSVs; recorded report hashes. No training, dependency change, report regeneration, pause, restart, or checkpoint write.


### 2026-11-23 SVD recovery
All unheld jobs finished their attempts: affine 647/704, bias-free 679/704, ridge 704/704 accepted. Seven bias-free failures were SVD nonconvergence; three reproduced on newest saved endpoints. All seven finite matrices solve with LAPACK gesvd; normalized normal residual <8.5e-15. Four successful NumPy solutions agree in predictions within 9.2e-15. Independent Cholesky ridge solutions agree within 1.8e-14. Actual Q/K block steps pass unchanged objective nonincrease tolerance. This validates the numerical solve, not convergence of the remaining models.

The block solver retains NumPy SVD normally and falls back to gesvd only on LinAlgError, checking finiteness and residual and logging each fallback. No ridge, objective, jitter, or certificate threshold changes. Diagnosis and validation scripts and JSON are named diagnose_svd.py / validate_svd.py and svd_diagnosis_20261123.json / svd_validation_20261123.json.

User-authorized tau=1.1 hold released after validation. Seven historical failure and recovery-finished markers archived in runs/full_kqv_final_v1/20261123_svd_recovery; active budget files unchanged. Existing accepted results reused. Affine n990 pool0 dataset2 has already exhausted its prior approved 4h and remains excluded from automatic budget reset.


2026-11-23: Added diagnose_exhausted_affine.py and AFFINE_EXHAUSTED_DIAGNOSIS.md. Read-only original checkpoint hash verified; two isolated nominal120s optimizer probes and finite-difference HVP validation actually executed. Original budgets/accepted manifests unchanged; no convergence claimed. Resource caveat recorded in report and resource_note.json.


## User-approved parallel continuation, 2026-11-23
The user approved continuation from the original four-hour endpoint (round_006), not from the short diagnostic endpoints. continue_exhausted_affine.py runs on CPU2/BLAS1 at below-normal priority, with a separately recorded additional active-time cap of four hours including certificates. Production workers retain CPU4,5 and6,7. Thirty-minute trust-krylov and L-BFGS-B rounds alternate; latest saved factors survive restarts. Original budget and checkpoint are immutable. Pause sentinels are honored; unexpected exceptions are bounded at three. This extra worker is separate from supervise.py and is included in the existing hourly check.

Status records gradient/1e-3 and iteration objective/prediction change ratios; iteration changes are not certificates. Independent two-perturbation objective1e-7 and ICL/IDG RMS1e-3, plus gradient1e-3, remain required. Strict RMS1e-5 remains separately recorded. Only certified results enter canonical and final acceptance manifests. Initial measured relative gradient0.652130846=652.13 times threshold. No assured convergence or duration claim.

2026-11-23: Added report_completed_biasfree.py; verified all704 biasfree certificates and all biasfree/ridge prediction hashes, within-pool EQ=E0+E1 maxerror1.42e-14. Saved B8R8 full-grid pool bootstrap figure/JSON separately from incomplete three-model matched report.

2026-11-23: User-authorized tau0.3 B8R8 extension for all three architectures. Added isolated full_kqv_tau03_v1 runner/config/supervisor; reuses unchanged validated solver functions and common seeds/hashes. Added optional --include-tau03 reporting to separate outputs; syntax and actual existing-data report executed. First n270 ridge accepted; biasfree learning started on CPU6,7, existing affine4,5/extra2 preserved. No new numerical equivalence or convergence claim for unfinished models.

## 2026-11-23 B/R subsampling analysis
Analyzed immutable complete B8/R8 prediction banks only; affine tau1.1 excluded. analyze_subsampling.py uses seed2026112301, common nested selections across tau/models, 5000 without-replacement trials. Plotted first selected subset with 4000 pool-bootstrap95% error bars; separate sensitivity RMSE is conditional on the fixed bank, not future-run uncertainty. Within-pool R-1 variance for cross-R comparison; pair-distance formula checked against direct variance for all pools at R8 and R4. No training/model selection/parameter change. Outputs PNG/PDF, curves/sensitivity CSV, pairwise NPZ and selection indices retained under ensemble_subsampling_20261123. Visual QA of IDG,ICL and sensitivity plots completed.

## 2026-11-23 Paired peak discrimination and gradient-history audit
Added analyze_peak_and_gradients.py. Reused the fixed paired-distance bank and original 5000 nested selections; compared IDG tau0.4/0.5 within pools and recorded argmax frequencies on tau0.4,0.5,0.6,0.7. Added exploratory Bonferroni-adjusted three-competitor pool-bootstrap contrasts. These are fixed-bank sensitivity diagnostics, not prospective power, and few-pool percentile coverage is limited. The previous B6/R4 whole-curve compromise does not establish reliable peak identification, especially reduced ridge tau0.5 versus0.6. No training or thresholds changed.
Collected earliest saved variable-projection history, projected Newton, tau extensions, original recovery, and current extra continuation for n990/pool0/data2. Separate diagnostic branches and perturbations excluded. Verified relative gradient equals full gradient norm/(1e-6*parameter norm). Plot time sums saved history durations; excludes downtime and unlogged intervals and is not the model budget ledger. PNG/PDF visually inspected; reproducible CSV/JSON saved under peak_discrimination_20261123.

2026-11-23: Recorded authorized post-run repository consolidation in docs/post_run_reorganization.md. Current processes still active; no solver file moved/deleted and no new experiment started. Preserve existing checkpoints/results and migration equivalence fixtures. User requests B4/R4 adaptive future ensembles, cleanup before new parameter studies, and cleanup publication after verification.

## 2026-11-23 Uncertified prediction sensitivity
User asked about SVD recovery and inclusion of unconverged predictions. All seven SVD diagnosis jobs are now accepted bias-free models (four strict, three relaxed only). Added diagnose_uncertified_snapshot.py; no solver/acceptance modifications. For affine tau1.1, used accepted predictions when present and otherwise latest saved non-perturbation predictions; captured sources/hash/mtime and immutable NPZ snapshot. Verified each prediction's training/evaluation hashes against matching ridge manifest. Diagnostic B8/R8 includes9 certified and55 uncertified, mixed training budgets, not a stationary ensemble. R-corrected E1=2.568375, pool-only95% interval[2.315406,2.894022]; numerical exact-decomposition E1 without R correction=2.247329. Replacing only p0/d2 by its original4h endpoint gives2.558051; this single-endpoint sensitivity does not bound all other optimization errors. Official small certified B1/R4 comparison uses different ensemble, so its difference is not solely optimization. PNG/PDF visually inspected; no original results overwritten or new training started.

## 2026-11-24 Bounded trajectory / fixed-point candidate diagnostic
User authorized short isolated diagnosis. diagnose_trajectory.py used a copied affine n990/p0/r2 final20:00 checkpoint on CPU2/BLAS1 below-normal priority; production CPU4/5 and source hash preserved. Common L-BFGS warm trajectory nominal60s, then same warm endpoint for nominal60s L-BFGS, trust-exact and trajectory-subspace damped Newton; actual solver times64-67s, total379.75s excluding initial setup. Exact reduced Hessian HVP finite differences converged to relativeerror5.63e-7. Two warm accepted updates only: three states insufficient to infer a fixed-point orbit. Raw-coordinate mean tested diagnostically without symmetry alignment. Gradient ratios: mean.215514, L-BFGS.318741, trust-exact128.148, subspace.303417, threshold.001. None certified, no production adoption or expanded training. Subspace six iterations, small positive-curvature projected Hessians, objective prediction rho about1; does not establish global progress. All endpoint prediction drifts from common warm are separately recorded, not independent perturbation certificates; default metrics zeros replaced with null. Saved parameter trajectories, endpoints, histories and source copy in isolated run; PNG/PDF and summary JSON produced and visually inspected. Ordinary latest checkpoint and accepted manifests unchanged.

2026-11-24: User-authorized tau1.1 finite-budget completion. Added finite_tau11.py and FINITE_TAU11.md; 2h active cap includes prior work, 30min plateau screen after 1h, 108h overall deadline. Existing certification remains separate. Verified synthetic plateau cases and syntax; preserved all checkpoints and accepted manifests.

2026-11-24: User requested cleanup before further training. Paused worker/supervisor and hourly automation; backed up251 source files, retained data/checkpoints/vendor. Extracted canonical licl numerical kernels and kept historical adapter paths. Removed retired softmax local code. 9 unit tests +3 original-model tests passed; 14 checkpoint quantities exactly matched pre-refactor; adapter two-update resume smoke matched. Existing combined report regenerated. No new sweep or parameter search. See docs/reorganization.md and reorganization_validation.json.

2026-11-24: Theory-only parameter search at fixed d30/kappa.5/sigma.3. 574 ell/lambda combinations, local-peak refinement, vectorized reference checked against scalar and independent MP quadrature (65 points, max absolute4.42e-11). IDG/ICL PNG/PDF and CSV saved. No full training restarted; B4/R4 cost discussion distinguishes training from shared evaluation contexts.

2026-11-24: User authorized ell9810/lambda_theory2e-5/B4R4 three-model study conditional on a short pilot. Added isolated configurable runtime, new-ell token/gradient checks, matched-ensemble report, active-time budget including certification, and passing-pilot launch gate. Prior runs/checkpoints remain paused and preserved. Factor L2 stays1e-6; no equality to RLA asserted. Existing hourly monitor retargeted, no new automation. See docs/ell9810_study.md and run environment/pilot manifests.
`n2026-11-24: Per user request, hourly monitoring now reports each newly completed three-model B4/R4 tau once. Report plots only fully matched B4/R4 certified ensembles with 95% pool-bootstrap bars and a coverage table separating uncertified/error/pending. Added milestones.json; delivered notifications tracked separately. Ran report successfully and visually checked PNG layout. Training code and criteria unchanged.
2026-11-25: Added report_study --per-model to display each architecture complete certified B4/R4 tau independently, retaining default matched mode and separate outputs. Both modes executed; decomposition residual 2.84e-14, hashes checked, PNG visually inspected. No training changes.

2026-11-25: Prepared authorized 6-tau B5/R5 extension, exact parent result reuse with SHA256, unchanged canonical optimizer, dynamic reporting and paired pool bootstrap. Preparation verified 96 accepted records per model; no complete R5 ensembles yet.

2026-11-25: Authorized B6/R6 extension queued after B5/R5. Separate runner preserves the live parent; 150 reused +66 new per model. AST and incremental-grid counts verified; B6 training not yet started.

2026-11-25: Affine recovery ended after fit 30-cycle cap with 20 uncertified jobs and unused active budget. Added isolated checkpoint continuation wrapper; unchanged Study kernels, tolerances, 7200 seconds cap and original deadline. Preserves previous result/recovery records.

2026-11-25: User authorized extra budget for affine tau1.4 pool3/data1. Added isolated two-active-hour extension on CPU6/7; original 7200-second endpoint archived, cumulative budget override persisted separately; unchanged objective/optimizer/certification and original wall deadline. Other affine continuation unchanged.

2026-11-25: Added single independent tau1.4 realization (pool3,data4) plus read-only frozen-checkpoint gradient/optimizer diagnosis. Original failed sample preserved and never replaced in E1. Existing workers unchanged.

2026-11-25: User discarded stalled tau1.4 pool3/data1. Marked no-retry/no-ensemble, retained audit artifacts, added restart guards. Independent data4 remains separate; no replacement or renormalization of original ensemble.

2026-11-26: User clarified replacement of discarded tau1.4 pool3/data1 with independently converged data4. Added explicit all-architecture mapping and separate replacement reports; original files preserved. Report verifies common train/eval hashes and EQ identity (2.84e-14). Bias-free counterpart trained separately with unchanged 7200s cap and criteria. Replacement is convergence-selected, not an unconditional original ensemble. Syntax compilation passed.

2026-11-26: Updated E1 plot to break lines at incomplete tau instead of connecting across missing ensembles. Recomputed certified per-model replacement curves; raw identity residual 2.84e-14.

2026-11-26: Combined certified E1 plot chooses largest complete ensemble per model/tau. B6R6 replaces B4R4 subsets at six expanded tau for theory_full/Gamma only; affine remains B4R4. Recomputed mean and 10000-draw pool bootstrap from per-pool E1; raw identity max4.26e-14; completeness/unique pools/source audits checked. Original outputs preserved; no training changes.

2026-11-26: Added read-only stalled-fit screening; verified it flags previously discarded tau1.4 and does not flag 16 remaining uncertified jobs at inspection. User authorizes replacement only after confirmed no-update pathology, not merely large/oscillating gradients. Preserve original records, identical replacement dataset across architectures, unchanged convergence criteria.

2026-11-26: User-authorized fixed <1000x cohort (7 models), snapshots and +3600 active seconds each. Provisional matched dataset E1 and bootstrap plotted, raw identity 5.68e-14, hashes verified. Reduced spectral and full/free/conditional gradient diagnostics saved. Extra training launched; convergence unchanged; no claim of completed extension.
2026-11-26: Frozen effective-Hessian diagnostics for four affine checkpoints; all1950 eigenmodes, gradient projections, random HVP and minimum-mode finite-difference verification, bounded fresh optimizer probes. Existing extra training unchanged. Negative curvature confirmed in one uncertified tau1.1 case; no claim of causal isolation or convergence. Diagnostic figures visually inspected.

2026-11-26: User requested independent same-pool tau1.3 realization before deciding whether to replace stalled data2. Added isolated data4 worker with copied/hash-checked evaluation contexts, same seeds for pool/init, fresh dataset seed2247004, unchanged convergence criteria and7200s per-model cap, shared existing absolute deadline. Both full architectures and direct ridge use identical fresh dataset. Original remains intact; separate replacement mapping produced only when both full models certify, not selected by test error. Existing seven-job extension unchanged. Syntax verified; worker launched.
2026-11-26: Prepared user-authorized tau0.45/0.55 B6R6 across all3models, isolated resource-gated checkpoint worker and supervisor. Existing kernels/criteria unchanged. Config/evaluation hash checks and report smoke test passed. Fixed report tau labels to2decimals. Original jobs preserved.
2026-11-26: Read-only before/after baseline history reconstruction for five completed extensions; active-time full and zoom plots and CSV. Exact restart objective/gradient continuity checked, objective reductions and normalization effects computed, optimizer-state reset behavior inspected. Figures visually verified. Existing training unchanged.
2026-11-26: Measured successive full/effective gradient angles on frozen copies of two completed affine endpoints; short L-BFGS/trust probes, vectors retained. Historical vectors unavailable, no reconstruction claimed. Zero moves omitted and marked. PNG/PDF and CSV saved and visually checked; active study unchanged.
2026-11-26: Prepared fixed six-model +2h queued continuation with20min sampled-gradient/loss windows and frozen-peers/rolling B4R4 E1 diagnostics, raw decomposition verified. Snapshot checks and synthetic known-variance test passed; original criteria/kernel unchanged. Original tau1.3 replaced model excluded. Queue launched behind existing +1h worker.
2026-11-27: User-authorized second +2h per remaining uncertified model; isolated v2 script and artifact paths, original v1 preserved, convergence unchanged; AST verified.

## 2026-11-27: same-checkpoint optimizer comparison
- Added scripts/compare_fullbatch_adam.py and scripts/compare_adam_prediction_windows.py; isolated outputs runs/ell9810_b4r4_v1/adam_comparison_v1.
- Frozen n990_pool1_data0 from twohour_dynamics_v2/before; SHA256 and dataset/evaluation hashes in manifest.json. Production checkpoints and budgets untouched.
- Full float64 Adam: all 2911 factors, full-batch MSE + 1e-6/2 squared factor norm; lr1e-4, beta=(.9,.999), eps1e-8, zero decoupled decay, no clipping. Moment states start at zero.
- Existing comparator: canonical variable projection plus alternating L-BFGS-B/trust-krylov, same effective full initialization/objective. This compares training procedures including variable projection, not optimizer alone.
- Analytic full gradient matched canonical Conditional gradient; independent directional finite difference checked at 1e-7 (1e-5 was too large at this checkpoint).
- 120 seconds per arm including monitoring, single-thread BLAS, CPU2/3 below-normal priority. Repeated existing arm from original frozen start to add prediction-window diagnostics; first run retained separately. No certification tolerance changed; short probes do not establish stationary solutions or ensemble E1 convergence.

## 2026-12-07 — Reduced linear attention (RLA) 구조 정리

- 사용자 요청에 따라 모델 정의를 src/licl/model, 표본 생성과 최적화를 src/licl/training, 평가·그래프·이론 코드를 src/licl/analysis로 분리했다. 기존 실행 진입점과 저장된 설정 및 배열 키의 호환성을 유지했다.
- 기존 체크포인트를 이용한 분석만 수행했다. 단위 테스트 11개와 Fig. 5A 모델 테스트 3개 통과. 이전 이론 곡선, κ 비교 complete.csv, 상대 곡률 valley.csv와 각각 SHA-256 일치. 기존 ℓ=9810 설정 18개를 로드했다. 장기 학습을 다시 실행하지 않았다.
- 변경 전 로컬 백업은 tmp/reorg_dec07에 두었다. 원본 외부 코드 및 과거 실험 기록의 표기는 보존했다.

- κ 비교 그림과 pool별 요약의 출력 경로를 results/figures 및 results/tables로 변경하고 docs/presentations를 준비했다.

- 2026-12-07 수업 제출용 README와 pool별 측정값에서 IDG 평균 및 신뢰구간을 재계산하는 scripts/reproduce_idg.py 작성.
  Git 인덱스만 추출한 별도 폴더에서 기존 Python 환경으로 11개 구간 검산, PNG SHA-256 일치 및 단위 테스트 11개 통과를 확인했다.
