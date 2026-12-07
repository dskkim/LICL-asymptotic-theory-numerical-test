# Full linear attention 불일치 원인 진단 — 2026-11-11

## 실행 범위와 결론
새 full-model 학습, lambda_NN sweep은 하지 않았다. AdamW baseline 72개1.1M 결과와 L2 24개1.1M 결과를 보존했다. Baseline 확대는 사용자 요청에 따라 중단 상태다.
동일한24개 데이터셋과 pool별 공통4096개 ICL/IDG contexts로 Reduced linear attention ridge를 직접 풀었다. IDG에서는 이론의 세 지점 순서를 재현하고 tau=1 값이 근접한다. 다만 전체 곡선/두 국소peak 검증은 아직 아니다. Full 모델의 두 정규화 조건은1.1M에서도 비슷하며, 예측/분산의 학습 시간 의존성이 남아 있다.

## 정의와 독립 검증
Landau_LICL_260905.pdf p3 Eq2.3/2.6:
H = vec(x_query [d*mean(x_demo*y_demo), mean(y_demo^2)]^T), C-order flatten.
Eq2.7: sum residual² + n*lambda/d * ||P||²; mean objective는 MSE + lambda/d ||Gamma||_F².
따라서 lambda=3e-5, d30에서 mean-loss penalty 계수는1e-6 (여기에는1/2가 없다). 이것이 full-factor lambda_NN1e-6과 같은 정규화라는 뜻은 아니다.
Solve (H^T H + n*lambda/d I)p=H^T y. d(d+1)=930개 계수이며 tau=n/900; 유한차원 보간 임계 비율930/900=1.0333과 점근1은 다를 수 있다.

공식 ZIP theory_runs/common.py의 learn_Gamma_fast_NEW는 동일하게 n/d*lambda를 사용한다. 원본을 vendor/theory_common.py로 바이트 그대로 보존했고 기존 라이선스를 유지했다. 이 함수의 moment-generation hook에 실제 H^T H,H^T y를 넣어6개 사례에서 원본 solver를 직접 실행했다. 독립 dual Cholesky, primal Cholesky와 일치했다. 원본의 task구면정규화 및 balanced-repeat sampler는 현재 Gaussian/random-assignment 데이터와 다르므로 재사용하지 않았다. 새 task나 context로 바꿔치기하지 않았다.

저장 G=mean_{ell+1} zz^T, 마지막query y=0이므로 H의 xy,yy는 G의 해당 열에 (ell+1)/ell을 곱해 복원한다. 첫16개 실제 원본contexts를 같은seed로 재생성하여 직접 H와 비교한 최대절대차5.95e-8. 이는 기존float32 G 저장 반올림이며 새 충분통계 샘플링이 아니다. 24개 training hash와 모든 evaluation hash를 두 full조건과 대조했다.
정규방정식 상대 residual 최대1.33e-12. EQ=E0+E1 오차 최대7.11e-15. 각full조건24개 x7checkpoint를 검증했다. 기존theory Eq4.2/4.4/4.5 검증은 MP독립적분+Brent와41점에서최대1.68e-12였다.

## 비교값: E1의 유한 ensemble 보정
원래 EQ=E0+E1에는 ddof0 E1을 쓴다. B2,R4에서 모집단분산 이론과 비교할 때 E1_unbiased=(4/3)E1을 별도로 표시했다. 대응 E0_corrected=E0-E1/3를 저장한다. 서로 다른pool은 섞지 않았다. B2 pool SE는 기술적오차막대이며 충분한통계검증/95%CI가 아니다.

| tau | theory IDG E1 | finite ridge corrected E1 | full AdamW corrected E1 | full L2 corrected E1 |
|---|---:|---:|---:|---:|
|0.5|0.54377|0.59698|0.51836|0.50665|
|0.7|0.42010|0.48681|0.52583|0.51693|
|1.0|1.22059|1.21643|0.90746|0.90349|

Finite ridge corrected IDG pool SE는 0.05152, 0.01281, 0.12964다. tau0.5/0.7에서는 이론 대비 약10%/16%의 차이가 남는다.

| tau | theory ICL E1 | finite ridge corrected E1 | full AdamW corrected E1 | full L2 corrected E1 |
|---|---:|---:|---:|---:|
|0.5|0.94506|1.43711|1.35436|1.34806|
|0.7|6.61601|7.00581|2.13355|2.13973|
|1.0|57.59809|61.82656|8.69528|8.66775|

ICL tau0.5의 finite ridge도 이론과 약52% 차이가 있어 모든 항의 양적 일치를 주장할 수 없다. 유한d/k, pool분산, R4 표본오차, 점근에서 생략되는 task평균항 등이 가능한 원인이며 아직 분리되지 않았다.

| tau | finite ridge train MSE | full AdamW train MSE1.1M | full L2 train MSE1.1M |
|---|---:|---:|---:|
|0.5|1.3936e-7|6.2949e-5|1.3641e-4|
|0.7|2.8363e-6|3.0240e-5|5.1575e-5|
|1.0|8.8324e-4|5.4329e-5|7.1636e-5|

추가 training theory reference는 Eq4.5에서 직접 인용한 식이 아니다. Cavity/leave-one-out residual relation r_train≈(lambda/xi)r_LOO에 따라 Etrain≈(lambda/xi)^2 EQ_IDG를 유도한 값이다:5.2130e-8,2.2531e-6,1.8463e-3. 이는 점근근사이며 정확한finite-dimensional train baseline은 위 직접solve다. 유한ridge와 특히tau1에서차이가남는다. Fulltrain이ridge보다작다는것은동일objective의더좋은해라는뜻이아니다.

## 학습 시간 의존성과 수렴
아래 E1은 이전답변과 같은 ddof0이다. 상세7checkpoint, 개별모델MSE/penalty/gradient는 CSV.

|condition|tau|train512k →1.1M|IDG E1 512k →1.1M|ICL E1 512k →1.1M|
|---|---:|---|---|---|
|AdamW|0.5|6.32e-5 →6.29e-5|0.4878 →0.3888|1.4162 →1.0158|
|AdamW|0.7|1.57e-4 →3.02e-5|0.4699 →0.3944|1.9787 →1.6002|
|AdamW|1.0|6.67e-5 →5.43e-5|0.7132 →0.6806|7.0875 →6.5215|
|L2|0.5|1.20e-4 →1.36e-4|0.4838 →0.3800|1.4195 →1.0110|
|L2|0.7|5.15e-5 →5.16e-5|0.4669 →0.3877|1.9773 →1.6048|
|L2|1.0|8.33e-5 →7.16e-5|0.7126 →0.6776|7.0868 →6.5008|

IDG E1은마지막구간에서도약4.6~21.5%변화. L2의 full-data objective gradient norm 평균은1.1M에서0.230,0.173,0.321. 좌표/스케일의존값이므로이수치만으로실패판정하지않는다. 그러나trainingMSE의낮음/정체에도prediction drift와E1변화가커서예측분포의수렴을확인했다고말할수없다. 평균IDG prediction RMS drift(512k→1.1M)는AdamW0.290,0.177,0.0956;L2는0.299,0.184,0.0989. stochastic고정lr학습으로후반MSE가증가하는개별모델도있다. Plateau/early-stop/최적checkpoint선택으로결과를바꾸지않았다.

## optimizer와 정규화의 교란
두조건은동일Adam beta(.9,.999),eps1e-8,lr1e-4,초기화301,동일minibatch다. Baseline은decoupled decay1e-4+explicit0;L2조건은decay0+explicit1e-6이다. Optimizer core를SGD등으로교체한것은아니지만, decay를없애면서gradient/moments에L2를넣는두변경이함께일어났다. 따라서유사한결과를L2효과없음의단독인과증거로해석하지않는다. 별도의Adam(decay0,L2=0) 대조가필요하지만현재보류지시대로실행하지않았다.

## 원인 분기와 다음 제안 (아직 실행하지 않음)
1. 현재 결과: reduced ridge가IDG세지점형태를재현하고tau1값도근접. 큰H/normalization오류가능성은낮아졌다. full모델은동일reduced회귀가아니며,학습시간의존성도남아있다. lambda_NN sweep확대보다이두차이분리가우선.
2. 저비용다음단계: 기존baseline의9tau 데이터에같은reduced solve를적용해두국소peak주변을확인한다. 필요시reduced만R/pool/d를늘려finite-size와분산불확실성을구분한다. 새full학습은불필요하다.
3. Reduced전체곡선도이론과크게불일치하면task분포/finite k,d/R,평균task항,규격과정규화를추가감사한다. full모델튜닝으로그불일치를덮지않는다.
4. Reduced곡선이일치하면fixed H에제한한factorized모델을만들고effective Gamma에정확히같은quadratic ridge를부여하여직접solve와비교하는소규모최적화검증을제안한다. 그후원래full의bias/readout/추가feature효과를분리한다. 기존모델을몰래바꾸지않으며별도실험으로명시한다.
5. FullKQV는bias와readout을학습하고모든token성분의moment를사용하며queryself항도있다. reduced는label-weighted H만쓰므로추가표현방향과factorization/implicit regularization이차이를만들수있다. 현재자료로어느것이주원인인지확정불가.

## 재현과 산출물
프로젝트루트에서 `.venv/Scripts/python.exe -B experiments/full_linear_fig5a/scripts/diagnose_reduced.py` 실행. 학습하지않으며기존데이터read-only,새diagnostic폴더에만결과저장한다.
results/tables/full_linear_reduced_diagnostic: ensemble.csv,per_pool.csv,model_diagnostics.csv,ridge_solve_audit.csv,theory.csv,prediction_drift.csv,validation.json.
results/figures/full_linear_reduced_diagnostic: comparison_idg,comparison_icl,convergence의PNG/PDF.
runs/full_linear_reduced_diagnostic:24개Gamma/prediction NPZ(버전관리제외).
출처: Lu et al. official repository ZIP theory_runs/common.py (SHA256는validation.json), Landau Eq2.3/2.7/4.2/4.4/4.5. upstream sampling/분석적finiteerror함수는직접testcontext비교대신사용하지않았다.
