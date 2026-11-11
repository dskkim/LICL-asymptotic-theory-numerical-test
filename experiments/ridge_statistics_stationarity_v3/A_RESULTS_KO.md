# 목표 A 결과 — Reduced ridge peak의 통계 검증

2026-11-12. d30,kappa0.5,gamma0.01,sigma0.3,lambda_theory3e-5를 유지했다. 기존 constrained KQV 학습은 반복하지 않았다. 새로운16개 Gaussian task pools, 각8개 독립 dataset,8개 tau에 대해1024개 ridge 해를 계산했다. 같은 dataset의 tau들은 표본 prefix를 공유한다. 이 pairing은 각 tau의 주변분포를 바꾸지 않는다.

Test context의 Gaussian population 모멘트로 EQ/E0/E1을 정확하게 계산했다. 독립 explicit-token Monte Carlo, primal/dual ridge 및 실제 d30 fitted-model Monte Carlo32768 contexts로 검증했다. 최대 normal-equation residual1.59e-12, EQ=E0+E1 오차2.13e-14. Production job 시간 합계236.3초(다른 CPU 작업과 자원 공유, 전체 설정/보고 시간 제외).

## 결론

**첫 봉우리 영역과 valley의 차이는 통계적으로 구별된다. 첫 봉우리의0.50 대0.55 위치는 구별되지 않는다.** 아래는8개 사전 지정 IDG contrast에 대한 동시95% pool-bootstrap 구간이다. B2 SEM을 사용하지 않았다.

|비교|E1 차이|동시95% 구간|
|---|---:|---:|
|0.50−0.45|0.04117|[0.02352,0.05882]|
|0.50−0.55|−0.00931|[−0.02800,0.00938]|
|0.50−0.65|0.02716|[0.01235,0.04196]|
|0.50−0.70|0.05110|[0.02955,0.07264]|
|0.55−0.70|0.06041|[0.03899,0.08184]|
|1.00−0.70|0.68846|[0.63892,0.73801]|
|1.00−0.95|0.21749|[0.18868,0.24631]|
|1.00−1.05|0.02651|[−0.00008,0.05309]|

1.00−1.05는 개별95% 구간[0.00815,0.04759]에서는 양수이나,8개 비교를 함께 보정한 구간은0을 아주 조금 포함한다. 따라서 두 개의 정확한 국소 peak 위치를 모두 동시95% 수준에서 확정했다고 말하지 않는다.

평균 곡선의 첫 grid 최대는0.55이다. Bootstrap argmax 빈도는0.50약9.59%,0.55약90.41%이지만, 이는 posterior probability나 연속 peak 위치의 신뢰구간이 아니다. Tau grid 바깥의 peak 위치도 판별할 수 없다.

## 평균 IDG fluctuation과 점별95% 구간

모두 R/(R−1) 보정값이다. Raw denominatorR E1과 E0, 보정 E0도 CSV에 보존했다.

|tau|E1|점별95% 구간|
|---|---:|---:|
|0.45|0.57391|[0.56175,0.58720]|
|0.50|0.61508|[0.59774,0.63300]|
|0.55|0.62439|[0.60327,0.64529]|
|0.65|0.58792|[0.57146,0.60510]|
|0.70|0.56398|[0.54600,0.58400]|
|0.95|1.03495|[1.00293,1.07295]|
|1.00|1.25244|[1.21671,1.29330]|
|1.05|1.22594|[1.19521,1.25662]|

Asymptotic curve와의 정량 차이는 특히 첫 봉우리와 valley에서 남는다. 이를 이번 표본의 Monte Carlo 오차만으로 설명하기는 어렵다. 구체적인 finite-d/k 원인 분리는 추가 연구가 필요하다.

기존 B2/R4 Gamma 해를 재학습 없이 population 평가한 IDG 값은 tau0.5/0.7/1.0에서0.58539/0.50212/1.21296이었다. 기존 유한-context 값0.59698/0.48681/1.21643과의 차이도 별도 CSV에 저장했다. 새 결과는 새로운 pools와 더 큰 ensemble이므로 기존 두 pool 결과와 완전히 같아야 하는 것은 아니다.

## 불확실성의 범위

50000 pool-cluster bootstrap에서 pool의 전체 tau 벡터를 공동 재표집했다. 각 cluster가 R8 dataset 실험을 포함하므로 pool 및 finite-R 변동이 cluster 수준에서 반영된다. 동일 pool 안 모델을 다른 pool과 섞거나 test contexts를 학습 반복으로 세지 않는다. B16 bootstrap도 유한 표본 근사이며, 정밀한 peak 위치를 보장하지 않는다. 관찰한 유의성에 맞춰 반복 수나 contrast를 사후 변경하지 않았다.

PNG/PDF: results/figures/ridge_statistics_stationarity_v3/A_idg 및 A_icl.
CSV/검증: results/tables/ridge_statistics_stationarity_v3/A_*. Raw H,y,Gamma 및 seed/hash는 runs/ridge_statistics_stationarity_v3/A에 보존하고 Git에서 제외한다.
