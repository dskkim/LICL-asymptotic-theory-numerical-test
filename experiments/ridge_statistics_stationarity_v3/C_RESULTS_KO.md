# 목표 C: stationary architecture 비교

tau=0.7, B=2 pools, R=4 datasets, 동일 initialization seed301 및 동일4096 ICL/IDG 평가 contexts를 사용했다. 각 pool 내부에서 ensemble을 구성했다.32개 모델 모두 수치적 stationary/예측 안정성 검증을 통과했다. 기존 stationary endpoint2개는 재사용했고 나머지는 원래 초기화에서 학습했다. 전역 최적성의 증명은 아니다.

## 비교표

E1은 R/(R-1) 보정값이다. 원래 denominator-R 분해와 보정 E0는 별도 CSV에 보존했다. 아래 pool 값은 신뢰구간이 아니다.

|모델|IDG E1 평균 (pool0, pool1)|ICL E1 평균 (pool0, pool1)|Training MSE 평균|
|---|---:|---:|---:|
|Gamma ridge (lambda=3e-5)|0.486814 (0.474006, 0.499621)|7.005809 (6.854935, 7.156684)|2.8363e-06|
|both|0.526493 (0.518044, 0.534942)|9.729145 (9.393792, 10.064498)|3.7075e-11|
|no_bias|0.521270 (0.511417, 0.531124)|9.579157 (9.225025, 9.933289)|3.6543e-11|
|value_x_zero|0.521031 (0.557375, 0.484687)|6.947233 (6.683993, 7.210473)|2.7730e-11|
|full|0.509628 (0.553593, 0.465664)|6.888843 (6.596811, 7.180875)|2.7269e-11|
|old full L2, 1.1M (not stationary)|0.516927 (0.569989, 0.463866)|2.139727 (2.071889, 2.207565)|5.1575e-05|

Both=H-only; no_bias=value-input allowed; value_x_zero=affine allowed; full=both allowed. 모든 factor 모델의 objective는 mean MSE+(1e-6/2) active-factor squared norm이다. Gamma ridge는 별도 objective인 mean MSE+(3e-5/30)||Gamma||²이며 재학습하지 않고 기존 해를 재사용했다.

수치 검증: EQ−E0−E1 최대오차8.882e-16, 성분 공분산 합−E1 최대오차6.217e-15.32개 모델의 최대 상대 gradient는8.345e-06.

## 해석의 범위

- 과거1.1M 결과와 stationary full의 비교는 같은 factor-L2 objective/data/initialization/evaluation을 사용한다. 다만 optimizer, minibatch 사용, precision은 달라졌다. 따라서 특정 optimizer 하나의 고유한 실패로 해석하지 않는다.
- 네 재학습 모델은 같은 factor penalty convention을 사용하지만 effective parameter의 정규화 효과까지 같지는 않다. paired contrast는 이 조건에서의 구조 변경 결과이며 순수한 함수공간 효과만을 분리한 것은 아니다.
- B2/R4는 탐색적 비교다. 두 pool의 변동은 표시하지만 B2 SEM이나 모집단 유의성으로 해석하지 않는다. 목표A의 B16 신뢰구간을 이 비교에 적용하지 않는다.
- 성분별 covariance는 재학습된 예측의 대수적 분해다. frozen ablation의 인과적 효과로 주장하지 않는다.
- tau0.7 결과만으로 두 fluctuation peak의 존재/위치를 판단할 수 없다. H-only tau1.0의 추가 factor-L2 진단은 미수렴 상태로 보존했다.
- 추가 초기화에서의 전역적 재현성은 아직 제한적이다. Full의 두 초기화 검증은 별도 tau0.7 단일 dataset에서 수행했다.
