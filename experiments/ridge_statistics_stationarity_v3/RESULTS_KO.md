# v3 연구 결과: 검증된 사실과 미해결 문제

## 가장 중요한 결론

기존1.1M full-factor L2 학습은 stationary solution이 아니었다. 실제 K,Q,V에 대한 조건부 SVD와 L-BFGS-B/정확한 Schur Newton 보정으로 작은 gradient 및 안정적인 예측을 가진 full 해를 확보했다. 그러나 **기존 IDG fluctuation 결과의 불일치가 전부 최적화 때문이라는 결론은 지지되지 않는다.** 같은8개 dataset에서 과거와 새 full 모델의 IDG E1 평균은0.516927→0.509628로 비슷한 반면, ICL E1은2.139727→6.888843로 크게 변했다. E1 하나가 비슷하다는 것은 수렴의 증거가 아니다.

## A: Reduced ridge의 통계 검증

16 pools x8 datasets x8 tau=1024해를 계산했다. Exact Gaussian population evaluation을 별도 Monte Carlo로 검증했고,50000회 pool-cluster bootstrap을 수행했다. 첫 봉우리 영역의 tau0.50−0.70 차이는0.05110, 동시95%구간[0.02955,0.07264]로 양수다.0.50과0.55 위치 차이는 구별되지 않는다.1.00−1.05 차이는0.02651이나 동시95%구간[−0.00008,0.05309]이므로 두 정확한 국소 최대 위치를 모두 확정하지 않는다. A_RESULTS_KO.md에 전체 contrast와 오차 정의가 있다.

## B: 실제 factor의 stationary solution

Full 모델은 tau0.5/0.7/1.0에서 수치적 stationary 및 예측 안정성 기준을 통과했다. tau0.7의 두 초기화는 ICL prediction RMS1.075e-5, IDG2.268e-6 이내에서 일치했다. 전역 최적성/모든 dataset에서 초기화 독립성을 증명한 것은 아니다. H-only factor-L2의 tau1.0 진단은60회 곡률 보정 뒤에도 미수렴이어서 중단하고 보존했다. 이 지점의 ensemble은 확대하지 않았다.

## C: 수렴 후 구조 비교

동일 tau0.7,2pools x4datasets x4masks=32모델을 검증했다. 모든 모델의 factor-L2는 mean MSE+(1e-6/2)||theta_active||²다. 두 stationary endpoint는 재사용했고, 나머지는 원래 초기화에서 학습했다. 공통 평가 context와 train/eval hash를 확인했다. 전체 비교는 추가 검증 및 재개를 포함해 약44.5분이었다(이미 저장된 context 통계를 사용, 기존 softmax와 CPU 공유).

|모델|IDG E1|ICL E1|
|---|---:|---:|
|Gamma ridge, lambda=3e-5|0.486814|7.005809|
|H-only factor-L2|0.526493|9.729145|
|Value-input 허용, no bias|0.521270|9.579157|
|Affine 허용, V_x=0|0.521031|6.947233|
|Stationary full factor-L2|0.509628|6.888843|
|과거1.1M full L2, 미수렴|0.516927|2.139727|

모두 같은B2/R4/평가 context의 R/(R−1) 보정 E1이다. 원래 denominator-R 분해도 저장했다. A의 새로운16pool 결과와 직접 섞지 않았다. Gamma ridge와 factor-L2는 서로 다른 objective다.

- ICL에서는 affine 허용 후 E1 감소가 두 pool에서 공통으로 관측된다. Value-input만 허용했을 때의 총 E1 변화는 상대적으로 작다.
- IDG에서는 affine 허용 효과의 부호가 두 pool에서 반대다. H-only→full 변화도 pool0에서는 증가, pool1에서는 감소한다. B2에서 모집단 효과의 방향이나 유의성을 주장하지 않는다.
- Full 출력의 H 성분과 affine remainder 사이에는 큰 음의 fluctuation covariance가 남는다. 따라서 각 성분의 variance만 더해서 전체 E1을 해석하면 안 된다. Context-xx의 직접 variance는 이번 stationary 해에서 작지만, value-input 허용은 H/affine 계수도 바꾸므로 이를 feature의 인과적 무관성으로 해석하지 않는다.
- 같은 factor penalty를 사용해도 effective parameter의 정규화가 같은 것은 아니다. 관측한 구조 차이를 함수공간 확대만의 효과로 분리하지 않았다.

EQ=E0+E1 최대오차8.88e-16, 성분 공분산 합과E1 차이6.22e-15.32개 모델의 최대 상대 gradient8.35e-6. Factor scaling의 penalty excess는 최대2.02e-12이다. 안정성 검사에 실패했던 해와 모든 refinement 이전 checkpoint도 보존했다. 허용오차나 lambda를 완화하지 않았다.

## 다음 단계의 우선순위

1. IDG 구조 효과는 더 많은 독립 task pools에서 paired replication하는 것이 lambda_NN sweep보다 우선이다. 현재 두 pool의 반대 부호를 숨기지 않는다.
2. Tau1.0 H-only factor-L2의 최적화를 해결한 뒤에만 해당 지점의 architecture ensemble을 확대한다.
3. 이후 stationary full 모델의 tau sweep으로 두 peak의 존재/위치를 검증한다. 현재 tau0.7 구조 비교만으로 full 모델의 double peak를 주장하지 않는다.
4. Reduced ridge와 asymptotic curve의 정량 차이는 finite-d/k 검증 과제로 남는다.

새 정기 예약은 만들지 않았다. 기존72개 constrained Gamma-ridge 학습, 모든 원본/기존checkpoint/Git 이력은 보존했다. GitHub push는 하지 않았다.
