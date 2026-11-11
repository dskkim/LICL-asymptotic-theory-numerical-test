# Full KQV stationary solution: 현재 검증 결과

## 판정 범위

기존 constrained Gamma-ridge의 72개 학습은 반복하지 않았다. 이번에는 **factor-L2** 목적함수 `mean MSE + (1e-6/2) sum(theta_active**2)`를 원래 full K,Q,V 및 masked 모델에 적용했다. Gamma-ridge 계수3e-5와 같은 정규화라고 가정하지 않는다. 모든 계산은 float64, weight decay0이며 조건부 선형해(SVD)와 L-BFGS-B, 필요한 경우 정확한 residual-curvature Schur Newton 보정을 사용했다. Q를 조건부로 풀더라도 나머지 K,V,readout는 실제 factor 변수이며 자유 Gamma로 대체하지 않았다.

## 확보한 해

- Full, tau0.5: objective2.15538547e-6, training MSE1.04423e-11, gradient4.1563e-12. 예측 안정성 포함3개 연속 진단창 통과.
- Full, tau0.7, seed301: objective2.99141236e-6, training MSE2.81978e-11, gradient3.12e-12. 예측 안정성과 곡률 검사 통과.
- Full, tau0.7, seed302: 같은 objective 및 training MSE; 두 초기화 간 prediction RMS 차이 ICL1.0752e-5, IDG2.2680e-6. 이 dataset에서는 서로 다른 stationary prediction이라는 증거가 없다. 전역 최적성 증명은 아니다.
- Full, tau1.0: objective5.52742303e-6, training MSE1.64700e-10, gradient2.0338e-11; 마지막 prediction drift ICL1.1064e-6, IDG1.5166e-7. 3개 연속 진단창 통과.
- H-only, tau0.5: gradient3.92e-12. 독립적인 두 작은 factor perturbation 후 재학습에서 prediction RMS 차이 최대6.635e-6; 국소 안정성 확인.
- H-only, tau0.7: objective3.30916732e-6, training MSE3.88135e-11, gradient4.99e-12; 안정성 통과.
- H-only, tau1.0은 추가 곡률 보정60회 후에도 미수렴이어서 진단을 종료하고 checkpoint를 보존했다. 수렴 결과로 해석하지 않으며 이 지점의 ensemble을 확대하지 않았다. 최신 상태는 각 run/status.json에 기록한다.

## 기존1.1M L2 결과와의 비교

같은 tau0.7/pool0/dataset0의 기존 explicit-L2 결과는 training MSE4.49713e-5, penalty3.94127e-5, gradient0.146777이었다. 새 stationary full 해와 예측 RMS 차이는 ICL2.63496, IDG0.793904다. 이는 기존 full 학습 결과에 최적화 오차가 중요했다는 직접적인 증거다. 다만 **단일 dataset의 예측 차이는 ensemble E1 변화의 증거가 아니다.**

## 구조 비교

수렴 gate를 통과한 tau0.7에서 H-only / value-input 허용 / affine 허용 / full의2x2 비교를 시작했다. 목표B2 pools x R4 datasets x4 masks이며 기존에 확보한 동일 초기화의 stationary endpoint2개를 재사용한다. 매 모델은 원래 초기화seed301에서 학습하며 pool별 데이터를 섞지 않는다. 한 모델이라도 수렴 조건을 충족하지 못하면 해당 pool의 queue를 중단한다. 성분공분산의 합과 E1, EQ=E0+E1을 검증하도록 집계 코드를 준비했다.

이 비교가 끝나기 전에는 symmetry 제거에 따른 E1 변화가 architecture의 성질이라고 결론 내리지 않는다. B2는 탐색적 비교이며 목표A의 B16 통계 신뢰도를 이 비교에 이전하지 않는다. 같은 factor penalty라도 effective parameter에 대한 정규화가 같지는 않다.

## 투명성 기록

빠른 dual 선형해법은 gradient 비교 허용오차를 통과하지 못해 production에 채택하지 않았다. 검증된 SVD만 사용한다. 순차 로그에서 n 라벨이 누락돼 tau1.0 진행을 tau0.5로 잠시 잘못 읽은 일이 있었으나 실제 checkpoint는 보존되었고, 원래 완료 기록으로 tau0.5 상태를 복원했다. 불필요하게 시작했던 projected_full_n450 진단은 제외 표시했다. 현재 로그에는 n/pool/dataset/seed를 명시한다.
