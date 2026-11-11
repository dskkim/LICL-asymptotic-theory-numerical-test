# 2026-11-11 제한 실험 결과

## A — Lu et al. Fig.5A 조건

원본 pure-linear attention과 최적화 구현의 forward, gradient, 10-step 학습 경로는 d40/d80에서 일치했다. 모델 구조, mean-MSE, AdamW lr=1e-4/decay=1e-4와 batch=floor(n/10)는 공식 Fig.5A 코드와 같고, task는 무한 diversity, ell=d, noise variance=.01이다. 원본의 기본 학습량1.1M보다 짧은 제한 실험이며, 논문의10 runs보다 반복 수도 적다.

실측 CPU benchmark는 d40 약1453 updates/s, d80 약94 updates/s였다. GPU backend는 없으므로 GPU memory는 N/A이다. 긴 실행에서는 속도가 달라졌으며, 특히 d80의 실제 비용이 짧은 benchmark 예상보다 컸다. A는 예정한110분 상한에서 종료했다. d40의6개 모델은 모두128k, d80의2개 모델은128k, 마지막 tau1.3 모델은107k까지 저장했다. 예정했던 d40의256k 연장은 실행하지 않았다.

동일64k 예산에서는 두 dimension 모두 세 측정점 중 tau=1의 total ICL error가 가장 높다. Fig.5A의 정성적 interpolation 부근 상승·하강과는 부합한다. 그러나 세 점만으로 실제 peak 위치를 정밀하게 찾을 수 없으며, 특히 tau=1과1.3의 prediction은 학습량에 따라 계속 변한다. 따라서 논문의 peak 높이·위치를 정량적으로 재현했다고 결론 내리지 않는다.

**d를 키우면 이론과의 차이가 줄어든다는 증거는 확보하지 못했다.** 같은64k에서 tau=.7의 차이는 줄지 않았고, tau=1.3은 거의 같았다. tau=1의 reduced ridgeless theory는 발산하므로 유한한 두 수치 오차와 직접적인 거리를 정의해 비교할 수도 없다. d80은1 run뿐이며, 원래 그림의 tau<=5 범위 전체도 조사하지 않았다.

Figure A의 왼쪽은 동일64k, 오른쪽은 완료된128k 결과만 연결한다. d80 tau1.3의107k 값은 별도 빈 원으로 표시한다. d40 오차막대는 data와 init을 모두 바꾼2 runs의 SD이며 순수 dataset fluctuation이 아니다. B에서는 init을 고정한다.

## B — 정확한 constrained K,Q,V 함수공간

논문의 v21=0은 코드에서 scalar output projection r까지 합친 effective value의 feature 성분 V_x r=0에 대응한다. 이번 제한 모델은 충분조건 V_x=0을 적용하고, 모든 affine bias를0으로 고정한다. 사용되지 않는 query-label 행도0으로 고정한다. Q_x, K, V_y, r는 별도로 학습되는1890개의 원래 factor 파라미터다.

T=Q_x K^T, s=V_y r이면

`Gamma=(ell/sqrt(d))*s*[T[:,:d]/d, T[:,d]]`

이며, 원본 attention 출력이 정확히 `<Gamma,H_Z>`와 같다. Query label이0이어서 self-value 항도 정확히 사라진다. yy feature는 유지한다. 이 factorization은 모든 d×(d+1) Gamma를 표현할 수 있음을 구성적으로 확인했으며, 이 증명용 구성이나 ridge 최적해를 학습 초기화로 사용하지 않았다.

원본 raw-token forward와 제한 파라미터 Jacobian의 최대 차이는 각각4.44e-16,1.78e-15였다. Objective는 `mean MSE+(3e-5/30)||Gamma||²`로 direct ridge와 정확히 같고, 기존 full-model의 factor L2와는 다르다. 동일한 train data와 pool별 공통 test contexts의 hash를 대조했다.

첫60초/model의 full-batch L-BFGS-B에서는24개 모두 ridge 최적값으로 충분히 수렴하지 않았다. 학습 objective gap과 prediction drift를 근거로, 조건·regularization을 바꾸지 않고 모든24개 모델에 동일한 추가60초 상한을 적용했다. 첫 결과와 그래프는 `_60s` 경로 및 각 모델의 `result_60s.*`에 보존했다. 재개 시 L-BFGS curvature memory는 새로 시작하며 factor 값은 유지한다. CPU 호출 비용을 줄인 해석적 factor gradient는 각 실제 모델에서 JAX 자동미분과 대조하고 통과한 경우만 사용한다. 이 변경은 Gamma를 독립 최적화 변수로 바꾸는 것이 아니다.

**B는 architecture뿐 아니라 objective와 optimizer도 기존 unconstrained AdamW와 다르다.** 그러므로 결과가 가까워지거나 멀어져도 symmetry constraint 하나만의 인과효과로 해석하지 않는다. 낮은 factor gradient만으로 수렴을 선언하지 않고, unique ridge optimum에 대한 objective gap, effective gradient, prediction 차이를 함께 저장한다.

E1은 pool 안에서 R4로 계산한 뒤 B2 pools에 대해 평균했다. CSV의 finite-ensemble E1은 EQ=E0+E1을 정확하게 만족한다. 그래프에서는 population theory와 비교하기 위해 R/(R-1) 보정한 E1을 사용하며, 대응하는 E0 보정도 CSV에 있다. 세 tau 값은 두 local maxima의 존재를 확정하기에 부족하다.
## B 최종 수치 및 해석

아래 E1은 R/(R-1) 보정값이며, 두 pool의 평균이다.

| tau | Asymptotic | Direct ridge | Full AdamW | Full factor L2 | Constrained KQV |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.5438 | 0.5970 | 0.5184 | 0.5067 | 0.6744 |
| 0.7 | 0.4201 | 0.4868 | 0.5258 | 0.5169 | 0.5168 |
| 1.0 | 1.2206 | 1.2164 | 0.9075 | 0.9035 | 0.7194 |

**제약 모델의 예측은 ridge 예측에 가까워졌지만, E1의 개선은 일관되지 않았고 최적화도 미수렴이다.** 특히 tau=1에서는 E1이 ridge 값보다 낮으며, 기존 unconstrained 모델보다 E1 차이가 더 크다. 이 결과로 symmetry constraint가 실패했다고 결론 내릴 수는 없다.

| tau | B train MSE | Ridge train MSE | B IDG prediction RMS to ridge | Full AdamW RMS to ridge | B E1: 첫60초 → 누적120초 |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.002019 | 1.394e-07 | 0.3832 | 0.8862 | 0.6191 → 0.6744 |
| 0.7 | 0.01849 | 2.836e-06 | 0.4092 | 0.8844 | 0.3795 → 0.5168 |
| 1.0 | 0.009615 | 0.0008832 | 0.6137 | 1.3755 | 0.2686 → 0.7194 |

Ridge optimum에 대한 relative objective gap의 중앙값은 tau=.5/.7/1에서 각각 0.72, 0.974, 0.61. 최솟값도 0.0618이며, 모든24개가 model당 총120초의 제한에서 종료했다. 작은 training MSE나 그래프 모양만으로 수렴을 선언하지 않는다.

## 발표용 결론과 다음 한 가지 실험

1. **Fig.5A:** 세 대표점에서 interpolation 부근의 total ICL peak 모양은 정성적으로 재현했다. 논문 수준의 정량 재현·정확한 peak 위치/높이는 아직 확인하지 못했다.
2. **Dimension 증가:** d40→80에서 이론과의 차이가 감소한다는 증거는 없다. 같은64k와 동일한 세 지점으로 비교했으며 d80은1 run, peak 부근 학습량 의존성이 크다.
3. **Symmetry constraint:** 동일 H_Z 함수공간 및 Gamma-ridge objective를 원래 factors로 정확히 구현했다. Ridge 예측과의 거리는 줄었지만 E1 개선은 비일관적이다. 미수렴 때문에 최적해 수준의 비교는 보류한다.
4. **원인 구분:** 단순 구현·정규화 오류는 동등성 및 공식 이론 대조로 배제했다. 기존 finite ridge의 상대적 이론 일치와 이번 결과를 함께 보면 finite-size만으로 모든 차이를 설명했다고 할 수 없다. 추가 자유도와 objective 차이는 남아 있고, 이번 B의 optimization error도 명백히 크다. 이 세 원인의 기여를 현재 실험 하나로 분리하지 않는다.
5. **가장 유용한 다음 계산:** tau=.7의 한 고정 dataset에서 동일 constrained KQV·동일 초기화·동일 Gamma-ridge objective를 full-batch Adam(weight_decay=0)으로 학습해 현재 L-BFGS와 비교한다. Direct ridge에 대한 objective gap과 prediction 차이를 기준으로 optimizer 수렴을 먼저 검증한 뒤 ensemble로 확대한다. 새 실험은 이번 작업에서 시작하지 않았다.

## 산출물 및 시간 제한

- 최종 PNG/PDF: results/figures/fig5a_symmetry_v1/Figure_A, Figure_B, Figure_B_ICL, Figure_C, Figure_C_B.
- CSV: results/tables/fig5a_symmetry_v1/의 A_models, A_summary, A_theory, B_models, B_per_pool, B_summary, B_history.
- 원본 예측·parameter checkpoint NPZ/msgpack: runs/fig5a_symmetry_v1/. 첫60초 결과 및 그래프도 별도 보존했다.
- EQ=E0+E1 최대 잔차: 7.11e-15. Pool를 섞지 않았으며24개 재개 완료를 확인했다.
- 해석적 factor gradient는 실제24개 모델에서 자동미분과 비교했고 최대 상대차이는2.10e-10.
- 기존 softmax 및 과거 full-model 결과는 변경하지 않았고 새 예약작업도 만들지 않았다. GitHub remote가 없어 push하지 않았다.
- 최초 benchmark 준비 시각부터 최종 학습 종료까지 보수적인 경과시간 165.5분. 결과 집계 시점까지 170.9분으로 전체180분 한도 안이다.
