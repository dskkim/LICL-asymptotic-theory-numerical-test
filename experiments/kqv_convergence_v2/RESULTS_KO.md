# Full linear attention: 수렴 및 symmetry reduction 검증 결과

2026-11-12. 기존 데이터와 checkpoint를 보존한 후속 실험이다. d=30, k=15, ell=3270, sigma=0.3, gamma=0.01. 평가 contexts는 기존 실험과 동일하며 최종 독립 test가 아닌 calibration 비교이다.

## 1. 실제 KQV에서 reduced ridge optimum으로 수렴할 수 있는가?

**검증된 사실: 가능하다.** Symmetry-constrained 실제 Q,K,V_y,readout 1890개 좌표를 학습했다. 목적함수는 MSE+(3e-5/30)||Gamma(K,Q,V)||_F^2이다. Reference Gamma optimum을 factorization하여 초기값이나 update에 주입하지 않았다. Training-data 충분통계는 목적함수의 정확한 계산 가속에만 사용했다.

9개 tau x2 pools x4 datasets=72개 모두 엄격한 수렴 기준을 통과했다. 최대 relative objective gap9.26e-9, Gamma relative error4.86e-7, 동일 contexts의 relative prediction RMS error는 ICL5.24e-7, IDG1.49e-6 이하이다. 실제 objective gap과 reference-error 검증이며 단순 optimizer 종료 신호가 아니다.

## 2. 어떤 optimizer가 안정적이었는가?

같은 n630 데이터와 float64 조건에서 joint-factor Gauss–Newton+Armijo는 seed301/302/303 모두11–15회로 수렴했다. Damped Gauss–Newton도 수렴했다. Full-batch Adam lr1e-4, decay0의128k updates와 L-BFGS-B20k iterations는 같은 정확도에 도달하지 않았다. 이 결과는 모든 Adam/L-BFGS 설정이 실패한다는 주장이 아니다.

Effective Gamma Hessian 조건수는 약3.85e5, 초기 factor Gauss–Newton의 nonzero spectrum 조건수는 약1.08e12였다. Scale redundancy와 적어도960개의 optimum factor-Hessian null directions가 존재한다. L-BFGS-B는 확인한 실행에서 line-search 실패가 아니라 iteration safeguard에 도달했다. 따라서 단순 시간 제한만이 아니라 factor-space conditioning이 중요한 수치적 병목이다.

Figure1은 objective gap, Gamma error 및 prediction error를 비교한다. Wall time은 기존 softmax 작업과 CPU를 공유한 값으로, 통제된 속도 경쟁으로 해석하지 않는다.

## 3. 수렴한 constrained E1은 direct ridge와 일치하는가?

**검증된 사실: 수치 오차 범위에서 일치한다.** 동일 dataset별 finite-dimensional ridge와 비교한 최대 pool/split E1 차이는2.63e-7이다. Training/evaluation hashes를 검증했으며 서로 다른 task pool의 모델은 섞지 않았다. 정확한 유한 ensemble EQ=E0+E1 residual은 최대7.11e-15이다.

아래 값은 R=4에서 R/(R-1) 보정한 E1_IDG의 두 pool 평균이다. 분모R의 raw E1, 그때의 E0 및 보정한 E0를 CSV에 별도로 저장했다.

| tau | constrained KQV | finite direct ridge | asymptotic reference (약) |
|---|---:|---:|---:|
|0.5|0.596977|0.596977|0.54377|
|0.7|0.486814|0.486814|0.42010|
|1.0|1.216429|1.216429|1.22059|

Constrained training MSE는 각각1.39e-7,2.84e-6,8.83e-4이다. 9점 평균 곡선에는0.5와1.0의 두 이산 극댓값 및0.7 부근 valley가 있다. 그러나0.5와0.55의 차이는0.00616에 불과하며 pool별 곡선이 다르다. B=2,R=4로 두 모집단 peak의 정확한 위치나 통계적 유의성을 확정하지 않는다. Error bars는 pool SEM이다.

함수공간과 목적함수가 같으면 전역 optimum의 일치는 수학적으로 예상되는 결과다. 이것은 모델 및 최적화 검증이지 새로운 물리적 발견이 아니다. Finite-d ridge와 asymptotic curve 사이의 차이도 남아 있다.

## 4. 원래 full model이 다른 이유는 무엇인가?

**아직 하나의 지배적 원인으로 확정할 수 없다.** Historical AdamW와 explicit factor-L2 full models는1.1M updates 이후에도 예측이 변했다. 예를 들어512k→1.1M의 IDG prediction RMS change는 AdamW에서 tau0.5/0.7/1.0 각각약0.291/0.179/0.096, L2에서0.300/0.186/0.100이다. 작은 training MSE만으로 stationary solution으로 간주할 수 없다.

Phase C는 같은 데이터, 초기 factor 좌표, float64, full-batch, factor-L2 lambda_NN=1e-6 조건에서 full 및 no-bias/V_x=0 모델을 다시 학습했다. Forward/gradient 및 constrained H-only equivalence는 검증했다. 그러나 full-batch LM, exact-Hessian trust methods와 conditional-block optimization 모두 이번 pilot에서 전체 stationary prediction 기준을 확보하지 못했다. Trust-krylov의 실제 수치 실패 메시지도 보존했다. 따라서 미수렴 결과를 E1 ensemble로 확대하지 않았다.

## 5. 원인을 어디까지 분리했는가?

- **Optimization — 확인:** 같은 constrained architecture/objective에서도 optimizer에 따라 ridge optimum 도달 여부가 크게 다르다. Original full 모델은 prediction stability가 확인되지 않았다.
- **Regularization — 수학적으로 확인:** factor L2와 Gamma ridge는 다른 목적함수다. c=ell/sqrt(d), D=diag(d,...,d,1)일 때 constrained model에서 같은 Gamma를 표현하는 factor들에 대한 최소 L2 penalty는 2 lambda_NN sqrt(||Gamma D/c||_*)이다. 이는 (lambda_theory/d)||Gamma||_F^2와 다르다. 이 식은 원래 affine full model 전체의 penalty 공식을 주장하는 것이 아니다.
- **추가 함수 성분 / symmetry — 구현 및 수치적 정황:** 원래 full 모델에는 H-only 모델에 없는 value-input, self 및 affine 성분이 있다. Frozen ablation과 covariance는 관련성을 보여주지만, 수렴한 matched retraining이 없어 주된 원인이라는 인과 결론은 아직 불가하다. V_x=0은 effective V_x readout=0보다 강한 제약이다.
- **Finite size — 일부 분리:** 같은 finite-d 데이터의 direct ridge와 constrained KQV는 일치하므로 이 둘 사이의 optimization discrepancy는 제거했다. Full-vs-direct finite ridge의 차이를 asymptotic finite-size 오차만으로 설명할 수는 없다. 현재 alpha109,kappa0.5의 d-scaling은 수행하지 않았다. 이전 Fig5A alpha1,kappa infinity의 d40/80 결과와 혼동하지 않는다.

Historical AdamW에는 decoupled decay가 있고 L2 run에는 explicit factor penalty가 있다. 두 경로가 비슷하다는 사실을 L2 효과가 없다는 직접 증거로 해석하지 않는다. Phase B와 C의 objective도 다르므로 둘의 차이를 architecture-only 효과라고 부르지 않는다.

## 6. Softmax attention 해석의 시사점

Constrained linear KQV가 theory benchmark를 재현한다는 검증 기반은 확보됐다. 하지만 원래 full model 또는 softmax에서 peak가 다르거나 안 보인다는 사실만으로 reduced theory를 반증할 수 없다. 목적함수, 추가 함수 성분, 수렴, finite-size 및 ensemble 불확실성을 함께 확인해야 한다. Gamma ridge lambda를 factor-L2 또는 AdamW decay에 동일 수치로 옮기는 근거는 없다.

## 후속 우선순위와 보존 상태

Phase A/B 완료. Phase C는 미수렴 원인과 optimizer 실패를 문서화한 진단 결과이며, 수렴한 architecture 효과의 정량 비교는 미완료이다. Optional d-scaling과 추가 lambda sweep보다 matched full/constraint 목적함수의 stationary solver를 확보하는 것이 우선이다. 단순히 원하는 peak가 나오는 설정을 선택하지 않는다.

기존 결과와 새 checkpoint를 모두 보존했다. 불필요한 미수렴 모델 양산을 피하기 위해 C ensemble은 시작하지 않았다. 재개 방법과 각 solver의 실제 종료 이유는 PHASE_C_DIAGNOSTICS.md에 기록했다. 자동으로 끝없이 재시작하지 않는다.

## 저장 결과

- Figure1: results/figures/kqv_convergence_v2/figure1_optimization.png 및.pdf
- Figure2: figure2_idg.png/.pdf, figure2_icl.png/.pdf
- Figure3: figure3a_full_time_dependence.png/.pdf, figure3b_architecture_pilot.png/.pdf
- CSV: results/tables/kqv_convergence_v2/ensemble.csv, convergence_by_dataset.csv, optimizer_summary.csv, historical_full_time_dependence.csv, architecture_pilot.csv
- 검증: phaseB_nine_tau_validation.json; 원시 predictions, optimizer histories 및 checkpoints는 runs/kqv_convergence_v2에 보존하고 Git에서는 제외한다.
