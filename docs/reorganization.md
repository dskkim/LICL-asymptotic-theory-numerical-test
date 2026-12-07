# 프로젝트 정리 및 코드 지도 (2026-12-07)

## 계산 흐름

```mermaid
flowchart TD
 A[실험 설정과 pool/dataset seed] --> B[data: 실제 context 생성 및 캐시]
 B --> C[data: tokens를 G와 q로 압축]
 C --> D[model/affine.py: affine full KQV]
 C --> E[model/bias_free.py: bias-free full KQV]
 C --> F[model/reduced_linear_attention.py: H와 direct ridge]
 D --> G[optimization: 조건부 해와 Schur 곡률]
 E --> H[optimization: value 조건부 해와 HVP]
 G --> I[기존 실행 어댑터: L-BFGS-B / trust-region]
 H --> I
 I --> J[수렴 인증 또는 별도의 유한예산 판정]
 J --> K[evaluation: pool 내부 EQ=E0+E1]
 F --> K
 K --> L[pool bootstrap 및 표와 그래프]
 M[theory: 점근 곡선] --> L
 N[runtime: checkpoint / lock / active budget] --- I
```

## 읽는 순서와 실제 파일

1. `src/licl/training/data/contexts.py`: 입력 x, task w, noisy label과 query masking. `compression.py`: 실제 token에서 G,q. `cache.py`: 고정 seed, data hash와 공통 평가 context 재사용.
2. `src/licl/model/affine.py`: affine K,Q,V, readout/bias의 forward 및 Jacobian. `bias_free.py`: 이론 블록의 forward/gradient. `reduced_linear_attention.py`: H 정의와 SVD/Cholesky ridge 해.
3. `src/licl/training/optimization/variable_projection.py`: 조건부 Q/bias SVD 해. `affine_hessian.py`: residual curvature를 포함한 Hessian. `schur.py`: 조건부 해를 제거한 정확한 곡률. `bias_free.py`: value 조건부 해와 HVP. `ridge_block.py`: SVD 실패 시 gesvd fallback 및 residual 검증.
4. `src/licl/analysis/evaluation/ensemble.py`: raw E1과 R/(R-1) 보정, 대응 E0 보정, pool bootstrap. 서로 다른 pool의 모델을 하나의 ensemble로 섞지 않습니다.
5. `src/licl/analysis/theory/asymptotic.py`: 기존 검증된 xi 및 E0/E1 식. `search.py`: 이론 curve의 local maxima와 후보 조합을 반환하며 full 모델 학습을 실행하지 않습니다.
6. `src/licl/runtime`: 원자적 파일 저장, Windows 단일 writer lock, downtime을 제외한 active budget.

## 과거 파일에서 옮겨온 위치

| 이전 핵심 | 현재 구현 |
|---|---|
| softmax_icl/data.py | licl/data/contexts.py |
| softmax_icl/linear_probe.py | licl/theory/asymptotic.py, model/reduced_linear_attention.py, data/sufficient.py |
| full_linear_fig5a/src/model.py compress/decomposition | licl/data/compression.py, evaluation/ensemble.py |
| full_linear_fig5a/src/main_support.py cache/storage | licl/data/cache.py, runtime/storage.py |
| kqv_convergence_v2/scripts/architecture.py pred | licl/model/affine.py |
| ridge_statistics_stationarity_v3/scripts/variable_projection.py | licl/optimization/variable_projection.py |
| stationary_newton.py / projected_newton.py curvature | licl/optimization/affine_hessian.py / schur.py |
| theory_full_kqv_control/pilot.py / trust.py | licl/model/bias_free.py / optimization/bias_free.py |
| theory_full_kqv_control/sweep.py ridge_block_solve | licl/optimization/ridge_block.py |
| full_kqv_final_v1/common.py budget/lock | licl/runtime/budget.py / locking.py |

旧 경로는 구현을 복제하지 않고 새 함수를 호출합니다. 일부 역사적 실행 파일에는 실험별 Task, CPU 설정, 인증 순서, plotting이 남아 있습니다. 이 파일들은 과거 결과의 재현과 현재 checkpoint 재개를 위한 어댑터이므로 무리하게 삭제하지 않았습니다. 새 계산 함수를 추가할 위치는 src/licl입니다.

## 정리 범위와 보존

Softmax 전용 training/model/평가 파일, 과거 smoke notebook, retired 실행 스크립트와 linear-swap 전용 파일을 로컬에서 제거했습니다. 이들은 이미 GitHub 최신 트리에서는 제외되어 있었습니다. 기존 source, untracked 파일을 포함한 복구 ZIP과 제거 목록은 runs/reorganization_20261124에 있습니다. 원본 vendor 코드, 논문, 연구 인수인계 문서, 데이터, checkpoint와 기존 결과는 유지했습니다.

최상위 폴더 이름은 변경하지 않았습니다. Checkpoint metadata의 절대 경로를 유지합니다. 숫자 접미사의 experiments/runs 폴더는 역사적 run ID이므로 유지합니다. `src/softmax_icl`의 호환 파일은 소수만 남으며 새 코드의 진입점이 아닙니다.

## 2026-11-24 검증과 한계

- 실제 checkpoint의 4개 학습 사례에서 forward/Jacobian/gradient/full Hessian/Schur Hessian/조건부 해/bias-free HVP와 이론 curve 비교: 저장된 기존 값과 최대 절대차 0.
- 9개 단위 테스트: ridge normal equation, explicit feature contraction, Gaussian 충분통계 moments, pool 분해, SVD fallback, cache/hash, 예산 복구, 파일 lock, checkpoint 재개.
- 원본 Lu 모델 대비 forward/gradient/짧은 training 일치와 penalty/ensemble 검증 3개 통과.
- 기존 실행 adapter와 새 핵심을 실제 checkpoint 복사본에서 2회 업데이트: 동일 결과. 원본 학습 checkpoint 미변경.
- 기존 결과 report 재실행 성공. 긴 sweep 전체를 재실행한 검증은 아닙니다.
- Affine factor layout은 현재 d=30에 한정됩니다. d를 바꾸려면 레이아웃 일반화와 별도 검증이 필요합니다. ell 변경은 명시적 attention scale과 데이터 설정을 함께 조정해야 합니다.

## 학습 재개

현재 PAUSE_REQUESTED와 paused 상태를 유지하며 시간당 자동점검도 멈췄습니다. 사용자의 재개 요청 뒤 `scripts/licl.py resume --confirm`을 실행합니다. 이 명령은 maintenance_pause 기록의 중지 시간을 전체 시한에 더하고 누적 모델 예산은 초기화하지 않습니다. 그 뒤 기존 시간당 앱 점검을 재활성화합니다. 정리 자체가 새로운 학습 시작을 의미하지 않습니다.

τ=1.1 finite-budget endpoint는 수렴 인증과 별개입니다. 1% plateau는 계산 종료 screen이며 기존 gradient/목적함수/독립 교란 기준을 통과했다는 의미가 아닙니다. 혼합 학습 예산과 최적화 불확실성은 계속 표시합니다.
