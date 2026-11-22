# LICL asymptotic theory: full linear attention

현재 연구는 **full K,Q,V linear attention**의 dataset-fluctuation error를 같은 데이터의 reduced Gamma-ridge 및 linear asymptotic theory와 비교합니다. Softmax 실험은 종료했으며 현재 checkout에서는 제외했습니다. 과거 commit과 로컬 원본은 보존합니다.

## 최신 실행 구조 (2026-11-22 문서 갱신)

현재 실행 관리자는 [full_kqv_final_v1](experiments/full_kqv_final_v1/README.md)입니다. Affine full KQV, bias-free theory-block full KQV, direct Gamma-ridge를 동일 데이터에서 비교합니다. 목표는 모델 종류별 11 tau × 8 pools × 8 datasets = 704개이며 완료 수와 구분합니다. 아래 32개 확장 설명은 이전 단계입니다.

[저장 결과 안내와 스냅샷 검증](docs/publication_20261122.md) · [최신 coverage](results/tables/full_kqv_final_v1/coverage.csv) · [최신 IDG 그림](results/figures/full_kqv_final_v1/Figure_idg.png)

## 시작하기

- [수업용 notebook: 모델·계산 흐름·결과 읽기](notebooks/01_full_linear_attention.ipynb)
- [현재 32개 모델 범위 확장](experiments/stationary_full_sweep_v4/TAU_EXTENSION.md)
- [모델과 파라미터 원본 보존](experiments/stationary_full_sweep_v4/PARAMETER_ARCHIVE.md)
- [검증된 방법과 재현](experiments/ridge_statistics_stationarity_v3/REPRODUCE.md)
- [AI 보조 사용 기록](docs/ai_usage.md)

## Data / Model / Objective

Data: d=30, k=15, ell=3270, sigma=0.3, gamma=0.01. 한 학습 사례는 demonstration과 마지막 query를 포함하는 context입니다. 같은 task pool 내에서 독립 dataset을 만들고, 동일한 ICL/IDG 평가 contexts에서 비교합니다.

Model: Lu et al. Fig.5A one-block full linear attention. Affine Q,K,V 및 readout을 학습합니다. Softmax, MLP, LayerNorm을 추가하지 않습니다. 실제 token에서 G와 q를 계산하여 마지막 query만 평가합니다.

Full objective: mean MSE + lambda_NN/2 * ||theta||^2, lambda_NN=1e-6.
Reduced objective: mean MSE + lambda_theory/d * ||Gamma||_F^2, lambda_theory=3e-5. **두 regularization은 동등하지 않습니다.**

## 계산 흐름

```mermaid
flowchart TD
 A[설정과 독립 seed] --> B[고정 데이터와 공통 평가 contexts]
 B --> C[실제 tokens를 G와 q로 압축]
 C --> D[Full KQV: SVD variable projection]
 D --> E[L-BFGS-B 및 Newton / trust-region]
 E --> F[Gradient·목적함수·교란 후 예측 안정성 검증]
 C --> G[동일 데이터의 direct Gamma-ridge]
 F --> H[Pool 내부 EQ/E0/E1 집계]
 G --> H
 I[Asymptotic theory] --> J[CSV 및 PNG/PDF 비교]
 H --> J
```

## 현재 결과와 범위

2026-11-16: 기존 7 tau × 2 pools × 4 datasets = 56개 완료. Strict prediction tolerance 1e-5 통과48개, 승인된1e-3에서만 통과8개. Gradient1e-3 및 objective 상대차1e-7 기준은 유지합니다. 국소 안정성 검증이며 전역 최적해 증명이 아닙니다.

Full IDG E1은 tau0.5 부근 첫 극댓값과0.7의 감소를 보이나1.05까지 다시 증가합니다. 두 번째 peak 위치는 미확정입니다. B2/R4는 기술통계이며 통계적 확증으로 해석하지 않습니다.

추가 tau=1.10,1.20,1.35,1.50의32개를 계산 중입니다. 아래 기존56개 그림과 확장 결과를 구분합니다.

![IDG, completed first stage](results/figures/stationary_full_sweep_v4/Figure_idg.png)

[기존56개 수치표](results/tables/stationary_full_sweep_v4/summary.csv) · [확장 진행 수치표](results/tables/stationary_full_tau_extension/summary.csv)

## 코드 지도

| 위치 | 역할 |
|---|---|
| src/softmax_icl/data.py, config.py | Full linear에도 쓰는 공용 Gaussian 데이터·입력 검증 |
| src/softmax_icl/linear_probe.py | Reduced ridge와 점근 이론 |
| experiments/full_linear_fig5a/src | 원본 모델 adapter와 데이터 캐시 |
| experiments/kqv_convergence_v2/scripts/architecture.py | Full 예측, analytic Jacobian, loss |
| experiments/ridge_statistics_stationarity_v3/scripts | SVD variable projection, exact Hessian 및 Newton |
| experiments/stationary_full_sweep_v4/scripts/extend_tau.py | 현재32개 작업 실행·재개 |
| experiments/stationary_full_sweep_v4/scripts/report_extension.py | 기존56개와 새 결과 비교 |
| runs/ | 로컬 데이터·체크포인트·실행 상태, Git 제외 |
| results/ | 검토한 작은 수치표와 그래프 |

`softmax_icl`은 이전 패키지 이름입니다. 현재 추적하는 모듈은 full-linear 데이터·이론 공용 코드이며, 실행 중인 작업의 import 호환성을 위해 이름을 유지합니다. v2/v3는 검증된 구현을 보존한 폴더로 v4에서 재사용합니다.

## 재현

Python 환경은 [관측한 의존성](experiments/stationary_full_sweep_v4/requirements-observed.txt)을 참고합니다. 새 환경에서는 `pip install -e ".[model,analysis]"`로 설치할 수 있으며, 기존 환경을 실행 중에 변경하지 마세요.

```text
python -m unittest discover -s tests -p test_linear_probe.py
python -m unittest discover -s experiments/full_linear_fig5a/tests -p test_model.py
python -B experiments/stationary_full_sweep_v4/scripts/report_extension.py
```

보고서 재생성에는 로컬 checkpoints가 필요합니다. 공개 CSV/PNG/PDF와 notebook의 결과 읽기는 checkpoints 없이 가능합니다. Notebook은 장기 학습을 실행하지 않습니다. 실제 장기 실행 명령과 범위는 TAU_EXTENSION.md에 있습니다.

## 출처

Lu et al. (PNAS 2025), [공식 저장소](https://github.com/Pehlevan-Group/incontext-asymptotics-experiments). 사용한 원본 코드와 LICENSE, manifest는 experiments/full_linear_fig5a/vendor에 보존합니다. 원본 vendor에 포함된 다른 모델 분기는 upstream 보존을 위한 것이며 현재 softmax 실험을 실행한다는 의미가 아닙니다.
