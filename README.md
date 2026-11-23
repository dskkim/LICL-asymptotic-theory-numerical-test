# LICL numerical experiments

Full affine KQV, bias-free theory-block KQV, direct Gamma-ridge를 동일 데이터에서 비교합니다. 2026-11-24 코드 정리를 위해 계산과 시간당 자동 점검을 **일시 중지**했습니다. 기존 결과와 체크포인트는 보존되어 있습니다.

## 코드 구조

```text
src/licl/
  data/          # Gaussian contexts, G/q 압축, 캐시와 seed/hash
  models/        # affine.py, bias_free.py, reduced.py
  optimization/  # 조건부 ridge, exact Hessian, Schur, HVP, SVD fallback
  theory/        # 점근 이론 curve와 후보 peak 탐색 함수
  evaluation/    # pool 내부 EQ/E0/E1, pool bootstrap
  runtime/       # 원자적 저장, 누적 계산 예산, 단일 writer 잠금
scripts/
  licl.py        # status / report / resume
  theory_curve.py
notebooks/01_full_linear_attention.ipynb
experiments/     # 기존 실행 설정·복구 어댑터와 역사적 진단
runs/           # 원래 경로의 데이터·체크포인트·누적 시간 (Git 제외)
results/        # 기존 표·그림 보존
```

[전체 코드 지도와 흐름도](docs/reorganization.md) · [검증 결과](docs/reorganization_validation.json) · [수업용 notebook](notebooks/01_full_linear_attention.ipynb)

## 모델과 목적함수

공통 데이터는 d=30, k=15, ell=3270, sigma=0.3입니다. IDG는 같은 task pool의 새 context, ICL은 새 Gaussian task를 사용합니다. Dataset fluctuation은 pool 안에서 계산하고 pool에 대해 평균합니다.

- Affine: Q,K,V의 bias와 별도 readout을 포함합니다. 현재 검증된 factor layout은 d=30, 2911개입니다.
- Bias-free: bias와 학습하는 별도 readout 없이 label 출력 성분을 읽습니다.
- 두 full 모델의 목적함수: mean MSE + lambda_NN/2 * ||theta||², lambda_NN=1e-6.
- Reduced Gamma: mean MSE + lambda_theory/d * ||Gamma||², lambda_theory=3e-5. Gradient flow를 적분하지 않고 선형방정식을 풉니다.

Factor-L2와 Gamma-ridge의 정규화 효과를 동일시하지 않습니다. `accepted.json`은 기존 수렴/교란 검증을 통과한 결과입니다. `finite_budget.json`은 계산 예산으로 종료한 미인증 결과로 별도 표시합니다.

## 명시적 실행 명령

프로젝트 루트의 기존 `.venv/Scripts/python.exe`를 사용합니다.

```powershell
.venv/Scripts/python.exe -B scripts/licl.py status
.venv/Scripts/python.exe -B scripts/licl.py report --include-tau03
.venv/Scripts/python.exe -B -m unittest discover -s tests -v
.venv/Scripts/python.exe -B -m unittest discover -s experiments/full_linear_fig5a/tests -p test_model.py -v
```

이론 곡선은 `scripts/theory_curve.py --output results/tables/reference.csv`로 명시적으로 계산합니다. 이번 정리에서는 새로운 parameter search나 sweep을 실행하지 않았습니다.

학습을 다시 시작할 때만 `scripts/licl.py resume --confirm`을 사용합니다. 정리로 멈춘 시간만큼 전체 시한을 조정하고 기존 모델별 active-time budget을 보존합니다. 시간당 앱 점검도 별도로 다시 활성화해야 합니다. 지금은 자동 재개하지 않습니다.

프로젝트 최상위 폴더 이름과 `runs/` 경로는 checkpoint 호환성 때문에 유지합니다. `src/softmax_icl`의 소수 파일은 과거 import 호환용이며 현재 모델은 `src/licl`에 있습니다. 원본 Lu 코드와 라이선스는 수정하지 않았습니다.
