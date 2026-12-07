# Numerical validation of the Landau theory of linear in-context learning

**발표자** 김대식(Daesik Kim) · 물리학 연구를 위한 기계학습 기말 프로젝트

선형 in-context learning에서 학습 데이터셋이 달라질 때 예측이 얼마나 달라지는지 조사한다. Reduced linear attention의 점근 이론이 예측하는 두 극댓값을 유한 차원에서 검증하고, 두 full KQV 모델에서 그 위치와 크기가 어떻게 달라지는지 비교한다.

## 핵심 그림 재현 — task 다양도에 따른 IDG fluctuation error

![세 κ에서 비교한 theory-full KQV의 IDG E1과 95% pool bootstrap 구간](results/task_diversity/complete.png)

**실행 환경** Windows 64비트, Python 3.12.14, CPU. 이 그림은 NumPy 2.5.4와 Matplotlib 3.11.2로 검증했다. GPU, 원본 체크포인트, 재학습은 필요 없다. 아래 명령은 Windows PowerShell 기준이다.

~~~powershell
git clone https://github.com/dskkim/LICL-asymptotic-theory-numerical-test.git
cd LICL-asymptotic-theory-numerical-test
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install numpy==2.5.4 matplotlib==3.11.2
.venv/Scripts/python.exe scripts/reproduce_idg.py
~~~

이미 내려받은 경우 저장소 루트에서 가상환경 생성부터 실행한다. macOS와 Linux에서는 python3.12로 환경을 만들고 실행 경로를 .venv/bin/python으로 바꾼다.

- **입력** [pool별 측정값 50개](results/task_diversity/complete.csv). 각 행은 κ, τ, pool 번호, 데이터셋 수 R, E1_pool과 검산용 구간 양끝을 담는다.
- **출력** results/task_diversity/reproduced.png 및 reproduced.csv. [재현 코드](scripts/reproduce_idg.py)는 E1_pool에서 11개 평균과 구간을 다시 계산하고 저장된 구간과 대조한다.
- **해석** 세 κ에서 모두 τ=1.05의 표본 평균이 1.00과 1.10보다 낮다. 오차막대는 각 지점의 불확실성을 나타낸다. 이 그림만으로 연속적인 곡선의 극솟값 위치나 발생 원인을 확정할 수 없다.

## 데이터와 측정 방법

외부 데이터 다운로드 없이 [표본 생성 코드](src/licl/training/data)와 [실험 설정](configs)으로 합성 데이터를 만든다. 그림은 bias와 별도 readout이 없는 theory-full KQV에서 Q를 먼저 푼 결과다. d=30, ℓ=9810, σ=0.3, factor L2 계수는 10⁻⁶이다. κ=k/d, τ=n/d²이다.

| κ | k | τ | task pools B | datasets per pool R |
|---|---|---|---|---|
| 0.3 | 9 | 1.00, 1.05, 1.10, 1.15 | 4 | 4 |
| 0.5 | 15 | 1.00, 1.05, 1.10 | 6 | 6 |
| 0.7 | 21 | 1.00, 1.05, 1.10, 1.15 | 4 | 4 |

같은 pool의 독립 학습 데이터셋 R개로 훈련한 모델을 공통 IDG context에서 평가한다. 각 context에서 예측의 표본분산(분모 R−1)을 구한 뒤 context에 대해 평균한다. 이 추정량은 유한 ensemble의 정확한 오차 분해에 쓰는 분모 R의 분산과 구분한다. pool별 값에 동일한 가중치를 주고, B개 pool을 복원추출하는 모든 순서쌍 조합(B의 B제곱 개)에서 평균의 2.5%, 97.5% 분위수를 계산한다.

전체 연구용 패키지는 [pyproject.toml](pyproject.toml)에 정의했다. 추가 분석은 가상환경에서 다음 명령으로 설치한다. 초기 JAX 실험까지 실행할 때는 analysis 대신 analysis,model을 지정한다.

~~~powershell
.venv/Scripts/python.exe -m pip install -e ".[analysis]"
~~~

아래의 과거 실험 보고서와 스펙트럼 분석 명령 일부는 로컬 runs/의 원본 예측과 체크포인트가 필요하다. GitHub에는 그림 재현용 집계 데이터와 실행 코드를 제공한다.

## 코드 구조

~~~text
src/licl/
  model/                  # reduced_linear_attention.py, bias_free.py, affine.py
  training/
    data/                 # task, context, query 생성 및 압축과 캐시
    optimization/         # 조건부 ridge, HVP, Schur, Hessian
    study.py              # 학습, 교란 검증, 체크포인트 재개
  analysis/
    evaluation/           # pool 내부 E₁, bootstrap
    theory/               # 점근 이론과 peak 탐색
    spectra/              # Hessian, Gauss–Newton, 비선형 및 상대 곡률
    plot_*.py, report_*.py
  runtime/                # 저장, 잠금, 시간 예산
scripts/                  # 실행 및 기존 명령 호환
experiments/              # 과거 실험별 재현 코드
runs/                     # 학습 기록, 데이터, 체크포인트
results/                  # 수치 표 및 그래프
~~~

RLA의 저장 폴더와 모델 ID는 `reduced_linear_attention`입니다. 저장된 설정 해시와 기존 NPZ 필드는 재개 호환성을 위해 유지합니다.
[코드 지도](docs/reorganization.md) · [수업용 notebook](notebooks/01_full_linear_attention.ipynb)

## 모델과 목적함수

초기 실험의 공통 데이터는 d=30, k=15, ell=3270, sigma=0.3입니다. IDG는 같은 task pool의 새 context, ICL은 새 Gaussian task를 사용합니다. Dataset fluctuation은 pool 안에서 계산하고 pool에 대해 평균합니다.

- Affine: Q,K,V의 bias와 별도 readout을 포함합니다. 현재 검증된 factor layout은 d=30, 2911개입니다.
- Bias-free: bias와 학습하는 별도 readout 없이 label 출력 성분을 읽습니다.
- 두 full 모델의 목적함수: mean MSE + lambda_NN/2 * ||theta||², lambda_NN=1e-6.
- Reduced linear attention: mean MSE + lambda_theory/d * ||W||², lambda_theory=3e-5. Gradient flow를 적분하지 않고 선형방정식을 풉니다.

Factor-L2와 reduced linear attention의 정규화 효과를 동일시하지 않습니다. `accepted.json`은 기존 수렴/교란 검증을 통과한 결과입니다. `finite_budget.json`은 계산 예산으로 종료한 미인증 결과로 별도 표시합니다.

## 명시적 실행 명령

프로젝트 루트의 기존 `.venv/Scripts/python.exe`를 사용합니다.

```powershell
.venv/Scripts/python.exe -B scripts/licl.py status
.venv/Scripts/python.exe -B scripts/licl.py report --include-tau03
.venv/Scripts/python.exe -B -m unittest discover -s tests -v
.venv/Scripts/python.exe -B -m unittest discover -s experiments/full_linear_fig5a/tests -p test_model.py -v
```

이론 곡선은 `scripts/theory_curve.py --output results/tables/reference.csv`로 명시적으로 계산합니다. 이번 정리에서는 새로운 parameter search나 sweep을 실행하지 않았습니다.

학습을 다시 시작할 때만 과거 full_kqv_final_v1 전용 `scripts/licl.py resume --confirm`을 사용합니다. 정리로 멈춘 시간만큼 전체 시한을 조정하고 기존 모델별 active-time budget을 보존합니다. 시간당 앱 점검도 별도로 다시 활성화해야 합니다. 

프로젝트 최상위 폴더 이름과 `runs/` 경로는 checkpoint 호환성 때문에 유지합니다. `src/softmax_icl`의 소수 파일은 과거 import 호환용이며 현재 모델은 `src/licl`에 있습니다. 원본 Lu 코드와 라이선스는 수정하지 않았습니다.

## 최근 결과를 분석하는 순서

- Q 우선 학습과 부분공간 분해는 scripts/qfirst_pool_projection.py와 src/licl/analysis/qfirst_pool_projection_report.py를 사용합니다.
- κ별 IDG 비교는 python -B src/licl/analysis/compare_task_diversity.py로 실행합니다. 출력은 results/task_diversity/에 저장됩니다.
- src/licl/analysis/spectra/에서 hessian/plot_spectra.py → gauss_newton/plot_gn.py → curvature/compute.py 및 plot.py → relative/compute.py 및 plot.py 순서로 실행합니다. 계산별 중간 파일은 results/spectra/ 아래에 저장됩니다. 기존 계산 결과로 그림만 다시 만들 때에는 해당 plot.py를 실행합니다.
- RLA feature는 model/reduced_linear_attention.py, SVD 및 Cholesky 해법은 training/optimization/reduced_linear_attention.py에 있습니다.
