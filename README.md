# Numerical validation of the Landau theory of linear in-context learning

**발표자** 김대식(Daesik Kim) · 물리학 연구를 위한 기계학습 기말 프로젝트

Reduced linear attention의 in-context learning 점근 이론이 예측하는 crossover 및 interpolation threshold에서의 일반화 오차 극댓값을 유한한 hyperparameter 값에서 검증한다. Reduced linear attention과 KQV 행렬을 학습 변수로 갖는 두 full linear attention 모델을 학습시켜 결과를 비교하고 분석한다.

## 핵심 그림 · Task diversity가 부족하고 context가 긴 영역에서의 예측 오차 변동

![κ=0.5, d=30, ℓ=9810에서 세 모델과 점근 이론의 IDG fluctuation error](results/figures/idg_fluctuation_error.png)

Task diversity deficiency ($\kappa=k/d<1$)와 긴 context ($\ell\gg d$) 조건에서, IDG 일반화 오차 중 **최적화된 학습 파라미터의 분산에 의존하는 성분** $E_1$을 표본 복잡도 $\tau=n/d^2$에 따라 비교한다.

## 실행 환경과 그림 재현

검증 환경은 Windows 64비트, CPU, Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2이다. 아래 명령은 Windows PowerShell 기준이다. 학습 코드는 Windows 파일 잠금을 사용한다.

~~~powershell
git clone https://github.com/dskkim/LICL-asymptotic-theory-numerical-test.git
cd LICL-asymptotic-theory-numerical-test
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install numpy==2.5.4 scipy==1.18.1 matplotlib==3.11.2
.venv/Scripts/python.exe -m pip install -e ".[analysis]"
.venv/Scripts/python.exe -m licl.analysis.idg
~~~

[그림 재현 코드](src/licl/analysis/idg.py)는 [pool별 측정값과 dataset ID](data/pools.csv)에서 49개 모델·$\tau$ 조합의 평균과 구간을 다시 계산한다. 이론선은 [점근식](src/licl/analysis/theory/vectorized.py)으로 계산한다. 출력 경로는 `results/figures/idg_fluctuation_error.png`이다.

## 1. 학습 표본과 공통 평가 context 생성

- $d=30$, $k=15$, $\kappa=k/d=0.5$, $\ell=9810$, $\sigma=0.3$, $\gamma=1/300$이다. 각 pool에 표준 가우시안 task 벡터 $k$개를 고정한다.
- context마다 pool에서 한 task $w$를 뽑는다. 각 입력은 $x\sim N(0,I_d/d)$, 라벨은 $y=x^\top w+\epsilon$, $\epsilon\sim N(0,\sigma^2)$이다. 마지막 query의 라벨은 가리고 예측 대상으로 저장한다. 이 context $n$개가 학습 dataset 하나다.
- pool 번호 $b$, dataset 번호 $r$에 대해 학습 seed는 $2100000+10000b+100n+r$, pool seed는 $11001+b$이다. IDG 평가는 같은 pool의 새 context 4096개를 사용한다. IDG seed는 $41001+b$로 고정해 같은 pool에서 모든 모델의 예측을 짝지을 수 있다. [생성기](src/licl/training/data/contexts.py) · [긴 context의 Gram 행렬 압축](src/licl/training/data/compression.py) · [seed와 설정](configs/research.json)

## 2. 세 모델 학습과 최적화 방법

| 모델 | 목적함수와 학습 방식 |
|---|---|
| Reduced linear attention | $\mathrm{MSE}+(\lambda_{\rm theory}/d)\lVert\Gamma\rVert_F^2$, $\lambda_{\rm theory}=2\times10^{-5}$. context feature의 ridge 정규방정식을 Cholesky 분해로 풀고 상대 잔차를 검산한다. |
| Bias-free full KQV | bias와 별도 readout 없이 label 출력을 읽는다. 축약 초기조건에서 $Q$를 먼저 조건부로 푼 뒤 factor를 최적화한다. |
| Affine full KQV | affine 성분과 별도 readout을 포함한다. [공개한 seed 301 초기값](data/affine_init301.npz)에서 시작해 $Q$와 출력 bias를 조건부로 풀고 나머지 factor를 최적화한다. |

두 full 모델은 평균 MSE에 $\lambda_{\rm NN}\lVert\theta\rVert^2/2$를 더한다($\lambda_{\rm NN}=10^{-6}$). reduced 모델의 penalty는 composite parameter에 걸리므로 수치와 의미가 다르다.

### 선형 블록을 먼저 푸는 단계

Reduced linear attention은 ridge 문제 전체를 한 번에 푼다. 양의 ridge를 더한 정규행렬은 양의 정부호이므로 Cholesky 분해를 쓸 수 있다. 코드에서는 표본 수와 feature 수 중 작은 차원의 행렬을 분해한다. 노트북의 `DIRECT="auto"`는 정규방정식의 상대 잔차를 확인하고, Cholesky 풀이가 실패하거나 잔차가 기준에 미달하면 설계행렬을 직접 SVD로 분해한다.

두 full KQV 모델에서는 일부 변수만 조건부로 선형이다. **Bias-free full KQV**는 축약 초기조건에서 $K,v$를 고정하고 $Q$의 ridge 정규방정식을 먼저 푼다. 이후에는 목적함수를 평가할 때마다 현재 $Q,K$에 대한 최적 $v$를 Cholesky로 구한다. 추가적인 $Q,K$ 교대 업데이트에서는 설계행렬의 SVD를 사용한다. **Affine full KQV**는 나머지 변수가 주어질 때 $Q$의 학습 성분과 출력 bias를 기본적으로 SVD로 함께 구한다. SVD는 정규행렬을 만들 때 작은 특잇값의 상대 정밀도가 떨어지는 문제를 피한다. 이 조건부 해를 대입한 목적함수에서 나머지 변수의 업데이트를 정한다. [Q 우선 초기화](src/licl/training/optimization/q_first.py) · [Affine 조건부 풀이](src/licl/training/optimization/variable_projection.py)

### 나머지 변수의 업데이트

| 방법 | 한 번의 업데이트를 정하는 방식 |
|---|---|
| L-BFGS-B | 최근 gradient 변화로 곡률을 근사해 방향을 잡고, line search로 이동 거리를 정한다. |
| Trust-region Krylov | 허용 반경 안에서 손실의 이차 근사를 줄이는 step을 구한다. 실제 손실 감소와 예측 감소의 일치 정도에 따라 다음 반경을 조절한다. |
| Damped Newton | Hessian에 양의 damping을 더한 선형계로 하강 방향을 구한다. Armijo 조건을 만족할 때까지 이동 거리를 줄이고, 하강 방향을 얻기 어려우면 damping을 키운다. |

기존 연구용 `Study.fit`과 affine $\tau=1.15$ 추가 학습의 기본 순서는 L-BFGS-B와 Trust-region Krylov의 교대다. 재학습 노트북의 `OPTIMIZER="auto"`는 이 둘 다음에 damped Newton까지 순환하며, 각 방법을 단독으로 선택할 수도 있다. 각 구간에서 수렴 후보에 도달하면 전체 gradient를 확인하고, 두 번의 교란 후 목적함수 차이와 공통 IDG·ICL context에서의 예측 RMS 차이를 검증한다. 통과한 모델에 `accepted.json`을 남긴다. [학습과 수렴 판정](src/licl/training/study.py) · [노트북의 solver 선택](src/licl/training/sweep.py) · [Damped Newton 구현](src/licl/training/optimization/damped_newton.py)

### 같은 학습 데이터를 생성해 한 pool 재학습하기

다음 첫 명령은 실제 dataset ID와 비교할 기록값만 출력한다. 다음 세 명령은 각각 지정한 모델의 해당 pool을 실제로 계산한다. Full KQV의 계산시간은 수렴 속도와 하드웨어에 따라 달라진다.

~~~powershell
.venv/Scripts/python.exe -m licl.training.replay --model bias_free --tau 0.50 --pool 0 --plan
.venv/Scripts/python.exe -m licl.training.replay --model reduced_linear_attention --tau 0.50 --pool 0
.venv/Scripts/python.exe -m licl.training.replay --model bias_free --tau 0.50 --pool 0
.venv/Scripts/python.exe -m licl.training.replay --model affine_full --tau 0.50 --pool 0
~~~

[재학습 코드](src/licl/training/replay.py)는 `pools.csv`의 dataset ID를 사용한다. 출력은 `runs/public_replay/` 아래 모델·$n$·pool별 폴더에 저장한다. 마지막에는 재계산한 $E_1$과 공개 측정값을 함께 출력한다. 같은 명령은 기존 체크포인트를 이어서 사용한다. **solver를 바꿔 비교할 때에는 별도의 저장소 사본이나 새 출력 폴더에서 시작**해야 이전 solver의 완료 결과를 읽는 일을 피할 수 있다. Full 모델은 벽시계 시간으로 solver를 전환하고 수치 수렴을 판정하므로, 하드웨어가 달라지면 최종 예측에 차이가 생길 수 있다. 전체 그림의 학습을 재현하려면 `pools.csv`에 있는 각 모델·$\tau$·pool 조합에 같은 명령을 적용한다.

## 3. IDG fluctuation error와 오차막대

실험에서 고정한 task diversity는 $\kappa=0.5$이다. 서로 독립적으로 생성한 각 task pool $b$ 안에서는 task 벡터까지 고정하고 학습 dataset만 바꾼다. 한 pool의 $R$개 모델을 동일한 $M=4096$개 IDG context에서 평가한다. context $j$에 대한 모델 $r$의 예측을 $f_{rj}$, $R$개 모델의 평균 예측을 $\bar f_j$라 두면 그림에 사용한 값은 다음과 같다.

$$
\widehat E_{1,b}=\frac1M\sum_{j=1}^{M}\frac1{R-1}\sum_{r=1}^{R}(f_{rj}-\bar f_j)^2,
\qquad
\widehat E_1=\frac1B\sum_{b=1}^{B}\widehat E_{1,b}.
$$

$R-1$은 dataset 분산의 유한 표본 보정이다. 정확한 유한 ensemble 분해 $E_Q=E_0+E_1$을 검산할 때는 분모 $R$을 사용한다. $E_1$은 공통 context에서 **예측값의 분산**으로 추정한다. 특히 full KQV에서는 factor가 예측에 비선형으로 들어가므로 개별 파라미터의 분산을 단순 합산한 값과는 다르다. 각 점은 pool 평균에 같은 가중치를 준다. 95% 오차막대는 $B$개 pool을 $B$번 복원추출한 모든 $B^B$개 순서 있는 재표본에서 평균의 2.5·97.5 백분위수를 구해 표시한다. 빈 마커는 $B=3$이다. Affine의 $\tau=1.15$에서는 기존 3개 pool × 3개 dataset을 표시한다. 표본 확장에 대한 민감도를 확인할 수 있도록 [4×4 결과](https://github.com/dskkim/LICL-asymptotic-theory-numerical-test/tree/b00f18549881aef18494d7392c3a596bebf2042b)도 보존했다. Proxy 그림에서는 이 점의 95% 구간 상한(46.60)을 화살표 옆에 표시한다. [예측 분해 코드](src/licl/analysis/evaluation/ensemble.py)

## 노트북 선택

| 하고 싶은 일 | 사용할 노트북 |
|---|---|
| 저장된 pool별 데이터에서 발표 그림을 재현하고 모델·solver 소스와 재학습 계획을 확인 | [01_full_linear_attention](notebooks/01_full_linear_attention.ipynb) |
| 원하는 $\tau$, $B$, $R$과 solver를 지정해 소요 시간을 추정하고 직접 학습해 새 그림·CSV를 생성 | [02_configurable_idg_sweep](notebooks/02_configurable_idg_sweep.ipynb) |

### 입력한 τ 목록으로 직접 학습하기

[02_configurable_idg_sweep.ipynb](notebooks/02_configurable_idg_sweep.ipynb)의 첫 셀에 `TAUS`, pool 수 `B`, pool당 dataset 수 `R`을 지정한다. 기본값은 견적 모드다. 기록된 수렴 모델의 계산시간과 현재 컴퓨터에서 측정한 context 생성 속도로 예상 시간을 확인한 뒤 `RUN_TRAINING=True`로 바꿔 실행한다. 같은 설정으로 다시 실행하면 인증된 모델을 재사용한다. 결과 PNG와 CSV는 노트북이 출력하는 `runs/notebook_sweeps/…/reports/` 경로에 저장된다.

- `DIRECT="auto"`는 Cholesky 풀이와 잔차 검사를 먼저 하고 필요하면 SVD를 사용한다.
- `OPTIMIZER="auto"`는 L-BFGS, Trust-region Krylov, damped Newton을 구간별로 적용하고 gradient 기준에 도달하면 교란 검증으로 넘어간다. 각 방법을 단독으로 선택할 수도 있다.
- 연구 설정의 $d=30,\ell=9810$에서 새 표본을 학습한다. 작은 실행 예제는 노트북 안의 `demo` 설정을 사용한다. IDG 그림의 각 점은 선택한 $B\times R$개 결과가 모두 통과했을 때 표시한다.
- 독립 Windows 가상환경에서 demo의 두 표본 수($n=1,2$), $B=R=2$, 세 모델을 빈 캐시부터 실행했다. 24개 fit이 수렴했고 [검증용 6개 점](data/notebook_demo.csv)을 얻었다. 이 작은 예제는 실행 확인용이다.

~~~powershell
.venv/Scripts/python.exe -m jupyter lab notebooks/02_configurable_idg_sweep.ipynb
~~~

### 저장된 결과를 재현하고 코드 살펴보기

~~~powershell
.venv/Scripts/python.exe -m jupyter lab notebooks/01_full_linear_attention.ipynb
~~~

[수업용 노트북](notebooks/01_full_linear_attention.ipynb)은 모델과 solver를 찾아보는 진입점이다. 위에서 설치한 가상환경을 커널로 선택하면 `from licl.training.study import Study`로 학습 코드를 직접 불러올 수 있다. 새 셀에서 `import inspect; print(inspect.getsource(Study.fit))`를 실행하면 현재 사용하는 solver 전환 코드를 볼 수 있다. 모델은 [model](src/licl/model), 데이터와 최적화는 [training](src/licl/training), 이론과 결과 분석은 [analysis](src/licl/analysis)에 있다.

최종 그림의 PNG와 PDF는 [results/figures](results/figures)에 모았다. 관측값과 초기화는 [data](data)에 있다. 데이터 생성은 Lu et al.의 [공식 구현](https://github.com/Pehlevan-Group/incontext-asymptotics-experiments)을 참조했다.

추가 그림을 재현하려면 같은 환경에서 다음 명령을 실행한다.

~~~powershell
.venv/Scripts/python.exe -m licl.analysis.observables
.venv/Scripts/python.exe -m licl.analysis.spectrum
~~~

첫 명령은 susceptibility와 세 κ의 비교를, 둘째 명령은 저장한 Jacobian 특잇값에서 계산한 양의 고유값과 rank 기록으로 Gauss–Newton 그림을 그린다. 모형별 Jacobian 구성과 수치 rank 기준은 [spectrum.py](src/licl/analysis/spectrum.py)에 있다. 발표 자료는 준비되면 `docs/`에 추가할 수 있다.
