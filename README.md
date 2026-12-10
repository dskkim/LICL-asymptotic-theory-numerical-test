# Numerical validation of the Landau theory of linear in-context learning

**발표자** 김대식(Daesik Kim) · 물리학 연구를 위한 기계학습 기말 프로젝트

Reduced linear attention의 in-context learning 점근 이론이 예측하는 crossover 및 interpolation threshold에서의 일반화 오차 극댓값을 유한한 hyperparameter 값에서 검증한다. Reduced linear attention과 KQV 행렬을 학습 변수로 갖는 두 full linear attention 모델을 학습시켜 결과를 비교하고 분석한다.

## 핵심 그림 · 같은 task pool에서 학습 데이터를 바꿨을 때의 예측 변동

![κ=0.5에서 점근 이론과 세 모델의 IDG fluctuation error. 오른쪽은 crossover 확대.](results/figures/idg_fluctuation_error.png)

가로축은 $\tau=n/d^2$, 세로축은 IDG 일반화 오차 중 **학습 데이터셋에 따라 예측이 달라지는 성분** $E_1$이다. 점선은 점근 이론, 기호는 측정한 표본 평균이다. 오른쪽 패널은 $\tau=\kappa=0.5$ 부근을 확대한다. Bias-free full KQV에서는 $\tau=1.05$에서 양옆보다 평균이 낮고, Affine full KQV에서는 측정한 지점 중 $\tau=1.15$의 평균이 가장 높다. 이 그림의 affine 1.15는 수렴한 3 pools × 4 datasets를 사용했다.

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

## 1. 학습 표본과 공통 평가 문맥 생성

- $d=30$, $k=15$, $\kappa=k/d=0.5$, $\ell=9810$, $\sigma=0.3$, $\gamma=1/300$이다. 각 pool에 표준 가우시안 task 벡터 $k$개를 고정한다.
- 문맥마다 pool에서 한 task $w$를 뽑는다. 각 입력은 $x\sim N(0,I_d/d)$, 라벨은 $y=x^\top w+\epsilon$, $\epsilon\sim N(0,\sigma^2)$이다. 마지막 query의 라벨은 가리고 예측 대상으로 저장한다. 이 문맥 $n$개가 학습 dataset 하나다.
- pool 번호 $b$, dataset 번호 $r$에 대해 학습 seed는 $2100000+10000b+100n+r$, pool seed는 $11001+b$이다. IDG 평가는 같은 pool의 새 문맥 4096개를 사용한다. IDG seed는 $41001+b$로 고정해 같은 pool에서 모든 모델의 예측을 짝지을 수 있다. [생성기](src/licl/training/data/contexts.py) · [긴 문맥의 Gram 행렬 압축](src/licl/training/data/compression.py) · [seed와 설정](configs/research.json)

## 2. 세 모델 학습과 최적화 방법

| 모델 | 목적함수와 학습 방식 |
|---|---|
| Reduced linear attention | $\mathrm{MSE}+(\lambda_{\rm theory}/d)\lVert\Gamma\rVert_F^2$, $\lambda_{\rm theory}=2\times10^{-5}$. 문맥 feature의 ridge 정규방정식을 Cholesky 분해로 풀고 상대 잔차를 검산한다. |
| Bias-free full KQV | bias와 별도 readout 없이 label 출력을 읽는다. 축약 초기조건에서 $Q$를 먼저 조건부로 푼 뒤 factor를 최적화한다. |
| Affine full KQV | affine 성분과 별도 readout을 포함한다. [공개한 seed 301 초기값](data/affine_init301.npz)에서 시작해 $Q$와 출력 bias를 조건부로 풀고 나머지 factor를 최적화한다. |

두 full 모델은 평균 MSE에 $\lambda_{\rm NN}\lVert\theta\rVert^2/2$를 더한다($\lambda_{\rm NN}=10^{-6}$). reduced 모델의 penalty는 composite parameter에 걸리므로 수치와 의미가 다르다.

**실제 업데이트를 정하는 세 연산**은 다음과 같다. 연속시간 gradient flow를 고정된 학습률로 적분하는 구현과 구분된다.

1. **L-BFGS-B**는 최근 gradient 변화로 탐색 방향을 근사하고 line search로 이동 거리를 정한다.
2. **Trust-Krylov**는 현재 점 근방의 이차 근사와 trust radius로 step을 정한다. Bias-free 모델은 Hessian-vector product, Affine 모델은 조건부 최소화 후의 Hessian을 제공한다.
3. **조건부 ridge/block solve**는 다른 factor를 고정해 선형이 되는 블록의 최소점을 직접 구한다. Bias-free 경로에서는 $Q,K$의 교대 해법과 SVD factor 재조정도 사용한다. Affine 경로에서는 목적함수 평가 안에서 선형 블록을 푼다. 이 연산에는 별도의 step-size 탐색이 없다.

기본 solver는 L-BFGS-B로 시작해 약 60초 단위로 수렴 여부를 확인하고 Trust-Krylov와 교대한다. 알고리즘과 순서·시간·line search·trust radius를 바꾸는 곳은 [Study.fit](src/licl/training/study.py)이다. Q-first 초기화는 [initialize_q_first](src/licl/training/optimization/q_first.py), 조건부 해법은 [optimization](src/licl/training/optimization)에 있다. 수렴 후보는 전체 gradient와 두 번의 교란 후 목적함수 차이 및 공통 IDG·ICL 예측 RMS를 확인한다. 통과하면 `accepted.json`을 저장한다.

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

한 pool $b$의 $R$개 모델을 동일한 $M=4096$개 IDG 문맥에서 평가한다. 문맥 $j$에 대한 모델 $r$의 예측을 $f_{rj}$, $R$개 모델의 평균 예측을 $\bar f_j$라 두면 그림에 사용한 값은 다음과 같다.

$$
\widehat E_{1,b}=\frac1M\sum_{j=1}^{M}\frac1{R-1}\sum_{r=1}^{R}(f_{rj}-\bar f_j)^2,
\qquad
\widehat E_1=\frac1B\sum_{b=1}^{B}\widehat E_{1,b}.
$$

$R-1$은 dataset 분산의 유한 표본 보정이다. 정확한 유한 ensemble 분해 $E_Q=E_0+E_1$을 검산할 때는 분모 $R$을 사용한다. 각 점은 pool 평균에 같은 가중치를 준다. 95% 오차막대는 $B$개 pool을 $B$번 복원추출한 모든 $B^B$개 순서 있는 재표본에서 평균의 2.5·97.5 백분위수를 구해 표시한다. 빈 마커는 $B=3$이다. Affine의 $\tau=1.15$에서는 pool마다 4개 dataset을 사용했다. [예측 분해 코드](src/licl/analysis/evaluation/ensemble.py)

## 입력한 τ 목록으로 직접 학습하는 노트북

[02_configurable_idg_sweep.ipynb](notebooks/02_configurable_idg_sweep.ipynb)의 첫 셀에 `TAUS`, pool 수 `B`, pool당 dataset 수 `R`을 지정한다. 기본값은 견적 모드다. 기록된 수렴 모델의 계산시간과 현재 컴퓨터에서 측정한 문맥 생성 속도로 예상 시간을 확인한 뒤 `RUN_TRAINING=True`로 바꿔 실행한다. 같은 설정으로 다시 실행하면 인증된 모델을 재사용한다. 결과 PNG와 CSV는 노트북이 출력하는 `runs/notebook_sweeps/…/reports/` 경로에 저장된다.

- `DIRECT="auto"`는 Cholesky 풀이와 잔차 검사를 먼저 하고 필요하면 SVD를 사용한다.
- `OPTIMIZER="auto"`는 L-BFGS, Trust-region Krylov, damped Newton을 구간별로 적용하고 gradient 기준에 도달하면 교란 검증으로 넘어간다. 각 방법을 단독으로 선택할 수도 있다.
- 연구 설정의 $d=30,\ell=9810$에서 새 표본을 학습한다. 작은 실행 예제는 노트북 안의 `demo` 설정을 사용한다. IDG 그림의 각 점은 선택한 $B\times R$개 결과가 모두 통과했을 때 표시한다.
- 독립 Windows 가상환경에서 demo의 두 표본 수($n=1,2$), $B=R=2$, 세 모델을 빈 캐시부터 실행했다. 24개 fit이 수렴했고 [검증용 6개 점](data/notebook_demo.csv)을 얻었다. 이 작은 예제는 실행 확인용이다.

~~~powershell
.venv/Scripts/python.exe -m jupyter lab notebooks/02_configurable_idg_sweep.ipynb
~~~

## Jupyter에서 프로젝트 코드 사용하기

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
