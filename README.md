# Numerical validation of the Landau theory of linear in-context learning

**발표자** 김대식(Daesik Kim) · 물리학 연구를 위한 기계학습 기말 프로젝트

Reduced linear attention의 in-context learning 점근 이론이 예측하는 crossover 및 interpolation threshold에서의 일반화 오차 극댓값을 유한한 hyperparameter 값에서 검증한다. Reduced linear attention과 KQV 행렬을 학습 변수로 갖는 두 full linear attention 모델을 학습시켜 결과를 비교하고 분석한다.

발표 자료는 `docs/`에 추가할 예정이다.

## 목차

- [핵심 그림](#main-figure)
- [실행 환경과 그림 재현](#setup)
- [학습 표본과 공통 평가 context 생성](#samples)
- [세 모델의 예측함수와 최적화 방법](#models)
- [IDG fluctuation error와 오차막대](#idg-error)
- [Quick-check notebooks](#quick-check-notebooks)

코드 실행을 바로 확인하려면 [Quick-check notebooks](#quick-check-notebooks)로 이동해 두 노트북 중 하나를 실행한다. 첫 번째는 저장된 결과로 핵심 그림을 재현하고, 두 번째는 조건을 지정해 모델을 직접 학습하는 데 사용한다.

<a id="main-figure"></a>

## 핵심 그림 · Task diversity가 부족하고 context가 긴 영역에서의 예측 오차 변동

![κ=0.5, d=30, ℓ=9810에서 세 모델과 점근 이론의 IDG fluctuation error](results/figures/idg_fluctuation_error.png)

Task diversity deficiency ($\kappa=k/d<1$)와 긴 context ($\ell\gg d$) 조건에서, IDG 일반화 오차 중 **최적화된 학습 파라미터의 분산에 의존하는 성분** $E_1$을 표본 복잡도 $\tau=n/d^2$에 따라 비교한다.

<a id="setup"></a>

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

[그림 재현 코드](src/licl/analysis/idg.py)는 [pool별 측정값과 dataset ID](data/pools.csv)에서 50개 모델·$\tau$ 조합의 평균과 구간을 다시 계산한다. 이론선은 [점근식](src/licl/analysis/theory/vectorized.py)으로 계산한다. 출력 경로는 `results/figures/idg_fluctuation_error.png`이다.

<a id="samples"></a>

## 1. 학습 표본과 공통 평가 context 생성

- $d=30$, $k=15$, $\kappa=k/d=0.5$, $\ell=9810$, $\sigma=0.3$, $\alpha=\ell/d=327$, $\gamma=(1+\sigma^2)/\alpha=(1+\sigma^2)d/\ell=1/300$이다. 각 pool에 표준 가우시안 task 벡터 $k$개를 고정한다.
- context마다 pool에서 task 벡터 $w$ 하나를 뽑고, 같은 $w$로 입력·라벨 쌍 $(x_i,y_i)$를 $\ell+1$개 생성한다. 각 입력은 $x_i\sim N(0,I_d/d)$이고 $y_i=x_i^\top w+\epsilon_i$, $\epsilon_i\sim N(0,\sigma^2)$이다. 앞의 $\ell$쌍은 입력과 라벨을 모두 보여주는 예시다. 마지막 쌍에서는 query $x_{\ell+1}$만 보여주고, 입력에서 가린 $y_{\ell+1}$은 예측의 정답으로 저장한다. 학습 dataset 하나는 이런 context $n$개로 구성한다.
- Pool 번호 $b$, dataset 번호 $r$에 대해 pool의 난수 생성 seed는 $11001+b$, 학습 seed는 $2100000+10000b+100n+r$이다. IDG 평가에는 같은 pool에서 새로 생성한 context 4096개를 쓴다. 평가 seed를 $41001+b$로 고정하므로 같은 pool의 모델들은 동일한 query에 답한다. [표본 생성기](src/licl/training/data/contexts.py) · [context 압축](src/licl/training/data/compression.py) · [설정](configs/research.json)

<a id="models"></a>

## 2. 세 모델의 예측함수와 최적화 방법

마지막 입력을 $`x_{\ast}=x_{\ell+1}`$이라 하자. 라벨을 포함한 토큰은 $`z_i=(x_i,y_i)`$이고 마지막 query 토큰은 $`q=z_{\ell+1}=(x_{\ast},0)`$이다. $`G=(\ell+1)^{-1}\sum_{i=1}^{\ell+1}z_i z_i^\top`$는 query까지 포함한 Gram 행렬이다. Affine 모델에서는 모든 토큰 끝에 상수 1을 붙여 같은 방식으로 $`\tilde q,\tilde G`$를 만든다. 아래에서 벡터는 열벡터로 쓴다.

| 모델 | 한 context에 대한 예측 $`\hat y_{\ast}`$ |
|---|---|
| Reduced linear attention | $`\langle\Gamma,H_Z\rangle_F`$, 여기서 $`H_Z=\frac{1}{\ell}\sum_{i=1}^{\ell}x_{\ast}\left(d y_i x_i^\top\quad y_i^2\right)`$ |
| Bias-free full KQV | $`\dfrac{\ell+1}{\ell}q^\top QK^\top Gv`$, 여기서 $`v`$는 label 출력을 읽는 value 벡터 |
| Affine full KQV | $`\dfrac{\ell+1}{\sqrt{d}}\tilde{q}^\top \tilde{Q}\tilde{K}^\top\tilde G V r+b_{\rm out}`$, 여기서 $`r`$은 readout 벡터, $`b_{\rm out}`$은 출력 bias |

세 모델의 학습 목적함수는 다음과 같다. $\theta$는 해당 모델의 학습 변수를 펼쳐 모은 벡터다.

$$
L(\theta)=\frac{1}{n}\sum_{j=1}^n(\hat y_j-y_j)^2+\frac{\lambda}{2}\lVert\theta\rVert_2^2.
$$

- **Reduced linear attention**에서는 $\theta=\mathrm{vec}(\Gamma)$이고, 위 표기의 $\lambda=2\lambda_{\rm theory}/d=1.333\ldots\times10^{-6}$이다. 이론에서 사용하는 계수는 $\lambda_{\rm theory}=2\times10^{-5}$이다.
- **두 full KQV 모델**에서는 $\lambda=\lambda_{\rm NN}=10^{-6}$이다. Bias-free는 $(Q,K,v)$에, Affine은 $(\tilde{Q},\tilde{K},V,r,b_{\rm out})$에 penalty를 건다. 따라서 같은 수치의 $\lambda$도 reduced 모델과 full 모델에서 서로 다른 파라미터를 정규화한다.

### 선형 블록을 먼저 푸는 단계

**Reduced linear attention.** 한 context $Z$의 feature 행렬 $H_Z$는 $d\times(d+1)$이다. 표의 Frobenius 내적은 $\Gamma$와 $H_Z$에서 같은 위치의 원소끼리 곱해 모두 더한 값이다. 설계행렬 $H$는 각 학습 context의 $H_Z$를 행 우선 순서로 펼쳐 한 행씩 쌓은 행렬이다. 같은 순서로 펼친 $\theta$를 쓰면 전체 학습 예측은 $\hat{\mathbf y}=H\theta$이다. $H$의 행 수는 학습 context 수 $n=\tau d^2$, 열 수는 feature 수 $p=d(d+1)=930$이다. 양의 ridge를 포함하는 손실의 Hessian $(2/n)H^\top H+\lambda I_p$는 양의 정부호다. $n\ge p$이면 이에 비례하는 $p\times p$ 행렬을 Cholesky 분해하고, $n<p$이면 같은 해를 주는 $n\times n$ 쌍대 방정식을 풀어 계산량을 줄인다. 노트북의 `DIRECT="auto"`는 Cholesky 풀이가 실패하거나 정규방정식의 상대 잔차가 기준에 미달하면 $H$를 직접 SVD로 분해한다.

**Bias-free full KQV.** 외부 optimizer는 $K,v$만 업데이트한다. 초기 $K$는 seed 301에서 생성하고 $v=(0,\ldots,0,1)^\top$로 둔다. 첫 평가부터 모든 후보점·line search·수렴 교란 검사에서 해당 $K,v$를 고정하고 $Q$의 조건부 ridge 선형방정식을 푼다. 이렇게 얻은 $Q^\star(K,v)$를 대입한 목적함수를 최소화한다. L-BFGS-B, Trust-region Krylov, damped Newton이 같은 평가 함수를 사용한다. 두 곡률 기반 방법에는 조건부 해의 변화까지 포함한 Hessian-vector product를 제공한다. [조건부 Q 풀이](src/licl/training/optimization/bias_free.py)

발표 그림은 저장된 측정값에서 재현한다. 아래 학습 명령으로 얻는 Q 조건부 풀이 결과는 별도 경로에 저장한다.

**Affine full KQV.** 외부 optimizer가 $\tilde{K},V,r$을 제안할 때마다 **$\tilde{Q}$와 출력 bias**의 조건부 최소점을 기본적으로 SVD로 함께 구한 뒤 손실과 gradient를 계산한다. [Affine 조건부 풀이](src/licl/training/optimization/variable_projection.py)

SVD를 직접 쓰는 이유는 작은 특잇값에서 볼 수 있다. 설계행렬의 최대·최소 특잇값이 각각 $1$과 $10^{-8}$이면, 정규행렬의 대응 고유값은 그 제곱인 $1$과 $10^{-16}$이다. 정규행렬을 만드는 과정의 반올림 오차만으로도 작은 쪽 고유값을 정확히 구하기 어려워진다. 직접 SVD는 설계행렬에서 특잇값 $s$를 먼저 구하고, ridge 해에 필요한 가중치 $s/(s^2+a)$를 적용한다. 여기서 $a=n\lambda/2$이다.

### 나머지 변수의 업데이트

| 방법 | 한 번의 업데이트를 정하는 방식 |
|---|---|
| L-BFGS-B | 최근 gradient 변화로 곡률을 근사해 방향을 잡고, line search로 이동 거리를 정한다. |
| Trust-region Krylov | 허용 반경 안에서 손실의 이차 근사를 줄이는 step을 구한다. 실제 손실 감소와 예측 감소의 일치 정도에 따라 다음 반경을 조절한다. |
| Damped Newton | Hessian에 양의 보정값을 더해 이동 방향을 정한다. 먼저 한 걸음을 시도하고, 실제 손실 감소가 현재 기울기로 예상한 감소량의 일정 비율에 못 미치면 걸음을 절반씩 줄인다. 적절한 걸음을 찾기 어려우면 보정값을 키워 방향을 다시 구한다. |

`Study.fit`의 기본 설정과 한 pool 재학습 명령은 L-BFGS-B와 Trust-region Krylov를 교대로 사용한다. 노트북의 `OPTIMIZER="auto"`는 표의 순서대로 L-BFGS-B → Trust-region Krylov → damped Newton을 순환한다. 각 구간은 약 60초이며, solver가 먼저 반환하면 그 시점에 수렴 상태를 확인한다. 노트북에서는 한 방법만 선택할 수도 있다. 각 구간에서 수렴 후보에 도달하면 전체 gradient를 확인하고, 두 번의 교란 후 목적함수 차이와 공통 IDG·ICL context에서의 예측 RMS 차이를 검증한다. 통과한 모델에 `accepted.json`을 남긴다. [학습과 수렴 판정](src/licl/training/study.py) · [노트북의 solver 선택](src/licl/training/sweep.py) · [Damped Newton 구현](src/licl/training/optimization/damped_newton.py)

### 같은 학습 데이터를 생성해 한 pool 재학습하기

먼저 계산할 표본을 확인하려면 아래 선택 명령을 실행한다. 이 예시는 Bias-free 모델, $`\tau=0.50`$, pool 0에 대해 저장된 dataset ID 목록과 비교 기준인 pool별 $`E_1`$을 출력하고 종료한다. 다른 모델의 표본도 `--model`만 바꿔 확인할 수 있다.

~~~powershell
.venv/Scripts/python.exe -m licl.training.replay --model bias_free --tau 0.50 --pool 0 --plan
~~~

실제 계산은 아래에서 **확인하고 싶은 모델의 한 줄**을 실행한다. 세 모델을 비교하려면 세 줄을 모두 실행한다. 각 명령은 지정한 pool의 dataset마다 해당 모델을 풀고, 같은 IDG 평가 context에서 예측을 모아 그 pool의 $`E_1`$을 계산한다.

~~~powershell
.venv/Scripts/python.exe -m licl.training.replay --model reduced_linear_attention --tau 0.50 --pool 0
.venv/Scripts/python.exe -m licl.training.replay --model bias_free --tau 0.50 --pool 0
.venv/Scripts/python.exe -m licl.training.replay --model affine_full --tau 0.50 --pool 0
~~~

[재학습 코드](src/licl/training/replay.py)는 `data/pools.csv`에서 해당 dataset ID를 읽고, 공개 측정값과 재계산한 값을 함께 출력한다. `runs/public_replay/` 안의 출력 폴더 이름에는 모델명, 학습 context 수 $`n`$, pool 번호가 들어간다. 같은 명령을 다시 실행하면 저장된 체크포인트를 이어서 사용한다. 다른 solver를 비교할 때는 새 출력 경로를 사용한다. 공개 표본 전체를 계산하려면 `data/pools.csv`에 기록된 모델명, 표본 복잡도 $`\tau`$, pool 번호의 각 조합에 대해 실행한다.

<a id="idg-error"></a>

## 3. IDG fluctuation error와 오차막대

각 task pool에서 독립적인 학습 dataset $R$개를 생성해 모델을 하나씩 학습한다. 같은 task pool에서 평가용 context $M=4096$개를 새로 생성하고, 이 공통 표본에서 모든 모델의 예측을 비교한다. context $j$에 대한 모델 $r$의 예측을 $f_{rj}$, $R$개 모델의 평균 예측을 $\bar f_j$라 두면 그림에 사용한 값은 다음과 같다.

$$
\widehat E_{1,b}=\frac1M\sum_{j=1}^{M}\frac1{R-1}\sum_{r=1}^{R}(f_{rj}-\bar f_j)^2,
\qquad
\widehat E_1=\frac1B\sum_{b=1}^{B}\widehat E_{1,b}.
$$

$R-1$은 dataset 분산의 유한 표본 보정이다. 정확한 유한 ensemble 분해 $E_Q=E_0+E_1$을 검산할 때는 분모 $R$을 사용한다. $E_1$은 공통 context에서 **예측값의 분산**으로 추정한다. 특히 full KQV에서는 factor가 예측에 비선형으로 들어가므로 개별 파라미터의 분산을 단순 합산한 값과는 다르다. 학습 수렴 속도와 오차막대 크기에 따라 각 지점에서 $B=R$을 3에서 6 사이로 선택했다. 오차막대는 pool 단위 95% bootstrap 구간이다. [예측 분해 코드](src/licl/analysis/evaluation/ensemble.py)

## Quick-check notebooks

| 하고 싶은 일 | 사용할 노트북 |
|---|---|
| 저장된 기존 학습 결과 데이터로 일반화 오차 그래프를 재현하고 모델·solver 소스와 재학습 계획을 확인 | [quick_build_from_existing_data](notebooks/quick_build_from_existing_data.ipynb) |
| 원하는 $\tau$, $B$, $R$과 solver를 지정해 소요 시간을 추정하고 직접 학습해 새 그림·CSV를 생성 | [configurable_idg_sweep](notebooks/configurable_idg_sweep.ipynb) |

### 입력한 τ 목록으로 직접 학습하기

[configurable_idg_sweep.ipynb](notebooks/configurable_idg_sweep.ipynb)의 첫 셀에 `TAUS`, pool 수 `B`, pool당 dataset 수 `R`을 지정한다. 기본값은 견적 모드다. 기록된 수렴 모델의 계산시간과 현재 컴퓨터에서 측정한 context 생성 속도로 예상 시간을 확인한 뒤 `RUN_TRAINING=True`로 바꿔 실행한다. 같은 설정으로 다시 실행하면 인증된 모델을 재사용한다. 결과 PNG와 CSV는 노트북이 출력하는 `runs/notebook_sweeps/…/reports/` 경로에 저장된다.

- `DIRECT="auto"`는 Cholesky 풀이와 잔차 검사를 먼저 하고 필요하면 SVD를 사용한다.
- `OPTIMIZER="auto"`는 L-BFGS, Trust-region Krylov, damped Newton을 구간별로 적용하고 gradient 기준에 도달하면 교란 검증으로 넘어간다. 각 방법을 단독으로 선택할 수도 있다.
- 연구 설정의 $d=30,\ell=9810$에서 새 표본을 학습한다. 작은 실행 예제는 노트북 안의 `demo` 설정을 사용한다. IDG 그림의 각 점은 선택한 $B\times R$개 결과가 모두 통과했을 때 표시한다.

~~~powershell
.venv/Scripts/python.exe -m jupyter lab notebooks/configurable_idg_sweep.ipynb
~~~

### 저장된 결과를 재현하고 코드 살펴보기

~~~powershell
.venv/Scripts/python.exe -m jupyter lab notebooks/quick_build_from_existing_data.ipynb
~~~

[수업용 노트북](notebooks/quick_build_from_existing_data.ipynb)은 모델과 solver를 찾아보는 진입점이다. 위에서 설치한 가상환경을 커널로 선택하면 `from licl.training.study import Study`로 학습 코드를 직접 불러올 수 있다. 새 셀에서 `import inspect; print(inspect.getsource(Study.fit))`를 실행하면 현재 사용하는 solver 전환 코드를 볼 수 있다. 모델은 [model](src/licl/model), 데이터와 최적화는 [training](src/licl/training), 이론과 결과 분석은 [analysis](src/licl/analysis)에 있다.

최종 그림의 PNG와 PDF는 [results/figures](results/figures)에 모았다. 관측값과 초기화는 [data](data)에 있다. 데이터 생성은 Lu et al.의 [공식 구현](https://github.com/Pehlevan-Group/incontext-asymptotics-experiments)을 참조했다.

추가 그림을 재현하려면 같은 환경에서 다음 명령을 실행한다.

~~~powershell
.venv/Scripts/python.exe -m licl.analysis.observables
.venv/Scripts/python.exe -m licl.analysis.spectrum
~~~

첫 명령은 susceptibility와 세 κ의 비교를, 둘째 명령은 저장한 Jacobian 특잇값에서 계산한 양의 고유값과 rank 기록으로 Gauss–Newton 그림을 그린다. 모형별 Jacobian 구성과 수치 rank 기준은 [spectrum.py](src/licl/analysis/spectrum.py)에 있다.

## κ=0.5 Bias-free full KQV 학습 결과

조건부 Q 풀이로 τ 17개 지점의 452건을 인증했다. 기존 27건을 재사용하고 425건을 추가 학습했다. 표본은 `data/pools.csv`의 pool·dataset ID로 정한다. 외부 solver는 notebook의 auto 정책과 Trust-region Krylov 재시도를 사용했다. `training_times.csv`는 이전 방법의 소요 시간 기록이다.

B=R=6에서 τ=1.00, 1.05, 1.10의 평균 IDG fluctuation error는 1.68290, 2.43628, 2.61558이다. 여섯 pool에서 중앙 지점이 양옆 모두보다 낮은 경우는 0개였다. 세 κ 비교 그림에서 κ=0.3과 0.7은 이전 학습 방법의 측정값이다.

세 분석 명령은 공개 데이터만으로 네 그림의 PNG와 PDF를 생성한다. Field susceptibility proxy는 pool 평균으로 (1 + mean(E1_unbiased) / mean(E0_corrected)) / τ를 계산한다. E0는 평균 예측기의 MSE이고 E0_corrected = E0 − E1_unbiased/R이다. Bootstrap에서는 분자와 분모에 같은 pool을 복원 추출한다. 입력은 `data/bias_free_proxy_inputs.csv`에 있다.

스펙트럼은 Q, K, 유효 value 벡터의 학습 좌표 1,953개에 대한 예측 Jacobian으로 계산한다. 수치 rank 임계값을 넘는 특잇값 s가 만드는 고유값은 2s²/n이다. 각 pool의 선택된 dataset은 rank audit에 기록했다. 추가한 τ=1.15에는 인접한 τ=1.10의 pool·dataset ID를 적용했다. 전체 특잇값은 `data/bias_free_jacobian_singular_values.npz`에 있다.

연구실 체크포인트에서 공개 집계를 다시 계산하려면 설치된 프로젝트 환경에서 `python scripts/refresh_bias_free.py --data <공개데이터_복사본> --run <연구_run> --half <tau_0.50_run>`을 실행한다.
