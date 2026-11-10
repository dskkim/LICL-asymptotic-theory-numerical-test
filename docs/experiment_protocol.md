# 실험 프로토콜 (실행 전 제안)

## 조건

d=30, k=15, kappa=0.5. n=round(tau_requested*d²), ell=round(alpha_requested*d). 실제 tau=n/d², alpha=ell/d, gamma=(1+sigma²)/alpha를 기록한다.

초기 제안: alpha=1, ell=30, sigma=0.1, rho=0.01, gamma=1.01. 이는 원본 계열 파일럿이며 작은 gamma crossover 조건이 아니다. 원본 경로 점검용 무한 task 실험과 주 실험 k=15를 구분한다. d=30 finite-pool 실험을 논문 그림의 정확한 재현이라고 부르지 않는다.

Tau 가안: 0.1, 0.2, 0.35, 0.45, 0.5, 0.55, 0.7, 0.85, 1, 1.2, 1.5, 2, 3, 4, 6. Peak 주변 추가점은 추가 선택 이유를 기록한다. 반복 수/학습 budget은 benchmark 후 결정한다.

원본 계열 optimizer=AdamW, lr=1e-4. decay/betas/epsilon 등은 실제 설치 버전에서 확인해 명시한다. 본문 Adam과 코드 AdamW 차이를 기록한다. 선형 이론 lambda는 별도로 표기하며 weight decay와 동일시하지 않는다.

## 분포와 평가

- Training: pool의 task를 uniform sampling해 만든 n개 fixed contexts 전체의 MSE.
- Validation: 별도 fresh contexts. 필요 시 fresh-task validation도 분리한다. Budget/종료 기준 결정용이며 최종 test seed와 다르다.
- IDG test: 동일 pool에서 새 x/noise/query. Training context 재사용 금지.
- ICL test: 새로운 Gaussian task와 새로운 contexts.
- 최종 test는 learning rate/stopping/architecture tuning에 쓰지 않는다.
- 평가 크기·batch size는 n과 독립 지정. MSE/MC SE와 학습 반복 간 SD/CI를 구별한다.
- 한 pool의 결과는 conditional result다. 독립 pool 반복으로 pool 변동을 보고한다. Tau 간 pool 공유는 paired design으로 기록한다.

## Seed와 저장

pool_seed, dataset_seed, init_seed, minibatch_seed, validation_seed, evaluation_seed를 분리한다. RNG 종류/버전, pool/data hash와 tau 간 dataset 독립/중첩 설계를 기록한다.

Run별 run_id, 전체 config, upstream ZIP hash/revision, 로컬 commit/dirty 상태, 환경 lock, hardware/dtype, n/ell/k 및 실효 비율, parameter 수, optimizer 전체 인수, update 수, contexts processed, runtime/VRAM, 종료 이유, train curve, 평가 크기/MSE/MC SE를 기록한다. OOM/NaN/미수렴도 보존한다.

Raw data는 data, logs/checkpoints/predictions는 runs, 검토된 작은 그림·표는 results에 둔다. Figure command와 입력 hash를 기록한다. 현재 코드/결과가 없으므로 실행 가능한 재생성 명령은 후속 구현 시 추가한다.

## 비교 해석

Linear asymptotic은 reduced-linear 모델의 reference다. Alpha/kappa/sigma를 맞추고 finite d, architecture, optimizer 차이를 명시한다. Gaussian task와 원고 sphere task의 유한 d 차이도 기록한다. Finite reduced-linear numerical baseline을 추가하면 finite-size와 nonlinearity를 구별하기 좋다.

Softmax interpolation threshold는 full train MSE와 수렴 검증으로 측정한다. Tau=1/kappa로 사전 고정하지 않는다. d=30만으로 d² scaling을 검증하지 않는다.

## 후속 E0/E1

고정 pool/initialization/학습 설정 아래 독립 datasets R개를 학습하고 공통 M개 test contexts/labels로 평가한다. Minibatch randomness도 통제한다.

fbar_j = mean_r f_rj
EQ = mean_rj (y_j-f_rj)^2
E0 = mean_j (y_j-fbar_j)^2
E1 = mean_rj (f_rj-fbar_j)^2

분모 R의 finite-ensemble variance를 사용하면 EQ=E0+E1이 정확하다. R-1 보정은 population 추정의 별도 문제다. E0는 annealed-scheme error가 아니다. 초기화 ensemble은 별도로 조사하고 Landau susceptibility와 동일시하지 않는다.
