# LICL asymptotic theory: numerical tests

Current scope: reduced Gamma-ridge, stationary full linear KQV, and one-block softmax attention. Completed studies and active runs are separated below; original early development notes are historical.

## Data / Model / Objective / Scientific question

- **Data:** synthetic regression, w ~ N(0,I_d), x ~ N(0,I_d/d), y=w·x+sigma*epsilon. d=30, k=15, kappa=0.5. 각 context에서 같은 task를 사용한다. 고정 task pool에서 n개 contexts를 생성해 반복 학습한다.
- **Model:** Lu et al. Fig. 5B의 JAX/Flax/Optax one-block softmax (`model_type=2`). Projection, causal attention, residual, LayerNorm, readout을 보존한다. 먼저 PyTorch로 재작성하지 않는다.
- **Objective:** 마지막 query label의 MSE. Query 입력 label=0. Training MSE와 정규화 항은 따로 기록한다.
- **Scientific question:** tau=n/d²에 따른 train / ICL / IDG error와 peak가 같은 데이터 조건의 reduced-linear asymptotic prediction과 어떻게 다른가?

첫 목표는 세 error curve와 선형 이론 비교다. E0/E1은 후속 단계다. 단일 d=30 결과로 d² scaling 법칙이나 critical exponent를 검증했다고 주장하지 않는다.

## 문서

- [사용자 연구 논의](research_context.md): 원문 보존.
- [개발 계획](docs/development_plan.md): 단계와 완료 기준.
- [실험 프로토콜](docs/experiment_protocol.md): 분포·seed·평가·기록.
- [수업 기준 대응표](docs/course_requirements.md).
- [원본 점검](docs/upstream_audit.md), [출처 manifest](docs/source_manifest.json).
- [AI 사용 기록](docs/ai_usage.md), [연구노트 양식](docs/research_note_template.md).

## 구조

```text
softmax-icl-project/          # 이 폴더만 Git root
  research_context.md        # 기존 원문
  *.pdf, *.zip               # 기존 참고자료, Git 제외
  README.md / AGENTS.md / .gitignore / .gitattributes
  docs/                      # 계획·출처·검증·AI 기록
  configs/                   # 실행 전 검토할 명세
  src/softmax_icl/            # data/config/model/training/evaluation/baselines/provenance
  scripts/                   # integrity check, dry-run, 명시적 학습 진입점
  tests/                     # NumPy 기반 unittest (모델 검증은 별도)
  notebooks/                 # 탐색·설명; 계산 핵심은 src
  environments/              # CPU/GPU 환경 고정 계획
  vendor/lu2025/             # 선택한 원본 참조 코드 (Git 추적 가능)
  external/                  # 추가 원본 보관용 (Git 제외)
  data/                      # 생성 데이터 (Git 제외)
  runs/                      # 로그/checkpoint/raw predictions (Git 제외)
  results/figures/            # 검토된 작은 그림 (추적 가능)
  results/tables/             # 검토된 요약 CSV/JSON (추적 가능)
```

`configs/pilot.json`은 현재 runner용 소규모 설정이다. 10 optimizer updates는 향후 작동 확인용일 뿐 수렴/과학적 결과용 budget이 아니다. `configs/pilot_plan.json`은 이전 sweep 제안서로 보존하며 runner에 전달하지 않는다. AdamW 인수는 명시적 시작 가안으로 고정했으며 설치 버전의 원본 기본값 동등성은 추후 검증한다.

## 새 경로와 안전한 실행

현재 위치: `C:/Users/kimds/Desktop/물리학 연구를 위한 기계학습/softmax-icl-project`.
프로젝트 내부 설정·원본 위치는 상대경로를 사용한다. `softmax-icl-project.code-workspace`를 열면 이 폴더만 workspace로 사용한다. `.venv/Scripts/python.exe`는 향후 로컬 환경을 만들 위치이며 현재 존재/설치 완료를 뜻하지 않는다. Linux에서는 생성한 `.venv/bin/python`을 선택한다. 이전 OneDrive 사본은 변경하지 않았다.

프로젝트 루트에서 아래 명령은 학습하지 않는다. NumPy가 있는 Python이 필요하다.

```powershell
python scripts/check_project.py
python -m unittest discover -s tests -v
python scripts/run_experiment.py --config configs/pilot.json
```

환경 설치는 아직 수행하지 않았다. CPU 모델 환경이 필요해지는 다음 단계에서 `python -m pip install -e ".[model]"`을 검토한다. 위 명령의 버전은 아직 lock되지 않았으며 GPU 설치는 별도 환경 계획을 따른다.

JAX/Flax 준비 후 `python scripts/check_model.py`로 optimizer update 없이 adapter 출력·gradient를 검증할 수 있다. 아직 실행하지 않았다.

후속 승인된 학습의 명령 예시(이번 작업에서는 미실행):

```powershell
python scripts/run_experiment.py --config configs/pilot.json --execute --output runs/pilot-001
```

Runner는 기존 run 폴더를 덮어쓰지 않는다. 결과에 full train/ICL/IDG MSE, 조건부 test MC SE, residual, 학습/validation curve, params/optimizer state, pool/데이터/코드 hash와 설정을 저장한다. 현재 loop는 fixed update budget이며 자동 수렴 판정·재시작·GPU 메모리 benchmark는 후속 구현 대상이다.

`baselines.context_ridge`는 context 안에서 푸는 독립 회귀 baseline이다. 원고의 pretraining linear asymptotic prediction과는 다르며, 점근 이론 curve와 E0/E1은 아직 미구현이다.

상세: [구현 상태와 검증 기록](docs/implementation_status.md).

## Git와 출처

이 폴더에서만 main branch로 Git 초기화. 이번에는 commit, remote, push, 전역 Git 설정 변경을 하지 않는다. 후속 작업은 `git status --short`, `git diff`로 확인하고 파일을 명시적으로 add한 뒤 의미 있는 단위로 commit한다. PDF/ZIP/대용량 산출물은 제외하며 문서와 작은 결과는 추적 가능하다.

Lu et al., PNAS 122 (2025), e2502599122: https://doi.org/10.1073/pnas.2502599122
공식 코드: https://github.com/Pehlevan-Group/incontext-asymptotics-experiments
이번 점검은 로컬 ZIP 기준이다. Root MIT LICENSE와 개별 파일의 Apache-2.0 notice를 보존한다. 프로젝트 자체 배포 라이선스는 아직 선택하지 않았다.

## CPU smoke notebook (2026-11-05)

[실행 결과가 포함된 노트북](notebooks/01_cpu_smoke.ipynb). VS Code에서 프로젝트 .venv를 커널로 선택하고 Run All. Python 3.12.14의 설치 버전은 [CPU 환경 기록](environments/windows-cpu-smoke.lock.txt)에 있다. d=6, k=3, n=36의 단일 실행이며 위 환경 구축 전 기록을 갱신한다.

## CPU τ sweep (2026-11-05)
진입점은 scripts/sweep_cpu24.py. 프로젝트 루트에서 .venv/Scripts/python.exe scripts/sweep_cpu24.py 로 실행/재개하고, --plot-only 로 저장된 공통 test 예측에서 그림만 재생성한다. 중복 실행은 worker.lock으로 막는다. 중단 시 완결된 per-model checkpoint부터 재개한다.
d=30, k=15, ell=120, sigma=0.1, batch=16, lr=0.001. 12개 tau, 2 pools, 8 datasets/pool; pool별 공통 ICL/IDG 각 512개. 초기화/미니배치 seed 고정, dataset만 재추출. 16k와 32k 모두 고정 예산 결과이며 test로 선택하지 않는다. 1k preview는 4점, 1 pool, 2 datasets로 만든 별도 중간 그림이다. E1은 분모 R의 finite ensemble variance; CSV에 분모 R-1 값도 있다. 두 pool의 분해를 먼저 하고 평균한다.
runs/cpu_tau24_v1/status.json의 state=complete와 completed=192를 확인한 뒤 ensemble 그림을 최종 결과로 사용한다. 실행 중에는 완결된 tau만 포함한다. 대표점 train/validation 예산 비교는 pilot_budget.json, 표/그림은 results/tables와 results/figures에 기록한다. 컴퓨터가 절전하면 wall-clock 완료 시간이 늦어진다.


## Longer-context sweep
scripts/sweep_long48.py uses ell=4500, alpha=150, gamma=0.0067333 with the same d=30, k=15, noise and optimizer settings, 12 tau points and 2x8 ensembles. Checkpoints/results are separate under runs/cpu_long4500_v1 and results/*/cpu_long4500*. Query-only forward preserves both LayerNorms/residuals and attention to the query itself; output/parameter gradients were compared against the original at multiple lengths/parameter variants including a trained 32k checkpoint. Fixed datasets are generated in chunks of 32 to bound RAM, with a documented deterministic SeedSequence schedule. Gaussian distribution is unchanged but RNG draws differ from the short-context implementation.
All 16k jobs precede the remaining 32k jobs after representative pilots. No new job starts after the recorded 47h deadline; check status.json for complete vs time_limit and failure.json for exceptions. Restart the same command to resume under the same source/environment and deadline. Tables/figures use only complete per-tau ensembles.

## Stationary full linear attention (2026-11-12)

- [Completed v3 results](experiments/ridge_statistics_stationarity_v3/RESULTS_KO.md): ridge statistics and stationary architecture controls.
- [v4 long sweep](experiments/stationary_full_sweep_v4/README.md): fixed factor-L2, pilot-gated tau sweep, convergence acceptance and pool-bootstrap inference.
- Large training data and checkpoints stay locally under `runs/`; GitHub contains code and reviewed lightweight results, not a complete training-state backup.
