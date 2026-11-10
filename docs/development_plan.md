# 개발 계획

2026-11-03. 6주 가안이며 GPU 가용성과 benchmark 후 조정한다. 현재 완료는 문서·원본 정적 점검뿐이다. 수치/학습 테스트는 실행하지 않았다.

| 단계 | 작업 | 완료 기준 |
|---|---|---|
| 0 · 현재 | 구조, 출처, 수업 기준, Git 준비 | 원본 hash 보존, root/ignore 확인 |
| 1 · 1주 | 원본 snapshot, CPU/GPU 환경, Fig.5B adapter | 실제 환경 lock, import/forward/gradient와 최소 smoke test |
| 2 · 1–2주 | k=15, explicit seeds, train/eval 분리 | pool 고정·context 독립·query masking·MSE 테스트 |
| 3 · 2주 | GPU benchmark와 학습 budget | compile/step 시간·VRAM·parameter 수·수렴 기준 |
| 4 · 3–4주 | tau sweep와 선형 이론 비교 | train/ICL/IDG curve, 반복 변동, 미수렴 표시, 재생성 명령 |
| 5 · 5주 | 긴 context, 선택 tau의 E0/E1 | 자원 허용 시; 공통 test ensemble 분해 검증 |
| 6 · 6주 | 검증·보고·재현 패키지 | notebook, src, 1–2쪽 연구노트, 환경·명령·실패·AI 기록 |

## 모듈 계획 (미구현)

- data.py: task pool 주입, fixed dataset, ICL/IDG/validation generators.
- model.py: 검증된 upstream adapter와 원본 동등성.
- training.py: gradient update budget, 명시적 optimizer/seed/종료 기준.
- evaluation.py: full train MSE, test MSE/MC SE/residual 요약.
- theory.py: MP transform, 안정적인 xi root와 linear asymptotic errors.
- provenance.py: config·환경·seed·hash·Git revision 저장.
- decomposition.py: 후속 E0/E1.
- scripts: 환경 점검 / smoke / benchmark / sweep / figure regeneration CLI.
- notebooks: 작은 탐색·설명. 전체 sweep 자동 실행 금지.

## 검증 계획

1. 데이터: 같은 seed 재현, 독립 contexts, IDG 동일 pool, ICL 신규 task, query label=0, shape, 분산 1/d와 noise variance.
2. 모델: 같은 parameter/input의 upstream/adapter 출력 비교, 작은 deterministic finite-difference gradient check, causal leakage와 attention row normalization. 구조적으로 보장되지 않는 회전 대칭 등은 stress test로만 해석한다.
3. 평가: 손계산 MSE 비교, half-MSE 혼동 방지, batch 크기/마지막 batch에 독립적인 집계. Zero predictor의 population MSE=1+sigma², oracle task predictor의 MSE=sigma²를 MC 오차 내 확인.
4. 선형 이론: SI·원고 식/표기 대조, lambda>0의 올바른 root와 방정식 residual, MP 수치 적분/작은 행렬 직접 solve, tau→∞ 극한. lambda=0의 자명한 xi=0 root를 무조건 선택하지 않는다.
5. 통계: test MC SE와 독립 학습/pool SD/CI 구분. Context를 독립 학습 반복처럼 취급하지 않는다.
6. 최적화: peak 부근 budget 증가 후 train/test curve 안정성 검증. 미수렴 peak를 interpolation transition으로 단정하지 않는다.

## GPU benchmark (후속 실행)

GPU/VRAM/driver/OS/Python/JAX/jaxlib/Flax/Optax/device/dtype 기록. d=30, alpha=1, tau=1부터 compile/warm-up과 steady execution 분리; 비동기 JAX는 동기화해 시간 측정. 이후 alpha 증가 비용 확인. train_iters가 아닌 optimizer update 수와 contexts processed로 budget을 비교한다.

Query-only/chunking은 작은 입력에서 원본 forward/gradient 동등성을 먼저 검증한 별도 최적화다. 초기 재현에 임의로 섞지 않는다.

## 기반 구현 진행 업데이트

- 완료: 모델 원본 선택 추출·hash 검증; 새 Desktop 상대경로 workspace; config/data/evaluation/in-context baseline/provenance 구현; 명시적 update-budget training loop 및 dry-run runner 작성.
- 실행 검증: NumPy 기반 데이터·평가·기록 테스트. 학습 없음.
- 대기: JAX 환경/lock, 원본 모델 forward/gradient 및 training loop 실행 검증, GPU benchmark, 수렴 검증, tau sweep, linear asymptotic implementation, E0/E1.
- 이 변경은 위 계획 전체의 완료를 뜻하지 않는다. 상세 실행 결과는 implementation_status.md에 기록한다.
