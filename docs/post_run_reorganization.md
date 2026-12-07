# 계산 종료 후 코드 정리 — 승인된 후속 작업

2026-11-23 사용자 지시. 상태: 2026-11-24 사용자 추가 지시로 계산을 보류하고 정리·검증 완료. docs/reorganization.md 참조. 추가 승인 없이 정리 및 테스트 후 GitHub 반영 가능. 새 파라미터 탐색/모델 학습은 정리 전에 시작하지 않는다.

## 실행 중 보호
- 현재 affine final worker, affine_extra_20261123, full_kqv_tau03_v1 및 관련 supervisor가 사용하는 파일은 이동/삭제/수정하지 않는다.
- 모든 worker, 관련 후처리 및 자동 재시작 가능 supervisor의 실제 종료와 상태/로그를 확인한 뒤 시작한다. 오래된 status나 단순 time_limit만으로 전체 종료를 가정하지 않는다.
- 대기/보류 체크포인트가 남으면 종료 이유와 재개 가능성을 기록한다. 정리를 위해 실행 중 계산을 강제로 종료하지 않는다.
- 추가 affine 연장은 기존 2026-11-23 20:00 KST 시한 유지. 이번 '몇 시간 더'는 별도의 무기한 연장으로 해석하지 않는다.

## 보존과 정리 범위
- 기존 연구 결과, 데이터, 체크포인트, 수렴 판정/strict 판정, seed/hash, 실행환경, Git 이력 보존.
- 원본 PDF/ZIP, 논문/수업 자료, 원본 snapshot와 라이선스 보존. 중복 원본 정리는 출처·해시·라이선스 유지가 입증되는 범위만.
- softmax 전용 및 더 이상 참조하지 않는 임시/실험 코드는 현재 로컬 checkout와 GitHub 최신 트리에서 제거한다. Git 이력 강제 재작성이나 force-push는 하지 않는다.
- 삭제 전 tracked/untracked inventory, 참조 관계, 유지/통합/삭제 목록을 작성. 재현에 필요한 untracked 코드도 별도 복구 가능한 snapshot으로 확보한다. 대용량 원자료/체크포인트는 삭제 대상이 아니다.
- 프로젝트 최상위 경로 변경은 기존 absolute checkpoint 경로를 깨뜨릴 수 있으므로 별도 호환성 검증 전 하지 않는다.

## 목표 구조 (의존성 확인 후 확정)
- src/licl/analysis/theory/: xi/ridge normalization, asymptotic E0/E1/EQ, 두 peak 후보 탐색에 재사용할 함수.
- src/licl/training/data/: 공통 pool/dataset/evaluation contexts, 충분통계, seed와 hash.
- src/licl/model/: affine full KQV, bias/readout 없는 theory-full KQV, direct RLA.
- src/licl/training/optimization/: conditional ridge/SVD fallback, variable projection, Hessian/trust-region/L-BFGS, 수렴 및 교란 인증.
- src/licl/analysis/evaluation/: pool 내부 decomposition, R 보정, pool bootstrap/paired contrasts, plotting.
- src/licl/runtime/: checkpoint, 재개, active-time budget, 단일 작성자 lock, 어려운 모델 후순위 처리.
- scripts/: theory parameter exploration, train/sweep, report 등 명시적 CLI. import가 학습/파일쓰기/CPU 설정을 실행하지 않게 한다.
- configs/: 모델/데이터/수렴/실행 설정. experiments/: 재현 가능한 과거 실행 설정·설명만 남기고 핵심 코드 중복 제거.
- notebooks/: 세 모델과 flowchart/결과 해석용 최소 notebook. tests/: 수학·수치 동등성과 재개 smoke test.
- docs/: 현재 실행 안내, 모델/목적함수 convention, 이전→새 파일 mapping. runs/data/results는 기존 산출물 경로 호환 우선.

## 실제 의존성 주의
현재 full_kqv_final_v1/common.py -> stationary_full_sweep_v4/scripts/support.py -> ridge_statistics_stationarity_v3의 variable_projection/projected_newton 및 기타 architecture/main_support 경로를 사용한다. theory_full_kqv_control/sweep.py는 pilot/trust/hybrid_certificate에 의존한다. 과거 버전처럼 보이는 폴더도 아직 핵심 의존성이므로 선삭제 금지. 전체 정적·동적 참조를 조사하고 필요한 코드부터 추출한다.

## 검증 및 게시
1. 변경 전 baseline commit/tag와 검증용 작은 고정 fixture/기존 checkpoint 선정. 기존 출력/gradient/objective/Gamma 해/E0,E1,EQ/이론 곡선 기록.
2. 모듈별 이동·명명 통일, imports/config/CLI/notebook 및 checkpoint 경로 참조 수정. 필요하면 이전 경로 shim/path resolver로 기존 결과 재사용 보장.
3. 동일 입력/파라미터에서 forward, gradient, objective/penalty, direct ridge, theory curve, 분해 항등식, bootstrap 재현성 비교. 기존 기준·정규화 조용히 변경 금지.
4. 작은 학습·checkpoint 저장/재개 smoke test, 이미 완료된 job skip, lock 및 중단시간 제외 검증. 전체 sweep이나 새 파라미터 탐색 실행 금지.
5. 불필요 코드 삭제 후 clean import/CLI와 기존 결과 그림 재생성 재검증. 기존 source paths, parameter archive와 평가 hash 보존 확인.
6. README/flowchart와 파일 mapping 갱신, docs/ai_usage 기록, 단계별 local commit. 원격 변경/충돌 확인 후 승인된 정리 변경만 일반 push. 충돌시 기존 작업을 덮어쓰지 말고 원인 보고.
7. 정리 및 실제 테스트 결과를 사용자에게 보고. 그 뒤 새로운 파라미터 연구를 논의/진행하며 이전 계산 완료만으로 새 sweep을 자동 실행하지 않는다.

## 다음 실험의 샘플 정책
새 ell 등 파라미터 조건은 우선 B=4,R=4. 같은 pool 내 dataset ensemble과 공통 eval contexts 유지, 기존 표본 재사용하며 점진 추가한다. 단순 marginal errorbar overlap 대신 paired tau contrast 및 경쟁 tau의 peak 위치 안정성, pool 불확실성으로 증분 필요성을 판단한다. 더 큰 B/R 또는 peak를 유리하게 만드는 subset 선택을 자동 고정하지 않는다.
