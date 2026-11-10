# 수업 기준 대응표

2026-11-03 로컬 자료 확인. 경로는 프로젝트 부모 기준. 수업 공통 기준이며 별도 기말 프로젝트 rubric으로 간주하지 않는다.

| 출처 | 기준 | 프로젝트 적용 |
|---|---|---|
| 수업계획서.pdf pp.2,4 | baseline→notebook→연구 코드→검증→재현; notebook/src/1–2쪽 노트/환경·절차; AI 공개·독립 검증 | 폴더 구조, 연구노트, 환경 및 AI log |
| week1/week01_theory.pdf pp.12–13 Sec.IX | 생성조건·버전·seed·split·모델/loss/optimizer·residual/실패·figure 명령 | protocol/run provenance |
| 같은 자료 p.13 Eq.(17) | unit test + limiting case + physical invariant + independent baseline | development_plan 검증 항목 |
| week1/week01_practice.pdf pp.11–13 | reproducibility capsule, main/함수 분리, Restart–Run All, AI 검증 | src/CLI와 notebook 분리 |
| week1/week01_lab_guided_executed.ipynb cells 1,18 (0-based), week01_lab_vscode.py | split/baseline/residual·seed·버전 기록 | ICL/IDG/validation과 환경 기록 |
| ML_Physics_Week12_Release_Project/notebooks/week12_lab_guided.ipynb cells 4,14,16,18 | causal leakage, 대칭의 보장 여부, attention map 과해석 금지, config/seed/checkpoint/hash/code version | causal test, 원본 구조 보존, provenance |
| ML_Physics_Week06_Project/README.md | shape/initialization/regularization, CPU/GPU 비용, baseline | shape/gradient tests와 benchmark |

## 확인 범위의 한계

수업계획서는 기말을 이론·실기 시험으로 명시한다. 이번 확인 자료에서 이 프로젝트의 별도 배점표·최종 제출 일정·추가 지침은 찾지 못했다. 위 기준을 공식 프로젝트 최종 rubric이라고 쓰지 않는다.

수업 주력 framework는 PyTorch이지만 사용자가 요청한 원본 재현에 따라 JAX/Flax/Optax를 우선한다. Framework 선택 이유와 검증을 보고서에 명시한다. 원본 수업 자료를 수정하지 않는다.
