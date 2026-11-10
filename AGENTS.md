# Project rules

- 작업 범위는 이 softmax-icl-project 내부다. 부모 수업 자료와 기존 PDF/ZIP/research_context.md를 보존한다.
- 먼저 README, research_context, docs/development_plan을 읽는다. 연구 요약의 미검증 주장은 원본 코드/논문과 대조한다.
- 현재는 기반 코드 개발 단계다. 데이터·평가 unit test와 dry-run은 허용한다. 사용자 요청 전 학습 실행, GPU job, 의존성 설치, GitHub push를 하지 않는다.
- Git root는 이 폴더뿐이다. 부모에서 git init 또는 전역 Git 설정 변경을 하지 않는다.
- 원본 snapshot은 수정하지 않는다. 수정은 별도 adapter/복사본에 하고 출처·라이선스·변경 이유를 기록한다.
- Fig.5B의 실제 모델은 transformerold.py다. 원본 JAX/Flax/Optax를 우선하고 구조를 조용히 바꾸지 않는다.
- d=30, k=15, tau=n/d²가 일차 범위다. AdamW decay를 선형 ridge lambda와 동일시하지 않는다.
- Offline dataset 고정, 독립 validation/test, same-pool fresh IDG와 fresh-task ICL을 구분한다. 최종 test로 tuning하지 않는다.
- pool/dataset/init/minibatch/validation/evaluation seed를 분리하고 config·실제 n/ell/k·버전·commit·hash·종료 이유를 남긴다.
- 계산 핵심은 src, 명시적 CLI는 scripts, 설명은 notebooks. Import만으로 학습하지 않는다.
- Unit test, limiting case, 수학적 invariant, 독립 baseline을 적용한다. 미실행 검증을 통과로 표시하지 않는다.
- E0는 평균 predictor의 MSE이며 E1=EQ-Eannealed가 아니다. Nonlinear Landau theory는 현재 범위 밖이다.
- docs/ai_usage.md에 생성/수정 범위와 실제 독립 검증 여부를 기록한다.

- 프로젝트 위치는 Desktop 아래이며 OneDrive 사본을 수정하지 않는다. 내부 파일은 상대경로로 접근한다. 모델 원본은 src/softmax_icl/_vendor/lu2025, 참조 코드는 vendor/lu2025에 있으며 manifest hash를 보존한다.
