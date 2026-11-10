# 원본 ZIP 정적 점검

2026-11-03. ZIP을 실행/수정/추출하지 않고 읽었다. 최신 remote와의 일치는 확인하지 않았다.

- 공식 repository: https://github.com/Pehlevan-Group/incontext-asymptotics-experiments
- ZIP SHA-256: a81250bd8e0d0483e14eab529031890912034e90e8a2e30f68e034ee90f02699
- ZIP comment revision: 9f9b5626befd5ff58239f4a074657c6d9589fb85 (remote 검증 전).
- Root LICENSE: MIT, Copyright (c) 2026 Mary Letey.
- transformerold.py에는 Flax Authors 2023 Apache-2.0 notice도 있다. 소스 복사 시 모두 보존.

## 실행 경로

run_from_scratch/Figure5/run_transformers.py → transformer_codebase/model/transformerold.py, trainminiold.py, task/regression.py.

model_type=2: pos_emb=False, n_hidden=d, n_layers=1, n_mlp_layers=0, pure_linear_self_att=False. Sigma=0.1, ell=int(alpha*d), n=int(tau*d*d).

실제 forward: input Dense projection → causal single-head Q/K/V (Q/K/V bias 없음) → softmax(QK^T/sqrt(hidden))V → residual → LayerNorm. MLP loop가 0회여도 `x=x+pre_mlp_x`와 두 번째 LayerNorm이 실행된다. 마지막 Dense readout의 마지막 token scalar 반환. Bare attention으로 바꾸지 않는다.

## 후속 수정/검증

| 정적 관찰 | 조치 |
|---|---|
| FiniteSampler: seed를 받아도 default_rng(None), task는 random.randrange | explicit RNG와 외부 pool 주입 adapter; 원본 보존 |
| Fig.5 trainobject는 무한 task 생성기; IDG가 trainobject 재사용 | k=15 same-pool fresh-context IDG 구현 |
| 초기화 sample 다음 mybatch가 고정 training dataset | 실제 학습 dataset seed/hash 별도 |
| outer iteration당 1+n//batch_size random minibatch update | 실제 optimizer update 수 기록; epoch와 구분 |
| full train metric 매 outer iteration; test=1000 batches, batch size=n | 평가 크기를 n과 분리하고 MC SE/비용 측정 |
| CSV FIELDNAMES의 K가 결과 row에 없음 | 결과 schema 검사 |
| fcntl import | native Windows adapter 또는 Linux/WSL 환경 |
| 본문 Adam vs 코드 optax.adamw, defaults 미기재 | 버전 및 optimizer 전체 인수 명시 |
| CPU/CUDA12/CUDA13 requirements와 environment.yml unpinned | 검증 후 환경 lock 생성 |

실제 parameter count/forward/gradient/training 검증은 아직 수행하지 않았다.

## 기반 코드 추출 후 상태

선택한 원본 8개를 byte-for-byte 추출했다. Source/destination/hash는 upstream_manifest.json을 따른다. 모델은 package 내부 `_vendor/lu2025`에서 lazy import하고, 실행/학습/데이터 생성 reference 파일은 `vendor/lu2025`에 보존한다. 전체 ZIP을 풀지 않았고 원본은 변경하지 않았다. Runtime data/evaluation/training은 별도 구현이다. `FiniteSampler` 원본을 고치는 대신 explicit RNG와 pool 주입 생성기를 사용한다.

추가 license 사본은 참조 코드 폴더에도 보관한다. 이 선택 파일들은 Git 추적 가능하며 원본 ZIP은 계속 제외된다. JAX/Flax/Optax 미설치로 runtime 동등성 검증은 대기 중이다.
