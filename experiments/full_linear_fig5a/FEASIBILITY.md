# Full-linear 실행 가능성 평가 — 2026-11-11

이번 범위는 코드·검증·짧은 pilot까지이며 main sweep은 시작하지 않았다.
원본 Fig.5A의 affine Q/K/V와 readout, 총2911개 parameter를 학습한다.
softmax, embedding, residual, LayerNorm 없는 원본 pure-linear 경로다.
Gamma/P에 직접 회귀하지 않는다. 실제 tokens의 Gram과 scalar readout까지
결합법칙을 적용하며 원본 출력·전체 gradient·작은25-update 학습을 비교했다.
실제 ell3270 gradient 상대 L2 오차2.26e-7, 해당 출력 차이0.

## 실측과 제한
Ryzen AI5 430, RAM32GB, JAX CPU만 사용 가능. Radeon840M이 있으나 현재
GPU backend는 없다. GPU 속도/VRAM을 측정했다고 주장하지 않는다.
검증된 scalar 구현은 CPU2개, normal priority에서 측정했다.
순수 update 약3022–19904/s, 중앙8152/s. 실제 pilot은 데이터·compile·평가·
checkpoint를 포함해848000updates/521.758s = 약1625updates/s.
계획에는0.74924ms/update를 사용(순수 최저속도, pilot90percentile,
전체경과/updates 중 최대), 추가30%와2시간을 더했다. 기존 softmax와 동시
실행한 실측이지만 장기간 부하/절전/수렴 변화까지 보장하는 값은 아니다.

## 시간 추정 (regularization 조건1개)
| 규모 | 모델 수 | 모델당 updates | 계획 시간 |
|---|---:|---:|---:|
|9 tau ×2 pools ×4 datasets|72|128k|4.5h|
|같은9점, 원본에 가까운 학습량|72|1.1M|23.4h|
|9점 기본 +7개 핵심점 B4,R8 확장|240|최대1.1M|73.4h|
|9점 모두 B4,R8|288|1.1M|87.7h|

T는 tau수×pool수×dataset수×regularization조건수×updates×초/update에 비례한다.
같은 전체 sweep을5개 lambda에 반복하면 주요 학습 비용도 약5배가 되므로
하지 않는다. 1.1M은 원본100k outer iterations가 약11updates씩 하는 것에
대응할 뿐 수렴 보장값이 아니다.

## 권장96시간 계획 — 승인 후 실행
1. 최대4h: tau0.5,0.7,1.0에서 수렴 및 작은 L2 범위 추가 calibration.
   이미 완료된8k L2후보(0,1e-7,1e-6,1e-5,1e-4)는 차이가 거의 없어 선정
   근거가 부족하다. training 안정성과 독립 initialization 확인으로 선택하고
   본 sweep 전 고정한다. 원본AdamW(lr1e-4,decay1e-4,L2=0) baseline 보존.
2. 기본9점: .35,.45,.50,.55,.70,.85,.95,1.00,1.05; B2,R4.
   8k/32k/128k/256k/512k/1.1M 중 사전 고정 checkpoint에서 예측을 저장한다.
   먼저128k 전체를 확보하고 수렴 판단에 따라 같은 예산으로 단계적으로 연장.
3. 7점 .45,.50,.55,.70,.95,1.00,1.05를 B4,R8로 확대한다.
   위2–3 합계240모델, 최대예산 예상73.4h. 우선순위는 .5,.7,1.
   여유가 남을 때만 .48,.52,.98,1.02 또는31/30과 .2,1.1 범위 확장.
4. 최소6h를 오차 검증·그림·발표 정리에 확보하고 나머지는 재시작/부하 여유.
   총96h를 목표로 하고120h를 절대 초과하지 않는다. 실제 training 종료는
   승인 시각과11월15일18:00 KST 결과 마감 중 이른 한계를 적용하며, 분석용
   시간을 앞당겨 확보한다. 승인 지연시 가능한 시간에 맞춰 반복 수를 축소한다.

모든 지점에 같은 full budget을 쓸 수 없으면 같은 checkpoint의 부분집합으로
곡선을 비교한다. 서로 다른학습량을 이어붙여 peak라고 주장하지 않는다.
유한E1은 R에 따라 편향이 달라지므로 전역 B2,R4 공통 subset과 핵심7점 B4,R8
곡선을 구분한다. R/(R-1) 추정과 E0 보정은 별도 표시한다. pool을 섞지 않고
각 pool 내부 E1 계산 후 평균한다. 공통 평가contexts, pool/dataset/init seed
분리, initialization 고정. 별도 init 검증을 dataset fluctuation에 섞지 않는다.
Pool별 곡선·pool 변동 및 dataset resampling 불확실성을 보고하며 B가작은
pilot으로 신뢰구간/peak 검증이 끝났다고 주장하지 않는다.

## 과학적 판단
독립 이론검증: IDG E1 maxima tau0.504239/0.993642, valley0.681902;
기존닫힌식과 MP수치적분/Brent 결과 최대차1.68e-12.
128k baseline의 IDG E1은 tau.5/.7/1에서 .454/.365/.230(B1,R2).
세점만으로 peak를 검증할 수 없고, tau1은 여전히 학습량 의존성이 크다.
따라서 현재 관측은 두 peak를 입증하지도 반증하지도 않는다.
L2_NN, AdamW decay, theory lambda3e-5, finite training time은 동일하지 않다.
이번 결과는 calibration이며 최종 test를 생성하거나 튜닝하지 않았다.

## 복구 및 재현
v1은900s 제한에서8개 완료. v2는checkpoint os.replace의 WinError5를 겪어
최대2초 재시도를 추가하고 optimizer와step을 복원했다. 모델/data 변경없음.
16개완료를 확인했으므로 재학습하지 않았다. 초기환경·수정전runner·복구audit은
runs/full_linear_fig5a_benchmark_v2에 보존된다. 새main용 process lock,
절대마감, 재시작·공통context 식별검사는 승인 후 runner 작성시 필수다.
원본자료와 실행중softmax 소스28개 hash가 보존된 것을 확인했다.
