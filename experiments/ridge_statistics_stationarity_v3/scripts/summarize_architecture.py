"""Compact complete-coverage architecture summary; no B2 SEM claims."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3';EXP=ROOT/'experiments/ridge_statistics_stationarity_v3'
def read(n):return list(csv.DictReader((TAB/n).open(encoding='utf-8')))
def main():
 audit=json.loads((TAB/'C_audit.json').read_text());assert audit['complete']
 rows=read('C_per_pool.csv');refs=read('C_RLA_reference.csv');old=[r for r in read('C_historical_factor_L2.csv') if r['step']=='1100000'];out=[]
 for name,data in [('reduced linear attention (lambda=3e-5)',refs)]+[(v,[r for r in rows if r['variant']==v]) for v in ['both','no_bias','value_x_zero','full']]+[('old full L2, 1.1M (not stationary)',old)]:
  z={'model':name}
  for sp in ['idg','icl']:
   pp=sorted([r for r in data if r['split']==sp],key=lambda r:int(r['pool']));assert len(pp)==2 and all(int(r['R'])==4 for r in pp)
   for k in ['E1_unbiased','train_mse']:
    vv=[float(r[k]) for r in pp];z[f'{sp}_{k}_mean']=float(np.mean(vv));z[f'{sp}_{k}_pool0']=vv[0];z[f'{sp}_{k}_pool1']=vv[1]
  out.append(z)
 with (TAB/'C_summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
 for r in out:print(r['model'],'IDG',r['idg_E1_unbiased_mean'],'ICL',r['icl_E1_unbiased_mean'],'train',r['idg_train_mse_mean'])
 diag=read('C_model_diagnostics.csv');assert len(diag)==32
 s='# 목표 C: stationary architecture 비교\n\n'
 s+='tau=0.7, B=2 pools, R=4 datasets, 동일 initialization seed301 및 동일4096 ICL/IDG 평가 contexts를 사용했다. 각 pool 내부에서 ensemble을 구성했다.32개 모델 모두 수치적 stationary/예측 안정성 검증을 통과했다. 기존 stationary endpoint2개는 재사용했고 나머지는 원래 초기화에서 학습했다. 전역 최적성의 증명은 아니다.\n\n'
 s+='## 비교표\n\nE1은 R/(R-1) 보정값이다. 원래 denominator-R 분해와 보정 E0는 별도 CSV에 보존했다. 아래 pool 값은 신뢰구간이 아니다.\n\n|모델|IDG E1 평균 (pool0, pool1)|ICL E1 평균 (pool0, pool1)|Training MSE 평균|\n|---|---:|---:|---:|\n'
 for r in out:s+=f"|{r['model']}|{r['idg_E1_unbiased_mean']:.6f} ({r['idg_E1_unbiased_pool0']:.6f}, {r['idg_E1_unbiased_pool1']:.6f})|{r['icl_E1_unbiased_mean']:.6f} ({r['icl_E1_unbiased_pool0']:.6f}, {r['icl_E1_unbiased_pool1']:.6f})|{r['idg_train_mse_mean']:.4e}|\n"
 s+='\nBoth=H-only; no_bias=value-input allowed; value_x_zero=affine allowed; full=both allowed. 모든 factor 모델의 objective는 mean MSE+(1e-6/2) active-factor squared norm이다. reduced linear attention는 별도 objective인 mean MSE+(3e-5/30)||W||²이며 재학습하지 않고 기존 해를 재사용했다.\n\n'
 s+=f"수치 검증: EQ−E0−E1 최대오차{audit['EQ_identity_max']:.3e}, 성분 공분산 합−E1 최대오차{audit['covariance_identity_max']:.3e}.32개 모델의 최대 상대 gradient는{max(float(r['gradient_relative_to_penalty']) for r in diag):.3e}.\n\n"
 s+='## 해석의 범위\n\n- 과거1.1M 결과와 stationary full의 비교는 같은 factor-L2 objective/data/initialization/evaluation을 사용한다. 다만 optimizer, minibatch 사용, precision은 달라졌다. 따라서 특정 optimizer 하나의 고유한 실패로 해석하지 않는다.\n- 네 재학습 모델은 같은 factor penalty convention을 사용하지만 effective parameter의 정규화 효과까지 같지는 않다. paired contrast는 이 조건에서의 구조 변경 결과이며 순수한 함수공간 효과만을 분리한 것은 아니다.\n- B2/R4는 탐색적 비교다. 두 pool의 변동은 표시하지만 B2 SEM이나 모집단 유의성으로 해석하지 않는다. 목표A의 B16 신뢰구간을 이 비교에 적용하지 않는다.\n- 성분별 covariance는 재학습된 예측의 대수적 분해다. frozen ablation의 인과적 효과로 주장하지 않는다.\n- tau0.7 결과만으로 두 fluctuation peak의 존재/위치를 판단할 수 없다. H-only tau1.0의 추가 factor-L2 진단은 미수렴 상태로 보존했다.\n- 추가 초기화에서의 전역적 재현성은 아직 제한적이다. Full의 두 초기화 검증은 별도 tau0.7 단일 dataset에서 수행했다.\n'
 (EXP/'C_RESULTS_KO.md').write_text(s,encoding='utf-8')
if __name__=='__main__':main()
