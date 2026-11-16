from pathlib import Path
import json,csv,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'runs/theory_full_kqv_control_v1'
TAB=ROOT/'results/tables/theory_full_kqv_scaling_v1';FIG=ROOT/'results/figures/theory_full_kqv_scaling_v1'
TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
phases=['trust_v1','scaled_newton_v1','spectral_newton_v1','block_svd_v1','hybrid_certificate_v1'];rows=[]
fig,ax=plt.subplots(1,2,figsize=(11,4));offset=0
for phase in phases:
 r=json.loads((BASE/phase/'result.json').read_text());rows.append(dict(method=phase,gradient=r['final_diagnostics']['gradient_relative'],objective=r['final_diagnostics']['objective'],certified=r['certified'],seconds=r['elapsed_seconds']))
 shutil.copy2(BASE/phase/'result.json',TAB/(phase+'.json'))
 h=json.loads((BASE/phase/'baseline/history.json').read_text());ax[0].semilogy([offset+x['seconds'] for x in h],[x['gradient_relative'] for x in h],label=phase.replace('_v1',''))
 offset+=h[-1]['seconds']
final=json.loads((BASE/'hybrid_certificate_v1/result.json').read_text())
for j,x in enumerate(final['checks']):
 ax[1].bar([j*3,j*3+1,j*3+2],[x['gradient_relative']/1e-3,x['objective_relative_difference']/1e-7,max(x['icl_RMS'],x['idg_RMS'])/1e-3])
ax[1].set_yscale('log');ax[1].set_xticks([0,1,2,3,4,5],['grad0','obj0','pred0','grad1','obj1','pred1'],rotation=30);ax[1].axhline(1,color='k',ls='--');ax[1].set_ylabel('Value / acceptance threshold')
ax[0].axhline(1e-3,color='k',ls='--');ax[0].set(xlabel='Cumulative baseline optimizer time (s)',ylabel='Relative factor gradient');ax[0].legend(fontsize=7)
fig.suptitle('Same-data theory KQV conditioning diagnostic; certified='+str(final['certified']));fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(FIG/('conditioning.'+ext),dpi=160)
for name,rr in [('methods.csv',rows),('comparison.csv',final['comparison'])]:
 with (TAB/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
for filename in ['balance_validation.json','baseline/curvature.json']:
 shutil.copy2(BASE/'scaled_newton_v1'/filename,TAB/Path(filename).name)
