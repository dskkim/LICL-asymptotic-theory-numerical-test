"""Plot largest complete certified ensemble per model/tau without duplicate reuse."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,csv,json
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from licl.analysis.evaluation.ensemble import pool_bootstrap
from licl.analysis.theory.vectorized import curve_array

def main():
 sources=[('B4R4',ROOT/'results/tables/ell9810_b4r4_v1/per_model/replacement',4,4),('B6R6',ROOT/'results/tables/ell9810_peak_b6r6_v1',6,6)]
 selected={}
 for name,path,B,R in sources:
  audit=json.loads((path/'audit.json').read_text());assert audit['hashes_verified'];assert audit['max_identity_error']<1e-10
  groups={}
  for row in csv.DictReader((path/'per_pool.csv').open()):groups.setdefault((row['model'],int(row['n']),row['split']),[]).append(row)
  for key,rows in groups.items():
   if len(rows)!=B:continue
   assert {int(x['pool']) for x in rows}==set(range(B));assert all(int(x['R'])==R for x in rows)
   if key in selected:assert B*R>selected[key][2]*selected[key][3]
   selected[key]=(name,rows,B,R)
 tab=ROOT/'results/tables/ell9810_combined';fig=ROOT/'results/figures/ell9810_combined';tab.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
 summary=[];pools=[];maxerr=0
 for (model,n,sp),(source,rr,B,R) in sorted(selected.items()):
  vals=[float(x['E1_unbiased']) for x in rr];ci=pool_bootstrap(vals)
  for x in rr:
   err=abs(float(x['EQ'])-float(x['E0'])-float(x['E1']));maxerr=max(maxerr,err)
   pools.append(dict(source=source,**x))
  summary.append(dict(model=model,n=n,tau=n/900,split=sp,B=B,R=R,source=source,E1=float(np.mean(vals)),CI_low=float(ci[0]),CI_high=float(ci[1]),E1_raw=float(np.mean([float(x['E1']) for x in rr]))))
 for name,rows in [('summary',summary),('per_pool',pools)]:
  with (tab/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (tab/'audit.json').write_text(json.dumps(dict(max_identity_error=maxerr,selection='Largest complete certified B/R per model and tau; B6 replaces B4, never concatenated',tau14='User-approved matched data4 replacement for discarded pool3/data1',uncertainty='95% pool bootstrap, 10000 draws; exploratory',E1='R/(R-1) corrected'),indent=2))
 c=json.loads((ROOT/'configs/ell9810_b4r4.json').read_text());tt=np.linspace(.25,1.45,1201);theory=curve_array(tt,c['lambda_theory'],c['gamma'],c['kappa'],c['sigma'])
 models=['affine_full','theory_full','reduced_linear_attention'];labels=['Affine full KQV','Bias-free full KQV','Reduced linear attention'];colors=['#1676b8','#e87918','#29983e']
 for sp in ['idg','icl']:
  f,(ax,tx)=plt.subplots(2,1,figsize=(11,8.5),gridspec_kw={'height_ratios':[4,1.1]})
  ax.plot(tt,theory[sp+'_E1'],'k--',label='Asymptotic theory',lw=1.8)
  for model,label,color in zip(models,labels,colors):
   by={x['n']:x for x in summary if x['model']==model and x['split']==sp}
   ax.plot([n/900 for n in c['ns']],[by[n]['E1'] if n in by else np.nan for n in c['ns']],color=color,lw=1.5,label=label)
   for n,x in by.items():
    ax.errorbar(n/900,x['E1'],yerr=[[x['E1']-x['CI_low']],[x['CI_high']-x['E1']]],fmt='s' if x['B']==6 else 'o',color=color,capsize=4,ms=6)
  ax.axvline(.5,color='.6',ls=':');ax.axvline(1,color='.6',ls=':');ax.set(xlabel=r'$\tau=n/d^2$',ylabel=f'{sp.upper()} fluctuation error E1 (R corrected)',title='ell = 9810: all available complete certified ensembles');ax.grid(alpha=.2);ax.legend()
  tx.axis('off');cells=[]
  for model,label in zip(models,labels):
   by={x['n']:x for x in summary if x['model']==model and x['split']==sp}
   cells.append([label]+[f"{by[n]['B']} x {by[n]['R']}" if n in by else 'missing' for n in c['ns']])
  t=tx.table(cellText=cells,colLabels=['B x R']+[f'{n/900:.1f}' for n in c['ns']],cellLoc='center',loc='center',colWidths=[.22]+[.065]*12);t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,1.7)
  f.text(.5,.018,'Squares: B=6, R=6; circles: B=4, R=4. Bars: 95% pool bootstrap CI (exploratory).\nAffine: tau=1.1 has 15 uncertified; tau=1.3 has 1. Tau=1.4 uses a matched replacement dataset.\nExpanded ensembles replace their reused subsets; no duplicate counting. Different points can have different B/R.',ha='center',fontsize=9)
  f.tight_layout(rect=[0,.10,1,1])
  for ext in ['png','pdf']:f.savefig(fig/f'{sp}_E1.png',dpi=170)
  plt.close(f)
 print(json.dumps(dict(complete_points=len(summary)//2,max_identity_error=maxerr)))
if __name__=='__main__':main()
