"""Exploratory fixed gradient-selected cohort, never a convergence certificate."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from licl.analysis.evaluation.ensemble import decomposition,pool_bootstrap
from licl.analysis.theory.vectorized import curve_array

def main():
 run=ROOT/'runs/ell9810_b4r4_v1';base=run/'ratio_lt1000_extension';manifest=json.loads((base/'manifest.json').read_text());selected={x['job'] for x in manifest['jobs']}
 out=ROOT/'results/tables/ell9810_ratio_lt1000';fig=ROOT/'results/figures/ell9810_ratio_lt1000';out.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
 rows=[];maximum=0
 for n in [990,1170]:
  for b in range(4):
   keys=[f'n{n}_pool{b}_data{r}' for r in range(4) if f'n{n}_pool{b}_data{r}' in selected or (run/'affine_full'/f'n{n}_pool{b}_data{r}'/'accepted.json').exists()]
   assert len(keys)==(2 if n==990 else 4)
   for model in ['affine_full','theory_full','reduced_linear_attention']:
    for sp in ['idg','icl']:
     with np.load(run/'data'/f'eval_pool{b}_{sp}.npz') as z:y=z['y'];eh=str(z['hash'])
     pred=[]
     for key in keys:
      jd=run/model/key
      if model=='affine_full' and key in selected:jd=base/'before'/key;rec=json.loads((jd/'result.json').read_text());path=jd/'baseline/predictions.npz'
      else:
       rec=json.loads((jd/'accepted.json').read_text());path=Path(rec['predictions']) if 'predictions' in rec else jd/'predictions.npz'
      ref=json.loads((run/'reduced_linear_attention'/key/'accepted.json').read_text());assert rec['train_hash']==ref['train_hash']
      with np.load(path) as z:assert str(z[sp+'_hash'])==eh;assert str(z['train_hash'])==ref['train_hash'];pred.append(z[sp].copy())
     d=decomposition(np.stack(pred),y);maximum=max(maximum,abs(d['EQ']-d['E0']-d['E1']));rows.append(dict(n=n,tau=n/900,model=model,split=sp,pool=b,keys=';'.join(keys),**d))
 summary=[]
 for n in [990,1170]:
  for model in ['affine_full','theory_full','reduced_linear_attention']:
   for sp in ['idg','icl']:
    rr=[x for x in rows if x['n']==n and x['model']==model and x['split']==sp];vals=[x['E1_unbiased'] for x in rr];ci=pool_bootstrap(vals);summary.append(dict(n=n,tau=n/900,model=model,split=sp,B=4,R=rr[0]['R'],E1=float(np.mean(vals)),CI_low=float(ci[0]),CI_high=float(ci[1])))
 for name,rr in [('per_pool',rows),('summary',summary)]:
  with (out/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
 (out/'audit.json').write_text(json.dumps(dict(max_identity_error=maximum,hashes_verified=True,selection_fixed=True,source='Frozen before-extension checkpoints; selected uncertified plus certified; controls use identical datasets',not_unconditional=True),indent=2))
 old=list(csv.DictReader((ROOT/'results/tables/ell9810_combined/summary.csv').open()));c=json.loads((ROOT/'configs/ell9810_b4r4.json').read_text());tt=np.linspace(.25,1.45,1201);th=curve_array(tt,c['lambda_theory'],c['gamma'],c['kappa'],c['sigma'])
 for sp in ['idg','icl']:
  f,ax=plt.subplots(figsize=(11,7));ax.plot(tt,th[sp+'_E1'],'k--',label='Asymptotic theory')
  for model,label,color in [('affine_full','Affine KQV','#1676b8'),('theory_full','Bias-free KQV','#e87918'),('reduced_linear_attention','reduced linear attention','#29983e')]:
   rr={int(x['n']):{k:float(x[k]) for k in ['E1','CI_low','CI_high']} for x in old if x['model']==model and x['split']==sp}
   for x in summary:
    if x['model']==model and x['split']==sp:rr[x['n']]=x
   ax.plot([n/900 for n in c['ns']],[rr[n]['E1'] for n in c['ns']],color=color,lw=1,alpha=.7,label=label)
   for n,x in rr.items():ax.errorbar(n/900,x['E1'],yerr=[[x['E1']-x['CI_low']],[x['CI_high']-x['E1']]],fmt='D' if n in [990,1170] else 'o',mfc='white' if n in [990,1170] else color,color=color,capsize=3)
  ax.axvspan(1.075,1.125,color='grey',alpha=.1);ax.axvspan(1.275,1.325,color='grey',alpha=.1);ax.set(xlabel='tau',ylabel=f'{sp.upper()} E1 (R corrected)',title='Exploratory: including uncertified models with gradient ratio < 1000');ax.grid(alpha=.2);ax.legend()
  f.text(.5,.02,'Hollow diamonds: fixed gradient-selected cohort BEFORE extra training; all models use matched datasets.\nTau 1.1: B4/R2 (2 certified + 6 uncertified affine); tau 1.3: B4/R4 (15 + 1).\nOther points: largest certified ensemble. Bars: 95% pool bootstrap; selection and optimization error NOT included.',ha='center',fontsize=9);f.tight_layout(rect=[0,.11,1,1])
  for ext in ['png','pdf']:f.savefig(fig/f'{sp}_E1_before.{ext}',dpi=160)
  plt.close(f)
 print(json.dumps({'summary_IDG':[x for x in summary if x['split']=='idg'],'max_identity_error':maximum}))
if __name__=='__main__':main()
