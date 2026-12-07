"""Complete within-pool ensembles only; paired architecture and ridge comparison."""
from sweep import ROOT,RUN,NS,load,inputs
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TAB=ROOT/'results/tables/theory_full_kqv_sweep_v1';FIG=ROOT/'results/figures/theory_full_kqv_sweep_v1'
def write(path,rows):
 if not rows:return
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True);rows=[];coverage=[]
 for n in NS:
  for b in range(2):
   _,ev=inputs(n,b,0)
   for model in ['theory_full','affine_full','reduced_linear_attention']:
    preds=[];mses=[]
    for r in range(4):
     jd=RUN/f'n{n}_pool{b}_data{r}' if model=='theory_full' else ROOT/f'runs/stationary_full_sweep_v4/jobs/n{n}_pool{b}_data{r}_seed301'
     if not (jd/'accepted.json').exists():break
     a=json.loads((jd/'accepted.json').read_text())
     path=jd/'predictions.npz' if model=='theory_full' else Path(a['source'])/'predictions.npz' if model=='affine_full' else jd/'ridge.npz'
     z=load(path);train,_=inputs(n,b,r);assert str(z['train_hash'])==str(train['hash'])==a['train_hash']
     for sp in ev:assert str(z[sp+'_hash'])==str(ev[sp]['hash'])
     preds.append(z);mses.append(float(z['train_mse']) if model=='reduced_linear_attention' else a['train_mse'])
    coverage.append(dict(n=n,pool=b,model=model,available_prefix=len(preds)))
    if len(preds)!=4:continue
    for sp in ev:
     f=np.stack([z[sp] for z in preds]);y=ev[sp]['y'];mean=f.mean(0)
     eq=float(np.mean((f-y)**2));e0=float(np.mean((mean-y)**2));e1=float(np.mean((f-mean)**2));err=abs(eq-e0-e1);assert err<1e-8*max(1,eq)
     rows.append(dict(n=n,tau=n/900,pool=b,model=model,split=sp,R=4,EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*4/3,E0_corrected=eq-e1*4/3,train_mse=float(np.mean(mses)),identity_error=err))
 write(TAB/'coverage.csv',coverage);write(TAB/'per_pool.csv',rows)
 summary=[]
 for model in ['theory_full','affine_full','reduced_linear_attention']:
  for sp in ['idg','icl']:
   for n in NS:
    group=[r for r in rows if r['model']==model and r['split']==sp and r['n']==n]
    if len(group)!=2:continue
    summary.append(dict(model=model,split=sp,n=n,tau=n/900,B=2,R=4,**{k:float(np.mean([r[k] for r in group])) for k in ['EQ','E0','E1','E1_unbiased','train_mse']}))
 write(TAB/'summary.csv',summary)
 for sp in ['idg','icl']:
  fig,ax=plt.subplots(figsize=(8,5))
  for model in ['theory_full','affine_full','reduced_linear_attention']:
   ss=[r for r in summary if r['model']==model and r['split']==sp]
   ax.plot([r['tau'] for r in ss],[r['E1_unbiased'] for r in ss],'o-',label=model)
   rr=[r for r in rows if r['model']==model and r['split']==sp and any(s['n']==r['n'] for s in ss)]
   ax.scatter([r['tau'] for r in rr],[r['E1_unbiased'] for r in rr],s=12,alpha=.25)
  ax.axvline(.5,color='gray',ls=':');ax.axvline(1,color='gray',ls=':');ax.set(xlabel='tau = n/d^2',ylabel=f'E1 {sp.upper()} (R-corrected)',title='Matched data; full factor L2=1e-6; reduced linear attention=3e-5')
  ax.legend();fig.text(.5,.01,'B=2, R=4 descriptive only. Missing/uncertified ensembles excluded. Factor penalties are not reduced linear attention.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.04,1,1))
  for ext in ['png','pdf']:fig.savefig(FIG/f'Figure_{sp}.{ext}',dpi=160)
  plt.close(fig)
 (TAB/'audit.json').write_text(json.dumps(dict(max_identity_error=max([r['identity_error'] for r in rows],default=0),hashes_verified=True,complete_pool_rows=len(rows),pool_mixing=False),indent=2))
from pathlib import Path
if __name__=='__main__':main()
