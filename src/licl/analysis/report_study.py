"""Report certified matched datasets from the isolated new study."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,argparse
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from licl.analysis.evaluation.ensemble import decomposition,pool_bootstrap
from licl.analysis.theory.vectorized import curve_array
from licl.runtime.storage import save_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/ell9810_b4r4.json');p.add_argument('--replacements',type=Path,help='Explicit user-approved dataset-slot mapping, applied to all architectures');p.add_argument('--per-model',action='store_true',help='Show complete B/R ensembles independently for each architecture');a=p.parse_args();c=json.loads(a.config.read_text());run=ROOT/'runs'/c['run_id'];tab=ROOT/'results/tables'/c['run_id'];fig=ROOT/'results/figures'/c['run_id'];tab.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
 if a.per_model:
  tab=tab/'per_model';fig=fig/'per_model';tab.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
 mapping=json.loads(a.replacements.read_text()) if a.replacements else {}
 if mapping:
  tab=tab/'replacement';fig=fig/'replacement';tab.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
  save_json(tab/'replacement_manifest.json',mapping)
 def job_path(m,n,b,r):
  key=f'n{n}_pool{b}_data{r}';entry=mapping.get(key)
  return ROOT/entry['run']/m/entry['job'] if entry else run/m/key
 models=c.get('models',['affine_full','theory_full','reduced_linear_attention']);rows=[];coverage=[];means=[];maxerr=0.
 for n in c['ns']:
  for model in models:
   counts=dict(certified=0,uncertified=0,failed=0,pending=0)
   for b in range(c['B']):
    for r in range(c['R']):
     job=job_path(model,n,b,r)
     state='certified' if (job/'accepted.json').exists() else 'uncertified' if (job/'result.json').exists() else 'failed' if (job/'failure.json').exists() else 'pending'
     counts[state]+=1
   coverage.append(dict(n=n,tau=n/900,model=model,**counts,target=c['B']*c['R']))
   for b in range(c['B']):
    # All three architectures must have the same complete dataset ensemble.
    if not all((job_path(m,n,b,r)/'accepted.json').exists() for m in ([model] if a.per_model else models) for r in range(c['R'])):continue
    for sp in ['idg','icl']:
     with np.load(run/'data'/f'eval_pool{b}_{sp}.npz') as e:y=e['y'].copy();eh=str(e['hash'])
     predictions=[];train=[]
     for r in range(c['R']):
      jd=job_path(model,n,b,r);rec=json.loads((jd/'accepted.json').read_text());path=Path(rec['predictions']) if 'predictions' in rec else jd/'predictions.npz'
      ref=json.loads((job_path('reduced_linear_attention',n,b,r)/'accepted.json').read_text());assert rec['train_hash']==ref['train_hash']
      with np.load(path) as z:
       assert str(z['train_hash'])==rec['train_hash'];assert str(z[sp+'_hash'])==eh;predictions.append(z[sp].copy())
      train.append(rec['train_mse'])
     d=decomposition(np.stack(predictions),y);maxerr=max(maxerr,abs(d['EQ']-d['E0']-d['E1']));rows.append(dict(n=n,tau=n/900,model=model,split=sp,pool=b,train_mse=float(np.mean(train)),**d))
   for sp in ['idg','icl']:
    rr=[r for r in rows if r['n']==n and r['model']==model and r['split']==sp]
    if not rr:continue
    ci=pool_bootstrap([r['E1_unbiased'] for r in rr]) if len(rr)>=4 else [None,None]
    means.append(dict(n=n,tau=n/900,model=model,split=sp,B=len(rr),R=c['R'],E1=float(np.mean([r['E1_unbiased'] for r in rr])),E1_raw=float(np.mean([r['E1'] for r in rr])),E0=float(np.mean([r['E0'] for r in rr])),E0_corrected=float(np.mean([r['E0_corrected'] for r in rr])),EQ=float(np.mean([r['EQ'] for r in rr])),train_mse=float(np.mean([r['train_mse'] for r in rr])),CI_low=ci[0],CI_high=ci[1]))
 # Bootstrap paired pool differences, never independent pointwise error bars.
 contrasts=[]
 for model in models:
  for sp in ['idg','icl']:
   for high,low in [(450,360),(450,540),(900,810),(900,990)]:
    aa={r['pool']:r['E1_unbiased'] for r in rows if r['model']==model and r['split']==sp and r['n']==high}
    bb={r['pool']:r['E1_unbiased'] for r in rows if r['model']==model and r['split']==sp and r['n']==low}
    if len(aa)==len(bb)==c['B'] and aa.keys()==bb.keys():
     dif=[aa[b]-bb[b] for b in sorted(aa)];ci=pool_bootstrap(dif)
     contrasts.append(dict(model=model,split=sp,tau_a=high/900,tau_b=low/900,B=len(dif),R=c['R'],difference=float(np.mean(dif)),CI_low=ci[0],CI_high=ci[1],inference='paired pools; exploratory; no multiplicity adjustment'))
 for name,rr in [('paired_contrasts',contrasts),('coverage',coverage),('per_pool',rows),('summary',means)]:
  if rr:
   with (tab/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
 save_json(tab/'audit.json',dict(max_identity_error=maxerr,matched_pools_only=not a.per_model,hashes_verified=True,has_complete_ensembles=bool(means)))
 taus=np.linspace(.25,1.45,1201);theory=curve_array(taus,c['lambda_theory'],c['gamma'],c['kappa'],c['sigma'])
 for sp in ['idg','icl']:
  f,(ax,covax)=plt.subplots(2,1,figsize=(10,9),gridspec_kw={'height_ratios':[3,2]});ax.plot(taus,theory[sp+'_E1'],'k--',label='Asymptotic reduced linear attention')
  for model in models:
   rr=sorted([r for r in means if r['model']==model and r['split']==sp and r['B']==c['B']],key=lambda r:r['tau'])
   if not rr:continue
   by_n={r['n']:r['E1'] for r in rr}
   ax.plot([n/900 for n in c['ns']],[by_n.get(n,np.nan) for n in c['ns']],'o-',label=model)
   for r in rr:
    if r['CI_low'] is not None:ax.errorbar(r['tau'],r['E1'],yerr=[[max(0,r['E1']-r['CI_low'])],[max(0,r['CI_high']-r['E1'])]],color='.4',capsize=3)
  ax.axvline(c['kappa'],color='.6',ls=':',lw=1);ax.axvline(1,color='.6',ls=':',lw=1)
  ax.set(xlabel='tau',ylabel=f'{sp.upper()} E1 (R corrected)',title='ell=9810; complete certified ensembles'+ ('; replacement sample' if mapping else '')+(' per model' if a.per_model else ' matched across models'));ax.legend();ax.grid(alpha=.2)
  covax.axis('off');cells=[]
  for n in c['ns']:
   cells.append([f'{n/900:.2f}']+['{certified}/{uncertified}/{failed}/{pending}'.format(**next(r for r in coverage if r['n']==n and r['model']==model)) for model in models])
  table=covax.table(cellText=cells,colLabels=['tau']+[{'affine_full':'Affine KQV','theory_full':'Bias-free KQV','reduced_linear_attention':'reduced linear attention'}[m] for m in models],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.1)
  covax.set_title(f"Counts: certified / uncertified / error / pending or running (total {c['B']*c['R']})",fontsize=10,pad=9)
  f.text(.5,.015,f"Complete certified B={c['B']}, R={c['R']} ensembles. Bars: 95% pool bootstrap CI (exploratory).\nE1 uses R/(R-1) correction. Incomplete/uncertified predictions excluded; raw decomposition saved separately.",ha='center',fontsize=9)
  f.tight_layout(rect=[0,.06,1,1])
  for ext in ['png','pdf']:f.savefig(fig/f'{sp}_E1.{ext}',dpi=160)
  plt.close(f)
 complete=[n for n in c['ns'] if all(r['certified']==r['target'] for r in coverage if r['n']==n)]
 save_json(tab/'milestones.json',dict(completed_n=complete,completed_tau=[n/900 for n in complete],target_per_model=c['B']*c['R'],figure=str(fig/'idg_E1.png')))
 if c['run_id']=='ell9810_interpolation_dense_b6r6_v1' and complete:
  combined=ROOT/'results/figures/ell9810_combined'/('idg_matched_interpolation_'+'_'.join(map(str,sorted(complete)))+'.png')
  if not combined.exists():
   import subprocess
   subprocess.run([sys.executable,'-B',str(ROOT/'scripts/plot_matched_crossover_idg.py'),'--interpolation'],cwd=ROOT,check=True)
 print(json.dumps(dict(certified={m:sum(r['certified'] for r in coverage if r['model']==m) for m in models},complete_pool_entries=len(rows),max_identity_error=maxerr)))
if __name__=='__main__':main()
