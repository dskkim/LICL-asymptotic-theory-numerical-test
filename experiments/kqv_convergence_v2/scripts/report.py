"""Validated within-pool finite ensemble identities and figures."""
import os,sys,json,csv,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
import psutil
psutil.Process().cpu_affinity([6,7])
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/'runs/kqv_convergence_v2';LAM=3e-5
sys.path.insert(0,str(ROOT/'src'))
def load(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def fingerprint(arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
 return h.hexdigest()
def save_json(path,obj):
 tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');os.replace(tmp,path)
def decomposition(f,y):
 f=np.asarray(f,dtype=float);y=np.asarray(y,dtype=float);R=len(f);eq=float(np.mean((f-y)**2));e0=float(np.mean((f.mean(0)-y)**2));e1=float(np.mean((f-f.mean(0))**2));np.testing.assert_allclose(eq,e0+e1,rtol=1e-12,atol=1e-12)
 return dict(EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*R/(R-1),E0_corrected=e0-e1/(R-1),R=R)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from licl.analysis.theory.asymptotic import theory
OUT=ROOT/'results/tables/kqv_convergence_v2';FIG=ROOT/'results/figures/kqv_convergence_v2'
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
def csvsave(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def figure1():
 fig,axs=plt.subplots(1,3,figsize=(15,4));rows=[];thresholds=[]
 for jd in sorted(RUN.glob('A_*')):
  if not (jd/'history.json').exists():continue
  status=json.loads((jd/'status.json').read_text())
  if (status['n'],status['pool'],status['dataset'])!=(630,0,0):continue
  hist=json.loads((jd/'history.json').read_text());label=jd.name[2:]
  for ax,key in zip(axs,['relative_objective_gap','gamma_relative_error','idg_prediction_RMS']):
   ax.semilogy([h['seconds'] for h in hist],[max(h[key],1e-17) for h in hist],label=label);ax.set(xlabel='Optimization seconds',ylabel=key);ax.grid(alpha=.2)
  rows.append(dict(method=label,**hist[-1]))
  for tol in [1e-3,1e-4,1e-5,1e-8]:
   hit=next((h for h in hist if h['relative_objective_gap']<tol),None)
   thresholds.append(dict(method=label,gap_threshold=tol,reached=hit is not None,iteration=hit['iteration'] if hit else '',seconds=hit['seconds'] if hit else '',gamma_relative_error=hit['gamma_relative_error'] if hit else '',idg_prediction_RMS=hit['idg_prediction_RMS'] if hit else ''))
 axs[-1].legend(fontsize=7);fig.suptitle('Same constrained KQV, reduced linear attention objective, float64; n=630');fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'figure1_optimization.{ext}',dpi=180)
 plt.close(fig)
 # Histories differ in solver-specific fields; final common metrics only.
 csvsave('objective_thresholds.csv',thresholds)
 common=set.intersection(*[set(r) for r in rows]) if rows else set()
 csvsave('optimizer_summary.csv',[{k:r[k] for k in rows[0] if k in common} for r in rows])
def ensemble():
 rows=[];checks=[];evals={}
 for b in range(2):
  for sp in ['icl','idg']:
   z=load(ROOT/'runs/full_linear_fig5a_main_v1'/f'eval_pool{b}_{sp}.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']));evals[b,sp]=(z['y'].astype(float),str(z['hash']))
 for n in [315,405,450,495,630,765,855,900,945]:
  for b in range(2):
   jds=[RUN/'B'/f'n{n}_pool{b}_data{r}' for r in range(4)]
   if not all((p/'predictions.npz').exists() for p in jds):continue
   refs=[]
   for r in range(4):
    name=f'n{n}_pool{b}_data{r}.npz';path=ROOT/'runs/full_linear_reduced_diagnostic'/name
    if not path.exists():path=ROOT/'runs/full_linear_reduced_nine'/name
    refs.append(load(path))
   zs=[load(p/'predictions.npz') for p in jds];ss=[json.loads((p/'status.json').read_text()) for p in jds]
   assert all(s['converged'] for s in ss)
   for i in range(4):
    assert str(zs[i]['train_hash'])==str(refs[i]['train_hash'])==ss[i]['train_hash']
    checks.append(dict(n=n,pool=b,dataset=i,relative_gap=ss[i]['relative_objective_gap'],gamma_error=ss[i]['gamma_relative_error'],seconds=ss[i]['seconds']))
   for sp in ['icl','idg']:
    y,evalhash=evals[b,sp]
    for z in zs:assert str(z[sp+'_hash'])==evalhash
    for model,f,tr in [('constrained_KQV',np.stack([z[sp] for z in zs]),np.mean([s['train_mse'] for s in ss])),('direct_ridge',np.stack([z[sp] for z in refs]),np.mean([float(z['train_mse']) for z in refs]))]:
     mean=f.mean(0);eq=float(np.mean((f-y)**2));e0=float(np.mean((mean-y)**2));e1=float(np.mean((f-mean)**2));err=abs(eq-e0-e1);assert err<1e-10*max(1,eq)
     rows.append(dict(n=n,tau=n/900,pool=b,split=sp,model=model,R=4,EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*4/3,E0_corrected=e0-e1/3,identity_error=err,train_mse=float(tr)))
 csvsave('ensemble.csv',rows);csvsave('convergence_by_dataset.csv',checks)
 grid=np.linspace(.2,1.1,600);theory_rows=[dict(tau=float(t),**theory(t,LAM,gamma=.01,kappa=.5,sigma=.3)) for t in grid];csvsave('theory_curve.csv',theory_rows)
 for sp in ['idg','icl']:
  fig,ax=plt.subplots(figsize=(8,5));ax.plot(grid,[r[sp+'_E1'] for r in theory_rows],'k-',label='Asymptotic reduced linear attention, lambda=3e-5')
  for model,marker,color in [('constrained_KQV','o','tab:blue'),('direct_ridge','x','tab:orange')]:
   ns=sorted({r['n'] for r in rows if r['model']==model});xx=[];yy=[];err=[]
   for n in ns:
    vals=[r['E1_unbiased'] for r in rows if r['n']==n and r['split']==sp and r['model']==model]
    if len(vals)!=2:continue
    xx.append(n/900);yy.append(np.mean(vals));err.append(np.std(vals,ddof=1)/np.sqrt(2))
   ax.errorbar(xx,yy,yerr=err,fmt=marker+'--',color=color,capsize=3,label=model+'; pool SEM, B=2 R=4')
   for b in range(2):
    rr=sorted([r for r in rows if r['model']==model and r['split']==sp and r['pool']==b],key=lambda r:r['n']);ax.plot([r['tau'] for r in rr],[r['E1_unbiased'] for r in rr],color=color,alpha=.2)
  for x in [.5,1]:ax.axvline(x,color='grey',ls=':',lw=1)
  ax.set(xlabel='tau = n/d^2',ylabel='E1 '+sp.upper()+' (R/(R-1) corrected)',xlim=(.2,1.1));ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(FIG/f'figure2_{sp}.{ext}',dpi=180)
  plt.close(fig)
 if rows:
  dif=[]
  for r in rows:
   if r['model']!='constrained_KQV':continue
   ref=next(a for a in rows if a['model']=='direct_ridge' and all(a[k]==r[k] for k in ['n','pool','split']))
   dif.append(abs(r['E1_unbiased']-ref['E1_unbiased']))
  save_json(RUN/'B_validation.json',dict(pool_groups=len(rows)//4,dataset_count=len(checks),max_identity_error=max(r['identity_error'] for r in rows),max_E1_unbiased_absolute_difference=max(dif),all_converged=True))
if __name__=='__main__':figure1();ensemble()