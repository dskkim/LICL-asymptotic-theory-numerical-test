"""Nine-point matched-context reduced linear attention; no full-model training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import json,time,csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from diagnose_reduced import ROOT,EXP,BASE,H,load,writecsv,D,LAM,uncertainty,fingerprint,save_npz,save_json,theory,plt
OUT=ROOT/'results/tables/full_linear_reduced_nine';FIG=ROOT/'results/figures/full_linear_reduced_nine';RUN=ROOT/'runs/full_linear_reduced_nine'
def main():
 for p in [OUT,FIG,RUN]:p.mkdir(parents=True,exist_ok=True)
 ns=sorted(json.loads((EXP/'configs/approved_main.json').read_text())['main_n']);ev={};rows=[];audit=[];start=time.time()
 for b in range(2):
  for sp in ['icl','idg']:
   z=load(BASE/f'eval_pool{b}_{sp}.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']));ev[b,sp]=(H(z),z['y'].astype(float),str(z['hash']))
 for n in ns:
  for b in range(2):
   preds={sp:[] for sp in ['icl','idg']};tr=[]
   for r in range(4):
    name=f'n{n}_pool{b}_data{r}';z=load(BASE/name/'data.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']))
    h=H(z);y=z['y'].astype(float);a=n*LAM/D;dest=RUN/(name+'.npz')
    if dest.exists():
     saved=load(dest);assert str(saved['train_hash'])==str(z['hash']) and float(saved['lambda_theory'])==LAM;p=saved['Gamma'].ravel()
    else:p=h.T@cho_solve(cho_factor(h@h.T+a*np.eye(n)),y)
    res=np.linalg.norm(h.T@(h@p-y)+a*p)/max(1.,np.linalg.norm(h.T@y));assert res<1e-10
    vals={sp:ev[b,sp][0]@p for sp in preds};mse=float(np.mean((h@p-y)**2));tr.append(mse)
    if not dest.exists():save_npz(dest,Gamma=p.reshape(D,D+1),lambda_theory=LAM,train_hash=str(z['hash']),train_mse=mse,**vals)
    for sp in preds:preds[sp].append(vals[sp])
    audit.append(dict(n=n,pool=b,dataset=r,normal_equation_relative_residual=res,train_hash=str(z['hash'])))
   for sp in preds:
    v=uncertainty(np.array(preds[sp]),ev[b,sp][1]);rows.append(dict(method='reduced_ridge',tau=n/900,pool=b,train_mse=float(np.mean(tr)),split=sp,**v))
    zs=[load(BASE/f'n{n}_pool{b}_data{r}/pred_1100000.npz') for r in range(4)]
    assert all(str(z[sp+'_hash'])==ev[b,sp][2] for z in zs)
    v=uncertainty(np.stack([z[sp] for z in zs]),ev[b,sp][1]);rows.append(dict(method='full_baseline_1.1M',tau=n/900,pool=b,train_mse=float(np.mean([z['train_mse'] for z in zs])),split=sp,**v))
  save_json(RUN/'status.json',dict(state='running',completed_tau=n/900,elapsed_seconds=time.time()-start))
 agg=[]
 for method in ['reduced_ridge','full_baseline_1.1M']:
  for n in ns:
   for sp in ['icl','idg']:
    rr=[r for r in rows if r['method']==method and r['tau']==n/900 and r['split']==sp];assert len(rr)==2
    a=dict(method=method,tau=n/900,split=sp,B=2,R=4)
    for k in ['train_mse','EQ','E0','E1','E1_unbiased','E0_corrected']:a[k]=float(np.mean([r[k] for r in rr]))
    a['E1_unbiased_pool_se']=float(np.std([r['E1_unbiased'] for r in rr],ddof=1)/np.sqrt(2));agg.append(a)
 writecsv(OUT/'per_pool.csv',rows);writecsv(OUT/'ensemble.csv',agg);writecsv(OUT/'solve_audit.csv',audit)
 local=[]
 for method in ['reduced_ridge','full_baseline_1.1M']:
  rr=[r for r in agg if r['method']==method and r['split']=='idg']
  local.append(dict(method=method,sampled_local_maxima=[r['tau'] for i,r in enumerate(rr) if 0<i<len(rr)-1 and r['E1_unbiased']>rr[i-1]['E1_unbiased'] and r['E1_unbiased']>rr[i+1]['E1_unbiased']]))
 for sp in ['idg','icl']:
  f,ax=plt.subplots(figsize=(9,5),layout='constrained');grid=np.linspace(.3,1.1,801)
  ax.plot(grid,[theory(t,LAM,.01,.5,.3)[sp+'_E1'] for t in grid],'k:',label='Asymptotic ridge lambda=3e-5')
  for method in ['reduced_ridge','full_baseline_1.1M']:
   rr=[r for r in agg if r['method']==method and r['split']==sp]
   line=ax.errorbar([r['tau'] for r in rr],[r['E1_unbiased'] for r in rr],yerr=[r['E1_unbiased_pool_se'] for r in rr],fmt='o-',label=method)
   for b in range(2):
    pp=[r for r in rows if r['method']==method and r['split']==sp and r['pool']==b];ax.plot([r['tau'] for r in pp],[r['E1_unbiased'] for r in pp],color=line[0].get_color(),alpha=.25,lw=.8)
  for t in [.5,1]:ax.axvline(t,color='grey',ls=':',lw=.8)
  ax.set(xlabel='tau=n/d^2',ylabel=sp.upper()+' E1, R/(R-1) corrected',title='Same 72 datasets and evaluation contexts | B=2,R=4');ax.grid(alpha=.2);ax.legend()
  for ext in ['png','pdf']:f.savefig(FIG/(sp+'_nine.'+ext),dpi=150)
  plt.close(f)
 save_json(OUT/'validation.json',dict(models=72,elapsed_seconds=time.time()-start,max_normal_equation_relative_residual=max(r['normal_equation_relative_residual'] for r in audit),max_identity_residual=max(abs(r['EQ']-r['E0']-r['E1']) for r in rows),sampled_extrema=local,note='Sample-grid maxima are descriptive, not statistically confirmed peaks. B2/R4 is small.'))
 save_json(RUN/'status.json',dict(state='complete',models=72,elapsed_seconds=time.time()-start));print(json.dumps(local),flush=True)
if __name__=='__main__':main()
