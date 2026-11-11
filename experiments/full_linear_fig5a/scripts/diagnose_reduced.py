"""Matched-data closed-form ridge diagnostic. No full-model training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,json,csv,hashlib,importlib.util
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from main_support import fingerprint,uncertainty,save_npz,save_json
from softmax_icl.data import sample_contexts
from softmax_icl.linear_probe import theory
D=30;ELL=3270;LAM=3e-5
BASE=ROOT/'runs/full_linear_fig5a_main_v1';L2=ROOT/'runs/full_linear_weak_l2_1e6_v1'
OUT=ROOT/'results/tables/full_linear_reduced_diagnostic';FIG=ROOT/'results/figures/full_linear_reduced_diagnostic';RUN=ROOT/'runs/full_linear_reduced_diagnostic'
for p in [OUT,FIG,RUN]:p.mkdir(parents=True,exist_ok=True)
def load(path):
 with np.load(path) as z:return {k:z[k] for k in z.files}
def H(z):
 # Label of query is masked zero: cross moments and yy have no query contribution.
 g=z['G'].astype(float);q=z['q'].astype(float)
 v=np.column_stack((D*g[:,:D,D],g[:,D,D]))*((ELL+1)/ELL)
 return (q[:,:D,None]*v[:,None,:]).reshape(len(q),D*(D+1))
def writecsv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
 config=json.loads((EXP/'configs/approved_main.json').read_text());ev={};rows=[];models=[];audit=[]
 spec=importlib.util.spec_from_file_location('official',EXP/'vendor/theory_common.py');official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
 for b in range(2):
  for sp in ['icl','idg']:
   z=load(BASE/f'eval_pool{b}_{sp}.npz');other=load(L2/f'eval_pool{b}_{sp}.npz')
   assert fingerprint(tuple(z[k] for k in ['G','q','y']))==str(z['hash'])==str(other['hash'])
   ev[b,sp]=(H(z),z['y'].astype(float),str(z['hash']))
 for n in [450,630,900]:
  for b in range(2):
   predictions={s:[] for s in ['icl','idg']};mse=[]
   for r in range(4):
    name=f'n{n}_pool{b}_data{r}';z=load(BASE/name/'data.npz');zl=load(L2/name/'data.npz')
    assert str(z['hash'])==str(zl['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']))
    h=H(z);y=z['y'].astype(float);a=n*LAM/D
    dual=cho_solve(cho_factor(h@h.T+a*np.eye(n)),y);p=h.T@dual
    residual=(h.T@(h@p-y)+a*p);rel=np.linalg.norm(residual)/max(1.,np.linalg.norm(h.T@y))
    assert rel<1e-10
    if r==0:
     primal=cho_solve(cho_factor(h.T@h+a*np.eye(h.shape[1])),h.T@y)
     np.testing.assert_allclose(p,primal,rtol=1e-6,atol=1e-7)
     # Execute original solver with its moment-generation hook supplied actual H,y.
     old=official.construct_HHT_fast_NEW
     official.construct_HHT_fast_NEW=lambda *args:(h.T@h,(h.T@y)[:,None])
     po=official.learn_Gamma_fast_NEW(np.zeros((n,D)),ELL/D,.3,LAM,3.).ravel()
     official.construct_HHT_fast_NEW=old
     np.testing.assert_allclose(p,po,rtol=1e-6,atol=1e-7)
    if n==450 and b==0 and r==0:
     seed=int(z['seed']);pool=np.random.default_rng(config['pool_seed_base']).normal(size=(15,D))
     token=sample_contexts(n=16,ell=ELL,d=D,sigma=.3,seed=int(np.random.SeedSequence([seed,0]).generate_state(1)[0]),pool=pool,distribution='train')
     x=token.tokens.astype(float);v=np.column_stack((D*np.mean(x[:,:-1,:D]*x[:,:-1,D,None],axis=1),np.mean(x[:,:-1,D]**2,axis=1)))
     direct=(x[:,-1,:D,None]*v[:,None,:]).reshape(16,-1)
     np.testing.assert_allclose(h[:16],direct,rtol=2e-6,atol=1e-7);feature_diff=float(np.max(abs(h[:16]-direct)))
     np.testing.assert_array_equal(z['y'][:16],token.targets)
    tr=float(np.mean((h@p-y)**2));mse.append(tr);vals={}
    for sp in predictions:
     vals[sp]=ev[b,sp][0]@p;predictions[sp].append(vals[sp])
    save_npz(RUN/(name+'.npz'),Gamma=p.reshape(D,D+1),train_mse=tr,lambda_theory=LAM,train_hash=str(z['hash']),**vals)
    audit.append(dict(n=n,pool=b,dataset=r,normal_equation_relative_residual=rel,train_mse=tr,penalty=LAM/D*float(p@p),gradient_norm=float(2*np.linalg.norm(residual)/n)))
   for sp in predictions:
    v=uncertainty(np.array(predictions[sp]),ev[b,sp][1]);rows.append(dict(method='reduced_ridge',n=n,tau=n/900,pool=b,step=0,split=sp,train_mse=float(np.mean(mse)),gradient_norm=float(np.mean([a['gradient_norm'] for a in audit[-4:]])),penalty=float(np.mean([a['penalty'] for a in audit[-4:]])),**{k:x for k,x in v.items() if k!='R'}))
 for method,run in [('baseline',BASE),('l2_1e6',L2)]:
  for n in [450,630,900]:
   for b in range(2):
    for cp in config['checkpoint_steps']:
     zs=[load(run/f'n{n}_pool{b}_data{r}'/f'pred_{cp}.npz') for r in range(4)]
     for r,z in enumerate(zs):
      assert int(z['step'])==cp and int(z['n'])==n and int(z['pool'])==b and int(z['dataset'])==r
      assert str(z['train_hash'])==str(load(BASE/f'n{n}_pool{b}_data{r}/data.npz')['hash'])
      models.append(dict(method=method,n=n,pool=b,dataset=r,step=cp,train_mse=float(z['train_mse']),penalty=float(z['penalty']),gradient_norm=float(z['gradient_norm'])))
     for sp in ['icl','idg']:
      assert all(str(z[sp+'_hash'])==ev[b,sp][2] for z in zs)
      v=uncertainty(np.stack([z[sp] for z in zs]),ev[b,sp][1]);rows.append(dict(method=method,n=n,tau=n/900,pool=b,step=cp,split=sp,train_mse=float(np.mean([z['train_mse'] for z in zs])),gradient_norm=float(np.mean([z['gradient_norm'] for z in zs])),penalty=float(np.mean([z['penalty'] for z in zs])),**{k:x for k,x in v.items() if k!='R'}))
 agg=[]
 for method in ['reduced_ridge','baseline','l2_1e6']:
  for n in [450,630,900]:
   for step in ([0] if method=='reduced_ridge' else config['checkpoint_steps']):
    for sp in ['icl','idg']:
     rr=[x for x in rows if x['method']==method and x['n']==n and x['step']==step and x['split']==sp];assert len(rr)==2
     a=dict(method=method,n=n,tau=n/900,step=step,split=sp,B=2,R=4)
     for k in ['train_mse','gradient_norm','penalty','EQ','E0','E1','E1_unbiased','E0_corrected']:a[k]=float(np.mean([x[k] for x in rr]))
     a['E1_pool_se']=float(np.std([x['E1'] for x in rr],ddof=1)/np.sqrt(2));a['E1_unbiased_pool_se']=a['E1_pool_se']*4/3
     agg.append(a)
 # Theory is population-ensemble variance, so compare against unbiased E1 too.
 th=[]
 for n in [450,630,900]:
  t=theory(n/900,LAM,.01,.5,.3)
  # Cavity residual relation: training residual = lambda/xi * leave-one-context-out residual.
  tr=(LAM/t['xi'])**2*(t['idg_E0']+t['idg_E1'])
  for sp in ['icl','idg']:th.append(dict(tau=n/900,split=sp,E1=t[sp+'_E1'],EQ=t[sp+'_E0']+t[sp+'_E1'],xi=t['xi'],training_MSE_cavity_derived=tr))
 drift=[]
 for method,run in [('baseline',BASE),('l2_1e6',L2)]:
  for n in [450,630,900]:
   for b in range(2):
    for r in range(4):
     jd=run/f'n{n}_pool{b}_data{r}';aa=load(jd/'pred_512000.npz');zz=load(jd/'pred_1100000.npz')
     rec=dict(method=method,tau=n/900,pool=b,dataset=r,train512=float(aa['train_mse']),train1100=float(zz['train_mse']))
     for sp in ['icl','idg']:rec[sp+'_prediction_drift_rms']=float(np.sqrt(np.mean((aa[sp].astype(float)-zz[sp].astype(float))**2)))
     drift.append(rec)
 writecsv(OUT/'prediction_drift.csv',drift)
 writecsv(OUT/'per_pool.csv',rows);writecsv(OUT/'ensemble.csv',agg);writecsv(OUT/'model_diagnostics.csv',models);writecsv(OUT/'ridge_solve_audit.csv',audit);writecsv(OUT/'theory.csv',th)
 save_json(OUT/'validation.json',dict(matched_datasets=24,checkpoints_per_full_model=7,max_identity_residual=max(abs(x['EQ']-x['E0']-x['E1']) for x in rows),max_normal_equation_relative_residual=max(x['normal_equation_relative_residual'] for x in audit),cached_vs_direct_H_max_abs=feature_diff,official_solver='Unmodified learn_Gamma_fast_NEW executed with injected exact H moments on 6 cases; primal/dual also agree',official_sha256=hashlib.sha256((EXP/'vendor/theory_common.py').read_bytes()).hexdigest(),ridge_convention='MSE + lambda/d ||Gamma||_F^2, lambda=3e-5; solve HtH+n*lambda/d I',theory_training_note='Derived cavity residual relation, not quoted directly from Eq4.5',data_note='Gaussian pools as existing full model; official sampling wrappers normalize task norms and sometimes balance repeats, deliberately not reused'))
 for sp in ['idg','icl']:
  f,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  for method,cp in [('baseline',1100000),('l2_1e6',1100000),('reduced_ridge',0)]:
   rr=[x for x in agg if x['method']==method and x['step']==cp and x['split']==sp]
   axs[0].errorbar([x['tau'] for x in rr],[x['E1_unbiased'] for x in rr],yerr=[x['E1_unbiased_pool_se'] for x in rr],fmt='o-',label=method+' R/(R-1) E1')
   axs[1].plot([x['tau'] for x in rr],[x['train_mse'] for x in rr],'o-',label=method)
  grid=np.linspace(.35,1.05,500);axs[0].plot(grid,[theory(t,LAM,.01,.5,.3)[sp+'_E1'] for t in grid],'k:',label='Asymptotic ridge lambda=3e-5')
  tt=[x for x in th if x['split']==sp];axs[1].plot([x['tau'] for x in tt],[x['training_MSE_cavity_derived'] for x in tt],'k:',label='Cavity-derived train MSE')
  axs[0].set_ylabel(sp.upper()+' E1 (unbiased estimator)');axs[1].set_ylabel('Training MSE');axs[1].set_yscale('log')
  for ax in axs:ax.set_xlabel('tau');ax.grid(alpha=.2);ax.legend(fontsize=7)
  f.suptitle('Same contexts | B=2,R=4 | full models at1.1M; ridge solved directly')
  for ext in ['png','pdf']:f.savefig(FIG/('comparison_'+sp+'.'+ext),dpi=150)
  plt.close(f)
 f,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained')
 for col,n in enumerate([450,630,900]):
  for method in ['baseline','l2_1e6']:
   rr=[x for x in agg if x['method']==method and x['n']==n and x['split']=='idg']
   for row,k in enumerate(['train_mse','E1','gradient_norm']):axs[row,col].plot([x['step'] for x in rr],[x[k] for x in rr],'o-',label=method);axs[row,col].set_ylabel(k);axs[row,col].set_xscale('log');axs[row,col].grid(alpha=.2);axs[row,col].legend(fontsize=7)
  axs[0,col].set_yscale('log');axs[0,col].set_title('tau='+str(n/900));axs[2,col].set_xlabel('Gradient updates')
 for ext in ['png','pdf']:f.savefig(FIG/('convergence.'+ext),dpi=150)
 plt.close(f)
 print('DONE',len(audit),'ridge solves',len(agg),'aggregate rows',flush=True)
if __name__=='__main__':main()
