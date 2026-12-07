"""Bounded optimization diagnostic: W=A@B, same H and effective ridge.
This is NOT the original full KQV model. No E1 inference from these six fits.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import time,json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from diagnose_reduced import ROOT,BASE,D,LAM,H,load,writecsv,save_json,save_npz,plt
OUT=ROOT/'results/tables/full_linear_factorized_control';FIG=ROOT/'results/figures/full_linear_factorized_control';RUN=ROOT/'runs/full_linear_factorized_control'
def unpack(v,d):return v[:d*d].reshape(d,d),v[d*d:].reshape(d,d+1)
def fun(v,M,b,c,d):
 a,z=unpack(v,d);p=(a@z).ravel();g=(2*(M@p-b)).reshape(d,d+1)
 return float(p@(M@p)-2*b@p+c),np.r_[ (g@z.T).ravel(),(a.T@g).ravel() ]
def validate():
 rng=np.random.default_rng(31);d=3;h=rng.normal(size=(12,12));y=rng.normal(size=12);la=3e-5/d
 M=h.T@h/12+la*np.eye(12);b=h.T@y/12;c=y@y/12;v=rng.normal(size=21);a,z=unpack(v,d);pp=(a@z).ravel()
 value,grad=fun(v,M,b,c,d);np.testing.assert_allclose(value,np.mean((h@pp-y)**2)+la*pp@pp,rtol=1e-13)
 worst=0.
 for _ in range(8):
  direction=rng.normal(size=len(v));direction/=np.linalg.norm(direction);eps=1e-5
  fd=(fun(v+eps*direction,M,b,c,d)[0]-fun(v-eps*direction,M,b,c,d)[0])/(2*eps)
  error=abs(fd-grad@direction)/max(1.,abs(fd));worst=max(worst,error);assert error<1e-7
 return worst
class BudgetExpired(Exception):pass
def main():
 for p in [OUT,FIG,RUN]:p.mkdir(parents=True,exist_ok=True)
 tests=validate();summary=[];history=[];global_start=time.monotonic();total_limit=600.
 for n in [450,630,900]:
  z=load(BASE/f'n{n}_pool0_data0/data.npz');train_hash=str(z['hash']);h=H(z);y=z['y'].astype(float);M=h.T@h/n+(LAM/D)*np.eye(h.shape[1]);b=h.T@y/n;c=y@y/n
  exact=cho_solve(cho_factor(M),b);star=float(np.mean((h@exact-y)**2)+(LAM/D)*exact@exact)
  exact_v=np.r_[np.eye(D).ravel(),exact];assert np.linalg.norm(fun(exact_v,M,b,c,D)[1])<1e-8
  evals={s:H(load(BASE/f'eval_pool0_{s}.npz')) for s in ['icl','idg']}
  for seed in [301,302]:
   f=RUN/f'n{n}_seed{seed}.npz';meta=RUN/f'n{n}_seed{seed}.json'
   if meta.exists():summary.append(json.loads(meta.read_text()));continue
   rng=np.random.default_rng(seed);v=np.r_[(np.eye(D)+.01*rng.normal(size=(D,D))).ravel(),(.01*rng.normal(size=(D,D+1))).ravel()]
   start=time.monotonic();last=[v.copy(),0];best=[float('inf'),v.copy()]
   def callback(x):
    last[0]=x.copy();last[1]+=1
    if last[1]%50==0:
     a,z=unpack(x,D);delta=(a@z).ravel()-exact;gap=float(delta@M@delta);history.append(dict(n=n,seed=seed,iteration=last[1],elapsed=time.monotonic()-start,objective_gap=gap))
     save_npz(RUN/f'n{n}_seed{seed}_latest.npz',parameters=x,iteration=last[1])
     save_json(RUN/'status.json',dict(state='running',n=n,seed=seed,iteration=last[1],objective_gap=gap))
    if time.monotonic()-start>90 or time.monotonic()-global_start>total_limit:raise BudgetExpired()
   reason='';result=None
   try:
    result=minimize(fun,v,args=(M,b,c,D),jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=5000,maxfun=15000,gtol=1e-10,ftol=1e-15,maxcor=20));v=result.x;reason=str(result.message)
   except BudgetExpired:v=last[0];reason='bounded_time_limit'
   a,z=unpack(v,D);p=(a@z).ravel();delta=p-exact;gap=float(delta@M@delta)
   rec=dict(n=n,tau=n/900,pool=0,dataset=0,init_seed=seed,iterations=last[1],seconds=time.monotonic()-start,stop_reason=reason,solver_success=bool(result.success) if result is not None else False,objective_gap=gap,relative_objective_gap=gap/star,gamma_relative_error=float(np.linalg.norm(delta)/np.linalg.norm(exact)),effective_gradient_norm=float(np.linalg.norm(2*(M@p-b))),factor_gradient_norm=float(np.linalg.norm(fun(v,M,b,c,D)[1])),train_mse=float(np.mean((h@p-y)**2)),ridge_train_mse=float(np.mean((h@exact-y)**2)),train_hash=train_hash)
   for sp,he in evals.items():rec[sp+'_prediction_rms_difference']=float(np.sqrt(np.mean((he@delta)**2)))
   save_npz(f,A=a,B=z,Gamma=p.reshape(D,D+1),ridge_Gamma=exact.reshape(D,D+1));save_json(meta,rec);summary.append(rec);print(n,seed,rec['iterations'],rec['relative_objective_gap'],rec['gamma_relative_error'],reason,flush=True)
 writecsv(OUT/'fits.csv',summary)
 if history:writecsv(OUT/'history.csv',history)
 save_json(OUT/'validation.json',dict(directional_gradient_relative_error=tests,identity_factor_represents_exact_ridge=True,models=len(summary),total_seconds=time.monotonic()-global_start,method='Full-batch float64 L-BFGS-B on W=A@B, exact effective-reduced linear attention; not same optimizer or architecture as original full model. Max90s/fit,600s total. No ensemble E1 estimate.'))
 if history:
  f,ax=plt.subplots(figsize=(8,5),layout='constrained')
  for n in [450,630,900]:
   for seed in [301,302]:
    rr=[r for r in history if r['n']==n and r['seed']==seed]
    ax.semilogy([r['iteration'] for r in rr],[r['objective_gap'] for r in rr],label=f'tau={n/900}, init={seed}')
  ax.set(xlabel='L-BFGS iterations',ylabel='Objective gap to exact ridge',title='Controlled factorization: same H and effective-reduced linear attention');ax.grid(alpha=.2);ax.legend(fontsize=8)
  for ext in ['png','pdf']:f.savefig(FIG/('objective_gap.'+ext),dpi=150)
  plt.close(f)
 save_json(RUN/'status.json',dict(state='complete',models=len(summary),note='Complete bounded diagnostic, not a convergence guarantee.'))
if __name__=='__main__':main()
