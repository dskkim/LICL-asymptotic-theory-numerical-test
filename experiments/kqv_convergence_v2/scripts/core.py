"""Exact constrained K,Q,V factors, same cached H and reduced linear attention as v1.
No direct optimum is used in initialization or optimizer updates.
"""
import os,sys,json,time,csv,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import psutil
psutil.Process().cpu_affinity([6,7])
import numpy as np
from scipy.linalg import cholesky,solve_triangular,cho_factor,cho_solve
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'experiments/full_linear_fig5a/src'),str(ROOT/'src'),str(ROOT/'experiments/full_linear_fig5a/scripts')]
import jax,jax.numpy as jnp,optax
jax.config.update('jax_enable_x64',True)
from model import original,decomposition
from main_support import save_json,save_npz,atomic,fingerprint
from diagnose_reduced import H,load
D=30;ELL=3270;LAM=3e-5;P=930;NF=1890
RUN=ROOT/'runs/kqv_convergence_v2'

def unpack(v):return v[:900].reshape(30,30),v[900:1830].reshape(31,30),v[1830:1860],v[1860:]
def initial(seed=301):
 p=original(D).init(jax.random.key(seed),jnp.zeros((1,2,31),dtype=jnp.float32))['params'];a=p['LinearSelfAttentionBlock_0'];return np.r_[np.asarray(a['query']['kernel'][:D]).ravel(),np.asarray(a['key']['kernel']).ravel(),np.asarray(a['value']['kernel'][-1]),np.asarray(p['Dense_0']['kernel']).ravel()].astype(float)
def rla_weights(v):
 q,k,vv,r=unpack(v);return (ELL/np.sqrt(D)*(vv@r)*(q@k.T)/np.r_[np.full(D,D),1]).ravel()
def rla_weights_jax(v):
 q=v[:900].reshape(30,30);k=v[900:1830].reshape(31,30);return (ELL/jnp.sqrt(D)*(v[1830:1860]@v[1860:])*(q@k.T)/jnp.array([D]*D+[1])).ravel()
def jacobian(v):
 q,k,vv,r=unpack(v);cc=ELL/np.sqrt(D);ss=vv@r;sc=1/np.r_[np.full(D,D),1];j=np.zeros((P,NF))
 for i in range(D):j[i*31:(i+1)*31,i*30:(i+1)*30]=cc*ss*sc[:,None]*k
 for col in range(31):j[np.arange(D)*31+col,900+col*30:900+(col+1)*30]=cc*ss*sc[col]*q
 base=(cc*(q@k.T)*sc).ravel();j[:,1830:1860]=base[:,None]*r;j[:,1860:]=base[:,None]*vv
 return j

def pullback(v,g):
 q,k,vv,r=unpack(v);cc=ELL/np.sqrt(D);ss=vv@r;sc=1/np.r_[np.full(D,D),1];gg=g.reshape(D,31);gt=cc*ss*gg*sc;gs=cc*np.sum(gg*(q@k.T)*sc)
 return np.r_[(gt@k).ravel(),(gt.T@q).ravel(),gs*r,gs*vv]

class Task:
 def __init__(self,n=630,pool=0,dataset=0):
  self.n=n;self.pool=pool;self.dataset=dataset;self.name=f'n{n}_pool{pool}_data{dataset}';base=ROOT/'runs/full_linear_fig5a_main_v1';z=load(base/self.name/'data.npz');self.hash=str(z['hash']);assert self.hash==fingerprint(tuple(z[k] for k in ['G','q','y']))
  self.h=H(z);self.y=z['y'].astype(float);self.M=self.h.T@self.h/n+LAM/D*np.eye(P);self.b=self.h.T@self.y/n;self.c=float(self.y@self.y/n);self.R=cholesky(self.M,lower=False);self.target=solve_triangular(self.R.T,self.b,lower=True)
  # Reference is diagnostic only. Optimizers receive R,target or M,b,c from data.
  path=ROOT/'runs/full_linear_reduced_diagnostic'/(self.name+'.npz')
  if not path.exists():path=ROOT/'runs/full_linear_reduced_nine'/(self.name+'.npz')
  if path.exists():ref=load(path);assert str(ref['train_hash'])==self.hash;self.ref=ref['Gamma'].ravel()
  else:self.ref=cho_solve((self.R,False),self.b)
  self.star=float(np.mean((self.h@self.ref-self.y)**2)+LAM/D*(self.ref@self.ref));self.eps_scale=1e-12*max(self.c,np.finfo(float).tiny);self.ev={}
  for sp in ['icl','idg']:
   z=load(base/f'eval_pool{pool}_{sp}.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']));hh=H(z);self.ev[sp]=(hh,z['y'].astype(float),hh@self.ref,str(z['hash']))
 def fun(self,v):
  p=rla_weights(v);res=self.R@p-self.target;g=2*self.R.T@res
  return float(res@res),pullback(v,g)
 def metrics(self,v,iteration,seconds):
  p=rla_weights(v);de=p-self.ref;gap=float(de@self.M@de);g=2*(self.M@p-self.b);fg=pullback(v,g);norms={}
  for name,a,gg in zip(['Q','K','V_y','readout'],unpack(v),unpack(fg)):norms[name+'_norm']=float(np.linalg.norm(a));norms[name+'_gradient_norm']=float(np.linalg.norm(gg))
  rec=dict(iteration=int(iteration),seconds=float(seconds),objective=float(np.mean((self.h@p-self.y)**2)+LAM/D*(p@p)),objective_star=self.star,epsilon_scale=self.eps_scale,relative_objective_gap=gap/max(abs(self.star),self.eps_scale),gamma_relative_error=float(np.linalg.norm(de)/np.linalg.norm(self.ref)),effective_gradient_norm=float(np.linalg.norm(g)),factor_gradient_norm=float(np.linalg.norm(fg)),train_mse=float(np.mean((self.h@p-self.y)**2)),**norms)
  for sp,(hh,y,ref,_) in self.ev.items():rec[sp+'_prediction_RMS']=float(np.sqrt(np.mean((hh@de)**2)));rec[sp+'_prediction_relative_RMS']=rec[sp+'_prediction_RMS']/max(np.sqrt(np.mean(ref**2)),np.sqrt(np.mean(y**2)),1e-12)
  return rec
 def passed(self,r):return bool(r['relative_objective_gap']<1e-8 and r['gamma_relative_error']<1e-5 and max(r['icl_prediction_relative_RMS'],r['idg_prediction_relative_RMS'])<1e-5)
 def save(self,jd,v,hist,reason,**extra):
  jd.mkdir(parents=True,exist_ok=True);p=rla_weights(v);save_npz(jd/'latest.npz',parameters=v,Gamma=p,**extra);save_json(jd/'history.json',hist)
  save_json(jd/'status.json',dict(reason=reason,converged=self.passed(hist[-1]),train_hash=self.hash,n=self.n,pool=self.pool,dataset=self.dataset,**hist[-1]))
  if reason!='running':save_npz(jd/'predictions.npz',icl=self.ev['icl'][0]@p,idg=self.ev['idg'][0]@p,train_hash=self.hash,icl_hash=self.ev['icl'][3],idg_hash=self.ev['idg'][3])

def lm(task,seed,jd,maxiter=500):
 jd=Path(jd)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return json.loads((jd/'status.json').read_text())
 v=initial(seed);hist=[];mu=None;nu=2.;offset=0.;first=0
 if (jd/'latest.npz').exists():
  z=load(jd/'latest.npz');v=z['parameters'];mu=float(z['mu']);nu=float(z['nu']);hist=json.loads((jd/'history.json').read_text());offset=hist[-1]['seconds'];first=hist[-1]['iteration']
 start=time.monotonic()
 if not hist:hist=[task.metrics(v,0,0.)]
 accepted=0;rejected=0;reason='iteration_safeguard'
 for it in range(first+1,maxiter+1):
  p=rla_weights(v);res=task.R@p-task.target;j=jacobian(v);jr=task.R@j;gram=jr@jr.T;diag=float(np.max(np.diag(gram)))
  if mu is None:mu=1e-3*diag
  accepted_now=False
  for trial in range(30):
   try:u=cho_solve(cho_factor(gram+mu*np.eye(P)),res)
   except np.linalg.LinAlgError:mu=max(mu*10,1e-10*diag);continue
   delta=-jr.T@u;candidate=v+delta;newres=task.R@rla_weights(candidate)-task.target;pred=float(res@res-np.linalg.norm(res+jr@delta)**2);actual=float(res@res-newres@newres);rho=actual/pred if pred>0 else -1.
   if actual>0 and rho>1e-4 and np.all(np.isfinite(candidate)):
    v=candidate;mu*=max(1/3,1-(2*rho-1)**3);mu=max(mu,1e-30);nu=2.;accepted+=1;accepted_now=True;break
   mu*=nu;nu=min(nu*2,1e8);rejected+=1
  rec=task.metrics(v,it,offset+time.monotonic()-start);rec.update(damping=mu,accepted_steps=accepted,rejected_trials=rejected);hist.append(rec);task.save(jd,v,hist,'running',mu=mu,nu=nu)
  if task.passed(rec):reason='converged';break
  if not accepted_now:reason='no_acceptable_step';break
  if it%10==0:print(jd.name,it,rec['relative_objective_gap'],rec['gamma_relative_error'],flush=True)
 task.save(jd,v,hist,reason,mu=mu,nu=nu);print('FINISH',jd.name,reason,hist[-1],flush=True);return json.loads((jd/'status.json').read_text())

if __name__=='__main__':
 RUN.mkdir(parents=True,exist_ok=True);task=Task();v=initial();j=jacobian(v);jj=np.asarray(jax.jacfwd(rla_weights_jax)(jnp.array(v)));np.testing.assert_allclose(j,jj,rtol=1e-11,atol=1e-10);val,g=task.fun(v)
 ga=np.asarray(jax.grad(lambda z:jnp.sum((jnp.array(task.R)@rla_weights_jax(z)-jnp.array(task.target))**2))(jnp.array(v)));np.testing.assert_allclose(g,ga,rtol=1e-9,atol=1e-8)
 save_json(RUN/'validation.json',dict(jacobian_max_error=float(np.max(abs(j-jj))),gradient_relative_error=float(np.linalg.norm(g-ga)/np.linalg.norm(ga)),reference_not_used_in_updates=True))
 lm(task,301,RUN/'A_lm_seed301')