"""Bias-free Eq.(3)-(4) full KQV pilot; no Gamma optimum in training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import time,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/theory_full_kqv_control_v1';RUN.mkdir(parents=True,exist_ok=True)
D=30;ELL=3270;LAM=1e-6

def replace_retry(src,dst):
 for attempt in range(100):
  try:os.replace(src,dst);return
  except PermissionError:
   if attempt==99:raise
   time.sleep(.05)

def save(name,obj):
 p=RUN/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));replace_retry(tmp,p)
def npz(name,**kw):
 p=RUN/name;p.parent.mkdir(parents=True,exist_ok=True)
 with open(str(p)+'.tmp','wb') as f:np.savez(f,**kw)
 replace_retry(str(p)+'.tmp',p)
def load(p):
 with np.load(p) as z:return {k:z[k] for k in z.files}
def fingerprint(arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
 return h.hexdigest()
def predict(Q,K,v,G,q,c):return c*np.sum((q@Q@K.T)*np.einsum('nij,j->ni',G,v),axis=1)
def full_grad(Q,K,v,G,q,y,c,lam):
 r=predict(Q,K,v,G,q,c)-y;n=len(y);left=q@Q;right=G@v
 gq=2*c/n*q.T@(r[:,None]*(right@K))+lam*Q
 gk=2*c/n*right.T@(r[:,None]*left)+lam*K
 F=c*np.einsum('nij,nj->ni',G,left@K.T)
 gv=2/n*F.T@r+lam*v
 obj=float(np.mean(r*r)+lam/2*(np.sum(Q*Q)+np.sum(K*K)+v@v))
 return obj,np.r_[gq.ravel(),gk.ravel(),gv]
class ConditionalValue:
 def __init__(self,G,q,y,c,lam):self.G=G;self.q=q;self.y=y;self.c=c;self.lam=lam;self.m=q.shape[1];self.cache=None
 def evaluate(self,x):
  if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1:]
  m=self.m;Q=x[:m*m].reshape(m,m);K=x[m*m:].reshape(m,m)
  F=self.c*np.einsum('nij,nj->ni',self.G,self.q@Q@K.T)
  v=cho_solve(cho_factor(F.T@F+len(self.y)*self.lam/2*np.eye(m)),F.T@self.y)
  obj,g=full_grad(Q,K,v,self.G,self.q,self.y,self.c,self.lam)
  self.cache=(x.copy(),obj,g[:2*m*m],Q,K,v,g)
  return self.cache[1:]
 def fun(self,x):a=self.evaluate(x);return a[0]/self.lam,a[1]/self.lam

def validate():
 rng=np.random.default_rng(772);d=3;m=4;ell=5;N=6
 Z=rng.normal(size=(N,m,ell+1));Z[:,-1,-1]=0
 Q=rng.normal(size=(m,m));K=rng.normal(size=(m,m));V=rng.normal(size=(m,m))
 G=Z@Z.transpose(0,2,1)/(ell+1);q=Z[:,:,-1];c=(ell+1)/ell
 literal=np.stack([z+V@z@(K.T@z).T@(Q.T@z)/ell for z in Z])[:,-1,-1]
 np.testing.assert_allclose(predict(Q,K,V[-1],G,q,c),literal,atol=1e-12)
 y=rng.normal(size=N);v=V[-1];theta=np.r_[Q.ravel(),K.ravel(),v];val,g=full_grad(Q,K,v,G,q,y,c,.01);errs=[]
 for _ in range(5):
  z=rng.normal(size=len(theta));z/=np.linalg.norm(z);eps=1e-5
  def f(t):return full_grad(t[:16].reshape(4,4),t[16:32].reshape(4,4),t[32:],G,q,y,c,.01)[0]
  fd=(f(theta+eps*z)-f(theta-eps*z))/(2*eps);errs.append(abs(fd-g@z)/max(1,abs(fd)))
 opt=ConditionalValue(G,q,y,c,.01);x=theta[:32];errs2=[]
 for _ in range(5):
  z=rng.normal(size=32);z/=np.linalg.norm(z);eps=1e-5
  fd=(opt.fun(x+eps*z)[0]-opt.fun(x-eps*z)[0])/(2*eps);exact=opt.fun(x)[1]@z;errs2.append(abs(fd-exact)/max(1,abs(fd)))
 assert max(errs+errs2)<1e-6
 save('validation.json',dict(forward_max=float(np.max(abs(literal-predict(Q,K,v,G,q,c)))),full_gradient_errors=errs,conditional_gradient_errors=errs2,unused_V_rows='Only last row affects selected output; other rows have unique zero optimum under factor L2. No constraint on last-row input components.'))

def main():
 import psutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 validate()
 data=ROOT/'runs/full_linear_fig5a_main_v1';z=load(data/'n630_pool0_data0/data.npz');assert str(z['hash'])==fingerprint([z[k] for k in ['G','q','y']])
 G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float);c=(ELL+1)/ELL
 ev={}
 for sp in ['icl','idg']:
  a=load(data/f'eval_pool0_{sp}.npz');assert str(a['hash'])==fingerprint([a[k] for k in ['G','q','y']]);ev[sp]=a
 save('config.json',dict(d=D,k=15,ell=ELL,n=630,tau=.7,pool=0,dataset=0,seed=301,lambda_nn=LAM,normalization='MSE + lambda_nn/2*(||Q||^2+||K||^2+||V||^2)',hidden=31,bias=False,readout='fixed e_(d+1)',attention_scaling='1/ell',full_parameter_count=2883,stored_QK_plus_V_lastrow=1953,optimizer='conditional exact V-last-row solve + L-BFGS-B',initialization='independent Normal(0,1/sqrt(31)) Q,K from seed301; query-label Q row and unused V rows at analytic zero optimum; not matched to affine 30-hidden initialization',train_hash=str(z['hash']),eval_hashes={sp:str(a['hash']) for sp,a in ev.items()},pilot_budget_seconds=240,perturbation_budget_seconds=90,cpus=[6,7]))
 rng=np.random.default_rng(301);Q=rng.normal(size=(31,31))/np.sqrt(31);K=rng.normal(size=(31,31))/np.sqrt(31);Q[-1]=0;x=np.r_[Q.ravel(),K.ravel()]
 if (RUN/'latest.npz').exists():x=load(RUN/'latest.npz')['x']
 opt=ConditionalValue(G,q,y,c,LAM);history=[];start=time.monotonic();lastpred=None;steps=0
 class Stop(Exception):pass
 def snapshot(xx,label):
  nonlocal lastpred
  obj,gg,Q,K,v,g=opt.evaluate(xx);preds={sp:predict(Q,K,v,a['G'][:,:31,:31].astype(float),a['q'][:,:31].astype(float),c) for sp,a in ev.items()}
  norm=np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v);rec=dict(iteration=steps,seconds=time.monotonic()-start,objective=obj,train_mse=float(np.mean((predict(Q,K,v,G,q,c)-y)**2)),gradient_relative=float(np.linalg.norm(g)/max(LAM*norm,1e-12)),gradient_norm=float(np.linalg.norm(g)),state=label)
  for sp in ev:
   rec[sp+'_MSE']=float(np.mean((preds[sp]-ev[sp]['y'])**2));rec[sp+'_prediction_RMS_drift']=None if lastpred is None else float(np.sqrt(np.mean((preds[sp]-lastpred[sp])**2)))
  if history and history[-1]['iteration']==steps:
   for sp in ev:rec[sp+'_prediction_RMS_drift']=history[-1][sp+'_prediction_RMS_drift']
  lastpred=preds;history.append(rec);V=np.zeros((31,31));V[-1]=v
  npz('latest.npz',Q=Q,K=K,V=V,x=xx,train_hash=z['hash'],**preds);save('history.json',history);save('status.json',dict(pid=os.getpid(),updated=time.time(),**rec));print(label,steps,rec['seconds'],obj,rec['gradient_relative'],flush=True)
 def cb(xx):
  nonlocal steps
  steps+=1
  if steps%100==0:snapshot(xx,'running')
  if time.monotonic()-start>240:raise Stop()
 snapshot(x,'initial')
 try:
  result=minimize(opt.fun,x,jac=True,method='L-BFGS-B',callback=cb,options=dict(maxiter=30000,maxfun=150000,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8));snapshot(result.x,'optimizer_stopped');reason=str(result.message)
 except Stop:reason='pilot_time_limit';snapshot(opt.cache[0],'pilot_budget_reached')
 base=load(RUN/'latest.npz');x0=base['x'];baseobj=opt.evaluate(x0)[0];checks=[]
 if history[-1]['gradient_relative']<1e-3:
  for j in range(2):
   rr=np.random.default_rng(991201+j);dx=rr.normal(size=len(x0));dx*=1e-3*np.linalg.norm(x0)/np.linalg.norm(dx);oo=ConditionalValue(G,q,y,c,LAM);st=time.monotonic();last=[x0+dx]
   def pcb(xx):
    last[0]=xx.copy()
    if time.monotonic()-st>90:raise Stop()
   try:res=minimize(oo.fun,last[0],jac=True,method='L-BFGS-B',callback=pcb,options=dict(maxiter=1500,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8));last[0]=res.x
   except Stop:pass
   ob,gg,Q,K,v,g=oo.evaluate(last[0]);preds={sp:predict(Q,K,v,a['G'][:,:31,:31].astype(float),a['q'][:,:31].astype(float),c) for sp,a in ev.items()}
   checks.append(dict(gradient_relative=float(np.linalg.norm(g)/max(LAM*np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v),1e-12)),objective_relative_difference=abs(ob-baseobj)/max(abs(baseobj),1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((preds[sp]-base[sp])**2))) for sp in ev}))
   V=np.zeros((31,31));V[-1]=v;npz(f'perturb{j}.npz',Q=Q,K=K,V=V,**preds)
 passed=len(checks)==2 and all(a['gradient_relative']<1e-3 and a['objective_relative_difference']<1e-7 and max(a['icl_RMS'],a['idg_RMS'])<1e-3 for a in checks)
 jd=ROOT/'runs/stationary_full_sweep_v4/jobs/n630_pool0_data0_seed301';old=json.loads((jd/'accepted.json').read_text());full=load(Path(old['source'])/'predictions.npz');ridge=load(jd/'ridge.npz')
 assert str(full['train_hash'])==str(ridge['train_hash'])==str(z['hash'])
 for sp in ev:assert str(full[sp+'_hash'])==str(ridge[sp+'_hash'])==str(ev[sp]['hash'])
 rows=[]
 for name,pr,train in [('theory_block',base,history[-1]['train_mse']),('affine_full',full,old['train_mse']),('Gamma_ridge',ridge,float(ridge['train_mse']))]:
  rows.append(dict(model=name,train_mse=train,**{sp+'_MSE':float(np.mean((pr[sp]-ev[sp]['y'])**2)) for sp in ev},**{sp+'_RMS_vs_Gamma':float(np.sqrt(np.mean((pr[sp]-ridge[sp])**2))) for sp in ev}))
 save('result.json',dict(certified=passed,reason=reason,checks=checks,elapsed_seconds=time.monotonic()-start,optimizer_iterations=steps,seconds_per_iteration=(history[-1]['seconds']/max(steps,1)),comparison=rows,note='Single dataset: E1 unavailable. Same factor L2 coefficient does not match effective regularization across scaling/parameterization. No convergence claim from small MSE alone.'))
 save('status.json',dict(state='pilot_complete',certified=passed,pid=os.getpid(),updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback;save('failure.json',dict(traceback=traceback.format_exc()));raise
