"""Exact conditional Q/readout-bias minimization; actual remaining K,V,r factors."""
from stationary_newton import *
from scipy.linalg import svd
from scipy.optimize import minimize

class Conditional:
 def __init__(self,t,fast=False):
  self.fast=fast;self.backend='svd';self.t=t;self.c=np.r_[np.arange(960)[t.mask[:960]],([2910] if t.mask[-1] else [])].astype(int);self.free=np.setdiff1d(np.flatnonzero(t.mask),self.c);self.cache=None;self.calls=0
 def evaluate(self,x):
  if self.cache is not None and np.array_equal(self.cache[0],x):return self.cache[1:]
  t=self.t;v=np.zeros(2911);v[self.free]=x;Q,K,V,r,b=unpack_full(v);right=np.einsum('nij,j->ni',t.G,V@r);F=(C*t.q[:,:,None]*(right@K)[:,None,:]).reshape(t.n,960)[:,t.mask[:960]]
  if t.mask[-1]:F=np.column_stack((F,np.ones(t.n)))
  if self.fast:
   M=F@F.T;a=t.n*LNN/2;cf=cho_factor(M+a*np.eye(t.n));alpha=cho_solve(cf,t.y)
   for _ in range(3):alpha+=cho_solve(cf,t.y-M@alpha-a*alpha)
   v[self.c]=F.T@alpha;f,J=pred(v,t.G,t.q,True);res=f-t.y;gg=2*J.T@res/t.n+LNN*v;den=max(LNN*np.linalg.norm(v),1e-12)
   if np.linalg.norm(gg[self.c])/den<5e-4 and np.linalg.norm(gg[self.free])/den>.05:
    obj=float(np.mean(res**2)+LNN/2*(v@v));self.backend='refined_dual';self.calls+=1;self.cache=(x.copy(),obj,gg[self.free],v,gg);return self.cache[1:]
  self.backend='svd'
  u,s,vt=svd(F,full_matrices=False,check_finite=False);v[self.c]=vt.T@((s/(s*s+t.n*LNN/2))*(u.T@t.y));f,J=pred(v,t.G,t.q,True);res=f-t.y;g=2*J.T@res/t.n+LNN*v;obj=float(np.mean(res**2)+LNN/2*(v@v));self.basis=(u,s,vt);self.calls+=1;self.cache=(x.copy(),obj,g[self.free],v,g)
  return self.cache[1:]
 def fun(self,x):
  obj,g,_,_=self.evaluate(x);return obj/LNN,g/LNN

def fit(variant='full',seed=301,maxiter=200,n=630,warm=None,tag='',cpus=(4,5),pool=0,dataset=0,fast=False,optimizer_gtol=1e-6,require_optimizer_gtol=False):
 import psutil
 psutil.Process().cpu_affinity(list(cpus));psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
 if fast:
  check=NEW/'fast_validation.json';assert check.exists() and json.loads(check.read_text()).get('passed'), 'Fast backend is not validated for production'
 t=FullTask(n,pool,dataset,variant);obj=Conditional(t,fast=fast);jd=NEW/(f'varpro{tag}_{variant}_n{n}_seed{seed}'+(f'_pool{pool}_data{dataset}' if pool or dataset else ''));jd.mkdir(parents=True,exist_ok=True);v,_=init_full(seed);v*=t.mask;hist=[];offset=0.;count=0;stable=0
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return
 if (jd/'latest.npz').exists():
  z=load(jd/'latest.npz');v=z['full_parameters'];hist=json.loads((jd/'history.json').read_text());count=int(z['iteration']);offset=float(z['seconds']);stable=int(z['stable'])
 elif warm:
  v=load(Path(warm)/'latest.npz')['full_parameters'];save_json(jd/'warm_start.json',dict(source=str(warm),note='learned factors, same objective'))
 if count>=maxiter:return
 x=v[obj.free];_,_,v,_=obj.evaluate(x);rec,pp=t.metrics(v[t.mask],count,offset)
 if not hist:hist=[rec]
 start=time.monotonic();first=count
 class Converged(Exception):pass
 def callback(xk):
  nonlocal count,stable,pp
  count+=1
  if count%5:return
  _,_,v,g=obj.evaluate(xk);rec,newpp=t.metrics(v[t.mask],count,offset+time.monotonic()-start,pp);drift=max(rec[s+'_prediction_change_RMS'] for s in ['icl','idg']);change=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12);stable=stable+1 if rec['gradient_relative_to_penalty']<1e-3 and drift<1e-5 and change<1e-7 and (not require_optimizer_gtol or np.max(np.abs(g[t.mask]))/LNN<=optimizer_gtol) else 0;rec.update(inner_gradient_norm=float(np.linalg.norm(g[obj.c])),objective_relative_change=change,stable_windows=stable,function_calls=obj.calls,conditional_backend=obj.backend);hist.append(rec);pp=newpp
  save_npz(jd/'latest.npz',full_parameters=v,iteration=count,seconds=rec['seconds'],stable=stable);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(state='running',converged=False,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec));save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('VARPRO',variant,'n',n,'pool',pool,'data',dataset,'seed',seed,count,rec['objective'],rec['gradient_relative_to_penalty'],drift,flush=True)
  if stable>=3:raise Converged()
 try:
  result=minimize(obj.fun,x,jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=maxiter-first,maxls=40,maxcor=30,gtol=optimizer_gtol,ftol=1e-15));_,_,v,g=obj.evaluate(result.x);reason=str(result.message);solver=dict(message=reason,success=bool(result.success),nit=int(result.nit),nfev=int(result.nfev))
 except Converged:
  v=obj.cache[3];reason='stationary_prediction_stable';solver=dict(message=reason)
 rec,newpp=t.metrics(v[t.mask],count,offset+time.monotonic()-start,pp);rec.update(stable_windows=stable,function_calls=obj.calls)
 if hist[-1]['iteration']==count:
  for sp in ['icl','idg']:rec[sp+'_prediction_change_RMS']=hist[-1][sp+'_prediction_change_RMS']
 save_npz(jd/'latest.npz',full_parameters=v,iteration=count,seconds=rec['seconds'],stable=stable);save_json(jd/'solver.json',solver);save_json(jd/'status.json',dict(state=reason,converged=stable>=3,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec));save_npz(jd/'predictions.npz',**newpp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('FINISH',variant,'n',n,'pool',pool,'data',dataset,'seed',seed,reason,rec,flush=True)

def validate():
 t=FullTask(630,0,0,'full');t.G=t.G[:12];t.q=t.q[:12];t.y=t.y[:12];t.n=12;c=Conditional(t);v,_=init_full();x=v[c.free];val,g=c.fun(x);rng=np.random.default_rng(928);errors=[]
 for j in range(3):
  z=rng.normal(size=len(x));z/=np.linalg.norm(z);eps=1e-4;fd=(c.fun(x+eps*z)[0]-c.fun(x-eps*z)[0])/(2*eps);exact=float(g@z);errors.append(abs(fd-exact)/max(1.,abs(exact)))
 assert max(errors)<1e-6,errors
 save_json(NEW/'varpro_validation.json',dict(passed=True,directional_gradient_errors=errors,objective_scaling='whole objective divided by lambda_NN; minimizer unchanged'))
if __name__=='__main__':validate()
