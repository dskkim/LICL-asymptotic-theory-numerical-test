"""Isolated configurable study using canonical kernels; import never launches jobs."""
from pathlib import Path
import json,time,os,hashlib,traceback,subprocess,sys
import numpy as np
from scipy.optimize import minimize
from licl.training.data.cache import cached_data
from licl.runtime.storage import save_json,save_npz,fingerprint
from licl.runtime.locking import lock
from licl.model.affine import pred as affine_predict
from licl.model.bias_free import predict as bias_predict
from licl.model.reduced_linear_attention import features_from_gram,ridge_cholesky
from licl.training.optimization.variable_projection import Conditional
from licl.training.optimization.schur import reduced_hessian
from licl.training.optimization.bias_free import Curvature
from licl.training.optimization.ridge_block import ridge_block_solve

def normalize_config(config):
    if "models" not in config:
        return config
    return dict(config, models=[normalize_model(m) for m in config["models"]])

def normalize_model(name):
    return "reduced_linear_attention" if name == "Gamma_ridge" else name

class Stop(Exception):pass
class Study:
 def __init__(self,root,config):
  self.root=Path(root);self.config_path=Path(config);self.c=json.loads(self.config_path.read_text());self.run=self.root/'runs'/self.c['run_id'];self.run.mkdir(exist_ok=True,parents=True)
  old=self.run/'config.json'
  stored=json.loads(old.read_text()) if old.exists() else self.c
  if normalize_config(stored)!=normalize_config(self.c):
   raise AssertionError("Never change an existing run configuration")
  if not old.exists():save_json(old,self.c)
  self.hash=hashlib.sha256(json.dumps(stored,sort_keys=True).encode()).hexdigest()
  self.c=normalize_config(self.c)
 def write_status(self,state,**kw):save_json(self.run/'status.json',dict(state=state,pid=os.getpid(),updated=time.time(),**kw))
 def load(self,p):
  with np.load(p) as z:return {k:z[k] for k in z.files}
 def inputs(self,n,b,r):
  c=self.c;pool=np.random.default_rng(c['pool_seed_base']+b).normal(size=(c['k'],c['d']))
  with lock(self.run/'data.lock'):
   path=self.run/'data'/f'n{n}_pool{b}_data{r}.npz';seed=c['dataset_seed_base']+10000*b+100*n+r;cached_data(path,n,seed,pool,c);z=self.load(path)
   ev={}
   for sp in ['icl','idg']:
    p=self.run/'data'/f'eval_pool{b}_{sp}.npz';cached_data(p,c['evaluation_M'],c[sp+'_seed_base']+b,None if sp=='icl' else pool,c);ev[sp]=self.load(p)
  return z,ev
 def key(self,n,b,r):return f'n{n}_pool{b}_data{r}'
 def meta(self,n,b,r,z,ev):return dict(config_hash=self.hash,n=n,tau=n/900,pool=b,dataset=r,train_hash=str(z['hash']),eval_hashes={k:str(v['hash']) for k,v in ev.items()})
 def init_affine(self):
  dest=self.run/'initialization_affine.npz'
  if not dest.exists():
   src=self.root/'data/affine_init301.npz'
   import shutil
   shutil.copy2(src,dest);save_json(self.run/'initialization_source.json',dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),seed=self.c['init_seed']))
  return self.load(dest)['parameters']
 def setup(self,model,z):
  G=z['G'].astype(float);q=z['q'].astype(float);y=z['y'].astype(float)
  if model=='affine_full':
   t=type('Task',(),{})();t.G=G;t.q=q;t.y=y;t.n=len(y);t.mask=np.ones(2911,bool)
   opt=Conditional(t,scale=self.c['affine_scale'],lam=self.c['lambda_nn']);x=self.init_affine()[opt.free]
  else:
   opt=Curvature(G[:,:31,:31],q[:,:31],y,self.c['bias_free_scale'],self.c['lambda_nn']);rng=np.random.default_rng(self.c['init_seed']);Q=rng.normal(size=(31,31))/np.sqrt(31);K=rng.normal(size=(31,31))/np.sqrt(31);Q[-1]=0;x=np.r_[Q.ravel(),K.ravel()]
  return opt,x
 def metrics(self,model,opt,x,z,ev):
  a=opt.evaluate(x);lam=self.c['lambda_nn']
  if model=='affine_full':
   v=a[2];g=a[3];norm=np.linalg.norm(v)
   def predict(e):return affine_predict(v,e['G'].astype(float),e['q'].astype(float),scale=self.c['affine_scale'])
   params=dict(full_parameters=v)
  else:
   Q,K,v,g=a[2:];norm=np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v)
   def predict(e):return bias_predict(Q,K,v,e['G'][:,:31,:31].astype(float),e['q'][:,:31].astype(float),self.c['bias_free_scale'])
   V=np.zeros((31,31));V[-1]=v;params=dict(Q=Q,K=K,V=V)
  pp={sp:predict(e) for sp,e in ev.items()};m=dict(objective=float(a[0]),train_mse=float(np.mean((predict(z)-z['y'])**2)),gradient_norm=float(np.linalg.norm(g)),gradient_relative=float(np.linalg.norm(g)/max(lam*norm,1e-12)),parameter_norm=float(norm),**{sp+'_EQ':float(np.mean((pp[sp]-ev[sp]['y'])**2)) for sp in ev})
  return m,pp,params
 def fit(self,model,z,ev,x,out,seconds):
  out.mkdir(parents=True,exist_ok=True);opt,_=self.setup(model,z);checkpoint=out/'latest.npz'
  if checkpoint.exists():x=self.load(checkpoint)['x']
  start=time.monotonic();end=start+seconds;count=0;last=x.copy();last_save=0.;history=[]
  prior_history=out/'history.json'
  if prior_history.exists():
   archived=out/f'history_{time.time_ns()}.json';prior_history.replace(archived)
  def check():
   if (self.run/'PAUSE_REQUESTED').exists():raise Stop('paused')
   if time.monotonic()>=end:raise Stop('phase_budget')
   if hasattr(self,'job_end') and time.monotonic()>=self.job_end:raise Stop('job_budget')
  def snap(xx,label):
   nonlocal last_save
   m,pp,params=self.metrics(model,opt,xx,z,ev);m.update(phase=label,iterations=count,seconds=time.monotonic()-start,updated=time.time());history.append(m)
   save_npz(checkpoint,x=xx,**params,config_hash=self.hash,train_hash=z['hash']);save_npz(out/'predictions.npz',**pp,train_hash=z['hash'],**{sp+'_hash':ev[sp]['hash'] for sp in ev})
   if hasattr(self,'budget_path'):save_json(self.budget_path,dict(active_seconds_used=self.budget_prior+time.monotonic()-self.budget_start,updated=time.time()))
   save_json(out/'history.json',history);save_json(out/'status.json',m);last_save=time.monotonic();return m,pp
  initial,_=snap(x,'initial');reason='phase_budget';methods=getattr(self,'fit_methods',('L-BFGS-B','trust-krylov'))
  try:
   for cycle in range(30):
    method=methods[cycle % len(methods)]
    check();phase_end=min(end,time.monotonic()+60)
    def fun(xx):check();return opt.fun(xx)
    def cb(xx):
     nonlocal last,count
     last=xx.copy();count+=1
     if time.monotonic()-last_save>20:snap(last,method)
     if time.monotonic()>=phase_end:raise Stop('optimizer_slice')
    kw={};options=dict(maxiter=200000,maxfun=1000000,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8)
    if method in ('trust-krylov','damped-newton'):
     options=dict(maxiter=10000,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.)
     kw={'hess':lambda xx:reduced_hessian(opt,xx)/opt.lam} if model=='affine_full' else {'hessp':opt.hp}
    algorithm=method
    if method=='damped-newton':
     from licl.training.optimization.damped_newton import damped_newton
     algorithm=damped_newton
    try:
     res=minimize(fun,last,jac=True,method=algorithm,callback=cb,options=options,**kw);last=res.x.copy()
    except Stop:
     if (self.run/'PAUSE_REQUESTED').exists():raise
    m,_=snap(last,method)
    if m['gradient_relative']<1e-4:reason='gradient_candidate';break
    if model=='theory_full':
     for j in range(20):
      check();ob,_,Q,K,v,_=opt.evaluate(last);M=Q@K.T;u,sv,vt=np.linalg.svd(M,full_matrices=False);nuc=sv.sum();nv=v@v
      if nuc>0 and nv>0:
       scale=(nv/nuc)**(1/3);trial=np.r_[(u*np.sqrt(scale*sv)).ravel(),(vt.T*np.sqrt(scale*sv)).ravel()]
       if opt.evaluate(trial)[0]<=ob:last=trial
      ob,_,Q,K,v,_=opt.evaluate(last);right=opt.G@v;fac=opt.c;a=len(opt.y)*opt.lam/2
      Qn=ridge_block_solve((fac*opt.q[:,:,None]*(right@K)[:,None,:]).reshape(len(opt.y),-1),opt.y,a).reshape(31,31)
      Kn=ridge_block_solve((fac*right[:,:,None]*(opt.q@Qn)[:,None,:]).reshape(len(opt.y),-1),opt.y,a).reshape(31,31)
      trial=np.r_[Qn.ravel(),Kn.ravel()];assert opt.evaluate(trial)[0]<=ob+1e-12*max(ob,1e-12);last=trial;count+=1
      if time.monotonic()-last_save>20:snap(last,'block_svd')
     m,_=snap(last,'block_svd')
     if m['gradient_relative']<1e-4:reason='gradient_candidate';break
  except Stop as e:reason=str(e)
  m,pp=snap(last,'end');save_json(out/'outcome.json',dict(reason=reason,elapsed=time.monotonic()-start,initial_objective=initial['objective'],**m));return last,m,pp,time.monotonic()-start
 def ridge(self,n,b,r,z,ev):
  out=self.run/'reduced_linear_attention'/self.key(n,b,r);out.mkdir(parents=True,exist_ok=True)
  if (out/'accepted.json').exists():return json.loads((out/'accepted.json').read_text())
  start=time.monotonic();H=features_from_gram(z,self.c['d'],self.c['ell']);coef=ridge_cholesky(H,z['y'],self.c['d'],self.c['lambda_theory']);a=n*self.c['lambda_theory']/self.c['d'];res=float(np.linalg.norm(H.T@(H@coef-z['y'])+a*coef)/max(np.linalg.norm(H.T@z['y']),1e-12));assert res<1e-8
  pp={sp:features_from_gram(e,self.c['d'],self.c['ell'])@coef for sp,e in ev.items()};save_npz(out/'predictions.npz',rla_weights=coef,Gamma=coef,**pp,train_hash=z['hash'],**{sp+'_hash':ev[sp]['hash'] for sp in ev});rec=dict(**self.meta(n,b,r,z,ev),certified=True,normal_residual=res,train_mse=float(np.mean((H@coef-z['y'])**2)),elapsed=time.monotonic()-start);save_json(out/'accepted.json',rec);return rec
 def job(self,model,n,b,r,seconds):
  model=normalize_model(model)
  out=self.run/model/self.key(n,b,r);out.mkdir(parents=True,exist_ok=True)
  if (out/'accepted.json').exists():return json.loads((out/'accepted.json').read_text())
  begin=time.monotonic();self.budget_start=begin;self.budget_path=out/'budget.json';self.budget_prior=json.loads(self.budget_path.read_text()).get('active_seconds_used',0) if self.budget_path.exists() else 0
  gate_path=self.run/'pilot_gate.json'
  wall_left=float('inf')
  if gate_path.exists():
   gate=json.loads(gate_path.read_text());deadline=gate.get('main_deadline')
   if deadline is not None:wall_left=max(0.,deadline-time.time())
  self.job_end=begin+max(0.,min(self.c['recovery_cap_seconds']-self.budget_prior,wall_left))
  z,ev=self.inputs(n,b,r)
  if model=='reduced_linear_attention':return self.ridge(n,b,r,z,ev)
  opt,x=self.setup(model,z);cp=out/'baseline/latest.npz'
  if model=='theory_full' and not cp.exists():
   from licl.training.optimization.q_first import initialize_q_first
   initialize_q_first(opt,x,out,z,self.hash)
  if cp.exists():x=self.load(cp)['x']
  x,m,pp,elapsed=self.fit(model,z,ev,x,out/'baseline',min(seconds,max(0.,self.job_end-time.monotonic())) );checks=[]
  if m['gradient_relative']<self.c['gradient_relative'] and not (self.run/'PAUSE_REQUESTED').exists():
   for j in range(2):
    if self.job_end-time.monotonic()<1:break
    rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(x));dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
    # Certificate tied to exact baseline. Never resume perturbations from a different baseline.
    ph=hashlib.sha256(x.tobytes()).hexdigest()[:16];_,cr,cp,sec=self.fit(model,z,ev,x+dx,out/f'certificate_{ph}'/f'perturb{j}',min(self.c['certificate_seconds'],max(0.,self.job_end-time.monotonic())))
    checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-m['objective'])/max(abs(m['objective']),1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pp[sp])**2))) for sp in ev},seconds=sec))
  passed=m['gradient_relative']<1e-3 and len(checks)==2 and all(q['gradient_relative']<1e-3 and q['objective_relative_difference']<1e-7 and max(q['idg_RMS'],q['icl_RMS'])<1e-3 for q in checks)
  result=dict(**self.meta(n,b,r,z,ev),**m,checks=checks,certified=passed,strict_pass=passed and all(max(q['idg_RMS'],q['icl_RMS'])<1e-5 for q in checks),job_wall_seconds=time.monotonic()-begin,optimizer_seconds=elapsed,source=str(out/'baseline'),predictions=str(out/'baseline/predictions.npz'))
  save_json(self.budget_path,dict(active_seconds_used=self.budget_prior+time.monotonic()-begin,updated=time.time()))
  save_json(out/'result.json',result)
  if passed:save_json(out/'accepted.json',result)
  return result
