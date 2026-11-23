"""Isolated, bounded diagnosis of exhausted affine n990 pool0 dataset2."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,hashlib
from pathlib import Path
import psutil
proc=psutil.Process();proc.cpu_affinity([2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/stationary_full_sweep_v4/scripts'))
import support as s
from scipy.optimize import minimize
from scipy.linalg import eigh
# Imported legacy modules set affinity; restore isolated CPU after imports.
proc.cpu_affinity([2])
np=s.np
s.LIMIT=s.JOB_LIMIT=float('inf')
OUT=ROOT/'runs/full_kqv_final_v1/affine_exhausted_diagnosis_20261123';OUT.mkdir(exist_ok=True)
SRC=s.RUN/'recovery4h_20261117/n990_pool0_data2_seed301/round_006/latest.npz'
sha=hashlib.sha256(SRC.read_bytes()).hexdigest()
t=s.Task(990,0,2,'full');c=s.Conditional(t);v=s.load(SRC)['full_parameters'];x0=v[c.free].copy()
base,pp0=t.metrics(v[t.mask],0,0)
obj,g,vv,gg=c.evaluate(x0);h=s.pn.reduced_hessian(c,x0)
evals=eigh(h,eigvals_only=True,check_finite=False)
rng=np.random.default_rng(231123);d=rng.normal(size=len(x0));d/=np.linalg.norm(d)
checks=[]
for eps in [1e-3,5e-4,2.5e-4]:
 fd=(c.evaluate(x0+eps*d)[1]-c.evaluate(x0-eps*d)[1])/(2*eps)
 checks.append(float(np.linalg.norm(fd-h@d)/np.linalg.norm(h@d)))
record=dict(source=str(SRC),sha256=sha,cpu_affinity=[2],threads=1,baseline=base,conditional_objective=obj,conditional_gradient_norm=float(np.linalg.norm(gg[c.c])),free_gradient_norm=float(np.linalg.norm(gg[c.free])),hessian_min=float(evals[0]),hessian_max=float(evals[-1]),hessian_negative_count=int(np.sum(evals<-1e-10)),hessian_near_zero_count=int(np.sum(abs(evals)<1e-10)),hvp_relative_errors=checks,methods=[])
s.save_json(OUT/'diagnosis.json',record);print(json.dumps(record),flush=True)
assert min(checks)<1e-4
class Stop(Exception):pass
for method in ['L-BFGS-B','trust-krylov']:
 c=s.Conditional(t);start=time.monotonic();last=[x0.copy()];count=[0];hist=[]
 def fun(x):
  if time.monotonic()-start>120:raise Stop()
  return c.fun(x)
 def cb(x):
  last[0]=x.copy();count[0]+=1
  if count[0]%10==0:
   ob,gr,ve,gf=c.evaluate(x)
   hist.append(dict(seconds=time.monotonic()-start,iteration=count[0],objective=ob,gradient_relative=float(np.linalg.norm(gf)/(s.vp.LNN*np.linalg.norm(ve)))))
 opts=dict(maxiter=20000,gtol=1e-8)
 kw={}
 if method=='L-BFGS-B':opts.update(maxcor=30,maxls=40,ftol=1e-15,maxfun=100000)
 else:
  opts.update(initial_trust_radius=.1,max_trust_radius=10.)
  kw['hess']=lambda x:s.pn.reduced_hessian(c,x)/s.vp.LNN
 try:
  res=minimize(fun,x0.copy(),jac=True,method=method,callback=cb,options=opts,**kw);last[0]=res.x;reason=str(res.message)
 except Stop:reason='120 second diagnostic limit'
 elapsed=time.monotonic()-start
 ob,gr,ve,gf=c.evaluate(last[0]);rr,pp=t.metrics(ve[t.mask],count[0],elapsed,pp0)
 result=dict(method=method,reason=reason,**rr,objective_reduction_fraction=(base['objective']-rr['objective'])/base['objective'],certified=False)
 record['methods'].append(result)
 s.save_npz(OUT/(method+'_endpoint.npz'),full_parameters=ve,**pp)
 s.save_json(OUT/(method+'_history.json'),hist)
 s.save_json(OUT/'diagnosis.json',record);print(json.dumps(result),flush=True)
assert hashlib.sha256(SRC.read_bytes()).hexdigest()==sha
record['source_unchanged']=True;s.save_json(OUT/'diagnosis.json',record)
