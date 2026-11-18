"""Read-only-source 120s matched trust comparison; fixed SPD curvature coordinates."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from support import *
import support as s
import relaxed_stage1 as old
from scipy.optimize import minimize
from scipy.linalg import eigh
BASE=RUN/'precondition_benchmark_20261118'
def main():
 import psutil
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True);s.LIMIT=s.JOB_LIMIT=float('inf')
 src=RUN/'recovery4h_20261117/n990_pool0_data2_seed301/round_006/latest.npz'
 sha=hashlib.sha256(src.read_bytes()).hexdigest();v0=load(src)['full_parameters'];t=Task(990,0,2,'full');c=Conditional(t);x0=v0[c.free]
 setup=time.monotonic();hh=pn.reduced_hessian(c,x0);ev,U=eigh(hh)
 floor=max(abs(ev))*1e-4
 # SPD metric, not a Hessian modification: objective and derivatives transformed exactly.
 S=(U*(1/np.sqrt(np.maximum(abs(ev),floor))))@U.T
 setup=time.monotonic()-setup
 rng=np.random.default_rng(19218);z=rng.normal(size=len(x0));z/=np.linalg.norm(z)
 exact=S.T@hh@S@z
 errors=[]
 for eps in [1e-4,1e-5,1e-6]:
  fd=S.T@(c.evaluate(x0+eps*(S@z))[1]-c.evaluate(x0-eps*(S@z))[1])/(2*eps)
  errors.append(float(np.linalg.norm(fd-exact)/max(np.linalg.norm(exact),1e-20)))
 assert min(errors)<1e-4,errors
 save_json(BASE/'validation.json',dict(source=str(src),sha256=sha,transformed_HVP_errors=errors,passed=True,setup_seconds=setup,eigenvalue_floor=floor,criterion='same objective and matched 120s optimization per method; independent certificate required for production adoption'))
 results=[]
 for name,scaled in [('plain_trust',False),('curvature_coordinates',True)]:
  out=BASE/name;out.mkdir(exist_ok=True);c=Conditional(t);start=time.monotonic();last=[np.zeros(len(x0)) if scaled else x0.copy()];count=[0]
  def unpack(y):return x0+S@y if scaled else y
  def fun(y):
   f,g=c.fun(unpack(y));return f,S.T@g if scaled else g
  def hess(y):
   h=pn.reduced_hessian(c,unpack(y))/vp.LNN
   return S.T@h@S if scaled else h
  def snap(y):
   _,_,v,_=c.evaluate(unpack(y));rec,pr=t.metrics(v[t.mask],count[0],time.monotonic()-start)
   save_npz(out/'latest.npz',full_parameters=v,seconds=rec['seconds']);save_npz(out/'predictions.npz',**pr,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);save_json(out/'status.json',dict(state='benchmark',converged=False,**rec));return rec
  snap(last[0]);s.JOB_LIMIT=time.time()+120
  def cb(y):
   last[0]=y.copy();count[0]+=1
   if count[0]%5==0:snap(y)
  reason=''
  try:
   res=minimize(fun,last[0],jac=True,hess=hess,method='trust-krylov',callback=cb,options=dict(maxiter=10000,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.));last[0]=res.x;reason=str(res.message)
  except Deadline:reason='120s comparison cap'
  s.JOB_LIMIT=float('inf');rec=snap(last[0]);cert=False
  if rec['gradient_relative_to_penalty']<1e-3:
   s.LIMIT=s.JOB_LIMIT=time.time()+600
   try:cert=old.dual_certificate(out,990,'full',301,0,2)
   except Deadline:pass
   s.LIMIT=s.JOB_LIMIT=float('inf')
  results.append(dict(method=name,certified=cert,reason=reason,**rec));save_json(BASE/'results.json',results)
  print(name,rec['objective'],rec['gradient_relative_to_penalty'],cert,flush=True)
 assert hashlib.sha256(src.read_bytes()).hexdigest()==sha
 save_json(BASE/'status.json',dict(state='complete',results=results,production_gate=bool(results[1]['certified']),source_unchanged=True,updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  BASE.mkdir(exist_ok=True);save_json(BASE/'failure.json',dict(traceback=traceback.format_exc()));raise
