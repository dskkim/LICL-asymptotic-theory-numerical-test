"""Bounded read-only-source tau1.10 curvature audit and matched L-BFGS continuation."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from support import *
import support as s
import compare_continue as cc
import relaxed_stage1 as old
from scipy.linalg import eigvalsh
from contextlib import nullcontext
def threadpool_limits(limits=1):return nullcontext() # BLAS limits set before NumPy import above.
BASE=RUN/'tau110_diagnosis_20261117'
def main():
 import psutil
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True);s.LIMIT=float('inf');s.JOB_LIMIT=s.LIMIT;cs.certify=old.dual_certificate
 src=sorted((RUN/'tau_extension_20261116/n990_pool0_data0_seed301').glob('attempt_*/latest.npz'))[-1]
 initial=BASE/'initial.npz'
 if not initial.exists():shutil.copy2(src,initial)
 sha=hashlib.sha256(src.read_bytes()).hexdigest();save_json(BASE/'source.json',dict(source=str(src),sha256=sha))
 if (BASE/'diagnosis.json').exists():return
 save_json(BASE/'status.json',dict(state='curvature_audit',pid=os.getpid(),updated=time.time()))
 t=Task(990,0,0,'full');v=load(initial)['full_parameters'];c=Conditional(t);x=v[c.free]
 hh=pn.reduced_hessian(c,x);rng=np.random.default_rng(821513);checks=[]
 for j in range(3):
  z=rng.normal(size=len(x));z/=np.linalg.norm(z);exact=hh@z;errs=[]
  for eps in [1e-3,1e-4,1e-5]:
   fd=(c.evaluate(x+eps*z)[1]-c.evaluate(x-eps*z)[1])/(2*eps);errs.append(float(np.linalg.norm(fd-exact)/max(np.linalg.norm(exact),1e-14)))
  checks.append(errs)
 valid=all(min(e)<1e-4 for e in checks)
 ev=eigvalsh(hh);cut=max(abs(ev))*1e-10;pos=ev[ev>cut]
 scale=1/np.sqrt(np.maximum(abs(np.diag(hh)),max(abs(np.diag(hh)))*1e-12));se=eigvalsh(scale[:,None]*hh*scale[None,:]);sp=se[se>max(abs(se))*1e-10]
 rec,_=t.metrics(v[t.mask],0,0)
 audit=dict(valid=valid,HVP_errors=checks,symmetry_relative=float(np.linalg.norm(hh-hh.T)/max(np.linalg.norm(hh),1e-20)),raw_min=float(ev[0]),raw_max=float(ev[-1]),near_zero=int(np.sum(abs(ev)<=cut)),resolved_positive_condition=float(pos[-1]/pos[0]),scaled_resolved_positive_condition=float(sp[-1]/sp[0]),warning='Thresholded positive spectrum only; gauge directions and negative eigenvalues prevent a nonsingular full condition number.',initial_metrics=rec)
 save_json(BASE/'curvature.json',audit);print('CURVATURE',audit,flush=True)
 passed=False
 if valid:
  save_json(BASE/'status.json',dict(state='bounded_lbfgs',pid=os.getpid(),updated=time.time(),seconds=600))
  # A different optimizer, same saved endpoint/objective; do not repeat the failed trust time budget.
  passed=cc.fit_method(t,v,BASE/'lbfgs','L-BFGS-B',seconds=600)
 assert hashlib.sha256(src.read_bytes()).hexdigest()==sha
 save_json(BASE/'diagnosis.json',dict(curvature_valid=valid,lbfgs_certified=passed,source_unchanged=True,source=str(src),note='One representative only. Original accepted/failed markers untouched. Other four failures not restarted.'))
 save_json(BASE/'status.json',dict(state='complete',certified=passed,updated=time.time()))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  try:main()
  except Exception:
   import traceback;save_json(BASE/'failure.json',dict(traceback=traceback.format_exc()));raise

