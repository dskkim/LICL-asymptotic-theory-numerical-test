"""Frozen-checkpoint effective-Hessian and bounded optimizer-step diagnostics."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,hashlib,shutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,psutil
from scipy.linalg import eigh
from scipy.optimize import minimize
from licl.training.study import Study
from licl.runtime.storage import save_json,save_npz
from licl.training.optimization.schur import reduced_hessian
class EndProbe(Exception):pass

def main():
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'curvature_diagnostic_v1';out.mkdir(exist_ok=True)
 cases=[('n990_pool1_data0',False),('n990_pool1_data2',True),('n1170_pool3_data2',False),('n1170_pool3_data1',True)]
 allrows=[]
 for key,cert in cases:
  dest=out/key;dest.mkdir(exist_ok=True);save_json(out/'status.json',dict(state='running',case=key,pid=os.getpid(),updated=time.time()))
  if (dest/'result.json').exists():allrows.append(json.loads((dest/'result.json').read_text()));continue
  src=(st.run/'affine_full'/key/'baseline/latest.npz') if cert else (st.run/'ratio_lt1000_extension/before'/key/'baseline/latest.npz')
  cp=dest/'frozen.npz'
  if not cp.exists():shutil.copy2(src,cp)
  sha=hashlib.sha256(cp.read_bytes()).hexdigest();z=st.load(st.run/'data'/f'{key}.npz');opt,_=st.setup('affine_full',z);x=st.load(cp)['x'];f,g,v,gg=opt.evaluate(x);H=reduced_hessian(opt,x);ev,U=eigh(H,check_finite=False);proj=U.T@g;weights=proj**2/max(g@g,1e-300);scale=max(abs(ev).max(),1e-30)
  checks=[];rng=np.random.default_rng(2718)
  for j in range(2):
   d=rng.normal(size=x.size);d/=np.linalg.norm(d);Hd=H@d
   for eps in [1e-4,1e-5,1e-6]:
    fd=(opt.evaluate(x+eps*d)[1]-opt.evaluate(x-eps*d)[1])/(2*eps);checks.append(dict(direction=j,eps=eps,relative_error=float(np.linalg.norm(fd-Hd)/max(np.linalg.norm(Hd),1e-30))))
  rec=dict(job=key,certified_source=cert,source=str(src),sha256=sha,objective=f,gradient_relative=float(np.linalg.norm(gg)/(opt.lam*np.linalg.norm(v))),eigen_min=float(ev[0]),eigen_max=float(ev[-1]),quantiles=np.quantile(ev,[0,.01,.1,.5,.9,.99,1]).tolist(),negative_below_relative_1e8=int((ev < -scale*1e-8).sum()),negative_gradient_weight=float(weights[ev < -scale*1e-8].sum()),small_absolute_gradient_weight=float(weights[abs(ev)<scale*1e-6].sum()),gradient_curvature=float(g@H@g/max(g@g,1e-300)),hvp_checks=checks,dimension=len(x))
  save_npz(dest/'spectrum.npz',eigenvalues=ev,gradient_projection=proj,gradient_weight=weights,lambda_nn=opt.lam)
  probes=[]
  for method in ['L-BFGS-B','trust-krylov']:
   start=time.monotonic();last=x.copy();steps=[];calls=0
   def fun(xx):
    nonlocal calls
    if time.monotonic()-start>45:raise EndProbe()
    calls+=1;return opt.fun(xx)
   def cb(xx):
    nonlocal last
    ff,gr,vv,ggg=opt.evaluate(xx);delta=xx-last
    steps.append(dict(seconds=time.monotonic()-start,step_norm=float(np.linalg.norm(delta)),relative_step=float(np.linalg.norm(delta)/max(np.linalg.norm(last),1e-30)),objective=ff,relative_gradient=float(np.linalg.norm(ggg)/(opt.lam*np.linalg.norm(vv))),cumulative_displacement=float(np.linalg.norm(xx-x))))
    last=xx.copy()
   opts=dict(maxiter=30,maxfun=10000,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8);kw={}
   if method=='trust-krylov':opts=dict(maxiter=30,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.);kw=dict(hess=lambda xx:reduced_hessian(opt,xx)/opt.lam)
   try:
    res=minimize(fun,x.copy(),jac=True,method=method,callback=cb,options=opts,**kw);reason=str(res.message);nit=int(res.nit)
   except EndProbe:reason='45-second probe limit';nit=len(steps)
   probes.append(dict(method=method,seconds=time.monotonic()-start,calls=calls,nit=nit,reason=reason,steps=steps,endpoint_displacement=float(np.linalg.norm(last-x))))
  rec['probes']=probes;save_json(dest/'result.json',rec);allrows.append(rec)
 save_json(out/'summary.json',allrows);save_json(out/'status.json',dict(state='complete',updated=time.time()))
 print(json.dumps([{k:r[k] for k in ['job','certified_source','gradient_relative','eigen_min','eigen_max','negative_below_relative_1e8','negative_gradient_weight','small_absolute_gradient_weight']} for r in allrows]))
if __name__=='__main__':main()
