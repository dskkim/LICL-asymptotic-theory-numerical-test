"""Read-only frozen-checkpoint diagnosis, then one independent diagnostic realization."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,time,json,shutil,hashlib,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import psutil
from scipy.optimize import minimize
from licl.training.study import Study
from licl.runtime.storage import save_json,save_npz
from licl.runtime.locking import lock
if __name__=='__main__':
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_tau14_newrealization.json');parent=ROOT/'runs'/st.c['parent_run']
 with lock(st.run/'worker.lock',False):
  gate=json.loads((parent/'pilot_gate.json').read_text());save_json(st.run/'pilot_gate.json',gate)
  (st.run/'data').mkdir(exist_ok=True)
  for sp in ['icl','idg']:
   src=parent/'data'/f'eval_pool3_{sp}.npz';dst=st.run/'data'/src.name
   if not dst.exists():shutil.copy2(src,dst)
   assert hashlib.sha256(src.read_bytes()).hexdigest()==hashlib.sha256(dst.read_bytes()).hexdigest()
  diag=st.run/'frozen_diagnosis';diag.mkdir(exist_ok=True)
  if not (diag/'result.json').exists():
   st.write_status('diagnosing_frozen_checkpoint')
   src=parent/'affine_full/n1260_pool3_data1/before_extra_budget_20261125/baseline/latest.npz'
   shutil.copy2(src,diag/'source_checkpoint.npz');z=st.load(parent/'data/n1260_pool3_data1.npz');opt,_=st.setup('affine_full',z);x=st.load(diag/'source_checkpoint.npz')['x'];obj,g,v,gg=opt.evaluate(x);den=max(opt.lam*np.linalg.norm(v),1e-12)
   rec=dict(source=str(src),objective=obj,full_gradient_relative=float(np.linalg.norm(gg)/den),free_gradient_relative=float(np.linalg.norm(gg[opt.free])/den),conditional_gradient_relative=float(np.linalg.norm(gg[opt.c])/den),scaled_free_gradient_norm=float(np.linalg.norm(g/opt.lam)))
   rng=np.random.default_rng(1025);dx=rng.normal(size=x.size);dx/=np.linalg.norm(dx);slope=float(g@dx);rec['directional_checks']=[]
   for eps in [1e-4,1e-5,1e-6]:
    fd=(opt.evaluate(x+eps*dx)[0]-opt.evaluate(x-eps*dx)[0])/(2*eps);rec['directional_checks'].append(dict(eps=eps,finite_difference=float(fd),analytic=slope))
   t=time.monotonic();res=minimize(opt.fun,x.copy(),jac=True,method='L-BFGS-B',options=dict(maxiter=5,maxfun=200,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8));rec['lbfgs_probe']=dict(success=bool(res.success),status=int(res.status),message=str(res.message),nit=int(res.nit),nfev=int(res.nfev),x_delta=float(np.linalg.norm(res.x-x)),objective_delta=float(opt.evaluate(res.x)[0]-obj),seconds=time.monotonic()-t)
   save_json(diag/'result.json',rec)
  st.write_status('new_realization_data',job='n1260_pool3_data4')
  z,ev=st.inputs(1260,3,4);old=st.load(parent/'data/n1260_pool3_data1.npz');assert str(z['hash'])!=str(old['hash'])
  save_json(st.run/'provenance.json',dict(new_seed=st.c['dataset_seed_base']+30000+126000+4,pool=3,dataset=4,initialization=st.c['init_seed'],train_hash=str(z['hash']),old_train_hash=str(old['hash']),eval_hashes={k:str(e['hash']) for k,e in ev.items()},not_replacement=True))
  st.ridge(1260,3,4,z,ev)
  out=st.run/'affine_full/n1260_pool3_data4'
  while not (out/'accepted.json').exists():
   used=json.loads((out/'budget.json').read_text())['active_seconds_used'] if (out/'budget.json').exists() else 0
   left=min(st.c['recovery_cap_seconds']-used,gate['main_deadline']-time.time())
   if left<=5:st.write_status('budget_exhausted');break
   if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');break
   st.write_status('running',job='n1260_pool3_data4',active_seconds_used=used)
   try:rec=st.job('affine_full',1260,3,4,min(left,900 if used==0 else left))
   except Exception:save_json(st.run/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()));st.write_status('needs_diagnosis');break
   if rec['certified']:st.write_status('complete',certified=True);break
