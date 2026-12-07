"""Consecutive gradient angles on frozen endpoints; not historical training reconstruction."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,time,json,shutil,csv,hashlib
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,psutil
from scipy.optimize import minimize
from licl.training.study import Study
from licl.runtime.storage import save_json,save_npz
from licl.training.optimization.schur import reduced_hessian
class ProbeEnd(Exception):pass
def angle(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.degrees(np.arccos(np.clip(a@b/den,-1,1)))) if den>0 else None
def main():
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'gradient_angles_v1';out.mkdir(exist_ok=True);allrows=[];summary=[]
 for key in ['n990_pool0_data2','n990_pool1_data0']:
  dest=out/key;dest.mkdir(exist_ok=True);cp=dest/'frozen.npz'
  if not cp.exists():shutil.copy2(st.run/'affine_full'/key/'baseline/latest.npz',cp)
  x=st.load(cp)['x'];z=st.load(st.run/'data'/f'{key}.npz')
  for method in ['L-BFGS-B','trust-krylov']:
   opt,_=st.setup('affine_full',z);f,g,v,gg=opt.evaluate(x);last=x.copy();pg=g.copy();pgg=gg.copy();vectors=[gg.copy()];free=[g.copy()];xs=[x.copy()];rows=[];start=time.monotonic()
   def fun(xx):
    if time.monotonic()-start>40:raise ProbeEnd()
    return opt.fun(xx)
   def cb(xx):
    nonlocal last,pg,pgg
    ff,gr,vv,full=opt.evaluate(xx);step=float(np.linalg.norm(xx-last));moved=not np.array_equal(last,xx)
    rows.append(dict(job=key,method=method,iteration=len(rows)+1,seconds=time.monotonic()-start,updated=moved,full_angle_deg=angle(pgg,full) if moved else None,free_angle_deg=angle(pg,gr) if moved else None,relative_step=step/max(np.linalg.norm(last),1e-30),gradient_ratio=float(np.linalg.norm(full)/max(opt.lam*np.linalg.norm(vv),1e-12)/1e-3),objective=ff))
    vectors.append(full.copy());free.append(gr.copy());xs.append(xx.copy());last=xx.copy();pg=gr.copy();pgg=full.copy()
   opts=dict(maxiter=60,maxcor=30,maxls=40,ftol=1e-15,gtol=1e-8);kw={}
   if method=='trust-krylov':opts=dict(maxiter=60,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.);kw=dict(hess=lambda xx:reduced_hessian(opt,xx)/opt.lam)
   try:res=minimize(fun,x.copy(),jac=True,method=method,callback=cb,options=opts,**kw);reason=str(res.message)
   except ProbeEnd:reason='40-second diagnostic limit'
   angles=[r['full_angle_deg'] for r in rows if r['updated'] and r['full_angle_deg'] is not None]
   summary.append(dict(job=key,method=method,reason=reason,callbacks=len(rows),accepted_moves=len(angles),median_angle=float(np.median(angles)) if angles else None,fraction_obtuse=float(np.mean(np.array(angles)>90)) if angles else None,sha256=hashlib.sha256(cp.read_bytes()).hexdigest()))
   save_npz(dest/(method+'_vectors.npz'),full_gradients=np.stack(vectors),free_gradients=np.stack(free),x=np.stack(xs))
   allrows+=rows;save_json(out/'summary.json',summary);save_json(out/'steps.json',allrows)
   print(json.dumps(summary[-1]),flush=True)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig=ROOT/'results/figures/ell9810_gradient_angles';tab=ROOT/'results/tables/ell9810_gradient_angles';fig.mkdir(parents=True,exist_ok=True);tab.mkdir(parents=True,exist_ok=True)
 f,axs=plt.subplots(2,2,figsize=(12,7),sharey=True)
 for i,key in enumerate(['n990_pool0_data2','n990_pool1_data0']):
  for j,method in enumerate(['L-BFGS-B','trust-krylov']):
   ax=axs[i,j];rr=[r for r in allrows if r['job']==key and r['method']==method];a=[r for r in rr if r['updated']]
   ax.plot([r['iteration'] for r in a],[r['full_angle_deg'] for r in a],'o-',ms=3,label='Full gradient (2911)');ax.plot([r['iteration'] for r in a],[r['free_angle_deg'] for r in a],'--',lw=1,label='Effective gradient (1950)')
   for r in rr:
    if not r['updated']:ax.axvline(r['iteration'],color='.8',lw=.7)
   ax.axhline(90,color='black',ls=':',lw=1);ax.set_ylim(0,180);ax.set_title(key+' / '+method);ax.set_xlabel('Optimizer callback index');ax.set_ylabel('Angle to previous gradient (degrees)');ax.grid(alpha=.2);ax.legend(fontsize=8)
 f.suptitle('Fresh short probes from completed +1h endpoints; NOT historical epochs\nGray vertical lines: no parameter move (angle omitted); existing training unchanged',fontsize=11);f.tight_layout(rect=[0,0,1,.93])
 for ext in ['png','pdf']:f.savefig(fig/f'consecutive_angles.{ext}',dpi=160)
 plt.close(f)
 for name,data in [('summary',summary),('steps',allrows)]:
  save_json(tab/(name+'.json'),data)
  if data:
   with (tab/(name+'.csv')).open('w',newline='') as fh:w=csv.DictWriter(fh,fieldnames=data[0]);w.writeheader();w.writerows(data)
if __name__=='__main__':main()
