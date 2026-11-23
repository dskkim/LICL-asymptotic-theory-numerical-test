"""Bounded trajectory/subspace diagnostic; immutable production checkpoints."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,hashlib
from pathlib import Path
import psutil
p=psutil.Process();p.cpu_affinity([2]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/stationary_full_sweep_v4/scripts'))
import support as s
from scipy.optimize import minimize
from scipy.linalg import eigh
p.cpu_affinity([2]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
np=s.np;s.LIMIT=s.JOB_LIMIT=float('inf');OUT=ROOT/'runs/trajectory_diagnostic_20261124';OUT.mkdir(exist_ok=True)
SRC=ROOT/'runs/full_kqv_final_v1/affine_extra_20261123/round_020/latest.npz';sha=hashlib.sha256(SRC.read_bytes()).hexdigest();t=s.Task(990,0,2,'full');c=s.Conditional(t);v=s.load(SRC)['full_parameters'];x0=v[c.free].copy();allstart=time.monotonic();s.save_npz(OUT/'source_copy.npz',full_parameters=v)
record=dict(source=str(SRC),sha256=sha,cpu=[2],stage_seconds=60,methods=[],convergence_thresholds=dict(gradient=1e-3,objective=1e-7,prediction_RMS=1e-3),production_modified=False)
class Stop(Exception):pass
paths={};histories={}
def run(name,x,method):
 c=s.Conditional(t);st=time.monotonic();last=x.copy();xs=[x.copy()];hist=[]
 def fun(z):
  if time.monotonic()-st>60:raise Stop()
  return c.fun(z)
 def cb(z):
  nonlocal last
  last=z.copy();xs.append(last.copy());ob,g,v,gf=c.evaluate(z);hist.append(dict(seconds=time.monotonic()-st,objective=ob,gradient_relative=float(np.linalg.norm(gf)/(s.vp.LNN*np.linalg.norm(v)))))
 kw={};opts=dict(maxiter=10000,gtol=1e-8)
 if method=='L-BFGS-B':opts.update(maxcor=30,maxls=40,ftol=1e-15,maxfun=100000)
 else:
  opts.update(initial_trust_radius=.1,max_trust_radius=10.);kw['hess']=lambda z:s.pn.reduced_hessian(c,z)/s.vp.LNN
 try:
  z=minimize(fun,x.copy(),jac=True,method=method,callback=cb,options=opts,**kw);last=z.x;reason=str(z.message)
 except Stop:reason='60s limit'
 paths[name]=np.stack(xs);histories[name]=hist
 endpoint(name,last,c,time.monotonic()-st,reason)
 return last

def endpoint(name,x,c,seconds,reason):
 ob,g,v,gf=c.evaluate(x);rr,pp=t.metrics(v[t.mask],0,seconds)
 rr['icl_prediction_change_RMS']=None;rr['idg_prediction_change_RMS']=None
 record['methods'].append(dict(name=name,reason=reason,**rr,certified=False,independent_certificate=False));s.save_npz(OUT/(name+'_endpoint.npz'),full_parameters=v,**pp);s.save_json(OUT/'results.json',record);print(name,rr['objective'],rr['gradient_relative_to_penalty'],flush=True)

warm=run('warm_trajectory',x0,'L-BFGS-B');cw=s.Conditional(t);ob,g,v,gf=cw.evaluate(warm);H=s.pn.reduced_hessian(cw,warm)
d=np.random.default_rng(2411).normal(size=len(warm));d/=np.linalg.norm(d);errs=[]
for eps in [1e-4,5e-5,2.5e-5]:
 fd=(cw.evaluate(warm+eps*d)[1]-cw.evaluate(warm-eps*d)[1])/(2*eps);errs.append(float(np.linalg.norm(fd-H@d)/max(np.linalg.norm(H@d),1e-20)))
record['hvp_check']=errs;assert min(errs)<1e-3
# Candidate centers are tested, not assumed to be stationary.
mean=paths['warm_trajectory'][-min(20,len(paths['warm_trajectory'])):].mean(0);endpoint('trajectory_mean',mean,s.Conditional(t),0,'mean of last <=20 states; diagnostic only')
run('baseline_lbfgs',warm,'L-BFGS-B');run('trust_exact',warm,'trust-exact')
# Small exact trust subproblem in observed displacement + gradient subspace.
st=time.monotonic();x=warm.copy();history=[];xs=[x.copy()];radius=.1;c=s.Conditional(t);steps=list(np.diff(paths['warm_trajectory'],axis=0)[-20:]);diagn=[]
while time.monotonic()-st<60 and len(history)<25:
 ob,g,v,gf=c.evaluate(x);hh=s.pn.reduced_hessian(c,x)
 vectors=steps[-20:]+[-g/max(np.linalg.norm(g),1e-30)]
 A=np.stack([a/max(np.linalg.norm(a),1e-30) for a in vectors],axis=1);u,sv,_=np.linalg.svd(A,full_matrices=False);U=u[:,sv>sv[0]*1e-8];hp=U.T@hh@U;gp=U.T@g;ev,E=eigh(hp);ge=E.T@gp
 damp=max(0.,-ev[0]+max(1e-10,abs(ev[-1])*1e-10))
 for _ in range(70):
  aa=-E@(ge/np.maximum(ev+damp,1e-15))
  if np.linalg.norm(aa)<=radius:break
  damp=max(2*damp,1e-8)
 step=U@aa;pred=-(g@step+.5*step@hh@step);new=c.evaluate(x+step)[0];rho=(ob-new)/max(pred,1e-30)
 if new<ob and rho>.1:x=x+step;steps.append(step);xs.append(x.copy())
 radius=min(1.,radius*2) if rho>.75 else radius*.25 if rho<.25 else radius
 ob2,gg,v2,gf2=c.evaluate(x);history.append(dict(seconds=time.monotonic()-st,objective=ob2,gradient_relative=float(np.linalg.norm(gf2)/(s.vp.LNN*np.linalg.norm(v2))),radius=radius,rho=float(rho),dimension=U.shape[1],projected_min_eigenvalue=float(ev[0]),gradient_projection_fraction=float(np.linalg.norm(gp)/max(np.linalg.norm(g),1e-30))))
 if radius<1e-10:break
paths['trajectory_subspace']=np.stack(xs);histories['trajectory_subspace']=history;endpoint('trajectory_subspace',x,c,time.monotonic()-st,'bounded subspace diagnostic')
np.savez_compressed(OUT/'parameter_trajectories.npz',**paths);s.save_json(OUT/'histories.json',histories);record['source_unchanged']=hashlib.sha256(SRC.read_bytes()).hexdigest()==sha;record['elapsed']=time.monotonic()-allstart;s.save_json(OUT/'results.json',record);print('DONE',flush=True)
