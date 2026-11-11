"""Stable exact Schur Hessian of conditional-factor objective."""
from variable_projection import *

def reduced_hessian(c,x):
 val,g,v,gg=c.evaluate(x);t=c.t;f,J=pred(v,t.G,t.q,True);_,_,_,RR=hessian(v,t.G,t.q,t.y,return_residual=True);u,s,vt=c.basis;JF=J[:,c.free];Z=u.T@JF;orth=JF-u@Z;a=2*s*s/t.n+LNN;RC=RR[np.ix_(c.c,c.free)];VR=vt@RC
 Xr=(RC-vt.T@VR)/LNN+vt.T@(VR/a[:,None]);Xd=vt.T@((2*s/t.n/a)[:,None]*Z)
 W=Z*np.sqrt(LNN/a)[:,None]
 H=2/t.n*(W.T@W+orth.T@orth)+LNN*np.eye(len(x))+RR[np.ix_(c.free,c.free)]-Xd.T@RC-RC.T@Xd-RC.T@Xr
 return (H+H.T)/2

def validate():
 t=FullTask(630,0,0,'full');t.G=t.G[:12];t.q=t.q[:12];t.y=t.y[:12];t.n=12;c=Conditional(t);v,_=init_full();x=v[c.free];H=reduced_hessian(c,x);errs=[];rng=np.random.default_rng(938)
 for _ in range(2):
  z=rng.normal(size=len(x));z/=np.linalg.norm(z);eps=1e-2;fd1=(c.evaluate(x+eps*z)[1]-c.evaluate(x-eps*z)[1])/(2*eps);eps/=2;fd2=(c.evaluate(x+eps*z)[1]-c.evaluate(x-eps*z)[1])/(2*eps);fd=(4*fd2-fd1)/3;errs.append(float(np.linalg.norm(H@z-fd)/np.linalg.norm(fd)))
 assert max(errs)<1e-5,errs
 save_json(NEW/'projected_Newton_validation.json',dict(passed=True,HVP_directional_relative=errs,schur_form='expanded residual-curvature Schur complement avoids large data-Hessian cancellation'))
 print('SCHUR VALIDATION',errs,flush=True)

def fit(variant='full',seed=301,n=630,maxiter=30,cpus=(6,7)):
 import psutil
 psutil.Process().cpu_affinity(list(cpus));psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
 t=FullTask(n,0,0,variant);c=Conditional(t);jd=NEW/f'projected_{variant}_n{n}_seed{seed}';jd.mkdir(parents=True,exist_ok=True);source=NEW/f'varpro_{variant}_n{n}_seed{seed}';v=load(source/'latest.npz')['full_parameters'];hist=[];offset=0;first=0;stable=0
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return
 if (jd/'latest.npz').exists():
  zz=load(jd/'latest.npz');v=zz['full_parameters'];first=int(zz['iteration']);offset=float(zz['seconds']);stable=int(zz['stable']);hist=json.loads((jd/'history.json').read_text())
 if first>=maxiter:return
 x=v[c.free];val,g,v,gg=c.evaluate(x);rec,pp=t.metrics(v[t.mask],first,offset)
 if not hist:hist=[rec];save_json(jd/'source.json',dict(source=str(source),note='Actual learned factors; same conditional objective'))
 start=time.monotonic();reason='diagnostic_iteration_guard'
 for it in range(first+1,maxiter+1):
  val,g,v,gg=c.evaluate(x);H=reduced_hessian(c,x);scale=1/np.sqrt(np.maximum(np.abs(np.diag(H)),LNN*1e-4));Hs=H*scale[:,None]*scale[None,:];gs=g*scale;mineig=float(eigh(Hs,eigvals_only=True,subset_by_index=[0,0],check_finite=False)[0]);mu=max(1e-10,-mineig+1e-8);accepted=False
  for trial in range(10):
   try:dx=-scale*cho_solve(cho_factor(Hs+mu*np.eye(len(x)),check_finite=False),gs,check_finite=False)
   except np.linalg.LinAlgError:mu=max(10*mu,1e-8);continue
   if np.linalg.norm(dx)>.5*max(1,np.linalg.norm(x)):mu=max(mu*10,1e-8);continue
   for ls in range(14):
    alpha=.5**ls;xx=x+alpha*dx;vv=c.evaluate(xx)[0]
    if vv<val and vv<=val+1e-4*alpha*float(g@dx):x=xx;accepted=True;break
   if accepted:break
   mu=max(mu*10,1e-8)
  _,_,v,gg=c.evaluate(x);rec,newpp=t.metrics(v[t.mask],it,offset+time.monotonic()-start,pp);drift=max(rec[s+'_prediction_change_RMS'] for s in ['icl','idg']);rel=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12);stable=stable+1 if rec['gradient_relative_to_penalty']<1e-3 and drift<1e-5 and rel<1e-7 and mineig>=-1e-7 else 0;rec.update(min_scaled_reduced_Hessian=mineig,damping=mu,accepted=accepted,stable_windows=stable,objective_relative_change=rel,inner_gradient_norm=float(np.linalg.norm(gg[c.c])));hist.append(rec);pp=newpp
  if stable>=3:reason='stationary_prediction_stable'
  elif not accepted:reason='no_acceptable_step'
  save_npz(jd/'latest.npz',full_parameters=v,iteration=it,seconds=rec['seconds'],stable=stable);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(state='running',converged=False,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec));save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('PROJECTED',variant,seed,it,rec['objective'],rec['gradient_relative_to_penalty'],drift,mineig,flush=True)
  if stable>=3 or not accepted:break
 save_json(jd/'status.json',dict(state=reason,converged=stable>=3,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec))
if __name__=='__main__':validate();fit()
