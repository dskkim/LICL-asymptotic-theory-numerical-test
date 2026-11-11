"""Analytic residual-curvature Hessian, scaled damped Newton in actual factors."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/kqv_convergence_v2/scripts'))
import architecture as arch
from architecture import *
from scipy.linalg import eigh
NEW=ROOT/'runs/ridge_statistics_stationarity_v3/B';NEW.mkdir(parents=True,exist_ok=True)
arch.RUN=NEW

def hessian(v,G,q,y,return_residual=False):
 f,J=pred(v,G,q,True);n=len(y);g=2*J.T@(f-y)/n+LNN*v;H=2*(J.T@J)/n+LNN*np.eye(len(v));Q,K,V,r,b=unpack_full(v);w=V@r;W=(2*C/n)*np.einsum('n,na,nbc->abc',f-y,q,G)
 R=np.zeros_like(H)
 blocks=[(0,960,np.kron(np.einsum('abc,c->ab',W,w),np.eye(30))),
 (0,1920,np.einsum('abc,bh,g->ahcg',W,K,r).reshape(960,960)),
 (0,2880,np.einsum('abc,bh,cg->ahg',W,K,V).reshape(960,30)),
 (960,1920,np.einsum('abc,ah,g->bhcg',W,Q,r).reshape(960,960)),
 (960,2880,np.einsum('abc,ah,cg->bhg',W,Q,V).reshape(960,30)),
 (1920,2880,(np.einsum('abc,ab->c',W,Q@K.T)[:,None,None]*np.eye(30)).reshape(960,30))]
 for a,b,B in blocks:R[a:a+B.shape[0],b:b+B.shape[1]]+=B;R[b:b+B.shape[1],a:a+B.shape[0]]+=B.T
 return (f,g,H+R,R) if return_residual else (f,g,H+R)

def validate():
 v,_=init_full();v=v*.07;t=FullTask(630,0,0,'full');G,q,y=t.G[:5],t.q[:5],t.y[:5];f,g,H=hessian(v,G,q,y)
 def loss(z):
  Q=z[:960].reshape(32,30);K=z[960:1920].reshape(32,30);V=z[1920:2880].reshape(32,30);r=z[2880:2910];preds=C*jnp.sum((jnp.array(q)@Q@K.T)*jnp.einsum('nij,j->ni',jnp.array(G),V@r),axis=1)+z[-1]
  return jnp.mean((preds-jnp.array(y))**2)+LNN/2*jnp.sum(z*z)
 gg=np.asarray(jax.grad(loss)(jnp.array(v)));rng=np.random.default_rng(927);errs=[]
 for _ in range(3):
  z=rng.normal(size=len(v));hp=np.asarray(jax.jvp(jax.grad(loss),(jnp.array(v),),(jnp.array(z),))[1]);errs.append(float(np.linalg.norm(H@z-hp)/np.linalg.norm(hp)))
 assert max(errs)<1e-9;assert np.linalg.norm(g-gg)/np.linalg.norm(gg)<1e-10
 save_json(NEW/'validation.json',dict(passed=True,HVP_relative_errors=errs,gradient_relative=float(np.linalg.norm(g-gg)/np.linalg.norm(gg))))
 print('VALIDATED',errs,flush=True)

def retract_to_linear_prediction(t,v,target):
 # Second-order correction in actual factor coordinates. No reference optimum.
 for k in range(6):
  f,J=pred(v,t.G,t.q,True);e=f-target;J=J[:,t.mask]
  if np.sqrt(np.mean(e*e))<1e-9:return v,k,float(np.sqrt(np.mean(e*e)))
  A=J@J.T;reg=max(float(np.max(np.diag(A)))*1e-13,1e-16)
  dx=-J.T@cho_solve(cho_factor(A+reg*np.eye(t.n)),e);v=v.copy();v[t.mask]+=dx
 return v,6,float(np.sqrt(np.mean((pred(v,t.G,t.q)-target)**2)))

def fit(variant='full',seed=301,maxiter=20,warm=None,n=630,retract=False):
 import psutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
 t=FullTask(n,0,0,variant);jd=NEW/(f'{variant}_n{n}_seed{seed}'+('_soc' if retract else ''));jd.mkdir(parents=True,exist_ok=True);v,_=init_full(seed);v*=t.mask;hist=[];first=0;offset=0.;stable=0
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return
 if (jd/'latest.npz').exists():
  z=load(jd/'latest.npz');v=z['full_parameters'];hist=json.loads((jd/'history.json').read_text());first=int(z['iteration']);offset=float(z['seconds']);stable=int(z['stable'])
 elif warm:
  z=load(Path(warm)/'latest.npz');v=z['full_parameters'];assert np.max(np.abs(v[~t.mask]),initial=0)<1e-12;save_json(jd/'warm_start.json',dict(source=str(warm),note='learned factors, not a ridge-optimum factorization'))
 if first>=maxiter:return
 rec,pp=t.metrics(v[t.mask],first,offset)
 if not hist:hist=[rec]
 start=time.monotonic();reason='diagnostic_iteration_guard'
 for it in range(first+1,maxiter+1):
  f,g,H=hessian(v,t.G,t.q,t.y);g=g[t.mask];H=H[np.ix_(t.mask,t.mask)];scale=1/np.sqrt(np.diag(H));Hs=H*scale[:,None]*scale[None,:];gs=g*scale;mineig=float(eigh(Hs,subset_by_index=[0,0],eigvals_only=True,check_finite=False)[0]);mu=max(1e-12,-mineig+1e-10);old=t.loss(v[t.mask]);accepted=False;corrections=0;projection_residual=0.
  if retract:f0,J0=pred(v,t.G,t.q,True)
  for trial in range(14):
   try:delta=-scale*cho_solve(cho_factor(Hs+mu*np.eye(len(g)),check_finite=False),gs,check_finite=False)
   except np.linalg.LinAlgError:mu=max(mu*10,1e-10);continue
   if np.linalg.norm(delta)>.5*max(np.linalg.norm(v),1):mu=max(mu*10,1e-10);continue
   dot=float(g@delta)
   for ls in range(20):
    alpha=.5**ls;vv=v.copy();vv[t.mask]+=alpha*delta
    if retract:vv,corrections,projection_residual=retract_to_linear_prediction(t,vv,f0+alpha*(J0[:,t.mask]@delta))
    new=t.loss(vv[t.mask])
    if new<=old+1e-4*alpha*dot and new<old:v=vv;accepted=True;break
   if accepted:break
   mu=max(mu*10,1e-10)
  rec,newpp=t.metrics(v[t.mask],it,offset+time.monotonic()-start,pp);drift=max(rec[s+'_prediction_change_RMS'] for s in ['icl','idg']);rel=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12)
  stable=stable+1 if rec['gradient_relative_to_penalty']<1e-3 and drift<1e-5 and rel<1e-7 and mineig>=-1e-8 else 0
  rec.update(min_scaled_Hessian_eigenvalue=mineig,damping=mu,accepted=accepted,retraction_corrections=corrections,retraction_RMS=projection_residual,prediction_stable_windows=stable,objective_relative_change=rel);hist.append(rec);pp=newpp
  if stable>=5:reason='stationary_prediction_stable'
  elif not accepted:reason='no_acceptable_step'
  save_npz(jd/'latest.npz',full_parameters=v,iteration=it,seconds=rec['seconds'],stable=stable);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(state='running' if reason=='diagnostic_iteration_guard' else reason,converged=stable>=5,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec));save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('NEWTON',variant,it,rec['objective'],rec['gradient_relative_to_penalty'],drift,mineig,flush=True)
  if stable>=5 or not accepted:break
 save_json(jd/'status.json',dict(state=reason,converged=stable>=5,variant=variant,seed=seed,n=n,train_hash=t.hash,**rec))
if __name__=='__main__':validate()
