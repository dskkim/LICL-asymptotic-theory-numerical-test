"""Exact Hessian-vector trust-region diagnostic on matched full factor-L2 loss."""
from architecture import *
from scipy.optimize import minimize
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

def fit_trust(variant='full',maxiter=2000,group='C_trust',warm_directory=None,method='trust-krylov'):
 if group.startswith('C_hybrid'):psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
 t=FullTask(630,0,0,variant);jd=RUN/group/variant/t.name;jd.mkdir(parents=True,exist_ok=True)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return
 v,_=init_full();x=v[t.mask];idx=jnp.array(np.flatnonzero(t.mask));G,q,y=jnp.array(t.G),jnp.array(t.q),jnp.array(t.y)
 def objective(x):
  v=jnp.zeros(2911).at[idx].set(x);Q=v[:960].reshape(32,30);K=v[960:1920].reshape(32,30);V=v[1920:2880].reshape(32,30);r=v[2880:2910];f=C*jnp.sum((q@Q@K.T)*jnp.einsum('nij,j->ni',G,V@r),axis=1)+v[-1]
  return jnp.mean((f-y)**2)+LNN/2*jnp.sum(x*x)
 vg=jax.jit(jax.value_and_grad(objective));hv=jax.jit(lambda x,p:jax.jvp(jax.grad(objective),(x,),(p,))[1])
 # Check objective, gradient and Hessian symmetry at the shared initial point.
 f,g=vg(jnp.array(x));ff,J=pred(t.expand(x),t.G,t.q,True);gg=2*J[:,t.mask].T@(ff-t.y)/t.n+LNN*x
 np.testing.assert_allclose(float(f),t.loss(x),rtol=1e-11);np.testing.assert_allclose(g,gg,rtol=1e-10,atol=1e-10)
 rng=np.random.default_rng(19);a=rng.normal(size=len(x));b=rng.normal(size=len(x));ha=np.asarray(hv(jnp.array(x),jnp.array(a)));hb=np.asarray(hv(jnp.array(x),jnp.array(b)));sym=float(abs(a@hb-b@ha)/max(abs(a@hb),abs(b@ha),1.))
 assert sym<1e-10;save_json(jd/'validation.json',dict(gradient_relative_error=float(np.linalg.norm(np.asarray(g)-gg)/np.linalg.norm(gg)),hessian_symmetry_relative=sym))
 hist=[];offset=0.;count=0;stable=0
 if warm_directory is not None and not (jd/'latest.npz').exists():
  warm=Path(warm_directory);ws=json.loads((warm/'status.json').read_text());assert ws['train_hash']==t.hash and ws['variant']==variant and ws['lambda_nn']==LNN;x=load(warm/'latest.npz')['parameters'];hist=json.loads((warm/'history.json').read_text());hist=[dict(h,optimizer_stage=h.get('optimizer_stage','trust-krylov' if 'C_hybrid' in str(warm) else 'LM')) for h in hist];offset=hist[-1]['seconds'];count=hist[-1]['iteration'];save_json(jd/'warm_start.json',dict(source=str(warm.relative_to(ROOT)),prior_updates=count,train_hash=t.hash,lambda_nn=LNN,original_seed=301,reference_ridge_used=False));np.testing.assert_allclose(t.loss(x),hist[-1]['objective'],rtol=1e-10,atol=1e-12)
 if (jd/'latest.npz').exists():x=load(jd/'latest.npz')['parameters'];hist=json.loads((jd/'history.json').read_text());offset=hist[-1]['seconds'];count=hist[-1]['iteration']
 rec,pp=t.metrics(x,count,offset)
 if not hist:hist=[rec]
 start=time.monotonic();last=[x.copy()];calls=[0]
 def fg(x):
  f,g=vg(jnp.array(x));calls[0]+=1;return float(f),np.asarray(g)
 def hp(x,p):return np.asarray(hv(jnp.array(x),jnp.array(p)))
 class Stable(Exception):pass
 def callback(x):
  nonlocal count,stable,pp
  count+=1;last[0]=x.copy()
  if count%10==0:
   rec,newpp=t.metrics(x,count,offset+time.monotonic()-start,pp);change=max(rec[sp+'_prediction_change_RMS'] for sp in ['icl','idg']);rel=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12);stable=stable+1 if change<1e-5 and rel<1e-7 and rec['gradient_inf']<1e-6 and rec['gradient_relative_to_penalty']<1e-3 else 0;rec.update(objective_change_relative=rel,prediction_stable_windows=stable,optimizer_stage=method);hist.append(rec);pp=newpp;save_npz(jd/'latest.npz',parameters=x,iteration=count,seconds=rec['seconds']);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(reason='running',converged=False,variant=variant,train_hash=t.hash,lambda_nn=LNN,**rec));print('TRUST',count,rec['objective'],rec['gradient_inf'],change,flush=True)
   if stable>=10:raise Stable()
 try:
  res=minimize(fg,x,jac=True,hessp=hp,method=method,callback=callback,options=dict(gtol=1e-9,maxiter=maxiter,**({'inexact':True} if method=='trust-krylov' else {})));x=res.x;reason=str(res.message);solver=dict(message=reason,success=bool(res.success),nit=int(res.nit),nfev=int(res.nfev),nhev=int(res.nhev))
 except Stable:x=last[0];reason='stationary_prediction_stable';solver=dict(message=reason)
 rec,pp=t.metrics(x,count,offset+time.monotonic()-start,pp);hist.append(rec);save_npz(jd/'latest.npz',parameters=x,iteration=count,seconds=rec['seconds']);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(reason=reason,converged=reason=='stationary_prediction_stable',variant=variant,train_hash=t.hash,lambda_nn=LNN,**rec));save_json(jd/'solver.json',solver);save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('FINISH TRUST',reason,rec,flush=True)
if __name__=='__main__':fit_trust()