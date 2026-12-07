"""Matched initialization/float64 optimizer diagnostics; no wall-clock cutoff."""
from core import *
from scipy.optimize import minimize
from flax import serialization

def adam(t,seed,maxsteps=128000):
 jd=RUN/f'A_adam_seed{seed}';jd.mkdir(parents=True,exist_ok=True)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('reason') in ['converged','diagnostic_budget']:return
 v=jnp.array(initial(seed));tx=optax.adam(1e-4);o=tx.init(v);R,target=jnp.array(t.R),jnp.array(t.target)
 def loss(v):r=R@rla_weights_jax(v)-target;return r@r
 @jax.jit
 def chunk(v,o):
  def step(c,_):
   v,o=c;g=jax.grad(loss)(v);u,o=tx.update(g,o,v);return (optax.apply_updates(v,u),o),None
  return jax.lax.scan(step,(v,o),None,length=1000)[0]
 state=dict(parameters=v,optimizer=o,step=0,seconds=0.)
 if (jd/'optimizer.msgpack').exists():state=serialization.from_bytes(state,(jd/'optimizer.msgpack').read_bytes())
 v,o,k,offset=state['parameters'],state['optimizer'],int(state['step']),float(state['seconds']);hist=json.loads((jd/'history.json').read_text()) if (jd/'history.json').exists() else [t.metrics(np.asarray(v),0,0.)];start=time.monotonic();reason='diagnostic_budget'
 while k<maxsteps:
  v,o=chunk(v,o);jax.block_until_ready(v);k+=1000
  if k%8000==0:
   rec=t.metrics(np.asarray(v),k,offset+time.monotonic()-start);hist.append(rec);atomic(jd/'optimizer.msgpack',serialization.to_bytes(dict(parameters=v,optimizer=o,step=k,seconds=rec['seconds'])));t.save(jd,np.asarray(v),hist,'running')
   if t.passed(rec):reason='converged';break
 t.save(jd,np.asarray(v),hist,reason);print('ADAM',seed,hist[-1],flush=True)

def lbfgs(t,seed,maxiter=20000):
 jd=RUN/f'A_lbfgs_seed{seed}';jd.mkdir(parents=True,exist_ok=True)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('reason')!='running':return
 v=initial(seed);hist=[t.metrics(v,0,0.)];offset=0;count=0
 if (jd/'latest.npz').exists():v=load(jd/'latest.npz')['parameters'];hist=json.loads((jd/'history.json').read_text());offset=hist[-1]['seconds'];count=hist[-1]['iteration']
 start=time.monotonic();local=[count];last=[v]
 class Converged(Exception):pass
 def callback(x):
  local[0]+=1;last[0]=x.copy()
  if local[0]%200==0:
   rec=t.metrics(x,local[0],offset+time.monotonic()-start);hist.append(rec);t.save(jd,x,hist,'running')
   if t.passed(rec):raise Converged()
 try:
  res=minimize(t.fun,v,jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=maxiter,maxfun=maxiter*5,maxcor=20,gtol=1e-12,ftol=1e-16,maxls=40));v=res.x;reason=str(res.message);result=dict(success=bool(res.success),nfev=int(res.nfev),njev=int(res.njev),nit=int(res.nit),message=reason)
 except Converged:v=last[0];reason='converged';result=dict(message='independent convergence tests passed')
 hist.append(t.metrics(v,local[0],offset+time.monotonic()-start));t.save(jd,v,hist,reason);save_json(jd/'scipy_result.json',result);print('LBFGS',seed,hist[-1],result,flush=True)

def diagnostics(t):
 v=initial();q,k,vv,r=unpack(v);j=jacobian(v);jr=t.R@j;es=np.linalg.eigvalsh(t.M);js=np.linalg.eigvalsh(jr@jr.T)
 scaled=v.copy();scaled[:900]*=100;scaled[900:1830]/=100;scaled[1830:1860]*=10;scaled[1860:]/=10
 np.testing.assert_allclose(rla_weights(v),rla_weights(scaled),rtol=1e-12,atol=1e-12)
 save_json(RUN/'conditioning.json',dict(effective_Hessian_condition=float(es[-1]/es[0]),effective_M_min=float(es[0]),effective_M_max=float(es[-1]),nonzero_Gauss_Newton_spectrum_min=float(js[0]),nonzero_Gauss_Newton_spectrum_max=float(js[-1]),nonzero_Gauss_Newton_condition=float(js[-1]/js[0]) if js[0]>0 else None,factor_parameter_count=NF,effective_dimension=P,stationary_factor_Hessian_nullity_at_least=NF-P,Q_condition=float(np.linalg.cond(q)),K_condition=float(np.linalg.cond(k)),scale_gauge_max_prediction_parameter_difference=float(np.max(abs(rla_weights(v)-rla_weights(scaled)))),original_initialization_metrics=t.metrics(v,0,0.),scaled_equivalent_initialization_metrics=t.metrics(scaled,0,0.),old_LBFGS_stop='All24 stopped at clock limit, not a reported line-search failure. New continuous analytic L-BFGS records its solver return reason.'))
if __name__=='__main__':
 RUN.mkdir(parents=True,exist_ok=True);t=Task();diagnostics(t)
 for seed in [301,302]:adam(t,seed)
 lbfgs(t,301)
 save_json(RUN/'phase_A_complete.json',dict(state='diagnostics_finished'))