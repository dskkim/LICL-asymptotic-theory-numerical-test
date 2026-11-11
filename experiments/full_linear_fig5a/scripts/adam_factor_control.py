"""Same AB objective/init/float64 as L-BFGS; bounded full-batch Adam."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import time,json
import numpy as np,jax,jax.numpy as jnp,optax
jax.config.update('jax_enable_x64',True)
from flax import serialization
from scipy.linalg import cho_factor,cho_solve
from factorized_control import ROOT,BASE,D,LAM,H,load,fun,writecsv,save_json,save_npz,plt
from main_support import atomic
OUT=ROOT/'results/tables/full_linear_adam_factor';FIG=ROOT/'results/figures/full_linear_adam_factor';RUN=ROOT/'runs/full_linear_adam_factor'
CP=[8000,32000,128000]
def main():
 for p in [OUT,FIG,RUN]:p.mkdir(parents=True,exist_ok=True)
 rows=[];start_all=time.monotonic()
 for n in [450,630,900]:
  zz=load(BASE/f'n{n}_pool0_data0/data.npz');h=H(zz);y=zz['y'].astype(float);mn=h.T@h/n+LAM/D*np.eye(930);bn=h.T@y/n;c=float(y@y/n);exact=cho_solve(cho_factor(mn),bn);star=float(np.mean((h@exact-y)**2)+LAM/D*(exact@exact));M,b=jnp.array(mn),jnp.array(bn)
  ev={s:H(load(BASE/f'eval_pool0_{s}.npz')) for s in ['icl','idg']}
  def obj(v):
   a=v[:900].reshape(30,30);z=v[900:].reshape(30,31);p=(a@z).ravel();return p@M@p-2*b@p+c
  tx=optax.adam(1e-4)
  @jax.jit
  def chunk(v,o):
   def step(carry,_):
    vv,oo=carry;g=jax.grad(obj)(vv);u,oo=tx.update(g,oo,vv);return (optax.apply_updates(vv,u),oo),None
   return jax.lax.scan(step,(v,o),None,length=1000)[0]
  for seed in [301,302]:
   jd=RUN/f'n{n}_seed{seed}';jd.mkdir(exist_ok=True)
   if (jd/'complete.json').exists():rows.extend(json.loads((jd/'metrics.json').read_text()));continue
   rng=np.random.default_rng(seed);v0=np.r_[(np.eye(D)+.01*rng.normal(size=(D,D))).ravel(),(.01*rng.normal(size=(D,D+1))).ravel()]
   np.testing.assert_allclose(jax.grad(obj)(jnp.array(v0)),fun(v0,mn,bn,c,D)[1],rtol=1e-10,atol=1e-12)
   v=jnp.array(v0);o=tx.init(v);state=dict(params=v,optimizer=o,step=0,elapsed=0.);local=[]
   if (jd/'latest.msgpack').exists():state=serialization.from_bytes(state,(jd/'latest.msgpack').read_bytes());local=json.loads((jd/'metrics.json').read_text()) if (jd/'metrics.json').exists() else []
   v,o,step,elapsed=state['params'],state['optimizer'],int(state['step']),float(state['elapsed']);t=time.monotonic()
   while step<128000 and elapsed+time.monotonic()-t<90 and time.monotonic()-start_all<600:
    v,o=chunk(v,o);jax.block_until_ready(v);step+=1000
    atomic(jd/'latest.msgpack',serialization.to_bytes(dict(params=v,optimizer=o,step=step,elapsed=elapsed+time.monotonic()-t)))
    if step in CP:
     vv=np.asarray(v);p=(vv[:900].reshape(30,30)@vv[900:].reshape(30,31)).ravel();de=p-exact;gap=float(de@mn@de)
     rec=dict(n=n,tau=n/900,init_seed=seed,step=step,seconds=elapsed+time.monotonic()-t,train_hash=str(zz['hash']),train_mse=float(np.mean((h@p-y)**2)),objective_gap=gap,relative_objective_gap=gap/star,gamma_relative_error=float(np.linalg.norm(de)/np.linalg.norm(exact)),effective_gradient_norm=float(np.linalg.norm(2*(mn@p-bn))),factor_gradient_norm=float(np.linalg.norm(fun(vv,mn,bn,c,D)[1])))
     for s,he in ev.items():rec[s+'_prediction_rms_difference']=float(np.sqrt(np.mean((he@de)**2)))
     local.append(rec);save_json(jd/'metrics.json',local);print(n,seed,step,rec['relative_objective_gap'],flush=True)
    save_json(RUN/'status.json',dict(state='running',n=n,seed=seed,step=step))
   rows.extend(local);save_json(jd/'complete.json',dict(step=step,reason='target' if step==128000 else 'bounded_time_limit'))
  jax.clear_caches()
 writecsv(OUT/'metrics.csv',rows);save_json(OUT/'validation.json',dict(models=6,precision='float64',batch='full',optimizer='Adam lr1e-4 beta.9/.999 eps1e-8 no decay',objective='Same MSE+lambda/d ||AB||² and exact same initialization as earlier L-BFGS',max_steps=128000,max_seconds_per_fit=90,total_seconds=time.monotonic()-start_all,analytic_numpy_vs_jax_gradient='passed for all6initializations'))
 f,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 old=ROOT/'runs/full_linear_factorized_control'
 for ax,n in zip(axs,[450,630,900]):
  for seed in [301,302]:
   rr=[r for r in rows if r['n']==n and r['init_seed']==seed];ax.loglog([r['step'] for r in rr],[r['relative_objective_gap'] for r in rr],'o-',label=f'Adam init{seed}')
   lb=json.loads((old/f'n{n}_seed{seed}.json').read_text());ax.axhline(lb['relative_objective_gap'],ls='--',label=f'L-BFGS endpoint init{seed}')
  ax.set(title=f'tau={n/900}',xlabel='Adam full-batch updates',ylabel='Relative objective gap to ridge');ax.grid(alpha=.2);ax.legend(fontsize=7)
 for ext in ['png','pdf']:f.savefig(FIG/('optimizer_comparison.'+ext),dpi=150)
 plt.close(f);save_json(RUN/'status.json',dict(state='complete',models=6))
if __name__=='__main__':main()
