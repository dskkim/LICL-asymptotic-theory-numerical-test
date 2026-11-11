import os,sys,time,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import psutil
psutil.Process().cpu_affinity([6,7])
sys.path[:0]=[str(ROOT/'experiments/full_linear_fig5a/src'),str(ROOT/'src')]
import numpy as np,jax,jax.numpy as jnp,optax
from flax import serialization
from model import original,compress
from scalar_model import predict,objective
from main_support import atomic,save_json,save_npz,fingerprint
RUN=ROOT/'runs/fig5a_symmetry_v1';RUN.mkdir(parents=True,exist_ok=True)

def data(n,d,seed):
 rng=np.random.default_rng(seed);parts=[[],[],[]]
 for start in range(0,n,128):
  m=min(128,n-start);x=rng.normal(size=(m,d+1,d))/np.sqrt(d);w=rng.normal(size=(m,d,1));y=x@w+rng.normal(scale=.1,size=(m,d+1,1));z=np.concatenate([x,y],axis=2);z[:,-1,-1]=0;G,q=compress(z)
  for a,b in zip(parts,[G,q,y[:,-1,0].astype(np.float32)]):a.append(b)
 return tuple(np.concatenate(p) for p in parts)

def make(d,n):
 tx=optax.adamw(1e-4,weight_decay=1e-4)
 @jax.jit
 def chunk(p,o,G,q,y,ix):
  def step(c,i):
   p,o=c;v,g=jax.value_and_grad(objective)(p,G[i],q[i],y[i],d+1,0.);u,o=tx.update(g,o,p);return (optax.apply_updates(p,u),o),v
  return jax.lax.scan(step,(p,o),ix)
 return tx,chunk

def bench():
 if not (RUN/'budget.json').exists():
  start=time.time();save_json(RUN/'budget.json',dict(start_epoch=start,hard_deadline_epoch=start+10800,max_seconds=10800))
 rows=[]
 for d in [40,80]:
  mod=original(d);rng=np.random.default_rng(12);z=rng.normal(size=(3,6,d+1)).astype('float32');z[:,-1,-1]=0;p=mod.init(jax.random.key(301),jnp.array(z))['params'];G,q=compress(z)
  f=lambda p:jnp.mean(mod.apply({'params':p},jnp.array(z))**2)
  g=lambda p:jnp.mean(predict(p,jnp.array(G),jnp.array(q),6)**2)
  direct=np.asarray(mod.apply({'params':p},jnp.array(z))).ravel();fast=np.asarray(predict(p,G,q,6));np.testing.assert_allclose(direct,fast,rtol=1e-4,atol=1e-4)
  a=jax.tree_util.tree_leaves(jax.grad(f)(p));b=jax.tree_util.tree_leaves(jax.grad(g)(p));err=np.sqrt(sum(np.sum((np.asarray(x)-np.asarray(y))**2) for x,y in zip(a,b))/sum(np.sum(np.asarray(x)**2) for x in a));assert err<2e-5
  # Small matched training trajectories, same optimizer and inputs.
  tx=optax.adamw(1e-4);pa,pb=p,p;oa,ob=tx.init(p),tx.init(p)
  fa=jax.jit(jax.value_and_grad(f));fb=jax.jit(jax.value_and_grad(g))
  for _ in range(10):
   va,ga=fa(pa);vb,gb=fb(pb);ua,oa=tx.update(ga,oa,pa);ub,ob=tx.update(gb,ob,pb);pa=optax.apply_updates(pa,ua);pb=optax.apply_updates(pb,ub)
  np.testing.assert_allclose(float(va),float(vb),rtol=2e-4,atol=1e-5)
  n=d*d;G,q,y=map(jnp.array,data(n,d,100+d));tx,chunk=make(d,n);o=tx.init(p);rng=np.random.default_rng(501);ix=np.array([rng.choice(n,n//10,False) for _ in range(500)],dtype='int32')
  t=time.monotonic();(p,o),loss=chunk(p,o,G,q,y,ix);jax.block_until_ready(p);compile_s=time.monotonic()-t
  t=time.monotonic();(p,o),loss=chunk(p,o,G,q,y,ix);jax.block_until_ready(p);s=time.monotonic()-t
  row=dict(d=d,n=n,batch=n//10,updates_per_second=500/s,compile_and_500_seconds=compile_s,rss_GB=psutil.Process().memory_info().rss/1e9,gradient_relative_error=float(err),forward_max_error=float(np.max(abs(direct-fast))),training_loss_relative_difference=float(abs(va-vb)/abs(va)),backend=jax.default_backend(),devices=str(jax.devices()),GPU_memory_GB=None)
  rows.append(row);print(row,flush=True);save_json(RUN/'benchmark.json',rows);jax.clear_caches()
if __name__=='__main__':bench()