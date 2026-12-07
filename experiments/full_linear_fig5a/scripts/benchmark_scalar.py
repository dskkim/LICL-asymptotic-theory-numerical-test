"""Short validation + timing of scalar-readout reassociation; no sweep."""
import os,sys,json,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import psutil
proc=psutil.Process()
if os.name=='nt':proc.cpu_affinity(proc.cpu_affinity()[-2:]);proc.nice(psutil.NORMAL_PRIORITY_CLASS)
import numpy as np,jax,jax.numpy as jnp,optax
from flax import serialization
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from model import original,compress,predict as gram_predict,objective as gram_objective
from scalar_model import predict,objective
from licl.training.data.contexts import sample_contexts

def main():
 report={'equivalence':[],'timing':[],'devices':[str(d) for d in jax.devices()]}
 # Original full attention, including one actual-length context. No new architecture.
 for d,L,B in [(4,7,4),(6,31,4),(30,3271,1)]:
  print('validating',d,L,flush=True)
  data=sample_contexts(n=B,ell=L-1,d=d,sigma=.3,seed=123);x=jnp.array(data.tokens);y=jnp.array(data.targets)
  G,q=map(jnp.array,compress(data.tokens));m=original(d);p=m.init(jax.random.key(301),jnp.zeros((1,2,d+1)))['params']
  ref=lambda pp:jnp.mean((m.apply({'params':pp},x)-y)**2)
  fast=lambda pp:objective(pp,G,q,y,L)
  pred0=np.asarray(m.apply({'params':p},x));pred1=np.asarray(predict(p,G,q,L));np.testing.assert_allclose(pred0,pred1,rtol=2e-5,atol=2e-4)
  ga,gb=jax.grad(ref)(p),jax.grad(fast)(p)
  absmax=max(float(jnp.max(jnp.abs(a-b))) for a,b in zip(jax.tree_util.tree_leaves(ga),jax.tree_util.tree_leaves(gb)))
  rel=float(jnp.sqrt(sum(jnp.sum((a-b)**2) for a,b in zip(jax.tree_util.tree_leaves(ga),jax.tree_util.tree_leaves(gb))))/jnp.sqrt(sum(jnp.sum(a*a) for a in jax.tree_util.tree_leaves(ga))))
  assert rel<3e-5,rel
  loss_difference=None
  if L<100:
   tx=optax.adamw(1e-4,weight_decay=1e-4);pa=pb=p;oa=ob=tx.init(p)
   def make(fn):
    @jax.jit
    def step(p,o):
     u,o=tx.update(jax.grad(fn)(p),o,p);return optax.apply_updates(p,u),o
    return step
   sa,sb=make(ref),make(fast)
   for _ in range(25):pa,oa=sa(pa,oa);pb,ob=sb(pb,ob)
   np.testing.assert_allclose(ref(pa),ref(pb),rtol=5e-5,atol=2e-5);loss_difference=float(abs(ref(pa)-ref(pb)))
  report['equivalence'].append(dict(d=d,length=L,output_max_abs=float(np.max(abs(pred0-pred1))),gradient_max_abs=absmax,gradient_relative_l2=rel,training_loss_abs_difference=loss_difference))
  print(report['equivalence'][-1],flush=True)
  jax.clear_caches()
 # Time actual d30 compressed contexts; reuse covariance sampling from actual tokens.
 pool=np.random.default_rng(2101).normal(size=(15,30))
 for n in [450,630,900,990]:
  print('timing',n,flush=True)
  t=time.perf_counter();arrays=[[],[],[]]
  for j,start in enumerate(range(0,n,16)):
   data=sample_contexts(n=min(16,n-start),ell=3270,d=30,sigma=.3,seed=50000+j,pool=pool,distribution='train');gg,qq=compress(data.tokens)
   for a,v in zip(arrays,[gg,qq,data.targets]):a.append(v)
  G,q,y=map(jnp.array,[np.concatenate(a) for a in arrays]);data_s=time.perf_counter()-t
  p=original(30).init(jax.random.key(301),jnp.zeros((1,2,31)))['params'];tx=optax.adamw(1e-4,weight_decay=1e-4);o=tx.init(p)
  batch=n//10;rng=np.random.default_rng(401);ix=jnp.array(np.array([rng.choice(n,batch,replace=False) for _ in range(1000)],dtype='int32'))
  @jax.jit
  def chunk(p,o,indices):
   def one(c,i):
    pp,oo=c;g=jax.grad(objective)(pp,G[i],q[i],y[i],3271);u,oo=tx.update(g,oo,pp);return (optax.apply_updates(pp,u),oo),None
   return jax.lax.scan(one,(p,o),indices)[0]
  t=time.perf_counter();exe=chunk.lower(p,o,ix).compile();compile_s=time.perf_counter()-t
  t=time.perf_counter();p,o=exe(p,o,ix);jax.block_until_ready(p);warm_s=time.perf_counter()-t
  # Validate serialization INCLUDING optimizer at the actual shape.
  state={'params':p,'optimizer':o};rest=serialization.from_bytes(state,serialization.to_bytes(state))
  for a,b in zip(jax.tree_util.tree_leaves(state),jax.tree_util.tree_leaves(rest)):np.testing.assert_array_equal(a,b)
  samples=[]
  for repeat in range(3):
   t=time.perf_counter();p,o=exe(p,o,ix);jax.block_until_ready(p);samples.append((time.perf_counter()-t)/1000)
  mse=float(jnp.mean((predict(p,G,q,3271)-y)**2))
  report['timing'].append(dict(n=n,batch=batch,data_seconds=data_s,compile_seconds=compile_s,first_1000_seconds=warm_s,seconds_per_update=samples,train_mse_after4000=mse))
  print(report['timing'][-1],flush=True)
  jax.clear_caches()
 report['rss_bytes']=proc.memory_info().rss;report['peak_working_set_bytes']=getattr(proc.memory_info(),'peak_wset',None)
 report['gpu_memory_bytes']=None;report['note']='CPU backend; timings under concurrent softmax job and pilot; 2 logical CPUs, normal priority; initial below-normal validation attempt was stopped due to contention before producing results. Repeated fixed batches for throughput only, not convergence inference.'
 out=ROOT/'results/tables/full_linear_fig5a';out.mkdir(exist_ok=True,parents=True);(out/'scalar_validation_benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
