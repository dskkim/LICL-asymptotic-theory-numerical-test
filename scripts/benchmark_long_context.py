import os,sys,time,json
from pathlib import Path
os.environ["JAX_PLATFORMS"]="cpu"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from softmax_icl.model import make_model
from softmax_icl.query_only import apply
model=make_model(30)
p=model.init(jax.random.PRNGKey(301),jnp.zeros((1,121,31)))["params"]
checks=[]
for ell in (6,120,300):
 x=jax.random.normal(jax.random.PRNGKey(ell),(2,ell+1,31)).at[:,-1,-1].set(0)
 for seed in (0,1):
  pp=p if seed==0 else jax.tree_util.tree_map(lambda z:z+0.01,p)
  full=lambda pp:model.apply({"params":pp},x)
  fast=lambda pp:apply(pp,x)
  np.testing.assert_allclose(full(pp),fast(pp),rtol=2e-5,atol=2e-5)
  g1=jax.grad(lambda pp:jnp.mean(full(pp)**2))(pp)
  g2=jax.grad(lambda pp:jnp.mean(fast(pp)**2))(pp)
  errors=[]
  for a,b in zip(jax.tree_util.tree_leaves(g1),jax.tree_util.tree_leaves(g2)):
   np.testing.assert_allclose(a,b,rtol=3e-4,atol=2e-5)
   errors.append(float(jnp.max(jnp.abs(a-b))))
  checks.append({"ell":ell,"parameter_variant":seed,"max_gradient_abs_error":max(errors)})
print("EQUIVALENCE",checks,flush=True)
@jax.jit
def update(s,x,y):
 loss,g=jax.value_and_grad(lambda pp:jnp.mean((apply(pp,x)-y)**2))(s.params)
 return s.apply_gradients(grads=g),loss
rows=[]
for ell in (1200,3000,6000,12000):
 rng=np.random.default_rng(9)
 # Ring of batches includes realistic host->device copies but bounds memory.
 x=rng.normal(size=(64,ell+1,31)).astype(np.float32);x[:,-1,-1]=0
 y=rng.normal(size=64).astype(np.float32)
 s=TrainState.create(apply_fn=apply,params=p,tx=optax.adamw(.001,weight_decay=1e-4))
 s,l=update(s,x[:16],y[:16]);jax.block_until_ready(l)
 start=time.perf_counter()
 for i in range(250):
  ids=rng.choice(64,16,replace=False)
  s,l=update(s,x[ids],y[ids])
 jax.block_until_ready(l)
 dt=(time.perf_counter()-start)/250
 row={"ell":ell,"alpha":ell/30,"gamma":30.3/ell,"seconds_per_update":dt,"hours_192x32000":dt*192*32000/3600}
 rows.append(row);print("BENCHMARK",row,flush=True)
 del x
(ROOT/"results/tables/long_context_benchmark.json").write_text(json.dumps({"equivalence":checks,"timings":rows},indent=2))
