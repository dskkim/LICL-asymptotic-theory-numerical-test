import sys,unittest
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp,optax
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model import original,compress,predict,objective,squared_norm,decomposition,pooled_decomposition
class Tests(unittest.TestCase):
 def test_equivalence_and_training(self):
  for d,L in [(4,7),(6,31),(30,33)]:
   rng=np.random.default_rng(22);x=rng.normal(size=(4,L,d+1)).astype('float32');x[:,-1,-1]=0;y=jnp.array(rng.normal(size=4),dtype=jnp.float32)
   m=original(d);p=m.init(jax.random.key(301),x)['params'];G,q=map(jnp.array,compress(x))
   f=lambda p:jnp.mean((m.apply({'params':p},x)-y)**2)
   g=lambda p:objective(p,G,q,y,L)
   np.testing.assert_allclose(m.apply({'params':p},x),predict(p,G,q,L),rtol=2e-5,atol=2e-4)
   for a,b in zip(jax.tree_util.tree_leaves(jax.grad(f)(p)),jax.tree_util.tree_leaves(jax.grad(g)(p))):np.testing.assert_allclose(a,b,rtol=3e-4,atol=3e-3)
   tx=optax.adamw(1e-4,weight_decay=1e-4);pa=pb=p;oa=ob=tx.init(p)
   @jax.jit
   def step(p,o,which):pass
   def make(fn):
    @jax.jit
    def run(p,o):
     u,o=tx.update(jax.grad(fn)(p),o,p);return optax.apply_updates(p,u),o
    return run
   sa,sb=make(f),make(g)
   for _ in range(25):pa,oa=sa(pa,oa);pb,ob=sb(pb,ob)
   np.testing.assert_allclose(f(pa),f(pb),rtol=5e-5,atol=2e-4)
 def test_penalty(self):
  p={'a':jnp.array([1.,2.]),'bias':jnp.array([3.])};lam=1e-4
  gp=jax.grad(lambda p:lam/2*squared_norm(p))(p)
  for k in p:np.testing.assert_allclose(gp[k],lam*p[k])
 def test_variance_and_pools(self):
  f=np.array([[1.,2.,4.],[3.,5.,7.],[2.,1.,3.] ]);y=np.array([1.,0.,2.])
  r=decomposition(f,y);self.assertAlmostEqual(r['EQ'],r['E0_corrected']+r['E1_unbiased'])
  per,avg=pooled_decomposition(np.array([f,f+10]),np.array([y,y+10]));self.assertAlmostEqual(avg['E1'],r['E1'])
  self.assertGreater(decomposition(np.concatenate([f,f+10]),y)['E1'],avg['E1'])
if __name__=='__main__':unittest.main()
