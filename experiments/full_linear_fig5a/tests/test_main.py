import sys,json,unittest,tempfile
from pathlib import Path
import numpy as np,jax,jax.numpy as jnp,optax
from flax import serialization
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1];sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from main_support import stage_jobs,indices,atomic,save_npz,fingerprint,uncertainty
from model import original,compress
from scalar_model import objective
class Tests(unittest.TestCase):
 def test_stages(self):
  c=json.loads((EXP/'configs/approved_main.json').read_text());a=stage_jobs(c,1);b=stage_jobs(c,2);d=stage_jobs(c,3)
  self.assertEqual(a,b);self.assertEqual(len(a),72);self.assertEqual(len(d),168);self.assertFalse(set(a)&set(d));self.assertEqual(len(set(a+d)),240)
  np.testing.assert_array_equal(indices(c,450,1000),indices(c,450,1000));self.assertFalse(np.array_equal(indices(c,450,0),indices(c,450,1000)))
 def test_exact_resume_next_update(self):
  x=np.random.default_rng(12).normal(size=(10,5,5)).astype('float32');x[:,-1,-1]=0;G,q=map(jnp.array,compress(x));y=jnp.arange(10,dtype=jnp.float32)
  p=original(4).init(jax.random.key(301),x)['params'];tx=optax.adamw(1e-4,weight_decay=1e-4);o=tx.init(p)
  @jax.jit
  def step(p,o):
   gr=jax.grad(objective)(p,G,q,y,5);u,o=tx.update(gr,o,p);return optax.apply_updates(p,u),o
  p,o=step(p,o);state=dict(params=p,optimizer=o,step=1)
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'latest.msgpack';atomic(f,serialization.to_bytes(state));rest=serialization.from_bytes(state,f.read_bytes())
   aa=step(p,o);bb=step(rest['params'],rest['optimizer'])
   for a,b in zip(jax.tree_util.tree_leaves(aa),jax.tree_util.tree_leaves(bb)):np.testing.assert_array_equal(a,b)
   f=Path(td)/'pred.npz';save_npz(f,pred=np.ones((4,10)),hash='same')
   with np.load(f) as z:self.assertEqual(str(z['hash']),'same')
 def test_uncertainty(self):
  rng=np.random.default_rng(42);f=rng.normal(size=(8,100));y=rng.normal(size=100);v=uncertainty(f,y)
  self.assertAlmostEqual(v['EQ'],v['E0']+v['E1']);self.assertGreater(v['E1_unbiased_dataset_jackknife_se'],0)
if __name__=='__main__':unittest.main()
