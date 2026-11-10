import unittest,numpy as np
import jax,jax.numpy as jnp
from softmax_icl.model import make_model
from softmax_icl.data import sample_contexts
from softmax_icl.linear_probe import features_from_tokens
from gram_data import compress,sample,reduced_features
from swap_model import apply,direct,objective

class SwapTests(unittest.TestCase):
 def test_forward_and_all_gradients(self):
  model=make_model(3)
  for ell in [9,120]:
   c=sample_contexts(n=5,ell=ell,d=3,sigma=.1,seed=10+ell)
   G,q=compress(c.tokens);G=jnp.array(G,dtype=jnp.float32);q=jnp.array(q,dtype=jnp.float32)
   p=model.init(jax.random.PRNGKey(301),c.tokens)['params']
   for normalized in [False,True]:
    scale=1. if normalized else ell+1.
    np.testing.assert_allclose(apply(p,G,q,scale),direct(p,c.tokens,normalized),rtol=2e-5,atol=3e-6)
    g1=jax.grad(lambda pp:jnp.mean(direct(pp,c.tokens,normalized)**2))(p)
    g2=jax.grad(lambda pp:jnp.mean(apply(pp,G,q,scale)**2))(p)
    for a,b in zip(jax.tree_util.tree_leaves(g1),jax.tree_util.tree_leaves(g2)):
     np.testing.assert_allclose(a,b,rtol=5e-4,atol=2e-5)
 def test_sampler_independent_explicit_tokens(self):
  d=3;ell=9;n=60000;pool=np.array([[1.,-.5,.8]])
  G,q,y=sample(n,d,ell,.2,111,pool)
  c=sample_contexts(n=n,ell=ell,d=d,sigma=.2,seed=112,pool=pool,distribution='train');ref,rq=compress(c.tokens)
  for a,b in [(G.reshape(n,-1),ref.reshape(n,-1)),((G*G).reshape(n,-1),(ref*ref).reshape(n,-1)),
               (reduced_features(G,q,d,ell)*y[:,None],features_from_tokens(c.tokens,d)*c.targets[:,None])]:
   se=np.sqrt(a.var(axis=0)/n+b.var(axis=0)/n)
   self.assertTrue(np.all(np.abs(a.mean(axis=0)-b.mean(axis=0))<6*se+2e-6))
  np.testing.assert_allclose(G[:,d+1,d+1],1.)
  self.assertTrue(np.all(q[:,d]==0))
 def test_actual_tokens_linear_baseline(self):
  c=sample_contexts(n=10,ell=9,d=3,sigma=.1,seed=14)
  G,q=compress(c.tokens)
  np.testing.assert_allclose(reduced_features(G,q,3,9),features_from_tokens(c.tokens,3),rtol=3e-6,atol=3e-7)
 def test_l2_gradient(self):
  G,q,y=sample(5,3,9,.1,13);m=make_model(3);p=m.init(jax.random.PRNGKey(301),jnp.zeros((1,10,4)))['params']
  a=jax.grad(objective)(p,G,q,y,0.,1.);b=jax.grad(objective)(p,G,q,y,.01,1.)
  for aa,bb,pp in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b),jax.tree_util.tree_leaves(p)):
   np.testing.assert_allclose(bb-aa,.01*pp,atol=1e-6,rtol=1e-3)
if __name__=='__main__':unittest.main()