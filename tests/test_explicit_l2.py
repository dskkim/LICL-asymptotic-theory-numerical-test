import unittest
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from softmax_icl.model import make_model
from softmax_icl.explicit_l2 import objective,step,squared_norm
from softmax_icl.query_only import apply
from softmax_icl.l2_data import training_data,calibration,reduced_features
from softmax_icl.linear_probe import features_from_tokens

class ExplicitL2Tests(unittest.TestCase):
    def test_penalty_gradient_all_leaves(self):
        model=make_model(3);x=jax.random.normal(jax.random.PRNGKey(1),(4,8,4));y=jnp.arange(4,dtype=jnp.float32)
        p=model.init(jax.random.PRNGKey(2),x)['params'];lam=.01
        g0=jax.grad(lambda p:objective(p,x,y,0.)[0])(p)
        g1=jax.grad(lambda p:objective(p,x,y,lam)[0])(p)
        for a,b,q in zip(jax.tree_util.tree_leaves(g0),jax.tree_util.tree_leaves(g1),jax.tree_util.tree_leaves(p)):
            np.testing.assert_allclose(b-a,lam*q,atol=3e-6,rtol=2e-4)
        total,(mse,penalty)=objective(p,x,y,lam)
        self.assertAlmostEqual(float(total),float(mse+penalty),places=6)
        self.assertAlmostEqual(float(penalty),float(lam*squared_norm(p)/2),places=6)
    def test_zero_l2_matches_prior_and_adam(self):
        model=make_model(3);x=jax.random.normal(jax.random.PRNGKey(3),(4,8,4));y=jnp.arange(4,dtype=jnp.float32)
        p=model.init(jax.random.PRNGKey(4),x)['params']
        for wd in [0.,1e-4]:
            tx=optax.adamw(.001,weight_decay=wd);s=TrainState.create(apply_fn=model.apply,params=p,tx=tx)
            got,_=step(s,x,y,0.)
            g=jax.grad(lambda p:jnp.mean((apply(p,x)-y)**2))(p)
            ref=s.apply_gradients(grads=g)
            for a,b in zip(jax.tree_util.tree_leaves(got.params),jax.tree_util.tree_leaves(ref.params)):
                np.testing.assert_allclose(a,b,atol=2e-7,rtol=2e-6)
        # L2 goes through Adam moments, without decoupled shrinkage.
        tx=optax.adam(.001);s=TrainState.create(apply_fn=model.apply,params=p,tx=tx)
        ref=s.apply_gradients(grads=jax.grad(lambda p:objective(p,x,y,.01)[0])(p))
        s2=TrainState.create(apply_fn=model.apply,params=p,tx=optax.adamw(.001,weight_decay=0.))
        got,_=step(s2,x,y,.01)
        for a,b in zip(jax.tree_util.tree_leaves(got.params),jax.tree_util.tree_leaves(ref.params)):
            np.testing.assert_allclose(a,b,atol=2e-7,rtol=2e-6)
    def test_stream_data_and_features(self):
        pool=np.random.default_rng(9).normal(size=(2,3))
        x,y,h,ha=training_data(19,7,3,.1,11,pool)
        yy,hh,pred,hb=calibration(19,7,3,.1,11,pool,lambda z:z[:,-1,0])
        np.testing.assert_array_equal(y,yy);np.testing.assert_array_equal(h,hh);self.assertEqual(ha,hb)
        np.testing.assert_allclose(h,features_from_tokens(x,3),rtol=3e-6,atol=3e-7)
        np.testing.assert_array_equal(pred,x[:,-1,0])
if __name__=='__main__':unittest.main()