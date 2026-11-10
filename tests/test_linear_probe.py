import unittest
import numpy as np
from softmax_icl.linear_probe import sufficient_data,features_from_tokens,ridge,theory

class LinearProbeTests(unittest.TestCase):
    def test_feature_contraction(self):
        rng=np.random.default_rng(9);d=3;ell=7
        tokens=rng.normal(size=(5,ell+1,d+1));tokens[:,-1,-1]=0
        P=rng.normal(size=(d,d+1));H=features_from_tokens(tokens,d)
        direct=[]
        for z in tokens:
            direct.append(sum(z[-1,:d]@P@np.r_[d*z[j,:d],z[j,d]]*z[j,d] for j in range(ell))/ell)
        np.testing.assert_allclose(H@P.ravel(),direct,atol=1e-12)
    def test_exact_sampler_joint_moments(self):
        d=3;ell=9;sig=.2;w=np.array([[1.,-.5,.8]]);n=150000
        H,y=sufficient_data(n,d,ell,sig,717,w)
        s=np.sum(w*w)/d+sig**2
        # E[H*y] = vec(E[x*(x.w)] outer E[v])
        target=np.outer(w[0]/d,np.r_[w[0],s]).ravel()
        products=H*y[:,None];se=products.std(axis=0)/np.sqrt(n)
        self.assertTrue(np.all(np.abs(products.mean(axis=0)-target)<6*se))
        # Independent explicit-token Monte Carlo reference, including variance.
        rng=np.random.default_rng(718)
        x=rng.normal(size=(n,ell+1,d))/np.sqrt(d)
        yy=x@w[0]+sig*rng.normal(size=(n,ell+1))
        tok=np.concatenate((x,yy[:,:,None]),axis=2);tok[:,-1,-1]=0
        ref=features_from_tokens(tok,d)
        a=H*H;b=ref*ref
        se=np.sqrt((a.var(axis=0)+b.var(axis=0))/n)
        self.assertTrue(np.all(np.abs(a.mean(axis=0)-b.mean(axis=0))<6*se))
    def test_ridge_normal_equation(self):
        H,y=sufficient_data(80,3,20,.1,31)
        lam=1e-4;p=ridge(H,y,3,lam)
        grad=H.T@(H@p-y)/len(y)+(lam/3)*p
        self.assertLess(np.linalg.norm(grad),1e-12)
        exact=np.linalg.solve(H.T@H+len(y)*lam/3*np.eye(H.shape[1]),H.T@y)
        np.testing.assert_allclose(p,exact,rtol=1e-9,atol=1e-10)
    def test_theory_large_sample(self):
        v=theory(1e7,1e-6)
        self.assertAlmostEqual(v['xi'],1e-6,delta=1e-11)
        self.assertGreater(v['icl_E1'],0)
        self.assertLess(v['icl_E1'],1e-5)
    def test_batched_adamw_matches_optax(self):
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import optax
        from softmax_icl.linear_optim import initialize,train_chunk
        H,y=sufficient_data(20,3,10,.1,19)
        ids=np.random.default_rng(401).integers(20,size=(7,8))
        lr=np.array([1e-3,1e-4]);wd=np.array([.01,0.])
        p,state=initialize(12,2)
        got,_=train_chunk(p,state,jnp.array(H),jnp.array(y),jnp.array(ids),jnp.array(lr),jnp.array(wd))
        for j in range(2):
            pp=jnp.zeros(12);tx=optax.adamw(lr[j],weight_decay=wd[j]);st=tx.init(pp)
            for ii in ids:
                grad=jax.grad(lambda q:jnp.mean((jnp.array(H[ii])@q-y[ii])**2))(pp)
                up,st=tx.update(grad,st,pp);pp=optax.apply_updates(pp,up)
            np.testing.assert_allclose(got[j],pp,rtol=1e-11,atol=1e-12)

if __name__=='__main__':unittest.main()