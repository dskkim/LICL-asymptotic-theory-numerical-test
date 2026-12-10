import os,sys,tempfile,pathlib,unittest,json
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from licl.model.reduced_linear_attention import ridge,ridge_cholesky,features_from_tokens,features_from_gram
from licl.training.data.compression import compress
from licl.training.data.cache import cached_data
from licl.analysis.evaluation.ensemble import decomposition,pool_bootstrap
from licl.training.optimization.ridge_block import ridge_block_solve
from licl.runtime.storage import save_npz
from licl.runtime.budget import ActiveBudget
from licl.runtime.locking import lock
class ReorganizationTests(unittest.TestCase):
 def test_ridge_and_features(self):
  rng=np.random.default_rng(11);z=rng.normal(size=(12,8,4));z[:,-1,-1]=0;G,q=compress(z)
  np.testing.assert_allclose(features_from_gram(dict(G=G,q=q),3,7),features_from_tokens(z,3),rtol=2e-6,atol=2e-7)
  for n in [8,30]:
   H=rng.normal(size=(n,12));y=rng.normal(size=n);np.testing.assert_allclose(ridge(H,y,3,3e-5),ridge_cholesky(H,y,3,3e-5),rtol=1e-8,atol=1e-10)
 def test_fallback(self):
  from unittest.mock import patch
  rng=np.random.default_rng(5);F=rng.normal(size=(8,5));y=rng.normal(size=8);a=.01
  expected=np.linalg.solve(F.T@F+a*np.eye(5),F.T@y)
  with patch('numpy.linalg.svd',side_effect=np.linalg.LinAlgError('test fallback')):actual=ridge_block_solve(F,y,a)
  np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
 def test_ensemble(self):
  rng=np.random.default_rng(3);f=rng.normal(size=(2,4,20));y=rng.normal(size=(2,20))
  for b in range(2):
   r=decomposition(f[b],y[b]);self.assertAlmostEqual(r['EQ'],r['E0']+r['E1']);self.assertAlmostEqual(r['EQ'],r['E0_corrected']+r['E1_unbiased'])
  np.testing.assert_array_equal(pool_bootstrap([1,2,3,4]),pool_bootstrap([1,2,3,4]))
 def test_cache_budget_lock(self):
  with tempfile.TemporaryDirectory() as td:
   p=pathlib.Path(td);cfg=dict(d=3,ell=7,sigma=.3);pool=np.random.default_rng(1).normal(size=(2,3))
   a=cached_data(p/'data.npz',8,22,pool,cfg);b=cached_data(p/'data.npz',8,22,pool,cfg)
   for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
   budget=ActiveBudget(p/'budget.json',10,seed_used=2);budget.finish();old=json.loads((p/'budget.json').read_text())['active_seconds_used'];new=ActiveBudget(p/'budget.json',10);self.assertAlmostEqual(new.prior,old);new.finish()
   with lock(p/'lock',False):
    with self.assertRaises(OSError):
     with lock(p/'lock',False):pass
 def test_checkpoint_resume(self):
  from scipy.optimize import minimize
  from licl.training.optimization.bias_free import ConditionalQuery
  rng=np.random.default_rng(5);Z=rng.normal(size=(8,4,4));G=Z@Z.transpose(0,2,1)/4;q=rng.normal(size=(8,4));y=rng.normal(size=8);x=rng.normal(size=20)*.1
  opt=ConditionalQuery(G,q,y,1.1,.01)
  a=minimize(opt.fun,x,jac=True,method='L-BFGS-B',options=dict(maxiter=3))
  with tempfile.TemporaryDirectory() as td:
   p=pathlib.Path(td)/'checkpoint.npz';save_npz(p,x=a.x);saved=np.load(p)['x']
   b=minimize(opt.fun,saved,jac=True,method='L-BFGS-B',options=dict(maxiter=3));c=minimize(opt.fun,a.x,jac=True,method='L-BFGS-B',options=dict(maxiter=3))
   np.testing.assert_array_equal(b.x,c.x);self.assertLessEqual(b.fun,a.fun)
if __name__=='__main__':unittest.main()
