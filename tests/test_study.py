import os,sys,json,tempfile,unittest
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from licl.training.study import Study
from licl.training.optimization.bias_free import ConditionalQuery

class StudyTests(unittest.TestCase):
 def test_configuration_immutable(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=root/'config.json';p.write_text(json.dumps({'run_id':'test','ell':9810}))
   a=Study(root,p);b=Study(root,p);self.assertEqual(a.hash,b.hash)
   p.write_text(json.dumps({'run_id':'test','ell':3270}))
   with self.assertRaises(AssertionError):Study(root,p)
 def test_new_scale_conditional_curvature(self):
  rng=np.random.default_rng(41);n=12;m=31
  Z=rng.normal(size=(n,m,m))*.1;G=Z@Z.transpose(0,2,1);q=rng.normal(size=(n,m))*.1;q[:,-1]=0
  y=rng.normal(size=n)*.1;x=rng.normal(size=m*m+m)*.1;dx=rng.normal(size=len(x));dx/=np.linalg.norm(dx)
  opt=ConditionalQuery(G,q,y,9811/9810,1e-6);eps=1e-5
  fp,gp=opt.fun(x+eps*dx);fm,gm=opt.fun(x-eps*dx);f,g=opt.fun(x)
  self.assertAlmostEqual((fp-fm)/(2*eps),g@dx,delta=1e-4*max(1,abs(g@dx)))
  actual=opt.hp(x,dx);fd=(gp-gm)/(2*eps)
  self.assertLess(np.linalg.norm(actual-fd)/max(np.linalg.norm(fd),1e-12),1e-5)
 def test_query_projection_matches_svd_and_outer_curvature(self):
  # Exercise both primal and dual systems, including the masked query feature.
  for n in (5, 25):
   with self.subTest(n=n):
    rng=np.random.default_rng(n);m=4
    z=rng.normal(size=(n,m,m));G=z@z.transpose(0,2,1)
    q=rng.normal(size=(n,m));q[:,-1]=0
    y=rng.normal(size=n);lam=0.03
    opt=ConditionalQuery(G,q,y,1.2,lam)
    x=rng.normal(size=m*m+m)
    direction=rng.normal(size=x.size);direction/=np.linalg.norm(direction)
    for trial in (x,x+0.1*direction):
     _,_,Q,K,v,g=opt.evaluate(trial)
     design=np.stack([1.2*np.outer(qj,(gj@v)@K).ravel() for qj,gj in zip(q,G)])
     u,sv,vt=np.linalg.svd(design,full_matrices=False)
     ref=vt.T@((sv/(sv**2+n*lam/2))*(u.T@y))
     np.testing.assert_allclose(Q.ravel(),ref,atol=1e-10)
     np.testing.assert_allclose(g[:m*m],0,atol=1e-10)
    eps=1e-5
    fp,gp=opt.fun(x+eps*direction);fm,gm=opt.fun(x-eps*direction)
    np.testing.assert_allclose((fp-fm)/(2*eps),opt.fun(x)[1]@direction,rtol=1e-6)
    np.testing.assert_allclose((gp-gm)/(2*eps),opt.hp(x,direction),rtol=1e-5,atol=1e-6)
 def test_all_solver_policies_project_q_and_resume(self):
  from licl.training.study import BIAS_FREE_MODEL
  from licl.training.sweep import POLICIES
  cfg_path=Path(__file__).resolve().parents[1]/'configs/research.json'
  config=json.loads(cfg_path.read_text())
  config.update(ell=48,evaluation_M=16,bias_free_scale=49/48,lambda_nn=.01,
                certificate_seconds=3,recovery_cap_seconds=40)
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)
   for method,methods in POLICIES.items():
    with self.subTest(policy=method):
     config['run_id']=method
     path=root/(method+'.json');path.write_text(json.dumps(config))
     study=Study(root,path);study.fit_methods=methods
     key=study.key(2,0,0)
     legacy=study.run/'theory_full'/key/'accepted.json'
     legacy.parent.mkdir(parents=True);legacy.write_text('{"legacy": true}')
     rec=study.job('bias_free',2,0,0,12)
     self.assertTrue(rec['certified'])
     folder=study.run/BIAS_FREE_MODEL/key
     z,_=study.inputs(2,0,0);opt,x=study.setup('bias_free',z)
     with np.load(folder/'initial_factors.npz') as f:
      np.testing.assert_array_equal(f['value'],np.eye(31)[-1])
     checks=list(folder.rglob('latest.npz'))
     self.assertGreaterEqual(len(checks),3)
     for chk in checks:
      with np.load(chk) as f:
       _,_,Q,K,v,g=opt.evaluate(f['x'])
       np.testing.assert_allclose(Q,f['Q'],atol=1e-12)
       self.assertLess(np.linalg.norm(g[:Q.size]),1e-8)
     self.assertEqual(study.job('theory_full',2,0,0,1),rec)
     self.assertEqual(json.loads(legacy.read_text()),{'legacy':True})
if __name__=='__main__':unittest.main()
