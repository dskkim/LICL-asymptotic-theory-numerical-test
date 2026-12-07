import os,sys,json,tempfile,unittest
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from licl.training.study import Study
from licl.training.optimization.bias_free import Curvature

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
  y=rng.normal(size=n)*.1;x=rng.normal(size=2*m*m)*.1;dx=rng.normal(size=len(x));dx/=np.linalg.norm(dx)
  opt=Curvature(G,q,y,9811/9810,1e-6);eps=1e-5
  fp,gp=opt.fun(x+eps*dx);fm,gm=opt.fun(x-eps*dx);f,g=opt.fun(x)
  self.assertAlmostEqual((fp-fm)/(2*eps),g@dx,delta=1e-4*max(1,abs(g@dx)))
  actual=opt.hp(x,dx);fd=(gp-gm)/(2*eps)
  self.assertLess(np.linalg.norm(actual-fd)/max(np.linalg.norm(fd),1e-12),1e-5)
if __name__=='__main__':unittest.main()
