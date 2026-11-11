import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from checkpoint_ablation import components,D,N
class TestAblation(unittest.TestCase):
 def test_direct_token_forward_and_bias_removal(self):
  rng=np.random.default_rng(73);x=rng.normal(size=(2,N,D+1));x[:,-1,D]=0
  p={'LinearSelfAttentionBlock_0':{name:{'kernel':rng.normal(size=(D+1,D))*.03,'bias':rng.normal(size=D)*.03} for name in ['query','key','value']},'Dense_0':{'kernel':rng.normal(size=(D,1))*.03,'bias':np.array([.02])}}
  z=np.concatenate([x,np.ones((2,N,1))],axis=-1);data={'G':z.transpose(0,2,1)@z/N,'q':z[:,-1]}
  def original(pp):
   a=pp['LinearSelfAttentionBlock_0'];q=x[:,-1]@a['query']['kernel']+a['query']['bias'];k=x@a['key']['kernel']+a['key']['bias'];v=x@a['value']['kernel']+a['value']['bias'];out=np.einsum('bh,bnh->bn',q,k)/np.sqrt(D);out=np.einsum('bn,bnh->bh',out,v);return (out@pp['Dense_0']['kernel']).ravel()+pp['Dense_0']['bias'][0]
  full,parts,gamma,self0=components(p,data);np.testing.assert_allclose(full,original(p),rtol=1e-10,atol=1e-10)
  zero=copy.deepcopy(p)
  for a in zero['LinearSelfAttentionBlock_0'].values():a['bias']*=0
  zero['Dense_0']['bias']*=0
  np.testing.assert_allclose(parts[0]+parts[1]+self0,original(zero),rtol=1e-10,atol=1e-10)
  np.testing.assert_allclose(parts.sum(0),full,rtol=1e-12,atol=1e-12)
if __name__=='__main__':unittest.main()
