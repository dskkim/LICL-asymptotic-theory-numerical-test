from pathlib import Path
import numpy as np
from .contexts import sample_contexts
from .compression import compress
from licl.runtime.storage import save_npz,fingerprint

def generate(n,seed,pool,c):
 arrays=[[],[],[]]
 for j,start in enumerate(range(0,n,16)):
  data=sample_contexts(n=min(16,n-start),ell=c['ell'],d=c['d'],sigma=c['sigma'],seed=int(np.random.SeedSequence([seed,j]).generate_state(1)[0]),pool=pool,distribution='icl' if pool is None else 'train')
  G,q=compress(data.tokens)
  for a,v in zip(arrays,[G,q,data.targets]):a.append(v)
 return tuple(np.concatenate(a) for a in arrays)

def cached_data(path,n,seed,pool,c):
 if path.exists():
  with np.load(path) as z:
   assert int(z['seed'])==seed and int(z['n'])==n
   a=tuple(z[k] for k in ['G','q','y']);assert str(z['hash'])==fingerprint(a)
   return a
 a=generate(n,seed,pool,c);save_npz(path,G=a[0],q=a[1],y=a[2],seed=seed,n=n,hash=fingerprint(a));return a
