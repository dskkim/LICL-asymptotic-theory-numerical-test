"""Data, persistence and inference support for the approved full-linear run."""
import os,time,json,hashlib,io
from pathlib import Path
import numpy as np
from softmax_icl.data import sample_contexts
from model import compress,decomposition

def atomic(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data)
 for attempt in range(100):
  try:os.replace(temp,path);return
  except PermissionError:
   if attempt==99:raise
   time.sleep(.05)
def save_json(path,obj):atomic(path,json.dumps(obj,indent=2).encode())
def save_npz(path,**arrays):
 buf=io.BytesIO();np.savez(buf,**arrays);atomic(path,buf.getvalue())
def fingerprint(arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
 return h.hexdigest()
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

def stage_jobs(c,stage):
 if stage in [1,2]:return [(n,b,r) for n in c['main_n'] for b in range(c['base_pools']) for r in range(c['base_R'])]
 return [(n,b,r) for n in c['expanded_n'] for b in range(c['expanded_pools']) for r in range(c['expanded_R']) if not(b<c['base_pools'] and r<c['base_R'])]
def indices(c,n,step):
 rng=np.random.default_rng(np.random.SeedSequence([c['batch_seed'],n,step]))
 return np.array([rng.choice(n,n//10,replace=False) for _ in range(1000)],dtype=np.int32)

def uncertainty(pred,y):
 out=decomposition(pred,y);R=len(pred)
 # Delete-one jackknife SE for unbiased dataset variance; contexts are not models.
 vals=np.array([decomposition(np.delete(pred,i,axis=0),y)['E1_unbiased'] for i in range(R)]) if R>=3 else np.array([])
 out['E1_unbiased_dataset_jackknife_se']=float(np.sqrt((R-1)/R*np.sum((vals-vals.mean())**2))) if len(vals) else None
 return out
