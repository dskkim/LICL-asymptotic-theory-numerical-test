"""Shared immutable-data access and active-time accounting for final matched study."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,time,json,hashlib,msvcrt
from pathlib import Path
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).parent;RUN=ROOT/'runs/full_kqv_final_v1'
CFG=json.loads((EXP/'config.json').read_text());RUN.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'experiments/stationary_full_sweep_v4/scripts'))
sys.path.insert(0,str(ROOT/'experiments/theory_full_kqv_control'))
import support as s
import numpy as np
s.LIMIT=s.JOB_LIMIT=float('inf')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
from licl.runtime.locking import lock
original_data=s.data
def shared_data(*a,**kw):
 with lock(RUN/'data.lock'):return original_data(*a,**kw)
s.data=shared_data

def key(n,b,r):return f'n{n}_pool{b}_data{r}'
def jobs():
 # Same final target; early matched subsets are provisional, not extra experiments.
 order=[450,630,900,990,1080,360,540,720,810,1170,1260];seen=set()
 for B,R in [(2,4),(4,4),(8,8)]:
  for n in order:
   for b in range(B):
    for r in range(R):
     j=(n,b,r)
     if j not in seen:seen.add(j);yield j

def inputs(n,b,r):
 z,_=s.data(n,b,r);ev={sp:s.data(n,b,sp=sp)[0] for sp in ['icl','idg']};return z,ev

def verify(path,n,b,r,expected_hash=None):
 z,ev=inputs(n,b,r)
 with np.load(path) as a:
  assert str(a['train_hash'])==str(z['hash'])
  if expected_hash is not None:assert expected_hash==str(z['hash'])
  for sp in ev:
   assert str(a[sp+'_hash'])==str(ev[sp]['hash'])
   assert np.isfinite(a[sp]).all()
 return str(z['hash']),{sp:str(ev[sp]['hash']) for sp in ev}

from licl.runtime.budget import Exhausted
from licl.runtime.budget import ActiveBudget
