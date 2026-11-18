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
@contextmanager
def lock(p,wait=True):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=open(p,'a+b');f.seek(0);f.write(b'0');f.flush()
 while True:
  try:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
  except OSError:
   if not wait:f.close();raise
   time.sleep(.2)
 try:yield
 finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()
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

class Exhausted(Exception):pass
class ActiveBudget:
 def __init__(self,path,cap,seed_used=0):
  self.path=Path(path);self.cap=cap;self.prior=read(path).get('active_seconds_used',seed_used) if self.path.exists() else seed_used
  self.start=time.monotonic();self.last=0.;self.phase_cap=cap;self.phase_start=self.start;self.flush(True)
 def used(self):return self.prior+time.monotonic()-self.start
 def flush(self,force=False):
  now=time.monotonic()
  if force or now-self.last>=10:
   save(self.path,dict(active_seconds_used=self.used(),cap_seconds=self.cap,clock='monotonic; downtime excluded',updated=time.time()));self.last=now
 def check(self):
  self.flush()
  if self.used()>=self.cap or time.monotonic()-self.phase_start>=self.phase_cap:
   self.flush(True);raise Exhausted('active budget reached; checkpoint retained')
 def phase(self,seconds):self.phase_cap=seconds;self.phase_start=time.monotonic()
 def finish(self):self.flush(True)
