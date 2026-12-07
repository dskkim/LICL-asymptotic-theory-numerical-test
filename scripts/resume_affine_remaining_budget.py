"""Continue existing affine checkpoints within unchanged original active budgets."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,time,json,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import psutil
from licl.training.study import Study
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
if __name__=='__main__':
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');m='affine_full'
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
 with lock(st.run/m/'worker.lock',False):
  for n in [1170,1260,990]:
   for b in range(4):
    for r in range(4):
     out=st.run/m/st.key(n,b,r)
     if (out/'accepted.json').exists() or (out/'discarded_by_user.json').exists():continue
     failures=0
     while not (out/'accepted.json').exists():
      if (st.run/'PAUSE_REQUESTED').exists():save_json(st.run/m/'status.json',dict(state='paused',updated=time.time()));sys.exit()
      if time.time()>=deadline:save_json(st.run/m/'status.json',dict(state='time_limit',updated=time.time()));sys.exit()
      used=json.loads((out/'budget.json').read_text())['active_seconds_used'];remain=st.c['recovery_cap_seconds']-used
      if remain<=5:break
      stamp=time.time_ns()
      for fname in ['result.json','recovery_done.json']:
       p=out/fname
       if p.exists():(out/f'{p.stem}_before_continuation_{stamp}.json').write_bytes(p.read_bytes())
      save_json(st.run/m/'status.json',dict(state='running',job=st.key(n,b,r),pid=os.getpid(),recovery=True,continuation=True,updated=time.time()))
      try:
       result=st.job(m,n,b,r,min(remain,deadline-time.time()))
       save_json(out/'recovery_done.json',dict(certified=result['certified'],continuation=True,updated=time.time()))
       now=json.loads((out/'budget.json').read_text())['active_seconds_used']
       if now<=used+1:break
      except Exception:
       failures+=1;save_json(out/f'continuation_failure_{stamp}.json',dict(traceback=traceback.format_exc(),updated=time.time()))
       if failures>=3:break
  count=len(list((st.run/m).glob('n*/accepted.json')))
  save_json(st.run/m/'status.json',dict(state='complete' if count==192 else 'needs_diagnosis',accepted=count,total=192,continuation=True,updated=time.time()))
