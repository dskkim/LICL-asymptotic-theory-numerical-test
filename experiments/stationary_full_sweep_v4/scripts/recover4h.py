"""User-approved additional <=4h/model, affine tau1.10; original checkpoints immutable."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from support import *
import support as s
import compare_continue as cc
import relaxed_stage1 as old
import msvcrt,traceback,subprocess
BASE=RUN/'recovery4h_20261117';TARGETS=[(0,0),(0,1),(0,2),(1,2),(1,3)]
original_minimize=cc.minimize
def long_minimize(*args,**kw):
 opts=dict(kw.get('options',{}));opts['maxiter']=200000 if kw.get('method')=='L-BFGS-B' else 10000
 if kw.get('method')=='L-BFGS-B':opts['maxfun']=1000000
 kw['options']=opts;return original_minimize(*args,**kw)
cc.minimize=long_minimize

def main():
 import psutil
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(parents=True,exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 cs.certify=old.dual_certificate;old.BASE=BASE
 complete=[];pending=[]
 for b,r in TARGETS:
  key=f'n990_pool{b}_data{r}_seed301';jd=RUN/'jobs'/key;out=BASE/key;out.mkdir(exist_ok=True)
  if (jd/'accepted.json').exists():complete.append(key);continue
  bp=out/'budget.json'
  if not bp.exists():save_json(bp,dict(start=time.time(),deadline=time.time()+14400,additional_seconds_cap=14400,includes_certificate=True))
  budget=json.loads(bp.read_text());s.LIMIT=budget['deadline'];s.JOB_LIMIT=s.LIMIT
  sources=list((RUN/'tau_extension_20261116'/key).glob('attempt_*/latest.npz'))
  if (b,r)==(0,0):sources+=list((RUN/'tau110_diagnosis_20261117/lbfgs').glob('latest.npz'))
  initial=out/'initial.npz'
  if not initial.exists():
   src=max(sources,key=lambda p:p.stat().st_mtime);shutil.copy2(src,initial)
   save_json(out/'source.json',dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
  current=initial
  prior=sorted(out.glob('round_*/latest.npz'))
  if prior:current=prior[-1]
  attempt=len(list(out.glob('round_*')));passed=False
  try:
   t=Task(990,b,r,'full')
   while time.time()<s.LIMIT-10:
    method='L-BFGS-B' if attempt%2==0 else 'trust-krylov';phase=out/f'round_{attempt:03d}';attempt+=1
    save_json(BASE/'status.json',dict(state='running',pid=os.getpid(),updated=time.time(),job=key,round=attempt,method=method,deadline=s.LIMIT,completed=len(complete),total=5))
    # 30-minute optimization chunks plus up to30min original perturbation certificate.
    seconds=min(1800,max(1,s.LIMIT-time.time()-1));s.JOB_LIMIT=s.LIMIT
    passed=cc.fit_method(t,load(current)['full_parameters'],phase,method,seconds=seconds)
    if (phase/'latest.npz').exists():current=phase/'latest.npz'
    if passed:
     s.JOB_LIMIT=s.LIMIT;cc.record(t,phase,jd,time.time()-budget['start']);old.annotate(jd);complete.append(key);break
   if not passed:pending.append(key)
  except Deadline:pending.append(key)
  except Exception:pending.append(key);save_json(out/'error.json',dict(traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
  save_json(out/'recovery_result.json',dict(certified=passed,elapsed=time.time()-budget['start'],last_checkpoint=str(current)))
  try:subprocess.run([sys.executable,'-B',str(EXP/'scripts/report_extension.py')],cwd=ROOT,check=True)
  except Exception:save_json(BASE/'report_error.json',dict(traceback=traceback.format_exc()))
 save_json(BASE/'status.json',dict(state='complete' if not pending else 'needs_diagnosis',completed=len(complete),total=5,unresolved=pending,updated=time.time()))
 if not pending:save_json(BASE/'tau_990_complete.json',dict(n=990,tau=1.1,accepted=8,updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:BASE.mkdir(parents=True,exist_ok=True);save_json(BASE/'fatal_error.json',dict(traceback=traceback.format_exc()));raise
