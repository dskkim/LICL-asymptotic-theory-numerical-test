"""User-authorized deadline-free 32-model tau extension; bounded retries, unchanged certificates."""
from support import *
import support as s
import relaxed_stage1 as old
import compare_continue as cc
import msvcrt,traceback
BASE=RUN/'tau_extension_20261116'
NS=[990,1080,1215,1350]
old.BASE=BASE # Keep extension acceptance manifests out of historical stage one.

def main():
 import psutil
 psutil.Process().cpu_affinity(CFG['cpus']);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 s.LIMIT=float('inf');s.JOB_LIMIT=s.LIMIT;cs.certify=old.dual_certificate
 save_json(BASE/'policy.json',dict(deadline=None,cap=32,prediction_tolerance=1e-3,strict_tolerance=1e-5,gradient_tolerance=1e-3,objective_tolerance=1e-7,automatic_retries=3,unresolved='Preserve and continue other jobs; report unresolved, never accept failures'))
 def status(state,**kw):save_json(BASE/'status.json',dict(state=state,pid=os.getpid(),updated=time.time(),**kw))
 def report():
  try:
   import subprocess
   subprocess.run([sys.executable,'-B',str(EXP/'scripts/report_extension.py')],cwd=ROOT,check=True)
  except Exception:save_json(BASE/'report_error.json',dict(time=time.time(),traceback=traceback.format_exc()))
 pending=[];completed=0
 for n in NS:
  for b in range(2):
   for r in range(4):
    jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301';key=jd.name;start=time.time();result=None
    for attempt in range(3):
     s.JOB_LIMIT=s.LIMIT;status('running',n=n,pool=b,dataset=r,attempt=attempt+1,completed=completed,total=32)
     try:
      if (jd/'accepted.json').exists():
       result=s.job(n,b,r,301);break
      # First attempt resumes original saved solvers. Later attempts continue latest factors.
      if attempt==0: result=s.job(n,b,r,301)
      if result is None:
       s.JOB_LIMIT=s.LIMIT;t=Task(n,b,r,'full')
       candidates=list(jd.rglob('latest.npz'))+list(BASE.glob(key+'/attempt_*/latest.npz'))
       candidates=[p for p in candidates if 'perturb' not in str(p)]
       if not candidates:raise RuntimeError('No recoverable checkpoint')
       src=max(candidates,key=lambda p:p.stat().st_mtime)
       out=BASE/key/('attempt_'+str(time.time_ns()))
       out.mkdir(parents=True);save_json(out/'resume_source.json',dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
       passed=cc.fit_method(t,load(src)['full_parameters'],out,'trust-krylov',seconds=1800)
       if passed:
        s.JOB_LIMIT=s.LIMIT;cc.record(t,out,jd,time.time()-start);result=json.loads((jd/'accepted.json').read_text())
      if result is not None:break
      save_json(BASE/key/f'unconverged_{time.time_ns()}.json',dict(attempt=attempt+1,time=time.time()))
     except Exception:
      save_json(BASE/key/f'error_{time.time_ns()}.json',dict(attempt=attempt+1,time=time.time(),traceback=traceback.format_exc()))
      print('RETRY',key,attempt+1,traceback.format_exc(),flush=True)
      time.sleep(5)
    if result is not None:
     completed+=1;old.annotate(jd)
     save_json(BASE/'acceptance'/f'{key}.json',json.loads((old.BASE/'acceptance'/f'n{n}_pool{b}_data{r}.json').read_text()))
     save_json(BASE/key/'completion.json',dict(time=time.time(),elapsed_this_session=time.time()-start,completed=completed))
    else:pending.append(key)
    status('running',completed=completed,total=32,unresolved=pending,last_job=key)
    if r==3:report()
  markers=[RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301/accepted.json' for b in range(2) for r in range(4)]
  if all(p.exists() for p in markers):
   save_json(BASE/f'tau_{n}_complete.json',dict(n=n,tau=n/900,completed=8,time=time.time(),report='results/figures/stationary_full_tau_extension/Figure_idg.png'))
   print('TAU_COMPLETE',n,n/900,flush=True)
 report();status('extension_complete' if not pending else 'needs_diagnosis',completed=completed,total=32,unresolved=pending)
if __name__=='__main__':
 try:main()
 except Exception:
  BASE.mkdir(exist_ok=True);save_json(BASE/'fatal_error.json',dict(time=time.time(),traceback=traceback.format_exc()));raise
