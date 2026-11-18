"""Fill the five missing tau points common to all proposed matched next stages.
Existing data and model code are reused; previous accepted jobs are immutable.
"""
import sweep as sw
from sweep import *
NS_MATCH=[405,495,855,945,990]
ALL_NS=[405,450,495,630,855,900,945,990,1080,1215,1350]
BASE=ROOT/'runs/theory_full_kqv_match_existing_v2'
class BudgetExpired(Exception):pass
DEADLINE=float('inf')
ACTIVE_START=None
ACTIVE_PRIOR=0.0
ACTIVE_PATH=None
ACTIVE_LAST=0.0
def flush_budget(force=False):
 global ACTIVE_LAST
 if ACTIVE_PATH is None:return
 now=time.monotonic()
 if force or now-ACTIVE_LAST>=10:
  b=json.loads(ACTIVE_PATH.read_text());b['active_seconds_used']=ACTIVE_PRIOR+now-ACTIVE_START;b['budget_mode']='active_monotonic_seconds';b['updated']=time.time()
  tmp=ACTIVE_PATH.with_suffix('.tmp');tmp.write_text(json.dumps(b,indent=2));tmp.replace(ACTIVE_PATH);ACTIVE_LAST=now
OriginalCurvature=sw.Curvature
class BoundedCurvature(OriginalCurvature):
 def evaluate(self,x):
  flush_budget()
  if ACTIVE_START is not None and ACTIVE_PRIOR+time.monotonic()-ACTIVE_START>=14400:
   flush_budget(True);raise BudgetExpired('persisted active compute cap; downtime excluded')
  return super().evaluate(x)
sw.Curvature=BoundedCurvature

def write(name,obj):
 path=BASE/name;path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(path)
def report():
 import report_sweep as rp
 rp.NS=ALL_NS
 rp.TAB=ROOT/'results/tables/full_kqv_matched_v2'
 rp.FIG=ROOT/'results/figures/full_kqv_matched_v2'
 rp.main()
def main():
 global DEADLINE,ACTIVE_START,ACTIVE_PRIOR,ACTIVE_PATH,ACTIVE_LAST
 import psutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(parents=True,exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 write('config.json',dict(ns=NS_MATCH,B=2,R=4,total=40,lambda_nn=LAM,seed=301,max_job_seconds=14400,criteria='unchanged sweep.job plus two perturbations; strict verdict retained',data='existing identical affine/ridge training and evaluation contexts',scope='common subset only; larger grid and B/R await user selection'))
 done=[];pending=[]
 for n in NS_MATCH:
  for b in range(2):
   for r in range(4):
    key=f'n{n}_pool{b}_data{r}';jd=RUN/key;bp=BASE/key/'budget.json'
    if (jd/'accepted.json').exists():done.append(key);continue
    if (BASE/key/'finished.json').exists():pending.append(key);continue
    if not bp.exists():write(key+'/budget.json',dict(start=time.time(),deadline=time.time()+14400,includes_certificate=True))
    budget=json.loads(bp.read_text());DEADLINE=budget['deadline']
    ACTIVE_PATH=bp;ACTIVE_PRIOR=budget.get('active_seconds_used',0.0);ACTIVE_START=time.monotonic();ACTIVE_LAST=0.0
    flush_budget(True)
    write('status.json',dict(state='running',pid=os.getpid(),job=key,completed=len(done),total=40,updated=time.time()))
    try:
     ok=sw.job(n,b,r)
     if ok:done.append(key)
     else:pending.append(key)
     write(key+'/finished.json',dict(certified=ok,updated=time.time()))
    except Exception:
     pending.append(key);write(key+'/failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
     write(key+'/finished.json',dict(certified=False,updated=time.time()))
     print(traceback.format_exc(),flush=True)
    flush_budget(True)
    ACTIVE_PATH=None
    write('status.json',dict(state='running',pid=os.getpid(),last_job=key,completed=len(done),total=40,unresolved=pending,updated=time.time()))
  try:report()
  except Exception:write('report_error.json',dict(traceback=traceback.format_exc(),updated=time.time()))
  if all((RUN/f'n{n}_pool{b}_data{r}/accepted.json').exists() for b in range(2) for r in range(4)):
   write(f'tau_{n}_complete.json',dict(n=n,accepted=8,updated=time.time()))
 write('status.json',dict(state='complete' if not pending else 'needs_diagnosis',completed=len(done),total=40,unresolved=pending,updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:write('fatal_error.json',dict(traceback=traceback.format_exc()));raise
