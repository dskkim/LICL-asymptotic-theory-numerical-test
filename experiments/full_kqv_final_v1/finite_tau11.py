"""User-authorized finite-budget tau=1.1 endpoints; never relabel as converged."""
from common import *
import sys
w=sys.modules.get("__main__")
if not hasattr(w,"newest_affine"):
 import worker as w
import shutil, traceback, psutil
POLICY=RUN/'tau11_finite_policy.json'

def plateau(records):
 if len(records)<3:return False,None
 a=records[-1]; older=[z for z in records[:-1] if a['active_seconds']-z['active_seconds']>=1700]
 if a['active_seconds']<3600 or not older:return False,None
 z=older[-1]
 with np.load(z['predictions']) as p,np.load(a['predictions']) as q:
  drift={sp:float(np.sqrt(np.mean((q[sp]-p[sp])**2))/max(1.,np.sqrt(np.mean(p[sp]**2)))) for sp in ['idg','icl']}
 gap=abs(a['objective']-z['objective'])/max(abs(z['objective']),1e-15)
 # Two consecutive 15-minute endpoints must each remain close to the window start.
 for mid in records:
  if z['active_seconds']<mid['active_seconds']<a['active_seconds']:
   with np.load(z['predictions']) as p,np.load(mid['predictions']) as q:
    for sp in drift:drift[sp]=max(drift[sp],float(np.sqrt(np.mean((q[sp]-p[sp])**2))/max(1.,np.sqrt(np.mean(p[sp]**2)))))
   gap=max(gap,abs(mid['objective']-z['objective'])/max(abs(z['objective']),1e-15))
 check=dict(window_seconds=a['active_seconds']-z['active_seconds'],objective_relative=gap,prediction_relative_RMS=drift,certificate=False)
 return gap<.01 and max(drift.values())<.01,check

def source(b,r):
 p=w.newest_affine(990,b,r)
 extra=RUN/'affine_extra_20261123/round_020/latest.npz'
 if (b,r)==(0,2) and extra.exists() and extra.stat().st_mtime>p.stat().st_mtime:p=extra
 return p

def finish(b,r,reason,checks=None):
 out=w.output(990,b,r);src=source(b,r);pred=src.parent/'predictions.npz'
 h,eh=verify(pred,990,b,r)
 dest=out/'finite_budget_endpoint';dest.mkdir(exist_ok=True)
 for name in ['latest.npz','predictions.npz','status.json','history.json']:
  if (src.parent/name).exists():shutil.copy2(src.parent/name,dest/name)
 save(out/'finite_budget.json',dict(n=990,tau=1.1,pool=b,dataset=r,certified=False,reason=reason,plateau=checks,checkpoint=str(dest/'latest.npz'),predictions=str(dest/'predictions.npz'),source=str(src),train_hash=h,eval_hashes=eh,budget=read(out/'budget.json') if (out/'budget.json').exists() else None,updated=time.time(),warning='Finite optimization budget, not a stationarity certificate; mixed historical budgets.'))

def summary():
 counts=dict(certified=0,finite_budget=0,pending=0)
 for b in range(8):
  for r in range(8):
   out=w.output(990,b,r)
   counts['certified' if (out/'accepted.json').exists() else 'finite_budget' if (out/'finite_budget.json').exists() else 'pending']+=1
 save(RUN/'tau11_finite_summary.json',dict(**counts,updated=time.time()))
 return counts

def run():
 w.MODEL='affine_full';psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 policy=read(POLICY)
 with lock(RUN/'affine_full/worker.lock',False),lock(s.RUN/'worker.lock',False):
  for n,b,r in jobs():
   if n!=990:continue
   out=w.output(n,b,r)
   if (out/'accepted.json').exists() or (out/'finite_budget.json').exists():continue
   if (RUN/'PAUSE_REQUESTED').exists():w.status('paused_by_user');return
   w.status('running',job=key(n,b,r),phase='finite_budget_tau11',deadline=policy['deadline'])
   if time.time()>policy['deadline']:w.status('needs_diagnosis',reason='finite-budget overall deadline',**summary());return
   if (out/'budget.json').exists() and not (out/'budget_before_finite_policy.json').exists():shutil.copy2(out/'budget.json',out/'budget_before_finite_policy.json')
   old=s.RUN/'recovery4h_20261117'/(key(n,b,r)+'_seed301')/'recovery_result.json'
   prior=read(out/'budget.json').get('active_seconds_used',0) if (out/'budget.json').exists() else 0
   if prior>=7200 or (old.exists() and not read(old).get('certified')):
    finish(b,r,'Historical training already exceeds new 2h cap; endpoint retained');summary();continue
   attempts=read(out/'finite_attempts.json').get('count',0) if (out/'finite_attempts.json').exists() else 0
   if attempts>=3:continue
   save(out/'finite_attempts.json',dict(count=attempts+1,updated=time.time()))
   w.BUDGET=ActiveBudget(out/'budget.json',7200);s.LIMIT=policy['deadline'];s.JOB_LIMIT=float('inf')
   records=read(out/'finite_progress.json') if (out/'finite_progress.json').exists() else []
   reason='2h active budget reached';check=None;ok=False
   try:
    t=s.Task(n,b,r,'full');no=len(list(out.glob('recovery_*')))
    while w.BUDGET.used()<7190:
     src=source(b,r);phase=out/f'recovery_{no:03d}';method='L-BFGS-B' if no%2==0 else 'trust-krylov';no+=1
     try:ok=w.cc.fit_method(t,s.load(src)['full_parameters'],phase,method,seconds=min(900,7200-w.BUDGET.used()))
     except Exhausted:break
     s.JOB_LIMIT=float('inf')
     if ok:
      w.cc.record(t,phase,w.canonical(n,b,r),w.BUDGET.used());w.reuse(n,b,r);reason='certified';break
     rr=read(phase/'status.json');records.append(dict(active_seconds=w.BUDGET.used(),objective=rr['objective'],predictions=str(phase/'predictions.npz')));save(out/'finite_progress.json',records)
     stop,check=plateau(records)
     if stop:reason='30min plateau screening, NOT convergence';break
   except Exhausted:pass
   except s.Deadline:reason='overall deadline reached'
   except Exception:
    save(out/'finite_failure.json',dict(traceback=traceback.format_exc(),updated=time.time()));continue
   finally:
    w.BUDGET.finish();w.BUDGET=None;s.LIMIT=s.JOB_LIMIT=float('inf')
   if (RUN/'PAUSE_REQUESTED').exists():w.status('paused_by_user');return
   if not ok:finish(b,r,reason,check)
   summary()
  counts=summary();w.status('needs_diagnosis' if counts['pending'] else 'finite_budget_complete',**counts)
