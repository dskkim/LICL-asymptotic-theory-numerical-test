"""Additional <=4h/job for the eight uncertified bias-free KQV checkpoints."""
from sweep import *
import sweep as sw
import subprocess
ORIGINAL=RUN;BASE=ROOT/'runs/theory_full_kqv_recovery4h_v1'
TARGETS=[(630,0,2)]+[(900,b,r) for b in range(2) for r in range(4) if (b,r)!=(1,0)]
class BudgetExpired(Exception):pass
DEADLINE=float('inf')
class TimedCurvature(Curvature):
 def evaluate(self,x):
  if time.time()>=DEADLINE:raise BudgetExpired()
  return super().evaluate(x)

def main():
 global DEADLINE
 import psutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(parents=True,exist_ok=True)
 lock=open(ORIGINAL/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 sw.RUN=BASE;p.RUN=BASE;done=[];pending=[]
 for n,b,r in TARGETS:
  key=f'n{n}_pool{b}_data{r}';old=ORIGINAL/key;jd=BASE/key;jd.mkdir(exist_ok=True)
  if (old/'accepted.json').exists():done.append(key);continue
  budget=jd/'budget.json'
  if not budget.exists():save(key+'/budget.json',dict(start=time.time(),deadline=time.time()+14400,includes_certificate=True))
  bd=json.loads(budget.read_text());DEADLINE=bd['deadline']
  source=old/'certified_candidate.npz';initial=jd/'initial.npz'
  if not initial.exists():
   shutil.copy2(source,initial);save(key+'/source.json',dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
  x=load(initial)['x'];previous=sorted(jd.glob('round_*/baseline/latest.npz'))
  if previous:x=load(previous[-1])['x']
  accepted=False;roundno=len(list(jd.glob('round_*')))
  try:
   z,ev=inputs(n,b,r);G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float)
   meta=json.loads((old/'config.json').read_text());assert str(z['hash'])==meta['train_hash']
   while time.time()<DEADLINE-10:
    phase=key+f'/round_{roundno:03d}';use_trust=roundno%2==1;roundno+=1
    opt=TimedCurvature(G,q,y,C,LAM)
    save('status.json',dict(state='running',pid=os.getpid(),job=key,round=roundno,completed=len(done),total=8,updated=time.time(),deadline=DEADLINE))
    x,rec,pr=fit(opt,x,ev,phase+'/baseline',warm_seconds=0 if use_trust else 1800,trust_seconds=1800 if use_trust else 0,blocks=500)
    if rec['gradient_relative']>=1e-3:continue
    checks=[]
    for j in range(2):
     rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(x));dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
     _,cr,cp=fit(TimedCurvature(G,q,y,C,LAM),x+dx,ev,phase+f'/perturb{j}',warm_seconds=900,blocks=500)
     checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-rec['objective'])/max(rec['objective'],1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pr[sp])**2))) for sp in ev}))
    accepted=len(checks)==2 and all(a['gradient_relative']<1e-3 and a['objective_relative_difference']<1e-7 and max(a['icl_RMS'],a['idg_RMS'])<1e-3 for a in checks)
    record=dict(**meta,**rec,checks=checks,certified=accepted,strict_pass=accepted and all(max(a['icl_RMS'],a['idg_RMS'])<1e-5 for a in checks),recovery_source=str(BASE/phase/'baseline/latest.npz'))
    save(phase+'/result.json',record)
    if accepted:
     # Preserve old failure and its predictions; only add acceptance and replace the public prediction pointer.
     shutil.copy2(old/'predictions.npz',jd/'pre_recovery_predictions.npz')
     npz(key+'/accepted_predictions.npz',**pr,train_hash=z['hash'],**{sp+'_hash':ev[sp]['hash'] for sp in ev})
     shutil.copy2(jd/'accepted_predictions.npz',old/'predictions.npz')
     save(key+'/accepted.json',record);shutil.copy2(jd/'accepted.json',old/'accepted.json');done.append(key);break
   if not accepted:pending.append(key)
  except BudgetExpired:pending.append(key)
  except Exception:pending.append(key);save(key+'/failure.json',dict(traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
  save(key+'/recovery_result.json',dict(certified=accepted,elapsed=time.time()-bd['start']))
  try:subprocess.run([sys.executable,'-B',str(ROOT/'experiments/theory_full_kqv_control/report_sweep.py')],cwd=ROOT,check=True)
  except Exception:save('report_error.json',dict(traceback=traceback.format_exc()))
  if all((ORIGINAL/f'n{n}_pool{bb}_data{rr}/accepted.json').exists() for bb in range(2) for rr in range(4)):
   save(f'tau_{n}_complete.json',dict(n=n,tau=n/900,accepted=8,updated=time.time()))
 save('status.json',dict(state='complete' if not pending else 'needs_diagnosis',completed=len(done),total=8,unresolved=pending,updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:p.RUN=BASE;save('fatal_error.json',dict(traceback=traceback.format_exc()));raise
