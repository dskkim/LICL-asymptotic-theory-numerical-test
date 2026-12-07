"""Final worker: preserved solvers, certified reuse, deferred difficult jobs."""
from common import *
import argparse,traceback,subprocess
import psutil
import sweep as sw
import compare_continue as cc
import relaxed_stage1 as old
MODEL=None;BUDGET=None
base_check=s.checktime

def checked():
 if (RUN/'PAUSE_REQUESTED').exists():raise Exhausted('user pause')
 if BUDGET:BUDGET.check()
 base_check()
s.checktime=checked
Orig=sw.Curvature
class Timed(Orig):
 def evaluate(self,x):
  checked();return super().evaluate(x)
sw.Curvature=Timed
sw.inputs=inputs
s.cs.certify=old.dual_certificate
original_minimize=cc.minimize
def extended_minimize(*a,**kw):
 opts=dict(kw.get('options',{}));opts['maxiter']=200000 if kw.get('method')=='L-BFGS-B' else 10000
 if kw.get('method')=='L-BFGS-B':opts['maxfun']=1000000
 kw['options']=opts;return original_minimize(*a,**kw)
cc.minimize=extended_minimize

def canonical(n,b,r):
 return sw.RUN/key(n,b,r) if MODEL=='theory_full' else s.RUN/'jobs'/(key(n,b,r)+'_seed301')
def output(n,b,r):return RUN/MODEL/key(n,b,r)
def reuse(n,b,r):
 jd=canonical(n,b,r);out=output(n,b,r)
 if MODEL=='reduced_linear_attention':
  path=jd/'ridge.npz'
  if not path.exists():return False
  with np.load(path) as z:assert float(z['normal_residual'])<1e-8
  a=dict(train_mse=float(s.load(path)['train_mse']))
 else:
  if not (jd/'accepted.json').exists():return False
  a=read(jd/'accepted.json')
  if MODEL=='theory_full':
   assert a['certified'] and a['gradient_relative']<1e-3 and len(a['checks'])==2
   assert all(c['gradient_relative']<1e-3 and c['objective_relative_difference']<1e-7 and max(c['icl_RMS'],c['idg_RMS'])<1e-3 for c in a['checks'])
   path=jd/'predictions.npz';cp=a.get('recovery_source') or str(jd/'certified_candidate.npz')
   if not Path(cp).exists():cp=str(jd/'baseline/latest.npz')
   a['checkpoint']=cp
  else:
   src=Path(a['source']);path=src/'predictions.npz'
   assert read(src/'status.json')['converged'] and a['gradient_relative_to_penalty']<1e-3
   a['checkpoint']=str(src/'latest.npz')
   dual=src/'dual_acceptance.json'
   if dual.exists():assert read(dual)['relaxed_pass'];a['strict_pass']=read(dual)['strict_pass']
 h,eh=verify(path,n,b,r,a.get('train_hash'))
 a.update(n=n,pool=b,dataset=r,tau=n/900,model=MODEL,predictions=str(path),train_hash=h,eval_hashes=eh,provenance='canonical certified endpoint or direct ridge; original unchanged')
 save(out/'accepted.json',a);return True

def newest_affine(n,b,r):
 jd=canonical(n,b,r);out=output(n,b,r)
 paths=list(jd.rglob('latest.npz'))+list(out.glob('recovery_*/latest.npz'))
 for runname in ['recovery4h_20261117','tau_extension_20261116']:
  paths+=list((s.RUN/runname/jd.name).rglob('latest.npz'))
 paths=[p for p in paths if 'perturb' not in str(p)]
 for p in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True):
  with np.load(p) as z:
   if 'full_parameters' in z:return p
 raise RuntimeError('no recoverable affine checkpoint')

def affine(n,b,r,recovery):
 jd=canonical(n,b,r);out=output(n,b,r)
 if not recovery:
  answer=s.job(n,b,r,301)
  if answer:
   # New endpoints require independent two-perturbation certification.
   provisional=read(jd/'accepted.json');(jd/'accepted.json').replace(out/'provisional_acceptance.json')
   s.JOB_LIMIT=float('inf')
   src=Path(provisional['source'])
   if old.dual_certificate(src,n,'full',301,b,r):save(jd/'accepted.json',provisional);return reuse(n,b,r)
  return False
 t=s.Task(n,b,r,'full')
 roundno=len(list(out.glob('recovery_*')))
 while BUDGET.used()<BUDGET.cap-5:
  src=newest_affine(n,b,r);phase=out/f'recovery_{roundno:03d}';method='L-BFGS-B' if roundno%2==0 else 'trust-krylov';roundno+=1
  ok=cc.fit_method(t,s.load(src)['full_parameters'],phase,method,seconds=min(900,BUDGET.cap-BUDGET.used()))
  if ok:
   s.JOB_LIMIT=float('inf');cc.record(t,phase,jd,BUDGET.used());return reuse(n,b,r)
  s.JOB_LIMIT=float('inf')
 return False

def theory(n,b,r,recovery):
 jd=canonical(n,b,r);out=output(n,b,r)
 if not recovery:return sw.job(n,b,r) and reuse(n,b,r)
 z,ev=inputs(n,b,r);G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float)
 paths=[p for p in jd.rglob('latest.npz') if 'perturb' not in str(p)]
 if (jd/'certified_candidate.npz').exists():paths.append(jd/'certified_candidate.npz')
 if not paths:return False
 x=s.load(max(paths,key=lambda p:p.stat().st_mtime))['x'];meta=read(jd/'config.json')
 no=len(list(jd.glob('final_recovery_*')))
 while BUDGET.used()<BUDGET.cap-5:
  phase=key(n,b,r)+f'/final_recovery_{no:03d}';trust=no%2==1;no+=1
  opt=Timed(G,q,y,sw.C,sw.LAM)
  x,rec,pr=sw.fit(opt,x,ev,phase+'/baseline',warm_seconds=0 if trust else 600,trust_seconds=600 if trust else 0,blocks=300)
  if rec['gradient_relative']>=1e-3:continue
  checks=[]
  for j in range(2):
   rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(x));dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
   _,cr,cp=sw.fit(Timed(G,q,y,sw.C,sw.LAM),x+dx,ev,phase+f'/perturb{j}',warm_seconds=300,blocks=300)
   checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-rec['objective'])/max(rec['objective'],1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pr[sp])**2))) for sp in ev}))
  ok=all(c['gradient_relative']<1e-3 and c['objective_relative_difference']<1e-7 and max(c['icl_RMS'],c['idg_RMS'])<1e-3 for c in checks)
  record=dict(**meta,**rec,checks=checks,certified=ok,strict_pass=ok and all(max(c['icl_RMS'],c['idg_RMS'])<1e-5 for c in checks),recovery_source=str(sw.RUN/phase/'baseline/latest.npz'))
  sw.save(phase+'/result.json',record)
  if ok:
   if (jd/'predictions.npz').exists():shutil.copy2(jd/'predictions.npz',out/'pre_final_recovery_predictions.npz')
   sw.npz(key(n,b,r)+'/predictions.npz',**pr,train_hash=z['hash'],**{sp+'_hash':ev[sp]['hash'] for sp in ev})
   sw.save(key(n,b,r)+'/accepted.json',record);return reuse(n,b,r)
 return False
import shutil

def status(state,**kw):save(RUN/MODEL/'status.json',dict(state=state,pid=os.getpid(),updated=time.time(),**kw))
def report():
 try:subprocess.run([sys.executable,'-B',str(EXP/'report.py')],cwd=ROOT,check=True)
 except Exception:save(RUN/MODEL/'report_error.json',dict(traceback=traceback.format_exc()))

def main(model):
 global MODEL,BUDGET
 MODEL=model
 if model=="affine_full" and (RUN/"tau11_finite_policy.json").exists():
  import finite_tau11
  return finite_tau11.run()
 if model=='affine_full':
  # RLA worker is the only writer of ridge.npz; avoid cross-worker temporary-file races.
  def ridge_consumer(t,jd):
   path=jd/'ridge.npz'
   while not path.exists():
    checked()
    fail=RUN/'reduced_linear_attention'/key(t.n,t.b,t.r)/'failure.json'
    if fail.exists():raise RuntimeError('Direct ridge preparation failed; keep full job deferred')
    time.sleep(.5)
   z=s.load(path);assert str(z['train_hash'])==t.hash and float(z['normal_residual'])<1e-8
  s.ridge=ridge_consumer
 cpus={'affine_full':[4,5],'theory_full':[6,7],'reduced_linear_attention':[2,3]}[model]
 psutil.Process().cpu_affinity(cpus);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 with lock(RUN/model/'worker.lock',False):
  # Original canonical run lock avoids overlap with earlier workers.
  original=sw.RUN/'worker.lock' if model=='theory_full' else s.RUN/('worker.lock' if model=='affine_full' else 'ridge_final.lock')
  with lock(original,False):
   for recovery in ([False] if model=='reduced_linear_attention' else [False,True]):
    for n,b,r in jobs():
     out=output(n,b,r);out.mkdir(parents=True,exist_ok=True)
     if (RUN/'PAUSE_REQUESTED').exists():status('paused_by_user');return
     s.LIMIT=s.JOB_LIMIT=float('inf');BUDGET=None
     if (out/'accepted.json').exists():continue
     if reuse(n,b,r):continue
     hold=RUN/'tau_holds.json'
     if model!='reduced_linear_attention' and hold.exists() and n in read(hold).get('held_ns',[]):
      save(out/'held_for_diagnosis.json',dict(n=n,reason='user requested other tau first; diagnose before release',updated=time.time()))
      continue
     if recovery and (out/'recovery_finished.json').exists():continue
     if not recovery and (out/'first_pass.json').exists():continue
     status('running',job=key(n,b,r),phase='recovery' if recovery else 'first_pass')
     if model=='reduced_linear_attention':
      try:
       jd=canonical(n,b,r);jd.mkdir(parents=True,exist_ok=True);s.ridge(s.Task(n,b,r,'full'),jd);reuse(n,b,r)
      except Exception:save(out/'failure.json',dict(traceback=traceback.format_exc()))
      continue
     # Reuse unfinished factors; known old failures go directly to deferred queue.
     jd=canonical(n,b,r)
     if not recovery and ((jd/'failed.json').exists() or (jd/'result.json').exists()):
      save(out/'first_pass.json',dict(certified=False,reason='existing uncertified endpoint deferred'));continue
     seed_used=0
     if model=='theory_full':
      bp=ROOT/'runs/theory_full_kqv_match_existing_v2'/key(n,b,r)/'budget.json'
      if bp.exists():seed_used=read(bp).get('active_seconds_used',0)
     if model=='affine_full':
      old_result=s.RUN/'recovery4h_20261117'/jd.name/'recovery_result.json'
      if old_result.exists() and not read(old_result).get('certified'):
       save(out/'recovery_finished.json',dict(certified=False,reason='previous approved recovery exhausted; needs separate diagnosis'));continue
     BUDGET=ActiveBudget(out/'budget.json',14400,seed_used);BUDGET.phase(max(0,(14400 if recovery else 1800)-BUDGET.prior))
     ok=False
     try:ok=theory(n,b,r,recovery) if model=='theory_full' else affine(n,b,r,recovery)
     except (Exhausted,s.Deadline):save(out/'last_stop.json',dict(reason='bounded compute phase',used=BUDGET.used()))
     except Exception:save(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
     finally:BUDGET.finish();BUDGET=None;s.JOB_LIMIT=float('inf')
     if (RUN/'PAUSE_REQUESTED').exists():status('paused_by_user');return
     save(out/('recovery_finished.json' if recovery else 'first_pass.json'),dict(certified=bool(ok),updated=time.time()))
     if r in [3,7]:report()
    report()
   accepted=len(list((RUN/model).glob('n*/accepted.json')))
   status('complete' if accepted==704 else 'needs_diagnosis',accepted=accepted,total=704)
   report()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--model',required=True,choices=['affine_full','theory_full','reduced_linear_attention']);args=parser.parse_args()
 try:main(args.model)
 except Exception:
  save(RUN/args.model/'fatal_error.json',dict(traceback=traceback.format_exc(),updated=time.time()));raise
