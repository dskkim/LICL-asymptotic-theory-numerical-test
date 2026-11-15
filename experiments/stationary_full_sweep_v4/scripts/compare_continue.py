"""Matched optimizer comparison, then conditional B2/R4 continuation only."""
from support import *
import support as s
import msvcrt, traceback, subprocess
from scipy.optimize import minimize

BASE=RUN/'optimizer_compare_20261115'

def fit_method(t,initial,out,method,seconds=900):
 out.mkdir(parents=True,exist_ok=True);s.JOB_LIMIT=min(s.LIMIT,time.time()+seconds)
 c=Conditional(t);x=initial[c.free].copy();start=time.monotonic();count=0
 rec,pp=t.metrics(c.evaluate(x)[2][t.mask],0,0);hist=[rec]
 def save(xk):
  nonlocal count,pp
  _,_,v,_=c.evaluate(xk);rr,newpp=t.metrics(v[t.mask],count,time.monotonic()-start,pp)
  rr['objective_relative_change']=abs(rr['objective']-hist[-1]['objective'])/max(rr['objective'],1e-12)
  hist.append(rr);pp=newpp
  save_npz(out/'latest.npz',full_parameters=v,iteration=count,seconds=rr['seconds'],stable=0)
  save_npz(out/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3])
  save_json(out/'history.json',hist);save_json(out/'status.json',dict(state='running',converged=False,method=method,train_hash=t.hash,**rr))
  print(method,t.name,count,rr['objective'],rr['gradient_relative_to_penalty'],flush=True)
 def cb(xk):
  nonlocal count
  count+=1
  if count%5==0:save(xk)
 save(x)
 try:
  opts=dict(maxiter=1500,gtol=1e-8)
  if method=='L-BFGS-B':opts.update(maxcor=30,maxls=40,ftol=1e-15)
  else:opts.update(initial_trust_radius=.1,max_trust_radius=10.)
  res=minimize(c.fun,x,jac=True,method=method,hess=(lambda z:pn.reduced_hessian(c,z)/vp.LNN) if method=='trust-krylov' else None,callback=cb,options=opts)
  save(res.x);reason=str(res.message)
 except Deadline:reason='comparison_time_limit'
 # Independent existing two-perturbation certificate, unchanged criteria.
 s.JOB_LIMIT=min(s.LIMIT,time.time()+300)
 status=json.loads((out/'status.json').read_text());status['state']=reason;save_json(out/'status.json',status)
 passed=False
 if status['gradient_relative_to_penalty']<CFG['gradient_relative']:
  try:passed=cs.certify(out,t.n,'full',301,t.b,t.r)
  except Deadline:pass
 if passed:validate_endpoint(out,t)
 save_json(out/'outcome.json',dict(passed=passed,method=method,reason=reason,wall_seconds=time.monotonic()-start))
 return passed

def record(t,out,jd,elapsed):
 rr=validate_endpoint(out,t)
 save_json(jd/'accepted.json',dict(n=t.n,tau=t.n/900,pool=t.b,dataset=t.r,seed=301,source=str(out),reused=False,wall_seconds=elapsed,train_hash=t.hash,**rr))

def main():
 import psutil
 psutil.Process().cpu_affinity(CFG['cpus']);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 bp=BASE/'budget.json'
 if not bp.exists():save_json(bp,dict(start=time.time(),deadline=time.time()+12*3600,comparison_seconds_per_method=900,certificate_seconds=300,maximum_models=56))
 s.LIMIT=json.loads(bp.read_text())['deadline'];s.JOB_LIMIT=s.LIMIT
 t=Task(945,0,0,'full');src=RUN/'jobs/n945_pool0_data0_seed301/projected_full_n945_seed301/latest.npz'
 initial_path=BASE/'initial_iteration500.npz'
 if not initial_path.exists():shutil.copy2(src,initial_path)
 initial=load(initial_path)['full_parameters'];c=Conditional(t);x=initial[c.free];hh=pn.reduced_hessian(c,x)
 rng=np.random.default_rng(821513);checks=[]
 for j in range(3):
  z=rng.normal(size=len(x));z/=np.linalg.norm(z);exact=hh@z;errs=[]
  for eps in [1e-3,5e-4,2.5e-4]:
   fd=(c.evaluate(x+eps*z)[1]-c.evaluate(x-eps*z)[1])/(2*eps)
   errs.append(float(np.linalg.norm(fd-exact)/max(np.linalg.norm(exact),1e-14)))
  checks.append(errs)
 valid=all(min(e)<1e-4 for e in checks)
 save_json(BASE/'curvature_validation.json',dict(passed=valid,relative_HVP_errors=checks,epsilons=[1e-3,5e-4,2.5e-4],symmetry_error=float(np.linalg.norm(hh-hh.T)),checkpoint_sha256=hashlib.sha256(initial_path.read_bytes()).hexdigest()))
 print('HVP',valid,checks,flush=True)
 if not valid:save_json(BASE/'status.json',dict(state='curvature_validation_failed'));return
 results=[]
 for method in ['L-BFGS-B','trust-krylov']:
  save_json(BASE/'status.json',dict(state='comparing',method=method,pid=os.getpid()))
  out=BASE/method
  passed=fit_method(t,initial,out,method)
  results.append(dict(method=method,passed=passed,source=str(out),**{'seconds':json.loads((out/'outcome.json').read_text())['wall_seconds']}))
 save_json(BASE/'comparison.json',results)
 passed=[r for r in results if r['passed']]
 if not passed:save_json(BASE/'status.json',dict(state='no_certified_method',results=results));return
 chosen=min(passed,key=lambda z:z['seconds']);save_json(BASE/'selection.json',dict(selected=chosen,criterion='Existing independent stationarity certificate, then measured runtime; no peak-based selection'))
 s.JOB_LIMIT=s.LIMIT;record(t,Path(chosen['source']),RUN/'jobs/n945_pool0_data0_seed301',chosen['seconds'])
 # Stage one only. Preserve accepted jobs and stop on any new uncertified model.
 for b in range(2):
  for n in [630,450,900,405,495,855,945]:
   for r in range(4):
    s.JOB_LIMIT=s.LIMIT;s.checktime();jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301'
    save_json(BASE/'status.json',dict(state='stage1_running',n=n,pool=b,dataset=r,pid=os.getpid(),deadline=s.LIMIT))
    result=s.job(n,b,r,301)
    if result is None:
     s.JOB_LIMIT=s.LIMIT;task=Task(n,b,r,'full');old=jd/f'projected_full_n{n}_seed301/latest.npz';out=jd/('recovery_'+chosen['method'])
     ok=fit_method(task,load(old)['full_parameters'],out,chosen['method'])
     if not ok:save_json(BASE/'status.json',dict(state='blocked_on_unconverged_model',n=n,pool=b,dataset=r));return
     s.JOB_LIMIT=s.LIMIT;record(task,out,jd,json.loads((out/'outcome.json').read_text())['wall_seconds'])
    if r==3:subprocess.run([sys.executable,'-B',str(EXP/'scripts/report.py')],cwd=ROOT,check=True)
 save_json(BASE/'status.json',dict(state='stage1_complete',completed=56,maximum_models=56))
 save_json(ROOT/'results/tables/stationary_full_sweep_v4/milestone_B2_R4.json',dict(stage='B2_R4',completed=56,total=56,utc=datetime.now().astimezone().isoformat()))
 try:
  from publish import publish
  save_json(BASE/'publish.json',publish('Complete certified stationary full KQV first stage'))
 except Exception:save_json(BASE/'publish.json',dict(error=traceback.format_exc()))

if __name__=='__main__':
 try:main()
 except Deadline:save_json(BASE/'status.json',dict(state='time_limit',note='Checkpoints preserved; no deadline extension'))
 except Exception:
  save_json(BASE/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise

