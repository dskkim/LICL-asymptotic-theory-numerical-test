"""Trust-region perturbation certificate; unchanged tests; stage one only."""
from support import *
import support as s
import compare_continue as cc
import msvcrt,traceback,subprocess
from scipy.optimize import minimize
BASE=RUN/'stage1_resume_20261115'

def certify_trust(jd,n,variant,seed=301,pool=0,dataset=0):
 jd=Path(jd);t=Task(n,pool,dataset,variant);v0=load(jd/'latest.npz')['full_parameters'];c=Conditional(t)
 _,_,v0,_=c.evaluate(v0[c.free]);base,p0=t.metrics(v0[t.mask],0,0);checks=[]
 if base['gradient_relative_to_penalty']>=CFG['gradient_relative']:return False
 for j in range(2):
  s.JOB_LIMIT=min(s.LIMIT,time.time()+900);out=jd/f'trust_perturb{j}';out.mkdir(exist_ok=True)
  warm=jd/f'certificate_perturb{j}.npz'
  if (out/'latest.npz').exists():initial=load(out/'latest.npz')['full_parameters'];source=str(out/'latest.npz')
  elif warm.exists():initial=load(warm)['full_parameters'];source=str(warm)
  else:
   rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(c.free));dx*=1e-3*np.linalg.norm(v0[c.free])/np.linalg.norm(dx);initial=v0.copy();initial[c.free]+=dx;source='original seeded relative perturbation 1e-3'
  save_json(out/'provenance.json',dict(source=source,seed=991201+j,baseline_sha256=hashlib.sha256((jd/'latest.npz').read_bytes()).hexdigest()))
  opt=Conditional(t);start=time.monotonic();count=0;last=None
  def snapshot(x):
   nonlocal last
   _,_,v,_=opt.evaluate(x);rr,pp=t.metrics(v[t.mask],count,time.monotonic()-start,p0)
   rr['objective_relative_difference']=abs(rr['objective']-base['objective'])/max(abs(base['objective']),1e-12)
   save_npz(out/'latest.npz',full_parameters=v,iteration=count,**pp)
   save_json(out/'status.json',dict(state='running',**rr));last=rr
   print('TRUST_CERT',n,pool,dataset,j,count,rr['gradient_relative_to_penalty'],rr['icl_prediction_change_RMS'],rr['idg_prediction_change_RMS'],flush=True)
  def callback(x):
   nonlocal count
   count+=1
   if count%5==0:snapshot(x)
  snapshot(initial[opt.free])
  try:
   result=minimize(opt.fun,initial[opt.free],jac=True,hess=lambda x:pn.reduced_hessian(opt,x)/vp.LNN,method='trust-krylov',callback=callback,options=dict(maxiter=500,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.))
   snapshot(result.x);reason=str(result.message)
  except Deadline:reason='time_limit'
  last['solver_message']=reason;checks.append(last);save_json(out/'status.json',dict(state='finished',**last));save_json(jd/'trust_certificate_progress.json',checks)
 passed=all(r['gradient_relative_to_penalty']<CFG['gradient_relative'] and r['objective_relative_difference']<CFG['objective_relative'] and max(r[k+'_prediction_change_RMS'] for k in ['icl','idg'])<CFG['prediction_drift'] for r in checks)
 save_json(jd/'trust_certificate.json',dict(passed=passed,baseline=base,checks=checks,note='Same original perturbations; prior L-BFGS endpoints continued where present; unchanged endpoint agreement criteria. Local robustness only.'))
 if passed:
  old=json.loads((jd/'status.json').read_text());old.update(converged=True,state='stationary_trust_perturbations_certified',certificate='trust_certificate.json');save_json(jd/'status.json',old)
 return passed

def main():
 import psutil
 psutil.Process().cpu_affinity(CFG['cpus']);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True);lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 budget=json.loads((RUN/'optimizer_compare_20261115/budget.json').read_text());s.LIMIT=budget['deadline'];s.JOB_LIMIT=s.LIMIT;s.checktime();save_json(BASE/'budget.json',dict(deadline=s.LIMIT,source='original comparison twelve-hour budget; not reset',maximum_models=56))
 cs.certify=certify_trust
 jd=RUN/'jobs/n945_pool0_data1_seed301';out=BASE/'n945_pool0_data1_recovery'
 save_json(BASE/'status.json',dict(state='recovering_dataset1',pid=os.getpid(),deadline=s.LIMIT,additional_optimizer_seconds=1800))
 if not (jd/'accepted.json').exists():
  t=Task(945,0,1,'full');initial=load(jd/'trust_certificate_recovery/latest.npz')['full_parameters']
  if not cc.fit_method(t,initial,out,'trust-krylov',seconds=1800):
   save_json(BASE/'status.json',dict(state='recovery_not_certified',n=945,pool=0,dataset=1));return
  s.JOB_LIMIT=s.LIMIT;cc.record(t,out,jd,json.loads((out/'outcome.json').read_text())['wall_seconds'])
 save_json(BASE/'recovery_complete.json',dict(passed=True,utc=datetime.now().astimezone().isoformat()))
 for b in range(2):
  for n in [630,450,900,405,495,855,945]:
   for r in range(4):
    s.JOB_LIMIT=s.LIMIT;s.checktime();jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301'
    save_json(BASE/'status.json',dict(state='stage1_running',n=n,pool=b,dataset=r,pid=os.getpid(),deadline=s.LIMIT))
    answer=s.job(n,b,r,301)
    if answer is None:
     s.JOB_LIMIT=s.LIMIT;t=Task(n,b,r,'full');output=BASE/f'n{n}_pool{b}_data{r}_recovery';initial=load(jd/f'projected_full_n{n}_seed301/latest.npz')['full_parameters']
     ok=cc.fit_method(t,initial,output,'trust-krylov')
     if not ok:save_json(BASE/'status.json',dict(state='blocked_on_unconverged_model',n=n,pool=b,dataset=r));return
     s.JOB_LIMIT=s.LIMIT;cc.record(t,output,jd,json.loads((output/'outcome.json').read_text())['wall_seconds'])
    if r==3:subprocess.run([sys.executable,'-B',str(EXP/'scripts/report.py')],cwd=ROOT,check=True)
 save_json(BASE/'status.json',dict(state='stage1_complete',completed=56,total=56));save_json(ROOT/'results/tables/stationary_full_sweep_v4/milestone_B2_R4.json',dict(completed=56,total=56,utc=datetime.now().astimezone().isoformat()))
 try:
  from publish import publish
  save_json(BASE/'publish.json',publish('Complete certified stationary full KQV first stage'))
 except Exception:save_json(BASE/'publish.json',dict(error=traceback.format_exc()))
if __name__=='__main__':
 try:main()
 except Deadline:save_json(BASE/'status.json',dict(state='time_limit'))
 except Exception:save_json(BASE/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise
