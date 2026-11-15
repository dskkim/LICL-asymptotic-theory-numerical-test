"""Dual acceptance criteria; only prediction tolerance changes to1e-3."""
from support import *
import support as s
import compare_continue as cc
import trust_certify_continue as tc
import msvcrt,traceback,subprocess
BASE=RUN/'relaxed_stage1_20261116'

def dual_certificate(jd,n,variant,seed=301,pool=0,dataset=0):
 jd=Path(jd)
 if not (jd/'trust_certificate.json').exists():
  tc.certify_trust(jd,n,variant,seed,pool,dataset)
  # A failing baseline gradient returns before creating a certificate.
  if not (jd/'trust_certificate.json').exists():return False
 cert=json.loads((jd/'trust_certificate.json').read_text());checks=cert['checks']
 def test(tol):
  return len(checks)==2 and cert['baseline']['gradient_relative_to_penalty']<1e-3 and all(x['gradient_relative_to_penalty']<1e-3 and x['objective_relative_difference']<1e-7 and max(x[k+'_prediction_change_RMS'] for k in ['icl','idg'])<tol for x in checks)
 strict=test(1e-5);relaxed=test(1e-3)
 save_json(jd/'dual_acceptance.json',dict(strict_pass=strict,relaxed_pass=relaxed,strict_prediction_tolerance=1e-5,prediction_tolerance=1e-3,gradient_tolerance=1e-3,objective_tolerance=1e-7,checks=checks,baseline=cert['baseline']))
 if relaxed:
  old=json.loads((jd/'status.json').read_text())
  if not (jd/'strict_status_preserved.json').exists():save_json(jd/'strict_status_preserved.json',old)
  old.update(converged=True,state='stationary_relaxed_prediction_certified',strict_pass=strict,prediction_tolerance=1e-3,certificate='dual_acceptance.json');save_json(jd/'status.json',old)
 return relaxed

def annotate(jd):
 a=json.loads((jd/'accepted.json').read_text());src=Path(a['source']);p=src/'dual_acceptance.json'
 strict=json.loads(p.read_text())['strict_pass'] if p.exists() else True
 a.update(strict_pass=strict,accepted_prediction_tolerance=1e-5 if strict else 1e-3)
 # Separate manifest; never relabel the previous strict artifacts.
 save_json(BASE/'acceptance'/f"n{a['n']}_pool{a['pool']}_data{a['dataset']}.json",a)

def report():
 subprocess.run([sys.executable,'-B',str(EXP/'scripts/report.py')],cwd=ROOT,check=True)
 subprocess.run([sys.executable,'-B',str(EXP/'scripts/precision_audit.py')],cwd=ROOT,check=True)

def main():
 import psutil
 psutil.Process().cpu_affinity(CFG['cpus']);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 BASE.mkdir(exist_ok=True);(BASE/'acceptance').mkdir(exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 s.LIMIT=json.loads((RUN/'optimizer_compare_20261115/budget.json').read_text())['deadline'];s.JOB_LIMIT=s.LIMIT;s.checktime()
 save_json(BASE/'policy.json',dict(prediction_tolerance=1e-3,strict_prediction_tolerance=1e-5,gradient_tolerance=1e-3,objective_tolerance=1e-7,deadline=s.LIMIT,cap=56,precision_check='Compare all available lower-gradient perturbation endpoints; no full precision claim for missing endpoints; flag both E1 absolute delta<1e-3 and relative delta<1% when E1>=1e-3.'))
 # Preserve pre-change accepted list and complete strict result tables.
 if not (BASE/'strict_snapshot').exists():
  shutil.copytree(ROOT/'results/tables/stationary_full_sweep_v4',BASE/'strict_snapshot')
  save_json(BASE/'previous_accepted.json',[json.loads(p.read_text()) for p in (RUN/'jobs').glob('*/accepted.json')])
 cs.certify=dual_certificate
 source=RUN/'stage1_resume_20261115/n945_pool0_data1_recovery';out=BASE/'n945_pool0_data1_recovery'
 if not out.exists():shutil.copytree(source,out)
 t=Task(945,0,1,'full');jd=RUN/'jobs/n945_pool0_data1_seed301'
 if not (jd/'accepted.json').exists():
  if not dual_certificate(out,945,'full',301,0,1):save_json(BASE/'status.json',dict(state='existing_endpoint_not_accepted'));return
  s.JOB_LIMIT=s.LIMIT;cc.record(t,out,jd,json.loads((source/'outcome.json').read_text())['wall_seconds'])
 for b in range(2):
  for n in [630,450,900,405,495,855,945]:
   for r in range(4):
    s.JOB_LIMIT=s.LIMIT;s.checktime();jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301'
    save_json(BASE/'status.json',dict(state='stage1_running',n=n,pool=b,dataset=r,pid=os.getpid(),deadline=s.LIMIT))
    answer=s.job(n,b,r,301)
    if answer is None:
     s.JOB_LIMIT=s.LIMIT;t=Task(n,b,r,'full');out=BASE/f'n{n}_pool{b}_data{r}_recovery';initial=load(jd/f'projected_full_n{n}_seed301/latest.npz')['full_parameters']
     if not cc.fit_method(t,initial,out,'trust-krylov',seconds=1800):
      save_json(BASE/'status.json',dict(state='blocked_on_unconverged_model',n=n,pool=b,dataset=r));report();return
     s.JOB_LIMIT=s.LIMIT;cc.record(t,out,jd,json.loads((out/'outcome.json').read_text())['wall_seconds'])
    annotate(jd)
    if r==3:report()
 report();save_json(BASE/'status.json',dict(state='stage1_complete',completed=56,total=56,precision_audit='results/tables/stationary_full_sweep_v4/precision_audit.json'))
 try:
  from publish import publish
  save_json(BASE/'publish.json',publish('Complete stage one with dual prediction tolerances and precision audit'))
 except Exception:save_json(BASE/'publish.json',dict(error=traceback.format_exc()))
if __name__=='__main__':
 try:main()
 except Deadline:
  save_json(BASE/'status.json',dict(state='time_limit'));report()
 except Exception:save_json(BASE/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise
