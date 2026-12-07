"""User-approved isolated continuation of the exhausted affine endpoint."""
from common import *
import compare_continue as cc
import relaxed_stage1 as old
import psutil,traceback,shutil
OUT=RUN/'affine_extra_20261123'
SRC=s.RUN/'recovery4h_20261117/n990_pool0_data2_seed301/round_006/latest.npz'
proc=psutil.Process();proc.cpu_affinity([2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
s.cs.certify=old.dual_certificate
budget=None;phase=None;last_status=0
def deadline():
 p=OUT/'deadline.json'
 return read(p)['deadline_epoch'] if p.exists() else float('inf')
base_check=s.checktime

def status(state,**kw):
 info=dict(state=state,pid=os.getpid(),updated=time.time(),cpu_affinity=proc.cpu_affinity(),source=str(SRC),additional_active_seconds=budget.used() if budget else 0,**kw)
 if phase is not None:
  info['phase']=str(phase)
  p=phase/'status.json'
  if p.exists():
   r=read(p);info['metrics']=r
   info['gradient_threshold_multiple']=r.get('gradient_relative_to_penalty',float('nan'))/1e-3
   info['iteration_objective_change_multiple']=r.get('objective_relative_change',float('nan'))/1e-7
   info['iteration_prediction_RMS_multiples']={k:r.get(k+'_prediction_change_RMS',float('nan'))/1e-3 for k in ['icl','idg']}
  cert=phase/'dual_acceptance.json'
  info['certificate_available']=cert.exists()
  if cert.exists():info['certificate']=read(cert)
 info['note']='Iteration drift is not an independent perturbation certificate. Strict RMS1e-5 also retained.'
 save(OUT/'status.json',info)

def check():
 global last_status
 if time.time()>=deadline():raise s.Deadline('user absolute deadline')
 if (RUN/'PAUSE_REQUESTED').exists() or (OUT/'PAUSE_REQUESTED').exists():raise s.Deadline('user pause')
 try:budget.check()
 except Exhausted:raise s.Deadline('additional active budget')
 if time.monotonic()-last_status>30:
  last_status=time.monotonic();status('running')
 base_check()
s.checktime=check

def main():
 global budget,phase
 OUT.mkdir(exist_ok=True)
 with lock(OUT/'worker.lock',False):
  prior=read(OUT/'budget.json').get('active_seconds_used',0) if (OUT/'budget.json').exists() else 0
  cap=prior+max(0,deadline()-time.time()) if (OUT/'deadline.json').exists() else 14400
  budget=ActiveBudget(OUT/'budget.json',cap)
  try:
   if (OUT/'complete.json').exists():return
   if not (OUT/'source.json').exists():
    save(OUT/'source.json',dict(source=str(SRC),sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),original_budget_seconds=14400,additional_cap_seconds=14400,authorization='2026-11-23 user requested parallel continuation',criteria=dict(gradient=1e-3,objective=1e-7,prediction=1e-3,strict_prediction=1e-5)))
   s.LIMIT=s.JOB_LIMIT=float('inf');t=s.Task(990,0,2,'full');errors=0
   while budget.used()<budget.cap-5 and time.time()<deadline():
    if (RUN/'PAUSE_REQUESTED').exists() or (OUT/'PAUSE_REQUESTED').exists():status('paused_by_user');return
    paths=list(OUT.glob('round_*/latest.npz'));src=max(paths,key=lambda p:p.stat().st_mtime) if paths else SRC
    number=len(list(OUT.glob('round_*')));phase=OUT/f'round_{number:03d}'
    method='trust-krylov' if number%2==0 else 'L-BFGS-B'
    s.LIMIT=s.JOB_LIMIT=float('inf');status('running',method=method)
    try:
     ok=cc.fit_method(t,s.load(src)['full_parameters'],phase,method,seconds=min(1800,budget.cap-budget.used()))
     if ok:
      s.JOB_LIMIT=float('inf')
      jd=s.RUN/'jobs/n990_pool0_data2_seed301';cc.record(t,phase,jd,14399.160227775574+budget.used())
      a=read(jd/'accepted.json');h,eh=verify(phase/'predictions.npz',990,0,2,a['train_hash'])
      a.update(model='affine_full',checkpoint=str(phase/'latest.npz'),predictions=str(phase/'predictions.npz'),train_hash=h,eval_hashes=eh,provenance='user-approved isolated continuation of exhausted checkpoint',strict_pass=read(phase/'dual_acceptance.json')['strict_pass'])
      save(RUN/'affine_full/n990_pool0_data2/accepted.json',a);save(OUT/'complete.json',a);status('complete');return
    except s.Deadline:pass
    except Exception:
     errors+=1;save(OUT/f'error_{number:03d}.json',dict(traceback=traceback.format_exc(),updated=time.time()))
     if errors>=3:status('needs_diagnosis',reason='three exceptions; checkpoint preserved');return
    s.LIMIT=s.JOB_LIMIT=float('inf')
   status('time_limit')
  finally:budget.finish()
if __name__=='__main__':
 try:main()
 except Exception:
  OUT.mkdir(exist_ok=True);save(OUT/'fatal_error.json',dict(traceback=traceback.format_exc(),updated=time.time()));raise
