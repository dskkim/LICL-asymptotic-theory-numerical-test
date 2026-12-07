"""User-authorized additional two active hours for one exhausted affine job."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import psutil
from licl.training.study import Study
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
if __name__=='__main__':
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'affine_full/n1260_pool3_data1';status=st.run/'tau14_extension_status.json'
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 if (out/'discarded_by_user.json').exists():
  print('User-discarded realization: no restart');sys.exit(0)
 with lock(out/'extension.lock',False):
  approval=out/'extra_budget_20261125.json'
  if not approval.exists():
   used=json.loads((out/'budget.json').read_text())['active_seconds_used']
   backup=out/'before_extra_budget_20261125';backup.mkdir(exist_ok=True)
   for name in ['baseline','result.json','budget.json','recovery_done.json']:
    src=out/name;dst=backup/name
    if src.is_dir():shutil.copytree(src,dst)
    elif src.exists():shutil.copy2(src,dst)
   save_json(approval,dict(user_authorized=True,additional_active_seconds=7200,prior_used=used,total_cap=used+7200,job='n1260_pool3_data1',original_config_hash=st.hash,criteria_unchanged=True,updated=time.time()))
  override=json.loads(approval.read_text());st.c=dict(st.c,recovery_cap_seconds=override['total_cap'])
  deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline'];failures=0
  while not (out/'accepted.json').exists():
   used=json.loads((out/'budget.json').read_text())['active_seconds_used'];remaining=override['total_cap']-used
   state='paused' if (st.run/'PAUSE_REQUESTED').exists() else 'time_limit' if time.time()>=deadline else 'budget_exhausted' if remaining<=5 else None
   if state:save_json(status,dict(state=state,updated=time.time(),used=used,cap=override['total_cap']));break
   save_json(status,dict(state='running',pid=os.getpid(),updated=time.time(),used=used,cap=override['total_cap'],job='n1260_pool3_data1'))
   stamp=time.time_ns()
   if (out/'result.json').exists():shutil.copy2(out/'result.json',out/f'result_before_extra_{stamp}.json')
   try:
    result=st.job('affine_full',1260,3,1,min(remaining,deadline-time.time()))
    result['budget_override_file']=str(approval);save_json(out/'result.json',result)
    if result['certified']:
     save_json(out/'accepted.json',result);save_json(status,dict(state='complete',updated=time.time(),certified=True));break
   except Exception:
    failures+=1;save_json(out/f'extra_failure_{stamp}.json',dict(traceback=traceback.format_exc(),updated=time.time()))
    if failures>=3:save_json(status,dict(state='needs_diagnosis',updated=time.time()));break
