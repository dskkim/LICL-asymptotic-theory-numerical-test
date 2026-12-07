"""Complete the matched bias-free control for the user-approved replacement sample."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from licl.training.study import Study
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
import psutil
if __name__=='__main__':
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_tau14_newrealization.json')
 out=st.run/'theory_full/n1260_pool3_data4';status=st.run/'replacement_status.json'
 with lock(st.run/'replacement.lock',False):
  deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
  while not (out/'accepted.json').exists():
   used=json.loads((out/'budget.json').read_text())['active_seconds_used'] if (out/'budget.json').exists() else 0
   left=min(7200-used,deadline-time.time())
   if left<=5:save_json(status,dict(state='budget_exhausted',updated=time.time()));sys.exit()
   save_json(status,dict(state='running',pid=os.getpid(),updated=time.time()))
   st.job('theory_full',1260,3,4,min(left,900 if used==0 else left))
  subprocess.run([sys.executable,str(ROOT/'scripts/report_study.py'),'--config',str(ROOT/'configs/ell9810_b4r4.json'),'--replacements',str(ROOT/'configs/ell9810_tau14_replacement.json')],check=True,cwd=ROOT)
  save_json(status,dict(state='complete',updated=time.time()))
