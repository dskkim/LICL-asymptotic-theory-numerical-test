"""One independent same-pool candidate; preserve original and promote only if certified."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,hashlib,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import psutil
from licl.training.study import Study
from licl.runtime.storage import save_json
from licl.runtime.locking import lock

def main():
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_tau13_newrealization.json');parent=ROOT/'runs'/st.c['parent_run'];key='n1170_pool3_data4'
 with lock(st.run/'worker.lock',False):
  try:
   gate=json.loads((parent/'pilot_gate.json').read_text());save_json(st.run/'pilot_gate.json',gate)
   (st.run/'data').mkdir(exist_ok=True)
   for sp in ['icl','idg']:
    src=parent/'data'/f'eval_pool3_{sp}.npz';dst=st.run/'data'/src.name
    if not dst.exists():shutil.copy2(src,dst)
    assert hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest()
   st.write_status('preparing_independent_dataset',job=key)
   z,ev=st.inputs(1170,3,4);old=st.load(parent/'data/n1170_pool3_data2.npz');assert str(z['hash'])!=str(old['hash'])
   save_json(st.run/'provenance.json',dict(pool=3,dataset=4,seed=2247004,train_hash=str(z['hash']),old_train_hash=str(old['hash']),eval_hashes={s:str(e['hash']) for s,e in ev.items()},selection='unchanged certification, not test error',original_preserved=True))
   st.ridge(1170,3,4,z,ev)
   for model in ['affine_full','theory_full']:
    out=st.run/model/key
    while not (out/'accepted.json').exists():
     used=json.loads((out/'budget.json').read_text())['active_seconds_used'] if (out/'budget.json').exists() else 0
     left=min(st.c['recovery_cap_seconds']-used,gate['main_deadline']-time.time())
     if left<=5:st.write_status('budget_exhausted_original_retained',model=model,job=key);return
     if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');return
     st.write_status('running',model=model,job=key,active_seconds_used=used)
     st.job(model,1170,3,4,min(600,left))
   mapping=json.loads((ROOT/'configs/ell9810_tau14_replacement.json').read_text())
   mapping['n1170_pool3_data2']=dict(run='runs/ell9810_tau13_newrealization_v1',job=key,reason='User-authorized same-pool new realization; both full models passed unchanged certification. Convergence-selected replacement, not test-error selection. Original preserved.')
   save_json(ROOT/'configs/ell9810_certified_replacements.json',mapping)
   save_json(st.run/'promotion.json',dict(original='n1170_pool3_data2',replacement=key,all_architectures_matched=True,original_preserved=True,updated=time.time()))
   st.write_status('complete_candidate_certified',job=key)
  except Exception:
   save_json(st.run/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()));st.write_status('failed_original_retained');raise
if __name__=='__main__':main()
