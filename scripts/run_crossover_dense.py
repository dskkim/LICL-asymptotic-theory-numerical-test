"""User-authorized two-tau matched B6R6 study; resource-gated, checkpoint resumable."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,hashlib,traceback,subprocess,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import psutil
from licl.training.study import Study
from licl.runtime.storage import save_json
from licl.runtime.locking import lock
CONFIG=ROOT/'configs/ell9810_crossover_dense_b6r6.json'
def prepare(st):
 parent=ROOT/'runs'/st.c['parent_run'];old=json.loads((parent/'config.json').read_text())
 for k in ['d','k','ell','sigma','gamma','lambda_nn','lambda_theory','pool_seed_base','dataset_seed_base','icl_seed_base','idg_seed_base','init_seed','gradient_relative','objective_relative','prediction_RMS','evaluation_M']:
  assert st.c[k]==old[k],k
 for b in range(st.c['B']):
  for sp in ['icl','idg']:
   src=parent/'data'/f'eval_pool{b}_{sp}.npz';dst=st.run/'data'/src.name;dst.parent.mkdir(parents=True,exist_ok=True)
   if not dst.exists():shutil.copy2(src,dst)
   assert hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest()
 gate=json.loads((parent/'pilot_gate.json').read_text());assert gate['passed'];save_json(st.run/'pilot_gate.json',gate)
 count=len(st.c['ns'])*st.c['B']*st.c['R']
 save_json(st.run/'design.json',dict(total_datasets=count,total_results=count*len(st.c['models']),iterative_models=count*sum(m!='reduced_linear_attention' for m in st.c['models']),matched_models=st.c['models'],criteria_unchanged=True,eval_hashes_verified=True))
def worker(st):
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 with lock(st.run/'worker.lock',False):
  prepare(st);deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
  for recovery in [False,True]:
   for n in st.c['ns']:
    for b in range(st.c['B']):
     for r in range(st.c['R']):
      for model in sorted(st.c['models'],key=lambda m:m!='reduced_linear_attention'):
       key=st.key(n,b,r);out=st.run/model/key;marker=out/('recovery_done.json' if recovery else 'first_pass.json')
       if (out/'accepted.json').exists() or marker.exists():continue
       while not (st.run/'PRIORITIZE_TRAINING').exists() and psutil.virtual_memory().available < st.c['memory_min_available_gib']*1024**3:
        if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');return
        if time.time()>=deadline:st.write_status('time_limit');return
        st.write_status('waiting_memory',model=model,job=key,available_gib=psutil.virtual_memory().available/1024**3);time.sleep(30)
       if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');return
       if time.time()>=deadline:st.write_status('time_limit');return
       used=json.loads((out/'budget.json').read_text())['active_seconds_used'] if (out/'budget.json').exists() else 0
       left=min(st.c['recovery_cap_seconds']-used,deadline-time.time())
       if left<=5:continue
       st.write_status('running',model=model,job=key,recovery=recovery,active_seconds_used=used)
       try:
        rec=st.job(model,n,b,r,min(left,left if recovery else st.c['first_pass_seconds']))
        save_json(marker,dict(certified=rec['certified'],updated=time.time()))
       except Exception:save_json(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()));save_json(marker,dict(certified=False,error=True))
     # Refresh only after a complete pool pass; report incomplete ensembles explicitly.
     p=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/report_study.py'),'--config',str(st.config_path)],cwd=ROOT)
     if p.returncode:save_json(st.run/'report_failure.json',dict(code=p.returncode,updated=time.time()))
  counts={m:len(list((st.run/m).glob('n*/accepted.json'))) for m in st.c['models']}
  target=len(st.c['ns'])*st.c['B']*st.c['R']
  st.write_status('complete' if all(v==target for v in counts.values()) else 'needs_diagnosis',accepted=counts,total_per_model=target)
def supervise(st):
 with lock(st.run/'supervisor.lock',False):
  for attempt in range(3):
   with (st.run/'worker.log').open('ab') as o,(st.run/'error.log').open('ab') as e:
    p=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker','--config',str(st.config_path)],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW);code=p.wait()
   if code==0:return
   time.sleep(20)
  st.write_status('needs_diagnosis',reason='Three process exits; checkpoints preserved')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','worker','supervise']);ap.add_argument('--config',type=Path,default=CONFIG);a=ap.parse_args();st=Study(ROOT,a.config.resolve())
 {'prepare':prepare,'worker':worker,'supervise':supervise}[a.mode](st)
