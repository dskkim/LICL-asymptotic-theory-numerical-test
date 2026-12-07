"""Exact parent reuse, then the authorized 6x6 peak extension. No import-time training."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,hashlib,argparse,subprocess,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import psutil
from licl.training.study import Study
from licl.runtime.storage import save_json
from licl.runtime.locking import lock
CONFIG=ROOT/'configs/ell9810_peak_b6r6.json'
def prepare(st):
 parent=ROOT/'runs'/st.c['parent_run'];old=json.loads((parent/'config.json').read_text())
 changed={'run_id','B','R','ns','parent_run','models','reuse'}
 for k,v in old.items():
  if k not in changed:assert st.c[k]==v,k
 assert old['B']==old['R']==5 and st.c['B']==st.c['R']==6
 manifest=[]
 def copy(src,dst):
  dst.parent.mkdir(parents=True,exist_ok=True)
  digest=hashlib.sha256(src.read_bytes()).hexdigest()
  if dst.exists():assert hashlib.sha256(dst.read_bytes()).hexdigest()==digest
  else:shutil.copy2(src,dst)
  return digest
 for b in range(5):
  for sp in ['icl','idg']:copy(parent/'data'/f'eval_pool{b}_{sp}.npz',st.run/'data'/f'eval_pool{b}_{sp}.npz')
 for n in st.c['ns']:
  assert n in old['ns']
  for b in range(5):
   for r in range(5):
    key=st.key(n,b,r);copy(parent/'data'/f'{key}.npz',st.run/'data'/f'{key}.npz')
    for m in st.c['models']:
     src=parent/m/key;dst=st.run/m/key;rec=json.loads((src/'accepted.json').read_text());assert rec['certified']
     pred=Path(rec.get('predictions',src/'predictions.npz'));digest=copy(pred,dst/'predictions.npz')
     rec['predictions']=str(dst/'predictions.npz');rec['reused_from']=str(src/'accepted.json')
     if not (dst/'accepted.json').exists():save_json(dst/'accepted.json',rec)
     manifest.append(dict(model=m,job=key,source=str(src),prediction_sha256=digest))
 assert len(manifest)==300
 save_json(st.run/'reuse_manifest.json',dict(reused_per_model=150,new_per_model=66,records=manifest))
 gate=json.loads((parent/'pilot_gate.json').read_text());assert gate['passed']
 gate['extension_source']=str(parent/'pilot_gate.json');save_json(st.run/'pilot_gate.json',gate)
def worker(st):
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
 with lock(st.run/'worker.lock',False):
  for recovery in [False,True]:
   for n in st.c['ns']:
    for b in range(6):
     for r in range(6):
      for m in ['reduced_linear_attention','theory_full']:
       out=st.run/m/st.key(n,b,r)
       if (out/'accepted.json').exists():continue
       if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');return
       if time.time()>=deadline:st.write_status('time_limit');return
       marker='recovery_done.json' if recovery else 'first_pass.json'
       if (out/marker).exists():continue
       used=json.loads((out/'budget.json').read_text()).get('active_seconds_used',0) if (out/'budget.json').exists() else 0
       remain=st.c['recovery_cap_seconds']-used
       if remain<=5:continue
       st.write_status('running',model=m,job=st.key(n,b,r),recovery=recovery)
       try:
        result=st.job(m,n,b,r,min(remain,remain if recovery else st.c['first_pass_seconds'],deadline-time.time()))
        save_json(out/marker,dict(certified=result['certified'],updated=time.time()))
       except Exception:save_json(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/report_study.py'),'--config',str(CONFIG)],cwd=ROOT,check=True)
  counts={m:len(list((st.run/m).glob('n*/accepted.json'))) for m in st.c['models']}
  st.write_status('complete' if all(v==216 for v in counts.values()) else 'needs_diagnosis',accepted=counts,total_per_model=216)
def supervise(st):
 with lock(st.run/'supervisor.lock',False):
  for attempt in range(3):
   with (st.run/'worker.log').open('ab') as o,(st.run/'error.log').open('ab') as e:
    p=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker'],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW)
    code=p.wait()
   if code==0:return
   time.sleep(20)
  st.write_status('needs_diagnosis',reason='Three worker process exits; checkpoints preserved')

def queue(st):
 # Wait for the parent to finish; no overlapping optimization or duplicate jobs.
 parent=ROOT/'runs'/st.c['parent_run']
 deadline=json.loads((parent/'pilot_gate.json').read_text())['main_deadline']
 with lock(st.run/'queue.lock',False):
  while True:
   if (st.run/'PAUSE_REQUESTED').exists():st.write_status('paused');return
   if time.time()>=deadline:st.write_status('time_limit');return
   path=parent/'status.json';status=json.loads(path.read_text()) if path.exists() else {}
   state=status.get('state')
   if state=='complete':
    assert all(len(list((parent/m).glob('n*/accepted.json')))==150 for m in st.c['models'])
    prepare(st);st.write_status('starting');supervise(st);return
   if state in ['needs_diagnosis','paused','time_limit']:
    st.write_status('blocked_parent',parent_state=state);return
   st.write_status('queued',parent_state=state,parent_job=status.get('job'))
   time.sleep(30)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','worker','supervise','queue']);args=a.parse_args();st=Study(ROOT,CONFIG)
 {'prepare':prepare,'worker':worker,'supervise':supervise,'queue':queue}[args.mode](st)
