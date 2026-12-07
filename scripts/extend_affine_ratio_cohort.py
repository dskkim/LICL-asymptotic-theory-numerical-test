"""One extra active hour for the fixed, user-selected <1000x uncertified cohort."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,traceback,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from licl.training.study import Study
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
import psutil,numpy as np

def prepare(st,base):
 manifest=base/'manifest.json'
 if manifest.exists():return json.loads(manifest.read_text())
 rows=[]
 for out in sorted((st.run/'affine_full').glob('n*')):
  if (out/'accepted.json').exists() or (out/'discarded_by_user.json').exists() or not (out/'result.json').exists():continue
  rec=json.loads((out/'result.json').read_text());ratio=rec['gradient_relative']/st.c['gradient_relative']
  if ratio>=1000:continue
  used=json.loads((out/'budget.json').read_text())['active_seconds_used'];backup=base/'before'/out.name;backup.mkdir(parents=True,exist_ok=True)
  for name in ['baseline','result.json','budget.json']:
   src=out/name;dst=backup/name
   if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True)
   else:shutil.copy2(src,dst)
  rows.append(dict(job=out.name,n=rec['n'],pool=rec['pool'],dataset=rec['dataset'],before_ratio=ratio,prior_used=used,total_cap=used+3600))
 m=dict(jobs=rows,selection='Uncertified final gradient_relative / 1e-3 < 1000; fixed before extension',additional_active_seconds=3600,criteria_unchanged=True,updated=time.time());save_json(manifest,m);return m

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');base=st.run/'ratio_lt1000_extension';base.mkdir(exist_ok=True)
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 with lock(st.run/'affine_full/worker.lock',False):
  m=prepare(st,base)
  if args.prepare_only:print(json.dumps(m));return
  deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
  for row in m['jobs']:
   out=st.run/'affine_full'/row['job'];done=base/(row['job']+'_done.json')
   if done.exists():continue
   st.c=dict(st.c,recovery_cap_seconds=row['total_cap']);failures=0
   while not (out/'accepted.json').exists():
    used=json.loads((out/'budget.json').read_text())['active_seconds_used'];left=min(row['total_cap']-used,deadline-time.time())
    if (st.run/'PAUSE_REQUESTED').exists():save_json(base/'status.json',dict(state='paused',updated=time.time()));return
    if left<=5:break
    save_json(base/'status.json',dict(state='running',job=row['job'],pid=os.getpid(),active_extra=used-row['prior_used'],updated=time.time()))
    try:st.job('affine_full',row['n'],row['pool'],row['dataset'],min(600,left))
    except Exception:
     failures+=1;save_json(base/(row['job']+f'_failure{failures}.json'),dict(traceback=traceback.format_exc(),updated=time.time()))
     if failures>=3:break
   rec=json.loads((out/'result.json').read_text());before=json.loads((base/'before'/row['job']/'result.json').read_text());drift={}
   with np.load(base/'before'/row['job']/'baseline/predictions.npz') as a,np.load(out/'baseline/predictions.npz') as b:
    for sp in ['idg','icl']:drift[sp+'_RMS']=float(np.sqrt(np.mean((a[sp]-b[sp])**2)))
   save_json(done,dict(before=before,after=rec,prediction_drift=drift,active_extra=json.loads((out/'budget.json').read_text())['active_seconds_used']-row['prior_used'],updated=time.time()))
  save_json(base/'status.json',dict(state='complete',pid=os.getpid(),completed=len(list(base.glob('*_done.json'))),updated=time.time()))
if __name__=='__main__':main()
