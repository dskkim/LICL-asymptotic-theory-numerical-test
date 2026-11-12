"""Finite staged queue with OS lock; no automatic restart or recurring task."""
from support import *
import argparse,traceback,msvcrt,subprocess

def run(mode):
 import psutil
 proc=psutil.Process();proc.cpu_affinity(CFG['cpus']);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 evidence=json.loads((RUN/'validation.json').read_text())
 for name,digest in evidence['source_hashes'].items():
  if not name.replace(chr(92),'/').startswith('experiments/stationary_full_sweep_v4/'):
   assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Validated dependency changed: '+name
 configpath=RUN/'config.json'
 if configpath.exists():assert json.loads(configpath.read_text())==CFG
 else:save_json(configpath,CFG)
 status=RUN/'status.json'
 jobs=[(450,0,0,301),(630,0,0,301),(900,0,0,301),(450,0,0,302),(630,0,1,302),(900,0,0,302)] if mode=='pilot' else []
 if mode=='main':
  assert (RUN/'pilot_summary.json').exists(),'Pilot required'
  pilot=json.loads((RUN/'pilot_summary.json').read_text());assert pilot['all_passed'],'Resolve pilot failures before main'
  # Complete balanced blocks before adding pools/datasets, not only easy tau.
  for B,R in [(2,4),(4,4),(8,4),(8,8)]:
   for b in range(B):
    for n in [630,450,900,405,495,855,945]:
     for r in range(R):
      item=(n,b,r,301)
      if item not in jobs:jobs.append(item)
 records=[]
 for i,(n,b,r,s) in enumerate(jobs):
  if time.time()>=LIMIT:save_json(status,dict(state='time_limit',mode=mode,completed=i,total=len(jobs)));return
  save_json(status,dict(state='running',mode=mode,n=n,pool=b,dataset=r,seed=s,completed=i,total=len(jobs),pid=os.getpid(),utc=datetime.now().astimezone().isoformat()))
  try:
   record=job(n,b,r,s)
   if record is None:
    save_json(status,dict(state='blocked_on_unconverged_model',mode=mode,n=n,pool=b,dataset=r,seed=s,completed=i,total=len(jobs)));return
   records.append(record)
  except Deadline as e:
   save_json(status,dict(state='time_limit' if time.time()>=LIMIT else 'job_budget_reached',mode=mode,n=n,pool=b,dataset=r,seed=s,completed=i,total=len(jobs),reason=str(e)));return
  except Exception:
   save_json(RUN/'failure.json',dict(mode=mode,n=n,pool=b,dataset=r,seed=s,traceback=traceback.format_exc()));raise
  print('ACCEPTED',n,b,r,s,'reused',record['reused'],'wall',record['wall_seconds'],flush=True)
  if mode=='main' and s==301 and r in [3,7]:subprocess.run([sys.executable,'-B',str(EXP/'scripts/report.py')],cwd=ROOT,check=True)
  if mode=='main' and i+1 in [4,56,112,224,448]:
   label={4:'first_ensemble',56:'B2_R4',112:'B4_R4',224:'B8_R4',448:'B8_R8'}[i+1]
   milestone=dict(stage=label,completed=i+1,total=len(jobs),utc=datetime.now().astimezone().isoformat())
   save_json(ROOT/'results/tables/stationary_full_sweep_v4'/f'milestone_{label}.json',milestone)
   try:
    from publish import publish
    result=publish('Add stationary full KQV sweep milestone '+label);save_json(RUN/f'publish_{label}.json',result)
   except Exception:save_json(RUN/f'publish_{label}.json',dict(push_succeeded=False,error=traceback.format_exc()))
   # Gate expansion by observed costs, including new data and certificate overhead.
   fresh=[x['wall_seconds'] for x in records if not x['reused']]
   if fresh and i+1 in [56,112,224]:
    next_count={56:112,112:224,224:448}[i+1]
    estimate=(next_count-i-1)*float(np.quantile(fresh,.9))*1.5
    if estimate>LIMIT-time.time():
     save_json(status,dict(state='insufficient_budget_for_next_balanced_stage',completed=i+1,estimated_next_stage_seconds=estimate,remaining_seconds=LIMIT-time.time()));return
 if mode=='pilot':
  fresh=[x for x in records if not x['reused']];cost=max(x['wall_seconds'] for x in fresh);remaining=max(0,LIMIT-time.time());comparisons=[]
  for n,b,r,s in [(450,0,0,302),(630,0,1,302),(900,0,0,302)]:
   a=source(n,b,r,301);rec=next(x for x in records if (x['n'],x['pool'],x['dataset'],x['seed'])==(n,b,r,s))
   if a:
    za=load(a/'predictions.npz');zz=load(Path(rec['source'])/'predictions.npz');comparisons.append(dict(n=n,pool=b,dataset=r,**{sp+'_prediction_RMS':float(np.sqrt(np.mean((za[sp]-zz[sp])**2))) for sp in ['icl','idg']}))
  save_json(RUN/'pilot_summary.json',dict(all_passed=len(records)==6,records=records,initialization_comparison=comparisons,conservative_seconds_per_model=cost,remaining_compute_seconds=remaining,estimated_448_models_hours=448*cost/3600,estimate_note='Single worker, maximum measured pilot cost; not a convergence guarantee. Data generation and difficult new pools can add cost.'))
 save_json(status,dict(state='complete',mode=mode,completed=len(jobs),total=len(jobs),utc=datetime.now().astimezone().isoformat()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','main']);run(p.parse_args().mode)
