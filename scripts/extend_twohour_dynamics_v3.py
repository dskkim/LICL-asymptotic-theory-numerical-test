"""Second user-authorized +2h diagnostic for still-uncertified models, waiting for prior extension; no tolerance changes."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,shutil,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,psutil
from licl.training.study import Study
from licl.runtime.storage import save_json
from licl.runtime.locking import lock
from licl.analysis.evaluation.ensemble import decomposition

def record(st,base,key,window_start,elapsed):
 jd=st.run/'affine_full'/key;rec=json.loads((jd/'result.json').read_text());samples=[]
 for p in (jd/'baseline').glob('history*.json'):
  samples.extend(r for r in json.loads(p.read_text()) if r['updated']>=window_start and r['phase']!='initial')
 samples=list({r['updated']:r for r in samples}.values());rows=[]
 for sp in ['idg','icl']:
  metrics={mode:[] for mode in ['frozen_peers','rolling']}
  for b in range(4):
   y=st.load(st.run/'data'/f'eval_pool{b}_{sp}.npz');fp=[];rp=[]
   for r in range(4):
    k=st.key(990,b,r);initial=st.load(base/'ensemble_start'/f'{k}.npz');current=st.load(base/'ensemble_current'/f'{k}.npz')
    assert str(initial[sp+'_hash'])==str(y['hash'])==str(current[sp+'_hash'])
    fp.append(current[sp] if k==key else initial[sp]);rp.append(current[sp])
   for mode,pred in [('frozen_peers',fp),('rolling',rp)]:metrics[mode].append(decomposition(np.stack(pred),y['y']))
  initial=st.load(base/'ensemble_start'/f'{key}.npz');cur=st.load(base/'ensemble_current'/f'{key}.npz')
  rows.append(dict(split=sp,prediction_RMS_from_start=float(np.sqrt(np.mean((cur[sp]-initial[sp])**2))),**{mode:dict(per_pool=rr,E1_raw=float(np.mean([r['E1'] for r in rr])),E1_unbiased=float(np.mean([r['E1_unbiased'] for r in rr])),EQ=float(np.mean([r['EQ'] for r in rr]))) for mode,rr in metrics.items()}))
 return dict(job=key,extra_seconds=elapsed,gradient_ratio=rec['gradient_relative']/1e-3,window_gradient_median=float(np.median([r['gradient_relative']/1e-3 for r in samples])) if samples else None,window_gradient_q90=float(np.quantile([r['gradient_relative']/1e-3 for r in samples],.9)) if samples else None,samples=len(samples),objective=rec['objective'],train_mse=rec['train_mse'],certified=rec['certified'],ensemble=rows,updated=time.time())

def plot(base,key,rows):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=ROOT/'results/figures/ell9810_twohour_dynamics_v3';out.mkdir(parents=True,exist_ok=True)
 f,axs=plt.subplots(1,3,figsize=(14,4));t=[r['extra_seconds']/3600 for r in rows]
 axs[0].semilogy(t,[r['gradient_ratio'] for r in rows],'o-',label='Endpoint');axs[0].semilogy(t,[r['window_gradient_median'] or np.nan for r in rows],'s--',label='Window median');axs[0].axhline(1,color='k',ls=':');axs[0].set_ylabel('Gradient / criterion');axs[0].legend()
 axs[1].plot(t,[r['objective'] for r in rows],'o-',label='Objective');axs[1].plot(t,[r['train_mse'] for r in rows],'s--',label='MSE');axs[1].set_yscale('log');axs[1].legend()
 for mode in ['frozen_peers','rolling']:axs[2].plot(t,[r['ensemble'][0][mode]['E1_unbiased'] for r in rows],'o-',label=mode)
 axs[2].set_ylabel('IDG E1, B4R4 (uncertified included)');axs[2].legend()
 for ax in axs:ax.set_xlabel('Additional active hours');ax.grid(alpha=.2)
 f.suptitle(key+'; fixed cohort; mixed optimization budgets, NOT certified E1');f.tight_layout()
 for ext in ['png','pdf']:f.savefig(out/f'{key}.{ext}',dpi=140)
 plt.close(f)

def main():
 psutil.Process().cpu_affinity([4,5]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');base=st.run/'twohour_dynamics_v3';base.mkdir(exist_ok=True);prior=st.run/'twohour_dynamics_v2'
 with lock(base/'queue.lock',False):
  while json.loads((prior/'status.json').read_text()).get('state')!='complete':
   if (base/'PAUSE_REQUESTED').exists():save_json(base/'status.json',dict(state='paused'));return
   save_json(base/'status.json',dict(state='queued_prior_extension',pid=os.getpid(),updated=time.time()));time.sleep(30)
  with lock(st.run/'affine_full/worker.lock',False):
   manifest=base/'manifest.json'
   if not manifest.exists():
    jobs=[]
    for row in json.loads((prior/'manifest.json').read_text())['jobs']:
     key=row['job'];jd=st.run/'affine_full'/key
     if row.get('n',990)!=990 or (jd/'accepted.json').exists():continue
     used=json.loads((jd/'budget.json').read_text())['active_seconds_used'];jobs.append(dict(job=key,pool=row['pool'],dataset=row['dataset'],prior_used=used,cap=used+7200))
     shutil.copytree(jd/'baseline',base/'before'/key/'baseline',dirs_exist_ok=True);shutil.copy2(jd/'result.json',base/'before'/key/'result.json')
    for sub in ['ensemble_start','ensemble_current']:(base/sub).mkdir(exist_ok=True)
    for b in range(4):
     for r in range(4):
      key=st.key(990,b,r);jd=st.run/'affine_full'/key;rp=jd/('accepted.json' if (jd/'accepted.json').exists() else 'result.json');rec=json.loads(rp.read_text());src=Path(rec['predictions'])
      for sub in ['ensemble_start','ensemble_current']:shutil.copy2(src,base/sub/f'{key}.npz')
    save_json(manifest,dict(jobs=jobs,extra_per_model=7200,B=4,R=4,selection_fixed=True,uncertified_included=True))
   deadline=json.loads((st.run/'pilot_gate.json').read_text())['main_deadline']
   for row in json.loads(manifest.read_text())['jobs']:
    key=row['job'];jd=st.run/'affine_full'/key;done=base/f'{key}_done.json';history=base/f'{key}_windows.json'
    if done.exists():continue
    st.c=dict(st.c,recovery_cap_seconds=row['cap']);records=json.loads(history.read_text()) if history.exists() else []
    if not records:records=[record(st,base,key,time.time(),0)];save_json(history,records)
    while not (jd/'accepted.json').exists():
     used=json.loads((jd/'budget.json').read_text())['active_seconds_used'];left=min(row['cap']-used,deadline-time.time())
     if left<=5:break
     if (st.run/'PAUSE_REQUESTED').exists() or (base/'PAUSE_REQUESTED').exists():save_json(base/'status.json',dict(state='paused'));return
     save_json(base/'status.json',dict(state='running',job=key,extra_seconds=used-row['prior_used'],pid=os.getpid(),updated=time.time()));start=time.time()
     st.job('affine_full',990,row['pool'],row['dataset'],min(1200,left))
     shutil.copy2(jd/'baseline/predictions.npz',base/'ensemble_current'/f'{key}.npz')
     used=json.loads((jd/'budget.json').read_text())['active_seconds_used'];rec=record(st,base,key,start,used-row['prior_used']);records.append(rec)
     snap=base/'windows'/key/f'{len(records)-1:02d}';snap.mkdir(parents=True,exist_ok=True)
     for name in ['predictions.npz','latest.npz']:shutil.copy2(jd/'baseline'/name,snap/name)
     save_json(history,records);plot(base,key,records)
    save_json(done,dict(job=key,final=records[-1],original_criteria=True,updated=time.time()));print(json.dumps(dict(event='model_ended',job=key,certified=records[-1]['certified'])),flush=True)
   save_json(base/'status.json',dict(state='complete',completed=len(list(base.glob('*_done.json'))),updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  p=ROOT/'runs/ell9810_b4r4_v1/twohour_dynamics_v3';save_json(p/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()));save_json(p/'status.json',dict(state='failed',updated=time.time()));raise

