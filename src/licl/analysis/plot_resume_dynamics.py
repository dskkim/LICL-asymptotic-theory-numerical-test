"""Read-only pre/post extension trajectories, excluding pauses and certificate branches."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
run=ROOT/'runs/ell9810_b4r4_v1';base=run/'ratio_lt1000_extension'
fig=ROOT/'results/figures/ell9810_resume_dynamics';tab=ROOT/'results/tables/ell9810_resume_dynamics'
fig.mkdir(parents=True,exist_ok=True);tab.mkdir(parents=True,exist_ok=True)
def histories(path,cut=None):
 chunks=[]
 for p in path.glob('history*.json'):
  rows=json.loads(p.read_text());rows=[r for r in rows if cut is None or r['updated']>cut]
  if rows:chunks.append(rows)
 chunks.sort(key=lambda rr:rr[0]['updated'])
 records=[];elapsed=0;seen=set()
 for rows in chunks:
  # Retain local optimizer elapsed time; omit wall-clock downtime between fits.
  for r in rows:
   stamp=r['updated']
   if stamp in seen:continue
   seen.add(stamp);records.append(dict(r,active_seconds=elapsed+r['seconds']))
  elapsed+=max(r['seconds'] for r in rows)
 return records,elapsed
cases=[];summaries=[];flat=[]
for p in sorted(base.glob('*_done.json')):
 key=p.name.removesuffix('_done.json');done=json.loads(p.read_text());before=done['before'];after=done['after']
 if after['certified']:continue
 pre,pretime=histories(base/'before'/key/'baseline');cut=max(r['updated'] for r in pre)
 post,posttime=histories(run/'affine_full'/key/'baseline',cut)
 assert post
 for group,rr in [('before',pre),('after',post)]:
  for r in rr:
   r['minutes_from_resume']=(r['active_seconds']-pretime)/60 if group=='before' else r['active_seconds']/60
   flat.append(dict(job=key,period=group,minutes_from_resume=r['minutes_from_resume'],phase=r['phase'],objective=r['objective'],train_mse=r['train_mse'],gradient_norm=r['gradient_norm'],gradient_ratio=r['gradient_relative']/1e-3,parameter_norm=r['parameter_norm'],updated=r['updated']))
 first=post[0];objs=np.array([r['objective'] for r in post]);gr=np.array([r['gradient_relative']/1e-3 for r in post]);
 summaries.append(dict(job=key,before_ratio=before['gradient_relative']/1e-3,after_ratio=after['gradient_relative']/1e-3,objective_percent=100*(after['objective']/before['objective']-1),mse_before=before['train_mse'],mse_after=after['train_mse'],parameter_norm_percent=100*(after['parameter_norm']/before['parameter_norm']-1),raw_gradient_factor=after['gradient_norm']/before['gradient_norm'],restart_objective_relative=first['objective']/before['objective']-1,restart_gradient_relative=first['gradient_norm']/before['gradient_norm']-1,post_gradient_min=float(gr.min()),post_gradient_max=float(gr.max()),sampled_objective_increases=int(np.sum(np.diff(objs)>1e-12*max(objs.max(),1e-30))),recorded_pre_minutes=pretime/60,recorded_post_minutes=posttime/60))
 cases.append((key,pre,post,before))
for zoom in [False,True]:
 f,axs=plt.subplots(len(cases),3,figsize=(15,2.6*len(cases)),squeeze=False)
 for i,(key,pre,post,before) in enumerate(cases):
  for period,rows,color in [('before',pre,'#777777'),('after',post,'#d95f02')]:
   rows=[r for r in rows if not zoom or r['minutes_from_resume']>=-10]
   x=np.array([r['minutes_from_resume'] for r in rows]);vals=[[r['gradient_relative']/1e-3 for r in rows],[(r['objective']/before['objective']-1)*100 for r in rows],[r['train_mse'] for r in rows]]
   for j in range(3):axs[i,j].plot(x,vals[j],color=color,lw=1,label=period)
  axs[i,0].set_yscale('log');axs[i,0].axhline(1,color='green',ls=':',lw=1);axs[i,2].set_yscale('log')
  for j in range(3):
   ax=axs[i,j];ax.axvline(0,color='black',ls='--',lw=.8);ax.grid(alpha=.2);ax.set_xlabel('Recorded active minutes from resumption')
   if zoom:ax.set_xlim(-10,61)
  axs[i,0].set_ylabel(key.replace('n990','tau1.1').replace('n1170','tau1.3')+'\ngradient / criterion')
  axs[i,1].set_ylabel('Objective change from pause (%)');axs[i,2].set_ylabel('Training MSE')
 for j in range(3):axs[0,j].legend()
 f.suptitle('Completed uncertified extensions: original checkpoint retained; pauses excluded\nGray: pre-extension baseline history; orange: +1 hour. Objective includes factor L2.',fontsize=12)
 f.tight_layout(rect=[0,0,1,.96])
 for ext in ['png','pdf']:f.savefig(fig/f"{'resume_zoom' if zoom else 'full_history'}.{ext}",dpi=140)
 plt.close(f)
for name,rows in [('summary',summaries),('trajectory',flat)]:
 with (tab/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(tab/'summary.json').write_text(json.dumps(summaries,indent=2))
print(json.dumps(summaries))
