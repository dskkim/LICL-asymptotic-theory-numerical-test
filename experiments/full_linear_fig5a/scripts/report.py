"""Rebuild bounded-pilot tables and figures. Never launches training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
def main():
 run=ROOT/'runs/full_linear_fig5a_benchmark_v2';out=ROOT/'results/tables/full_linear_fig5a';fig=ROOT/'results/figures/full_linear_fig5a';fig.mkdir(exist_ok=True,parents=True)
 rows=[]
 for f in sorted(run.glob('*/metrics.json')):
  name=f.parent.name;n=int(name.split('_')[0][1:]);r=int(name.split('_')[1][4:]);arm='_'.join(name.split('_')[2:])
  for row in json.loads(f.read_text()):rows.append(dict(n=n,tau=n/900,dataset=r,arm=arm,**row))
 with (out/'pilot_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 theory=list(csv.DictReader((out/'theory.csv').open()))
 ts=[float(r['tau']) for r in theory]
 fig1,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,split in zip(axes,['idg','icl']):
  ax.plot(ts,[float(r[split+'_E1']) for r in theory],color='black',label='Reduced asymptotic theory')
  for x in [.5,1]:ax.axvline(x,color='grey',ls=':')
  ax.set(xlabel='tau = n/d^2',ylabel='E1',title=split.upper()+' fluctuation reference');ax.grid(alpha=.2);ax.legend()
 fig1.suptitle('Theory verification only: d=30, kappa=0.5, gamma=0.01, sigma=0.3, lambda_theory=3e-5')
 for ext in ['png','pdf']:fig1.savefig(fig/f'theory_reference.{ext}',dpi=160)
 plt.close(fig1)
 f,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
 for n,color in zip([450,630,900],['tab:blue','tab:orange','tab:green']):
  for r in [0,1]:
   rr=sorted([v for v in rows if v['n']==n and v['dataset']==r and v['arm']=='upstream' and v['step']>0],key=lambda a:a['step'])
   if not rr:continue
   for ax,key in zip(axes,['train_mse','idg_validation_mse','icl_validation_mse']):
    ax.plot([v['step'] for v in rr],[v[key] for v in rr],color=color,ls='-' if r==0 else '--',label=f'tau={n/900:g}, dataset={r}')
 for ax,title in zip(axes,['Training MSE','IDG calibration MSE','ICL calibration MSE']):ax.set(title=title,xlabel='Gradient updates',yscale='log');ax.grid(alpha=.2);ax.legend(fontsize=7)
 f.suptitle('Full Fig.5A pilot: original AdamW lr=1e-4, decay=1e-4, explicit L2=0 | finite-budget calibration')
 for ext in ['png','pdf']:f.savefig(fig/f'pilot_convergence.{ext}',dpi=160)
 plt.close(f)
 scalar=json.loads((out/'scalar_validation_benchmark.json').read_text())
 samples=[s for t in scalar['timing'] for s in t['seconds_per_update']]
 med=float(np.median(samples));micro_slow=float(max(samples))
 status=json.loads((run/'status.json').read_text())
 total_updates=sum(max(x['step'] for x in rows if x['n']==n and x['dataset']==r and x['arm']==a) for n,r,a in set((x['n'],x['dataset'],x['arm']) for x in rows))
 end_to_end=status['elapsed_seconds']/total_updates
 sampled=[r['seconds']/1000 for r in rows if r['seconds']>0]
 slow=max(micro_slow,float(np.quantile(sampled,.9)),end_to_end)
 scenarios=[]
 for label,models,steps in [('9 tau x 2 pools x 4 datasets',72,128000),('9 tau x 4 pools x 8 datasets',288,128000),('9 tau x 2 pools x 4 datasets, original-scale budget',72,1100000),('main plus7-point B4 R8 replication, original-scale budget',240,1100000),('9 tau x 4 pools x 8 datasets, original-scale budget',288,1100000),('core 3 tau x 2 pools x 4 datasets',24,1100000),('main + selective replication/refinement',272,128000)]:
  scenarios.append(dict(label=label,models=models,updates_per_model=steps,training_hours_median=models*steps*med/3600,training_hours_slowest=models*steps*slow/3600,planning_hours_with_30percent_and_2h=(models*steps*slow/3600)*1.3+2))
 report={'measured_scalar_seconds_per_update_median':med,'measured_scalar_seconds_per_update_max':micro_slow,'planning_seconds_per_update':slow,'pilot_end_to_end_seconds_per_update':end_to_end,'pilot_logged_total_updates':total_updates,'updates_per_second_median':1/med,'scenarios':scenarios,'formula':'T_train = tau_count * pools * datasets * regularization_arms * updates * planning_seconds_per_update=max(microbenchmark slowest, pilot sampled-chunk90th percentile, pilot elapsed/total_updates). Compilation, data generation, eval, checkpoint and contention overhead separate. Planning adds30percent plus2h; extrapolation not a completion guarantee.','pilot_complete_models':len(list(run.glob('*/complete.json'))),'pilot_status':json.loads((run/'status.json').read_text()),'main_launched':False}
 (out/'feasibility.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
