import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
rows=[]
for arm,run in [('baseline','full_linear_fig5a_main_v1'),('no_decay','full_linear_weak_no_decay_v1'),('l2_1e6','full_linear_weak_l2_1e6_v1')]:
 p=ROOT/'results/tables'/run/'ensemble.csv'
 if not p.exists():continue
 for r in csv.DictReader(p.open()):
  if r['group']=='base' and int(r['n']) in [450,630,900]:
   r.update(arm=arm,weight_decay=1e-4 if arm=='baseline' else 0.,lambda_nn=1e-6 if arm=='l2_1e6' else 0.);rows.append(r)
out=ROOT/'results/tables/full_linear_weak_comparison';out.mkdir(parents=True,exist_ok=True)
if rows:
 with (out/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fig=ROOT/'results/figures/full_linear_weak_comparison';fig.mkdir(parents=True,exist_ok=True)
 for metric,split in [('train_mse','idg'),('E1','idg'),('E1','icl'),('EQ','idg'),('EQ','icl')]:
  f,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
  for ax,n in zip(axs,[450,630,900]):
   for arm in ['baseline','no_decay','l2_1e6']:
    rr=sorted([r for r in rows if r['arm']==arm and int(r['n'])==n and r['split']==split],key=lambda r:int(r['step']))
    if rr:ax.plot([int(r['step']) for r in rr],[float(r[metric]) for r in rr],'o-',label=arm)
   ax.set_xscale('log');ax.set_title('tau='+str(n/900));ax.set_xlabel('Gradient updates');ax.set_ylabel(split.upper()+' '+metric);ax.grid(alpha=.2);ax.legend(fontsize=7)
  f.suptitle('Matched B=2, R=4; same data/init/minibatches; finite-ensemble E1')
  for ext in ['png','pdf']:f.savefig(fig/(split+'_'+metric+'.'+ext),dpi=150)
  plt.close(f)
 print('COMPARISON_ROWS',len(rows))
