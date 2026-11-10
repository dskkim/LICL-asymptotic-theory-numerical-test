"""Plot completed calibration ensembles, not final test performance."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from softmax_icl.linear_probe import theory

def main():
 rows=list(csv.DictReader((ROOT/'results/tables/linear_adamw_calibration_v1.csv').open()))
 for r in rows:
  for k in r:
   if k not in ('split','method'):r[k]=float(r[k])
 def line(ax,rs,key,label,**kw):
  ts=sorted(set(r['tau'] for r in rs))
  if not ts:return
  ax.plot(ts,[np.mean([r[key] for r in rs if r['tau']==t]) for t in ts],label=label,**kw)
 colors=plt.cm.viridis(np.linspace(.05,.95,6))
 for cp in [8000,32000,128000]:
  fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
  for col,lr in enumerate([1e-3,1e-4]):
   for row,(split,key) in enumerate([('icl','EQ'),('idg','EQ'),('icl','E1')]):
    ax=axes[row,col]
    for color,wd in zip(colors,[0.,1e-6,1e-5,1e-4,1e-3,1e-2]):
     rs=[r for r in rows if r['method']=='adamw' and r['step']==cp and r['lr']==lr and r['decay']==wd and r['split']==split]
     line(ax,rs,key,f'decay={wd:g}',color=color,marker='.',lw=1.5)
    for lam,ls in [(1e-6,'--'),(1e-7,':')]:
     rs=[r for r in rows if r['method']=='ridge' and r['ridge_lambda']==lam and r['split']==split]
     line(ax,rs,key,f'ridge={lam:g}',color='black',ls=ls,lw=1.5)
    ax.set_yscale('log');ax.set_ylabel(f'{split.upper()} {key} (calibration)');ax.grid(alpha=.2)
    for t in [.5,1,31/30]:ax.axvline(t,color='grey',alpha=.35,ls=':')
    if row==0:ax.set_title(f'learning rate={lr:g}');ax.legend(fontsize=7,ncol=2)
    if row==2:ax.set_xlabel('tau = n / d^2')
  fig.suptitle(f'Reduced linear attention: AdamW vs ridge | {cp:,} updates\nd=30, k=15, gamma=0.001, sigma=0.1 | 2 pools x 4 datasets | zero initialization')
  fig.tight_layout();fig.savefig(ROOT/f'results/figures/linear_adamw_calibration_{cp}.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.5))
 ts=np.unique(np.r_[np.linspace(.1,1.5,500),1.])
 for lam in [1e-6,1e-7]:
  vals=[theory(t,lam) for t in ts]
  for ax,split in zip(axes,['icl','idg']):
   ax.plot(ts,[v[split+'_E0']+v[split+'_E1'] for v in vals],label=f'asymptotic ridge {lam:g}')
   line(ax,[r for r in rows if r['method']=='ridge' and r['ridge_lambda']==lam and r['split']==split],'EQ',f'finite d ridge {lam:g}',marker='o',ls='--')
   ax.set_yscale('log');ax.set_xlabel('tau');ax.set_ylabel(split.upper()+' EQ');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('Linear baseline: finite d=30 vs asymptotic prediction (calibration)');fig.tight_layout()
 fig.savefig(ROOT/'results/figures/linear_ridge_calibration_theory.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()