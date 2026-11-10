"""Plot calibration curves; raw and length-normalized attention kept separate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]

def main():
 rows=list(csv.DictReader((ROOT/'results/tables/linear_swap_v1.csv').open()))
 for r in rows:
  for k in r:
   if k not in ['variant','split']:r[k]=float(r[k])
 lams=[0.,1e-8,1e-6,1e-5,1e-4,1e-3,1e-2]
 colors=plt.cm.viridis(np.linspace(0,.95,len(lams)))
 def line(ax,rs,key,label,color,ls='-'):
  ts=sorted(set(r['tau'] for r in rs))
  if not ts:return
  for b in [0,1]:
   rr=sorted([r for r in rs if r['pool']==b],key=lambda r:r['tau'])
   ax.plot([r['tau'] for r in rr],[r[key] for r in rr],color=color,ls=ls,lw=.6,alpha=.2)
  ax.plot(ts,[np.mean([r[key] for r in rs if r['tau']==t]) for t in ts],color=color,ls=ls,marker='.',label=label)
 for cp in [8000,32000,128000]:
  for variant in ['raw','mean']:
   fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
   for lam,color in zip(lams,colors):
    rs=[r for r in rows if r['variant']==variant and r['step']==cp and r['lambda_value']==lam]
    for i,split in enumerate(['icl','idg']):
     rr=[r for r in rs if r['split']==split]
     for j,key in enumerate(['EQ','E1']):line(axes[i,j],rr,key,f'L2={lam:g}',color)
    rr=[r for r in rs if r['split']=='icl']
    line(axes[0,2],rr,'train',f'L2={lam:g}',color);line(axes[1,2],rr,'gradient_norm',f'L2={lam:g}',color)
   for i,split in enumerate(['icl','idg']):
    for j,key in enumerate(['EQ','E1']):
     ax=axes[i,j]
     for lam,ls in [(1e-6,'--'),(1e-7,':')]:
      line(ax,[r for r in rows if r['variant']=='ridge' and r['lambda_value']==lam and r['split']==split],key,f'direct-P ridge={lam:g}','black',ls)
     ax.set_title(f'{split.upper()} {key} (calibration)')
   axes[0,2].set_title('Training MSE');axes[1,2].set_title('Full-data objective gradient norm')
   for ax in axes.flat:
    ax.set_yscale('log');ax.grid(alpha=.2);ax.set_xlabel('tau = n/d^2');ax.legend(fontsize=6,ncol=2)
    for t in [.5,1,31/30]:ax.axvline(t,color='grey',ls=':',lw=.7)
   desc='literal softmax removal' if variant=='raw' else 'additional 1/(ell+1) normalization'
   fig.suptitle(f'Transformer with linear attention: {desc} | {cp:,} updates\nd=30, k=15, gamma=0.001 | residuals and LayerNorm retained | 2 pools x 4 datasets')
   fig.savefig(ROOT/f'results/figures/linear_swap_{variant}_{cp}.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()