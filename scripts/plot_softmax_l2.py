"""Completed paired calibration ensembles: softmax L2 vs AdamW and linear ridge."""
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
RUN=ROOT/'runs/softmax_l2_gamma001_v1'
NS=[360,450,630,900,930,1080]
ARMS=['adamw','adam','l2_1e6','l2_1e4']

def main():
 rows=list(csv.DictReader((ROOT/'results/tables/softmax_l2_gamma001_v1.csv').open()))
 for r in rows:
  for k in r:
   if k not in ['method','split']:r[k]=float(r[k])
 ridges=[]
 for n in NS:
  for b in range(2):
   paths=[RUN/f'n{n}_pool{b}_data{r}/ridge.npz' for r in range(2)]
   if not all(p.exists() for p in paths):continue
   vs=[dict(np.load(p)) for p in paths]
   for split in ['icl','idg']:
    y=vs[0][split+'_y'].astype(float)
    assert np.array_equal(y,vs[1][split+'_y']) and vs[0][split+'_hash']==vs[1][split+'_hash']
    for j,lam in enumerate([1e-6,1e-7]):
     pp=np.stack([v[split][j] for v in vs]).astype(float)
     eq=float(np.mean((pp-y)**2));e0=float(np.mean((pp.mean(axis=0)-y)**2));e1=float(np.mean(pp.var(axis=0)))
     np.testing.assert_allclose(eq,e0+e1,atol=1e-10,rtol=1e-10)
     ridges.append(dict(n=n,tau=n/900,pool=b,R=2,M=256,split=split,lambda_linear=lam,
        train=float(np.mean([v['train'][j] for v in vs])),EQ=eq,E0=e0,E1=e1))
 if ridges:
  with (ROOT/'results/tables/softmax_l2_gamma001_ridge.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=ridges[0]);w.writeheader();w.writerows(ridges)
 def line(ax,rs,key,label,color,ls='-'):
  ns=sorted(set(r['n'] for r in rs))
  if not ns:return
  for pool in [0,1]:
   rr=[r for r in rs if r['pool']==pool]
   ax.plot([r['tau'] for r in rr],[r[key] for r in rr],color=color,alpha=.2,lw=.7,ls=ls)
  ax.plot([n/900 for n in ns],[np.mean([r[key] for r in rs if r['n']==n]) for n in ns],color=color,ls=ls,marker='o',ms=3,label=label)
 for cp in [8000,16000,32000]:
  fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
  for j,arm in enumerate(ARMS):
   rr=[r for r in rows if r['step']==cp and r['method']==arm];color=f'C{j}'
   for row,split in enumerate(['icl','idg']):
    ss=[r for r in rr if r['split']==split]
    for col,key in enumerate(['EQ','E1']):line(axes[row,col],ss,key,arm,color)
   ss=[r for r in rr if r['split']=='icl']
   line(axes[0,2],ss,'train',arm,color)
   line(axes[1,2],ss,'objective_gradient_norm',arm,color)
  for row,split in enumerate(['icl','idg']):
   for col,key in enumerate(['EQ','E1']):
    ax=axes[row,col]
    for lam,ls in [(1e-6,'--'),(1e-7,':')]:
     line(ax,[r for r in ridges if r['lambda_linear']==lam and r['split']==split],key,f'linear ridge {lam:g}','black',ls)
    ax.set_title(split.upper()+' '+key+' (calibration)')
  axes[0,2].set_title('Training MSE (penalty excluded)');axes[1,2].set_title('Full-data objective gradient norm')
  for ax in axes.flat:
   ax.set_yscale('log');ax.set_xlabel('tau = n/d^2');ax.grid(alpha=.2)
   for t in [.5,1,31/30]:ax.axvline(t,color='grey',ls=':',lw=.7)
   ax.legend(fontsize=6)
  fig.suptitle(f'Paired softmax regularization pilot | {cp:,} updates\nd=30, k=15, ell=30300, gamma=0.001 | 2 pools x 2 datasets | faint curves: pools')
  fig.savefig(ROOT/f'results/figures/softmax_l2_gamma001_{cp}.png',dpi=150);plt.close(fig)
 # Independent reference plot: exact same finite contexts vs asymptotic theory.
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 ts=np.unique(np.r_[np.linspace(.3,1.25,500),1.])
 for ax,split in zip(axes,['icl','idg']):
  for lam,color in [(1e-6,'C0'),(1e-7,'C1')]:
   vals=[theory(t,lam) for t in ts]
   ax.plot(ts,[v[split+'_E0']+v[split+'_E1'] for v in vals],color=color,label=f'asymptotic {lam:g}')
   line(ax,[r for r in ridges if r['lambda_linear']==lam and r['split']==split],'EQ',f'finite ridge {lam:g}',color,'--')
  ax.set_yscale('log');ax.set_xlabel('tau');ax.set_ylabel(split.upper()+' EQ');ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.savefig(ROOT/'results/figures/softmax_l2_gamma001_linear_reference.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()