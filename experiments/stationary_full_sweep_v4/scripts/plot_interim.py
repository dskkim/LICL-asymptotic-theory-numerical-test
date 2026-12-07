"""Plot only complete R4 ensembles; explicitly label incomplete tau1.05."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
T=ROOT/'results/tables/stationary_full_sweep_v4';F=ROOT/'results/figures/stationary_full_sweep_v4'
def read(name):
 with (T/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
a=read('summary.csv');p=read('per_pool.csv');theory=read('theory.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for ax,sp in zip(axes,['idg','icl']):
 for model,color,label in [('full','tab:blue','Full KQV: factor L2 = 1e-6'),('ridge','tab:orange','Matched reduced linear attention = 3e-5')]:
  rows=sorted([r for r in a if r['split']==sp and r['model']==model and r['R']=='4'],key=lambda r:float(r['tau']))
  ax.plot([float(r['tau']) for r in rows],[float(r['E1']) for r in rows],'o-',color=color,label=label)
  rr=[r for r in p if r['split']==sp and r['model']==model and r['R']=='4']
  ax.scatter([float(r['tau']) for r in rr],[float(r['E1_unbiased']) for r in rr],s=12,color=color,alpha=.35)
 ax.plot([float(r['tau']) for r in theory],[float(r[sp+'_E1']) for r in theory],'k--',label='Asymptotic reduced linear attention')
 for x in [.5,1.]:ax.axvline(x,color='.6',ls=':',lw=1)
 ax.axvspan(1.025,1.075,color='gray',alpha=.13)
 ax.text(1.05,.98,'Incomplete\nR < 4',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
 ax.set(xlabel=r'$\tau=n/d^2$',ylabel=r'$E_1$ (R/(R-1) corrected)',title=sp.upper(),xlim=(.4,1.1))
 ax.legend(fontsize=7,loc='upper left')
fig.suptitle('Stationary full linear attention — provisional partial results')
fig.text(.5,.025,'R=4 within each pool; B=1 except tau=0.7 (B=2). Dots: individual pools. No reliable population confidence intervals.\nFailed/incomplete datasets are not included; this coverage cannot establish two peaks.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.13,1,.93))
for ext in ['png','pdf']:fig.savefig(F/('interim_20261115.'+ext),dpi=180)
