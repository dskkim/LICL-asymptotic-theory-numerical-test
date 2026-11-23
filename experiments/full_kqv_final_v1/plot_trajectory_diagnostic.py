"""Plot bounded trajectory diagnostic without running training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];r=ROOT/'runs/trajectory_diagnostic_20261124';out=ROOT/'results/figures/trajectory_diagnostic_20261124';out.mkdir(exist_ok=True)
a=json.loads((r/'results.json').read_text());h=json.loads((r/'histories.json').read_text());z=np.load(r/'parameter_trajectories.npz')
fig,axes=plt.subplots(1,3,figsize=(15,4.5));base=z['warm_trajectory'][-1];names=['baseline_lbfgs','trust_exact','trajectory_subspace'];cloud=np.concatenate([z[k]-base for k in names]);_,s,v=np.linalg.svd(cloud,full_matrices=False);var=s*s/np.sum(s*s)
for k in names:
 y=h[k];axes[0].plot([p['seconds'] for p in y],[p['objective'] for p in y],label=k);axes[1].plot([p['seconds'] for p in y],[p['gradient_relative'] for p in y],label=k)
 pc=(z[k]-base)@v[:2].T;axes[2].plot(pc[:,0],pc[:,1],'.-',label=k)
axes[0].set(xlabel='Seconds after shared warm endpoint',ylabel='Objective');axes[1].set(xlabel='Seconds',ylabel='Relative full gradient',yscale='log');axes[1].axhline(.001,color='k',ls='--');axes[2].set(xlabel='PC1',ylabel='PC2',title=f'Parameter path projection ({100*var[:2].sum():.1f}% variance)')
axes[0].legend(fontsize=7)
for ax in axes:ax.grid(alpha=.2)
fig.suptitle('Short diagnostic only: identical starting endpoint, unchanged objective; not certified')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(out/f'comparison.{ext}',dpi=170)
print(json.dumps(a,indent=2))
