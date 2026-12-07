"""Visualize frozen effective curvature and optimizer callback displacements."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
def main():
 base=ROOT/'runs/ell9810_b4r4_v1/curvature_diagnostic_v1';rows=json.loads((base/'summary.json').read_text());fig=ROOT/'results/figures/ell9810_curvature';fig.mkdir(exist_ok=True);diagnostics=[]
 f,axes=plt.subplots(2,2,figsize=(12,9))
 for i,r in enumerate(rows):
  z=np.load(base/r['job']/'spectrum.npz');ev=z['eigenvalues']/1e-6;w=z['gradient_weight'];order=np.argsort(abs(ev));a=axes.flat[i];a.plot(np.arange(len(ev))/len(ev),ev,color='#1676b8');a.set_yscale('symlog',linthresh=1e-5);a.axhline(0,color='black',lw=.6);a.set(xlabel='Sorted eigenvalue rank / dimension',ylabel='Effective Hessian eigenvalue / lambda_nn',title=r['job']+(' (certified)' if r['certified_source'] else ' (uncertified)'));a.grid(alpha=.2)
  positive=ev[ev>1e-8];cum=np.cumsum(w[order]);weighted={str(q):float(abs(ev[order[min(np.searchsorted(cum,q),len(ev)-1)]])) for q in [.1,.5,.9]}
  diagnostics.append(dict(job=r['job'],positive_10_90_ratio=float(np.quantile(positive,.9)/np.quantile(positive,.1)),gradient_weighted_abs_eigen_quantiles=weighted,probe=[dict(method=p['method'],iterations=p['nit'],step_median=float(np.median([x['relative_step'] for x in p['steps']])) if p['steps'] else None,objective_change=(p['steps'][-1]['objective']-r['objective'])/r['objective'] if p['steps'] else 0,final_gradient=p['steps'][-1]['relative_gradient'] if p['steps'] else r['gradient_relative']) for p in r['probes']]))
 f.tight_layout();f.savefig(fig/'spectrum.png',dpi=160);f.savefig(fig/'spectrum.pdf');plt.close(f)
 f,axes=plt.subplots(1,2,figsize=(12,5))
 for r in rows:
  z=np.load(base/r['job']/'spectrum.npz');ev=z['eigenvalues']/1e-6;w=z['gradient_weight'];idx=np.argsort(abs(ev));label=r['job'].replace('n990','tau1.1').replace('n1170','tau1.3')+(' C' if r['certified_source'] else ' U');axes[0].plot(np.maximum(abs(ev[idx]),1e-12),np.cumsum(w[idx]),label=label);bins=np.logspace(-10,9,60);mass,_=np.histogram(np.maximum(abs(ev),1e-12),bins=bins,weights=w);axes[1].plot(np.sqrt(bins[1:]*bins[:-1]),mass,label=label)
 for a in axes:a.set_xscale('log');a.set_xlabel('|eigenvalue| / lambda_nn');a.grid(alpha=.2)
 axes[0].set_ylabel('Cumulative fraction of gradient norm squared');axes[1].set_ylabel('Fraction of gradient norm squared per bin');axes[0].legend(fontsize=8);f.suptitle('Gradient alignment with effective-Hessian eigenvectors (C certified, U uncertified)');f.tight_layout();f.savefig(fig/'gradient_alignment.png',dpi=160);f.savefig(fig/'gradient_alignment.pdf');plt.close(f)
 f,axes=plt.subplots(2,2,figsize=(12,8))
 for a,r in zip(axes.flat,rows):
  for p in r['probes']:
   steps=p['steps'];a.plot(range(1,len(steps)+1),[max(s['relative_step'],1e-17) for s in steps],'o-',ms=3,label=p['method'])
  a.set_yscale('log');a.set(xlabel='Callback index',ylabel='||delta x|| / ||x_previous||',title=r['job']+(' (certified)' if r['certified_source'] else ' (uncertified)'));a.legend();a.grid(alpha=.2)
 f.suptitle('Fresh optimizer probes from frozen endpoints; <=30 iterations / ~45s per method');f.tight_layout();f.savefig(fig/'step_sizes.png',dpi=160);f.savefig(fig/'step_sizes.pdf');plt.close(f)
 (base/'interpretation_metrics.json').write_text(json.dumps(diagnostics,indent=2));print(json.dumps(diagnostics))
if __name__=='__main__':main()
