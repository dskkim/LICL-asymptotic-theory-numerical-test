"""Record prediction-window diagnostics for matched existing-method arm."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,psutil
from licl.training.study import Study
from licl.runtime.storage import save_json
psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'adam_comparison_v1'
while not (out/'summary.json').exists():time.sleep(5)
z=st.load(st.run/'data/n990_pool1_data0.npz');ev={sp:st.load(st.run/'data'/f'eval_pool1_{sp}.npz') for sp in ['idg','icl']};x=st.load(out/'source.npz')['x']
old=st.metrics;rows=[];last=None;first=None;start=time.monotonic()
def wrapped(*args):
 global last,first
 m,pp,params=old(*args)
 if first is None:first={k:v.copy() for k,v in pp.items()}
 row=dict(m,seconds=time.monotonic()-start,gradient_ratio=m['gradient_relative']/1e-3)
 for sp in pp:
  row[sp+'_RMS_from_start']=float(np.sqrt(np.mean((pp[sp]-first[sp])**2)))
  row[sp+'_RMS_last_window']=None if last is None else float(np.sqrt(np.mean((pp[sp]-last[sp])**2)))
 rows.append(row);last={k:v.copy() for k,v in pp.items()};save_json(out/'existing_prediction_history.json',rows)
 return m,pp,params
st.metrics=wrapped
st.fit('affine_full',z,ev,x,out/'existing_with_predictions',120)
summary=json.loads((out/'summary.json').read_text());summary['existing']=rows[-1];save_json(out/'summary.json',summary)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
adam=json.loads((out/'adam_history.json').read_text());f,axs=plt.subplots(1,3,figsize=(14,4))
for name,rr in [('Adam lr=1e-4',adam),('Existing',rows)]:
 axs[0].semilogy([r['seconds'] for r in rr],[r['gradient_ratio'] for r in rr],'o-',label=name)
 axs[1].plot([r['seconds'] for r in rr],[r['objective'] for r in rr],'o-',label=name)
 for sp in ['idg','icl']:axs[2].semilogy([r['seconds'] for r in rr[1:]],[r[sp+'_RMS_last_window'] for r in rr[1:]],'o-',label=name+' '+sp)
axs[0].axhline(1,color='k',ls=':');axs[0].set_ylabel('Gradient / criterion');axs[1].set_ylabel('Objective');axs[2].set_ylabel('Prediction RMS since prior snapshot')
for ax in axs:ax.set_xlabel('Wall seconds');ax.grid(alpha=.2);ax.legend(fontsize=7)
f.suptitle('Same frozen n990 pool1 data0; 120s/arm; explicit factor L2=1e-6');f.tight_layout();f.savefig(ROOT/'results/figures/adam_comparison_v1.png',dpi=150)
print(json.dumps(summary))
