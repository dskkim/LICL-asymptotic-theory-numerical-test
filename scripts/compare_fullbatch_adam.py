"""Frozen full-batch Adam versus production optimizer; no production writes."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import sys,time,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,psutil
from licl.training.study import Study
from licl.model.affine import pred
from licl.runtime.storage import save_json,save_npz

def main():
 psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'adam_comparison_v1';out.mkdir(exist_ok=True)
 if (out/'summary.json').exists(): print('Already complete');return
 key='n990_pool1_data0';source=st.run/'twohour_dynamics_v2/before'/key/'baseline/latest.npz'
 frozen=out/'source.npz'
 if not frozen.exists():shutil.copy2(source,frozen)
 z=st.load(st.run/'data'/f'{key}.npz');ev={sp:st.load(st.run/'data'/f'eval_pool1_{sp}.npz') for sp in ['idg','icl']}
 opt,_=st.setup('affine_full',z);x=st.load(frozen)['x'];a=opt.evaluate(x);v0=a[2].copy();lam=st.c['lambda_nn'];G=z['G'].astype(float);q=z['q'].astype(float);y=z['y'];scale=st.c['affine_scale']
 def fg(v):
  p,J=pred(v,G,q,True,scale);r=p-y
  return float(np.mean(r*r)+lam/2*(v@v)),2*J.T@r/len(y)+lam*v
 f0,g0=fg(v0);assert np.allclose(g0,a[3],rtol=1e-9,atol=1e-12)
 rng=np.random.default_rng(183);d=rng.normal(size=v0.size);d/=np.linalg.norm(d);eps=1e-7
 fd=(fg(v0+eps*d)[0]-fg(v0-eps*d)[0])/(2*eps);gradcheck=abs(fd-g0@d)/max(abs(fd),abs(g0@d),1e-12)
 assert gradcheck<1e-3,(fd,g0@d,gradcheck)
 p0={sp:pred(v0,e['G'].astype(float),e['q'].astype(float),scale=scale) for sp,e in ev.items()}
 manifest=dict(job=key,source=str(source),sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),seconds_per_arm=120,adam=dict(lr=1e-4,beta1=.9,beta2=.999,eps=1e-8,weight_decay=0,clipping=False),lambda_nn=lam,objective='mean MSE + lambda_nn/2 * sum(all parameters squared)',precision='float64',train_hash=str(z['hash']),eval_hashes={s:str(e['hash']) for s,e in ev.items()},gradient_check_relative=gradcheck,criteria= {k:st.c[k] for k in ['gradient_relative','objective_relative','prediction_RMS','strict_RMS']},certification='Endpoint gradient alone is NOT certification; no acceptance files written')
 save_json(out/'manifest.json',manifest)
 def metric(v,t,previous=None):
  f,g=fg(v);pp={sp:pred(v,e['G'].astype(float),e['q'].astype(float),scale=scale) for sp,e in ev.items()}
  row=dict(seconds=t,objective=f,train_mse=f-lam/2*(v@v),gradient_norm=float(np.linalg.norm(g)),gradient_ratio=float(np.linalg.norm(g)/max(lam*np.linalg.norm(v),1e-12)/1e-3))
  for sp in ev:
   row[sp+'_RMS_from_start']=float(np.sqrt(np.mean((pp[sp]-p0[sp])**2)))
   row[sp+'_EQ']=float(np.mean((pp[sp]-ev[sp]['y'])**2))
   row[sp+'_RMS_last_window']=None if previous is None else float(np.sqrt(np.mean((pp[sp]-previous[sp])**2)))
  return row,pp
 initial,_=metric(v0,0);save_json(out/'initial.json',initial)
 save_json(out/'status.json',dict(state='running',arm='adam',pid=os.getpid()))
 v=v0.copy();m=np.zeros_like(v);s=np.zeros_like(v);rows=[initial];prev=p0;start=time.monotonic();last=0;it=0
 while time.monotonic()-start<120:
  f,g=fg(v);it+=1;m=.9*m+.1*g;s=.999*s+.001*g*g;v-=1e-4*(m/(1-.9**it))/(np.sqrt(s/(1-.999**it))+1e-8)
  if time.monotonic()-start-last>=20:
   row,prev=metric(v,time.monotonic()-start,prev);row['updates']=it;rows.append(row);last=time.monotonic()-start;save_json(out/'adam_history.json',rows)
 row,pp=metric(v,time.monotonic()-start,prev);rows.append(row);save_json(out/'adam_history.json',rows);save_npz(out/'adam_final.npz',full_parameters=v,**pp)
 save_json(out/'status.json',dict(state='running',arm='existing',pid=os.getpid()))
 xx,mm,pp,elapsed=st.fit('affine_full',z,ev,x.copy(),out/'existing',120)
 vv=opt.evaluate(xx)[2];final,_=metric(vv,elapsed)
 hist=json.loads((out/'existing/history.json').read_text());summary=dict(initial=initial,adam=rows[-1],adam_updates=it,existing=final,existing_gradient_ratios=[r['gradient_relative']/1e-3 for r in hist],certified=False)
 save_json(out/'summary.json',summary)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for label,rr in [('Adam',rows),('Existing',hist)]:
  axs[0].semilogy([r['seconds'] for r in rr],[r.get('gradient_ratio',r.get('gradient_relative',0)/1e-3) for r in rr],'o-',label=label)
  axs[1].plot([r['seconds'] for r in rr],[r['objective'] for r in rr],'o-',label=label)
 for sp in ev:axs[2].plot([r['seconds'] for r in rows],[r[sp+'_RMS_from_start'] for r in rows],label='Adam '+sp)
 for sp in ev:axs[2].scatter([elapsed],[final[sp+'_RMS_from_start']],label='Existing '+sp,marker='x')
 axs[0].axhline(1,color='k',ls=':');axs[0].set_ylabel('Gradient / criterion');axs[1].set_ylabel('Objective');axs[2].set_ylabel('Prediction RMS from common start (not convergence)')
 for ax in axs:ax.set_xlabel('Wall seconds including diagnostics');ax.grid(alpha=.2);ax.legend()
 fig.suptitle(key+'; identical checkpoint, explicit L2=1e-6; 120s per arm');fig.tight_layout()
 dest=ROOT/'results/figures/adam_comparison_v1.png';fig.savefig(dest,dpi=150);plt.close(fig)
 save_json(out/'status.json',dict(state='complete',updated=time.time()));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()

