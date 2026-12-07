"""Diagnostic only: include uncertified saved predictions without changing acceptance."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,csv,hashlib,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/full_kqv_final_v1';OLD=ROOT/'runs/stationary_full_sweep_v4'
OUT=ROOT/'results/tables/uncertified_snapshot_20261123';FIG=ROOT/'results/figures/uncertified_snapshot_20261123';OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
rows=[];vals=[];oldvals=[];snap={};ncert=0
for b in range(8):
 pp=[];op=[]
 for d in range(8):
  key=f'n990_pool{b}_data{d}';ap=RUN/'affine_full'/key/'accepted.json';ref=json.loads((RUN/'reduced_linear_attention'/key/'accepted.json').read_text());cert=ap.exists()
  if cert:
   a=json.loads(ap.read_text());p=Path(a['predictions']);ncert+=1
  else:
   bases=[RUN/'affine_full'/key,OLD/'jobs'/(key+'_seed301'),OLD/'tau_extension_20261116'/(key+'_seed301'),OLD/'recovery4h_20261117'/(key+'_seed301')]
   if (b,d)==(0,2):bases.append(RUN/'affine_extra_20261123')
   candidates=[p for base in bases for p in base.rglob('predictions.npz') if not any('perturb' in part.lower() for part in p.parts)]
   assert candidates,key
   p=max(candidates,key=lambda p:p.stat().st_mtime)
  before=p.stat();blob=p.read_bytes();assert p.stat().st_mtime_ns==before.st_mtime_ns
  import io
  with np.load(io.BytesIO(blob)) as z:
   assert str(z['train_hash'])==ref['train_hash'];assert str(z['idg_hash'])==ref['eval_hashes']['idg'];f=z['idg'].astype(float).copy();assert np.isfinite(f).all()
  pp.append(f);op.append(f);snap[key]=f
  if (b,d)==(0,2):
   q=OLD/'recovery4h_20261117/n990_pool0_data2_seed301/round_006/predictions.npz'
   with np.load(q) as z:assert str(z['idg_hash'])==ref['eval_hashes']['idg'];op[-1]=z['idg'].astype(float)
  rows.append(dict(pool=b,dataset=d,certified=cert,path=str(p),mtime=before.st_mtime,sha256=hashlib.sha256(blob).hexdigest(),train_hash=ref['train_hash'],idg_hash=ref['eval_hashes']['idg']))
 vals.append(float(np.var(np.stack(pp),axis=0,ddof=1).mean()));oldvals.append(float(np.var(np.stack(op),axis=0,ddof=1).mean()))
vals=np.array(vals);rng=np.random.default_rng(2026112305);idx=rng.integers(0,8,(10000,8));ci=np.quantile(vals[idx].mean(1),[.025,.975]);deltas=vals-np.array(oldvals)
summary=dict(tau=1.1,B=8,R=8,certified=ncert,uncertified=64-ncert,E1_unbiased=float(vals.mean()),CI=ci.tolist(),E1_raw=float(vals.mean()*7/8),E1_with_old_4h_endpoint=float(np.mean(oldvals)),single_endpoint_effect=float(deltas.mean()),per_pool=vals.tolist(),old_endpoint_per_pool=oldvals,warning='Optimization-contaminated diagnostic; mixed training budgets, not converged ensemble. CI reflects pool sampling only, not optimization error.',time=time.time())
with (OUT/'sources.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
np.savez_compressed(OUT/'idg_prediction_snapshot.npz',**snap);(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
with (OUT/'per_pool.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(['pool','E1_latest','E1_old_endpoint']);w.writerows(zip(range(8),vals,oldvals))
curves=list(csv.DictReader((ROOT/'results/tables/ensemble_subsampling_20261123/curves.csv').open()));ext=list(csv.DictReader((ROOT/'results/tables/full_kqv_tau03_combined/summary.csv').open()))
fig,ax=plt.subplots(figsize=(10,6));names={'affine_full':'Affine: certified B8/R8','theory_full':'Bias-free: certified B8/R8','reduced_linear_attention':'reduced linear attention B8/R8'}
for model,col in zip(names,['#d97706','#2563eb','#238b45']):
 ss=[r for r in curves if r['model']==model and r['split']=='idg' and r['B']=='8' and r['R']=='8'];ss+= [r for r in ext if r['model']==model and r['split']=='idg' and float(r['tau'])==.3]
 by={round(float(r['tau']),3):r for r in ss};xx=np.arange(3,15)/10;yy=[float(by[round(x,3)]['E1']) if round(x,3) in by else np.nan for x in xx]
 ax.plot(xx,yy,'o-',color=col,label=names[model])
ax.errorbar(1.1,vals.mean(),yerr=[[vals.mean()-ci[0]],[ci[1]-vals.mean()]],fmt='s',color='crimson',capsize=5,markersize=8,label=f'Affine diagnostic: {64-ncert}/64 uncertified')
ax.plot([1,1.1,1.2],[float(next(r['E1'] for r in curves if r['model']=='affine_full' and r['split']=='idg' and r['B']=='8' and float(r['tau'])==1)),vals.mean(),float(next(r['E1'] for r in curves if r['model']=='affine_full' and r['split']=='idg' and r['B']=='8' and float(r['tau'])==1.2))],'--',color='crimson',alpha=.5)
off=next(r for r in ext if r['model']=='affine_full' and r['split']=='idg' and float(r['tau'])==1.1)
ax.plot(1.1,float(off['E1']),'x',color='.2',markersize=9,label=f"Certified subset only: B{off['B']}/R{off['R']}")
for x in [.5,1]:ax.axvline(x,ls=':',color='.7')
ax.set(xlabel='tau',ylabel='IDG E1 (R corrected)',title='Diagnostic snapshot including unfinished affine models');ax.legend(fontsize=9);ax.grid(alpha=.15)
fig.text(.5,.01,'Red interval: pool bootstrap only; excludes optimization uncertainty. Red point is NOT a certified result.\nBlack cross uses a different, small ensemble; its difference is not purely an optimization effect.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.065,1,1))
for e in ['png','pdf']:fig.savefig(FIG/f'idg_uncertified.{e}',dpi=170)
print(json.dumps(summary,indent=2))
