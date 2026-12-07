"""Saved-bank paired peak discrimination and saved optimization history; no training."""
from pathlib import Path
import json,csv
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import psutil
psutil.Process().cpu_affinity([0,1]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'results/tables/ensemble_subsampling_20261123'
OUT=ROOT/'results/tables/peak_discrimination_20261123';OUT.mkdir(exist_ok=True)
FIG=ROOT/'results/figures/peak_discrimination_20261123';FIG.mkdir(exist_ok=True)
bank=np.load(SRC/'pairwise_prediction_distances.npz');sel=np.load(SRC/'selection_indices.npz')
orders=sel['pool_order'];ds=sel['dataset_order'];T=len(orders)
models=['affine_full','theory_full','reduced_linear_attention'];names=['Affine full KQV','Bias-free full KQV','Reduced linear attention'];ns=[360,450,540,630];taus=np.array(ns)/900
sizes=[(8,8),(6,6),(6,4),(4,6),(4,4)];rows=[];freq=[];base_summary=[]
fig,axes=plt.subplots(1,3,figsize=(13,4.5))
for model,name,ax in zip(models,names,axes):
 D=np.stack([bank[f'{model}_{n}_idg'] for n in ns])
 full=D.sum((2,3))/112;win=int(np.argmax(full.mean(1)))
 base_summary.append(dict(model=model,peak_tau=float(taus[win]),means=full.mean(1).tolist()))
 for si,(B,R) in enumerate(sizes):
  if B==8:per=full[None,:,:];ids=np.arange(8)[None,:]
  else:
   w=np.zeros((T,8,8));np.put_along_axis(w,ds[:,:,:R],1,axis=2)
   per=np.einsum('tbi,kbij,tbj->tkb',w,D,w,optimize=True)/(2*R*(R-1));ids=orders[:,:B]
  chosen=np.take_along_axis(per,np.broadcast_to(ids[:,None,:],(len(per),4,B)),axis=2)
  means=chosen.mean(2);d=chosen[:,1,:]-chosen[:,0,:]
  rng=np.random.default_rng(2026112303);boot=rng.multinomial(B,np.full(B,1/B),size=4000)/B
  bd=d@boot.T;lo,hi=np.quantile(bd,[.025,.975],axis=1)
  # Bonferroni 95% family-wise percentile intervals for fixed bank winner vs 3 other grid points.
  allpass=np.ones(len(per),bool);cis=[]
  for j in range(4):
   if j==win:continue
   diff=chosen[:,win,:]-chosen[:,j,:];bdelta=diff@boot.T
   low,high=np.quantile(bdelta,[.05/6,1-.05/6],axis=1)
   allpass &= low>0
   cis.append(dict(competitor_tau=float(taus[j]),difference=float(diff[0].mean()),CI_low=float(low[0]),CI_high=float(high[0])))
  r=dict(model=model,B=B,R=R,delta_05_minus_04=float(d[0].mean()),paired_low=float(lo[0]),paired_high=float(hi[0]),bank_peak_tau=float(taus[win]),peak_match_fraction=float(np.mean(np.argmax(means,axis=1)==win)),paired_sign_confident_fraction=float(np.mean((lo>0)|(hi<0))),all_competitors_confident_fraction=float(allpass.mean()),display_all_competitors_confident=bool(allpass[0]))
  rows.append(r)
  (OUT/f'{model}_B{B}R{R}_contrasts.json').write_text(json.dumps(cis,indent=2))
  for j,tau in enumerate(taus):freq.append(dict(model=model,B=B,R=R,tau=tau,frequency=float(np.mean(np.argmax(means,axis=1)==j))))
  ax.errorbar(si,r['delta_05_minus_04'],yerr=[[r['delta_05_minus_04']-r['paired_low']],[r['paired_high']-r['delta_05_minus_04']]],fmt='o',capsize=5,color='C'+str(si))
 ax.axhline(0,color='.4',ls='--');ax.set_title(name);ax.set_xticks(range(5),['8,8','6,6','6,4','4,6','4,4']);ax.set_xlabel('(B,R)');ax.grid(alpha=.2)
axes[0].set_ylabel('IDG E1(0.5) - E1(0.4), R-corrected')
fig.suptitle('Paired pool bootstrap 95% intervals; fixed random draw for each size')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(FIG/f'paired_peak_contrast.{ext}',dpi=170)
plt.close(fig)
for fn,data in [('contrasts.csv',rows),('peak_frequencies.csv',freq)]:
 with (OUT/fn).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
(OUT/'baseline.json').write_text(json.dumps(base_summary,indent=2))
# Trace saved main-path histories, excluding separate short diagnostics and perturbations.
r=ROOT/'runs/stationary_full_sweep_v4';job='n990_pool0_data2_seed301'
paths=[r/'jobs'/job/'varpro_full_n990_seed301_pool0_data2/history.json',r/'jobs'/job/'projected_full_n990_seed301/history.json']
paths+=sorted((r/'tau_extension_20261116'/job).glob('attempt_*/history.json'))
paths+=sorted((r/'recovery4h_20261117'/job).glob('round_*/history.json'))
extra=ROOT/'runs/full_kqv_final_v1/affine_extra_20261123'
paths+=sorted(extra.glob('round_*/history.json'))
trace=[];stages=[];offset=0
for p in paths:
 a=json.loads(p.read_text());status=p.with_name('status.json');s=json.loads(status.read_text()) if status.exists() else {}
 group='initial' if '/jobs/' in p.as_posix() else 'extension' if 'tau_extension' in str(p) else '4h recovery' if 'recovery4h' in str(p) else 'additional'
 method=s.get('method','projected Newton' if 'projected_full' in str(p) else 'variable projection')
 stages.append(dict(path=str(p.relative_to(ROOT)),group=group,method=method,start_hours=offset/3600,duration=float(a[-1]['seconds']),rows=len(a),first_objective=a[0]['objective'],last_objective=a[-1]['objective']))
 for z in a:
  trace.append(dict(history=str(p.relative_to(ROOT)),group=group,method=method,recorded_hours=(offset+z['seconds'])/3600,iteration=z['iteration'],**{k:z.get(k,float('nan')) for k in ['objective','train_mse','penalty','gradient_norm','gradient_relative_to_penalty','parameter_norm','icl_EQ','idg_EQ']}))
 offset+=a[-1]['seconds']
with (OUT/'gradient_trace.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=trace[0].keys());w.writeheader();w.writerows(trace)
(OUT/'gradient_stages.json').write_text(json.dumps(stages,indent=2))
fig,axes=plt.subplots(2,2,figsize=(13,8));colors={'initial':'#666666','extension':'#0072B2','4h recovery':'#009E73','additional':'#D55E00'}
for stage in stages:
 zz=[z for z in trace if z['history']==stage['path']];x=[z['recorded_hours'] for z in zz];col=colors[stage['group']]
 for ax,key in zip(axes.ravel(),['gradient_norm','gradient_relative_to_penalty','objective','parameter_norm']):ax.plot(x,[z[key] for z in zz],color=col,lw=.8)
axes[0,0].plot([z['recorded_hours'] for z in trace],[1e-9*z['parameter_norm'] for z in trace],'k--',label='Absolute equivalent of stopping threshold')
axes[0,1].axhline(1e-3,color='k',ls='--',label='Required < 1e-3')
for ax in axes.ravel()[:3]:ax.set_yscale('log')
for ax,title in zip(axes.ravel(),['Absolute full gradient norm','Gradient / (lambda_NN * parameter norm)','Objective: MSE + factor-L2','Parameter norm (normalizer / 1e-6)']):ax.set_title(title);ax.set_xlabel('Cumulative recorded optimizer time (hours)');ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],color=c,label=g) for g,c in colors.items()],loc='upper center',ncol=4,bbox_to_anchor=(.5,.965))
fig.suptitle('Affine KQV: tau=1.1, pool=0, dataset=2; all saved main-path histories')
fig.text(.5,.01,'Time concatenates recorded histories; excludes downtime and unlogged intervals. Separate diagnostic branches excluded.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.035,1,.92))
for ext in ['png','pdf']:fig.savefig(FIG/f'gradient_history.{ext}',dpi=170)
# Recent continuation with optimizer labels, gradient oscillations vs descending objective.
fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
start=next(s['start_hours'] for s in stages if s['group']=='additional')
for st in stages:
 if st['group']!='additional':continue
 zz=[z for z in trace if z['history']==st['path']];x=np.array([z['recorded_hours'] for z in zz])-start;c='C0' if 'trust' in st['method'] else 'C1'
 axes[0].plot(x,[z['gradient_relative_to_penalty'] for z in zz],color=c,lw=1)
 axes[1].plot(x,[z['objective'] for z in zz],color=c,lw=1)
axes[0].set_yscale('log');axes[0].axhline(.001,color='k',ls='--');axes[0].set_ylabel('Relative gradient');axes[1].set_ylabel('Objective');axes[1].set_xlabel('Recorded continuation time (hours)')
axes[0].legend(handles=[Line2D([0],[0],color='C0',label='trust-krylov'),Line2D([0],[0],color='C1',label='L-BFGS-B')]);fig.suptitle('Continuation from original 4-hour endpoint; unchanged convergence threshold')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(FIG/f'gradient_continuation.{ext}',dpi=170)
summary={}
for g in colors:
 z=[v for v in trace if v['group']==g]
 summary[g]=dict(first=z[0],last=z[-1],gradient_min=min(v['gradient_norm'] for v in z),gradient_max=max(v['gradient_norm'] for v in z),relative_min=min(v['gradient_relative_to_penalty'] for v in z),relative_max=max(v['gradient_relative_to_penalty'] for v in z))
(OUT/'gradient_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(rows,indent=2));print('gradient_summary',json.dumps({g:{k:v for k,v in s.items() if k not in ['first','last']} for g,s in summary.items()}));print('last',json.dumps(trace[-1]));print('DONE')

