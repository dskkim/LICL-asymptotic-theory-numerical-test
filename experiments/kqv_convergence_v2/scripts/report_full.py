"""Historical full models: time dependence, not architecture-only causation."""
from report import *
def old_comparison():
 rows=[];evals={}
 for b in range(2):
  for sp in ['icl','idg']:
   z=load(ROOT/'runs/full_linear_fig5a_main_v1'/f'eval_pool{b}_{sp}.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']));evals[b,sp]=(z['y'].astype(float),str(z['hash']))
 for model,run in [('AdamW_full','full_linear_fig5a_main_v1'),('factor_L2_full','full_linear_weak_l2_1e6_v1')]:
  for n in [450,630,900]:
   for b in range(2):
    names=[f'n{n}_pool{b}_data{r}' for r in range(4)]
    hashes=[]
    for name in names:
     with np.load(ROOT/'runs/full_linear_fig5a_main_v1'/name/'data.npz') as z:hashes.append(str(z['hash']))
    for step in [128000,256000,512000,1100000]:
     paths=[ROOT/'runs'/run/name/f'pred_{step}.npz' for name in names]
     if not all(p.exists() for p in paths):continue
     zs=[load(p) for p in paths]
     for z,h in zip(zs,hashes):assert str(z['train_hash'])==h
     prev=step==1100000
     for sp in ['icl','idg']:
      for z in zs:assert str(z[sp+'_hash'])==evals[b,sp][1]
      f=np.stack([z[sp] for z in zs]);y=evals[b,sp][0];d=decomposition(f,y)
      change=np.nan
      if prev:
       earlier=np.stack([load(ROOT/'runs'/run/name/'pred_512000.npz')[sp] for name in names]);change=float(np.sqrt(np.mean((f-earlier)**2)))
      rows.append(dict(model=model,n=n,tau=n/900,pool=b,step=step,split=sp,train_mse=float(np.mean([z['train_mse'] for z in zs])),gradient_norm=float(np.mean([z['gradient_norm'] for z in zs])),prediction_RMS_change_512k_to_1100k=change,**d))
 csvsave('historical_full_time_dependence.csv',rows)
 fig,axs=plt.subplots(1,3,figsize=(15,4))
 for model,ls in [('AdamW_full','-'),('factor_L2_full','--')]:
  for n,color in zip([450,630,900],['tab:blue','tab:orange','tab:green']):
   rr=[r for r in rows if r['model']==model and r['n']==n and r['split']=='idg'];steps=sorted({r['step'] for r in rr});label=f'{model}, tau={n/900:g}'
   for ax,key in zip(axs,['train_mse','E1_unbiased','gradient_norm']):ax.plot(steps,[np.mean([r[key] for r in rr if r['step']==s]) for s in steps],ls,color=color,label=label);ax.set(xlabel='Updates',ylabel=key);ax.grid(alpha=.2)
 axs[0].set_yscale('log');axs[2].set_yscale('log');axs[1].legend(fontsize=7);fig.suptitle('Historical full KQV: AdamW vs factor L2 (regularization differs)');fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'figure3a_full_time_dependence.{ext}',dpi=180)
 plt.close(fig)
def c_pilot():
 rows=[];fig,axs=plt.subplots(1,3,figsize=(15,4))
 jobs=[p for solver in ['C','C_balanced','C_trust','C_hybrid','C_hybrid_ncg','C_als','C_als_balanced'] for p in (RUN/solver).glob('*/n630_pool0_data0')]
 for jd in sorted(jobs):
  if not (jd/'history.json').exists():continue
  hist=json.loads((jd/'history.json').read_text());variant=jd.parent.parent.name+'/'+jd.parent.name
  if len(hist)>1 and hist[-1]['iteration']==hist[-2]['iteration']:hist=hist[:-1]
  for h in hist:h['gradient_relative_to_penalty']=h.get('gradient_relative_to_penalty',h['gradient_norm']/max(1e-6*h['parameter_norm'],1e-12))
  for ax,key in zip(axs,['objective','gradient_relative_to_penalty','idg_prediction_change_RMS']):
   hh=[h for h in hist if key!='idg_prediction_change_RMS' or h['iteration']>0]
   ax.semilogy([h['seconds'] for h in hh],[max(h[key],1e-16) for h in hh],label=variant);ax.set(xlabel='Optimization seconds',ylabel=key);ax.grid(alpha=.2)
  s=json.loads((jd/'status.json').read_text());rows.append(dict(variant=variant,converged=s['converged'],reason=s['reason'],**hist[-1]))
 if rows:
  common=set.intersection(*[set(r) for r in rows]);csvsave('architecture_pilot.csv',[{k:r[k] for k in rows[0] if k in common} for r in rows]);axs[-1].legend(fontsize=7);fig.suptitle("Factor-L2: one dataset, no E1 estimate; endpoints not converged\nPrediction changes use each method's own saved-iterate interval",fontsize=11);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(FIG/f'figure3b_architecture_pilot.{ext}',dpi=180)
 plt.close(fig)
if __name__=='__main__':old_comparison();c_pilot()