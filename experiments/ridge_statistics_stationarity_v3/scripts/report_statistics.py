from ridge_statistics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def csvout(name,rows):
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 config=json.loads((RUN/'A_config.json').read_text());B=config['B'];R=config['R'];rows=[];resids=[];times=[]
 for b in range(B):
  pool=np.load(RUN/'A'/f'pool{b}.npz')['pool'];zz=[np.load(RUN/'A'/f'pool{b}_data{r}/ridge.npz') for r in range(R)];Ps=np.stack([z['P'] for z in zz]);train=np.stack([z['train_mse'] for z in zz]);resids.extend([float(np.max(z['normal_residual'])) for z in zz]);times.extend([float(z['seconds']) for z in zz])
  for r,z in enumerate(zz):
   data=np.load(RUN/'A'/f'pool{b}_data{r}/data.npz');assert str(z['train_hash'])==fingerprint(data['H'],data['y']);assert list(z['n'])==NS
  for sp,omega in [('idg',pool),('icl',None)]:
   m=moments(omega)
   for i,n in enumerate(NS):rows.append(dict(pool=b,n=n,tau=n/900,split=sp,R=R,train_mse=float(train[:,i].mean()),**decomp(Ps[:,i],m)))
 csvout('A_per_pool.csv',rows);rng=np.random.default_rng(481102);idx=rng.integers(B,size=(50000,B));agg=[];contrasts=[]
 for sp in ['idg','icl']:
  vals=np.array([[next(r['E1_unbiased'] for r in rows if r['pool']==b and r['n']==n and r['split']==sp) for n in NS] for b in range(B)]);boot=vals[idx].mean(axis=1);mean=vals.mean(axis=0);lo,hi=np.quantile(boot,[.025,.975],axis=0)
  for i,n in enumerate(NS):
   rr=[r for r in rows if r['n']==n and r['split']==sp];a=dict(n=n,tau=n/900,split=sp,B=B,R=R,E1_unbiased=mean[i],CI95_low=lo[i],CI95_high=hi[i])
   for key in ['EQ','E0','E1','E0_corrected','train_mse']:a[key]=float(np.mean([r[key] for r in rr]))
   agg.append(a)
  if sp=='idg':
   pairs=[(450,405),(450,495),(450,585),(450,630),(900,630),(900,855),(900,945),(495,630)]
   differences=np.column_stack([vals[:,NS.index(a)]-vals[:,NS.index(b)] for a,b in pairs]);bd=differences[idx].mean(axis=1);dm=differences.mean(axis=0);se=differences.std(axis=0,ddof=1)/np.sqrt(B);crit=float(np.quantile(np.max(np.abs((bd-dm)/se),axis=1),.95))
   for j,(a,b) in enumerate(pairs):
    ci=np.quantile(bd[:,j],[.025,.975]);contrasts.append(dict(tau_a=a/900,tau_b=b/900,difference=dm[j],pointwise_CI_low=ci[0],pointwise_CI_high=ci[1],simultaneous_CI_low=dm[j]-crit*se[j],simultaneous_CI_high=dm[j]+crit*se[j],bootstrap_replicates=len(idx),family_size=len(pairs)))
   freq=np.bincount(np.argmax(boot[:,:3],axis=1),minlength=3)/len(boot);js(OUT/'A_peak_location.json',dict(first_region_grid=[.45,.5,.55],bootstrap_argmax_frequency=freq.tolist(),note='Sampling stability of selected grid maximum; not posterior probability or continuous peak confidence interval',simultaneous_contrast_critical=crit))
  FIG.mkdir(parents=True,exist_ok=True);fig,ax=plt.subplots(figsize=(8,5))
  for v in vals:ax.plot(np.array(NS)/900,v,color='tab:blue',alpha=.13,lw=.7)
  ax.errorbar(np.array(NS)/900,mean,yerr=[mean-lo,hi-mean],fmt='o-',capsize=3,label=f'Direct ridge B={B}, R={R}; pool-bootstrap 95% CI')
  grid=np.linspace(.35,1.1,500);ax.plot(grid,[theory(t,LAM,.01,.5,.3)[sp+'_E1'] for t in grid],'k-',label='Asymptotic reduced linear attention')
  for t in [.5,1]:ax.axvline(t,color='grey',ls=':',lw=1)
  ax.set(xlabel='tau = n/d^2',ylabel=f'E1 {sp.upper()} (R/(R-1) corrected)',title='Exact population evaluation; pointwise pool-cluster bootstrap intervals');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(FIG/f'A_{sp}.{ext}',dpi=180)
  plt.close(fig)
 csvout('A_summary.csv',agg);csvout('A_IDG_contrasts.csv',contrasts)
 js(OUT/'A_audit.json',dict(datasets=B*R,ridge_solves=B*R*len(NS),all_hashes_verified=True,max_EQ_identity=max(r['identity_error'] for r in rows),max_normal_equation_residual=max(resids),sum_job_seconds=sum(times),bootstrap='50000 jointly resampled pools; entire tau vectors retained; finite-R variability included at cluster level; no context pseudoreplication'))
 print(json.dumps(contrasts,indent=2))
if __name__=='__main__':main()
