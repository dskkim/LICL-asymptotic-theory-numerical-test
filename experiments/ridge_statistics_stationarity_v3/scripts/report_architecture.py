"""Converged retrained ensembles only; pair complete datasets across all masks."""
from feature_components import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3';FIG=ROOT/'results/figures/ridge_statistics_stationarity_v3';CR=NEW.parent/'C'
VARIANTS=['both','no_bias','value_x_zero','full'];LABELS=['H only','H + value','H + affine','Full']
def report():
 rows=[];covrows=[];model_checks=[];coverage={};max_identity=0.;max_cov=0.
 for b in [0,1]:
  rr=[r for r in range(4) if all((CR/f'n630_pool{b}_data{r}_{v}.json').exists() for v in VARIANTS)]
  coverage[str(b)]=rr
  if len(rr)<2:continue
  for v in VARIANTS:
   pp={sp:[] for sp in ['icl','idg']};cc={sp:[] for sp in pp};train=[];truth={}
   for r in rr:
    marker=json.loads((CR/f'n630_pool{b}_data{r}_{v}.json').read_text());source=Path(marker['source']);s=json.loads((source/'status.json').read_text());assert s['converged'];t=FullTask(630,b,r,v);z=load(source/'predictions.npz');theta=load(source/'latest.npz')['full_parameters'];assert str(z['train_hash'])==t.hash;train.append(s['train_mse']);assert s['gradient_relative_to_penalty']<1e-3;assert np.max(np.abs(theta[~t.mask]),initial=0)<1e-14;model_checks.append(dict(pool=b,dataset=r,variant=v,source=str(source),state=s['state'],train_mse=s['train_mse'],gradient_norm=s['gradient_norm'],gradient_relative_to_penalty=s['gradient_relative_to_penalty'],objective=s['objective'],penalty=s['penalty'],iteration=s['iteration'],seconds=s['seconds']))
    for sp,(G,q,y,h) in t.ev.items():
     assert str(z[sp+'_hash'])==h;f=z[sp];c=components(theta,G,q);np.testing.assert_allclose(c.sum(axis=0),f,rtol=1e-9,atol=1e-9);pp[sp].append(f);cc[sp].append(c);truth[sp]=y
   for sp in pp:
    f=np.stack(pp[sp]);y=truth[sp];avg=f.mean(axis=0);EQ=float(np.mean((f-y)**2));E0=float(np.mean((avg-y)**2));E1=float(np.mean((f-avg)**2));R=len(rr);unbiased=E1*R/(R-1);max_identity=max(max_identity,abs(EQ-E0-E1));c=np.stack(cc[sp]);delta=c-c.mean(axis=0);cov=np.einsum('ram,rbm->ab',delta,delta)/(R*c.shape[-1]);max_cov=max(max_cov,abs(cov.sum()-E1));rows.append(dict(pool=b,variant=v,split=sp,R=R,tau=.7,train_mse=float(np.mean(train)),EQ=EQ,E0=E0,E1=E1,E1_unbiased=unbiased,E0_corrected=EQ-unbiased))
    for a in range(4):
     for k in range(4):covrows.append(dict(pool=b,variant=v,split=sp,component_a=['H','xx','self','affine'][a],component_b=['H','xx','self','affine'][k],covariance=cov[a,k],unbiased_covariance=cov[a,k]*R/(R-1)))
 audit=dict(coverage=coverage,complete=all(len(x)==4 for x in coverage.values()),EQ_identity_max=max_identity,covariance_identity_max=max_cov,note='B=2 descriptive pool variation; no reliable population confidence interval. Partial convergence-selected coverage must not be interpreted as an unbiased architecture effect. R correction separate. Same seed301, retrained masks; factor-L2 effects on effective parameters need not match.')
 assert max_identity<1e-9 and max_cov<1e-9
 save_json(TAB/'C_audit.json',audit)
 if not rows:print('C report awaits complete paired datasets');return
 for fn,data in [('C_per_pool.csv',rows),('C_component_covariance.csv',covrows),('C_model_diagnostics.csv',model_checks)]:
  with (TAB/fn).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 fig,axs=plt.subplots(1,3,figsize=(13,4))
 for b in [0,1]:
  for ax,sp in zip(axs[:2],['idg','icl']):
   z=[next((r for r in rows if r['pool']==b and r['variant']==v and r['split']==sp),None) for v in VARIANTS]
   if all(x is not None for x in z):ax.plot(range(4),[r['E1_unbiased'] for r in z],'o-',label=f'pool {b}, R={z[0]["R"]}')
  z=[next((r for r in rows if r['pool']==b and r['variant']==v and r['split']=='idg'),None) for v in VARIANTS]
  if all(x is not None for x in z):axs[2].semilogy(range(4),[r['train_mse'] for r in z],'o-',label=f'pool {b}')
 for ax,title in zip(axs,['IDG dataset fluctuation (R corrected)','ICL dataset fluctuation (R corrected)','Training MSE']):ax.set_title(title);ax.set_xticks(range(4),LABELS,rotation=20);ax.grid(alpha=.3);ax.legend(fontsize=8)
 fig.suptitle('Retrained stationary 2x2 controls, tau=0.7; factor L2=1e-6; '+('COMPLETE' if audit['complete'] else 'PARTIAL paired coverage'))
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'C_architecture.{ext}',dpi=180)
 if audit['complete']:
  contrasts=[]
  for b in [0,1]:
   for sp in ['icl','idg']:
    vals={r['variant']:r['E1_unbiased'] for r in rows if r['pool']==b and r['split']==sp}
    for name,weights in [('value_without_affine',{'no_bias':1,'both':-1}),('value_with_affine',{'full':1,'value_x_zero':-1}),('affine_without_value',{'value_x_zero':1,'both':-1}),('affine_with_value',{'full':1,'no_bias':-1}),('interaction',{'full':1,'both':1,'value_x_zero':-1,'no_bias':-1})]:contrasts.append(dict(pool=b,split=sp,contrast=name,E1_difference=sum(vals[k]*w for k,w in weights.items())))
  with (TAB/'C_paired_contrasts.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=contrasts[0]);w.writeheader();w.writerows(contrasts)
  from matplotlib.colors import TwoSlopeNorm
  fig2,aa=plt.subplots(2,4,figsize=(14,7),layout='constrained')
  terms=['H','xx','self','affine']
  for i,sp in enumerate(['idg','icl']):
   mats=[]
   for v in VARIANTS:
    mat=np.array([[np.mean([r['unbiased_covariance'] for r in covrows if r['variant']==v and r['split']==sp and r['component_a']==a and r['component_b']==b]) for b in terms] for a in terms]);mats.append(mat)
   limit=max(float(np.max(np.abs(x))) for x in mats);norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
   for j,(mat,label) in enumerate(zip(mats,LABELS)):
    ax=aa[i,j];im=ax.imshow(mat,cmap='coolwarm',norm=norm);ax.set_xticks(range(4),terms,rotation=30);ax.set_yticks(range(4),terms);ax.set_title(f"{sp.upper()} {label}\nsum={mat.sum():.4g}")
    for a in range(4):
     for b in range(4):ax.text(b,a,f'{mat[a,b]:.2g}',ha='center',va='center',fontsize=8)
   fig2.colorbar(im,ax=list(aa[i]),shrink=.8,label='R-corrected covariance, mean of 2 pools')
  fig2.suptitle('Retrained component covariance; all entries sum to E1 (not frozen ablation)')
  for ext in ['png','pdf']:fig2.savefig(FIG/f'C_covariance.{ext}',dpi=180)
 print('C REPORT',audit,flush=True)
if __name__=='__main__':report()
