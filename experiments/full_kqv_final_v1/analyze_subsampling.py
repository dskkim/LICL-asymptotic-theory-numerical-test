"""Matched finite-bank B/R sensitivity; no training and no replacement of results."""
from common import *
import psutil,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
psutil.Process().cpu_affinity([0,1]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
OUT=ROOT/'results/tables/ensemble_subsampling_20261123';FIG=ROOT/'results/figures/ensemble_subsampling_20261123';OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
MODELS=['affine_full','theory_full','reduced_linear_attention'];SIZES=[(6,6),(6,4),(4,6),(4,4)];T=5000
rng=np.random.default_rng(2026112301)
# Trial zero is the displayed random draw. Nested selections ensure fair paired comparisons.
orders=np.argsort(rng.random((T,8)),axis=1);ds=np.argsort(rng.random((T,8,8)),axis=2)
np.savez_compressed(OUT/'selection_indices.npz',pool_order=orders,dataset_order=ds,seed=2026112301)
weights={};poolmasks={}
for B,R in SIZES:
 w=np.zeros((T,8,8));np.put_along_axis(w,ds[:,:,:R],1,axis=2);weights[B,R]=w
 pm=np.zeros((T,8));np.put_along_axis(pm,orders[:,:B],1,axis=1);poolmasks[B,R]=pm
rows=[];sensitivity=[];bank={};missing=[];audit=[]
for model in MODELS:
 for n in CFG['ns']:
  aa=[RUN/model/key(n,b,r)/'accepted.json' for b in range(8) for r in range(8)]
  if not all(p.exists() for p in aa):missing.append(dict(model=model,n=n));continue
  pair={sp:[] for sp in ['icl','idg']}
  for b in range(8):
   pp={sp:[] for sp in pair};evalhash={}
   for r in range(8):
    a=read(RUN/model/key(n,b,r)/'accepted.json')
    assert (a['n'],a['pool'],a['dataset'])==(n,b,r)
    with np.load(a['predictions']) as z:
     assert str(z['train_hash'])==a['train_hash']
     for sp in pp:
      eh=str(z[sp+'_hash']);assert eh==a['eval_hashes'][sp]
      if sp in evalhash:assert evalhash[sp]==eh
      evalhash[sp]=eh;pp[sp].append(z[sp].astype(float))
   for sp in pair:
    f=np.stack(pp[sp]);assert np.isfinite(f).all()
    D=np.array([[np.mean((x-y)**2) for y in f] for x in f]);pair[sp].append(D)
    direct=float(np.var(f,axis=0,ddof=1).mean());formula=D.sum()/(2*8*7)
    assert np.isclose(direct,formula,rtol=1e-11,atol=1e-12)
    ids=ds[0,b,:4];test=np.var(f[ids],axis=0,ddof=1).mean();assert np.isclose(test,D[np.ix_(ids,ids)].sum()/24,rtol=1e-11,atol=1e-12)
  for sp in pair:
   D=np.stack(pair[sp]);base_pool=D.sum((1,2))/(2*8*7);base=base_pool.mean();bank[model,n,sp]=D
   brng=np.random.default_rng(2026112302);lo,hi=np.quantile(base_pool[brng.integers(0,8,(4000,8))].mean(1),[.025,.975])
   rows.append(dict(model=model,tau=n/900,split=sp,B=8,R=8,E1=base,CI_low=lo,CI_high=hi))
   for B,R in SIZES:
    per=np.einsum('tbi,bij,tbj->tb',weights[B,R],D,weights[B,R],optimize=True)/(2*R*(R-1))
    estimates=(per*poolmasks[B,R]).sum(1)/B
    chosen=per[0,orders[0,:B]];brng=np.random.default_rng(2026112302);lo,hi=np.quantile(chosen[brng.integers(0,B,(4000,B))].mean(1),[.025,.975])
    rows.append(dict(model=model,tau=n/900,split=sp,B=B,R=R,E1=estimates[0],CI_low=lo,CI_high=hi))
    delta=(estimates-base)/base;qlo,qhi=np.quantile(estimates,[.025,.975])
    sensitivity.append(dict(model=model,tau=n/900,split=sp,B=B,R=R,baseline=base,mean=float(estimates.mean()),sd=float(estimates.std(ddof=1)),relative_RMSE=float(np.sqrt(np.mean(delta**2))),abs_relative_p95=float(np.quantile(abs(delta),.95)),subsample_p025=qlo,subsample_p975=qhi,display_relative_difference=delta[0]))
 print('loaded',model,n,flush=True)
for name,data in [('curves.csv',rows),('sensitivity.csv',sensitivity)]:
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
np.savez_compressed(OUT/'pairwise_prediction_distances.npz',**{f'{m}_{n}_{sp}':v for (m,n,sp),v in bank.items()})
save(OUT/'method.json',dict(seed=2026112301,repeats=T,missing=missing,estimator='Within-pool variance with denominator R-1, averaged across pools; raw finite-R E1=(R-1)/R times plotted value',errorbars='95 percent bootstrap of selected pools, 4000 draws; not new independent-run uncertainty',sensitivity='Without-replacement repeated subsets of fixed observed B8R8 bank; not a confidence interval or guaranteed future experiment uncertainty',paired='Same nested pool/dataset selections across models and tau; selection independent of predictions',validation='Pair-distance formula independently agrees with direct variance at R8 and R4 for every pool/split',training='None; input checkpoints unchanged'))
colors=['#0072B2','#D55E00','#009E73','#CC79A7'];names={'affine_full':'Affine full KQV','theory_full':'Bias-free full KQV','reduced_linear_attention':'Reduced linear attention'}
for sp in ['idg','icl']:
 fig,axes=plt.subplots(3,4,figsize=(16,10),sharex=True,sharey='row')
 for i,m in enumerate(MODELS):
  base={r['tau']:r for r in rows if r['model']==m and r['split']==sp and r['B']==8}
  for j,(B,R) in enumerate(SIZES):
   ax=axes[i,j];ss={r['tau']:r for r in rows if r['model']==m and r['split']==sp and (r['B'],r['R'])==(B,R)}
   xs=[n/900 for n in CFG['ns']]
   for group,col,label in [(base,'#333333','B8 R8'),(ss,colors[j],f'B{B} R{R} random subset')]:
    yy=np.array([group[x]['E1'] if x in group else np.nan for x in xs]);low=np.array([group[x]['CI_low'] if x in group else np.nan for x in xs]);high=np.array([group[x]['CI_high'] if x in group else np.nan for x in xs]);ax.errorbar(xs,yy,yerr=[yy-low,high-yy],fmt='o-' if group is ss else '.--',lw=1.3,capsize=2,color=col,label=label,alpha=.85)
   for x in [.5,1]:ax.axvline(x,color='.8',ls=':',lw=1)
   if i==0:ax.set_title(f'B={B}, R={R} ({B*R} models/tau)')
   if j==0:ax.set_ylabel(names[m]+'\n'+sp.upper()+' E1 (R corrected)')
   if i==2:ax.set_xlabel('tau')
   if i==0:ax.legend(fontsize=7)
   ax.grid(alpha=.15)
 fig.suptitle('One reproducible random subset per size; bars: 95% pool bootstrap',fontsize=14)
 fig.text(.5,.012,'Matched selections across models and tau. Affine tau=1.1 omitted (incomplete B8 R8); no interpolation across missing data.',ha='center',fontsize=10)
 fig.tight_layout(rect=(0,.035,1,.96))
 for ext in ['png','pdf']:fig.savefig(FIG/f'E1_{sp}_subsets.{ext}',dpi=160)
 plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
for i,sp in enumerate(['idg','icl']):
 for j,m in enumerate(MODELS):
  ax=axes[i,j]
  for (B,R),col in zip(SIZES,colors):
   dd={r['tau']:r for r in sensitivity if r['model']==m and r['split']==sp and (r['B'],r['R'])==(B,R)}
   xx=[n/900 for n in CFG['ns']];ax.plot(xx,[100*dd[x]['relative_RMSE'] if x in dd else np.nan for x in xx],'o-',color=col,label=f'B{B} R{R}')
  ax.set_title(names[m]);ax.set_ylabel(sp.upper()+' relative RMSE (%)');ax.grid(alpha=.2)
  if i==1:ax.set_xlabel('tau')
axes[0,0].legend(fontsize=8);fig.suptitle('5,000 random subsets: deviation from the fixed B8 R8 estimate')
fig.tight_layout(rect=(0,0,1,.95))
for ext in ['png','pdf']:fig.savefig(FIG/f'resampling_sensitivity.{ext}',dpi=160)
print('DONE',flush=True)
