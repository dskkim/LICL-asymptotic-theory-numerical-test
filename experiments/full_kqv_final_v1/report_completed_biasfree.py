from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
out=ROOT/'results/tables/full_kqv_final_v1';rows=[];maxerr=0
for n in CFG['ns']:
 vals={m:{sp:[] for sp in ['icl','idg']} for m in ['theory_full','reduced_linear_attention']}
 for b in range(8):
  ev={sp:s.data(n,b,sp=sp)[0] for sp in ['icl','idg']}
  for m in vals:
   aa=[read(RUN/m/key(n,b,r)/'accepted.json') for r in range(8)]
   pp={sp:[] for sp in ev}
   for a in aa:
    if m=='theory_full':
     assert a['certified'] and a['gradient_relative']<1e-3 and len(a['checks'])==2
     assert all(c['gradient_relative']<1e-3 and c['objective_relative_difference']<1e-7 and max(c['icl_RMS'],c['idg_RMS'])<1e-3 for c in a['checks'])
    with np.load(a['predictions']) as z:
     assert str(z['train_hash'])==a['train_hash']
     for sp in ev:
      assert str(z[sp+'_hash'])==str(ev[sp]['hash'])==a['eval_hashes'][sp]
      pp[sp].append(z[sp].copy())
   for sp in ev:
    f=np.stack(pp[sp]);y=ev[sp]['y'];mu=f.mean(0);eq=float(np.mean((f-y)**2));e0=float(np.mean((mu-y)**2));e1=float(np.mean((f-mu)**2));err=abs(eq-e0-e1)
    assert np.isfinite(eq) and err<1e-8*max(1,eq);maxerr=max(maxerr,err)
    vals[m][sp].append(e1*8/7)
 for m in vals:
  for sp in ev:
   v=np.array(vals[m][sp]);rng=np.random.default_rng(611886);lo,hi=np.quantile(v[rng.integers(0,8,(4000,8))].mean(1),[.025,.975])
   rows.append(dict(tau=n/900,model=m,split=sp,B=8,R=8,E1=float(v.mean()),CI_low=float(lo),CI_high=float(hi),pool_E1=v.tolist()))
save(out/'completed_biasfree_ridge.json',dict(rows=rows,max_identity_error=maxerr,certificates_verified=704,hashes_verified=True,updated=time.time()))
theory=list(csv.DictReader((ROOT/'results/tables/stationary_full_tau_extension/theory.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,sp in zip(axes,['idg','icl']):
 for m,col in [('theory_full','#2563eb'),('reduced_linear_attention','#238b45')]:
  a=[r for r in rows if r['model']==m and r['split']==sp];x=[r['tau'] for r in a];y=np.array([r['E1'] for r in a]);ax.errorbar(x,y,yerr=[y-np.array([r['CI_low'] for r in a]),np.array([r['CI_high'] for r in a])-y],fmt='o-',color=col,label=m)
 tt=[r for r in theory if .4<=float(r['tau'])<=1.4];ax.plot([float(r['tau']) for r in tt],[float(r[sp+'_E1']) for r in tt],'k--',label='asymptotic ridge')
 for x in [.5,1]:ax.axvline(x,color='.7',ls=':')
 ax.set(xlabel='tau',ylabel=sp.upper()+' E1 (R corrected)',title=sp.upper()+'; all 11 tau, B=8, R=8');ax.legend(fontsize=8)
fig.text(.5,.01,'95% pool bootstrap; factor L2 and reduced linear attention are different objectives. Affine model remains incomplete.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,1))
for ext in ['png','pdf']:fig.savefig(ROOT/f'results/figures/full_kqv_final_v1/completed_biasfree_ridge.{ext}',dpi=160)
print('max identity error',maxerr)
print(json.dumps([r for r in rows if r['split']=='idg']))
