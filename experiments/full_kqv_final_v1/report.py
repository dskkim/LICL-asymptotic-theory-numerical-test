"""Matched complete-pool reporting; partial coverage is explicitly provisional."""
from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
TAB=ROOT/'results/tables/full_kqv_final_v1';FIG=ROOT/'results/figures/full_kqv_final_v1'
MODELS=['affine_full','theory_full','reduced_linear_attention']
EXTENDED='--include-tau03' in sys.argv
if EXTENDED:
 CFG=dict(CFG,ns=[270]+CFG['ns']);TAB=TAB.parent/'full_kqv_tau03_combined';FIG=FIG.parent/'full_kqv_tau03_combined'
def manifest(model,n,b,r):
 base=ROOT/'runs/full_kqv_tau03_v1' if EXTENDED and n==270 else RUN
 return base/model/key(n,b,r)/'accepted.json'
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(p)
def main():
 with lock(RUN/'report.lock'):
  TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True);rows=[];summary=[];coverage=[]
  for n in CFG['ns']:
   for model in MODELS:
    count=sum(manifest(model,n,b,r).exists() for b in range(8) for r in range(8))
    coverage.append(dict(n=n,tau=n/900,model=model,certified=count,target=64))
   R=0;pools=[]
   for candidate in [8,4]:
    ps=[b for b in range(8) if all(manifest(m,n,b,r).exists() for m in MODELS for r in range(candidate))]
    if ps:R=candidate;pools=ps;break
   if not pools:continue
   for b in pools:
    ev={sp:s.data(n,b,sp=sp)[0] for sp in ['icl','idg']}
    for model in MODELS:
     aa=[read(manifest(model,n,b,r)) for r in range(R)]
     pp=[]
     for a in aa:
      with np.load(a['predictions']) as z:
       assert str(z['train_hash'])==a['train_hash']
       for sp in ev:assert str(z[sp+'_hash'])==str(ev[sp]['hash'])==a['eval_hashes'][sp]
       pp.append({sp:z[sp].copy() for sp in ev})
     for sp in ev:
      f=np.stack([z[sp] for z in pp]);y=ev[sp]['y'];mu=f.mean(0)
      eq=float(np.mean((f-y)**2));e0=float(np.mean((mu-y)**2));e1=float(np.mean((f-mu)**2));err=abs(eq-e0-e1)
      assert np.isfinite(eq) and err<1e-8*max(1,eq)
      rows.append(dict(n=n,tau=n/900,pool=b,model=model,split=sp,R=R,EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*R/(R-1),E0_corrected=eq-e1*R/(R-1),train_mse=float(np.mean([a['train_mse'] for a in aa])),identity_error=err))
   for model in MODELS:
    for sp in ['idg','icl']:
     group=[r for r in rows if r['n']==n and r['model']==model and r['split']==sp];vals=np.array([r['E1_unbiased'] for r in group]);B=len(vals)
     low=high=float('nan')
     if B>=4:
      rng=np.random.default_rng(611886);boot=vals[rng.integers(0,B,size=(4000,B))].mean(1);low,high=np.quantile(boot,[.025,.975])
     summary.append(dict(n=n,tau=n/900,model=model,split=sp,B=B,R=R,E1=float(vals.mean()),CI_low=float(low),CI_high=float(high),EQ=float(np.mean([r['EQ'] for r in group])),train_mse=float(np.mean([r['train_mse'] for r in group])),complete=B==8 and R==8,coverage_warning='Matched complete pools only; missing failures are not assumed random'))
  write(TAB/'coverage.csv',coverage);write(TAB/'per_pool.csv',rows);write(TAB/'summary.csv',summary)
  contrasts=[]
  for model in MODELS:
   for sp in ['icl','idg']:
    for n1,n0 in [(450,630),(900,630),(1080,630),(1080,1260)]:
     a={r['pool']:r for r in rows if r['n']==n1 and r['model']==model and r['split']==sp};b={r['pool']:r for r in rows if r['n']==n0 and r['model']==model and r['split']==sp};ps=[p for p in a.keys()&b.keys() if a[p]['R']==b[p]['R']]
     if not ps:continue
     d=np.array([a[p]['E1_unbiased']-b[p]['E1_unbiased'] for p in sorted(ps)]);lo=hi=float('nan')
     if len(d)>=4:
      rng=np.random.default_rng(611887);lo,hi=np.quantile(d[rng.integers(0,len(d),(4000,len(d)))].mean(1),[.025,.975])
     contrasts.append(dict(model=model,split=sp,tau_high=n1/900,tau_reference=n0/900,B=len(d),difference=float(d.mean()),CI_low=float(lo),CI_high=float(hi),note='Prespecified paired-pool contrast; exploratory if coverage incomplete; not exact peak localization'))
  write(TAB/'contrasts.csv',contrasts)
  if summary:
   theory=list(csv.DictReader((ROOT/'results/tables/stationary_full_tau_extension/theory.csv').open()))
   colors=['#d97706','#2563eb','#238b45']
   for sp in ['idg','icl']:
    fig,ax=plt.subplots(figsize=(9,6))
    for model,col in zip(MODELS,colors):
     ss=[r for r in summary if r['model']==model and r['split']==sp]
     ax.plot([r['tau'] for r in ss],[r['E1'] for r in ss],'o-',color=col,label=model)
     for r in ss:
      if np.isfinite(r['CI_low']):ax.vlines(r['tau'],r['CI_low'],r['CI_high'],color=col,alpha=.55)
      if not r['complete']:ax.scatter(r['tau'],r['E1'],facecolors='white',edgecolors=col,s=25,zorder=4)
    tt=[r for r in theory if (.3 if EXTENDED else .4)<=float(r['tau'])<=1.4]
    ax.plot([float(r['tau']) for r in tt],[float(r[sp+'_E1']) for r in tt],'k--',label='asymptotic reduced linear attention')
    for x in [.5,1.]:ax.axvline(x,color='.6',ls=':')
    ax.set(xlabel='tau=n/d^2',ylabel=f'{sp.upper()} E1 (R corrected)',xlim=(.28 if EXTENDED else .38,1.42),title='Final matched full KQV study: target B=8, R=8');ax.legend(fontsize=9)
    fig.text(.5,.02,'Open markers: incomplete target. Complete within-pool ensembles only.\n95% pool bootstrap only for B>=4; factor L2 is not reduced linear attention.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.07,1,1))
    for ext in ['png','pdf']:fig.savefig(FIG/f'Figure_{sp}.{ext}',dpi=170)
    plt.close(fig)
  save(TAB/'audit.json',dict(updated=time.time(),max_identity_error=max([r['identity_error'] for r in rows],default=0),matched_pools_only=True,hashes_verified=True,full_target_complete=len(coverage)==len(CFG['ns'])*3 and all(r['certified']==64 for r in coverage)))
if __name__=='__main__':main()
