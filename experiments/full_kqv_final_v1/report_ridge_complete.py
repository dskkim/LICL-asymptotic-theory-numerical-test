"""Completed reduced linear attention reference, all B8/R8, independently of full-model coverage."""
from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
TAB=ROOT/'results/tables/full_kqv_final_v1';FIG=ROOT/'results/figures/full_kqv_final_v1'
def write(p,rs):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
 rows=[];maxres=0
 evals={b:{sp:s.data(450,b,sp=sp)[0] for sp in ['icl','idg']} for b in range(8)}
 for n in CFG['ns']:
  for b in range(8):
   ev=evals[b];pp=[];ms=[]
   for r in range(8):
    a=read(RUN/'reduced_linear_attention'/key(n,b,r)/'accepted.json')
    with np.load(a['predictions']) as z:
     assert str(z['train_hash'])==a['train_hash']
     for sp in ev:assert str(z[sp+'_hash'])==str(ev[sp]['hash'])==a['eval_hashes'][sp]
     res=float(z['normal_residual']);assert res<1e-8;maxres=max(maxres,res)
     pp.append({sp:z[sp].copy() for sp in ev});ms.append(float(z['train_mse']))
   for sp in ev:
    f=np.stack([p[sp] for p in pp]);y=ev[sp]['y'];eq=float(np.mean((f-y)**2));e0=float(np.mean((f.mean(0)-y)**2));e1=float(np.mean((f-f.mean(0))**2));assert abs(eq-e0-e1)<1e-8*max(1,eq)
    rows.append(dict(n=n,tau=n/900,pool=b,split=sp,R=8,EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*8/7,E0_corrected=eq-e1*8/7,train_mse=float(np.mean(ms)),identity_error=abs(eq-e0-e1)))
 summary=[]
 for sp in ['idg','icl']:
  for n in CFG['ns']:
   rs=[r for r in rows if r['n']==n and r['split']==sp];v=np.array([r['E1_unbiased'] for r in rs]);rng=np.random.default_rng(611886);lo,hi=np.quantile(v[rng.integers(0,8,(4000,8))].mean(1),[.025,.975])
   summary.append(dict(n=n,tau=n/900,split=sp,B=8,R=8,E1=float(v.mean()),CI_low=float(lo),CI_high=float(hi),EQ=float(np.mean([r['EQ'] for r in rs])),train_mse=float(np.mean([r['train_mse'] for r in rs]))))
 contrasts=[]
 for n1,n0 in [(450,630),(900,630),(900,1080),(450,360),(450,540)]:
  for sp in ['idg','icl']:
   v=np.array([next(r['E1_unbiased'] for r in rows if r['n']==n1 and r['split']==sp and r['pool']==b)-next(r['E1_unbiased'] for r in rows if r['n']==n0 and r['split']==sp and r['pool']==b) for b in range(8)])
   rng=np.random.default_rng(611887);lo,hi=np.quantile(v[rng.integers(0,8,(4000,8))].mean(1),[.025,.975]);contrasts.append(dict(tau1=n1/900,tau0=n0/900,split=sp,difference=float(v.mean()),CI_low=float(lo),CI_high=float(hi),note='Paired-pool pointwise bootstrap; no multiple-comparison correction'))
 write(TAB/'reduced_linear_attention_full_per_pool.csv',rows);write(TAB/'reduced_linear_attention_full_summary.csv',summary);write(TAB/'reduced_linear_attention_full_contrasts.csv',contrasts)
 theory=list(csv.DictReader((ROOT/'results/tables/stationary_full_tau_extension/theory.csv').open()))
 fig,axs=plt.subplots(1,2,figsize=(11,4.8))
 for ax,sp in zip(axs,['idg','icl']):
  rs=[r for r in summary if r['split']==sp];x=[r['tau'] for r in rs];y=[r['E1'] for r in rs]
  ax.plot(x,y,'o-',label='Finite-d reduced linear attention, B8/R8');ax.fill_between(x,[r['CI_low'] for r in rs],[r['CI_high'] for r in rs],alpha=.18,label='95% pool bootstrap')
  tt=[r for r in theory if .4<=float(r['tau'])<=1.4];ax.plot([float(r['tau']) for r in tt],[float(r[sp+'_E1']) for r in tt],'k--',label='Asymptotic theory')
  for p in [.5,1.]:ax.axvline(p,ls=':',color='.6')
  ax.set(xlabel='tau=n/d^2',ylabel=f'{sp.upper()} E1 (R corrected)',title=sp.upper());ax.legend(fontsize=8)
 fig.suptitle('Completed direct reduced linear attention: 704 datasets, lambda=3e-5')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'reduced_linear_attention_complete.{ext}',dpi=170)
 plt.close(fig)
 save(TAB/'reduced_linear_attention_full_audit.json',dict(models=704,B=8,R=8,max_normal_residual=maxres,max_identity_error=max(r['identity_error'] for r in rows),eval_hashes_verified=True,pools_not_mixed=True))
 print(json.dumps(dict(idg=[r for r in summary if r['split']=='idg'],contrasts_idg=[r for r in contrasts if r['split']=='idg']),indent=2))
if __name__=='__main__':main()
