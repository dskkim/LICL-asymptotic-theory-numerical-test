"""Summarize common-context, within-pool ensembles; never train or select settings."""
import os,sys,json,csv,io,argparse
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from main_support import atomic,save_json,fingerprint,uncertainty
from licl.analysis.theory.asymptotic import theory

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True,choices=['no_decay','l2_1e6']);args=ap.parse_args();c=json.loads((EXP/f'configs/weak_{args.arm}.json').read_text());run=ROOT/'runs'/c['run_id']
 out=ROOT/'results/tables'/c['run_id'];fig=ROOT/'results/figures'/c['run_id'];out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
 rows=[];targets={}
 for group,ns,B,R in [('base',c['main_n'],2,4),('expanded',c['expanded_n'],4,8)]:
  for cp in c['checkpoint_steps']:
   for n in ns:
    for b in range(B):
     files=[run/f'n{n}_pool{b}_data{r}/pred_{cp}.npz' for r in range(R)]
     if not all(f.exists() for f in files):continue
     zs=[]
     for r,f in enumerate(files):
      with np.load(f) as z:zs.append({k:z[k] for k in z.files})
      assert int(zs[-1]['step'])==cp and int(zs[-1]['pool'])==b and int(zs[-1]['dataset'])==r
     for split in ['icl','idg']:
      key=(b,split)
      if key not in targets:
       with np.load(run/f'eval_pool{b}_{split}.npz') as ev:
        arrays=tuple(ev[k] for k in ['G','q','y']);assert str(ev['hash'])==fingerprint(arrays);targets[key]=(arrays[2],str(ev['hash']))
      y,h=targets[key];assert all(str(z[split+'_hash'])==h for z in zs),'Mixed evaluation contexts'
      v=uncertainty(np.stack([z[split] for z in zs]),y)
      rows.append(dict(group=group,n=n,tau=n/900,pool=b,expected_B=B,R=R,M=len(y),step=cp,split=split,train_mse=float(np.mean([z['train_mse'] for z in zs])),gradient_norm=float(np.mean([z['gradient_norm'] for z in zs])),**{k:x for k,x in v.items() if k!='R'}))
 if rows:
  buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0]);w.writeheader();w.writerows(rows);atomic(out/'per_pool.csv',buf.getvalue().encode())
 agg=[]
 for group in ['base','expanded']:
  B=2 if group=='base' else 4
  for cp in c['checkpoint_steps']:
   for n in c['main_n'] if group=='base' else c['expanded_n']:
    for split in ['icl','idg']:
     rr=[r for r in rows if r['group']==group and r['step']==cp and r['n']==n and r['split']==split]
     if len(rr)!=B:continue
     a=dict(group=group,n=n,tau=n/900,B=B,R=rr[0]['R'],step=cp,split=split)
     for k in ['EQ','E0','E1','E1_unbiased','E0_corrected','train_mse','gradient_norm']:a[k]=float(np.mean([r[k] for r in rr]))
     a['E1_pool_se']=float(np.std([r['E1'] for r in rr],ddof=1)/np.sqrt(B));a['E1_unbiased_dataset_jackknife_se']=float(np.sqrt(sum(r['E1_unbiased_dataset_jackknife_se']**2 for r in rr))/B)
     assert abs(a['EQ']-a['E0']-a['E1'])<1e-9
     agg.append(a)
 if agg:
  buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=agg[0]);w.writeheader();w.writerows(agg);atomic(out/'ensemble.csv',buf.getvalue().encode())
 for group in ['base','expanded']:
  for cp in c['checkpoint_steps']:
   rr=[r for r in agg if r['group']==group and r['step']==cp]
   if not rr:continue
   f,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
   for i,split in enumerate(['idg','icl']):
    vals=sorted([r for r in rr if r['split']==split],key=lambda r:r['tau']);ts=[r['tau'] for r in vals]
    axs[0,i].errorbar(ts,[r['E1'] for r in vals],yerr=[r['E1_pool_se'] for r in vals],fmt='o-',label='Full model finite E1 (pool SE)')
    axs[0,i].plot(ts,[r['E1_unbiased'] for r in vals],'s--',label='Full model R/(R-1) correction')
    for b in range(vals[0]['B']):
     pr=sorted([r for r in rows if r['group']==group and r['step']==cp and r['split']==split and r['pool']==b and r['tau'] in ts],key=lambda r:r['tau'])
     axs[0,i].plot([r['tau'] for r in pr],[r['E1'] for r in pr],alpha=.25,lw=.8)
    grid=np.linspace(.2,1.1,300);axs[0,i].plot(grid,[theory(t,c['lambda_theory'],c['gamma'],.5,c['sigma'])[split+'_E1'] for t in grid],color='black',ls=':',label='Asymptotic lambda=3e-5')
    axs[0,i].set_title(split.upper()+' dataset fluctuation')
    axs[1,1].plot(ts,[r['EQ'] for r in vals],'o-',label=split.upper()+' held-out EQ')
   vals=sorted([r for r in rr if r['split']=='idg'],key=lambda r:r['tau'])
   axs[1,0].plot([r['tau'] for r in vals],[r['train_mse'] for r in vals],'o-',label='Training MSE');axs[1,0].set_yscale('log');axs[1,0].set_title('Training MSE');axs[1,1].set_title('Held-out MSE')
   for ax in axs.flat:
    for t in [.5,1]:ax.axvline(t,color='grey',ls=':',lw=.7)
    ax.set_xlabel('tau = n/d^2');ax.grid(alpha=.2);ax.legend(fontsize=7)
   f.suptitle(f'Full Fig.5A | {group} | {cp:,} updates | B={vals[0]["B"]}, R={vals[0]["R"]}\nAdamW lr1e-4, decay={c["decay"]}, explicit L2={c["lambda_nn"]}; theory ridge separate')
   for ext in ['png','pdf']:f.savefig(fig/f'{group}_{cp}.{ext}',dpi=150)
   plt.close(f)
 save_json(out/'validation.json',dict(per_pool_rows=len(rows),aggregate_rows=len(agg),max_identity_residual=max([abs(r['EQ']-r['E0']-r['E1']) for r in rows],default=0),note='Pool SE is descriptive, not a well-powered confidence interval with B2/B4. Dataset jackknife SE applies to unbiased E1. Unequal R curves are separate.'))
 print('SUMMARY',len(rows),len(agg),flush=True)
if __name__=='__main__':main()
