"""Frozen-checkpoint exact feature decomposition; no retraining or causal claim."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import json,time
import numpy as np
from flax.serialization import msgpack_restore
from diagnose_reduced import ROOT,BASE,L2,D,ELL,LAM,H,load,writecsv,save_json,uncertainty,plt
OUT=ROOT/'results/tables/full_linear_checkpoint_ablation';FIG=ROOT/'results/figures/full_linear_checkpoint_ablation'
N=ELL+1;S=np.sqrt(D)
COMP=['reduced_H','extra_xx_demo','self_token','bias_demo_readout']
def components(p,z):
 att=p['LinearSelfAttentionBlock_0']
 def aug(name):return np.vstack([att[name]['kernel'],att[name]['bias']]).astype(float)
 Q,K,V=[aug(s) for s in ['query','key','value']];T=Q@K.T;v=V@np.asarray(p['Dense_0']['kernel'],float).ravel();bias=float(np.asarray(p['Dense_0']['bias']).ravel()[0]);q=z['q'].astype(float);G=z['G'].astype(float)
 full=N/S*np.einsum('bi,bi->b',q@T,np.einsum('bij,j->bi',G,v))+bias
 rla_weights=np.column_stack(((T[:D,:D]*v[D]+np.outer(T[:D,D],v[:D]))/D,T[:D,D]*v[D]))*(ELL/S)
 reduced=H(z)@rla_weights.ravel()
 selfpart=np.sum((q@T)*q,axis=1)*(q@v)/S
 gd=G-np.einsum('bi,bj->bij',q,q)/N
 xx=N/S*np.einsum('bi,bi->b',q[:,:D]@T[:D,:D],np.einsum('bij,j->bi',gd[:,:D,:D],v[:D]))
 # Independently zero all original biases and remove query self contribution.
 no_bias_demo=N/S*np.einsum('bi,bi->b',q[:,:D+1]@T[:D+1,:D+1],np.einsum('bij,j->bi',gd[:,:D+1,:D+1],v[:D+1]))
 np.testing.assert_allclose(no_bias_demo,reduced+xx,rtol=1e-9,atol=1e-9)
 biaspart=full-selfpart-no_bias_demo
 parts=np.array([reduced,xx,selfpart,biaspart]);np.testing.assert_allclose(parts.sum(0),full,rtol=1e-10,atol=1e-10)
 self_no_bias=np.sum((q[:,:D]@T[:D,:D])*q[:,:D],axis=1)*(q[:,:D]@v[:D])/S
 return full,parts,rla_weights,self_no_bias

def main():
 for p in [OUT,FIG]:p.mkdir(parents=True,exist_ok=True)
 poolrows=[];covrows=[];modelrows=[];worst=0.;start=time.time()
 for method,run in [('baseline',BASE),('l2_1e6',L2)]:
  for n in [450,630,900]:
   for b in range(2):
    contexts={sp:load(run/f'eval_pool{b}_{sp}.npz') for sp in ['icl','idg']};allparts={sp:[] for sp in contexts};self_zero={sp:[] for sp in contexts}
    for r in range(4):
     jd=run/f'n{n}_pool{b}_data{r}';state=msgpack_restore((jd/'latest.msgpack').read_bytes());assert int(state['step'])==1100000;p=state['params'];saved=load(jd/'pred_1100000.npz');train=load(jd/'data.npz')
     ft,pt,rla_weights,_=components(p,train);ridge=load(ROOT/f'runs/full_linear_reduced_diagnostic/n{n}_pool{b}_data{r}.npz')['Gamma'];y=train['y'].astype(float);hh=H(train)
     gm=rla_weights.ravel();pr=ridge.ravel();de=gm-pr;gap=np.mean((hh@de)**2)+LAM/D*(de@de)
     modelrows.append(dict(method=method,tau=n/900,pool=b,dataset=r,train_full=float(np.mean((ft-y)**2)),train_reduced_component=float(np.mean((pt[0]-y)**2)),extracted_gamma_relative_distance=float(np.linalg.norm(de)/np.linalg.norm(pr)),extracted_gamma_ridge_objective_gap=float(gap)))
     for sp,z in contexts.items():
      assert str(z['hash'])==str(saved[sp+'_hash']);full,parts,_,self0=components(p,z);difference=float(np.max(abs(full-saved[sp])));worst=max(worst,difference);np.testing.assert_allclose(full,saved[sp],rtol=2e-4,atol=5e-4);allparts[sp].append(parts);self_zero[sp].append(self0)
    for sp,ps in allparts.items():
     ps=np.array(ps);y=contexts[sp]['y'].astype(float);full=ps.sum(axis=1)
     variants=dict(full=full,reduced_H_only=ps[:,0],without_extra_xx=full-ps[:,1],without_self=full-ps[:,2],without_bias_demo_readout=full-ps[:,3],without_all_bias=ps[:,0]+ps[:,1]+np.array(self_zero[sp]))
     for name,f in variants.items():
      stats=uncertainty(f,y);poolrows.append(dict(method=method,tau=n/900,pool=b,split=sp,variant=name,**stats))
     centered=ps-ps.mean(axis=0,keepdims=True);cov=np.einsum('rcm,rdm->cd',centered,centered)/(4*len(y));assert abs(cov.sum()-uncertainty(full,y)['E1'])<1e-8
     for i in range(4):
      for j in range(i,4):covrows.append(dict(method=method,tau=n/900,pool=b,split=sp,component1=COMP[i],component2=COMP[j],contribution=float(cov[i,j]*(1 if i==j else 2))))
 agg=[]
 for method in ['baseline','l2_1e6']:
  for tau in [.5,.7,1.]:
   for sp in ['icl','idg']:
    for variant in variants:
     rr=[r for r in poolrows if r['method']==method and r['tau']==tau and r['split']==sp and r['variant']==variant];assert len(rr)==2
     agg.append(dict(method=method,tau=tau,split=sp,variant=variant,**{k:float(np.mean([r[k] for r in rr])) for k in ['EQ','E0','E1','E1_unbiased']}))
 writecsv(OUT/'ensemble.csv',agg);writecsv(OUT/'per_pool.csv',poolrows);writecsv(OUT/'covariance_decomposition.csv',covrows);writecsv(OUT/'model_diagnostics.csv',modelrows)
 save_json(OUT/'validation.json',dict(models=48,max_float64_reconstructed_vs_saved_float32_prediction_difference=worst,component_identity='exact; all48 models at1.1M and all common evaluation contexts',covariance_identity='sum of component variances and twice cross covariances equals E1',elapsed_seconds=time.time()-start,note='Frozen-weights ablation only: no retraining. Bias bucket excludes self-token bias contributions, which are included in self_token. Components are correlated; their E1 values must not be added without covariance.'))
 f,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,sp in zip(axs,['idg','icl']):
  for variant in variants:
   rr=[r for r in agg if r['method']=='l2_1e6' and r['split']==sp and r['variant']==variant];ax.plot([r['tau'] for r in rr],[r['E1_unbiased'] for r in rr],'o-',label=variant)
  ax.set(xlabel='tau',ylabel=sp.upper()+' corrected E1',title='L2 checkpoint: frozen-weight diagnostic');ax.grid(alpha=.2);ax.legend(fontsize=7)
 for ext in ['png','pdf']:f.savefig(FIG/('frozen_ablation.'+ext),dpi=150)
 plt.close(f);print('ABLATION_DONE',len(modelrows),worst,flush=True)
if __name__=='__main__':main()
