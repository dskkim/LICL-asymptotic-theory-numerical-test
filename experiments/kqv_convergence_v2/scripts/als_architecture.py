"""Exact conditional ridge updates of actual Q,K,V,readout blocks; never the RLA matrix."""
from architecture import *
from scipy.linalg import svd

def linear_block(F,y,reg):
 u,s,vt=svd(F,full_matrices=False,lapack_driver='gesdd');return vt.T@((s/(s*s+reg))*(u.T@y))

def fit_als(variant='full',maxcycles=5,balanced=False):
 t=FullTask(630,0,0,variant);jd=RUN/('C_als_balanced' if balanced else 'C_als')/variant/t.name;jd.mkdir(parents=True,exist_ok=True);v,_=init_full();v*=t.mask;hist=[];offset=0.;first=0;stable=0
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged',False):
  return
 if (jd/'latest.npz').exists():
  z=load(jd/'latest.npz');v=z['full_parameters'];first=int(z['iteration']);offset=float(z['seconds']);stable=int(z['stable']);hist=json.loads((jd/'history.json').read_text())
 if first>=maxcycles:return
 rec,pp=t.metrics(v[t.mask],first,offset)
 if not hist:hist=[rec]
 start=time.monotonic();reason='benchmark_completed_not_converged';reg=t.n*LNN/2
 for cycle in range(first+1,maxcycles+1):
  block_objectives=[];old=t.loss(v[t.mask])
  for begin,end in [(0,960),(960,1920)]:
   _,J=pred(v,t.G,t.q,True);indices=np.arange(begin,end)[t.mask[begin:end]];F=J[:,indices];v[indices]=linear_block(F,t.y-v[-1],reg);new=t.loss(v[t.mask]);assert new<=old+1e-11*max(old,1e-8),(cycle,begin,old,new);old=new;block_objectives.append(new)
  Q,K,V,r,b=unpack_full(v);A=C*np.einsum('nij,nj->ni',t.G,t.q@Q@K.T);active_rows=np.any(t.mask[1920:2880].reshape(32,30),axis=1);r2=float(r@r)
  VV=np.zeros((32,30))
  if r2>1e-300:VV[active_rows]=linear_block(A[:,active_rows],t.y-b,reg/r2)[:,None]*r[None,:]/r2
  v[1920:2880]=VV.ravel();new=t.loss(v[t.mask]);assert new<=old+1e-11*max(old,1e-8);old=new;block_objectives.append(new)
  _,J=pred(v,t.G,t.q,True);indices=np.arange(2880,2911)[t.mask[2880:2911]];v[indices]=linear_block(J[:,indices],t.y,reg);new=t.loss(v[t.mask]);assert new<=old+1e-11*max(old,1e-8);block_objectives.append(new)
  if balanced:
   old=t.loss(v[t.mask]);v=balance_factors(v,t.mask);assert t.loss(v[t.mask])<=old+1e-11*max(old,1e-8)
  rec,newpp=t.metrics(v[t.mask],cycle,offset+time.monotonic()-start,pp);change=max(rec[sp+'_prediction_change_RMS'] for sp in ['icl','idg']);rel=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12);stable=stable+1 if change<1e-5 and rel<1e-7 and rec['gradient_relative_to_penalty']<1e-3 else 0;rec.update(objective_change_relative=rel,prediction_stable_windows=stable,block_objectives=block_objectives,optimizer_stage='alternating_Q_K_V_readout_balanced' if balanced else 'alternating_Q_K_V_readout');hist.append(rec);pp=newpp
  save_npz(jd/'latest.npz',full_parameters=v,parameters=v[t.mask],iteration=cycle,seconds=rec['seconds'],stable=stable);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(reason='running',converged=False,variant=variant,train_hash=t.hash,lambda_nn=LNN,**rec));save_npz(jd/f'pred_{cycle}.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('ALS',cycle,rec['objective'],rec['gradient_relative_to_penalty'],change,flush=True)
  if stable>=10:reason='stationary_prediction_stable';break
 save_json(jd/'status.json',dict(reason=reason,converged=reason=='stationary_prediction_stable',variant=variant,train_hash=t.hash,lambda_nn=LNN,**rec));save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3])
if __name__=='__main__':fit_als()