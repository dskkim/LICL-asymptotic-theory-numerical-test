"""Retrained architecture controls: same factor L2 and joint-factor optimizer.
Unlike Phase B, penalty is lambda_NN/2 times all active factor leaves squared.
"""
from core import *
from model import predict as original_predict
C= (ELL+1)/np.sqrt(D);LNN=1e-6

def init_full(seed=301):
 cache=RUN/f'original_initialization_{seed}.npz'
 if cache.exists():
  z=load(cache);v=z['parameters'];assert str(z['parameter_hash'])==fingerprint([v]);Q,K,V,r,b=unpack_full(v);p={'LinearSelfAttentionBlock_0':{name:{'kernel':a[:31].astype(np.float32),'bias':a[31].astype(np.float32)} for name,a in zip(['query','key','value'],[Q,K,V])},'Dense_0':{'kernel':r[:,None].astype(np.float32),'bias':np.array([b],dtype=np.float32)}};return v,p
 p=original(D).init(jax.random.key(seed),jnp.zeros((1,2,31),dtype=jnp.float32))['params'];a=p['LinearSelfAttentionBlock_0'];parts=[np.concatenate([np.asarray(a[n]['kernel']),np.asarray(a[n]['bias'])[None]]).ravel() for n in ['query','key','value']]
 v=np.r_[*parts,np.asarray(p['Dense_0']['kernel']).ravel(),np.asarray(p['Dense_0']['bias'])].astype(float);save_npz(cache,parameters=v,parameter_hash=fingerprint([v]),seed=seed,model_d=D);return v,p

def unpack_full(v):return v[:960].reshape(32,30),v[960:1920].reshape(32,30),v[1920:2880].reshape(32,30),v[2880:2910],v[2910]
def mask_for(name):
 mask=np.ones(2911,dtype=bool)
 if name in ['no_bias','both']:
  for start in [0,960,1920]:mask[start+930:start+960]=False
  mask[-1]=False
 if name in ['value_x_zero','both']:mask[1920:2820]=False
 return mask

def pred(v,G,q,jac=False):
 Q,K,V,r,b=unpack_full(v);left=q@Q;right=np.einsum('nij,j->ni',G,V@r);out=C*np.sum((left@K.T)*right,axis=1)+b
 if not jac:return out
 adj=np.einsum('nij,nj->ni',G,left@K.T)
 J=np.concatenate([(C*q[:,:,None]*(right@K)[:,None,:]).reshape(len(q),-1),(C*right[:,:,None]*left[:,None,:]).reshape(len(q),-1),(C*adj[:,:,None]*r[None,None,:]).reshape(len(q),-1),C*adj@V,np.ones((len(q),1))],axis=1)
 return out,J

class FullTask:
 def __init__(self,n,b,r,variant):
  self.name=f'n{n}_pool{b}_data{r}';self.variant=variant;self.mask=mask_for(variant);self.n=n;self.b=b;self.r=r;base=ROOT/'runs/full_linear_fig5a_main_v1';z=load(base/self.name/'data.npz');self.G=z['G'].astype(float);self.q=z['q'].astype(float);self.y=z['y'].astype(float);self.hash=str(z['hash']);assert self.hash==fingerprint(tuple(z[k] for k in ['G','q','y']));self.ev={}
  for sp in ['icl','idg']:
   z=load(base/f'eval_pool{b}_{sp}.npz');assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']));self.ev[sp]=(z['G'].astype(float),z['q'].astype(float),z['y'].astype(float),str(z['hash']))
 def expand(self,x):v=np.zeros(2911);v[self.mask]=x;return v
 def loss(self,x):f=pred(self.expand(x),self.G,self.q);return float(np.mean((f-self.y)**2)+LNN/2*(x@x))
 def metrics(self,x,it,seconds,prev=None):
  v=self.expand(x);f,J=pred(v,self.G,self.q,True);res=f-self.y;g=2*J[:,self.mask].T@res/self.n+LNN*x;rec=dict(iteration=it,seconds=seconds,objective=float(np.mean(res**2)+LNN/2*(x@x)),train_mse=float(np.mean(res**2)),penalty=float(LNN/2*(x@x)),gradient_norm=float(np.linalg.norm(g)),gradient_relative_to_penalty=float(np.linalg.norm(g)/max(LNN*np.linalg.norm(x),1e-12)),gradient_inf=float(np.max(abs(g))),parameter_norm=float(np.linalg.norm(x)))
  pp={}
  for sp,(G,q,y,_) in self.ev.items():
   pp[sp]=pred(v,G,q);rec[sp+'_EQ']=float(np.mean((pp[sp]-y)**2));rec[sp+'_prediction_change_RMS']=float(np.sqrt(np.mean((pp[sp]-prev[sp])**2))) if prev is not None else 0.
  return rec,pp

def balance_factors(v,mask):
 Q,K,V,r,b=unpack_full(v);T=Q@K.T;w=V@r;U,sv,Vt=np.linalg.svd(T,full_matrices=False);N=float(sv[:30].sum());wn=float(np.linalg.norm(w));out=np.zeros_like(v);out[-1]=b
 if N>1e-300 and wn>1e-300:
  a=np.sqrt(wn/N);out[:960]=(U[:,:30]*np.sqrt(a*sv[:30])).ravel();out[960:1920]=(Vt[:30].T*np.sqrt(a*sv[:30])).ravel();nv=np.zeros((32,30));nv[:,0]=(w/a)/np.sqrt(wn/a);out[1920:2880]=nv.ravel();out[2880]=np.sqrt(wn/a)
 out[~mask]=0.;Q2,K2,V2,r2,_=unpack_full(out);old=np.einsum('ij,k->ijk',T,w);new=np.einsum('ij,k->ijk',Q2@K2.T,V2@r2);err=float(np.linalg.norm(new-old)/max(np.linalg.norm(old),1e-300));assert err<1e-10;assert out@out<=v@v+1e-10*max(v@v,1.)
 return out

def fit(t,maxiter=1000,balanced=False):
 jd=RUN/('C_balanced' if balanced else 'C')/t.variant/t.name;jd.mkdir(parents=True,exist_ok=True)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return
 v,_=init_full();x=v[t.mask];hist=[];mu=None;nu=2.;offset=0.;startit=0;stable=0
 if (jd/'latest.npz').exists():
  z=load(jd/'latest.npz');x=z['parameters'];mu=float(z['mu']);nu=float(z['nu']);hist=json.loads((jd/'history.json').read_text());offset=hist[-1]['seconds'];startit=hist[-1]['iteration'];stable=int(z.get('stable',0))
 rec,pp=t.metrics(x,startit,offset);start=time.monotonic();reason='iteration_safeguard'
 if not hist:hist=[rec]
 for it in range(startit+1,maxiter+1):
  f,J=pred(t.expand(x),t.G,t.q,True);J=J[:,t.mask];res=f-t.y;gram=J@J.T;old=float(res@res/t.n+LNN/2*(x@x));accepted=False
  if mu is None:mu=1e-3*float(np.max(np.diag(gram)))/t.n
  for trial in range(30):
   a=LNN/2+mu;shrink=LNN/2/a;delta=-shrink*x-J.T@cho_solve(cho_factor(gram+t.n*a*np.eye(t.n)),res-shrink*(J@x));candidate=x+delta;raw_candidate=candidate.copy()
   if balanced:candidate=balance_factors(t.expand(candidate),t.mask)[t.mask]
   new=t.loss(candidate);predicted=old-float(np.mean((res+J@delta)**2)+LNN/2*(raw_candidate@raw_candidate));actual=old-new;rho=actual/predicted if predicted>0 else -1
   if actual>0 and rho>1e-4 and np.all(np.isfinite(candidate)):
    x=candidate;mu=max(mu*max(1/3,1-(2*rho-1)**3),1e-25);nu=2.;accepted=True;break
   mu*=nu;nu=min(nu*2,1e8)
  if it%10==0 or not accepted:
   rec,newpp=t.metrics(x,it,offset+time.monotonic()-start,pp);change=max(rec[sp+'_prediction_change_RMS'] for sp in ['icl','idg']);relobj=abs(rec['objective']-hist[-1]['objective'])/max(rec['objective'],1e-12);stable=stable+1 if change<1e-5 and relobj<1e-7 and rec['gradient_inf']<1e-6 and rec['gradient_relative_to_penalty']<1e-3 else 0;rec.update(damping=mu,prediction_stable_windows=stable,objective_change_relative=relobj);hist.append(rec);pp=newpp
   # Requires 10 consecutive 10-update windows, not small training MSE alone.
   if stable>=10:reason='stationary_prediction_stable';
   save_npz(jd/'latest.npz',parameters=x,full_parameters=t.expand(x),mu=mu,nu=nu,stable=stable);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(reason=reason if stable>=10 else 'running',converged=stable>=10,variant=t.variant,train_hash=t.hash,lambda_nn=LNN,**rec));save_npz(jd/f'pred_{it}.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print(t.variant,t.name,it,rec['objective'],rec['gradient_inf'],change,flush=True)
   if stable>=10:break
  if not accepted:reason='no_acceptable_step';break
 rec,pp=t.metrics(x,it,offset+time.monotonic()-start,pp);hist.append(rec);save_json(jd/'history.json',hist);save_json(jd/'status.json',dict(reason=reason,converged=reason=='stationary_prediction_stable',variant=t.variant,train_hash=t.hash,lambda_nn=LNN,**rec));save_npz(jd/'predictions.npz',**pp,train_hash=t.hash,icl_hash=t.ev['icl'][3],idg_hash=t.ev['idg'][3]);print('FINISH',t.variant,reason,flush=True)

def validate():
 v,p=init_full();t=FullTask(630,0,0,'full');G,q=t.G[:3],t.q[:3];f,J=pred(v,G,q,True);expected=np.asarray(original_predict(p,jnp.array(G),jnp.array(q),ELL+1));np.testing.assert_allclose(f,expected,rtol=1e-10,atol=1e-10)
 def jf(v):
  Q=v[:960].reshape(32,30);K=v[960:1920].reshape(32,30);V=v[1920:2880].reshape(32,30);r=v[2880:2910];return C*jnp.sum((jnp.array(q)@Q@K.T)*jnp.einsum('nij,j->ni',jnp.array(G),V@r),axis=1)+v[-1]
 jj=np.asarray(jax.jacrev(jf)(jnp.array(v)));np.testing.assert_allclose(J,jj,rtol=1e-10,atol=1e-9)
 # Both constraints reproduce the established H representation exactly.
 m=mask_for('both');vv=v*m;Q,K,V,r,b=unpack_full(vv);gg=ELL/np.sqrt(D)*(V[D]@r)*(Q[:D]@K[:D+1].T)/np.r_[np.full(D,D),1];hh=H(dict(G=G,q=q));np.testing.assert_allclose(pred(vv,G,q),hh@gg.ravel(),rtol=1e-10,atol=1e-10)
 save_json(RUN/'C_validation.json',dict(original_forward_max=float(np.max(abs(f-expected))),jacobian_max=float(np.max(abs(J-jj))),both_H_max=float(np.max(abs(pred(vv,G,q)-hh@gg.ravel()))),factor_penalty=LNN/2,normalization='mean MSE',value_constraint='V_x=0 is sufficient but stronger than V_x readout=0'))
if __name__=='__main__':
 validate()
 for variant in ['full','no_bias','value_x_zero','both']:fit(FullTask(630,0,0,variant))