"""From-scratch constrained original factors, exact effective-reduced linear attention.
Q is dxd (unused query-label row fixed zero), K (d+1)xd, V_y and readout r d.
All affine biases and V_x rows fixed zero. No fitted RLA matrix is an optimizer variable.
"""
from common import *
jax.config.update('jax_enable_x64',True)
from scipy.optimize import minimize
sys.path.insert(0,str(ROOT/'experiments/full_linear_fig5a/scripts'))
from diagnose_reduced import H,load,writecsv
from model import decomposition
D=30;ELL=3270;LAM=3e-5
CONTINUE=os.environ.get('B_CONTINUE')=='1'
BASE=ROOT/'runs/full_linear_fig5a_main_v1';RIDGE=ROOT/'runs/full_linear_reduced_diagnostic'

def unpack(v,d):
 s=d*d;return v[:s].reshape(d,d),v[s:s+(d+1)*d].reshape(d+1,d),v[-2*d:-d],v[-d:]

def rla_weights(v,d,ell):
 Q,K,V,r=unpack(v,d);T=Q@K.T
 return (ell/jnp.sqrt(d))*(V@r)*T/jnp.array([d]*d+[1])[None,:]

def expand(v,d):
 Q,K,V,r=unpack(v,d)
 return {'LinearSelfAttentionBlock_0':{'query':{'kernel':jnp.concatenate([Q,jnp.zeros((1,d))]),'bias':jnp.zeros(d)},'key':{'kernel':K,'bias':jnp.zeros(d)},'value':{'kernel':jnp.concatenate([jnp.zeros((d,d)),V[None,:]]),'bias':jnp.zeros(d)}},'Dense_0':{'kernel':r[:,None],'bias':jnp.zeros(1)}}

def initial(d):
 p=original(d).init(jax.random.key(301),jnp.zeros((1,2,d+1),dtype=jnp.float32))['params'];a=p['LinearSelfAttentionBlock_0']
 return np.concatenate([np.asarray(a['query']['kernel'][:d]).ravel(),np.asarray(a['key']['kernel']).ravel(),np.asarray(a['value']['kernel'][-1]),np.asarray(p['Dense_0']['kernel']).ravel()]).astype(float)

def numpy_valuegrad(v,M,b,c):
 Q,K,V,r=unpack(v,D);scale=np.array([D]*D+[1]);cc=ELL/np.sqrt(D);ss=V@r;U=(Q@K.T)/scale[None,:];p=(cc*ss*U).ravel();mp=M@p;gg=(2*(mp-b)).reshape(D,D+1);gt=cc*ss*gg/scale[None,:];gs=cc*np.sum(gg*U)
 return float(p@mp-2*b@p+c),np.r_[(gt@K).ravel(),(gt.T@Q).ravel(),gs*r,gs*V]

def validate():
 d=4;ell=7;rng=np.random.default_rng(47);z=rng.normal(size=(5,ell+1,d+1));z[:,-1,-1]=0
 # exact float64 augmented moments, independent raw-token H.
 aug=np.concatenate([z,np.ones((*z.shape[:-1],1))],axis=-1);G=aug.transpose(0,2,1)@aug/(ell+1);q=aug[:,-1]
 vv=np.column_stack([d*np.mean(z[:,:-1,:d]*z[:,:-1,d,None],axis=1),np.mean(z[:,:-1,d]**2,axis=1)]);h=(z[:,-1,:d,None]*vv[:,None,:]).reshape(5,-1);v=jnp.array(initial(d));mod=original(d)
 f=lambda v:mod.apply({'params':expand(v,d)},jnp.array(z)).ravel()
 g=lambda v:jnp.array(h)@rla_weights(v,d,ell).ravel()
 np.testing.assert_allclose(f(v),g(v),rtol=1e-11,atol=1e-11)
 gf=jax.jacrev(f)(v);gg=jax.jacrev(g)(v);np.testing.assert_allclose(gf,gg,rtol=1e-10,atol=1e-11)
 assert np.max(np.abs(np.asarray(expand(v,d)['LinearSelfAttentionBlock_0']['value']['kernel'][:d])))==0
 # Analytic image is all d x (d+1) matrix W: Q=I, V.r=1, K.T=W diag(d,..,1)*sqrt(d)/ell.
 target=rng.normal(size=(d,d+1));reconstruct=np.r_[np.eye(d).ravel(),(target*np.array([d]*d+[1])[None,:]*np.sqrt(d)/ell).T.ravel(),np.eye(d)[0],np.eye(d)[0]]
 np.testing.assert_allclose(rla_weights(jnp.array(reconstruct),d,ell),target,rtol=1e-13,atol=1e-13)
 return dict(forward_max_error=float(np.max(abs(f(v)-g(v)))),jacobian_max_error=float(np.max(abs(gf-gg))),surjectivity='constructive test passed; construction is NOT used for training initialization',free_parameters=2*D*D+3*D)

class Limit(Exception):pass

def main():
 assert (RUN/'A_status.json').exists(),'Experiment A must finish first'
 state=json.loads((RUN/'A_status.json').read_text());assert state['state'] in ['complete','time_limit']
 deadline=json.loads((RUN/'budget.json').read_text())['hard_deadline_epoch']-120
 if time.time()>deadline-120:save_json(RUN/'B_status.json',dict(state='insufficient_budget'));return
 if CONTINUE:
  assert len(list(RUN.glob('B_n*/result.json')))==24
  if time.time()+24*65+120>deadline:
   save_json(RUN/'B_continuation.json',dict(state='insufficient_budget'));return
  atomic(RUN/'B_config_60s.json',(RUN/'B_config.json').read_bytes())
  save_json(RUN/'B_continuation.json',dict(state='running',reason='Uniform extra60s from saved factors for all24 models: training objective gaps and prediction drift remain. No test-error-based choice.',optimizer_state='L-BFGS curvature restarts; parameters preserved'))
 tests=json.loads((RUN/'B_validation.json').read_text()) if CONTINUE else validate();save_json(RUN/'B_validation.json',tests)
 save_json(RUN/'B_config.json',dict(d=D,ell=ELL,k=15,sigma=.3,lambda_theory=LAM,objective='MSE+lambda/d*||W(Q,K,V_y,r)||^2',optimizer='full-batch float64 L-BFGS-B',max_seconds_per_model=(120 if CONTINUE else 60),max_iterations_per_phase=(50000 if CONTINUE else 10000),init='original Flax seed301 restricted from scratch',initialization_effect='fixed across dataset ensemble',datasets=24,common_evaluation='exact baseline caches; hashes checked',constraints='zero all biases, V_x=0, unused Q_y=0; Q,K,V_y,readout remain trained',note='Changes architecture, objective AND optimizer from original AdamW; tests representability and attainability, not isolated optimizer effect'))
 rows=[];hist=[];gradient_checks=[];beg=time.monotonic();ev={}
 for b in range(2):
  for sp in ['icl','idg']:
   zz=load(BASE/f'eval_pool{b}_{sp}.npz');assert fingerprint(tuple(zz[k] for k in ['G','q','y']))==str(zz['hash']);ev[b,sp]=(H(zz),zz['y'].astype(float),str(zz['hash']))
 @jax.jit
 def valuegrad(v,M,b,c):
  def f(v):
   p=rla_weights(v,D,ELL).ravel();return p@M@p-2*b@p+c
  return jax.value_and_grad(f)(v)
 for n in [450,630,900]:
  for b in range(2):
   for r in range(4):
    name=f'n{n}_pool{b}_data{r}';jd=RUN/('B_'+name);jd.mkdir(exist_ok=True)
    if (jd/'result.json').exists() and (not CONTINUE or (jd/'continued.json').exists()):rows.append(json.loads((jd/'result.json').read_text()));continue
    prior=None;old_history=[]
    if CONTINUE:
     prior=json.loads((jd/'result.json').read_text());old_history=json.loads((jd/'history.json').read_text())
     for fn in ['result.json','result.npz','history.json']:
      atomic(jd/(fn.replace('.', '_60s.',1)),(jd/fn).read_bytes())
    if time.time()>deadline-65:save_json(RUN/'B_status.json',dict(state='time_limit',models=len(rows)));return
    z=load(BASE/name/'data.npz');assert fingerprint(tuple(z[k] for k in ['G','q','y']))==str(z['hash']);h=H(z);y=z['y'].astype(float);M=h.T@h/n+LAM/D*np.eye(930);bn=h.T@y/n;c=y@y/n;reference=load(RIDGE/(name+'.npz'));assert str(reference['train_hash'])==str(z['hash']);pr=reference['Gamma'].ravel();star=float(np.mean((h@pr-y)**2)+LAM/D*(pr@pr));mj,bj=jnp.array(M),jnp.array(bn)
    v=(load(jd/'result_60s.npz')['parameters'] if CONTINUE else initial(D));initial_rla_weights=np.asarray(rla_weights(jnp.array(v),D,ELL)).ravel();start=time.monotonic();last=[v.copy(),0];previous=[initial_rla_weights];history=[]
    if CONTINUE:
     av,ag=numpy_valuegrad(v,M,bn,c);jv,jg=valuegrad(jnp.array(v),mj,bj,c);rel=float(np.linalg.norm(ag-np.asarray(jg))/max(1e-12,np.linalg.norm(jg)));np.testing.assert_allclose(av,float(jv),rtol=1e-9,atol=1e-10);assert rel<1e-8
     gradient_checks.append(dict(model=name,value_absolute_error=abs(av-float(jv)),gradient_relative_error=rel));save_json(RUN/'B_numpy_gradient_checks.json',gradient_checks)
    def fun(v):
     if CONTINUE:return numpy_valuegrad(v,M,bn,c)
     val,grad=valuegrad(jnp.array(v),mj,bj,c);return float(val),np.asarray(grad)
    def callback(x):
     last[0]=x.copy();last[1]+=1
     if last[1]%100==0:
      pp=np.asarray(rla_weights(jnp.array(x),D,ELL)).ravel();delta=pp-pr
      history.append(dict(n=n,pool=b,dataset=r,iteration=last[1],seconds=time.monotonic()-start,objective_gap=float(delta@M@delta),train_mse=float(np.mean((h@pp-y)**2)),idg_prediction_rms_change=float(np.sqrt(np.mean((ev[b,'idg'][0]@(pp-previous[0]))**2)))))
      previous[0]=pp;save_npz(jd/'latest.npz',parameters=x,iteration=last[1]);save_json(jd/'history.json',history);save_json(RUN/'B_status.json',dict(state='running',n=n,pool=b,dataset=r,iteration=last[1]))
     if time.monotonic()-start>60 or time.time()>deadline:raise Limit()
    try:
     res=minimize(fun,v,jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=(50000 if CONTINUE else 10000),maxfun=(150000 if CONTINUE else 30000),maxcor=20,gtol=1e-10,ftol=1e-15));v=res.x;reason=str(res.message);success=bool(res.success)
    except Limit:v=last[0];reason='bounded_time_limit';success=False
    p=np.asarray(rla_weights(jnp.array(v),D,ELL)).ravel();de=p-pr;gap=float(de@M@de);rec=dict(n=n,tau=n/900,pool=b,dataset=r,iterations=last[1],seconds=time.monotonic()-start,stop_reason=reason,solver_success=success,train_mse=float(np.mean((h@p-y)**2)),ridge_train_mse=float(reference['train_mse']),objective_gap=gap,relative_objective_gap=gap/star,gamma_relative_error=float(np.linalg.norm(de)/np.linalg.norm(pr)),effective_gradient_norm=float(np.linalg.norm(2*(M@p-bn))),factor_gradient_norm=float(np.linalg.norm(fun(v)[1])),train_hash=str(z['hash']))
    preds={}
    for sp in ['icl','idg']:
     preds[sp]=ev[b,sp][0]@p;rec[sp+'_prediction_rms_difference']=float(np.sqrt(np.mean((ev[b,sp][0]@de)**2)))
    if CONTINUE:
     rec['seconds']+=prior['seconds'];rec['iterations']+=prior['iterations']
     for row in history:row['seconds']+=prior['seconds'];row['iteration']+=prior['iterations']
     history=old_history+history
    save_npz(jd/'result.npz',parameters=v,Gamma=p.reshape(D,D+1),train_hash=str(z['hash']),icl_hash=ev[b,'icl'][2],idg_hash=ev[b,'idg'][2],**preds);save_json(jd/'result.json',rec);save_json(jd/'history.json',history);rows.append(rec);hist.extend(history);print(rec,flush=True)
    if CONTINUE:save_json(jd/'continued.json',dict(additional_phase_seconds=rec['seconds']-prior['seconds']))
 writecsv(RUN/'B_fits.csv',rows)
 if hist:writecsv(RUN/'B_history.csv',hist)
 save_json(RUN/'B_status.json',dict(state='complete',models=len(rows),total_seconds=time.monotonic()-beg,phase=('continued_120s' if CONTINUE else 'initial_60s')))
 if CONTINUE:save_json(RUN/'B_continuation.json',dict(state='complete',models=len(rows),total_seconds=time.monotonic()-beg,optimizer_state='L-BFGS restarted from preserved60s factors'))
if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback;save_json(RUN/'B_failure.json',dict(traceback=traceback.format_exc()));raise