"""Exact analytic conditional Hessian-vector products; same pilot endpoint."""
from pilot import *
import pilot as p
from scipy.linalg import cho_factor,cho_solve
BASE=RUN;OUT=BASE/'trust_v1'
class Curvature(ConditionalValue):
 def hp(self,x,dx):
  obj,g,Q,K,v,fullg=self.evaluate(x);m=self.m;n=len(self.y);c=self.c
  dQ=dx[:m*m].reshape(m,m);dK=dx[m*m:].reshape(m,m)
  left=self.q@Q;dl=self.q@dQ
  F=c*np.einsum('nij,nj->ni',self.G,left@K.T)
  dF=c*np.einsum('nij,nj->ni',self.G,dl@K.T+left@dK.T)
  res=F@v-self.y
  dv=cho_solve(cho_factor(F.T@F+n*self.lam/2*np.eye(m)),-dF.T@res-F.T@(dF@v))
  dr=dF@v+F@dv;right=self.G@v;dright=self.G@dv
  hq=2*c/n*self.q.T@(dr[:,None]*(right@K)+res[:,None]*(dright@K+right@dK))+self.lam*dQ
  hk=2*c/n*(dright.T@(res[:,None]*left)+right.T@(dr[:,None]*left+res[:,None]*dl))+self.lam*dK
  return np.r_[hq.ravel(),hk.ravel()]/self.lam

def main():
 import psutil,shutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 OUT.mkdir(exist_ok=True);p.RUN=OUT
 src=BASE/'latest.npz';saved=OUT/'initial.npz'
 if not saved.exists():shutil.copy2(src,saved)
 z=load(ROOT/'runs/full_linear_fig5a_main_v1/n630_pool0_data0/data.npz')
 cfg=json.loads((BASE/'config.json').read_text());assert str(z['hash'])==cfg['train_hash']
 G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float);c=(ELL+1)/ELL
 ev={sp:load(ROOT/f'runs/full_linear_fig5a_main_v1/eval_pool0_{sp}.npz') for sp in ['icl','idg']}
 for sp in ev:assert str(ev[sp]['hash'])==cfg['eval_hashes'][sp]
 x=load(saved)['x'];o=Curvature(G,q,y,c,LAM);rng=np.random.default_rng(831);errors=[]
 for j in range(3):
  d=rng.normal(size=len(x));d/=np.linalg.norm(d);exact=o.hp(x,d);ee=[]
  for eps in [1e-3,1e-4,1e-5]:
   fd=(o.fun(x+eps*d)[1]-o.fun(x-eps*d)[1])/(2*eps);ee.append(float(np.linalg.norm(fd-exact)/max(np.linalg.norm(exact),1e-15)))
  errors.append(ee)
 a=rng.normal(size=len(x));b=rng.normal(size=len(x));ab=a@o.hp(x,b);ba=b@o.hp(x,a);sym=abs(ab-ba)/max(abs(ab),abs(ba),1e-15)
 assert max(min(e) for e in errors)<1e-5 and sym<1e-8,(errors,sym)
 save('validation.json',dict(HVP_relative_errors=errors,symmetry_relative_error=sym,source_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),source=str(src)))
 def fit(start,name,seconds):
  opt=Curvature(G,q,y,c,LAM);st=time.monotonic();count=0;last=start.copy();hist=[]
  def snap(xx):
   obj,gg,Q,K,v,g=opt.evaluate(xx);V=np.zeros((31,31));V[-1]=v
   pp={sp:predict(Q,K,v,e['G'][:,:31,:31].astype(float),e['q'][:,:31].astype(float),c) for sp,e in ev.items()}
   rec=dict(iteration=count,seconds=time.monotonic()-st,objective=obj,gradient_relative=float(np.linalg.norm(g)/max(LAM*np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v),1e-12)),train_mse=float(np.mean((predict(Q,K,v,G,q,c)-y)**2)),**{sp+'_MSE':float(np.mean((pp[sp]-ev[sp]['y'])**2)) for sp in ev})
   hist.append(rec);npz(name+'/latest.npz',Q=Q,K=K,V=V,x=xx,**pp);save(name+'/history.json',hist);save('status.json',dict(state='running',phase=name,pid=os.getpid(),updated=time.time(),**rec));print(name,count,rec['seconds'],rec['gradient_relative'],flush=True)
   return rec,pp
  class Stop(Exception):pass
  def cb(xx):
   nonlocal count,last
   count+=1;last=xx.copy()
   if count%5==0:snap(xx)
   if time.monotonic()-st>seconds:raise Stop()
  snap(last)
  try:
   rr=minimize(opt.fun,last,jac=True,hessp=opt.hp,method='trust-krylov',callback=cb,options=dict(maxiter=1500,gtol=1e-8,initial_trust_radius=.1,max_trust_radius=10.));last=rr.x;reason=str(rr.message)
  except Stop:reason='time_limit'
  rec,pp=snap(last);save(name+'/outcome.json',dict(reason=reason,**rec));return last,rec,pp
 start=time.monotonic();xx,rec,pp=fit(x,'baseline',180);checks=[]
 if rec['gradient_relative']<1e-3:
  for j in range(2):
   rr=np.random.default_rng(991201+j);dx=rr.normal(size=len(xx));dx*=1e-3*np.linalg.norm(xx)/np.linalg.norm(dx)
   _,cr,cp=fit(xx+dx,f'perturb{j}',90)
   checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-rec['objective'])/max(abs(rec['objective']),1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pp[sp])**2))) for sp in ev}))
 passed=rec['gradient_relative']<1e-3 and len(checks)==2 and all(a['gradient_relative']<1e-3 and a['objective_relative_difference']<1e-7 and max(a['icl_RMS'],a['idg_RMS'])<1e-3 for a in checks)
 rows=[];jd=ROOT/'runs/stationary_full_sweep_v4/jobs/n630_pool0_data0_seed301';old=json.loads((jd/'accepted.json').read_text());full=load(Path(old['source'])/'predictions.npz');ridge=load(jd/'ridge.npz')
 for pr in [full,ridge]:
  assert str(pr['train_hash'])==str(z['hash'])
  for sp in ev:assert str(pr[sp+'_hash'])==str(ev[sp]['hash'])
 for name,pr,mse in [('theory_block_trust',pp,rec['train_mse']),('affine_full',full,old['train_mse']),('Gamma_ridge',ridge,float(ridge['train_mse']))]:
  rows.append(dict(model=name,train_mse=mse,**{sp+'_MSE':float(np.mean((pr[sp]-ev[sp]['y'])**2)) for sp in ev},**{sp+'_RMS_vs_Gamma':float(np.sqrt(np.mean((pr[sp]-ridge[sp])**2))) for sp in ev}))
 save('result.json',dict(certified=passed,strict_pass=passed and all(max(a['icl_RMS'],a['idg_RMS'])<1e-5 for a in checks),checks=checks,final_diagnostics=rec,comparison=rows,elapsed_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),train_hash=cfg['train_hash'],eval_hashes=cfg['eval_hashes']))
 save('status.json',dict(state='complete',certified=passed,pid=os.getpid(),updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback;save('failure.json',dict(traceback=traceback.format_exc()));raise
