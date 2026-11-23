"""Matched, resumable 32-model bias-free full KQV study; no Gamma fit in training."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,traceback,msvcrt,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/theory_full_kqv_control'))
import pilot as p
from trust import Curvature
from hybrid_certificate import balance
import numpy as np
from scipy.optimize import minimize
from contextlib import nullcontext
def threadpool_limits(limits=1):return nullcontext() # BLAS limits set before NumPy import above.
RUN=ROOT/'runs/theory_full_kqv_sweep_v1';NS=[450,630,900,1080];LAM=1e-6;C=3271/3270
p.RUN=RUN
save=p.save;npz=p.npz;load=p.load

def ridge_block_solve(F,y,a,on_fallback=None):
 """Same ridge solution; alternate LAPACK driver only on SVD failure."""
 if not np.isfinite(F).all() or not np.isfinite(y).all() or not np.isfinite(a) or a<=0:
  raise ValueError('Nonfinite ridge input or nonpositive penalty')
 try:
  u,sv,vt=np.linalg.svd(F,full_matrices=False)
 except np.linalg.LinAlgError as error:
  from scipy.linalg import svd
  u,sv,vt=svd(F,full_matrices=False,lapack_driver='gesvd')
  w=vt.T@((sv/(sv*sv+a))*(u.T@y))
  residual=float(np.linalg.norm(F.T@(F@w-y)+a*w)/max(np.linalg.norm(F.T@y),1e-30))
  if not np.isfinite(w).all() or residual>=1e-8:
   raise np.linalg.LinAlgError('Fallback ridge residual failed: '+str(residual))
  if on_fallback:on_fallback(dict(driver='gesvd',reason=str(error),normal_residual=residual,shape=list(F.shape),time=time.time()))
  return w
 return vt.T@((sv/(sv*sv+a))*(u.T@y))


def inputs(n,b,r):
 old=ROOT/'runs/full_linear_fig5a_main_v1';data=ROOT/'runs/stationary_full_sweep_v4/data'
 def read(name):
  path=old/name if (old/name).exists() else data/name
  z=load(path);assert str(z['hash'])==p.fingerprint([z[k] for k in ['G','q','y']]);return z
 z=read(f'n{n}_pool{b}_data{r}/data.npz')
 ev={sp:read(f'eval_pool{b}_{sp}.npz') for sp in ['icl','idg']}
 return z,ev

def metrics(opt,x,ev):
 ob,_,Q,K,v,g=opt.evaluate(x)
 rel=float(np.linalg.norm(g)/max(LAM*np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v),1e-12))
 pred={sp:p.predict(Q,K,v,a['G'][:,:31,:31].astype(float),a['q'][:,:31].astype(float),C) for sp,a in ev.items()}
 rec=dict(objective=ob,gradient_relative=rel,train_mse=float(np.mean((p.predict(Q,K,v,opt.G,opt.q,C)-opt.y)**2)))
 return rec,pred

def fit(opt,x,ev,path,warm_seconds=120,blocks=100,trust_seconds=0):
 checkpoint=RUN/path/'latest.npz';history=[];start=time.monotonic()
 if checkpoint.exists():x=load(checkpoint)['x']
 def snap(xx,phase):
  rec,pr=metrics(opt,xx,ev);_,_,Q,K,v,_=opt.evaluate(xx);V=np.zeros((31,31));V[-1]=v
  rec.update(phase=phase,seconds=time.monotonic()-start)
  npz(path+'/latest.npz',x=xx,Q=Q,K=K,V=V,**pr)
  history.append(rec);save(path+'/history_latest_session.json',history)
  save('status.json',dict(state='running',job_phase=path,pid=os.getpid(),updated=time.time(),**rec))
  print(path,phase,rec['gradient_relative'],flush=True)
  return rec,pr
 class Stop(Exception):pass
 def optimize(method,seconds):
  nonlocal x
  st=time.monotonic();last=[x.copy()];calls=[0]
  def cb(xx):
   last[0]=xx.copy();calls[0]+=1
   if calls[0]%200==0:snap(xx,method)
   if time.monotonic()-st>=seconds:raise Stop()
  opts=dict(maxiter=40000,gtol=1e-8)
  if method=='L-BFGS-B':opts.update(maxcor=30,maxls=40,ftol=1e-15,maxfun=150000)
  else:opts.update(maxiter=1500,initial_trust_radius=.1,max_trust_radius=10.)
  kw=dict(hessp=opt.hp) if method=='trust-krylov' else {}
  try:
   result=minimize(opt.fun,x,jac=True,method=method,callback=cb,options=opts,**kw);x=result.x
   save(path+'/'+method+'_outcome.json',dict(message=str(result.message),seconds=time.monotonic()-st))
  except Stop:x=last[0]
  snap(x,method+'_end')
 snap(x,'start')
 if warm_seconds:optimize('L-BFGS-B',warm_seconds)
 if trust_seconds:optimize('trust-krylov',trust_seconds)
 def solve(F):
  def log(rec):
   with (RUN/path/'svd_fallbacks.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  return ridge_block_solve(F,opt.y,len(opt.y)*LAM/2,log)
 for it in range(blocks):
  ob,_,Q,K,v,_=opt.evaluate(x);Qb,Kb,_=balance(Q,K,v);xb=np.r_[Qb.ravel(),Kb.ravel()]
  if opt.evaluate(xb)[0]<=ob:x=xb
  ob,_,Q,K,v,g=opt.evaluate(x)
  rel=np.linalg.norm(g)/max(LAM*np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v),1e-12)
  if rel<1e-6:break
  right=opt.G@v
  Qn=solve((C*opt.q[:,:,None]*(right@K)[:,None,:]).reshape(len(opt.y),-1)).reshape(31,31)
  Kn=solve((C*right[:,:,None]*(opt.q@Qn)[:,None,:]).reshape(len(opt.y),-1)).reshape(31,31)
  xn=np.r_[Qn.ravel(),Kn.ravel()];new=opt.evaluate(xn)[0]
  assert new<=ob+1e-12*max(ob,1e-12),(new,ob)
  x=xn
  if it%5==0:snap(x,'block_'+str(it))
  if time.monotonic()-start>warm_seconds+trust_seconds+600:break
 rec,pr=snap(x,'end');return x,rec,pr

def job(n,b,r):
 key=f'n{n}_pool{b}_data{r}';jd=RUN/key
 z,ev=inputs(n,b,r);G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float)
 meta=dict(n=n,tau=n/900,pool=b,dataset=r,seed=301,train_hash=str(z['hash']),eval_hashes={sp:str(a['hash']) for sp,a in ev.items()},lambda_nn=LAM)
 save(key+'/config.json',meta)
 opt=Curvature(G,q,y,C,LAM)
 if (jd/'accepted.json').exists():
  a=json.loads((jd/'accepted.json').read_text());assert a['train_hash']==meta['train_hash'];return True
 if (n,b,r)==(630,0,0):
  src=ROOT/'runs/theory_full_kqv_control_v1/hybrid_certificate_v1'
  cfg=json.loads((src.parent/'config.json').read_text());assert cfg['train_hash']==meta['train_hash'] and cfg['eval_hashes']==meta['eval_hashes']
  result=json.loads((src/'result.json').read_text());assert result['certified']
  base=load(src/'baseline/latest.npz');rec,pr=metrics(opt,base['x'],ev)
  checks=[]
  for j in range(2):
   ck=load(src/f'perturb{j}/latest.npz');cr,cp=metrics(opt,ck['x'],ev)
   checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-rec['objective'])/max(rec['objective'],1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pr[sp])**2))) for sp in ev}))
  (jd/'baseline').mkdir(parents=True,exist_ok=True);shutil.copy2(src/'baseline/latest.npz',jd/'baseline/latest.npz')
  save(key+'/reused.json',dict(source=str(src),sha256=hashlib.sha256((src/'baseline/latest.npz').read_bytes()).hexdigest()))
 else:
  rng=np.random.default_rng(301);Q=rng.normal(size=(31,31))/np.sqrt(31);K=rng.normal(size=(31,31))/np.sqrt(31);Q[-1]=0;x=np.r_[Q.ravel(),K.ravel()]
  x,rec,pr=fit(opt,x,ev,key+'/baseline')
  if rec['gradient_relative']>=1e-3:x,rec,pr=fit(opt,x,ev,key+'/baseline_refined',warm_seconds=0,trust_seconds=180,blocks=120)
  checks=[]
  if rec['gradient_relative']<1e-3:
   for j in range(2):
    rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(x));dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
    _,cr,cp=fit(Curvature(G,q,y,C,LAM),x+dx,ev,key+f'/perturb{j}',blocks=100)
    checks.append(dict(gradient_relative=cr['gradient_relative'],objective_relative_difference=abs(cr['objective']-rec['objective'])/max(rec['objective'],1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((cp[sp]-pr[sp])**2))) for sp in ev}))
  # Keep the exact endpoint used by the certificate, including full QKV.
  _,_,Q,K,v,_=opt.evaluate(x);V=np.zeros((31,31));V[-1]=v
  npz(key+'/certified_candidate.npz',x=x,Q=Q,K=K,V=V,**pr)
 passed=rec['gradient_relative']<1e-3 and len(checks)==2 and all(a['gradient_relative']<1e-3 and a['objective_relative_difference']<1e-7 and max(a['icl_RMS'],a['idg_RMS'])<1e-3 for a in checks)
 record=dict(**meta,**rec,checks=checks,certified=passed,strict_pass=passed and all(max(a['icl_RMS'],a['idg_RMS'])<1e-5 for a in checks))
 save(key+'/result.json',record)
 npz(key+'/predictions.npz',**pr,train_hash=z['hash'],**{sp+'_hash':ev[sp]['hash'] for sp in ev})
 if passed:save(key+'/accepted.json',record)
 return passed

def report():
 import report_sweep
 report_sweep.main()

def main():
 import psutil
 proc=psutil.Process();proc.cpu_affinity([6,7]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 RUN.mkdir(parents=True,exist_ok=True)
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 save('config.json',dict(ns=NS,B=2,R=4,lambda_nn=LAM,lambda_theory=3e-5,seed=301,relative_gradient=1e-3,relative_objective=1e-7,prediction_RMS=1e-3,strict_RMS=1e-5,optimizer='conditional V; L-BFGS + exact block SVD; bounded trust fallback',normalization='mean MSE + lambda_nn/2 sum squared Q,K,V',attention_scaling='1/ell',hidden=31,bias=False,readout=False,cpus=[6,7]))
 p.validate();completed=0;pending=[]
 for n in NS:
  for b in range(2):
   for r in range(4):
    key=f'n{n}_pool{b}_data{r}'
    try:
     if (RUN/key/'result.json').exists() and not (RUN/key/'accepted.json').exists():pending.append(key);continue
     ok=job(n,b,r)
     if ok:completed+=1
     else:pending.append(key)
    except Exception:
     save(key+'/failure.json',dict(traceback=traceback.format_exc()));pending.append(key);print(traceback.format_exc(),flush=True)
    save('status.json',dict(state='running',pid=os.getpid(),updated=time.time(),completed=completed,total=32,unresolved=pending,last_job=key))
  try:report()
  except Exception:save('report_error.json',dict(traceback=traceback.format_exc()))
  if all((RUN/f'n{n}_pool{b}_data{r}/accepted.json').exists() for b in range(2) for r in range(4)):
   save(f'tau_{n}_complete.json',dict(n=n,tau=n/900,updated=time.time(),accepted=8));print('TAU_COMPLETE',n,flush=True)
 save('status.json',dict(state='complete' if not pending else 'needs_diagnosis',completed=completed,total=32,unresolved=pending,updated=time.time()))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  try:main()
  except Exception:save('fatal_error.json',dict(traceback=traceback.format_exc()));raise


