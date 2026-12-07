"""Exact Gaussian feature moments and pool-cluster ridge uncertainty."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,json,time,csv,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from licl.training.data.sufficient import sufficient_data
from licl.analysis.theory.asymptotic import theory
D=30;ELL=3270;SIGMA=.3;LAM=3e-5;NS=[405,450,495,585,630,855,900,945]
RUN=ROOT/'runs/ridge_statistics_stationarity_v3';OUT=ROOT/'results/tables/ridge_statistics_stationarity_v3';FIG=ROOT/'results/figures/ridge_statistics_stationarity_v3'
def save(path,**kw):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**kw)
 os.replace(tmp,path)
def js(path,x):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2),encoding='utf-8');os.replace(tmp,path)
def fingerprint(*aa):
 h=hashlib.sha256()
 for a in aa:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
def moments(pool=None,d=D,ell=ELL,sigma=SIGMA):
 C=np.zeros((d+1,d+1));cross=np.zeros((d,d+1))
 if pool is None:
  s=1+sigma*sigma;C[:d,:d]=np.eye(d)*(1+(1+d*s)/ell);C[-1,-1]=(1+2/ell)*(s*s+2/d);cross[:,:d]=np.eye(d)/d
 else:
  s=np.sum(pool*pool,axis=1)/d+sigma*sigma;W=pool.T@pool/len(pool);ws=np.mean(pool*s[:,None],axis=0)
  C[:d,:d]=(1+1/ell)*W+d*np.mean(s)/ell*np.eye(d);C[:d,-1]=C[-1,:d]=(1+2/ell)*ws;C[-1,-1]=(1+2/ell)*np.mean(s*s);cross[:,:d]=W/d;cross[:,-1]=ws/d;s=float(np.mean(s))
 return C,cross,float(s)
def error(P,m):
 C,cross,ysq=m;return np.einsum('...ij,jk,...ik->...',P,C,P)/P.shape[-2]-2*np.einsum('...ij,ij->...',P,cross)+ysq
def decomp(P,m):
 R=len(P);avg=P.mean(axis=0);delta=P-avg;E1=float(np.mean(np.einsum('rij,jk,rik->r',delta,m[0],delta)/P.shape[1]));E0=float(error(avg,m));EQ=float(np.mean(error(P,m)));assert abs(EQ-E0-E1)<1e-10*max(1,EQ)
 return dict(EQ=EQ,E0=E0,E1=E1,E1_unbiased=E1*R/(R-1),E0_corrected=E0-E1/(R-1),identity_error=abs(EQ-E0-E1))
def validate():
 rng=np.random.default_rng(8241);d=5;ell=17;sig=.3;pool=rng.normal(size=(3,d));P=rng.normal(size=(4,d,d+1));checks=[]
 # Independent explicit-token contexts, not the sufficient-statistics sampler.
 for dist,omega in [('idg',pool),('icl',None)]:
  sums=[];N=30000
  for start in range(0,N,500):
   w=rng.normal(size=(500,d)) if omega is None else omega[rng.integers(len(omega),size=500)];x=rng.normal(size=(500,ell+1,d))/np.sqrt(d);y=np.einsum('ntd,nd->nt',x,w)+sig*rng.normal(size=(500,ell+1));v=np.column_stack((d*np.mean(x[:,:ell]*y[:,:ell,None],axis=1),np.mean(y[:,:ell]**2,axis=1)));f=np.einsum('ni,rij,nj->rn',x[:,-1],P,v);sums.append(np.stack([np.mean((f-y[:,-1])**2,axis=0),np.var(f,axis=0)],axis=1))
  a=np.concatenate(sums);pred=decomp(P,moments(omega,d,ell,sig));mean=a.mean(axis=0);se=a.std(axis=0,ddof=1)/np.sqrt(N);expected=np.array([pred['EQ'],pred['E1']]);z=np.abs(mean-expected)/se;assert np.max(z)<5,(dist,z);checks.append(dict(distribution=dist,analytic=expected.tolist(),MC=mean.tolist(),MC_SE=se.tolist(),z=z.tolist()))
 # Independent primal/dual solves and direct feature normalization.
 H,y=sufficient_data(80,D,ELL,SIGMA,189,pool=np.random.default_rng(987).normal(size=(15,D)));a=80*LAM/D;p=H.T@cho_solve(cho_factor(H@H.T+a*np.eye(80)),y);pp=cho_solve(cho_factor(H.T@H+a*np.eye(930)),H.T@y);assert np.linalg.norm(p-pp)/np.linalg.norm(p)<1e-6
 js(OUT/'A_validation.json',dict(passed=True,explicit_token_moment_checks=checks,primal_dual_relative=float(np.linalg.norm(p-pp)/np.linalg.norm(p))))
def run(B=16,R=8):
 import psutil
 psutil.Process().cpu_affinity([4,5]);start=time.monotonic();completed=0;times=[]
 config=dict(d=D,k=15,ell=ELL,sigma=SIGMA,lambda_theory=LAM,n=NS,B=B,R=R,pool_seed_base=831200,dataset_seed_base=913400,design='new pools; independent datasets within pool; nested sample prefixes across tau',evaluation='exact Gaussian population moments; no finite-context MC noise')
 path=RUN/'A_config.json'
 if path.exists():assert json.loads(path.read_text())==config
 else:js(path,config)
 for b in range(B):
  pool=np.random.default_rng(831200+b).normal(size=(15,D));save(RUN/'A'/f'pool{b}.npz',pool=pool,seed=831200+b)
  for r in range(R):
   jd=RUN/'A'/f'pool{b}_data{r}';dest=jd/'ridge.npz'
   if dest.exists():completed+=1;continue
   t=time.monotonic();seed=913400+100*b+r;H,y=sufficient_data(max(NS),D,ELL,SIGMA,seed,pool);Ps=[];mse=[];residual=[]
   save(jd/'data.npz',H=H,y=y,seed=seed,hash=fingerprint(H,y))
   for n in NS:
    h=H[:n];yy=y[:n];a=n*LAM/D
    p=h.T@cho_solve(cho_factor(h@h.T+a*np.eye(n)),yy) if n<930 else cho_solve(cho_factor(h.T@h+a*np.eye(930)),h.T@yy)
    rel=np.linalg.norm(h.T@(h@p-yy)+a*p)/max(np.linalg.norm(h.T@yy),1e-12);assert rel<1e-9;Ps.append(p.reshape(D,D+1));mse.append(np.mean((h@p-yy)**2));residual.append(rel)
   elapsed=time.monotonic()-t;times.append(elapsed);save(dest,P=np.array(Ps),train_mse=mse,normal_residual=residual,n=NS,train_hash=fingerprint(H,y),seconds=elapsed);completed+=1
   js(RUN/'A_status.json',dict(state='running',completed_datasets=completed,total_datasets=B*R,completed_solves=completed*len(NS),seconds=time.monotonic()-start,last_dataset_seconds=elapsed,estimated_remaining_seconds=(B*R-completed)*float(np.median(times))));print('A',b,r,elapsed,flush=True)
 js(RUN/'A_status.json',dict(state='complete',completed_datasets=completed,total_datasets=B*R,completed_solves=completed*len(NS),seconds=time.monotonic()-start))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--validate',action='store_true');ap.add_argument('--pools',type=int,default=16);ap.add_argument('--datasets',type=int,default=8);a=ap.parse_args()
 if a.validate:validate()
 else:run(a.pools,a.datasets)
