"""Gauge balancing and exact diagonally scaled spectral-clipped Newton; same objective."""
from trust import *
from scipy.linalg import eigh
import shutil
OUT=BASE/'spectral_newton_v1'

def balance(Q,K,v):
 M=Q@K.T;u,ss,vt=np.linalg.svd(M,full_matrices=False);nuc=ss.sum();nv=v@v
 a=(nv/nuc)**(1/3)
 return u*np.sqrt(a*ss),vt.T*np.sqrt(a*ss),v/a

def main():
 import psutil
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 OUT.mkdir(exist_ok=True);p.RUN=OUT
 src=BASE/'scaled_newton_v1/baseline/latest.npz';initial=OUT/'initial.npz'
 if not initial.exists():shutil.copy2(src,initial)
 cfg=json.loads((BASE/'config.json').read_text());z=load(ROOT/'runs/full_linear_fig5a_main_v1/n630_pool0_data0/data.npz');assert str(z['hash'])==cfg['train_hash']
 G=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float);y=z['y'].astype(float);c=(ELL+1)/ELL
 ev={sp:load(ROOT/f'runs/full_linear_fig5a_main_v1/eval_pool0_{sp}.npz') for sp in ['icl','idg']}
 for sp in ev:assert str(ev[sp]['hash'])==cfg['eval_hashes'][sp]
 o=Curvature(G,q,y,c,LAM);x=load(initial)['x'];ob,g,Q,K,v,fg=o.evaluate(x);Qb,Kb,vb=balance(Q,K,v)
 old=Q@K.T;new=Qb@Kb.T
 terr=float(np.linalg.norm(np.einsum('ij,k->ijk',new,vb)-np.einsum('ij,k->ijk',old,v))/np.linalg.norm(np.einsum('ij,k->ijk',old,v)))
 norm0=float(np.sum(Q*Q)+np.sum(K*K)+v@v);norm1=float(np.sum(Qb*Qb)+np.sum(Kb*Kb)+vb@vb)
 assert terr<1e-10 and norm1<=norm0*(1+1e-12)
 rng=np.random.default_rng(55);A=rng.normal(size=Q.shape);A=(A-A.T)/2;dx=np.r_[(Q@A).ravel(),(K@A).ravel()]
 save('balance_validation.json',dict(source_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),tensor_relative_error=terr,norm_before=norm0,norm_after=norm1,Q_norm=float(np.linalg.norm(Q)),K_norm=float(np.linalg.norm(K)),v_norm=float(np.linalg.norm(v)),gauge_HVP_relative=float(np.linalg.norm(o.hp(x,dx))/max(np.linalg.norm(dx),1e-15)),note='Simultaneous orthogonal Q,K rotation leaves predictions and factor penalty invariant. HVP need not vanish away from stationarity. SVD balancing plus positive scalar balancing preserves predictor and decreases factor penalty; no reduced linear attention solution used.'))
 def fit(start,name,maxiter=12):
  opt=Curvature(G,q,y,c,LAM);xx=start.copy();st=time.monotonic();hist=[]
  for it in range(maxiter+1):
   ob,gg,Q,K,v,fg=opt.evaluate(xx);Qb,Kb,vb=balance(Q,K,v);balanced=np.r_[Qb.ravel(),Kb.ravel()]
   if opt.evaluate(balanced)[0]<=ob:xx=balanced
   ob,gg,Q,K,v,fg=opt.evaluate(xx);rel=float(np.linalg.norm(fg)/max(LAM*np.sqrt(np.sum(Q*Q)+np.sum(K*K)+v@v),1e-12))
   pp={sp:predict(Q,K,v,e['G'][:,:31,:31].astype(float),e['q'][:,:31].astype(float),c) for sp,e in ev.items()}
   rr=dict(iteration=it,seconds=time.monotonic()-st,objective=ob,gradient_relative=rel,train_mse=float(np.mean((predict(Q,K,v,G,q,c)-y)**2)),**{sp+'_MSE':float(np.mean((pp[sp]-ev[sp]['y'])**2)) for sp in ev})
   hist.append(rr);V=np.zeros((31,31));V[-1]=v;npz(name+'/latest.npz',Q=Q,K=K,V=V,x=xx,**pp);save(name+'/history.json',hist);save('status.json',dict(state='running',phase=name,pid=os.getpid(),updated=time.time(),**rr));print(name,it,rr['seconds'],rel,flush=True)
   if rel<1e-6 or it==maxiter or time.monotonic()-st>300:break
   N=len(xx);H=np.empty((N,N));unit=np.zeros(N)
   for j in range(N):
    unit[j]=1;H[:,j]=opt.hp(xx,unit);unit[j]=0
   asym=float(np.linalg.norm(H-H.T)/np.linalg.norm(H));assert asym<1e-8;H=(H+H.T)/2
   sc=1/np.sqrt(np.maximum(abs(np.diag(H)),1e-6));hs=H*sc[:,None]*sc[None,:];w,U=eigh(hs,check_finite=False)
   if it==0:
    raw=eigh(H,eigvals_only=True,check_finite=False);positive=raw[raw>max(abs(raw))*1e-10];pos=w[w>max(abs(w))*1e-10]
    save(name+'/curvature.json',dict(raw_min=float(raw[0]),raw_max=float(raw[-1]),raw_near_zero=int(np.sum(abs(raw)<=max(abs(raw))*1e-10)),raw_resolved_positive_condition=float(positive[-1]/positive[0]),scaled_min=float(w[0]),scaled_max=float(w[-1]),scaled_near_zero=int(np.sum(abs(w)<=max(abs(w))*1e-10)),scaled_resolved_positive_condition=float(pos[-1]/pos[0]),scale_min=float(sc.min()),scale_max=float(sc.max()),symmetry_relative=asym,threshold_relative=1e-10,note='Gauge-degenerate full condition number is not finite/stable; reported condition excludes numerically unresolved eigenvalues.'))
   gs=gg/LAM*sc;proj=U.T@gs;mu=max(1e-8,1e-6*max(abs(w)));accepted=False
   for trial in range(12):
    step=-sc*(U@(proj/np.maximum(w,mu)))
    if np.linalg.norm(step)>max(1,np.linalg.norm(xx))*.25:step*=max(1,np.linalg.norm(xx))*.25/np.linalg.norm(step)
    for ls in range(16):
     aa=.5**ls;candidate=xx+aa*step
     if opt.evaluate(candidate)[0]<ob and opt.evaluate(candidate)[0]<=ob+1e-4*aa*float(gg@step):xx=candidate;accepted=True;break
    if accepted:break
    mu*=10
   rr.update(damping=mu,step_accepted=accepted);save(name+'/history.json',hist)
   if not accepted:break
  return xx,rr,pp
 st=time.monotonic();xx,rec,pp=fit(x,'baseline');checks=[]
 if rec['gradient_relative']<1e-3:
  for j in range(2):
   rng=np.random.default_rng(991201+j);dx=rng.normal(size=len(xx));dx*=1e-3*np.linalg.norm(xx)/np.linalg.norm(dx)
   _,r,pr=fit(xx+dx,f'perturb{j}')
   checks.append(dict(gradient_relative=r['gradient_relative'],objective_relative_difference=abs(r['objective']-rec['objective'])/max(rec['objective'],1e-12),**{sp+'_RMS':float(np.sqrt(np.mean((pr[sp]-pp[sp])**2))) for sp in ev}))
 passed=rec['gradient_relative']<1e-3 and len(checks)==2 and all(r['gradient_relative']<1e-3 and r['objective_relative_difference']<1e-7 and max(r['icl_RMS'],r['idg_RMS'])<1e-3 for r in checks)
 jd=ROOT/'runs/stationary_full_sweep_v4/jobs/n630_pool0_data0_seed301';a=json.loads((jd/'accepted.json').read_text());af=load(Path(a['source'])/'predictions.npz');ri=load(jd/'ridge.npz');rows=[]
 for ar in [af,ri]:
  assert str(ar['train_hash'])==cfg['train_hash']
  for sp in ev:assert str(ar[sp+'_hash'])==cfg['eval_hashes'][sp]
 for name,pred,mse in [('theory_block_scaled',pp,rec['train_mse']),('affine_full',af,a['train_mse']),('reduced_linear_attention',ri,float(ri['train_mse']))]:rows.append(dict(model=name,train_mse=mse,**{sp+'_MSE':float(np.mean((pred[sp]-ev[sp]['y'])**2)) for sp in ev}))
 save('result.json',dict(certified=passed,strict_pass=passed and all(max(r['icl_RMS'],r['idg_RMS'])<1e-5 for r in checks),final_diagnostics=rec,checks=checks,elapsed_seconds=time.monotonic()-st,comparison=rows))
 save('status.json',dict(state='complete',certified=passed,pid=os.getpid(),updated=time.time()))
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback;save('failure.json',dict(traceback=traceback.format_exc()));raise
