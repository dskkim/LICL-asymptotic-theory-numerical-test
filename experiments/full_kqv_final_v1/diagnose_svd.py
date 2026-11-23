"""Read-only checkpoint SVD diagnosis; no training or checkpoint mutation."""
from common import *
import sweep as sw
from scipy.linalg import svd
import psutil
psutil.Process().cpu_affinity([6,7])
rows=[]
for fail in sorted((RUN/'theory_full').glob('n*/failure.json')):
 name=fail.parent.name;n,b,r=[int(t) for t in __import__('re').findall(r'\d+',name)]
 jd=sw.RUN/name
 paths=list(jd.rglob('latest.npz')); cp=max(paths,key=lambda p:p.stat().st_mtime)
 z,_=inputs(n,b,r);opt=sw.Curvature(z['G'][:,:31,:31].astype(float),z['q'][:,:31].astype(float),z['y'].astype(float),sw.C,sw.LAM)
 x=s.load(cp)['x'];obj,_,Q,K,v,_=opt.evaluate(x)
 F=(sw.C*opt.q[:,:,None]*((opt.G@v)@K)[:,None,:]).reshape(n,-1);a=n*sw.LAM/2
 rec=dict(job=name,checkpoint=str(cp),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),finite=bool(np.isfinite(F).all()),max_abs=float(np.max(abs(F))),objective=obj)
 sols={}
 for driver in ['numpy','gesvd']:
  st=time.monotonic()
  try:
   u,ss,vt=np.linalg.svd(F,full_matrices=False) if driver=='numpy' else svd(F,full_matrices=False,lapack_driver='gesvd')
   w=vt.T@((ss/(ss*ss+a))*(u.T@opt.y));res=F.T@(F@w-opt.y)+a*w
   rec[driver]=dict(seconds=time.monotonic()-st,normal_residual=float(np.linalg.norm(res)/max(np.linalg.norm(F.T@opt.y),1e-30)),smax=float(ss[0]),smin=float(ss[-1]),regularized_condition=float((ss[0]**2+a)/(ss[-1]**2+a)))
   assert rec[driver]['normal_residual']<1e-8
   sols[driver]=w
  except np.linalg.LinAlgError as e:rec[driver]=dict(error=str(e),seconds=time.monotonic()-st)
 if len(sols)==2:rec['prediction_RMS_difference']=float(np.sqrt(np.mean((F@(sols['numpy']-sols['gesvd']))**2)))
 rows.append(rec);save(RUN/'svd_diagnosis_20261123.json',rows);print(json.dumps(rec),flush=True)
