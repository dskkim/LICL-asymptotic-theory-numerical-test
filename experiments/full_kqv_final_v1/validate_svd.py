"""Validate repaired block steps on immutable failure checkpoints."""
from common import *
import sweep as sw
from scipy.linalg import cho_factor,cho_solve
import psutil
psutil.Process().cpu_affinity([6,7])
rows=[]
for d in read(RUN/'svd_diagnosis_20261123.json'):
 n,b,r=[int(t) for t in __import__('re').findall(r'\d+',d['job'])]
 cp=Path(d['checkpoint']);assert hashlib.sha256(cp.read_bytes()).hexdigest()==d['checkpoint_sha256']
 z,_=inputs(n,b,r);opt=sw.Curvature(z['G'][:,:31,:31].astype(float),z['q'][:,:31].astype(float),z['y'].astype(float),sw.C,sw.LAM)
 x=s.load(cp)['x'];ob,_,Q,K,v,_=opt.evaluate(x);right=opt.G@v;a=n*sw.LAM/2;events=[]
 F=(sw.C*opt.q[:,:,None]*(right@K)[:,None,:]).reshape(n,-1)
 w=sw.ridge_block_solve(F,opt.y,a,events.append)
 ref=cho_solve(cho_factor(F.T@F+a*np.eye(F.shape[1])),F.T@opt.y)
 rms=float(np.sqrt(np.mean((F@(w-ref))**2)));assert rms<1e-8
 Qn=w.reshape(31,31)
 Fk=(sw.C*right[:,:,None]*(opt.q@Qn)[:,None,:]).reshape(n,-1)
 Kn=sw.ridge_block_solve(Fk,opt.y,a,events.append).reshape(31,31)
 new=opt.evaluate(np.r_[Qn.ravel(),Kn.ravel()])[0]
 assert new<=ob+1e-12*max(ob,1e-12)
 rows.append(dict(job=d['job'],objective_before=ob,objective_after=new,independent_prediction_rms=rms,fallbacks=events))
 save(RUN/'svd_validation_20261123.json',rows)
 print(json.dumps(rows[-1]),flush=True)
