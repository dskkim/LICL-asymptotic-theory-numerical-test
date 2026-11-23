import numpy as np
import time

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
