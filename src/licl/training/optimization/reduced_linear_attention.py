"""Direct least-squares solvers for reduced linear attention."""
import numpy as np

def ridge(H,y,d,lam):
    """MSE + (lambda/d)||P||^2, solved by economy SVD."""
    u,s,vt=np.linalg.svd(H,full_matrices=False)
    return vt.T@((s/(s*s+len(y)*lam/d))*(u.T@y))

def ridge_cholesky(H,y,d,lam):
    from scipy.linalg import cho_factor,cho_solve
    n,p=H.shape;a=n*lam/d
    if lam<=0:raise ValueError("Positive ridge coefficient required")
    return H.T@cho_solve(cho_factor(H@H.T+a*np.eye(n)),y) if n<p else cho_solve(cho_factor(H.T@H+a*np.eye(p)),H.T@y)
