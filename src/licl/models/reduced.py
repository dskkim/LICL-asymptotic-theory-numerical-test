import numpy as np

def features_from_tokens(tokens, d):
    x=tokens[:,:-1,:d]; y=tokens[:,:-1,d]
    v=np.concatenate((d*np.mean(x*y[...,None],axis=1),np.mean(y*y,axis=1)[:,None]),axis=1)
    return (tokens[:,-1,:d,None]*v[:,None,:]).reshape(len(tokens),-1)

def ridge(H,y,d,lam):
    """MSE + (lambda/d)||P||^2, solved by economy SVD."""
    u,s,vt=np.linalg.svd(H,full_matrices=False)
    return vt.T@((s/(s*s+len(y)*lam/d))*(u.T@y))

def features_from_gram(z,d=30,ell=3270):
 g=z["G"].astype(float);q=z["q"].astype(float)
 v=np.column_stack((d*g[:,:d,d],g[:,d,d]))*((ell+1)/ell)
 return (q[:,:d,None]*v[:,None,:]).reshape(len(q),d*(d+1))

def ridge_cholesky(H,y,d,lam):
    from scipy.linalg import cho_factor,cho_solve
    n,p=H.shape;a=n*lam/d
    if lam<=0:raise ValueError("Positive ridge coefficient required")
    return H.T@cho_solve(cho_factor(H@H.T+a*np.eye(n)),y) if n<p else cho_solve(cho_factor(H.T@H+a*np.eye(p)),H.T@y)
