"""Reduced linear LICL: exact Gaussian sufficient statistics and ridge baseline.
Landau_LICL_260905.pdf Eqs. (2.3), (2.7); C-order vec of x_query outer v.
"""
import numpy as np

def features_from_tokens(tokens, d):
    x=tokens[:,:-1,:d]; y=tokens[:,:-1,d]
    v=np.concatenate((d*np.mean(x*y[...,None],axis=1),np.mean(y*y,axis=1)[:,None]),axis=1)
    return (tokens[:,-1,:d,None]*v[:,None,:]).reshape(len(tokens),-1)

def sufficient_data(n,d,ell,sigma,seed,pool=None):
    """Exact in distribution, not a CLT approximation; independent query.
    S=mean(y_demo**2). Given y, mean(x*y) is Gaussian with
    mean w*S/(d*s), covariance S/ell*(I/d - ww^T/(d*d*s)),
    where s=||w||^2/d+sigma^2. Only norm of y is needed.
    """
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(n,d)) if pool is None else pool[rng.integers(len(pool),size=n)]
    norm=np.linalg.norm(w,axis=1); u=w/np.maximum(norm[:,None],1e-300)
    s=norm**2/d+sigma**2
    S=s*rng.chisquare(ell,size=n)/ell
    z=rng.normal(size=(n,d))
    z=z+(sigma/np.sqrt(s)-1)[:,None]*np.sum(z*u,axis=1)[:,None]*u
    a=w*(S/s)[:,None]+np.sqrt(d*S/ell)[:,None]*z
    v=np.column_stack((a,S))
    x=rng.normal(size=(n,d))/np.sqrt(d)
    y=np.sum(x*w,axis=1)+sigma*rng.normal(size=n)
    H=(x[:,:,None]*v[:,None,:]).reshape(n,d*(d+1))
    return H,y

def ridge(H,y,d,lam):
    """MSE + (lambda/d)||P||^2, solved by economy SVD."""
    u,s,vt=np.linalg.svd(H,full_matrices=False)
    return vt.T@((s/(s*s+len(y)*lam/d))*(u.T@y))

def theory(tau,lam,gamma=.001,kappa=.5,sigma=.1):
    def mp(z):
        a=1/kappa;b=z+1-a;disc=np.sqrt(b*b+4*a*z)
        v=(disc-b)/(2*a*z) if b<0 else 2/(disc+b)
        return v,-(a*v*v+v)/disc
    lo=1e-20;hi=max(1.,lam)
    def f(x):return tau-1+x*mp(gamma+x)[0]-tau*lam/x
    while f(hi)<0:hi*=2
    for _ in range(160):
        mid=(lo+hi)/2
        if f(mid)>0:hi=mid
        else:lo=mid
    xi=(lo+hi)/2;z=gamma+xi;v,dv=mp(z)
    B=1-2*z*v-z*z*dv
    A=sigma*sigma+z-z*z*v-xi*B
    ce=A/(tau-1+2*xi*v+xi*xi*dv)
    return dict(xi=xi,icl_E0=sigma*sigma-1+2*z*v+(1+gamma)*B,
        idg_E0=A,icl_E1=ce*(1+gamma)*(v+xi*dv),idg_E1=ce*(1-2*xi*v-xi*xi*dv))