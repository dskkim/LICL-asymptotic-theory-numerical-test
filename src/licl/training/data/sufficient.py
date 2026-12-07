import numpy as np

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
