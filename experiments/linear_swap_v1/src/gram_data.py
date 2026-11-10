"""Exact token Gram statistics for Gaussian linear-regression contexts.
Retains embedding bias, query self-attention and finite-context fluctuations.
"""
import numpy as np

def compress(tokens):
    z=np.concatenate((tokens,np.ones((*tokens.shape[:-1],1))),axis=-1).astype(np.float64)
    return np.einsum('nli,nlj->nij',z,z)/z.shape[1],z[:,-1,:]

def sample(n,d,ell,sigma,seed,pool=None):
    if ell-1<d+1:raise ValueError('Bartlett sampler needs ell-1 >= d+1')
    rng=np.random.default_rng(seed);p=d+1;N=ell+1
    w=rng.normal(size=(n,d)) if pool is None else pool[rng.integers(len(pool),size=n)]
    # Scatter and sample mean of ell independent standard Gaussian rows.
    A=np.tril(rng.normal(size=(n,p,p)),-1)
    for j in range(p):A[:,j,j]=np.sqrt(rng.chisquare(ell-1-j,size=n))
    m=rng.normal(size=(n,p))/np.sqrt(ell)
    zz=A@A.transpose(0,2,1)+ell*m[:,:,None]*m[:,None,:]
    T=np.zeros((n,p,p));T[:,:d,:d]=np.eye(d)/np.sqrt(d)
    T[:,:d,d]=w/np.sqrt(d);T[:,d,d]=sigma
    uu=T.transpose(0,2,1)@zz@T
    su=ell*np.einsum('ni,nij->nj',m,T)
    xq=rng.normal(size=(n,d))/np.sqrt(d)
    y=np.sum(xq*w,axis=1)+sigma*rng.normal(size=n)
    uq=np.column_stack((xq,np.zeros(n)))
    gram=np.zeros((n,p+1,p+1));gram[:,:p,:p]=uu+uq[:,:,None]*uq[:,None,:]
    gram[:,:p,p]=su+uq;gram[:,p,:p]=su+uq;gram[:,p,p]=N
    return (gram/N).astype(np.float32),np.column_stack((uq,np.ones(n))).astype(np.float32),y.astype(np.float32)

def reduced_features(gram,query,d,ell):
    v=np.column_stack((d*gram[:,:d,d],gram[:,d,d]))*(ell+1)/ell
    return (query[:,:d,None]*v[:,None,:]).reshape(len(query),-1).astype(np.float64)