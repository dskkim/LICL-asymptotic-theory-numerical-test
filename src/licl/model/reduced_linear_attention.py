"""Context features and public prediction API for reduced linear attention."""
import numpy as np
from licl.training.optimization.reduced_linear_attention import ridge, ridge_cholesky

def features_from_tokens(tokens, d):
    x=tokens[:,:-1,:d]; y=tokens[:,:-1,d]
    v=np.concatenate((d*np.mean(x*y[...,None],axis=1),np.mean(y*y,axis=1)[:,None]),axis=1)
    return (tokens[:,-1,:d,None]*v[:,None,:]).reshape(len(tokens),-1)

def features_from_gram(z,d=30,ell=3270):
 g=z["G"].astype(float);q=z["q"].astype(float)
 v=np.column_stack((d*g[:,:d,d],g[:,d,d]))*((ell+1)/ell)
 return (q[:,:d,None]*v[:,None,:]).reshape(len(q),d*(d+1))
